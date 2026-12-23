"""Phase 3 Single-Pass Bidirectional Type Inference driver (run_phase3_sema, check_phase3_module) and public facade."""

from std.collections import (
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticSeverity,
)
from mo_check.eval.comptime_ffi import ComptimeFFIPolicy
from mo_check.eval.sig_finalize import SignatureFinalizer
from mo_check.eval.target_env import DefinesTable
from mo_check.eval.comptime_cf import (
    ComptimeCFContext,
    _get_host_target_descriptor,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import ConformanceSourceKind
from mo_check.ir.types import TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.fn_matching import (
    FnWitnessMatchVerdict,
    FnWitnessMatcher,
    resolve_conformance_member,
)
from mo_check.sema.overload import (
    _substitute_type_with_struct_and_fn,
    check_type_param_bounds_deep,
)
from mo_check.sema.overload_bounds import CandidateFailKind
from mo_check.sema.param_helpers import subst_trait_self_type
from mo_check.sema.param_inf import (
    _snapshot_fn_params,
    _unpack_fn_or_generator_sig,
    _unwrap_import_decl_for_param_inf,
    pre_align_param,
    resolve_type_projection_sema,
    unwrap_import_decl_fast,
)
from mo_check.sema.solver_ctx import SolverContext
from mo_check.sema.traits import (
    _is_extension_orphan_eligible,
    check_existential_usage,
    check_synthesized_copy_fields_conform,
    check_synthesized_move_fields_conform,
    register_struct_and_injected_conformances,
)
from mo_check.syntax.ast import (
    AstArgConvention,
    AstConformanceSpec,
    AstParamSpec,
    FileAstArena,
)
from .infer_attr_sub import _is_assoc_type_kind
from .infer_common_type import (
    _pspan_has_ellipsis_wildcard,
    find_common_type,
)
from .infer_core import (
    FileTypedInfo,
    InferControlFlow,
    InferCursor,
    Phase3Summary,
    UnsafeRefConvSite,
    _emit_or_dedup_bound_err_via_alias_ast,
    _is_meta_type_val,
    _type_contains_error,
    _type_contains_error_cached,
    p3_expr_key,
    p3_import_item_key,
    p3_stmt_key,
    resolve_nonmaterializable_target,
)
from .infer_expr import (
    make_infer_hooks,
    check,
    check_assignment,
    check_if_expr,
    coerce_to_dest,
    resolve_inferred_base_attr_ref,
    resolve_initializer_uvalue,
    synthesize,
)
from .infer_stmt import (
    _check_mojo_source_alias_decl_type_ann,
    check_block,
    check_decl_body,
    check_stmt,
)
from .infer_type_eval import (
    _eval_trait_assoc_type_for_impl,
    _eval_type_expr,
    _is_assoc_or_deferred_witness_type,
    _normalize_enclosing_param_index_to_decl,
    _synthesize_mojo_source_alias_decl,
    _validate_field_type_annotation_bounds,
)


def _norm_witness_sig_type(
    raw_tid: TypeId,
    target_ty: TypeId,
    type_decl: DeclId,
    trait_decl: DeclId,
    tm_parent_d: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> TypeId:
    var sub = _substitute_type_with_struct_and_fn(
        raw_tid,
        target_ty,
        type_decl,
        SliceSpan.EMPTY,
        DeclId.INVALID,
        List[ParamExprId](),
        dm,
        diag,
        span,
    )
    var proj = resolve_type_projection_sema(sub, solver, dm, diag, span)
    var tsub = subst_trait_self_type(
        proj, trait_decl, tm_parent_d, target_ty, dm
    )
    return _normalize_enclosing_param_index_to_decl(tsub, type_decl, dm)


def _witness_type_is_assoc_or_ellipsis_pair(
    dm: DeclMaterializer, iat_k: TypeId, tat_k: TypeId
) -> Bool:
    var iat_c = pre_align_param(iat_k, dm.arenas.types)
    var tat_c = pre_align_param(tat_k, dm.arenas.types)
    if _is_assoc_type_kind(dm, iat_c) or _is_assoc_type_kind(dm, tat_c):
        return True
    if (
        iat_c.is_valid()
        and tat_c.is_valid()
        and Int(iat_c.raw) < Int(dm.arenas.types.count())
        and Int(tat_c.raw) < Int(dm.arenas.types.count())
    ):
        if case .struct_type(isd_v, ips_v) = dm.arenas.types.get(iat_c).kind:
            if case .struct_type(tsd_v, tps_v) = dm.arenas.types.get(
                tat_c
            ).kind:
                if isd_v == tsd_v and (
                    _pspan_has_ellipsis_wildcard(dm, isd_v, ips_v)
                    or _pspan_has_ellipsis_wildcard(dm, tsd_v, tps_v)
                ):
                    return True
    return False


def _witness_types_compatible(
    iat: TypeId,
    tat: TypeId,
    type_decl: DeclId,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Bool:
    return (
        solver.unify(dm, iat, tat)
        or _is_assoc_or_deferred_witness_type(dm, diag, iat, type_decl)
        or _is_assoc_or_deferred_witness_type(dm, diag, tat, type_decl)
    )


def _check_direct_value_field_cycle(
    type_decl: DeclId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    span: FileSpan,
):
    """Detects infinite-size direct value containment cycles on `mojo_source`
    structs/unions (`T4B-R1 #10` generic `Rec[Rec[Self.T]]` & `P1-9` direct
    `Node -> Node` / mutual `A <-> B` / inline `Optional[OptNode]`), while
    ignoring pointer/ref/span/heap indirection (`Pointer`, `Span`, `List`, etc.).
    """
    if not dm.arenas.decls.is_valid_id(type_decl):
        return
    var root_ent = dm.arenas.decls.get_entry(type_decl).copy()
    if (
        root_ent.is_erroneous
        or root_ent.source_kind != DeclOriginSource.mojo_source
        or (
            root_ent.kind != DeclKind.struct_decl
            and root_ent.kind != DeclKind.union_decl
        )
    ):
        return
    var work: List[DeclId] = [type_decl]
    var visited = Set[DeclId]()
    var steps = 0
    while len(work) > 0 and steps < 64:
        steps += 1
        var cur_d = work.pop()
        if not dm.arenas.decls.is_valid_id(cur_d):
            continue
        if not dm.arenas.decls.has_body(cur_d):
            continue
        var chv = dm.arenas.decls.decl_ids_view(
            dm.arenas.decls.get_body(cur_d).child_decls
        )
        var ftypes = List[TypeId]()
        for ci in range(len(chv)):
            var cd = chv[ci]
            if not dm.arenas.decls.is_valid_id(cd):
                continue
            var ck = dm.arenas.decls.get_entry(cd).kind
            if ck == DeclKind.field_decl and dm.arenas.decls.has_signature(cd):
                ftypes.append(dm.arenas.decls.get_signature(cd).type_id)
            elif (
                ck == DeclKind.enum_case_decl
                and dm.arenas.decls.has_signature(cd)
            ):
                var cft = pre_align_param(
                    dm.arenas.decls.get_signature(cd).type_id, dm.arenas.types
                )
                if cft.is_valid() and Int(cft.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, casp, _, _) = dm.arenas.types.get(
                        cft
                    ).kind:
                        var cav = dm.arenas.types.fn_param_slice_view(casp)
                        for cai in range(len(cav)):
                            ftypes.append(cav[cai].type_id)
        var twork = List[TypeId](capacity=len(ftypes))
        for fi in range(len(ftypes)):
            twork.append(ftypes[fi])
        var tsteps = 0
        while len(twork) > 0 and tsteps < 64:
            tsteps += 1
            var ft = dm.arenas.types.resolve_canonical(twork.pop())
            if not ft.is_valid() or Int(ft.raw) >= Int(dm.arenas.types.count()):
                continue
            match dm.arenas.types.get(ft).kind:
                case .tuple_type(tsp):
                    var tv = dm.arenas.types.type_slice_view(tsp)
                    for ti in range(len(tv)):
                        twork.append(tv[ti])
                case .struct_type(fsd_r, fpsp):
                    var fsd = fsd_r
                    var ihops = 0
                    while (
                        ihops < 8
                        and dm.arenas.decls.is_valid_id(fsd)
                        and dm.arenas.decls.get_entry(fsd).kind
                        == DeclKind.import_decl
                    ):
                        ihops += 1
                        if case .some(ntd) = dm.import_resolved_target.get(fsd):
                            fsd = ntd
                        else:
                            break
                    if not dm.arenas.decls.is_valid_id(fsd):
                        continue
                    if fsd == type_decl:
                        var rname = String(
                            dm.arenas.interner.resolve_ref(root_ent.name_sym)
                        )
                        _ = diag.emit(
                            "recursive-decl-cycle",
                            span,
                            "recursive struct '"
                            + rname
                            + "' has infinite size",
                        )
                        return
                    var fk = dm.arenas.std_symbols.kind_of_decl(fsd)
                    if (
                        StdSymbols.is_pointer_or_span_kind(fk)
                        or fk == StdSymbolKind.arc_pointer
                        or fk == StdSymbolKind.owned_pointer
                        or fk == StdSymbolKind.list
                        or fk == StdSymbolKind.dict
                        or fk == StdSymbolKind.set
                        or fk == StdSymbolKind.deque
                        or fk == StdSymbolKind.string
                        or fk == StdSymbolKind.string_span
                    ):
                        continue
                    if (
                        StdSymbols.is_tuple_or_optional_kind(fk)
                        or fk == StdSymbolKind.variant
                        or fk == StdSymbolKind.array
                        or fk == StdSymbolKind.maybe_uninit
                    ) and not fpsp.is_empty():
                        var fpv = dm.arenas.types.param_slice_view(fpsp)
                        for fpi in range(len(fpv)):
                            var fpe = fpv[fpi]
                            if not fpe.is_valid() or Int(fpe.raw) >= len(
                                dm.arenas.param_exprs.nodes
                            ):
                                continue
                            match dm.arenas.param_exprs.nodes[Int(fpe.raw)]:
                                case .value(.type_val(ftv)) | .value(
                                    .singleton_val(ftv)
                                ) | .type_param(ftv, _):
                                    twork.append(ftv)
                                case .value(.param_list_val(_, pl_sp)):
                                    var plv = dm.arenas.param_exprs.args_view(
                                        pl_sp
                                    )
                                    for pli in range(len(plv)):
                                        if plv[pli].is_valid() and Int(
                                            plv[pli].raw
                                        ) < len(dm.arenas.param_exprs.nodes):
                                            match dm.arenas.param_exprs.nodes[
                                                Int(plv[pli].raw)
                                            ]:
                                                case .value(
                                                    .type_val(ptv)
                                                ) | .value(
                                                    .singleton_val(ptv)
                                                ) | .type_param(
                                                    ptv, _
                                                ):
                                                    twork.append(ptv)
                                                case _:
                                                    pass
                                case _:
                                    pass
                    if dm.is_std_package_decl(fsd):
                        continue
                    var fent = dm.arenas.decls.get_entry(fsd).copy()
                    if (
                        fent.source_kind == DeclOriginSource.mojo_source
                        and (
                            fent.kind == DeclKind.struct_decl
                            or fent.kind == DeclKind.union_decl
                        )
                        and fsd not in visited
                    ):
                        visited.add(fsd)
                        work.append(fsd)
                case _:
                    pass


def _check_type_decl_phase3(
    type_decl: DeclId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    if (
        not dm.arenas.decls.is_valid_id(type_decl)
        or type_decl in cursor.active_decl_checks
    ):
        return
    var entry = dm.arenas.decls.get_entry(type_decl).copy()
    if entry.is_erroneous or entry.source_kind != DeclOriginSource.mojo_source:
        return
    cursor.active_decl_checks.add(type_decl)

    if not dm.arenas.decls.has_signature(type_decl):
        try:
            _ = solver.materialize_decl_sig(dm, diag, type_decl, entry.span)
        except:
            pass
    if not dm.arenas.decls.has_body(type_decl):
        try:
            _ = dm.materialize_decl_body(diag, type_decl, entry.span)
        except:
            pass
    entry = dm.arenas.decls.get_entry(type_decl).copy()
    if entry.is_erroneous:
        cursor.active_decl_checks.discard(type_decl)
        return

    # Validate generic param trait bounds (`struct Box[T: UnknownTraitXYZ]`, MOCO-4627 `&`)
    # and declared conformances (`struct Bad(UnknownTraitXYZ)`, `trait Sub(UnknownTraitXYZ)`)
    if case .some(td_ref) = dm.decl_ast_ref.find(type_decl):
        var td_fid = td_ref[0]
        var td_sid = td_ref[1]
        if dm.files.has_file(td_fid):
            var td_ast_idx = dm.files.entries[Int(td_fid.raw)].ast_idx
            if td_ast_idx != 0xFFFF_FFFF and Int(td_ast_idx) < len(
                dm.files.asts
            ):
                var td_sk = dm.files.asts[Int(td_ast_idx)].get_stmt(td_sid).kind
                if case .type_decl(td_idx) = td_sk:
                    var td_node = dm.files.asts[Int(td_ast_idx)].get_type_decl(
                        td_idx
                    )
                    var td_pview = dm.files.asts[Int(td_ast_idx)].view_params(
                        td_node.params
                    )
                    var td_params = List[AstParamSpec](capacity=len(td_pview))
                    for pi in range(len(td_pview)):
                        td_params.append(td_pview[pi])
                    var td_cview = dm.files.asts[
                        Int(td_ast_idx)
                    ].view_conformances(td_node.conformances)
                    var td_confs = List[AstConformanceSpec](
                        capacity=len(td_cview)
                    )
                    for ci in range(len(td_cview)):
                        td_confs.append(td_cview[ci])
                    var td_scope = dm.arenas.decls.get_signature(
                        type_decl
                    ).members_scope if (
                        dm.arenas.decls.has_signature(type_decl)
                        and dm.arenas.decls.get_signature(
                            type_decl
                        ).members_scope.is_valid()
                    ) else entry.scope
                    var sv_td_fid = cursor.file_id
                    var sv_td_ast = cursor.ast_idx
                    var sv_td_sc = cursor.scope
                    var sv_td_enc = cursor.enclosing_type_decl
                    cursor.file_id = td_fid
                    cursor.ast_idx = td_ast_idx
                    cursor.scope = td_scope
                    cursor.enclosing_type_decl = type_decl
                    for pi in range(len(td_params)):
                        if td_params[pi].type_expr.is_valid():
                            var _sp_td = diag.begin_spec_scope()
                            var gp_t = _eval_type_expr(
                                make_infer_hooks(),
                                cursor,
                                cf_ctx,
                                solver,
                                dm,
                                diag,
                                td_params[pi].type_expr,
                                td_scope,
                                allow_unqualified_struct_param=True,
                            )
                            var fwd_td = List[Tuple[String, FileSpan, String]]()
                            if _type_contains_error(gp_t, dm):
                                for r_i in range(
                                    Int(_sp_td), len(diag.spec_records)
                                ):
                                    if (
                                        not diag.is_record_discarded(
                                            diag.spec_records[r_i].id
                                        )
                                        and diag.spec_records[r_i].severity
                                        == DiagnosticSeverity.error
                                        and (
                                            diag.spec_records[r_i].code
                                            == "undeclared-identifier"
                                            or diag.spec_records[r_i].code
                                            == "closure-trait-composition"
                                            or diag.spec_records[r_i].code
                                            == "invalid-trait-composition"
                                            or diag.spec_records[r_i].code
                                            == "trait-composition-alias-conflict"
                                            or diag.spec_records[r_i].code
                                            == "param-unbound-member-alias"
                                        )
                                    ):
                                        fwd_td.append(
                                            (
                                                diag.spec_records[r_i].code,
                                                diag.spec_records[r_i].span,
                                                diag.spec_records[r_i].message,
                                            )
                                        )
                            diag.end_spec_scope_rollback(_sp_td)
                            for fi in range(len(fwd_td)):
                                _ = diag.emit(
                                    fwd_td[fi][0], fwd_td[fi][1], fwd_td[fi][2]
                                )
                    for ci in range(len(td_confs)):
                        if td_confs[ci].trait_expr.is_valid():
                            var _sp_cf = diag.begin_spec_scope()
                            var ct_t = _eval_type_expr(
                                make_infer_hooks(),
                                cursor,
                                cf_ctx,
                                solver,
                                dm,
                                diag,
                                td_confs[ci].trait_expr,
                                td_scope,
                                allow_unqualified_struct_param=True,
                            )
                            var fwd_cf = List[Tuple[String, FileSpan, String]]()
                            if _type_contains_error(ct_t, dm):
                                for r_i in range(
                                    Int(_sp_cf), len(diag.spec_records)
                                ):
                                    if (
                                        not diag.is_record_discarded(
                                            diag.spec_records[r_i].id
                                        )
                                        and diag.spec_records[r_i].severity
                                        == DiagnosticSeverity.error
                                        and (
                                            diag.spec_records[r_i].code
                                            == "undeclared-identifier"
                                            or diag.spec_records[r_i].code
                                            == "closure-trait-composition"
                                            or diag.spec_records[r_i].code
                                            == "invalid-trait-composition"
                                            or diag.spec_records[r_i].code
                                            == "trait-composition-alias-conflict"
                                            or diag.spec_records[r_i].code
                                            == "param-unbound-member-alias"
                                        )
                                    ):
                                        fwd_cf.append(
                                            (
                                                diag.spec_records[r_i].code,
                                                diag.spec_records[r_i].span,
                                                diag.spec_records[r_i].message,
                                            )
                                        )
                            diag.end_spec_scope_rollback(_sp_cf)
                            for fi in range(len(fwd_cf)):
                                _ = diag.emit(
                                    fwd_cf[fi][0], fwd_cf[fi][1], fwd_cf[fi][2]
                                )
                    cursor.file_id = sv_td_fid
                    cursor.ast_idx = sv_td_ast
                    cursor.scope = sv_td_sc
                    cursor.enclosing_type_decl = sv_td_enc

    # Prepare field/alias/fn signatures on `type_decl` AND its `mojo_source` traits before trait conformance check
    if dm.arenas.decls.has_body(type_decl):
        var prep_body = dm.arenas.decls.get_body(type_decl).copy()
        var prep_mv = dm.arenas.decls.decl_ids_view(prep_body.child_decls)
        var prep_list = List[DeclId](capacity=len(prep_mv))
        for mi in range(len(prep_mv)):
            prep_list.append(prep_mv[mi])
        for mi in range(len(prep_list)):
            var md = prep_list[mi]
            var me = dm.arenas.decls.get_entry(md).copy()
            if (
                me.is_erroneous
                or me.source_kind != DeclOriginSource.mojo_source
            ):
                continue
            if me.kind == DeclKind.field_decl:
                _validate_field_type_annotation_bounds(
                    make_infer_hooks(), md, cursor, cf_ctx, solver, dm, diag
                )
            elif me.kind == DeclKind.alias_decl:
                _ = _synthesize_mojo_source_alias_decl(
                    make_infer_hooks(),
                    md,
                    TypeId.INVALID,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    me.span,
                )
    if dm.arenas.decls.has_signature(type_decl):
        var tr_q = List[DeclId]()
        var tr_seen = Set[DeclId]()
        var init_confs = dm.arenas.decls.conformance_specs_view(
            dm.arenas.decls.get_signature(type_decl).conformances
        )
        for ci in range(len(init_confs)):
            var tri = init_confs[ci].trait_ref
            if tri.is_valid() and Int(tri.raw) < Int(dm.arenas.traits.count()):
                var td = dm.arenas.traits.get(tri).decl
                if dm.arenas.decls.is_valid_id(td) and td not in tr_seen:
                    tr_seen.add(td)
                    tr_q.append(td)
        var tqi = 0
        while tqi < len(tr_q):
            var td = tr_q[tqi]
            tqi += 1
            var te = dm.arenas.decls.get_entry(td).copy()
            if te.source_kind != DeclOriginSource.mojo_source:
                continue
            if not dm.arenas.decls.has_body(td):
                try:
                    _ = dm.materialize_decl_body(diag, td, te.span)
                except:
                    pass
            if dm.arenas.decls.has_signature(td):
                var tconfs = dm.arenas.decls.conformance_specs_view(
                    dm.arenas.decls.get_signature(td).conformances
                )
                for tci in range(len(tconfs)):
                    var ptri = tconfs[tci].trait_ref
                    if ptri.is_valid() and Int(ptri.raw) < Int(
                        dm.arenas.traits.count()
                    ):
                        var ptd = dm.arenas.traits.get(ptri).decl
                        if (
                            dm.arenas.decls.is_valid_id(ptd)
                            and ptd not in tr_seen
                        ):
                            tr_seen.add(ptd)
                            tr_q.append(ptd)

    # Register & verify trait conformances using unified `FnWitnessMatcher`
    _ = register_struct_and_injected_conformances(
        dm, diag, solver.eval_ctx, solver.inliner, type_decl, entry.span
    )
    if (
        entry.kind == DeclKind.extension_decl
        and not dm.arenas.decls.get_entry(type_decl).is_erroneous
    ):
        # P1-10: Eagerly enforce MOCO-522 orphan rules and declared trait requirements
        # on module-level `__extension` declarations even when never referenced at a call site.
        var ext_tgt_decl = DeclId.INVALID
        if case .some(et_t) = dm.extension_target_type.find(type_decl):
            var et_c = pre_align_param(et_t, dm.arenas.types)
            if et_c.is_valid() and Int(et_c.raw) < Int(dm.arenas.types.count()):
                if case .meta_type(et_in) = dm.arenas.types.get(et_c).kind:
                    et_c = pre_align_param(et_in, dm.arenas.types)
            if et_c.is_valid() and Int(et_c.raw) < Int(dm.arenas.types.count()):
                if case .struct_type(et_sd, _) = dm.arenas.types.get(et_c).kind:
                    ext_tgt_decl = _unwrap_import_decl_for_param_inf(
                        dm, diag, solver, et_sd, entry.span
                    )
        if dm.arenas.decls.is_valid_id(
            ext_tgt_decl
        ) and dm.arenas.decls.has_signature(type_decl):
            var ext_cspecs_v = dm.arenas.decls.conformance_specs_view(
                dm.arenas.decls.get_signature(type_decl).conformances
            )
            var ext_tr_refs = List[TraitRefId](capacity=len(ext_cspecs_v))
            for eci in range(len(ext_cspecs_v)):
                if not ext_cspecs_v[eci].is_negated:
                    ext_tr_refs.append(ext_cspecs_v[eci].trait_ref)
            var ext_matcher = FnWitnessMatcher()
            for eci in range(len(ext_tr_refs)):
                var etr = ext_tr_refs[eci]
                if not etr.is_valid() or Int(etr.raw) >= Int(
                    dm.arenas.traits.count()
                ):
                    continue
                var et_tr_decl = unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(etr).decl
                )
                if not _is_extension_orphan_eligible(
                    dm, ext_tgt_decl, etr, type_decl
                ):
                    var tgt_nm_o = String(
                        dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(ext_tgt_decl).name_sym
                        )
                    )
                    var tr_nm_o = String(
                        dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(et_tr_decl).name_sym
                        )
                    ) if dm.arenas.decls.is_valid_id(et_tr_decl) else String(
                        "<trait>"
                    )
                    var did_orph = diag.emit(
                        "extension-orphan-conformance",
                        entry.span,
                        String(
                            "cannot implement foreign trait '",
                            tr_nm_o,
                            "' for foreign struct '",
                            tgt_nm_o,
                            "' in '__extension'",
                        ),
                    )
                    var t_cids_o = (
                        dm.arenas.conformances.conformances_for_target(
                            ext_tgt_decl
                        )
                    )
                    for tci_o in range(len(t_cids_o)):
                        var crec_o = dm.arenas.conformances.get(
                            t_cids_o[tci_o]
                        ).copy()
                        if (
                            crec_o.source_kind
                            == ConformanceSourceKind.extension_decl
                            and crec_o.source_decl == type_decl
                            and crec_o.spec.trait_ref == etr
                        ):
                            dm.arenas.conformances.mark_erroneous(
                                t_cids_o[tci_o], did_orph
                            )
                            dm.arenas.conformances.invalidate_cache()
                    continue
                if not dm.arenas.decls.is_valid_id(et_tr_decl):
                    continue
                comptime SKIP_EXT_TRAIT_BITS: UInt64 = (
                    StdSymbols.TRAIT_BIT_ANY_TYPE
                    | StdSymbols.TRAIT_BIT_DEINITABLE
                    | StdSymbols.TRAIT_BIT_MOVABLE
                    | StdSymbols.TRAIT_BIT_COPYABLE
                    | StdSymbols.TRAIT_BIT_IMPLICITLY_COPYABLE
                    | StdSymbols.TRAIT_BIT_REGISTER_PASSABLE
                    | StdSymbols.TRAIT_BIT_TRIVIAL_REGISTER_PASSABLE
                    | StdSymbols.TRAIT_BIT_UNKNOWN_DESTRUCTIBILITY
                )
                if dm.arenas.std_symbols.has_trait_bit(
                    et_tr_decl, SKIP_EXT_TRAIT_BITS
                ):
                    continue
                var ext_cid = dm.arenas.conformances.conformances_for_target(
                    ext_tgt_decl
                )
                var matched_cid_idx = -1
                for tci_e in range(len(ext_cid)):
                    var crec_e = dm.arenas.conformances.get(
                        ext_cid[tci_e]
                    ).copy()
                    if (
                        not crec_e.is_erroneous
                        and crec_e.source_kind
                        == ConformanceSourceKind.extension_decl
                        and crec_e.source_decl == type_decl
                        and crec_e.spec.trait_ref == etr
                    ):
                        matched_cid_idx = tci_e
                        break
                if matched_cid_idx < 0:
                    continue
                var cid_e = ext_cid[matched_cid_idx]
                if not dm.arenas.decls.has_body(
                    et_tr_decl
                ) and not dm.active_decls.contains(et_tr_decl):
                    try:
                        _ = dm.materialize_decl_body(
                            diag, et_tr_decl, entry.span
                        )
                    except:
                        pass
                if dm.arenas.decls.has_body(et_tr_decl):
                    var tch_e = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_body(et_tr_decl).child_decls
                    )
                    var tmems_e = List[DeclId](capacity=len(tch_e))
                    for ti_e in range(len(tch_e)):
                        tmems_e.append(tch_e[ti_e])
                    for ti_e in range(len(tmems_e)):
                        var tm_e = tmems_e[ti_e]
                        if not dm.arenas.decls.is_valid_id(tm_e):
                            continue
                        var tmk_e = dm.arenas.decls.get_entry(tm_e).kind
                        if (
                            tmk_e == DeclKind.fn_decl
                            or tmk_e == DeclKind.alias_decl
                        ):
                            _ = resolve_conformance_member(
                                ext_matcher,
                                dm,
                                diag,
                                solver.eval_ctx,
                                solver.m4,
                                cid_e,
                                tm_e,
                                use_site=entry.span,
                            )
                            if dm.arenas.conformances.get(cid_e).is_erroneous:
                                break
    if (
        entry.kind == DeclKind.struct_decl
        or entry.kind == DeclKind.enum_decl
        or entry.kind == DeclKind.union_decl
    ):
        _check_direct_value_field_cycle(type_decl, dm, diag, entry.span)
        var cids = dm.arenas.conformances.conformances_for_target(type_decl)
        var matcher = FnWitnessMatcher()
        var reported_copy_err_fields = Dict[DeclId, DiagId]()
        for ci in range(len(cids)):
            var rec = dm.arenas.conformances.get(cids[ci]).copy()
            if (
                rec.is_erroneous
                or rec.spec.is_negated
                or rec.source_kind == ConformanceSourceKind.compiler_injected
            ):
                continue
            var tr_id = rec.spec.trait_ref
            if tr_id.is_valid() and Int(tr_id.raw) < Int(
                dm.arenas.traits.count()
            ):
                var t_decl = unwrap_import_decl_fast(
                    dm, dm.arenas.traits.get(tr_id).decl
                )
                if (
                    dm.arenas.decls.is_valid_id(t_decl)
                    and dm.arenas.decls.get_entry(t_decl).source_kind
                    != DeclOriginSource.mojo_source
                ):
                    var t_k_mc = dm.arenas.std_symbols.kind_of_decl(t_decl)
                    if StdSymbols.is_copy_or_impcopy_kind(t_k_mc):
                        var copy_req_nm: StaticString = (
                            "ImplicitlyCopyable" if t_k_mc
                            == StdSymbolKind.implicitly_copyable else "Copyable"
                        )
                        if case .some(bad_cf_mc) = (
                            check_synthesized_copy_fields_conform(
                                type_decl,
                                copy_req_nm,
                                rec.spec.condition,
                                dm,
                                diag,
                                solver.eval_ctx,
                                entry.span,
                            )
                        ):
                            var f_sp_mc = dm.arenas.decls.get_entry(
                                bad_cf_mc[0]
                            ).span
                            var did_cf_mc: DiagId
                            if case .some(prev_cf_did) = (
                                reported_copy_err_fields.find(bad_cf_mc[0])
                            ):
                                did_cf_mc = prev_cf_did
                            else:
                                did_cf_mc = diag.emit(
                                    "missing-trait-requirement",
                                    f_sp_mc if f_sp_mc.file.is_valid() else entry.span,
                                    bad_cf_mc[1],
                                )
                                reported_copy_err_fields[
                                    bad_cf_mc[0]
                                ] = did_cf_mc
                            dm.arenas.conformances.mark_erroneous(
                                cids[ci], did_cf_mc
                            )
                            dm.arenas.conformances.invalidate_cache()
                        continue
                    elif t_k_mc == StdSymbolKind.movable:
                        if case .some(bad_mf_mc) = (
                            check_synthesized_move_fields_conform(
                                type_decl,
                                rec.spec.condition,
                                dm,
                                diag,
                                solver.eval_ctx,
                                entry.span,
                            )
                        ):
                            var f_sp_mf = dm.arenas.decls.get_entry(
                                bad_mf_mc[0]
                            ).span
                            var did_mf_mc = diag.emit(
                                "missing-trait-requirement",
                                f_sp_mf if f_sp_mf.file.is_valid() else entry.span,
                                bad_mf_mc[1],
                            )
                            dm.arenas.conformances.mark_erroneous(
                                cids[ci], did_mf_mc
                            )
                            dm.arenas.conformances.invalidate_cache()
                        continue
                if (
                    dm.arenas.decls.is_valid_id(t_decl)
                    and dm.arenas.decls.get_entry(t_decl).source_kind
                    == DeclOriginSource.mojo_source
                ):
                    if not dm.arenas.decls.has_body(t_decl):
                        try:
                            _ = dm.materialize_decl_body(
                                diag, t_decl, entry.span
                            )
                        except:
                            pass
                    if dm.arenas.decls.has_body(t_decl):
                        var tch = dm.arenas.decls.decl_ids_view(
                            dm.arenas.decls.get_body(t_decl).child_decls
                        )
                        var tmems = List[DeclId](capacity=len(tch))
                        var seen_tmems = Set[DeclId]()
                        for ti in range(len(tch)):
                            if tch[ti] not in seen_tmems:
                                seen_tmems.add(tch[ti])
                                tmems.append(tch[ti])
                        var anc_trs = (
                            dm.arenas.traits.snapshot_canonical_ancestors(tr_id)
                        )
                        for ati in range(len(anc_trs)):
                            var atr = anc_trs[ati]
                            if not atr.is_valid() or Int(atr.raw) >= Int(
                                dm.arenas.traits.count()
                            ):
                                continue
                            var atd = unwrap_import_decl_fast(
                                dm, dm.arenas.traits.get(atr).decl
                            )
                            if (
                                not dm.arenas.decls.is_valid_id(atd)
                                or dm.arenas.decls.get_entry(atd).source_kind
                                != DeclOriginSource.mojo_source
                            ):
                                continue
                            if not dm.arenas.decls.has_body(atd):
                                try:
                                    _ = dm.materialize_decl_body(
                                        diag, atd, entry.span
                                    )
                                except:
                                    pass
                            if dm.arenas.decls.has_body(atd):
                                var atch = dm.arenas.decls.decl_ids_view(
                                    dm.arenas.decls.get_body(atd).child_decls
                                )
                                for ti in range(len(atch)):
                                    if atch[ti] not in seen_tmems:
                                        seen_tmems.add(atch[ti])
                                        tmems.append(atch[ti])
                        var target_ty = TypeId.INVALID
                        if dm.arenas.decls.has_signature(rec.target_decl):
                            var ts = dm.arenas.decls.get_signature(
                                rec.target_decl
                            ).type_id
                            if case .some(ti) = _is_meta_type_val(dm, ts):
                                target_ty = ti
                            else:
                                target_ty = ts
                            target_ty = (
                                _normalize_enclosing_param_index_to_decl(
                                    target_ty, type_decl, dm
                                )
                            )
                        var impl_ms = ScopeId.INVALID
                        if dm.arenas.decls.has_signature(type_decl):
                            impl_ms = dm.arenas.decls.get_signature(
                                type_decl
                            ).members_scope
                        for ti in range(len(tmems)):
                            var tm = tmems[ti]
                            if not dm.arenas.decls.is_valid_id(tm):
                                continue
                            var tm_kind = dm.arenas.decls.get_entry(tm).kind
                            if tm_kind == DeclKind.alias_decl:
                                var tm_src = dm.arenas.decls.get_entry(
                                    tm
                                ).source_kind
                                if tm_src == DeclOriginSource.mojo_source:
                                    if not dm.arenas.decls.has_signature(tm):
                                        try:
                                            _ = solver.materialize_decl_sig(
                                                dm, diag, tm, entry.span
                                            )
                                        except:
                                            pass
                                    var tm_sym_a = dm.arenas.decls.get_entry(
                                        tm
                                    ).name_sym
                                    if impl_ms.is_valid():
                                        var ia_hits = (
                                            dm.arenas.scopes.lookup_local(
                                                impl_ms, tm_sym_a
                                            )
                                        )
                                        for iai in range(len(ia_hits)):
                                            var iad = ia_hits[iai]
                                            if dm.arenas.decls.is_valid_id(
                                                iad
                                            ) and not dm.arenas.decls.has_signature(
                                                iad
                                            ):
                                                try:
                                                    _ = solver.materialize_decl_sig(
                                                        dm,
                                                        diag,
                                                        iad,
                                                        entry.span,
                                                    )
                                                except:
                                                    pass
                                    _ = resolve_conformance_member(
                                        matcher,
                                        dm,
                                        diag,
                                        solver.eval_ctx,
                                        solver.m4,
                                        cids[ci],
                                        tm,
                                        use_site=entry.span,
                                    )
                                    if dm.arenas.conformances.get(
                                        cids[ci]
                                    ).is_erroneous:
                                        break
                                continue
                            if tm_kind == DeclKind.fn_decl:
                                var skip_self_overload = False
                                if dm.arenas.decls.has_signature(t_decl):
                                    var t_ms = dm.arenas.decls.get_signature(
                                        t_decl
                                    ).members_scope
                                    if t_ms.is_valid():
                                        var tm_sym0 = dm.arenas.decls.get_entry(
                                            tm
                                        ).name_sym
                                        var ovs = dm.arenas.scopes.lookup_local(
                                            t_ms, tm_sym0
                                        )
                                        if len(ovs) >= 2:
                                            var ov_nm0 = (
                                                dm.arenas.interner.resolve_ref(
                                                    tm_sym0
                                                )
                                            )
                                            var tm_has_default_body = (
                                                dm.arenas.decls.get_entry(
                                                    t_decl
                                                ).source_kind
                                                != DeclOriginSource.mojo_source
                                                or ov_nm0 == "__init__"
                                                or ov_nm0 == "__copyinit__"
                                                or ov_nm0 == "__moveinit__"
                                                or ov_nm0 == "__del__"
                                                or ov_nm0 == "__eq__"
                                                or ov_nm0 == "__ne__"
                                            )
                                            if not tm_has_default_body:
                                                if case .some(oref) = (
                                                    dm.decl_ast_ref.find(tm)
                                                ):
                                                    if dm.files.has_file(
                                                        oref[0]
                                                    ):
                                                        var oai = (
                                                            dm.files.entries[
                                                                Int(oref[0].raw)
                                                            ].ast_idx
                                                        )
                                                        if (
                                                            oai != 0xFFFF_FFFF
                                                            and Int(oai)
                                                            < len(dm.files.asts)
                                                        ):
                                                            if case .def_decl(
                                                                oddi
                                                            ) = (
                                                                dm.files.asts[
                                                                    Int(oai)
                                                                ]
                                                                .get_stmt(
                                                                    oref[1]
                                                                )
                                                                .kind
                                                            ):
                                                                var odd = dm.files.asts[
                                                                    Int(oai)
                                                                ].get_def_decl(
                                                                    oddi
                                                                )
                                                                var ob_v = dm.files.asts[
                                                                    Int(oai)
                                                                ].view_stmt_ids(
                                                                    odd.body
                                                                )
                                                                var start_bi = 0
                                                                if (
                                                                    len(ob_v)
                                                                    >= 2
                                                                ):
                                                                    if case .expr_stmt(
                                                                        doc_e
                                                                    ) = (
                                                                        dm.files.asts[
                                                                            Int(
                                                                                oai
                                                                            )
                                                                        ]
                                                                        .get_stmt(
                                                                            ob_v[
                                                                                0
                                                                            ]
                                                                        )
                                                                        .kind
                                                                    ):
                                                                        var doc_u = dm.files.asts[
                                                                            Int(
                                                                                oai
                                                                            )
                                                                        ].unwrap_parens(
                                                                            doc_e
                                                                        )
                                                                        if (
                                                                            doc_u.is_valid()
                                                                        ):
                                                                            if case .string_lit(
                                                                                _,
                                                                                _,
                                                                            ) = (
                                                                                dm.files.asts[
                                                                                    Int(
                                                                                        oai
                                                                                    )
                                                                                ]
                                                                                .get_expr(
                                                                                    doc_u
                                                                                )
                                                                                .kind
                                                                            ):
                                                                                start_bi = 1
                                                                var rem_n = (
                                                                    len(ob_v)
                                                                    - start_bi
                                                                )
                                                                if rem_n > 1:
                                                                    tm_has_default_body = (
                                                                        True
                                                                    )
                                                                elif rem_n == 1:
                                                                    var bsk = (
                                                                        dm.files.asts[
                                                                            Int(
                                                                                oai
                                                                            )
                                                                        ]
                                                                        .get_stmt(
                                                                            ob_v[
                                                                                start_bi
                                                                            ]
                                                                        )
                                                                        .kind
                                                                    )
                                                                    var is_abstract_body = (
                                                                        False
                                                                    )
                                                                    match bsk:
                                                                        case .expr_stmt(
                                                                            be
                                                                        ):
                                                                            var beu = dm.files.asts[
                                                                                Int(
                                                                                    oai
                                                                                )
                                                                            ].unwrap_parens(
                                                                                be
                                                                            )
                                                                            if (
                                                                                beu.is_valid()
                                                                            ):
                                                                                match dm.files.asts[
                                                                                    Int(
                                                                                        oai
                                                                                    )
                                                                                ].get_expr(
                                                                                    beu
                                                                                ).kind:
                                                                                    case (
                                                                                        .ellipsis_lit()
                                                                                        | .string_lit(
                                                                                            _,
                                                                                            _,
                                                                                        )
                                                                                    ):
                                                                                        is_abstract_body = True
                                                                                    case _:
                                                                                        pass
                                                                        case (
                                                                            .pass_stmt()
                                                                            | .ellipsis_stmt()
                                                                        ):
                                                                            is_abstract_body = True
                                                                        case _:
                                                                            pass
                                                                    if (
                                                                        not is_abstract_body
                                                                    ):
                                                                        tm_has_default_body = (
                                                                            True
                                                                        )
                                            if tm_has_default_body:
                                                if (
                                                    dm.arenas.decls.get_entry(
                                                        t_decl
                                                    ).source_kind
                                                    == DeclOriginSource.mojo_source
                                                    and ov_nm0 != "__init__"
                                                    and ov_nm0 != "__copyinit__"
                                                    and ov_nm0 != "__moveinit__"
                                                    and ov_nm0 != "__del__"
                                                    and ov_nm0 != "__eq__"
                                                    and ov_nm0 != "__ne__"
                                                ):
                                                    skip_self_overload = True
                                                elif impl_ms.is_valid():
                                                    var ih0 = dm.arenas.scopes.lookup_local(
                                                        impl_ms, tm_sym0
                                                    )
                                                    if len(ih0) == 0:
                                                        skip_self_overload = (
                                                            True
                                                        )
                                                else:
                                                    skip_self_overload = True
                                if skip_self_overload:
                                    continue
                                if impl_ms.is_valid() and target_ty.is_valid():
                                    var tm_sym = dm.arenas.decls.get_entry(
                                        tm
                                    ).name_sym
                                    var ihits = dm.arenas.scopes.lookup_local(
                                        impl_ms, tm_sym
                                    )
                                    var any_witness_ok = False
                                    for ihi in range(len(ihits)):
                                        var ih = (
                                            _unwrap_import_decl_for_param_inf(
                                                dm,
                                                diag,
                                                solver,
                                                ihits[ihi],
                                                entry.span,
                                            )
                                        )
                                        if (
                                            dm.arenas.decls.is_valid_id(ih)
                                            and dm.arenas.decls.get_entry(
                                                ih
                                            ).kind
                                            == DeclKind.fn_decl
                                        ):
                                            var ov_v = matcher.match_fn_witness(
                                                ih,
                                                tm,
                                                target_ty,
                                                tr_id,
                                                solver.eval_ctx,
                                                dm,
                                                diag,
                                                solver.m4,
                                                entry.span,
                                            )
                                            if (
                                                ov_v[0]
                                                == FnWitnessMatchVerdict.matched
                                                or ov_v[0]
                                                == FnWitnessMatchVerdict.inconclusive
                                            ):
                                                any_witness_ok = True
                                    if not any_witness_ok:
                                        var alias_witness_ok = False
                                        for ihi in range(len(ihits)):
                                            var ih = _unwrap_import_decl_for_param_inf(
                                                dm,
                                                diag,
                                                solver,
                                                ihits[ihi],
                                                entry.span,
                                            )
                                            if not (
                                                dm.arenas.decls.is_valid_id(ih)
                                                and dm.arenas.decls.get_entry(
                                                    ih
                                                ).kind
                                                == DeclKind.fn_decl
                                                and dm.arenas.decls.has_signature(
                                                    ih
                                                )
                                                and dm.arenas.decls.has_signature(
                                                    tm
                                                )
                                            ):
                                                continue
                                            var iu = _unpack_fn_or_generator_sig(
                                                dm.arenas.types,
                                                dm.arenas.decls.get_signature(
                                                    ih
                                                ).type_id,
                                            )
                                            var tu = _unpack_fn_or_generator_sig(
                                                dm.arenas.types,
                                                dm.arenas.decls.get_signature(
                                                    tm
                                                ).type_id,
                                            )
                                            if iu and tu:
                                                var iuv = iu.value()
                                                var tuv = tu.value()
                                                var imeta = (
                                                    dm.arenas.types.fn_metadata(
                                                        iuv[3]
                                                    )
                                                )
                                                var tmeta = (
                                                    dm.arenas.types.fn_metadata(
                                                        tuv[3]
                                                    )
                                                )
                                                if (
                                                    imeta.is_raising
                                                    and not tmeta.is_raising
                                                ):
                                                    continue
                                                var ia = _snapshot_fn_params(
                                                    dm.arenas.types, iuv[1]
                                                )
                                                var ta = _snapshot_fn_params(
                                                    dm.arenas.types, tuv[1]
                                                )
                                                if len(ia) != len(ta):
                                                    continue
                                                var tm_parent_d = (
                                                    dm.arenas.decls.get_entry(
                                                        tm
                                                    ).parent_decl
                                                )
                                                var tm_fid = FileId.INVALID
                                                var tm_ast_idx: UInt32 = (
                                                    0xFFFF_FFFF
                                                )
                                                var tm_ast_args = List[
                                                    AstParamSpec
                                                ]()
                                                var tm_ast_ret = ExprId.INVALID
                                                if (
                                                    dm.arenas.decls.get_entry(
                                                        tm
                                                    ).source_kind
                                                    == DeclOriginSource.mojo_source
                                                ):
                                                    if case .some(tm_ref) = (
                                                        dm.decl_ast_ref.find(tm)
                                                    ):
                                                        var tf = tm_ref[0]
                                                        var ts = tm_ref[1]
                                                        if dm.files.has_file(
                                                            tf
                                                        ):
                                                            var tai = dm.files.entries[
                                                                Int(tf.raw)
                                                            ].ast_idx
                                                            if tai != 0xFFFF_FFFF and Int(
                                                                tai
                                                            ) < len(
                                                                dm.files.asts
                                                            ):
                                                                if case .def_decl(
                                                                    tm_dd_i
                                                                ) = (
                                                                    dm.files.asts[
                                                                        Int(tai)
                                                                    ]
                                                                    .get_stmt(
                                                                        ts
                                                                    )
                                                                    .kind
                                                                ):
                                                                    var tm_dd = dm.files.asts[
                                                                        Int(tai)
                                                                    ].get_def_decl(
                                                                        tm_dd_i
                                                                    )
                                                                    tm_fid = tf
                                                                    tm_ast_idx = (
                                                                        tai
                                                                    )
                                                                    tm_ast_ret = (
                                                                        tm_dd.sig.return_type
                                                                    )
                                                                    var tm_av = dm.files.asts[
                                                                        Int(tai)
                                                                    ].view_params(
                                                                        tm_dd.sig.args
                                                                    )
                                                                    for (
                                                                        tmi
                                                                    ) in range(
                                                                        len(
                                                                            tm_av
                                                                        )
                                                                    ):
                                                                        tm_ast_args.append(
                                                                            tm_av[
                                                                                tmi
                                                                            ]
                                                                        )
                                                                    var tuv_ret_c = pre_align_param(
                                                                        tuv[2],
                                                                        dm.arenas.types,
                                                                    )
                                                                    var tr_is_none = (
                                                                        not tuv_ret_c.is_valid()
                                                                        or tuv_ret_c
                                                                        == dm.arenas.types.none_type()
                                                                    )
                                                                    if not tr_is_none and Int(
                                                                        tuv_ret_c.raw
                                                                    ) < Int(
                                                                        dm.arenas.types.count()
                                                                    ):
                                                                        if case .none_type() = dm.arenas.types.get(
                                                                            tuv_ret_c
                                                                        ).kind:
                                                                            tr_is_none = True
                                                                    if (
                                                                        not tm_ast_ret.is_valid()
                                                                        and not tr_is_none
                                                                    ):
                                                                        if tmeta.named_out_arg_idx >= 0 and Int(
                                                                            tmeta.named_out_arg_idx
                                                                        ) < len(
                                                                            tm_ast_args
                                                                        ):
                                                                            tm_ast_ret = tm_ast_args[
                                                                                Int(
                                                                                    tmeta.named_out_arg_idx
                                                                                )
                                                                            ].type_expr
                                                                        else:
                                                                            for tmi_o in range(
                                                                                len(
                                                                                    tm_ast_args
                                                                                )
                                                                            ):
                                                                                if (
                                                                                    tm_ast_args[
                                                                                        tmi_o
                                                                                    ].convention
                                                                                    == AstArgConvention.out
                                                                                    and tm_ast_args[
                                                                                        tmi_o
                                                                                    ].name_sym
                                                                                    != StringInterner.SYM_SELF
                                                                                ):
                                                                                    tm_ast_ret = tm_ast_args[
                                                                                        tmi_o
                                                                                    ].type_expr
                                                                                    break
                                                var sig_ok = True
                                                for k in range(len(ia)):
                                                    if (
                                                        ia[k].convention
                                                        != ta[k].convention
                                                    ):
                                                        sig_ok = False
                                                        break
                                                    var iat_k = (
                                                        _norm_witness_sig_type(
                                                            ia[k].type_id,
                                                            target_ty,
                                                            type_decl,
                                                            DeclId.INVALID,
                                                            DeclId.INVALID,
                                                            solver,
                                                            dm,
                                                            diag,
                                                            entry.span,
                                                        )
                                                    )
                                                    var tat_k = (
                                                        _norm_witness_sig_type(
                                                            ta[k].type_id,
                                                            target_ty,
                                                            type_decl,
                                                            t_decl,
                                                            tm_parent_d,
                                                            solver,
                                                            dm,
                                                            diag,
                                                            entry.span,
                                                        )
                                                    )
                                                    var assoc_like = _witness_type_is_assoc_or_ellipsis_pair(
                                                        dm, iat_k, tat_k
                                                    )
                                                    var ev_tat_opt: Optional[
                                                        TypeId
                                                    ] = None
                                                    if (
                                                        tm_ast_idx
                                                        != 0xFFFF_FFFF
                                                        and len(tm_ast_args) > 0
                                                    ):
                                                        var matched_tm_te = (
                                                            ExprId.INVALID
                                                        )
                                                        if (
                                                            k < len(tm_ast_args)
                                                            and tm_ast_args[
                                                                k
                                                            ].name_sym
                                                            == ta[k].name_sym
                                                        ):
                                                            matched_tm_te = (
                                                                tm_ast_args[
                                                                    k
                                                                ].type_expr
                                                            )
                                                        elif (
                                                            ta[k].name_sym != 0
                                                        ):
                                                            for tmi in range(
                                                                len(tm_ast_args)
                                                            ):
                                                                if (
                                                                    tm_ast_args[
                                                                        tmi
                                                                    ].name_sym
                                                                    == ta[
                                                                        k
                                                                    ].name_sym
                                                                ):
                                                                    matched_tm_te = tm_ast_args[
                                                                        tmi
                                                                    ].type_expr
                                                                    break
                                                        elif k < len(
                                                            tm_ast_args
                                                        ):
                                                            matched_tm_te = (
                                                                tm_ast_args[
                                                                    k
                                                                ].type_expr
                                                            )
                                                        if (
                                                            matched_tm_te.is_valid()
                                                        ):
                                                            ev_tat_opt = _eval_trait_assoc_type_for_impl(
                                                                make_infer_hooks(),
                                                                tm,
                                                                tm_fid,
                                                                tm_ast_idx,
                                                                matched_tm_te,
                                                                t_decl,
                                                                tm_parent_d,
                                                                type_decl,
                                                                impl_ms,
                                                                target_ty,
                                                                tat_k,
                                                                cursor,
                                                                cf_ctx,
                                                                solver,
                                                                dm,
                                                                diag,
                                                                entry.span,
                                                            )
                                                    if case .some(
                                                        ev_tat_k
                                                    ) = ev_tat_opt:
                                                        if not _witness_types_compatible(
                                                            iat_k,
                                                            ev_tat_k,
                                                            type_decl,
                                                            solver,
                                                            dm,
                                                            diag,
                                                        ):
                                                            sig_ok = False
                                                            break
                                                    elif not (
                                                        assoc_like
                                                        or _witness_types_compatible(
                                                            iat_k,
                                                            tat_k,
                                                            type_decl,
                                                            solver,
                                                            dm,
                                                            diag,
                                                        )
                                                    ):
                                                        sig_ok = False
                                                        break
                                                if not sig_ok:
                                                    continue
                                                var ir = _norm_witness_sig_type(
                                                    iuv[2],
                                                    target_ty,
                                                    type_decl,
                                                    DeclId.INVALID,
                                                    DeclId.INVALID,
                                                    solver,
                                                    dm,
                                                    diag,
                                                    entry.span,
                                                )
                                                var tr = _norm_witness_sig_type(
                                                    tuv[2],
                                                    target_ty,
                                                    type_decl,
                                                    t_decl,
                                                    tm_parent_d,
                                                    solver,
                                                    dm,
                                                    diag,
                                                    entry.span,
                                                )
                                                var ev_tr_opt: Optional[
                                                    TypeId
                                                ] = None
                                                if (
                                                    tm_ast_idx != 0xFFFF_FFFF
                                                    and tm_ast_ret.is_valid()
                                                ):
                                                    ev_tr_opt = _eval_trait_assoc_type_for_impl(
                                                        make_infer_hooks(),
                                                        tm,
                                                        tm_fid,
                                                        tm_ast_idx,
                                                        tm_ast_ret,
                                                        t_decl,
                                                        tm_parent_d,
                                                        type_decl,
                                                        impl_ms,
                                                        target_ty,
                                                        tr,
                                                        cursor,
                                                        cf_ctx,
                                                        solver,
                                                        dm,
                                                        diag,
                                                        entry.span,
                                                    )
                                                var ret_witness_ok = _witness_types_compatible(
                                                    ir,
                                                    ev_tr_opt.value() if ev_tr_opt else tr,
                                                    type_decl,
                                                    solver,
                                                    dm,
                                                    diag,
                                                )
                                                if ret_witness_ok:
                                                    alias_witness_ok = True
                                                    break
                                        if alias_witness_ok:
                                            continue
                                _ = resolve_conformance_member(
                                    matcher,
                                    dm,
                                    diag,
                                    solver.eval_ctx,
                                    solver.m4,
                                    cids[ci],
                                    tm,
                                    use_site=entry.span,
                                )
                                if dm.arenas.conformances.get(
                                    cids[ci]
                                ).is_erroneous:
                                    break

    if dm.arenas.decls.has_body(type_decl):
        var tbody = dm.arenas.decls.get_body(type_decl).copy()
        var mv = dm.arenas.decls.decl_ids_view(tbody.child_decls)
        var members = List[DeclId](capacity=len(mv))
        for mi in range(len(mv)):
            members.append(mv[mi])
        for mi in range(len(members)):
            var md = members[mi]
            var me = dm.arenas.decls.get_entry(md).copy()
            if (
                me.is_erroneous
                or me.source_kind != DeclOriginSource.mojo_source
            ):
                continue
            if me.kind == DeclKind.field_decl:
                if not dm.arenas.decls.has_signature(md):
                    try:
                        _ = solver.materialize_decl_sig(dm, diag, md, me.span)
                    except:
                        pass
                if dm.arenas.decls.has_signature(md):
                    var ftid = dm.arenas.decls.get_signature(md).type_id
                    if ftid.is_valid():
                        _ = check_existential_usage(
                            dm, diag, ftid, "struct field", me.span
                        )
                        if not _type_contains_error_cached(ftid, dm, solver):
                            var f_bnd = check_type_param_bounds_deep(
                                ftid,
                                solver,
                                dm,
                                diag,
                                me.span,
                                enc_decl=DeclId.INVALID,
                                enc_type=type_decl,
                            )
                            if not f_bnd[0]:
                                var f_fid_e = FileId.INVALID
                                var f_ai_e = UInt32(0xFFFF_FFFF)
                                var f_te_e = ExprId.INVALID
                                if case .some(f_aref) = dm.decl_ast_ref.find(
                                    md
                                ):
                                    f_fid_e = f_aref[0]
                                    var f_sid = f_aref[1]
                                    if dm.files.has_file(f_fid_e):
                                        f_ai_e = dm.files.entries[
                                            Int(f_fid_e.raw)
                                        ].ast_idx
                                        if f_ai_e != 0xFFFF_FFFF and Int(
                                            f_ai_e
                                        ) < len(dm.files.asts):
                                            if case .var_decl(
                                                _, _, f_type_ann, _, _
                                            ) = (
                                                dm.files.asts[Int(f_ai_e)]
                                                .get_stmt(f_sid)
                                                .kind
                                            ):
                                                f_te_e = f_type_ann
                                var f_bnd_code = (
                                    "type-mismatch" if f_bnd[2]
                                    == CandidateFailKind.arg_type_mismatch else "trait-not-implemented"
                                )
                                _emit_or_dedup_bound_err_via_alias_ast(
                                    f_fid_e,
                                    f_ai_e,
                                    f_te_e,
                                    me.scope,
                                    f_bnd[1],
                                    me.span,
                                    cursor,
                                    cf_ctx,
                                    solver,
                                    dm,
                                    diag,
                                    fallback_code=f_bnd_code,
                                )
            elif me.kind == DeclKind.alias_decl:
                _ = _synthesize_mojo_source_alias_decl(
                    make_infer_hooks(),
                    md,
                    TypeId.INVALID,
                    cursor,
                    cf_ctx,
                    solver,
                    dm,
                    diag,
                    me.span,
                )
                _check_mojo_source_alias_decl_type_ann(
                    md, cursor, cf_ctx, solver, dm, diag
                )
                if entry.kind != DeclKind.trait_decl:
                    _validate_module_concrete_comptime_decl(
                        md,
                        cursor,
                        cf_ctx,
                        solver,
                        dm,
                        diag,
                        enc_type_decl=type_decl,
                    )
            elif me.kind == DeclKind.fn_decl:
                check_decl_body(md, cursor, cf_ctx, solver, dm, diag)
            elif (
                me.kind == DeclKind.struct_decl
                or me.kind == DeclKind.enum_decl
                or me.kind == DeclKind.union_decl
                or me.kind == DeclKind.trait_decl
                or me.kind == DeclKind.extension_decl
            ):
                _check_type_decl_phase3(md, cursor, cf_ctx, solver, dm, diag)

    cursor.active_decl_checks.discard(type_decl)


def _ast_expr_has_mlir_magic_m(
    ast: FileAstArena, dm: DeclMaterializer, root: ExprId
) -> Bool:
    var stack: List[ExprId] = [root]
    var steps = 0
    while len(stack) > 0 and steps < 256:
        steps += 1
        var cur = stack.pop()
        if not cur.is_valid():
            continue
        match ast.get_expr(cur).kind:
            case .decl_ref(dsym, _):
                if dm.arenas.interner.resolve_ref(dsym).startswith("__mlir_"):
                    return True
            case .paren(inner) | .unary_op(_, inner):
                stack.append(inner)
            case .attr_ref(b, _, _):
                stack.append(b)
            case .binary_op(_, l, r):
                stack.append(l)
                stack.append(r)
            case .call(c, a_sp) | .subscript(c, a_sp):
                stack.append(c)
                var av = ast.view_call_args(a_sp)
                for i in range(len(av)):
                    stack.append(av[i].value)
            case .if_else(t, cond, e):
                stack.append(t)
                stack.append(cond)
                stack.append(e)
            case _:
                pass
    return False


def _validate_module_concrete_comptime_decl(
    ad: DeclId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    enc_type_decl: DeclId = DeclId.INVALID,
):
    """Validates non-parametric concrete module-scope `comptime` initializers
    (catching out-of-range `reflect[T].field[99]`, raising calls like
    `comptime S = Int("hello")`, and invalid `.member` like `Box[.bogus]`)."""
    if not dm.arenas.decls.is_valid_id(ad) or ad in cursor.failed_alias_decls:
        return
    var entry = dm.arenas.decls.get_entry(ad).copy()
    if entry.is_erroneous or entry.source_kind != DeclOriginSource.mojo_source:
        return
    var ref_opt = dm.decl_ast_ref.find(ad)
    if not ref_opt:
        return
    var fid = ref_opt.value()[0]
    var sid = ref_opt.value()[1]
    if not dm.files.has_file(fid):
        return
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return
    var sk = dm.files.asts[Int(ast_idx)].get_stmt(sid).kind
    if case .comptime_decl(cd_idx) = sk:
        var cd = dm.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
        if not cd.params.is_empty() or not cd.init_expr.is_valid():
            return
        if dm.is_std_package_decl(ad) and _ast_expr_has_mlir_magic_m(
            dm.files.asts[Int(ast_idx)], dm, cd.init_expr
        ):
            return
        var iu = dm.files.asts[Int(ast_idx)].unwrap_parens(cd.init_expr)
        if not iu.is_valid():
            return
        var should_validate = False
        var iu_k = dm.files.asts[Int(ast_idx)].get_expr(iu).kind
        match iu_k:
            case .call(_, _) | .attr_ref(_, _, _):
                should_validate = True
            case .subscript(sub_b_m, sub_a_m):
                # Skip simple already-resolved type-alias chains (`comptime U_k = Pair[U_{k-1}, U_{k-1}]`)
                # so `N=511` DAG scaling stays O(N) (<50ms/<100ms), while still validating
                # `reflect[Pair].field[99]`, `Box[.bogus]`, literals, and calls inside `[...]`.
                var all_plain_refs = dm.arenas.decls.has_signature(ad)
                if all_plain_refs:
                    var sbu_m = dm.files.asts[Int(ast_idx)].unwrap_parens(
                        sub_b_m
                    )
                    if sbu_m.is_valid():
                        var sbu_k = (
                            dm.files.asts[Int(ast_idx)].get_expr(sbu_m).kind
                        )
                        if case .decl_ref(_, _) = sbu_k:
                            pass
                        else:
                            all_plain_refs = False
                    else:
                        all_plain_refs = False
                if all_plain_refs:
                    var av_m = dm.files.asts[Int(ast_idx)].view_call_args(
                        sub_a_m
                    )
                    for ami in range(len(av_m)):
                        var au_m = dm.files.asts[Int(ast_idx)].unwrap_parens(
                            av_m[ami].value
                        )
                        if au_m.is_valid():
                            var au_k = (
                                dm.files.asts[Int(ast_idx)].get_expr(au_m).kind
                            )
                            if case .decl_ref(_, _) = au_k:
                                pass
                            else:
                                all_plain_refs = False
                                break
                        else:
                            all_plain_refs = False
                            break
                if not all_plain_refs:
                    should_validate = True
            case _:
                pass
        if not should_validate:
            return
        var saved_fid = cursor.file_id
        var saved_ast = cursor.ast_idx
        var saved_scope = cursor.scope
        var saved_enc = cursor.enclosing_decl
        var saved_enc_type = cursor.enclosing_type_decl
        var saved_ct = cursor.in_comptime_context
        var saved_rt = cursor.has_runtime_builder
        cursor.file_id = fid
        cursor.ast_idx = ast_idx
        cursor.scope = entry.scope
        cursor.enclosing_decl = ad
        cursor.enclosing_type_decl = enc_type_decl
        cursor.in_comptime_context = True
        cursor.has_runtime_builder = False

        var is_struct_member_ct = enc_type_decl.is_valid()
        var _sp_sd = diag.begin_spec_scope()
        var s_tok = solver.begin_trial(diag)
        var sav = synthesize(cursor, cf_ctx, solver, dm, diag, cd.init_expr)
        var emitted_did = DiagId.INVALID
        var fwd_alias_err = Optional[Tuple[String, FileSpan, String]](None)
        if not is_struct_member_ct:
            if case .error_val(_) = sav:
                var sdi = Int(_sp_sd)
                while sdi < len(diag.spec_records):
                    if (
                        not diag.is_record_discarded(diag.spec_records[sdi].id)
                        and diag.spec_records[sdi].severity
                        == DiagnosticSeverity.error
                    ):
                        var scode = diag.spec_records[sdi].code
                        if (
                            scode == "reflect-missing-field"
                            or scode == "undefined-member"
                            or scode == "inferred-member-no-context"
                            or scode == "invalid-param-value"
                            or scode == "where-violated"
                            or scode == "unsatisfied-where"
                            or scode == "type-mismatch"
                            or scode == "trait-not-implemented"
                        ):
                            fwd_alias_err = (
                                scode,
                                diag.spec_records[sdi].span,
                                diag.spec_records[sdi].message,
                            )
                            break
                    sdi += 1
        var emit_raising_ct_err = False
        if not fwd_alias_err:
            var is_err_sav = False
            if case .error_val(_) = sav:
                is_err_sav = True
            if not is_err_sav and not dm.is_std_package_decl(ad):
                var ckey = p3_expr_key(fid, iu)
                var ci_opt = cursor.typed_info.call_info.find(ckey)
                if not ci_opt and iu != cd.init_expr:
                    ci_opt = cursor.typed_info.call_info.find(
                        p3_expr_key(fid, cd.init_expr)
                    )
                if case .some(ci_m) = ci_opt:
                    var is_never_err = False
                    if ci_m.error_type.is_valid():
                        var ec_m = pre_align_param(
                            ci_m.error_type, dm.arenas.types
                        )
                        if ec_m.is_valid() and Int(ec_m.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .never_type() = dm.arenas.types.get(
                                ec_m
                            ).kind:
                                is_never_err = True
                            elif case .struct_type(esd_r, _) = (
                                dm.arenas.types.get(ec_m).kind
                            ):
                                var esdu = _unwrap_import_decl_for_param_inf(
                                    dm, diag, solver, esd_r, entry.span
                                )
                                if dm.arenas.std_symbols.is_kind(
                                    esdu, StdSymbolKind.never
                                ):
                                    is_never_err = True
                    if ci_m.is_raising and not is_never_err:
                        emit_raising_ct_err = True
        solver.rollback_trial(s_tok, diag)
        diag.end_spec_scope_rollback(_sp_sd)
        if case .some(fe) = fwd_alias_err:
            emitted_did = diag.emit(fe[0], fe[1], fe[2])
        elif emit_raising_ct_err:
            emitted_did = diag.emit(
                "comptime-raising-call",
                dm.files.asts[Int(ast_idx)].get_expr(cd.init_expr).span,
                "cannot call raising function in comptime initializer",
            )
        if emitted_did.is_valid():
            cursor.failed_alias_decls[ad] = emitted_did
            solver.m4.decl_poisoned[ad] = emitted_did

        cursor.file_id = saved_fid
        cursor.ast_idx = saved_ast
        cursor.scope = saved_scope
        cursor.enclosing_decl = saved_enc
        cursor.enclosing_type_decl = saved_enc_type
        cursor.in_comptime_context = saved_ct
        cursor.has_runtime_builder = saved_rt


@inline(.never)
def _resolve_lsp_type_expr_decl(
    fid: FileId,
    ast: FileAstArena,
    expr_id: ExprId,
    scope: ScopeId,
    dm: DeclMaterializer,
    mut typed_info: FileTypedInfo,
    depth: Int = 0,
) -> DeclId:
    """Resolve an AST type expression in `scope` and record `type_expr_decls` / `attr_ref_decls`.
    """
    if (
        depth > 8
        or not expr_id.is_valid()
        or Int(expr_id.raw) >= len(ast.exprs)
    ):
        return DeclId.INVALID
    var u = ast.unwrap_parens(expr_id)
    if not u.is_valid():
        return DeclId.INVALID
    var out = DeclId.INVALID
    match ast.get_expr(u).kind:
        case .decl_ref(sym, _):
            if sym != 0:
                var hits = dm.arenas.scopes.lookup_lexical(scope, sym)
                if len(hits) == 0 and dm._prelude_scope.is_valid():
                    hits = dm.arenas.scopes.lookup_local(dm._prelude_scope, sym)
                if len(hits) > 0:
                    out = unwrap_import_decl_fast(dm, hits[0])
        case .subscript(base, args_sp):
            out = _resolve_lsp_type_expr_decl(
                fid, ast, base, scope, dm, typed_info, depth + 1
            )
            var av = ast.view_call_args(args_sp)
            for ai in range(len(av)):
                _ = _resolve_lsp_type_expr_decl(
                    fid, ast, av[ai].value, scope, dm, typed_info, depth + 1
                )
        case .attr_ref(base, msym, _):
            var bd = _resolve_lsp_type_expr_decl(
                fid, ast, base, scope, dm, typed_info, depth + 1
            )
            if (
                bd.is_valid()
                and msym != 0
                and dm.arenas.decls.is_valid_id(bd)
                and dm.arenas.decls.has_signature(bd)
            ):
                var msc = dm.arenas.decls.get_signature(bd).members_scope
                if msc.is_valid():
                    var mhits = dm.arenas.scopes.lookup_local(msc, msym)
                    if len(mhits) > 0:
                        out = unwrap_import_decl_fast(dm, mhits[0])
                        if out.is_valid():
                            typed_info.attr_ref_decls[p3_expr_key(fid, u)] = out
        case _:
            pass
    if out.is_valid():
        typed_info.type_expr_decls[p3_expr_key(fid, expr_id)] = out
        if u != expr_id:
            typed_info.type_expr_decls[p3_expr_key(fid, u)] = out
    return out


@inline(.never)
def _populate_sig_type_decls_for_stmts(
    fid: FileId,
    ast: FileAstArena,
    stmts_span: SliceSpan,
    scope: ScopeId,
    dm: DeclMaterializer,
    mut typed_info: FileTypedInfo,
    depth: Int = 0,
):
    """Walk top-level and member declaration headers to populate `type_expr_decls`.
    """
    if depth > 6 or stmts_span.is_empty():
        return
    var sids = ast.view_stmt_ids(stmts_span)
    for si in range(len(sids)):
        var sid = sids[si]
        if not sid.is_valid() or Int(sid.raw) >= len(ast.stmts):
            continue
        var skey = p3_stmt_key(fid, sid)
        if skey not in typed_info.stmt_scopes and scope.is_valid():
            typed_info.stmt_scopes[skey] = scope
        match ast.get_stmt(sid).kind:
            case .def_decl(dd_idx):
                ref dd = ast.get_def_decl(dd_idx)
                var fn_scope = scope
                var fn_hits = dm.arenas.scopes.lookup_local(scope, dd.name_sym)
                for hi in range(len(fn_hits)):
                    if case .some(aref) = dm.decl_ast_ref.find(fn_hits[hi]):
                        if aref[0] == fid and aref[1] == sid:
                            if dm.arenas.decls.has_signature(fn_hits[hi]):
                                var ms = dm.arenas.decls.get_signature(
                                    fn_hits[hi]
                                ).members_scope
                                if ms.is_valid():
                                    fn_scope = ms
                            break
                var pv = ast.view_params(dd.sig.params)
                for pi in range(len(pv)):
                    _ = _resolve_lsp_type_expr_decl(
                        fid, ast, pv[pi].type_expr, fn_scope, dm, typed_info
                    )
                var av = ast.view_params(dd.sig.args)
                for ai in range(len(av)):
                    _ = _resolve_lsp_type_expr_decl(
                        fid, ast, av[ai].type_expr, fn_scope, dm, typed_info
                    )
                _ = _resolve_lsp_type_expr_decl(
                    fid, ast, dd.sig.return_type, fn_scope, dm, typed_info
                )
                _ = _resolve_lsp_type_expr_decl(
                    fid, ast, dd.sig.error_type, fn_scope, dm, typed_info
                )
            case .type_decl(td_idx):
                ref td = ast.get_type_decl(td_idx)
                var type_scope = scope
                var thits = dm.arenas.scopes.lookup_local(scope, td.name_sym)
                for hi in range(len(thits)):
                    if case .some(aref) = dm.decl_ast_ref.find(thits[hi]):
                        if aref[0] == fid and aref[1] == sid:
                            if dm.arenas.decls.has_signature(thits[hi]):
                                var ms = dm.arenas.decls.get_signature(
                                    thits[hi]
                                ).members_scope
                                if ms.is_valid():
                                    type_scope = ms
                            break
                _ = _resolve_lsp_type_expr_decl(
                    fid, ast, td.target_expr, type_scope, dm, typed_info
                )
                var pv = ast.view_params(td.params)
                for pi in range(len(pv)):
                    _ = _resolve_lsp_type_expr_decl(
                        fid, ast, pv[pi].type_expr, type_scope, dm, typed_info
                    )
                var cv = ast.view_conformances(td.conformances)
                for ci in range(len(cv)):
                    _ = _resolve_lsp_type_expr_decl(
                        fid, ast, cv[ci].trait_expr, type_scope, dm, typed_info
                    )
                _populate_sig_type_decls_for_stmts(
                    fid, ast, td.body, type_scope, dm, typed_info, depth + 1
                )
            case .comptime_decl(cd_idx):
                ref cd = ast.get_comptime_decl(cd_idx)
                var pv = ast.view_params(cd.params)
                for pi in range(len(pv)):
                    _ = _resolve_lsp_type_expr_decl(
                        fid, ast, pv[pi].type_expr, scope, dm, typed_info
                    )
                _ = _resolve_lsp_type_expr_decl(
                    fid, ast, cd.type_ann, scope, dm, typed_info
                )
            case .var_decl(_, _, type_ann, _, _):
                _ = _resolve_lsp_type_expr_decl(
                    fid, ast, type_ann, scope, dm, typed_info
                )
            case .enum_case_decl(_, payloads, _, _):
                var pv = ast.view_expr_ids(payloads)
                for pi in range(len(pv)):
                    _ = _resolve_lsp_type_expr_decl(
                        fid, ast, pv[pi], scope, dm, typed_info
                    )
            case _:
                pass


@inline(.never)
def _resolve_kwarg_param_decl_for_lsp(
    callee_decl_in: DeclId,
    kw_sym: UInt32,
    matched_param_idx: Int,
    dm: DeclMaterializer,
) -> DeclId:
    """Resolve the parameter/field `DeclId` matched by keyword argument `kw_sym`.
    """
    if not callee_decl_in.is_valid() or kw_sym == 0:
        return DeclId.INVALID
    var callee_decl = unwrap_import_decl_fast(dm, callee_decl_in)
    if not dm.arenas.decls.is_valid_id(callee_decl):
        return DeclId.INVALID
    if matched_param_idx >= 0:
        if case .some(ad) = dm.fn_arg_decls.find(
            (callee_decl, UInt32(matched_param_idx))
        ):
            if ad.is_valid():
                return ad
    if dm.arenas.decls.has_signature(callee_decl):
        var sig = dm.arenas.decls.get_signature(callee_decl).copy()
        if sig.members_scope.is_valid():
            var mhits = dm.arenas.scopes.lookup_local(sig.members_scope, kw_sym)
            for i in range(len(mhits)):
                var dk = dm.arenas.decls.get_entry(mhits[i]).kind
                if (
                    dk == DeclKind.var_decl
                    or dk == DeclKind.param_decl
                    or dk == DeclKind.field_decl
                ):
                    return mhits[i]
        var pdecls = dm.arenas.decls.decl_ids_view(sig.param_decls)
        for i in range(len(pdecls)):
            var pd = pdecls[i]
            if (
                dm.arenas.decls.is_valid_id(pd)
                and dm.arenas.decls.get_entry(pd).name_sym == kw_sym
            ):
                return pd
    # Struct `@fieldwise_init` constructor fallback: look up field on parent struct
    var ce = dm.arenas.decls.get_entry(callee_decl).copy()
    if ce.kind == DeclKind.fn_decl and ce.name_sym == StringInterner.SYM_INIT:
        var par = unwrap_import_decl_fast(dm, ce.parent_decl)
        if dm.arenas.decls.is_valid_id(par) and dm.arenas.decls.has_signature(
            par
        ):
            var pms = dm.arenas.decls.get_signature(par).members_scope
            if pms.is_valid():
                var fhits = dm.arenas.scopes.lookup_local(pms, kw_sym)
                for i in range(len(fhits)):
                    if (
                        dm.arenas.decls.get_entry(fhits[i]).kind
                        == DeclKind.field_decl
                    ):
                        return fhits[i]
    return DeclId.INVALID


@inline(.never)
def _populate_call_and_subscript_lsp_tables(
    fid: FileId,
    ast: FileAstArena,
    dm: DeclMaterializer,
    mut typed_info: FileTypedInfo,
):
    """Populate `attr_ref_decls`, `expr_ref_decls`, and `kwarg_param_decls` from `call_info` and subscripts.
    """
    var fprefix = UInt64(fid.raw)
    var call_keys = List[UInt64]()
    for ck in typed_info.call_info.keys():
        if (ck >> 32) == fprefix:
            call_keys.append(ck)
    for ki in range(len(call_keys)):
        var ck = call_keys[ki]
        var eid = ExprId(UInt32(ck & UInt64(0xFFFF_FFFF)))
        if not eid.is_valid() or Int(eid.raw) >= len(ast.exprs):
            continue
        var cinfo_opt = typed_info.call_info.find(ck)
        if not cinfo_opt:
            continue
        var cinfo = cinfo_opt.value().copy()
        var callee_e: ExprId
        var args_sp: SliceSpan
        match ast.get_expr(eid).kind:
            case .call(ce, asp):
                callee_e = ce
                args_sp = asp
            case .subscript(be, asp):
                callee_e = be
                args_sp = asp
            case _:
                continue
        var target_d = unwrap_import_decl_fast(dm, cinfo.callee_decl)
        if target_d.is_valid() and callee_e.is_valid():
            var cu = ast.unwrap_parens(callee_e)
            if cu.is_valid():
                match ast.get_expr(cu).kind:
                    case .attr_ref(_, _, _) | .inferred_attr_ref(_, _):
                        typed_info.attr_ref_decls[
                            p3_expr_key(fid, cu)
                        ] = target_d
                    case .decl_ref(_, _):
                        typed_info.expr_ref_decls[
                            p3_expr_key(fid, cu)
                        ] = target_d
                    case _:
                        pass
        var av = ast.view_call_args(args_sp)
        for ai in range(len(av)):
            var arg = av[ai]
            if arg.keyword_sym == 0 or not arg.value.is_valid():
                continue
            var matched_idx = -1
            for ri in range(len(cinfo.args)):
                if cinfo.args[ri].expr == arg.value:
                    matched_idx = cinfo.args[ri].param_index
                    break
            var pdecl = _resolve_kwarg_param_decl_for_lsp(
                target_d, arg.keyword_sym, matched_idx, dm
            )
            if pdecl.is_valid():
                typed_info.kwarg_param_decls[
                    p3_expr_key(fid, arg.value)
                ] = pdecl

    # Also resolve keyword parameters in type/generic subscripts (`MyStruct[N=4]`)
    for ei in range(len(ast.exprs)):
        var eid = ExprId(UInt32(ei))
        if case .subscript(base_e, args_sp) = ast.get_expr(eid).kind:
            var av = ast.view_call_args(args_sp)
            var has_kw = False
            for ai in range(len(av)):
                if av[ai].keyword_sym != 0:
                    has_kw = True
                    break
            if not has_kw:
                continue
            var bkey = p3_expr_key(fid, base_e)
            var base_d = typed_info.type_expr_decls.find(bkey).or_else(
                typed_info.expr_ref_decls.find(bkey).or_else(DeclId.INVALID)
            )
            if not base_d.is_valid():
                continue
            for ai in range(len(av)):
                var arg = av[ai]
                if arg.keyword_sym == 0 or not arg.value.is_valid():
                    continue
                var akey = p3_expr_key(fid, arg.value)
                if akey in typed_info.kwarg_param_decls:
                    continue
                var pdecl = _resolve_kwarg_param_decl_for_lsp(
                    base_d, arg.keyword_sym, -1, dm
                )
                if pdecl.is_valid():
                    typed_info.kwarg_param_decls[akey] = pdecl


@inline(.never)
def _populate_file_lsp_side_tables(
    file_decl: DeclId,
    mut cursor: InferCursor,
    solver: SolverContext,
    dm: DeclMaterializer,
    populate_lsp_tables: Bool = True,
):
    """Populate per-file LSP side tables (`stmt_scopes`, `import_targets`,
    `type_expr_decls`, `attr_ref_decls`, `kwarg_param_decls`, `comptime_expr_vals`).
    """
    if not dm.arenas.decls.is_valid_id(file_decl):
        return
    var fe = dm.arenas.decls.get_entry(file_decl).copy()
    var fid = fe.span.file
    if not fid.is_valid() or not dm.files.has_file(fid):
        return
    var ast_idx = dm.files.entries[Int(fid.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(dm.files.asts):
        return
    var mod_scope = dm.arenas.decls.get_signature(
        file_decl
    ).members_scope if dm.arenas.decls.has_signature(
        file_decl
    ) else ScopeId.INVALID
    ref ast = dm.files.asts[Int(ast_idx)]

    if not populate_lsp_tables:
        # Phase 5 reads `expr_ref_decls` populated by step 4; skip LSP-only maps
        # (`stmt_scopes`, `import_targets`, `type_expr_decls`, `comptime_expr_vals`).
        _populate_call_and_subscript_lsp_tables(fid, ast, dm, cursor.typed_info)
        return

    # 1. `stmt_scopes` from Phase 2 `stmt_scope_map`
    for kv in dm.stmt_scope_map.items():
        if kv.key[0] == fid and len(kv.value) > 0:
            var skey = p3_stmt_key(fid, kv.key[1])
            if (
                skey not in cursor.typed_info.stmt_scopes
                and kv.value[0].is_valid()
            ):
                cursor.typed_info.stmt_scopes[skey] = kv.value[0]

    # 2. `import_targets` & `comptime_expr_vals` from `dm.decl_ast_ref`
    for kv in dm.decl_ast_ref.items():
        if kv.value[0] != fid:
            continue
        var d = kv.key
        var sid = kv.value[1]
        if not dm.arenas.decls.is_valid_id(d) or not sid.is_valid():
            continue
        var de = dm.arenas.decls.get_entry(d).copy()
        if de.kind == DeclKind.import_decl:
            var tgt = DeclId.INVALID
            if case .some(rt) = dm.import_resolved_target.find(d):
                tgt = unwrap_import_decl_fast(dm, rt)
            if not tgt.is_valid():
                var tmod = dm.import_target_leaf_module.find(d).or_else(
                    dm.import_resolved_module.find(d).or_else(ModuleId.INVALID)
                )
                if tmod.is_valid() and dm.pg.has_module(tmod):
                    tgt = dm.pg.get_handle(tmod).root_decl
                    if not tgt.is_valid():
                        tgt = dm.pg.init_decl_of_package.find(tmod).or_else(
                            DeclId.INVALID
                        )
            if tgt.is_valid():
                cursor.typed_info.import_targets[p3_stmt_key(fid, sid)] = tgt
                if Int(sid.raw) < len(ast.stmts):
                    if case .import_stmt(_, items_sp, _) = ast.get_stmt(
                        sid
                    ).kind:
                        var iv = ast.view_import_items(items_sp)
                        for ii in range(len(iv)):
                            if iv[ii].span == de.span:
                                cursor.typed_info.import_item_targets[
                                    p3_import_item_key(
                                        fid, items_sp.start + UInt32(ii)
                                    )
                                ] = tgt
                                break
        elif de.kind == DeclKind.alias_decl:
            if Int(sid.raw) < len(ast.stmts):
                if case .comptime_decl(cd_idx) = ast.get_stmt(sid).kind:
                    var init_e = ast.get_comptime_decl(cd_idx).init_expr
                    if init_e.is_valid():
                        var ekey = p3_expr_key(fid, init_e)
                        if ekey not in cursor.typed_info.comptime_expr_vals:
                            if case .some(pv) = solver.eval_ctx.lookup_decl(d):
                                cursor.typed_info.comptime_expr_vals[ekey] = pv
                            elif dm.arenas.decls.has_body(d):
                                if case .some(pv) = dm.arenas.decls.get_body(
                                    d
                                ).comptime_value:
                                    cursor.typed_info.comptime_expr_vals[
                                        ekey
                                    ] = pv

    # 3. Signature `type_expr_decls` & top-level `stmt_scopes`
    if mod_scope.is_valid():
        _populate_sig_type_decls_for_stmts(
            fid, ast, ast.module_stmts, mod_scope, dm, cursor.typed_info
        )

    # 4. Call/subscript `attr_ref_decls`, `expr_ref_decls`, and `kwarg_param_decls`
    _populate_call_and_subscript_lsp_tables(fid, ast, dm, cursor.typed_info)


def check_phase3_module(
    file_decl: DeclId,
    mut cursor: InferCursor,
    mut cf_ctx: ComptimeCFContext,
    mut solver: SolverContext,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    populate_lsp_tables: Bool = True,
):
    """Runs Phase 3 checking over a single `.mojo_source` `file_module_decl`."""
    if cursor.cancelled or cursor.cancel.is_cancelled():
        cursor.cancelled = True
        return
    solver.eval_ctx.budget.steps_used = 0
    if not dm.arenas.decls.is_valid_id(file_decl):
        return
    var fe = dm.arenas.decls.get_entry(file_decl).copy()
    if fe.source_kind != DeclOriginSource.mojo_source or fe.is_erroneous:
        return
    if not dm.arenas.decls.has_body(file_decl):
        try:
            _ = dm.materialize_decl_body(diag, file_decl, fe.span)
        except:
            return
    if not dm.arenas.decls.has_body(file_decl):
        return

    var body = dm.arenas.decls.get_body(file_decl).copy()
    var ch_view = dm.arenas.decls.decl_ids_view(body.child_decls)
    var children = List[DeclId](capacity=len(ch_view))
    for ci in range(len(ch_view)):
        children.append(ch_view[ci])

    for ci in range(len(children)):
        if cursor.cancelled or cursor.cancel.is_cancelled():
            cursor.cancelled = True
            return
        solver.eval_ctx.budget.steps_used = 0
        var cd = children[ci]
        var ce = dm.arenas.decls.get_entry(cd).copy()
        if ce.is_erroneous or ce.source_kind != DeclOriginSource.mojo_source:
            continue
        if ce.kind == DeclKind.fn_decl:
            check_decl_body(cd, cursor, cf_ctx, solver, dm, diag)
        elif ce.kind == DeclKind.alias_decl:
            _check_mojo_source_alias_decl_type_ann(
                cd, cursor, cf_ctx, solver, dm, diag
            )
            _validate_module_concrete_comptime_decl(
                cd, cursor, cf_ctx, solver, dm, diag
            )
        elif (
            ce.kind == DeclKind.struct_decl
            or ce.kind == DeclKind.enum_decl
            or ce.kind == DeclKind.union_decl
            or ce.kind == DeclKind.trait_decl
            or ce.kind == DeclKind.extension_decl
        ):
            _check_type_decl_phase3(cd, cursor, cf_ctx, solver, dm, diag)
    if not cursor.cancelled:
        _populate_file_lsp_side_tables(
            file_decl, cursor, solver, dm, populate_lsp_tables
        )


def run_phase3_sema(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    source_file_decls: List[DeclId],
    defines_list: List[String],
    loop_unroll_warn_threshold: UInt64 = 65536,
    allow_comptime_ffi: Bool = False,
    interpreter_libs: List[String] = List[String](),
    ffi_policy: ComptimeFFIPolicy = ComptimeFFIPolicy.cli_opt_in_typed,
    cancel: CancelToken = CancelToken.none(),
    populate_lsp_tables: Bool = True,
) -> Phase3Summary:
    """Driver entry point for Phase 3 bidirectional inference across `checked_source_files`.
    """
    var defines = DefinesTable()
    for i in range(len(defines_list)):
        defines.parse_cli_define(defines_list[i])
    var target = _get_host_target_descriptor()
    var solver = SolverContext(
        defines.copy(), target.copy(), max_steps=1_000_000
    )
    solver.eval_ctx.budget.cancel = cancel
    var saved_dm_cancel = dm.cancel
    if cancel.enabled:
        dm.cancel = cancel
    var cf_ctx = ComptimeCFContext(
        defines^,
        target^,
        allow_comptime_ffi,
        interpreter_libs.copy(),
        ffi_policy=ffi_policy,
    )
    _ = loop_unroll_warn_threshold
    var cursor = InferCursor(cancel=cancel)
    if cursor.cancel.is_cancelled():
        cursor.cancelled = True
    if not cursor.cancelled:
        # Ensure Phase 2b signature finalization ran before Phase 3 (idempotent O(1)
        # no-op when `CheckerDriver._run_phase2b_sig_finalize` already executed;
        # covers direct `run_phase3_sema` unit-test callers).
        SignatureFinalizer.finalize_all_loaded_decls_with_ctx(
            dm, diag, cf_ctx, solver.eval_ctx
        )
        for fi in range(len(source_file_decls)):
            if cursor.cancelled or cursor.cancel.is_cancelled():
                cursor.cancelled = True
                break
            check_phase3_module(
                source_file_decls[fi],
                cursor,
                cf_ctx,
                solver,
                dm,
                diag,
                populate_lsp_tables,
            )
            # Reclaim per-file transient Phase 3 inference buffers so multi-file
            # corpus runs stay well under the memory budget.
            if solver.m4.trial_depth == 0:
                solver.m4.cvalues.clear()
                solver.m4.overload_sets.clear()
                solver.m4.unresolved_lambdas.clear()
                solver.m4.operands_pool.clear()
                solver.m4.decl_pool.clear()
                solver.m4.expr_types.clear()
                solver.m4.decl_addr_space.clear()
                solver.m4.expr_addr_space.clear()
                if len(solver.m4.unify_memo) > 4096:
                    solver.m4.unify_memo.clear()
            solver.eval_ctx.clear_idle_spec_buffers()
            if len(solver.eval_ctx.type_eval_memo) > 4096:
                solver.eval_ctx.type_eval_memo.clear()
            if len(solver.clean_non_symbolic_types) > 4096:
                solver.clean_non_symbolic_types.clear()
            if len(solver.clean_non_symbolic_pes) > 4096:
                solver.clean_non_symbolic_pes.clear()
            if len(solver.clean_no_error_types) > 4096:
                solver.clean_no_error_types.clear()
            if len(solver.clean_no_error_pes) > 4096:
                solver.clean_no_error_pes.clear()
            if len(solver.clean_no_quote_types) > 4096:
                solver.clean_no_quote_types.clear()
            if len(solver.clean_no_quote_pes) > 4096:
                solver.clean_no_quote_pes.clear()
            if len(solver.verified_bounds_types) > 4096:
                solver.verified_bounds_types.clear()
            if len(cf_ctx.memo.alias_inst_memo) > 2048:
                cf_ctx.memo.alias_inst_memo.clear()
            if len(cf_ctx.memo.concrete_p_memo) > 4096:
                cf_ctx.memo.concrete_p_memo.clear()
            if len(cf_ctx.memo.concrete_t_memo) > 4096:
                cf_ctx.memo.concrete_t_memo.clear()
            if len(cf_ctx.memo.generic_p_memo) > 4096:
                cf_ctx.memo.generic_p_memo.clear()
            if len(cf_ctx.memo.generic_t_memo) > 4096:
                cf_ctx.memo.generic_t_memo.clear()
    dm.cancel = saved_dm_cancel
    for fentry in cursor.failed_alias_decls.items():
        var fdid_raw = fentry.value
        if fdid_raw.is_valid():
            if dm.arenas.decls.is_valid_id(fentry.key):
                dm.arenas.decls.mark_erroneous(fentry.key, fdid_raw)
    var was_cancelled = cursor.cancelled or solver.eval_ctx.budget.was_cancelled
    var summary = Phase3Summary(
        completed=not was_cancelled, cancelled=was_cancelled
    )
    swap(summary.poisoned_exprs, cursor.poisoned_exprs)
    swap(summary.handled_assign_exprs, cursor.handled_assign_exprs)
    swap(summary.pruned_fn_decls, cursor.pruned_fn_decls)
    swap(summary.typed_info, cursor.typed_info)
    for ui in range(len(dm.unsafe_ref_conversions)):
        var u = dm.unsafe_ref_conversions[ui]
        summary.typed_info.unsafe_ref_conversions.append(
            UnsafeRefConvSite(u[2], u[3], u[0], u[1])
        )
    for pd_k in solver.m4.decl_poisoned.keys():
        summary.typed_info.poisoned_decls.add(pd_k)
    return summary^
