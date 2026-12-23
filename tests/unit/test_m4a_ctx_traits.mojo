"""Unit tests for M4a: SolverContext, O(|V|) DAG unify_types, Nominal Trait System, and TypeList/ParameterList combinator wiring."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.os import makedirs
from std.os.path import dirname, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from std.time import perf_counter_ns
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.driver.checker import CheckerConfig, check_files
from mo_check.eval.assumptions import (
    EvalContext,
    EvalOutcomeKind,
    WhereAssumptionSet,
)
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.eval.comptime_cf import run_phase4_comptime_pass
from mo_check.eval.stage1_fold import ApplyInlinerMemo
from mo_check.ir.decls import (
    DeclArena,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    ScopeKind,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConformanceId,
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability, OriginSetElem
from mo_check.ir.param_expr import PValue, ParamExprNode, ParamOpCode
from mo_check.ir.traits_ir import (
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
    WitnessKind,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder
from mo_check.loader.module_loader import (
    ModuleSpec,
    ModuleSpecKind,
    PackageHandle,
)
from mo_check.mojoc.mpkg import (
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
)
from mo_check.sema.solver_ctx import (
    AnyValuePayload,
    ArgUnpackStyle,
    CValue,
    CallOperand,
    CallSyntax,
    DeferredTypingContext,
    ExprContext,
    ExprDest,
    ExprDestKind,
    FnAsyncSideTable,
    InferVarTable,
    InitializerSyntax,
    M4InferenceState,
    OverloadSet,
    PatternDeclKind,
    SolverContext,
    TypePairKey,
    UValue,
    ValueCategory,
    is_effectively_raising,
    opaque_mlir_types_compatible,
    reset_for_error,
    unify_types,
)
from mo_check.sema.fn_matching import resolve_conformance_member
from mo_check.sema.traits import (
    MetatypeConversionKind,
    canonicalize_struct_conformance_constraints,
    canonicalize_trait_constraints_moco4250,
    canonicalize_trait_intersection,
    check_existential_usage,
    check_trait_conformance_sema,
    collect_lexical_extensions,
    collect_orphan_extensions,
    disambiguate_amp_expr,
    emit_metatype_to_trait_conversion,
    lookup_trait_member,
    merge_two_metatype_bounds,
    merge_two_metatype_bounds_with_conditions,
    register_struct_and_injected_conformances,
    resolve_propagated_constraints,
    resolve_some_trait_member,
    should_use_conformance_cache,
    validate_extension_decl,
    verify_derived_ancestor_implication,
)


def _setup_dm_from_src(
    mut diag: DiagnosticEngine,
    path: String,
    src: String,
    mut out_fid: FileId,
    mut out_fdecl: DeclId,
    mut out_mscope: ScopeId,
) -> DeclMaterializer:
    var dm = DeclMaterializer()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    out_fid = dm.files.register_file(
        path, src.copy(), mod_id, dm.arenas.interner
    )
    out_fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        out_fid,
        mod_id,
        dm.arenas.interner.intern("test_m4a"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    out_mscope = dm.arenas.decls.get_signature(out_fdecl).members_scope
    return dm^


def _find_decl_in_scope(
    dm: DeclMaterializer, scope: ScopeId, name: String
) -> Optional[DeclId]:
    var sym_opt = dm.arenas.interner.lookup(name)
    if not sym_opt:
        return None
    var hits = dm.arenas.scopes.lookup_local(scope, sym_opt.value())
    if len(hits) == 0:
        return None
    return hits[0]


def _has_diag(diag: DiagnosticEngine, code: String) -> Bool:
    for i in range(len(diag.records)):
        if (
            diag.is_committed[i]
            and not diag.is_discarded[i]
            and diag.records[i].code == code
        ):
            return True
    return False


def _rm_rf_tmp(path: String):
    from std.os import listdir, remove, rmdir
    from std.os.path import isdir, isfile

    if isfile(path):
        try:
            remove(path)
        except:
            pass
        return
    if not isdir(path):
        return
    try:
        var entries = listdir(path)
        for i in range(len(entries)):
            _rm_rf_tmp(join(path, entries[i]))
        rmdir(path)
    except:
        pass


def _write_tmp_text(path: String, content: String) raises:
    with open(path, "w") as f:
        f.write(content)


def _dummy_type_decl(
    mut dm: DeclMaterializer,
    scope: ScopeId,
    mod_id: ModuleId,
    parent: DeclId,
    kind: DeclKind,
    name: StaticString,
) -> Tuple[DeclId, ScopeId]:
    var sym = dm.arenas.interner.intern(name)
    var did = dm.arenas.decls.alloc_decl(
        DeclEntry(
            kind,
            DeclOriginSource.mojo_source,
            DeclResolvedness.unparsed,
            sym,
            parent,
            mod_id,
            scope,
            FileSpan(FileId(0), 0, 10),
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var mscope = dm.arenas.scopes.create_scope(
        ScopeKind.trait_scope if kind
        == DeclKind.trait_decl else ScopeKind.struct_scope,
        scope,
        did,
    )
    dm.arenas.scopes.bind(scope, sym, did)
    return (did, mscope)


def _make_trait_decl_with_parents(
    mut dm: DeclMaterializer,
    scope: ScopeId,
    mod_id: ModuleId,
    parent: DeclId,
    name: StaticString,
    imm_parents: List[TraitRefId],
) -> Tuple[DeclId, TraitRefId, ScopeId]:
    var res = _dummy_type_decl(
        dm, scope, mod_id, parent, DeclKind.trait_decl, name
    )
    var td = res[0]
    var mscope = res[1]
    var anc_set = Set[TraitRefId]()
    var ancs = List[TraitRefId]()
    for i in range(len(imm_parents)):
        var p = imm_parents[i]
        if p not in anc_set:
            anc_set.add(p)
            ancs.append(p)
        var p_ancs = dm.arenas.traits.snapshot_canonical_ancestors(p)
        for j in range(len(p_ancs)):
            if p_ancs[j] not in anc_set:
                anc_set.add(p_ancs[j])
                ancs.append(p_ancs[j])
    var tref = dm.arenas.traits.intern_trait_ref(
        td, SliceSpan.EMPTY, ImmSpan(imm_parents), ImmSpan(ancs), False
    )
    var tr_tid = dm.arenas.types.intern(TypeKind.trait_type(tref))
    var meta_tid = dm.arenas.types.make_meta_type(tr_tid)
    _ = dm.arenas.decls.set_signature(
        td,
        DeclSignature(
            td,
            meta_tid,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            mscope,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    return (td, tref, mscope)


# ==============================================================================
# 1. SolverContext Core IR, Rule E1-E3, Transactional Rollback (MOCO-5244)
# ==============================================================================


def test_solver_ctx_core_ir_and_rule_e1_e3() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var d1 = dm_diag.emit("type-mismatch", FileSpan.INVALID, "bad type")
    var err_tid = dm.arenas.types.make_error_type(d1)
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())

    # Rule E3: ErrorType strips to null_dest
    var d_err = ExprDest.for_type(ExprContext.var_init, err_tid, True)
    assert_true(d_err.is_null())
    assert_equal(d_err.get_expected_type_if_specified(), TypeId.INVALID)

    var d_ok = ExprDest.for_type(ExprContext.return_value, int_tid, False)
    assert_false(d_ok.is_null())
    assert_equal(d_ok.get_expected_type_if_specified(), int_tid)

    # get_expected_type_if_specified returns INVALID for null_dest, lvalue_buffer_taken, unresolved_decl
    var d_buf = ExprDest(
        ExprContext.value,
        ExprDestKind.lvalue_buffer_taken(ExprId(0), int_tid),
        PatternDeclKind.none,
    )
    assert_equal(d_buf.get_expected_type_if_specified(), TypeId.INVALID)

    var var_decl_id = DeclId(0)
    var d_unres = ExprDest(
        ExprContext.var_init,
        ExprDestKind.unresolved_decl(var_decl_id),
        PatternDeclKind.var_decl,
    )
    assert_equal(d_unres.get_expected_type_if_specified(), TypeId.INVALID)

    # reset_for_error poisons decl_poisoned / expr_types
    var m4 = M4InferenceState()
    reset_for_error(m4, d_unres, err_tid, d1)
    assert_equal(m4.decl_poisoned.find(var_decl_id).value(), d1)

    var lhs_e = ExprId(42)
    var d_lval = ExprDest(
        ExprContext.assign_rhs,
        ExprDestKind.lvalue_target(lhs_e, int_tid),
        PatternDeclKind.none,
    )
    assert_equal(d_lval.get_expected_type_if_specified(), int_tid)
    m4.reset_for_error(d_lval, err_tid, d1)
    assert_equal(m4.expr_types.find(lhs_e).value(), err_tid)

    # FnAsyncSideTable & CValue.poisoned
    m4.async_side_table.mark_decl_async(DeclId(7), True)
    assert_true(m4.async_side_table.is_decl_async(DeclId(7)))
    assert_false(m4.async_side_table.is_decl_async(DeclId(8)))
    m4.async_side_table.mark_type_async(int_tid, True)
    assert_true(m4.async_side_table.is_type_async(int_tid))

    var pcv = CValue.poisoned(err_tid, d1)
    assert_equal(pcv.type_id, err_tid)
    var idx = m4.push_cvalue(pcv^)
    assert_equal(idx, UInt32(0))


def test_solver_ctx_transactional_trial_moco_5244() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sctx = SolverContext()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var t_decl = DeclId(10)
    var t_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, dm.arenas.types.type_type())
    )
    var int_pe = dm.arenas.param_exprs.make_type(int_tid)

    # Pre-trial slot
    var slot0 = sctx.infer_vars.alloc_slot()
    sctx.infer_vars.bind_slot(slot0, int_pe)

    # Trial 1: emit speculative diag, push assumption, push constraint, alloc slot -> ROLLBACK
    var tok1 = sctx.begin_trial(dm_diag)
    _ = sctx.eval_ctx._emit_diag(
        dm_diag, "spec-err", FileSpan.INVALID, "speculative failure"
    )
    sctx.eval_ctx.assumptions.union_eq(t_pe, int_pe)
    assert_true(sctx.eval_ctx.assumptions.has_assumptions())
    sctx.deferred_ctx.push_constraint(ConstraintId(0), FileSpan.INVALID)
    _ = sctx.deferred_ctx.implicit_manager.declare_implicit_param(
        1, int_tid, False
    )
    var slot1 = sctx.infer_vars.alloc_slot()
    sctx.infer_vars.bind_slot(slot1, t_pe)
    sctx.infer_vars.bind_slot(slot0, t_pe)

    sctx.rollback_trial(tok1, dm_diag)
    assert_equal(dm_diag.committed_error_count(), 0)
    assert_false(sctx.eval_ctx.assumptions.has_assumptions())
    assert_equal(len(sctx.deferred_ctx.deferred_constraints), 0)
    assert_equal(
        len(sctx.deferred_ctx.implicit_manager.implicit_param_specs), 0
    )
    assert_equal(sctx.infer_vars.get_slot(slot0).value(), int_pe)
    assert_false(Bool(sctx.infer_vars.get_slot(slot1)))

    # Trial 2: commit speculative diag
    var tok2 = sctx.begin_trial(dm_diag)
    _ = sctx.eval_ctx._emit_diag(
        dm_diag, "real-err", FileSpan.INVALID, "committed failure"
    )
    sctx.commit_trial(tok2, dm_diag)
    assert_equal(dm_diag.committed_error_count(), 1)
    assert_true(_has_diag(dm_diag, "real-err"))


# ==============================================================================
# 2. O(|V|) DAG unify_types, Rule E3, MOCO-4355 / MOCO-4470 / MOCO-4022
# ==============================================================================


def test_unify_types_pair_u511_dag_memo_and_rule_e3() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sctx = SolverContext()
    var pair_decl = DeclId(1)
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var str_tid = dm.arenas.types.string_type()

    # Build two genuinely distinct 512-node DAGs (`u_plain` vs `u_never`) using
    # distinct leaf fn types that still unify (`fn() -> Int` vs `fn() raises Never -> Int`).
    var args_empty = dm.arenas.types.intern_type_slice(ImmSpan[TypeId]([]))
    var meta_plain_leaf = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var meta_never_leaf = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            True,
            dm.arenas.types.never_type(),
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var u_a = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_empty, int_tid, meta_plain_leaf)
    )
    var u_b = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_empty, int_tid, meta_never_leaf)
    )
    assert_false(u_a == u_b)
    for _ in range(511):
        var pa = dm.arenas.param_exprs.make_type(u_a)
        var pb = dm.arenas.param_exprs.make_type(u_b)
        var sa = dm.arenas.types.intern_param_slice(ImmSpan([pa, pa]))
        var sb = dm.arenas.types.intern_param_slice(ImmSpan([pb, pb]))
        u_a = dm.arenas.types.intern(TypeKind.struct_type(pair_decl, sa))
        u_b = dm.arenas.types.intern(TypeKind.struct_type(pair_decl, sb))
    assert_false(u_a == u_b)

    var t0 = perf_counter_ns()
    var ok = sctx.unify(dm, u_a, u_b)
    var elapsed_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
    assert_true(ok)
    assert_true(elapsed_ms < 50.0)
    assert_true(len(sctx.m4.unify_memo) <= 513)

    # Distinct leaf mismatch
    assert_false(sctx.unify(dm, u_a, str_tid))

    # Rule E3: lc == rc containing nested ErrorType / ErrorPVal / ErrorOrigin must return False
    var did = dm_diag.emit("bad", FileSpan.INVALID, "nested err")
    var err_tid = dm.arenas.types.make_error_type(did)
    var err_pval = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.error_pval(did))
    )
    var tup_err = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice(ImmSpan([int_tid, err_tid]))
        )
    )
    assert_false(sctx.unify(dm, tup_err, tup_err))
    assert_false(sctx.unify(dm, err_tid, int_tid))

    # Rule E3 on fn_type metadata error_type & arg_attrs_span (direct & in Tuple)
    var meta_err_e3 = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            True,
            err_tid,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var fn_err_meta = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_empty, int_tid, meta_err_e3)
    )
    var tup_fn_err = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice(ImmSpan([fn_err_meta]))
        )
    )
    assert_false(sctx.unify(dm, fn_err_meta, fn_err_meta))
    assert_false(sctx.unify(dm, tup_fn_err, tup_fn_err))

    var meta_attr_err = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            dm.arenas.types.intern_param_slice(ImmSpan([err_pval])),
        )
    )
    var fn_err_attr = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_empty, int_tid, meta_attr_err)
    )
    assert_false(sctx.unify(dm, fn_err_attr, fn_err_attr))

    # Rule E3 on PValue payloads: singleton_val, struct_val, enum_val, param_list_val, ref_pack_val
    var err_single_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.singleton_val(err_tid))
    )
    var err_struct_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.struct_val(err_tid, SliceSpan.EMPTY))
    )
    var err_enum_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.enum_val(err_tid, 0, SliceSpan.EMPTY))
    )
    var err_plist_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(
            PValue.param_list_val(
                int_tid,
                dm.arenas.param_exprs.push_args(ImmSpan([err_pval])),
            )
        )
    )
    var ok_oid = dm.arenas.origins.imm_static_origin()
    var err_oset_elems: List[OriginSetElem] = [
        OriginSetElem(OriginMutability.parametric(err_pval), ok_oid)
    ]
    var err_oset = dm.arenas.origins.intern_origin_set_elems(err_oset_elems)
    var err_refpack_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ref_pack_val(err_oset, ok_oid))
    )
    for bad_pe in [
        err_single_pe,
        err_struct_pe,
        err_enum_pe,
        err_plist_pe,
        err_refpack_pe,
    ]:
        var bad_pair = dm.arenas.types.intern(
            TypeKind.struct_type(
                pair_decl,
                dm.arenas.types.intern_param_slice(ImmSpan([bad_pe])),
            )
        )
        assert_false(sctx.unify(dm, bad_pair, bad_pair))


def test_unify_types_moco_4355_4470_4022() raises:
    var dm = DeclMaterializer()
    var sctx = SolverContext()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var never_tid = dm.arenas.types.never_type()
    var list_decl = DeclId(5)
    var t_decl = DeclId(6)
    _ = dm.arenas.types.intern(TypeKind.param_decl_type(t_decl))
    var t_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, dm.arenas.types.type_type())
    )
    var int_pe = dm.arenas.param_exprs.make_type(int_tid)
    var list_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            list_decl, dm.arenas.types.intern_param_slice(ImmSpan([t_pe]))
        )
    )
    var list_int = dm.arenas.types.intern(
        TypeKind.struct_type(
            list_decl, dm.arenas.types.intern_param_slice(ImmSpan([int_pe]))
        )
    )

    # MOCO-4355: rigid False cached, assumption True bypasses memo, post-pop returns False
    assert_false(sctx.unify(dm, list_t, list_int))
    var memo_before = len(sctx.m4.unify_memo)
    var scope_guard = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_pe, int_pe)
    assert_true(sctx.unify(dm, list_t, list_int))
    assert_equal(len(sctx.m4.unify_memo), memo_before)
    sctx.eval_ctx.pop_assumption_scope(scope_guard)
    assert_false(sctx.unify(dm, list_t, list_int))

    # MOCO-4470: raises Never normalizes to non-raising
    var arg_spec = FnParamSpec(
        0,
        int_tid,
        ArgConvention.imm,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var args_s = dm.arenas.types.intern_fn_param_slice(ImmSpan([arg_spec]))
    var meta_plain = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var meta_never = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            True,
            never_tid,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var meta_err = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            True,
            dm.arenas.types.string_type(),
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var fn_plain = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_s, int_tid, meta_plain)
    )
    var fn_never = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_s, int_tid, meta_never)
    )
    var fn_err = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_s, int_tid, meta_err)
    )
    assert_true(sctx.unify(dm, fn_never, fn_plain))
    assert_true(sctx.unify(dm, fn_plain, fn_never))
    assert_false(sctx.unify(dm, fn_err, fn_plain))

    # MOCO-4022: arg_attrs_span participates in fn_type unification
    var attr_a = dm.arenas.param_exprs.make_int(1, int_tid)
    var attr_b = dm.arenas.param_exprs.make_int(2, int_tid)
    var meta_attr_a = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            dm.arenas.types.intern_param_slice(ImmSpan([attr_a])),
        )
    )
    var meta_attr_b = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            dm.arenas.types.intern_param_slice(ImmSpan([attr_b])),
        )
    )
    var fn_attr_a = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_s, int_tid, meta_attr_a)
    )
    var fn_attr_b = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_s, int_tid, meta_attr_b)
    )
    assert_false(sctx.unify(dm, fn_attr_a, fn_attr_b))
    assert_true(sctx.unify(dm, fn_attr_a, fn_attr_a))

    # Fix A.2: param_op affine equivalence + structural recursion + transitive origin_eq
    var pair_decl = DeclId(90)
    var n_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(91), int_tid)
    )
    var m_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(92), int_tid)
    )
    var one_pe = dm.arenas.param_exprs.make_int(1, int_tid)
    var two_pe = dm.arenas.param_exprs.make_int(2, int_tid)
    var six_pe = dm.arenas.param_exprs.make_int(6, int_tid)
    var five_pe = dm.arenas.param_exprs.make_int(5, int_tid)

    var n_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([n_pe, one_pe])),
            int_tid,
        )
    )
    var m_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([m_pe, one_pe])),
            int_tid,
        )
    )
    var one_plus_m = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([one_pe, m_pe])),
            int_tid,
        )
    )
    var m_plus_2 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([m_pe, two_pe])),
            int_tid,
        )
    )
    var n_mod_2 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.mod,
            dm.arenas.param_exprs.push_args(ImmSpan([n_pe, two_pe])),
            int_tid,
        )
    )
    var m_mod_2 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.mod,
            dm.arenas.param_exprs.push_args(ImmSpan([m_pe, two_pe])),
            int_tid,
        )
    )

    var pair_n1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([n_plus_1])),
        )
    )
    var pair_m1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([m_plus_1])),
        )
    )
    var pair_1m = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([one_plus_m])),
        )
    )
    var pair_6 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([six_pe])),
        )
    )
    var pair_m2 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([m_plus_2])),
        )
    )
    var pair_n_mod = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([n_mod_2])),
        )
    )
    var pair_m_mod = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([m_mod_2])),
        )
    )

    # Without N == M, distinct symbolic expressions do not unify
    assert_false(sctx.unify(dm, pair_n1, pair_m1))

    # With N == M, Pair[N + 1] == Pair[M + 1], Pair[1 + M], and Pair[N % 2] == Pair[M % 2]
    var sctx_a = SolverContext()
    sctx_a.eval_ctx.assumptions.union_eq(n_pe, m_pe)
    sctx_a.eval_ctx.assumptions.union_eq_in(
        dm.arenas.param_exprs, m_pe, five_pe
    )
    assert_true(sctx_a.unify(dm, pair_n1, pair_m1))
    assert_true(sctx_a.unify(dm, pair_n1, pair_1m))
    assert_true(sctx_a.unify(dm, pair_n1, pair_6))
    assert_true(sctx_a.unify(dm, pair_n_mod, pair_m_mod))
    assert_false(sctx_a.unify(dm, pair_n1, pair_m2))

    # Transitive origin equality BFS + ref_pack_val snapshot (not expr_store)
    var o1 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(93), OriginMutability.imm()
    )
    var o2 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(94), OriginMutability.imm()
    )
    var o3 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(95), OriginMutability.imm()
    )
    var ref_o1 = dm.arenas.types.intern(TypeKind.ref_type(int_tid, o1, 0))
    var ref_o3 = dm.arenas.types.intern(TypeKind.ref_type(int_tid, o3, 0))
    assert_false(sctx.unify(dm, ref_o1, ref_o3))
    sctx_a.eval_ctx.assumptions.assumed_origin_eqs.append((o1, o2))
    sctx_a.eval_ctx.assumptions.assumed_origin_eqs.append((o2, o3))
    assert_true(sctx_a.unify(dm, ref_o1, ref_o3))

    # ref_pack_val with distinct OriginSets containing equivalent origins
    var oe1: List[OriginSetElem] = [OriginSetElem(OriginMutability.imm(), o1)]
    var oe3: List[OriginSetElem] = [OriginSetElem(OriginMutability.imm(), o3)]
    var oset_1 = dm.arenas.origins.intern_origin_set_elems(oe1)
    var oset_3 = dm.arenas.origins.intern_origin_set_elems(oe3)
    var rp_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ref_pack_val(oset_1, o1))
    )
    var rp_3 = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.ref_pack_val(oset_3, o3))
    )
    var pair_rp1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([rp_1])),
        )
    )
    var pair_rp3 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm.arenas.types.intern_param_slice(ImmSpan([rp_3])),
        )
    )
    assert_true(sctx_a.unify(dm, pair_rp1, pair_rp3))


# ==============================================================================
# 3. Traits: &, MOCO-4627, T2-E9, T2-E12, Injected __enum/__union
# ==============================================================================


def test_traits_intersection_moco4627_and_t2_e9_e12() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var top_d = dm.pg.top_level_decl
    var scope = dm.pg.top_level_scope

    var any_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "AnyType", List[TraitRefId]()
    )
    var mov_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "Movable", [any_r[1]]
    )
    var copy_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "Copyable", [mov_r[1], any_r[1]]
    )
    var tr_a = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "TrA", [any_r[1]]
    )
    var tr_b = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "TrB", [any_r[1]]
    )
    var tr_c = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "TrC", [any_r[1]]
    )

    # AnyType & Movable & Copyable -> Copyable (strips implied ancestors)
    var c1 = canonicalize_trait_intersection(
        dm.arenas.traits,
        dm.arenas.types,
        dm.arenas.decls,
        dm.arenas.interner,
        dm_diag,
        ImmSpan([any_r[1], mov_r[1], copy_r[1]]),
        FileSpan.INVALID,
    )
    assert_equal(len(c1[1]), 1)
    assert_equal(c1[1][0], copy_r[1])
    if case .trait_type(tr_only) = dm.arenas.types.get(c1[0]).kind:
        assert_equal(tr_only, copy_r[1])
    else:
        assert_true(False, msg="Expected collapsed trait_type")

    # T2-E9: commutativity & associativity of &
    var ab = (
        disambiguate_amp_expr(
            dm.arenas.types.intern(TypeKind.trait_type(tr_a[1])),
            dm.arenas.types.intern(TypeKind.trait_type(tr_b[1])),
            dm.arenas.traits,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.decls,
            dm.arenas.interner,
            dm_diag,
            FileSpan.INVALID,
        )
        .value()
        .copy()
    )
    var ab_c = (
        disambiguate_amp_expr(
            ab[0],
            dm.arenas.types.intern(TypeKind.trait_type(tr_c[1])),
            dm.arenas.traits,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.decls,
            dm.arenas.interner,
            dm_diag,
            FileSpan.INVALID,
        )
        .value()
        .copy()
    )
    var cb = (
        disambiguate_amp_expr(
            dm.arenas.types.intern(TypeKind.trait_type(tr_c[1])),
            dm.arenas.types.intern(TypeKind.trait_type(tr_b[1])),
            dm.arenas.traits,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.decls,
            dm.arenas.interner,
            dm_diag,
            FileSpan.INVALID,
        )
        .value()
        .copy()
    )
    var cba = (
        disambiguate_amp_expr(
            cb[0],
            dm.arenas.types.intern(TypeKind.trait_type(tr_a[1])),
            dm.arenas.traits,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.decls,
            dm.arenas.interner,
            dm_diag,
            FileSpan.INVALID,
        )
        .value()
        .copy()
    )
    assert_equal(ab_c[0], cba[0])

    # Non-trait & returns None (routes to __and__)
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    assert_false(
        Bool(
            disambiguate_amp_expr(
                int_tid,
                int_tid,
                dm.arenas.traits,
                dm.arenas.types,
                dm.arenas.param_exprs,
                dm.arenas.decls,
                dm.arenas.interner,
                dm_diag,
                FileSpan.INVALID,
            )
        )
    )

    # MOCO-4627: 1 closure trait & Movable succeeds; 2 closure traits emit "closure-trait-composition"
    var meta_clos = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            False,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var arg_i = FnParamSpec(
        0,
        int_tid,
        ArgConvention.imm,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var arg_s = FnParamSpec(
        0,
        dm.arenas.types.string_type(),
        ArgConvention.imm,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var fn_clos_1 = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            dm.arenas.types.intern_fn_param_slice(ImmSpan([arg_i])),
            int_tid,
            meta_clos,
        )
    )
    var fn_clos_2 = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            dm.arenas.types.intern_fn_param_slice(ImmSpan([arg_s])),
            int_tid,
            meta_clos,
        )
    )
    var ok_clos = (
        disambiguate_amp_expr(
            dm.arenas.types.intern(TypeKind.trait_type(mov_r[1])),
            fn_clos_1,
            dm.arenas.traits,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.decls,
            dm.arenas.interner,
            dm_diag,
            FileSpan.INVALID,
        )
        .value()
        .copy()
    )
    assert_false(dm.arenas.types.is_error_type(ok_clos[0]))

    var bad_clos = (
        disambiguate_amp_expr(
            fn_clos_1,
            fn_clos_2,
            dm.arenas.traits,
            dm.arenas.types,
            dm.arenas.param_exprs,
            dm.arenas.decls,
            dm.arenas.interner,
            dm_diag,
            FileSpan.INVALID,
        )
        .value()
        .copy()
    )
    assert_true(dm.arenas.types.is_error_type(bad_clos[0]))
    assert_true(_has_diag(dm_diag, "closure-trait-composition"))

    # T2-E12: comptime Combo = TrA & TrB; struct S2(Combo)
    var src_t2_e12 = (
        "trait AnyType:\n    pass\n"
        "trait TrA:\n    def a(self) -> Int: ...\n"
        "trait TrB:\n    def b(self) -> Int: ...\n"
        "comptime Combo = TrA & TrB\n"
        "struct S2(Combo):\n"
        "    def a(self) -> Int: return 1\n"
        "    def b(self) -> Int: return 2\n"
    )
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm2_diag = DiagnosticEngine()
    var dm2 = _setup_dm_from_src(
        dm2_diag, "t2_e12.mojo", src_t2_e12, fid, fdecl, mscope
    )
    var s2_d = _find_decl_in_scope(dm2, mscope, "S2").value()
    var ta_d = _find_decl_in_scope(dm2, mscope, "TrA").value()
    var tb_d = _find_decl_in_scope(dm2, mscope, "TrB").value()
    var ectx = EvalContext()
    var inl = ApplyInlinerMemo()
    assert_false(
        Bool(
            register_struct_and_injected_conformances(
                dm2, dm2_diag, ectx, inl, s2_d, FileSpan.INVALID
            )
        )
    )
    _ = dm2.resolve_decl_signature(dm2_diag, ta_d, FileSpan.INVALID)
    _ = dm2.resolve_decl_signature(dm2_diag, tb_d, FileSpan.INVALID)
    var s2_tid = dm2.arenas.decls.get_signature(s2_d).type_id
    var ta_tid = dm2.arenas.decls.get_signature(ta_d).type_id
    var tb_tid = dm2.arenas.decls.get_signature(tb_d).type_id
    assert_equal(
        check_trait_conformance_sema(
            dm2, dm2_diag, ectx, s2_tid, ta_tid
        ).verdict,
        TriBool.yes,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm2, dm2_diag, ectx, s2_tid, tb_tid
        ).verdict,
        TriBool.yes,
    )


def test_traits_injected_enum_union_and_linear_else() raises:
    var hdr = (
        "trait AnyType:\n    pass\n"
        "trait Deinitable:\n    pass\n"
        "trait Movable:\n    pass\n"
        "trait Copyable(Movable):\n    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n    pass\n"
        "trait RegisterPassable(Movable):\n    pass\n"
        "trait TrivialRegisterPassable(ImplicitlyCopyable, RegisterPassable):\n"
        "    pass\n"
        "trait Equatable:\n    pass\n"
        "trait Hashable:\n    pass\n"
        "trait Writable:\n    pass\n"
        "trait __Enum:\n    pass\n"
        "trait __Union:\n    pass\n"
        "__enum Color:\n"
        "    case Red\n"
        "    case Blue\n"
        "__enum LinEnum(not Deinitable):\n"
        "    case A\n"
        '__union Result(not Deinitable else "must consume"):\n'
        "    case Ok(Int)\n"
        "    case Err(Int)\n"
    )
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "enum_union.mojo", hdr, fid, fdecl, mscope
    )
    var ectx = EvalContext()
    var inl = ApplyInlinerMemo()

    var color_d = _find_decl_in_scope(dm, mscope, "Color").value()
    var linenum_d = _find_decl_in_scope(dm, mscope, "LinEnum").value()
    var result_d = _find_decl_in_scope(dm, mscope, "Result").value()

    assert_false(
        Bool(
            register_struct_and_injected_conformances(
                dm, dm_diag, ectx, inl, color_d
            )
        )
    )
    assert_false(
        Bool(
            register_struct_and_injected_conformances(
                dm, dm_diag, ectx, inl, linenum_d
            )
        )
    )
    assert_false(
        Bool(
            register_struct_and_injected_conformances(
                dm, dm_diag, ectx, inl, result_d
            )
        )
    )

    assert_true(
        dm.arenas.decls.get_signature(color_d).type_convention
        == TypeConvention.register_passable_trivial
    )

    var color_tid = dm.arenas.decls.get_signature(color_d).type_id
    var lin_tid = dm.arenas.decls.get_signature(linenum_d).type_id
    var res_tid = dm.arenas.decls.get_signature(result_d).type_id

    var eq_d = _find_decl_in_scope(dm, mscope, "Equatable").value()
    var wr_d = _find_decl_in_scope(dm, mscope, "Writable").value()
    var triv_d = (
        _find_decl_in_scope(dm, mscope, "TrivialRegisterPassable")
        .value()
        .copy()
    )
    var copy_d = _find_decl_in_scope(dm, mscope, "Copyable").value()
    var enum_d = _find_decl_in_scope(dm, mscope, "__Enum").value()
    var union_d = _find_decl_in_scope(dm, mscope, "__Union").value()
    for td in [eq_d, wr_d, triv_d, copy_d, enum_d, union_d]:
        _ = dm.resolve_decl_signature(dm_diag, td, FileSpan.INVALID)

    assert_equal(
        check_trait_conformance_sema(
            dm,
            dm_diag,
            ectx,
            color_tid,
            dm.arenas.decls.get_signature(enum_d).type_id,
        ).verdict,
        TriBool.yes,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm,
            dm_diag,
            ectx,
            color_tid,
            dm.arenas.decls.get_signature(eq_d).type_id,
        ).verdict,
        TriBool.yes,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm,
            dm_diag,
            ectx,
            color_tid,
            dm.arenas.decls.get_signature(wr_d).type_id,
        ).verdict,
        TriBool.no,
    )
    # LinEnum drops TrivialRegisterPassable while keeping Copyable & Equatable
    assert_equal(
        check_trait_conformance_sema(
            dm,
            dm_diag,
            ectx,
            lin_tid,
            dm.arenas.decls.get_signature(triv_d).type_id,
        ).verdict,
        TriBool.no,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm,
            dm_diag,
            ectx,
            lin_tid,
            dm.arenas.decls.get_signature(copy_d).type_id,
        ).verdict,
        TriBool.yes,
    )
    # Result __union injects __Union and linear else message, NOT Copyable
    assert_equal(
        check_trait_conformance_sema(
            dm,
            dm_diag,
            ectx,
            res_tid,
            dm.arenas.decls.get_signature(union_d).type_id,
        ).verdict,
        TriBool.yes,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm,
            dm_diag,
            ectx,
            res_tid,
            dm.arenas.decls.get_signature(copy_d).type_id,
        ).verdict,
        TriBool.no,
    )
    var msg_sym = dm.arenas.decls.get_signature(result_d).linear_error_msg_sym
    assert_true(msg_sym != 0)
    assert_equal(
        String(dm.arenas.interner.resolve_ref(msg_sym)), "must consume"
    )


# ==============================================================================
# 4. Conditional/Negated Conformances, MOCO-4250 & Diamond Propagation
# ==============================================================================


def test_traits_conditional_negated_moco4250_and_diamond_propagation() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var top_d = dm.pg.top_level_decl
    var scope = dm.pg.top_level_scope
    var ectx = EvalContext()
    var inl = ApplyInlinerMemo()

    var any_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "AnyType", List[TraitRefId]()
    )
    var par_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "Parent", [any_r[1]]
    )
    var ch_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "Child", [par_r[1], any_r[1]]
    )
    var d1_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "D1", [par_r[1], any_r[1]]
    )
    var d2_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "D2", [par_r[1], any_r[1]]
    )

    # 1. Negated ancestor contradiction: struct Bad(Child, not Parent)
    var bad_d = _dummy_type_decl(
        dm, scope, mod_id, top_d, DeclKind.struct_decl, "Bad"
    )[0]
    var false_c = dm.arenas.constraints.intern(
        dm.arenas.param_exprs.make_bool(False), 0, FileSpan(FileId(0), 1, 2)
    )
    var bad_specs: List[ConformanceSpec] = [
        ConformanceSpec(ch_r[1], ConstraintId.INVALID, False, 0),
        ConformanceSpec(par_r[1], false_c, True, 0),
    ]
    var bad_err = verify_derived_ancestor_implication(
        dm,
        dm_diag,
        ectx,
        inl,
        bad_d,
        ImmSpan(bad_specs),
        FileSpan(FileId(0), 0, 5),
    )
    assert_true(Bool(bad_err))
    assert_true(_has_diag(dm_diag, "negated-trait-contradiction"))

    # 2. MOCO-4250: Child where N > 0 propagates N > 0 to Parent while AnyType stays unconditional
    var s_d = _dummy_type_decl(
        dm, scope, mod_id, top_d, DeclKind.struct_decl, "CondS"
    )[0]
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var n_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, int_tid)
    )
    var zero_e = dm.arenas.param_exprs.make_int(0, int_tid)
    var cond_gt = dm.arenas.param_exprs.fold_param_op(
        ParamOpCode.gt,
        dm.arenas.param_exprs.push_args(ImmSpan([n_ref, zero_e])),
        bool_tid,
    )
    var c_gt = dm.arenas.constraints.intern(cond_gt)
    var exp_map = Dict[TraitRefId, ConstraintId]()
    exp_map[ch_r[1]] = c_gt
    var canon_syms: List[TraitRefId] = [any_r[1], par_r[1], ch_r[1]]
    var uncond = ConstraintId.INVALID
    var moco_res = canonicalize_struct_conformance_constraints(
        dm, ImmSpan(canon_syms), exp_map, any_r[1], uncond
    )
    assert_equal(moco_res[0], uncond)
    assert_equal(moco_res[1], c_gt)
    assert_equal(moco_res[2], c_gt)

    var prop_res = resolve_propagated_constraints(
        dm,
        dm_diag,
        s_d,
        ImmSpan([ConformanceSpec(ch_r[1], c_gt, False, 0)]),
        any_r[1],
        FileSpan.INVALID,
    )
    assert_false(Bool(prop_res[1]))
    var found_par_cond = False
    for i in range(len(prop_res[0])):
        if prop_res[0][i].trait_ref == par_r[1]:
            assert_equal(prop_res[0][i].condition, c_gt)
            found_par_cond = True
    assert_true(found_par_cond)

    # 3. Diamond constraint disagreement: D1 where c1, D2 where c2
    var one_e = dm.arenas.param_exprs.make_int(1, int_tid)
    var cond_eq1 = dm.arenas.param_exprs.fold_param_op(
        ParamOpCode.eq,
        dm.arenas.param_exprs.push_args(ImmSpan([n_ref, one_e])),
        bool_tid,
    )
    var c_eq1 = dm.arenas.constraints.intern(cond_eq1)
    var dia_d = _dummy_type_decl(
        dm, scope, mod_id, top_d, DeclKind.struct_decl, "DiaBad"
    )[0]
    var dia_res = resolve_propagated_constraints(
        dm,
        dm_diag,
        dia_d,
        ImmSpan(
            [
                ConformanceSpec(d1_r[1], c_gt, False, 0),
                ConformanceSpec(d2_r[1], c_eq1, False, 0),
            ]
        ),
        any_r[1],
        FileSpan(FileId(0), 0, 5),
    )
    assert_true(Bool(dia_res[1]))
    assert_true(_has_diag(dm_diag, "diamond-constraint-disagree"))


# ==============================================================================
# 5. CALROC, MOCO-2068, MOCO-4153, Diamond Default Conflict, Rule E2
# ==============================================================================


def test_traits_calroc_moco2068_4153_diamond_default_and_rule_e2() raises:
    var src = (
        "trait AnyType:\n    pass\n"
        "trait Deinitable:\n    pass\n"
        "trait HasElem:\n"
        "    comptime Elem: AnyType\n"
        "struct Box[Elem: AnyType](HasElem):\n"
        "    pass\n"
        "trait NeedsFoo:\n"
        "    def foo(self) -> Int: ...\n"
        "    def bar(self) raises Never -> Int: ...\n"
        "struct Incomplete(NeedsFoo):\n"
        "    pass\n"
        "struct GoodImpl(NeedsFoo):\n"
        "    def foo(self) -> Int: return 1\n"
        "    def bar(self) -> Int: return 2\n"
        "struct BadStatic(NeedsFoo):\n"
        "    @staticmethod\n"
        "    def foo() -> Int: return 1\n"
        "    def bar(self) -> Int: return 2\n"
        "trait T1:\n"
        "    def clash(self) -> Int:\n"
        "        return 1\n"
        "trait T2:\n"
        "    def clash(self) -> Int:\n"
        "        return 2\n"
        "struct DiamondBad(T1, T2):\n"
        "    pass\n"
    )
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(dm_diag, "calroc.mojo", src, fid, fdecl, mscope)
    var ectx = EvalContext()
    var inl = ApplyInlinerMemo()
    var m4 = M4InferenceState()

    var has_elem_d = _find_decl_in_scope(dm, mscope, "HasElem").value()
    var box_d = _find_decl_in_scope(dm, mscope, "Box").value()
    var needs_foo_d = _find_decl_in_scope(dm, mscope, "NeedsFoo").value()
    var inc_d = _find_decl_in_scope(dm, mscope, "Incomplete").value()
    var good_d = _find_decl_in_scope(dm, mscope, "GoodImpl").value()
    var bad_stat_d = _find_decl_in_scope(dm, mscope, "BadStatic").value()
    var t1_d = _find_decl_in_scope(dm, mscope, "T1").value()
    var dia_bad_d = _find_decl_in_scope(dm, mscope, "DiamondBad").value()

    for sd in [
        has_elem_d,
        box_d,
        needs_foo_d,
        inc_d,
        good_d,
        bad_stat_d,
        t1_d,
        dia_bad_d,
    ]:
        _ = register_struct_and_injected_conformances(
            dm, dm_diag, ectx, inl, sd
        )
        _ = dm.materialize_decl_body(dm_diag, sd, FileSpan.INVALID)

    # 1. MOCO-2068: Box[Elem] satisfies HasElem.Elem via param_decl fallback
    var elem_sym = dm.arenas.interner.intern("Elem")
    var has_elem_scope = dm.arenas.decls.get_signature(has_elem_d).members_scope
    var elem_member = dm.arenas.scopes.lookup_local(has_elem_scope, elem_sym)[0]
    var box_confs = dm.arenas.conformances.conformances_for_target(box_d)
    var box_cid = ConformanceId.INVALID
    for i in range(len(box_confs)):
        var tr = dm.arenas.conformances.get(box_confs[i]).spec.trait_ref
        if dm.arenas.traits.get(tr).decl == has_elem_d:
            box_cid = box_confs[i]
            break
    var elem_w = resolve_conformance_member(
        dm, dm_diag, ectx, m4, box_cid, elem_member
    )
    assert_true(Bool(elem_w))

    # MOCO-4153: direct parameter projection on refined struct_type
    var t_param_d = _find_decl_in_scope(dm, mscope, "Box").value()
    var box_tid = dm.arenas.decls.get_signature(t_param_d).type_id
    var proj_res = lookup_trait_member(dm, dm_diag, ectx, m4, box_tid, elem_sym)
    assert_true(Bool(proj_res))
    assert_equal(proj_res.value().member_kind, DeclKind.param_decl)

    # 2. GoodImpl satisfies foo and bar (MOCO-4470: def bar() satisfies raises Never)
    var nf_scope = dm.arenas.decls.get_signature(needs_foo_d).members_scope
    var foo_member = dm.arenas.scopes.lookup_local(
        nf_scope, dm.arenas.interner.intern("foo")
    )[0]
    var bar_member = dm.arenas.scopes.lookup_local(
        nf_scope, dm.arenas.interner.intern("bar")
    )[0]
    var good_cid = ConformanceId.INVALID
    var good_confs = dm.arenas.conformances.conformances_for_target(good_d)
    for i in range(len(good_confs)):
        var tr = dm.arenas.conformances.get(good_confs[i]).spec.trait_ref
        if dm.arenas.traits.get(tr).decl == needs_foo_d:
            good_cid = good_confs[i]
            break
    assert_true(
        Bool(
            resolve_conformance_member(
                dm, dm_diag, ectx, m4, good_cid, foo_member
            )
        )
    )
    assert_true(
        Bool(
            resolve_conformance_member(
                dm, dm_diag, ectx, m4, good_cid, bar_member
            )
        )
    )

    # 3. BadStatic fails staticness parity
    var bs_cid = ConformanceId.INVALID
    var bs_confs = dm.arenas.conformances.conformances_for_target(bad_stat_d)
    for i in range(len(bs_confs)):
        var tr = dm.arenas.conformances.get(bs_confs[i]).spec.trait_ref
        if dm.arenas.traits.get(tr).decl == needs_foo_d:
            bs_cid = bs_confs[i]
            break
    assert_false(
        Bool(
            resolve_conformance_member(
                dm, dm_diag, ectx, m4, bs_cid, foo_member
            )
        )
    )
    assert_true(_has_diag(dm_diag, "missing-trait-requirement"))

    # 4. Rule E2: Incomplete emits exactly 1 error, second call is silent
    var errs_before = dm_diag.committed_error_count()
    var inc_cid = ConformanceId.INVALID
    var inc_confs = dm.arenas.conformances.conformances_for_target(inc_d)
    for i in range(len(inc_confs)):
        var tr = dm.arenas.conformances.get(inc_confs[i]).spec.trait_ref
        if dm.arenas.traits.get(tr).decl == needs_foo_d:
            inc_cid = inc_confs[i]
            break
    assert_false(
        Bool(
            resolve_conformance_member(
                dm, dm_diag, ectx, m4, inc_cid, foo_member
            )
        )
    )
    assert_equal(dm_diag.committed_error_count(), errs_before + 1)
    assert_true(dm.arenas.conformances.get(inc_cid).is_erroneous)
    assert_false(
        Bool(
            resolve_conformance_member(
                dm, dm_diag, ectx, m4, inc_cid, bar_member
            )
        )
    )
    assert_equal(dm_diag.committed_error_count(), errs_before + 1)

    # 5. Diamond default conflict emits "diamond-default-conflict" + 2 notes
    var t1_scope = dm.arenas.decls.get_signature(t1_d).members_scope
    var clash_member = dm.arenas.scopes.lookup_local(
        t1_scope, dm.arenas.interner.intern("clash")
    )[0]
    var dia_cid = ConformanceId.INVALID
    var dia_confs = dm.arenas.conformances.conformances_for_target(dia_bad_d)
    for i in range(len(dia_confs)):
        var tr = dm.arenas.conformances.get(dia_confs[i]).spec.trait_ref
        if dm.arenas.traits.get(tr).decl == t1_d:
            dia_cid = dia_confs[i]
            break
    assert_false(
        Bool(
            resolve_conformance_member(
                dm, dm_diag, ectx, m4, dia_cid, clash_member
            )
        )
    )
    assert_true(_has_diag(dm_diag, "diamond-default-conflict"))
    var found_two_notes = False
    for i in range(len(dm_diag.records)):
        if dm_diag.records[i].code == "diamond-default-conflict":
            if len(dm_diag.records[i].notes) == 2:
                found_two_notes = True
    assert_true(found_two_notes)


# ==============================================================================
# 6. __extension Validation & MOCO-522 Orphan Rules
# ==============================================================================


def test_traits_extension_moco522_orphan_and_collisions() raises:
    # 1. Invalid clauses & member collision
    var src_col = (
        "trait Dummy:\n    pass\n"
        "struct Holder:\n"
        "    var val: Int\n"
        "    def ok_m(self) -> Int: return 1\n"
        "__extension Holder[T](Dummy):\n"
        "    pass\n"
        "__extension Holder(Dummy where True):\n"
        "    pass\n"
        "__extension Holder(Dummy):\n"
        "    def val(self) -> Int: return 2\n"
        "__extension Holder(Dummy):\n"
        "    def ok_m(self, x: Int) -> Int: return x\n"
    )
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "ext_col.mojo", src_col, fid, fdecl, mscope
    )
    var ext_sym = dm.arenas.interner.intern("extension:Holder")
    var exts = dm.arenas.scopes.lookup_local(mscope, ext_sym)
    # Parser already rejects `__extension Holder[T]` with E-PARSE-UNEXPECTED-PARAMS
    assert_true(_has_diag(dm_diag, "E-PARSE-UNEXPECTED-PARAMS"))
    assert_equal(len(exts), 3)

    # Also verify validate_extension_decl catches explicit type parameters on synthetic extension decls
    var syn_param = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.body,
            dm.arenas.interner.intern("T"),
            DeclId.INVALID,
            ModuleId.INVALID,
            mscope,
            FileSpan(fid, 0, 1),
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var syn_ext = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.extension_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            ext_sym,
            fdecl,
            ModuleId.INVALID,
            mscope,
            FileSpan(fid, 0, 1),
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var holder_d = _find_decl_in_scope(dm, mscope, "Holder").value()
    _ = dm.resolve_decl_signature(dm_diag, holder_d, FileSpan.INVALID)
    var holder_tid = dm.arenas.decls.get_signature(holder_d).type_id
    _ = dm.arenas.decls.set_signature(
        syn_ext,
        DeclSignature(
            syn_ext,
            holder_tid,
            dm.arenas.decls.push_decl_ids(ImmSpan([syn_param])),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            dm.arenas.scopes.create_scope(
                ScopeKind.extension_scope, mscope, syn_ext
            ),
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    var e_syn = validate_extension_decl(dm, dm_diag, syn_ext)
    assert_true(Bool(e_syn))
    assert_true(_has_diag(dm_diag, "extension-invalid-clause"))

    var e0 = validate_extension_decl(dm, dm_diag, exts[0])
    assert_true(Bool(e0))

    var e1 = validate_extension_decl(dm, dm_diag, exts[1])
    assert_true(Bool(e1))
    assert_true(_has_diag(dm_diag, "extension-member-conflict"))

    var e2 = validate_extension_decl(dm, dm_diag, exts[2])
    assert_false(Bool(e2))

    # 2. MOCO-522 Orphan Rule across multi-module DeclMaterializer
    var dm_o = DeclMaterializer()
    var dm_o_diag = DiagnosticEngine()
    _ = dm_o.pg.ensure_top_level(dm_o.arenas)
    var top_d = dm_o.pg.top_level_decl
    var s_sym_m = dm_o.arenas.interner.intern("s_mod")
    var t_sym_m = dm_o.arenas.interner.intern("t_mod")
    var c_sym_m = dm_o.arenas.interner.intern("c_mod")
    var mod_s = dm_o.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            dm_o.pg.top_level_scope,
            SliceSpan.EMPTY,
            ModuleSpec(
                ModuleSpecKind.source_module,
                dm_o.arenas.interner.intern("s_mod.mojo"),
                s_sym_m,
                SliceSpan.EMPTY,
            ),
            ModuleId.INVALID,
        )
    )
    var mod_t = dm_o.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            dm_o.pg.top_level_scope,
            SliceSpan.EMPTY,
            ModuleSpec(
                ModuleSpecKind.source_module,
                dm_o.arenas.interner.intern("t_mod.mojo"),
                t_sym_m,
                SliceSpan.EMPTY,
            ),
            ModuleId.INVALID,
        )
    )
    var mod_c = dm_o.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            dm_o.pg.top_level_scope,
            SliceSpan.EMPTY,
            ModuleSpec(
                ModuleSpecKind.source_module,
                dm_o.arenas.interner.intern("c_mod.mojo"),
                c_sym_m,
                SliceSpan.EMPTY,
            ),
            ModuleId.INVALID,
        )
    )

    var fid_s = dm_o.files.register_file(
        "s_mod.mojo",
        "struct S:\n    var x: Int\n",
        mod_s,
        dm_o.arenas.interner,
    )
    var fd_s = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_s,
        mod_s,
        dm_o.arenas.interner.intern("s_mod"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_s = dm_o.arenas.decls.get_signature(fd_s).members_scope

    var fid_t = dm_o.files.register_file(
        "t_mod.mojo",
        "trait MyTrait:\n    pass\n__extension S(MyTrait):\n    pass\n",
        mod_t,
        dm_o.arenas.interner,
    )
    var fd_t = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_t,
        mod_t,
        dm_o.arenas.interner.intern("t_mod"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_t = dm_o.arenas.decls.get_signature(fd_t).members_scope

    var fid_c = dm_o.files.register_file(
        "c_mod.mojo",
        "trait OtherTrait:\n    pass\n__extension S(OtherTrait):\n    pass\n",
        mod_c,
        dm_o.arenas.interner,
    )
    var fd_c = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_c,
        mod_c,
        dm_o.arenas.interner.intern("c_mod"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_c = dm_o.arenas.decls.get_signature(fd_c).members_scope

    # Also test a third-party orphan extension in c_mod targeting S(ForeignTrait) where ForeignTrait is in mod_t!
    var fid_c2 = dm_o.files.register_file(
        "c2_mod.mojo",
        "trait ForeignTrait:\n    pass\n",
        mod_t,
        dm_o.arenas.interner,
    )
    var fd_c2 = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_c2,
        mod_t,
        dm_o.arenas.interner.intern("t_mod2"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_c2 = dm_o.arenas.decls.get_signature(fd_c2).members_scope

    # Bind S into sc_t and sc_c so extension target resolves
    var s_decl = _find_decl_in_scope(dm_o, sc_s, "S").value()
    var s_sym = dm_o.arenas.interner.intern("S")
    dm_o.arenas.scopes.bind(sc_t, s_sym, s_decl)
    dm_o.arenas.scopes.bind(sc_c, s_sym, s_decl)

    var my_tr_decl = _find_decl_in_scope(dm_o, sc_t, "MyTrait").value()
    var ft_decl = _find_decl_in_scope(dm_o, sc_c2, "ForeignTrait").value()
    _ = dm_o.resolve_decl_signature(dm_o_diag, s_decl, FileSpan.INVALID)
    _ = dm_o.resolve_decl_signature(dm_o_diag, my_tr_decl, FileSpan.INVALID)
    _ = dm_o.resolve_decl_signature(dm_o_diag, ft_decl, FileSpan.INVALID)

    var ext_s_t = dm_o.arenas.scopes.lookup_local(
        sc_t, dm_o.arenas.interner.intern("extension:S")
    )[0]
    var ext_s_c = dm_o.arenas.scopes.lookup_local(
        sc_c, dm_o.arenas.interner.intern("extension:S")
    )[0]
    _ = validate_extension_decl(dm_o, dm_o_diag, ext_s_t)
    _ = validate_extension_decl(dm_o, dm_o_diag, ext_s_c)

    var my_tr_tid = dm_o.arenas.decls.get_signature(my_tr_decl).type_id
    var my_tr_ref = TraitRefId.INVALID
    if case .meta_type(ut) = dm_o.arenas.types.get(my_tr_tid).kind:
        if case .trait_type(tr) = dm_o.arenas.types.get(ut).kind:
            my_tr_ref = tr

    # Orphan extensions for S(MyTrait) include ext_s_t (in trait's module) and EXCLUDE ext_s_c (in third-party c_mod)
    var orphan_ok = collect_orphan_extensions(
        dm_o, dm_o_diag, s_decl, my_tr_ref
    )
    assert_true(ext_s_t in orphan_ok)
    assert_false(ext_s_c in orphan_ok)

    # Lexical extensions in c_mod include ext_s_c for method lookup
    var lex_c = collect_lexical_extensions(dm_o, dm_o_diag, sc_c, s_decl, s_sym)
    assert_true(ext_s_c in lex_c)

    # S conforms to MyTrait (from t_mod), does NOT conform to ForeignTrait via c_mod
    var ectx = EvalContext()
    var s_tid = dm_o.arenas.decls.get_signature(s_decl).type_id
    assert_equal(
        check_trait_conformance_sema(
            dm_o, dm_o_diag, ectx, s_tid, my_tr_tid
        ).verdict,
        TriBool.yes,
    )
    var ft_tid = dm_o.arenas.decls.get_signature(ft_decl).type_id
    assert_equal(
        check_trait_conformance_sema(
            dm_o, dm_o_diag, ectx, s_tid, ft_tid
        ).verdict,
        TriBool.no,
    )


# ==============================================================================
# 7. Some[Trait], upcast/downcast, merge_two_metatype_bounds, Cache Safety
# ==============================================================================


def test_traits_some_trait_upcast_downcast_merge_and_cache_safety() raises:
    var src = (
        "trait AnyType:\n    pass\n"
        "trait Movable:\n    pass\n"
        "trait Copyable(Movable):\n    pass\n"
        "trait ReadTrait:\n"
        "    def read_val(self) -> Int: ...\n"
        "struct Good(ReadTrait, Copyable):\n"
        "    def read_val(self) -> Int: return 1\n"
        'struct NoCopy(not Copyable else "explicit no-copy"):\n'
        "    pass\n"
        "struct CondBox[T: AnyType](Copyable where conforms_to(T, Copyable)):\n"
        "    pass\n"
    )
    var fid = FileId.INVALID
    var fdecl = DeclId.INVALID
    var mscope = ScopeId.INVALID
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(
        dm_diag, "some_merge.mojo", src, fid, fdecl, mscope
    )
    var ectx = EvalContext()
    var inl = ApplyInlinerMemo()
    var m4 = M4InferenceState()

    var read_d = _find_decl_in_scope(dm, mscope, "ReadTrait").value()
    var copy_d = _find_decl_in_scope(dm, mscope, "Copyable").value()
    var good_d = _find_decl_in_scope(dm, mscope, "Good").value()
    var nocopy_d = _find_decl_in_scope(dm, mscope, "NoCopy").value()
    var condbox_d = _find_decl_in_scope(dm, mscope, "CondBox").value()
    for sd in [read_d, copy_d, good_d, nocopy_d, condbox_d]:
        _ = register_struct_and_injected_conformances(
            dm, dm_diag, ectx, inl, sd
        )

    var read_tid = dm.arenas.decls.get_signature(read_d).type_id
    var read_inner = read_tid
    if case .meta_type(ut) = dm.arenas.types.get(read_tid).kind:
        read_inner = ut
    var read_tref = TraitRefId.INVALID
    if case .trait_type(tr) = dm.arenas.types.get(read_inner).kind:
        read_tref = tr

    var copy_tid = dm.arenas.decls.get_signature(copy_d).type_id
    var copy_inner = copy_tid
    if case .meta_type(ut) = dm.arenas.types.get(copy_tid).kind:
        copy_inner = ut
    var copy_tref = TraitRefId.INVALID
    if case .trait_type(tr) = dm.arenas.types.get(copy_inner).kind:
        copy_tref = tr

    # 1. Some[ReadTrait] member lookup & runtime existential rejection
    var some_read = dm.arenas.types.intern(TypeKind.some_trait(read_inner))
    var hit = resolve_some_trait_member(
        dm, dm_diag, ectx, m4, some_read, dm.arenas.interner.intern("read_val")
    )
    assert_true(Bool(hit))
    var miss = resolve_some_trait_member(
        dm, dm_diag, ectx, m4, some_read, dm.arenas.interner.intern("missing")
    )
    assert_false(Bool(miss))
    var ex_err = check_existential_usage(
        dm, dm_diag, some_read, "var type", FileSpan.INVALID
    )
    assert_true(Bool(ex_err))
    assert_true(_has_diag(dm_diag, "existential-not-supported"))

    # 2. emit_metatype_to_trait_conversion: upcast / downcast / rejected
    var def_ctx = DeferredTypingContext()
    var good_tid = dm.arenas.decls.get_signature(good_d).type_id
    if case .meta_type(ug) = dm.arenas.types.get(good_tid).kind:
        good_tid = ug
    var good_pe = dm.arenas.param_exprs.make_type(good_tid)
    var up = emit_metatype_to_trait_conversion(
        dm, dm_diag, ectx, def_ctx, good_pe, good_tid, read_tref
    )
    assert_equal(up.kind, MetatypeConversionKind.upcast)

    var sym_t = dm.arenas.types.intern(TypeKind.param_decl_type(DeclId(99)))
    var sym_pe = dm.arenas.param_exprs.make_type(sym_t)
    var down = emit_metatype_to_trait_conversion(
        dm, dm_diag, ectx, def_ctx, sym_pe, sym_t, read_tref
    )
    assert_equal(down.kind, MetatypeConversionKind.downcast)
    assert_equal(len(def_ctx.deferred_constraints), 1)

    var nc_tid = dm.arenas.decls.get_signature(nocopy_d).type_id
    if case .meta_type(un) = dm.arenas.types.get(nc_tid).kind:
        nc_tid = un
    var nc_pe = dm.arenas.param_exprs.make_type(nc_tid)
    var rej = emit_metatype_to_trait_conversion(
        dm, dm_diag, ectx, def_ctx, nc_pe, nc_tid, copy_tref
    )
    assert_equal(rej.kind, MetatypeConversionKind.rejected)
    assert_true(_has_diag(dm_diag, "trait-not-implemented"))

    # 3. merge_two_metatype_bounds: CondBox[NoCopy] & Good drops Copyable; CondBox[Good] & Good keeps Copyable
    var cb_nc_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            condbox_d,
            dm.arenas.types.intern_param_slice(ImmSpan([nc_pe])),
        )
    )
    var cb_good_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            condbox_d,
            dm.arenas.types.intern_param_slice(ImmSpan([good_pe])),
        )
    )
    var m_drop = merge_two_metatype_bounds(
        dm, dm_diag, ectx, m4, cb_nc_tid, good_tid
    )
    assert_equal(
        check_trait_conformance_sema(
            dm, dm_diag, ectx, m_drop, copy_tid
        ).verdict,
        TriBool.no,
    )
    var m_keep = merge_two_metatype_bounds(
        dm, dm_diag, ectx, m4, cb_good_tid, good_tid
    )
    assert_equal(
        check_trait_conformance_sema(
            dm, dm_diag, ectx, m_keep, copy_tid
        ).verdict,
        TriBool.yes,
    )

    # 4. should_use_conformance_cache gate
    assert_false(should_use_conformance_cache(True, False, False, TriBool.yes))
    assert_false(should_use_conformance_cache(False, True, False, TriBool.yes))
    assert_false(should_use_conformance_cache(False, False, True, TriBool.yes))
    assert_false(
        should_use_conformance_cache(False, False, False, TriBool.unknown)
    )
    assert_true(should_use_conformance_cache(False, False, False, TriBool.yes))
    assert_true(should_use_conformance_cache(False, False, False, TriBool.no))


# ==============================================================================
# 8. Remaining TypeList / ParameterList AST Combinator Wiring (comptime_cf.mojo)
# ==============================================================================


def test_comptime_cf_all_remaining_typelist_paramlist_combinators() raises:
    var root = "build/test_tmp_m4a_combinators"
    _rm_rf_tmp(root)
    makedirs(root, exist_ok=True)
    try:
        var std_path_opt = find_default_std_mojoc_path()
        if not std_path_opt:
            # Skip only if environment lacks std.mojoc (should always exist in pixi)
            return

        var comb_src = (
            "from std.builtin.variadics import ParameterList,"
            " TypeList\n\n@fieldwise_init\nstruct Boxed[T: AnyType](Copyable,"
            " Deinitable):\n    var v: Int\n\ncomptime WrapBox[T: AnyType] ="
            " Boxed[T]\ncomptime IsInt[T: AnyType]: Bool = T == Int\ncomptime"
            " KeepEvenIdx[Elt: AnyType, idx: Int]: Bool = idx % 2 =="
            " 0\ncomptime IncOne[i: Int]: Int = i + 1\ncomptime ToInt[T:"
            " AnyType]: Int = 1 if T == Int else 2\ncomptime PickIdxType[i:"
            " Int] = Int if i % 2 == 0 else String\ncomptime SumAcc[acc: Int,"
            " elem: Int]: Int = acc + elem\ncomptime SumWithIdx[acc: Int, elem:"
            " Int, idx: Int]: Int = acc + elem + idx\ncomptime _PickNth[xs:"
            " ParameterList, i: Int]: Int = xs[i]\n\ndef main():\n    comptime"
            " Ts = TypeList.of[Trait=AnyType, Int, String, Float64]()\n   "
            " comptime Empty = TypeList.empty_of[AnyType]()\n\n    # 1. any /"
            " all\n    comptime assert Empty.all[IsInt]() == True\n    comptime"
            " assert Empty.any[IsInt]() == False\n    comptime assert"
            " Ts.any[IsInt]() == True\n    comptime assert Ts.all[IsInt]() =="
            " False\n\n    # 2. filter_idx, slice, reverse, size/length,"
            " get/__getitem_param__\n    comptime EvenTs ="
            " Ts.filter_idx[KeepEvenIdx]()\n    comptime assert EvenTs.length"
            " == 2\n    comptime assert EvenTs.size == 2\n    comptime assert"
            " EvenTs[0] == Int\n    comptime assert EvenTs[1] == Float64\n   "
            " comptime assert Ts.slice[1, 2]().length == 1\n    comptime assert"
            " Ts.slice[1, 2]().__getitem_param__[0] == String\n    comptime"
            " assert Ts.reverse.__getitem_param__[0] == Float64\n    comptime"
            " assert len(Ts) == 3\n\n    # 3. map (bare + ()), map_to_values,"
            " map_to_type\n    comptime MappedBare = Ts.map[ToTrait=AnyType,"
            " WrapBox]\n    comptime assert MappedBare()[0] == Boxed[Int]\n   "
            " comptime MappedCall = Ts.map[ToTrait=AnyType, WrapBox]()\n   "
            " comptime assert MappedCall[1] == Boxed[String]\n    comptime"
            " ValMapped = Ts.map_to_values[ValueType=Int, ToInt]()\n   "
            " comptime assert ValMapped[0] == 1\n    comptime assert"
            " ValMapped[1] == 2\n\n    # 4. tabulate, splat, _concat, reduce,"
            " reduce_idx, map_to_type\n    comptime TabTypes ="
            " TypeList.tabulate[2, PickIdxType]\n    comptime assert"
            " TabTypes()[0] == Int\n    comptime assert TabTypes()[1] =="
            " String\n    comptime SplatTypes = TypeList.splat[Trait=AnyType,"
            " 3, Int]()\n    comptime assert SplatTypes.length == 3\n   "
            " comptime assert SplatTypes[2] == Int\n    comptime CatTypes ="
            " TypeList._concat[Ts.values, TabTypes().values]\n    comptime"
            " assert CatTypes().length == 5\n    comptime Ps ="
            " ParameterList.tabulate[3, IncOne]()\n    comptime assert Ps[0] =="
            " 1\n    comptime assert Ps[2] == 3\n    comptime BackToTypes ="
            " Ps.map_to_type[Trait=AnyType, PickIdxType]()\n    comptime assert"
            " BackToTypes[0] == String\n    comptime assert BackToTypes[1] =="
            " Int\n    comptime Total = Ps.reduce[0, SumAcc]()\n    comptime"
            " assert Total == 6\n    comptime TotalIdx = Ps.reduce_idx[0,"
            " SumWithIdx]()\n    comptime assert TotalIdx == 9\n\n    # 5."
            " Partial generator `_` hole inside tabulate\n    comptime Picked ="
            " ParameterList.tabulate[2, _PickNth[Ps.values, _]]\n    comptime"
            " assert Picked()[0] == 1\n    comptime assert Picked()[1] == 2\n"
        )
        var p_ok = join(root, "comb_ok.mojo")
        _write_tmp_text(p_ok, comb_src)
        var cfg = CheckerConfig()
        var paths: List[String] = [p_ok]
        var srcs: List[String] = [comb_src]
        var res = check_files(cfg, paths^, srcs^)
        assert_equal(
            res.error_count,
            0,
            msg="Expected 0 errors on all TypeList/ParameterList combinators",
        )
    finally:
        _rm_rf_tmp(root)


def test_traits_generic_fn_witness_matching_and_diamond_override() raises:
    # Fix B.1 & B.2: Generic trait method [...] param matching + linear override vs 3-trait diamond
    var root = "build/test_tmp_m4a_r2_traits_witness_diamond"
    _rm_rf_tmp(root)
    makedirs(root, exist_ok=True)
    try:
        var std_hdr = detect_active_std_mojoc_header()
        if not std_hdr:
            return
        var src_ok = String(
            "trait Combinable:\n"
            "    def combine[U: AnyType](self, other: Self, x: U) -> U: ...\n\n"
            "struct GoodComb(Combinable):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int):\n"
            "        self.v = v\n"
            "    def combine[U: AnyType](self, other: Self, x: U) -> U:\n"
            "        return x\n\n"
            "trait BaseL:\n"
            "    def f(self) -> Int:\n"
            "        return 1\n\n"
            "trait DerivedL(BaseL):\n"
            "    def f(self) -> Int:\n"
            "        return 2\n\n"
            "struct GoodL(DerivedL):\n"
            "    def __init__(out self):\n"
            "        pass\n"
        )
        var p_ok = join(root, "witness_diamond_ok.mojo")
        _write_tmp_text(p_ok, src_ok)
        var cfg = CheckerConfig()
        var paths_ok: List[String] = [p_ok]
        var srcs_ok: List[String] = [src_ok]
        var res_ok = check_files(cfg, paths_ok^, srcs_ok^)
        assert_equal(
            res_ok.error_count,
            0,
            msg="Generic witness + linear trait override should pass cleanly",
        )

        # Bad generic witness parameter kind ([N: Int] vs [S: String] / kw_only name / arity)
        # + 3-trait abstract-root diamond conflict: verified directly via resolve_conformance_member
        var src_w = String(
            "trait AnyType:\n"
            "    pass\n"
            "struct Int:\n"
            "    pass\n"
            "struct String:\n"
            "    pass\n"
            "trait Combinable:\n"
            "    def combine[U: AnyType](self, other: Self, x: U) -> U: ...\n"
            "struct GoodComb(Combinable):\n"
            "    def combine[U: AnyType](self, other: Self, x: U) -> U:\n"
            "        return x\n"
            "trait GenParamTrait:\n"
            "    def gf[N: Int](self) -> Int: ...\n"
            "struct BadKind(GenParamTrait):\n"
            "    def gf[S: String](self) -> Int:\n"
            "        return 0\n"
            "trait KwParamTrait:\n"
            "    def kwf[*, tag: Int](self) -> Int: ...\n"
            "struct BadKw(KwParamTrait):\n"
            "    def kwf[*, label: Int](self) -> Int:\n"
            "        return 0\n"
            "trait ArityTrait:\n"
            "    def af[N: Int](self) -> Int: ...\n"
            "struct BadArity(ArityTrait):\n"
            "    def af[N: Int, M: Int](self) -> Int:\n"
            "        return 0\n"
            "trait BaseL:\n"
            "    def f(self) -> Int:\n"
            "        return 1\n"
            "trait DerivedL(BaseL):\n"
            "    def f(self) -> Int:\n"
            "        return 2\n"
            "struct GoodL(DerivedL):\n"
            "    pass\n"
            "trait T1A:\n"
            "    def f(self) -> Int: ...\n"
            "trait T2D(T1A):\n"
            "    def f(self) -> Int:\n"
            "        return 1\n"
            "trait T3D(T1A):\n"
            "    def f(self) -> Int:\n"
            "        return 2\n"
            "struct S3Bad(T2D, T3D):\n"
            "    pass\n"
        )
        var fid_w = FileId.INVALID
        var fd_w = DeclId.INVALID
        var sc_w = ScopeId.INVALID
        var dm_w_diag = DiagnosticEngine()
        var dm_w = _setup_dm_from_src(
            dm_w_diag, "witness_dia.mojo", src_w, fid_w, fd_w, sc_w
        )
        var ectx_w = EvalContext()
        var inl_w = ApplyInlinerMemo()
        var m4_w = M4InferenceState()
        var comb_tr = _find_decl_in_scope(dm_w, sc_w, "Combinable").value()
        var gcomb_d = _find_decl_in_scope(dm_w, sc_w, "GoodComb").value()
        var gtr_d = _find_decl_in_scope(dm_w, sc_w, "GenParamTrait").value()
        var bkind_d = _find_decl_in_scope(dm_w, sc_w, "BadKind").value()
        var kwtr_d = _find_decl_in_scope(dm_w, sc_w, "KwParamTrait").value()
        var bkw_d = _find_decl_in_scope(dm_w, sc_w, "BadKw").value()
        var atr_d = _find_decl_in_scope(dm_w, sc_w, "ArityTrait").value()
        var barity_d = _find_decl_in_scope(dm_w, sc_w, "BadArity").value()
        var basel_d = _find_decl_in_scope(dm_w, sc_w, "BaseL").value()
        var derl_d = _find_decl_in_scope(dm_w, sc_w, "DerivedL").value()
        var goodl_d = _find_decl_in_scope(dm_w, sc_w, "GoodL").value()
        var t1a_d = _find_decl_in_scope(dm_w, sc_w, "T1A").value()
        var t2d_d = _find_decl_in_scope(dm_w, sc_w, "T2D").value()
        var t3d_d = _find_decl_in_scope(dm_w, sc_w, "T3D").value()
        var s3bad_d = _find_decl_in_scope(dm_w, sc_w, "S3Bad").value()
        var any_w = _find_decl_in_scope(dm_w, sc_w, "AnyType").value()
        for sd in [
            any_w,
            comb_tr,
            gcomb_d,
            gtr_d,
            bkind_d,
            kwtr_d,
            bkw_d,
            atr_d,
            barity_d,
            basel_d,
            derl_d,
            goodl_d,
            t1a_d,
            t2d_d,
            t3d_d,
            s3bad_d,
        ]:
            _ = register_struct_and_injected_conformances(
                dm_w, dm_w_diag, ectx_w, inl_w, sd
            )
            _ = dm_w.materialize_decl_body(dm_w_diag, sd, FileSpan.INVALID)

        def _find_cid(
            dm_arg: DeclMaterializer, st: DeclId, tr_d: DeclId
        ) -> ConformanceId:
            var cs = dm_arg.arenas.conformances.conformances_for_target(st)
            for ci in range(len(cs)):
                var tr = dm_arg.arenas.conformances.get(cs[ci]).spec.trait_ref
                if dm_arg.arenas.traits.get(tr).decl == tr_d:
                    return cs[ci]
            return ConformanceId.INVALID

        var comb_mem = _find_decl_in_scope(
            dm_w,
            dm_w.arenas.decls.get_signature(comb_tr).members_scope,
            "combine",
        ).value()
        var gcomb_cid = _find_cid(dm_w, gcomb_d, comb_tr)
        assert_true(
            Bool(
                resolve_conformance_member(
                    dm_w, dm_w_diag, ectx_w, m4_w, gcomb_cid, comb_mem
                )
            )
        )

        var gf_mem = _find_decl_in_scope(
            dm_w, dm_w.arenas.decls.get_signature(gtr_d).members_scope, "gf"
        ).value()
        var bkind_cid = _find_cid(dm_w, bkind_d, gtr_d)
        assert_false(
            Bool(
                resolve_conformance_member(
                    dm_w, dm_w_diag, ectx_w, m4_w, bkind_cid, gf_mem
                )
            )
        )

        var kwf_mem = _find_decl_in_scope(
            dm_w, dm_w.arenas.decls.get_signature(kwtr_d).members_scope, "kwf"
        ).value()
        var bkw_cid = _find_cid(dm_w, bkw_d, kwtr_d)
        assert_false(
            Bool(
                resolve_conformance_member(
                    dm_w, dm_w_diag, ectx_w, m4_w, bkw_cid, kwf_mem
                )
            )
        )

        var af_mem = _find_decl_in_scope(
            dm_w, dm_w.arenas.decls.get_signature(atr_d).members_scope, "af"
        ).value()
        var barity_cid = _find_cid(dm_w, barity_d, atr_d)
        assert_false(
            Bool(
                resolve_conformance_member(
                    dm_w, dm_w_diag, ectx_w, m4_w, barity_cid, af_mem
                )
            )
        )

        # Linear override DerivedL(BaseL) resolves to DerivedL.f without diamond conflict
        var f_basel = _find_decl_in_scope(
            dm_w, dm_w.arenas.decls.get_signature(basel_d).members_scope, "f"
        ).value()
        var f_derl = _find_decl_in_scope(
            dm_w, dm_w.arenas.decls.get_signature(derl_d).members_scope, "f"
        ).value()
        var goodl_cid = _find_cid(dm_w, goodl_d, derl_d)
        var gl_w = resolve_conformance_member(
            dm_w, dm_w_diag, ectx_w, m4_w, goodl_cid, f_basel
        )
        assert_true(Bool(gl_w))
        assert_equal(gl_w.value().impl_decl, f_derl)
        assert_false(_has_diag(dm_w_diag, "diamond-default-conflict"))

        # 3-trait abstract-root diamond conflict: T1A (abstract), T2D(T1A) default, T3D(T1A) default
        var f_t1a = _find_decl_in_scope(
            dm_w, dm_w.arenas.decls.get_signature(t1a_d).members_scope, "f"
        ).value()
        var s3_cid = _find_cid(dm_w, s3bad_d, t2d_d)
        assert_false(
            Bool(
                resolve_conformance_member(
                    dm_w, dm_w_diag, ectx_w, m4_w, s3_cid, f_t1a
                )
            )
        )
        var saw_diamond = False
        for i in range(len(dm_w_diag.records)):
            if (
                dm_w_diag.is_committed[i]
                and not dm_w_diag.is_discarded[i]
                and dm_w_diag.records[i].code == "diamond-default-conflict"
            ):
                saw_diamond = True
                assert_true(len(dm_w_diag.records[i].notes) >= 2)
        assert_true(saw_diamond)
    finally:
        _rm_rf_tmp(root)


def test_traits_metatype_merge_unknown_logical_or_and_orphan_ancestor() raises:
    # Fix B.3: Unknown condition dropped (not promoted to Derived) + logical_or disjunctive conformances
    var fid = FileId.INVALID
    var fd = DeclId.INVALID
    var sc = ScopeId.INVALID
    var src = String(
        "trait AnyType:\n"
        "    pass\n"
        "struct Int:\n"
        "    pass\n"
        "struct String:\n"
        "    pass\n"
        "trait Parent:\n"
        "    pass\n"
        "trait Derived(Parent):\n"
        "    pass\n"
        "trait D1(Parent):\n"
        "    pass\n"
        "trait D2(Parent):\n"
        "    pass\n"
        "struct Good(Derived):\n"
        "    pass\n"
        "struct CondBox[U: AnyType](Derived where U == Int):\n"
        "    pass\n"
        "struct Disj[U: AnyType](Parent where U == Int):\n"
        "    pass\n"
        "__extension Disj(Parent where U == String):\n"
        "    pass\n"
        "struct Probe[U: AnyType]:\n"
        "    pass\n"
    )
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(dm_diag, "m_bounds.mojo", src, fid, fd, sc)
    var eval_ctx = EvalContext()
    var inliner = ApplyInlinerMemo()
    var m4 = M4InferenceState()

    var any_d = _find_decl_in_scope(dm, sc, "AnyType").value()
    var int_d = _find_decl_in_scope(dm, sc, "Int").value()
    var str_d = _find_decl_in_scope(dm, sc, "String").value()
    var parent_d = _find_decl_in_scope(dm, sc, "Parent").value()
    var derived_d = _find_decl_in_scope(dm, sc, "Derived").value()
    var d1_d = _find_decl_in_scope(dm, sc, "D1").value()
    var d2_d = _find_decl_in_scope(dm, sc, "D2").value()
    var good_d = _find_decl_in_scope(dm, sc, "Good").value()
    var cond_d = _find_decl_in_scope(dm, sc, "CondBox").value()
    var disj_d = _find_decl_in_scope(dm, sc, "Disj").value()
    var probe_d = _find_decl_in_scope(dm, sc, "Probe").value()
    for sd in [
        any_d,
        int_d,
        str_d,
        parent_d,
        derived_d,
        d1_d,
        d2_d,
        good_d,
        cond_d,
        disj_d,
        probe_d,
    ]:
        _ = register_struct_and_injected_conformances(
            dm, dm_diag, eval_ctx, inliner, sd
        )
    var ext_disj = dm.arenas.scopes.lookup_local(
        sc, dm.arenas.interner.intern("extension:Disj")
    )[0]
    _ = validate_extension_decl(dm, dm_diag, ext_disj)

    var parent_meta_tid = dm.arenas.decls.get_signature(parent_d).type_id
    var derived_meta_tid = dm.arenas.decls.get_signature(derived_d).type_id

    var probe_p0 = dm.arenas.decls.decl_ids_view(
        dm.arenas.decls.get_signature(probe_d).param_decls
    )[0]
    var probe_p0_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(probe_p0, dm.arenas.types.type_type())
    )
    var good_tid = dm.arenas.decls.get_signature(good_d).type_id
    if case .meta_type(ug) = dm.arenas.types.get(good_tid).kind:
        good_tid = ug
    var cond_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            cond_d,
            dm.arenas.types.intern_param_slice(ImmSpan([probe_p0_pe])),
        )
    )
    var disj_tid = dm.arenas.types.intern(
        TypeKind.struct_type(
            disj_d,
            dm.arenas.types.intern_param_slice(ImmSpan([probe_p0_pe])),
        )
    )

    # Without U == Int, merging CondBox[U] and Good must drop Derived (only AnyType remains)
    var merged_unknown = merge_two_metatype_bounds(
        dm, dm_diag, eval_ctx, m4, cond_tid, good_tid
    )
    assert_false(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx, merged_unknown, derived_meta_tid
        ).verdict
        == TriBool.yes
    )
    var cond_res = merge_two_metatype_bounds_with_conditions(
        dm, dm_diag, eval_ctx, m4, cond_tid, good_tid
    )
    assert_true(len(cond_res[1]) >= 1)

    # With U == Int in WhereAssumptionSet, CondBox[U] satisfies Derived so Derived survives merge
    var int_tid = dm.arenas.decls.get_signature(int_d).type_id
    if case .meta_type(ui) = dm.arenas.types.get(int_tid).kind:
        int_tid = ui
    var str_tid = dm.arenas.decls.get_signature(str_d).type_id
    if case .meta_type(us) = dm.arenas.types.get(str_tid).kind:
        str_tid = us
    var int_pe = dm.arenas.param_exprs.make_type(int_tid)
    var str_pe = dm.arenas.param_exprs.make_type(str_tid)
    var eval_ctx_i = EvalContext()
    eval_ctx_i.assumptions.union_eq(probe_p0_pe, int_pe)
    var merged_with_int = merge_two_metatype_bounds(
        dm, dm_diag, eval_ctx_i, m4, cond_tid, good_tid
    )
    assert_true(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx_i, merged_with_int, derived_meta_tid
        ).verdict
        == TriBool.yes
    )

    # Disj[U] under U == String: struct conformance (U == Int) is Unknown/False, ext conformance (U == String) is True -> logical_or proves Parent
    var eval_ctx_s = EvalContext()
    eval_ctx_s.assumptions.union_eq(probe_p0_pe, str_pe)
    var merged_disj = merge_two_metatype_bounds(
        dm, dm_diag, eval_ctx_s, m4, disj_tid, good_tid
    )
    assert_true(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx_s, merged_disj, parent_meta_tid
        ).verdict
        == TriBool.yes
    )

    # Fix B.4: MOCO-522 orphan rule for inherited ancestor via extension
    var dm_o = DeclMaterializer()
    var dm_o_diag = DiagnosticEngine()
    _ = dm_o.pg.ensure_top_level(dm_o.arenas)
    var top_d = dm_o.pg.top_level_decl
    var mod_s = dm_o.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            dm_o.pg.top_level_scope,
            SliceSpan.EMPTY,
            ModuleSpec(
                ModuleSpecKind.source_module,
                dm_o.arenas.interner.intern("mod_s.mojo"),
                dm_o.arenas.interner.intern("mod_s"),
                SliceSpan.EMPTY,
            ),
            ModuleId.INVALID,
        )
    )
    var mod_p = dm_o.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            dm_o.pg.top_level_scope,
            SliceSpan.EMPTY,
            ModuleSpec(
                ModuleSpecKind.source_module,
                dm_o.arenas.interner.intern("mod_p.mojo"),
                dm_o.arenas.interner.intern("mod_p"),
                SliceSpan.EMPTY,
            ),
            ModuleId.INVALID,
        )
    )
    var mod_t = dm_o.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            dm_o.pg.top_level_scope,
            SliceSpan.EMPTY,
            ModuleSpec(
                ModuleSpecKind.source_module,
                dm_o.arenas.interner.intern("mod_t.mojo"),
                dm_o.arenas.interner.intern("mod_t"),
                SliceSpan.EMPTY,
            ),
            ModuleId.INVALID,
        )
    )
    var mod_c = dm_o.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            dm_o.pg.top_level_scope,
            SliceSpan.EMPTY,
            ModuleSpec(
                ModuleSpecKind.source_module,
                dm_o.arenas.interner.intern("mod_c.mojo"),
                dm_o.arenas.interner.intern("mod_c"),
                SliceSpan.EMPTY,
            ),
            ModuleId.INVALID,
        )
    )

    var fid_s = dm_o.files.register_file(
        "mod_s.mojo",
        "struct S:\n    var x: Int\nstruct S2:\n    var x: Int\n",
        mod_s,
        dm_o.arenas.interner,
    )
    var fd_s = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_s,
        mod_s,
        dm_o.arenas.interner.intern("mod_s"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_s = dm_o.arenas.decls.get_signature(fd_s).members_scope

    var fid_p = dm_o.files.register_file(
        "mod_p.mojo",
        "trait Parent:\n    pass\n",
        mod_p,
        dm_o.arenas.interner,
    )
    var fd_p = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_p,
        mod_p,
        dm_o.arenas.interner.intern("mod_p"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_p = dm_o.arenas.decls.get_signature(fd_p).members_scope

    var fid_t = dm_o.files.register_file(
        "mod_t.mojo",
        "trait Derived(Parent):\n    pass\n__extension S(Derived):\n    pass\n",
        mod_t,
        dm_o.arenas.interner,
    )
    var fd_t = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_t,
        mod_t,
        dm_o.arenas.interner.intern("mod_t"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_t = dm_o.arenas.decls.get_signature(fd_t).members_scope

    var fid_c = dm_o.files.register_file(
        "mod_c.mojo",
        "__extension S2(Derived):\n    pass\n",
        mod_c,
        dm_o.arenas.interner,
    )
    var fd_c = ScopeBuilder.index_file_module(
        dm_o,
        dm_o_diag,
        fid_c,
        mod_c,
        dm_o.arenas.interner.intern("mod_c"),
        top_d,
        dm_o.pg.top_level_scope,
    )
    var sc_c = dm_o.arenas.decls.get_signature(fd_c).members_scope

    var s_decl = _find_decl_in_scope(dm_o, sc_s, "S").value()
    var s2_decl = _find_decl_in_scope(dm_o, sc_s, "S2").value()
    var p_decl = _find_decl_in_scope(dm_o, sc_p, "Parent").value()
    var d_decl = _find_decl_in_scope(dm_o, sc_t, "Derived").value()

    var s_sym = dm_o.arenas.interner.intern("S")
    var s2_sym = dm_o.arenas.interner.intern("S2")
    var p_sym = dm_o.arenas.interner.intern("Parent")
    var d_sym = dm_o.arenas.interner.intern("Derived")
    dm_o.arenas.scopes.bind(sc_t, s_sym, s_decl)
    dm_o.arenas.scopes.bind(sc_t, p_sym, p_decl)
    dm_o.arenas.scopes.bind(sc_c, s2_sym, s2_decl)
    dm_o.arenas.scopes.bind(sc_c, d_sym, d_decl)

    var eval_o = EvalContext()
    var inl_o = ApplyInlinerMemo()
    _ = register_struct_and_injected_conformances(
        dm_o, dm_o_diag, eval_o, inl_o, s_decl
    )
    _ = register_struct_and_injected_conformances(
        dm_o, dm_o_diag, eval_o, inl_o, s2_decl
    )
    _ = register_struct_and_injected_conformances(
        dm_o, dm_o_diag, eval_o, inl_o, p_decl
    )
    _ = register_struct_and_injected_conformances(
        dm_o, dm_o_diag, eval_o, inl_o, d_decl
    )

    var ext_s_t = dm_o.arenas.scopes.lookup_local(
        sc_t, dm_o.arenas.interner.intern("extension:S")
    )[0]
    var ext_s2_c = dm_o.arenas.scopes.lookup_local(
        sc_c, dm_o.arenas.interner.intern("extension:S2")
    )[0]
    _ = validate_extension_decl(dm_o, dm_o_diag, ext_s_t)
    _ = validate_extension_decl(dm_o, dm_o_diag, ext_s2_c)

    var s_tid = dm_o.arenas.decls.get_signature(s_decl).type_id
    var s2_tid = dm_o.arenas.decls.get_signature(s2_decl).type_id
    var p_meta_tid = dm_o.arenas.decls.get_signature(p_decl).type_id

    # Orphan extension in mod_c (third party) must NOT grant Parent conformance to S2
    assert_equal(
        check_trait_conformance_sema(
            dm_o, dm_o_diag, eval_o, s2_tid, p_meta_tid
        ).verdict,
        TriBool.no,
    )
    # Valid extension in Derived's module mod_t MUST grant Parent conformance to S!
    assert_equal(
        check_trait_conformance_sema(
            dm_o, dm_o_diag, eval_o, s_tid, p_meta_tid
        ).verdict,
        TriBool.yes,
    )


def test_traits_enum_opt_out_cascade_and_direct_contradiction() raises:
    # Fix B.5: __enum(not Copyable) / __enum(not Movable) opt-out cascade + direct Movable, not Movable
    var fid = FileId.INVALID
    var fd = DeclId.INVALID
    var sc = ScopeId.INVALID
    var src = String(
        "trait Movable:\n"
        "    pass\n"
        "trait Copyable(Movable):\n"
        "    pass\n"
        "trait ImplicitlyCopyable(Copyable):\n"
        "    pass\n"
        "trait RegisterPassable(Movable):\n"
        "    pass\n"
        "trait TrivialRegisterPassable(Copyable, RegisterPassable):\n"
        "    pass\n"
        "struct BadDirect1(Movable, not Movable):\n"
        "    pass\n"
        "struct BadDirect2(not Movable, Movable):\n"
        "    pass\n"
        "struct EnumDummy1(not Copyable):\n"
        "    pass\n"
        "struct EnumDummy2(not Movable):\n"
        "    pass\n"
    )
    var dm_diag = DiagnosticEngine()
    var dm = _setup_dm_from_src(dm_diag, "m_optout.mojo", src, fid, fd, sc)
    var eval_ctx = EvalContext()
    var inliner = ApplyInlinerMemo()

    var movable_d = _find_decl_in_scope(dm, sc, "Movable").value()
    var copyable_d = _find_decl_in_scope(dm, sc, "Copyable").value()
    var ic_d = _find_decl_in_scope(dm, sc, "ImplicitlyCopyable").value()
    var rp_d = _find_decl_in_scope(dm, sc, "RegisterPassable").value()
    var trp_d = _find_decl_in_scope(dm, sc, "TrivialRegisterPassable").value()
    var bad1_d = _find_decl_in_scope(dm, sc, "BadDirect1").value()
    var bad2_d = _find_decl_in_scope(dm, sc, "BadDirect2").value()
    var ed1 = _find_decl_in_scope(dm, sc, "EnumDummy1").value()
    var ed2 = _find_decl_in_scope(dm, sc, "EnumDummy2").value()

    for td in [movable_d, copyable_d, ic_d, rp_d, trp_d]:
        _ = register_struct_and_injected_conformances(
            dm, dm_diag, eval_ctx, inliner, td
        )

    var d1_res = register_struct_and_injected_conformances(
        dm, dm_diag, eval_ctx, inliner, bad1_d
    )
    var d2_res = register_struct_and_injected_conformances(
        dm, dm_diag, eval_ctx, inliner, bad2_d
    )
    assert_true(Bool(d1_res))
    assert_true(Bool(d2_res))
    assert_true(_has_diag(dm_diag, "negated-trait-contradiction"))
    var saw_opted_note = False
    for i in range(len(dm_diag.records)):
        if dm_diag.records[i].code == "negated-trait-contradiction":
            for n in dm_diag.records[i].notes:
                if "opted out here" in n.message:
                    saw_opted_note = True
    assert_true(saw_opted_note)

    # Mark EnumDummy1 & EnumDummy2 as enum_decl and test cascade opt-outs
    dm.arenas.decls._entries[Int(ed1.raw)].kind = DeclKind.enum_decl
    dm.arenas.decls._entries[Int(ed2.raw)].kind = DeclKind.enum_decl
    _ = register_struct_and_injected_conformances(
        dm, dm_diag, eval_ctx, inliner, ed1
    )
    _ = register_struct_and_injected_conformances(
        dm, dm_diag, eval_ctx, inliner, ed2
    )

    var mov_meta_tid = dm.arenas.decls.get_signature(movable_d).type_id
    var copy_meta_tid = dm.arenas.decls.get_signature(copyable_d).type_id
    var rp_meta_tid = dm.arenas.decls.get_signature(rp_d).type_id
    var trp_meta_tid = dm.arenas.decls.get_signature(trp_d).type_id
    var ed1_tid = dm.arenas.decls.get_signature(ed1).type_id
    var ed2_tid = dm.arenas.decls.get_signature(ed2).type_id

    assert_true(
        dm.arenas.decls.get_signature(ed1).type_convention
        == TypeConvention.register_passable
    )
    assert_equal(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx, ed1_tid, mov_meta_tid
        ).verdict,
        TriBool.yes,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx, ed1_tid, copy_meta_tid
        ).verdict,
        TriBool.no,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx, ed1_tid, trp_meta_tid
        ).verdict,
        TriBool.no,
    )

    assert_true(
        dm.arenas.decls.get_signature(ed2).type_convention
        == TypeConvention.memory_only
    )
    assert_equal(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx, ed2_tid, mov_meta_tid
        ).verdict,
        TriBool.no,
    )
    assert_equal(
        check_trait_conformance_sema(
            dm, dm_diag, eval_ctx, ed2_tid, rp_meta_tid
        ).verdict,
        TriBool.no,
    )


def test_comptime_cf_symbolic_partial_kw_and_unchallenged_combinators() raises:
    # Fixes C.1-C.5: TypeList.of[*Ts](), symbolic filter_idx/any/all/slice/contains,
    # partial .mojo_source kw+hole+// infer_only, missing () rejection, nested * concat.
    var root = "build/test_tmp_m4a_r2_comptime_cf"
    _rm_rf_tmp(root)
    makedirs(root, exist_ok=True)
    try:
        var std_hdr = detect_active_std_mojoc_header()
        if not std_hdr:
            return
        var cfg = CheckerConfig()

        # 1. Valid comprehensive suite
        var src_ok = String(
            "from std.builtin.variadics import ParameterList,"
            " TypeList\n\ncomptime PickIdxType[i: Int] = Int if i == 0 else"
            " String\ncomptime IsInt[T: AnyType]: Bool = T == Int\ncomptime"
            " IncOne[i: Int]: Int = i + 1\ncomptime KeepEvenIdx[Elt: AnyType,"
            " idx: Int]: Bool = idx % 2 == 0\ncomptime InferFirstMapper[X:"
            " AnyType, //, K: Int = 10, V: AnyType = Int] = Tuple[V,"
            " Int]\n\ndef check_pack[*Ts: AnyType]():\n    comptime L ="
            " TypeList.of[*Ts]()\n    comptime Cat = TypeList._concat[Int,"
            " *Ts]()\n    comptime assert L.length >= 0\n    comptime assert"
            " Cat.length == L.length + 1\n    pass\n\ndef check_t[T:"
            " AnyType]():\n    comptime if T == Int:\n        comptime L ="
            " TypeList.of[T, String]()\n        comptime assert"
            " L.contains[Int]()\n        pass\n    pass\n\ndef main():\n   "
            " check_pack[Int, String]()\n    check_t[Int]()\n\n    # Nested *"
            " concat\n    comptime P1 = ParameterList.tabulate[2, IncOne]()\n  "
            "  comptime P2 = ParameterList.tabulate[1, IncOne]()\n    comptime"
            " PCat = ParameterList._concat[*P1.values, *P2.values]()\n   "
            " comptime assert PCat.length == 3\n    comptime assert PCat[0] =="
            " 1\n    comptime assert PCat[2] == 1\n\n    # Symbolic / concrete"
            " filter_idx, any, all, slice, contains\n    comptime Ts ="
            " TypeList.of[Int, String, Int]()\n    comptime Evens ="
            " Ts.filter_idx[KeepEvenIdx]()\n    comptime assert Evens.length =="
            " 2\n    comptime assert Evens[0] == Int\n    comptime assert"
            " Evens[1] == Int\n    comptime assert Ts.any[IsInt]()\n   "
            " comptime assert not Ts.all[IsInt]()\n    comptime assert"
            " Ts.contains[String]()\n    comptime Sliced = PCat.slice[start=1,"
            " end=3]()\n    comptime assert Sliced.length == 2\n    comptime"
            " assert Sliced[0] == 2\n    comptime assert Sliced[1] == 1\n\n   "
            " # Partial alias mapper with infer_only //, keyword, and _ hole\n "
            "   comptime MappedInfer = Ts.map[InferFirstMapper[K=7, V=_]]()\n  "
            "  comptime assert MappedInfer[0] == Tuple[Int, Int]\n    comptime"
            " assert MappedInfer[1] == Tuple[String, Int]\n\n    # Tabulate"
            " with () works\n    comptime TabOk = TypeList.tabulate[2,"
            " PickIdxType]()\n    comptime assert TabOk[0] == Int\n"
        )
        var p_ok = join(root, "cf_r2_ok.mojo")
        _write_tmp_text(p_ok, src_ok)
        var paths_ok: List[String] = [p_ok]
        var srcs_ok: List[String] = [src_ok]
        var res_ok = check_files(cfg, paths_ok^, srcs_ok^)
        assert_equal(
            res_ok.error_count,
            0,
            msg="Expected 0 errors on M4a r2 comptime_cf regression suite",
        )

        # 2. Missing () on TypeList.tabulate[2, PickIdxType][0] must emit invalid-param-args
        var src_no_paren = String(
            "from std.builtin.variadics import TypeList\n\n"
            "comptime PickIdxType[i: Int] = Int\n\n"
            "def main():\n"
            "    comptime Bad = TypeList.tabulate[2, PickIdxType][0]\n"
        )
        var p_np = join(root, "cf_r2_noparen.mojo")
        _write_tmp_text(p_np, src_no_paren)
        var paths_np: List[String] = [p_np]
        var srcs_np: List[String] = [src_no_paren]
        var res_np = check_files(cfg, paths_np^, srcs_np^)
        assert_true(
            res_np.error_count >= 1,
            msg="TypeList.tabulate[...][0] without () must be rejected",
        )
        assert_true(_has_diag(res_np.diag, "invalid-param-args"))

        # 3. Unproven/false symbolic Ts.all[IsInt]() & filter_idx[] fail on instantiation
        var src_sym_bad = String(
            "from std.builtin.variadics import TypeList\n\ncomptime IsInt[T:"
            " AnyType]: Bool = T == Int\ncomptime KeepEvenIdx[Elt: AnyType,"
            " idx: Int]: Bool = idx % 2 == 0\n\ndef bad_sym_all[*Ts: AnyType]()"
            " -> Bool:\n    comptime L = TypeList.of[*Ts]()\n    comptime"
            " assert L.all[IsInt]()\n    return True\n\ndef bad_sym_filt[*Ts:"
            " AnyType]() -> Bool:\n    comptime L = TypeList.of[*Ts]()\n   "
            " comptime assert L.filter_idx[KeepEvenIdx]().length == L.length\n "
            "   return True\n\ndef main():\n    comptime _r1 = bad_sym_all[Int,"
            " String]()\n    comptime _r2 = bad_sym_filt[Int, String]()\n"
        )
        var p_sb = join(root, "cf_r2_sym_bad.mojo")
        _write_tmp_text(p_sb, src_sym_bad)
        var paths_sb: List[String] = [p_sb]
        var srcs_sb: List[String] = [src_sym_bad]
        var res_sb = check_files(cfg, paths_sb^, srcs_sb^)
        assert_true(
            res_sb.error_count >= 2,
            msg="Unproven symbolic all[] and filter_idx[] assertions must fail",
        )
    finally:
        _rm_rf_tmp(root)


def test_unify_types_capture_origins_rule_e3_regression() raises:
    # Case A: FnMetadata.capture_origins with OriginId.raw >= len(expr_store.nodes)
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sctx = SolverContext()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var t_decl = DeclId(201)
    var t_tid = dm.arenas.types.intern(TypeKind.param_decl_type(t_decl))
    var t_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, dm.arenas.types.type_type())
    )
    var int_pe = dm.arenas.param_exprs.make_type(int_tid)
    var did = dm_diag.emit("bad", FileSpan.INVALID, "nested origin err")
    var err_pval = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.error_pval(did))
    )

    var pad_idx = 0
    while Int(dm.arenas.origins.count()) < len(dm.arenas.param_exprs.nodes) + 4:
        _ = dm.arenas.origins.intern_param_decl_ref(
            DeclId(UInt32(1000 + pad_idx)), OriginMutability.imm()
        )
        pad_idx += 1
    var oid_bad = dm.arenas.origins.intern_static_origin(
        OriginMutability.parametric(err_pval)
    )
    assert_true(Int(oid_bad.raw) >= len(dm.arenas.param_exprs.nodes))

    var cap_a_elems: List[OriginSetElem] = [
        OriginSetElem(OriginMutability.imm(), oid_bad)
    ]
    var cap_a_span = dm.arenas.origins.intern_origin_set_elems(cap_a_elems)
    var meta_a = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            cap_a_span,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var fn_a = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, int_tid, meta_a)
    )
    var fn_b = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, t_tid, meta_a)
    )
    assert_false(fn_a == fn_b)

    var oid_sub = dm.arenas.origins.intern_subtree(oid_bad)
    var ref_a = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, oid_sub, UInt32(0))
    )
    var ref_b = dm.arenas.types.intern(
        TypeKind.ref_type(t_tid, oid_sub, UInt32(0))
    )

    var guard_a = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_pe, int_pe)
    assert_false(sctx.unify(dm, fn_a, fn_b))
    assert_false(sctx.unify(dm, ref_a, ref_b))
    sctx.eval_ctx.pop_assumption_scope(guard_a)
    assert_false(sctx.unify(dm, fn_a, fn_a))

    # Case B: Key collision in err_e_memo between ParamExprId(k) and OriginId(k)
    var dm2 = DeclMaterializer()
    var dm2_diag = DiagnosticEngine()
    var sctx2 = SolverContext()
    var int_tid2 = dm2.arenas.types.intern(TypeKind.mlir_index_type())
    var t_decl2 = DeclId(301)
    var t_tid2 = dm2.arenas.types.intern(TypeKind.param_decl_type(t_decl2))
    var t_pe2 = dm2.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_decl2, dm2.arenas.types.type_type())
    )
    var int_pe2 = dm2.arenas.param_exprs.make_type(int_tid2)
    var did2 = dm2_diag.emit("bad2", FileSpan.INVALID, "collision err")
    var err_pval2 = dm2.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.error_pval(did2))
    )

    var e_pad = 0
    while len(dm2.arenas.param_exprs.nodes) < Int(dm2.arenas.origins.count()):
        _ = dm2.arenas.param_exprs.make_int(Int64(100 + e_pad), int_tid2)
        e_pad += 1
    var c2 = dm2.arenas.param_exprs.make_int(777, int_tid2)

    var o_pad = 0
    while Int(dm2.arenas.origins.count()) < Int(c2.raw):
        _ = dm2.arenas.origins.intern_param_decl_ref(
            DeclId(UInt32(2000 + o_pad)), OriginMutability.imm()
        )
        o_pad += 1
    var oid_col = dm2.arenas.origins.intern_static_origin(
        OriginMutability.parametric(err_pval2)
    )
    assert_equal(oid_col.raw, c2.raw)

    var cap_b_elems: List[OriginSetElem] = [
        OriginSetElem(OriginMutability.imm(), oid_col)
    ]
    var cap_b_span = dm2.arenas.origins.intern_origin_set_elems(cap_b_elems)
    var meta_b = dm2.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            cap_b_span,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var fn2_a = dm2.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, int_tid2, meta_b)
    )
    var fn2_b = dm2.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, t_tid2, meta_b)
    )
    var pair_decl2 = DeclId(302)
    var pair_c2 = dm2.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl2, dm2.arenas.types.intern_param_slice(ImmSpan([c2]))
        )
    )
    var tup_a = dm2.arenas.types.intern(
        TypeKind.tuple_type(
            dm2.arenas.types.intern_type_slice(ImmSpan([pair_c2, fn2_a]))
        )
    )
    var tup_b = dm2.arenas.types.intern(
        TypeKind.tuple_type(
            dm2.arenas.types.intern_type_slice(ImmSpan([pair_c2, fn2_b]))
        )
    )

    var guard_b = sctx2.eval_ctx.push_assumption_scope()
    sctx2.eval_ctx.assumptions.union_eq(t_pe2, int_pe2)
    assert_false(sctx2.unify(dm2, tup_a, tup_b))
    sctx2.eval_ctx.pop_assumption_scope(guard_b)
    assert_false(sctx2.unify(dm2, tup_a, tup_b))


def test_unify_types_fn_meta_non_raising_and_assump_error_rule_e3_regression() raises:
    # Challenge 1: _unify_fn_metadata (ma_idx != mb_idx) when eff_raising == False
    # must reject poisoned error_type on non-raising / raises-Never fn types.
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sctx = SolverContext()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var never_tid = dm.arenas.types.intern(TypeKind.never_type())
    var did = dm_diag.emit("bad_fn", FileSpan.INVALID, "fn meta err")
    var err_tid = dm.arenas.types.make_error_type(did)
    var tup_err_tid = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice(ImmSpan([int_tid, err_tid]))
        )
    )

    var meta_nr_err = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            err_tid,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var meta_nr_tup_err = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            tup_err_tid,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var meta_nr_clean = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var meta_raises_never = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            True,
            never_tid,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var fn_nr_err = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, SliceSpan.EMPTY, int_tid, meta_nr_err)
    )
    var fn_nr_tup_err = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY, SliceSpan.EMPTY, int_tid, meta_nr_tup_err
        )
    )
    var fn_nr_clean = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY, SliceSpan.EMPTY, int_tid, meta_nr_clean
        )
    )
    var fn_raises_never = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY, SliceSpan.EMPTY, int_tid, meta_raises_never
        )
    )
    assert_false(sctx.unify(dm, fn_nr_err, fn_nr_clean))
    assert_false(sctx.unify(dm, fn_nr_clean, fn_nr_err))
    assert_false(sctx.unify(dm, fn_nr_err, fn_raises_never))
    assert_false(sctx.unify(dm, fn_raises_never, fn_nr_err))
    assert_false(sctx.unify(dm, fn_nr_tup_err, fn_nr_clean))
    assert_false(sctx.unify(dm, fn_nr_tup_err, fn_raises_never))
    assert_true(sctx.unify(dm, fn_nr_clean, fn_raises_never))

    # Challenge 2: unify_types with has_assump=True must not short-circuit to
    # True via are_identical_under_assumptions when either type contains errors.
    var dm2 = DeclMaterializer()
    var dm2_diag = DiagnosticEngine()
    var sctx2 = SolverContext()
    var int2 = dm2.arenas.types.intern(TypeKind.mlir_index_type())
    var t_decl = DeclId(401)
    var pair_decl = DeclId(402)
    var t_tid = dm2.arenas.types.intern(TypeKind.param_decl_type(t_decl))
    var t_ref_pe = dm2.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, dm2.arenas.types.type_type())
    )
    var t_type_pe = dm2.arenas.param_exprs.make_type(t_tid)

    var did2 = dm2_diag.emit("bad_assump", FileSpan.INVALID, "err")
    var err_tid2 = dm2.arenas.types.make_error_type(did2)
    var err_pval = dm2.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.error_pval(did2))
    )
    var clean_pval = dm2.arenas.param_exprs.make_int(42, int2)

    var pair_err = dm2.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm2.arenas.types.intern_param_slice(ImmSpan([err_pval]))
        )
    )
    var pair_clean = dm2.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl,
            dm2.arenas.types.intern_param_slice(ImmSpan([clean_pval])),
        )
    )
    var tup_err = dm2.arenas.types.intern(
        TypeKind.tuple_type(
            dm2.arenas.types.intern_type_slice(ImmSpan([int2, err_tid2]))
        )
    )
    var pair_err_pe = dm2.arenas.param_exprs.make_type(pair_err)
    var pair_clean_pe = dm2.arenas.param_exprs.make_type(pair_clean)
    var tup_err_pe = dm2.arenas.param_exprs.make_type(tup_err)

    # Path A: param_decl_ref(T) == Pair[err_pval] (hits ea/eb branch)
    var g1 = sctx2.eval_ctx.push_assumption_scope()
    sctx2.eval_ctx.assumptions.union_eq(t_ref_pe, pair_err_pe)
    assert_false(sctx2.unify(dm2, pair_err, t_tid))
    assert_false(sctx2.unify(dm2, t_tid, pair_err))
    sctx2.eval_ctx.pop_assumption_scope(g1)

    # Path B: make_type(T) == Pair[err_pval] (hits pa/pb branch)
    var g2 = sctx2.eval_ctx.push_assumption_scope()
    sctx2.eval_ctx.assumptions.union_eq(t_type_pe, pair_err_pe)
    assert_false(sctx2.unify(dm2, pair_err, t_tid))
    assert_false(sctx2.unify(dm2, t_tid, pair_err))
    sctx2.eval_ctx.pop_assumption_scope(g2)

    # Path C: Tuple[Int, ErrorType] == T
    var g3 = sctx2.eval_ctx.push_assumption_scope()
    sctx2.eval_ctx.assumptions.union_eq(t_ref_pe, tup_err_pe)
    assert_false(sctx2.unify(dm2, tup_err, t_tid))
    assert_false(sctx2.unify(dm2, t_tid, tup_err))
    sctx2.eval_ctx.pop_assumption_scope(g3)

    # Control: clean Pair[42] == T still unifies to True under assumption
    var g4 = sctx2.eval_ctx.push_assumption_scope()
    sctx2.eval_ctx.assumptions.union_eq(t_ref_pe, pair_clean_pe)
    assert_true(sctx2.unify(dm2, pair_clean, t_tid))
    assert_true(sctx2.unify(dm2, t_tid, pair_clean))
    sctx2.eval_ctx.pop_assumption_scope(g4)


def test_unify_types_eq_class_and_origin_bfs_poison_rule_e3_regression() raises:
    # Challenge 1: eq_parent equivalence-class poisoning in unify_types
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sctx = SolverContext()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var type_t = dm.arenas.types.type_type()
    var t_decl = DeclId(501)
    var u_decl = DeclId(502)
    var v_decl = DeclId(503)
    var t_tid = dm.arenas.types.intern(TypeKind.param_decl_type(t_decl))
    var u_tid = dm.arenas.types.intern(TypeKind.param_decl_type(u_decl))
    var v_tid = dm.arenas.types.intern(TypeKind.param_decl_type(v_decl))
    var t_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, type_t)
    )
    var u_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(u_decl, type_t)
    )
    var v_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(v_decl, type_t)
    )
    var t_mtype = dm.arenas.param_exprs.make_type(t_tid)
    var u_mtype = dm.arenas.param_exprs.make_type(u_tid)
    var int_pe = dm.arenas.param_exprs.make_type(int_tid)

    var did = dm_diag.emit("bad_eq", FileSpan.INVALID, "eq class err")
    var err_tid = dm.arenas.types.make_error_type(did)
    var tup_err = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice(ImmSpan([int_tid, err_tid]))
        )
    )
    var err_pe = dm.arenas.param_exprs.make_type(err_tid)
    var tup_err_pe = dm.arenas.param_exprs.make_type(tup_err)
    var tup_int_t = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice(ImmSpan([int_tid, t_tid]))
        )
    )
    var tup_int_u = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice(ImmSpan([int_tid, u_tid]))
        )
    )

    # 1a: T == Tuple[Int, err] & U == Tuple[Int, err] via param_decl_ref
    var g1 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_ref, tup_err_pe)
    sctx.eval_ctx.assumptions.union_eq(u_ref, tup_err_pe)
    assert_false(sctx.unify(dm, t_tid, u_tid))
    assert_false(sctx.unify(dm, u_tid, t_tid))
    assert_false(sctx.unify(dm, t_tid, t_tid))
    assert_false(sctx.unify(dm, tup_int_t, tup_int_t))
    assert_false(sctx.unify(dm, tup_int_t, tup_int_u))
    sctx.eval_ctx.pop_assumption_scope(g1)

    # 1b: T == Tuple[Int, err] & U == Tuple[Int, err] via make_type
    var g2 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_mtype, tup_err_pe)
    sctx.eval_ctx.assumptions.union_eq(u_mtype, tup_err_pe)
    assert_false(sctx.unify(dm, t_tid, u_tid))
    assert_false(sctx.unify(dm, u_tid, t_tid))
    assert_false(sctx.unify(dm, t_tid, t_tid))
    sctx.eval_ctx.pop_assumption_scope(g2)

    # 1c: T == U + T == Tuple[Int, err]
    var g3 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_ref, u_ref)
    sctx.eval_ctx.assumptions.union_eq(t_ref, tup_err_pe)
    assert_false(sctx.unify(dm, t_tid, u_tid))
    sctx.eval_ctx.pop_assumption_scope(g3)

    # 1d: T == err_tid & U == err_tid
    var g4 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_ref, err_pe)
    sctx.eval_ctx.assumptions.union_eq(u_ref, err_pe)
    assert_false(sctx.unify(dm, t_tid, u_tid))
    sctx.eval_ctx.pop_assumption_scope(g4)

    # 1e: Int == T via T == Tuple[Int, err] & T == Int
    var g5 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_ref, tup_err_pe)
    sctx.eval_ctx.assumptions.union_eq(t_ref, int_pe)
    assert_false(sctx.unify(dm, int_tid, t_tid))
    assert_false(sctx.unify(dm, t_tid, int_tid))
    sctx.eval_ctx.pop_assumption_scope(g5)

    # 1f: Clean control T == U still unifies even when unrelated V == err_tid
    var g6 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(t_ref, u_ref)
    sctx.eval_ctx.assumptions.union_eq(v_ref, err_pe)
    assert_true(sctx.unify(dm, t_tid, u_tid))
    assert_false(sctx.unify(dm, v_tid, v_tid))
    sctx.eval_ctx.pop_assumption_scope(g6)

    # Challenge 2: _unify_param_exprs + compute_affine_diff_interval eq_parent poisoning
    var pair_decl = DeclId(510)
    var n_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(511), int_tid)
    )
    var m_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(512), int_tid)
    )
    var k_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(513), int_tid)
    )
    var l_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(514), int_tid)
    )
    var zero_pe = dm.arenas.param_exprs.make_int(0, int_tid)
    var one_pe = dm.arenas.param_exprs.make_int(1, int_tid)
    var five_pe = dm.arenas.param_exprs.make_int(5, int_tid)
    var err_pval = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.error_pval(did))
    )
    var n_plus_0 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([n_pe, zero_pe])),
            int_tid,
        )
    )
    var n_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([n_pe, one_pe])),
            int_tid,
        )
    )
    var m_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([m_pe, one_pe])),
            int_tid,
        )
    )
    var k_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([k_pe, one_pe])),
            int_tid,
        )
    )
    var l_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([l_pe, one_pe])),
            int_tid,
        )
    )
    var pair_n = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([n_pe]))
        )
    )
    var pair_m = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([m_pe]))
        )
    )
    var pair_n0 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([n_plus_0]))
        )
    )
    var pair_n1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([n_plus_1]))
        )
    )
    var pair_m1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([m_plus_1]))
        )
    )
    var pair_5 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([five_pe]))
        )
    )
    var pair_k1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([k_plus_1]))
        )
    )
    var pair_l1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([l_plus_1]))
        )
    )
    var pair_err_pval = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([err_pval]))
        )
    )
    var pair_t = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([t_ref]))
        )
    )
    var pair_u = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([u_ref]))
        )
    )

    var g7 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(n_pe, err_pval)
    sctx.eval_ctx.assumptions.union_eq(m_pe, err_pval)
    sctx.eval_ctx.assumptions.union_eq(n_pe, five_pe)
    sctx.eval_ctx.assumptions.union_eq(k_pe, l_pe)
    assert_false(sctx.unify(dm, pair_n, pair_m))
    assert_false(sctx.unify(dm, pair_n, pair_n0))
    assert_false(sctx.unify(dm, pair_n1, pair_m1))
    assert_false(sctx.unify(dm, pair_n, pair_n))
    assert_false(sctx.unify(dm, pair_n, pair_5))
    assert_true(sctx.unify(dm, pair_k1, pair_l1))
    sctx.eval_ctx.pop_assumption_scope(g7)

    var g8 = sctx.eval_ctx.push_assumption_scope()
    var pair_err_pe = dm.arenas.param_exprs.make_type(pair_err_pval)
    sctx.eval_ctx.assumptions.union_eq(t_ref, pair_err_pe)
    sctx.eval_ctx.assumptions.union_eq(u_ref, pair_err_pe)
    assert_false(sctx.unify(dm, pair_t, pair_u))
    sctx.eval_ctx.pop_assumption_scope(g8)

    # Challenge 3: _origin_eq_bfs intermediate error origin & eq_parent origin_decl poisoning
    var o1_decl = DeclId(521)
    var o2_decl = DeclId(522)
    var o_clean_decl = DeclId(523)
    var o1 = dm.arenas.origins.intern_param_decl_ref(
        o1_decl, OriginMutability.imm()
    )
    var o2 = dm.arenas.origins.intern_param_decl_ref(
        o2_decl, OriginMutability.imm()
    )
    var o_clean = dm.arenas.origins.intern_param_decl_ref(
        o_clean_decl, OriginMutability.imm()
    )
    var o_err = dm.arenas.origins.intern_static_origin(
        OriginMutability.parametric(err_pval)
    )
    var ref_o1 = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o1, UInt32(0))
    )
    var ref_o2 = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o2, UInt32(0))
    )

    # 3a: assumed_origin_eqs o1 -> o_err -> o2 must return False
    var g9 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o1, o_err))
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o2, o_err))
    assert_false(sctx.unify(dm, ref_o1, ref_o2))
    sctx.eval_ctx.pop_assumption_scope(g9)

    # 3b: eq_parent o1 == err_pval == o2 (with TypeId.INVALID and OriginType) must return False
    var o1_pe_inv = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(o1_decl, TypeId.INVALID)
    )
    var o2_pe_inv = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(o2_decl, TypeId.INVALID)
    )
    var g10 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(o1_pe_inv, err_pval)
    sctx.eval_ctx.assumptions.union_eq(o2_pe_inv, err_pval)
    assert_false(sctx.unify(dm, ref_o1, ref_o2))
    assert_false(sctx.unify(dm, ref_o1, ref_o1))
    sctx.eval_ctx.pop_assumption_scope(g10)

    var orig_imm_t = dm.arenas.types.intern(
        TypeKind.origin_type(OriginMutability.imm())
    )
    var o1_pe_t = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(o1_decl, orig_imm_t)
    )
    var o2_pe_t = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(o2_decl, orig_imm_t)
    )
    var g10b = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(o1_pe_t, err_pval)
    sctx.eval_ctx.assumptions.union_eq(o2_pe_t, err_pval)
    assert_false(sctx.unify(dm, ref_o1, ref_o2))
    assert_false(sctx.unify(dm, ref_o1, ref_o1))
    sctx.eval_ctx.pop_assumption_scope(g10b)

    # 3c: clean control o1 -> o_clean -> o2 must return True
    var g11 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o1, o_clean))
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o2, o_clean))
    assert_true(sctx.unify(dm, ref_o1, ref_o2))
    sctx.eval_ctx.pop_assumption_scope(g11)


def test_unify_types_transitive_eq_poison_and_origin_val_rule_e3_regression() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sctx = SolverContext()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var type_t = dm.arenas.types.type_type()
    var pair_decl = DeclId(610)

    var did = dm_diag.emit(
        "bad_trans", FileSpan.INVALID, "transitive eq poison"
    )
    var err_pval = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.error_pval(did))
    )
    var one_pe = dm.arenas.param_exprs.make_int(1, int_tid)

    # Reviewer Finding 1a: N == err_pval, T == Pair[N], U == Pair[N], clean A == B
    var n_decl = DeclId(601)
    var t_decl = DeclId(602)
    var u_decl = DeclId(603)
    var a_decl = DeclId(604)
    var b_decl = DeclId(605)
    var n_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(n_decl, int_tid)
    )
    var n_tid = dm.arenas.types.intern(TypeKind.param_decl_type(n_decl))
    var n_type_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(n_decl, type_t)
    )
    var t_tid = dm.arenas.types.intern(TypeKind.param_decl_type(t_decl))
    var u_tid = dm.arenas.types.intern(TypeKind.param_decl_type(u_decl))
    var a_tid = dm.arenas.types.intern(TypeKind.param_decl_type(a_decl))
    var b_tid = dm.arenas.types.intern(TypeKind.param_decl_type(b_decl))
    var t_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, type_t)
    )
    var u_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(u_decl, type_t)
    )
    var a_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(a_decl, type_t)
    )
    var b_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(b_decl, type_t)
    )
    var pair_n = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([n_pe]))
        )
    )
    var pair_n_pe = dm.arenas.param_exprs.make_type(pair_n)
    var tup_int_n = dm.arenas.types.intern(
        TypeKind.tuple_type(
            dm.arenas.types.intern_type_slice(ImmSpan([int_tid, n_tid]))
        )
    )
    var tup_int_n_pe = dm.arenas.param_exprs.make_type(tup_int_n)

    var g1 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(n_pe, err_pval)
    sctx.eval_ctx.assumptions.union_eq(t_ref, pair_n_pe)
    sctx.eval_ctx.assumptions.union_eq(u_ref, pair_n_pe)
    sctx.eval_ctx.assumptions.union_eq(a_ref, b_ref)
    assert_false(sctx.unify(dm, t_tid, u_tid))
    assert_false(sctx.unify(dm, u_tid, t_tid))
    assert_false(sctx.unify(dm, t_tid, t_tid))
    assert_true(sctx.unify(dm, a_tid, b_tid))
    assert_true(sctx.unify(dm, a_tid, a_tid))
    sctx.eval_ctx.pop_assumption_scope(g1)

    var g1b = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(n_type_pe, err_pval)
    sctx.eval_ctx.assumptions.union_eq(t_ref, tup_int_n_pe)
    sctx.eval_ctx.assumptions.union_eq(u_ref, tup_int_n_pe)
    sctx.eval_ctx.assumptions.union_eq(a_ref, b_ref)
    assert_false(sctx.unify(dm, t_tid, u_tid))
    assert_false(sctx.unify(dm, t_tid, t_tid))
    assert_true(sctx.unify(dm, a_tid, b_tid))
    sctx.eval_ctx.pop_assumption_scope(g1b)

    # Reviewer Finding 1b: N == err_pval, K == N + 1, M == N + 1, plus 2-hop L == K + 1, clean X == Y
    var k_decl = DeclId(606)
    var m_decl = DeclId(607)
    var l_decl = DeclId(608)
    var x_decl = DeclId(609)
    var y_decl = DeclId(611)
    var k_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(k_decl, int_tid)
    )
    var m_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(m_decl, int_tid)
    )
    var l_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(l_decl, int_tid)
    )
    var x_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(x_decl, int_tid)
    )
    var y_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(y_decl, int_tid)
    )
    var n_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([n_pe, one_pe])),
            int_tid,
        )
    )
    var k_plus_1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add,
            dm.arenas.param_exprs.push_args(ImmSpan([k_pe, one_pe])),
            int_tid,
        )
    )
    var pair_k = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([k_pe]))
        )
    )
    var pair_m = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([m_pe]))
        )
    )
    var pair_l = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([l_pe]))
        )
    )
    var pair_x = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([x_pe]))
        )
    )
    var pair_y = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([y_pe]))
        )
    )

    var g2 = sctx.eval_ctx.push_assumption_scope()
    # Insert 2-hop L == K + 1 before K == N + 1 and N == err_pval to exercise memo clearing between passes
    sctx.eval_ctx.assumptions.union_eq(l_pe, k_plus_1)
    sctx.eval_ctx.assumptions.union_eq(k_pe, n_plus_1)
    sctx.eval_ctx.assumptions.union_eq(m_pe, n_plus_1)
    sctx.eval_ctx.assumptions.union_eq(n_pe, err_pval)
    sctx.eval_ctx.assumptions.union_eq(x_pe, y_pe)
    assert_false(sctx.unify(dm, pair_k, pair_m))
    assert_false(sctx.unify(dm, pair_k, pair_k))
    assert_false(sctx.unify(dm, pair_l, pair_l))
    assert_true(sctx.unify(dm, pair_x, pair_y))
    sctx.eval_ctx.pop_assumption_scope(g2)

    # Reviewer Finding 2: origin_val(o_static) == err_pval (+ assumed_origin_eqs o1 -> o_static -> o2)
    var o_static = dm.arenas.origins.intern_static_origin(
        OriginMutability.imm()
    )
    var o1 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(620), OriginMutability.imm()
    )
    var o2 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(621), OriginMutability.imm()
    )
    var oc1 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(622), OriginMutability.imm()
    )
    var oc2 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(623), OriginMutability.imm()
    )
    var oc_mid = dm.arenas.origins.intern_implicit_origin_ref(
        1, 99, OriginMutability.imm()
    )
    var o_static_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.origin_val(o_static))
    )
    var ref_static = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o_static, UInt32(0))
    )
    var ref_o1 = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o1, UInt32(0))
    )
    var ref_o2 = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o2, UInt32(0))
    )
    var ref_oc1 = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, oc1, UInt32(0))
    )
    var ref_oc2 = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, oc2, UInt32(0))
    )

    var g3 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.union_eq(o_static_pe, err_pval)
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o1, o_static))
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o2, o_static))
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((oc1, oc_mid))
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((oc2, oc_mid))
    assert_false(sctx.unify(dm, ref_static, ref_static))
    assert_false(sctx.unify(dm, ref_o1, ref_o2))
    assert_true(sctx.unify(dm, ref_oc1, ref_oc2))
    sctx.eval_ctx.pop_assumption_scope(g3)

    # Challenger ORIGIN_VAL_POISON: push_cond_assumptions(eq(origin_val(o_imp1), err_pval))
    # + o1 -> o_imp1 -> o2 + param_identical([origin_val(o_static_mut), err_pval])
    var o_imp1 = dm.arenas.origins.intern_implicit_origin_ref(
        0, 1, OriginMutability.imm()
    )
    var o_imp_clean = dm.arenas.origins.intern_implicit_origin_ref(
        0, 2, OriginMutability.imm()
    )
    var field_sym = dm.arenas.interner.intern("elem")
    var o_imp1_field = dm.arenas.origins.intern_field(o_imp1, field_sym)
    var o_imp1_sub = dm.arenas.origins.intern_subtree(o_imp1)
    var o_static_mut = dm.arenas.origins.intern_mut_cast(
        o_static, OriginMutability.mut()
    )

    var o_imp1_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.origin_val(o_imp1))
    )
    var o_static_mut_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.origin_val(o_static_mut))
    )
    var cond_eq = dm.arenas.param_exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.eq,
            dm.arenas.param_exprs.push_args(ImmSpan([o_imp1_pe, err_pval])),
            bool_tid,
        )
    )
    var cond_ident = dm.arenas.param_exprs.intern(
        ParamExprNode.param_identical(
            dm.arenas.param_exprs.push_args(
                ImmSpan([o_static_mut_pe, err_pval])
            )
        )
    )

    var ref_imp1 = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o_imp1, UInt32(0))
    )
    var ref_imp1_field = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o_imp1_field, UInt32(0))
    )
    var ref_imp1_sub = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o_imp1_sub, UInt32(0))
    )
    var ref_static_mut = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o_static_mut, UInt32(0))
    )
    var ref_imp_clean = dm.arenas.types.intern(
        TypeKind.ref_type(int_tid, o_imp_clean, UInt32(0))
    )

    var g4 = sctx.eval_ctx.push_assumption_scope()
    sctx.eval_ctx.assumptions.push_cond_assumptions(
        cond_eq, dm.arenas.param_exprs, dm.arenas.traits
    )
    sctx.eval_ctx.assumptions.push_cond_assumptions(
        cond_ident, dm.arenas.param_exprs, dm.arenas.traits
    )
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o1, o_imp1))
    sctx.eval_ctx.assumptions.assumed_origin_eqs.append((o2, o_imp1))
    assert_false(sctx.unify(dm, ref_imp1, ref_imp1))
    assert_false(sctx.unify(dm, ref_imp1_field, ref_imp1_field))
    assert_false(sctx.unify(dm, ref_imp1_sub, ref_imp1_sub))
    assert_false(sctx.unify(dm, ref_o1, ref_o2))
    assert_false(sctx.unify(dm, ref_static_mut, ref_static_mut))
    assert_true(sctx.unify(dm, ref_imp_clean, ref_imp_clean))
    assert_true(sctx.unify(dm, ref_static, ref_static))
    sctx.eval_ctx.pop_assumption_scope(g4)

    # Rigid U_1023 DAG unification latency (<50ms)
    var never_tid = dm.arenas.types.intern(TypeKind.never_type())
    var args_empty = dm.arenas.types.intern_fn_param_slice(
        ImmSpan[FnParamSpec](List[FnParamSpec]())
    )
    var meta_plain_leaf = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var meta_never_leaf = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            True,
            never_tid,
            False,
            False,
            False,
            False,
            True,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var u_a = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_empty, int_tid, meta_plain_leaf)
    )
    var u_b = dm.arenas.types.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, args_empty, int_tid, meta_never_leaf)
    )
    var sctx_dag = SolverContext()
    for _ in range(1023):
        var pa = dm.arenas.param_exprs.make_type(u_a)
        var pb = dm.arenas.param_exprs.make_type(u_b)
        var sa = dm.arenas.types.intern_param_slice(ImmSpan([pa, pa]))
        var sb = dm.arenas.types.intern_param_slice(ImmSpan([pb, pb]))
        u_a = dm.arenas.types.intern(TypeKind.struct_type(pair_decl, sa))
        u_b = dm.arenas.types.intern(TypeKind.struct_type(pair_decl, sb))
    assert_false(u_a == u_b)
    var t0_1023 = perf_counter_ns()
    assert_true(sctx_dag.unify(dm, u_a, u_b))
    var ms_1023 = Float64(perf_counter_ns() - t0_1023) / 1_000_000.0
    assert_true(ms_1023 < 50.0)
    assert_true(len(sctx_dag.m4.unify_memo) <= 1025)


def test_solver_trial_m4_checkpoint_nested_and_unify_memo_gate() raises:
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sctx = SolverContext()
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var str_tid = dm.arenas.types.string_type()
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))

    var d0 = dm_diag.emit("pre-0", FileSpan.INVALID, "pre-trial err")
    var d1 = dm_diag.emit("spec-1", FileSpan.INVALID, "spec err 1")
    var d2 = dm_diag.emit("spec-2", FileSpan.INVALID, "spec err 2")
    var err_tid1 = dm.arenas.types.make_error_type(d1)

    var e0 = ExprId(10)
    var e1 = ExprId(11)
    var e2 = ExprId(12)
    var e3 = ExprId(13)
    var e4 = ExprId(14)

    var decl0 = DeclId(900)
    var decl1 = DeclId(901)
    var decl2 = DeclId(902)
    var decl3 = DeclId(903)
    var decl4 = DeclId(904)

    var fn_d0 = DeclId(910)
    var fn_d1 = DeclId(911)
    var fn_d2 = DeclId(912)
    var fn_d3 = DeclId(913)
    var fn_d4 = DeclId(914)

    var fn_t0 = int_tid
    var fn_t1 = str_tid
    var fn_t2 = bool_tid
    var fn_t3 = dm.arenas.types.intern(TypeKind.mlir_int_type(32, True))
    var fn_t4 = dm.arenas.types.intern(TypeKind.mlir_int_type(64, True))

    # 1. Pre-trial mutations at trial_depth == 0: undo logs must stay empty
    assert_equal(sctx.m4.trial_depth, UInt32(0))
    sctx.m4.record_expr_type(e0, int_tid)
    sctx.m4.poison_decl(decl0, d0)
    sctx.m4.async_side_table.mark_decl_async(fn_d0, True)
    sctx.m4.async_side_table.mark_type_async(fn_t0, True)
    assert_equal(len(sctx.m4._expr_types_undo), 0)
    assert_equal(len(sctx.m4._decl_poisoned_undo), 0)
    assert_equal(len(sctx.m4.async_side_table._decl_undo), 0)
    assert_equal(len(sctx.m4.async_side_table._type_undo), 0)

    # Seed unify_memo outside trial + inject a sentinel pair to verify read bypass
    assert_true(sctx.unify(dm, int_tid, int_tid))
    var memo_len_before = len(sctx.m4.unify_memo)
    assert_equal(memo_len_before, 1)
    # Inject an intentionally inverted memo entry (int_tid, str_tid) -> True
    # to prove that trial_depth > 0 bypasses unify_memo READS as well as WRITES!
    sctx.m4.unify_memo[TypePairKey(int_tid, str_tid)] = True
    memo_len_before = len(sctx.m4.unify_memo)
    assert_equal(memo_len_before, 2)

    # 2. Outer trial: mutate all M4 dicts and verify unify_memo read+write gate
    var tok1 = sctx.begin_trial(dm_diag)
    assert_equal(sctx.m4.trial_depth, UInt32(1))
    assert_equal(sctx.m4.async_side_table.trial_depth, UInt32(1))

    # During trial_depth > 0: unify_memo reads AND writes are bypassed!
    assert_false(sctx.unify(dm, int_tid, str_tid))
    assert_true(sctx.unify(dm, str_tid, str_tid))
    assert_false(sctx.unify(dm, bool_tid, str_tid))
    assert_equal(len(sctx.m4.unify_memo), memo_len_before)
    assert_false(TypePairKey(str_tid, str_tid) in sctx.m4.unify_memo)
    assert_false(TypePairKey(bool_tid, str_tid) in sctx.m4.unify_memo)

    # Mutate expr_types, decl_poisoned (via poison_decl & reset_for_error), and async_side_table
    sctx.m4.record_expr_type(e0, str_tid)
    sctx.m4.reset_for_error(
        ExprDest(
            ExprContext.assign_rhs,
            ExprDestKind.lvalue_target(e1, int_tid),
            PatternDeclKind.none,
        ),
        err_tid1,
        d1,
    )
    sctx.m4.poison_decl(decl0, d1)
    sctx.m4.reset_for_error(
        ExprDest(
            ExprContext.var_init,
            ExprDestKind.unresolved_decl(decl1),
            PatternDeclKind.var_decl,
        ),
        err_tid1,
        d1,
    )
    sctx.m4.async_side_table.mark_decl_async(fn_d0, False)
    sctx.m4.async_side_table.mark_decl_async(fn_d1, True)
    sctx.m4.async_side_table.mark_type_async(fn_t0, False)
    sctx.m4.async_side_table.mark_type_async(fn_t1, True)

    assert_equal(sctx.m4.expr_types.find(e0).value(), str_tid)
    assert_equal(sctx.m4.expr_types.find(e1).value(), err_tid1)
    assert_equal(sctx.m4.decl_poisoned.find(decl0).value(), d1)
    assert_equal(sctx.m4.decl_poisoned.find(decl1).value(), d1)
    assert_false(sctx.m4.async_side_table.is_decl_async(fn_d0))
    assert_true(sctx.m4.async_side_table.is_decl_async(fn_d1))
    assert_false(sctx.m4.async_side_table.is_type_async(fn_t0))
    assert_true(sctx.m4.async_side_table.is_type_async(fn_t1))

    # 3. Nested trial A (inner rollback leaves outer trial mutations intact)
    var tok2 = sctx.begin_trial(dm_diag)
    assert_equal(sctx.m4.trial_depth, UInt32(2))
    sctx.m4.record_expr_type(e0, bool_tid)
    sctx.m4.record_expr_type(e2, bool_tid)
    sctx.m4.poison_decl(decl2, d2)
    sctx.m4.mark_decl_async(fn_d2, True)
    sctx.m4.mark_type_async(fn_t2, True)
    assert_equal(sctx.m4.expr_types.find(e0).value(), bool_tid)
    assert_equal(sctx.m4.expr_types.find(e2).value(), bool_tid)
    assert_equal(sctx.m4.decl_poisoned.find(decl2).value(), d2)
    assert_true(sctx.m4.async_side_table.is_decl_async(fn_d2))
    assert_true(sctx.m4.async_side_table.is_type_async(fn_t2))

    sctx.rollback_trial(tok2, dm_diag)
    assert_equal(sctx.m4.trial_depth, UInt32(1))
    assert_equal(sctx.m4.expr_types.find(e0).value(), str_tid)
    assert_false(Bool(sctx.m4.expr_types.find(e2)))
    assert_false(Bool(sctx.m4.decl_poisoned.find(decl2)))
    assert_false(sctx.m4.async_side_table.is_decl_async(fn_d2))
    assert_false(sctx.m4.async_side_table.is_type_async(fn_t2))
    # Outer mutations still intact
    assert_equal(sctx.m4.expr_types.find(e1).value(), err_tid1)
    assert_equal(sctx.m4.decl_poisoned.find(decl1).value(), d1)
    assert_true(sctx.m4.async_side_table.is_decl_async(fn_d1))
    assert_true(sctx.m4.async_side_table.is_type_async(fn_t1))

    # 4. Nested trial B (inner commit -> outer rollback MUST still undo inner's writes!)
    var tok3 = sctx.begin_trial(dm_diag)
    assert_equal(sctx.m4.trial_depth, UInt32(2))
    sctx.m4.record_expr_type(e3, bool_tid)
    sctx.m4.poison_decl(decl3, d2)
    sctx.m4.mark_decl_async(fn_d3, True)
    sctx.m4.mark_type_async(fn_t3, True)
    sctx.commit_trial(tok3, dm_diag)
    assert_equal(sctx.m4.trial_depth, UInt32(1))
    assert_equal(sctx.m4.expr_types.find(e3).value(), bool_tid)
    assert_equal(sctx.m4.decl_poisoned.find(decl3).value(), d2)
    assert_true(sctx.m4.async_side_table.is_decl_async(fn_d3))
    assert_true(sctx.m4.async_side_table.is_type_async(fn_t3))

    # Rollback outer trial -> restores exact pre-trial state (undoing both tok1 and committed tok3)
    sctx.rollback_trial(tok1, dm_diag)
    assert_equal(sctx.m4.trial_depth, UInt32(0))
    assert_equal(sctx.m4.async_side_table.trial_depth, UInt32(0))
    assert_equal(sctx.m4.expr_types.find(e0).value(), int_tid)
    assert_false(Bool(sctx.m4.expr_types.find(e1)))
    assert_false(Bool(sctx.m4.expr_types.find(e3)))
    assert_equal(sctx.m4.decl_poisoned.find(decl0).value(), d0)
    assert_false(Bool(sctx.m4.decl_poisoned.find(decl1)))
    assert_false(Bool(sctx.m4.decl_poisoned.find(decl3)))
    assert_true(sctx.m4.async_side_table.is_decl_async(fn_d0))
    assert_false(sctx.m4.async_side_table.is_decl_async(fn_d1))
    assert_false(sctx.m4.async_side_table.is_decl_async(fn_d3))
    assert_true(sctx.m4.async_side_table.is_type_async(fn_t0))
    assert_false(sctx.m4.async_side_table.is_type_async(fn_t1))
    assert_false(sctx.m4.async_side_table.is_type_async(fn_t3))
    assert_equal(len(sctx.m4._expr_types_undo), 0)
    assert_equal(len(sctx.m4._decl_poisoned_undo), 0)
    assert_equal(len(sctx.m4.async_side_table._decl_undo), 0)
    assert_equal(len(sctx.m4.async_side_table._type_undo), 0)
    assert_equal(len(sctx.m4.unify_memo), memo_len_before)

    # Remove sentinel and verify post-trial unify_memo works again at trial_depth == 0
    _ = sctx.m4.unify_memo.pop(TypePairKey(int_tid, str_tid), default=False)
    assert_true(sctx.unify(dm, str_tid, str_tid))
    assert_true(TypePairKey(str_tid, str_tid) in sctx.m4.unify_memo)

    # 5. Committed outer trial persists state and clears undo logs at trial_depth == 0
    var tok4 = sctx.begin_trial(dm_diag)
    sctx.m4.record_expr_type(e4, str_tid)
    sctx.m4.poison_decl(decl4, d2)
    sctx.m4.mark_decl_async(fn_d4, True)
    sctx.m4.mark_type_async(fn_t4, True)
    sctx.commit_trial(tok4, dm_diag)
    assert_equal(sctx.m4.trial_depth, UInt32(0))
    assert_equal(sctx.m4.expr_types.find(e4).value(), str_tid)
    assert_equal(sctx.m4.decl_poisoned.find(decl4).value(), d2)
    assert_true(sctx.m4.async_side_table.is_decl_async(fn_d4))
    assert_true(sctx.m4.async_side_table.is_type_async(fn_t4))
    assert_equal(len(sctx.m4._expr_types_undo), 0)
    assert_equal(len(sctx.m4._decl_poisoned_undo), 0)
    assert_equal(len(sctx.m4.async_side_table._decl_undo), 0)
    assert_equal(len(sctx.m4.async_side_table._type_undo), 0)

    # 6. Contradictory concrete equality `a == 1, b == 2, a == b` poisons Pair[a]/Pair[b]
    #    in unify_types while keeping unrelated Pair[c] == Pair[d] clean, and rolls back cleanly.
    var pair_decl = DeclId(920)
    var pa_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(921), int_tid)
    )
    var pb_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(922), int_tid)
    )
    var pc_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(923), int_tid)
    )
    var pd_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(924), int_tid)
    )
    var one_pe = dm.arenas.param_exprs.make_int(1, int_tid)
    var two_pe = dm.arenas.param_exprs.make_int(2, int_tid)
    var pair_a = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([pa_pe]))
        )
    )
    var pair_b = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([pb_pe]))
        )
    )
    var pair_c = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([pc_pe]))
        )
    )
    var pair_d = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_decl, dm.arenas.types.intern_param_slice(ImmSpan([pd_pe]))
        )
    )
    var tok_c = sctx.begin_trial(dm_diag)
    sctx.eval_ctx.assumptions.union_eq_in(dm.arenas.param_exprs, pa_pe, one_pe)
    sctx.eval_ctx.assumptions.union_eq_in(dm.arenas.param_exprs, pb_pe, two_pe)
    sctx.eval_ctx.assumptions.union_eq_in(dm.arenas.param_exprs, pa_pe, pb_pe)
    sctx.eval_ctx.assumptions.union_eq(pc_pe, pd_pe)
    assert_true(sctx.eval_ctx.assumptions.has_any_poisoned_eq())
    assert_false(sctx.unify(dm, pair_a, pair_b))
    assert_false(sctx.unify(dm, pair_a, pair_a))
    assert_true(sctx.unify(dm, pair_c, pair_d))
    sctx.rollback_trial(tok_c, dm_diag)
    assert_false(sctx.eval_ctx.assumptions.has_any_poisoned_eq())
    assert_true(sctx.unify(dm, pair_a, pair_a))


def test_m8_moco4250_mojoc_disjunction_residual_conds_and_opaque_mlir() raises:
    """M8 Wave 2A: MOCO-4250 .mojoc POC::Or disjunction & residual_conds preservation,
    MOCO-4470 is_effectively_raising/unify_is_never under WhereAssumptionSet,
    and structural MLIR opaque <expr> tightening."""
    # 1. MOCO-4250: .mojoc diamond propagation uses POC::Or instead of diamond-constraint-disagree
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    _ = dm.pg.ensure_top_level(dm.arenas)
    var scope = dm.pg.top_level_scope
    var mod_id = dm.pg.top_level_module
    var top_d = dm.pg.top_level_decl

    var any_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "AnyType", List[TraitRefId]()
    )
    var base_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "Base", [any_r[1]]
    )
    var d1_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "Der1", [base_r[1], any_r[1]]
    )
    var d2_r = _make_trait_decl_with_parents(
        dm, scope, mod_id, top_d, "Der2", [base_r[1], any_r[1]]
    )

    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var bool_tid = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var n_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, int_tid)
    )
    var zero_e = dm.arenas.param_exprs.make_int(0, int_tid)
    var one_e = dm.arenas.param_exprs.make_int(1, int_tid)
    var c1_pe = dm.arenas.param_exprs.fold_param_op(
        ParamOpCode.gt,
        dm.arenas.param_exprs.push_args(ImmSpan([n_ref, zero_e])),
        bool_tid,
    )
    var c2_pe = dm.arenas.param_exprs.fold_param_op(
        ParamOpCode.eq,
        dm.arenas.param_exprs.push_args(ImmSpan([n_ref, one_e])),
        bool_tid,
    )
    var c1_id = dm.arenas.constraints.intern(c1_pe)
    var c2_id = dm.arenas.constraints.intern(c2_pe)

    var mojoc_sym = dm.arenas.interner.intern("MojocDia")
    var mojoc_d = dm.arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.unparsed,
            mojoc_sym,
            top_d,
            mod_id,
            scope,
            FileSpan(FileId(0), 0, 10),
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var dia_specs: List[ConformanceSpec] = [
        ConformanceSpec(d1_r[1], c1_id, False, 0),
        ConformanceSpec(d2_r[1], c2_id, False, 0),
    ]
    var mojoc_prop = resolve_propagated_constraints(
        dm,
        dm_diag,
        mojoc_d,
        ImmSpan(dia_specs),
        any_r[1],
        FileSpan.INVALID,
    )
    assert_false(Bool(mojoc_prop[1]))
    assert_false(_has_diag(dm_diag, "diamond-constraint-disagree"))
    var saw_base_or = False
    var saw_any_uncond = False
    for i in range(len(mojoc_prop[0])):
        if mojoc_prop[0][i].trait_ref == base_r[1]:
            var b_cid = mojoc_prop[0][i].condition
            assert_true(b_cid.is_valid())
            var b_prop = dm.arenas.constraints.get(b_cid).proposition
            if case .param_op(op_b, _, _) = dm.arenas.param_exprs.nodes[
                Int(b_prop.raw)
            ]:
                assert_true(op_b == ParamOpCode.logical_or)
                saw_base_or = True
        elif mojoc_prop[0][i].trait_ref == any_r[1]:
            assert_false(mojoc_prop[0][i].condition.is_valid())
            saw_any_uncond = True
    assert_true(saw_base_or)
    assert_true(saw_any_uncond)

    # .mojo_source diamond STILL emits diamond-constraint-disagree
    var src_d = _dummy_type_decl(
        dm, scope, mod_id, top_d, DeclKind.struct_decl, "SourceDiaBad"
    )[0]
    var src_prop = resolve_propagated_constraints(
        dm,
        dm_diag,
        src_d,
        ImmSpan(dia_specs),
        any_r[1],
        FileSpan(FileId(0), 0, 5),
    )
    assert_true(Bool(src_prop[1]))
    assert_true(_has_diag(dm_diag, "diamond-constraint-disagree"))

    # 2. merge_two_metatype_bounds preserves residual_conds on M4InferenceState
    var src_merge = String(
        "trait AnyType:\n    pass\n"
        "trait Parent:\n    pass\n"
        "struct Int:\n    pass\n"
        "struct Good(Parent):\n    pass\n"
        "struct CondBox[T: AnyType](Parent where T == Int):\n    pass\n"
        "def probe[U: AnyType]():\n    pass\n"
    )
    var m_diag = DiagnosticEngine()
    var m_fid = FileId.INVALID
    var m_fdecl = DeclId.INVALID
    var m_mscope = ScopeId.INVALID
    var m_dm = _setup_dm_from_src(
        m_diag, "m8_merge_res.mojo", src_merge, m_fid, m_fdecl, m_mscope
    )
    var m_ectx = EvalContext()
    var m_m4 = M4InferenceState()
    var good_d = _find_decl_in_scope(m_dm, m_mscope, "Good").value()
    var cond_d = _find_decl_in_scope(m_dm, m_mscope, "CondBox").value()
    var probe_d = _find_decl_in_scope(m_dm, m_mscope, "probe").value()
    _ = m_dm.resolve_decl_signature(m_diag, good_d, FileSpan.INVALID)
    _ = m_dm.resolve_decl_signature(m_diag, cond_d, FileSpan.INVALID)
    _ = m_dm.resolve_decl_signature(m_diag, probe_d, FileSpan.INVALID)
    var probe_p0 = m_dm.arenas.decls.decl_ids_view(
        m_dm.arenas.decls.get_signature(probe_d).param_decls
    )[0]
    var probe_p0_pe = m_dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(probe_p0, m_dm.arenas.types.type_type())
    )
    var good_tid = m_dm.arenas.decls.get_signature(good_d).type_id
    if case .meta_type(ug) = m_dm.arenas.types.get(good_tid).kind:
        good_tid = ug
    var cond_tid = m_dm.arenas.types.intern(
        TypeKind.struct_type(
            cond_d,
            m_dm.arenas.types.intern_param_slice(ImmSpan([probe_p0_pe])),
        )
    )
    var merged_tid = merge_two_metatype_bounds(
        m_dm, m_diag, m_ectx, m_m4, cond_tid, good_tid
    )
    var preserved_rc = m_m4.get_merged_metatype_residual_conds(merged_tid)
    assert_true(len(preserved_rc) >= 1)

    # 3. Structural MLIR opaque <expr> tightening
    assert_true(
        opaque_mlir_types_compatible(
            "!kgen.simd<<expr>, bool>", "!kgen.simd<4, bool>"
        )
    )
    assert_true(
        opaque_mlir_types_compatible("!kgen.simd<1, f32>", "!pop.scalar<f32>")
    )
    assert_true(
        opaque_mlir_types_compatible(
            "!kgen.pointer<<expr>, 0>", "!kgen.pointer<i64, 0>"
        )
    )
    assert_false(
        opaque_mlir_types_compatible(
            "!kgen.simd<<expr>, bool>", "!kgen.simd<4, f32>"
        )
    )
    assert_false(
        opaque_mlir_types_compatible(
            "!kgen.pointer<<expr>, 0>", "!kgen.pointer<i64, 3>"
        )
    )
    assert_false(
        opaque_mlir_types_compatible(
            "!lit.ref<i64, <expr>>", "!lit.ref<f64, orig>"
        )
    )

    # 4. MOCO-4470 unified is_effectively_raising (Never & `where E == Never`)
    var sctx = SolverContext()
    var never_tid = dm.arenas.types.intern(TypeKind.never_type())
    var e_pd = DeclId(99)
    var e_tid = dm.arenas.types.intern(TypeKind.param_decl_type(e_pd))
    var m_non = FnMetadata(
        False,
        TypeId.INVALID,
        False,
        False,
        False,
        False,
        True,
        False,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
    )
    var m_never = m_non
    m_never.is_raising = True
    m_never.error_type = never_tid
    var m_e = m_non
    m_e.is_raising = True
    m_e.error_type = e_tid
    var m_err = m_non
    m_err.is_raising = True
    m_err.error_type = int_tid

    assert_false(is_effectively_raising(m_non, sctx, dm))
    assert_false(is_effectively_raising(m_never, sctx, dm))
    assert_true(is_effectively_raising(m_err, sctx, dm))
    assert_true(is_effectively_raising(m_e, sctx, dm))

    var g_ev = sctx.eval_ctx.push_assumption_scope()
    var e_pe = dm.arenas.param_exprs.make_type(e_tid)
    var never_pe = dm.arenas.param_exprs.make_type(never_tid)
    sctx.eval_ctx.assumptions.union_eq(e_pe, never_pe)
    assert_false(is_effectively_raising(m_e, sctx, dm))
    sctx.eval_ctx.pop_assumption_scope(g_ev)
    assert_true(is_effectively_raising(m_e, sctx, dm))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m4a_ctx_traits", filter)
    runner.run(
        "test_solver_ctx_core_ir_and_rule_e1_e3",
        test_solver_ctx_core_ir_and_rule_e1_e3,
    )
    runner.run(
        "test_solver_ctx_transactional_trial_moco_5244",
        test_solver_ctx_transactional_trial_moco_5244,
    )
    runner.run(
        "test_unify_types_pair_u511_dag_memo_and_rule_e3",
        test_unify_types_pair_u511_dag_memo_and_rule_e3,
    )
    runner.run(
        "test_unify_types_moco_4355_4470_4022",
        test_unify_types_moco_4355_4470_4022,
    )
    runner.run(
        "test_traits_intersection_moco4627_and_t2_e9_e12",
        test_traits_intersection_moco4627_and_t2_e9_e12,
    )
    runner.run(
        "test_traits_injected_enum_union_and_linear_else",
        test_traits_injected_enum_union_and_linear_else,
    )
    runner.run(
        "test_traits_conditional_negated_moco4250_and_diamond_propagation",
        test_traits_conditional_negated_moco4250_and_diamond_propagation,
    )
    runner.run(
        "test_traits_calroc_moco2068_4153_diamond_default_and_rule_e2",
        test_traits_calroc_moco2068_4153_diamond_default_and_rule_e2,
    )
    runner.run(
        "test_traits_extension_moco522_orphan_and_collisions",
        test_traits_extension_moco522_orphan_and_collisions,
    )
    runner.run(
        "test_traits_some_trait_upcast_downcast_merge_and_cache_safety",
        test_traits_some_trait_upcast_downcast_merge_and_cache_safety,
    )
    runner.run(
        "test_comptime_cf_all_remaining_typelist_paramlist_combinators",
        test_comptime_cf_all_remaining_typelist_paramlist_combinators,
    )
    runner.run(
        "test_traits_generic_fn_witness_matching_and_diamond_override",
        test_traits_generic_fn_witness_matching_and_diamond_override,
    )
    runner.run(
        "test_traits_metatype_merge_unknown_logical_or_and_orphan_ancestor",
        test_traits_metatype_merge_unknown_logical_or_and_orphan_ancestor,
    )
    runner.run(
        "test_traits_enum_opt_out_cascade_and_direct_contradiction",
        test_traits_enum_opt_out_cascade_and_direct_contradiction,
    )
    runner.run(
        "test_comptime_cf_symbolic_partial_kw_and_unchallenged_combinators",
        test_comptime_cf_symbolic_partial_kw_and_unchallenged_combinators,
    )
    runner.run(
        "test_unify_types_capture_origins_rule_e3_regression",
        test_unify_types_capture_origins_rule_e3_regression,
    )
    runner.run(
        "test_unify_types_fn_meta_non_raising_and_assump_error_rule_e3_regression",
        test_unify_types_fn_meta_non_raising_and_assump_error_rule_e3_regression,
    )
    runner.run(
        "test_unify_types_eq_class_and_origin_bfs_poison_rule_e3_regression",
        test_unify_types_eq_class_and_origin_bfs_poison_rule_e3_regression,
    )
    runner.run(
        "test_unify_types_transitive_eq_poison_and_origin_val_rule_e3_regression",
        test_unify_types_transitive_eq_poison_and_origin_val_rule_e3_regression,
    )
    runner.run(
        "test_solver_trial_m4_checkpoint_nested_and_unify_memo_gate",
        test_solver_trial_m4_checkpoint_nested_and_unify_memo_gate,
    )
    runner.run(
        "test_m8_moco4250_mojoc_disjunction_residual_conds_and_opaque_mlir",
        test_m8_moco4250_mojoc_disjunction_residual_conds_and_opaque_mlir,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
