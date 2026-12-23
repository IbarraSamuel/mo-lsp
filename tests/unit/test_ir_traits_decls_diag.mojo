"""Unit tests for traits_ir.mojo, decls.mojo, and diag/engine.mojo."""

from std.collections import ImmSpan, List, Optional
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import (
    DIAG_SPEC_BIT,
    DiagnosticEngine,
    DiagnosticSeverity,
    FileDiagEngine,
    is_spec_diag_id,
)
from mo_check.ir.decls import (
    DeclArena,
    DeclBody,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    ScopeArena,
    ScopeKind,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConstraintId,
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
    TriBool,
    TypeId,
)
from mo_check.ir.param_expr import PValue
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConformanceCacheKey,
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
    ConstraintArena,
    TraitArena,
    WitnessKind,
    WitnessRecord,
)


def test_traits_ir_arenas() raises:
    var diag = DiagnosticEngine()
    var ca = ConstraintArena()
    var loc = FileSpan(FileId(1), 10, 20)
    var c1 = ca.intern(ParamExprId(1), 0, loc)
    var c2 = ca.intern(ParamExprId(1), 0, loc)
    var c3 = ca.intern(ParamExprId(2), 5, loc)
    assert_equal(c1, c2)
    assert_true(c1 != c3)
    assert_true(ca.is_valid_id(c1))
    assert_false(ca.is_valid_id(ConstraintId(999)))
    assert_equal(ca.count(), UInt32(2))
    assert_equal(ca.get(c3).else_message_sym, UInt32(5))

    var ta = TraitArena()
    var t_any = ta.intern_simple(DeclId(1))
    var t_copy = ta.intern_trait_ref(
        DeclId(2), SliceSpan.EMPTY, [t_any], [t_any], False
    )
    assert_equal(ta.count(), UInt32(2))
    assert_equal(len(ta.snapshot_immediate_parents(t_copy)), 1)
    assert_equal(ta.snapshot_canonical_ancestors(t_copy)[0], t_any)

    var err_d = diag.emit("trait-error", loc, "bad trait")
    ta.mark_erroneous(t_copy, err_d)
    assert_true(ta.get(t_copy).is_erroneous)
    assert_equal(ta.get(t_copy).primary_diag, err_d)

    var confs = ConformanceArena()
    var w_span = confs.push_witnesses(
        [
            WitnessRecord(
                DeclId(10),
                DeclId(20),
                WitnessKind.fn_witness(DeclId(20), ParamExprId.INVALID),
                True,
            )
        ]
    )
    var cid = confs.add_conformance(
        ConformanceRecord(
            target_decl=DeclId(3),
            spec=ConformanceSpec(t_copy, ConstraintId.INVALID, False, 0),
            source_kind=ConformanceSourceKind.struct_decl,
            source_decl=DeclId(3),
            immediate_parents=confs.push_trait_refs([t_any]),
            witnesses=w_span,
            is_erroneous=False,
            primary_diag=DiagId.INVALID,
        )
    )
    assert_equal(confs.count(), UInt32(1))
    assert_equal(len(confs.conformances_for_target(DeclId(3))), 1)
    var ck = ConformanceCacheKey(DeclId(3), t_copy, TypeId.INVALID)
    confs.cache[ck] = TriBool.yes
    assert_true(confs.cache.find(ck) is not None)
    confs.invalidate_cache()
    assert_true(confs.cache.find(ck) is None)
    confs.mark_erroneous(cid, err_d)
    assert_true(confs.get(cid).is_erroneous)


def test_decl_arena_and_scope_arena() raises:
    var diag = DiagnosticEngine()
    var da = DeclArena()
    var loc = FileSpan(FileId(1), 0, 15)

    var var_decl = da.alloc_decl(
        DeclEntry(
            kind=DeclKind.var_decl,
            source_kind=DeclOriginSource.mojo_source,
            resolvedness=DeclResolvedness.unparsed,
            name_sym=1,
            parent_decl=DeclId.INVALID,
            owner_module=ModuleId(0),
            scope=ScopeId(0),
            span=loc,
            is_erroneous=False,
            primary_diag=DiagId.INVALID,
            signature_idx=DeclEntry.INVALID_ARENA_IDX,
            body_idx=DeclEntry.INVALID_ARENA_IDX,
            bytecode_handle=0,
        )
    )
    assert_false(da.has_signature(var_decl))
    assert_false(da.has_body(var_decl))

    # Setting signature with TypeId.INVALID on var_decl sets unresolved_slot
    _ = da.set_signature(
        var_decl,
        DeclSignature(
            decl=var_decl,
            type_id=TypeId.INVALID,
            param_decls=SliceSpan.EMPTY,
            where_constraints=SliceSpan.EMPTY,
            conformances=SliceSpan.EMPTY,
            members_scope=ScopeId.INVALID,
            is_public=True,
            type_convention=TypeConvention.memory_only,
            linear_error_msg_sym=0,
            allow_legacy_any_origin_fields=False,
        ),
    )
    assert_true(da.has_signature(var_decl))
    assert_true(
        da.get_entry(var_decl).resolvedness == DeclResolvedness.unresolved_slot
    )

    # Upgrading signature to concrete TypeId sets resolvedness.signature
    _ = da.set_signature(
        var_decl,
        DeclSignature(
            decl=var_decl,
            type_id=TypeId(0),
            param_decls=SliceSpan.EMPTY,
            where_constraints=SliceSpan.EMPTY,
            conformances=SliceSpan.EMPTY,
            members_scope=ScopeId.INVALID,
            is_public=True,
            type_convention=TypeConvention.register_passable_trivial,
            linear_error_msg_sym=0,
            allow_legacy_any_origin_fields=False,
        ),
    )
    assert_true(
        da.get_entry(var_decl).resolvedness == DeclResolvedness.signature
    )
    assert_true(
        DeclResolvedness.body.at_least(da.get_entry(var_decl).resolvedness)
    )

    _ = da.set_body(
        var_decl,
        DeclBody(
            decl=var_decl,
            root_stmt=StmtId.INVALID,
            init_expr=ExprId(0),
            comptime_value=Optional[PValue](PValue.none_val()),
            child_decls=SliceSpan.EMPTY,
            witness_impls=SliceSpan.EMPTY,
        ),
    )
    assert_true(da.has_body(var_decl))
    assert_true(da.get_entry(var_decl).resolvedness == DeclResolvedness.body)

    var err_d = diag.emit("decl-error", loc, "bad decl")
    da.mark_erroneous(var_decl, err_d)
    assert_true(da.get_entry(var_decl).is_erroneous)
    assert_equal(da.get_entry(var_decl).primary_diag, err_d)

    # ScopeArena O(1) lookup, shadowing, overloads, wildcard imports, cycle guard
    var sa = ScopeArena()
    var mod_scope = sa.create_scope(ScopeKind.module_scope)
    var fn_scope = sa.create_scope(ScopeKind.fn_scope, mod_scope, var_decl)
    assert_equal(sa.parent_of(fn_scope), mod_scope)
    assert_equal(sa.owner_decl_of(fn_scope), var_decl)
    assert_true(sa.kind_of(fn_scope) == ScopeKind.fn_scope)

    sa.bind(mod_scope, 10, DeclId(1))
    sa.bind(mod_scope, 10, DeclId(2))
    sa.bind(mod_scope, 10, DeclId(1))  # deduplicates exact DeclId
    assert_equal(len(sa.lookup_local(mod_scope, 10)), 2)

    sa.bind(fn_scope, 20, DeclId(3))
    assert_equal(len(sa.lookup_lexical(fn_scope, 10)), 2)
    assert_equal(sa.lookup_lexical(fn_scope, 20)[0], DeclId(3))
    assert_equal(len(sa.lookup_lexical(fn_scope, 999)), 0)

    sa.add_wildcard_import(mod_scope, [UInt32(100), UInt32(101)], loc)
    var wcs = sa.wildcard_imports_of(mod_scope)
    assert_equal(len(wcs), 1)
    var path_syms = sa.wildcard_path_snapshot(wcs[0])
    assert_equal(len(path_syms), 2)
    assert_equal(path_syms[0], UInt32(100))
    assert_equal(path_syms[1], UInt32(101))


def test_diagnostic_engine_speculative_transactions() raises:
    var engine = DiagnosticEngine()
    var span1 = FileSpan(FileId(0), 1, 5)
    var span2 = FileSpan(FileId(0), 6, 12)

    var d_perm = engine.emit("type-mismatch", span1, "cannot convert A to B")
    assert_true(d_perm.is_valid())
    assert_true(engine.is_record_committed(d_perm))
    assert_equal(engine.committed_error_count(), 1)

    var mark = engine.checkpoint()
    var d_spec1 = engine.reserve_speculative(
        "unsatisfied-where", span2, "where cond failed"
    )
    var d_spec2 = engine.reserve_speculative(
        "warning-code", span2, "minor warning", DiagnosticSeverity.warning
    )
    assert_true(d_spec1.is_valid())
    assert_false(engine.is_record_committed(d_spec1))
    assert_equal(engine.total_count(), 3)
    assert_equal(engine.committed_count(), 1)

    # Rollback discards uncommitted speculative records without removing DiagIds
    engine.rollback_speculative(mark)
    assert_true(engine.is_record_discarded(d_spec1))
    assert_true(engine.is_record_discarded(d_spec2))
    assert_equal(engine.total_count(), 3)
    assert_equal(engine.committed_count(), 1)
    assert_true(engine.is_valid_id(d_spec1))
    # Once discarded, commit_speculative is a no-op
    engine.commit_speculative(d_spec1)
    assert_false(engine.is_record_committed(d_spec1))

    # Commit path + notes + custom_else_msg + deduplication
    var mark2 = engine.checkpoint()
    var d_spec3 = engine.reserve_speculative(
        "where-violated", span2, "constraint failed"
    )
    engine.add_note(d_spec3, span1, "declared here")
    engine.set_custom_else_msg(d_spec3, "custom where message")
    engine.commit_since(mark2)
    assert_true(engine.is_record_committed(d_spec3))
    assert_equal(len(engine.get_record(d_spec3).notes), 1)
    if case .some(msg) = engine.get_record(d_spec3).custom_else_msg:
        assert_equal(msg, "custom where message")
    else:
        assert_true(False)

    # Duplicate committed diagnostic is filtered by deduplicated_committed_indices
    _ = engine.emit("type-mismatch", span1, "cannot convert A to B")
    var w_id = engine.emit(
        "unused-var", span2, "unused", DiagnosticSeverity.warning
    )
    assert_true(w_id.is_valid())
    assert_equal(engine.committed_count(), 4)
    assert_equal(engine.committed_error_count(), 3)
    assert_equal(engine.committed_warning_count(), 1)
    assert_true(engine.has_errors(warnings_as_errors=False))
    assert_equal(len(engine.committed_record_indices()), 4)
    assert_equal(len(engine.deduplicated_committed_indices()), 3)

    # Diagnostics differing only by custom_else_msg or notes are NOT collapsed
    var d_else1 = engine.emit(
        "where-violated",
        span1,
        "constraint failed",
        DiagnosticSeverity.error,
        Optional[String]("custom else A"),
    )
    var d_else2 = engine.emit(
        "where-violated",
        span1,
        "constraint failed",
        DiagnosticSeverity.error,
        Optional[String]("custom else B"),
    )
    var d_else1_dup = engine.emit(
        "where-violated",
        span1,
        "constraint failed",
        DiagnosticSeverity.error,
        Optional[String]("custom else A"),
    )
    var d_else1_noted = engine.emit(
        "where-violated",
        span1,
        "constraint failed",
        DiagnosticSeverity.error,
        Optional[String]("custom else A"),
    )
    engine.add_note(d_else1_noted, span2, "note 1")
    assert_true(d_else1.is_valid() and d_else2.is_valid())
    assert_true(d_else1_dup.is_valid() and d_else1_noted.is_valid())
    # d_else1 and d_else1_dup collapse (1), d_else2 stays (1), d_else1_noted stays (1) -> +3 unique
    assert_equal(len(engine.deduplicated_committed_indices()), 6)


def test_diagnostic_engine_10k_rollback_reclamation() raises:
    var diag = DiagnosticEngine()
    var span1 = FileSpan(FileId(0), 1, 5)
    var span2 = FileSpan(FileId(0), 6, 12)

    # Bit-tag helper invariants (INVALID and INTERNAL_FALLBACK must NOT test as spec IDs)
    assert_false(is_spec_diag_id(DiagId.INVALID))
    assert_false(is_spec_diag_id(DiagId.INTERNAL_FALLBACK))
    assert_false(is_spec_diag_id(DiagId(0)))
    assert_true(is_spec_diag_id(DiagId(DIAG_SPEC_BIT)))
    assert_true(DiagnosticEngine.is_spec_diag_id(DiagId(DIAG_SPEC_BIT | 7)))

    for i in range(10000):
        var mark = diag.checkpoint()
        assert_equal(mark, UInt32(0))
        var s1 = diag.emit_spec("spec-err", span1, "speculative trial error")
        var s2 = diag.emit_spec(
            "spec-warn",
            span2,
            "speculative trial warning",
            DiagnosticSeverity.warning,
        )
        if i == 0 or i == 9999:
            assert_true(is_spec_diag_id(s1))
            assert_true(is_spec_diag_id(s2))
            assert_true(diag.has_record(s1))
            assert_equal(diag.get_record(s1).code, "spec-err")
            assert_equal(diag.spec_count(), 2)
            assert_equal(diag.error_count(), 0)
            assert_equal(diag.warning_count(), 0)
            assert_equal(len(diag.committed_records()), 0)
        diag.rollback_and_reclaim(mark)

    assert_equal(len(diag.spec_records), 0)
    assert_equal(len(diag.records), 0)
    assert_equal(diag.total_count(), 0)
    assert_equal(diag.error_count(), 0)
    assert_equal(diag.warning_count(), 0)

    # Reclaimed speculative ID falls back safely without crashing
    var reclaimed = DiagId(DIAG_SPEC_BIT | UInt32(0))
    assert_false(diag.has_record(reclaimed))
    assert_false(diag.is_valid_id(reclaimed))
    assert_false(diag.is_record_committed(reclaimed))
    assert_true(diag.is_record_discarded(reclaimed))
    assert_equal(diag.get_record(reclaimed).id, DiagId.INVALID)


def test_diagnostic_engine_promote_spec_diag() raises:
    var diag = DiagnosticEngine()
    var span1 = FileSpan(FileId(0), 10, 20)
    var span2 = FileSpan(FileId(0), 25, 35)

    var mark = diag.begin_spec_scope()
    assert_true(diag.is_in_spec_scope())
    var s_win = diag.emit(
        "type-mismatch",
        span1,
        "winning trial error",
        DiagnosticSeverity.error,
    )
    diag.add_note(s_win, span2, "note attached before promotion")
    diag.set_custom_else_msg(s_win, "promoted custom else")

    var s_drop = diag.emit(
        "no-matching-overload",
        span2,
        "discarded candidate error",
    )
    var s_warn = diag.emit(
        "unused-var",
        span2,
        "discarded candidate warning",
        DiagnosticSeverity.warning,
    )
    assert_true(is_spec_diag_id(s_win))
    assert_true(is_spec_diag_id(s_drop))
    assert_true(is_spec_diag_id(s_warn))
    assert_equal(len(diag.spec_records), 3)
    assert_equal(len(diag.records), 0)
    assert_equal(diag.error_count(), 0)
    assert_equal(diag.warning_count(), 0)
    assert_equal(len(diag.committed_records()), 0)
    assert_true(diag.has_spec_errors_since(mark))
    assert_equal(diag.spec_error_count_since(mark), 2)

    # Promote winning error to permanent committed pool; idempotent on repeat
    var committed_id = diag.promote_spec_diag(s_win)
    assert_equal(committed_id, DiagId(0))
    assert_false(is_spec_diag_id(committed_id))
    assert_equal(diag.promote_spec_diag(s_win), DiagId(0))
    assert_equal(len(diag.records), 1)

    # Rollback the rest of the trial
    diag.end_spec_scope_rollback(mark)
    assert_false(diag.is_in_spec_scope())
    assert_equal(len(diag.spec_records), 0)
    assert_equal(len(diag.records), 1)
    assert_equal(diag.error_count(), 1)
    assert_equal(diag.committed_error_count(), 1)
    assert_equal(diag.warning_count(), 0)
    assert_equal(len(diag.committed_records()), 1)

    assert_true(diag.has_record(committed_id))
    assert_true(diag.is_record_committed(committed_id))
    assert_equal(diag.get_record(committed_id).id, DiagId(0))
    assert_equal(diag.get_record(committed_id).code, "type-mismatch")
    assert_equal(len(diag.get_record(committed_id).notes), 1)
    if case .some(cmsg) = diag.get_record(committed_id).custom_else_msg:
        assert_equal(cmsg, "promoted custom else")
    else:
        assert_true(False)

    # Reclaimed speculative IDs are no longer live and cannot be promoted
    assert_false(diag.has_record(s_drop))
    assert_equal(diag.get_record(s_drop).id, DiagId.INVALID)
    assert_equal(diag.promote_spec_diag(s_drop), DiagId.INVALID)

    # Subsequent checkpoint() tracks spec_records (0), independent of len(records) (1)
    var mark2 = diag.checkpoint()
    assert_equal(mark2, UInt32(0))
    var s_after = diag.emit_spec("after-err", span1, "ephemeral")
    assert_equal(len(diag.spec_records), 1)
    assert_equal(diag.error_count(), 1)
    assert_true(diag.has_record(s_after))
    diag.rollback_and_reclaim(mark2)
    assert_equal(len(diag.spec_records), 0)
    assert_equal(len(diag.records), 1)
    assert_equal(diag.error_count(), 1)


def test_diagnostic_engine_nested_spec_scopes() raises:
    var diag = FileDiagEngine()
    var span1 = FileSpan(FileId(0), 1, 5)
    var span2 = FileSpan(FileId(0), 10, 15)
    var span3 = FileSpan(FileId(0), 20, 25)

    # Case A: inner commits, outer rolls back -> everything reclaimed, 0 committed
    var m_outer_a = diag.begin_spec_scope()
    _ = diag.emit("outer-err", span1, "outer")
    var m_inner_a = diag.begin_spec_scope()
    _ = diag.emit("inner-err", span2, "inner")
    diag.end_spec_scope_commit(m_inner_a)
    assert_true(diag.is_in_spec_scope())
    assert_equal(len(diag.records), 0)
    assert_equal(len(diag.spec_records), 2)
    diag.end_spec_scope_rollback(m_outer_a)
    assert_false(diag.is_in_spec_scope())
    assert_equal(len(diag.records), 0)
    assert_equal(len(diag.spec_records), 0)
    assert_equal(diag.error_count(), 0)

    # Case B: inner rolls back, outer commits -> only outer survives
    var m_outer_b = diag.begin_spec_scope()
    var s_keep1 = diag.emit("outer-keep-1", span2, "outer 1")
    var m_inner_b = diag.begin_spec_scope()
    _ = diag.emit("inner-drop", span3, "dropped inner")
    diag.end_spec_scope_rollback(m_inner_b)
    assert_equal(len(diag.spec_records), 1)
    # reserve_speculative inside spec_scope also routes to spec_records
    var s_keep2 = diag.reserve_speculative("outer-keep-2", span1, "outer 2")
    assert_true(is_spec_diag_id(s_keep1))
    assert_true(is_spec_diag_id(s_keep2))
    assert_equal(len(diag.spec_records), 2)
    diag.end_spec_scope_commit(m_outer_b)
    assert_false(diag.is_in_spec_scope())
    assert_equal(len(diag.spec_records), 0)
    assert_equal(len(diag.records), 2)
    assert_equal(diag.error_count(), 2)
    assert_equal(diag.records[0].code, "outer-keep-1")
    assert_equal(diag.records[0].id, DiagId(0))
    assert_equal(diag.records[1].code, "outer-keep-2")
    assert_equal(diag.records[1].id, DiagId(1))

    # Case C: nested both commit + deterministic ordering over committed pool
    var m_outer_c = diag.begin_spec_scope()
    var s_pre_prom = diag.emit("pre-promoted", span3, "already promoted")
    var c_pre = diag.promote_spec_diag(s_pre_prom)
    assert_equal(c_pre, DiagId(2))
    var s_disc = diag.emit("discarded-in-scope", span3, "explicitly discarded")
    diag.discard_speculative(s_disc)
    var m_inner_c = diag.begin_spec_scope()
    _ = diag.emit("inner-keep", span1, "inner survives")
    diag.end_spec_scope_commit(m_inner_c)
    diag.end_spec_scope_commit(m_outer_c)
    # s_pre_prom must NOT duplicate, s_disc must NOT commit, inner-keep commits -> total 4
    assert_equal(len(diag.spec_records), 0)
    assert_equal(len(diag.records), 4)
    assert_equal(diag.error_count(), 4)
    var ordered = diag.sort_deterministic([String("a.mojo")])
    assert_equal(len(ordered), 4)
    assert_equal(diag.records[Int(ordered[0])].span.start_byte, UInt32(1))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_ir_traits_decls_diag", filter)
    runner.run("test_traits_ir_arenas", test_traits_ir_arenas)
    runner.run(
        "test_decl_arena_and_scope_arena", test_decl_arena_and_scope_arena
    )
    runner.run(
        "test_diagnostic_engine_speculative_transactions",
        test_diagnostic_engine_speculative_transactions,
    )
    runner.run(
        "test_diagnostic_engine_10k_rollback_reclamation",
        test_diagnostic_engine_10k_rollback_reclamation,
    )
    runner.run(
        "test_diagnostic_engine_promote_spec_diag",
        test_diagnostic_engine_promote_spec_diag,
    )
    runner.run(
        "test_diagnostic_engine_nested_spec_scopes",
        test_diagnostic_engine_nested_spec_scopes,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
