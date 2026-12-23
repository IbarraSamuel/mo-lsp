"""Unit tests for mo_check.ir.ids and mo_check.ir.interner."""

from std.collections import Dict, ImmSpan, List
from std.sys.defines import get_defined_bool
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.render import FileLineIndex as RenderFileLineIndex
from mo_check.ir.decls import (
    DeclArena,
    DeclBody,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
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
    IdArena,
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
from mo_check.ir.line_index import FileLineIndex, LspPosition, LspRange
from mo_check.ir.param_expr import ParamExprNode, ParamExprStore, PValue
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
    TraitRefArena,
)
from mo_check.ir.types import TypeArena, TypeKind
from mo_check.syntax.ast import ExprKind, FileAstArena, StmtKind


def test_all_13_canonical_ids() raises:
    assert_false(ModuleId.INVALID.is_valid())
    assert_true(ModuleId(0).is_valid())
    assert_false(FileId.INVALID.is_valid())
    assert_true(FileId(1).is_valid())
    assert_false(ScopeId.INVALID.is_valid())
    assert_true(ScopeId(2).is_valid())
    assert_false(DeclId.INVALID.is_valid())
    assert_true(DeclId(3).is_valid())
    assert_false(TypeId.INVALID.is_valid())
    assert_true(TypeId(4).is_valid())
    assert_false(ParamExprId.INVALID.is_valid())
    assert_true(ParamExprId(5).is_valid())
    assert_false(OriginId.INVALID.is_valid())
    assert_true(OriginId(6).is_valid())
    assert_false(ConstraintId.INVALID.is_valid())
    assert_true(ConstraintId(7).is_valid())
    assert_false(TraitRefId.INVALID.is_valid())
    assert_true(TraitRefId(8).is_valid())
    assert_false(ConformanceId.INVALID.is_valid())
    assert_true(ConformanceId(9).is_valid())
    assert_false(ExprId.INVALID.is_valid())
    assert_true(ExprId(10).is_valid())
    assert_false(StmtId.INVALID.is_valid())
    assert_true(StmtId(11).is_valid())
    assert_false(DiagId.INVALID.is_valid())
    assert_true(DiagId(12).is_valid())

    var map = Dict[TypeId, Int]()
    map[TypeId(42)] = 99
    assert_true(map.find(TypeId(42)) is not None)
    assert_true(map.find(TypeId(43)) is None)
    assert_true(String(DeclId(7)).byte_length() > 0)


def test_slice_span_and_id_arena() raises:
    assert_true(SliceSpan.EMPTY.is_empty())
    var pool: List[Int] = [10, 20, 30, 40, 50]
    var span = SliceSpan(1, 3)
    assert_false(span.is_empty())
    var view = span.view(ImmSpan(pool))
    assert_equal(len(view), 3)
    assert_equal(view[0], 20)
    assert_equal(view[1], 30)
    assert_equal(view[2], 40)

    var arena = IdArena[String]()
    assert_equal(arena.count(), UInt32(0))
    var i0 = arena.push("alpha")
    var i1 = arena.push("beta")
    assert_equal(i0, UInt32(0))
    assert_equal(i1, UInt32(1))
    assert_equal(arena.count(), UInt32(2))
    assert_equal(len(arena), 2)
    assert_equal(arena.get(i0), "alpha")
    arena.get(i1) = "beta_mutated"
    assert_equal(arena.get(i1), "beta_mutated")

    assert_false(FileSpan.INVALID.file.is_valid())
    assert_equal(FileSpan(FileId(1), 5, 10).end_byte, UInt32(10))


def test_tribool_truth_tables() raises:
    assert_true(TriBool.yes.is_yes())
    assert_true(TriBool.no.is_no())
    assert_true(TriBool.unknown.is_unknown())

    assert_true(TriBool.yes.logical_and(TriBool.yes) == TriBool.yes)
    assert_true(TriBool.yes.logical_and(TriBool.unknown) == TriBool.unknown)
    assert_true(TriBool.yes.logical_and(TriBool.no) == TriBool.no)
    assert_true(TriBool.unknown.logical_and(TriBool.no) == TriBool.no)
    assert_true(TriBool.unknown.logical_and(TriBool.unknown) == TriBool.unknown)

    assert_true(TriBool.no.logical_or(TriBool.no) == TriBool.no)
    assert_true(TriBool.no.logical_or(TriBool.unknown) == TriBool.unknown)
    assert_true(TriBool.no.logical_or(TriBool.yes) == TriBool.yes)
    assert_true(TriBool.unknown.logical_or(TriBool.yes) == TriBool.yes)

    assert_true(TriBool.yes.logical_not() == TriBool.no)
    assert_true(TriBool.no.logical_not() == TriBool.yes)
    assert_true(TriBool.unknown.logical_not() == TriBool.unknown)


def test_string_interner() raises:
    var interner = StringInterner()
    assert_equal(interner.resolve(StringInterner.SYM_EMPTY), "")
    assert_equal(
        interner.resolve(StringInterner.SYM_CONSTANTS_FIELD), "__constants__"
    )
    assert_equal(
        interner.resolve(StringInterner.SYM_SUBTREE_MAGIC), "__subtree__"
    )
    assert_equal(interner.resolve(StringInterner.SYM_SELF), "self")
    assert_equal(interner.resolve(StringInterner.SYM_SELF_TYPE), "Self")
    assert_equal(interner.resolve(StringInterner.SYM_INIT), "__init__")
    assert_equal(interner.resolve(StringInterner.SYM_DEINIT), "__deinit__")
    assert_equal(interner.resolve(StringInterner.SYM_WILDCARD), "_")
    assert_equal(interner.resolve(StringInterner.SYM_VALUE), "value")

    var base_count = interner.count()
    var s1 = interner.intern("MyStruct")
    var owned = String("MyStruct")
    var s2 = interner.intern(owned)
    var s3 = interner.intern(owned[byte=0:])
    assert_equal(s1, s2)
    assert_equal(s2, s3)
    assert_equal(interner.count(), base_count + 1)

    if case .some(found) = interner.lookup("MyStruct"):
        assert_equal(found, s1)
    else:
        assert_true(False)
    assert_true(interner.lookup("DoesNotExist") is None)
    assert_equal(interner.resolve_ref(s1), "MyStruct")
    assert_equal(interner.resolve(99999), "")


def test_file_line_index_utf16_and_roundtrip() raises:
    # Empty source
    var empty_idx = FileLineIndex("")
    assert_equal(empty_idx.line_count(), 1)
    assert_true(empty_idx.line_is_ascii[0])
    assert_equal(empty_idx.line_col(0)[0], UInt32(1))
    assert_equal(empty_idx.line_col(0)[1], UInt32(1))
    assert_equal(empty_idx.line_col(999)[0], UInt32(1))
    assert_equal(empty_idx.line_col(999)[1], UInt32(1))
    assert_equal(empty_idx.utf16_pos("", 0), LspPosition(0, 0))
    assert_equal(empty_idx.utf16_pos("", 999), LspPosition(0, 0))
    assert_equal(empty_idx.byte_offset_from_utf16("", LspPosition(0, 0)), 0)
    assert_equal(empty_idx.byte_offset_from_utf16("", LspPosition(0, 10)), 0)
    assert_equal(empty_idx.byte_offset_from_utf16("", LspPosition(5, 0)), 0)
    assert_equal(empty_idx.line_text("", 1), "")

    # Verify diag.render re-export points to the exact same FileLineIndex type
    var render_idx = RenderFileLineIndex("ab\ncd")
    assert_equal(render_idx.line_count(), 2)
    assert_equal(render_idx.line_col(3)[0], 2)
    assert_equal(render_idx.line_col(3)[1], 1)

    # Multi-line mix:
    # Line 0: "aé🔥中z\n" -> bytes: a(0), é(1..3), 🔥(3..7), 中(7..10), z(10), \n(11)
    #   UTF-16 cols: a=0, é=1, 🔥=2..4 (2 units!), 中=4, z=5, EOL=6
    # Line 1: "foo\r\n" -> bytes: 12..17 (content end 15), pure ASCII fast-path
    # Line 2: "🔥bar" -> bytes: 🔥(17..21), b(21), a(22), r(23), EOF=24
    #   UTF-16 cols: 🔥=0..2, b=2, a=3, r=4, EOF=5
    var src = String("aé🔥中z\nfoo\r\n🔥bar")
    assert_equal(src.byte_length(), 24)
    var idx = FileLineIndex(src)
    assert_equal(idx.line_count(), 3)
    assert_false(idx.line_is_ascii[0])
    assert_true(idx.line_is_ascii[1])
    assert_false(idx.line_is_ascii[2])

    # 1-based byte line_col compatibility
    assert_equal(idx.line_col(0)[0], 1)
    assert_equal(idx.line_col(0)[1], 1)
    assert_equal(idx.line_col(12)[0], 2)
    assert_equal(idx.line_col(12)[1], 1)
    assert_equal(idx.line_col(17)[0], 3)
    assert_equal(idx.line_col(17)[1], 1)
    assert_equal(idx.line_text(src, 1), "aé🔥中z")
    assert_equal(idx.line_text(src, 2), "foo")
    assert_equal(idx.line_text(src, 3), "🔥bar")

    # Line 0 UTF-16 positions (1-byte, 2-byte é, 4-byte 🔥=2 units, 3-byte 中, 1-byte z)
    assert_equal(idx.utf16_pos(src, 0), LspPosition(0, 0))
    assert_equal(idx.utf16_pos(src, 1), LspPosition(0, 1))
    assert_equal(idx.utf16_pos(src, 3), LspPosition(0, 2))
    assert_equal(idx.utf16_pos(src, 7), LspPosition(0, 4))
    assert_equal(idx.utf16_pos(src, 10), LspPosition(0, 5))
    assert_equal(idx.utf16_pos(src, 11), LspPosition(0, 6))
    # Mid-codepoint byte offset inside 🔥 (bytes 3..7) snaps to start of 🔥
    assert_equal(idx.utf16_pos(src, 5), LspPosition(0, 2))

    # Line 1 ASCII fast-path
    assert_equal(idx.utf16_pos(src, 12), LspPosition(1, 0))
    assert_equal(idx.utf16_pos(src, 14), LspPosition(1, 2))
    assert_equal(idx.utf16_pos(src, 15), LspPosition(1, 3))

    # Line 2 leading emoji + ASCII
    assert_equal(idx.utf16_pos(src, 17), LspPosition(2, 0))
    assert_equal(idx.utf16_pos(src, 21), LspPosition(2, 2))
    assert_equal(idx.utf16_pos(src, 24), LspPosition(2, 5))
    assert_equal(idx.utf16_pos(src, 999), LspPosition(2, 5))

    # utf16_range checks
    assert_equal(
        idx.utf16_range(src, 3, 7),
        LspRange(LspPosition(0, 2), LspPosition(0, 4)),
    )
    assert_equal(
        idx.utf16_range(src, 1, 10),
        LspRange(LspPosition(0, 1), LspPosition(0, 5)),
    )
    assert_equal(
        idx.utf16_range(src, 7, 3),
        LspRange(LspPosition(0, 4), LspPosition(0, 4)),
    )

    # Round-trip byte_offset_from_utf16 across all boundaries
    var boundaries: List[UInt32] = [
        0,
        1,
        3,
        7,
        10,
        11,
        12,
        13,
        14,
        15,
        17,
        21,
        22,
        23,
        24,
    ]
    for i in range(len(boundaries)):
        var bo = boundaries[i]
        var pos = idx.utf16_pos(src, bo)
        assert_equal(idx.byte_offset_from_utf16(src, pos), bo)

    # Mid-surrogate UTF-16 column snaps to start of 🔥 (valid UTF-8 boundary)
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(0, 3)), 3)
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(2, 1)), 17)

    # Clamping past EOL (LF, CRLF, EOF) and past EOF line
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(0, 99)), 11)
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(1, 99)), 15)
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(2, 99)), 24)
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(99, 5)), 24)


def test_non_aborting_ir_ast_invariants() raises:
    assert_true(DiagId.INTERNAL_FALLBACK.is_valid())
    assert_true(DiagId.INTERNAL_FALLBACK.is_internal_fallback())
    assert_false(DiagId.INVALID.is_valid())
    assert_false(DiagId.INVALID.is_internal_fallback())
    assert_false(DiagId(0).is_internal_fallback())

    var decls = DeclArena()
    var types = TypeArena()
    var pstore = ParamExprStore()
    var traits = TraitRefArena()
    var confs = ConformanceArena()
    var ast = FileAstArena(FileId(0))

    assert_false(decls.has_internal_error)
    assert_false(types.has_internal_error)
    assert_false(pstore.has_internal_error)
    assert_false(traits.has_internal_error)
    assert_false(confs.has_internal_error)
    assert_false(ast.has_internal_error)

    comptime if not get_defined_bool["MO_CHECK_STRICT_INVARIANTS", True]():
        # 1. DeclArena guards (all 4 abort sites)
        var fn_did = decls.alloc_decl(
            DeclEntry(
                kind=DeclKind.fn_decl,
                source_kind=DeclOriginSource.mojo_source,
                resolvedness=DeclResolvedness.unparsed,
                name_sym=0,
                parent_decl=DeclId.INVALID,
                owner_module=ModuleId.INVALID,
                scope=ScopeId.INVALID,
                span=FileSpan.INVALID,
                is_erroneous=False,
                primary_diag=DiagId.INVALID,
                signature_idx=DeclEntry.INVALID_ARENA_IDX,
                body_idx=DeclEntry.INVALID_ARENA_IDX,
                bytecode_handle=0,
            )
        )
        decls.mark_erroneous(fn_did, DiagId.INVALID)
        assert_true(decls.has_internal_error)
        assert_true(decls.get_entry(fn_did).is_erroneous)
        assert_equal(
            decls.get_entry(fn_did).primary_diag, DiagId.INTERNAL_FALLBACK
        )

        var bad_sig_idx = decls.set_signature(
            DeclId.INVALID,
            DeclSignature(
                decl=DeclId.INVALID,
                type_id=TypeId.INVALID,
                param_decls=SliceSpan.EMPTY,
                where_constraints=SliceSpan.EMPTY,
                conformances=SliceSpan.EMPTY,
                members_scope=ScopeId.INVALID,
                is_public=False,
                type_convention=TypeConvention.memory_only,
                linear_error_msg_sym=0,
                allow_legacy_any_origin_fields=False,
            ),
        )
        assert_equal(bad_sig_idx, DeclEntry.INVALID_ARENA_IDX)
        assert_false(decls.has_signature(DeclId.INVALID))

        var fn_sig_idx = decls.set_signature(
            fn_did,
            DeclSignature(
                decl=fn_did,
                type_id=TypeId.INVALID,
                param_decls=SliceSpan.EMPTY,
                where_constraints=SliceSpan.EMPTY,
                conformances=SliceSpan.EMPTY,
                members_scope=ScopeId.INVALID,
                is_public=False,
                type_convention=TypeConvention.memory_only,
                linear_error_msg_sym=0,
                allow_legacy_any_origin_fields=False,
            ),
        )
        assert_true(fn_sig_idx != DeclEntry.INVALID_ARENA_IDX)
        assert_true(decls.has_signature(fn_did))
        assert_false(decls.get_signature(fn_did).type_id.is_valid())

        var bad_body_idx = decls.set_body(
            DeclId.INVALID,
            DeclBody(
                decl=DeclId.INVALID,
                root_stmt=StmtId.INVALID,
                init_expr=ExprId.INVALID,
                comptime_value=None,
                child_decls=SliceSpan.EMPTY,
                witness_impls=SliceSpan.EMPTY,
            ),
        )
        assert_equal(bad_body_idx, DeclEntry.INVALID_ARENA_IDX)
        assert_false(decls.has_body(DeclId.INVALID))

        # 2. TypeArena guards (all 5 abort sites)
        var err_t1 = types.make_error_type(DiagId.INVALID)
        assert_true(types.has_internal_error)
        assert_true(types.is_error_type(err_t1))

        var err_t2 = types.intern(TypeKind.error_type(DiagId.INVALID))
        assert_equal(err_t2, err_t1)

        var err_t3 = types.intern(TypeKind.trait_intersection(SliceSpan.EMPTY))
        assert_true(types.is_error_type(err_t3))

        var empty_traits = List[TraitRefId]()
        var err_t4 = types.make_trait_intersection(ImmSpan(empty_traits))
        assert_true(types.is_error_type(err_t4))

        var canon_kind = types._canonicalize_trait_intersection_list(
            List[TraitRefId]()
        )
        assert_true(canon_kind == TypeKind.error_type(DiagId.INTERNAL_FALLBACK))

        # 3. ParamExprStore guards (all 3 abort sites)
        var err_p1 = pstore.make_error_pval(DiagId.INVALID)
        assert_true(pstore.has_internal_error)
        assert_true(err_p1.is_valid())
        assert_true(
            pstore.get(err_p1)
            == ParamExprNode.value(PValue.error_pval(DiagId.INTERNAL_FALLBACK))
        )

        var err_p2 = pstore.intern(
            ParamExprNode.value(PValue.error_pval(DiagId.INVALID))
        )
        assert_equal(err_p2, err_p1)

        var err_p3 = pstore.fold_canon(
            ParamExprNode.value(PValue.error_pval(DiagId.INVALID))
        )
        assert_equal(err_p3, err_p1)

        # 4. TraitRefArena & ConformanceArena guards (both abort sites)
        var tr_id = traits.intern_simple(fn_did)
        traits.mark_erroneous(tr_id, DiagId.INVALID)
        assert_true(traits.has_internal_error)
        assert_true(traits.get(tr_id).is_erroneous)
        assert_equal(traits.get(tr_id).primary_diag, DiagId.INTERNAL_FALLBACK)

        var conf_id = confs.add_conformance(
            ConformanceRecord(
                target_decl=fn_did,
                spec=ConformanceSpec(
                    trait_ref=tr_id,
                    condition=ConstraintId.INVALID,
                    is_negated=False,
                    else_message_sym=0,
                ),
                source_kind=ConformanceSourceKind.struct_decl,
                source_decl=fn_did,
                immediate_parents=SliceSpan.EMPTY,
                witnesses=SliceSpan.EMPTY,
                is_erroneous=False,
                primary_diag=DiagId.INVALID,
            )
        )
        confs.mark_erroneous(conf_id, DiagId.INVALID)
        assert_true(confs.has_internal_error)
        assert_true(confs.get(conf_id).is_erroneous)
        assert_equal(confs.get(conf_id).primary_diag, DiagId.INTERNAL_FALLBACK)

        # 5. FileAstArena guards (both abort sites) & OOB SliceSpan clamp
        var err_eid = ast.make_error_expr(DiagId.INVALID, FileSpan.INVALID)
        assert_true(ast.has_internal_error)
        assert_true(ast.has_errors)
        assert_true(err_eid.is_valid())
        assert_true(
            ast.expr_kind(err_eid)
            == ExprKind.error_expr(DiagId.INTERNAL_FALLBACK)
        )

        var err_sid = ast.make_error_stmt(DiagId.INVALID, FileSpan.INVALID)
        assert_true(err_sid.is_valid())
        assert_true(
            ast.get_stmt(err_sid).kind
            == StmtKind.error_stmt(DiagId.INTERNAL_FALLBACK)
        )

        var small_pool: List[Int] = [1, 2]
        var oob_view = SliceSpan(999, 5).view(ImmSpan(small_pool))
        assert_equal(len(oob_view), 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_ir_ids_interner", filter)
    runner.run("test_all_13_canonical_ids", test_all_13_canonical_ids)
    runner.run("test_slice_span_and_id_arena", test_slice_span_and_id_arena)
    runner.run("test_tribool_truth_tables", test_tribool_truth_tables)
    runner.run("test_string_interner", test_string_interner)
    runner.run(
        "test_file_line_index_utf16_and_roundtrip",
        test_file_line_index_utf16_and_roundtrip,
    )
    runner.run(
        "test_non_aborting_ir_ast_invariants",
        test_non_aborting_ir_ast_invariants,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
