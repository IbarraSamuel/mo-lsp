"""Wave 7 unit tests for `init_deinit`, `match_space`, and `pipeline`."""

from std.collections import Dict, List, Optional

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base import (
    CancelToken,
    DeclId,
    Diagnostic,
    FileId,
    FileLineIndex,
    Severity,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    CoreOp,
    CoreOpKind,
    OriginTable,
    RegionId,
    ValueId,
)
from mo_v4.lifetimes import (
    AccessContract,
    AccessKind,
    AsapDeinitPoint,
    CfgTerminatorKind,
    DestroyMode,
    FieldLifeMeta,
    InitBitvectorState,
    LIFE_FLAG_CONSUME,
    LIFE_FLAG_EXPLICIT_DEINIT,
    LIFE_FLAG_HAS_INIT,
    LIFE_FLAG_IMPLICIT_DROP,
    LIFE_FLAG_NO_INIT,
    LifetimeOptions,
    MatchCaseInput,
    MatchExhaustivenessResult,
    PatternSpace,
    SlotLifeState,
    UnionVariantSpec,
    VarLifeMeta,
    build_semantic_cfg,
    check_body_lifetimes,
    check_file_lifetimes,
    check_init_deinit_and_asap,
    check_match_exhaustiveness,
)
from mo_v4.lifetimes.cfg import (
    LIFE_FLAG_INFINITE_LOOP,
    LIFE_FLAG_TRY_HAS_FINALLY,
)
from mo_v4.sema_expr import LocalBinding, TypedBody


def _has_code(diags: List[Diagnostic], code: String) -> Bool:
    for i in range(len(diags)):
        if diags[i].code == code:
            return True
    return False


def _find_diag_msg(diags: List[Diagnostic], code: String) -> String:
    for i in range(len(diags)):
        if diags[i].code == code:
            return diags[i].message
    return String("")


def _frozen_origin_table() -> OriginTable:
    var t = OriginTable()
    t.freeze_base()
    return t^


def _test_use_before_init() raises:
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("test_uninit.mojo"),
        body_name=String("f"),
    )
    var sym_x = body.ir.intern_str("x")
    var int_ty = TypeId(UInt32(1))
    _ = body.record_binding(
        LocalBinding(sym_x, String("x"), int_ty, String("Int"))
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=int_ty,
            name_sym=sym_x,
            span_start=UInt32(0),
            span_end=UInt32(8),
            flags=LIFE_FLAG_NO_INIT,
        ),
    )
    var r_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=int_ty,
            name_sym=sym_x,
            span_start=UInt32(10),
            span_end=UInt32(11),
        ),
        List[ValueId](),
        [int_ty],
    )
    var r_val = body.ir.get_op_result(r_op, 0)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_RETURN,
            span_start=UInt32(9),
            span_end=UInt32(15),
        ),
        [r_val],
    )

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body)
    assert_true(
        _has_code(res.diagnostics, String("E_USE_UNINIT")),
        "expected E_USE_UNINIT",
    )
    assert_true(
        "use of uninitialized value 'x'"
        in _find_diag_msg(res.diagnostics, String("E_USE_UNINIT")),
        "expected upstream uninit message",
    )


def _test_use_after_move_and_double_deinit() raises:
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("test_move.mojo"),
        body_name=String("f"),
    )
    var sym_x = body.ir.intern_str("x")
    var ty = TypeId(UInt32(2))
    _ = body.record_binding(
        LocalBinding(sym_x, String("x"), ty, String("Owned"), is_mut=True)
    )
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("x"),
            type_name=String("Owned"),
            destroy_mode=DestroyMode.EXPLICIT,
            initially_initialized=False,
        )
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(0),
            span_end=UInt32(5),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    # Move/consume x
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(10),
            span_end=UInt32(12),
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    # Use x after move
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(20),
            span_end=UInt32(21),
        ),
    )
    # Double destroy moved value x
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(30),
            span_end=UInt32(36),
            flags=LIFE_FLAG_EXPLICIT_DEINIT,
        ),
    )

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body, metas)
    assert_true(
        _has_code(res.diagnostics, String("E_USE_AFTER_MOVE")),
        "expected E_USE_AFTER_MOVE",
    )
    assert_true(
        _has_code(res.diagnostics, String("E_DOUBLE_DEINIT")),
        "expected E_DOUBLE_DEINIT",
    )


def _test_conditional_move_branch_join() raises:
    # Build diamond CFG: entry -> (then: move x, else: keep x) -> join (use x)
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("test_cond_move.mojo"),
        body_name=String("f"),
    )
    var sym_x = body.ir.intern_str("x")
    var ty = TypeId(UInt32(3))
    _ = body.record_binding(
        LocalBinding(sym_x, String("x"), ty, String("Owned"), is_mut=True)
    )
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("x"),
            type_name=String("Owned"),
            destroy_mode=DestroyMode.EXPLICIT,
            initially_initialized=False,
        )
    )

    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(0),
            span_end=UInt32(5),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    var then_reg = body.ir.new_region()
    var then_blk = body.ir.new_block(then_reg)
    var else_reg = body.ir.new_region()
    var else_blk = body.ir.new_block(else_reg)
    var regs = List[RegionId]()
    regs.append(then_reg)
    regs.append(else_reg)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.HLCF_RUNTIME_IF,
            span_start=UInt32(6),
            span_end=UInt32(20),
        ),
        List[ValueId](),
        List[TypeId](),
        regs,
    )
    # Use x at join point after conditional move.
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(25),
            span_end=UInt32(26),
        ),
    )
    _ = body.emit_op(
        then_blk,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(10),
            span_end=UInt32(12),
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    _ = else_blk

    # Verify InitBitvectorState lattice join directly as well.
    var s_moved = InitBitvectorState(1, reachable=True)
    s_moved.mark_moved(0)
    var s_init = InitBitvectorState(1, reachable=True)
    s_init.mark_init(0)
    var changed = s_init.join_from(s_moved)
    assert_true(changed)
    assert_equal(s_init.state_at(0), SlotLifeState.MOVED)
    assert_true(s_init.is_may_live(0))

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body, metas)
    assert_true(
        _has_code(res.diagnostics, String("E_USE_AFTER_MOVE")),
        "expected E_USE_AFTER_MOVE after conditional move join",
    )
    # Should schedule a conditional ASAP __deinit__ point (may_live=True, must_init=False).
    var saw_cond_deinit = False
    for i in range(len(res.asap_deinit_points)):
        if (
            res.asap_deinit_points[i].var_name == "x"
            and res.asap_deinit_points[i].is_conditional
        ):
            saw_cond_deinit = True
    assert_true(saw_cond_deinit, "expected conditional ASAP __deinit__ point")


def _test_field_sensitive_init_and_drop() raises:
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("test_fields.mojo"),
        body_name=String("f"),
    )
    var sym_s = body.ir.intern_str("s")
    var sym_a = body.ir.intern_str("a")
    var ty_s = TypeId(UInt32(10))
    var ty_f = TypeId(UInt32(11))
    _ = body.record_binding(
        LocalBinding(sym_s, String("s"), ty_s, String("Pair"), is_mut=True)
    )
    var fields = List[FieldLifeMeta]()
    fields.append(FieldLifeMeta(String("a"), DestroyMode.EXPLICIT))
    fields.append(FieldLifeMeta(String("b"), DestroyMode.TRIVIAL))
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("s"),
            type_name=String("Pair"),
            destroy_mode=DestroyMode.TRIVIAL,
            fields=fields,
            initially_initialized=False,
        )
    )

    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_s,
            name_sym=sym_s,
            span_start=UInt32(0),
            span_end=UInt32(8),
            flags=LIFE_FLAG_NO_INIT,
        ),
    )
    var ref_s = body.ir.get_op_result(
        body.emit_op(
            body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_REF,
                type_id=ty_s,
                name_sym=sym_s,
                span_start=UInt32(10),
                span_end=UInt32(11),
            ),
            List[ValueId](),
            [ty_s],
        ),
        0,
    )
    var ge_a = body.ir.get_op_result(
        body.emit_op(
            body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_GETATTR,
                type_id=ty_f,
                name_sym=sym_a,
                span_start=UInt32(10),
                span_end=UInt32(13),
            ),
            [ref_s],
            [ty_f],
        ),
        0,
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_STORE,
            type_id=ty_f,
            span_start=UInt32(10),
            span_end=UInt32(17),
        ),
        [ge_a],
    )
    # Reading s.a is valid!
    var sym_sa = body.ir.intern_str("s.a")
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_f,
            name_sym=sym_sa,
            span_start=UInt32(20),
            span_end=UInt32(23),
        ),
    )
    # Reading s.b is uninitialized!
    var sym_sb = body.ir.intern_str("s.b")
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_f,
            name_sym=sym_sb,
            span_start=UInt32(30),
            span_end=UInt32(33),
        ),
    )

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body, metas)
    assert_true(_has_code(res.diagnostics, String("E_USE_UNINIT")))
    assert_true(
        "s.b" in _find_diag_msg(res.diagnostics, String("E_USE_UNINIT")),
        "expected error naming uninitialized field s.b",
    )
    # Only s.a should get an ASAP deinit point (s.b is trivial and uninit).
    assert_equal(len(res.asap_deinit_points), 1)
    assert_equal(res.asap_deinit_points[0].var_name, String("s"))
    assert_equal(res.asap_deinit_points[0].field_name, String("a"))


def _test_linear_custom_else_message() raises:
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("test_linear.mojo"),
        body_name=String("f"),
    )
    var sym_tok = body.ir.intern_str("tok")
    var ty = TypeId(UInt32(4))
    _ = body.record_binding(
        LocalBinding(sym_tok, String("tok"), ty, String("Token"), is_mut=True)
    )
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("tok"),
            decl_id=DeclId(UInt32(42)),
            type_name=String("Token"),
            destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE,
            custom_else_message=Optional(
                String("call tok.commit() before returning")
            ),
            initially_initialized=False,
        )
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            name_sym=sym_tok,
            span_start=UInt32(0),
            span_end=UInt32(10),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_RETURN,
            span_start=UInt32(12),
            span_end=UInt32(18),
        ),
    )

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body, metas)
    assert_true(_has_code(res.diagnostics, String("E_LINEAR_ABANDONED")))
    var msg = _find_diag_msg(res.diagnostics, String("E_LINEAR_ABANDONED"))
    assert_true(
        "call tok.commit() before returning" in msg,
        "expected custom not Deinitable [else ...] message",
    )
    assert_equal(len(res.asap_deinit_points), 0)
    var saw_custom_field = False
    for i in range(len(res.diagnostics)):
        if res.diagnostics[i].code == "E_LINEAR_ABANDONED":
            if case .some(ref cm) = res.diagnostics[i].custom_else_message:
                if cm == "call tok.commit() before returning":
                    saw_custom_field = True
    assert_true(saw_custom_field, "expected custom_else_message populated")


def _test_asap_deinit_placement() raises:
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("test_asap.mojo"),
        body_name=String("f"),
    )
    var sym_r = body.ir.intern_str("r")
    var ty = TypeId(UInt32(5))
    _ = body.record_binding(
        LocalBinding(sym_r, String("r"), ty, String("Resource"), is_mut=True)
    )
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("r"),
            type_name=String("Resource"),
            destroy_mode=DestroyMode.EXPLICIT,
            initially_initialized=False,
        )
    )
    # op 0: var r = Resource()
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            name_sym=sym_r,
            span_start=UInt32(0),
            span_end=UInt32(8),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    # op 1: last use of r
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty,
            name_sym=sym_r,
            span_start=UInt32(10),
            span_end=UInt32(11),
        ),
    )
    # op 2: unrelated work
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            span_start=UInt32(20),
            span_end=UInt32(25),
        ),
    )
    # op 3: return
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_RETURN,
            span_start=UInt32(30),
            span_end=UInt32(36),
        ),
    )

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body, metas)
    assert_equal(len(res.diagnostics), 0)
    assert_equal(len(res.asap_deinit_points), 1)
    assert_equal(res.asap_deinit_points[0].after_op_idx, 1)
    assert_equal(res.asap_deinit_points[0].var_name, String("r"))
    assert_false(res.asap_deinit_points[0].is_conditional)


def _test_match_exhaustiveness_upstream_parity() raises:
    var sp = TextSpan(
        String("match.mojo"), UInt32(0), UInt32(5), UInt32(2), UInt32(5)
    )

    # 1. Empty match on Bool (upstream: code-action-match-empty.test)
    var empty_res = check_match_exhaustiveness(
        PatternSpace.bool_space(),
        List[MatchCaseInput](),
        match_span=sp,
        match_indent=4,
    )
    assert_true(empty_res.is_empty)
    assert_false(empty_res.is_exhaustive)
    assert_equal(len(empty_res.diagnostics), 1)
    assert_equal(empty_res.diagnostics[0].severity, Severity.ERROR)
    assert_equal(
        empty_res.diagnostics[0].message,
        String("'match' statement must have at least one 'case' block"),
    )
    assert_equal(empty_res.fix_it_title, String("Add missing cases"))
    assert_equal(
        empty_res.fix_it_new_text,
        String("\n    case False:\n        pass\n    case True:\n        pass"),
    )

    # 2. Bool with same-line body (upstream: code-action-match-styles.test id 1)
    var bool_cases = List[MatchCaseInput]()
    bool_cases.append(
        MatchCaseInput.from_text(
            String("True"),
            case_indent=8,
            is_same_line_body=True,
        )
    )
    var bool_res = check_match_exhaustiveness(
        PatternSpace.bool_space(), bool_cases, match_span=sp
    )
    assert_false(bool_res.is_exhaustive)
    assert_equal(
        bool_res.diagnostics[0].message,
        String("'match' is not exhaustive; missing case for 'False'"),
    )
    assert_equal(
        bool_res.fix_it_new_text,
        String("\n        case False:\n            pass"),
    )

    # 3. Optional/enum (upstream: code-action-match.test id 1)
    var opt_names = List[String]()
    opt_names.append(String("none"))
    opt_names.append(String("some"))
    var opt_cases = List[MatchCaseInput]()
    opt_cases.append(
        MatchCaseInput.from_text(
            String(".some(_)"), case_indent=4, body_indent=8
        )
    )
    var opt_res = check_match_exhaustiveness(
        PatternSpace.enum_space(String("Optional[Int]"), opt_names),
        opt_cases,
        match_span=sp,
    )
    assert_false(opt_res.is_exhaustive)
    assert_equal(opt_res.diagnostics[0].severity, Severity.WARNING)
    assert_equal(
        opt_res.diagnostics[0].message,
        String("'match' is not exhaustive; missing case for 'none'"),
    )
    assert_equal(
        opt_res.fix_it_new_text,
        String("\n    case .none:\n        pass"),
    )

    # 4. Union arms with payload arities (upstream: code-action-match.test id 4)
    var variants = List[UnionVariantSpec]()
    variants.append(UnionVariantSpec(String("eof"), 0))
    variants.append(UnionVariantSpec(String("word"), 1))
    variants.append(UnionVariantSpec(String("span"), 2))
    var union_res = check_match_exhaustiveness(
        PatternSpace.union_space(String("Tok"), variants),
        List[MatchCaseInput](),
        match_span=sp,
        match_indent=4,
    )
    assert_equal(
        union_res.fix_it_new_text,
        String(
            "\n    case .eof():\n        pass"
            "\n    case .word(_):\n        pass"
            "\n    case .span(_, _):\n        pass"
        ),
    )

    # 5. Tuple (Bool, Bool) (upstream: code-action-match-styles.test id 2)
    var bb_elems = List[PatternSpace]()
    bb_elems.append(PatternSpace.bool_space())
    bb_elems.append(PatternSpace.bool_space())
    var bb_cases = List[MatchCaseInput]()
    bb_cases.append(
        MatchCaseInput.from_text(
            String("True, _"), case_indent=4, is_same_line_body=True
        )
    )
    var bb_res = check_match_exhaustiveness(
        PatternSpace.tuple_space(bb_elems), bb_cases, match_span=sp
    )
    assert_false(bb_res.is_exhaustive)
    assert_equal(
        bb_res.diagnostics[0].message,
        String(
            "'match' is not exhaustive; missing cases for 'False, False' and"
            " 'False, True'"
        ),
    )
    assert_equal(
        bb_res.fix_it_new_text,
        String(
            "\n    case False, False:\n        pass"
            "\n    case False, True:\n        pass"
        ),
    )

    # 6. Struct keyword pattern (upstream: code-action-match-styles.test id 3)
    var sf_names = List[String]()
    sf_names.append(String("a"))
    sf_names.append(String("b"))
    var sf_spaces = List[PatternSpace]()
    sf_spaces.append(PatternSpace.bool_space())
    sf_spaces.append(PatternSpace.bool_space())
    var sf_cases = List[MatchCaseInput]()
    sf_cases.append(
        MatchCaseInput.from_text(
            String("Flags(a=True, b=True)"),
            case_indent=4,
            is_same_line_body=True,
        )
    )
    var sf_res = check_match_exhaustiveness(
        PatternSpace.struct_space(String("Flags"), sf_names, sf_spaces),
        sf_cases,
        match_span=sp,
    )
    assert_false(sf_res.is_exhaustive)
    assert_equal(
        sf_res.fix_it_new_text,
        String(
            "\n    case Flags(a=False, b=False):\n        pass"
            "\n    case Flags(a=False, b=True):\n        pass"
            "\n    case Flags(a=True, b=False):\n        pass"
        ),
    )

    # 7. Exhaustive enum with wildcard + unreachable arm warning
    var colors = List[String]()
    colors.append(String("Red"))
    colors.append(String("Green"))
    var color_cases = List[MatchCaseInput]()
    color_cases.append(MatchCaseInput.from_text(String(".Red")))
    color_cases.append(MatchCaseInput.from_text(String("_")))
    color_cases.append(MatchCaseInput.from_text(String(".Green")))
    var color_res = check_match_exhaustiveness(
        PatternSpace.enum_space(String("Color"), colors),
        color_cases,
        match_span=sp,
    )
    assert_true(color_res.is_exhaustive)
    assert_equal(len(color_res.unreachable_arm_indices), 1)
    assert_equal(color_res.unreachable_arm_indices[0], 2)


def _test_pipeline_end_to_end() raises:
    var base = _frozen_origin_table()
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("pipe.mojo"),
        body_name=String("g"),
    )
    var sym_x = body.ir.intern_str("x")
    var ty = TypeId(UInt32(1))
    _ = body.record_binding(
        LocalBinding(sym_x, String("x"), ty, String("Token"), is_mut=True)
    )
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("x"),
            type_name=String("Token"),
            destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE,
            custom_else_message=Optional(String("must consume Token")),
            initially_initialized=False,
        )
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(0),
            span_end=UInt32(5),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_RETURN,
            span_start=UInt32(6),
            span_end=UInt32(12),
        ),
    )

    var mres = check_match_exhaustiveness(
        PatternSpace.bool_space(),
        List[MatchCaseInput](),
        match_span=TextSpan(
            String("pipe.mojo"), UInt32(0), UInt32(5), UInt32(1), UInt32(1)
        ),
    )
    var mlist = List[MatchExhaustivenessResult]()
    mlist.append(mres^)

    var li = FileLineIndex(String("var x = Token()\nreturn\n"))
    var out = check_body_lifetimes(
        body,
        base,
        LifetimeOptions(strict_origins=True, strict_generic_exclusivity=True),
        CancelToken.none(),
        metas,
        mlist,
        Optional(li^),
    )
    assert_true(out.is_known(), "expected KNOWN pipeline result")
    if case .some(ref lr) = out.value:
        assert_true(_has_code(lr.diagnostics, String("E_LINEAR_ABANDONED")))
        assert_equal(len(lr.match_diagnostics), 1)
        assert_true(lr.cfg.block_count() >= 1)
    assert_equal(base.local_len(), 0, "base origins must never be mutated")

    var bodies = List[TypedBody]()
    bodies.append(body^)
    var file_diags = check_file_lifetimes(bodies, base)
    assert_equal(
        len(file_diags), 0, "plain default body without linear meta is clean"
    )

    var cancel = CancelToken.new()
    cancel.cancel()
    var cancelled_out = check_body_lifetimes(
        body_empty(), base, LifetimeOptions(), cancel
    )
    assert_true(
        cancelled_out.is_indeterminate(),
        "cancelled token returns Indeterminate",
    )


def body_empty() -> TypedBody:
    return TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("empty.mojo"),
        body_name=String("empty"),
    )


def _test_getattr_unrelated_field_same_name_local() raises:
    # Mirrors syntax_features.mojo:576:
    #   var line = line_index.utf16_pos(src, end_byte).line
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("syntax_features.mojo"),
        body_name=String("_block_last_nonblank_line"),
    )
    var sym_line = body.ir.intern_str("line")
    var int_ty = TypeId(UInt32(1))
    _ = body.record_binding(
        LocalBinding(sym_line, String("line"), int_ty, String("UInt32"))
    )
    # 1. Unrelated call returning a temporary with no local slot.
    var call_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            type_id=int_ty,
            span_start=UInt32(10),
            span_end=UInt32(30),
        ),
        List[ValueId](),
        [int_ty],
    )
    var call_val = body.ir.get_op_result(call_op, 0)
    # 2. `.line` field access on that temporary (base invalid, len(operands) == 1).
    var ga_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=int_ty,
            name_sym=sym_line,
            span_start=UInt32(10),
            span_end=UInt32(35),
        ),
        [call_val],
        [int_ty],
    )
    var ga_val = body.ir.get_op_result(ga_op, 0)
    # 3. Also test bare `.line` with len(operands) == 0 (must not match local `line`).
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=int_ty,
            name_sym=sym_line,
            span_start=UInt32(36),
            span_end=UInt32(41),
        ),
        List[ValueId](),
        [int_ty],
    )
    # 4. Initialize `var line = <ga_val>`.
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=int_ty,
            name_sym=sym_line,
            span_start=UInt32(0),
            span_end=UInt32(35),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        [ga_val],
    )
    # 5. Read initialized `line`.
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=int_ty,
            name_sym=sym_line,
            span_start=UInt32(45),
            span_end=UInt32(49),
        ),
    )

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body)
    assert_false(
        _has_code(res.diagnostics, String("E_USE_UNINIT")),
        "unrelated .line getattr must not alias uninitialized local `line`",
    )


def _test_infinite_while_init_before_break() raises:
    # Mirrors grouped_matmul_tile_scheduler.mojo:243-273 & sm90/mha.mojo:1854-1874.
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("sched.mojo"),
        body_name=String("next"),
    )
    var sym_x = body.ir.intern_str("x")
    var int_ty = TypeId(UInt32(1))
    _ = body.record_binding(
        LocalBinding(sym_x, String("x"), int_ty, String("UInt32"), is_mut=True)
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=int_ty,
            name_sym=sym_x,
            span_start=UInt32(0),
            span_end=UInt32(8),
            flags=LIFE_FLAG_NO_INIT,
        ),
    )
    var loop_reg = body.ir.new_region()
    var loop_blk = body.ir.new_block(loop_reg)
    var lregs = List[RegionId]()
    lregs.append(loop_reg)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.HLCF_RUNTIME_WHILE,
            span_start=UInt32(10),
            span_end=UInt32(40),
            flags=LIFE_FLAG_INFINITE_LOOP,
        ),
        List[ValueId](),
        List[TypeId](),
        lregs,
    )
    # Use x after loop exits via break.
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=int_ty,
            name_sym=sym_x,
            span_start=UInt32(45),
            span_end=UInt32(46),
        ),
    )
    # Inside while True: initialize x, then if cond: break.
    _ = body.emit_op(
        loop_blk,
        CoreOp.make(
            CoreOpKind.LIT_STORE,
            type_id=int_ty,
            name_sym=sym_x,
            span_start=UInt32(15),
            span_end=UInt32(22),
        ),
    )
    var then_reg = body.ir.new_region()
    var then_blk = body.ir.new_block(then_reg)
    var else_reg = body.ir.new_region()
    _ = body.ir.new_block(else_reg)
    var iregs = List[RegionId]()
    iregs.append(then_reg)
    iregs.append(else_reg)
    _ = body.emit_op(
        loop_blk,
        CoreOp.make(
            CoreOpKind.HLCF_RUNTIME_IF,
            span_start=UInt32(24),
            span_end=UInt32(36),
        ),
        List[ValueId](),
        List[TypeId](),
        iregs,
    )
    _ = body.emit_op(
        then_blk,
        CoreOp.make(
            CoreOpKind.HLCF_BREAK,
            span_start=UInt32(28),
            span_end=UInt32(33),
        ),
    )

    var cfg = build_semantic_cfg(body)
    var res = check_init_deinit_and_asap(cfg, body)
    assert_false(
        _has_code(res.diagnostics, String("E_USE_UNINIT")),
        "while True with init before break must not emit E_USE_UNINIT",
    )

    # Also verify no-break infinite while marks after_bb dead.
    var nb_body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("spin.mojo"),
        body_name=String("spin"),
    )
    var nb_reg = nb_body.ir.new_region()
    _ = nb_body.ir.new_block(nb_reg)
    var nb_regs = List[RegionId]()
    nb_regs.append(nb_reg)
    _ = nb_body.emit_op(
        nb_body.entry_block,
        CoreOp.make(
            CoreOpKind.HLCF_RUNTIME_WHILE,
            span_start=UInt32(0),
            span_end=UInt32(10),
            flags=LIFE_FLAG_INFINITE_LOOP,
        ),
        List[ValueId](),
        List[TypeId](),
        nb_regs,
    )
    var load_op = nb_body.emit_op(
        nb_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            span_start=UInt32(15),
            span_end=UInt32(20),
        ),
    )
    var nb_cfg = build_semantic_cfg(nb_body)
    var after_bid = nb_cfg.find_block_for_op(load_op)
    assert_true(
        nb_cfg.is_dead(after_bid),
        "after_bb of no-break while True must be dead",
    )
    assert_false(
        nb_cfg.is_reachable(after_bid),
        "after_bb of no-break while True must be unreachable",
    )


def _test_partial_move_dtor_and_explicit_drop() raises:
    var ty_s = TypeId(UInt32(10))
    var ty_f = TypeId(UInt32(11))

    # 1. Default memberwise struct (DestroyMode.TRIVIAL) moving one field is valid.
    var mw_body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("mw.mojo"),
        body_name=String("f"),
    )
    var mw_p = mw_body.ir.intern_str("p")
    var mw_pa = mw_body.ir.intern_str("p.a")
    var mw_fields = List[FieldLifeMeta]()
    mw_fields.append(FieldLifeMeta(String("a"), DestroyMode.EXPLICIT))
    mw_fields.append(FieldLifeMeta(String("b"), DestroyMode.EXPLICIT))
    var mw_metas = List[VarLifeMeta]()
    mw_metas.append(
        VarLifeMeta(
            name=String("p"),
            type_name=String("PairMemberwise"),
            destroy_mode=DestroyMode.TRIVIAL,
            fields=mw_fields,
        )
    )
    _ = mw_body.emit_op(
        mw_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_s,
            name_sym=mw_p,
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = mw_body.emit_op(
        mw_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty_f,
            name_sym=mw_pa,
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    var mw_res = check_init_deinit_and_asap(
        build_semantic_cfg(mw_body), mw_body, mw_metas
    )
    assert_false(
        _has_code(mw_res.diagnostics, String("E_PARTIAL_MOVE_DTOR")),
        "default memberwise struct must allow partial move",
    )

    # 2. Explicit __deinit__/__del__ struct moving one field emits E_PARTIAL_MOVE_DTOR.
    var ex_body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("ex.mojo"),
        body_name=String("f"),
    )
    var ex_p = ex_body.ir.intern_str("p")
    var ex_pa = ex_body.ir.intern_str("p.a")
    var ex_fields = List[FieldLifeMeta]()
    ex_fields.append(FieldLifeMeta(String("a"), DestroyMode.EXPLICIT))
    ex_fields.append(FieldLifeMeta(String("b"), DestroyMode.EXPLICIT))
    var ex_metas = List[VarLifeMeta]()
    ex_metas.append(
        VarLifeMeta(
            name=String("p"),
            type_name=String("PairExplicit"),
            destroy_mode=DestroyMode.EXPLICIT,
            fields=ex_fields,
        )
    )
    _ = ex_body.emit_op(
        ex_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_s,
            name_sym=ex_p,
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = ex_body.emit_op(
        ex_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty_f,
            name_sym=ex_pa,
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    var ex_res = check_init_deinit_and_asap(
        build_semantic_cfg(ex_body), ex_body, ex_metas
    )
    assert_true(
        _has_code(ex_res.diagnostics, String("E_PARTIAL_MOVE_DTOR")),
        "explicit __del__/__deinit__ struct must reject partial move",
    )

    # 3. Mirrors device_graph.mojo:2343: explicit __deinit__ struct reading only
    #    self._handle must NOT trigger field-level ASAP deinit / E_PARTIAL_MOVE_DTOR.
    var dg_body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("device_graph.mojo"),
        body_name=String("instantiate"),
    )
    var dg_self = dg_body.ir.intern_str("self")
    var dg_handle = dg_body.ir.intern_str("self._handle")
    var dg_fields = List[FieldLifeMeta]()
    dg_fields.append(FieldLifeMeta(String("_handle"), DestroyMode.TRIVIAL))
    dg_fields.append(FieldLifeMeta(String("_ctx"), DestroyMode.TRIVIAL))
    var dg_metas = List[VarLifeMeta]()
    dg_metas.append(
        VarLifeMeta(
            name=String("self"),
            type_name=String("LegacyDeviceGraphBuilder"),
            destroy_mode=DestroyMode.EXPLICIT,
            fields=dg_fields,
            initially_initialized=True,
        )
    )
    _ = dg_body.emit_op(
        dg_body.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=ty_f, name_sym=dg_handle),
    )
    _ = dg_body.emit_op(
        dg_body.entry_block,
        CoreOp.make(CoreOpKind.LIT_RETURN),
    )
    var dg_res = check_init_deinit_and_asap(
        build_semantic_cfg(dg_body), dg_body, dg_metas
    )
    assert_equal(
        len(dg_res.diagnostics),
        0,
        "device_graph read-only field must not emit E_PARTIAL_MOVE_DTOR",
    )
    assert_equal(
        len(dg_res.asap_deinit_points),
        1,
        "expected whole-object ASAP deinit for self",
    )
    assert_equal(dg_res.asap_deinit_points[0].field_name, String(""))

    # 4. Mirrors _swisstable.mojo:463: explicit LIT_DROP after last read must NOT
    #    be preceded by premature ASAP deinit (0 E_DOUBLE_DEINIT).
    var sw_body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("_swisstable.mojo"),
        body_name=String("deinit_with"),
    )
    var sw_self = sw_body.ir.intern_str("self")
    var sw_fields = List[FieldLifeMeta]()
    sw_fields.append(FieldLifeMeta(String("_ctrl"), DestroyMode.TRIVIAL))
    sw_fields.append(FieldLifeMeta(String("_slots"), DestroyMode.TRIVIAL))
    var sw_metas = List[VarLifeMeta]()
    sw_metas.append(
        VarLifeMeta(
            name=String("self"),
            type_name=String("SwissTable"),
            destroy_mode=DestroyMode.EXPLICIT,
            fields=sw_fields,
            initially_initialized=True,
        )
    )
    _ = sw_body.emit_op(
        sw_body.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=ty_s, name_sym=sw_self),
    )
    _ = sw_body.emit_op(
        sw_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty_s,
            name_sym=sw_self,
            flags=LIFE_FLAG_EXPLICIT_DEINIT,
        ),
    )
    var sw_res = check_init_deinit_and_asap(
        build_semantic_cfg(sw_body), sw_body, sw_metas
    )
    assert_false(
        _has_code(sw_res.diagnostics, String("E_DOUBLE_DEINIT")),
        "explicit LIT_DROP after last read must not emit E_DOUBLE_DEINIT",
    )
    _ = dg_self


def _build_try_finally_body(inner_flags: UInt8) -> TypedBody:
    # Mirrors unix.mojo:666-673 / 684-709:
    #   try: ...
    #   except e:
    #     try: fd^.close()
    #     finally: raise e
    #   return fd^
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("unix.mojo"),
        body_name=String("accept_socket"),
    )
    var sym_fd = body.ir.intern_str("fd")
    var ty = TypeId(UInt32(1))
    _ = body.record_binding(
        LocalBinding(
            sym_fd, String("fd"), ty, String("FileDescriptor"), is_mut=True
        )
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            name_sym=sym_fd,
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    var outer_try_reg = body.ir.new_region()
    _ = body.ir.new_block(outer_try_reg)
    var outer_exc_reg = body.ir.new_region()
    var outer_exc_blk = body.ir.new_block(outer_exc_reg)
    var outer_regs = List[RegionId]()
    outer_regs.append(outer_try_reg)
    outer_regs.append(outer_exc_reg)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.HLCF_TRY),
        List[ValueId](),
        List[TypeId](),
        outer_regs,
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty,
            name_sym=sym_fd,
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    var inner_try_reg = body.ir.new_region()
    var inner_try_blk = body.ir.new_block(inner_try_reg)
    var inner_fin_reg = body.ir.new_region()
    var inner_fin_blk = body.ir.new_block(inner_fin_reg)
    var inner_regs = List[RegionId]()
    inner_regs.append(inner_try_reg)
    inner_regs.append(inner_fin_reg)
    _ = body.emit_op(
        outer_exc_blk,
        CoreOp.make(CoreOpKind.HLCF_TRY, flags=inner_flags),
        List[ValueId](),
        List[TypeId](),
        inner_regs,
    )
    _ = body.emit_op(
        inner_try_blk,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty,
            name_sym=sym_fd,
            flags=LIFE_FLAG_EXPLICIT_DEINIT,
        ),
    )
    _ = body.emit_op(
        inner_fin_blk,
        CoreOp.make(CoreOpKind.HLCF_RAISE),
    )
    return body^


def _test_try_finally_raise() raises:
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("fd"),
            type_name=String("FileDescriptor"),
            destroy_mode=DestroyMode.EXPLICIT,
        )
    )
    # With LIFE_FLAG_TRY_HAS_FINALLY: finally raises, so outer except never falls through.
    var fin_body = _build_try_finally_body(LIFE_FLAG_TRY_HAS_FINALLY)
    var fin_cfg = build_semantic_cfg(fin_body)
    var fin_res = check_init_deinit_and_asap(fin_cfg, fin_body, metas)
    assert_false(
        _has_code(fin_res.diagnostics, String("E_USE_AFTER_MOVE")),
        "try/finally: raise must not leak destroyed fd into continuation",
    )

    # Without LIFE_FLAG_TRY_HAS_FINALLY (try/except: raise): normal path can fall through.
    var exc_body = _build_try_finally_body(UInt8(0))
    var exc_cfg = build_semantic_cfg(exc_body)
    var exc_res = check_init_deinit_and_asap(exc_cfg, exc_body, metas)
    assert_true(
        _has_code(exc_res.diagnostics, String("E_USE_AFTER_MOVE")),
        "try/except: raise must still report E_USE_AFTER_MOVE on fallthrough",
    )


def _test_pipeline_forwards_access_contracts() raises:
    var base = _frozen_origin_table()
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("contract.mojo"),
        body_name=String("bad_write"),
    )
    var sym_x = body.ir.intern_str("x")
    var ty = TypeId(UInt32(1))
    _ = body.record_binding(
        LocalBinding(sym_x, String("x"), ty, String("Int"), is_param=True)
    )
    var ref_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(0),
            span_end=UInt32(1),
        ),
        List[ValueId](),
        [ty],
    )
    var ref_v = body.ir.get_op_result(ref_op, 0)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_STORE,
            type_id=ty,
            name_sym=sym_x,
            span_start=UInt32(0),
            span_end=UInt32(5),
        ),
        [ref_v],
    )
    var fn_contract = AccessContract(has_contract=True)
    fn_contract.add_entry(String("x"), AccessKind.READ)
    var callees = Dict[String, AccessContract]()
    var out = check_body_lifetimes(
        body,
        base,
        LifetimeOptions(),
        CancelToken.none(),
        List[VarLifeMeta](),
        List[MatchExhaustivenessResult](),
        None,
        fn_contract,
        callees,
    )
    assert_true(out.is_known())
    if case .some(ref lr) = out.value:
        assert_true(
            _has_code(lr.diagnostics, String("E_ACCESS_CONTRACT_VIOLATION")),
            (
                "expected pipeline to forward fn_contract to"
                " check_lifetimes_cfg_with_contracts"
            ),
        )


def _make_self_pair_body(
    file_path: String,
) -> Tuple[TypedBody, List[VarLifeMeta]]:
    var body = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=file_path,
        body_name=String("_grow_slow"),
    )
    var sym_self = body.ir.intern_str("self")
    var sym_old = body.ir.intern_str("old")
    var ty_s = TypeId(UInt32(20))
    var ty_f = TypeId(UInt32(21))
    _ = body.record_binding(
        LocalBinding(
            sym_self,
            String("self"),
            ty_s,
            String("S"),
            is_param=True,
            is_mut=True,
        )
    )
    _ = body.record_binding(
        LocalBinding(sym_old, String("old"), ty_f, String("A"), is_mut=True)
    )
    var fields = List[FieldLifeMeta]()
    fields.append(FieldLifeMeta(String("a"), DestroyMode.TRIVIAL))
    fields.append(FieldLifeMeta(String("b"), DestroyMode.TRIVIAL))
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("self"),
            type_name=String("S"),
            destroy_mode=DestroyMode.TRIVIAL,
            fields=fields,
            initially_initialized=True,
        )
    )
    return (body^, metas^)


def _emit_move_field_and_read_nested(
    mut body: TypedBody, move_field: String, read_base: String, read_sub: String
):
    var ty_s = TypeId(UInt32(20))
    var ty_f = TypeId(UInt32(21))
    var sym_self = body.ir.intern_str("self")
    var sym_old = body.ir.intern_str("old")
    var sym_move = body.ir.intern_str(move_field)
    var sym_base = body.ir.intern_str(read_base)
    var sym_sub = body.ir.intern_str(read_sub)

    var ref1 = body.ir.get_op_result(
        body.emit_op(
            body.entry_block,
            CoreOp.make(CoreOpKind.LIT_REF, type_id=ty_s, name_sym=sym_self),
            List[ValueId](),
            [ty_s],
        ),
        0,
    )
    var ga_move = body.ir.get_op_result(
        body.emit_op(
            body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_GETATTR, type_id=ty_f, name_sym=sym_move
            ),
            [ref1],
            [ty_f],
        ),
        0,
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_f,
            name_sym=sym_old,
            flags=LIFE_FLAG_HAS_INIT | LIFE_FLAG_CONSUME,
        ),
        [ga_move],
    )
    var ref2 = body.ir.get_op_result(
        body.emit_op(
            body.entry_block,
            CoreOp.make(CoreOpKind.LIT_REF, type_id=ty_s, name_sym=sym_self),
            List[ValueId](),
            [ty_s],
        ),
        0,
    )
    var ga_base = body.ir.get_op_result(
        body.emit_op(
            body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_GETATTR, type_id=ty_f, name_sym=sym_base
            ),
            [ref2],
            [ty_f],
        ),
        0,
    )
    var ga_sub = body.ir.get_op_result(
        body.emit_op(
            body.entry_block,
            CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=ty_f, name_sym=sym_sub),
            [ga_base],
            [ty_f],
        ),
        0,
    )
    # Use `ga_sub` in a non-address op so it is excluded from `pure_addr_vals`.
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, type_id=ty_f),
        [ga_sub],
    )


def _test_nested_getattr_no_root_widening() raises:
    # 1. Mirrors dict.mojo:2037,2054: `var old = self.a^; use(self.b._len)` -> 0 errors.
    var p1 = _make_self_pair_body(String("dict_nested_ok.mojo"))
    var b1 = p1[0].copy()
    var m1 = p1[1].copy()
    _emit_move_field_and_read_nested(
        b1, String("a"), String("b"), String("_len")
    )
    var r1 = check_init_deinit_and_asap(build_semantic_cfg(b1), b1, m1)
    assert_equal(
        len(r1.diagnostics),
        0,
        "self.b._len after moving self.a must emit 0 errors",
    )

    # 2. Sibling name collision: `var old = self.a^; use(self.b.a)` -> 0 errors.
    var p2 = _make_self_pair_body(String("dict_nested_collision_ok.mojo"))
    var b2 = p2[0].copy()
    var m2 = p2[1].copy()
    _emit_move_field_and_read_nested(b2, String("a"), String("b"), String("a"))
    var r2 = check_init_deinit_and_asap(build_semantic_cfg(b2), b2, m2)
    assert_equal(
        len(r2.diagnostics), 0, "self.b.a must not alias moved sibling self.a"
    )

    # 3. Same-base nested read: `var old = self.a^; use(self.a._len)` -> E_USE_AFTER_MOVE on self.a.
    var p3 = _make_self_pair_body(String("dict_nested_uam.mojo"))
    var b3 = p3[0].copy()
    var m3 = p3[1].copy()
    _emit_move_field_and_read_nested(
        b3, String("a"), String("a"), String("_len")
    )
    var r3 = check_init_deinit_and_asap(build_semantic_cfg(b3), b3, m3)
    assert_true(
        _has_code(r3.diagnostics, String("E_USE_AFTER_MOVE")),
        "self.a._len after self.a^ must fail",
    )
    assert_true(
        "self.a" in _find_diag_msg(r3.diagnostics, String("E_USE_AFTER_MOVE")),
        "expected E_USE_AFTER_MOVE naming self.a",
    )

    # 4. Sibling name collision soundness: `var old = self.b^; use(self.b.a)` -> E_USE_AFTER_MOVE on self.b.
    var p4 = _make_self_pair_body(String("dict_nested_collision_uam.mojo"))
    var b4 = p4[0].copy()
    var m4 = p4[1].copy()
    _emit_move_field_and_read_nested(b4, String("b"), String("b"), String("a"))
    var r4 = check_init_deinit_and_asap(build_semantic_cfg(b4), b4, m4)
    assert_true(
        _has_code(r4.diagnostics, String("E_USE_AFTER_MOVE")),
        "self.b.a after self.b^ must fail",
    )
    assert_true(
        "self.b" in _find_diag_msg(r4.diagnostics, String("E_USE_AFTER_MOVE")),
        "expected E_USE_AFTER_MOVE naming self.b",
    )


def _test_2a_2b_and_1level_setattr() raises:
    # 1. Defect 2A (flattened): move self.a^ then self.a.a = 42 must NOT resurrect self.a.b.
    var b1 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("d2a_flat.mojo"),
        body_name=String("f"),
    )
    var ty_i = b1.ir.types.int_type(64)
    var ty_s = ty_i
    var fields1 = List[FieldLifeMeta]()
    fields1.append(
        FieldLifeMeta(String("a.a"), DestroyMode.TRIVIAL, None, True)
    )
    fields1.append(
        FieldLifeMeta(String("a.b"), DestroyMode.TRIVIAL, None, True)
    )
    fields1.append(FieldLifeMeta(String("b"), DestroyMode.TRIVIAL, None, True))
    var metas1 = List[VarLifeMeta]()
    metas1.append(
        VarLifeMeta(
            String("self"),
            DeclId.INVALID,
            String("S"),
            DestroyMode.TRIVIAL,
            None,
            List[String](),
            fields1,
            True,
        )
    )
    var sym_self = b1.ir.intern_str("self")
    var sym_a = b1.ir.intern_str("a")
    var sym_b = b1.ir.intern_str("b")
    var o_self = b1.emit_op(
        b1.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty_s,
            name_sym=sym_self,
            span_start=UInt32(10),
            span_end=UInt32(14),
        ),
        List[ValueId](),
        [ty_s],
    )
    var ga_a = b1.emit_op(
        b1.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=ty_i,
            name_sym=sym_a,
            span_start=UInt32(10),
            span_end=UInt32(16),
        ),
        [b1.ir.get_op_result(o_self, 0)],
        [ty_i],
    )
    _ = b1.emit_op(
        b1.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_i,
            flags=LIFE_FLAG_CONSUME,
            span_start=UInt32(10),
            span_end=UInt32(17),
        ),
        [b1.ir.get_op_result(ga_a, 0)],
        [ty_i],
    )
    var c42 = b1.emit_op(
        b1.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=ty_i),
        List[ValueId](),
        [ty_i],
    )
    _ = b1.emit_op(
        b1.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_SETATTR,
            type_id=ty_i,
            name_sym=sym_a,
            span_start=UInt32(20),
            span_end=UInt32(33),
        ),
        [b1.ir.get_op_result(ga_a, 0), b1.ir.get_op_result(c42, 0)],
    )
    var ga_ab = b1.emit_op(
        b1.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=ty_i,
            name_sym=sym_b,
            span_start=UInt32(40),
            span_end=UInt32(48),
        ),
        [b1.ir.get_op_result(ga_a, 0)],
        [ty_i],
    )
    _ = b1.emit_op(
        b1.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, type_id=ty_i),
        [b1.ir.get_op_result(ga_ab, 0)],
    )
    var r1 = check_init_deinit_and_asap(build_semantic_cfg(b1), b1, metas1)
    assert_true(
        _has_code(r1.diagnostics, String("E_USE_AFTER_MOVE")),
        "2A flat: self.a.b must stay moved after self.a.a = 42",
    )
    assert_true(
        "self.a.b" in _find_diag_msg(r1.diagnostics, String("E_USE_AFTER_MOVE"))
    )

    # 2. Defect 2A (unflattened / opaque subfield): self.a^; self.a.a = 42; use(self.a) must still error.
    var p2 = _make_self_pair_body(String("d2a_opaque.mojo"))
    var b2 = p2[0].copy()
    var m2 = p2[1].copy()
    var s2_self = b2.ir.intern_str("self")
    var s2_a = b2.ir.intern_str("a")
    var ty2 = b2.ir.types.int_type(64)
    var o2s = b2.emit_op(
        b2.entry_block,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=ty2, name_sym=s2_self),
        List[ValueId](),
        [ty2],
    )
    var g2a = b2.emit_op(
        b2.entry_block,
        CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=ty2, name_sym=s2_a),
        [b2.ir.get_op_result(o2s, 0)],
        [ty2],
    )
    _ = b2.emit_op(
        b2.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=ty2, flags=LIFE_FLAG_CONSUME),
        [b2.ir.get_op_result(g2a, 0)],
        [ty2],
    )
    var c2 = b2.emit_op(
        b2.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=ty2),
        List[ValueId](),
        [ty2],
    )
    _ = b2.emit_op(
        b2.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_SETATTR,
            type_id=ty2,
            name_sym=s2_a,
            span_start=UInt32(20),
            span_end=UInt32(30),
        ),
        [b2.ir.get_op_result(g2a, 0), b2.ir.get_op_result(c2, 0)],
    )
    var g2a_rd = b2.emit_op(
        b2.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=ty2,
            name_sym=s2_a,
            span_start=UInt32(40),
            span_end=UInt32(46),
        ),
        [b2.ir.get_op_result(o2s, 0)],
        [ty2],
    )
    _ = b2.emit_op(
        b2.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, type_id=ty2),
        [b2.ir.get_op_result(g2a_rd, 0)],
    )
    var r2 = check_init_deinit_and_asap(build_semantic_cfg(b2), b2, m2)
    assert_true(
        _has_code(r2.diagnostics, String("E_USE_AFTER_MOVE")),
        "2A opaque: self.a.a = 42 must NOT resurrect self.a",
    )

    # 3. Defect 2B (flattened): var old = self.a.x^; var z = self.a.y -> 0 errors.
    var b3 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("d2b_flat.mojo"),
        body_name=String("f"),
    )
    var ty3 = b3.ir.types.int_type(64)
    var fields3 = List[FieldLifeMeta]()
    fields3.append(
        FieldLifeMeta(String("a.x"), DestroyMode.TRIVIAL, None, True)
    )
    fields3.append(
        FieldLifeMeta(String("a.y"), DestroyMode.TRIVIAL, None, True)
    )
    var metas3 = List[VarLifeMeta]()
    metas3.append(
        VarLifeMeta(
            String("self"),
            DeclId.INVALID,
            String("S"),
            DestroyMode.TRIVIAL,
            None,
            List[String](),
            fields3,
            True,
        )
    )
    var s3_self = b3.ir.intern_str("self")
    var s3_a = b3.ir.intern_str("a")
    var s3_x = b3.ir.intern_str("x")
    var s3_y = b3.ir.intern_str("y")
    var o3s = b3.emit_op(
        b3.entry_block,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=ty3, name_sym=s3_self),
        List[ValueId](),
        [ty3],
    )
    var g3a = b3.emit_op(
        b3.entry_block,
        CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=ty3, name_sym=s3_a),
        [b3.ir.get_op_result(o3s, 0)],
        [ty3],
    )
    var g3ax = b3.emit_op(
        b3.entry_block,
        CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=ty3, name_sym=s3_x),
        [b3.ir.get_op_result(g3a, 0)],
        [ty3],
    )
    _ = b3.emit_op(
        b3.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=ty3, flags=LIFE_FLAG_CONSUME),
        [b3.ir.get_op_result(g3ax, 0)],
        [ty3],
    )
    var g3ay = b3.emit_op(
        b3.entry_block,
        CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=ty3, name_sym=s3_y),
        [b3.ir.get_op_result(g3a, 0)],
        [ty3],
    )
    _ = b3.emit_op(
        b3.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, type_id=ty3),
        [b3.ir.get_op_result(g3ay, 0)],
    )
    var r3 = check_init_deinit_and_asap(build_semantic_cfg(b3), b3, metas3)
    assert_equal(
        len(r3.diagnostics),
        0,
        "2B flat: moving self.a.x must not invalidate self.a.y",
    )

    # 4. 1-level LIT_SETATTR: `out self`; self.a = 1; use(self.b) -> E_USE_UNINIT 'self.b'.
    var b4 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("setattr1.mojo"),
        body_name=String("__init__"),
    )
    var ty4 = b4.ir.types.int_type(64)
    var fields4 = List[FieldLifeMeta]()
    fields4.append(FieldLifeMeta(String("a"), DestroyMode.TRIVIAL, None, False))
    fields4.append(FieldLifeMeta(String("b"), DestroyMode.TRIVIAL, None, False))
    var metas4 = List[VarLifeMeta]()
    metas4.append(
        VarLifeMeta(
            String("self"),
            DeclId.INVALID,
            String("S"),
            DestroyMode.TRIVIAL,
            None,
            List[String](),
            fields4,
            False,
        )
    )
    var s4_self = b4.ir.intern_str("self")
    var s4_a = b4.ir.intern_str("a")
    var s4_b = b4.ir.intern_str("b")
    var o4s = b4.emit_op(
        b4.entry_block,
        CoreOp.make(CoreOpKind.LIT_REF, type_id=ty4, name_sym=s4_self),
        List[ValueId](),
        [ty4],
    )
    var c4 = b4.emit_op(
        b4.entry_block,
        CoreOp.make(CoreOpKind.LIT_ALLOCA, type_id=ty4),
        List[ValueId](),
        [ty4],
    )
    _ = b4.emit_op(
        b4.entry_block,
        CoreOp.make(CoreOpKind.LIT_SETATTR, type_id=ty4, name_sym=s4_a),
        [b4.ir.get_op_result(o4s, 0), b4.ir.get_op_result(c4, 0)],
    )
    var g4b = b4.emit_op(
        b4.entry_block,
        CoreOp.make(CoreOpKind.LIT_GETATTR, type_id=ty4, name_sym=s4_b),
        [b4.ir.get_op_result(o4s, 0)],
        [ty4],
    )
    _ = b4.emit_op(
        b4.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, type_id=ty4),
        [b4.ir.get_op_result(g4b, 0)],
    )
    var r4 = check_init_deinit_and_asap(build_semantic_cfg(b4), b4, metas4)
    assert_true(
        _has_code(r4.diagnostics, String("E_USE_UNINIT")),
        "1-level self.a = 1 must NOT mark self.b initialized",
    )
    assert_true(
        "self.b" in _find_diag_msg(r4.diagnostics, String("E_USE_UNINIT"))
    )

    # 5. Nested o.x.q uninit check.
    var b5 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("oxq.mojo"),
        body_name=String("f"),
    )
    var ty5 = b5.ir.types.int_type(64)
    var fields5 = List[FieldLifeMeta]()
    fields5.append(
        FieldLifeMeta(String("x.q"), DestroyMode.TRIVIAL, None, False)
    )
    fields5.append(
        FieldLifeMeta(String("x.r"), DestroyMode.TRIVIAL, None, True)
    )
    var metas5 = List[VarLifeMeta]()
    metas5.append(
        VarLifeMeta(
            String("o"),
            DeclId.INVALID,
            String("O"),
            DestroyMode.TRIVIAL,
            None,
            List[String](),
            fields5,
            False,
        )
    )
    var o5 = b5.emit_op(
        b5.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF, type_id=ty5, name_sym=b5.ir.intern_str("o")
        ),
        List[ValueId](),
        [ty5],
    )
    var g5x = b5.emit_op(
        b5.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR, type_id=ty5, name_sym=b5.ir.intern_str("x")
        ),
        [b5.ir.get_op_result(o5, 0)],
        [ty5],
    )
    var g5xq = b5.emit_op(
        b5.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR, type_id=ty5, name_sym=b5.ir.intern_str("q")
        ),
        [b5.ir.get_op_result(g5x, 0)],
        [ty5],
    )
    _ = b5.emit_op(
        b5.entry_block,
        CoreOp.make(CoreOpKind.LIT_CALL, type_id=ty5),
        [b5.ir.get_op_result(g5xq, 0)],
    )
    var r5 = check_init_deinit_and_asap(build_semantic_cfg(b5), b5, metas5)
    assert_true(_has_code(r5.diagnostics, String("E_USE_UNINIT")))
    assert_true(
        "o.x.q" in _find_diag_msg(r5.diagnostics, String("E_USE_UNINIT"))
    )


def _test_duplicate_uam_exit_span_and_deinit_notes() raises:
    # 1. Duplicate E_USE_AFTER_MOVE suppression: `var y = self.a._len` after `self.a^`.
    var p = _make_self_pair_body(String("dup_uam.mojo"))
    var b = p[0].copy()
    var m = p[1].copy()
    var ty = b.ir.types.int_type(64)
    var o_s = b.emit_op(
        b.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF, type_id=ty, name_sym=b.ir.intern_str("self")
        ),
        List[ValueId](),
        [ty],
    )
    var g_a = b.emit_op(
        b.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR, type_id=ty, name_sym=b.ir.intern_str("a")
        ),
        [b.ir.get_op_result(o_s, 0)],
        [ty],
    )
    _ = b.emit_op(
        b.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=ty, flags=LIFE_FLAG_CONSUME),
        [b.ir.get_op_result(g_a, 0)],
        [ty],
    )
    var g_sub = b.emit_op(
        b.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=ty,
            name_sym=b.ir.intern_str("_len"),
            span_start=UInt32(40),
            span_end=UInt32(51),
        ),
        [b.ir.get_op_result(g_a, 0)],
        [ty],
    )
    _ = b.emit_op(
        b.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            name_sym=b.ir.intern_str("y"),
            span_start=UInt32(32),
            span_end=UInt32(51),
        ),
        [b.ir.get_op_result(g_sub, 0)],
    )
    var r = check_init_deinit_and_asap(build_semantic_cfg(b), b, m)
    var uam_count = 0
    for i in range(len(r.diagnostics)):
        if r.diagnostics[i].code == "E_USE_AFTER_MOVE":
            uam_count += 1
    assert_equal(
        uam_count,
        1,
        "expected exactly 1 E_USE_AFTER_MOVE for var y = self.a._len",
    )

    # 2. Implicit exit span with non-zero anchor_offset uses last op span, not anchor_offset.
    var src = String("def f():\n    var h = H()\n")
    var li = FileLineIndex(src)
    var bx = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("exit_span.mojo"),
        body_name=String("f"),
        anchor_offset=UInt32(9),
    )
    var dm_names = List[String]()
    dm_names.append(String("close"))
    dm_names.append(String("close_with"))
    var dm_args = List[Bool]()
    dm_args.append(False)
    dm_args.append(True)
    var dm_spans = List[TextSpan]()
    dm_spans.append(
        TextSpan(
            String("exit_span.mojo"), UInt32(0), UInt32(5), UInt32(5), UInt32(5)
        )
    )
    dm_spans.append(
        TextSpan(
            String("exit_span.mojo"),
            UInt32(0),
            UInt32(10),
            UInt32(9),
            UInt32(5),
        )
    )
    var mx = List[VarLifeMeta]()
    mx.append(
        VarLifeMeta(
            name=String("h"),
            type_name=String("TwoDeinit"),
            destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE,
            deinit_methods=dm_names,
            initially_initialized=True,
            is_linear_obligation=True,
            deinit_method_has_args=dm_args,
            deinit_method_spans=dm_spans,
        )
    )
    _ = bx.emit_op(
        bx.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            name_sym=bx.ir.intern_str("h"),
            span_start=UInt32(4),
            span_end=UInt32(15),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    var rx = check_init_deinit_and_asap(
        build_semantic_cfg(bx), bx, mx, Optional(li^)
    )
    assert_equal(len(rx.diagnostics), 1)
    assert_equal(
        rx.diagnostics[0].span.line,
        UInt32(2),
        "implicit exit must point to last op line, not anchor",
    )
    assert_true("and must be explicitly destroyed" in rx.diagnostics[0].message)
    assert_equal(len(rx.diagnostics[0].notes), 2)
    assert_true("close()" in rx.diagnostics[0].notes[0].message)
    assert_equal(rx.diagnostics[0].notes[0].span.line, UInt32(5))
    assert_true("close_with(...)" in rx.diagnostics[0].notes[1].message)
    assert_equal(rx.diagnostics[0].notes[1].span.line, UInt32(9))

    # 3. Empty custom message `Some("")` overrides trait default and keeps trait note.
    var be = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("empty_msg.mojo"),
        body_name=String("g"),
    )
    var me = List[VarLifeMeta]()
    me.append(
        VarLifeMeta(
            name=String("value"),
            type_name=String("LinearEmpty"),
            destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE,
            custom_else_message=Optional(String("")),
            deinit_methods=dm_names,
            initially_initialized=True,
            is_linear_obligation=True,
            is_trait_bound=True,
        )
    )
    _ = be.emit_op(
        be.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            name_sym=be.ir.intern_str("value"),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    var re = check_init_deinit_and_asap(build_semantic_cfg(be), be, me)
    assert_equal(len(re.diagnostics), 1)
    assert_equal(
        re.diagnostics[0].message,
        String("'value' abandoned without being explicitly destroyed: "),
    )
    assert_equal(len(re.diagnostics[0].notes), 1)
    assert_equal(
        re.diagnostics[0].notes[0].message,
        String("consider adding trait conformance to Deinitable"),
    )


def _test_sv2_fields_truncated_uniform_vs_mixed() raises:
    var ty_s = TypeId(UInt32(20))
    var ty_f = TypeId(UInt32(21))

    def _make_trunc_metas(init_all: Bool) -> List[VarLifeMeta]:
        var fs = List[FieldLifeMeta]()
        fs.append(
            FieldLifeMeta(String("f0"), DestroyMode.TRIVIAL, None, init_all)
        )
        fs.append(
            FieldLifeMeta(String("f1"), DestroyMode.TRIVIAL, None, init_all)
        )
        fs.append(
            FieldLifeMeta(
                String("__mo_v4_fields_truncated__"),
                DestroyMode.TRIVIAL,
                None,
                init_all,
            )
        )
        var ms = List[VarLifeMeta]()
        ms.append(
            VarLifeMeta(
                name=String("s"),
                type_name=String("Big"),
                destroy_mode=DestroyMode.TRIVIAL,
                fields=fs,
                initially_initialized=init_all,
            )
        )
        return ms^

    # 1. Whole-object MOVED -> opaque field read s.f65 emits 1 E_USE_AFTER_MOVE on 's'.
    var bm = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("big.mojo"),
        body_name=String("m"),
    )
    var sm = bm.ir.intern_str("s")
    var sf65 = bm.ir.intern_str("s.f65")
    var mv = bm.emit_op(
        bm.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_s,
            name_sym=sm,
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    _ = mv
    _ = bm.emit_op(
        bm.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=ty_f, name_sym=sf65),
    )
    var rm = check_init_deinit_and_asap(
        build_semantic_cfg(bm), bm, _make_trunc_metas(True)
    )
    assert_equal(
        len(rm.diagnostics),
        1,
        "uniform MOVED truncated slot must emit 1 E_USE_AFTER_MOVE",
    )
    assert_equal(rm.diagnostics[0].code, String("E_USE_AFTER_MOVE"))
    assert_true("'s'" in rm.diagnostics[0].message)

    # 2. Whole-object UNINIT -> opaque field read s.f65 emits 1 E_USE_UNINIT on 's'.
    var bu = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("big.mojo"),
        body_name=String("init"),
    )
    _ = bu.emit_op(
        bu.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_f,
            name_sym=bu.ir.intern_str("s.f65"),
        ),
    )
    var ru = check_init_deinit_and_asap(
        build_semantic_cfg(bu), bu, _make_trunc_metas(False)
    )
    assert_equal(
        len(ru.diagnostics),
        1,
        "uniform UNINIT truncated slot must emit 1 E_USE_UNINIT",
    )
    assert_equal(ru.diagnostics[0].code, String("E_USE_UNINIT"))
    assert_true("'s'" in ru.diagnostics[0].message)

    # 3. Mixed (f0 INIT, f1 UNINIT) -> opaque field read s.f65 emits 0 diags.
    var bmx = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("big.mojo"),
        body_name=String("partial"),
    )
    _ = bmx.emit_op(
        bmx.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_STORE,
            type_id=ty_f,
            name_sym=bmx.ir.intern_str("s.f0"),
        ),
    )
    _ = bmx.emit_op(
        bmx.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_f,
            name_sym=bmx.ir.intern_str("s.f65"),
        ),
    )
    var rmx = check_init_deinit_and_asap(
        build_semantic_cfg(bmx), bmx, _make_trunc_metas(False)
    )
    assert_equal(
        len(rmx.diagnostics),
        0,
        "mixed truncated slot must not false-positive on opaque field",
    )

    # 4. Uniform INIT -> opaque field read s.f65 emits 0 diags.
    var bi = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("big.mojo"),
        body_name=String("ok"),
    )
    _ = bi.emit_op(
        bi.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_f,
            name_sym=bi.ir.intern_str("s.f65"),
        ),
    )
    var ri = check_init_deinit_and_asap(
        build_semantic_cfg(bi), bi, _make_trunc_metas(True)
    )
    assert_equal(
        len(ri.diagnostics), 0, "uniform INIT truncated slot must emit 0 diags"
    )


def _test_b2_implicit_drop_states() raises:
    var ty_l = TypeId(UInt32(30))

    def _lin_meta(init_val: Bool) -> List[VarLifeMeta]:
        var ms = List[VarLifeMeta]()
        ms.append(
            VarLifeMeta(
                name=String("x"),
                type_name=String("T"),
                destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE,
                initially_initialized=init_val,
                is_linear_obligation=True,
                is_trait_bound=True,
            )
        )
        return ms^

    # 1. INIT + IMPLICIT_DROP -> 0 diags (discharges obligation).
    var b1 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("b2.mojo"),
        body_name=String("f1"),
    )
    var x1 = b1.ir.intern_str("x")
    _ = b1.emit_op(
        b1.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty_l,
            name_sym=x1,
            flags=LIFE_FLAG_IMPLICIT_DROP,
        ),
    )
    var r1 = check_init_deinit_and_asap(
        build_semantic_cfg(b1), b1, _lin_meta(True)
    )
    assert_equal(
        len(r1.diagnostics),
        0,
        "b2 case1 INIT: "
        + (
            r1.diagnostics[0].code
            + ":"
            + r1.diagnostics[0].message if len(r1.diagnostics)
            > 0 else ""
        ),
    )

    # 2. MOVED + IMPLICIT_DROP -> 0 diags (no E_DOUBLE_DEINIT).
    var b2 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("b2.mojo"),
        body_name=String("f2"),
    )
    var x2 = b2.ir.intern_str("x")
    _ = b2.emit_op(
        b2.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_l,
            name_sym=x2,
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    _ = b2.emit_op(
        b2.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty_l,
            name_sym=x2,
            flags=LIFE_FLAG_IMPLICIT_DROP,
        ),
    )
    var r2 = check_init_deinit_and_asap(
        build_semantic_cfg(b2), b2, _lin_meta(True)
    )
    assert_equal(
        len(r2.diagnostics),
        0,
        "b2 case2 MOVED: "
        + (
            r2.diagnostics[0].code
            + ":"
            + r2.diagnostics[0].message if len(r2.diagnostics)
            > 0 else ""
        ),
    )

    # 3. DEINITED + IMPLICIT_DROP -> 0 diags (no E_DOUBLE_DEINIT).
    var b3 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("b2.mojo"),
        body_name=String("f3"),
    )
    var x3 = b3.ir.intern_str("x")
    _ = b3.emit_op(
        b3.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty_l,
            name_sym=x3,
            flags=LIFE_FLAG_EXPLICIT_DEINIT,
        ),
    )
    _ = b3.emit_op(
        b3.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty_l,
            name_sym=x3,
            flags=LIFE_FLAG_IMPLICIT_DROP,
        ),
    )
    var r3 = check_init_deinit_and_asap(
        build_semantic_cfg(b3), b3, _lin_meta(True)
    )
    assert_equal(
        len(r3.diagnostics),
        0,
        "b2 case3 DEINITED: "
        + (
            r3.diagnostics[0].code
            + ":"
            + r3.diagnostics[0].message if len(r3.diagnostics)
            > 0 else ""
        ),
    )

    # 4. UNINIT + IMPLICIT_DROP + read -> IMPLICIT_DROP is a no-op; read emits E_USE_UNINIT.
    var b4 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("b2.mojo"),
        body_name=String("f4"),
    )
    var x4 = b4.ir.intern_str("x")
    _ = b4.emit_op(
        b4.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty_l,
            name_sym=x4,
            flags=LIFE_FLAG_IMPLICIT_DROP,
        ),
    )
    _ = b4.emit_op(
        b4.entry_block,
        CoreOp.make(CoreOpKind.LIT_LOAD, type_id=ty_l, name_sym=x4),
    )
    var r4 = check_init_deinit_and_asap(
        build_semantic_cfg(b4), b4, _lin_meta(False)
    )
    assert_equal(len(r4.diagnostics), 1, "b2 case4 UNINIT len")
    assert_equal(
        r4.diagnostics[0].code, String("E_USE_UNINIT"), "b2 case4 code"
    )

    # 5. Conditional move + IMPLICIT_DROP -> 0 diags (discharges residual live path).
    var b5 = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("b2.mojo"),
        body_name=String("f5"),
    )
    var x5 = b5.ir.intern_str("x")
    var then_reg = b5.ir.new_region()
    var then_blk = b5.ir.new_block(then_reg)
    var else_reg = b5.ir.new_region()
    _ = b5.ir.new_block(else_reg)
    var regs = List[RegionId]()
    regs.append(then_reg)
    regs.append(else_reg)
    _ = b5.emit_op(
        b5.entry_block,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_IF),
        List[ValueId](),
        List[TypeId](),
        regs,
    )
    _ = b5.emit_op(
        b5.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_DROP,
            type_id=ty_l,
            name_sym=x5,
            flags=LIFE_FLAG_IMPLICIT_DROP,
        ),
    )
    _ = b5.emit_op(
        then_blk,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_l,
            name_sym=x5,
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    var r5 = check_init_deinit_and_asap(
        build_semantic_cfg(b5), b5, _lin_meta(True)
    )
    assert_equal(
        len(r5.diagnostics),
        0,
        "b2 case5 COND: "
        + (
            r5.diagnostics[0].code
            + ":"
            + r5.diagnostics[0].message if len(r5.diagnostics)
            > 0 else ""
        ),
    )


def _test_temp_decl_span_anchor() raises:
    var src = String(
        "def f():\n    _ = Tok()\n    var a = 1\n    var b = 2\n    var c = 3\n"
    )
    var li = FileLineIndex(src)
    var b = TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("tmp_anchor.mojo"),
        body_name=String("f"),
    )
    var ms = List[VarLifeMeta]()
    ms.append(
        VarLifeMeta(
            name=String("(expression temporary)"),
            type_name=String("Tok"),
            destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE,
            initially_initialized=True,
            is_linear_obligation=True,
            decl_span=TextSpan(
                String("tmp_anchor.mojo"),
                UInt32(13),
                UInt32(22),
                UInt32(2),
                UInt32(5),
            ),
        )
    )
    _ = b.emit_op(
        b.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            name_sym=b.ir.intern_str("(expression temporary)"),
            span_start=UInt32(13),
            span_end=UInt32(22),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = b.emit_op(
        b.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_RETURN, span_start=UInt32(48), span_end=UInt32(57)
        ),
    )
    var r = check_init_deinit_and_asap(
        build_semantic_cfg(b), b, ms, Optional(li^)
    )
    assert_equal(len(r.diagnostics), 1)
    assert_equal(
        r.diagnostics[0].span.line,
        UInt32(2),
        "discarded temp must anchor on decl_span line 2",
    )


def _test_init_bitvector_state_over_64_bits() raises:
    var a = InitBitvectorState(130, reachable=True)
    var b = InitBitvectorState(130, reachable=True)
    assert_true(a == b, "fresh states must be equal")

    a.mark_range_init(60, 70)
    assert_true(a.is_all_init(60, 70))
    assert_false(a.is_all_init(59, 70))
    assert_true(a.is_any_may_live(58, 61))
    assert_false(a.is_any_may_live(0, 60))
    assert_false(a.is_any_may_live(70, 130))

    # Word boundary joins across 0, 63, 64, 65, 127, 129.
    a.mark_init(0)
    b.mark_uninit(0)
    a.mark_init(63)
    b.mark_moved(63)
    a.mark_uninit(64)
    b.mark_deinited(64)
    a.mark_deinited(65)
    b.mark_moved(65)
    a.mark_init(127)
    b.mark_init(127)
    a.mark_init(129)
    b.mark_moved(129)

    assert_true(a.join_from(b))
    assert_equal(a.state_at(0), SlotLifeState.UNINIT)
    assert_equal(a.state_at(63), SlotLifeState.MOVED)
    assert_equal(a.state_at(64), SlotLifeState.DEINITED)
    assert_equal(a.state_at(65), SlotLifeState.MOVED)
    assert_equal(a.state_at(127), SlotLifeState.INIT)
    assert_equal(a.state_at(129), SlotLifeState.MOVED)
    assert_true(a.is_any_moved(62, 66))
    assert_true(a.is_any_deinited(62, 66))
    assert_true(a.is_may_live(63))
    assert_true(a.is_may_live(129))
    assert_false(a.join_from(b), "second join must be idempotent")
    assert_true(a != b)

    # Mismatched widths: joining 65-bit state (bit 63 INIT, bit 64 MOVED) into 63-bit
    # state must mask tail bits past bit 62 so __eq__ invariant holds.
    var s63 = InitBitvectorState(63, reachable=True)
    var s65 = InitBitvectorState(65, reachable=True)
    s65.mark_init(63)
    s65.mark_moved(64)
    _ = s63.join_from(s65)
    assert_equal(s63.lo_words[0], UInt64(0))
    assert_equal(s63.hi_words[0], UInt64(0))
    assert_equal(s63.may_live_words[0], UInt64(0))
    assert_true(
        s63 == InitBitvectorState(63, reachable=True),
        "tail bits must stay zeroed",
    )


def main() raises:
    var r = TestRunner("lifetimes_init")
    r.run("use_before_init", _test_use_before_init)
    r.run(
        "use_after_move_and_double_deinit",
        _test_use_after_move_and_double_deinit,
    )
    r.run("conditional_move_branch_join", _test_conditional_move_branch_join)
    r.run("field_sensitive_init_and_drop", _test_field_sensitive_init_and_drop)
    r.run("linear_custom_else_message", _test_linear_custom_else_message)
    r.run("asap_deinit_placement", _test_asap_deinit_placement)
    r.run(
        "match_exhaustiveness_upstream_parity",
        _test_match_exhaustiveness_upstream_parity,
    )
    r.run("pipeline_end_to_end", _test_pipeline_end_to_end)
    r.run(
        "getattr_unrelated_field_same_name_local",
        _test_getattr_unrelated_field_same_name_local,
    )
    r.run(
        "infinite_while_init_before_break",
        _test_infinite_while_init_before_break,
    )
    r.run(
        "partial_move_dtor_and_explicit_drop",
        _test_partial_move_dtor_and_explicit_drop,
    )
    r.run("try_finally_raise", _test_try_finally_raise)
    r.run(
        "pipeline_forwards_access_contracts",
        _test_pipeline_forwards_access_contracts,
    )
    r.run(
        "nested_getattr_no_root_widening", _test_nested_getattr_no_root_widening
    )
    r.run("2a_2b_and_1level_setattr", _test_2a_2b_and_1level_setattr)
    r.run(
        "duplicate_uam_exit_span_and_deinit_notes",
        _test_duplicate_uam_exit_span_and_deinit_notes,
    )
    r.run(
        "sv2_fields_truncated_uniform_vs_mixed",
        _test_sv2_fields_truncated_uniform_vs_mixed,
    )
    r.run("b2_implicit_drop_states", _test_b2_implicit_drop_states)
    r.run("temp_decl_span_anchor", _test_temp_decl_span_anchor)
    r.run(
        "init_bitvector_state_over_64_bits",
        _test_init_bitvector_state_over_64_bits,
    )
    r.finish()
