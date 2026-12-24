"""Wave 7 unit tests for `init_deinit`, `match_space`, and `pipeline`."""

from std.collections import List, Optional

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
    DestroyMode,
    FieldLifeMeta,
    InitBitvectorState,
    LIFE_FLAG_CONSUME,
    LIFE_FLAG_EXPLICIT_DEINIT,
    LIFE_FLAG_HAS_INIT,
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
    var sp = TextSpan(String("match.mojo"), UInt32(0), UInt32(5), UInt32(2), UInt32(5))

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
        MatchCaseInput.from_text(String(".some(_)"), case_indent=4, body_indent=8)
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
        match_span=TextSpan(String("pipe.mojo"), UInt32(0), UInt32(5), UInt32(1), UInt32(1)),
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
    assert_equal(len(file_diags), 0, "plain default body without linear meta is clean")

    var cancel = CancelToken.new()
    cancel.cancel()
    var cancelled_out = check_body_lifetimes(body_empty(), base, LifetimeOptions(), cancel)
    assert_true(cancelled_out.is_indeterminate(), "cancelled token returns Indeterminate")


def body_empty() -> TypedBody:
    return TypedBody(
        file_id=FileId(UInt32(0)),
        file_path=String("empty.mojo"),
        body_name=String("empty"),
    )


def main() raises:
    var r = TestRunner("lifetimes_init")
    r.run("use_before_init", _test_use_before_init)
    r.run("use_after_move_and_double_deinit", _test_use_after_move_and_double_deinit)
    r.run("conditional_move_branch_join", _test_conditional_move_branch_join)
    r.run("field_sensitive_init_and_drop", _test_field_sensitive_init_and_drop)
    r.run("linear_custom_else_message", _test_linear_custom_else_message)
    r.run("asap_deinit_placement", _test_asap_deinit_placement)
    r.run("match_exhaustiveness_upstream_parity", _test_match_exhaustiveness_upstream_parity)
    r.run("pipeline_end_to_end", _test_pipeline_end_to_end)
    r.finish()
