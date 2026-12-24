"""Port of key v3 lifetime scenarios onto `mo_v4.lifetimes`.

Ports the core scenarios from `tests/e2e/tier1/t1_f15_*`, `t1_f16_*`,
`t1_f17_*`, `t1_f18_03_*`, and `tests/unit/test_m5{a,b,c}_*.mojo` onto
Wave 7 `mo_v4.lifetimes` (`TypedBody` CoreIR -> `SemanticCFG` ->
`BodyOriginArena` -> `check_body_lifetimes`):
  1. `disjoint_mut` (`t1_f16_01_disjoint_mut` vs `t1_f16_04_exclusivity_mut_mut`)
  2. `dual_imm` (`t1_f16_02_immreg_and_dual_imm` vs `t1_f16_05_exclusivity_mut_immmem`)
  3. `interior_valid` (`t1_f16_03_interior_valid`)
  4. `interior_invalidated` (`t1_f16_06_interior_invalidated` + diamond join)
  5. `init_fields_and_pinned_var` (`t1_f17_02_init_fields_and_pinned_var`)
  6. `linear_abandoned` (`t1_f17_01_linear_consumed` vs `t1_f17_04_linear_abandoned`)
  7. `use_after_move` (`t1_f17_05_use_after_move`)
  8. `enum_and_union_match_exhaustiveness` (`t1_f17_03`, `t1_f18_01`, `t1_f18_03`)
  9. `origin_narrow` (`t1_f15_01_origin_narrow_and_self_origin`, `t1_f15_04`)
"""

from std.collections import List, Optional
from std.sys import argv

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import (
    CancelToken,
    DeclId,
    Diagnostic,
    FileId,
    Severity,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    ArgSpec,
    CoreDecl,
    CoreDeclKind,
    CoreOp,
    CoreOpKind,
    CoreTypeKind,
    CoreTypeRecord,
    OriginMutability,
    OriginRecord,
    OriginRef,
    OriginTable,
    ParamExprId,
    ValueId,
)
from mo_v4.lifetimes import (
    BodyOriginArena,
    DestroyMode,
    FieldLifeMeta,
    LIFE_FLAG_CONSUME,
    LIFE_FLAG_HAS_INIT,
    LIFE_FLAG_NO_INIT,
    LifetimeOptions,
    MatchCaseInput,
    MatchExhaustivenessResult,
    PatternSpace,
    UnionVariantSpec,
    VarLifeMeta,
    check_body_lifetimes,
    check_match_exhaustiveness,
    create_interior_origin,
    origin_covers,
    union_origins,
)
from mo_v4.sema_expr import LocalBinding, TypedBody


def _frozen_base_origins() -> OriginTable:
    var t = OriginTable()
    t.freeze_base()
    return t^


def _intern_int_type(mut body: TypedBody) -> TypeId:
    var rec = CoreTypeRecord()
    rec.kind = CoreTypeKind.INT
    return body.ir.types.intern(rec)


def _add_fn_decl(
    mut body: TypedBody,
    name: String,
    conventions: List[ArgConvention],
    ret_type: TypeId = TypeId.INVALID,
) -> DeclId:
    var arg_start = UInt32(len(body.ir.args))
    for i in range(len(conventions)):
        var aname = body.ir.intern_str(String(t"arg{i}"))
        _ = body.ir.add_arg(
            ArgSpec(
                name=aname,
                type_id=TypeId.INVALID,
                convention=conventions[i],
                flags=UInt8(0),
                reserved=UInt16(0),
                origin=OriginRef.INVALID,
                default_expr=ParamExprId.INVALID,
                index=UInt32(i),
            )
        )
    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = body.ir.intern_str(name)
    d.arg_start = arg_start
    d.arg_count = UInt32(len(conventions))
    d.return_type = ret_type
    return body.ir.add_decl(d)


def _count_code(diags: List[Diagnostic], code: String) -> Int:
    var n = 0
    for i in range(len(diags)):
        if diags[i].code == code:
            n += 1
    return n


def _has_msg(diags: List[Diagnostic], code: String, needle: String) -> Bool:
    for i in range(len(diags)):
        if diags[i].code == code and needle in diags[i].message:
            return True
    return False


def _has_note(diags: List[Diagnostic], code: String, needle: String) -> Bool:
    for i in range(len(diags)):
        if diags[i].code == code:
            for j in range(len(diags[i].notes)):
                if needle in diags[i].notes[j].message:
                    return True
    return False


# 1. t1_f16_01_disjoint_mut vs t1_f16_04_exclusivity_mut_mut
def test_disjoint_mut() raises:
    var base = OriginTable()
    var a_o = base.intern_base(
        OriginRecord.binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    )
    var b_o = base.intern_base(
        OriginRecord.binding(OriginMutability.MUT, UInt32(2), UInt32(0))
    )
    var tf_o = base.intern_base(
        OriginRecord.binding(OriginMutability.MUT, UInt32(3), UInt32(0))
    )
    var tf_a_o = base.intern_base(
        OriginRecord.interior(
            OriginMutability.MUT, tf_o, UInt32(10), UInt32(0)
        )
    )
    var tf_b_o = base.intern_base(
        OriginRecord.interior(
            OriginMutability.MUT, tf_o, UInt32(11), UInt32(1)
        )
    )
    base.freeze_base()
    var base_count = len(base.snapshot_base_records())

    # Positive: swap_two(a, b) and swap_two(tf.a, tf.b) are both disjoint.
    var body = TypedBody(
        FileId(UInt32(0)), "t1_f16_01_disjoint_mut.mojo", UInt32(0), "main"
    )
    var int_ty = _intern_int_type(body)
    var va = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=int_ty,
            origin=a_o,
            name_sym=body.ir.intern_str("a"),
            span_start=UInt32(0),
            span_end=UInt32(9),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [int_ty],
    )
    var vb = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=int_ty,
            origin=b_o,
            name_sym=body.ir.intern_str("b"),
            span_start=UInt32(10),
            span_end=UInt32(19),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [int_ty],
    )
    var swap_fn = _add_fn_decl(
        body, "swap_two", [ArgConvention.MUT, ArgConvention.MUT]
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=swap_fn,
            name_sym=body.ir.intern_str("swap_two"),
            span_start=UInt32(20),
            span_end=UInt32(34),
        ),
        [body.ir.get_op_result(va, 0), body.ir.get_op_result(vb, 0)],
    )
    var vtf = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=int_ty,
            origin=tf_o,
            name_sym=body.ir.intern_str("tf"),
            span_start=UInt32(35),
            span_end=UInt32(55),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [int_ty],
    )
    var tf_val = body.ir.get_op_result(vtf, 0)
    var g_a = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=int_ty,
            origin=tf_a_o,
            name_sym=body.ir.intern_str("a"),
            span_start=UInt32(60),
            span_end=UInt32(64),
        ),
        [tf_val],
        [int_ty],
    )
    var g_b = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=int_ty,
            origin=tf_b_o,
            name_sym=body.ir.intern_str("b"),
            span_start=UInt32(66),
            span_end=UInt32(70),
        ),
        [tf_val],
        [int_ty],
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=swap_fn,
            name_sym=body.ir.intern_str("swap_two"),
            span_start=UInt32(56),
            span_end=UInt32(71),
        ),
        [body.ir.get_op_result(g_a, 0), body.ir.get_op_result(g_b, 0)],
    )

    var ok_res = check_body_lifetimes(body, base, LifetimeOptions())
    assert_true(ok_res.is_known(), "disjoint_mut pipeline result must be ok")
    assert_equal(len(ok_res.unwrap().diagnostics), 0)
    assert_equal(len(base.snapshot_base_records()), base_count)

    # Negative contrast (t1_f16_04): take_two(v, v) and swap_two(tf.a, tf.a).
    var bad_body = TypedBody(
        FileId(UInt32(0)),
        "t1_f16_04_exclusivity_mut_mut.mojo",
        UInt32(0),
        "main",
    )
    var bad_int_ty = _intern_int_type(bad_body)
    var v_op = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=bad_int_ty,
            origin=a_o,
            name_sym=bad_body.ir.intern_str("v"),
            span_start=UInt32(0),
            span_end=UInt32(9),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [bad_int_ty],
    )
    var v_val = bad_body.ir.get_op_result(v_op, 0)
    var take_two = _add_fn_decl(
        bad_body, "take_two", [ArgConvention.MUT, ArgConvention.MUT]
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=take_two,
            name_sym=bad_body.ir.intern_str("take_two"),
            span_start=UInt32(10),
            span_end=UInt32(24),
        ),
        [v_val, v_val],
    )
    var tf2 = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=bad_int_ty,
            origin=tf_o,
            name_sym=bad_body.ir.intern_str("tf"),
            span_start=UInt32(25),
            span_end=UInt32(45),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [bad_int_ty],
    )
    var ga1 = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_GETATTR,
            type_id=bad_int_ty,
            origin=tf_a_o,
            name_sym=bad_body.ir.intern_str("a"),
            span_start=UInt32(55),
            span_end=UInt32(59),
        ),
        [bad_body.ir.get_op_result(tf2, 0)],
        [bad_int_ty],
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=take_two,
            name_sym=bad_body.ir.intern_str("take_two"),
            span_start=UInt32(46),
            span_end=UInt32(66),
        ),
        [bad_body.ir.get_op_result(ga1, 0), bad_body.ir.get_op_result(ga1, 0)],
    )

    var bad_res = check_body_lifetimes(bad_body, base, LifetimeOptions())
    assert_true(bad_res.is_known())
    assert_equal(
        _count_code(bad_res.unwrap().diagnostics, String("E_EXCLUSIVITY_CONFLICT")),
        2,
    )
    assert_true(
        _has_msg(
            bad_res.unwrap().diagnostics,
            String("E_EXCLUSIVITY_CONFLICT"),
            String("mutably"),
        )
    )


# 2. t1_f16_02_immreg_and_dual_imm vs t1_f16_05_exclusivity_mut_immmem
def test_dual_imm() raises:
    var base = OriginTable()
    var strs_o = base.intern_base(
        OriginRecord.binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    )
    var elem_imm_o = base.intern_base(
        OriginRecord.interior(
            OriginMutability.IMM, strs_o, UInt32(2), UInt32(0)
        )
    )
    base.freeze_base()

    # Positive: read_two_strs(strs[0], strs[0]) -> 0 conflicts.
    var ok_body = TypedBody(
        FileId(UInt32(0)),
        "t1_f16_02_immreg_and_dual_imm.mojo",
        UInt32(0),
        "main",
    )
    var ty = _intern_int_type(ok_body)
    var s_op = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            origin=strs_o,
            name_sym=ok_body.ir.intern_str("strs"),
            span_start=UInt32(0),
            span_end=UInt32(20),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [ty],
    )
    var elt = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty,
            origin=elem_imm_o,
            name_sym=ok_body.ir.intern_str("strs[0]"),
            span_start=UInt32(35),
            span_end=UInt32(42),
        ),
        [ok_body.ir.get_op_result(s_op, 0)],
        [ty],
    )
    var elt_v = ok_body.ir.get_op_result(elt, 0)
    var read_two = _add_fn_decl(
        ok_body, "read_two_strs", [ArgConvention.READ, ArgConvention.READ]
    )
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=read_two,
            name_sym=ok_body.ir.intern_str("read_two_strs"),
            span_start=UInt32(21),
            span_end=UInt32(52),
        ),
        [elt_v, elt_v],
    )
    var ok_res = check_body_lifetimes(ok_body, base)
    assert_true(ok_res.is_known())
    assert_equal(len(ok_res.unwrap().diagnostics), 0)

    # Negative (t1_f16_05): take_list_and_str(xs, xs[0]) -> mut + imm interior conflict.
    var bad_body = TypedBody(
        FileId(UInt32(0)),
        "t1_f16_05_exclusivity_mut_immmem.mojo",
        UInt32(0),
        "main",
    )
    var bty = _intern_int_type(bad_body)
    var xs_op = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=bty,
            origin=strs_o,
            name_sym=bad_body.ir.intern_str("xs"),
            span_start=UInt32(0),
            span_end=UInt32(18),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [bty],
    )
    var xs_v = bad_body.ir.get_op_result(xs_op, 0)
    var xs0 = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=bty,
            origin=elem_imm_o,
            name_sym=bad_body.ir.intern_str("xs[0]"),
            span_start=UInt32(42),
            span_end=UInt32(47),
        ),
        [xs_v],
        [bty],
    )
    var take_ls = _add_fn_decl(
        bad_body, "take_list_and_str", [ArgConvention.MUT, ArgConvention.READ]
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=take_ls,
            name_sym=bad_body.ir.intern_str("take_list_and_str"),
            span_start=UInt32(19),
            span_end=UInt32(48),
        ),
        [xs_v, bad_body.ir.get_op_result(xs0, 0)],
    )
    var bad_res = check_body_lifetimes(bad_body, base)
    assert_true(bad_res.is_known())
    assert_equal(
        _count_code(bad_res.unwrap().diagnostics, String("E_EXCLUSIVITY_CONFLICT")),
        1,
    )


# 3. t1_f16_03_interior_valid
def test_interior_valid() raises:
    var base = OriginTable()
    var xs_o = base.intern_base(
        OriginRecord.binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    )
    var elem_o = base.intern_base(
        OriginRecord.interior(
            OriginMutability.IMM, xs_o, UInt32(2), UInt32(0)
        )
    )
    base.freeze_base()

    var body = TypedBody(
        FileId(UInt32(0)), "t1_f16_03_interior_valid.mojo", UInt32(0), "main"
    )
    var ty = _intern_int_type(body)
    var xs_sym = body.ir.intern_str("xs")
    var r_sym = body.ir.intern_str("r")
    var xs_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            origin=xs_o,
            name_sym=xs_sym,
            span_start=UInt32(0),
            span_end=UInt32(18),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [ty],
    )
    var xs_v = body.ir.get_op_result(xs_op, 0)
    # ref r = xs[0]
    var r_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            origin=elem_o,
            name_sym=r_sym,
            span_start=UInt32(20),
            span_end=UInt32(33),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        [xs_v],
        [ty],
    )
    var r_v = body.ir.get_op_result(r_op, 0)
    # var n = len(xs) (immutable read does NOT invalidate r)
    var len_fn = _add_fn_decl(body, "len", [ArgConvention.READ])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=len_fn,
            name_sym=body.ir.intern_str("len"),
            span_start=UInt32(35),
            span_end=UInt32(47),
        ),
        [xs_v],
    )
    # _ = r + n (last use BEFORE mutation)
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty,
            span_start=UInt32(49),
            span_end=UInt32(55),
        ),
        [r_v],
        [ty],
    )
    # xs.append(30) (mutation AFTER last use of r is valid)
    var append_fn = _add_fn_decl(body, "append", [ArgConvention.MUT])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=append_fn,
            name_sym=body.ir.intern_str("append"),
            span_start=UInt32(57),
            span_end=UInt32(70),
        ),
        [xs_v],
    )

    var res = check_body_lifetimes(body, base)
    assert_true(res.is_known())
    assert_equal(len(res.unwrap().diagnostics), 0)


# 4. t1_f16_06_interior_invalidated + diamond branch invalidation
def test_interior_invalidated() raises:
    var base = OriginTable()
    var xs_o = base.intern_base(
        OriginRecord.binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    )
    var elem_o = base.intern_base(
        OriginRecord.interior(
            OriginMutability.IMM, xs_o, UInt32(2), UInt32(0)
        )
    )
    base.freeze_base()

    # Straight-line invalidation: ref r = xs[0]; xs.append(30); _ = r
    var body = TypedBody(
        FileId(UInt32(0)),
        "t1_f16_06_interior_invalidated.mojo",
        UInt32(0),
        "main",
    )
    var ty = _intern_int_type(body)
    var xs_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            origin=xs_o,
            name_sym=body.ir.intern_str("xs"),
            span_start=UInt32(0),
            span_end=UInt32(18),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [ty],
    )
    var xs_v = body.ir.get_op_result(xs_op, 0)
    var r_op = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty,
            origin=elem_o,
            name_sym=body.ir.intern_str("r"),
            span_start=UInt32(20),
            span_end=UInt32(33),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        [xs_v],
        [ty],
    )
    var r_v = body.ir.get_op_result(r_op, 0)
    var append_fn = _add_fn_decl(body, "append", [ArgConvention.MUT])
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=append_fn,
            name_sym=body.ir.intern_str("append"),
            span_start=UInt32(35),
            span_end=UInt32(48),
        ),
        [xs_v],
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty,
            span_start=UInt32(50),
            span_end=UInt32(56),
        ),
        [r_v],
        [ty],
    )

    var res = check_body_lifetimes(body, base)
    assert_true(res.is_known())
    assert_equal(
        _count_code(res.unwrap().diagnostics, String("E_INTERIOR_INVALIDATED")),
        1,
    )
    assert_true(
        _has_note(
            res.unwrap().diagnostics,
            String("E_INTERIOR_INVALIDATED"),
            String("origin was invalidated here"),
        )
    )

    # Diamond CFG invalidation: mutation only on then-branch still invalidates r after merge.
    var dm_body = TypedBody(
        FileId(UInt32(0)), "m5b_int_diamond.mojo", UInt32(0), "test_diamond"
    )
    var dty = _intern_int_type(dm_body)
    var then_reg = dm_body.ir.new_region(parent_decl=dm_body.fn_decl_id)
    var then_blk = dm_body.ir.new_block(then_reg)
    var else_reg = dm_body.ir.new_region(parent_decl=dm_body.fn_decl_id)
    _ = dm_body.ir.new_block(else_reg)

    var d_xs = dm_body.emit_op(
        dm_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=dty,
            origin=xs_o,
            name_sym=dm_body.ir.intern_str("xs"),
            span_start=UInt32(0),
            span_end=UInt32(10),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        List[ValueId](),
        [dty],
    )
    var d_xs_v = dm_body.ir.get_op_result(d_xs, 0)
    var d_r = dm_body.emit_op(
        dm_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=dty,
            origin=elem_o,
            name_sym=dm_body.ir.intern_str("r"),
            span_start=UInt32(11),
            span_end=UInt32(20),
            flags=LIFE_FLAG_HAS_INIT,
        ),
        [d_xs_v],
        [dty],
    )
    var d_r_v = dm_body.ir.get_op_result(d_r, 0)
    _ = dm_body.emit_op(
        dm_body.entry_block,
        CoreOp.make(
            CoreOpKind.HLCF_RUNTIME_IF,
            span_start=UInt32(21),
            span_end=UInt32(40),
        ),
        List[ValueId](),
        List[TypeId](),
        [then_reg, else_reg],
    )
    _ = dm_body.emit_op(
        dm_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=dty,
            span_start=UInt32(41),
            span_end=UInt32(46),
        ),
        [d_r_v],
        [dty],
    )
    var dm_append = _add_fn_decl(dm_body, "append", [ArgConvention.MUT])
    _ = dm_body.emit_op(
        then_blk,
        CoreOp.make(
            CoreOpKind.LIT_CALL,
            callee_decl=dm_append,
            name_sym=dm_body.ir.intern_str("append"),
            span_start=UInt32(25),
            span_end=UInt32(36),
        ),
        [d_xs_v],
    )

    var dm_res = check_body_lifetimes(dm_body, base)
    assert_true(dm_res.is_known())
    assert_equal(
        _count_code(dm_res.unwrap().diagnostics, String("E_INTERIOR_INVALIDATED")),
        1,
    )


# 5. t1_f17_02_init_fields_and_pinned_var
def test_init_fields_and_pinned_var() raises:
    var base = _frozen_base_origins()

    # PairInit(a: Int [TRIVIAL], b: String [EXPLICIT]) with both fields initialized
    # + Pinned(x: Int [EXPLICIT]) consumed by move `p^`.
    var ok_body = TypedBody(
        FileId(UInt32(0)),
        "t1_f17_02_init_fields_and_pinned_var.mojo",
        UInt32(0),
        "main",
    )
    var sym_pi = ok_body.ir.intern_str("pi")
    var sym_a = ok_body.ir.intern_str("a")
    var sym_b = ok_body.ir.intern_str("b")
    var sym_p = ok_body.ir.intern_str("p")
    var ty_pi = TypeId(UInt32(10))
    var ty_f = TypeId(UInt32(11))
    var ty_pin = TypeId(UInt32(12))

    _ = ok_body.record_binding(
        LocalBinding(sym_pi, String("pi"), ty_pi, String("PairInit"), is_mut=True)
    )
    _ = ok_body.record_binding(
        LocalBinding(sym_p, String("p"), ty_pin, String("Pinned"), is_mut=True)
    )

    var pi_fields = List[FieldLifeMeta]()
    pi_fields.append(FieldLifeMeta(String("a"), DestroyMode.TRIVIAL))
    pi_fields.append(FieldLifeMeta(String("b"), DestroyMode.EXPLICIT))
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("pi"),
            type_name=String("PairInit"),
            destroy_mode=DestroyMode.TRIVIAL,
            fields=pi_fields,
            initially_initialized=False,
        )
    )
    metas.append(
        VarLifeMeta(
            name=String("p"),
            type_name=String("Pinned"),
            destroy_mode=DestroyMode.EXPLICIT,
            initially_initialized=False,
        )
    )

    # var pi: PairInit (uninit), init pi.a and pi.b
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_pi,
            name_sym=sym_pi,
            span_start=UInt32(0),
            span_end=UInt32(8),
            flags=LIFE_FLAG_NO_INIT,
        ),
    )
    var ref_pi = ok_body.ir.get_op_result(
        ok_body.emit_op(
            ok_body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_REF,
                type_id=ty_pi,
                name_sym=sym_pi,
                span_start=UInt32(10),
                span_end=UInt32(12),
            ),
            List[ValueId](),
            [ty_pi],
        ),
        0,
    )
    var ge_a = ok_body.ir.get_op_result(
        ok_body.emit_op(
            ok_body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_GETATTR,
                type_id=ty_f,
                name_sym=sym_a,
                span_start=UInt32(10),
                span_end=UInt32(14),
            ),
            [ref_pi],
            [ty_f],
        ),
        0,
    )
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_STORE,
            type_id=ty_f,
            span_start=UInt32(10),
            span_end=UInt32(18),
        ),
        [ge_a],
    )
    var ge_b = ok_body.ir.get_op_result(
        ok_body.emit_op(
            ok_body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_GETATTR,
                type_id=ty_f,
                name_sym=sym_b,
                span_start=UInt32(20),
                span_end=UInt32(24),
            ),
            [ref_pi],
            [ty_f],
        ),
        0,
    )
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_STORE,
            type_id=ty_f,
            span_start=UInt32(20),
            span_end=UInt32(34),
        ),
        [ge_b],
    )
    # var p = Pinned(9); take_pinned(p^)
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_pin,
            name_sym=sym_p,
            span_start=UInt32(36),
            span_end=UInt32(50),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty_pin,
            name_sym=sym_p,
            span_start=UInt32(60),
            span_end=UInt32(62),
            flags=LIFE_FLAG_CONSUME,
        ),
    )

    var ok_res = check_body_lifetimes(
        ok_body, base, LifetimeOptions(), CancelToken.none(), metas
    )
    assert_true(ok_res.is_known())
    assert_equal(len(ok_res.unwrap().diagnostics), 0)
    # Only pi.b (EXPLICIT) gets ASAP deinit; pi.a is TRIVIAL and p was consumed.
    assert_equal(len(ok_res.unwrap().asap_deinit_points), 1)
    assert_equal(ok_res.unwrap().asap_deinit_points[0].var_name, String("pi"))
    assert_equal(ok_res.unwrap().asap_deinit_points[0].field_name, String("b"))

    # Negative: reading uninitialized field pi.b -> E_USE_UNINIT naming pi.b.
    var bad_body = TypedBody(
        FileId(UInt32(0)), "pair_uninit_field.mojo", UInt32(0), "init_bad"
    )
    var b_sym_pi = bad_body.ir.intern_str("pi")
    var b_sym_a = bad_body.ir.intern_str("a")
    var b_sym_pib = bad_body.ir.intern_str("pi.b")
    _ = bad_body.record_binding(
        LocalBinding(
            b_sym_pi, String("pi"), ty_pi, String("PairInit"), is_mut=True
        )
    )
    var b_metas = List[VarLifeMeta]()
    b_metas.append(
        VarLifeMeta(
            name=String("pi"),
            type_name=String("PairInit"),
            destroy_mode=DestroyMode.TRIVIAL,
            fields=pi_fields,
            initially_initialized=False,
        )
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_pi,
            name_sym=b_sym_pi,
            span_start=UInt32(0),
            span_end=UInt32(8),
            flags=LIFE_FLAG_NO_INIT,
        ),
    )
    var b_ref_pi = bad_body.ir.get_op_result(
        bad_body.emit_op(
            bad_body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_REF,
                type_id=ty_pi,
                name_sym=b_sym_pi,
                span_start=UInt32(10),
                span_end=UInt32(12),
            ),
            List[ValueId](),
            [ty_pi],
        ),
        0,
    )
    var b_ge_a = bad_body.ir.get_op_result(
        bad_body.emit_op(
            bad_body.entry_block,
            CoreOp.make(
                CoreOpKind.LIT_GETATTR,
                type_id=ty_f,
                name_sym=b_sym_a,
                span_start=UInt32(10),
                span_end=UInt32(14),
            ),
            [b_ref_pi],
            [ty_f],
        ),
        0,
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_STORE,
            type_id=ty_f,
            span_start=UInt32(10),
            span_end=UInt32(18),
        ),
        [b_ge_a],
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_f,
            name_sym=b_sym_pib,
            span_start=UInt32(20),
            span_end=UInt32(24),
        ),
    )
    var bad_res = check_body_lifetimes(
        bad_body, base, LifetimeOptions(), CancelToken.none(), b_metas
    )
    assert_true(bad_res.is_known())
    assert_equal(
        _count_code(bad_res.unwrap().diagnostics, String("E_USE_UNINIT")), 1
    )
    assert_true(
        _has_msg(
            bad_res.unwrap().diagnostics, String("E_USE_UNINIT"), String("pi.b")
        )
    )


# 6. t1_f17_01_linear_consumed vs t1_f17_04_linear_abandoned
def test_linear_abandoned() raises:
    var base = _frozen_base_origins()
    var ty_h = TypeId(UInt32(20))
    var h_meta = List[VarLifeMeta]()
    h_meta.append(
        VarLifeMeta(
            name=String("h"),
            decl_id=DeclId(UInt32(7)),
            type_name=String("Handle"),
            destroy_mode=DestroyMode.LINEAR_NON_DEINITABLE,
            custom_else_message=Optional(String("must close")),
            initially_initialized=False,
        )
    )

    # Positive (t1_f17_01): h = Handle(1); h^.close() -> 0 errors.
    var ok_body = TypedBody(
        FileId(UInt32(0)), "t1_f17_01_linear_consumed.mojo", UInt32(0), "main"
    )
    var ok_h = ok_body.ir.intern_str("h")
    _ = ok_body.record_binding(
        LocalBinding(ok_h, String("h"), ty_h, String("Handle"), is_mut=True)
    )
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_h,
            name_sym=ok_h,
            span_start=UInt32(0),
            span_end=UInt32(15),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty_h,
            name_sym=ok_h,
            span_start=UInt32(16),
            span_end=UInt32(26),
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    _ = ok_body.emit_op(
        ok_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_RETURN, span_start=UInt32(27), span_end=UInt32(33)
        ),
    )
    var ok_res = check_body_lifetimes(
        ok_body, base, LifetimeOptions(), CancelToken.none(), h_meta
    )
    assert_true(ok_res.is_known())
    assert_equal(len(ok_res.unwrap().diagnostics), 0)

    # Negative (t1_f17_04): h = Handle(1) abandoned at implicit return -> "must close".
    var bad_body = TypedBody(
        FileId(UInt32(0)), "t1_f17_04_linear_abandoned.mojo", UInt32(0), "main"
    )
    var bad_h = bad_body.ir.intern_str("h")
    _ = bad_body.record_binding(
        LocalBinding(bad_h, String("h"), ty_h, String("Handle"), is_mut=True)
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_h,
            name_sym=bad_h,
            span_start=UInt32(0),
            span_end=UInt32(15),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = bad_body.emit_op(
        bad_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_RETURN, span_start=UInt32(16), span_end=UInt32(22)
        ),
    )
    var bad_res = check_body_lifetimes(
        bad_body, base, LifetimeOptions(), CancelToken.none(), h_meta
    )
    assert_true(bad_res.is_known())
    assert_equal(
        _count_code(bad_res.unwrap().diagnostics, String("E_LINEAR_ABANDONED")),
        1,
    )
    assert_true(
        _has_msg(
            bad_res.unwrap().diagnostics,
            String("E_LINEAR_ABANDONED"),
            String("must close"),
        )
    )
    var saw_custom = False
    for i in range(len(bad_res.unwrap().diagnostics)):
        if bad_res.unwrap().diagnostics[i].code == "E_LINEAR_ABANDONED":
            if case .some(ref cm) = (
                bad_res.unwrap().diagnostics[i].custom_else_message
            ):
                if cm == "must close":
                    saw_custom = True
    assert_true(saw_custom, "expected custom_else_message == 'must close'")

    # Early-return abandonment: consumed on fallthrough, leaked on early return.
    var er_body = TypedBody(
        FileId(UInt32(0)), "m5c_early_ret_linear.mojo", UInt32(0), "bad_early"
    )
    var er_h = er_body.ir.intern_str("h")
    _ = er_body.record_binding(
        LocalBinding(er_h, String("h"), ty_h, String("Handle"), is_mut=True)
    )
    var then_reg = er_body.ir.new_region(parent_decl=er_body.fn_decl_id)
    var then_blk = er_body.ir.new_block(then_reg)
    var else_reg = er_body.ir.new_region(parent_decl=er_body.fn_decl_id)
    _ = er_body.ir.new_block(else_reg)
    _ = er_body.emit_op(
        er_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_h,
            name_sym=er_h,
            span_start=UInt32(0),
            span_end=UInt32(15),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    _ = er_body.emit_op(
        er_body.entry_block,
        CoreOp.make(
            CoreOpKind.HLCF_RUNTIME_IF,
            span_start=UInt32(16),
            span_end=UInt32(30),
        ),
        List[ValueId](),
        List[TypeId](),
        [then_reg, else_reg],
    )
    _ = er_body.emit_op(
        er_body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty_h,
            name_sym=er_h,
            span_start=UInt32(31),
            span_end=UInt32(41),
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    _ = er_body.emit_op(
        then_blk,
        CoreOp.make(
            CoreOpKind.LIT_RETURN, span_start=UInt32(20), span_end=UInt32(26)
        ),
    )
    var er_res = check_body_lifetimes(
        er_body, base, LifetimeOptions(), CancelToken.none(), h_meta
    )
    assert_true(er_res.is_known())
    assert_true(
        _count_code(er_res.unwrap().diagnostics, String("E_LINEAR_ABANDONED"))
        >= 1
    )


# 7. t1_f17_05_use_after_move
def test_use_after_move() raises:
    var base = _frozen_base_origins()
    var body = TypedBody(
        FileId(UInt32(0)), "t1_f17_05_use_after_move.mojo", UInt32(0), "main"
    )
    var sym_s = body.ir.intern_str("s")
    var sym_t = body.ir.intern_str("t")
    var ty_s = TypeId(UInt32(30))
    _ = body.record_binding(
        LocalBinding(sym_s, String("s"), ty_s, String("String"), is_mut=True)
    )
    _ = body.record_binding(
        LocalBinding(sym_t, String("t"), ty_s, String("String"), is_mut=True)
    )
    var metas = List[VarLifeMeta]()
    metas.append(
        VarLifeMeta(
            name=String("s"),
            type_name=String("String"),
            destroy_mode=DestroyMode.EXPLICIT,
        )
    )
    metas.append(
        VarLifeMeta(
            name=String("t"),
            type_name=String("String"),
            destroy_mode=DestroyMode.EXPLICIT,
        )
    )

    # var s = String("hi")
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_s,
            name_sym=sym_s,
            span_start=UInt32(0),
            span_end=UInt32(20),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    # var t = s^
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_REF,
            type_id=ty_s,
            name_sym=sym_s,
            span_start=UInt32(29),
            span_end=UInt32(31),
            flags=LIFE_FLAG_CONSUME,
        ),
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_ALLOCA,
            type_id=ty_s,
            name_sym=sym_t,
            span_start=UInt32(21),
            span_end=UInt32(31),
            flags=LIFE_FLAG_HAS_INIT,
        ),
    )
    # _ = len(s.bytes()) + len(t.bytes())
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_s,
            name_sym=sym_s,
            span_start=UInt32(40),
            span_end=UInt32(41),
        ),
    )
    _ = body.emit_op(
        body.entry_block,
        CoreOp.make(
            CoreOpKind.LIT_LOAD,
            type_id=ty_s,
            name_sym=sym_t,
            span_start=UInt32(56),
            span_end=UInt32(57),
        ),
    )

    var res = check_body_lifetimes(
        body, base, LifetimeOptions(), CancelToken.none(), metas
    )
    assert_true(res.is_known())
    assert_equal(
        _count_code(res.unwrap().diagnostics, String("E_USE_AFTER_MOVE")), 1
    )
    assert_true(
        _has_msg(
            res.unwrap().diagnostics, String("E_USE_AFTER_MOVE"), String("s")
        )
    )
    # Moved `s` must NOT receive an ASAP deinit; only live `t` is destroyed.
    assert_equal(len(res.unwrap().asap_deinit_points), 1)
    assert_equal(res.unwrap().asap_deinit_points[0].var_name, String("t"))


# 8. t1_f17_03_enum_and_union / t1_f18_01 / t1_f18_03_non_exhaustive_match_warn
def test_enum_and_union_match_exhaustiveness() raises:
    var sp = TextSpan(
        String("t1_f18_03_non_exhaustive_match_warn.mojo"),
        UInt32(0),
        UInt32(5),
        UInt32(8),
        UInt32(5),
    )

    # Enum Dir { North, South }: exhaustive -> 0 diagnostics.
    var dir_names = List[String]()
    dir_names.append(String("North"))
    dir_names.append(String("South"))
    var dir_cases_ok = List[MatchCaseInput]()
    dir_cases_ok.append(
        MatchCaseInput.from_text(String(".North"), case_indent=8, body_indent=12)
    )
    dir_cases_ok.append(
        MatchCaseInput.from_text(String(".South"), case_indent=8, body_indent=12)
    )
    var dir_ok = check_match_exhaustiveness(
        PatternSpace.enum_space(String("Dir"), dir_names),
        dir_cases_ok,
        match_span=sp,
    )
    assert_true(dir_ok.is_exhaustive)
    assert_equal(len(dir_ok.diagnostics), 0)

    # Enum Tri { A, B, C } missing .C -> warning + fix-it.
    var tri_names = List[String]()
    tri_names.append(String("A"))
    tri_names.append(String("B"))
    tri_names.append(String("C"))
    var tri_cases = List[MatchCaseInput]()
    tri_cases.append(
        MatchCaseInput.from_text(String(".A"), case_indent=8, body_indent=12)
    )
    tri_cases.append(
        MatchCaseInput.from_text(String(".B"), case_indent=8, body_indent=12)
    )
    var tri_res = check_match_exhaustiveness(
        PatternSpace.enum_space(String("Tri"), tri_names),
        tri_cases,
        match_span=sp,
    )
    assert_false(tri_res.is_exhaustive)
    assert_equal(len(tri_res.diagnostics), 1)
    assert_equal(tri_res.diagnostics[0].severity, Severity.WARNING)
    assert_equal(
        tri_res.diagnostics[0].message,
        String("'match' is not exhaustive; missing case for 'C'"),
    )
    assert_equal(tri_res.fix_it_new_text, String("\n        case .C:\n            pass"))

    # Union Val { Empty(), Num(Int) }: exhaustive vs missing .Empty().
    var val_variants = List[UnionVariantSpec]()
    val_variants.append(UnionVariantSpec(String("Empty"), 0))
    val_variants.append(UnionVariantSpec(String("Num"), 1))
    var val_cases_ok = List[MatchCaseInput]()
    val_cases_ok.append(
        MatchCaseInput.from_text(String(".Empty()"), case_indent=4, body_indent=8)
    )
    val_cases_ok.append(
        MatchCaseInput.from_text(String(".Num(_)"), case_indent=4, body_indent=8)
    )
    var val_ok = check_match_exhaustiveness(
        PatternSpace.union_space(String("Val"), val_variants),
        val_cases_ok,
        match_span=sp,
    )
    assert_true(val_ok.is_exhaustive)
    assert_equal(len(val_ok.diagnostics), 0)

    var val_cases_miss = List[MatchCaseInput]()
    val_cases_miss.append(
        MatchCaseInput.from_text(String(".Num(_)"), case_indent=4, body_indent=8)
    )
    var val_miss = check_match_exhaustiveness(
        PatternSpace.union_space(String("Val"), val_variants),
        val_cases_miss,
        match_span=sp,
    )
    assert_false(val_miss.is_exhaustive)
    assert_equal(
        val_miss.diagnostics[0].message,
        String("'match' is not exhaustive; missing case for 'Empty'"),
    )
    assert_equal(
        val_miss.fix_it_new_text, String("\n    case .Empty():\n        pass")
    )

    # Verify check_body_lifetimes forwards match_diagnostics.
    var base = _frozen_base_origins()
    var body = TypedBody(
        FileId(UInt32(0)),
        "t1_f18_03_non_exhaustive_match_warn.mojo",
        UInt32(0),
        "f",
    )
    var match_list = List[MatchExhaustivenessResult]()
    match_list.append(tri_res^)
    var pipe_res = check_body_lifetimes(
        body,
        base,
        LifetimeOptions(),
        CancelToken.none(),
        List[VarLifeMeta](),
        match_list,
    )
    assert_true(pipe_res.is_known())
    assert_equal(len(pipe_res.unwrap().match_diagnostics), 1)
    assert_equal(
        pipe_res.unwrap().match_diagnostics[0].message,
        String("'match' is not exhaustive; missing case for 'C'"),
    )


# 9. t1_f15_01_origin_narrow_and_self_origin / t1_f15_04_imm_to_mut_reject
def test_origin_narrow() raises:
    var base = OriginTable()
    var imm_static = base.intern_base(
        OriginRecord.static_origin(OriginMutability.IMM)
    )
    var mut_any = base.intern_base(
        OriginRecord.any_origin(OriginMutability.MUT)
    )
    base.freeze_base()
    var base_len_before = len(base.snapshot_base_records())

    var arena = BodyOriginArena(base)
    assert_true(arena.is_base_frozen())
    var x_mut = arena.intern_binding(OriginMutability.MUT, UInt32(10), UInt32(0))
    var y_mut = arena.intern_binding(OriginMutability.MUT, UInt32(11), UInt32(0))
    var x_imm = arena.intern_binding(OriginMutability.IMM, UInt32(10), UInt32(0))
    var x_field_a = create_interior_origin(
        arena.table, x_mut, SymId(UInt32(20)), UInt32(0), OriginMutability.MUT
    )
    var x_field_b = create_interior_origin(
        arena.table, x_mut, SymId(UInt32(21)), UInt32(1), OriginMutability.MUT
    )
    var xy_union = union_origins(arena.table, x_mut, y_mut)

    # Narrowing: MutAnyOrigin covers x_mut and interior x_field_a.
    var cov_any = origin_covers(arena.table, mut_any, x_mut)
    assert_true(cov_any.is_known() and cov_any.unwrap())
    var cov_any_int = origin_covers(arena.table, mut_any, x_field_a)
    assert_true(cov_any_int.is_known() and cov_any_int.unwrap())

    # Structural subsumption is modulo mutability; ImmOrigin -> MutOrigin
    # mutability narrowing is rejected by checking `is_mutable`.
    var cov_imm_mut = origin_covers(arena.table, x_imm, x_mut)
    assert_true(cov_imm_mut.is_known() and cov_imm_mut.unwrap())
    assert_false(arena.is_mutable(x_imm))
    assert_true(arena.is_mutable(x_mut))

    # Mut binding covers its own interior field, but not vice versa, and sibling fields are disjoint.
    var cov_parent = origin_covers(arena.table, x_mut, x_field_a)
    assert_true(cov_parent.is_known() and cov_parent.unwrap())
    var cov_child = origin_covers(arena.table, x_field_a, x_mut)
    assert_true(cov_child.is_known() and not cov_child.unwrap())
    var cov_sib = origin_covers(arena.table, x_field_a, x_field_b)
    assert_true(cov_sib.is_known() and not cov_sib.unwrap())

    # Union covers both member origins.
    var cov_ux = origin_covers(arena.table, xy_union, x_mut)
    var cov_uy = origin_covers(arena.table, xy_union, y_mut)
    assert_true(cov_ux.is_known() and cov_ux.unwrap())
    assert_true(cov_uy.is_known() and cov_uy.unwrap())

    # Static origin covers itself; invalid origin yields Indeterminate (never guesses).
    var cov_static = origin_covers(arena.table, imm_static, imm_static)
    assert_true(cov_static.is_known() and cov_static.unwrap())
    var cov_bad = origin_covers(arena.table, OriginRef.INVALID, x_mut)
    assert_true(cov_bad.is_indeterminate())

    # Frozen base table must NEVER be mutated by body-local allocations.
    assert_equal(len(base.snapshot_base_records()), base_len_before)
    assert_equal(arena.base_len(), base_len_before)
    assert_true(arena.local_len() > 0)


def main() raises:
    var filter = String("")
    if len(argv()) > 1:
        filter = String(argv()[1])
    var runner = TestRunner("life_v3_scenarios", filter)
    runner.run("disjoint_mut", test_disjoint_mut)
    runner.run("dual_imm", test_dual_imm)
    runner.run("interior_valid", test_interior_valid)
    runner.run("interior_invalidated", test_interior_invalidated)
    runner.run("init_fields_and_pinned_var", test_init_fields_and_pinned_var)
    runner.run("linear_abandoned", test_linear_abandoned)
    runner.run("use_after_move", test_use_after_move)
    runner.run(
        "enum_and_union_match_exhaustiveness",
        test_enum_and_union_match_exhaustiveness,
    )
    runner.run("origin_narrow", test_origin_narrow)
    runner.finish()
