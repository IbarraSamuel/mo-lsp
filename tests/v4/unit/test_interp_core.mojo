"""Unit tests for `mo_v4.interp.{value,memory,eval}`."""

from std.collections import Dict, List

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base import (
    AnalysisStatus,
    CancelToken,
    DeclId,
    DiagId,
    IndeterminateReason,
    Severity,
    TypeId,
)
from mo_v4.core_ir import (
    BlockId,
    CoreDecl,
    CoreDeclKind,
    CoreModule,
    CoreOp,
    CoreOpKind,
    OpId,
    OriginRef,
    ParamExprId,
    ParamSpec,
    RegionId,
    ValueId,
)
from mo_v4.interp.eval import CoreInterpreter, InterpConfig
from mo_v4.interp.ffi import ComptimeFFIPolicy
from mo_v4.interp.memory import ComptimeMemory, SlotId
from mo_v4.interp.value import (
    ComptimeStructVal,
    ComptimeValue,
    ComptimeValueKind,
    ComptimeValueStore,
)
from mo_v4.mojoc_base import (
    BaseImageBuilder,
    FrozenBaseImage,
    posix_getpid,
    posix_unlink,
)
from mo_v4.query_db import CANCEL_CHECK_INTERVAL, FuelConfig, FuelCounter


def _make_fn_decl(mut m: CoreModule, name: String) -> Tuple[DeclId, RegionId]:
    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = m.intern_str(name)
    d.qualified_name = d.name
    var did = m.add_decl(d)
    var reg = m.new_region(parent_decl=did)
    m.attach_body_to_decl(did, reg)
    return (did, reg)


def _emit_const_int(
    mut m: CoreModule, blk: BlockId, v: Int64
) -> ValueId:
    var pe = m.param_exprs.int_const(v)
    var op = CoreOp.make(
        CoreOpKind.KGEN_PARAM_CONSTANT,
        name_sym=m.intern_str("kgen.param.constant"),
        param_expr=pe,
    )
    var oid = m.add_op(blk, op, List[ValueId](), [TypeId(1)], List[RegionId]())
    return m.get_op_result(oid)


def _emit_const_bool(
    mut m: CoreModule, blk: BlockId, v: Bool
) -> ValueId:
    var pe = m.param_exprs.bool_const(v)
    var op = CoreOp.make(
        CoreOpKind.KGEN_PARAM_CONSTANT,
        name_sym=m.intern_str("kgen.param.constant"),
        param_expr=pe,
    )
    var oid = m.add_op(blk, op, List[ValueId](), [TypeId(2)], List[RegionId]())
    return m.get_op_result(oid)


def _emit_const_str(
    mut m: CoreModule, blk: BlockId, s: String
) -> ValueId:
    var pe = m.param_exprs.string_const(m.intern_str(s))
    var op = CoreOp.make(
        CoreOpKind.KGEN_PARAM_CONSTANT,
        name_sym=m.intern_str("kgen.param.constant"),
        param_expr=pe,
    )
    var oid = m.add_op(blk, op, List[ValueId](), [TypeId(3)], List[RegionId]())
    return m.get_op_result(oid)


def _emit_pop_bin(
    mut m: CoreModule,
    blk: BlockId,
    kind: CoreOpKind,
    name: String,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId:
    var op = CoreOp.make(kind, name_sym=m.intern_str(name))
    var oid = m.add_op(blk, op, [lhs, rhs], [TypeId(1)], List[RegionId]())
    return m.get_op_result(oid)


def _emit_cmp(
    mut m: CoreModule,
    blk: BlockId,
    pred: String,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId:
    var pv = _emit_const_str(m, blk, pred)
    var op = CoreOp.make(CoreOpKind.POP_CMP, name_sym=m.intern_str("pop.cmp"))
    var oid = m.add_op(blk, op, [pv, lhs, rhs], [TypeId(2)], List[RegionId]())
    return m.get_op_result(oid)


def _set_block_ops(mut m: CoreModule, blk: BlockId, ops: List[OpId]):
    ref b = m.blocks[Int(blk.raw)]
    b.op_start = UInt32(len(m.block_ops))
    b.op_count = UInt32(len(ops))
    for i in range(len(ops)):
        m.block_ops.append(ops[i])


def _emit_return_id(mut m: CoreModule, blk: BlockId, v: ValueId) -> OpId:
    var op = CoreOp.make(CoreOpKind.LIT_RETURN)
    return m.add_op(blk, op, [v], List[TypeId](), List[RegionId]())


def _emit_return(mut m: CoreModule, blk: BlockId, v: ValueId):
    _ = _emit_return_id(m, blk, v)


def _emit_yield(mut m: CoreModule, blk: BlockId, v: ValueId):
    var op = CoreOp.make(CoreOpKind.LIT_YIELD)
    _ = m.add_op(blk, op, [v], List[TypeId](), List[RegionId]())


def _add_and_track(
    mut m: CoreModule,
    blk: BlockId,
    mut tracked: List[OpId],
    op: CoreOp,
    operands: List[ValueId],
    result_types: List[TypeId],
    regions: List[RegionId],
) -> OpId:
    var oid = m.add_op(blk, op, operands, result_types, regions)
    tracked.append(oid)
    return oid


def _emit_const_int_t(
    mut m: CoreModule, blk: BlockId, mut tracked: List[OpId], v: Int64
) -> ValueId:
    var pe = m.param_exprs.int_const(v)
    var oid = _add_and_track(
        m,
        blk,
        tracked,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            name_sym=m.intern_str("kgen.param.constant"),
            param_expr=pe,
        ),
        List[ValueId](),
        [TypeId(1)],
        List[RegionId](),
    )
    return m.get_op_result(oid)


def _emit_const_bool_t(
    mut m: CoreModule, blk: BlockId, mut tracked: List[OpId], v: Bool
) -> ValueId:
    var pe = m.param_exprs.bool_const(v)
    var oid = _add_and_track(
        m,
        blk,
        tracked,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            name_sym=m.intern_str("kgen.param.constant"),
            param_expr=pe,
        ),
        List[ValueId](),
        [TypeId(2)],
        List[RegionId](),
    )
    return m.get_op_result(oid)


def _emit_const_str_t(
    mut m: CoreModule, blk: BlockId, mut tracked: List[OpId], s: String
) -> ValueId:
    var pe = m.param_exprs.string_const(m.intern_str(s))
    var oid = _add_and_track(
        m,
        blk,
        tracked,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            name_sym=m.intern_str("kgen.param.constant"),
            param_expr=pe,
        ),
        List[ValueId](),
        [TypeId(3)],
        List[RegionId](),
    )
    return m.get_op_result(oid)


def _emit_cmp_t(
    mut m: CoreModule,
    blk: BlockId,
    mut tracked: List[OpId],
    pred: String,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId:
    var pv = _emit_const_str_t(m, blk, tracked, pred)
    var oid = _add_and_track(
        m,
        blk,
        tracked,
        CoreOp.make(CoreOpKind.POP_CMP, name_sym=m.intern_str("pop.cmp")),
        [pv, lhs, rhs],
        [TypeId(2)],
        List[RegionId](),
    )
    return m.get_op_result(oid)


def test_values_and_canonical_hashing() raises:
    var s1 = ComptimeValueStore()
    var s2 = ComptimeValueStore()

    # Ensure all 15 kinds are constructible with clean predicates/accessors.
    var u = ComptimeValue.unit()
    var b = ComptimeValue.bool_val(True)
    var i = ComptimeValue.int_val(-42, 64)
    var ui = ComptimeValue.uint_val(99, 64)
    var f = ComptimeValue.float_val(3.5, 64)
    var dt1 = s1.intern_dtype(141, "int64")
    var dt2 = s2.intern_dtype(141, "SI64")
    var st_padding = s2.intern_string("pad_index_shift")
    _ = st_padding
    var str1 = s1.intern_string("hello_interp")
    var str2 = s2.intern_string("hello_interp")
    var tup1 = s1.intern_tuple([i, ui, str1, dt1])
    var tup2 = s2.intern_tuple([i, ui, str2, dt2])
    var arr1 = s1.intern_array([ComptimeValue.int_val(1), ComptimeValue.int_val(2)], TypeId(7))
    var arr2 = s2.intern_array([ComptimeValue.int_val(1), ComptimeValue.int_val(2)], TypeId(7))
    var struct1 = s1.intern_struct(
        ComptimeStructVal(
            type_id=TypeId(10),
            decl_id=DeclId(3),
            type_name="Point",
            field_names=["x", "y"],
            field_values=[ComptimeValue.int_val(10), str1],
        )
    )
    var struct2 = s2.intern_struct(
        ComptimeStructVal(
            type_id=TypeId(10),
            decl_id=DeclId(3),
            type_name="Point",
            field_names=["x", "y"],
            field_values=[ComptimeValue.int_val(10), str2],
        )
    )
    var ty = ComptimeValue.type_val(TypeId(5), DeclId(2))
    var orig = ComptimeValue.origin_val(OriginRef.from_base(UInt32(1)))
    var refv = ComptimeValue.ref_val(UInt32(4), UInt64(0))
    var sym = ComptimeValue.symbolic_val(ParamExprId(9))
    var ind = ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM, DiagId(7))

    assert_true(u.is_unit())
    assert_true(b.is_bool() and b.as_bool())
    assert_equal(i.as_int(), -42)
    assert_equal(ui.as_uint(), 99)
    assert_true(f.as_float() == 3.5)
    assert_equal(dt1.as_dtype_code(), 141)
    assert_true(ty.as_type_id() == TypeId(5))
    assert_true(orig.as_origin() == OriginRef.from_base(UInt32(1)))
    assert_true(refv.is_ref() and refv.as_slot_raw() == UInt32(4))
    assert_true(sym.is_symbolic() and not sym.is_concrete())
    assert_true(ind.is_indeterminate() and ind.as_reason() == IndeterminateReason.SYMBOLIC_PARAM)

    # Store-independent canonical hashes must match across shifted arena indices.
    assert_equal(s1.hash_value(str1), s2.hash_value(str2))
    assert_equal(s1.hash_value(dt1), s2.hash_value(dt2))
    assert_equal(s1.hash_value(tup1), s2.hash_value(tup2))
    assert_equal(s1.hash_value(arr1), s2.hash_value(arr2))
    assert_equal(s1.hash_value(struct1), s2.hash_value(struct2))
    assert_true(
        s1.hash_values_128([struct1, tup1]) == s2.hash_values_128([struct2, tup2])
    )
    assert_true(s1.hash_value(i) != s1.hash_value(ui))
    assert_true(s1.values_equal(struct1, s1.clone_value_from(s2, struct2)))

    # Canonical NaN collapse while -0.0 != +0.0.
    var neg_zero = ComptimeValue.float_bits(UInt64(0x8000_0000_0000_0000))
    var pos_zero = ComptimeValue.float_bits(UInt64(0x0000_0000_0000_0000))
    assert_true(s1.hash_value(neg_zero) != s1.hash_value(pos_zero))
    var nan_a = ComptimeValue.float_bits(UInt64(0x7FF8_0000_0000_0001))
    var nan_b = ComptimeValue.float_bits(UInt64(0x7FF8_1234_5678_9ABC))
    assert_equal(s1.hash_value(nan_a), s1.hash_value(nan_b))
    assert_true(s1.values_equal(nan_a, nan_b))

    # Serialize / deserialize round-trip across nested structs/tuples/arrays.
    var nested = s1.intern_tuple([struct1, arr1, str1, dt1, f, b, u])
    var encoded = s1.serialize_value(nested)
    var s3 = ComptimeValueStore()
    var decoded_opt = s3.deserialize_value(encoded)
    assert_true(Bool(decoded_opt))
    var decoded = decoded_opt.unsafe_value()
    assert_equal(s1.hash_value(nested), s3.hash_value(decoded))
    assert_true(
        s1.values_equal(nested, s1.clone_value_from(s3, decoded)),
        "deserialized nested value should be structurally equal",
    )


def test_memory_frames_refs_and_byte_budget() raises:
    var mem = ComptimeMemory()
    var fuel = FuelCounter(FuelConfig(max_steps=1000, max_depth=16, max_bytes=256))

    # Slot 0 is reserved null sentinel.
    assert_false(mem.is_alive(SlotId.NULL))
    assert_false(Bool(mem.read_slot(SlotId.NULL)))
    assert_false(mem.write_slot(SlotId.NULL, ComptimeValue.int_val(1)))

    # Outer frame allocation survives inner pop_frame.
    _ = mem.push_frame()
    var outer_opt = mem.alloc_slot(ComptimeValue.int_val(7), fuel, byte_size=8)
    assert_true(Bool(outer_opt))
    var outer = outer_opt.unsafe_value()

    _ = mem.push_frame()
    var inner_opt = mem.alloc_aggregate(
        ComptimeValue.unit(),
        ["a", "b"],
        [ComptimeValue.int_val(11), ComptimeValue.int_val(22)],
        fuel,
    )
    assert_true(Bool(inner_opt))
    var inner = inner_opt.unsafe_value()
    assert_true(mem.write_field(inner, 1, ComptimeValue.int_val(99)))
    var fs_b = mem.field_slot_by_name(inner, "b")
    assert_true(Bool(fs_b))
    assert_equal(mem.read_slot(fs_b.unsafe_value()).unsafe_value().as_int(), 99)
    var ref_b = mem.make_ref(inner, UInt64(2))
    assert_equal(mem.read_ref(ref_b).unsafe_value().as_int(), 99)
    assert_true(mem.write_ref(ref_b, ComptimeValue.int_val(123)))
    assert_equal(mem.read_field(inner, 1).unsafe_value().as_int(), 123)

    mem.pop_frame()
    assert_false(mem.is_alive(inner))
    assert_false(Bool(mem.read_slot(inner)))
    assert_true(mem.is_alive(outer))
    assert_equal(mem.read_slot(outer).unsafe_value().as_int(), 7)

    # Const slot rejects writes; raw bytes check bounds.
    var c_opt = mem.alloc_slot(ComptimeValue.int_val(5), fuel, is_const=True)
    assert_true(Bool(c_opt))
    assert_false(mem.write_slot(c_opt.unsafe_value(), ComptimeValue.int_val(6)))

    var raw_opt = mem.alloc_bytes(UInt64(16), fuel)
    assert_true(Bool(raw_opt))
    var raw = raw_opt.unsafe_value()
    var payload = List[UInt8]([UInt8(0xAA), UInt8(0xBB)])
    assert_true(mem.write_bytes(raw, UInt64(4), payload))
    var back = mem.read_bytes(raw, UInt64(4), UInt64(2))
    assert_true(Bool(back))
    assert_equal(UInt64(back.unsafe_value()[0]), 0xAA)
    assert_equal(UInt64(back.unsafe_value()[1]), 0xBB)
    assert_false(Bool(mem.read_bytes(raw, UInt64(15), UInt64(4))))

    # Strict byte-budget enforcement trips FUEL_EXHAUSTED.
    var over = mem.alloc_bytes(UInt64(512), fuel)
    assert_false(Bool(over))
    assert_true(mem.last_reason == IndeterminateReason.FUEL_EXHAUSTED)
    assert_true("evaluation limit exceeded" in mem.last_error)


def test_control_flow_if_for_while_match_assert() raises:
    var m = CoreModule()

    # 1. hlcf.comptime.if choosing else branch (cond=False)
    var if_fn = _make_fn_decl(m, "test_if")
    var if_blk = m.new_block(if_fn[1])
    var if_ops = List[OpId]()
    var cond = _emit_const_bool_t(m, if_blk, if_ops, False)
    var then_reg = m.new_region()
    var then_blk = m.new_block(then_reg)
    var then_v = _emit_const_int(m, then_blk, 111)
    _emit_yield(m, then_blk, then_v)
    var else_reg = m.new_region()
    var else_blk = m.new_block(else_reg)
    var else_v = _emit_const_int(m, else_blk, 222)
    _emit_yield(m, else_blk, else_v)
    var if_op = _add_and_track(
        m,
        if_blk,
        if_ops,
        CoreOp.make(CoreOpKind.HLCF_COMPTIME_IF),
        [cond],
        [TypeId(1)],
        [then_reg, else_reg],
    )
    if_ops.append(_emit_return_id(m, if_blk, m.get_op_result(if_op)))
    _set_block_ops(m, if_blk, if_ops)

    # 2. hlcf.comptime.for summing 0..5 skipping 2 (0+1+3+4 = 8) via alloca slot
    var for_fn = _make_fn_decl(m, "test_for")
    var for_blk = m.new_block(for_fn[1])
    var for_ops = List[OpId]()
    var zero = _emit_const_int_t(m, for_blk, for_ops, 0)
    var five = _emit_const_int_t(m, for_blk, for_ops, 5)
    var two = _emit_const_int_t(m, for_blk, for_ops, 2)
    var acc_ptr = m.get_op_result(
        _add_and_track(m, for_blk, for_ops, CoreOp.make(CoreOpKind.LIT_ALLOCA), [zero], [TypeId(9)], List[RegionId]())
    )
    var body_reg = m.new_region()
    var body_blk = m.new_block(body_reg)
    var body_ops = List[OpId]()
    var iv = m.add_block_arg(body_blk, TypeId(1))
    var is_two = _emit_cmp_t(m, body_blk, body_ops, "eq", iv, two)
    var skip_reg = m.new_region()
    var skip_blk = m.new_block(skip_reg)
    _ = m.add_op(skip_blk, CoreOp.make(CoreOpKind.HLCF_CONTINUE), List[ValueId](), List[TypeId](), List[RegionId]())
    _ = _add_and_track(m, body_blk, body_ops, CoreOp.make(CoreOpKind.HLCF_COMPTIME_IF), [is_two], List[TypeId](), [skip_reg])
    var cur_oid = _add_and_track(m, body_blk, body_ops, CoreOp.make(CoreOpKind.LIT_LOAD), [acc_ptr], [TypeId(1)], List[RegionId]())
    var cur = m.get_op_result(cur_oid)
    var nxt_oid = _add_and_track(m, body_blk, body_ops, CoreOp.make(CoreOpKind.POP_ADD, name_sym=m.intern_str("pop.add")), [cur, iv], [TypeId(1)], List[RegionId]())
    var nxt = m.get_op_result(nxt_oid)
    _ = _add_and_track(m, body_blk, body_ops, CoreOp.make(CoreOpKind.LIT_STORE), [acc_ptr, nxt], List[TypeId](), List[RegionId]())
    _set_block_ops(m, body_blk, body_ops)
    _ = _add_and_track(
        m,
        for_blk,
        for_ops,
        CoreOp.make(CoreOpKind.HLCF_COMPTIME_FOR),
        [zero, five],
        List[TypeId](),
        [body_reg],
    )
    var final_sum = m.get_op_result(
        _add_and_track(m, for_blk, for_ops, CoreOp.make(CoreOpKind.LIT_LOAD), [acc_ptr], [TypeId(1)], List[RegionId]())
    )
    for_ops.append(_emit_return_id(m, for_blk, final_sum))
    _set_block_ops(m, for_blk, for_ops)

    # 3. hlcf.comptime.while counting 0 -> 4
    var wh_fn = _make_fn_decl(m, "test_while")
    var wh_blk = m.new_block(wh_fn[1])
    var wh_ops = List[OpId]()
    var w0 = _emit_const_int_t(m, wh_blk, wh_ops, 0)
    var w1 = _emit_const_int_t(m, wh_blk, wh_ops, 1)
    var w4 = _emit_const_int_t(m, wh_blk, wh_ops, 4)
    var wp = m.get_op_result(
        _add_and_track(m, wh_blk, wh_ops, CoreOp.make(CoreOpKind.LIT_ALLOCA), [w0], [TypeId(9)], List[RegionId]())
    )
    var cond_reg = m.new_region()
    var cond_blk = m.new_block(cond_reg)
    var wcur_c = m.get_op_result(
        m.add_op(cond_blk, CoreOp.make(CoreOpKind.LIT_LOAD), [wp], [TypeId(1)], List[RegionId]())
    )
    var wlt = _emit_cmp(m, cond_blk, "lt", wcur_c, w4)
    _emit_yield(m, cond_blk, wlt)
    var wbody_reg = m.new_region()
    var wbody_blk = m.new_block(wbody_reg)
    var wcur_b = m.get_op_result(
        m.add_op(wbody_blk, CoreOp.make(CoreOpKind.LIT_LOAD), [wp], [TypeId(1)], List[RegionId]())
    )
    var wnext = _emit_pop_bin(m, wbody_blk, CoreOpKind.POP_ADD, "pop.add", wcur_b, w1)
    _ = m.add_op(wbody_blk, CoreOp.make(CoreOpKind.LIT_STORE), [wp, wnext], List[TypeId](), List[RegionId]())
    _ = _add_and_track(
        m,
        wh_blk,
        wh_ops,
        CoreOp.make(CoreOpKind.HLCF_COMPTIME_WHILE),
        List[ValueId](),
        List[TypeId](),
        [cond_reg, wbody_reg],
    )
    var wfinal = m.get_op_result(
        _add_and_track(m, wh_blk, wh_ops, CoreOp.make(CoreOpKind.LIT_LOAD), [wp], [TypeId(1)], List[RegionId]())
    )
    wh_ops.append(_emit_return_id(m, wh_blk, wfinal))
    _set_block_ops(m, wh_blk, wh_ops)

    # 4. hlcf.comptime.match hitting second arm
    var mt_fn = _make_fn_decl(m, "test_match")
    var mt_blk = m.new_block(mt_fn[1])
    var mt_ops = List[OpId]()
    var scr = _emit_const_int_t(m, mt_blk, mt_ops, 20)
    var p0 = _emit_const_int_t(m, mt_blk, mt_ops, 10)
    var p1 = _emit_const_int_t(m, mt_blk, mt_ops, 20)
    var arm0 = m.new_region()
    var arm0_b = m.new_block(arm0)
    _emit_yield(m, arm0_b, _emit_const_int(m, arm0_b, 1))
    var arm1 = m.new_region()
    var arm1_b = m.new_block(arm1)
    _emit_yield(m, arm1_b, _emit_const_int(m, arm1_b, 42))
    var armd = m.new_region()
    var armd_b = m.new_block(armd)
    _emit_yield(m, armd_b, _emit_const_int(m, armd_b, 99))
    var mop = _add_and_track(
        m,
        mt_blk,
        mt_ops,
        CoreOp.make(CoreOpKind.HLCF_COMPTIME_MATCH),
        [scr, p0, p1],
        [TypeId(1)],
        [arm0, arm1, armd],
    )
    mt_ops.append(_emit_return_id(m, mt_blk, m.get_op_result(mop)))
    _set_block_ops(m, mt_blk, mt_ops)

    # 5. kgen.param.assert (fail + symbolic)
    var af_fn = _make_fn_decl(m, "test_assert_fail")
    var af_blk = m.new_block(af_fn[1])
    var fcond = _emit_const_bool(m, af_blk, False)
    var fmsg = _emit_const_str(m, af_blk, "N must be positive")
    _ = m.add_op(
        af_blk,
        CoreOp.make(CoreOpKind.KGEN_PARAM_ASSERT),
        [fcond, fmsg],
        List[TypeId](),
        List[RegionId](),
    )

    var as_fn = _make_fn_decl(m, "test_assert_sym")
    var as_blk = m.new_block(as_fn[1])
    var pref = m.param_exprs.param_ref(DeclId.INVALID, m.intern_str("N"))
    var sv = m.get_op_result(
        m.add_op(
            as_blk,
            CoreOp.make(CoreOpKind.KGEN_PARAM_CONSTANT, param_expr=pref),
            List[ValueId](),
            [TypeId(2)],
            List[RegionId](),
        )
    )
    _ = m.add_op(
        as_blk,
        CoreOp.make(CoreOpKind.KGEN_PARAM_ASSERT),
        [sv],
        List[TypeId](),
        List[RegionId](),
    )

    var interp = CoreInterpreter(InterpConfig())
    var r_if = interp.eval_module_decl(m, if_fn[0])
    assert_true(r_if.is_known())
    assert_equal(r_if.value.as_int(), 222)

    var r_for = interp.eval_module_decl(m, for_fn[0])
    assert_true(r_for.is_known())
    assert_equal(r_for.value.as_int(), 8)

    var r_wh = interp.eval_module_decl(m, wh_fn[0])
    assert_true(r_wh.is_known())
    assert_equal(r_wh.value.as_int(), 4)

    var r_mt = interp.eval_module_decl(m, mt_fn[0])
    assert_true(r_mt.is_known())
    assert_equal(r_mt.value.as_int(), 42)

    var r_af = interp.eval_module_decl(m, af_fn[0])
    assert_true(r_af.is_failed())
    assert_equal(Int64(r_af.error_count()), 1)
    assert_equal(r_af.diagnostics[0].code, "E_COMPTIME_ASSERT")
    assert_true("N must be positive" in r_af.diagnostics[0].message)

    var r_as = interp.eval_module_decl(m, as_fn[0])
    assert_true(r_as.is_indeterminate())
    assert_true(r_as.reason == IndeterminateReason.SYMBOLIC_PARAM)
    assert_equal(Int64(r_as.error_count()), 0)

    # Identical execution through FrozenBaseImage (.mojoc flat image).
    var img_path = String("/tmp/mo_v4_test_interp_core_", posix_getpid(), ".moimg")
    _ = BaseImageBuilder.write_atomic(m, img_path)
    var img = FrozenBaseImage.open(img_path, verify_checksum=True)
    var r_for_img = interp.eval_base_decl(img, for_fn[0])
    var r_mt_img = interp.eval_base_decl(img, mt_fn[0])
    assert_true(r_for_img.is_known() and r_for_img.value.as_int() == 8)
    assert_true(r_mt_img.is_known() and r_mt_img.value.as_int() == 42)
    _ = posix_unlink(img_path)


def test_fuel_cancel_and_loop_unroll_warning() raises:
    var m = CoreModule()
    var loop_fn = _make_fn_decl(m, "big_loop")
    var blk = m.new_block(loop_fn[1])
    var ops = List[OpId]()
    var zero = _emit_const_int_t(m, blk, ops, 0)
    var limit = _emit_const_int_t(m, blk, ops, 600)
    var breg = m.new_region()
    var bblk = m.new_block(breg)
    var iv = m.add_block_arg(bblk, TypeId(1))
    _emit_yield(m, bblk, iv)
    var lop = _add_and_track(
        m,
        blk,
        ops,
        CoreOp.make(CoreOpKind.HLCF_COMPTIME_FOR),
        [zero, limit],
        [TypeId(1)],
        [breg],
    )
    ops.append(_emit_return_id(m, blk, m.get_op_result(lop)))
    _set_block_ops(m, blk, ops)

    # 1. Loop-unroll warning (threshold=100, iterations=600).
    var warn_cfg = InterpConfig(
        fuel=FuelConfig(max_steps=50_000, max_depth=64, max_bytes=1024 * 1024),
        ffi_policy=ComptimeFFIPolicy.DISABLED_LSP,
        loop_unroll_warn_threshold=UInt64(100),
    )
    var warn_interp = CoreInterpreter(warn_cfg)
    var wr = warn_interp.eval_module_decl(m, loop_fn[0])
    assert_true(
        wr.is_known(),
        String("wr not known: status=", wr.status, " reason=", wr.reason, " val=", wr.value, " diags=", len(wr.diagnostics)),
    )
    assert_equal(wr.value.as_int(), 599)
    assert_equal(Int64(wr.warning_count()), 1)
    assert_equal(wr.diagnostics[0].code, "W_LOOP_UNROLL")
    assert_true(wr.diagnostics[0].severity == Severity.WARNING)

    # 2. Fuel exhaustion -> E_FUEL_EXHAUSTED + "evaluation limit exceeded" + Indeterminate.
    var tight_cfg = InterpConfig(
        fuel=FuelConfig(max_steps=50, max_depth=64, max_bytes=1024 * 1024),
    )
    var tight_interp = CoreInterpreter(tight_cfg)
    var fr = tight_interp.eval_module_decl(m, loop_fn[0])
    assert_true(
        fr.is_indeterminate(),
        String("fr not indet: status=", fr.status, " reason=", fr.reason),
    )
    assert_true(fr.reason == IndeterminateReason.FUEL_EXHAUSTED)
    assert_true(fr.value.is_indeterminate())
    assert_equal(Int64(fr.error_count()), 1)
    assert_equal(fr.diagnostics[0].code, "E_FUEL_EXHAUSTED")
    assert_true("evaluation limit exceeded" in fr.diagnostics[0].message)

    # 3. CancelToken abort polled every 256 steps.
    var tok = CancelToken.new()
    tok.cancel()
    var cancel_cfg = InterpConfig(
        fuel=FuelConfig(max_steps=50_000, max_depth=64, max_bytes=1024 * 1024),
        cancel_token=tok,
    )
    var cancel_interp = CoreInterpreter(cancel_cfg)
    var cr = cancel_interp.eval_module_decl(m, loop_fn[0])
    assert_true(
        cr.is_indeterminate(),
        String("cr not indet: status=", cr.status, " reason=", cr.reason),
    )
    assert_true(
        cr.reason == IndeterminateReason.CANCELLED,
        String("cr wrong reason: ", cr.reason),
    )
    assert_true(
        cr.steps >= CANCEL_CHECK_INTERVAL,
        String("cr steps too small: ", cr.steps),
    )
    assert_true(
        cancel_interp.fuel.cancel_checks >= UInt64(1),
        String("cancel_checks was 0"),
    )


def test_recursive_calls_and_depth_limit() raises:
    var m = CoreModule()
    var fact = _make_fn_decl(m, "fact")
    _ = m.add_param(
        ParamSpec(
            name=m.intern_str("n"),
            type_id=TypeId(1),
            default_expr=ParamExprId.INVALID,
            origin=OriginRef.INVALID,
            flags=UInt32(0),
            index=UInt32(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    m.decls[Int(fact[0].raw)].param_count = UInt32(1)
    var blk = m.new_block(fact[1])
    var f_ops = List[OpId]()
    var n = m.add_block_arg(blk, TypeId(1))
    var one = _emit_const_int_t(m, blk, f_ops, 1)
    var le_one = _emit_cmp_t(m, blk, f_ops, "le", n, one)

    var base_reg = m.new_region()
    var base_blk = m.new_block(base_reg)
    _emit_yield(m, base_blk, one)

    var rec_reg = m.new_region()
    var rec_blk = m.new_block(rec_reg)
    var n_minus_1 = _emit_pop_bin(m, rec_blk, CoreOpKind.POP_SUB, "pop.sub", n, one)
    var call_op = m.add_op(
        rec_blk,
        CoreOp.make(CoreOpKind.LIT_CALL, callee_decl=fact[0]),
        [n_minus_1],
        [TypeId(1)],
        List[RegionId](),
    )
    var sub_res = m.get_op_result(call_op)
    var prod = _emit_pop_bin(m, rec_blk, CoreOpKind.POP_MUL, "pop.mul", n, sub_res)
    _emit_yield(m, rec_blk, prod)

    var if_op = _add_and_track(
        m,
        blk,
        f_ops,
        CoreOp.make(CoreOpKind.HLCF_COMPTIME_IF),
        [le_one],
        [TypeId(1)],
        [base_reg, rec_reg],
    )
    f_ops.append(_emit_return_id(m, blk, m.get_op_result(if_op)))
    _set_block_ops(m, blk, f_ops)

    var interp = CoreInterpreter(InterpConfig())
    var r5 = interp.eval_module_decl(m, fact[0], [ComptimeValue.int_val(5)])
    assert_true(
        r5.is_known(),
        String("r5 not known: status=", r5.status, " reason=", r5.reason, " val=", r5.value),
    )
    assert_equal(r5.value.as_int(), 120)

    # Tight recursion depth limit emits E_FUEL_EXHAUSTED.
    var shallow = CoreInterpreter(
        InterpConfig(fuel=FuelConfig(max_steps=10_000, max_depth=3, max_bytes=1024 * 1024))
    )
    var rd = shallow.eval_module_decl(m, fact[0], [ComptimeValue.int_val(6)])
    assert_true(
        rd.is_indeterminate(),
        String("rd not indet: status=", rd.status, " reason=", rd.reason),
    )
    assert_true(
        rd.reason == IndeterminateReason.FUEL_EXHAUSTED,
        String("rd wrong reason: ", rd.reason),
    )
    assert_equal(rd.diagnostics[0].code, "E_FUEL_EXHAUSTED")


def test_struct_getattr_setattr_and_tuple_loop() raises:
    var m = CoreModule()

    # 1. Allocate a struct via eval_module_decl arg, mutate field via setattr, read via getattr.
    var st_fn = _make_fn_decl(m, "test_struct_ref")
    var sblk = m.new_block(st_fn[1])
    var arg_s = m.add_block_arg(sblk, TypeId(10))
    var ptr = m.get_op_result(
        m.add_op(sblk, CoreOp.make(CoreOpKind.LIT_ALLOCA), [arg_s], [TypeId(9)], List[RegionId]())
    )
    var val99 = _emit_const_int(m, sblk, 99)
    _ = m.add_op(
        sblk,
        CoreOp.make(CoreOpKind.LIT_SETATTR, name_sym=m.intern_str("y")),
        [ptr, val99],
        [TypeId(10)],
        List[RegionId](),
    )
    var got_y = m.get_op_result(
        m.add_op(
            sblk,
            CoreOp.make(CoreOpKind.LIT_GETATTR, name_sym=m.intern_str("y")),
            [ptr],
            [TypeId(1)],
            List[RegionId](),
        )
    )
    _emit_return(m, sblk, got_y)
    # Benign trailing lit.end_fn marker must not trigger UNSUPPORTED_OP.
    _ = m.add_op(
        sblk,
        CoreOp.make(CoreOpKind.UNKNOWN_OP, name_sym=m.intern_str("lit.end_fn")),
        List[ValueId](),
        List[TypeId](),
        List[RegionId](),
    )

    # 2. Pack three ints into a tuple, iterate via hlcf.comptime.for, sum them.
    var tp_fn = _make_fn_decl(m, "test_tuple_for")
    var tblk = m.new_block(tp_fn[1])
    var tops = List[OpId]()
    var a = _emit_const_int_t(m, tblk, tops, 10)
    var b = _emit_const_int_t(m, tblk, tops, 20)
    var c = _emit_const_int_t(m, tblk, tops, 30)
    var z = _emit_const_int_t(m, tblk, tops, 0)
    var tup = m.get_op_result(
        _add_and_track(m, tblk, tops, CoreOp.make(CoreOpKind.KGEN_PACK), [a, b, c], [TypeId(11)], List[RegionId]())
    )
    var ap = m.get_op_result(
        _add_and_track(m, tblk, tops, CoreOp.make(CoreOpKind.LIT_ALLOCA), [z], [TypeId(9)], List[RegionId]())
    )
    var freg = m.new_region()
    var fblk = m.new_block(freg)
    var elem = m.add_block_arg(fblk, TypeId(1))
    var cur = m.get_op_result(
        m.add_op(fblk, CoreOp.make(CoreOpKind.LIT_LOAD), [ap], [TypeId(1)], List[RegionId]())
    )
    var nxt = _emit_pop_bin(m, fblk, CoreOpKind.POP_ADD, "pop.add", cur, elem)
    _ = m.add_op(fblk, CoreOp.make(CoreOpKind.LIT_STORE), [ap, nxt], List[TypeId](), List[RegionId]())
    _ = _add_and_track(m, tblk, tops, CoreOp.make(CoreOpKind.HLCF_COMPTIME_FOR), [tup], List[TypeId](), [freg])
    var total = m.get_op_result(
        _add_and_track(m, tblk, tops, CoreOp.make(CoreOpKind.LIT_LOAD), [ap], [TypeId(1)], List[RegionId]())
    )
    tops.append(_emit_return_id(m, tblk, total))
    _set_block_ops(m, tblk, tops)

    # 3. kgen.is_run_in_comptime_interpreter (dialect UNKNOWN_OP with kgen.* name).
    var kfn = _make_fn_decl(m, "test_is_comptime")
    var kblk = m.new_block(kfn[1])
    var kv = m.get_op_result(
        m.add_op(
            kblk,
            CoreOp.make(
                CoreOpKind.UNKNOWN_OP,
                name_sym=m.intern_str("kgen.is_run_in_comptime_interpreter"),
            ),
            List[ValueId](),
            [TypeId(2)],
            List[RegionId](),
        )
    )
    _emit_return(m, kblk, kv)

    var caller_store = ComptimeValueStore()
    var pt = caller_store.intern_struct(
        ComptimeStructVal(
            type_id=TypeId(10),
            decl_id=DeclId(1),
            type_name="Pair",
            field_names=["x", "y"],
            field_values=[ComptimeValue.int_val(1), ComptimeValue.int_val(2)],
        )
    )
    var interp = CoreInterpreter(InterpConfig())
    var rs = interp.eval_module_decl_with_args(m, st_fn[0], [pt], caller_store)
    assert_true(
        rs.is_known(),
        String("rs not known: status=", rs.status, " reason=", rs.reason, " val=", rs.value),
    )
    assert_equal(rs.value.as_int(), 99)

    var rt = interp.eval_module_decl(m, tp_fn[0])
    assert_true(
        rt.is_known(),
        String("rt not known: status=", rt.status, " reason=", rt.reason, " val=", rt.value),
    )
    assert_equal(rt.value.as_int(), 60)

    var rk = interp.eval_module_decl(m, kfn[0])
    assert_true(
        rk.is_known(),
        String("rk not known: status=", rk.status, " reason=", rk.reason, " val=", rk.value),
    )
    assert_true(rk.value.is_bool() and rk.value.as_bool())


def main() raises:
    var runner = TestRunner("interp_core")
    runner.run("values_and_canonical_hashing", test_values_and_canonical_hashing)
    runner.run("memory_frames_refs_and_byte_budget", test_memory_frames_refs_and_byte_budget)
    runner.run("control_flow_if_for_while_match_assert", test_control_flow_if_for_while_match_assert)
    runner.run("fuel_cancel_and_loop_unroll_warning", test_fuel_cancel_and_loop_unroll_warning)
    runner.run("recursive_calls_and_depth_limit", test_recursive_calls_and_depth_limit)
    runner.run("struct_getattr_setattr_and_tuple_loop", test_struct_getattr_setattr_and_tuple_loop)
    runner.finish()
