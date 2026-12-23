"""Regression tests for M2 caveats resolved in M3a: DIALECT_BUILTIN 3..8, ParamOpCode.rebind, mem_ref_val, and struct_extract vs struct_extract_named."""

from std.collections import ImmSpan, List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalContext, EvalOutcomeKind
from mo_check.eval.stage1_fold import eval_param_expr, is_float_type_id
from mo_check.ir.ids import (
    DeclId,
    FileId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.types import TypeArena, TypeKind
from mo_check.mojoc.dialects import (
    DIALECT_BUILTIN,
    DialectDecoderCache,
    NoopSymbolResolver,
    lower_attr_to_param_expr,
    lower_type_to_type_id,
)
from mo_check.mojoc.mlir_bytecode import MLIRBytecodeFile


def _enc_varint(mut out: List[UInt8], val: UInt64):
    if val < 128:
        out.append(UInt8((val << 1) | 1))
        return
    if val < (UInt64(1) << 14):
        var raw = (val << 2) | 2
        out.append(UInt8(raw & 0xFF))
        out.append(UInt8((raw >> 8) & 0xFF))
        return
    out.append(0)
    for i in range(8):
        out.append(UInt8((val >> UInt64(i * 8)) & 0xFF))


def _enc_flag(mut out: List[UInt8], val: UInt64, flag: Bool):
    _enc_varint(out, (val << 1) | (UInt64(1) if flag else UInt64(0)))


def _cstr(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        out.append(b[i])
    out.append(0)


def _sec(mut out: List[UInt8], sid: UInt8, payload: List[UInt8]):
    out.append(sid)
    _enc_varint(out, UInt64(len(payload)))
    for i in range(len(payload)):
        out.append(payload[i])


def test_dialect_builtin_float_tags_3_to_8_canonical() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = ["builtin", "module"]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, 0, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 1)
    _enc_flag(s1, 0, False)
    _enc_varint(s1, 1)
    _enc_varint(s1, 0)
    _enc_varint(s1, 1)
    _enc_flag(s1, 1, True)
    _sec(stream, 1, s1)

    var type_blobs = List[List[UInt8]]()
    for tag in range(3, 9):
        var b = List[UInt8]()
        _enc_varint(b, UInt64(tag))
        type_blobs.append(b^)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, 0)
    _enc_varint(s3, UInt64(len(type_blobs)))
    for ti in range(len(type_blobs)):
        _enc_varint(s3, 0)
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(type_blobs[ti])), True)
        for j in range(len(type_blobs[ti])):
            s2.append(type_blobs[ti][j])
    _sec(stream, 2, s2)
    _sec(stream, 3, s3)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var resolver = NoopSymbolResolver()

    var expected_names: List[String] = [
        "bf16",
        "f16",
        "f32",
        "f64",
        "f80",
        "f128",
    ]
    for i in range(6):
        var tid = lower_type_to_type_id(
            cache,
            bc,
            i,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
        )
        assert_true(is_float_type_id(types, interner, tid))
        var parsed_tid = types.intern(
            TypeKind.mlir_opaque_type(interner.intern(expected_names[i]))
        )
        assert_equal(tid, parsed_tid)

    for si in range(Int(interner.count())):
        assert_false(interner.resolve(UInt32(si)).startswith("!builtin.tag_"))


def test_rebind_trait_intersection_mem_ref_val_and_struct_extract_0_to_8() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 1, 10)

    # 1. ParamOpCode.rebind onto trait_intersection
    var tr_a = traits.intern_simple(DeclId(10))
    var tr_b = traits.intern_simple(DeclId(11))
    var inter_tid = types.make_trait_intersection([tr_a, tr_b])
    var concrete_tid = types.intern(
        TypeKind.struct_type(DeclId(12), SliceSpan.EMPTY)
    )
    var concrete_eid = exprs.make_type(concrete_tid)
    ctx.assumptions.register_declared_trait(concrete_eid, tr_a)
    ctx.assumptions.register_declared_trait(concrete_eid, tr_b)

    var rebind_eid = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.rebind, exprs.push_args([concrete_eid]), inter_tid
        )
    )
    var reb_ok = eval_param_expr(
        rebind_eid, ctx, types, exprs, origins, traits, diag, sp
    )
    assert_true(reb_ok.kind == EvalOutcomeKind.folded)
    if case .type_val(out_tid) = reb_ok.value:
        assert_equal(out_tid, concrete_tid)
    else:
        assert_true(False)

    # 2. ParamOpCode.rebind onto mem_ref_val + uninit 0xFFFF_FFFF inequality
    var mem_eid = exprs.intern(
        ParamExprNode.value(PValue.mem_ref_val(3, concrete_tid))
    )
    var target_ptr_tid = types.intern(
        TypeKind.pointer_type(concrete_tid, 0, True)
    )
    var reb_mem = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.rebind, exprs.push_args([mem_eid]), target_ptr_tid
        )
    )
    var rm_res = eval_param_expr(
        reb_mem, ctx, types, exprs, origins, traits, diag, sp
    )
    assert_true(rm_res.kind == EvalOutcomeKind.folded)
    if case .mem_ref_val(slot, rt) = rm_res.value:
        assert_equal(slot, UInt32(3))
        assert_equal(rt, target_ptr_tid)
    else:
        assert_true(False)

    var uninit_a = exprs.intern(
        ParamExprNode.value(PValue.mem_ref_val(0xFFFF_FFFF, concrete_tid))
    )
    var id_uninit = exprs.intern(
        ParamExprNode.param_identical(exprs.push_args([uninit_a, mem_eid]))
    )
    var id_res = eval_param_expr(
        id_uninit, ctx, types, exprs, origins, traits, diag, sp
    )
    if case .bool_val(b) = id_res.value:
        assert_false(b)
    else:
        assert_true(False)

    # 3. struct_extract (field index 8) vs struct_extract_named (SYM_VALUE = 8 = "value")
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var fvals = List[ParamExprId]()
    for fi in range(9):
        fvals.append(exprs.make_int(Int64(100 + fi), int_tid))
    var sv_eid = exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(concrete_tid, exprs.push_args(ImmSpan(fvals)))
        )
    )
    var ext_idx8 = exprs.intern(
        ParamExprNode.struct_extract(sv_eid, UInt32(8), int_tid)
    )
    var ext_named_value = exprs.intern(
        ParamExprNode.struct_extract_named(
            sv_eid, StringInterner.SYM_VALUE, int_tid
        )
    )
    # Distinct nodes even though both carry UInt32(8)!
    assert_true(ext_idx8 != ext_named_value)
    var r_idx8 = eval_param_expr(
        ext_idx8, ctx, types, exprs, origins, traits, diag, sp
    )
    assert_true(r_idx8.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = r_idx8.value:
        assert_equal(iv, Int64(108))
    else:
        assert_true(False)
    var r_named = eval_param_expr(
        ext_named_value, ctx, types, exprs, origins, traits, diag, sp
    )
    assert_true(r_named.kind == EvalOutcomeKind.symbolic)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m2_caveats_m3a", filter)
    runner.run(
        "test_dialect_builtin_float_tags_3_to_8_canonical",
        test_dialect_builtin_float_tags_3_to_8_canonical,
    )
    runner.run(
        "test_rebind_trait_intersection_mem_ref_val_and_struct_extract_0_to_8",
        test_rebind_trait_intersection_mem_ref_val_and_struct_extract_0_to_8,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
