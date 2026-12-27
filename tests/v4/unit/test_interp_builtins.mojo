"""Unit tests for `mo_v4.interp.{builtins,symbolic,ffi}`."""

from std.collections import Dict, List

from _harness import TestRunner, assert_equal, assert_false, assert_true

from std.sys import size_of

from mo_v4.base import AnalysisStatus, DeclId, IndeterminateReason, SymId
from mo_v4.core_ir import CoreOpKind, ParamExprId, ParamExprStore, ParamOpKind
from mo_v4.interp.builtins import (
    DTYPE_CODE_BFLOAT16,
    DTYPE_CODE_BOOL,
    DTYPE_CODE_FLOAT16,
    DTYPE_CODE_FLOAT32,
    DTYPE_CODE_FLOAT4_E2M1FN,
    DTYPE_CODE_FLOAT64,
    DTYPE_CODE_FLOAT6_E2M3FN,
    DTYPE_CODE_FLOAT8_E4M3FN,
    DTYPE_CODE_INDEX,
    DTYPE_CODE_INT128,
    DTYPE_CODE_INT256,
    DTYPE_CODE_INT32,
    DTYPE_CODE_INT64,
    DTYPE_CODE_INT8,
    DTYPE_CODE_UINDEX,
    DTYPE_CODE_UINT1,
    DTYPE_CODE_UINT128,
    DTYPE_CODE_UINT2,
    DTYPE_CODE_UINT256,
    DTYPE_CODE_UINT32,
    DTYPE_CODE_UINT4,
    DTYPE_CODE_UINT64,
    DTYPE_CODE_UINT8,
    E_COMPTIME_ARITY_ERROR,
    E_COMPTIME_CAST_ERROR,
    E_COMPTIME_DIV_BY_ZERO,
    E_COMPTIME_INDEX_ERROR,
    E_COMPTIME_OVERFLOW,
    E_COMPTIME_SHIFT_OUT_OF_RANGE,
    E_COMPTIME_TYPE_ERROR,
    E_COMPTIME_UNDEFINED_DEFINE,
    checked_add_i64,
    checked_mul_i64,
    checked_sub_i64,
    dtype_alignof,
    dtype_bitwidthof,
    dtype_sizeof,
    eval_array_create,
    eval_array_get,
    eval_array_repeat,
    eval_array_replace,
    eval_builtin_op,
    eval_fma,
    eval_simd_reduce,
    eval_simd_shuffle,
    eval_simd_splat,
)
from mo_v4.interp.eval import InterpConfig
from mo_v4.interp.ffi import (
    ComptimeFFIAllowlist,
    ComptimeFFIPolicy,
    E_COMPTIME_FFI_DISABLED,
    E_COMPTIME_FFI_NOT_ALLOWED,
    E_COMPTIME_FFI_UNSUPPORTED,
    dispatch_comptime_ffi,
)
from mo_v4.interp.symbolic import (
    eval_param_expr,
    fold_binary_symbolic,
    fold_binary_symbolic_expr,
    param_expr_to_value,
    partial_eval_param_expr,
)
from mo_v4.interp.value import (
    ComptimeStructVal,
    ComptimeValue,
    ComptimeValueKind,
    ComptimeValueStore,
)


def _call_builtin(
    op_name: String,
    op_kind: CoreOpKind,
    args: List[ComptimeValue],
    mut store: ComptimeValueStore,
    triple: String = "x86_64-unknown-linux-gnu",
    defines: Dict[String, String] = Dict[String, String](),
) -> Tuple[Bool, AnalysisStatus, IndeterminateReason, ComptimeValue, String]:
    var r = eval_builtin_op(op_name, op_kind, args, store, triple, defines)
    return (r.handled, r.status, r.reason, r.value, r.diag_code)


def test_arithmetic_and_bitwise_edge_cases() raises:
    var store = ComptimeValueStore()

    # Basic signed arithmetic and CoreOpKind fallback with empty op_name.
    var a1 = List[ComptimeValue]()
    a1.append(ComptimeValue.int_val(17, 64))
    a1.append(ComptimeValue.int_val(5, 64))
    var r_add = _call_builtin("", CoreOpKind.POP_ADD, a1, store)
    assert_true(r_add[0])
    assert_equal(r_add[1], AnalysisStatus.KNOWN)
    assert_equal(r_add[3].as_int(), Int64(22))

    var r_sub = _call_builtin("pop.sub", CoreOpKind.UNKNOWN_OP, a1, store)
    assert_equal(r_sub[3].as_int(), Int64(12))
    var r_mul = _call_builtin("pop.mul", CoreOpKind.UNKNOWN_OP, a1, store)
    assert_equal(r_mul[3].as_int(), Int64(85))
    var r_div = _call_builtin("pop.div", CoreOpKind.UNKNOWN_OP, a1, store)
    assert_equal(r_div[3].as_int(), Int64(3))
    var r_rem = _call_builtin("pop.rem", CoreOpKind.UNKNOWN_OP, a1, store)
    assert_equal(r_rem[3].as_int(), Int64(2))

    # Floor division on negative operand.
    var a_fdiv = List[ComptimeValue]()
    a_fdiv.append(ComptimeValue.int_val(-7, 64))
    a_fdiv.append(ComptimeValue.int_val(2, 64))
    var r_fdiv = _call_builtin("pop.floordiv", CoreOpKind.UNKNOWN_OP, a_fdiv, store)
    assert_equal(r_fdiv[1], AnalysisStatus.KNOWN)
    assert_equal(r_fdiv[3].as_int(), Int64(-4))

    # Narrow-width two's-complement wrapping.
    var a_i8 = List[ComptimeValue]()
    a_i8.append(ComptimeValue.int_val(127, 8))
    a_i8.append(ComptimeValue.int_val(1, 8))
    var r_i8 = _call_builtin("pop.add", CoreOpKind.POP_ADD, a_i8, store)
    assert_equal(r_i8[3].as_int(), Int64(-128))

    var a_u8 = List[ComptimeValue]()
    a_u8.append(ComptimeValue.uint_val(255, 8))
    a_u8.append(ComptimeValue.uint_val(1, 8))
    var r_u8 = _call_builtin("pop.add", CoreOpKind.POP_ADD, a_u8, store)
    assert_equal(r_u8[3].as_uint(), UInt64(0))

    # Bitwise / unary ops.
    var a_bw = List[ComptimeValue]()
    a_bw.append(ComptimeValue.uint_val(0b1100, 8))
    a_bw.append(ComptimeValue.uint_val(0b1010, 8))
    assert_equal(_call_builtin("pop.and", CoreOpKind.UNKNOWN_OP, a_bw, store)[3].as_uint(), UInt64(0b1000))
    assert_equal(_call_builtin("pop.or", CoreOpKind.UNKNOWN_OP, a_bw, store)[3].as_uint(), UInt64(0b1110))
    assert_equal(_call_builtin("pop.xor", CoreOpKind.UNKNOWN_OP, a_bw, store)[3].as_uint(), UInt64(0b0110))
    assert_equal(_call_builtin("pop.simd.and", CoreOpKind.UNKNOWN_OP, a_bw, store)[3].as_uint(), UInt64(0b1000))

    var a_sh = List[ComptimeValue]()
    a_sh.append(ComptimeValue.int_val(3, 64))
    a_sh.append(ComptimeValue.int_val(4, 64))
    assert_equal(_call_builtin("pop.shl", CoreOpKind.UNKNOWN_OP, a_sh, store)[3].as_int(), Int64(48))
    assert_equal(_call_builtin("pop.shr", CoreOpKind.UNKNOWN_OP, a_sh, store)[3].as_int(), Int64(0))

    var a_neg = List[ComptimeValue]()
    a_neg.append(ComptimeValue.int_val(42, 64))
    assert_equal(_call_builtin("pop.neg", CoreOpKind.UNKNOWN_OP, a_neg, store)[3].as_int(), Int64(-42))
    assert_equal(_call_builtin("not", CoreOpKind.UNKNOWN_OP, a_neg, store)[3].as_int(), Int64(~42))

    var a_not_bool = List[ComptimeValue]()
    a_not_bool.append(ComptimeValue.bool_val(True))
    assert_false(_call_builtin("not", CoreOpKind.UNKNOWN_OP, a_not_bool, store)[3].as_bool())

    # Division / remainder by zero -> FAILED + E_COMPTIME_DIV_BY_ZERO.
    var a_div0 = List[ComptimeValue]()
    a_div0.append(ComptimeValue.int_val(10, 64))
    a_div0.append(ComptimeValue.int_val(0, 64))
    var r_div0 = _call_builtin("pop.div", CoreOpKind.POP_DIV, a_div0, store)
    assert_equal(r_div0[1], AnalysisStatus.FAILED)
    assert_equal(r_div0[4], String(E_COMPTIME_DIV_BY_ZERO))

    var r_rem0 = _call_builtin("pop.rem", CoreOpKind.POP_REM, a_div0, store)
    assert_equal(r_rem0[1], AnalysisStatus.FAILED)
    assert_equal(r_rem0[4], String(E_COMPTIME_DIV_BY_ZERO))

    # Signed overflow edges.
    var a_ov = List[ComptimeValue]()
    a_ov.append(ComptimeValue.int_val(Int64.min, 64))
    a_ov.append(ComptimeValue.int_val(-1, 64))
    var r_div_ov = _call_builtin("pop.div", CoreOpKind.POP_DIV, a_ov, store)
    assert_equal(r_div_ov[1], AnalysisStatus.FAILED)
    assert_equal(r_div_ov[4], String(E_COMPTIME_OVERFLOW))
    var r_rem_ov = _call_builtin("pop.rem", CoreOpKind.POP_REM, a_ov, store)
    assert_equal(r_rem_ov[1], AnalysisStatus.FAILED)
    assert_equal(r_rem_ov[4], String(E_COMPTIME_OVERFLOW))

    var a_mnw = List[ComptimeValue]()
    a_mnw.append(ComptimeValue.int_val(Int64.max, 64))
    a_mnw.append(ComptimeValue.int_val(2, 64))
    var r_mnw = _call_builtin("kgen.param.expr<mul_no_wrap>", CoreOpKind.UNKNOWN_OP, a_mnw, store)
    assert_equal(r_mnw[1], AnalysisStatus.FAILED)
    assert_equal(r_mnw[4], String(E_COMPTIME_OVERFLOW))

    var a_abs_min = List[ComptimeValue]()
    a_abs_min.append(ComptimeValue.int_val(Int64.min, 64))
    var r_abs_min = _call_builtin("pop.abs", CoreOpKind.UNKNOWN_OP, a_abs_min, store)
    assert_equal(r_abs_min[1], AnalysisStatus.FAILED)
    assert_equal(r_abs_min[4], String(E_COMPTIME_OVERFLOW))

    assert_true(checked_add_i64(Int64.max, 1) is None)
    assert_true(checked_sub_i64(Int64.min, 1) is None)
    assert_true(checked_mul_i64(Int64.max, 2) is None)
    assert_equal(checked_add_i64(10, 20).value(), Int64(30))

    # Shift out of range.
    var a_sh_oob = List[ComptimeValue]()
    a_sh_oob.append(ComptimeValue.int_val(1, 64))
    a_sh_oob.append(ComptimeValue.int_val(64, 64))
    var r_sh_oob = _call_builtin("pop.shl", CoreOpKind.UNKNOWN_OP, a_sh_oob, store)
    assert_equal(r_sh_oob[1], AnalysisStatus.FAILED)
    assert_equal(r_sh_oob[4], String(E_COMPTIME_SHIFT_OUT_OF_RANGE))


def test_comparisons_and_casts() raises:
    var store = ComptimeValueStore()

    var ci = List[ComptimeValue]()
    ci.append(ComptimeValue.int_val(-3, 64))
    ci.append(ComptimeValue.int_val(4, 64))
    assert_true(_call_builtin("lt", CoreOpKind.UNKNOWN_OP, ci, store)[3].as_bool())
    assert_true(_call_builtin("le", CoreOpKind.UNKNOWN_OP, ci, store)[3].as_bool())
    assert_false(_call_builtin("gt", CoreOpKind.UNKNOWN_OP, ci, store)[3].as_bool())
    assert_false(_call_builtin("ge", CoreOpKind.UNKNOWN_OP, ci, store)[3].as_bool())
    assert_false(_call_builtin("eq", CoreOpKind.UNKNOWN_OP, ci, store)[3].as_bool())
    assert_true(_call_builtin("ne", CoreOpKind.UNKNOWN_OP, ci, store)[3].as_bool())

    # pop.cmp with integer KGEN_CmpPredicate code (2 == lt).
    var cmp_code = List[ComptimeValue]()
    cmp_code.append(ComptimeValue.int_val(2, 32))
    cmp_code.append(ComptimeValue.int_val(-3, 64))
    cmp_code.append(ComptimeValue.int_val(4, 64))
    assert_true(_call_builtin("pop.cmp", CoreOpKind.POP_CMP, cmp_code, store)[3].as_bool())

    # Float NaN comparison semantics.
    var z = List[ComptimeValue]()
    z.append(ComptimeValue.float_val(0.0, 64))
    z.append(ComptimeValue.float_val(0.0, 64))
    var nan_val = _call_builtin("pop.div", CoreOpKind.POP_DIV, z, store)[3]
    var c_nan = List[ComptimeValue]()
    c_nan.append(nan_val)
    c_nan.append(nan_val)
    assert_false(_call_builtin("eq", CoreOpKind.UNKNOWN_OP, c_nan, store)[3].as_bool())
    assert_true(_call_builtin("ne", CoreOpKind.UNKNOWN_OP, c_nan, store)[3].as_bool())
    assert_false(_call_builtin("lt", CoreOpKind.UNKNOWN_OP, c_nan, store)[3].as_bool())

    # trunc / zext / sext
    var t_args = List[ComptimeValue]()
    t_args.append(ComptimeValue.uint_val(0x1FF, 32))
    t_args.append(ComptimeValue.int_val(8, 32))
    var r_trunc = _call_builtin("trunc", CoreOpKind.UNKNOWN_OP, t_args, store)
    assert_equal(r_trunc[1], AnalysisStatus.KNOWN)
    assert_equal(r_trunc[3].as_uint(), UInt64(0xFF))
    assert_equal(r_trunc[3].bitwidth, UInt16(8))

    var z_args = List[ComptimeValue]()
    z_args.append(ComptimeValue.uint_val(0xFF, 8))
    z_args.append(ComptimeValue.int_val(32, 32))
    var r_zext = _call_builtin("zext", CoreOpKind.UNKNOWN_OP, z_args, store)
    assert_equal(r_zext[3].kind, ComptimeValueKind.UINT)
    assert_equal(r_zext[3].as_uint(), UInt64(255))

    var s_args = List[ComptimeValue]()
    s_args.append(ComptimeValue.int_val(-1, 8))
    s_args.append(ComptimeValue.int_val(64, 32))
    var r_sext = _call_builtin("sext", CoreOpKind.UNKNOWN_OP, s_args, store)
    assert_equal(r_sext[3].kind, ComptimeValueKind.INT)
    assert_equal(r_sext[3].as_int(), Int64(-1))

    # bitcast Float32(1.0) -> UInt32 == 0x3F80_0000
    var bc_args = List[ComptimeValue]()
    bc_args.append(ComptimeValue.float_val(1.0, 32))
    bc_args.append(ComptimeValue.dtype_val(DTYPE_CODE_UINT32))
    var r_bc = _call_builtin("pop.bitcast", CoreOpKind.POP_BITCAST, bc_args, store)
    assert_equal(r_bc[1], AnalysisStatus.KNOWN)
    assert_equal(r_bc[3].as_uint(), UInt64(0x3F80_0000))

    # bitcast width mismatch rejected.
    var bc_bad = List[ComptimeValue]()
    bc_bad.append(ComptimeValue.float_val(1.0, 32))
    bc_bad.append(ComptimeValue.dtype_val(DTYPE_CODE_UINT64))
    var r_bc_bad = _call_builtin("pop.bitcast", CoreOpKind.POP_BITCAST, bc_bad, store)
    assert_equal(r_bc_bad[1], AnalysisStatus.FAILED)
    assert_equal(r_bc_bad[4], String(E_COMPTIME_CAST_ERROR))

    # fptosi / sitofp + NaN & overflow edges.
    var fp_args = List[ComptimeValue]()
    fp_args.append(ComptimeValue.float_val(3.9, 64))
    fp_args.append(ComptimeValue.dtype_val(DTYPE_CODE_INT32))
    assert_equal(_call_builtin("fptosi", CoreOpKind.UNKNOWN_OP, fp_args, store)[3].as_int(), Int64(3))

    var fp_nan = List[ComptimeValue]()
    fp_nan.append(nan_val)
    fp_nan.append(ComptimeValue.dtype_val(DTYPE_CODE_INT64))
    assert_equal(_call_builtin("fptosi", CoreOpKind.UNKNOWN_OP, fp_nan, store)[1], AnalysisStatus.FAILED)

    var fp_ov = List[ComptimeValue]()
    fp_ov.append(ComptimeValue.float_val(1e30, 64))
    fp_ov.append(ComptimeValue.dtype_val(DTYPE_CODE_INT64))
    var r_fp_ov = _call_builtin("fptosi", CoreOpKind.UNKNOWN_OP, fp_ov, store)
    assert_equal(r_fp_ov[1], AnalysisStatus.FAILED)
    assert_equal(r_fp_ov[4], String(E_COMPTIME_OVERFLOW))

    var si_args = List[ComptimeValue]()
    si_args.append(ComptimeValue.int_val(-42, 64))
    si_args.append(ComptimeValue.dtype_val(DTYPE_CODE_FLOAT64))
    var r_si = _call_builtin("sitofp", CoreOpKind.UNKNOWN_OP, si_args, store)
    assert_equal(r_si[1], AnalysisStatus.KNOWN)
    assert_true(r_si[3].as_float() == -42.0)


def test_dtype_ui8_primitives_and_no_stdlib_shortcuts() raises:
    var store = ComptimeValueStore()

    var to_args = List[ComptimeValue]()
    to_args.append(ComptimeValue.dtype_val(DTYPE_CODE_FLOAT32))
    var r_to = _call_builtin("pop.dtype.to_ui8", CoreOpKind.UNKNOWN_OP, to_args, store)
    assert_true(r_to[0])
    assert_equal(r_to[1], AnalysisStatus.KNOWN)
    assert_equal(r_to[3].kind, ComptimeValueKind.UINT)
    assert_equal(r_to[3].as_uint(), DTYPE_CODE_FLOAT32)

    var from_args = List[ComptimeValue]()
    from_args.append(ComptimeValue.uint_val(DTYPE_CODE_INT64, 8))
    var r_from = _call_builtin("pop.dtype.from_ui8", CoreOpKind.UNKNOWN_OP, from_args, store)
    assert_equal(r_from[3].kind, ComptimeValueKind.DTYPE)
    assert_equal(r_from[3].as_dtype_code(), DTYPE_CODE_INT64)

    var bad_from = List[ComptimeValue]()
    bad_from.append(ComptimeValue.int_val(256, 32))
    var r_bad = _call_builtin("pop.dtype.from_ui8", CoreOpKind.UNKNOWN_OP, bad_from, store)
    assert_equal(r_bad[1], AnalysisStatus.FAILED)
    assert_equal(r_bad[4], String(E_COMPTIME_CAST_ERROR))

    # Zero hardcoded stdlib predicate shortcuts.
    var dt_arg = List[ComptimeValue]()
    dt_arg.append(ComptimeValue.dtype_val(DTYPE_CODE_INT32))
    assert_false(_call_builtin("DType.is_integral", CoreOpKind.UNKNOWN_OP, dt_arg, store)[0])
    assert_false(_call_builtin("is_integral", CoreOpKind.UNKNOWN_OP, dt_arg, store)[0])
    assert_false(_call_builtin("is_floating_point", CoreOpKind.UNKNOWN_OP, dt_arg, store)[0])


def test_layout_across_targets() raises:
    var store = ComptimeValueStore()

    var triples = List[String]()
    triples.append(String("x86_64-unknown-linux-gnu"))
    triples.append(String("arm64-apple-darwin"))
    triples.append(String("nvptx64-nvidia-cuda"))
    triples.append(String("amdgcn-amd-amdhsa"))

    for i in range(len(triples)):
        var t = triples[i]
        assert_equal(dtype_sizeof(DTYPE_CODE_BOOL, t), UInt64(1))
        assert_equal(dtype_bitwidthof(DTYPE_CODE_BOOL, t), UInt64(8))
        assert_equal(dtype_sizeof(DTYPE_CODE_INDEX, t), UInt64(8))
        assert_equal(dtype_alignof(DTYPE_CODE_INDEX, t), UInt64(8))
        assert_equal(dtype_sizeof(DTYPE_CODE_UINDEX, t), UInt64(8))
        assert_equal(dtype_sizeof(DTYPE_CODE_INT8, t), UInt64(1))
        assert_equal(dtype_sizeof(DTYPE_CODE_FLOAT32, t), UInt64(4))
        assert_equal(dtype_sizeof(DTYPE_CODE_FLOAT64, t), UInt64(8))
        assert_equal(dtype_alignof(DTYPE_CODE_FLOAT64, t), UInt64(8))
        assert_equal(dtype_sizeof(DTYPE_CODE_INT128, t), UInt64(16))
        assert_equal(dtype_alignof(DTYPE_CODE_INT128, t), UInt64(16))
        assert_equal(dtype_sizeof(DTYPE_CODE_INT256, t), UInt64(32))
        assert_equal(dtype_alignof(DTYPE_CODE_INT256, t), UInt64(32))

    # 32-bit target verifies target-dependent pointer/index/alignment rules.
    var t32 = String("i386-unknown-linux-gnu")
    assert_equal(dtype_sizeof(DTYPE_CODE_INDEX, t32), UInt64(4))
    assert_equal(dtype_alignof(DTYPE_CODE_INT64, t32), UInt64(4))
    assert_equal(dtype_bitwidthof(DTYPE_CODE_INDEX, t32), UInt64(32))

    # Padded struct layout: {Int8, Int64} -> sizeof 16, alignof 8, bitwidthof 128.
    var fnames = List[String]()
    fnames.append(String("a"))
    fnames.append(String("b"))
    var fvals = List[ComptimeValue]()
    fvals.append(ComptimeValue.int_val(1, 8))
    fvals.append(ComptimeValue.int_val(2, 64))
    var sv = store.intern_struct(ComptimeStructVal(type_name="Pair", field_names=fnames, field_values=fvals))
    var sz_args = List[ComptimeValue]()
    sz_args.append(sv)
    assert_equal(_call_builtin("sizeof", CoreOpKind.UNKNOWN_OP, sz_args, store)[3].as_int(), Int64(16))
    assert_equal(_call_builtin("alignof", CoreOpKind.UNKNOWN_OP, sz_args, store)[3].as_int(), Int64(8))
    assert_equal(_call_builtin("bitwidthof", CoreOpKind.UNKNOWN_OP, sz_args, store)[3].as_int(), Int64(128))


def test_target_and_define_queries() raises:
    var store = ComptimeValueStore()
    var empty = List[ComptimeValue]()

    var r_os = _call_builtin("target_os", CoreOpKind.UNKNOWN_OP, empty, store, "x86_64-unknown-linux-gnu")
    assert_equal(store.get_string(r_os[3]), String("linux"))
    var r_arch = _call_builtin("target_arch", CoreOpKind.UNKNOWN_OP, empty, store, "x86_64-unknown-linux-gnu")
    assert_equal(store.get_string(r_arch[3]), String("x86_64"))
    assert_false(_call_builtin("is_gpu", CoreOpKind.UNKNOWN_OP, empty, store, "x86_64-unknown-linux-gnu")[3].as_bool())
    assert_false(_call_builtin("is_apple_silicon", CoreOpKind.UNKNOWN_OP, empty, store, "x86_64-unknown-linux-gnu")[3].as_bool())

    assert_true(_call_builtin("is_apple_silicon", CoreOpKind.UNKNOWN_OP, empty, store, "arm64-apple-darwin")[3].as_bool())
    assert_equal(
        store.get_string(_call_builtin("target_os", CoreOpKind.UNKNOWN_OP, empty, store, "arm64-apple-darwin")[3]),
        String("darwin"),
    )
    assert_true(_call_builtin("is_gpu", CoreOpKind.UNKNOWN_OP, empty, store, "nvptx64-nvidia-cuda")[3].as_bool())
    assert_true(_call_builtin("is_nvidia_gpu", CoreOpKind.UNKNOWN_OP, empty, store, "nvptx64-nvidia-cuda")[3].as_bool())
    assert_false(_call_builtin("is_amd_gpu", CoreOpKind.UNKNOWN_OP, empty, store, "nvptx64-nvidia-cuda")[3].as_bool())
    assert_true(_call_builtin("is_gpu", CoreOpKind.UNKNOWN_OP, empty, store, "amdgcn-amd-amdhsa")[3].as_bool())
    assert_true(_call_builtin("is_amd_gpu", CoreOpKind.UNKNOWN_OP, empty, store, "amdgcn-amd-amdhsa")[3].as_bool())
    assert_true(_call_builtin("is_amd_gpu", CoreOpKind.UNKNOWN_OP, empty, store, "amdgpu-amd-amdhsa")[3].as_bool())
    assert_true(_call_builtin("kgen.is_run_in_comptime_interpreter", CoreOpKind.UNKNOWN_OP, empty, store)[3].as_bool())

    # -D define queries.
    var defs = Dict[String, String]()
    defs[String("TILE")] = String("64")
    var k_present = List[ComptimeValue]()
    k_present.append(store.intern_string(String("TILE")))
    assert_true(_call_builtin("has_define", CoreOpKind.UNKNOWN_OP, k_present, store, "x86_64-unknown-linux-gnu", defs)[3].as_bool())
    var r_get = _call_builtin("get_define", CoreOpKind.UNKNOWN_OP, k_present, store, "x86_64-unknown-linux-gnu", defs)
    assert_equal(r_get[1], AnalysisStatus.KNOWN)
    assert_equal(store.get_string(r_get[3]), String("64"))

    var k_missing = List[ComptimeValue]()
    k_missing.append(store.intern_string(String("MISSING")))
    assert_false(_call_builtin("has_define", CoreOpKind.UNKNOWN_OP, k_missing, store, "x86_64-unknown-linux-gnu", defs)[3].as_bool())
    var r_miss = _call_builtin("get_define", CoreOpKind.UNKNOWN_OP, k_missing, store, "x86_64-unknown-linux-gnu", defs)
    assert_equal(r_miss[1], AnalysisStatus.FAILED)
    assert_equal(r_miss[4], String(E_COMPTIME_UNDEFINED_DEFINE))


def test_symbolic_param_expr_partial_evaluation() raises:
    var exprs = ParamExprStore()
    var vals = ComptimeValueStore()

    # Concrete literal conversion.
    var c10 = exprs.int_const(10)
    assert_equal(param_expr_to_value(exprs, c10, vals).as_int(), Int64(10))

    # Unbound PARAM_REF -> Indeterminate(SYMBOLIC_PARAM).
    var x = exprs.param_ref(DeclId(1), SymId(1))
    var v_x = param_expr_to_value(exprs, x, vals)
    assert_true(v_x.is_indeterminate())
    assert_equal(v_x.as_reason(), IndeterminateReason.SYMBOLIC_PARAM)

    # SOP algebraic folding eliminates symbols: x - x -> 0, x == x -> True.
    var sym_x = ComptimeValue.symbolic_val(x)
    var f_sub = fold_binary_symbolic(ParamOpKind.SUB, sym_x, sym_x, exprs, vals)
    assert_true(f_sub.is_concrete())
    assert_equal(f_sub.as_int(), Int64(0))

    var f_eq = fold_binary_symbolic(ParamOpKind.EQ, sym_x, sym_x, exprs, vals)
    assert_true(f_eq.is_concrete())
    assert_true(f_eq.as_bool())

    # Undecided symbolic op -> Indeterminate(SYMBOLIC_PARAM).
    var f_add = fold_binary_symbolic(
        ParamOpKind.ADD, sym_x, ComptimeValue.int_val(1), exprs, vals
    )
    assert_true(f_add.is_indeterminate())
    assert_equal(f_add.as_reason(), IndeterminateReason.SYMBOLIC_PARAM)

    # Multi-step SOP via fold_binary_symbolic_expr: (x + 1) - x -> 1.
    var x_plus_1 = fold_binary_symbolic_expr(
        ParamOpKind.ADD, sym_x, ComptimeValue.int_val(1), exprs, vals
    )
    var back_to_1 = fold_binary_symbolic(
        ParamOpKind.SUB, ComptimeValue.symbolic_val(x_plus_1), sym_x, exprs, vals
    )
    assert_true(back_to_1.is_concrete())
    assert_equal(back_to_1.as_int(), Int64(1))

    # Boolean absorbing identity with indeterminate operand: Indet && False -> False.
    var indet = ComptimeValue.indeterminate(IndeterminateReason.SYMBOLIC_PARAM)
    var f_and = fold_binary_symbolic(
        ParamOpKind.LOG_AND, indet, ComptimeValue.bool_val(False), exprs, vals
    )
    assert_true(f_and.is_concrete())
    assert_false(f_and.as_bool())

    # De Bruijn evaluation with env.
    var d0 = exprs.debruijn(0, 0)
    var d1 = exprs.debruijn(0, 1)
    var d0_plus_3 = exprs.binary(ParamOpKind.ADD, d0, exprs.int_const(3))
    var env = List[ComptimeValue]()
    env.append(ComptimeValue.int_val(5))
    var eval_ok = eval_param_expr(exprs, d0_plus_3, env, vals)
    assert_true(eval_ok.is_concrete())
    assert_equal(eval_ok.as_int(), Int64(8))

    var d0_plus_d1 = exprs.binary(ParamOpKind.ADD, d0, d1)
    var eval_indet = eval_param_expr(exprs, d0_plus_d1, env, vals)
    assert_true(eval_indet.is_indeterminate())
    assert_equal(eval_indet.as_reason(), IndeterminateReason.SYMBOLIC_PARAM)

    # partial_eval_param_expr folds fully when bound and keeps partial DAG otherwise.
    var binds = List[ParamExprId]()
    binds.append(exprs.int_const(5))
    var p_done = partial_eval_param_expr(exprs, d0_plus_3, binds)
    assert_true(exprs.get(p_done).is_concrete())
    assert_equal(exprs.get(p_done).as_int(), Int64(8))

    var p_part = partial_eval_param_expr(exprs, d0_plus_d1, binds)
    assert_false(exprs.get(p_part).is_concrete())
    assert_true(param_expr_to_value(exprs, p_part, vals).is_indeterminate())


def test_ffi_policy_isolation() raises:
    var store = ComptimeValueStore()
    var args = List[ComptimeValue]()
    args.append(ComptimeValue.int_val(1))

    # DISABLED_LSP blocks even when allowlist permits everything.
    var wide = ComptimeFFIAllowlist(allow_all_when_enabled=True)
    var r_lsp = dispatch_comptime_ffi(
        ComptimeFFIPolicy.DISABLED_LSP, wide, String("system"), args, store
    )
    assert_true(r_lsp.is_denied())
    assert_equal(r_lsp.status, AnalysisStatus.FAILED)
    assert_equal(r_lsp.diag_code, String(E_COMPTIME_FFI_DISABLED))
    assert_true(r_lsp.value.is_indeterminate())

    # Default policy is DISABLED_LSP.
    var def_pol = ComptimeFFIPolicy()
    assert_equal(def_pol, ComptimeFFIPolicy.DISABLED_LSP)

    # DISABLED_CLI blocks calls.
    var r_cli_off = dispatch_comptime_ffi(
        ComptimeFFIPolicy.DISABLED_CLI, wide, String("getenv"), args, store
    )
    assert_true(r_cli_off.is_denied())
    assert_equal(r_cli_off.diag_code, String(E_COMPTIME_FFI_DISABLED))

    # ALLOW_CLI with empty allowlist denies unapproved symbols.
    var empty_list = ComptimeFFIAllowlist()
    var r_unlisted = dispatch_comptime_ffi(
        ComptimeFFIPolicy.ALLOW_CLI, empty_list, String("dlopen"), args, store
    )
    assert_true(r_unlisted.is_denied())
    assert_equal(r_unlisted.diag_code, String(E_COMPTIME_FFI_NOT_ALLOWED))

    # ALLOW_CLI with allowlisted symbol passes policy gate cleanly (no native call).
    var al = ComptimeFFIAllowlist()
    al.allow(String("custom_pure_stub"))
    al.allow(String("custom_pure_stub"))
    assert_equal(len(al), 1)
    var r_allowed = dispatch_comptime_ffi(
        ComptimeFFIPolicy.ALLOW_CLI, al, String("custom_pure_stub"), args, store
    )
    assert_true(r_allowed.is_indeterminate())
    assert_equal(r_allowed.reason, IndeterminateReason.UNSUPPORTED_OP)
    assert_equal(r_allowed.diag_code, String(E_COMPTIME_FFI_UNSUPPORTED))


def test_rounding_fma_and_param_expr_ops() raises:
    var store = ComptimeValueStore()

    # Round-half-to-even + ceil/floor/1-arg trunc.
    var p25 = List[ComptimeValue]([ComptimeValue.float_val(2.5, 64)])
    var p35 = List[ComptimeValue]([ComptimeValue.float_val(3.5, 64)])
    var m25 = List[ComptimeValue]([ComptimeValue.float_val(-2.5, 64)])
    var m35 = List[ComptimeValue]([ComptimeValue.float_val(-3.5, 64)])
    assert_true(_call_builtin("pop.round", CoreOpKind.POP_GENERIC, p25, store)[3].as_float() == 2.0)
    assert_true(_call_builtin("pop.round", CoreOpKind.POP_GENERIC, p35, store)[3].as_float() == 4.0)
    assert_true(_call_builtin("pop.round", CoreOpKind.POP_GENERIC, m25, store)[3].as_float() == -2.0)
    assert_true(_call_builtin("pop.round", CoreOpKind.POP_GENERIC, m35, store)[3].as_float() == -4.0)
    assert_true(_call_builtin("pop.ceil", CoreOpKind.POP_GENERIC, m25, store)[3].as_float() == -2.0)
    assert_true(_call_builtin("pop.ceil", CoreOpKind.POP_GENERIC, p25, store)[3].as_float() == 3.0)
    assert_true(_call_builtin("pop.floor", CoreOpKind.POP_GENERIC, m25, store)[3].as_float() == -3.0)
    assert_true(_call_builtin("pop.floor", CoreOpKind.POP_GENERIC, p25, store)[3].as_float() == 2.0)
    assert_true(_call_builtin("pop.trunc", CoreOpKind.POP_GENERIC, m25, store)[3].as_float() == -2.0)
    assert_true(_call_builtin("pop.trunc", CoreOpKind.POP_GENERIC, p25, store)[3].as_float() == 2.0)

    # NaN / Inf preservation.
    var z0 = List[ComptimeValue]([ComptimeValue.float_val(0.0, 64), ComptimeValue.float_val(0.0, 64)])
    var nan_v = _call_builtin("pop.div", CoreOpKind.POP_DIV, z0, store)[3]
    var nan_r = _call_builtin("pop.floor", CoreOpKind.POP_GENERIC, [nan_v], store)[3].as_float()
    assert_true(nan_r != nan_r)

    var one_z = List[ComptimeValue]([ComptimeValue.float_val(1.0, 64), ComptimeValue.float_val(0.0, 64)])
    var inf_v = _call_builtin("pop.div", CoreOpKind.POP_DIV, one_z, store)[3]
    assert_true(_call_builtin("pop.ceil", CoreOpKind.POP_GENERIC, [inf_v], store)[3].as_float() == inf_v.as_float())

    # Integer/bool passthrough per POPOps.td.
    assert_equal(_call_builtin("pop.floor", CoreOpKind.POP_GENERIC, [ComptimeValue.int_val(-7, 64)], store)[3].as_int(), Int64(-7))
    assert_true(_call_builtin("pop.round", CoreOpKind.POP_GENERIC, [ComptimeValue.bool_val(True)], store)[3].as_bool())

    # Float32 rounding & FMA (float, int, uint).
    var f32_r = _call_builtin("pop.ceil", CoreOpKind.POP_GENERIC, [ComptimeValue.float_val(1.25, 32)], store)
    assert_equal(f32_r[1], AnalysisStatus.KNOWN)
    assert_equal(f32_r[3].bitwidth, UInt16(32))
    assert_true(f32_r[3].as_float() == 2.0)

    var fma_f = _call_builtin(
        "pop.fma",
        CoreOpKind.POP_GENERIC,
        [ComptimeValue.float_val(2.5, 64), ComptimeValue.float_val(4.0, 64), ComptimeValue.float_val(-1.5, 64)],
        store,
    )
    assert_equal(fma_f[1], AnalysisStatus.KNOWN)
    assert_true(fma_f[3].as_float() == 8.5)
    var fma_i = _call_builtin(
        "pop.fma",
        CoreOpKind.POP_GENERIC,
        [ComptimeValue.int_val(3, 64), ComptimeValue.int_val(5, 64), ComptimeValue.int_val(2, 64)],
        store,
    )
    assert_equal(fma_i[3].as_int(), Int64(17))
    var fma_u8 = _call_builtin(
        "pop.fma",
        CoreOpKind.POP_GENERIC,
        [ComptimeValue.uint_val(200, 8), ComptimeValue.uint_val(2, 8), ComptimeValue.uint_val(1, 8)],
        store,
    )
    assert_equal(fma_u8[3].as_uint(), UInt64(145))

    # kgen.param.expr<...> signed/unsigned division, remainder, str_concat, and target queries.
    var neg7_3 = List[ComptimeValue]([ComptimeValue.int_val(-7, 64), ComptimeValue.int_val(3, 64)])
    assert_equal(_call_builtin("kgen.param.expr<div_s>", CoreOpKind.UNKNOWN_OP, neg7_3, store)[3].as_int(), Int64(-2))
    assert_equal(_call_builtin("kgen.param.expr<floor_div_s>", CoreOpKind.UNKNOWN_OP, neg7_3, store)[3].as_int(), Int64(-3))
    assert_equal(_call_builtin("kgen.param.expr<ceil_div_s>", CoreOpKind.UNKNOWN_OP, neg7_3, store)[3].as_int(), Int64(-2))
    assert_equal(_call_builtin("kgen.param.expr<rem_s>", CoreOpKind.UNKNOWN_OP, neg7_3, store)[3].as_int(), Int64(-1))
    var pos7_3 = List[ComptimeValue]([ComptimeValue.int_val(7, 64), ComptimeValue.int_val(3, 64)])
    assert_equal(_call_builtin("kgen.param.expr<ceil_div_s>", CoreOpKind.UNKNOWN_OP, pos7_3, store)[3].as_int(), Int64(3))
    var neg7_neg3 = List[ComptimeValue]([ComptimeValue.int_val(-7, 64), ComptimeValue.int_val(-3, 64)])
    assert_equal(_call_builtin("kgen.param.expr<ceil_div_s>", CoreOpKind.UNKNOWN_OP, neg7_neg3, store)[3].as_int(), Int64(3))
    var u7_3 = List[ComptimeValue]([ComptimeValue.uint_val(7, 64), ComptimeValue.uint_val(3, 64)])
    assert_equal(_call_builtin("kgen.param.expr<ceil_div_u>", CoreOpKind.UNKNOWN_OP, u7_3, store)[3].as_uint(), UInt64(3))
    assert_equal(_call_builtin("kgen.param.expr<div_u>", CoreOpKind.UNKNOWN_OP, u7_3, store)[3].as_uint(), UInt64(2))
    assert_equal(_call_builtin("kgen.param.expr<rem_u>", CoreOpKind.UNKNOWN_OP, u7_3, store)[3].as_uint(), UInt64(1))
    # Div-by-zero and INT64_MIN // -1 edges.
    var d0 = List[ComptimeValue]([ComptimeValue.int_val(5, 64), ComptimeValue.int_val(0, 64)])
    assert_equal(_call_builtin("kgen.param.expr<ceil_div_s>", CoreOpKind.UNKNOWN_OP, d0, store)[4], String(E_COMPTIME_DIV_BY_ZERO))
    assert_equal(_call_builtin("kgen.param.expr<div_s>", CoreOpKind.UNKNOWN_OP, d0, store)[4], String(E_COMPTIME_DIV_BY_ZERO))
    var ov = List[ComptimeValue]([ComptimeValue.int_val(Int64.min, 64), ComptimeValue.int_val(-1, 64)])
    assert_equal(_call_builtin("kgen.param.expr<div_s>", CoreOpKind.UNKNOWN_OP, ov, store)[4], String(E_COMPTIME_OVERFLOW))
    assert_equal(_call_builtin("kgen.param.expr<ceil_div_s>", CoreOpKind.UNKNOWN_OP, ov, store)[4], String(E_COMPTIME_OVERFLOW))
    assert_equal(_call_builtin("kgen.param.expr<rem_s>", CoreOpKind.UNKNOWN_OP, ov, store)[4], String(E_COMPTIME_OVERFLOW))

    var s_pair = List[ComptimeValue]([store.intern_string("mo"), store.intern_string("jo")])
    var r_cat = _call_builtin("kgen.param.expr<str_concat>", CoreOpKind.UNKNOWN_OP, s_pair, store)
    assert_equal(r_cat[1], AnalysisStatus.KNOWN)
    assert_equal(store.get_string(r_cat[3]), String("mojo"))

    var r_tgt = _call_builtin("kgen.param.expr<current_target>", CoreOpKind.UNKNOWN_OP, List[ComptimeValue](), store, "arm64-apple-darwin")
    assert_equal(r_tgt[1], AnalysisStatus.INDETERMINATE)
    assert_equal(r_tgt[2], IndeterminateReason.UNSUPPORTED_OP)
    var r_cross = _call_builtin("kgen.param.expr<cross_compilation>", CoreOpKind.UNKNOWN_OP, List[ComptimeValue](), store)
    assert_equal(r_cross[1], AnalysisStatus.INDETERMINATE)
    assert_equal(r_cross[2], IndeterminateReason.UNSUPPORTED_OP)
    var r_feat = _call_builtin("kgen.param.expr<target_has_feature>", CoreOpKind.UNKNOWN_OP, List[ComptimeValue](), store)
    assert_equal(r_feat[1], AnalysisStatus.INDETERMINATE)
    assert_equal(r_feat[2], IndeterminateReason.UNSUPPORTED_OP)


def test_array_and_simd_ops_and_edge_cases() raises:
    var store = ComptimeValueStore()

    var arr_r = _call_builtin(
        "pop.array.create",
        CoreOpKind.POP_GENERIC,
        [ComptimeValue.int_val(10), ComptimeValue.int_val(20), ComptimeValue.int_val(30)],
        store,
    )
    assert_equal(arr_r[1], AnalysisStatus.KNOWN)
    var arr = arr_r[3]
    assert_equal(len(store.get_array(arr)), 3)

    # array.get & OOB.
    assert_equal(_call_builtin("pop.array.get", CoreOpKind.POP_GENERIC, [arr, ComptimeValue.int_val(1)], store)[3].as_int(), Int64(20))
    var get_oob = _call_builtin("pop.array.get", CoreOpKind.POP_GENERIC, [arr, ComptimeValue.int_val(3)], store)
    assert_equal(get_oob[1], AnalysisStatus.FAILED)
    assert_equal(get_oob[4], String(E_COMPTIME_INDEX_ERROR))
    var get_neg = _call_builtin("pop.array.get", CoreOpKind.POP_GENERIC, [arr, ComptimeValue.int_val(-1)], store)
    assert_equal(get_neg[4], String(E_COMPTIME_INDEX_ERROR))

    # array.replace (value, array, index) operand order.
    var rep_r = _call_builtin("pop.array.replace", CoreOpKind.POP_GENERIC, [ComptimeValue.int_val(99), arr, ComptimeValue.int_val(1)], store)
    assert_equal(rep_r[1], AnalysisStatus.KNOWN)
    assert_equal(store.get_array(rep_r[3])[1].as_int(), Int64(99))
    assert_equal(store.get_array(arr)[1].as_int(), Int64(20))

    # array.repeat.
    var rept = _call_builtin(
        "pop.array.repeat",
        CoreOpKind.POP_GENERIC,
        [ComptimeValue.int_val(1), ComptimeValue.int_val(2), ComptimeValue.int_val(5)],
        store,
    )
    var r_elems = store.get_array(rept[3])
    assert_equal(len(r_elems), 5)
    assert_equal(r_elems[4].as_int(), Int64(1))

    # simd.splat / extractelement / insertelement (vec, val, pos) / shuffle / reduce_and / reduce_or.
    var v_lhs = _call_builtin("pop.simd.splat", CoreOpKind.POP_GENERIC, [ComptimeValue.int_val(1), ComptimeValue.int_val(2)], store)[3]
    var v_rhs = _call_builtin("pop.simd.splat", CoreOpKind.POP_GENERIC, [ComptimeValue.int_val(9), ComptimeValue.int_val(2)], store)[3]
    var v_mod = _call_builtin("pop.simd.insertelement", CoreOpKind.POP_GENERIC, [v_lhs, ComptimeValue.int_val(7), ComptimeValue.int_val(1)], store)[3]
    assert_equal(_call_builtin("pop.simd.extractelement", CoreOpKind.POP_GENERIC, [v_mod, ComptimeValue.int_val(0)], store)[3].as_int(), Int64(1))
    assert_equal(_call_builtin("pop.simd.extractelement", CoreOpKind.POP_GENERIC, [v_mod, ComptimeValue.int_val(1)], store)[3].as_int(), Int64(7))
    assert_equal(_call_builtin("pop.simd.extractelement", CoreOpKind.POP_GENERIC, [v_mod, ComptimeValue.int_val(2)], store)[4], String(E_COMPTIME_INDEX_ERROR))

    var mask = store.intern_tuple([ComptimeValue.int_val(1), ComptimeValue.int_val(2), ComptimeValue.int_val(0), ComptimeValue.int_val(3)])
    var shuf = _call_builtin("pop.simd.shuffle", CoreOpKind.POP_SHUFFLE, [v_mod, v_rhs, mask], store)
    assert_equal(shuf[1], AnalysisStatus.KNOWN)
    var s_elems = store.get_array(shuf[3])
    assert_equal(s_elems[0].as_int(), Int64(7))
    assert_equal(s_elems[1].as_int(), Int64(9))
    assert_equal(s_elems[2].as_int(), Int64(1))
    assert_equal(s_elems[3].as_int(), Int64(9))

    # Shuffle -1 undef -> Indeterminate(UNSUPPORTED_OP), OOB -> FAILED, len mismatch -> FAILED.
    var mask_u = store.intern_tuple([ComptimeValue.int_val(-1)])
    var shuf_u = _call_builtin("pop.simd.shuffle", CoreOpKind.POP_SHUFFLE, [v_mod, v_rhs, mask_u], store)
    assert_equal(shuf_u[1], AnalysisStatus.INDETERMINATE)
    assert_equal(shuf_u[2], IndeterminateReason.UNSUPPORTED_OP)
    var mask_oob = store.intern_tuple([ComptimeValue.int_val(4)])
    assert_equal(_call_builtin("pop.simd.shuffle", CoreOpKind.POP_SHUFFLE, [v_mod, v_rhs, mask_oob], store)[4], String(E_COMPTIME_INDEX_ERROR))
    var v3 = _call_builtin("pop.simd.splat", CoreOpKind.POP_GENERIC, [ComptimeValue.int_val(0), ComptimeValue.int_val(3)], store)[3]
    assert_equal(_call_builtin("pop.simd.shuffle", CoreOpKind.POP_SHUFFLE, [v_mod, v3, mask], store)[4], String(E_COMPTIME_TYPE_ERROR))

    # reduce_and / reduce_or on bool & int vectors.
    var bv = store.intern_array([ComptimeValue.bool_val(True), ComptimeValue.bool_val(False), ComptimeValue.bool_val(True)])
    assert_false(_call_builtin("pop.simd.reduce_and", CoreOpKind.POP_GENERIC, [bv], store)[3].as_bool())
    assert_true(_call_builtin("pop.simd.reduce_or", CoreOpKind.POP_GENERIC, [bv], store)[3].as_bool())
    var iv = store.intern_array([ComptimeValue.uint_val(0b1100, 8), ComptimeValue.uint_val(0b1010, 8)])
    assert_equal(_call_builtin("pop.simd.reduce_and", CoreOpKind.POP_GENERIC, [iv], store)[3].as_uint(), UInt64(0b1000))
    assert_equal(_call_builtin("pop.simd.reduce_or", CoreOpKind.POP_GENERIC, [iv], store)[3].as_uint(), UInt64(0b1110))

    # Elementwise SIMD add / length mismatch.
    var v_add = _call_builtin("pop.add", CoreOpKind.POP_ADD, [v_mod, v_rhs], store)
    assert_equal(v_add[1], AnalysisStatus.KNOWN)
    assert_equal(store.get_array(v_add[3])[0].as_int(), Int64(10))
    assert_equal(store.get_array(v_add[3])[1].as_int(), Int64(16))
    assert_equal(_call_builtin("pop.add", CoreOpKind.POP_ADD, [v_mod, v3], store)[4], String(E_COMPTIME_TYPE_ERROR))


def test_wide_and_float_casts_indeterminate_and_pod_size() raises:
    assert_equal(size_of[ComptimeValue](), 24)
    assert_equal(InterpConfig().ffi_policy, ComptimeFFIPolicy.DISABLED_CLI)
    assert_equal(InterpConfig.default_cli().ffi_policy, ComptimeFFIPolicy.DISABLED_CLI)
    assert_equal(InterpConfig.default_lsp().ffi_policy, ComptimeFFIPolicy.DISABLED_LSP)

    var store = ComptimeValueStore()
    var wide_codes = List[UInt64](
        [
            DTYPE_CODE_INT128,
            DTYPE_CODE_UINT128,
            DTYPE_CODE_INT256,
            DTYPE_CODE_UINT256,
            DTYPE_CODE_FLOAT16,
            DTYPE_CODE_BFLOAT16,
            DTYPE_CODE_FLOAT8_E4M3FN,
            DTYPE_CODE_FLOAT6_E2M3FN,
            DTYPE_CODE_FLOAT4_E2M1FN,
        ]
    )
    for i in range(len(wide_codes)):
        var r = _call_builtin(
            "pop.cast",
            CoreOpKind.POP_CAST,
            [ComptimeValue.int_val(1, 64), ComptimeValue.dtype_val(wide_codes[i])],
            store,
        )
        assert_equal(r[1], AnalysisStatus.INDETERMINATE)
        assert_equal(r[2], IndeterminateReason.UNSUPPORTED_OP)
        assert_equal(r[4], String(""))

    # Raw bitwidth > 64 -> Indeterminate(UNSUPPORTED_OP), raw bitwidth <= 0 -> FAILED.
    var raw128 = _call_builtin("zext", CoreOpKind.UNKNOWN_OP, [ComptimeValue.uint_val(1, 8), ComptimeValue.int_val(128, 32)], store)
    assert_equal(raw128[1], AnalysisStatus.INDETERMINATE)
    assert_equal(raw128[2], IndeterminateReason.UNSUPPORTED_OP)
    var raw0 = _call_builtin("zext", CoreOpKind.UNKNOWN_OP, [ComptimeValue.uint_val(1, 8), ComptimeValue.int_val(0, 32)], store)
    assert_equal(raw0[1], AnalysisStatus.FAILED)
    assert_equal(raw0[4], String(E_COMPTIME_CAST_ERROR))

    # Float64 -> Float32 cast and sub-byte UINT1/2/4 recognition.
    var f64_32 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.float_val(1.5, 64), ComptimeValue.dtype_val(DTYPE_CODE_FLOAT32)], store)
    assert_equal(f64_32[1], AnalysisStatus.KNOWN)
    assert_equal(f64_32[3].bitwidth, UInt16(32))
    assert_true(f64_32[3].as_float() == 1.5)
    var u4 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(0x1F, 8), ComptimeValue.dtype_val(DTYPE_CODE_UINT4)], store)
    assert_equal(u4[1], AnalysisStatus.KNOWN)
    assert_equal(u4[3].as_uint(), UInt64(0xF))
    var u2 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(0x7, 8), ComptimeValue.dtype_val(DTYPE_CODE_UINT2)], store)
    assert_equal(u2[3].as_uint(), UInt64(3))
    var u1 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(0x5, 8), ComptimeValue.dtype_val(DTYPE_CODE_UINT1)], store)
    assert_equal(u1[1], AnalysisStatus.KNOWN)
    assert_equal(u1[3].kind, ComptimeValueKind.UINT)
    assert_equal(u1[3].bitwidth, UInt16(1))
    assert_equal(u1[3].as_uint(), UInt64(1))

    # B4: cross-signedness, bool, and UINT1 casts preserve exact target kind/bitwidth/value.
    var c1 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(5, 8), ComptimeValue.dtype_val(DTYPE_CODE_INT32)], store)
    assert_equal(c1[1], AnalysisStatus.KNOWN)
    assert_equal(c1[3].kind, ComptimeValueKind.INT)
    assert_equal(c1[3].bitwidth, UInt16(32))
    assert_equal(c1[3].as_int(), Int64(5))

    var c2 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.bool_val(True), ComptimeValue.dtype_val(DTYPE_CODE_INT8)], store)
    assert_equal(c2[1], AnalysisStatus.KNOWN)
    assert_equal(c2[3].kind, ComptimeValueKind.INT)
    assert_equal(c2[3].bitwidth, UInt16(8))
    assert_equal(c2[3].as_int(), Int64(1))

    var c3 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.int_val(255, 64), ComptimeValue.dtype_val(DTYPE_CODE_UINT8)], store)
    assert_equal(c3[1], AnalysisStatus.KNOWN)
    assert_equal(c3[3].kind, ComptimeValueKind.UINT)
    assert_equal(c3[3].bitwidth, UInt16(8))
    assert_equal(c3[3].as_uint(), UInt64(255))

    var c4 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(255, 64), ComptimeValue.dtype_val(DTYPE_CODE_INT8)], store)
    assert_equal(c4[1], AnalysisStatus.KNOWN)
    assert_equal(c4[3].kind, ComptimeValueKind.INT)
    assert_equal(c4[3].bitwidth, UInt16(8))
    assert_equal(c4[3].as_int(), Int64(-1))

    var c5 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(1, 8), ComptimeValue.dtype_val(DTYPE_CODE_UINT1)], store)
    assert_equal(c5[1], AnalysisStatus.KNOWN)
    assert_equal(c5[3].kind, ComptimeValueKind.UINT)
    assert_equal(c5[3].bitwidth, UInt16(1))
    assert_equal(c5[3].as_uint(), UInt64(1))

    var cb1 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(1, 8), ComptimeValue.dtype_val(DTYPE_CODE_BOOL)], store)
    assert_equal(cb1[3].kind, ComptimeValueKind.BOOL)
    assert_true(cb1[3].as_bool())
    var cb2 = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.uint_val(2, 8), ComptimeValue.dtype_val(DTYPE_CODE_BOOL)], store)
    assert_equal(cb2[3].kind, ComptimeValueKind.BOOL)
    assert_true(cb2[3].as_bool())
    var cs_u = _call_builtin("pop.cast", CoreOpKind.POP_CAST, [ComptimeValue.int_val(-1, 8), ComptimeValue.dtype_val(DTYPE_CODE_UINT32)], store)
    assert_equal(cs_u[3].kind, ComptimeValueKind.UINT)
    assert_equal(cs_u[3].bitwidth, UInt16(32))
    assert_equal(cs_u[3].as_uint(), UInt64(0xFFFF_FFFF))


def test_non_concrete_guards_and_fma_widths() raises:
    var store = ComptimeValueStore()
    var indet = ComptimeValue.indeterminate(IndeterminateReason.UNSUPPORTED_OP)
    var sym = ComptimeValue.symbolic_val(ParamExprId(1))
    var arr = store.intern_array([ComptimeValue.int_val(1, 64), ComptimeValue.int_val(2, 64)])
    var arr_with_sym = store.intern_array([ComptimeValue.int_val(1, 64), sym])
    var arr_with_indet = store.intern_array([ComptimeValue.int_val(1, 64), indet])
    var mask = store.intern_tuple([ComptimeValue.int_val(0), ComptimeValue.int_val(1)])

    # Direct array/SIMD APIs propagate INDETERMINATE/SYMBOLIC operands and inner elements.
    var g1 = eval_array_get(indet, ComptimeValue.int_val(0), store)
    assert_equal(g1.status, AnalysisStatus.INDETERMINATE)
    assert_equal(g1.reason, IndeterminateReason.UNSUPPORTED_OP)
    var g2 = eval_array_get(sym, ComptimeValue.int_val(0), store)
    assert_equal(g2.status, AnalysisStatus.INDETERMINATE)
    assert_equal(g2.reason, IndeterminateReason.SYMBOLIC_PARAM)
    var g3 = eval_array_get(arr_with_sym, ComptimeValue.int_val(1), store)
    assert_equal(g3.status, AnalysisStatus.INDETERMINATE)
    assert_equal(g3.reason, IndeterminateReason.SYMBOLIC_PARAM)

    var rp1 = eval_array_replace(ComptimeValue.int_val(1), indet, ComptimeValue.int_val(0), store)
    assert_equal(rp1.status, AnalysisStatus.INDETERMINATE)
    assert_equal(rp1.reason, IndeterminateReason.UNSUPPORTED_OP)
    var rp2 = eval_array_replace(sym, arr, ComptimeValue.int_val(0), store)
    assert_equal(rp2.status, AnalysisStatus.INDETERMINATE)
    assert_equal(rp2.reason, IndeterminateReason.SYMBOLIC_PARAM)
    var rp3 = eval_array_replace(ComptimeValue.int_val(9), arr_with_indet, ComptimeValue.int_val(0), store)
    assert_equal(rp3.status, AnalysisStatus.INDETERMINATE)
    assert_equal(rp3.reason, IndeterminateReason.UNSUPPORTED_OP)

    var ac = eval_array_create([ComptimeValue.int_val(1), sym], store)
    assert_equal(ac.status, AnalysisStatus.INDETERMINATE)
    assert_equal(ac.reason, IndeterminateReason.SYMBOLIC_PARAM)
    var ar = eval_array_repeat([indet], 3, store)
    assert_equal(ar.status, AnalysisStatus.INDETERMINATE)
    assert_equal(ar.reason, IndeterminateReason.UNSUPPORTED_OP)

    var sh1 = eval_simd_shuffle(indet, arr, mask, store)
    assert_equal(sh1.status, AnalysisStatus.INDETERMINATE)
    assert_equal(sh1.reason, IndeterminateReason.UNSUPPORTED_OP)
    var mask_rhs = store.intern_tuple([ComptimeValue.int_val(0), ComptimeValue.int_val(3)])
    var sh2 = eval_simd_shuffle(arr, arr_with_sym, mask_rhs, store)
    assert_equal(sh2.status, AnalysisStatus.INDETERMINATE)
    assert_equal(sh2.reason, IndeterminateReason.SYMBOLIC_PARAM)

    var sp1 = eval_simd_splat(indet, 4, store)
    assert_equal(sp1.status, AnalysisStatus.INDETERMINATE)
    assert_equal(sp1.reason, IndeterminateReason.UNSUPPORTED_OP)
    var sp2 = eval_simd_splat(sym, 4, store)
    assert_equal(sp2.status, AnalysisStatus.INDETERMINATE)
    assert_equal(sp2.reason, IndeterminateReason.SYMBOLIC_PARAM)

    var rd1 = eval_simd_reduce("reduce_and", arr_with_sym, store)
    assert_equal(rd1.status, AnalysisStatus.INDETERMINATE)
    assert_equal(rd1.reason, IndeterminateReason.SYMBOLIC_PARAM)
    var rd2 = eval_simd_reduce("reduce_or", arr_with_indet, store)
    assert_equal(rd2.status, AnalysisStatus.INDETERMINATE)
    assert_equal(rd2.reason, IndeterminateReason.UNSUPPORTED_OP)

    # Elementwise ARRAY unary/rounding/binary ops propagate inner non-concrete elements.
    var neg_r = _call_builtin("pop.neg", CoreOpKind.POP_GENERIC, [arr_with_sym], store)
    assert_equal(neg_r[1], AnalysisStatus.INDETERMINATE)
    assert_equal(neg_r[2], IndeterminateReason.SYMBOLIC_PARAM)
    var flr_r = _call_builtin("pop.floor", CoreOpKind.POP_GENERIC, [arr_with_indet], store)
    assert_equal(flr_r[1], AnalysisStatus.INDETERMINATE)
    assert_equal(flr_r[2], IndeterminateReason.UNSUPPORTED_OP)
    var add_r = _call_builtin("pop.add", CoreOpKind.POP_ADD, [arr, arr_with_sym], store)
    assert_equal(add_r[1], AnalysisStatus.INDETERMINATE)
    assert_equal(add_r[2], IndeterminateReason.SYMBOLIC_PARAM)

    # S1: eval_fma rejects >64-bit ints, f16 in any operand, and mismatched widths.
    var fma_i128 = eval_fma(ComptimeValue.int_val(1, 128), ComptimeValue.int_val(2, 128), ComptimeValue.int_val(3, 128), store)
    assert_equal(fma_i128.status, AnalysisStatus.INDETERMINATE)
    assert_equal(fma_i128.reason, IndeterminateReason.UNSUPPORTED_OP)
    var fma_u128 = eval_fma(ComptimeValue.uint_val(1, 128), ComptimeValue.uint_val(2, 128), ComptimeValue.uint_val(3, 128), store)
    assert_equal(fma_u128.status, AnalysisStatus.INDETERMINATE)
    assert_equal(fma_u128.reason, IndeterminateReason.UNSUPPORTED_OP)
    var fma_f16_b = eval_fma(ComptimeValue.float_val(1.5, 32), ComptimeValue.float_val(2.0, 16), ComptimeValue.float_val(0.5, 32), store)
    assert_equal(fma_f16_b.status, AnalysisStatus.INDETERMINATE)
    assert_equal(fma_f16_b.reason, IndeterminateReason.UNSUPPORTED_OP)
    var fma_f16_all = eval_fma(ComptimeValue.float_val(1.5, 16), ComptimeValue.float_val(2.0, 16), ComptimeValue.float_val(0.5, 16), store)
    assert_equal(fma_f16_all.status, AnalysisStatus.INDETERMINATE)
    assert_equal(fma_f16_all.reason, IndeterminateReason.UNSUPPORTED_OP)
    var fma_f_mix = eval_fma(ComptimeValue.float_val(1.5, 32), ComptimeValue.float_val(2.0, 64), ComptimeValue.float_val(0.5, 64), store)
    assert_equal(fma_f_mix.status, AnalysisStatus.FAILED)
    assert_equal(fma_f_mix.diag_code, String(E_COMPTIME_TYPE_ERROR))
    var fma_i_mix = eval_fma(ComptimeValue.int_val(2, 8), ComptimeValue.int_val(200, 64), ComptimeValue.int_val(1, 64), store)
    assert_equal(fma_i_mix.status, AnalysisStatus.FAILED)
    assert_equal(fma_i_mix.diag_code, String(E_COMPTIME_TYPE_ERROR))
    var fma_sym = eval_fma(sym, ComptimeValue.int_val(2, 64), ComptimeValue.int_val(1, 64), store)
    assert_equal(fma_sym.status, AnalysisStatus.INDETERMINATE)
    assert_equal(fma_sym.reason, IndeterminateReason.SYMBOLIC_PARAM)


def main() raises:
    var runner = TestRunner("interp_builtins")
    runner.run("arithmetic_and_bitwise_edge_cases", test_arithmetic_and_bitwise_edge_cases)
    runner.run("comparisons_and_casts", test_comparisons_and_casts)
    runner.run("dtype_ui8_primitives_and_no_stdlib_shortcuts", test_dtype_ui8_primitives_and_no_stdlib_shortcuts)
    runner.run("layout_across_targets", test_layout_across_targets)
    runner.run("target_and_define_queries", test_target_and_define_queries)
    runner.run("symbolic_param_expr_partial_evaluation", test_symbolic_param_expr_partial_evaluation)
    runner.run("ffi_policy_isolation", test_ffi_policy_isolation)
    runner.run("rounding_fma_and_param_expr_ops", test_rounding_fma_and_param_expr_ops)
    runner.run("array_and_simd_ops_and_edge_cases", test_array_and_simd_ops_and_edge_cases)
    runner.run("wide_and_float_casts_indeterminate_and_pod_size", test_wide_and_float_casts_indeterminate_and_pod_size)
    runner.run("non_concrete_guards_and_fma_widths", test_non_concrete_guards_and_fma_widths)
    runner.finish()
