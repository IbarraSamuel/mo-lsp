"""Unit and real-stdlib integration tests for `mo_v4.interp` queries & instantiation."""

from std.collections import Dict, List, Optional

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    FileId,
    IndeterminateReason,
    SymId,
    TypeId,
)
from mo_v4.core_ir import (
    CONSTRAINT_PROP,
    ConstraintSpec,
    CoreDecl,
    CoreDeclKind,
    CoreModule,
    CoreOp,
    CoreOpKind,
    ParamOpKind,
    ParamSpec,
)
from mo_v4.interp import (
    ComptimeContext,
    ComptimeFFIPolicy,
    ComptimeValue,
    ComptimeValueKind,
    ComptimeValueStore,
    DTYPE_CODE_BOOL,
    DTYPE_CODE_FLOAT64,
    DTYPE_CODE_INT32,
    InterpConfig,
    QUERY_KIND_COMPTIME_APPLY,
    QUERY_KIND_COMPTIME_VALUE,
    canonical_apply_params_hash,
    comptime_apply_key,
    comptime_value_key,
    eval_apply,
    eval_comptime_decl,
    instantiate_fn,
)
from mo_v4.mojoc_base import (
    BaseImageBuilder,
    FrozenBaseImage,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
)
from mo_v4.query_db import Durability
from mo_v4.resolve import PRELUDE_MODULE_NAME, ResolverContext, module_scope, resolve_path
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _open_std_base_image() raises -> FrozenBaseImage:
    var img_path = String("/tmp/mo_v4_test_interp_std.moimg")
    try:
        return FrozenBaseImage.open(img_path)
    except:
        pass
    var std_path_opt = find_default_std_mojoc_path()
    assert_true(std_path_opt.__bool__(), "std.mojoc must be locatable")
    var core_mod = lower_mojoc_to_core_ir(std_path_opt.value())
    _ = BaseImageBuilder.write_atomic(
        core_mod,
        img_path,
        source_checksum=UInt64(0xCAFE_BABE_1234_5678),
    )
    return FrozenBaseImage.open(img_path)


def _find_base_decl_by_fq(img: FrozenBaseImage, fq: String) -> DeclId:
    var decls = img.decls()
    for i in range(len(decls)):
        if img.get_str(decls[i].qualified_name_sym) == fq:
            return DeclId(decls[i].decl_id)
    return DeclId.INVALID


def _make_add_offset_module(offset: Int64) -> Tuple[CoreModule, DeclId]:
    """Build `fn add_offset[N: Int]() -> Int: return N + offset` in CoreIR."""
    var m = CoreModule()
    var i64_ty = m.types.int_type(64, False)
    var mod_id = m.add_module(m.intern_str("m"), m.intern_str("m"))
    var p_start = m.add_param(
        ParamSpec(
            name=m.intern_str("N"),
            type_id=i64_ty,
            default_expr=m.param_exprs.int_const(0),
            origin=m.types.records[Int(i64_ty.raw)].origin,
            flags=UInt32(0),
            index=UInt32(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = m.intern_str("add_offset")
    d.qualified_name = m.intern_str("m.add_offset")
    d.module_id = mod_id
    d.return_type = i64_ty
    d.param_start = p_start
    d.param_count = UInt32(1)
    var fn_id = m.add_decl(d)

    var reg = m.new_region(parent_decl=fn_id)
    var blk = m.new_block(reg)
    var n_val = m.add_block_arg(blk, i64_ty)
    var off_expr = m.param_exprs.int_const(offset)
    var off_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            type_id=i64_ty,
            name_sym=m.intern_str("kgen.param.constant"),
            param_expr=off_expr,
        ),
        op_result_types=[i64_ty],
    )
    var off_val = m.get_op_result(off_op)
    var add_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.POP_ADD,
            type_id=i64_ty,
            name_sym=m.intern_str("pop.add"),
        ),
        op_operands=[n_val, off_val],
        op_result_types=[i64_ty],
    )
    var sum_val = m.get_op_result(add_op)
    _ = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.LIT_RETURN,
            name_sym=m.intern_str("lit.return"),
        ),
        op_operands=[sum_val],
    )
    m.attach_body_to_decl(fn_id, reg)
    return (m^, fn_id)


def _make_checked_module() -> Tuple[CoreModule, DeclId]:
    """Build `fn checked[N: Int]() -> Int where N > 0: comptime assert (N % 2 == 0); return N * 3`."""
    var m = CoreModule()
    var i64_ty = m.types.int_type(64, False)
    var bool_ty = m.types.bool_type()
    var mod_id = m.add_module(m.intern_str("chk"), m.intern_str("chk"))
    var n_sym = m.intern_str("N")
    var p_start = m.add_param(
        ParamSpec(
            name=n_sym,
            type_id=i64_ty,
            default_expr=m.param_exprs.int_const(2),
            origin=m.types.records[Int(i64_ty.raw)].origin,
            flags=UInt32(0),
            index=UInt32(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var n_ref = m.param_exprs.param_ref(DeclId.INVALID, n_sym)
    var zero = m.param_exprs.int_const(0)
    var gt_zero = m.param_exprs.binary(ParamOpKind.GT, n_ref, zero)
    var c_start = m.add_constraint(
        ConstraintSpec(
            kind=CONSTRAINT_PROP,
            flags=UInt8(0),
            reserved=UInt16(0),
            lhs_type=TypeId.INVALID,
            rhs_type=TypeId.INVALID,
            prop_expr=gt_zero,
            subject_decl=DeclId.INVALID,
            trait_decl=DeclId.INVALID,
        )
    )

    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = m.intern_str("checked")
    d.qualified_name = m.intern_str("chk.checked")
    d.module_id = mod_id
    d.return_type = i64_ty
    d.param_start = p_start
    d.param_count = UInt32(1)
    d.constraint_start = c_start
    d.constraint_count = UInt32(1)
    var fn_id = m.add_decl(d)

    var reg = m.new_region(parent_decl=fn_id)
    var blk = m.new_block(reg)
    var n_val = m.add_block_arg(blk, i64_ty)

    var two_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            type_id=i64_ty,
            name_sym=m.intern_str("kgen.param.constant"),
            param_expr=m.param_exprs.int_const(2),
        ),
        op_result_types=[i64_ty],
    )
    var rem_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.POP_REM,
            type_id=i64_ty,
            name_sym=m.intern_str("pop.rem"),
        ),
        op_operands=[n_val, m.get_op_result(two_op)],
        op_result_types=[i64_ty],
    )
    var zero_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            type_id=i64_ty,
            name_sym=m.intern_str("kgen.param.constant"),
            param_expr=m.param_exprs.int_const(0),
        ),
        op_result_types=[i64_ty],
    )
    var cmp_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.POP_CMP,
            type_id=bool_ty,
            name_sym=m.intern_str("pop.cmp.eq"),
        ),
        op_operands=[m.get_op_result(rem_op), m.get_op_result(zero_op)],
        op_result_types=[bool_ty],
    )
    _ = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_ASSERT,
            name_sym=m.intern_str("kgen.param.assert"),
        ),
        op_operands=[m.get_op_result(cmp_op)],
    )
    var three_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            type_id=i64_ty,
            name_sym=m.intern_str("kgen.param.constant"),
            param_expr=m.param_exprs.int_const(3),
        ),
        op_result_types=[i64_ty],
    )
    var mul_op = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.POP_MUL,
            type_id=i64_ty,
            name_sym=m.intern_str("pop.mul"),
        ),
        op_operands=[n_val, m.get_op_result(three_op)],
        op_result_types=[i64_ty],
    )
    _ = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.LIT_RETURN,
            name_sym=m.intern_str("lit.return"),
        ),
        op_operands=[m.get_op_result(mul_op)],
    )
    m.attach_body_to_decl(fn_id, reg)
    return (m^, fn_id)


def _make_identity_str_module() -> Tuple[CoreModule, DeclId]:
    """Build `fn id_str[S: String]() -> String: return S` for cross-store memo test."""
    var m = CoreModule()
    var str_ty = m.types.string_literal_type()
    var mod_id = m.add_module(m.intern_str("sm"), m.intern_str("sm"))
    var d = CoreDecl()
    d.kind = CoreDeclKind.FN
    d.name = m.intern_str("id_str")
    d.qualified_name = m.intern_str("sm.id_str")
    d.module_id = mod_id
    d.return_type = str_ty
    var fn_id = m.add_decl(d)
    var reg = m.new_region(parent_decl=fn_id)
    var blk = m.new_block(reg)
    var s_val = m.add_block_arg(blk, str_ty)
    _ = m.add_op(
        blk,
        CoreOp.make(
            CoreOpKind.LIT_RETURN,
            name_sym=m.intern_str("lit.return"),
        ),
        op_operands=[s_val],
    )
    m.attach_body_to_decl(fn_id, reg)
    return (m^, fn_id)


def test_eval_apply_memoization_and_invalidation() raises:
    var ctx = ComptimeContext()
    var built = _make_add_offset_module(1)
    var mod = built[0].copy()
    var fn_id = built[1]
    var slot = ctx.register_module(mod^, FileId(1), Durability.MEDIUM)

    # Register an unrelated LOW-durability module under a distinct canonical DeclId.
    var other_built = _make_add_offset_module(5)
    var other_slot = ctx.register_module(
        other_built[0].copy(), FileId(2), Durability.LOW
    )
    var other_decl_id = DeclId(100)
    ctx.register_decl(other_decl_id, other_slot, other_built[1])

    var cfg = InterpConfig.default_cli()
    var p41 = List[ComptimeValue]()
    p41.append(ComptimeValue.int_val(41))
    var k41 = comptime_apply_key(
        fn_id, canonical_apply_params_hash(p41, ComptimeValueStore(), cfg)
    )

    var r1 = eval_apply(ctx, fn_id, p41, cfg)
    assert_true(r1.is_known(), "first eval_apply must succeed")
    assert_equal(r1.value.as_int(), Int64(42))
    assert_equal(ctx.db.key_compute_count(k41), UInt64(1))
    var r_other = eval_apply(ctx, other_decl_id, p41, cfg)
    assert_true(r_other.is_known(), "other module decl must evaluate independently")
    assert_equal(r_other.value.as_int(), Int64(46))

    # Repeated identical params must hit QueryDb memo (compute == 1).
    var r2 = eval_apply(ctx, fn_id, p41, cfg)
    assert_true(r2.is_known(), "memoized eval_apply must succeed")
    assert_equal(r2.value.as_int(), Int64(42))
    assert_equal(ctx.db.key_compute_count(k41), UInt64(1))
    assert_true(ctx.db.stats.cache_hit_count >= UInt64(1))

    # Different params must compute a separate entry.
    var p10 = List[ComptimeValue]()
    p10.append(ComptimeValue.int_val(10))
    var k10 = comptime_apply_key(
        fn_id, canonical_apply_params_hash(p10, ComptimeValueStore(), cfg)
    )
    var r3 = eval_apply(ctx, fn_id, p10, cfg)
    assert_true(r3.is_known())
    assert_equal(r3.value.as_int(), Int64(11))
    assert_equal(ctx.db.key_compute_count(k10), UInt64(1))
    assert_equal(ctx.db.key_compute_count(k41), UInt64(1))

    # Editing an unrelated LOW module must NOT invalidate MEDIUM memo k41.
    var other_edited = _make_add_offset_module(9)
    assert_true(
        ctx.update_module(other_slot, other_edited[0].copy(), Durability.LOW)
    )
    var r_skip = eval_apply(ctx, fn_id, p41, cfg)
    assert_true(r_skip.is_known())
    assert_equal(r_skip.value.as_int(), Int64(42))
    assert_equal(ctx.db.key_compute_count(k41), UInt64(1))
    assert_true(ctx.db.stats.skip_by_durability_count >= UInt64(1))

    # Editing the defining module must invalidate and recompute k41 cleanly.
    var edited = _make_add_offset_module(100)
    assert_true(ctx.update_module(slot, edited[0].copy(), Durability.MEDIUM))
    var r4 = eval_apply(ctx, fn_id, p41, cfg)
    assert_true(r4.is_known())
    assert_equal(r4.value.as_int(), Int64(141))
    assert_equal(ctx.db.key_compute_count(k41), UInt64(2))

    # Verify cross-store canonical hashing for aggregate/string params.
    var str_ctx = ComptimeContext()
    var sb = _make_identity_str_module()
    _ = str_ctx.register_module(sb[0].copy(), FileId(3), Durability.LOW)
    var st_a = ComptimeValueStore()
    _ = st_a.intern_string(String("dummy_padding"))
    var va = st_a.intern_string(String("shared_key"))
    var args_a = List[ComptimeValue]()
    args_a.append(va)
    var st_b = ComptimeValueStore()
    var vb = st_b.intern_string(String("shared_key"))
    var args_b = List[ComptimeValue]()
    args_b.append(vb)
    assert_true(va.aux != vb.aux, "store-local indices should differ")
    var ka = comptime_apply_key(
        sb[1], canonical_apply_params_hash(args_a, st_a, cfg)
    )
    var kb = comptime_apply_key(
        sb[1], canonical_apply_params_hash(args_b, st_b, cfg)
    )
    assert_equal(ka, kb, "canonical hash must be store-independent")
    var sa = eval_apply(str_ctx, sb[1], args_a, st_a, cfg)
    var sb_res = eval_apply(str_ctx, sb[1], args_b, st_b, cfg)
    assert_true(sa.is_known() and sb_res.is_known())
    assert_equal(sa.values.get_string(sa.value), String("shared_key"))
    assert_equal(sb_res.values.get_string(sb_res.value), String("shared_key"))
    assert_equal(str_ctx.db.key_compute_count(ka), UInt64(1))


def test_eval_comptime_decl_cycle_detection() raises:
    var ctx = ComptimeContext()
    var built = _make_add_offset_module(1)
    var fn_id = built[1]
    _ = ctx.register_module(built[0].copy(), FileId(1), Durability.LOW)

    var qk = comptime_value_key(fn_id)
    assert_equal(qk.kind, QUERY_KIND_COMPTIME_VALUE)
    assert_equal(QUERY_KIND_COMPTIME_APPLY, QUERY_KIND_COMPTIME_VALUE + UInt16(1))
    assert_equal(ctx.db.begin_query(qk), IndeterminateReason.NONE)
    var res = eval_comptime_decl(ctx, fn_id, InterpConfig.default_cli())
    ctx.db.abort_query()

    assert_true(res.is_indeterminate(), "re-entrant decl must return Indeterminate")
    assert_equal(res.reason, IndeterminateReason.CYCLE)
    assert_true(ctx.db.stats.cycle_count >= UInt64(1))


def test_interp_config_target_and_define_cache_isolation() raises:
    var ctx = ComptimeContext()
    var built = _make_add_offset_module(1)
    var fn_id = built[1]
    _ = ctx.register_module(built[0].copy(), FileId(1), Durability.LOW)

    var p = List[ComptimeValue]()
    p.append(ComptimeValue.int_val(5))

    var d1 = Dict[String, String]()
    d1["MODE"] = String("a")
    var d2 = Dict[String, String]()
    d2["MODE"] = String("b")

    var cfg_x86 = InterpConfig.default_cli(
        target_triple=String("x86_64-unknown-linux-gnu"), defines=d1
    )
    var cfg_nv = InterpConfig.default_cli(
        target_triple=String("nvptx64-nvidia-cuda"), defines=d1
    )
    var cfg_d2 = InterpConfig.default_cli(
        target_triple=String("x86_64-unknown-linux-gnu"), defines=d2
    )

    var k1 = comptime_apply_key(
        fn_id, canonical_apply_params_hash(p, ComptimeValueStore(), cfg_x86)
    )
    var k2 = comptime_apply_key(
        fn_id, canonical_apply_params_hash(p, ComptimeValueStore(), cfg_nv)
    )
    var k3 = comptime_apply_key(
        fn_id, canonical_apply_params_hash(p, ComptimeValueStore(), cfg_d2)
    )
    assert_true(k1 != k2, "different target triples must not share cache key")
    assert_true(k1 != k3, "different -D defines must not share cache key")

    _ = eval_apply(ctx, fn_id, p, cfg_x86)
    _ = eval_apply(ctx, fn_id, p, cfg_nv)
    _ = eval_apply(ctx, fn_id, p, cfg_d2)
    assert_equal(ctx.db.key_compute_count(k1), UInt64(1))
    assert_equal(ctx.db.key_compute_count(k2), UInt64(1))
    assert_equal(ctx.db.key_compute_count(k3), UInt64(1))


def test_real_std_mojoc_base_image_evaluation() raises:
    var img = _open_std_base_image()
    var ctx = ComptimeContext(base_image=Optional(img))
    var cfg = InterpConfig.default_cli()

    # Evaluate real `std.builtin.dtype` constant/alias decls directly from `std.mojoc`
    # `FrozenBaseImage` via `eval_comptime_decl` (zero hardcoded stdlib method names).
    var signed_mask_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype._is_signed_mask")
    )
    var int_mask_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype._is_integer_mask")
    )
    var float_mask_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype._is_float_mask")
    )
    var dt_bool_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype.DType.bool")
    )
    var dt_i32_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype.DType.int32")
    )
    var dt_f64_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype.DType.float64")
    )
    var dt_triv_copy_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype.DType.__unsafe_is_trivially_copyable")
    )

    assert_true(signed_mask_id.is_valid(), "found _is_signed_mask in std.mojoc")
    assert_true(int_mask_id.is_valid(), "found _is_integer_mask in std.mojoc")
    assert_true(float_mask_id.is_valid(), "found _is_float_mask in std.mojoc")
    assert_true(dt_bool_id.is_valid(), "found DType.bool in std.mojoc")
    assert_true(dt_i32_id.is_valid(), "found DType.int32 in std.mojoc")
    assert_true(dt_f64_id.is_valid(), "found DType.float64 in std.mojoc")
    assert_true(
        dt_triv_copy_id.is_valid(),
        "found DType.__unsafe_is_trivially_copyable in std.mojoc",
    )

    var r_sm = eval_comptime_decl(ctx, signed_mask_id, cfg)
    var r_im = eval_comptime_decl(ctx, int_mask_id, cfg)
    var r_fm = eval_comptime_decl(ctx, float_mask_id, cfg)
    var r_bool = eval_comptime_decl(ctx, dt_bool_id, cfg)
    var r_i32 = eval_comptime_decl(ctx, dt_i32_id, cfg)
    var r_f64 = eval_comptime_decl(ctx, dt_f64_id, cfg)
    var r_tc = eval_comptime_decl(ctx, dt_triv_copy_id, cfg)

    assert_true(r_sm.is_known())
    assert_equal(r_sm.value.as_int(), Int64(1))
    assert_true(r_im.is_known())
    assert_equal(r_im.value.as_int(), Int64(128))
    assert_true(r_fm.is_known())
    assert_equal(r_fm.value.as_int(), Int64(64))
    assert_true(r_bool.is_known())
    assert_equal(r_bool.value.kind, ComptimeValueKind.DTYPE)
    assert_equal(r_bool.value.as_dtype_code(), DTYPE_CODE_BOOL)
    assert_true(r_i32.is_known())
    assert_equal(r_i32.value.kind, ComptimeValueKind.DTYPE)
    assert_equal(r_i32.value.as_dtype_code(), DTYPE_CODE_INT32)
    assert_true(r_f64.is_known())
    assert_equal(r_f64.value.kind, ComptimeValueKind.DTYPE)
    assert_equal(r_f64.value.as_dtype_code(), DTYPE_CODE_FLOAT64)
    assert_true(r_tc.is_known())
    assert_true(r_tc.value.as_bool())

    # HIGH durability base-image memos must survive LOW source edits.
    var k_i32 = comptime_value_key(dt_i32_id)
    assert_equal(ctx.db.key_compute_count(k_i32), UInt64(1))
    var low_mod = _make_add_offset_module(7)
    _ = ctx.register_module(low_mod[0].copy(), FileId(9), Durability.LOW)
    var r_i32_again = eval_comptime_decl(ctx, dt_i32_id, cfg)
    assert_true(r_i32_again.is_known())
    assert_equal(r_i32_again.value.as_dtype_code(), DTYPE_CODE_INT32)
    assert_equal(ctx.db.key_compute_count(k_i32), UInt64(1))
    assert_true(ctx.db.stats.skip_by_durability_count >= UInt64(1))

    # Honest CoreIR body gap check: `DType.is_integral` has a lowered body_region in
    # `std.mojoc`, but `mojoc_base/lower.mojo` currently omits `SEC_OPERANDS`,
    # `op.param_expr`, `op.callee_decl`, and non-isolated `hlcf.if` sub-regions.
    # It MUST return `INDETERMINATE(UNSUPPORTED_OP)` — zero hardcoded method names!
    var is_int_id = _find_base_decl_by_fq(
        img, String("std.builtin.dtype.DType.is_integral")
    )
    assert_true(is_int_id.is_valid(), "found DType.is_integral in std.mojoc")
    var d_rec_opt = img.decl_record(is_int_id.raw)
    assert_true(d_rec_opt.__bool__())
    assert_true(d_rec_opt.unsafe_value().body_region != 0xFFFF_FFFF)
    var r_is_int = eval_comptime_decl(ctx, is_int_id, cfg)
    assert_true(
        r_is_int.is_indeterminate(),
        "DType.is_integral must stay indeterminate until lower.mojo populates operands/sub-regions",
    )
    assert_equal(r_is_int.reason, IndeterminateReason.UNSUPPORTED_OP)

    # Also verify `ResolverContext` overload works on a real `std.mojoc` decl.
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/app.mojo", "def main():\n    pass\n")
    var roots = List[String]()
    roots.append("/ws")
    var rctx = ResolverContext(
        VfsStore(mem^), base_image=Optional(img), include_roots=roots^
    )
    var prel = module_scope(rctx, String(PRELUDE_MODULE_NAME))
    assert_true(prel.is_known())
    var dt_hits = resolve_path(rctx, prel.value.value(), String("DType.int32"))
    assert_true(dt_hits.is_known() and len(dt_hits.value.value()) > 0)
    var res_i32 = eval_comptime_decl(rctx, dt_hits.value.value()[0].decl_id, cfg)
    assert_true(res_i32.is_known())
    assert_equal(res_i32.value.as_dtype_code(), DTYPE_CODE_INT32)


def test_instantiate_fn_where_and_comptime_assert() raises:
    var ctx = ComptimeContext()
    var built = _make_checked_module()
    var fn_id = built[1]
    _ = ctx.register_module(built[0].copy(), FileId(1), Durability.LOW)
    var cfg = InterpConfig.default_cli()

    # Valid concrete instantiation: N = 4 passes `where N > 0` and `assert N % 2 == 0`.
    var p4 = List[ComptimeValue]()
    p4.append(ComptimeValue.int_val(4))
    var ok_res = instantiate_fn(ctx, fn_id, p4, cfg)
    assert_true(ok_res.is_ok(), "N=4 should satisfy where and comptime assert")
    assert_equal(ok_res.value.as_int(), Int64(12))
    assert_equal(ok_res.failed_constraints, 0)
    assert_equal(ok_res.failed_asserts, 0)
    assert_equal(ok_res.indeterminate_checks, 0)

    # Failing `where` constraint: N = -2 fails `N > 0`.
    var p_neg = List[ComptimeValue]()
    p_neg.append(ComptimeValue.int_val(-2))
    var where_fail = instantiate_fn(ctx, fn_id, p_neg, cfg)
    assert_true(where_fail.is_failed(), "N=-2 should fail where N > 0")
    assert_equal(where_fail.failed_constraints, 1)
    assert_equal(where_fail.failed_asserts, 0)
    assert_true(len(where_fail.diagnostics) >= 1)
    assert_equal(where_fail.diagnostics[0].code, String("E_WHERE_CLAUSE"))

    # Passing `where`, failing `comptime assert`: N = 3 passes `N > 0`, fails `N % 2 == 0`.
    var p3 = List[ComptimeValue]()
    p3.append(ComptimeValue.int_val(3))
    var assert_fail = instantiate_fn(ctx, fn_id, p3, cfg)
    assert_true(assert_fail.is_failed(), "N=3 should fail comptime assert N % 2 == 0")
    assert_equal(assert_fail.failed_constraints, 0)
    assert_equal(assert_fail.failed_asserts, 1)
    var saw_assert_diag = False
    for i in range(len(assert_fail.diagnostics)):
        if assert_fail.diagnostics[i].code == "E_COMPTIME_ASSERT":
            saw_assert_diag = True
    assert_true(saw_assert_diag, "expected E_COMPTIME_ASSERT diagnostic")

    # Symbolic param: must return Indeterminate(SYMBOLIC_PARAM), zero false errors.
    var sym_store = built[0].param_exprs.copy()
    var sym_n = sym_store.param_ref(DeclId.INVALID, SymId(UInt32(99)))
    var p_sym = List[ComptimeValue]()
    p_sym.append(ComptimeValue.symbolic_val(sym_n))
    var sym_res = instantiate_fn(ctx, fn_id, p_sym, cfg)
    assert_true(
        sym_res.is_indeterminate(),
        "symbolic N must return Indeterminate instead of failing",
    )
    assert_equal(sym_res.reason, IndeterminateReason.SYMBOLIC_PARAM)
    assert_equal(sym_res.failed_constraints, 0)
    assert_equal(sym_res.failed_asserts, 0)
    assert_equal(sym_res.error_count(), 0)


def main() raises:
    var runner = TestRunner("interp_instantiate")
    runner.run(
        "test_eval_apply_memoization_and_invalidation",
        test_eval_apply_memoization_and_invalidation,
    )
    runner.run(
        "test_eval_comptime_decl_cycle_detection",
        test_eval_comptime_decl_cycle_detection,
    )
    runner.run(
        "test_interp_config_target_and_define_cache_isolation",
        test_interp_config_target_and_define_cache_isolation,
    )
    runner.run(
        "test_real_std_mojoc_base_image_evaluation",
        test_real_std_mojoc_base_image_evaluation,
    )
    runner.run(
        "test_instantiate_fn_where_and_comptime_assert",
        test_instantiate_fn_where_and_comptime_assert,
    )
    runner.finish()
