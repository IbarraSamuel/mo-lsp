"""Unit tests for mo_check.ir.types, mo_check.ir.param_expr, and Pair[U_511, U_511]."""

from std.collections import Dict, ImmSpan, List
from std.memory import bitcast
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from std.time import perf_counter_ns
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.param_expr import CANONICAL_NAN_BITS
from mo_check.ir.types import (
    DynamicMlirArgInfo,
    is_valid_mlir_type_head,
    resolve_mlir_primitive_type,
    validate_dynamic_mlir_type_fragments,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprArena,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    ReflectOpKind,
    SHARED_DAG_SATURATED_CAP,
    compute_unfolded_tree_size,
    saturating_add_capped,
)
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    KGENStructDomain,
    LoweredArgConvention,
    PassingKind,
    TypeArena,
    TypeKind,
)


def test_type_arena_and_metadata_uniqueness() raises:
    var ta = TypeArena()
    var t_type = ta.type_type()
    var t_none = ta.none_type()
    var t_never = ta.never_type()
    var t_dtype = ta.dtype_type()
    var t_str = ta.string_type()
    assert_equal(t_type, ta.intern(TypeKind.type_type()))
    assert_true(t_none != t_never)
    assert_true(t_dtype != t_str)

    # meta_type depth cap > 2 -> type_type(), meta(type_type()) -> non_struct_type()
    var t_int = ta.intern(TypeKind.struct_type(DeclId(1), SliceSpan.EMPTY))
    var t_non_struct = ta.non_struct_type()
    var m1 = ta.make_meta_type(t_int)
    var m2 = ta.make_meta_type(m1)
    var m3 = ta.make_meta_type(m2)
    var m4 = ta.make_meta_type(m3)
    var m5 = ta.make_meta_type(m4)
    assert_true(m1 != t_type)
    assert_true(m2 != t_type)
    assert_equal(m3, t_type)
    assert_equal(m4, t_non_struct)
    assert_equal(m5, t_non_struct)
    assert_equal(ta.intern(TypeKind.meta_type(t_type)), t_non_struct)
    assert_equal(ta.intern(TypeKind.meta_type(t_non_struct)), t_non_struct)

    # trait_intersection sorting, dedup, and 1-element collapse (both make_* and direct intern)
    var tr1 = TraitRefId(10)
    var tr2 = TraitRefId(20)
    var ti_a = ta.make_trait_intersection([tr2, tr1, tr2])
    var ti_b = ta.make_trait_intersection([tr1, tr2])
    assert_equal(ti_a, ti_b)
    var ti_single = ta.make_trait_intersection([tr1, tr1])
    assert_equal(ti_single, ta.intern(TypeKind.trait_type(tr1)))

    var raw_unsorted = ta.intern_trait_ref_slice([tr2, tr1])
    var raw_sorted = ta.intern_trait_ref_slice([tr1, tr2])
    var raw_dups = ta.intern_trait_ref_slice([tr2, tr1, tr2])
    var raw_single_dup = ta.intern_trait_ref_slice([tr2, tr2])
    assert_equal(ta.intern(TypeKind.trait_intersection(raw_unsorted)), ti_b)
    assert_equal(ta.intern(TypeKind.trait_intersection(raw_sorted)), ti_b)
    assert_equal(ta.intern(TypeKind.trait_intersection(raw_dups)), ti_b)
    assert_equal(
        ta.intern(TypeKind.trait_intersection(raw_single_dup)),
        ta.intern(TypeKind.trait_type(tr2)),
    )

    # MOCO-4022 FnMetadata uniqueness via arg_attrs_span
    var p_attr1 = ParamExprId(1)
    var p_attr2 = ParamExprId(2)
    var attr_span1 = ta.intern_param_slice([p_attr1])
    var attr_span2 = ta.intern_param_slice([p_attr2])
    assert_equal(attr_span1, ta.intern_param_slice([p_attr1]))
    assert_true(attr_span1 != attr_span2)

    var meta1 = FnMetadata(
        is_raising=False,
        error_type=t_never,
        is_comptime_only=False,
        is_static=False,
        is_implicit=False,
        is_c_abi=False,
        is_thin=True,
        is_async=False,
        num_implicit_origin_decls=0,
        capture_origins=SliceSpan.EMPTY,
        defines_interior_origins=False,
        named_out_arg_idx=-1,
        allow_legacy_any_origin_fields=False,
        arg_attrs_span=attr_span1,
    )
    var meta2 = meta1
    meta2.arg_attrs_span = attr_span2
    var m_idx1 = ta.intern_fn_metadata(meta1)
    var m_idx2 = ta.intern_fn_metadata(meta2)
    assert_true(m_idx1 != m_idx2)
    assert_true(ta.has_fn_metadata(m_idx1))
    assert_equal(ta.fn_metadata(m_idx1).arg_attrs_span, attr_span1)

    var fn_arg = FnParamSpec(
        1,
        t_int,
        ArgConvention.imm,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var fn_args_span = ta.intern_fn_param_slice([fn_arg])
    var fn1 = ta.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, fn_args_span, t_none, m_idx1)
    )
    var fn2 = ta.intern(
        TypeKind.fn_type(SliceSpan.EMPTY, fn_args_span, t_none, m_idx2)
    )
    assert_true(fn1 != fn2)

    # All slice pools
    var cs = ta.intern_constraint_slice([ConstraintId(1), ConstraintId(2)])
    assert_equal(len(ta.constraint_slice_view(cs)), 2)
    var ts = ta.intern_type_slice([t_int, t_str])
    assert_equal(len(ta.type_slice_view(ts)), 2)

    # LoweredArgConvention helpers
    assert_false(LoweredArgConvention.imm_reg.has_address())
    assert_false(LoweredArgConvention.owned_reg.has_address())
    assert_true(LoweredArgConvention.imm_mem.has_address())
    assert_true(LoweredArgConvention.pack_mut.is_pack())
    if case .some(elt) = LoweredArgConvention.pack_mut.pack_elt_convention():
        assert_true(elt == LoweredArgConvention.mut_mem)
    else:
        assert_true(False)
    assert_true(LoweredArgConvention.from_kgen_code(12) is not None)
    if case .some(unres) = LoweredArgConvention.from_kgen_code(13):
        assert_true(unres == LoweredArgConvention.unresolved)
    else:
        assert_true(False)
    assert_true(LoweredArgConvention.from_kgen_code(14) is None)

    # Rule E1 ErrorType & canonical resolution
    var diag = DiagnosticEngine()
    var d0 = diag.emit("type-mismatch", FileSpan.INVALID, "bad type")
    var t_err = ta.make_error_type(d0)
    assert_true(ta.is_error_type(t_err))
    assert_false(ta.is_error_type(t_int))

    var t_alias = ta.intern(TypeKind.module_type(ModuleId(0)), t_int)
    assert_equal(ta.resolve_canonical(t_alias), t_int)

    # Verify remaining TypeKind arms compile & intern cleanly
    _ = ta.intern(TypeKind.some_trait(ti_a))
    _ = ta.intern(TypeKind.origin_type(OriginMutability.mut()))
    _ = ta.intern(TypeKind.origin_set_type())
    _ = ta.intern(TypeKind.param_index_type(0, 1))
    _ = ta.intern(TypeKind.param_decl_type(DeclId(2)))
    _ = ta.intern(
        TypeKind.type_projection(t_int, DeclId(3), ParamExprId.INVALID)
    )
    _ = ta.intern(
        TypeKind.kgen_struct_type(
            ParamExprId.INVALID,
            ParamExprId.INVALID,
            ParamExprId.INVALID,
            KGENStructDomain.value,
        )
    )
    _ = ta.intern(TypeKind.simd_type(ParamExprId(0), ParamExprId(1)))
    _ = ta.intern(TypeKind.pointer_type(t_int, 0, True))
    _ = ta.intern(TypeKind.mlir_int_type(64, True))
    _ = ta.intern(TypeKind.mlir_index_type())
    _ = ta.intern(TypeKind.pop_int_literal_type())
    _ = ta.intern(TypeKind.pop_float_literal_type())
    _ = ta.intern(TypeKind.non_struct_type())
    _ = ta.intern(TypeKind.ellipsis_type())
    _ = ta.intern(TypeKind.target_type())
    _ = ta.intern(TypeKind.build_info_type())


def test_param_expr_folding_and_sop() raises:
    var store = ParamExprArena()
    var t_int = TypeId(0)
    var t_bool = TypeId(1)

    var c2 = store.make_int(2, t_int)
    var c3 = store.make_int(3, t_int)
    var c4 = store.make_int(4, t_int)
    var c7 = store.make_int(7, t_int)
    var c_neg7 = store.make_int(-7, t_int)
    var c0 = store.make_int(0, t_int)

    # Concrete integer folding
    var sp_4_mod_2 = store.push_args([c4, c2])
    assert_equal(
        store.fold_param_op(ParamOpCode.mod, sp_4_mod_2, t_int),
        store.make_int(0, t_int),
    )
    var sp_ceildiv = store.push_args([c7, c3])
    assert_equal(
        store.fold_param_op(ParamOpCode.ceildiv, sp_ceildiv, t_int),
        store.make_int(3, t_int),
    )
    var sp_neg_ceildiv = store.push_args([c_neg7, c3])
    assert_equal(
        store.fold_param_op(ParamOpCode.ceildiv, sp_neg_ceildiv, t_int),
        store.make_int(-2, t_int),
    )

    # Div-by-zero stays symbolic
    var sp_div0 = store.push_args([c7, c0])
    var div0_pid = store.fold_param_op(ParamOpCode.floordiv, sp_div0, t_int)
    if case .param_op(op, _, _) = store.get(div0_pid):
        assert_true(op == ParamOpCode.floordiv)
    else:
        assert_true(False)

    # Symbolic SOP equivalence: (a + b) * 2 == 2 * b + 2 * a
    var sym_a = store.intern_node(
        ParamExprNode.param_decl_ref(DeclId(1), t_int)
    )
    var sym_b = store.intern_node(
        ParamExprNode.param_decl_ref(DeclId(2), t_int)
    )

    # Symbolic SOP distribution: (a + 1) * (b + 2) == a*b + 2*a + b + 2
    var c1 = store.make_int(1, t_int)
    var a_plus_1 = store.fold_param_op(
        ParamOpCode.add, store.push_args([sym_a, c1]), t_int
    )
    var b_plus_2 = store.fold_param_op(
        ParamOpCode.add, store.push_args([sym_b, c2]), t_int
    )
    var prod_dist = store.fold_param_op(
        ParamOpCode.mul, store.push_args([a_plus_1, b_plus_2]), t_int
    )
    var ab = store.fold_param_op(
        ParamOpCode.mul, store.push_args([sym_a, sym_b]), t_int
    )
    var a2 = store.fold_param_op(
        ParamOpCode.mul, store.push_args([c2, sym_a]), t_int
    )
    var exp_rhs = store.fold_param_op(
        ParamOpCode.add,
        store.push_args(
            [
                store.fold_param_op(
                    ParamOpCode.add, store.push_args([ab, a2]), t_int
                ),
                store.fold_param_op(
                    ParamOpCode.add, store.push_args([sym_b, c2]), t_int
                ),
            ]
        ),
        t_int,
    )
    assert_equal(prod_dist, exp_rhs)

    # Double negation of bool: not(not(x)) == x
    var sym_flag = store.intern_node(
        ParamExprNode.param_decl_ref(DeclId(9), t_bool)
    )
    var not_flag = store.fold_param_op(
        ParamOpCode.logical_not, store.push_args([sym_flag]), t_bool
    )
    var not_not_flag = store.fold_param_op(
        ParamOpCode.logical_not, store.push_args([not_flag]), t_bool
    )
    assert_equal(not_not_flag, sym_flag)

    # Bigint limbs pool & args_view
    var limb_span = store.push_bigint_limbs([UInt32(1), UInt32(2)])
    assert_equal(len(store.bigint_limbs_view(limb_span)), 2)

    var a_plus_b = store.fold_param_op(
        ParamOpCode.add, store.push_args([sym_a, sym_b]), t_int
    )
    var lhs_sop = store.fold_param_op(
        ParamOpCode.mul, store.push_args([a_plus_b, c2]), t_int
    )
    var two_b = store.fold_param_op(
        ParamOpCode.mul, store.push_args([c2, sym_b]), t_int
    )
    var two_a = store.fold_param_op(
        ParamOpCode.mul, store.push_args([c2, sym_a]), t_int
    )
    var rhs_sop = store.fold_param_op(
        ParamOpCode.add, store.push_args([two_b, two_a]), t_int
    )
    assert_equal(lhs_sop, rhs_sop)

    # Cancellation: (a + b) - b == a and a - a == 0
    assert_equal(
        store.fold_param_op(
            ParamOpCode.sub, store.push_args([a_plus_b, sym_b]), t_int
        ),
        sym_a,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.sub, store.push_args([sym_a, sym_a]), t_int
        ),
        c0,
    )

    # Division identities: (x * 4) // 4 == x, (x * 4) % 4 == 0, ceildiv(x * 4, 4) == x
    var x_mul_4 = store.fold_param_op(
        ParamOpCode.mul, store.push_args([sym_a, c4]), t_int
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.floordiv, store.push_args([x_mul_4, c4]), t_int
        ),
        sym_a,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.mod, store.push_args([x_mul_4, c4]), t_int
        ),
        c0,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.ceildiv, store.push_args([x_mul_4, c4]), t_int
        ),
        sym_a,
    )

    # Boolean & Rule E3 short-circuit select
    var diag = DiagnosticEngine()
    var d0 = diag.emit("comptime-error", FileSpan.INVALID, "dead arm error")
    var err_pid = store.make_error_pval(d0)
    var p_true = store.make_bool(True)
    var p_false = store.make_bool(False)
    assert_equal(
        store.fold_param_op(
            ParamOpCode.select, store.push_args([p_true, c7, err_pid]), t_int
        ),
        c7,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_and,
            store.push_args([p_false, err_pid]),
            t_bool,
        ),
        p_false,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_or, store.push_args([p_true, err_pid]), t_bool
        ),
        p_true,
    )
    # Eager error propagation on add
    assert_equal(
        store.fold_param_op(
            ParamOpCode.add, store.push_args([c2, err_pid]), t_int
        ),
        err_pid,
    )

    # Reflexive comparisons & NaN normalization
    assert_equal(
        store.fold_param_op(
            ParamOpCode.eq, store.push_args([sym_a, sym_a]), t_bool
        ),
        p_true,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.lt, store.push_args([sym_a, sym_a]), t_bool
        ),
        p_false,
    )
    assert_equal(
        store.make_float(0x7FF8_0000_0000_0001, TypeId(2)),
        store.make_float(0x7FFF_FFFF_FFFF_FFFF, TypeId(2)),
    )

    # param_identical
    assert_equal(
        store.fold_canon(
            ParamExprNode.param_identical(store.push_args([c2, c3]))
        ),
        p_false,
    )
    assert_equal(
        store.fold_canon(
            ParamExprNode.param_identical(store.push_args([sym_a, sym_a]))
        ),
        p_true,
    )
    _ = ReflectOpKind.type_name


def test_rem_s_ceil_div_u_and_float_nan_regressions() raises:
    var store = ParamExprArena()
    var t_int = TypeId(0)
    var t_bool = TypeId(1)
    var t_f64 = TypeId(2)

    var c0 = store.make_int(0, t_int)
    var c1 = store.make_int(1, t_int)
    var c2 = store.make_int(2, t_int)
    var c3 = store.make_int(3, t_int)
    var c4 = store.make_int(4, t_int)
    var c5 = store.make_int(5, t_int)
    var c_neg1 = store.make_int(-1, t_int)
    var c_neg2 = store.make_int(-2, t_int)
    var c_neg3 = store.make_int(-3, t_int)
    var int64_min = Int64(-9223372036854775807) - 1
    var int64_max = Int64(9223372036854775807)
    var c_min = store.make_int(int64_min, t_int)
    var c_max = store.make_int(int64_max, t_int)

    # Bug 1: rem_s (C/LLVM srem) vs mod (floor modulo)
    assert_equal(
        store.fold_param_op(
            ParamOpCode.rem_s, store.push_args([c_neg3, c2]), t_int
        ),
        c_neg1,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.rem_s, store.push_args([c3, c_neg2]), t_int
        ),
        c1,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.rem_s, store.push_args([c_neg3, c_neg2]), t_int
        ),
        c_neg1,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.rem_s, store.push_args([c_min, c_neg1]), t_int
        ),
        c0,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.mod, store.push_args([c_neg3, c2]), t_int
        ),
        c1,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.mod, store.push_args([c_min, c_neg1]), t_int
        ),
        c0,
    )
    var rem0 = store.fold_param_op(
        ParamOpCode.rem_s, store.push_args([c3, c0]), t_int
    )
    if case .param_op(op, _, _) = store.get(rem0):
        assert_true(op == ParamOpCode.rem_s)
    else:
        assert_true(False)

    # Signed/unsigned div_s, div_u, rem_u parity
    assert_equal(
        store.fold_param_op(
            ParamOpCode.div_s, store.push_args([c_neg3, c2]), t_int
        ),
        c_neg1,
    )
    var divs_ovf = store.fold_param_op(
        ParamOpCode.div_s, store.push_args([c_min, c_neg1]), t_int
    )
    if case .param_op(op, _, _) = store.get(divs_ovf):
        assert_true(op == ParamOpCode.div_s)
    else:
        assert_true(False)
    assert_equal(
        store.fold_param_op(
            ParamOpCode.div_u, store.push_args([c_neg1, c2]), t_int
        ),
        c_max,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.rem_u, store.push_args([c_neg1, c2]), t_int
        ),
        c1,
    )

    # Bug 2: ceil_div_u uses UInt64 and stays symbolic when > INT64_MAX
    assert_equal(
        store.fold_param_op(
            ParamOpCode.ceil_div_u, store.push_args([c5, c2]), t_int
        ),
        c3,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.ceil_div_u, store.push_args([c_neg1, c4]), t_int
        ),
        store.make_int(Int64(1) << 62, t_int),
    )
    var cdu_ovf = store.fold_param_op(
        ParamOpCode.ceil_div_u, store.push_args([c_neg1, c2]), t_int
    )
    if case .param_op(op, _, _) = store.get(cdu_ovf):
        assert_true(op == ParamOpCode.ceil_div_u)
    else:
        assert_true(False)
    var cdu_neg1_div1 = store.fold_param_op(
        ParamOpCode.ceil_div_u, store.push_args([c_neg1, c1]), t_int
    )
    if case .param_op(op, _, _) = store.get(cdu_neg1_div1):
        assert_true(op == ParamOpCode.ceil_div_u)
    else:
        assert_true(False)

    # _extract_mul_factor must NOT fire for ceil_div_u
    var sym_x = store.intern_node(
        ParamExprNode.param_decl_ref(DeclId(7), t_int)
    )
    var x_mul_neg2 = store.fold_param_op(
        ParamOpCode.mul, store.push_args([sym_x, c_neg2]), t_int
    )
    var cdu_sym = store.fold_param_op(
        ParamOpCode.ceil_div_u, store.push_args([x_mul_neg2, c_neg2]), t_int
    )
    assert_true(cdu_sym != sym_x)

    # Bug 3: IEEE-754 float / NaN comparisons never fold NaN == NaN to True
    var p_true = store.make_bool(True)
    var p_false = store.make_bool(False)
    var nan1 = store.make_float(0x7FF8_0000_0000_0001, t_f64)
    var nan2 = store.make_float(0x7FFF_DEAD_BEEF_1234, t_f64)
    var pos0 = store.make_float(0x0000_0000_0000_0000, t_f64)
    var neg0 = store.make_float(0x8000_0000_0000_0000, t_f64)
    var one_f = store.make_float(0x3FF0_0000_0000_0000, t_f64)

    assert_equal(
        store.fold_param_op(
            ParamOpCode.eq, store.push_args([nan1, nan2]), t_bool
        ),
        p_false,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.ne, store.push_args([nan1, nan2]), t_bool
        ),
        p_true,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.lt, store.push_args([nan1, nan2]), t_bool
        ),
        p_false,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.le, store.push_args([nan1, nan2]), t_bool
        ),
        p_false,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.gt, store.push_args([nan1, nan2]), t_bool
        ),
        p_false,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.ge, store.push_args([nan1, nan2]), t_bool
        ),
        p_false,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.eq, store.push_args([pos0, neg0]), t_bool
        ),
        p_true,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.lt, store.push_args([pos0, one_f]), t_bool
        ),
        p_true,
    )
    var f_expr = store.fold_param_op(
        ParamOpCode.add, store.push_args([one_f, nan1]), t_f64
    )
    var eq_f_expr = store.fold_param_op(
        ParamOpCode.eq, store.push_args([f_expr, f_expr]), t_bool
    )
    assert_true(eq_f_expr != p_true)
    var ne_f_expr = store.fold_param_op(
        ParamOpCode.ne, store.push_args([f_expr, f_expr]), t_bool
    )
    assert_true(ne_f_expr != p_false)


def test_pair_u511_dag_perf_and_saturation() raises:
    """T2-E1 / M1 Gate: Pair[U_511, U_511] builds in <50ms with 512 Pair nodes.
    """
    var t0 = perf_counter_ns()
    var ta = TypeArena()
    var exprs = ParamExprStore()

    var pair_decl = DeclId(100)
    var int_decl = DeclId(101)
    var str_decl = DeclId(102)

    var t_int = ta.intern(TypeKind.struct_type(int_decl, SliceSpan.EMPTY))
    var t_string = ta.intern(TypeKind.struct_type(str_decl, SliceSpan.EMPTY))

    var prev = t_int
    for _ in range(512):
        var p_prev = exprs.make_type(prev)
        var params = ta.intern_param_slice([p_prev, p_prev])
        prev = ta.intern(TypeKind.struct_type(pair_decl, params))

    # 1 Int + 1 String + 512 Pair nodes (U_0..U_511) = 514 TypeIds total
    assert_equal(ta.count(), UInt32(514))

    # Re-interning U_511 allocates 0 new nodes
    var p_u510 = exprs.make_type(TypeId(512))
    var reintern_params = ta.intern_param_slice([p_u510, p_u510])
    var reinterned = ta.intern(TypeKind.struct_type(pair_decl, reintern_params))
    assert_equal(reinterned, prev)
    assert_equal(ta.count(), UInt32(514))

    # O(1) structural inequality check
    assert_true(prev != t_string)

    # O(|V|) saturated unfolded tree size without UInt64 overflow
    var memo = Dict[TypeId, UInt64]()
    var tree_sz = compute_unfolded_tree_size(
        prev,
        ImmSpan(ta._nodes),
        ImmSpan(ta._param_id_pool),
        ImmSpan(exprs.nodes),
        memo,
    )
    assert_equal(tree_sz, SHARED_DAG_SATURATED_CAP)
    assert_equal(
        saturating_add_capped(UInt64.max - 1, 100, SHARED_DAG_SATURATED_CAP),
        SHARED_DAG_SATURATED_CAP,
    )

    var elapsed_ns = perf_counter_ns() - t0
    assert_true(elapsed_ns < 50_000_000)


def test_bool_assoc_preserves_short_circuit_order() raises:
    var store = ParamExprArena()
    var t_int = TypeId(0)
    var t_bool = TypeId(1)

    var sym_a = store.intern_node(
        ParamExprNode.param_decl_ref(DeclId(77), t_int)
    )
    var sym_b = store.intern_node(
        ParamExprNode.param_decl_ref(DeclId(78), t_int)
    )
    var c0 = store.make_int(0, t_int)
    var c1 = store.make_int(1, t_int)

    # Pre-intern unsafe RHS before guard LHS so div_gt_0.raw < a_ne_0.raw
    var div_expr = store.fold_param_op(
        ParamOpCode.floordiv, store.push_args([c1, sym_a]), t_int
    )
    var div_gt_0 = store.fold_param_op(
        ParamOpCode.gt, store.push_args([div_expr, c0]), t_bool
    )
    var a_ne_0 = store.fold_param_op(
        ParamOpCode.ne, store.push_args([sym_a, c0]), t_bool
    )
    var a_eq_0 = store.fold_param_op(
        ParamOpCode.eq, store.push_args([sym_a, c0]), t_bool
    )
    assert_true(div_gt_0.raw < a_ne_0.raw)
    assert_true(div_gt_0.raw < a_eq_0.raw)

    # logical_and must keep guard first (args[0] == a_ne_0, args[1] == div_gt_0)
    var and_pid = store.fold_param_op(
        ParamOpCode.logical_and, store.push_args([a_ne_0, div_gt_0]), t_bool
    )
    if case .param_op(op, span, _) = store.get(and_pid):
        assert_true(op == ParamOpCode.logical_and)
        var args = store.args_view(span)
        assert_equal(len(args), 2)
        assert_equal(args[0], a_ne_0)
        assert_equal(args[1], div_gt_0)
    else:
        assert_true(False)

    # logical_or must keep guard first (args[0] == a_eq_0, args[1] == div_gt_0)
    var or_pid = store.fold_param_op(
        ParamOpCode.logical_or, store.push_args([a_eq_0, div_gt_0]), t_bool
    )
    if case .param_op(op, span, _) = store.get(or_pid):
        assert_true(op == ParamOpCode.logical_or)
        var args = store.args_view(span)
        assert_equal(len(args), 2)
        assert_equal(args[0], a_eq_0)
        assert_equal(args[1], div_gt_0)
    else:
        assert_true(False)

    # Assoc dedup preserves first-appearance order: (a_ne_0 and div_gt_0) and a_ne_0 == a_ne_0 and div_gt_0
    var and_dup = store.fold_param_op(
        ParamOpCode.logical_and, store.push_args([and_pid, a_ne_0]), t_bool
    )
    assert_equal(and_dup, and_pid)

    # Distinct 3-way assoc preserves left-to-right order
    var b_gt_0 = store.fold_param_op(
        ParamOpCode.gt, store.push_args([sym_b, c0]), t_bool
    )
    var and_3 = store.fold_param_op(
        ParamOpCode.logical_and, store.push_args([and_pid, b_gt_0]), t_bool
    )
    if case .param_op(op, span, _) = store.get(and_3):
        assert_true(op == ParamOpCode.logical_and)
        var args = store.args_view(span)
        assert_equal(args[0], and_pid)
        assert_equal(args[1], b_gt_0)
    else:
        assert_true(False)

    # Identity & short-circuit edge cases
    var p_true = store.make_bool(True)
    var p_false = store.make_bool(False)
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_and, store.push_args([p_true, div_gt_0]), t_bool
        ),
        div_gt_0,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_and, store.push_args([div_gt_0, p_true]), t_bool
        ),
        div_gt_0,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_and,
            store.push_args([p_false, div_gt_0]),
            t_bool,
        ),
        p_false,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_or, store.push_args([p_true, div_gt_0]), t_bool
        ),
        p_true,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_or, store.push_args([p_false, div_gt_0]), t_bool
        ),
        div_gt_0,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.logical_or, store.push_args([div_gt_0, p_false]), t_bool
        ),
        div_gt_0,
    )
    # LHS div_gt_0 before False must NOT be dropped by constant False on RHS
    var unsafe_then_false = store.fold_param_op(
        ParamOpCode.logical_and, store.push_args([div_gt_0, p_false]), t_bool
    )
    if case .param_op(op, span, _) = store.get(unsafe_then_false):
        assert_true(op == ParamOpCode.logical_and)
        var args = store.args_view(span)
        assert_equal(args[0], div_gt_0)
        assert_equal(args[1], p_false)
    else:
        assert_true(False)


def test_m3b_r7_mlir_prim_types_float_div_and_may_be_float() raises:
    var ta = TypeArena()
    var interner = StringInterner()
    # Valid MLIR primitive & dialect types resolve
    assert_true(Bool(resolve_mlir_primitive_type("f16", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("f32", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("f64", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("bf16", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("none", ta, interner)))
    assert_true(
        Bool(resolve_mlir_primitive_type("!kgen.simd<4, f32>", ta, interner))
    )
    assert_true(
        Bool(resolve_mlir_primitive_type("vector<4xf32>", ta, interner))
    )
    # Invalid / removed dialect types return None (e.g. old !pop.simd, !kgen.index)
    assert_false(
        Bool(resolve_mlir_primitive_type("!pop.simd<4, f32>", ta, interner))
    )
    assert_false(Bool(resolve_mlir_primitive_type("!kgen.index", ta, interner)))
    # Unrecognized bogus MLIR attribute names return None
    assert_false(Bool(resolve_mlir_primitive_type("bogus", ta, interner)))
    assert_false(Bool(resolve_mlir_primitive_type("not_a_type", ta, interner)))

    # IEEE-754 float division 0.0 / 0.0 -> NaN; NaN != NaN is True, NaN == NaN is False
    var t_bool = ta.intern(TypeKind.struct_type(DeclId(2), SliceSpan.EMPTY))
    var t_int = ta.intern(TypeKind.struct_type(DeclId(1), SliceSpan.EMPTY))
    var t_fl = ta.intern(TypeKind.pop_float_literal_type())
    var store = ParamExprStore()
    store.mark_float_literal_type(t_fl)
    var zero_bits = bitcast[DType.uint64](Float64(0.0))
    var one_bits = bitcast[DType.uint64](Float64(1.0))
    var p_zero = store.intern(
        ParamExprNode.value(PValue.float_val(zero_bits, t_fl))
    )
    var p_one = store.intern(
        ParamExprNode.value(PValue.float_val(one_bits, t_fl))
    )

    var nan_expr = store.fold_param_op(
        ParamOpCode.div, store.push_args([p_zero, p_zero]), t_fl
    )
    if case .value(pv) = store.get(nan_expr):
        if case .float_val(bits, _) = pv:
            var fv = bitcast[DType.float64](bits)
            assert_true(fv != fv)
        else:
            assert_true(False)
    else:
        assert_true(False)

    var fl_inf_is_nan = store.fold_param_op(
        ParamOpCode.div, store.push_args([p_one, p_zero]), t_fl
    )
    if case .value(pv) = store.get(fl_inf_is_nan):
        if case .float_val(bits, _) = pv:
            var fv = bitcast[DType.float64](bits)
            assert_true(fv != fv)
        else:
            assert_true(False)
    else:
        assert_true(False)

    var t_f64 = ta.intern(TypeKind.struct_type(DeclId(77), SliceSpan.EMPTY))
    var p_one_f64 = store.intern(
        ParamExprNode.value(PValue.float_val(one_bits, t_f64))
    )
    var p_zero_f64 = store.intern(
        ParamExprNode.value(PValue.float_val(zero_bits, t_f64))
    )
    var inf_expr = store.fold_param_op(
        ParamOpCode.div, store.push_args([p_one_f64, p_zero_f64]), t_f64
    )
    if case .value(pv) = store.get(inf_expr):
        if case .float_val(bits, _) = pv:
            var fv = bitcast[DType.float64](bits)
            assert_true(fv > Float64(1e300))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var nan_eq = store.fold_param_op(
        ParamOpCode.eq, store.push_args([nan_expr, nan_expr]), t_bool
    )
    if case .value(pv) = store.get(nan_eq):
        if case .bool_val(v) = pv:
            assert_false(v)
        else:
            assert_true(False)
    else:
        assert_true(False)

    var nan_ne = store.fold_param_op(
        ParamOpCode.ne, store.push_args([nan_expr, nan_expr]), t_bool
    )
    if case .value(pv) = store.get(nan_ne):
        if case .bool_val(v) = pv:
            assert_true(v)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Symbolic float-marked type must NOT reflexively fold x == x -> True
    var t_flt_opaque = ta.intern(
        TypeKind.mlir_opaque_type(interner.intern("f64"))
    )
    store.mark_may_be_float_type(t_flt_opaque)
    var sym_flt = store.intern(
        ParamExprNode.param_decl_ref(DeclId(991), t_flt_opaque)
    )
    var sym_eq = store.fold_param_op(
        ParamOpCode.eq, store.push_args([sym_flt, sym_flt]), t_bool
    )
    if case .value(_) = store.get(sym_eq):
        assert_true(False)

    # Symbolic Int still reflexively folds x == x -> True
    var sym_int = store.intern(ParamExprNode.param_decl_ref(DeclId(992), t_int))
    var int_eq = store.fold_param_op(
        ParamOpCode.eq, store.push_args([sym_int, sym_int]), t_bool
    )
    if case .value(pv) = store.get(int_eq):
        if case .bool_val(v) = pv:
            assert_true(v)
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_m3b_r8_mlir_width_dialect_validation_bit_xor_and_fl_div_zero() raises:
    var ta = TypeArena()
    var interner = StringInterner()
    # MLIR integer width bounds 0..16777215 and exact dialect/type pairs
    assert_true(Bool(resolve_mlir_primitive_type("i0", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("si0", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("ui0", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("i65536", ta, interner)))
    assert_true(Bool(resolve_mlir_primitive_type("i16777215", ta, interner)))
    assert_false(Bool(resolve_mlir_primitive_type("i16777216", ta, interner)))
    assert_true(
        Bool(resolve_mlir_primitive_type("vector<4 x bf16>", ta, interner))
    )
    assert_true(Bool(resolve_mlir_primitive_type("!llvm.ptr<3>", ta, interner)))
    assert_true(
        Bool(resolve_mlir_primitive_type("!kgen.scalar<si64>", ta, interner))
    )
    assert_true(
        Bool(resolve_mlir_primitive_type("!pop.array<1, Int>", ta, interner))
    )
    assert_false(Bool(resolve_mlir_primitive_type("!kgen.bogus", ta, interner)))
    assert_false(
        Bool(resolve_mlir_primitive_type("!pop.scalar<si64>", ta, interner))
    )
    assert_false(
        Bool(resolve_mlir_primitive_type("!bogus.thing<123>", ta, interner))
    )
    assert_true(is_valid_mlir_type_head("!pop.array<1, "))
    assert_true(is_valid_mlir_type_head("vector<4 x "))
    assert_false(is_valid_mlir_type_head("!kgen.bogus<"))
    assert_false(is_valid_mlir_type_head(""))
    assert_false(is_valid_mlir_type_head("bogus"))

    # ParamOpCode.bit_xor on bool_val
    var t_bool = ta.intern(TypeKind.mlir_int_type(1, False))
    var store = ParamExprStore()
    var p_true = store.make_bool(True)
    var p_false = store.make_bool(False)
    assert_equal(
        store.fold_param_op(
            ParamOpCode.bit_xor, store.push_args([p_true, p_false]), t_bool
        ),
        p_true,
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.bit_xor, store.push_args([p_true, p_true]), t_bool
        ),
        p_false,
    )

    # FloatLiteral div by 0.0 / -0.0 -> NaN; non-FloatLiteral Float64 -> +Inf
    var t_fl = ta.intern(TypeKind.pop_float_literal_type())
    store.mark_float_literal_type(t_fl)

    var t_f64 = ta.intern(TypeKind.struct_type(DeclId(77), SliceSpan.EMPTY))
    var z_bits = bitcast[DType.uint64](Float64(0.0))
    var nz_bits = bitcast[DType.uint64](Float64(-0.0))
    var one_bits = bitcast[DType.uint64](Float64(1.0))
    var fl_one = store.intern(
        ParamExprNode.value(PValue.float_val(one_bits, t_fl))
    )
    var fl_zero = store.intern(
        ParamExprNode.value(PValue.float_val(z_bits, t_fl))
    )
    var fl_nzero = store.intern(
        ParamExprNode.value(PValue.float_val(nz_bits, t_fl))
    )
    var fl_nan = store.fold_param_op(
        ParamOpCode.div, store.push_args([fl_one, fl_zero]), t_fl
    )
    if case .value(pv) = store.get(fl_nan):
        if case .float_val(bits, _) = pv:
            assert_equal(bits, CANONICAL_NAN_BITS)
        else:
            assert_true(False)
    else:
        assert_true(False)
    var fl_nan_neg = store.fold_param_op(
        ParamOpCode.div, store.push_args([fl_one, fl_nzero]), t_fl
    )
    if case .value(pv) = store.get(fl_nan_neg):
        if case .float_val(bits, _) = pv:
            assert_equal(bits, CANONICAL_NAN_BITS)
        else:
            assert_true(False)
    else:
        assert_true(False)
    var f64_one = store.intern(
        ParamExprNode.value(PValue.float_val(one_bits, t_f64))
    )
    var f64_zero = store.intern(
        ParamExprNode.value(PValue.float_val(z_bits, t_f64))
    )
    var f64_inf = store.fold_param_op(
        ParamOpCode.div, store.push_args([f64_one, f64_zero]), t_f64
    )
    if case .value(pv) = store.get(f64_inf):
        if case .float_val(bits, _) = pv:
            var fv = bitcast[DType.float64](bits)
            assert_true(fv > Float64(1e300))
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_m3b_r9_none_n_dynamic_mlir_float_literal_isa_and_simd_may_be_float() raises:
    var ta = TypeArena()
    var interner = StringInterner()
    # !kgen.none and !kgen.none<N>
    assert_true(Bool(resolve_mlir_primitive_type("!kgen.none", ta, interner)))
    assert_true(
        Bool(resolve_mlir_primitive_type("!kgen.none<1>", ta, interner))
    )
    assert_true(
        Bool(resolve_mlir_primitive_type("!kgen.none<0>", ta, interner))
    )
    assert_false(
        Bool(resolve_mlir_primitive_type("!kgen.none<foo>", ta, interner))
    )
    assert_false(
        Bool(resolve_mlir_primitive_type("!kgen.none<>", ta, interner))
    )

    # Dynamic __mlir_type validation
    var t_f32 = resolve_mlir_primitive_type("f32", ta, interner).value()
    var t_int_struct = ta.intern(
        TypeKind.struct_type(DeclId(99), SliceSpan.EMPTY)
    )
    var t_idx = ta.intern(TypeKind.mlir_index_type())

    var ok_vec: List[DynamicMlirArgInfo] = [
        DynamicMlirArgInfo(
            True, "vector<4 x ", None, False, None, False, False, False
        ),
        DynamicMlirArgInfo(False, "", t_f32, False, None, False, False, False),
        DynamicMlirArgInfo(True, ">", None, False, None, False, False, False),
    ]
    assert_false(
        Bool(validate_dynamic_mlir_type_fragments(ok_vec, ta, interner))
    )

    var bad_vec: List[DynamicMlirArgInfo] = [
        DynamicMlirArgInfo(
            True, "vector<4 x ", None, False, None, False, False, False
        ),
        DynamicMlirArgInfo(
            False, "", t_int_struct, False, None, False, False, False
        ),
        DynamicMlirArgInfo(True, ">", None, False, None, False, False, False),
    ]
    assert_true(
        Bool(validate_dynamic_mlir_type_fragments(bad_vec, ta, interner))
    )

    var bad_scalar: List[DynamicMlirArgInfo] = [
        DynamicMlirArgInfo(
            True, "!kgen.scalar<", None, False, None, False, False, False
        ),
        DynamicMlirArgInfo(
            False, "", t_int_struct, False, None, False, False, False
        ),
        DynamicMlirArgInfo(True, ">", None, False, None, False, False, False),
    ]
    assert_true(
        Bool(validate_dynamic_mlir_type_fragments(bad_scalar, ta, interner))
    )

    var ok_arr: List[DynamicMlirArgInfo] = [
        DynamicMlirArgInfo(
            True, "!pop.array<1, ", None, False, None, False, False, False
        ),
        DynamicMlirArgInfo(
            False, "", t_int_struct, False, None, False, False, False
        ),
        DynamicMlirArgInfo(True, ">", None, False, None, False, False, False),
    ]
    assert_false(
        Bool(validate_dynamic_mlir_type_fragments(ok_arr, ta, interner))
    )

    var bad_ptr: List[DynamicMlirArgInfo] = [
        DynamicMlirArgInfo(
            True, "!kgen.pointer<", None, False, None, False, False, False
        ),
        DynamicMlirArgInfo(
            False, "", t_idx, True, Int64(42), False, False, False
        ),
        DynamicMlirArgInfo(True, ">", None, False, None, False, False, False),
    ]
    assert_true(
        Bool(validate_dynamic_mlir_type_fragments(bad_ptr, ta, interner))
    )

    # ParamOpCode.float_literal_isa
    var store = ParamExprStore()
    var t_fl = ta.intern(TypeKind.pop_float_literal_type())
    var t_bool = ta.intern(TypeKind.mlir_int_type(1, False))
    var fl_nan = store.make_float(CANONICAL_NAN_BITS, t_fl)
    var fl_nz = store.make_float(UInt64(0x8000_0000_0000_0000), t_fl)
    var fl_inf = store.make_float(UInt64(0x7FF0_0000_0000_0000), t_fl)
    var fl_one = store.make_float(bitcast[DType.uint64](Float64(1.0)), t_fl)
    assert_equal(
        store.fold_param_op(
            ParamOpCode.float_literal_isa,
            store.push_args([fl_nan, store.make_int(4, t_idx)]),
            t_bool,
        ),
        store.make_bool(True),
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.float_literal_isa,
            store.push_args([fl_nz, store.make_int(1, t_idx)]),
            t_bool,
        ),
        store.make_bool(True),
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.float_literal_isa,
            store.push_args([fl_inf, store.make_int(2, t_idx)]),
            t_bool,
        ),
        store.make_bool(True),
    )
    assert_equal(
        store.fold_param_op(
            ParamOpCode.float_literal_isa,
            store.push_args([fl_one, store.make_int(0, t_idx)]),
            t_bool,
        ),
        store.make_bool(True),
    )

    # Integer simd_val must NOT be marked may_be_float
    var t_simd_i64 = ta.intern(
        TypeKind.simd_type(store.make_int(3, t_idx), store.make_int(2, t_idx))
    )
    var int_simd = store.intern(
        ParamExprNode.value(
            PValue.simd_val(
                store.push_args(
                    [store.make_int(1, t_idx), store.make_int(2, t_idx)]
                ),
                t_simd_i64,
            )
        )
    )
    assert_false(store._may_be_float(int_simd))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_ir_types_param_expr", filter)
    runner.run(
        "test_type_arena_and_metadata_uniqueness",
        test_type_arena_and_metadata_uniqueness,
    )
    runner.run(
        "test_param_expr_folding_and_sop", test_param_expr_folding_and_sop
    )
    runner.run(
        "test_rem_s_ceil_div_u_and_float_nan_regressions",
        test_rem_s_ceil_div_u_and_float_nan_regressions,
    )
    runner.run(
        "test_pair_u511_dag_perf_and_saturation",
        test_pair_u511_dag_perf_and_saturation,
    )
    runner.run(
        "test_bool_assoc_preserves_short_circuit_order",
        test_bool_assoc_preserves_short_circuit_order,
    )
    runner.run(
        "test_m3b_r7_mlir_prim_types_float_div_and_may_be_float",
        test_m3b_r7_mlir_prim_types_float_div_and_may_be_float,
    )
    runner.run(
        "test_m3b_r8_mlir_width_dialect_validation_bit_xor_and_fl_div_zero",
        test_m3b_r8_mlir_width_dialect_validation_bit_xor_and_fl_div_zero,
    )
    runner.run(
        "test_m3b_r9_none_n_dynamic_mlir_float_literal_isa_and_simd_may_be_float",
        test_m3b_r9_none_n_dynamic_mlir_float_literal_isa_and_simd_may_be_float,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
