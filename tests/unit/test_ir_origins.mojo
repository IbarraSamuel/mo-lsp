"""Unit tests for mo_check.ir.origins (5-layer OriginArena, mutability, covers, OriginSet)."""

from std.collections import Dict, List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    parse_filter_arg,
)
from mo_check.ir.ids import DeclId, OriginId, ParamExprId, SliceSpan, TypeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    OriginSetElem,
    meet_mutability,
    mutability_subtypes_to,
)
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.transform import (
    DeclMapSubstHook,
    run_ir_transform_origin,
    run_ir_transform_type,
)
from mo_check.ir.types import (
    AccessPerm,
    FnMetadata,
    OriginAccessRoot,
    OriginAccessSetEntry,
    TypeArena,
    TypeKind,
)


def test_mutability_lattice_and_subtyping() raises:
    var exprs = ParamExprStore()
    var bool_tid = TypeId(0)
    var p_x = exprs.intern(ParamExprNode.param_decl_ref(DeclId(1), bool_tid))
    var p_y = exprs.intern(ParamExprNode.param_decl_ref(DeclId(2), bool_tid))

    def make_and(
        a: ParamExprId, b: ParamExprId
    ) {mut exprs, imm bool_tid} -> ParamExprId:
        var args: List[ParamExprId] = [a, b]
        var sp = exprs.push_args(args)
        return exprs.fold_param_op(ParamOpCode.logical_and, sp, bool_tid)

    assert_true(
        meet_mutability(.imm(), .mut(), make_and) == OriginMutability.imm()
    )
    assert_true(
        meet_mutability(.mut(), .mut(), make_and) == OriginMutability.mut()
    )
    assert_true(
        meet_mutability(.mut(), .parametric(p_x), make_and)
        == OriginMutability.parametric(p_x)
    )
    assert_true(
        meet_mutability(.imm(), .parametric(p_x), make_and)
        == OriginMutability.imm()
    )

    # Subtyping table from 07 §2.1
    assert_true(mutability_subtypes_to(.mut(), .imm(), make_and))
    assert_false(mutability_subtypes_to(.imm(), .mut(), make_and))
    assert_true(mutability_subtypes_to(.mut(), .parametric(p_x), make_and))
    assert_true(mutability_subtypes_to(.parametric(p_x), .imm(), make_and))
    var p_xy = make_and(p_x, p_y)
    assert_true(
        mutability_subtypes_to(.parametric(p_x), .parametric(p_xy), make_and)
    )
    assert_false(
        mutability_subtypes_to(.parametric(p_xy), .parametric(p_x), make_and)
    )


def test_5_layer_canonicalization_and_subtree_rejection() raises:
    var arena = OriginArena(
        StringInterner.SYM_CONSTANTS_FIELD, StringInterner.SYM_SUBTREE_MAGIC
    )
    var interner = StringInterner()
    var sym_y = interner.intern("y")
    var sym_z = interner.intern("z")
    var sym_tag = interner.intern("elt")

    var x_mut = arena.intern_param_decl_ref(DeclId(1), .mut())
    var x_imm = arena.intern_param_decl_ref(DeclId(1), .imm())
    var y_imm = arena.intern_param_decl_ref(DeclId(2), .imm())

    # MutCast identity, folding, and static preservation
    assert_equal(arena.intern_mut_cast(x_mut, .mut()), x_mut)
    var cast_x = arena.intern_mut_cast(x_mut, .imm())
    assert_true(arena.mutability_of(cast_x) == OriginMutability.imm())
    assert_equal(arena.strip_mut_cast(cast_x), x_mut)

    var any_mut = arena.intern_any_origin(.mut())
    var any_imm = arena.intern_any_origin(.imm())
    assert_equal(arena.intern_mut_cast(any_mut, .imm()), any_imm)

    var static_mut = arena.intern_static_origin(.mut())
    var static_cast = arena.intern_mut_cast(static_mut, .imm())
    assert_true(static_cast != arena.intern_static_origin(.imm()))
    assert_true(arena.mutability_of(static_cast) == OriginMutability.imm())

    # Subtree idempotence and mutcast push-out
    var x_sub = arena.intern_subtree(x_mut)
    assert_equal(arena.intern_subtree(x_sub), x_sub)
    var sub_of_cast = arena.intern_subtree(cast_x)
    assert_equal(sub_of_cast, arena.intern_mut_cast(x_sub, .imm()))

    # Field / Interior projection rejections on subtree (direct, casted, union)
    with assert_raises():
        _ = arena.intern_field(x_sub, sym_y)
    with assert_raises():
        _ = arena.intern_interior(x_sub, sym_tag)
    with assert_raises():
        _ = arena.intern_field(sub_of_cast, sym_y)

    # Field distribution inside union & mutcast push-out
    var u_xy = arena.intern_union_typed([x_mut, y_imm], .imm())
    var f_union = arena.intern_field(u_xy, sym_y)
    var f_x = arena.intern_field(x_mut, sym_y)
    var f_y = arena.intern_field(y_imm, sym_y)
    assert_equal(f_union, arena.intern_union_typed([f_x, f_y], .imm()))

    # Union order invariance, untracked elimination, any absorption, generic intern_union
    assert_equal(
        arena.intern_union_typed([y_imm, x_mut], .imm()),
        arena.intern_union_typed([x_mut, y_imm], .imm()),
    )
    var exprs = ParamExprStore()
    var bool_tid = TypeId(0)

    def make_and(
        a: ParamExprId, b: ParamExprId
    ) {mut exprs, imm bool_tid} -> ParamExprId:
        var args: List[ParamExprId] = [a, b]
        var sp = exprs.push_args(args)
        return exprs.fold_param_op(ParamOpCode.logical_and, sp, bool_tid)

    var gen_u = arena.intern_union([x_mut, y_imm], make_and)
    assert_equal(gen_u, arena.intern_union_typed([x_mut, y_imm], .imm()))
    var u_with_sub = arena.intern_union_typed([x_sub, y_imm], .imm())
    with assert_raises():
        _ = arena.intern_interior(u_with_sub, sym_tag)
    var untracked = arena.intern_untracked_origin(.mut())
    assert_equal(
        arena.intern_union_typed(List[OriginId](), .imm()),
        arena.intern_untracked_origin(.imm()),
    )
    assert_equal(arena.intern_union_typed([x_mut, untracked], .mut()), x_mut)
    assert_equal(arena.intern_union_typed([x_mut, any_mut], .imm()), any_imm)

    # Check interior_origin on non-subtree works
    var int_x = arena.intern_interior(x_mut, sym_tag)
    assert_true(int_x.is_valid())
    var f_x_z = arena.intern_field(f_x, sym_z)
    assert_true(f_x_z.is_valid())
    _ = x_imm


def test_subtree_absorption_all_5_cases() raises:
    """Tests all 5 rows of 07-origins-and-interior-origins.md §1.4."""
    var arena = OriginArena()
    var interner = StringInterner()
    var sym_y = interner.intern("y")
    var sym_z = interner.intern("z")

    var x_mut = arena.intern_param_decl_ref(DeclId(10), .mut())
    var x_imm = arena.intern_param_decl_ref(DeclId(10), .imm())

    var x_sub = arena.intern_subtree(x_mut)
    var x_y = arena.intern_field(x_mut, sym_y)
    var x_y_z = arena.intern_field(x_y, sym_z)
    var x_y_sub = arena.intern_subtree(x_y)
    var x_y_z_sub = arena.intern_subtree(x_y_z)
    var x_imm_y = arena.intern_field(x_imm, sym_y)

    # Row 1: {x~, x.y.z} -> x~
    assert_equal(arena.intern_union_typed([x_sub, x_y_z], .mut()), x_sub)

    # Row 2: {x~, x.y~} -> x~
    assert_equal(arena.intern_union_typed([x_sub, x_y_sub], .mut()), x_sub)

    # Row 3: {x.y~, x.y.z~} -> x.y~
    assert_equal(
        arena.intern_union_typed([x_y_sub, x_y_z_sub], .mut()), x_y_sub
    )

    # Row 4: {x.y~, x} -> {x, x.y~} (not absorbed!)
    var row4 = arena.intern_union_typed([x_y_sub, x_mut], .mut())
    assert_true(row4 != x_y_sub and row4 != x_mut)
    if case .origin_union(sp, _) = arena.get(row4):
        assert_equal(sp.count, UInt32(2))
    else:
        assert_true(False)

    # Row 5: {imm x.y, mut x~} -> imm x~ (mutcast<imm>(mut x~))
    var row5 = arena.intern_union_typed([x_imm_y, x_sub], .imm())
    assert_equal(row5, arena.intern_mut_cast(x_sub, .imm()))


def test_covers_origin_set_and_origin_eq() raises:
    var arena = OriginArena()
    var interner = StringInterner()
    var sym_y = interner.intern("y")
    var sym_tag = interner.intern("elt")

    var x_mut = arena.intern_param_decl_ref(DeclId(1), .mut())
    var x_imm = arena.intern_param_decl_ref(DeclId(1), .imm())
    var y_imm = arena.intern_param_decl_ref(DeclId(2), .imm())
    var x_sub = arena.intern_subtree(x_mut)
    var x_y = arena.intern_field(x_mut, sym_y)
    var x_int = arena.intern_interior(x_mut, sym_tag)
    var any_imm = arena.intern_any_origin(.imm())
    var any_mut = arena.intern_any_origin(.mut())
    var untracked_mut = arena.intern_untracked_origin(.mut())
    var static_imm = arena.imm_static_origin()
    var static_leaf_mut = arena.intern_static_origin(.mut())

    # covers ignores mutability
    assert_true(arena.covers(x_imm, x_mut))
    assert_true(arena.covers(x_mut, x_imm))
    assert_true(arena.covers(x_sub, x_y))
    assert_true(arena.covers(x_sub, x_int))
    assert_true(arena.covers(any_imm, x_y))
    assert_true(arena.covers(x_imm, untracked_mut))
    assert_false(arena.covers(untracked_mut, static_imm))
    assert_false(arena.covers(x_mut, y_imm))
    assert_false(arena.covers(OriginId.INVALID, x_mut))
    assert_false(arena.covers(x_mut, OriginId(99999)))

    var u_xy = arena.intern_union_typed([x_mut, y_imm], .imm())
    assert_true(arena.covers(u_xy, x_mut))
    assert_true(arena.covers(u_xy, y_imm))

    # OriginSet preserves per-element mutability: u_xy has (imm, x), (imm, y); x_mut adds (mut, x)
    var set_span = arena.intern_origin_set([u_xy, untracked_mut, x_mut])
    var elems = arena.snapshot_origin_set(set_span)
    assert_equal(len(elems), 3)

    var set_span_dedup = arena.intern_origin_set(
        [u_xy, untracked_mut, arena.intern_mut_cast(x_mut, .imm())]
    )
    assert_equal(len(arena.snapshot_origin_set(set_span_dedup)), 2)

    var explicit_elems: List[OriginSetElem] = [
        OriginSetElem(.mut(), x_mut),
        OriginSetElem(.imm(), y_imm),
    ]
    var set_span2 = arena.intern_origin_set_elems(explicit_elems)
    var snap2 = arena.snapshot_origin_set(set_span2)
    assert_equal(len(snap2), 2)
    var collapsed = arena.intern_origin_set_union(set_span2, .imm())
    assert_equal(collapsed, u_xy)

    # is_simple_constant & eval_origin_eq_constant
    assert_true(arena.is_simple_constant(static_imm))
    assert_true(arena.is_simple_constant(static_leaf_mut))
    assert_true(arena.is_simple_constant(untracked_mut))
    assert_false(arena.is_simple_constant(any_imm))
    assert_false(arena.is_simple_constant(x_mut))

    if case .some(eq_same) = arena.eval_origin_eq_constant(any_imm, any_imm):
        assert_true(eq_same)
    else:
        assert_true(False)
    if case .some(eq_diff_const) = arena.eval_origin_eq_constant(
        static_imm, untracked_mut
    ):
        assert_false(eq_diff_const)
    else:
        assert_true(False)
    assert_true(arena.eval_origin_eq_constant(any_imm, any_mut) is None)
    assert_true(arena.eval_origin_eq_constant(static_imm, x_mut) is None)


def test_origin_element_canonicalization_distribution_and_absorption() raises:
    var arena = OriginArena()
    var exprs = ParamExprStore()
    var types = TypeArena()
    var interner = StringInterner()
    var idx_tid = types.intern(TypeKind.mlir_index_type())
    var pe_0 = exprs.make_int(0, idx_tid)
    var pe_1 = exprs.make_int(1, idx_tid)
    var pe_i = exprs.intern(ParamExprNode.param_decl_ref(DeclId(50), idx_tid))
    var sym_y = interner.intern("y")

    var x_mut = arena.intern_param_decl_ref(DeclId(1), .mut())
    var y_imm = arena.intern_param_decl_ref(DeclId(2), .imm())
    var any_mut = arena.intern_any_origin(.mut())
    var untracked_imm = arena.intern_untracked_origin(.imm())

    # 1. Construction, distinct indices, hash-consing, and nested element projection
    var x0 = arena.intern_element(x_mut, pe_0)
    var x0_dup = arena.intern_element(x_mut, pe_0)
    var x1 = arena.intern_element(x_mut, pe_1)
    var xi = arena.intern_element(x_mut, pe_i)
    assert_equal(x0, x0_dup)
    assert_true(x0 != x1)
    assert_true(x0 != xi)
    assert_true(arena.mutability_of(x0) == OriginMutability.mut())
    assert_false(arena.is_simple_constant(x0))
    if case .origin_element(b0, i0, m0) = arena.get(x0):
        assert_equal(b0, x_mut)
        assert_equal(i0, pe_0)
        assert_true(m0 == OriginMutability.mut())
    else:
        assert_true(False)

    var x01 = arena.intern_element(x0, pe_1)
    assert_true(x01 != x0 and x01 != x1)

    # 2. AnyOrigin and UntrackedOrigin absorb element projections
    assert_equal(arena.intern_element(any_mut, pe_0), any_mut)
    assert_equal(arena.intern_element(untracked_imm, pe_0), untracked_imm)

    # 3. MutCast push-out / peeling
    var cast_x = arena.intern_mut_cast(x_mut, .imm())
    var cast_x0 = arena.intern_element(cast_x, pe_0)
    assert_equal(cast_x0, arena.intern_mut_cast(x0, .imm()))
    assert_true(arena.mutability_of(cast_x0) == OriginMutability.imm())

    # 4. Distribution over origin_union
    var u_xy = arena.intern_union_typed([x_mut, y_imm], .imm())
    var elem_u = arena.intern_element(u_xy, pe_0)
    var y0 = arena.intern_element(y_imm, pe_0)
    assert_equal(elem_u, arena.intern_union_typed([x0, y0], .imm()))

    # 5. Subtree rejection (direct, casted, and inside union)
    var x_sub = arena.intern_subtree(x_mut)
    with assert_raises():
        _ = arena.intern_element(x_sub, pe_0)
    with assert_raises():
        _ = arena.intern_element(arena.intern_mut_cast(x_sub, .imm()), pe_0)
    var u_sub = arena.intern_union_typed([x_sub, y_imm], .imm())
    with assert_raises():
        _ = arena.intern_element(u_sub, pe_0)

    # 6. Union absorption (LITAttrs.cpp:376-400)
    var x0_y = arena.intern_field(x0, sym_y)
    var x_y = arena.intern_field(x_mut, sym_y)
    var x_y_0 = arena.intern_element(x_y, pe_0)
    # {x, x[0]} -> x; {x, x[0].y} -> x; {x.y, x.y[0]} -> x.y
    assert_equal(arena.intern_union_typed([x_mut, x0], .mut()), x_mut)
    assert_equal(arena.intern_union_typed([x_mut, x0_y], .mut()), x_mut)
    assert_equal(arena.intern_union_typed([x_y, x_y_0], .mut()), x_y)
    # Disjoint elements {x[0], x[1]} and field-only {x, x.y} are NOT absorbed
    var u_01 = arena.intern_union_typed([x0, x1], .mut())
    if case .origin_union(sp01, _) = arena.get(u_01):
        assert_equal(sp01.count, UInt32(2))
    else:
        assert_true(False)
    var u_field = arena.intern_union_typed([x_mut, x_y], .mut())
    if case .origin_union(spf, _) = arena.get(u_field):
        assert_equal(spf.count, UInt32(2))
    else:
        assert_true(False)


def test_covers_readonly_all_variants_and_zero_mutation() raises:
    var arena = OriginArena()
    var exprs = ParamExprStore()
    var types = TypeArena()
    var interner = StringInterner()
    var idx_tid = types.intern(TypeKind.mlir_index_type())
    var pe_0 = exprs.make_int(0, idx_tid)
    var pe_1 = exprs.make_int(1, idx_tid)
    var sym_f = interner.intern("f")
    var sym_g = interner.intern("g")
    var sym_tag = interner.intern("elt")

    var x_mut = arena.intern_param_decl_ref(DeclId(1), .mut())
    var x_imm = arena.intern_param_decl_ref(DeclId(1), .imm())
    var y_imm = arena.intern_param_decl_ref(DeclId(2), .imm())
    var pidx0 = arena.intern_param_index_ref(0, 0, .mut())
    var imp0 = arena.intern_implicit_origin_ref(0, 0, .imm())
    var any_imm = arena.intern_any_origin(.imm())
    var static_imm = arena.imm_static_origin()
    var comptime_imm = arena.intern_comptime_origin(.imm())
    var untracked_imm = arena.intern_untracked_origin(.imm())
    var x_cast = arena.intern_mut_cast(x_mut, .imm())
    var x_sub = arena.intern_subtree(x_mut)
    var x_f = arena.intern_field(x_mut, sym_f)
    var x_g = arena.intern_field(x_mut, sym_g)
    var x0 = arena.intern_element(x_mut, pe_0)
    var x1 = arena.intern_element(x_mut, pe_1)
    var x0_f = arena.intern_field(x0, sym_f)
    var x0_1 = arena.intern_element(x0, pe_1)
    var x_int = arena.intern_interior(x_mut, sym_tag)
    var x0_int = arena.intern_interior(x0, sym_tag)
    var u_xy = arena.intern_union_typed([x_mut, y_imm], .imm())
    var u_x0_y = arena.intern_union_typed([x0, y_imm], .imm())

    # Snapshot node count: `covers_readonly` MUST perform zero arena mutation!
    var count_before = arena.count()

    # Self & mutability-insensitive equality
    assert_true(arena.covers_readonly(x_mut, x_mut))
    assert_true(arena.covers_readonly(x_imm, x_mut))
    assert_true(arena.covers_readonly(x_cast, x_mut))
    assert_true(arena.covers_readonly(pidx0, pidx0))
    assert_true(arena.covers_readonly(imp0, imp0))
    assert_true(arena.covers_readonly(static_imm, static_imm))
    assert_true(arena.covers_readonly(comptime_imm, comptime_imm))
    assert_false(arena.covers_readonly(static_imm, comptime_imm))
    assert_false(arena.covers_readonly(pidx0, imp0))

    # AnyOrigin & UntrackedOrigin lattice bounds
    assert_true(arena.covers_readonly(any_imm, x0_f))
    assert_true(arena.covers_readonly(any_imm, x0_int))
    assert_true(arena.covers_readonly(x_mut, untracked_imm))
    assert_true(arena.covers_readonly(x0, untracked_imm))
    assert_false(arena.covers_readonly(untracked_imm, x_mut))
    assert_false(arena.covers_readonly(untracked_imm, x0))

    # origin_element & origin_field projection subsumption
    assert_true(arena.covers_readonly(x_mut, x0))
    assert_true(arena.covers_readonly(x_mut, x0_f))
    assert_true(arena.covers_readonly(x_mut, x0_1))
    assert_true(arena.covers_readonly(x0, x0))
    assert_true(arena.covers_readonly(x0, x0_f))
    assert_true(arena.covers_readonly(x0, x0_1))
    assert_false(arena.covers_readonly(x0, x1))
    assert_false(arena.covers_readonly(x0, x_mut))
    assert_true(arena.covers_readonly(x_mut, x_f))
    assert_false(arena.covers_readonly(x_f, x_g))
    assert_false(arena.covers_readonly(x_f, x_mut))

    # Union distribution
    assert_true(arena.covers_readonly(u_xy, x_mut))
    assert_true(arena.covers_readonly(u_xy, x0))
    assert_true(arena.covers_readonly(u_xy, u_x0_y))
    assert_false(arena.covers_readonly(x_mut, u_xy))
    assert_false(arena.covers_readonly(u_x0_y, u_xy))

    # Subtree & interior_origin
    assert_true(arena.covers_readonly(x_sub, x0))
    assert_true(arena.covers_readonly(x_sub, x0_f))
    assert_true(arena.covers_readonly(x_sub, x0_int))
    assert_true(arena.covers_readonly(x_int, x0_int))
    assert_false(arena.covers_readonly(x_mut, x_int))
    assert_false(arena.covers_readonly(x0_int, x_int))

    # Invalid / out-of-bounds guards
    assert_false(arena.covers_readonly(OriginId.INVALID, x_mut))
    assert_false(arena.covers_readonly(x_mut, OriginId(999999)))

    # Zero arena mutation invariant!
    assert_equal(arena.count(), count_before)


def test_witness_origin_and_access_set_transform() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var t_param = types.intern(TypeKind.param_decl_type(DeclId(10)))
    var t_concrete = types.intern(
        TypeKind.struct_type(DeclId(20), SliceSpan.EMPTY)
    )
    var assoc_d = DeclId(30)

    # Layer 5 witness_origin interning, mutability, covers_readonly, and transform
    var wit_mut = origins.intern_witness_origin(
        t_param, assoc_d, True, OriginMutability.mut()
    )
    var wit_imm = origins.intern_witness_origin(
        t_param, assoc_d, True, OriginMutability.imm()
    )
    var wit_mut_2 = origins.intern_witness_origin(
        t_param, assoc_d, True, OriginMutability.mut()
    )
    assert_equal(wit_mut, wit_mut_2)
    assert_true(origins.mutability_of(wit_mut) == OriginMutability.mut())
    assert_true(origins.mutability_of(wit_imm) == OriginMutability.imm())
    assert_true(origins.covers_readonly(wit_mut, wit_imm))
    assert_true(origins.covers_readonly(wit_imm, wit_mut))
    var wit_field = origins.intern_field(wit_mut, 55, DeclId.INVALID)
    assert_true(origins.covers_readonly(wit_mut, wit_field))
    assert_false(origins.covers_readonly(wit_field, wit_mut))

    var o_formal = origins.intern_param_decl_ref(
        DeclId(40), OriginMutability.mut()
    )
    var o_actual = origins.intern_param_decl_ref(
        DeclId(41), OriginMutability.mut()
    )
    var d_map = Dict[DeclId, ParamExprId]()
    d_map[DeclId(10)] = exprs.make_type(t_concrete)
    d_map[DeclId(40)] = exprs.intern(
        ParamExprNode.value(PValue.origin_val(o_actual))
    )
    var hook = DeclMapSubstHook(d_map)

    var wit_sub = run_ir_transform_origin(
        wit_mut, types, exprs, origins, traits, constraints, hook
    )
    var expected_wit_sub = origins.intern_witness_origin(
        t_concrete, assoc_d, True, OriginMutability.mut()
    )
    assert_equal(wit_sub, expected_wit_sub)

    # Alpha-invariant FnMetadata.access_sets hash-consing & ir/transform substitution
    var imp0 = origins.intern_implicit_origin_ref(0, 0, OriginMutability.mut())
    var imp0_x = origins.intern_field(imp0, 101, DeclId.INVALID)
    var allow_arg0 = types.intern_access_origins([imp0_x])
    var allow_of = types.intern_access_origins(
        [origins.intern_mut_cast(o_formal, OriginMutability.imm())]
    )
    var e1 = OriginAccessSetEntry(OriginAccessRoot.arg_storage(0), allow_arg0)
    var e2 = OriginAccessSetEntry(
        OriginAccessRoot.origin_param(o_formal), allow_of
    )
    var sets_a = types.intern_access_sets([e1, e2])
    var sets_b = types.intern_access_sets([e1, e2])
    assert_equal(sets_a, sets_b)

    var meta1 = FnMetadata(
        False,
        TypeId.INVALID,
        False,
        False,
        False,
        False,
        True,
        False,
        0,
        SliceSpan.EMPTY,
        False,
        -1,
        False,
        SliceSpan.EMPTY,
        FnMetadata.NESTED_UNRESTRICTED,
        sets_a,
    )
    var midx1 = types.intern_fn_metadata(meta1)
    assert_false(types.fn_metadata(midx1).is_nested_ro())
    var fn_tid = types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY, SliceSpan.EMPTY, types.none_type(), midx1
        )
    )
    var fn_sub = run_ir_transform_type(
        fn_tid, types, exprs, origins, traits, constraints, hook
    )
    assert_true(fn_sub != fn_tid)
    var matched_subst = False
    if case .fn_type(_, _, _, sub_midx) = types.get(fn_sub).kind:
        var sub_fm = types.fn_metadata(sub_midx)
        var sv = types.access_set_view(sub_fm.access_sets)
        assert_equal(len(sv), 2)
        if case .origin_param(sub_ro) = sv[1].root:
            assert_equal(sub_ro, o_actual)
            var aov = types.access_origin_view(sv[1].allowed)
            assert_equal(len(aov), 1)
            assert_equal(
                aov[0],
                origins.intern_mut_cast(o_actual, OriginMutability.imm()),
            )
            matched_subst = True
    assert_true(matched_subst)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_ir_origins", filter)
    runner.run(
        "test_mutability_lattice_and_subtyping",
        test_mutability_lattice_and_subtyping,
    )
    runner.run(
        "test_5_layer_canonicalization_and_subtree_rejection",
        test_5_layer_canonicalization_and_subtree_rejection,
    )
    runner.run(
        "test_subtree_absorption_all_5_cases",
        test_subtree_absorption_all_5_cases,
    )
    runner.run(
        "test_covers_origin_set_and_origin_eq",
        test_covers_origin_set_and_origin_eq,
    )
    runner.run(
        "test_origin_element_canonicalization_distribution_and_absorption",
        test_origin_element_canonicalization_distribution_and_absorption,
    )
    runner.run(
        "test_covers_readonly_all_variants_and_zero_mutation",
        test_covers_readonly_all_variants_and_zero_mutation,
    )
    runner.run(
        "test_witness_origin_and_access_set_transform",
        test_witness_origin_and_access_set_transform,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
