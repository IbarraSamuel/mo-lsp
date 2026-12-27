"""Unit tests for `mo_v4.sema_infer`."""

from std.collections import List
from std.sys import argv

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_true,
)
from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    IndeterminateReason,
    StringInterner,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    CONSTRAINT_CONFORMS,
    CONSTRAINT_EQ,
    CONSTRAINT_PROP,
    ConstraintSpec,
    CoreTypeStore,
    ERROR_TYPE_ID,
    PARAM_SPEC_HAS_DEFAULT,
    PARAM_SPEC_INFERRED,
    PARAM_SPEC_KWONLY,
    PARAM_SPEC_NONE,
    PARAM_SPEC_TYPE_PARAM,
    ParamExprId,
    ParamExprStore,
    ParamOpKind,
    ParamSpec,
)
from mo_v4.sema_infer import (
    CallArgType,
    DeferredObligation,
    E_FUEL_EXHAUSTED,
    E_PARAM_CYCLE,
    E_PARAM_MISSING_KWONLY,
    E_PARAM_VALUE_CONFLICT,
    ExplicitParamArg,
    FuelCounter,
    InferenceState,
    MatchFailureKind,
    ParamBinding,
    ParamBindingKind,
    ParamListBindingKind,
    apply_substitutions,
    apply_substitutions_expr,
    bind_param,
    check_body_constraints,
    infer_call_params,
    infer_struct_params,
    lookup_param,
    lookup_param_by_index,
    match_function_types,
    match_param_expr,
    match_param_type,
    solve_deferred_obligations,
    specialize_type,
    specialize_type_for_params,
    specialize_type_with_args,
)


def _make_int_alias(
    mut types: CoreTypeStore,
    mut exprs: ParamExprStore,
    mut strings: StringInterner,
) -> Tuple[TypeId, TypeId]:
    """Create canonical `Int` ALIAS_REF wrapping `SIMD[DType.int64, 1]`."""
    var dt_name = strings.intern("int64")
    var int_name = strings.intern("Int")
    var dt_ty = types.dtype_type(dt_name, UInt32(1))
    var width_1 = exprs.int_const(Int64(1))
    var simd_ty = types.simd_type(dt_ty, width_1)
    var int_alias = types.alias_ref(DeclId(UInt32(100)), int_name, simd_ty)
    return (int_alias, simd_ty)


def test_persistent_branching_no_aliasing() raises:
    var types = CoreTypeStore()
    var strings = StringInterner()
    var sym_t = strings.intern("T")
    var sym_u = strings.intern("U")
    var int_ty = types.int_type(UInt32(64))
    var bool_ty = types.bool_type()
    var str_ty = types.string_literal_type()

    var base = InferenceState()
    var r0 = bind_param(
        base,
        UInt32(0),
        sym_t,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        int_ty,
        types,
        strings,
    )
    assert_true(r0.is_matched(), "base bind T=Int should match")
    var s_root = r0.state.copy()

    # Empty parent must not be mutated.
    assert_false(Bool(lookup_param(base, sym_t)), "base state mutated")
    assert_equal(base.diag_count(), 0)

    # Branch A binds U=Bool, emits a diagnostic, and solves metavar 0.
    var mv_res = s_root.with_fresh_metavar(sym_u, bool_ty)
    var s_a0 = mv_res[0].with_metavar_solution(mv_res[1], bool_ty)
    var ra = bind_param(
        s_a0,
        UInt32(1),
        sym_u,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        bool_ty,
        types,
        strings,
    )
    assert_true(ra.is_matched())
    var s_a = ra.state.with_error("E_TEST_A", String("trial A err"))[0].copy()

    # Branch B binds U=StringLiteral from the exact same s_root.
    var rb = bind_param(
        s_root,
        UInt32(1),
        sym_u,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        str_ty,
        types,
        strings,
    )
    assert_true(rb.is_matched())
    var s_b = rb.state.copy()

    # Branch C fails conflicting T=Bool; dropping it leaves s_root/s_a/s_b intact.
    var rc = bind_param(
        s_root,
        UInt32(0),
        sym_t,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        bool_ty,
        types,
        strings,
    )
    assert_true(rc.is_mismatch())
    assert_equal(rc.outcome.failure_kind, MatchFailureKind.VALUE_CONFLICT)
    assert_equal(len(rc.diags), 1)
    assert_equal(rc.diags[0].code, String(E_PARAM_VALUE_CONFLICT))

    # Zero cross-branch aliasing!
    assert_false(Bool(lookup_param(s_root, sym_u)), "s_root saw U")
    assert_equal(s_root.diag_count(), 0, "s_root saw trial diagnostics")
    assert_equal(s_root.next_metavar_id, UInt32(0), "s_root saw metavar")
    assert_equal(lookup_param(s_a, sym_u).value().type_id, bool_ty)
    assert_equal(s_a.get_metavar(mv_res[1]).value(), bool_ty)
    assert_equal(s_a.diag_count(), 1)
    assert_equal(lookup_param(s_b, sym_u).value().type_id, str_ty)
    assert_false(Bool(s_b.get_metavar(mv_res[1])), "s_b saw metavar from s_a")
    assert_equal(s_b.diag_count(), 0, "s_b saw diagnostic from s_a")

    # Clones share roots structurally in O(1).
    var s_b_clone = s_b.copy()
    assert_true(s_b.shares_bindings_root(s_b_clone))
    assert_true(s_b.shares_metavars_root(s_b_clone))
    assert_true(s_b.shares_deferred_root(s_b_clone))

    # discard_errors suppresses diagnostic collection while still failing.
    var quiet = s_root.with_discard_errors(True)
    var rq = bind_param(
        quiet,
        UInt32(0),
        sym_t,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        bool_ty,
        types,
        strings,
    )
    assert_true(rq.is_mismatch())
    assert_equal(len(rq.diags), 0)
    assert_equal(rq.state.diag_count(), 0)


def test_bind_param_alias_and_unbound() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var alias_pair = _make_int_alias(types, exprs, strings)
    var int_alias = alias_pair[0]
    var simd_ty = alias_pair[1]
    var sym_t = strings.intern("T")
    var sym_u = strings.intern("U")

    # Bind raw SIMD first, then rebind with ALIAS_REF Int -> upgrades to preserve alias!
    var s0 = InferenceState()
    var r1 = bind_param(
        s0,
        UInt32(0),
        sym_t,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        simd_ty,
        types,
        strings,
    )
    assert_true(r1.is_matched())
    var r2 = bind_param(
        r1.state,
        UInt32(0),
        sym_t,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        int_alias,
        types,
        strings,
    )
    assert_true(r2.is_matched(), "alias Int and expanded SIMD should agree")
    var b_t = lookup_param(r2.state, sym_t).value().copy()
    assert_true(types.is_alias(b_t.type_id), "binding must preserve ALIAS_REF")
    assert_equal(types.format_type(b_t.type_id, strings), String("Int"))

    # Explicitly unbound `_` rejects overwriting.
    var s_unb = s0.with_binding(
        ParamBinding.explicitly_unbound(
            UInt32(1), sym_u, ParamBindingKind.TYPE_PARAM
        )
    )
    var r3 = bind_param(
        s_unb,
        UInt32(1),
        sym_u,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        int_alias,
        types,
        strings,
    )
    assert_true(r3.is_mismatch())
    assert_equal(
        r3.outcome.failure_kind, MatchFailureKind.UNBOUND_BUT_INFERRABLE
    )

    # Nonmaterializable IntLiteral materializes to Int alias (+1 implicit conversion).
    var lit_int = types.int_literal_type()
    var r4 = bind_param(
        s0,
        UInt32(0),
        sym_t,
        ParamBindingKind.TYPE_PARAM,
        ParamExprId.INVALID,
        lit_int,
        types,
        strings,
        is_defaulted=False,
        materialize_literals=True,
        int_alias_type=int_alias,
    )
    assert_true(r4.is_matched())
    assert_equal(r4.state.num_implicit_conversions, UInt32(1))
    assert_equal(
        types.format_type(lookup_param(r4.state, sym_t).value().type_id, strings),
        String("Int"),
    )


def test_match_param_type_and_fn_scopes() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var alias_pair = _make_int_alias(types, exprs, strings)
    var int_alias = alias_pair[0]
    var bool_ty = types.bool_type()
    var sym_t = strings.intern("T")
    var sym_u = strings.intern("U")
    var sym_s = strings.intern("S")

    var t_param = types.type_param(DeclId(UInt32(1)), sym_t, UInt16(0), UInt16(0))
    var u_param = types.type_param(DeclId(UInt32(2)), sym_u, UInt16(0), UInt16(1))
    var list_t = types.list_type(t_param)
    var list_int = types.list_type(int_alias)

    var s0 = InferenceState()
    var m1 = match_param_type(s0, list_int, list_t, types, exprs, strings)
    assert_true(m1.is_matched())
    var bound_t = lookup_param_by_index(m1.state, UInt32(0)).value().type_id
    assert_equal(bound_t, int_alias)
    assert_equal(types.format_type(bound_t, strings), String("Int"))

    # Conflicting tuple element fails cleanly.
    var tup_exp_elems = List[TypeId]()
    tup_exp_elems.append(t_param)
    tup_exp_elems.append(t_param)
    var tup_exp = types.tuple_type(tup_exp_elems)

    var tup_bad_elems = List[TypeId]()
    tup_bad_elems.append(int_alias)
    tup_bad_elems.append(bool_ty)
    var tup_bad = types.tuple_type(tup_bad_elems)

    var m_bad = match_param_type(s0, tup_bad, tup_exp, types, exprs, strings)
    assert_true(m_bad.is_mismatch())
    assert_equal(m_bad.outcome.failure_kind, MatchFailureKind.TYPE_CONFLICT)

    # ERROR_TYPE_ID produces INDETERMINATE(UPSTREAM_ERROR) without error cascade.
    var m_err = match_param_type(
        s0, ERROR_TYPE_ID, list_t, types, exprs, strings
    )
    assert_true(m_err.is_indeterminate())
    assert_equal(m_err.outcome.reason, IndeterminateReason.UPSTREAM_ERROR)
    assert_equal(len(m_err.diags), 0)

    # Caller-side symbolic TYPE_PARAM compared against concrete Int -> INDETERMINATE(SYMBOLIC_PARAM).
    var s_param = types.type_param(DeclId(UInt32(3)), sym_s, UInt16(0), UInt16(9))
    var m_sym = match_param_type(s0, s_param, int_alias, types, exprs, strings)
    assert_true(m_sym.is_indeterminate())
    assert_equal(m_sym.outcome.reason, IndeterminateReason.SYMBOLIC_PARAM)

    # match_function_types: non-raising converts to raising when allow_implicit_conversions=True.
    var args = List[TypeId]()
    args.append(int_alias)
    var fn_non_raises = types.fn_type(args, bool_ty, raises=False)
    var fn_raises = types.fn_type(args, bool_ty, raises=True)
    var mf_no = match_function_types(
        s0, fn_non_raises, fn_raises, types, exprs, strings, False
    )
    assert_true(mf_no.is_mismatch())
    var mf_yes = match_function_types(
        s0, fn_non_raises, fn_raises, types, exprs, strings, True
    )
    assert_true(mf_yes.is_matched())
    assert_equal(mf_yes.state.num_implicit_conversions, UInt32(1))
    assert_equal(mf_yes.state.scope_depth, UInt32(0), "scope depth restored")

    # Struct with type arg + value param expr (SIMD width).
    var sym_n = strings.intern("N")
    var db_n = exprs.debruijn(UInt32(0), UInt32(1))
    var c_four = exprs.int_const(Int64(4))
    var dt_f32 = types.dtype_type(strings.intern("float32"), UInt32(2))
    var simd_exp = types.simd_type(u_param, db_n)
    var simd_act = types.simd_type(dt_f32, c_four)
    var ms = match_param_type(s0, simd_act, simd_exp, types, exprs, strings)
    assert_true(ms.is_matched())
    assert_equal(lookup_param_by_index(ms.state, UInt32(1)).value().value_expr, c_four)
    _ = sym_n


def test_match_param_expr_and_defer_retry() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var sym_v = strings.intern("v")
    var sym_u = strings.intern("unknown_fn")

    var s0 = InferenceState()
    var db0 = exprs.debruijn(UInt32(0), UInt32(0))
    var c1 = exprs.int_const(Int64(1))
    var c2 = exprs.int_const(Int64(2))
    var c5 = exprs.int_const(Int64(5))
    var v_plus_1 = exprs.binary(ParamOpKind.ADD, db0, c1)

    # Matching 2 against (v + 1) when v is unbound returns DEPENDS_ON_UNRESOLVED!
    var m_dep = match_param_expr(s0, c2, v_plus_1, exprs, types, strings)
    assert_true(m_dep.outcome.is_depends_on_unresolved())
    assert_equal(m_dep.outcome.param_idx, UInt32(0))

    # Binding v=1 makes (v + 1) fold to 2 and match 2!
    var m_bind = match_param_expr(s0, c1, db0, exprs, types, strings)
    assert_true(m_bind.is_matched())
    var m_ok = match_param_expr(m_bind.state, c2, v_plus_1, exprs, types, strings)
    assert_true(m_ok.is_matched())

    # Mismatch after binding returns VALUE_CONFLICT.
    var m_fail = match_param_expr(m_bind.state, c5, v_plus_1, exprs, types, strings)
    assert_true(m_fail.is_mismatch())
    assert_equal(m_fail.outcome.failure_kind, MatchFailureKind.VALUE_CONFLICT)

    # Named PARAM_REF binding.
    var pr_v = exprs.param_ref(DeclId(UInt32(10)), sym_v, UInt32(2))
    var m_pr = match_param_expr(s0, c5, pr_v, exprs, types, strings)
    assert_true(m_pr.is_matched())
    assert_equal(lookup_param(m_pr.state, sym_v).value().value_expr, c5)

    # UNKNOWN_SYMBOLIC returns INDETERMINATE(SYMBOLIC_PARAM).
    var unk = exprs.unknown_symbolic(sym_u)
    var m_unk = match_param_expr(s0, unk, c2, exprs, types, strings)
    assert_true(m_unk.is_indeterminate())
    assert_equal(m_unk.outcome.reason, IndeterminateReason.SYMBOLIC_PARAM)


def test_generic_specialization_preserves_int_alias() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var alias_pair = _make_int_alias(types, exprs, strings)
    var int_alias = alias_pair[0]
    var sym_t = strings.intern("T")
    var sym_n = strings.intern("N")
    var sym_box = strings.intern("Box")

    var t_param = types.type_param(DeclId(UInt32(1)), sym_t, UInt16(0), UInt16(0))
    var list_t = types.list_type(t_param)
    var db_n = exprs.debruijn(UInt32(0), UInt32(1))
    var arr_t_n = types.array_type(t_param, db_n)

    var p_names = List[SymId]()
    p_names.append(sym_t)
    p_names.append(sym_n)
    var p_decls = List[DeclId]()
    p_decls.append(DeclId(UInt32(1)))
    p_decls.append(DeclId(UInt32(2)))

    var t_args = List[TypeId]()
    t_args.append(int_alias)
    t_args.append(TypeId.INVALID)

    var e_args = List[ParamExprId]()
    e_args.append(ParamExprId.INVALID)
    e_args.append(exprs.int_const(Int64(8)))

    # Direct specialization via specialize_type_with_args preserves `Int` (not `SIMD`).
    var sp_list = specialize_type_with_args(
        list_t, t_args, e_args, p_names, types, exprs
    )
    assert_true(sp_list.is_known())
    var list_str = types.format_type(sp_list.type_id, strings)
    assert_equal(list_str, String("List[Int]"))
    assert_false("SIMD" in list_str, "Int alias collapsed to SIMD!")

    # Parameterized alias wrapper also preserves its name through specialization.
    var box_t_args = List[TypeId]()
    box_t_args.append(t_param)
    var box_e_args = List[ParamExprId]()
    box_e_args.append(db_n)
    var alias_box = types.alias_ref(
        DeclId(UInt32(200)),
        sym_box,
        arr_t_n,
        box_t_args,
        box_e_args,
    )
    var st = InferenceState().with_binding(
        ParamBinding(
            UInt32(0),
            sym_t,
            ParamBindingKind.TYPE_PARAM,
            ParamExprId.INVALID,
            int_alias,
        )
    ).with_binding(
        ParamBinding(
            UInt32(1),
            sym_n,
            ParamBindingKind.VALUE_PARAM,
            exprs.int_const(Int64(4)),
            TypeId.INVALID,
        )
    )
    var sp_box = specialize_type(st, alias_box, types, exprs)
    assert_true(sp_box.is_known())
    assert_true(types.is_alias(sp_box.type_id))
    assert_equal(types.format_type(sp_box.type_id, strings), String("Box[Int]"))
    var box_rec = types.get(sp_box.type_id)
    assert_equal(
        types.format_type(TypeId(box_rec.primary_type), strings),
        String("InlineArray[Int]"),
    )

    # specialize_type_for_params aligns indexed and named bindings cleanly.
    var st_idx = InferenceState().with_binding(
        ParamBinding(
            UInt32(0),
            SymId.INVALID,
            ParamBindingKind.TYPE_PARAM,
            ParamExprId.INVALID,
            int_alias,
        )
    )
    var sp_named = specialize_type_for_params(
        st_idx, list_t, p_names, p_decls, types, exprs
    )
    assert_true(sp_named.is_known())
    assert_equal(types.format_type(sp_named.type_id, strings), String("List[Int]"))


def test_infer_call_params_and_struct_partial() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var alias_pair = _make_int_alias(types, exprs, strings)
    var int_alias = alias_pair[0]
    var sym_s = strings.intern("S")
    var sym_v = strings.intern("v")
    var sym_k = strings.intern("k")

    # struct S[a: Int, b: Int]; def take[v: Int](x: S[v + 1, v]):
    var db0 = exprs.debruijn(UInt32(0), UInt32(0))
    var c1 = exprs.int_const(Int64(1))
    var c4 = exprs.int_const(Int64(4))
    var c5 = exprs.int_const(Int64(5))
    var v_plus_1 = exprs.binary(ParamOpKind.ADD, db0, c1)

    var s_exp_params = List[ParamExprId]()
    s_exp_params.append(v_plus_1)
    s_exp_params.append(db0)
    var s_exp = types.struct_type(
        DeclId(UInt32(50)),
        sym_s,
        List[TypeId](),
        s_exp_params,
    )
    var s_act_params = List[ParamExprId]()
    s_act_params.append(c5)
    s_act_params.append(c4)
    var s_act = types.struct_type(
        DeclId(UInt32(50)),
        sym_s,
        List[TypeId](),
        s_act_params,
    )

    var params = List[ParamSpec]()
    params.append(
        ParamSpec(
            name=sym_v,
            type_id=int_alias,
            default_expr=ParamExprId.INVALID,
            origin=ParamSpec().origin,
            flags=PARAM_SPEC_NONE,
            index=UInt32(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var expected_args = List[TypeId]()
    expected_args.append(s_exp)
    var call_args = List[CallArgType]()
    call_args.append(CallArgType(s_act))

    # Even though arg0 matches (v+1 vs 5) before v is bound, single-param tuple
    # test splits into two args so arg0 defers until arg1 binds v=4!
    var arr_exp_0 = types.array_type(int_alias, v_plus_1)
    var arr_exp_1 = types.array_type(int_alias, db0)
    var arr_act_0 = types.array_type(int_alias, c5)
    var arr_act_1 = types.array_type(int_alias, c4)
    var two_exp = List[TypeId]()
    two_exp.append(arr_exp_0)
    two_exp.append(arr_exp_1)
    var two_act = List[CallArgType]()
    two_act.append(CallArgType(arr_act_0))
    two_act.append(CallArgType(arr_act_1))

    var res = infer_call_params(
        InferenceState(),
        params,
        List[ExplicitParamArg](),
        two_exp,
        two_act,
        List[ConstraintSpec](),
        types,
        exprs,
        strings,
        int_alias_type=int_alias,
    )
    assert_true(res.is_matched(), "deferred arg0 should retry after v=4 binds")
    assert_true(res.verified.is_valid)
    assert_true(res.verified.is_fully_bound())
    assert_equal(res.verified.lookup_name(sym_v).value().value_expr, c4)
    _ = s_exp
    _ = s_act
    _ = expected_args
    _ = call_args

    # Missing kwonly param emits E_PARAM_MISSING_KWONLY.
    var kw_params = List[ParamSpec]()
    kw_params.append(
        ParamSpec(
            name=sym_k,
            type_id=int_alias,
            default_expr=ParamExprId.INVALID,
            origin=ParamSpec().origin,
            flags=PARAM_SPEC_KWONLY,
            index=UInt32(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var res_kw = infer_call_params(
        InferenceState(),
        kw_params,
        List[ExplicitParamArg](),
        List[TypeId](),
        List[CallArgType](),
        List[ConstraintSpec](),
        types,
        exprs,
        strings,
    )
    assert_true(res_kw.is_mismatch())
    assert_equal(len(res_kw.diags), 1)
    assert_equal(res_kw.diags[0].code, String(E_PARAM_MISSING_KWONLY))

    # Default parameter installed when unspecified.
    var def_params = List[ParamSpec]()
    def_params.append(
        ParamSpec(
            name=sym_k,
            type_id=int_alias,
            default_expr=c4,
            origin=ParamSpec().origin,
            flags=PARAM_SPEC_HAS_DEFAULT,
            index=UInt32(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var res_def = infer_call_params(
        InferenceState(),
        def_params,
        List[ExplicitParamArg](),
        List[TypeId](),
        List[CallArgType](),
        List[ConstraintSpec](),
        types,
        exprs,
        strings,
    )
    assert_true(res_def.is_matched())
    assert_equal(res_def.verified.lookup_name(sym_k).value().value_expr, c4)
    assert_true(res_def.verified.lookup_name(sym_k).value().is_defaulted)

    # Struct partial specialization with WITH_ELLIPSIS leaves remaining params unbound.
    var st_params = List[ParamSpec]()
    st_params.append(
        ParamSpec(
            name=sym_v,
            type_id=int_alias,
            default_expr=ParamExprId.INVALID,
            origin=ParamSpec().origin,
            flags=PARAM_SPEC_TYPE_PARAM,
            index=UInt32(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    st_params.append(
        ParamSpec(
            name=sym_k,
            type_id=int_alias,
            default_expr=c4,
            origin=ParamSpec().origin,
            flags=PARAM_SPEC_HAS_DEFAULT | PARAM_SPEC_INFERRED,
            index=UInt32(1),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var exp_only_v = List[ExplicitParamArg]()
    exp_only_v.append(ExplicitParamArg(name=sym_v, type_id=int_alias))
    var res_struct = infer_struct_params(
        InferenceState().with_binding_kind(ParamListBindingKind.WITH_ELLIPSIS),
        st_params,
        exp_only_v,
        List[ConstraintSpec](),
        types,
        exprs,
        strings,
    )
    assert_true(res_struct.is_matched())
    assert_true(res_struct.verified.is_valid)
    assert_false(res_struct.verified.is_fully_bound())
    assert_equal(res_struct.verified.lookup_name(sym_v).value().type_id, int_alias)


def test_deferred_obligations_and_constraints() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var alias_pair = _make_int_alias(types, exprs, strings)
    var int_alias = alias_pair[0]
    var sym_t = strings.intern("T")

    var db0 = exprs.debruijn(UInt32(0), UInt32(0))
    var db1 = exprs.debruijn(UInt32(0), UInt32(1))
    var c3 = exprs.int_const(Int64(3))
    var c5 = exprs.int_const(Int64(5))
    var prop_gt = exprs.binary(ParamOpKind.GT, db0, c3)

    # Chain: db0 == db1, db1 == 5, and constraint (db0 > 3).
    var s = InferenceState()
    s = s.with_deferred(DeferredObligation.for_equality(UInt32(0), db0, db1))
    s = s.with_deferred(DeferredObligation.for_equality(UInt32(1), db1, c5))
    var c_gt = ConstraintSpec()
    c_gt.kind = CONSTRAINT_PROP
    c_gt.prop_expr = prop_gt
    s = s.with_deferred(DeferredObligation.for_constraint(UInt32(2), c_gt))

    var solved = solve_deferred_obligations(s, types, exprs, strings)
    assert_true(solved.is_matched(), "chain equality + prop should resolve")
    assert_equal(lookup_param_by_index(solved.state, UInt32(0)).value().value_expr, c5)
    assert_equal(lookup_param_by_index(solved.state, UInt32(1)).value().value_expr, c5)
    assert_equal(len(solved.state.deferred), 0)
    assert_true(solved.state.is_constraint_discharged(UInt32(2)))

    # False constraint fails cleanly.
    var c_false = ConstraintSpec()
    c_false.kind = CONSTRAINT_PROP
    c_false.prop_expr = exprs.binary(ParamOpKind.LT, db0, c3)
    var false_list = List[ConstraintSpec]()
    false_list.append(c_false)
    var bad_res = check_body_constraints(
        solved.state, false_list, types, exprs, strings
    )
    assert_true(bad_res.is_mismatch())
    assert_equal(len(bad_res.diags), 1)

    # Conformance constraint stays deferred & INDETERMINATE(SYMBOLIC_PARAM) for sema_traits.
    var c_conf = ConstraintSpec()
    c_conf.kind = CONSTRAINT_CONFORMS
    c_conf.lhs_type = int_alias
    c_conf.rhs_type = types.trait_type(DeclId(UInt32(77)), sym_t)
    var conf_list = List[ConstraintSpec]()
    conf_list.append(c_conf)
    var conf_res = check_body_constraints(
        InferenceState(), conf_list, types, exprs, strings
    )
    assert_true(conf_res.is_indeterminate())
    assert_equal(conf_res.outcome.reason, IndeterminateReason.SYMBOLIC_PARAM)
    assert_equal(len(conf_res.state.deferred), 1)


def test_fuel_exhaustion_and_cycle_detection() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var sym_t = strings.intern("T")

    # Deep nested List[List[List[List[List[Int]]]]] with tiny fuel=3 -> E_FUEL_EXHAUSTED!
    var ty = types.int_type(UInt32(64))
    for _ in range(8):
        ty = types.list_type(ty)
    var low_fuel = InferenceState(fuel_limit=UInt32(3))
    var sub_res = apply_substitutions(low_fuel, ty, types, exprs)
    assert_true(sub_res.is_indeterminate())
    assert_equal(sub_res.reason, IndeterminateReason.FUEL_EXHAUSTED)
    assert_true(len(sub_res.diags) >= 1, "must emit E_FUEL_EXHAUSTED diagnostic")
    assert_equal(sub_res.diags[0].code, String(E_FUEL_EXHAUSTED))
    assert_false(sub_res.diags[0].depends_on_indeterminate)

    # Deferred obligation solver fuel exhaustion -> E_FUEL_EXHAUSTED + INDETERMINATE.
    var db0 = exprs.debruijn(UInt32(0), UInt32(0))
    var c1 = exprs.int_const(Int64(1))
    var s_def = InferenceState(fuel_limit=UInt32(2))
    for i in range(5):
        s_def = s_def.with_deferred(
            DeferredObligation.for_equality(UInt32(i), db0, c1)
        )
    var s_ex = solve_deferred_obligations(s_def, types, exprs, strings)
    assert_true(s_ex.is_indeterminate())
    assert_equal(s_ex.outcome.reason, IndeterminateReason.FUEL_EXHAUSTED)
    assert_true(len(s_ex.diags) >= 1)
    assert_equal(s_ex.diags[0].code, String(E_FUEL_EXHAUSTED))

    # Self-referential type substitution T -> List[T] caught as CYCLE!
    var t_param = types.type_param(DeclId(UInt32(1)), sym_t, UInt16(0), UInt16(0))
    var list_t = types.list_type(t_param)
    var cyc_state = InferenceState(fuel_limit=UInt32(256)).with_binding(
        ParamBinding(
            UInt32(0),
            sym_t,
            ParamBindingKind.TYPE_PARAM,
            ParamExprId.INVALID,
            list_t,
        )
    )
    var cyc_res = apply_substitutions(cyc_state, list_t, types, exprs)
    assert_true(cyc_res.is_indeterminate())
    assert_equal(cyc_res.reason, IndeterminateReason.CYCLE)
    assert_true(len(cyc_res.diags) >= 1)
    assert_equal(cyc_res.diags[0].code, String(E_PARAM_CYCLE))

    # Self-referential expr substitution N -> N + 1 caught as CYCLE!
    var n_plus_1 = exprs.binary(ParamOpKind.ADD, db0, c1)
    var cyc_expr_state = InferenceState(fuel_limit=UInt32(256)).with_binding(
        ParamBinding(
            UInt32(0),
            SymId.INVALID,
            ParamBindingKind.VALUE_PARAM,
            n_plus_1,
            TypeId.INVALID,
        )
    )
    var ce_res = apply_substitutions_expr(cyc_expr_state, n_plus_1, exprs)
    assert_true(ce_res.is_indeterminate())
    assert_equal(ce_res.reason, IndeterminateReason.CYCLE)
    assert_true(len(ce_res.diags) >= 1)
    assert_equal(ce_res.diags[0].code, String(E_PARAM_CYCLE))

    # FuelCounter direct check.
    var fc = FuelCounter(UInt32(2))
    var f1 = fc.consume()
    assert_true(f1[1])
    assert_equal(f1[0].remaining, UInt32(1))
    var f2 = f1[0].consume()
    assert_true(f2[1])
    assert_true(f2[0].is_exhausted())
    var f3 = f2[0].consume()
    assert_false(f3[1])
    assert_not_equal(fc, f3[0])


def test_match_param_type_invalid_and_oob_ids() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()
    var int_alias = _make_int_alias(types, exprs, strings)[0]
    var r_inv = match_param_type(
        InferenceState(),
        TypeId.INVALID,
        int_alias,
        types,
        exprs,
        strings,
    )
    assert_true(r_inv.is_indeterminate(), "INVALID actual must return indeterminate")
    var r_oob = match_param_type(
        InferenceState(),
        TypeId(UInt32(999999)),
        int_alias,
        types,
        exprs,
        strings,
    )
    assert_true(r_oob.is_indeterminate(), "OOB actual must return indeterminate")
    var r_oob_exp = match_param_type(
        InferenceState(),
        int_alias,
        TypeId(UInt32(999999)),
        types,
        exprs,
        strings,
    )
    assert_true(r_oob_exp.is_indeterminate(), "OOB expected must return indeterminate")


def test_param_inf_comptime_eval_wiring() raises:
    var types = CoreTypeStore()
    var exprs = ParamExprStore()
    var strings = StringInterner()

    var c2 = exprs.int_const(Int64(2))
    var c3 = exprs.int_const(Int64(3))
    var c5 = exprs.int_const(Int64(5))
    var c6 = exprs.int_const(Int64(6))
    var c10 = exprs.int_const(Int64(10))
    var c0 = exprs.int_const(Int64(0))
    var sum_2_3 = exprs.binary(ParamOpKind.ADD, c2, c3)
    var prod_2_3 = exprs.binary(ParamOpKind.MUL, c2, c3)
    var db0 = exprs.debruijn(UInt32(0), UInt32(0))

    # 1. Closed equality constraint (2 + 3 == 5) -> matched & discharged.
    var s_eq_ok = InferenceState().with_deferred(
        DeferredObligation.for_equality(UInt32(10), sum_2_3, c5)
    )
    var r_eq_ok = solve_deferred_obligations(s_eq_ok, types, exprs, strings)
    assert_true(r_eq_ok.is_matched(), "closed 2+3 == 5 should match")
    assert_true(r_eq_ok.state.is_constraint_discharged(UInt32(10)))

    # 2. Closed false equality constraint (2 + 3 == 6) -> mismatch.
    var s_eq_bad = InferenceState().with_deferred(
        DeferredObligation.for_equality(UInt32(11), sum_2_3, c6)
    )
    var r_eq_bad = solve_deferred_obligations(s_eq_bad, types, exprs, strings)
    assert_true(r_eq_bad.is_mismatch(), "closed 2+3 == 6 should mismatch")
    assert_equal(len(r_eq_bad.diags), 1)

    # 3. Closed CONSTRAINT_PROP (2 * 3 < 10) -> matched; (2 * 3 > 10) -> mismatch.
    var c_lt_ok = ConstraintSpec()
    c_lt_ok.kind = CONSTRAINT_PROP
    c_lt_ok.prop_expr = exprs.binary(ParamOpKind.LT, prod_2_3, c10)
    var r_lt_ok = check_body_constraints(
        InferenceState(), [c_lt_ok], types, exprs, strings
    )
    assert_true(r_lt_ok.is_matched(), "closed 2*3 < 10 should match")

    var c_gt_bad = ConstraintSpec()
    c_gt_bad.kind = CONSTRAINT_PROP
    c_gt_bad.prop_expr = exprs.binary(ParamOpKind.GT, prod_2_3, c10)
    var r_gt_bad = check_body_constraints(
        InferenceState(), [c_gt_bad], types, exprs, strings
    )
    assert_true(r_gt_bad.is_mismatch(), "closed 2*3 > 10 should mismatch")
    assert_equal(len(r_gt_bad.diags), 1)

    # 4. Symbolic equality (db0 + 2 == 5) stays Indeterminate(SYMBOLIC_PARAM), 0 FPs.
    var sym_sum = exprs.binary(ParamOpKind.ADD, db0, c2)
    var s_sym = InferenceState().with_deferred(
        DeferredObligation.for_equality(UInt32(12), sym_sum, c5)
    )
    var r_sym = solve_deferred_obligations(s_sym, types, exprs, strings)
    assert_true(r_sym.is_indeterminate(), "symbolic eq must stay indeterminate")
    assert_equal(r_sym.outcome.reason, IndeterminateReason.SYMBOLIC_PARAM)
    assert_equal(len(r_sym.diags), 0)

    # 5. Closed div-by-zero stays Indeterminate(SYMBOLIC_PARAM) (no crash / no FP).
    var bad_div = exprs.binary(ParamOpKind.DIV, c5, c0)
    var s_div0 = InferenceState().with_deferred(
        DeferredObligation.for_equality(UInt32(13), bad_div, c0)
    )
    var r_div0 = solve_deferred_obligations(s_div0, types, exprs, strings)
    assert_true(r_div0.is_indeterminate(), "div-by-zero eq must stay indeterminate")
    assert_equal(r_div0.outcome.reason, IndeterminateReason.SYMBOLIC_PARAM)
    assert_equal(len(r_div0.diags), 0)


def main() raises:
    var filter = String("")
    var args = argv()
    if len(args) > 1:
        filter = String(args[1])
    var runner = TestRunner("sema_infer", filter)
    runner.run("persistent_branching_no_aliasing", test_persistent_branching_no_aliasing)
    runner.run("bind_param_alias_and_unbound", test_bind_param_alias_and_unbound)
    runner.run("match_param_type_and_fn_scopes", test_match_param_type_and_fn_scopes)
    runner.run("match_param_expr_and_defer_retry", test_match_param_expr_and_defer_retry)
    runner.run(
        "generic_specialization_preserves_int_alias",
        test_generic_specialization_preserves_int_alias,
    )
    runner.run(
        "infer_call_params_and_struct_partial",
        test_infer_call_params_and_struct_partial,
    )
    runner.run(
        "deferred_obligations_and_constraints",
        test_deferred_obligations_and_constraints,
    )
    runner.run(
        "fuel_exhaustion_and_cycle_detection",
        test_fuel_exhaustion_and_cycle_detection,
    )
    runner.run(
        "match_param_type_invalid_and_oob_ids",
        test_match_param_type_invalid_and_oob_ids,
    )
    runner.run(
        "param_inf_comptime_eval_wiring",
        test_param_inf_comptime_eval_wiring,
    )
    runner.finish()
