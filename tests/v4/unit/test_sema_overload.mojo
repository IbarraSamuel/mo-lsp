"""Unit tests for `mo_v4.sema_overload`."""

from std.collections import List, Optional

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base import (
    AnalysisStatus,
    DeclId,
    DiagnosticEngine,
    IndeterminateReason,
    NodeId,
    StringInterner,
    SymId,
    TextSpan,
    TypeId,
)
from mo_v4.core_ir import (
    ArgConvention,
    ERROR_TYPE_ID,
    CoreTypeStore,
    ParamExprStore,
)
from mo_v4.sema_infer import InferenceState, lookup_param
from mo_v4.sema_overload import (
    ASSIGN_DEFAULT,
    ASSIGN_UNSPECIFIED,
    ASSIGN_VARIADIC,
    CallOperand,
    CallSyntax,
    FitnessOrder,
    FitnessValidity,
    IMPLICIT_CONVERSION_WEIGHT_EMPTY_VARARG,
    IMPLICIT_CONVERSION_WEIGHT_EXACT,
    IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE,
    IMPLICIT_CONVERSION_WEIGHT_NONMAT_SELF,
    IMPLICIT_CONVERSION_WEIGHT_NORMAL,
    NAME_CONV_FLOAT_LIT_TO_FLOAT,
    NAME_CONV_IMPLICIT_CTOR,
    NAME_CONV_INDETERMINATE,
    NAME_CONV_INT_LIT_TO_FLOAT,
    NAME_CONV_INT_LIT_TO_INT,
    NAME_CONV_NONE_TO_OPTIONAL,
    NAME_CONV_REJECT,
    NAME_CONV_STRING_LIT_TO_STR,
    NAME_CONV_TRAIT_UPCAST,
    NAME_CONV_VALUE_TO_OPTIONAL,
    NAME_CONV_ZERO_COST_ALIAS,
    OverloadCandidate,
    OverloadFitness,
    OverloadResolutionKind,
    classify_builtin_conversion_names,
    convention_mismatch_penalty,
    evaluate_candidate,
    extract_type_arg,
    match_call_operands,
    name_conv_weight,
    resolve_overload_set,
    strip_outer_parens,
)
from mo_v4.sig import ArgSig, DeclSignature, ParamSig, PassingKind, VariadicKind


def _span(line: Int = 1) -> TextSpan:
    return TextSpan(
        String("test.mojo"), UInt32(0), UInt32(5), UInt32(line), UInt32(1)
    )


def _make_int_alias(
    mut types: CoreTypeStore, mut strings: StringInterner
) -> TypeId:
    var i64 = types.int_type(UInt32(64), False)
    var int_sym = strings.intern("Int")
    return types.alias_ref(DeclId(1), int_sym, i64)


def _make_type_param(
    mut types: CoreTypeStore,
    mut strings: StringInterner,
    name: String,
    index: UInt32,
) -> TypeId:
    var sym = strings.intern(name)
    return types.type_param(DeclId(100 + index), sym, UInt16(0), UInt16(index))


def test_fitness_tier_ordering() raises:
    var exact = OverloadFitness.valid(0, False, 0, 0)
    var exact_generic = OverloadFitness.valid(0, False, 0, 1)
    var exact_conv_mismatch = OverloadFitness.valid(0, False, 1, 0)
    var exact_vararg = OverloadFitness.valid(0, True, 0, 0)
    var nonmat = OverloadFitness.valid(
        IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE, False, 0, 0
    )
    var implicit = OverloadFitness.valid(
        IMPLICIT_CONVERSION_WEIGHT_NORMAL, False, 0, 0
    )

    # Exact beats generic (tier 4: num_param_bindings).
    assert_equal(exact.compare(exact_generic), FitnessOrder.BETTER)
    assert_equal(exact_generic.compare(exact), FitnessOrder.WORSE)
    assert_equal(exact.compare(exact), FitnessOrder.EQUAL)

    # Convention mismatch (tier 3) beats param count (tier 4).
    assert_equal(
        exact_generic.compare(exact_conv_mismatch), FitnessOrder.BETTER
    )

    # Non-variadic (tier 2) beats variadic even when variadic has fewer mismatches/params.
    assert_equal(exact_conv_mismatch.compare(exact_vararg), FitnessOrder.BETTER)
    assert_equal(exact.compare(exact_vararg), FitnessOrder.BETTER)

    # Implicit conversion count (tier 1) beats variadic (tier 2).
    assert_equal(exact_vararg.compare(nonmat), FitnessOrder.BETTER)
    assert_equal(nonmat.compare(implicit), FitnessOrder.BETTER)
    assert_equal(exact.compare(implicit), FitnessOrder.BETTER)

    # Exact upstream convention penalties (`ParamInf.cpp:1765-1797`).
    assert_equal(
        convention_mismatch_penalty(ArgConvention.VAR, False, True, True), 2
    )
    assert_equal(
        convention_mismatch_penalty(ArgConvention.READ, True, False, True), 1
    )
    assert_equal(
        convention_mismatch_penalty(
            ArgConvention.MUT, False, True, True, is_register_passable=True
        ),
        1,
    )
    assert_equal(
        convention_mismatch_penalty(
            ArgConvention.READ, False, True, True, copies_addr_space=True
        ),
        2,
    )
    assert_equal(IMPLICIT_CONVERSION_WEIGHT_EXACT, 0)
    assert_equal(IMPLICIT_CONVERSION_WEIGHT_EMPTY_VARARG, 1)
    assert_equal(IMPLICIT_CONVERSION_WEIGHT_NONMAT_SELF, 2)


def test_operand_matching_pos_kw_defaults_variadics() raises:
    var sp = _span(1)
    var strings = StringInterner()

    # def f(a: Int, /, b: Int = 10, *args: Int, c: Int, **kwargs: Int)
    var args = List[ArgSig]()
    args.append(ArgSig("a", "Int", passing_kind=PassingKind.POS_ONLY))
    args.append(
        ArgSig(
            "b",
            "Int",
            default_expr="10",
            passing_kind=PassingKind.POS_OR_KW,
        )
    )
    args.append(
        ArgSig(
            "args",
            "Int",
            passing_kind=PassingKind.POS_OR_KW,
            variadic_kind=VariadicKind.POS_VARARG,
            is_variadic=True,
        )
    )
    args.append(ArgSig("c", "Int", passing_kind=PassingKind.KW_ONLY))
    args.append(
        ArgSig(
            "kwargs",
            "Int",
            passing_kind=PassingKind.KW_ONLY,
            variadic_kind=VariadicKind.KW_VARARG,
            is_variadic=True,
        )
    )

    # Valid: f(1, 2, 3, 4, c=5, x=6)
    var ops = List[CallOperand]()
    ops.append(CallOperand(NodeId(1), span=sp))
    ops.append(CallOperand(NodeId(2), span=sp))
    ops.append(CallOperand(NodeId(3), span=sp))
    ops.append(CallOperand(NodeId(4), span=sp))
    ops.append(CallOperand(NodeId(5), name_str="c", span=sp))
    ops.append(CallOperand(NodeId(6), name_str="x", span=sp))
    var res = match_call_operands(
        args, ops, sp, strings=Optional(strings.copy())
    )
    assert_true(res.ok, "expected complex pos/kw/variadic call to match")
    assert_equal(res.arg_to_operand[0], 0)
    assert_equal(res.arg_to_operand[1], 1)
    assert_equal(res.arg_to_operand[2], ASSIGN_VARIADIC)
    assert_equal(len(res.pos_variadic_idxs), 2)
    assert_equal(res.pos_variadic_idxs[0], 2)
    assert_equal(res.pos_variadic_idxs[1], 3)
    assert_equal(res.arg_to_operand[3], 4)
    assert_equal(res.arg_to_operand[4], ASSIGN_VARIADIC)
    assert_equal(len(res.kw_variadic_idxs), 1)
    assert_equal(res.kw_variadic_idxs[0], 5)

    # Keyword before positional: def g(a: Int, kw: Int) called as g(kw=42, 7)
    var g_args = List[ArgSig]()
    g_args.append(ArgSig("a", "Int", passing_kind=PassingKind.POS_OR_KW))
    g_args.append(ArgSig("kw", "Int", passing_kind=PassingKind.POS_OR_KW))
    var g_ops = List[CallOperand]()
    g_ops.append(CallOperand(NodeId(10), name_str="kw", span=sp))
    g_ops.append(CallOperand(NodeId(11), span=sp))
    var g_res = match_call_operands(g_args, g_ops, sp)
    assert_true(g_res.ok, "expected g(kw=42, 7) to match per CallOperands.cpp")
    assert_equal(g_res.arg_to_operand[0], 1)
    assert_equal(g_res.arg_to_operand[1], 0)

    # Default argument used when omitted.
    var d_args = List[ArgSig]()
    d_args.append(ArgSig("a", "Int", passing_kind=PassingKind.POS_ONLY))
    d_args.append(
        ArgSig(
            "b", "Int", default_expr="99", passing_kind=PassingKind.POS_OR_KW
        )
    )
    var d_ops = List[CallOperand]()
    d_ops.append(CallOperand(NodeId(20), span=sp))
    var d_res = match_call_operands(d_args, d_ops, sp)
    assert_true(d_res.ok)
    assert_equal(d_res.arg_to_operand[0], 0)
    assert_equal(d_res.arg_to_operand[1], ASSIGN_DEFAULT)

    # Positional-only arg passed by keyword must fail.
    var po_ops = List[CallOperand]()
    po_ops.append(CallOperand(NodeId(21), span=sp))
    po_ops.append(CallOperand(NodeId(22), name_str="a", span=sp))
    var po_res = match_call_operands(d_args, po_ops, sp)
    assert_false(po_res.ok)
    assert_true(Bool(po_res.error_diag))
    assert_true(
        "unexpected keyword argument 'a'" in po_res.error_diag.value().message
    )
    assert_equal(len(po_res.error_diag.value().notes), 1)
    assert_true("positional-only" in po_res.error_diag.value().notes[0].message)

    # Keyword-only arg passed positionally must fail.
    var kw_args = List[ArgSig]()
    kw_args.append(ArgSig("a", "Int", passing_kind=PassingKind.POS_OR_KW))
    kw_args.append(ArgSig("b", "Int", passing_kind=PassingKind.KW_ONLY))
    var kw_ops = List[CallOperand]()
    kw_ops.append(CallOperand(NodeId(30), span=sp))
    kw_ops.append(CallOperand(NodeId(31), span=sp))
    var kw_res = match_call_operands(kw_args, kw_ops, sp)
    assert_false(kw_res.ok)
    assert_true(
        "missing required argument: 'b'" in kw_res.error_diag.value().message
    )

    # Combining ** unpack with another keyword arg must fail.
    var kk_args = List[ArgSig]()
    kk_args.append(
        ArgSig(
            "kwargs",
            "Int",
            passing_kind=PassingKind.KW_ONLY,
            variadic_kind=VariadicKind.KW_VARARG,
            is_variadic=True,
        )
    )
    var kk_ops = List[CallOperand]()
    kk_ops.append(CallOperand(NodeId(40), is_double_starred=True, span=sp))
    kk_ops.append(CallOperand(NodeId(41), name_str="x", span=sp))
    var kk_res = match_call_operands(kk_args, kk_ops, sp)
    assert_false(kk_res.ok)
    assert_true(
        "combining a '**' unpack with other keyword arguments"
        in kk_res.error_diag.value().message
    )

    # Unpacking *pack into a non-variadic argument must fail.
    var nv_args = List[ArgSig]()
    nv_args.append(ArgSig("a", "Int"))
    var nv_ops = List[CallOperand]()
    nv_ops.append(CallOperand(NodeId(42), is_starred=True, span=sp))
    var nv_res = match_call_operands(nv_args, nv_ops, sp)
    assert_false(nv_res.ok)
    assert_true(
        "unpack is only supported when the callee accepts a variadic"
        in nv_res.error_diag.value().message
    )


def test_self_receiver_and_conventions() raises:
    var sp = _span(2)

    # Static method strips leading `self` operand.
    var s_args = List[ArgSig]()
    s_args.append(ArgSig("x", "Int"))
    var s_ops = List[CallOperand]()
    s_ops.append(CallOperand(NodeId(1), is_self=True, span=sp))
    s_ops.append(CallOperand(NodeId(2), span=sp))
    var s_res = match_call_operands(
        s_args, s_ops, sp, is_static_method=True, has_self_operand=True
    )
    assert_true(s_res.ok)
    assert_true(s_res.self_stripped)
    assert_equal(s_res.arg_to_operand[0], 1)

    # Constructor `TYPE_CALL` synthesizes `out self`.
    var init_args = List[ArgSig]()
    init_args.append(
        ArgSig("self", "Foo", convention=ArgConvention.OUT, is_self=True)
    )
    init_args.append(ArgSig("v", "Int"))
    var init_ops = List[CallOperand]()
    init_ops.append(CallOperand(NodeId(3), span=sp))
    var init_res = match_call_operands(
        init_args, init_ops, sp, syntax=CallSyntax.TYPE_CALL
    )
    assert_true(init_res.ok)
    assert_equal(init_res.arg_to_operand[0], ASSIGN_UNSPECIFIED)
    assert_equal(init_res.arg_to_operand[1], 0)

    # `mut` rejects rvalue and immutable lvalue, accepts mutable lvalue.
    var mut_args = List[ArgSig]()
    mut_args.append(ArgSig("x", "Int", convention=ArgConvention.MUT))
    var rval_ops = List[CallOperand]()
    rval_ops.append(CallOperand(NodeId(4), is_rvalue=True, span=sp))
    assert_false(match_call_operands(mut_args, rval_ops, sp).ok)

    var imm_ops = List[CallOperand]()
    imm_ops.append(
        CallOperand(NodeId(5), is_rvalue=False, is_mutable=False, span=sp)
    )
    assert_false(match_call_operands(mut_args, imm_ops, sp).ok)

    var mut_ops = List[CallOperand]()
    mut_ops.append(
        CallOperand(
            NodeId(6),
            convention=ArgConvention.MUT,
            is_rvalue=False,
            is_mutable=True,
            is_mvalue=True,
            span=sp,
        )
    )
    assert_true(match_call_operands(mut_args, mut_ops, sp).ok)

    # `deinit` rejects `IMM_REF`, accepts `VAR`/`RVALUE`.
    var d_args = List[ArgSig]()
    d_args.append(ArgSig("x", "Int", convention=ArgConvention.DEINIT))
    var imm_ref_ops = List[CallOperand]()
    imm_ref_ops.append(
        CallOperand(
            NodeId(7),
            convention=ArgConvention.IMM_REF,
            is_rvalue=False,
            is_mvalue=True,
            span=sp,
        )
    )
    assert_false(match_call_operands(d_args, imm_ref_ops, sp).ok)
    var owned_ops = List[CallOperand]()
    owned_ops.append(
        CallOperand(
            NodeId(8), convention=ArgConvention.VAR, is_rvalue=True, span=sp
        )
    )
    assert_true(match_call_operands(d_args, owned_ops, sp).ok)

    # `ref` records `needs_origin_idxs` for RValue; `mut ref` rejects RValue.
    var ref_args = List[ArgSig]()
    ref_args.append(ArgSig("x", "Int", convention=ArgConvention.REF))
    var rr_ops = List[CallOperand]()
    rr_ops.append(
        CallOperand(NodeId(9), is_rvalue=True, is_mvalue=False, span=sp)
    )
    var rr_res = match_call_operands(ref_args, rr_ops, sp)
    assert_true(rr_res.ok)
    assert_equal(len(rr_res.needs_origin_idxs), 1)
    assert_equal(rr_res.needs_origin_idxs[0], 0)

    var mref_args = List[ArgSig]()
    mref_args.append(
        ArgSig("x", "Int", convention=ArgConvention.REF, ref_prefix="mut")
    )
    assert_false(match_call_operands(mref_args, rr_ops, sp).ok)


def test_overload_ranking_and_ambiguity() raises:
    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var sp = _span(3)
    var int_ty = _make_int_alias(types, strings)
    var bool_ty = types.bool_type()
    var int_lit_ty = types.int_literal_type()
    var f64_ty = types.float_type(UInt32(64))
    var t_param = _make_type_param(types, strings, "T", UInt32(0))

    # Build 4 candidates for `foo`:
    # 1. foo(*args: Int) -> variadic
    var s_var = DeclSignature("foo", decl_id=DeclId(10))
    s_var.args.append(
        ArgSig(
            "args",
            "Int",
            type_id=int_ty,
            variadic_kind=VariadicKind.POS_VARARG,
            is_variadic=True,
        )
    )
    # 2. foo[T](x: T) -> generic
    var s_gen = DeclSignature("foo", decl_id=DeclId(11))
    s_gen.params.append(ParamSig("T"))
    s_gen.args.append(ArgSig("x", "T", type_id=t_param))
    # 3. foo(x: Float64) -> implicit conversion from Int
    var s_imp = DeclSignature("foo", decl_id=DeclId(12))
    s_imp.args.append(ArgSig("x", "Float64", type_id=f64_ty))
    var imp_from = List[TypeId]()
    imp_from.append(int_ty)
    # 4. foo(x: Int) -> exact match
    var s_exact = DeclSignature("foo", decl_id=DeclId(13))
    s_exact.args.append(ArgSig("x", "Int", type_id=int_ty))

    var base = InferenceState()
    var ops = List[CallOperand]()
    ops.append(CallOperand(NodeId(1), type_id=int_ty, span=sp))

    # All 4: exact wins over implicit, generic, variadic.
    var c_all = List[OverloadCandidate]()
    c_all.append(OverloadCandidate(s_var.copy()))
    c_all.append(OverloadCandidate(s_gen.copy()))
    c_all.append(
        OverloadCandidate(s_imp.copy(), implicit_convertible_from=imp_from)
    )
    c_all.append(OverloadCandidate(s_exact.copy()))
    var r1 = resolve_overload_set(
        "foo", c_all, ops, base, types, params, strings, sp
    )
    assert_true(
        r1.is_selected(), String(t"r1 expected selected, got {r1.kind}")
    )
    assert_equal(r1.selected_decl(), DeclId(13), "r1 exact")

    # Without exact: generic (0 convs, 1 param) beats variadic (0 convs, vararg) and implicit (2 convs).
    var c_no_exact = List[OverloadCandidate]()
    c_no_exact.append(OverloadCandidate(s_var.copy()))
    c_no_exact.append(
        OverloadCandidate(s_imp.copy(), implicit_convertible_from=imp_from)
    )
    c_no_exact.append(OverloadCandidate(s_gen.copy()))
    var r2 = resolve_overload_set(
        "foo", c_no_exact, ops, base, types, params, strings, sp
    )
    assert_true(
        r2.is_selected(), String(t"r2 expected selected, got {r2.kind}")
    )
    assert_equal(r2.selected_decl(), DeclId(11), "r2 generic")

    # Without exact and generic: variadic (0 convs, vararg) beats implicit (2 convs).
    var c_var_vs_imp = List[OverloadCandidate]()
    c_var_vs_imp.append(
        OverloadCandidate(s_imp.copy(), implicit_convertible_from=imp_from)
    )
    c_var_vs_imp.append(OverloadCandidate(s_var.copy()))
    var r3 = resolve_overload_set(
        "foo", c_var_vs_imp, ops, base, types, params, strings, sp
    )
    assert_true(
        r3.is_selected(), String(t"r3 expected selected, got {r3.kind}")
    )
    assert_equal(r3.selected_decl(), DeclId(10), "r3 variadic")

    # IntLiteral prefers Int (nonmaterializable=1) over implicit Bool (2).
    var lit_ops = List[CallOperand]()
    lit_ops.append(CallOperand(NodeId(2), type_id=int_lit_ty, span=sp))
    var s_lit_imp = DeclSignature("foo", decl_id=DeclId(14))
    s_lit_imp.args.append(ArgSig("x", "Bool", type_id=bool_ty))
    var lit_imp_from = List[TypeId]()
    lit_imp_from.append(int_lit_ty)
    var c_lit = List[OverloadCandidate]()
    c_lit.append(OverloadCandidate(s_exact.copy()))
    c_lit.append(
        OverloadCandidate(s_lit_imp^, implicit_convertible_from=lit_imp_from)
    )
    var r_lit = resolve_overload_set(
        "foo", c_lit, lit_ops, base, types, params, strings, sp
    )
    assert_true(
        r_lit.is_selected(),
        String(t"r_lit expected selected, got {r_lit.kind}"),
    )
    assert_equal(r_lit.selected_decl(), DeclId(13), "r_lit nonmat vs implicit")

    # Ambiguous tie between two identical implicit conversions.
    var s_imp2 = DeclSignature("bar", decl_id=DeclId(21))
    s_imp2.args.append(ArgSig("x", "Bool", type_id=bool_ty))
    var s_imp1 = DeclSignature("bar", decl_id=DeclId(20))
    s_imp1.args.append(ArgSig("x", "Float64", type_id=f64_ty))
    var c_amb = List[OverloadCandidate]()
    c_amb.append(OverloadCandidate(s_imp1^, implicit_convertible_from=imp_from))
    c_amb.append(OverloadCandidate(s_imp2^, implicit_convertible_from=imp_from))
    var r_amb = resolve_overload_set(
        "bar", c_amb, ops, base, types, params, strings, sp
    )
    assert_true(
        r_amb.is_ambiguous(),
        String(t"r_amb expected ambiguous, got {r_amb.kind}"),
    )
    assert_equal(len(r_amb.candidates), 2)
    assert_true(len(r_amb.diags) > 0, "r_amb expected diag")
    assert_true(
        "ambiguous call to 'bar'" in r_amb.diags[0].message,
        r_amb.diags[0].message,
    )
    assert_true(
        "1 implicit conversion" in r_amb.diags[0].message,
        r_amb.diags[0].message,
    )

    # Non-static beats static on tie; explicit beats @implicit on tie.
    var s_stat = DeclSignature("m", decl_id=DeclId(30))
    s_stat.is_static = True
    s_stat.args.append(ArgSig("x", "Int", type_id=int_ty))
    var s_inst = DeclSignature("m", decl_id=DeclId(31))
    s_inst.args.append(ArgSig("x", "Int", type_id=int_ty))
    var c_st = List[OverloadCandidate]()
    c_st.append(OverloadCandidate(s_stat^, is_static=True))
    c_st.append(OverloadCandidate(s_inst^, is_static=False))
    var r_st = resolve_overload_set(
        "m", c_st, ops, base, types, params, strings, sp
    )
    assert_true(
        r_st.is_selected(), String(t"r_st expected selected, got {r_st.kind}")
    )
    assert_equal(r_st.selected_decl(), DeclId(31), "r_st non-static wins")

    # Non-@implicit ctor rejected under IMPLICIT_CONVERT syntax.
    var c_ic = List[OverloadCandidate]()
    c_ic.append(OverloadCandidate(s_exact.copy(), is_implicit=False))
    var r_ic = resolve_overload_set(
        "Int",
        c_ic,
        ops,
        base,
        types,
        params,
        strings,
        sp,
        syntax=CallSyntax.IMPLICIT_CONVERT,
    )
    assert_true(
        r_ic.is_no_viable(), String(t"r_ic expected no_viable, got {r_ic.kind}")
    )
    assert_true(
        "cannot implicitly convert" in r_ic.diags[0].message,
        r_ic.diags[0].message,
    )


def test_persistent_trial_isolation() raises:
    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var sp = _span(4)
    var int_ty = _make_int_alias(types, strings)
    var bool_ty = types.bool_type()
    var str_ty = types.struct_type(DeclId(50), strings.intern("String"))

    var t_sym = strings.intern("T")
    var u_sym = strings.intern("U")
    var t_ty = types.type_param(DeclId(60), t_sym, UInt16(0), UInt16(0))
    var u_ty = types.type_param(DeclId(61), u_sym, UInt16(0), UInt16(0))

    # Candidate 1 binds T = String on arg 0, then FAILS on arg 1 (Int vs Bool).
    var s1 = DeclSignature("pick", decl_id=DeclId(40))
    s1.params.append(ParamSig("T"))
    s1.args.append(ArgSig("x", "T", type_id=t_ty))
    s1.args.append(ArgSig("y", "Int", type_id=int_ty))
    var syms1 = List[SymId]()
    syms1.append(t_sym)

    # Candidate 2 binds U = String on arg 0 and SUCCEEDS on arg 1 (Bool == Bool).
    var s2 = DeclSignature("pick", decl_id=DeclId(41))
    s2.params.append(ParamSig("U"))
    s2.args.append(ArgSig("x", "U", type_id=u_ty))
    s2.args.append(ArgSig("y", "Bool", type_id=bool_ty))
    s2.return_type_id = u_ty
    var syms2 = List[SymId]()
    syms2.append(u_sym)

    var base = InferenceState()
    var ops = List[CallOperand]()
    ops.append(CallOperand(NodeId(1), type_id=str_ty, span=sp))
    ops.append(CallOperand(NodeId(2), type_id=bool_ty, span=sp))

    var cands = List[OverloadCandidate]()
    cands.append(OverloadCandidate(s1^, param_sym_ids=syms1))
    cands.append(OverloadCandidate(s2^, param_sym_ids=syms2))

    var res = resolve_overload_set(
        "pick", cands, ops, base, types, params, strings, sp
    )
    assert_true(res.is_selected())
    assert_equal(res.selected_decl(), DeclId(41))
    assert_equal(res.selected_return_type(), str_ty)

    # Base state must remain completely untouched (zero mutation across trials).
    assert_false(Bool(lookup_param(base, t_sym)))
    assert_false(Bool(lookup_param(base, u_sym)))
    assert_equal(base.diag_count(), 0)

    # Winner state has U = String and MUST NOT contain loser's T = String binding!
    ref winner = res.selected.value()
    assert_false(Bool(lookup_param(winner.state, t_sym)))
    var u_bind = lookup_param(winner.state, u_sym)
    assert_true(Bool(u_bind))
    assert_equal(u_bind.value().type_id, str_ty)
    assert_equal(winner.state.diag_count(), 0)


def test_indeterminate_suppression() raises:
    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var sp = _span(5)
    var int_ty = _make_int_alias(types, strings)
    var f64_ty = types.float_type(UInt32(64))

    var s_inc = DeclSignature("h", decl_id=DeclId(70))
    s_inc.args.append(ArgSig("x", "Int", type_id=int_ty))
    var s_ok = DeclSignature("h", decl_id=DeclId(71))
    s_ok.args.append(ArgSig("x", "Int", type_id=int_ty))

    var base = InferenceState()
    var ops = List[CallOperand]()
    ops.append(CallOperand(NodeId(1), type_id=int_ty, span=sp))

    # Case 1: Indeterminate tied with concrete valid -> INDETERMINATE (no false selection/ambiguity).
    var c1 = List[OverloadCandidate]()
    c1.append(
        OverloadCandidate(
            s_inc.copy(),
            has_unprovable_where=True,
            unprovable_reason=IndeterminateReason.SYMBOLIC_PARAM,
            unprovable_description="T.has_feature()",
        )
    )
    c1.append(OverloadCandidate(s_ok.copy()))
    var r1 = resolve_overload_set(
        "h", c1, ops, base, types, params, strings, sp
    )
    assert_true(r1.is_indeterminate())
    assert_equal(r1.indeterminate_reason, IndeterminateReason.SYMBOLIC_PARAM)
    assert_true(len(r1.diags) > 0)
    assert_true(r1.diags[0].depends_on_indeterminate)

    # DiagnosticEngine suppresses errors flagged `depends_on_indeterminate`.
    var eng = DiagnosticEngine()
    _ = eng.emit(r1.diags[0].copy())
    assert_equal(eng.error_count(), 0)
    assert_equal(eng.suppressed_count, 1)

    # Case 2: Strictly better concrete match beats worse indeterminate candidate -> SELECTED!
    var s_inc_worse = DeclSignature("h", decl_id=DeclId(72))
    s_inc_worse.args.append(ArgSig("x", "Float64", type_id=f64_ty))
    var imp_from = List[TypeId]()
    imp_from.append(int_ty)
    var c2 = List[OverloadCandidate]()
    c2.append(
        OverloadCandidate(
            s_inc_worse^,
            has_unprovable_where=True,
            unprovable_reason=IndeterminateReason.SYMBOLIC_PARAM,
            implicit_convertible_from=imp_from,
        )
    )
    c2.append(OverloadCandidate(s_ok.copy()))
    var r2 = resolve_overload_set(
        "h", c2, ops, base, types, params, strings, sp
    )
    assert_true(r2.is_selected())
    assert_equal(r2.selected_decl(), DeclId(71))

    # Case 3: Upstream ERROR_TYPE operand yields INDETERMINATE (zero cascading rejections).
    var err_ops = List[CallOperand]()
    err_ops.append(CallOperand(NodeId(2), type_id=ERROR_TYPE_ID, span=sp))
    var c3 = List[OverloadCandidate]()
    c3.append(OverloadCandidate(s_ok.copy()))
    var r3 = resolve_overload_set(
        "h", c3, err_ops, base, types, params, strings, sp
    )
    assert_true(r3.is_indeterminate())
    assert_equal(r3.indeterminate_reason, IndeterminateReason.UPSTREAM_ERROR)


def test_builtin_conversion_names_and_weights() raises:
    # IntLiteral -> Int, UInt, Int8..Int256, UInt8..UInt256, Byte, Float*, SIMD/Scalar.
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "UInt64"),
        NAME_CONV_INT_LIT_TO_INT,
    )
    assert_equal(
        name_conv_weight(
            classify_builtin_conversion_names("IntLiteral", "Byte")
        ),
        IMPLICIT_CONVERSION_WEIGHT_NONMATERIALIZABLE,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "Int256"),
        NAME_CONV_INT_LIT_TO_INT,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "UInt256"),
        NAME_CONV_INT_LIT_TO_INT,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "Float16"),
        NAME_CONV_INT_LIT_TO_FLOAT,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "BFloat16"),
        NAME_CONV_INT_LIT_TO_FLOAT,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "SIMD[.uint8, 16]"),
        NAME_CONV_INT_LIT_TO_INT,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "IntLiteral", "SIMD[DType.float32, 4]"
        ),
        NAME_CONV_INT_LIT_TO_FLOAT,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "Bool"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "SIMD[.bool, 1]"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("IntLiteral", "String"),
        NAME_CONV_REJECT,
    )

    # FloatLiteral -> float scalars and floating SIMD/Scalar; reject ints/bool.
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "Float16"),
        NAME_CONV_FLOAT_LIT_TO_FLOAT,
    )
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "BFloat16"),
        NAME_CONV_FLOAT_LIT_TO_FLOAT,
    )
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "Float64"),
        NAME_CONV_FLOAT_LIT_TO_FLOAT,
    )
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "SIMD[.float32, 4]"),
        NAME_CONV_FLOAT_LIT_TO_FLOAT,
    )
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "Int"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "UInt64"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "Byte"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("FloatLiteral", "SIMD[.int32, 4]"),
        NAME_CONV_REJECT,
    )

    # String family.
    assert_equal(
        classify_builtin_conversion_names('StringLiteral["hi"]', "String"),
        NAME_CONV_STRING_LIT_TO_STR,
    )
    assert_equal(
        classify_builtin_conversion_names(
            'StringLiteral["hi"]', "StaticString"
        ),
        NAME_CONV_STRING_LIT_TO_STR,
    )
    assert_equal(
        classify_builtin_conversion_names('StringLiteral["hi"]', "StringSlice"),
        NAME_CONV_STRING_LIT_TO_STR,
    )
    assert_equal(
        classify_builtin_conversion_names('StringLiteral["hi"]', "StringSpan"),
        NAME_CONV_STRING_LIT_TO_STR,
    )
    assert_equal(
        classify_builtin_conversion_names('StringLiteral["hi"]', "Int"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names('StringLiteral["hi"]', "Byte"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("StringSlice", "StringSpan"),
        NAME_CONV_ZERO_COST_ALIAS,
    )
    assert_equal(
        classify_builtin_conversion_names("StaticString", "String"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("String", "StringSpan"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("String", "StaticString"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("StringSpan", "String"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("StringSpan", "Bool"),
        NAME_CONV_REJECT,
    )

    # None / NoneType -> Optional[T] / OptionalReg[T], T -> Optional/OptionalReg, Optional <-> OptionalReg.
    assert_equal(
        classify_builtin_conversion_names("None", "Optional[Int]"),
        NAME_CONV_NONE_TO_OPTIONAL,
    )
    assert_equal(
        classify_builtin_conversion_names("None", "OptionalReg[Int]"),
        NAME_CONV_NONE_TO_OPTIONAL,
    )
    assert_equal(
        classify_builtin_conversion_names("NoneType", "OptionalReg[Float64]"),
        NAME_CONV_NONE_TO_OPTIONAL,
    )
    assert_equal(
        classify_builtin_conversion_names("None", "Int"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("Int", "Optional[Int]"),
        NAME_CONV_VALUE_TO_OPTIONAL,
    )
    assert_equal(
        classify_builtin_conversion_names("Int", "OptionalReg[Int]"),
        NAME_CONV_VALUE_TO_OPTIONAL,
    )
    assert_equal(
        classify_builtin_conversion_names("Optional[Int]", "OptionalReg[Int]"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("OptionalReg[Int]", "Optional[Int]"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "Optional[String]", "OptionalReg[Int]"
        ),
        NAME_CONV_REJECT,
    )

    # List[T] / Array[T, N] -> Span[T, _].
    assert_equal(
        classify_builtin_conversion_names("List[Int]", "Span[Int, _]"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("Array[Byte, 8]", "Span[UInt8, _]"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("List[Int]", "Span[String, _]"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "List[Self.Node]", "Span[LegacyDeviceGraphNode[o], _]"
        ),
        NAME_CONV_INDETERMINATE,
    )

    # Bool / i1, Byte / UInt8, Int / Scalar[.int], SIMD splat, strict scalar rejects.
    assert_equal(
        classify_builtin_conversion_names("Bool", "i1"),
        NAME_CONV_ZERO_COST_ALIAS,
    )
    assert_equal(
        classify_builtin_conversion_names("i1", "Bool"),
        NAME_CONV_ZERO_COST_ALIAS,
    )
    assert_equal(
        classify_builtin_conversion_names("Byte", "UInt8"),
        NAME_CONV_ZERO_COST_ALIAS,
    )
    assert_equal(
        classify_builtin_conversion_names("Int", "Scalar[.int]"),
        NAME_CONV_ZERO_COST_ALIAS,
    )
    assert_equal(
        classify_builtin_conversion_names("Int", "SIMD[DType.int, 1]"),
        NAME_CONV_ZERO_COST_ALIAS,
    )
    assert_equal(
        classify_builtin_conversion_names("Scalar[.uint8]", "SIMD[.uint8, 16]"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("Bool", "SIMD[.bool, 4]"),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("Int", "UInt64"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("Int", "Float64"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("Bool", "Int"),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names("UInt64", "Scalar[carrier_dtype]"),
        NAME_CONV_INDETERMINATE,
    )

    # Element-wise Tuple conversion (from #80: return (42, 43) -> Tuple[Int, Int]).
    assert_equal(
        classify_builtin_conversion_names(
            "Tuple[IntLiteral, IntLiteral]", "Tuple[Int, Int]"
        ),
        NAME_CONV_INT_LIT_TO_INT,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "Tuple[IntLiteral, String]", "Tuple[Int, Int]"
        ),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "Tuple[IntLiteral]", "Tuple[Int, Int]"
        ),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "Tuple[Bool, <error>]", "Tuple[Bool, Int]"
        ),
        NAME_CONV_INDETERMINATE,
    )


def test_overload_literal_and_stdlib_conversions() raises:
    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var sp = _span(6)
    var base = InferenceState()

    var int_lit_ty = types.int_literal_type()
    var float_lit_ty = types.float_literal_type()
    var str_lit_ty = types.string_literal_type()
    var none_ty = types.void_type()
    var uint64_ty = types.struct_type(DeclId(200), strings.intern("UInt64"))
    var byte_ty = types.struct_type(DeclId(201), strings.intern("Byte"))
    var bf16_ty = types.struct_type(DeclId(202), strings.intern("BFloat16"))
    var str_span_ty = types.struct_type(
        DeclId(203), strings.intern("StringSpan")
    )
    var opt_reg_ty = types.struct_type(
        DeclId(204), strings.intern("OptionalReg[Int]")
    )
    var int_ty = _make_int_alias(types, strings)
    var opt_int_ty = types.struct_type(
        DeclId(205), strings.intern("Optional[Int]")
    )
    var list_int_ty = types.struct_type(
        DeclId(206), strings.intern("List[Int]")
    )
    var span_int_ty = types.struct_type(
        DeclId(207), strings.intern("Span[Int, _]")
    )
    var custom_ty = types.struct_type(
        DeclId(208), strings.intern("CustomStruct")
    )
    var simd_dw_ty = types.struct_type(
        DeclId(209), strings.intern("SIMD[dtype, width]")
    )
    var t_struct_ty = types.struct_type(DeclId(210), strings.intern("T"))
    var scalar_cd_ty = types.struct_type(
        DeclId(211), strings.intern("Scalar[carrier_dtype]")
    )

    # `_uint128(0xFF..., 0x25...)` where args are STRUCT-interned `UInt64`.
    var s_u128 = DeclSignature("_uint128", decl_id=DeclId(300))
    s_u128.args.append(ArgSig("hi", "UInt64", type_id=uint64_ty))
    s_u128.args.append(ArgSig("lo", "UInt64", type_id=uint64_ty))
    var u128_ops = List[CallOperand]()
    u128_ops.append(CallOperand(NodeId(1), type_id=int_lit_ty, span=sp))
    u128_ops.append(CallOperand(NodeId(2), type_id=int_lit_ty, span=sp))
    var c_u128 = List[OverloadCandidate]()
    c_u128.append(OverloadCandidate(s_u128^))
    var r_u128 = resolve_overload_set(
        "_uint128", c_u128, u128_ops, base, types, params, strings, sp
    )
    assert_true(r_u128.is_selected(), String(t"_uint128 got {r_u128.kind}"))
    assert_equal(r_u128.selected_decl(), DeclId(300))

    # `in_range(byte, start=0xA0, end=0xBF)` where `Byte` is STRUCT-interned.
    var s_range = DeclSignature("in_range", decl_id=DeclId(301))
    s_range.args.append(ArgSig("start", "Byte", type_id=byte_ty))
    var range_ops = List[CallOperand]()
    range_ops.append(CallOperand(NodeId(3), type_id=int_lit_ty, span=sp))
    var c_range = List[OverloadCandidate]()
    c_range.append(OverloadCandidate(s_range^))
    var r_range = resolve_overload_set(
        "in_range", c_range, range_ops, base, types, params, strings, sp
    )
    assert_true(r_range.is_selected(), String(t"in_range got {r_range.kind}"))

    # FloatLiteral -> BFloat16 (STRUCT-interned); FloatLiteral -> Byte rejected.
    var s_bf16 = DeclSignature("take_bf16", decl_id=DeclId(302))
    s_bf16.args.append(ArgSig("x", "BFloat16", type_id=bf16_ty))
    var fl_ops = List[CallOperand]()
    fl_ops.append(CallOperand(NodeId(4), type_id=float_lit_ty, span=sp))
    var c_bf16 = List[OverloadCandidate]()
    c_bf16.append(OverloadCandidate(s_bf16^))
    assert_true(
        resolve_overload_set(
            "take_bf16", c_bf16, fl_ops, base, types, params, strings, sp
        ).is_selected()
    )
    var s_bad_fl = DeclSignature("take_byte", decl_id=DeclId(303))
    s_bad_fl.args.append(ArgSig("x", "Byte", type_id=byte_ty))
    var c_bad_fl = List[OverloadCandidate]()
    c_bad_fl.append(OverloadCandidate(s_bad_fl^))
    assert_true(
        resolve_overload_set(
            "take_byte", c_bad_fl, fl_ops, base, types, params, strings, sp
        ).is_no_viable()
    )

    # StringLiteral -> StringSpan; None -> OptionalReg[Int]; List[Int] -> Span[Int, _].
    var s_ss = DeclSignature("take_ss", decl_id=DeclId(304))
    s_ss.args.append(ArgSig("s", "StringSpan", type_id=str_span_ty))
    var sl_ops = List[CallOperand]()
    sl_ops.append(CallOperand(NodeId(5), type_id=str_lit_ty, span=sp))
    var c_ss = List[OverloadCandidate]()
    c_ss.append(OverloadCandidate(s_ss^))
    assert_true(
        resolve_overload_set(
            "take_ss", c_ss, sl_ops, base, types, params, strings, sp
        ).is_selected()
    )

    var s_or = DeclSignature("take_or", decl_id=DeclId(305))
    s_or.args.append(ArgSig("x", "OptionalReg[Int]", type_id=opt_reg_ty))
    var n_ops = List[CallOperand]()
    n_ops.append(CallOperand(NodeId(6), type_id=none_ty, span=sp))
    var c_or = List[OverloadCandidate]()
    c_or.append(OverloadCandidate(s_or^))
    assert_true(
        resolve_overload_set(
            "take_or", c_or, n_ops, base, types, params, strings, sp
        ).is_selected()
    )

    var s_sp = DeclSignature("take_span", decl_id=DeclId(306))
    s_sp.args.append(ArgSig("xs", "Span[Int, _]", type_id=span_int_ty))
    var ls_ops = List[CallOperand]()
    ls_ops.append(CallOperand(NodeId(7), type_id=list_int_ty, span=sp))
    var c_sp = List[OverloadCandidate]()
    c_sp.append(OverloadCandidate(s_sp^))
    assert_true(
        resolve_overload_set(
            "take_span", c_sp, ls_ops, base, types, params, strings, sp
        ).is_selected()
    )

    # Ranking: exact Int (0) beats Optional[Int] (2) and unrelated CustomStruct (rejected).
    var s_ex = DeclSignature("ov", decl_id=DeclId(310))
    s_ex.args.append(ArgSig("x", "Int", type_id=int_ty))
    var s_opt = DeclSignature("ov", decl_id=DeclId(311))
    s_opt.args.append(ArgSig("x", "Optional[Int]", type_id=opt_int_ty))
    var s_cust = DeclSignature("ov", decl_id=DeclId(312))
    s_cust.args.append(ArgSig("x", "CustomStruct", type_id=custom_ty))
    var i_ops = List[CallOperand]()
    i_ops.append(CallOperand(NodeId(8), type_id=int_ty, span=sp))
    var c_ov = List[OverloadCandidate]()
    c_ov.append(OverloadCandidate(s_opt^))
    c_ov.append(OverloadCandidate(s_cust^))
    c_ov.append(OverloadCandidate(s_ex^))
    var r_ov = resolve_overload_set(
        "ov", c_ov, i_ops, base, types, params, strings, sp
    )
    assert_true(r_ov.is_selected(), String(t"ov got {r_ov.kind}"))
    assert_equal(r_ov.selected_decl(), DeclId(310))

    # Generic candidate whose param is STRUCT-interned (`abs[T](value: T)` and `_umul128[carrier_dtype](x: Scalar[carrier_dtype])`).
    var s_abs = DeclSignature("abs", decl_id=DeclId(320))
    s_abs.params.append(ParamSig("T"))
    s_abs.args.append(ArgSig("value", "T", type_id=t_struct_ty))
    var abs_ops = List[CallOperand]()
    abs_ops.append(CallOperand(NodeId(9), type_id=simd_dw_ty, span=sp))
    var c_abs = List[OverloadCandidate]()
    c_abs.append(OverloadCandidate(s_abs^))
    var r_abs = resolve_overload_set(
        "abs", c_abs, abs_ops, base, types, params, strings, sp
    )
    assert_true(r_abs.is_indeterminate(), String(t"abs got {r_abs.kind}"))

    var s_um = DeclSignature("_umul128", decl_id=DeclId(321))
    s_um.params.append(ParamSig("carrier_dtype"))
    s_um.args.append(ArgSig("x", "Scalar[carrier_dtype]", type_id=scalar_cd_ty))
    s_um.args.append(ArgSig("y", "UInt64", type_id=uint64_ty))
    var um_ops = List[CallOperand]()
    um_ops.append(CallOperand(NodeId(10), type_id=uint64_ty, span=sp))
    um_ops.append(CallOperand(NodeId(11), type_id=uint64_ty, span=sp))
    var c_um = List[OverloadCandidate]()
    c_um.append(OverloadCandidate(s_um^))
    var r_um = resolve_overload_set(
        "_umul128", c_um, um_ops, base, types, params, strings, sp
    )
    assert_true(r_um.is_indeterminate(), String(t"_umul128 got {r_um.kind}"))


def test_wave5_parens_pointer_indexlist_and_dedup() raises:
    # Balanced outer parenthesis stripping (never tuples or empty parens).
    assert_equal(
        strip_outer_parens(
            "(Tuple[ArcPointer[Driver], ArcPointer[_DeviceCore]])"
        ),
        "Tuple[ArcPointer[Driver], ArcPointer[_DeviceCore]]",
    )
    assert_equal(strip_outer_parens("((Int))"), "Int")
    assert_equal(strip_outer_parens("(Int, Int)"), "(Int, Int)")
    assert_equal(strip_outer_parens("()"), "()")
    assert_equal(strip_outer_parens("(A)(B)"), "(A)(B)")
    assert_equal(
        classify_builtin_conversion_names(
            "(Tuple[ArcPointer[Driver], ArcPointer[_DeviceCore]])",
            "Tuple[ArcPointer[Driver], ArcPointer[_DeviceCore]]",
        ),
        2,  # NAME_CONV_EXACT
    )

    # `Pointer` / `MutPointer` / `ImmPointer` alias family.
    assert_equal(
        classify_builtin_conversion_names("Pointer", "MutPointer[_Chain, _]"),
        NAME_CONV_INDETERMINATE,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "ImmPointer[Int, _]", "MutPointer[Int, _]"
        ),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "Pointer[Int, _]", "MutPointer[String, _]"
        ),
        NAME_CONV_REJECT,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "MutPointer[Int, _]", "Pointer[Int, _]"
        ),
        NAME_CONV_ZERO_COST_ALIAS,
    )

    # `StaticTuple[Self._int_type, Self.size]` -> `IndexList`.
    assert_equal(
        classify_builtin_conversion_names(
            "StaticTuple[Self._int_type, Self.size]", "IndexList"
        ),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names(
            "StaticTuple[String, 2]", "IndexList"
        ),
        NAME_CONV_REJECT,
    )

    # Symbolic dependent type expressions (`type_of(...)`, `downcast[...]`).
    assert_equal(
        classify_builtin_conversion_names("type_of(x)", "StringSpan[_]"),
        NAME_CONV_INDETERMINATE,
    )
    assert_equal(
        classify_builtin_conversion_names("type_of(d)", "SIMD"),
        NAME_CONV_INDETERMINATE,
    )

    # `Variant[...]` target conversions and paren-aware `extract_type_arg`.
    var dump_path = (
        "Variant[Bool, Path, StaticString, def(Int, Int) thin -> Path]"
    )
    assert_equal(extract_type_arg(dump_path, 3), "def(Int, Int) thin -> Path")
    assert_equal(
        classify_builtin_conversion_names("Bool", dump_path),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("StaticString", dump_path),
        NAME_CONV_IMPLICIT_CTOR,
    )
    assert_equal(
        classify_builtin_conversion_names("Int", "Variant[Bool, String]"),
        NAME_CONV_REJECT,
    )

    # `Some[AnyType]` upcasts; specific `Some[Trait]` defers to conformance.
    assert_equal(
        classify_builtin_conversion_names("Foo", "Some[AnyType]"),
        NAME_CONV_TRAIT_UPCAST,
    )
    assert_equal(
        classify_builtin_conversion_names("Foo", "Some[SwitchedFunction]"),
        NAME_CONV_INDETERMINATE,
    )

    # Resolver-level checks for Pointer, type_of, duplicate dedup, and comptime ties.
    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var sp = _span(7)
    var base = InferenceState()

    var ptr_ty = types.struct_type(DeclId(500), strings.intern("Pointer"))
    var mut_ptr_ty = types.struct_type(
        DeclId(501), strings.intern("MutPointer[_Chain, _]")
    )
    var s_ac = DeclSignature("_async_complete", decl_id=DeclId(510))
    s_ac.args.append(
        ArgSig("chain", "MutPointer[_Chain, _]", type_id=mut_ptr_ty)
    )
    var ac_ops = List[CallOperand]()
    ac_ops.append(CallOperand(NodeId(1), type_id=ptr_ty, span=sp))
    var c_ac = List[OverloadCandidate]()
    c_ac.append(OverloadCandidate(s_ac^))
    var r_ac = resolve_overload_set(
        "_async_complete", c_ac, ac_ops, base, types, params, strings, sp
    )
    assert_true(
        r_ac.is_indeterminate(), String(t"_async_complete got {r_ac.kind}")
    )

    var typeof_ty = types.struct_type(DeclId(502), strings.intern("type_of(x)"))
    var ss_ty = types.struct_type(DeclId(503), strings.intern("StringSpan[_]"))
    var s_gs = DeclSignature("get_sign", decl_id=DeclId(511))
    s_gs.args.append(ArgSig("x", "StringSpan[_]", type_id=ss_ty))
    var gs_ops = List[CallOperand]()
    gs_ops.append(CallOperand(NodeId(2), type_id=typeof_ty, span=sp))
    var c_gs = List[OverloadCandidate]()
    c_gs.append(OverloadCandidate(s_gs^))
    var r_gs = resolve_overload_set(
        "get_sign", c_gs, gs_ops, base, types, params, strings, sp
    )
    assert_true(r_gs.is_indeterminate(), String(t"get_sign got {r_gs.kind}"))

    # Duplicate identical candidates (e.g. Pass 1 + Pass 2 invalid DeclId) deduplicate.
    var s_rec1 = DeclSignature("_air_gpu_id", decl_id=DeclId.INVALID)
    s_rec1.params.append(ParamSig("name", "StaticString"))
    s_rec1.params.append(ParamSig("dim", "StaticString"))
    s_rec1.return_type = "Int"
    var s_rec2 = s_rec1.copy()
    var c_rec = List[OverloadCandidate]()
    c_rec.append(OverloadCandidate(s_rec1^))
    c_rec.append(OverloadCandidate(s_rec2^))
    var empty_ops = List[CallOperand]()
    var r_rec = resolve_overload_set(
        "_air_gpu_id", c_rec, empty_ops, base, types, params, strings, sp
    )
    assert_true(r_rec.is_selected(), String(t"_air_gpu_id got {r_rec.kind}"))

    # Duplicate identical candidates with same valid DeclId also deduplicate.
    var s_dup1 = DeclSignature("_load_impl", decl_id=DeclId(600))
    s_dup1.params.append(ParamSig("width", "Int"))
    var s_dup2 = s_dup1.copy()
    var c_dup = List[OverloadCandidate]()
    c_dup.append(OverloadCandidate(s_dup1^))
    c_dup.append(OverloadCandidate(s_dup2^))
    var r_dup = resolve_overload_set(
        "_load_impl", c_dup, empty_ops, base, types, params, strings, sp
    )
    assert_true(r_dup.is_selected(), String(t"_load_impl got {r_dup.kind}"))
    assert_equal(r_dup.selected_decl(), DeclId(600))

    # Two distinct overloads differing only in omitted `[...]` comptime params -> INDETERMINATE.
    var s_sz1 = DeclSignature("size_of", decl_id=DeclId(601))
    s_sz1.params.append(ParamSig("T", "AnyType"))
    s_sz1.params.append(ParamSig("target", "CompilationTarget"))
    s_sz1.return_type = "Int"
    var s_sz2 = DeclSignature("size_of", decl_id=DeclId(602))
    s_sz2.params.append(ParamSig("dtype", "DType"))
    s_sz2.params.append(ParamSig("target", "CompilationTarget"))
    s_sz2.return_type = "Int"
    var c_sz = List[OverloadCandidate]()
    c_sz.append(OverloadCandidate(s_sz1^))
    c_sz.append(OverloadCandidate(s_sz2^))
    var r_sz = resolve_overload_set(
        "size_of", c_sz, empty_ops, base, types, params, strings, sp
    )
    assert_true(r_sz.is_indeterminate(), String(t"size_of got {r_sz.kind}"))


def test_m2_2_arg_implicit_from_per_arg_and_ranking() raises:
    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var base = InferenceState()
    var sp = TextSpan("m2_2.mojo", 0, 10, 1, 1)

    var s1_ty = types.struct_type(DeclId(701), strings.intern("Src"))
    var s2_ty = types.struct_type(DeclId(702), strings.intern("Dst"))
    var int_ty = types.int_type(UInt32(64), False)

    # Exact match beats `arg_implicit_from` (+2 weight).
    var s_imp = DeclSignature("pick", decl_id=DeclId(710))
    s_imp.args.append(ArgSig("x", "Dst", type_id=s2_ty))
    var s_exact = DeclSignature("pick", decl_id=DeclId(711))
    s_exact.args.append(ArgSig("x", "Src", type_id=s1_ty))
    var a_imp = List[Tuple[Int, TypeId]]()
    a_imp.append((0, s1_ty))
    var cands = List[OverloadCandidate]()
    cands.append(OverloadCandidate(s_imp^, arg_implicit_from=a_imp))
    cands.append(OverloadCandidate(s_exact^))
    var ops = List[CallOperand]()
    ops.append(CallOperand(NodeId(1), type_id=s1_ty, span=sp))
    var r_exact = resolve_overload_set(
        "pick", cands, ops, base, types, params, strings, sp
    )
    assert_true(r_exact.is_selected())
    assert_equal(r_exact.selected_decl(), DeclId(711))

    # Per-arg `arg_implicit_from` for arg 0 MUST NOT leak onto arg 1 (`Int`).
    var s_two = DeclSignature("pair", decl_id=DeclId(712))
    s_two.args.append(ArgSig("a", "Dst", type_id=s2_ty))
    s_two.args.append(ArgSig("b", "Int", type_id=int_ty))
    var a0 = List[Tuple[Int, TypeId]]()
    a0.append((0, s1_ty))
    var c_two = List[OverloadCandidate]()
    c_two.append(OverloadCandidate(s_two^, arg_implicit_from=a0))

    var ops_ok = List[CallOperand]()
    ops_ok.append(CallOperand(NodeId(2), type_id=s1_ty, span=sp))
    ops_ok.append(CallOperand(NodeId(3), type_id=int_ty, span=sp))
    var r_ok = resolve_overload_set(
        "pair", c_two, ops_ok, base, types, params, strings, sp
    )
    assert_true(r_ok.is_selected())
    assert_equal(r_ok.selected_decl(), DeclId(712))

    var ops_bad = List[CallOperand]()
    ops_bad.append(CallOperand(NodeId(4), type_id=s1_ty, span=sp))
    ops_bad.append(CallOperand(NodeId(5), type_id=s1_ty, span=sp))
    var r_bad = resolve_overload_set(
        "pair", c_two, ops_bad, base, types, params, strings, sp
    )
    assert_true(
        r_bad.kind == OverloadResolutionKind.NO_VIABLE,
        String(
            t"arg_implicit_from for arg 0 must not allow Src on arg 1 Int; got"
            t" {r_bad.kind}"
        ),
    )


def test_implicit_convert_diag_strips_ref_prefix() raises:
    var types = CoreTypeStore()
    var params = ParamExprStore()
    var strings = StringInterner()
    var base = InferenceState()
    var sp = TextSpan("test.mojo", UInt32(0), UInt32(1), UInt32(1), UInt32(1))
    var src_ty = types.struct_type(DeclId(901), strings.intern("Src"))
    var sig = DeclSignature("make", decl_id=DeclId(902))
    sig.return_type = String("ref[origin] Target")
    sig.args.append(ArgSig("x", "Src", type_id=src_ty))
    var cands = List[OverloadCandidate]()
    cands.append(OverloadCandidate(sig^, is_implicit=False))
    var ops = List[CallOperand]()
    ops.append(CallOperand(NodeId(1), type_id=src_ty, span=sp))
    var res = resolve_overload_set(
        "make",
        cands,
        ops,
        base,
        types,
        params,
        strings,
        sp,
        syntax=CallSyntax.IMPLICIT_CONVERT,
    )
    assert_true(res.kind == OverloadResolutionKind.NO_VIABLE)
    var saw_target = False
    for i in range(len(res.diags)):
        ref msg = res.diags[i].message
        if "cannot implicitly convert" in msg:
            assert_true("'Target'" in msg, msg)
            assert_false("ref[" in msg, msg)
            saw_target = True
    if not saw_target:
        for ci in range(len(res.candidates)):
            for di in range(len(res.candidates[ci].diags)):
                ref msg = res.candidates[ci].diags[di].message
                if "cannot implicitly convert" in msg:
                    assert_true("'Target'" in msg, msg)
                    assert_false("ref[" in msg, msg)
                    saw_target = True
    assert_true(saw_target, "expected E_IMPLICIT_CONVERT diagnostic")

    var sig_tab = DeclSignature("make_tab", decl_id=DeclId(903))
    sig_tab.return_type = String("ref\t[origin] Target")
    sig_tab.args.append(ArgSig("x", "Src", type_id=src_ty))
    var cands_tab = List[OverloadCandidate]()
    cands_tab.append(OverloadCandidate(sig_tab^, is_implicit=False))
    var ops_tab = List[CallOperand]()
    ops_tab.append(CallOperand(NodeId(2), type_id=src_ty, span=sp))
    var res_tab = resolve_overload_set(
        "make_tab",
        cands_tab,
        ops_tab,
        base,
        types,
        params,
        strings,
        sp,
        syntax=CallSyntax.IMPLICIT_CONVERT,
    )
    assert_true(res_tab.kind == OverloadResolutionKind.NO_VIABLE)
    var saw_tab_target = False
    for i in range(len(res_tab.diags)):
        ref msg = res_tab.diags[i].message
        if "cannot implicitly convert" in msg:
            assert_true("'Target'" in msg, msg)
            assert_false("[origin]" in msg, msg)
            assert_false("ref\t" in msg, msg)
            saw_tab_target = True
    if not saw_tab_target:
        for ci in range(len(res_tab.candidates)):
            for di in range(len(res_tab.candidates[ci].diags)):
                ref msg = res_tab.candidates[ci].diags[di].message
                if "cannot implicitly convert" in msg:
                    assert_true("'Target'" in msg, msg)
                    assert_false("[origin]" in msg, msg)
                    assert_false("ref\t" in msg, msg)
                    saw_tab_target = True
    assert_true(
        saw_tab_target,
        "expected E_IMPLICIT_CONVERT diagnostic for ref\\t[origin] Target",
    )


def main() raises:
    var runner = TestRunner("sema_overload")
    runner.run("test_fitness_tier_ordering", test_fitness_tier_ordering)
    runner.run(
        "test_operand_matching_pos_kw_defaults_variadics",
        test_operand_matching_pos_kw_defaults_variadics,
    )
    runner.run(
        "test_self_receiver_and_conventions",
        test_self_receiver_and_conventions,
    )
    runner.run(
        "test_overload_ranking_and_ambiguity",
        test_overload_ranking_and_ambiguity,
    )
    runner.run(
        "test_persistent_trial_isolation", test_persistent_trial_isolation
    )
    runner.run("test_indeterminate_suppression", test_indeterminate_suppression)
    runner.run(
        "test_builtin_conversion_names_and_weights",
        test_builtin_conversion_names_and_weights,
    )
    runner.run(
        "test_overload_literal_and_stdlib_conversions",
        test_overload_literal_and_stdlib_conversions,
    )
    runner.run(
        "test_wave5_parens_pointer_indexlist_and_dedup",
        test_wave5_parens_pointer_indexlist_and_dedup,
    )
    runner.run(
        "test_m2_2_arg_implicit_from_per_arg_and_ranking",
        test_m2_2_arg_implicit_from_per_arg_and_ranking,
    )
    runner.run(
        "test_implicit_convert_diag_strips_ref_prefix",
        test_implicit_convert_diag_strips_ref_prefix,
    )
    runner.finish()
