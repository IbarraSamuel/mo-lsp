"""Unit and stress tests for M3b Layer 2 propositions, affine intervals, CRT, MOCO-4308/4355/3531, and ApplyInlinerMemo specialization."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from std.time import perf_counter_ns
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import (
    EvalBudget,
    EvalContext,
    EvalOutcomeKind,
    IntConstraintFact,
    WhereAssumptionSet,
    compute_expr_interval,
    prove_affine_mod_eq,
    prove_bool_expr,
)
from mo_check.eval.propositions import (
    check_conformance_with_assumptions,
    discharge_constraint_list,
    fold_proposition,
    refine_type_with_assumptions,
    specialize_generator_with_propositions,
)
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    GeneratorPartialState,
    M3FnParamSpec,
    ParamBindingMode,
    ParamPassingMode,
    specialize_generator_staged,
)
from mo_check.ir.decls import (
    DeclArena,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena
from mo_check.ir.param_expr import (
    CANONICAL_NAN_BITS,
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import (
    ConformanceArena,
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
    ConstraintArena,
    TraitRefArena,
)
from mo_check.ir.types import (
    ArgConvention,
    FnParamSpec,
    PassingKind,
    TypeArena,
    TypeKind,
)


def test_residue_bound_tightening_crt_and_affine_intervals() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var n_ref = exprs.intern(ParamExprNode.param_decl_ref(DeclId(1), int_tid))
    var outer_ref = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(2), int_tid)
    )
    var k_ref = exprs.intern(ParamExprNode.param_decl_ref(DeclId(3), int_tid))

    # Residue-aware IntConstraintFact.normalize_bounds: n > 0 and n % 2 == 0 => lower_inclusive = 2
    var f = IntConstraintFact.unconstrained(n_ref)
    f.tighten_gt(0)
    assert_true(f.add_mod_eq(2, 0))
    assert_true(f.has_lower)
    assert_equal(f.lower_inclusive, 2)

    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)
    var two = exprs.make_int(2, int_tid)
    var three = exprs.make_int(3, int_tid)
    var four = exprs.make_int(4, int_tid)
    var five = exprs.make_int(5, int_tid)
    var six = exprs.make_int(6, int_tid)

    var ctx = EvalContext()
    var gt0_args: List[ParamExprId] = [n_ref, zero]
    var n_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args(ImmSpan(gt0_args)), bool_tid
    )
    var ne1_args: List[ParamExprId] = [n_ref, one]
    var n_ne_1 = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args(ImmSpan(ne1_args)), bool_tid
    )
    ctx.assumptions.push_cond_assumptions(n_gt_0, exprs, traits)
    ctx.assumptions.push_cond_assumptions(n_ne_1, exprs, traits)

    var ge2_args: List[ParamExprId] = [n_ref, two]
    var n_ge_2 = exprs.fold_param_op(
        ParamOpCode.ge, exprs.push_args(ImmSpan(ge2_args)), bool_tid
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(n_ge_2),
        ),
        TriBool.yes,
    )

    # Multi-divisor CRT: n % 2 == 0 and n % 3 == 1 => n % 6 == 4; contradiction with n % 4 == 1
    var n_mod_2_args: List[ParamExprId] = [n_ref, two]
    var n_mod_2 = exprs.fold_param_op(
        ParamOpCode.mod, exprs.push_args(ImmSpan(n_mod_2_args)), int_tid
    )
    var m2_eq0_args: List[ParamExprId] = [n_mod_2, zero]
    var m2_eq0 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args(ImmSpan(m2_eq0_args)), bool_tid
    )
    var n_mod_3_args: List[ParamExprId] = [n_ref, three]
    var n_mod_3 = exprs.fold_param_op(
        ParamOpCode.mod, exprs.push_args(ImmSpan(n_mod_3_args)), int_tid
    )
    var m3_eq1_args: List[ParamExprId] = [n_mod_3, one]
    var m3_eq1 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args(ImmSpan(m3_eq1_args)), bool_tid
    )
    ctx.assumptions.push_cond_assumptions(m2_eq0, exprs, traits)
    ctx.assumptions.push_cond_assumptions(m3_eq1, exprs, traits)

    assert_equal(prove_affine_mod_eq(n_ref, 6, 4, ctx, exprs), TriBool.yes)
    assert_equal(prove_affine_mod_eq(n_ref, 4, 1, ctx, exprs), TriBool.no)

    # (2 * k + 1) % 2 == 1
    var mul2k_args: List[ParamExprId] = [two, k_ref]
    var mul2k = exprs.fold_param_op(
        ParamOpCode.mul, exprs.push_args(ImmSpan(mul2k_args)), int_tid
    )
    var two_k_p1_args: List[ParamExprId] = [mul2k, one]
    var two_k_p1 = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args(ImmSpan(two_k_p1_args)), int_tid
    )
    assert_equal(prove_affine_mod_eq(two_k_p1, 2, 1, ctx, exprs), TriBool.yes)

    # (outer + 1) > 5 under outer < 0 => TriBool.no
    var lt0_args: List[ParamExprId] = [outer_ref, zero]
    var outer_lt_0 = exprs.fold_param_op(
        ParamOpCode.lt, exprs.push_args(ImmSpan(lt0_args)), bool_tid
    )
    ctx.assumptions.push_cond_assumptions(outer_lt_0, exprs, traits)
    var op1_args: List[ParamExprId] = [outer_ref, one]
    var outer_p1 = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args(ImmSpan(op1_args)), int_tid
    )
    var op1_gt5_args: List[ParamExprId] = [outer_p1, five]
    var op1_gt5 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args(ImmSpan(op1_gt5_args)), bool_tid
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(op1_gt5),
        ),
        TriBool.no,
    )

    # floordiv and ceildiv bounds via compute_expr_interval
    var iv_n = compute_expr_interval(n_ref, ctx, exprs)
    assert_true(iv_n.has_lo and iv_n.lo >= 2)
    var fdiv_args: List[ParamExprId] = [six, four]
    var fdiv_pe = exprs.fold_param_op(
        ParamOpCode.floordiv, exprs.push_args(ImmSpan(fdiv_args)), int_tid
    )
    var iv_fdiv = compute_expr_interval(fdiv_pe, ctx, exprs)
    assert_true(iv_fdiv.has_lo and iv_fdiv.has_hi)
    assert_equal(iv_fdiv.lo, 1)
    assert_equal(iv_fdiv.hi, 1)
    var cdiv_args: List[ParamExprId] = [five, two]
    var cdiv_pe = exprs.fold_param_op(
        ParamOpCode.ceildiv, exprs.push_args(ImmSpan(cdiv_args)), int_tid
    )
    var iv_cdiv = compute_expr_interval(cdiv_pe, ctx, exprs)
    assert_equal(iv_cdiv.lo, 3)
    assert_equal(iv_cdiv.hi, 3)


def test_discharge_where_even_custom_else_and_inconclusive_apply() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var inliner = ApplyInlinerMemo()
    var interner = StringInterner()
    var diag = DiagnosticEngine()

    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var fid = FileId(0)
    var span = FileSpan(fid, 10, 20)

    # where n % 2 == 0 else "n must be even"
    var n_idx = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var two = exprs.make_int(2, int_tid)
    var zero = exprs.make_int(0, int_tid)
    var n_mod2_args: List[ParamExprId] = [n_idx, two]
    var n_mod2 = exprs.fold_param_op(
        ParamOpCode.mod, exprs.push_args(ImmSpan(n_mod2_args)), int_tid
    )
    var eq0_args: List[ParamExprId] = [n_mod2, zero]
    var prop_even = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args(ImmSpan(eq0_args)), bool_tid
    )
    var msg_sym = interner.intern("n must be even")
    var cid_even = constraints.intern(prop_even, msg_sym, span)

    var p_specs = List[M3FnParamSpec]()
    p_specs.append(
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("n"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        )
    )
    var gen_cids: List[ConstraintId] = [cid_even]
    var state = GeneratorPartialState(
        DeclId(10),
        int_tid,
        p_specs^,
        [True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        gen_cids^,
    )

    # [4] passes cleanly
    var ctx_ok = EvalContext()
    var four_args: List[ParamExprId] = [exprs.make_int(4, int_tid)]
    var res_ok = specialize_generator_with_propositions(
        state,
        ImmSpan(four_args),
        ParamBindingMode.standard,
        ctx_ok,
        types,
        exprs,
        origins,
        traits,
        constraints,
        inliner,
        interner,
        diag,
        span,
    )
    assert_equal(res_ok[0].kind, EvalOutcomeKind.folded)
    assert_true(res_ok[1] is None)
    assert_equal(diag.committed_error_count(), 0)

    # [3] emits single where-violated with custom else message
    var ctx_bad = EvalContext()
    var three_args: List[ParamExprId] = [exprs.make_int(3, int_tid)]
    var res_bad = specialize_generator_with_propositions(
        state,
        ImmSpan(three_args),
        ParamBindingMode.standard,
        ctx_bad,
        types,
        exprs,
        origins,
        traits,
        constraints,
        inliner,
        interner,
        diag,
        span,
    )
    assert_equal(res_bad[0].kind, EvalOutcomeKind.error_poisoned)
    assert_true(diag.committed_error_count() >= 1)
    if case .error_pval(edid) = res_bad[0].value:
        var last_d = diag.records[Int(edid.raw)].copy()
        assert_equal(last_d.code, "where-violated")
        assert_true("n must be even" in last_d.message)
    else:
        assert_true(False)

    # Symbolic apply(...) emits where-inconclusive when deferral is disabled
    var fn_ref = exprs.intern(ParamExprNode.param_decl_ref(DeclId(99), int_tid))
    var apply_args: List[ParamExprId] = [exprs.make_int(5, int_tid)]
    var sym_apply = exprs.intern(
        ParamExprNode.apply(
            fn_ref, exprs.push_args(ImmSpan(apply_args)), bool_tid
        )
    )
    var cid_sym = constraints.intern(sym_apply, 0, span)
    var sym_cids: List[ConstraintId] = [cid_sym]
    var ctx_sym = EvalContext()
    var diag_sym = DiagnosticEngine()
    var out_inc = discharge_constraint_list(
        ImmSpan(sym_cids),
        ctx_sym,
        types,
        exprs,
        origins,
        traits,
        constraints,
        inliner,
        interner,
        diag_sym,
        span,
        allow_deferral=False,
    )
    assert_equal(out_inc.verdict, TriBool.unknown)
    assert_true(out_inc.emitted_diag.is_valid())
    assert_equal(
        diag_sym.records[Int(out_inc.emitted_diag.raw)].code,
        "where-inconclusive",
    )


def test_moco_4308_4355_3531_conformance_and_type_refinement() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var confs = ConformanceArena()
    var inliner = ApplyInlinerMemo()
    var diag = DiagnosticEngine()

    var empty_trefs = List[TraitRefId]()
    var t_decl = DeclId(100)
    var tr_a = traits.intern_trait_ref(
        DeclId(201),
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )
    var tr_b = traits.intern_trait_ref(
        DeclId(202),
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )
    var t_type = types.intern(TypeKind.param_decl_type(t_decl))
    var u_type = types.intern(TypeKind.mlir_index_type())

    var t_expr = exprs.intern(
        ParamExprNode.param_decl_ref(t_decl, types.type_type())
    )
    var u_expr = exprs.make_type(u_type)
    var inter_list: List[TraitRefId] = [tr_a, tr_b]

    # MOCO-4308: Without assumptions, T does not conform to A & B
    var ctx_empty = EvalContext()
    assert_equal(
        check_conformance_with_assumptions(
            t_type, tr_a, ctx_empty, types, exprs, traits, confs
        ),
        TriBool.unknown,
    )

    # Under where T conforms to (A & B) and T == Int, cache bypass & refinement work
    var ctx = EvalContext()
    var conf_inter = exprs.intern(
        ParamExprNode.type_conforms_to_trait(
            t_expr,
            traits.intern_trait_ref(
                DeclId(200),
                SliceSpan.EMPTY,
                ImmSpan(inter_list),
                ImmSpan(inter_list),
                False,
            ),
        )
    )
    var eq_tu_args: List[ParamExprId] = [t_expr, u_expr]
    var eq_tu = exprs.fold_param_op(
        ParamOpCode.eq,
        exprs.push_args(ImmSpan(eq_tu_args)),
        types.intern(TypeKind.mlir_int_type(1, False)),
    )
    ctx.assumptions.push_cond_assumptions(conf_inter, exprs, traits)
    ctx.assumptions.push_cond_assumptions(eq_tu, exprs, traits)

    var ref_res = refine_type_with_assumptions(
        t_type, ctx, types, exprs, traits
    )
    assert_equal(
        types.resolve_canonical(ref_res[0]), types.resolve_canonical(u_type)
    )
    assert_true(len(ref_res[1]) >= 1)

    assert_equal(
        check_conformance_with_assumptions(
            t_type,
            tr_a,
            ctx,
            types,
            exprs,
            origins,
            traits,
            confs,
            inliner,
            diag,
        ),
        TriBool.yes,
    )
    assert_equal(
        check_conformance_with_assumptions(
            t_type,
            tr_b,
            ctx,
            types,
            exprs,
            origins,
            traits,
            confs,
            inliner,
            diag,
        ),
        TriBool.yes,
    )


def test_specialize_generator_staged_inliner_memo_m3a_caveat1() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var int_tid = types.intern(TypeKind.mlir_index_type())

    var inliner = ApplyInlinerMemo()
    var helper_decl = DeclId(500)
    var n_param = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var ten = exprs.make_int(10, int_tid)
    var add_args: List[ParamExprId] = [n_param, ten]
    var body_pe = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args(ImmSpan(add_args)), int_tid
    )
    inliner.body_templates[helper_decl] = body_pe

    var fn_ref = exprs.intern(
        ParamExprNode.param_decl_ref(helper_decl, int_tid)
    )
    var outer_arg_args: List[ParamExprId] = [
        exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    ]
    var default_call = exprs.intern(
        ParamExprNode.apply(
            fn_ref, exprs.push_args(ImmSpan(outer_arg_args)), int_tid
        )
    )

    var p_specs = List[M3FnParamSpec]()
    p_specs.append(
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("x"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                False,
                ParamExprId.INVALID,
            ),
            ParamPassingMode.pos_or_kw,
        )
    )
    p_specs.append(
        M3FnParamSpec(
            FnParamSpec(
                interner.intern("y"),
                int_tid,
                ArgConvention.comptime_param,
                PassingKind.pos_or_kw,
                True,
                default_call,
            ),
            ParamPassingMode.pos_or_kw,
        )
    )
    var state = GeneratorPartialState(
        DeclId(501),
        int_tid,
        p_specs^,
        [True, True],
        Dict[UInt32, PValue](),
        Set[UInt32](),
        Dict[UInt32, ParamExprId](),
        List[ConstraintId](),
    )

    var ctx = EvalContext()
    var pass_args: List[ParamExprId] = [exprs.make_int(5, int_tid)]
    var spec_res = specialize_generator_staged(
        state,
        ImmSpan(pass_args),
        ParamBindingMode.standard,
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        inliner,
        diag,
        FileSpan.INVALID,
    )
    assert_equal(spec_res[0].kind, EvalOutcomeKind.folded)
    assert_true(spec_res[1] is None)
    assert_equal(diag.committed_error_count(), 0)


def test_proposition_dag_and_cycle_stress_under_100ms() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var int_tid = types.intern(TypeKind.mlir_index_type())

    var ctx = EvalContext()
    var vars = List[ParamExprId]()
    for i in range(64):
        vars.append(
            exprs.intern(
                ParamExprNode.param_decl_ref(DeclId(UInt32(1000 + i)), int_tid)
            )
        )

    var t0 = perf_counter_ns()
    for i in range(63):
        var eq_args: List[ParamExprId] = [vars[i], vars[i + 1]]
        var eq_pe = exprs.fold_param_op(
            ParamOpCode.eq, exprs.push_args(ImmSpan(eq_args)), bool_tid
        )
        ctx.assumptions.push_cond_assumptions(eq_pe, exprs, traits)
    var cyc_args: List[ParamExprId] = [vars[63], vars[0]]
    var cyc_pe = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args(ImmSpan(cyc_args)), bool_tid
    )
    ctx.assumptions.push_cond_assumptions(cyc_pe, exprs, traits)
    var gt_args: List[ParamExprId] = [vars[0], exprs.make_int(10, int_tid)]
    ctx.assumptions.push_cond_assumptions(
        exprs.fold_param_op(
            ParamOpCode.gt, exprs.push_args(ImmSpan(gt_args)), bool_tid
        ),
        exprs,
        traits,
    )
    var q_args: List[ParamExprId] = [vars[63], exprs.make_int(5, int_tid)]
    var query = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args(ImmSpan(q_args)), bool_tid
    )
    var v = prove_bool_expr(
        ctx, types, exprs, origins, traits, PValue.symbolic_param_expr(query)
    )
    var elapsed_ns = perf_counter_ns() - t0
    assert_equal(v, TriBool.yes)
    assert_true(elapsed_ns < 100_000_000)


def test_conditional_conformance_and_fold_proposition_with_arena() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var confs = ConformanceArena()
    var constraints = ConstraintArena()
    var decls = DeclArena()
    var inliner = ApplyInlinerMemo()
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var sp = FileSpan(FileId(0), 5, 10)
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var empty_trefs = List[TraitRefId]()
    var eq_tr = traits.intern_trait_ref(
        DeclId(700),
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )
    var hash_tr = traits.intern_trait_ref(
        DeclId(701),
        SliceSpan.EMPTY,
        ImmSpan(empty_trefs),
        ImmSpan(empty_trefs),
        False,
    )

    var int_decl = decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            interner.intern("Int"),
            DeclId.INVALID,
            ModuleId(0),
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var noeq_decl = decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            interner.intern("NoEq"),
            DeclId.INVALID,
            ModuleId(0),
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var t_param_decl = decls.alloc_decl(
        DeclEntry(
            DeclKind.param_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            interner.intern("T"),
            DeclId.INVALID,
            ModuleId(0),
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var wrapper_decl = decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            interner.intern("Wrapper"),
            DeclId.INVALID,
            ModuleId(0),
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var cycle_decl = decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            interner.intern("SelfCycle"),
            DeclId.INVALID,
            ModuleId(0),
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )

    var t_pdecl_list: List[DeclId] = [t_param_decl]
    var wrapper_raw_tid = types.intern(
        TypeKind.struct_type(wrapper_decl, SliceSpan.EMPTY)
    )
    _ = decls.set_signature(
        wrapper_decl,
        DeclSignature(
            wrapper_decl,
            wrapper_raw_tid,
            decls.push_decl_ids(ImmSpan(t_pdecl_list)),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )

    var int_tid = types.intern(TypeKind.struct_type(int_decl, SliceSpan.EMPTY))
    var noeq_tid = types.intern(
        TypeKind.struct_type(noeq_decl, SliceSpan.EMPTY)
    )

    # Int conforms to Eq unconditionally
    _ = confs.add_conformance(
        ConformanceRecord(
            int_decl,
            ConformanceSpec(eq_tr, ConstraintId.INVALID, False, 0),
            ConformanceSourceKind.struct_decl,
            int_decl,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            False,
            DiagId.INVALID,
        )
    )

    # Wrapper[T]: Hash where T: Eq (using param_index_ref(0, 0) AND param_decl_ref(t_param_decl))
    var t_idx_ref = exprs.intern(
        ParamExprNode.param_index_ref(0, 0, types.type_type())
    )
    var cond_t_eq = constraints.intern(
        exprs.intern(ParamExprNode.type_conforms_to_trait(t_idx_ref, eq_tr)),
        0,
        sp,
    )
    _ = confs.add_conformance(
        ConformanceRecord(
            wrapper_decl,
            ConformanceSpec(hash_tr, cond_t_eq, False, 0),
            ConformanceSourceKind.struct_decl,
            wrapper_decl,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            False,
            DiagId.INVALID,
        )
    )

    var int_arg: List[ParamExprId] = [exprs.make_type(int_tid)]
    var wrapper_int_tid = types.intern(
        TypeKind.struct_type(
            wrapper_decl, types.intern_param_slice(ImmSpan(int_arg))
        )
    )
    var noeq_arg: List[ParamExprId] = [exprs.make_type(noeq_tid)]
    var wrapper_noeq_tid = types.intern(
        TypeKind.struct_type(
            wrapper_decl, types.intern_param_slice(ImmSpan(noeq_arg))
        )
    )

    var ctx = EvalContext()
    assert_equal(
        check_conformance_with_assumptions(
            wrapper_int_tid,
            hash_tr,
            ctx,
            types,
            exprs,
            origins,
            traits,
            confs,
            constraints,
            decls,
            inliner,
            diag,
            sp,
        ),
        TriBool.yes,
    )
    assert_equal(
        check_conformance_with_assumptions(
            wrapper_noeq_tid,
            hash_tr,
            ctx,
            types,
            exprs,
            origins,
            traits,
            confs,
            constraints,
            decls,
            inliner,
            diag,
            sp,
        ),
        TriBool.no,
    )

    # Also verify source-style param_decl_ref conditional conformance via a second Wrapper2
    var t_decl_ref = exprs.intern(
        ParamExprNode.param_decl_ref(t_param_decl, types.type_type())
    )
    var cond_t_decl_eq = constraints.intern(
        exprs.intern(ParamExprNode.type_conforms_to_trait(t_decl_ref, eq_tr)),
        0,
        sp,
    )
    var wrapper2_decl = decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            interner.intern("Wrapper2"),
            DeclId.INVALID,
            ModuleId(0),
            ScopeId.INVALID,
            sp,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var wrapper2_raw_tid = types.intern(
        TypeKind.struct_type(wrapper2_decl, SliceSpan.EMPTY)
    )
    _ = decls.set_signature(
        wrapper2_decl,
        DeclSignature(
            wrapper2_decl,
            wrapper2_raw_tid,
            decls.push_decl_ids(ImmSpan(t_pdecl_list)),
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    _ = confs.add_conformance(
        ConformanceRecord(
            wrapper2_decl,
            ConformanceSpec(hash_tr, cond_t_decl_eq, False, 0),
            ConformanceSourceKind.struct_decl,
            wrapper2_decl,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            False,
            DiagId.INVALID,
        )
    )
    var wrapper2_int_tid = types.intern(
        TypeKind.struct_type(
            wrapper2_decl, types.intern_param_slice(ImmSpan(int_arg))
        )
    )
    assert_equal(
        check_conformance_with_assumptions(
            wrapper2_int_tid,
            hash_tr,
            ctx,
            types,
            exprs,
            origins,
            traits,
            confs,
            constraints,
            decls,
            inliner,
            diag,
            sp,
        ),
        TriBool.yes,
    )

    # Self-cycle conformance terminates cleanly with TriBool.unknown
    var cycle_tid = types.intern(
        TypeKind.struct_type(cycle_decl, SliceSpan.EMPTY)
    )
    var cond_self_cycle = constraints.intern(
        exprs.intern(
            ParamExprNode.type_conforms_to_trait(
                exprs.make_type(cycle_tid), hash_tr
            )
        ),
        0,
        sp,
    )
    _ = confs.add_conformance(
        ConformanceRecord(
            cycle_decl,
            ConformanceSpec(hash_tr, cond_self_cycle, False, 0),
            ConformanceSourceKind.struct_decl,
            cycle_decl,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            False,
            DiagId.INVALID,
        )
    )
    assert_equal(
        check_conformance_with_assumptions(
            cycle_tid,
            hash_tr,
            ctx,
            types,
            exprs,
            origins,
            traits,
            confs,
            constraints,
            decls,
            inliner,
            diag,
            sp,
        ),
        TriBool.unknown,
    )

    # fold_proposition and discharge_constraint_list with ConformanceArena + logical_and/or
    var conf_int_eq = exprs.intern(
        ParamExprNode.type_conforms_to_trait(exprs.make_type(int_tid), eq_tr)
    )
    var true_pe = exprs.make_bool(True)
    var false_pe = exprs.make_bool(False)
    var and_pe = exprs.fold_param_op(
        ParamOpCode.logical_and,
        exprs.push_args([true_pe, conf_int_eq]),
        bool_tid,
    )
    var or_pe = exprs.fold_param_op(
        ParamOpCode.logical_or,
        exprs.push_args([false_pe, conf_int_eq]),
        bool_tid,
    )
    var fr_and = fold_proposition(
        and_pe,
        ctx,
        types,
        exprs,
        origins,
        traits,
        confs,
        decls,
        inliner,
        diag,
        sp,
    )
    assert_equal(fr_and[0], TriBool.yes)
    var fr_or = fold_proposition(
        or_pe,
        ctx,
        types,
        exprs,
        origins,
        traits,
        confs,
        decls,
        inliner,
        diag,
        sp,
    )
    assert_equal(fr_or[0], TriBool.yes)

    var cid_and = constraints.intern(and_pe, 0, sp)
    var cid_wrap = constraints.intern(
        exprs.intern(
            ParamExprNode.type_conforms_to_trait(
                exprs.make_type(wrapper_int_tid), hash_tr
            )
        ),
        0,
        sp,
    )
    var cids_check: List[ConstraintId] = [cid_and, cid_wrap]
    var d_out = discharge_constraint_list(
        ImmSpan(cids_check),
        ctx,
        types,
        exprs,
        origins,
        traits,
        constraints,
        confs,
        decls,
        inliner,
        interner,
        diag,
        sp,
        allow_deferral=False,
    )
    assert_equal(d_out.verdict, TriBool.yes)
    assert_false(d_out.emitted_diag.is_valid())


def test_m3b_r6_concrete_dtype_and_type_eq_ne_folding() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var ctx = EvalContext()
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var f64_tid = types.intern(TypeKind.pop_float_literal_type())

    var dtype_decl = DeclId(301)
    var dtype_tid = types.intern(
        TypeKind.struct_type(dtype_decl, SliceSpan.EMPTY)
    )
    var dt_f32 = exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(
                dtype_tid,
                exprs.push_args(
                    [exprs.intern(ParamExprNode.value(PValue.dtype_val(81)))]
                ),
            )
        )
    )
    var dt_f64 = exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(
                dtype_tid,
                exprs.push_args(
                    [exprs.intern(ParamExprNode.value(PValue.dtype_val(83)))]
                ),
            )
        )
    )
    var dt_ne = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([dt_f32, dt_f64]), bool_tid
    )
    var dt_eq = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([dt_f32, dt_f64]), bool_tid
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(dt_ne),
        ),
        TriBool.yes,
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(dt_eq),
        ),
        TriBool.no,
    )

    var str_tid = types.string_type()
    var str_pe = exprs.make_type(str_tid)
    var int_pe = exprs.make_type(int_tid)
    var type_eq = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([str_pe, int_pe]), bool_tid
    )
    var type_ne = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([str_pe, int_pe]), bool_tid
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(type_eq),
        ),
        TriBool.no,
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(type_ne),
        ),
        TriBool.yes,
    )

    # Partially-symbolic struct_val[T] vs struct_val[Int] must stay unknown
    var box_decl = DeclId(302)
    var t_param = DeclId(303)
    var sym_t_tid = types.intern(TypeKind.param_decl_type(t_param))
    var box_sym_tid = types.intern(
        TypeKind.struct_type(
            box_decl, types.intern_param_slice([exprs.make_type(sym_t_tid)])
        )
    )
    var box_int_tid = types.intern(
        TypeKind.struct_type(
            box_decl, types.intern_param_slice([exprs.make_type(int_tid)])
        )
    )
    var one_pe = exprs.make_int(1, int_tid)
    var box_sym_val = exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(box_sym_tid, exprs.push_args([one_pe]))
        )
    )
    var box_int_val = exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(box_int_tid, exprs.push_args([one_pe]))
        )
    )
    var sym_eq = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([box_sym_val, box_int_val]), bool_tid
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(sym_eq),
        ),
        TriBool.unknown,
    )

    # NaN float inside concrete struct_val: == is False (TriBool.no), != is True (TriBool.yes)
    var nan_pe = exprs.intern(
        ParamExprNode.value(PValue.float_val(CANONICAL_NAN_BITS, f64_tid))
    )
    var box_nan_a = exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(box_int_tid, exprs.push_args([nan_pe]))
        )
    )
    var box_nan_b = exprs.intern(
        ParamExprNode.value(
            PValue.struct_val(box_int_tid, exprs.push_args([nan_pe]))
        )
    )
    var nan_eq = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([box_nan_a, box_nan_b]), bool_tid
    )
    var nan_ne = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([box_nan_a, box_nan_b]), bool_tid
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(nan_eq),
        ),
        TriBool.no,
    )
    assert_equal(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(nan_ne),
        ),
        TriBool.yes,
    )


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_propositions", filter)
    runner.run(
        "test_residue_bound_tightening_crt_and_affine_intervals",
        test_residue_bound_tightening_crt_and_affine_intervals,
    )
    runner.run(
        "test_discharge_where_even_custom_else_and_inconclusive_apply",
        test_discharge_where_even_custom_else_and_inconclusive_apply,
    )
    runner.run(
        "test_moco_4308_4355_3531_conformance_and_type_refinement",
        test_moco_4308_4355_3531_conformance_and_type_refinement,
    )
    runner.run(
        "test_specialize_generator_staged_inliner_memo_m3a_caveat1",
        test_specialize_generator_staged_inliner_memo_m3a_caveat1,
    )
    runner.run(
        "test_proposition_dag_and_cycle_stress_under_100ms",
        test_proposition_dag_and_cycle_stress_under_100ms,
    )
    runner.run(
        "test_conditional_conformance_and_fold_proposition_with_arena",
        test_conditional_conformance_and_fold_proposition_with_arena,
    )
    runner.run(
        "test_m3b_r6_concrete_dtype_and_type_eq_ne_folding",
        test_m3b_r6_concrete_dtype_and_type_eq_ne_folding,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
