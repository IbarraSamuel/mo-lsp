"""Unit tests for M3a Layer 2 WhereAssumptionSet, rollback, SpecToken buffers, and R25-1/R25-2."""

from std.collections import Dict, ImmSpan, List, Optional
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
    ConstraintExpr,
    DeferredBranchError,
    EvalContext,
    EvalOutcomeKind,
    IntConstraintFact,
    WhereAssumptionSet,
    prove_affine_mod_eq,
    prove_affine_rem_s_eq,
    prove_bool_expr,
    unify_origins,
    unify_types,
)
from mo_check.eval.stage1_fold import eval_param_expr
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
)
from mo_check.ir.traits_ir import TraitRefArena
from mo_check.ir.types import TypeArena, TypeKind


def test_where_assumption_set_empty_rigid_vs_assumed_unification() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var ctx = EvalContext()
    var memo = Dict[UInt64, Bool]()

    var t_decl = types.intern(TypeKind.param_decl_type(DeclId(10)))
    var t_int = types.intern(TypeKind.struct_type(DeclId(20), SliceSpan.EMPTY))

    # EMPTY mode: rigid unification rejects T != Int and populates unify_memo
    assert_false(ctx.assumptions.has_assumptions())
    assert_false(unify_types(ctx, types, exprs, origins, t_decl, t_int, memo))
    assert_equal(len(memo), 1)

    # Under WhereAssumptionSet T == Int (MOCO-4355): unifies cleanly AND bypasses memo!
    var scope_guard = ctx.push_assumption_scope()
    var e_decl = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(10), types.type_type())
    )
    var e_int = exprs.make_type(t_int)
    ctx.assumptions.union_eq_in(exprs, e_decl, e_int)
    assert_true(ctx.assumptions.has_assumptions())
    assert_true(unify_types(ctx, types, exprs, origins, t_decl, t_int, memo))
    # Memo must still contain only the rigid False entry (MOCO-4355)!
    assert_equal(len(memo), 1)

    # Pop restores rigid mode
    ctx.pop_assumption_scope(scope_guard)
    assert_false(ctx.assumptions.has_assumptions())
    assert_false(unify_types(ctx, types, exprs, origins, t_decl, t_int, memo))


def test_transactional_rollback_including_bool_constraints_and_crt() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var ctx = EvalContext()
    var n_pid = exprs.intern(
        ParamExprNode.param_decl_ref(
            DeclId(1), types.intern(TypeKind.mlir_index_type())
        )
    )
    var b_pid = exprs.intern(
        ParamExprNode.param_decl_ref(
            DeclId(2), types.intern(TypeKind.mlir_int_type(1, False))
        )
    )

    var scope_guard = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_gt(n_pid, 0)
    ctx.assumptions.add_int_mod_eq(n_pid, 2, 0)
    ctx.assumptions.add_int_mod_eq(n_pid, 3, 1)
    ctx.assumptions.register_bool_constraint(b_pid, ConstraintId(5))
    ctx.assumptions.add_raw_fact(b_pid)
    ctx.assumptions.add_negated_identical(n_pid, b_pid)

    var fact = ctx.assumptions.int_facts.find(n_pid).value().copy()
    assert_true(fact.proves_gt(0) == TriBool.yes)
    # CRT: n % 2 == 0 and n % 3 == 1 => n % 6 == 4
    assert_true(fact.proves_mod_eq(6, 4) == TriBool.yes)
    assert_true(b_pid in ctx.assumptions.bool_constraints)
    assert_true(ctx.assumptions.is_negated_identical(n_pid, b_pid))

    ctx.pop_assumption_scope(scope_guard)
    assert_false(n_pid in ctx.assumptions.int_facts)
    assert_false(b_pid in ctx.assumptions.bool_constraints)
    assert_false(ctx.assumptions.is_negated_identical(n_pid, b_pid))
    assert_equal(len(ctx.assumptions.raw_facts), 0)

    # Contradiction CRT test: n % 2 == 0 and n % 2 == 1
    var f2 = IntConstraintFact.unconstrained(n_pid)
    _ = f2.add_mod_eq(2, 0)
    _ = f2.add_mod_eq(2, 1)
    assert_true(f2.is_contradictory())


def test_moco_4308_effective_trait_bounds_and_spec_token_out_of_order() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()

    var base_t = traits.intern_simple(DeclId(100))
    var anc: List[TraitRefId] = [base_t]
    var imm_p: List[TraitRefId] = [base_t]
    var sub_t = traits.intern_trait_ref(
        DeclId(101), SliceSpan.EMPTY, ImmSpan(imm_p), ImmSpan(anc)
    )
    var joint_t = traits.intern_simple(DeclId(102))

    var t_param = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(1), types.type_type())
    )
    ctx.assumptions.register_declared_trait(t_param, sub_t)
    ctx.assumptions.add_trait_bound(t_param, joint_t)
    var eff = ctx.assumptions.effective_trait_bounds(t_param, traits)
    assert_true(base_t in eff)
    assert_true(sub_t in eff)
    assert_true(joint_t in eff)

    # SpecToken out-of-order commit/discard (MOCO-4110)
    var sp = FileSpan(FileId(0), 10, 20)
    var t_tok = ctx.begin_speculative_diags()
    var t_did = ctx._emit_diag(diag, "spec-t", sp, "true arm error")
    ctx.end_speculative_diags(t_tok, diag, commit=False)

    var f_tok = ctx.begin_speculative_diags()
    var f_did = ctx._emit_diag(diag, "spec-f", sp, "false arm error")
    ctx.end_speculative_diags(f_tok, diag, commit=False)

    # Neither is committed yet
    assert_equal(diag.committed_count(), 0)
    # Defer true arm, commit false arm out-of-order
    var sel_pid = exprs.make_bool(True)
    ctx.record_deferred_branch_error(
        DeferredBranchError(sel_pid, True, t_did), t_tok
    )
    ctx.commit_speculative_diags(f_tok, diag)
    assert_equal(diag.committed_count(), 1)
    assert_true(diag.is_record_committed(f_did))
    assert_false(diag.is_record_committed(t_did))

    # Later commit deferred true-arm error when instantiated with True
    var committed_opt = ctx.commit_deferred_branch_errors(sel_pid, True, diag)
    assert_true(Bool(committed_opt))
    assert_true(diag.is_record_committed(t_did))
    assert_equal(diag.committed_count(), 2)


def test_r25_1_scc_origin_memo_and_r25_2_peer_cycle_isolation() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var ctx = EvalContext()

    var t0 = perf_counter_ns()
    var o_a = origins.intern_param_decl_ref(DeclId(1), OriginMutability.mut())
    var o_b = origins.intern_param_decl_ref(DeclId(2), OriginMutability.mut())
    var f_a = o_a
    var f_b = o_b
    for i in range(64):
        f_a = origins.intern_field(f_a, UInt32(10 + i), DeclId(UInt32(100 + i)))
        f_b = origins.intern_field(f_b, UInt32(10 + i), DeclId(UInt32(100 + i)))

    ctx.assumptions.assumed_origin_eqs.append((o_a, o_b))
    var res = unify_origins(ctx, origins, exprs, f_a, f_b)
    assert_true(res == TriBool.yes)
    var elapsed_ns = perf_counter_ns() - t0
    assert_true(elapsed_ns < 100_000_000)

    # R25-2: peer cycle isolation in BOOL_PEERS
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var p1 = exprs.intern(ParamExprNode.param_decl_ref(DeclId(50), bool_tid))
    var p2 = exprs.intern(ParamExprNode.param_decl_ref(DeclId(51), bool_tid))
    var p3 = exprs.intern(ParamExprNode.param_decl_ref(DeclId(52), bool_tid))
    ctx.assumptions.union_eq(p1, p2)
    ctx.assumptions.union_eq(p2, p3)
    ctx.assumptions.add_raw_fact(p3)

    var v1 = prove_bool_expr(
        ctx, types, exprs, origins, traits, PValue.symbolic_param_expr(p1)
    )
    assert_true(v1 == TriBool.yes)


def test_origin_eq_rollback_nested_select_logical_and_rebind_spec_token() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 12, 24)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    # 1. assumed_origin_eqs rollback across push/pop_assumption_scope
    var oa = origins.intern_param_decl_ref(DeclId(11), OriginMutability.mut())
    var ob = origins.intern_param_decl_ref(DeclId(12), OriginMutability.mut())
    var oeq = exprs.intern(ParamExprNode.origin_eq(oa, ob))
    var g = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(oeq, exprs, traits, invert=False)
    assert_equal(len(ctx.assumptions.assumed_origin_eqs), 1)
    assert_true(unify_origins(ctx, origins, exprs, oa, ob) == TriBool.yes)
    assert_true(ctx.assumptions.has_assumptions())
    ctx.pop_assumption_scope(g)
    assert_equal(len(ctx.assumptions.assumed_origin_eqs), 0)
    assert_true(unify_origins(ctx, origins, exprs, oa, ob) == TriBool.unknown)
    assert_false(ctx.assumptions.has_assumptions())

    # 2. Nested select(n > 0, select(n > 0, 1, 1 // 0), 2) -> 0 deferred errors, 0 diags
    var n_pid = exprs.intern(ParamExprNode.param_decl_ref(DeclId(21), int_tid))
    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)
    var two = exprs.make_int(2, int_tid)
    var n_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([n_pid, zero]), bool_tid
    )
    var div_zero = exprs.fold_param_op(
        ParamOpCode.floordiv, exprs.push_args([one, zero]), int_tid
    )
    var inner_sel = exprs.fold_param_op(
        ParamOpCode.select, exprs.push_args([n_gt_0, one, div_zero]), int_tid
    )
    var outer_sel = exprs.fold_param_op(
        ParamOpCode.select, exprs.push_args([n_gt_0, inner_sel, two]), int_tid
    )
    var res_sel = eval_param_expr(
        outer_sel,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(res_sel.kind == EvalOutcomeKind.symbolic)
    assert_equal(len(ctx.deferred_errors), 0)
    assert_equal(diag.total_count(), 0)

    # 3. logical_and(n > 0, (1 // 0) == 0) under n == -1 -> bool_val(False), 0 diags
    var g_neg = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_eq(n_pid, -1)
    var dz_eq_0 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([div_zero, zero]), bool_tid
    )
    var and_expr = exprs.fold_param_op(
        ParamOpCode.logical_and, exprs.push_args([n_gt_0, dz_eq_0]), bool_tid
    )
    var res_and = eval_param_expr(
        and_expr,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        sp,
        emit_div_zero_error=True,
    )
    ctx.pop_assumption_scope(g_neg)
    assert_true(res_and.kind == EvalOutcomeKind.folded)
    if case .bool_val(b) = res_and.value:
        assert_false(b)
    else:
        assert_true(False)
    assert_equal(diag.total_count(), 0)

    # 4. conforms_to(T, Movable) and downcast[T, Movable]
    var movable_tr = traits.intern_simple(DeclId(300))
    var t_param = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(30), types.type_type())
    )
    var conf_t = exprs.intern(
        ParamExprNode.type_conforms_to_trait(t_param, movable_tr)
    )
    var down_t = exprs.intern(ParamExprNode.downcast(t_param, movable_tr))
    var conf_and_down = exprs.fold_param_op(
        ParamOpCode.logical_and, exprs.push_args([conf_t, down_t]), bool_tid
    )
    var g_not_mov = ctx.push_assumption_scope()
    ctx.assumptions.add_negated_trait_bound(t_param, movable_tr)
    var r_not_mov = eval_param_expr(
        conf_and_down, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_assumption_scope(g_not_mov)
    assert_true(r_not_mov.kind == EvalOutcomeKind.folded)
    if case .bool_val(b) = r_not_mov.value:
        assert_false(b)
    else:
        assert_true(False)
    assert_equal(diag.committed_count(), 0)

    var r_unk_mov = eval_param_expr(
        conf_and_down, ctx, types, exprs, origins, traits, diag, sp
    )
    assert_true(r_unk_mov.kind != EvalOutcomeKind.error_poisoned)
    assert_equal(diag.committed_count(), 0)

    # 5. _eval_rebind_op inside symbolic select(flag, rebind(T, Movable), T) under T: not Movable -> buffered in SpecToken
    var flag_pid = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(40), bool_tid)
    )
    var movable_tid = types.intern(TypeKind.trait_type(movable_tr))
    var rebind_t = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.rebind, exprs.push_args([t_param]), movable_tid
        )
    )
    var sel_reb = exprs.fold_param_op(
        ParamOpCode.select,
        exprs.push_args([flag_pid, rebind_t, t_param]),
        types.type_type(),
    )
    var g_reb = ctx.push_assumption_scope()
    ctx.assumptions.add_negated_trait_bound(t_param, movable_tr)
    var res_reb = eval_param_expr(
        sel_reb, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_assumption_scope(g_reb)
    assert_true(res_reb.kind == EvalOutcomeKind.symbolic)
    assert_equal(diag.committed_count(), 0)
    assert_equal(len(ctx.deferred_errors), 1)


def test_mod_oob_and_rem_s_sign_semantics() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var ctx = EvalContext()
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var n_pid = exprs.intern(ParamExprNode.param_decl_ref(DeclId(60), int_tid))
    var two = exprs.make_int(2, int_tid)
    var neg1 = exprs.make_int(-1, int_tid)
    var three = exprs.make_int(3, int_tid)

    # 1. prove_affine_mod_eq OOB -1 and 2 -> TriBool.no (even unconstrained)
    assert_true(prove_affine_mod_eq(n_pid, 2, -1, ctx, exprs) == TriBool.no)
    assert_true(prove_affine_mod_eq(n_pid, 2, 2, ctx, exprs) == TriBool.no)
    var g_odd = ctx.push_assumption_scope()
    ctx.assumptions.add_int_mod_eq(n_pid, 2, 1)
    assert_true(prove_affine_mod_eq(n_pid, 2, -1, ctx, exprs) == TriBool.no)
    assert_true(
        ctx.assumptions.int_facts.find(n_pid).value().proves_mod_eq(2, -1)
        == TriBool.no
    )
    ctx.pop_assumption_scope(g_odd)

    # 2. n % 2 == -1 marks contradictory; n % 2 != -1 is non-corrupting
    var n_mod_2 = exprs.fold_param_op(
        ParamOpCode.mod, exprs.push_args([n_pid, two]), int_tid
    )
    var mod_eq_neg1 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([n_mod_2, neg1]), bool_tid
    )
    var mod_ne_neg1 = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([n_mod_2, neg1]), bool_tid
    )
    var g_mod_eq = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        mod_eq_neg1, exprs, traits, invert=False
    )
    assert_true(
        ctx.assumptions.int_facts.find(n_pid).value().is_contradictory()
    )
    ctx.pop_assumption_scope(g_mod_eq)

    var g_mod_ne = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        mod_ne_neg1, exprs, traits, invert=False
    )
    assert_true(prove_affine_mod_eq(n_pid, 2, 0, ctx, exprs) == TriBool.unknown)
    assert_true(prove_affine_mod_eq(n_pid, 2, 1, ctx, exprs) == TriBool.unknown)
    ctx.pop_assumption_scope(g_mod_ne)

    # 3. n rem_s 2 == -1 tightens n <= -1 and refutes n == 3
    var n_rems_2 = exprs.fold_param_op(
        ParamOpCode.rem_s, exprs.push_args([n_pid, two]), int_tid
    )
    var rems_eq_neg1 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([n_rems_2, neg1]), bool_tid
    )
    var rems_ne_neg1 = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([n_rems_2, neg1]), bool_tid
    )
    var n_eq_3 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([n_pid, three]), bool_tid
    )
    var g_rems = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        rems_eq_neg1, exprs, traits, invert=False
    )
    assert_true(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(n_eq_3),
        )
        == TriBool.no
    )
    assert_true(prove_affine_rem_s_eq(n_pid, 2, -1, ctx, exprs) == TriBool.yes)
    assert_true(prove_affine_rem_s_eq(n_pid, 2, 1, ctx, exprs) == TriBool.no)
    ctx.pop_assumption_scope(g_rems)

    # n rem_s 2 != -1 must NOT exclude n == 3
    var g_rems_ne = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(
        rems_ne_neg1, exprs, traits, invert=False
    )
    assert_true(
        prove_bool_expr(
            ctx,
            types,
            exprs,
            origins,
            traits,
            PValue.symbolic_param_expr(n_eq_3),
        )
        == TriBool.unknown
    )
    ctx.pop_assumption_scope(g_rems_ne)


def test_r28_sibling_frame_env_sig_uniqueness_and_o1_push_pop() raises:
    var ctx = EvalContext()
    var sig_root0 = ctx.current_env_sig()

    # Sibling 1: push -> bind -> check sig -> pop
    var f1 = ctx.push_frame()
    ctx.bind_decl(DeclId(100), PValue.int_val(1, TypeId(0)))
    ctx.bind_local(UInt32(42), PValue.int_val(7, TypeId(0)))
    var sig_sib1 = ctx.current_env_sig()
    ctx.pop_frame(f1)
    assert_equal(ctx.current_env_sig(), sig_root0)

    # Sibling 2: identical mutation count after pop must NOT collide!
    var f2 = ctx.push_frame()
    ctx.bind_decl(DeclId(100), PValue.int_val(1, TypeId(0)))
    ctx.bind_local(UInt32(42), PValue.int_val(7, TypeId(0)))
    var sig_sib2 = ctx.current_env_sig()
    assert_true(sig_sib1 != sig_sib2)
    ctx.pop_frame(f2)
    assert_equal(ctx.current_env_sig(), sig_root0)

    # update_local on enclosing frame updates current_env_sig cleanly
    var f_outer = ctx.push_frame()
    ctx.bind_local(UInt32(77), PValue.int_val(1, TypeId(0)))
    var f_inner = ctx.push_frame()
    var sig_before_upd = ctx.current_env_sig()
    ctx.update_local(UInt32(77), PValue.int_val(2, TypeId(0)))
    assert_true(ctx.current_env_sig() != sig_before_upd)
    ctx.pop_frame(f_inner)
    ctx.pop_frame(f_outer)
    assert_equal(ctx.current_env_sig(), sig_root0)


def test_incremental_poisoned_eq_roots_and_rollback() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var int64_tid = types.intern(TypeKind.mlir_int_type(64, True))
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var a = exprs.intern(ParamExprNode.param_decl_ref(DeclId(801), int_tid))
    var b = exprs.intern(ParamExprNode.param_decl_ref(DeclId(802), int_tid))
    var c = exprs.intern(ParamExprNode.param_decl_ref(DeclId(803), int_tid))
    var d = exprs.intern(ParamExprNode.param_decl_ref(DeclId(804), int_tid))
    var x = exprs.intern(ParamExprNode.param_decl_ref(DeclId(805), int_tid))
    var y = exprs.intern(ParamExprNode.param_decl_ref(DeclId(806), int_tid))

    var one = exprs.make_int(1, int_tid)
    var one_i64 = exprs.make_int(1, int64_tid)
    var two = exprs.make_int(2, int_tid)
    var b_true = exprs.make_bool(True)
    var b_false = exprs.make_bool(False)
    var s_a = exprs.intern(ParamExprNode.value(PValue.string_val(UInt32(10))))
    var s_b = exprs.intern(ParamExprNode.value(PValue.string_val(UInt32(11))))
    var dt_f32 = exprs.intern(ParamExprNode.value(PValue.dtype_val(UInt16(1))))
    var dt_i32 = exprs.intern(ParamExprNode.value(PValue.dtype_val(UInt16(2))))
    var did1 = diag.emit("eq-poison-1", FileSpan.INVALID, "bad param expr 1")
    var did2 = diag.emit("eq-poison-2", FileSpan.INVALID, "bad param expr 2")
    var err_pe1 = exprs.make_error_pval(did1)
    var err_pe2 = exprs.make_error_pval(did2)

    assert_false(ctx.assumptions.has_any_poisoned_eq())
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(a)))

    # 1. Direct contradictory concrete equality `1 == 2` + clean rollback
    var g1 = ctx.push_assumption_scope()
    ctx.assumptions.union_eq_in(exprs, one, two)
    assert_true(ctx.assumptions.has_any_poisoned_eq())
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(one)))
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(two)))
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(c)))
    ctx.pop_assumption_scope(g1)
    assert_false(ctx.assumptions.has_any_poisoned_eq())
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(one)))
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(two)))

    # 2. Consistent concrete equality `a == 1` and `a == 1_i64` must NOT poison
    var g_ok = ctx.push_assumption_scope()
    ctx.assumptions.union_eq_in(exprs, a, one)
    ctx.assumptions.union_eq_in(exprs, a, one_i64)
    assert_false(ctx.assumptions.has_any_poisoned_eq())
    assert_true(Bool(ctx.assumptions.get_eq_const_witness(a)))
    ctx.pop_assumption_scope(g_ok)

    # 3. Transitive merge contradiction: `a == 1`, `b == 2`, then nested `a == b`
    var g_outer = ctx.push_assumption_scope()
    ctx.assumptions.union_eq_in(exprs, a, one)
    ctx.assumptions.union_eq_in(exprs, b, two)
    ctx.assumptions.union_eq_in(exprs, c, d)
    assert_false(ctx.assumptions.has_any_poisoned_eq())
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(a)))
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(b)))

    var g_inner = ctx.push_assumption_scope()
    ctx.assumptions.union_eq(a, b)
    assert_true(ctx.assumptions.has_any_poisoned_eq())
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(a)))
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(b)))
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(c)))
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(d)))

    # Merging an error expr upgrades DiagId.INVALID -> real DiagId
    var g_err = ctx.push_assumption_scope()
    ctx.assumptions.union_eq_in(exprs, a, err_pe1)
    assert_equal(ctx.assumptions.is_eq_root_poisoned(a).value(), did1)
    assert_equal(ctx.assumptions.is_eq_root_poisoned(b).value(), did1)
    ctx.pop_assumption_scope(g_err)
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(a)))
    assert_equal(ctx.assumptions.is_eq_root_poisoned(a).value(), DiagId.INVALID)

    # Pop inner merge: a and b cleanly un-poisoned and keep witnesses 1 and 2
    ctx.pop_assumption_scope(g_inner)
    assert_false(ctx.assumptions.has_any_poisoned_eq())
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(a)))
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(b)))
    if case .some(.int_val(va, _)) = ctx.assumptions.get_eq_const_witness(a):
        assert_equal(va, Int64(1))
    else:
        assert_true(False)
    if case .some(.int_val(vb, _)) = ctx.assumptions.get_eq_const_witness(b):
        assert_equal(vb, Int64(2))
    else:
        assert_true(False)
    ctx.pop_assumption_scope(g_outer)
    assert_false(ctx.assumptions.has_any_poisoned_eq())
    assert_false(Bool(ctx.assumptions.get_eq_const_witness(a)))

    # 4. Bool, String, and DType scalar concrete contradictions + rollback
    var g_scalars = ctx.push_assumption_scope()
    ctx.assumptions.union_eq_in(exprs, b_true, b_false)
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(b_true)))
    ctx.assumptions.union_eq_in(exprs, s_a, s_b)
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(s_a)))
    ctx.assumptions.union_eq_in(exprs, dt_f32, dt_i32)
    assert_true(Bool(ctx.assumptions.is_eq_root_poisoned(dt_f32)))
    ctx.pop_assumption_scope(g_scalars)
    assert_false(ctx.assumptions.has_any_poisoned_eq())

    # 5. Direct error expr poison + transitive propagation + sync_symbolic_types bare union_eq
    var g_ep = ctx.push_assumption_scope()
    ctx.assumptions.union_eq_in(exprs, x, err_pe1)
    assert_equal(ctx.assumptions.is_eq_root_poisoned(x).value(), did1)
    ctx.assumptions.union_eq(y, x)
    assert_equal(ctx.assumptions.is_eq_root_poisoned(y).value(), did1)
    ctx.pop_assumption_scope(g_ep)
    assert_false(ctx.assumptions.has_any_poisoned_eq())

    ctx.assumptions.sync_symbolic_types(types, exprs)
    var g_sync = ctx.push_assumption_scope()
    ctx.assumptions.union_eq(x, err_pe2)
    assert_equal(ctx.assumptions.is_eq_root_poisoned(x).value(), did2)
    ctx.pop_assumption_scope(g_sync)
    assert_false(ctx.assumptions.has_any_poisoned_eq())
    assert_false(Bool(ctx.assumptions.is_eq_root_poisoned(x)))
    _ = bool_tid


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_assumptions", filter)
    runner.run(
        "test_where_assumption_set_empty_rigid_vs_assumed_unification",
        test_where_assumption_set_empty_rigid_vs_assumed_unification,
    )
    runner.run(
        "test_transactional_rollback_including_bool_constraints_and_crt",
        test_transactional_rollback_including_bool_constraints_and_crt,
    )
    runner.run(
        "test_moco_4308_effective_trait_bounds_and_spec_token_out_of_order",
        test_moco_4308_effective_trait_bounds_and_spec_token_out_of_order,
    )
    runner.run(
        "test_r25_1_scc_origin_memo_and_r25_2_peer_cycle_isolation",
        test_r25_1_scc_origin_memo_and_r25_2_peer_cycle_isolation,
    )
    runner.run(
        "test_origin_eq_rollback_nested_select_logical_and_rebind_spec_token",
        test_origin_eq_rollback_nested_select_logical_and_rebind_spec_token,
    )
    runner.run(
        "test_mod_oob_and_rem_s_sign_semantics",
        test_mod_oob_and_rem_s_sign_semantics,
    )
    runner.run(
        "test_r28_sibling_frame_env_sig_uniqueness_and_o1_push_pop",
        test_r28_sibling_frame_env_sig_uniqueness_and_o1_push_pop,
    )
    runner.run(
        "test_incremental_poisoned_eq_roots_and_rollback",
        test_incremental_poisoned_eq_roots_and_rollback,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
