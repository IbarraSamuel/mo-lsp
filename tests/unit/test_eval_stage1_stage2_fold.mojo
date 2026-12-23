"""Unit and stress tests for M3a Stage-1 BuiltinFunctionFolder, MOCO-2839/4110/4635, Stage-2 DAG & Pair[U_511, U_511]."""

from std.collections import Dict, ImmSpan, List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from std.time import perf_counter_ns
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalBudget, EvalContext, EvalOutcomeKind
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    BuiltinFunctionBody,
    BuiltinOpKind,
    GeneratorCallGraph,
    IndexParameterReplacer,
    Stage2ParamOpItem,
    can_hoist_param_expr,
    canonicalize_stage2_param_expr,
    eval_param_expr,
    eval_param_expr_with_inliner,
    fold_bigint_op,
    fold_builtin_fn,
    is_float_type_id,
    reorder_param_ops,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena
from mo_check.ir.param_expr import (
    SHARED_DAG_SATURATED_CAP,
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    compute_unfolded_tree_size,
)
from mo_check.ir.traits_ir import TraitRefArena
from mo_check.ir.types import TypeArena, TypeKind


def test_comptime_env_frame_chaining_and_moco_2839() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 1, 10)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    # Chained comptime env frames: comptime A = 16; comptime B = A * 2
    ctx.bind_decl(DeclId(1), PValue.int_val(16, int_tid))
    var a_ref = exprs.intern(ParamExprNode.param_decl_ref(DeclId(1), int_tid))
    var two_eid = exprs.make_int(2, int_tid)
    var mul_eid = exprs.fold_param_op(
        ParamOpCode.mul, exprs.push_args([a_ref, two_eid]), int_tid
    )
    var res_b = eval_param_expr(
        mul_eid, ctx, types, exprs, origins, traits, diag, sp
    )
    assert_true(res_b.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = res_b.value:
        assert_equal(iv, Int64(32))
    else:
        assert_true(False)

    # MOCO-2839: param_assert inside @always_inline("builtin") BuiltinFunctionFolder
    var n_decl = DeclId(10)
    var n_ref = exprs.intern(ParamExprNode.param_decl_ref(n_decl, int_tid))
    var zero_eid = exprs.make_int(0, int_tid)
    var gt_zero = exprs.fold_param_op(
        ParamOpCode.gt,
        exprs.push_args([n_ref, zero_eid]),
        types.intern(TypeKind.mlir_int_type(1, False)),
    )
    var body = BuiltinFunctionBody(
        DeclId(20),
        [
            BuiltinOpKind.param_assert(
                gt_zero, interner.intern("N must be positive"), sp
            ),
            BuiltinOpKind.ret_expr(n_ref),
        ],
        List[BuiltinOpKind](),
    )

    # 1) N = 4 -> passes
    var b_ok = Dict[DeclId, PValue]()
    b_ok[n_decl] = PValue.int_val(4, int_tid)
    var r_ok = fold_builtin_fn(
        body, b_ok, ctx, types, exprs, origins, traits, diag, interner, sp
    )
    assert_true(r_ok.kind == EvalOutcomeKind.folded)
    assert_false(diag.has_errors())

    # 2) N = -1 -> MUST fail in Stage 1 (MOCO-2839)!
    var b_bad = Dict[DeclId, PValue]()
    b_bad[n_decl] = PValue.int_val(-1, int_tid)
    var r_bad = fold_builtin_fn(
        body, b_bad, ctx, types, exprs, origins, traits, diag, interner, sp
    )
    assert_true(r_bad.kind == EvalOutcomeKind.error_poisoned)
    assert_true(diag.has_errors())

    # 3) Symbolic N -> bails out as symbolic so Stage 2/3 keeps param_assert
    var b_sym = Dict[DeclId, PValue]()
    var r_sym = fold_builtin_fn(
        body, b_sym, ctx, types, exprs, origins, traits, diag, interner, sp
    )
    assert_true(r_sym.kind == EvalOutcomeKind.symbolic)


def test_moco_4110_dead_branch_and_deferred_error() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 2, 12)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    var one = exprs.make_int(1, int_tid)
    var zero = exprs.make_int(0, int_tid)
    var div_zero = exprs.fold_param_op(
        ParamOpCode.floordiv, exprs.push_args([one, zero]), int_tid
    )

    # 1) Concrete True: `1 if True else (1 // 0)` must NOT touch dead arm
    var sel_true = exprs.fold_param_op(
        ParamOpCode.select,
        exprs.push_args([exprs.make_bool(True), one, div_zero]),
        int_tid,
    )
    var r1 = eval_param_expr(
        sel_true,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(r1.kind == EvalOutcomeKind.folded)
    assert_false(diag.has_errors())

    # 2) Symbolic `flag`: `1 if flag else (1 // 0)` defers false-arm error without poisoning generic
    var flag_eid = exprs.intern(
        ParamExprNode.param_decl_ref(
            DeclId(77), types.intern(TypeKind.mlir_int_type(1, False))
        )
    )
    var sel_sym = exprs.fold_param_op(
        ParamOpCode.select, exprs.push_args([flag_eid, one, div_zero]), int_tid
    )
    var r2 = eval_param_expr(
        sel_sym,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(r2.kind == EvalOutcomeKind.symbolic)
    assert_equal(diag.committed_error_count(), 0)
    assert_equal(len(ctx.deferred_errors), 1)
    # Commits only if later specialized with False (using returned sym_sel pid)
    var r2_pid = ParamExprId.INVALID
    if case .symbolic_param_expr(spid) = r2.value:
        r2_pid = spid
    assert_true(r2_pid.is_valid())
    var c_did = ctx.commit_deferred_branch_errors(r2_pid, False, diag)
    assert_true(Bool(c_did))
    assert_equal(diag.committed_error_count(), 1)

    # 3) Bug 3 regression: select(n > 0, add(1, 1), 1 // 0) where surviving arm folds (input != returned)
    var ctx3 = EvalContext()
    var diag3 = DiagnosticEngine()
    var n_eid = exprs.intern(ParamExprNode.param_decl_ref(DeclId(78), int_tid))
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var n_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([n_eid, zero]), bool_tid
    )
    # Force an unfolded add(1, 1) node via intern (not fold_param_op)
    var raw_add = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add, exprs.push_args([one, one]), int_tid
        )
    )
    var sel_unsimp = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.select,
            exprs.push_args([n_gt_0, raw_add, div_zero]),
            int_tid,
        )
    )
    var r3 = eval_param_expr(
        sel_unsimp,
        ctx3,
        types,
        exprs,
        origins,
        traits,
        diag3,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(r3.kind == EvalOutcomeKind.symbolic)
    assert_equal(diag3.committed_error_count(), 0)
    var ret_pid3 = ParamExprId.INVALID
    if case .symbolic_param_expr(spid3) = r3.value:
        ret_pid3 = spid3
    assert_true(ret_pid3.is_valid())
    assert_true(ret_pid3 != sel_unsimp)
    var c_did3 = ctx3.commit_deferred_branch_errors(ret_pid3, False, diag3)
    assert_true(Bool(c_did3))
    assert_equal(diag3.committed_error_count(), 1)
    assert_equal(diag3.get_record(c_did3.value()).code, "comptime-div-by-zero")


def test_float_type_aware_bigint_and_stage2_tarjan_moco_4635() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var interner = StringInterner()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 5, 20)

    # Float type awareness on bf16..f128
    var f64_tid = types.intern(
        TypeKind.mlir_opaque_type(interner.intern("f64"))
    )
    assert_true(is_float_type_id(types, interner, f64_tid))
    var int_tid = types.intern(TypeKind.mlir_index_type())
    assert_false(is_float_type_id(types, interner, int_tid))

    # Bigint arithmetic: (2^32 + 5) + (2^32 + 7) = 2*(2^32) + 12
    var s_a = exprs.push_bigint_limbs([UInt32(5), UInt32(1)])
    var s_b = exprs.push_bigint_limbs([UInt32(7), UInt32(1)])
    var bres = fold_bigint_op(
        ParamOpCode.add, s_a, False, s_b, False, int_tid, exprs
    )
    assert_true(Bool(bres))
    if case .bigint_val(s_sum, neg, _) = bres.value():
        assert_false(neg)
        var limbs = exprs.bigint_limbs_view(s_sum)
        assert_equal(limbs[0], UInt32(12))
        assert_equal(limbs[1], UInt32(2))
    else:
        assert_true(False)

    # Stage 2: Tarjan SCC + recursion depth limit
    var cg = GeneratorCallGraph()
    cg.add_edge(DeclId(1), DeclId(2))
    cg.add_edge(DeclId(2), DeclId(1))
    cg.add_edge(DeclId(3), DeclId(4))
    _ = cg.compute_tarjan_sccs()
    assert_true(DeclId(1) in cg.recursive_sccs)
    assert_true(DeclId(2) in cg.recursive_sccs)
    assert_false(DeclId(3) in cg.recursive_sccs)

    var inliner = ApplyInlinerMemo()
    ctx.budget.call_depth = ctx.budget.max_call_depth
    var rec_res = inliner.inline_apply(
        DeclId(1),
        ImmSpan(List[ParamExprId]()),
        ctx,
        exprs,
        types,
        origins,
        traits,
        diag,
        sp,
    )
    assert_true(rec_res.kind == EvalOutcomeKind.error_poisoned)
    ctx.budget.call_depth = 0

    # Stage 2: LiftAndFoldApply guardrail + ReorderParamOps
    var pure_one = exprs.make_int(1, int_tid)
    assert_true(can_hoist_param_expr(pure_one, 2, 1, exprs))
    var sel_guarded = exprs.fold_param_op(
        ParamOpCode.select,
        exprs.push_args([exprs.make_bool(True), pure_one, pure_one]),
        int_tid,
    )
    # select with concrete True folded to pure_one; test symbolic select
    var sym_c = exprs.intern(
        ParamExprNode.param_decl_ref(
            DeclId(5), types.intern(TypeKind.mlir_int_type(1, False))
        )
    )
    var sym_sel = exprs.fold_param_op(
        ParamOpCode.select,
        exprs.push_args([sym_c, pure_one, exprs.make_int(2, int_tid)]),
        int_tid,
    )
    assert_false(can_hoist_param_expr(sym_sel, 2, 1, exprs))
    _ = sel_guarded

    var ops: List[Stage2ParamOpItem] = [
        Stage2ParamOpItem(False, True, DeclId.INVALID, sym_c, [DeclId(1)]),
        Stage2ParamOpItem(True, False, DeclId(1), pure_one, List[DeclId]()),
    ]
    var reordered = reorder_param_ops(ImmSpan(ops))
    assert_true(reordered[0].is_declare)
    assert_true(reordered[1].is_assert)

    # MOCO-4635: param_list_get(tabulate(4, Mapper), 2) -> apply(Mapper, [2])
    var mapper = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(88), types.type_type())
    )
    var tab = exprs.intern(
        ParamExprNode.param_list_tabulate(
            exprs.make_int(4, int_tid), mapper, types.type_type()
        )
    )
    var get_2 = exprs.intern(
        ParamExprNode.param_list_get(
            tab, exprs.make_int(2, int_tid), types.type_type()
        )
    )
    var canon_2 = canonicalize_stage2_param_expr(
        get_2, ctx, types, exprs, origins, traits, diag, sp
    )
    if case .apply(m_out, a_span, _) = exprs.nodes[Int(canon_2.raw)]:
        assert_equal(m_out, mapper)
        var av = exprs._snapshot_args(a_span)
        assert_equal(len(av), 1)
        assert_equal(exprs._as_int_val(av[0]).value()[0], Int64(2))
    else:
        assert_true(False)


def test_pair_u511_and_tuple_type_dag_latency_under_100ms() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var diag = DiagnosticEngine()
    var sp = FileSpan(FileId(0), 0, 1)

    var t0 = perf_counter_ns()

    # Build Pair[U_511, U_511] AND 512-level tuple_type DAG
    var pair_decl = DeclId(500)
    var cur_struct = types.intern(
        TypeKind.struct_type(DeclId(501), SliceSpan.EMPTY)
    )
    var cur_tuple = cur_struct
    for _ in range(511):
        var p_s = exprs.make_type(cur_struct)
        cur_struct = types.intern(
            TypeKind.struct_type(
                pair_decl, types.intern_param_slice([p_s, p_s])
            )
        )
        cur_tuple = types.intern(
            TypeKind.tuple_type(types.intern_type_slice([cur_tuple, cur_tuple]))
        )

    var memo = Dict[TypeId, UInt64]()
    var sz_struct = compute_unfolded_tree_size(
        cur_struct,
        ImmSpan(types._nodes),
        ImmSpan(types._param_id_pool),
        ImmSpan(exprs.nodes),
        ImmSpan(types._type_id_pool),
        memo,
    )
    var sz_tuple = compute_unfolded_tree_size(
        cur_tuple,
        ImmSpan(types._nodes),
        ImmSpan(types._param_id_pool),
        ImmSpan(exprs.nodes),
        ImmSpan(types._type_id_pool),
        memo,
    )
    assert_equal(sz_struct, SHARED_DAG_SATURATED_CAP)
    assert_equal(sz_tuple, SHARED_DAG_SATURATED_CAP)

    # Also exercise IndexParameterReplacer over the 512-node DAG
    var empty_b = List[ParamExprId]()
    var repl = IndexParameterReplacer.full(ImmSpan(empty_b))
    var replaced_tuple = repl.replace_type(
        cur_tuple, exprs, types, origins, diag, sp
    )
    assert_equal(replaced_tuple, cur_tuple)

    var elapsed_ns = perf_counter_ns() - t0
    assert_true(elapsed_ns < 100_000_000)


def test_apply_inliner_mutual_recursion_and_symbolic_guard() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 6, 20)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var ping_d = DeclId(201)
    var pong_d = DeclId(202)
    var loop_d = DeclId(203)

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)
    var p0_eq_0 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([p0, zero]), bool_tid
    )
    var p0_minus_1 = exprs.fold_param_op(
        ParamOpCode.sub, exprs.push_args([p0, one]), int_tid
    )
    var p0_plus_1 = exprs.fold_param_op(
        ParamOpCode.add, exprs.push_args([p0, one]), int_tid
    )

    var ping_ref = exprs.intern(
        ParamExprNode.param_decl_ref(ping_d, types.type_type())
    )
    var pong_ref = exprs.intern(
        ParamExprNode.param_decl_ref(pong_d, types.type_type())
    )
    var loop_ref = exprs.intern(
        ParamExprNode.param_decl_ref(loop_d, types.type_type())
    )

    var call_pong = exprs.intern(
        ParamExprNode.apply(pong_ref, exprs.push_args([p0_minus_1]), int_tid)
    )
    var call_ping = exprs.intern(
        ParamExprNode.apply(ping_ref, exprs.push_args([p0_minus_1]), int_tid)
    )
    var ping_tmpl = exprs.fold_param_op(
        ParamOpCode.select, exprs.push_args([p0_eq_0, zero, call_pong]), int_tid
    )
    var pong_tmpl = exprs.fold_param_op(
        ParamOpCode.select, exprs.push_args([p0_eq_0, one, call_ping]), int_tid
    )
    var loop_tmpl = exprs.intern(
        ParamExprNode.apply(loop_ref, exprs.push_args([p0_plus_1]), int_tid)
    )

    var inliner = ApplyInlinerMemo()
    inliner.call_graph.add_edge(ping_d, pong_d)
    inliner.call_graph.add_edge(pong_d, ping_d)
    inliner.call_graph.add_edge(loop_d, loop_d)
    _ = inliner.call_graph.compute_tarjan_sccs()
    inliner.body_templates[ping_d] = ping_tmpl
    inliner.body_templates[pong_d] = pong_tmpl
    inliner.body_templates[loop_d] = loop_tmpl

    # 1. ping(4) -> 0, ping(5) -> 1
    var apply_p4 = exprs.intern(
        ParamExprNode.apply(
            ping_ref, exprs.push_args([exprs.make_int(4, int_tid)]), int_tid
        )
    )
    var r4 = eval_param_expr_with_inliner(
        apply_p4, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r4.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = r4.value:
        assert_equal(iv, Int64(0))
    else:
        assert_true(False)

    var apply_p5 = exprs.intern(
        ParamExprNode.apply(
            ping_ref, exprs.push_args([exprs.make_int(5, int_tid)]), int_tid
        )
    )
    var r5 = eval_param_expr_with_inliner(
        apply_p5, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r5.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = r5.value:
        assert_equal(iv, Int64(1))
    else:
        assert_true(False)

    # 2. ping(n) with symbolic n stays symbolic (recursive_sccs guard)
    var sym_n = exprs.intern(ParamExprNode.param_decl_ref(DeclId(299), int_tid))
    var apply_sym = exprs.intern(
        ParamExprNode.apply(ping_ref, exprs.push_args([sym_n]), int_tid)
    )
    var r_sym = eval_param_expr_with_inliner(
        apply_sym, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r_sym.kind == EvalOutcomeKind.symbolic)
    assert_equal(diag.total_count(), 0)

    # 3. loop(0) from call_depth == 0 hits comptime-recursion-limit (also tests cache hit call_depth tracking)
    ctx.budget.call_depth = 0
    ctx.budget.max_call_depth = 8
    var apply_loop0 = exprs.intern(
        ParamExprNode.apply(loop_ref, exprs.push_args([zero]), int_tid)
    )
    var r_loop = eval_param_expr_with_inliner(
        apply_loop0, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r_loop.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(
        diag.get_record(DiagId(UInt32(diag.total_count() - 1))).code,
        "comptime-recursion-limit",
    )

    # Identical self-loop cache hit path: id_loop() = id_loop()
    var id_loop_d = DeclId(204)
    var id_loop_ref = exprs.intern(
        ParamExprNode.param_decl_ref(id_loop_d, types.type_type())
    )
    var id_loop_tmpl = exprs.intern(
        ParamExprNode.apply(id_loop_ref, SliceSpan.EMPTY, int_tid)
    )
    inliner.body_templates[id_loop_d] = id_loop_tmpl
    var apply_id = exprs.intern(
        ParamExprNode.apply(id_loop_ref, SliceSpan.EMPTY, int_tid)
    )
    var r_id = eval_param_expr_with_inliner(
        apply_id, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r_id.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(
        diag.get_record(DiagId(UInt32(diag.total_count() - 1))).code,
        "comptime-recursion-limit",
    )


def test_moco_4635_symbolic_cnt_eid() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 7, 22)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var n_eid = exprs.intern(ParamExprNode.param_decl_ref(DeclId(301), int_tid))
    var i_eid = exprs.intern(ParamExprNode.param_decl_ref(DeclId(302), int_tid))
    var mapper = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(303), types.type_type())
    )
    var tab = exprs.intern(
        ParamExprNode.param_list_tabulate(n_eid, mapper, types.type_type())
    )
    var get_i = exprs.intern(
        ParamExprNode.param_list_get(tab, i_eid, types.type_type())
    )
    var zero = exprs.make_int(0, int_tid)
    var ge_zero = exprs.fold_param_op(
        ParamOpCode.ge, exprs.push_args([i_eid, zero]), bool_tid
    )

    # 1. 0 <= i and i < N -> canonicalizes to apply(Mapper, [i])
    var i_lt_n = exprs.fold_param_op(
        ParamOpCode.lt, exprs.push_args([i_eid, n_eid]), bool_tid
    )
    var g1 = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(ge_zero, exprs, traits)
    ctx.assumptions.push_cond_assumptions(i_lt_n, exprs, traits)
    var c1 = canonicalize_stage2_param_expr(
        get_i, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_assumption_scope(g1)
    if case .apply(m_out, a_span, _) = exprs.nodes[Int(c1.raw)]:
        assert_equal(m_out, mapper)
        var av = exprs._snapshot_args(a_span)
        assert_equal(len(av), 1)
        assert_equal(av[0], i_eid)
    else:
        assert_true(False)

    # 2. Two-sided interval: i >= 0, i <= 3, N >= 4 -> canonicalizes
    var g2 = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_ge(i_eid, 0)
    ctx.assumptions.tighten_int_le(i_eid, 3)
    ctx.assumptions.tighten_int_ge(n_eid, 4)
    var c2 = canonicalize_stage2_param_expr(
        get_i, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_assumption_scope(g2)
    if case .apply(m_out2, _, _) = exprs.nodes[Int(c2.raw)]:
        assert_equal(m_out2, mapper)
    else:
        assert_true(False)

    # 3. Negative: 0 <= i and i <= N -> NOT strictly < N, remains param_list_get
    var i_le_n = exprs.fold_param_op(
        ParamOpCode.le, exprs.push_args([i_eid, n_eid]), bool_tid
    )
    var g3 = ctx.push_assumption_scope()
    ctx.assumptions.push_cond_assumptions(ge_zero, exprs, traits)
    ctx.assumptions.push_cond_assumptions(i_le_n, exprs, traits)
    var c3 = canonicalize_stage2_param_expr(
        get_i, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_assumption_scope(g3)
    assert_equal(c3, get_i)


def test_apply_inliner_diamond_and_pascal_dag_under_100ms() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 8, 25)
    var int_tid = types.intern(TypeKind.mlir_index_type())

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)

    # 1. 23-level Diamond DAG: D_0(x) = x + 1; D_k(x) = (D_{k-1}(x) ^ D_{k-1}(x)) + 1
    var inliner = ApplyInlinerMemo()
    var d_decls = List[DeclId](capacity=24)
    for k in range(24):
        d_decls.append(DeclId(UInt32(1000 + k)))

    var d0_tmpl = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add, exprs.push_args([p0, one]), int_tid
        )
    )
    inliner.body_templates[d_decls[0]] = d0_tmpl

    for k in range(1, 24):
        inliner.call_graph.add_edge(d_decls[k], d_decls[k - 1])
        var prev_ref = exprs.intern(
            ParamExprNode.param_decl_ref(d_decls[k - 1], types.type_type())
        )
        var call_prev_a = exprs.intern(
            ParamExprNode.apply(prev_ref, exprs.push_args([p0]), int_tid)
        )
        var call_prev_b = exprs.intern(
            ParamExprNode.apply(prev_ref, exprs.push_args([p0]), int_tid)
        )
        var xor_e = exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.bit_xor,
                exprs.push_args([call_prev_a, call_prev_b]),
                int_tid,
            )
        )
        var plus1_e = exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.add, exprs.push_args([xor_e, one]), int_tid
            )
        )
        inliner.body_templates[d_decls[k]] = plus1_e

    _ = inliner.call_graph.compute_tarjan_sccs()

    var d23_ref = exprs.intern(
        ParamExprNode.param_decl_ref(d_decls[23], types.type_type())
    )
    var call_d23 = exprs.intern(
        ParamExprNode.apply(d23_ref, exprs.push_args([zero]), int_tid)
    )

    var t0_d = perf_counter_ns()
    var r_d23 = eval_param_expr_with_inliner(
        call_d23, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    var elapsed_d_ns = perf_counter_ns() - t0_d
    assert_true(r_d23.kind == EvalOutcomeKind.folded)
    assert_equal(diag.total_count(), 0)
    if case .int_val(iv, _) = r_d23.value:
        assert_equal(iv, Int64(1))
    else:
        assert_true(False)
    assert_true(elapsed_d_ns < 100_000_000)

    # 2. 22-level Pascal/Diamond DAG: P_0(x) = x + 1; P_k(x) = P_{k-1}(x) + P_{k-1}(x + 1)
    var p_decls = List[DeclId](capacity=23)
    for k in range(23):
        p_decls.append(DeclId(UInt32(2000 + k)))

    inliner.body_templates[p_decls[0]] = d0_tmpl
    var p0_plus_1 = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add, exprs.push_args([p0, one]), int_tid
        )
    )
    for k in range(1, 23):
        inliner.call_graph.add_edge(p_decls[k], p_decls[k - 1])
        var prev_ref = exprs.intern(
            ParamExprNode.param_decl_ref(p_decls[k - 1], types.type_type())
        )
        var call_left = exprs.intern(
            ParamExprNode.apply(prev_ref, exprs.push_args([p0]), int_tid)
        )
        var call_right = exprs.intern(
            ParamExprNode.apply(prev_ref, exprs.push_args([p0_plus_1]), int_tid)
        )
        var sum_e = exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.add,
                exprs.push_args([call_left, call_right]),
                int_tid,
            )
        )
        inliner.body_templates[p_decls[k]] = sum_e

    _ = inliner.call_graph.compute_tarjan_sccs()

    var p22_ref = exprs.intern(
        ParamExprNode.param_decl_ref(p_decls[22], types.type_type())
    )
    var call_p22 = exprs.intern(
        ParamExprNode.apply(p22_ref, exprs.push_args([zero]), int_tid)
    )

    var t0_p = perf_counter_ns()
    var r_p22 = eval_param_expr_with_inliner(
        call_p22, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    var elapsed_p_ns = perf_counter_ns() - t0_p
    assert_true(r_p22.kind == EvalOutcomeKind.folded)
    assert_equal(diag.total_count(), 0)
    if case .int_val(iv, _) = r_p22.value:
        # P_k(0) = (k + 2) * 2^(k - 1) -> P_22(0) = 24 * 2^21 = 50_331_648
        assert_equal(iv, Int64(50_331_648))
    else:
        assert_true(False)
    assert_true(elapsed_p_ns < 100_000_000)

    # 3. Assumption isolation: eval_result_cache must NOT leak across WhereAssumptionSet
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var n_sym_decl = DeclId(2999)
    var n_sym = exprs.intern(ParamExprNode.param_decl_ref(n_sym_decl, int_tid))
    var g_d = DeclId(3000)
    var g_ref = exprs.intern(
        ParamExprNode.param_decl_ref(g_d, types.type_type())
    )
    var p0_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([p0, zero]), bool_tid
    )
    var g_tmpl = exprs.fold_param_op(
        ParamOpCode.select,
        exprs.push_args(
            [p0_gt_0, exprs.make_int(11, int_tid), exprs.make_int(99, int_tid)]
        ),
        int_tid,
    )
    inliner.body_templates[g_d] = g_tmpl
    var call_g_n = exprs.intern(
        ParamExprNode.apply(g_ref, exprs.push_args([n_sym]), int_tid)
    )

    # Under assumption n_sym == 10, returns folded 11 without polluting unassumed cache
    var g_assump = ctx.push_assumption_scope()
    ctx.assumptions.tighten_int_eq(n_sym, 10)
    var r_assump = eval_param_expr_with_inliner(
        call_g_n, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    ctx.pop_assumption_scope(g_assump)
    assert_true(r_assump.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = r_assump.value:
        assert_equal(iv, Int64(11))
    else:
        assert_true(False)

    # Without assumptions, must stay symbolic, NOT 11!
    var r_unassump = eval_param_expr_with_inliner(
        call_g_n, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r_unassump.kind == EvalOutcomeKind.symbolic)


def test_apply_inliner_frames_deferred_errors_and_emit_div_zero() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var sp = FileSpan(FileId(0), 9, 30)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var p0 = exprs.intern(ParamExprNode.param_index_ref(0, 0, int_tid))
    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)

    # Bug 2: ComptimeEnvFrame (ctx.frames) isolation + O(|V|) diamond DAG inside an active frame
    var k_decl = DeclId(4001)
    var k_ref = exprs.intern(ParamExprNode.param_decl_ref(k_decl, int_tid))
    var g_frame_d = DeclId(4002)
    var g_frame_ref = exprs.intern(
        ParamExprNode.param_decl_ref(g_frame_d, types.type_type())
    )
    var g_frame_tmpl = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add, exprs.push_args([p0, k_ref]), int_tid
        )
    )
    var inliner = ApplyInlinerMemo()
    inliner.body_templates[g_frame_d] = g_frame_tmpl
    var call_g_frame = exprs.intern(
        ParamExprNode.apply(g_frame_ref, exprs.push_args([zero]), int_tid)
    )

    var ctx = EvalContext()
    var diag = DiagnosticEngine()

    var f1 = ctx.push_frame()
    ctx.bind_decl(k_decl, PValue.int_val(10, int_tid))
    var r_f1 = eval_param_expr_with_inliner(
        call_g_frame, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r_f1.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = r_f1.value:
        assert_equal(iv, Int64(10))
    else:
        assert_true(False)

    # 23-level diamond DAG inside an unchanged ComptimeEnvFrame stays < 100ms
    var fd_decls = List[DeclId](capacity=24)
    for k in range(24):
        fd_decls.append(DeclId(UInt32(4100 + k)))
    var fd0_tmpl = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.add, exprs.push_args([p0, one]), int_tid
        )
    )
    inliner.body_templates[fd_decls[0]] = fd0_tmpl
    for k in range(1, 24):
        inliner.call_graph.add_edge(fd_decls[k], fd_decls[k - 1])
        var prev_ref = exprs.intern(
            ParamExprNode.param_decl_ref(fd_decls[k - 1], types.type_type())
        )
        var ca = exprs.intern(
            ParamExprNode.apply(prev_ref, exprs.push_args([p0]), int_tid)
        )
        var cb = exprs.intern(
            ParamExprNode.apply(prev_ref, exprs.push_args([p0]), int_tid)
        )
        var xor_e = exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.bit_xor, exprs.push_args([ca, cb]), int_tid
            )
        )
        var plus1_e = exprs.intern(
            ParamExprNode.param_op(
                ParamOpCode.add, exprs.push_args([xor_e, one]), int_tid
            )
        )
        inliner.body_templates[fd_decls[k]] = plus1_e
    _ = inliner.call_graph.compute_tarjan_sccs()
    var fd23_ref = exprs.intern(
        ParamExprNode.param_decl_ref(fd_decls[23], types.type_type())
    )
    var call_fd23 = exprs.intern(
        ParamExprNode.apply(fd23_ref, exprs.push_args([zero]), int_tid)
    )
    var t0_fd = perf_counter_ns()
    var r_fd23 = eval_param_expr_with_inliner(
        call_fd23, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    var elapsed_fd_ns = perf_counter_ns() - t0_fd
    assert_true(r_fd23.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = r_fd23.value:
        assert_equal(iv, Int64(1))
    else:
        assert_true(False)
    assert_true(elapsed_fd_ns < 100_000_000)

    ctx.pop_frame(f1)
    var f2 = ctx.push_frame()
    ctx.bind_decl(k_decl, PValue.int_val(20, int_tid))
    var r_f2 = eval_param_expr_with_inliner(
        call_g_frame, ctx, types, exprs, origins, traits, inliner, diag, sp
    )
    assert_true(r_f2.kind == EvalOutcomeKind.folded)
    if case .int_val(iv, _) = r_f2.value:
        assert_equal(iv, Int64(20))
    else:
        assert_true(False)
    ctx.pop_frame(f2)

    # Bug 3: Do not cache EvalOutcomeKind.symbolic carrying DeferredBranchError / diag side effects
    var n_sym = exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(4010), int_tid)
    )
    var g_def_d = DeclId(4011)
    var g_def_ref = exprs.intern(
        ParamExprNode.param_decl_ref(g_def_d, types.type_type())
    )
    var p0_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([p0, zero]), bool_tid
    )
    var div_1_0 = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.floordiv, exprs.push_args([one, zero]), int_tid
        )
    )
    var g_def_tmpl = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.select,
            exprs.push_args([p0_gt_0, one, div_1_0]),
            int_tid,
        )
    )
    inliner.body_templates[g_def_d] = g_def_tmpl
    var call_g_def = exprs.intern(
        ParamExprNode.apply(g_def_ref, exprs.push_args([n_sym]), int_tid)
    )

    var ctx_a = EvalContext()
    var diag_a = DiagnosticEngine()
    var ra = eval_param_expr_with_inliner(
        call_g_def, ctx_a, types, exprs, origins, traits, inliner, diag_a, sp
    )
    assert_true(ra.kind == EvalOutcomeKind.symbolic)
    assert_equal(len(ctx_a.deferred_errors), 1)

    var ctx_b = EvalContext()
    var diag_b = DiagnosticEngine()
    var rb = eval_param_expr_with_inliner(
        call_g_def, ctx_b, types, exprs, origins, traits, inliner, diag_b, sp
    )
    assert_true(rb.kind == EvalOutcomeKind.symbolic)
    assert_equal(len(ctx_b.deferred_errors), 1)
    if case .symbolic_param_expr(ret_b) = rb.value:
        var committed_b = ctx_b.commit_deferred_branch_errors(
            ret_b, False, diag_b
        )
        assert_true(Bool(committed_b))
        assert_equal(diag_b.committed_error_count(), 1)
        assert_equal(
            diag_b.get_record(committed_b.value()).code, "comptime-div-by-zero"
        )
    else:
        assert_true(False)

    # Bug 4: ApplyInlinerMemo.inline_apply forwards emit_div_zero_error and separates cache key
    var g_div_d = DeclId(4020)
    var g_div_ref = exprs.intern(
        ParamExprNode.param_decl_ref(g_div_d, types.type_type())
    )
    var g_div_tmpl = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.floordiv, exprs.push_args([one, p0]), int_tid
        )
    )
    inliner.body_templates[g_div_d] = g_div_tmpl
    var call_g_div_0 = exprs.intern(
        ParamExprNode.apply(g_div_ref, exprs.push_args([zero]), int_tid)
    )

    # Calling with emit_div_zero_error=False first must not suppress subsequent emit_div_zero_error=True
    var ctx_div = EvalContext()
    var diag_div = DiagnosticEngine()
    var r_div_false = eval_param_expr_with_inliner(
        call_g_div_0,
        ctx_div,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag_div,
        sp,
        emit_div_zero_error=False,
    )
    assert_true(r_div_false.kind == EvalOutcomeKind.symbolic)
    assert_equal(diag_div.committed_error_count(), 0)

    var r_div_true = eval_param_expr_with_inliner(
        call_g_div_0,
        ctx_div,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag_div,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(r_div_true.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(diag_div.committed_error_count(), 1)
    assert_equal(diag_div.get_record(DiagId(0)).code, "comptime-div-by-zero")

    # select(n > 0, 1, g_div(0)) with emit_div_zero_error=True records & commits deferred error
    var n_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([n_sym, zero]), bool_tid
    )
    var sel_div = exprs.intern(
        ParamExprNode.param_op(
            ParamOpCode.select,
            exprs.push_args([n_gt_0, one, call_g_div_0]),
            int_tid,
        )
    )
    var ctx_sel = EvalContext()
    var diag_sel = DiagnosticEngine()
    var r_sel = eval_param_expr_with_inliner(
        sel_div,
        ctx_sel,
        types,
        exprs,
        origins,
        traits,
        inliner,
        diag_sel,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(r_sel.kind == EvalOutcomeKind.symbolic)
    assert_equal(len(ctx_sel.deferred_errors), 1)
    if case .symbolic_param_expr(sel_ret) = r_sel.value:
        var committed_sel = ctx_sel.commit_deferred_branch_errors(
            sel_ret, False, diag_sel
        )
        assert_true(Bool(committed_sel))
        assert_equal(diag_sel.committed_error_count(), 1)
        assert_equal(
            diag_sel.get_record(committed_sel.value()).code,
            "comptime-div-by-zero",
        )
    else:
        assert_true(False)


def test_bool_short_circuit_with_preinterned_unsafe_rhs() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var interner = StringInterner()
    var sp = FileSpan(FileId(0), 20, 10)
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))

    var a_decl = DeclId(4500)
    var a_ref = exprs.intern(ParamExprNode.param_decl_ref(a_decl, int_tid))
    var zero = exprs.make_int(0, int_tid)
    var one = exprs.make_int(1, int_tid)

    # Pre-intern (1 // a) > 0 BEFORE (a != 0) and (a == 0)
    var div_expr = exprs.fold_param_op(
        ParamOpCode.floordiv, exprs.push_args([one, a_ref]), int_tid
    )
    var div_gt_0 = exprs.fold_param_op(
        ParamOpCode.gt, exprs.push_args([div_expr, zero]), bool_tid
    )
    var a_ne_0 = exprs.fold_param_op(
        ParamOpCode.ne, exprs.push_args([a_ref, zero]), bool_tid
    )
    var a_eq_0 = exprs.fold_param_op(
        ParamOpCode.eq, exprs.push_args([a_ref, zero]), bool_tid
    )
    assert_true(div_gt_0.raw < a_ne_0.raw)
    assert_true(div_gt_0.raw < a_eq_0.raw)

    var guarded_and = exprs.fold_param_op(
        ParamOpCode.logical_and, exprs.push_args([a_ne_0, div_gt_0]), bool_tid
    )
    if case .param_op(op, span, _) = exprs.get(guarded_and):
        assert_true(op == ParamOpCode.logical_and)
        var args = exprs.args_view(span)
        assert_equal(args[0], a_ne_0)
        assert_equal(args[1], div_gt_0)
    else:
        assert_true(False)

    var guarded_or = exprs.fold_param_op(
        ParamOpCode.logical_or, exprs.push_args([a_eq_0, div_gt_0]), bool_tid
    )
    if case .param_op(op, span, _) = exprs.get(guarded_or):
        assert_true(op == ParamOpCode.logical_or)
        var args = exprs.args_view(span)
        assert_equal(args[0], a_eq_0)
        assert_equal(args[1], div_gt_0)
    else:
        assert_true(False)

    # 1. eval_param_expr with a = 0 in ComptimeEnvFrame short-circuits logical_and -> False (0 diags)
    var ctx = EvalContext()
    var diag = DiagnosticEngine()
    var f0 = ctx.push_frame()
    ctx.bind_decl(a_decl, PValue.int_val(0, int_tid))
    var r_eval_and = eval_param_expr(
        guarded_and,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(r_eval_and.kind == EvalOutcomeKind.folded)
    if case .bool_val(b) = r_eval_and.value:
        assert_false(b)
    else:
        assert_true(False)
    assert_equal(diag.committed_error_count(), 0)

    # 2. eval_param_expr with a = 0 in ComptimeEnvFrame short-circuits logical_or -> True (0 diags)
    var r_eval_or = eval_param_expr(
        guarded_or,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        sp,
        emit_div_zero_error=True,
    )
    assert_true(r_eval_or.kind == EvalOutcomeKind.folded)
    if case .bool_val(b) = r_eval_or.value:
        assert_true(b)
    else:
        assert_true(False)
    assert_equal(diag.committed_error_count(), 0)
    ctx.pop_frame(f0)

    # 3. fold_builtin_fn with a = 0 short-circuits both logical_and (False) and logical_or (True) with 0 diags
    var bindings = Dict[DeclId, PValue]()
    bindings[a_decl] = PValue.int_val(0, int_tid)
    var body_and = BuiltinFunctionBody(
        DeclId(4501),
        [BuiltinOpKind.ret_expr(guarded_and)],
        List[BuiltinOpKind](),
    )
    var r_bf_and = fold_builtin_fn(
        body_and,
        bindings,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        interner,
        sp,
    )
    assert_true(r_bf_and.kind == EvalOutcomeKind.folded)
    if case .bool_val(b) = r_bf_and.value:
        assert_false(b)
    else:
        assert_true(False)
    assert_equal(diag.committed_error_count(), 0)

    var body_or = BuiltinFunctionBody(
        DeclId(4502),
        [BuiltinOpKind.ret_expr(guarded_or)],
        List[BuiltinOpKind](),
    )
    var r_bf_or = fold_builtin_fn(
        body_or,
        bindings,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        interner,
        sp,
    )
    assert_true(r_bf_or.kind == EvalOutcomeKind.folded)
    if case .bool_val(b) = r_bf_or.value:
        assert_true(b)
    else:
        assert_true(False)
    assert_equal(diag.committed_error_count(), 0)

    # 4. Unsafe LHS followed by False still evaluates LHS and emits comptime-div-by-zero
    var unsafe_then_false = exprs.fold_param_op(
        ParamOpCode.logical_and,
        exprs.push_args([div_gt_0, exprs.make_bool(False)]),
        bool_tid,
    )
    var f_bad = ctx.push_frame()
    ctx.bind_decl(a_decl, PValue.int_val(0, int_tid))
    var r_bad = eval_param_expr(
        unsafe_then_false,
        ctx,
        types,
        exprs,
        origins,
        traits,
        diag,
        sp,
        emit_div_zero_error=True,
    )
    ctx.pop_frame(f_bad)
    assert_true(r_bad.kind == EvalOutcomeKind.error_poisoned)
    assert_equal(diag.committed_error_count(), 1)
    assert_equal(diag.get_record(DiagId(0)).code, "comptime-div-by-zero")


def test_m3b_r26_eval_type_id_in_param_eq() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 1, 10)
    var type_tid = types.type_type()
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var str_tid = types.intern(TypeKind.string_type())

    var box_decl = DeclId(9100)
    var t_decl = DeclId(9101)
    var t_ref = exprs.intern(ParamExprNode.param_decl_ref(t_decl, type_tid))
    var int_pe = exprs.make_type(int_tid)

    var box_t = types.intern(
        TypeKind.struct_type(box_decl, types.intern_param_slice([t_ref]))
    )
    var box_int = types.intern(
        TypeKind.struct_type(box_decl, types.intern_param_slice([int_pe]))
    )
    var eq_expr = exprs.fold_param_op(
        ParamOpCode.eq,
        exprs.push_args([exprs.make_type(box_t), exprs.make_type(box_int)]),
        bool_tid,
    )

    # 1. Unbound T -> stays symbolic (not prematurely folded to False)
    var r_sym = eval_param_expr(
        eq_expr, ctx, types, exprs, origins, traits, diag, sp
    )
    if case .symbolic_param_expr(_) = r_sym.value:
        pass
    else:
        assert_true(False)

    # 2. T bound to Int -> Box[Int] == Box[Int] -> True
    var f_pos = ctx.push_frame()
    ctx.bind_decl(t_decl, PValue.type_val(int_tid))
    var r_pos = eval_param_expr(
        eq_expr, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_frame(f_pos)
    if case .bool_val(b) = r_pos.value:
        assert_true(b)
    else:
        assert_true(False)

    # 3. T bound to String -> Box[String] == Box[Int] -> False
    var f_neg = ctx.push_frame()
    ctx.bind_decl(t_decl, PValue.type_val(str_tid))
    var r_neg = eval_param_expr(
        eq_expr, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_frame(f_neg)
    if case .bool_val(b) = r_neg.value:
        assert_false(b)
    else:
        assert_true(False)


def test_m3b_r27_deep_type_dag_and_tuple_depth() raises:
    var types = TypeArena()
    var exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var diag = DiagnosticEngine()
    var ctx = EvalContext()
    var sp = FileSpan(FileId(0), 1, 10)
    var type_tid = types.type_type()
    var bool_tid = types.intern(TypeKind.mlir_int_type(1, False))
    var int_tid = types.intern(TypeKind.mlir_index_type())
    var str_tid = types.intern(TypeKind.string_type())

    var pair_decl = DeclId(9200)
    var box_decl = DeclId(9201)
    var tup_decl = DeclId(9202)
    var t_decl = DeclId(9203)
    var t_ref = exprs.intern(ParamExprNode.param_decl_ref(t_decl, type_tid))

    # Build shared DAG U_0 = Box[T], U_{i+1} = Pair[U_i, U_i] up to U_511
    var cur_u = types.intern(
        TypeKind.struct_type(box_decl, types.intern_param_slice([t_ref]))
    )
    var cur_int = types.intern(
        TypeKind.struct_type(
            box_decl, types.intern_param_slice([exprs.make_type(int_tid)])
        )
    )
    for _ in range(511):
        var cur_u_pe = exprs.make_type(cur_u)
        cur_u = types.intern(
            TypeKind.struct_type(
                pair_decl, types.intern_param_slice([cur_u_pe, cur_u_pe])
            )
        )
        var cur_int_pe = exprs.make_type(cur_int)
        cur_int = types.intern(
            TypeKind.struct_type(
                pair_decl, types.intern_param_slice([cur_int_pe, cur_int_pe])
            )
        )

    var dag_eq = exprs.fold_param_op(
        ParamOpCode.eq,
        exprs.push_args([exprs.make_type(cur_u), exprs.make_type(cur_int)]),
        bool_tid,
    )

    # Unbound T remains symbolic without blowing step limit
    var r_sym = eval_param_expr(
        dag_eq, ctx, types, exprs, origins, traits, diag, sp
    )
    assert_true(r_sym.kind != EvalOutcomeKind.error_poisoned)
    if case .symbolic_param_expr(_) = r_sym.value:
        pass
    else:
        assert_true(False, msg="Expected symbolic DAG equality for unbound T")

    var t0 = perf_counter_ns()
    var f1 = ctx.push_frame()
    ctx.bind_decl(t_decl, PValue.type_val(int_tid))
    var r_pos = eval_param_expr(
        dag_eq, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_frame(f1)
    if case .bool_val(b) = r_pos.value:
        assert_true(b, msg="Pair[U_511, U_511] positive should fold to True")
    else:
        assert_true(False)

    var f2 = ctx.push_frame()
    ctx.bind_decl(t_decl, PValue.type_val(str_tid))
    var r_neg = eval_param_expr(
        dag_eq, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_frame(f2)
    var elapsed_ns = perf_counter_ns() - t0
    if case .bool_val(b) = r_neg.value:
        assert_false(b, msg="Pair[U_511, U_511] negative should fold to False")
    else:
        assert_true(False)
    assert_true(
        elapsed_ns < 5_000_000_000,
        msg="O(|V|) DAG eval must complete well under 5s",
    )

    # Nested Tuple deeper than depth 16 (24 levels)
    var tup_t = t_ref
    var tup_int = exprs.make_type(int_tid)
    for _ in range(24):
        var tt = types.intern(
            TypeKind.struct_type(
                tup_decl,
                types.intern_param_slice([tup_t, exprs.make_type(int_tid)]),
            )
        )
        tup_t = exprs.make_type(tt)
        var ti = types.intern(
            TypeKind.struct_type(
                tup_decl,
                types.intern_param_slice([tup_int, exprs.make_type(int_tid)]),
            )
        )
        tup_int = exprs.make_type(ti)
    var tup_eq = exprs.fold_param_op(
        ParamOpCode.eq,
        exprs.push_args([tup_t, tup_int]),
        bool_tid,
    )
    var f3 = ctx.push_frame()
    ctx.bind_decl(t_decl, PValue.type_val(int_tid))
    var rt_pos = eval_param_expr(
        tup_eq, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_frame(f3)
    if case .bool_val(b) = rt_pos.value:
        assert_true(b, msg="24-deep Tuple T==Int should fold to True")
    else:
        assert_true(False)

    var f4 = ctx.push_frame()
    ctx.bind_decl(t_decl, PValue.type_val(str_tid))
    var rt_neg = eval_param_expr(
        tup_eq, ctx, types, exprs, origins, traits, diag, sp
    )
    ctx.pop_frame(f4)
    if case .bool_val(b) = rt_neg.value:
        assert_false(b, msg="24-deep Tuple T==String should fold to False")
    else:
        assert_true(False)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_eval_stage1_stage2_fold", filter)
    runner.run(
        "test_comptime_env_frame_chaining_and_moco_2839",
        test_comptime_env_frame_chaining_and_moco_2839,
    )
    runner.run(
        "test_moco_4110_dead_branch_and_deferred_error",
        test_moco_4110_dead_branch_and_deferred_error,
    )
    runner.run(
        "test_float_type_aware_bigint_and_stage2_tarjan_moco_4635",
        test_float_type_aware_bigint_and_stage2_tarjan_moco_4635,
    )
    runner.run(
        "test_pair_u511_and_tuple_type_dag_latency_under_100ms",
        test_pair_u511_and_tuple_type_dag_latency_under_100ms,
    )
    runner.run(
        "test_apply_inliner_mutual_recursion_and_symbolic_guard",
        test_apply_inliner_mutual_recursion_and_symbolic_guard,
    )
    runner.run(
        "test_moco_4635_symbolic_cnt_eid", test_moco_4635_symbolic_cnt_eid
    )
    runner.run(
        "test_apply_inliner_diamond_and_pascal_dag_under_100ms",
        test_apply_inliner_diamond_and_pascal_dag_under_100ms,
    )
    runner.run(
        "test_apply_inliner_frames_deferred_errors_and_emit_div_zero",
        test_apply_inliner_frames_deferred_errors_and_emit_div_zero,
    )
    runner.run(
        "test_bool_short_circuit_with_preinterned_unsafe_rhs",
        test_bool_short_circuit_with_preinterned_unsafe_rhs,
    )
    runner.run(
        "test_m3b_r26_eval_type_id_in_param_eq",
        test_m3b_r26_eval_type_id_in_param_eq,
    )
    runner.run(
        "test_m3b_r27_deep_type_dag_and_tuple_depth",
        test_m3b_r27_deep_type_dag_and_tuple_depth,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
