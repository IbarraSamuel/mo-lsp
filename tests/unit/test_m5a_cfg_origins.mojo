"""Comprehensive unit tests for Milestone M5a: Phase 3/4->5 handoff (G1-G9),
MOCO-5418 variadic fn thunks, `origin_utils.mojo`, `LowerSemanticCF`,
Cooper-Harvey-Kennedy `DomTree`, CF parity diagnostics, and `--strict-origins`.
"""

from std.collections import List, Optional
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.eval.assumptions import EvalContext
from mo_check.eval.comptime_core import Phase4Summary, phase4_stmt_key
from mo_check.eval.stage1_fold import eval_param_expr
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    StmtId,
    TypeId,
)
from mo_check.ir.origins import OriginMutability, OriginSetElem
from mo_check.ir.param_expr import PValue, ParamExprNode, ParamOpCode
from mo_check.ir.types import ArgConvention, TypeKind
from mo_check.ir.types import LoweredArgConvention
from mo_check.lifetimes.cfg import (
    CfgBlockId,
    CfgOp,
    CfgOpId,
    CfgOpKind,
    CfgTerminator,
    CfgValueId,
    CfgValueMeta,
    LowerSemanticCF,
    SemanticCFG,
    compute_reachability_and_domtree,
)
from mo_check.lifetimes.origin_utils import (
    check_unsafe_ref_conversions,
    format_origin,
    lower_arg_convention,
)
from mo_check.loader.bridge_origins import intern_origin_union_poc
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import Phase3Summary, UnsafeRefConvSite
from mo_check.sema.param_matcher import classify_unsafe_ref_origin_conv
from mo_check.sema.phase5_seal import Phase5SealedData


def _check_src(
    src: String,
    name: String = "m5a_test.mojo",
    strict_origins: Bool = False,
) -> Tuple[Int, Int, Int, List[String]]:
    var cfg = CheckerConfig()
    cfg.strict_origins = strict_origins
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    for i in range(len(res.diag.records)):
        codes.append(res.diag.records[i].code)
    return (res.exit_code, res.error_count, res.warning_count, codes^)


def _check_src_msgs(
    src: String,
    name: String = "m5a_test.mojo",
    strict_origins: Bool = False,
) -> Tuple[Int, Int, Int, List[String], List[String]]:
    var cfg = CheckerConfig()
    cfg.strict_origins = strict_origins
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    var msgs = List[String]()
    for i in range(len(res.diag.records)):
        codes.append(res.diag.records[i].code)
        msgs.append(res.diag.records[i].message)
    return (res.exit_code, res.error_count, res.warning_count, codes^, msgs^)


def _has_msg_substr(msgs: List[String], needle: String) -> Bool:
    for i in range(len(msgs)):
        if needle in msgs[i]:
            return True
    return False


def _check_multi(
    paths: List[String], srcs: List[String], strict_origins: Bool = False
) -> Tuple[Int, Int, Int, List[String]]:
    var cfg = CheckerConfig()
    cfg.strict_origins = strict_origins
    var p = paths.copy()
    var s = srcs.copy()
    var res = CheckerDriver.check_files(cfg, p^, s^)
    var codes = List[String]()
    for i in range(len(res.diag.records)):
        codes.append(res.diag.records[i].code)
    return (res.exit_code, res.error_count, res.warning_count, codes^)


def _has_code(codes: List[String], target: String) -> Bool:
    for i in range(len(codes)):
        if codes[i] == target:
            return True
    return False


def _make_noop_op(bb: CfgBlockId) -> CfgOp:
    return CfgOp(
        CfgOpId.INVALID,
        bb,
        CfgOpKind.noop,
        StmtId.INVALID,
        ExprId.INVALID,
        DeclId.INVALID,
        ExprId.INVALID,
        ExprId.INVALID,
        TypeId.INVALID,
        OriginId.INVALID,
        False,
        False,
        False,
        FileSpan.INVALID,
    )


def test_m5a_domtree_diamond_loop_and_unreachable() raises:
    """Cooper-Harvey-Kennedy DomTree over diamond + loop + unreachable block."""
    var cfg = SemanticCFG()
    var b0 = cfg.alloc_block()
    var b1 = cfg.alloc_block()
    var b2 = cfg.alloc_block()
    var b3 = cfg.alloc_block()
    var b4 = cfg.alloc_block()
    var b_dead = cfg.alloc_block()
    cfg.entry = b0

    var op0 = cfg.append_op(b0, _make_noop_op(b0))
    var op1 = cfg.append_op(b0, _make_noop_op(b0))
    var op_b1 = cfg.append_op(b1, _make_noop_op(b1))
    var op_b2 = cfg.append_op(b2, _make_noop_op(b2))
    var op_b3 = cfg.append_op(b3, _make_noop_op(b3))

    # Diamond B0 -> {B1, B2} -> B3, loop back-edge B3 -> B1, exit B3 -> B4
    cfg.terminate(b0, CfgTerminator.cond_branch(ExprId.INVALID, b1, b2))
    cfg.terminate(b1, CfgTerminator.fallthrough(b3))
    cfg.terminate(b2, CfgTerminator.fallthrough(b3))
    cfg.terminate(b3, CfgTerminator.cond_branch(ExprId.INVALID, b1, b4))
    cfg.terminate(b4, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    cfg.terminate(b_dead, CfgTerminator.unreachable(FileSpan.INVALID))

    compute_reachability_and_domtree(cfg)

    assert_true(cfg.blocks[Int(b0.raw)].is_reachable)
    assert_true(cfg.blocks[Int(b1.raw)].is_reachable)
    assert_true(cfg.blocks[Int(b2.raw)].is_reachable)
    assert_true(cfg.blocks[Int(b3.raw)].is_reachable)
    assert_true(cfg.blocks[Int(b4.raw)].is_reachable)
    assert_false(cfg.blocks[Int(b_dead.raw)].is_reachable)

    # Dominance relations
    assert_true(cfg.dom.dominates_block(b0, b0))
    assert_true(cfg.dom.dominates_block(b0, b1))
    assert_true(cfg.dom.dominates_block(b0, b2))
    assert_true(cfg.dom.dominates_block(b0, b3))
    assert_true(cfg.dom.dominates_block(b0, b4))
    assert_true(cfg.dom.dominates_block(b3, b4))
    assert_false(cfg.dom.dominates_block(b1, b3))
    assert_false(cfg.dom.dominates_block(b2, b3))
    assert_false(cfg.dom.dominates_block(b0, b_dead))

    # Common dominators
    assert_equal(cfg.dom.find_common_dom_block(b1, b2), b0)
    assert_equal(cfg.dom.find_common_dom_block(b3, b4), b3)
    assert_equal(cfg.dom.find_common_dom_block(b1, b4), b0)

    # Op-level dominance
    assert_true(cfg.dom.dominates_op(cfg, op0, op1))
    assert_false(cfg.dom.dominates_op(cfg, op1, op0))
    assert_true(cfg.dom.dominates_op(cfg, op1, op_b3))
    assert_false(cfg.dom.dominates_op(cfg, op_b1, op_b3))
    assert_equal(cfg.dom.find_common_dom_op(cfg, op_b1, op_b2), op1)
    assert_equal(cfg.dom.find_common_dom_op(cfg, op0, op1), op0)
    assert_equal(cfg.dom.find_common_dom_op(cfg, op_b3, op_b3), op_b3)


def test_m5a_origin_arena_subtree_stage1_union_and_conventions() raises:
    """OriginArena.subtree_magic_sym, stage1_fold origin_set_union, format_origin, and conventions.
    """
    var dm = DeclMaterializer()
    var sub_sym = dm.arenas.origins.subtree_magic_sym()
    assert_true(sub_sym != 0)
    assert_equal(String(dm.arenas.interner.resolve_ref(sub_sym)), "__subtree__")

    var stat_o = dm.arenas.origins.imm_static_origin()
    var any_mut = dm.arenas.origins.intern_any_origin(OriginMutability.mut())
    var sub_o = dm.arenas.origins.intern_subtree(stat_o)
    var tag_sym = dm.arenas.interner.intern("elem")
    var int_o = dm.arenas.origins.intern_interior(stat_o, tag_sym)
    assert_equal(format_origin(stat_o, dm), "ImmStaticOrigin")
    assert_equal(format_origin(any_mut, dm), "MutAnyOrigin")
    assert_equal(format_origin(sub_o, dm), "ImmStaticOrigin.subtree")
    assert_true("elem" in format_origin(int_o, dm))

    # Stage 1 folding of ParamExprNode.origin_set_union
    var oset_elems: List[OriginSetElem] = [
        OriginSetElem(OriginMutability.imm(), stat_o),
        OriginSetElem(OriginMutability.mut(), any_mut),
    ]
    var oset_span = dm.arenas.origins.intern_origin_set_elems(oset_elems)
    var oset_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.origin_set_val(oset_span))
    )
    var union_pe = dm.arenas.param_exprs.intern(
        ParamExprNode.origin_set_union(oset_pe)
    )
    var eval_ctx = EvalContext()
    var diag = DiagnosticEngine()
    var folded = eval_param_expr(
        union_pe,
        eval_ctx,
        dm.arenas.types,
        dm.arenas.param_exprs,
        dm.arenas.origins,
        dm.arenas.traits,
        diag,
        FileSpan.INVALID,
    )
    var got_origin = False
    if case .origin_val(uo) = folded.value:
        got_origin = uo.is_valid()
    assert_true(got_origin)

    # LoweredArgConvention helper methods
    assert_false(LoweredArgConvention.imm_reg.has_address())
    assert_false(LoweredArgConvention.owned_reg.has_address())
    assert_true(LoweredArgConvention.mut_mem.has_address())
    assert_true(LoweredArgConvention.mut_mem.is_mutable_borrow())
    assert_true(LoweredArgConvention.by_ref_result.is_mutable_borrow())
    assert_false(LoweredArgConvention.imm_mem.is_mutable_borrow())
    assert_true(
        LoweredArgConvention.pack_mut.pack_elt_convention()
        == Optional[LoweredArgConvention](LoweredArgConvention.mut_mem)
    )
    assert_true(
        LoweredArgConvention.pack_imm_mem.pack_elt_convention()
        == Optional[LoweredArgConvention](LoweredArgConvention.imm_mem)
    )
    assert_true(LoweredArgConvention.imm_reg.pack_elt_convention() is None)
    assert_true(LoweredArgConvention.pack_mut.is_pack())
    assert_true(
        LoweredArgConvention.from_kgen_code(5)
        == Optional[LoweredArgConvention](LoweredArgConvention.mut_mem)
    )
    var int_t = dm.arenas.types.dtype_type()
    assert_equal(
        lower_arg_convention(ArgConvention.imm, int_t, False, dm),
        LoweredArgConvention.imm_reg,
    )
    assert_equal(
        lower_arg_convention(ArgConvention.mut, int_t, False, dm),
        LoweredArgConvention.mut_mem,
    )
    assert_equal(
        lower_arg_convention(ArgConvention.out, int_t, False, dm),
        LoweredArgConvention.by_ref_result,
    )
    assert_equal(
        lower_arg_convention(ArgConvention.ref_arg, int_t, False, dm),
        LoweredArgConvention.ref_param,
    )


def test_m5a_multifile_phase4_stmt_keys_no_collision() raises:
    """R15 / G2: File-qualified Phase4Summary keys prevent cross-file dead-arm collision.
    """
    assert_true(
        phase4_stmt_key(FileId(0), StmtId(1))
        != phase4_stmt_key(FileId(1), StmtId(1))
    )
    var src_a = String(
        "def pick_a() -> Int:\n"
        "    comptime if True:\n"
        "        return 1\n"
        "    else:\n"
        "        pass\n"
    )
    var src_b = String(
        "def pick_b() -> Int:\n"
        "    comptime if False:\n"
        "        pass\n"
        "    else:\n"
        "        return 2\n"
    )
    var paths: List[String] = [
        String("build/m5a_r15_a.mojo"),
        String("build/m5a_r15_b.mojo"),
    ]
    var srcs: List[String] = [src_a^, src_b^]
    var out = _check_multi(paths, srcs)
    assert_equal(out[0], 0)
    assert_equal(out[1], 0)


def test_m5a_parametric_comptime_if_retained() raises:
    """Parametric `comptime if` retains both arms and passes CF return analysis.
    """
    var src = String(
        "def choose[N: Int](x: Int) -> Int:\n"
        "    comptime if N > 0:\n"
        "        return x\n"
        "    else:\n"
        "        return 0\n\n"
        "def main():\n"
        "    _ = choose[1](5)\n"
        "    _ = choose[0](5)\n"
    )
    var out = _check_src(src, "m5a_param_comptime_if.mojo")
    assert_equal(out[0], 0)
    assert_equal(out[1], 0)


def test_m5a_break_outside_loop_and_nested_def_reset() raises:
    """E-BREAK-OUTSIDE-LOOP fires at top-level and inside nested `def` within a loop.
    """
    var neg_top = String("def f():\n    break\n")
    var r_top = _check_src(neg_top, "m5a_break_top.mojo")
    assert_equal(r_top[0], 1)
    assert_true(_has_code(r_top[3], "E-BREAK-OUTSIDE-LOOP"))

    var neg_cont = String("def f():\n    continue\n")
    var r_cont = _check_src(neg_cont, "m5a_cont_top.mojo")
    assert_equal(r_cont[0], 1)
    assert_true(_has_code(r_cont[3], "E-BREAK-OUTSIDE-LOOP"))

    var neg_nested = String(
        "def outer():\n"
        "    for i in range(3):\n"
        "        def inner():\n"
        "            break\n"
        "        inner()\n"
    )
    var r_nested = _check_src(neg_nested, "m5a_break_nested.mojo")
    assert_equal(r_nested[0], 1)
    assert_true(_has_code(r_nested[3], "E-BREAK-OUTSIDE-LOOP"))

    var pos = String(
        "def ok():\n"
        "    var n = 0\n"
        "    while n < 5:\n"
        "        n += 1\n"
        "        if n == 2:\n"
        "            continue\n"
        "        if n == 4:\n"
        "            break\n"
    )
    var r_pos = _check_src(pos, "m5a_break_ok.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_named_out_return_by_name() raises:
    """G7: E-OUT-RETURN-BY-NAME fires on `return val`, clean on bare `return` / fallthrough.
    """
    var neg = String("def bad_out(out res: Int):\n    res = 1\n    return 2\n")
    var r_neg = _check_src(neg, "m5a_out_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[3], "E-OUT-RETURN-BY-NAME"))

    var pos = String(
        "def ok_out1(out res: Int):\n"
        "    res = 42\n\n"
        "def ok_out2(flag: Bool, out res: Int):\n"
        "    if flag:\n"
        "        res = 1\n"
        "        return\n"
        "    res = 2\n"
    )
    var r_pos = _check_src(pos, "m5a_out_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_missing_return_and_exhaustiveness() raises:
    """E-MISSING-RETURN negative + positive (while True, abort, comptime if, match, trait stub R16).
    """
    var neg = String(
        "def miss(flag: Bool) -> Int:\n    if flag:\n        return 1\n"
    )
    var r_neg = _check_src(neg, "m5a_miss_ret.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[3], "E-MISSING-RETURN"))

    var pos = String(
        "from std.os import abort\n\n"
        "trait AbstractTrait:\n"
        "    def required(self) -> Int: ...\n\n"
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n\n"
        "def loop_forever() -> Int:\n"
        "    while True:\n"
        "        pass\n\n"
        "def always_abort() -> Int:\n"
        "    abort('boom')\n\n"
        "def match_bool(b: Bool) -> Int:\n"
        "    match b:\n"
        "        case True:\n"
        "            return 1\n"
        "        case False:\n"
        "            return 0\n\n"
        "def match_enum(c: Color) -> Int:\n"
        "    match c:\n"
        "        case .red:\n"
        "            return 1\n"
        "        case .blue:\n"
        "            return 2\n\n"
        "def match_wild(x: Int) -> Int:\n"
        "    match x:\n"
        "        case 0:\n"
        "            return 0\n"
        "        case _:\n"
        "            return 1\n"
    )
    var r_pos = _check_src(pos, "m5a_ret_ok.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_unhandled_raises_try_finally_and_never() raises:
    """E-UNHANDLED-RAISES: uncaught raise, call, try...finally (R11), nested def, except; clean MOCO-4470.
    """
    var neg_raise = String("def bad():\n    raise Error('x')\n")
    var r1 = _check_src(neg_raise, "m5a_raises_stmt.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_code(r1[3], "E-UNHANDLED-RAISES"))

    var neg_call = String(
        "def may_fail() raises:\n"
        "    raise Error('x')\n\n"
        "def caller():\n"
        "    may_fail()\n"
    )
    var r2 = _check_src(neg_call, "m5a_raises_call.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_code(r2[3], "E-UNHANDLED-RAISES"))

    # R11: try...finally with 0 except clauses does NOT catch!
    var neg_finally = String(
        "def may_fail() raises:\n"
        "    raise Error('x')\n\n"
        "def caller():\n"
        "    try:\n"
        "        may_fail()\n"
        "    finally:\n"
        "        pass\n"
    )
    var r3 = _check_src(neg_finally, "m5a_raises_finally.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_code(r3[3], "E-UNHANDLED-RAISES"))

    # Nested non-raising def inside try does NOT inherit outer try_stack!
    var neg_nested = String(
        "def may_fail() raises:\n"
        "    raise Error('x')\n\n"
        "def outer():\n"
        "    try:\n"
        "        def inner():\n"
        "            may_fail()\n"
        "        inner()\n"
        "    except:\n"
        "        pass\n"
    )
    var r4 = _check_src(neg_nested, "m5a_raises_nested.mojo")
    assert_equal(r4[0], 1)
    assert_true(_has_code(r4[3], "E-UNHANDLED-RAISES"))

    # Raising inside except handler of non-raising fn is unhandled!
    var neg_except = String(
        "def may_fail() raises:\n"
        "    raise Error('x')\n\n"
        "def outer():\n"
        "    try:\n"
        "        may_fail()\n"
        "    except:\n"
        "        may_fail()\n"
    )
    var r5 = _check_src(neg_except, "m5a_raises_in_except.mojo")
    assert_equal(r5[0], 1)
    assert_true(_has_code(r5[3], "E-UNHANDLED-RAISES"))

    # Positive: try...except catches, raising fn propagates, MOCO-4470 `raises Never` never raises
    var pos = String(
        "def may_fail() raises:\n"
        "    raise Error('x')\n\n"
        "def never_fails() raises Never -> Int:\n"
        "    return 7\n\n"
        "def ok_caught():\n"
        "    try:\n"
        "        may_fail()\n"
        "    except:\n"
        "        pass\n"
        "    _ = never_fails()\n\n"
        "def ok_prop() raises:\n"
        "    may_fail()\n"
    )
    var r_pos = _check_src(pos, "m5a_raises_ok.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_guard_else_fallthrough() raises:
    """E-GUARD-ELSE-FALLTHROUGH fires on non-diverging `__guard` else, clean on returning else.
    """
    var neg = String(
        "def bad(x: Bool) -> Int:\n"
        "    __guard x else:\n"
        "        var y = 1\n"
        "        _ = y\n"
        "    return 0\n"
    )
    var r_neg = _check_src(neg, "m5a_guard_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[3], "E-GUARD-ELSE-FALLTHROUGH"))

    var pos = String(
        "def ok(x: Bool) -> Int:\n"
        "    __guard x else:\n"
        "        return -1\n"
        "    return 1\n"
    )
    var r_pos = _check_src(pos, "m5a_guard_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_mutate_immutable_closure_capture_and_ref() raises:
    """E-MUTATE-IMMUTABLE on `{imm c}` capture and `ImmOrigin` ref; clean on mut capture & Pointer (R3).
    """
    var neg_cap = String(
        "def main():\n"
        "    var c = 0\n"
        "    def inc() {imm c}:\n"
        "        c += 1\n"
        "    inc()\n"
    )
    var r_cap = _check_src(neg_cap, "m5a_mut_imm_cap.mojo")
    assert_equal(r_cap[0], 1)
    assert_equal(r_cap[1], 1)
    assert_true(_has_code(r_cap[3], "E-MUTATE-IMMUTABLE"))

    var neg_ref = String("def bad(ref[ImmutAnyOrigin] x: Int):\n    x = 5\n")
    var r_ref = _check_src(neg_ref, "m5a_mut_imm_ref.mojo")
    assert_equal(r_ref[0], 1)
    assert_true(
        _has_code(r_ref[3], "cannot-mutate-immutable")
        or _has_code(r_ref[3], "E-MUTATE-IMMUTABLE")
    )

    # R3: Pointer / Span subscript/deref mutation on an imm Pointer parameter is valid!
    var pos = String(
        "from std.memory import Pointer\n\n"
        "def set_ptr(p: Pointer[Int, MutAnyOrigin]):\n"
        "    p[] = 42\n\n"
        "def run_mut():\n"
        "    var c = 0\n"
        "    def inc() {mut c}:\n"
        "        c += 1\n"
        "    inc()\n"
    )
    var r_pos = _check_src(pos, "m5a_mut_ok.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_origin_eq_comptime_if_and_r4_non_origin_contains() raises:
    """E-ORIGIN-EQ-COMPTIME-IF fires in comptime/runtime if, clean in `where` & non-Origin `.contains` (R4).
    """
    var neg_ct = String(
        "def f[o1: MutOrigin, o2: MutOrigin]() -> Int:\n"
        "    comptime if o1.equals[o2]:\n"
        "        return 1\n"
        "    return 0\n"
    )
    var r_ct = _check_src(neg_ct, "m5a_oeq_ct.mojo")
    assert_equal(r_ct[0], 1)
    assert_true(_has_code(r_ct[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var neg_rt = String(
        "def f[o1: MutOrigin, o2: MutOrigin]() -> Int:\n"
        "    if o1.contains[o2]:\n"
        "        return 1\n"
        "    return 0\n"
    )
    var r_rt = _check_src(neg_rt, "m5a_oeq_rt.mojo")
    assert_equal(r_rt[0], 1)
    assert_true(_has_code(r_rt[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    # R4: where clause is allowed, and non-Origin `.contains[...]` must NEVER fire!
    var pos = String(
        "struct Bag:\n"
        "    @staticmethod\n"
        "    def contains[T: AnyType]() -> Bool:\n"
        "        return True\n\n"
        "def ok_where[o1: MutOrigin, o2: MutOrigin]() where o1.equals[o2]:\n"
        "    pass\n\n"
        "def ok_bag() -> Int:\n"
        "    comptime if Bag.contains[Int]():\n"
        "        return 1\n"
        "    return 0\n"
    )
    var r_pos = _check_src(pos, "m5a_oeq_ok.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_any_origin_field_and_r5_param_local_allowlist() raises:
    """E-ANY-ORIGIN-FIELD on struct field; clean on fn param/local (R5), legacy attr, UntrackedOrigin.
    """
    var neg = String(
        "from std.memory import Pointer\n\n"
        "struct BadHolder:\n"
        "    var p: Pointer[Int, MutAnyOrigin]\n"
    )
    var r_neg = _check_src(neg, "m5a_any_field_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[3], "E-ANY-ORIGIN-FIELD"))

    var pos = String(
        "from std.memory import Pointer\n\n"
        "@__allow_legacy_any_origin_fields\n"
        "struct LegacyHolder:\n"
        "    var p: Pointer[Int, MutAnyOrigin]\n\n"
        "struct UntrackedHolder:\n"
        "    var p: Pointer[Int, ImmUntrackedOrigin]\n\n"
        "def ok_param_and_local(p: Pointer[Int, MutAnyOrigin]):\n"
        "    var q: Pointer[Int, MutAnyOrigin] = p\n"
        "    _ = q\n"
    )
    var r_pos = _check_src(pos, "m5a_any_field_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_any_origin_capture_warning_and_suppression() raises:
    """W-ANY-ORIGIN-CAPTURE warning + note on closure capturing AnyOrigin; suppressed by legacy attr.
    """
    var warn_src = String(
        "from std.memory import Pointer\n\n"
        "def use_cap(p: Pointer[Int, MutAnyOrigin]):\n"
        "    def inner() {imm p}:\n"
        "        _ = p\n"
        "    inner()\n"
    )
    var r_warn = _check_src(warn_src, "m5a_any_cap_warn.mojo")
    assert_equal(r_warn[0], 0)
    assert_equal(r_warn[1], 0)
    assert_true(r_warn[2] >= 1)
    assert_true(_has_code(r_warn[3], "W-ANY-ORIGIN-CAPTURE"))

    var suppressed = String(
        "from std.memory import Pointer\n\n"
        "@__allow_legacy_any_origin_fields\n"
        "def use_cap_ok(p: Pointer[Int, MutAnyOrigin]):\n"
        "    def inner() {imm p}:\n"
        "        _ = p\n"
        "    inner()\n"
    )
    var r_sup = _check_src(suppressed, "m5a_any_cap_sup.mojo")
    assert_equal(r_sup[0], 0)
    assert_equal(r_sup[1], 0)
    assert_equal(r_sup[2], 0)


def test_m5a_unsafe_ref_conversions_and_strict_origins() raises:
    """G9: W-UNSAFE-ORIGIN-ERASURE & W-COMPTIME-STATIC-COERCION warning vs --strict-origins error.
    """
    # Direct classification + severity elevation test
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var any_mut = dm.arenas.origins.intern_any_origin(OriginMutability.mut())
    var concrete_mut = dm.arenas.origins.intern_param_decl_ref(
        DeclId(1), OriginMutability.mut()
    )
    var ct_imm = dm.arenas.origins.intern_comptime_origin(
        OriginMutability.imm()
    )
    var stat_imm = dm.arenas.origins.imm_static_origin()

    assert_equal(
        classify_unsafe_ref_origin_conv(
            dm.arenas.origins, any_mut, concrete_mut
        ),
        UInt8(1),
    )
    assert_equal(
        classify_unsafe_ref_origin_conv(dm.arenas.origins, ct_imm, stat_imm),
        UInt8(2),
    )
    assert_equal(
        classify_unsafe_ref_origin_conv(dm.arenas.origins, any_mut, any_mut),
        UInt8(0),
    )

    var p3 = Phase3Summary()
    var sp1 = FileSpan(FileId(0), 0, 1)
    var sp2 = FileSpan(FileId(0), 2, 3)
    p3.typed_info.unsafe_ref_conversions.append(
        UnsafeRefConvSite(sp1, 1, any_mut, concrete_mut)
    )
    p3.typed_info.unsafe_ref_conversions.append(
        UnsafeRefConvSite(sp2, 2, ct_imm, stat_imm)
    )

    # Default mode: warnings only
    check_unsafe_ref_conversions(
        dm, dm.arenas.origins, dm_diag, p3, strict_origins=False
    )
    assert_equal(len(dm_diag.records), 2)
    assert_equal(dm_diag.records[0].code, "W-UNSAFE-ORIGIN-ERASURE")
    assert_equal(dm_diag.records[0].severity, DiagnosticSeverity.warning)
    assert_equal(dm_diag.records[1].code, "W-COMPTIME-STATIC-COERCION")
    assert_equal(dm_diag.records[1].severity, DiagnosticSeverity.warning)

    # Strict mode: elevated to errors
    var dm2 = DeclMaterializer()
    var dm2_diag = DiagnosticEngine()
    var any_mut2 = dm2.arenas.origins.intern_any_origin(OriginMutability.mut())
    var conc2 = dm2.arenas.origins.intern_param_decl_ref(
        DeclId(1), OriginMutability.mut()
    )
    var ct2 = dm2.arenas.origins.intern_comptime_origin(OriginMutability.imm())
    var stat2 = dm2.arenas.origins.imm_static_origin()
    var p3_2 = Phase3Summary()
    p3_2.typed_info.unsafe_ref_conversions.append(
        UnsafeRefConvSite(sp1, 1, any_mut2, conc2)
    )
    p3_2.typed_info.unsafe_ref_conversions.append(
        UnsafeRefConvSite(sp2, 2, ct2, stat2)
    )
    check_unsafe_ref_conversions(
        dm2, dm2.arenas.origins, dm2_diag, p3_2, strict_origins=True
    )
    assert_equal(len(dm2_diag.records), 2)
    assert_equal(dm2_diag.records[0].severity, DiagnosticSeverity.error)
    assert_equal(dm2_diag.records[1].severity, DiagnosticSeverity.error)

    # Genuine end-to-end CheckerDriver.check_files G9 / --strict-origins tests
    var src_ptr_erase = String(
        "from std.memory import Pointer\n\n"
        "def erase_origin[\n"
        "    o: MutOrigin\n"
        "](p: Pointer[Int, MutAnyOrigin], ref[o] anchor: Int) -> ref[o] Int:\n"
        "    _ = anchor\n"
        "    return p[]\n"
    )
    var r_pe_def = _check_src(src_ptr_erase, "m5a_g9_ptr_def.mojo", False)
    assert_equal(r_pe_def[0], 0)
    assert_equal(r_pe_def[1], 0)
    assert_true(r_pe_def[2] >= 1)
    assert_true(_has_code(r_pe_def[3], "W-UNSAFE-ORIGIN-ERASURE"))

    var r_pe_strict = _check_src(src_ptr_erase, "m5a_g9_ptr_str.mojo", True)
    assert_equal(r_pe_strict[0], 1)
    assert_true(r_pe_strict[1] >= 1)
    assert_equal(r_pe_strict[2], 0)
    assert_true(_has_code(r_pe_strict[3], "W-UNSAFE-ORIGIN-ERASURE"))

    var src_call_erase = String(
        "def take_static(ref[ImmStaticOrigin] x: Int) -> Int:\n"
        "    return x\n\n"
        "def test_any(ref[MutAnyOrigin] r: Int) -> Int:\n"
        "    return take_static(r)\n"
    )
    var r_ce_def = _check_src(src_call_erase, "m5a_g9_call_def.mojo", False)
    assert_equal(r_ce_def[0], 0)
    assert_equal(r_ce_def[1], 0)
    assert_true(r_ce_def[2] >= 1)
    assert_true(_has_code(r_ce_def[3], "W-UNSAFE-ORIGIN-ERASURE"))

    var r_ce_str = _check_src(src_call_erase, "m5a_g9_call_str.mojo", True)
    assert_equal(r_ce_str[0], 1)
    assert_true(r_ce_str[1] >= 1)
    assert_true(_has_code(r_ce_str[3], "W-UNSAFE-ORIGIN-ERASURE"))

    var src_ct_coerce = String(
        "comptime ComptimeImmOrigin = Origin[\n   "
        " _mlir_origin=__mlir_attr.`#lit.comptime.origin :"
        " !lit.origin<false>`\n]()\n\ndef take_static(ref[ImmStaticOrigin] x:"
        " Int) -> Int:\n    return x\n\ndef"
        " test_coercion(ref[ComptimeImmOrigin] r: Int) -> Int:\n    return"
        " take_static(r)\n"
    )
    var r_ct_def = _check_src(src_ct_coerce, "m5a_g9_ct_def.mojo", False)
    assert_equal(r_ct_def[0], 0)
    assert_equal(r_ct_def[1], 0)
    assert_true(r_ct_def[2] >= 1)
    assert_true(_has_code(r_ct_def[3], "W-COMPTIME-STATIC-COERCION"))

    var r_ct_str = _check_src(src_ct_coerce, "m5a_g9_ct_str.mojo", True)
    assert_equal(r_ct_str[0], 1)
    assert_true(r_ct_str[1] >= 1)
    assert_true(_has_code(r_ct_str[3], "W-COMPTIME-STATIC-COERCION"))

    var src_ct_alias = String(
        "def take_static(ref[ImmStaticOrigin] x: Int) -> Int:\n"
        "    return x\n\n"
        "def caller() -> Int:\n"
        "    comptime X = 42\n"
        "    return take_static(X)\n"
    )
    var r_cta = _check_src(src_ct_alias, "m5a_g9_cta.mojo", True)
    assert_equal(r_cta[0], 1)
    assert_true(_has_code(r_cta[3], "W-COMPTIME-STATIC-COERCION"))

    # Explicit unsafe_origin_cast must NOT falsely trigger
    var src_cast_ok = String(
        "from std.memory import Pointer\n\n"
        "def ok[\n"
        "    o: MutOrigin\n"
        "](p: Pointer[Int, MutAnyOrigin], ref[o] anchor: Int) -> ref[o] Int:\n"
        "    _ = anchor\n"
        "    return p.unsafe_origin_cast[o]()[]\n"
    )
    var r_cast_ok = _check_src(src_cast_ok, "m5a_g9_cast_ok.mojo", True)
    assert_equal(r_cast_ok[0], 0)
    assert_equal(r_cast_ok[1], 0)
    assert_equal(r_cast_ok[2], 0)


def test_m5a_reg_passable_origin_return_and_r6_guards() raises:
    """E-REG-PASSABLE-ORIGIN-RET on Int & generic T; clean on ref, memory-only, and View.origin (R6).
    """
    var neg_int = String(
        "from std.memory import Pointer\n\n"
        "def bad(x: Int) -> Pointer[Int, origin_of(x)]:\n"
        "    return Pointer(to=x)\n"
    )
    var r_int = _check_src(neg_int, "m5a_rp_int.mojo")
    assert_equal(r_int[0], 1)
    assert_true(_has_code(r_int[3], "E-REG-PASSABLE-ORIGIN-RET"))

    var neg_gen = String(
        "from std.memory import Pointer\n\n"
        "def bad_gen[T: AnyType](x: T) -> Pointer[T, origin_of(x)]:\n"
        "    return Pointer(to=x)\n"
    )
    var r_gen = _check_src(neg_gen, "m5a_rp_gen.mojo")
    assert_equal(r_gen[0], 1)
    assert_true(_has_code(r_gen[3], "E-REG-PASSABLE-ORIGIN-RET"))

    # R6 positive cases: ref arg, memory-only struct, and `self.origin` param_decl on View!
    var pos = String(
        "from std.memory import Pointer\n\n"
        "def ok_ref(ref x: Int) -> Pointer[Int, origin_of(x)]:\n"
        "    return Pointer(to=x)\n\n"
        "struct MemOnly(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def ptr(self) -> Pointer[Self, origin_of(self)]:\n"
        "        return Pointer(to=self)\n\n"
        "struct View[origin: ImmOrigin](TrivialRegisterPassable):\n"
        "    var p: Pointer[Int, Self.origin]\n"
        "    def __init__(out self, p: Pointer[Int, Self.origin]):\n"
        "        self.p = p\n"
        "    def get(self) -> Pointer[Int, self.origin]:\n"
        "        return self.p\n"
    )
    var r_pos = _check_src(pos, "m5a_rp_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_multi_arg_origin_of_and_moco5418_variadic_fn() raises:
    """Multi-arg `origin_of(a, b)` unioning + MOCO-5418 variadic fn conversion thunk.
    """
    var src = String(
        "from std.memory import Pointer\n\n"
        "def pick_ref(\n"
        "    flag: Bool, ref a: Int, ref b: Int\n"
        ") -> ref[origin_of(a, b)] Int:\n"
        "    if flag:\n"
        "        return a\n"
        "    return b\n\n"
        "def pair_mut(mut x: Int, mut y: Int):\n"
        "    x += y\n\n"
        "def call_var(f: def(mut *Int) thin -> None, mut a: Int, mut b: Int):\n"
        "    f(a, b)\n\n"
        "def main():\n"
        "    var a = 1\n"
        "    var b = 2\n"
        "    _ = pick_ref(True, a, b)\n"
        "    call_var(pair_mut, a, b)\n"
    )
    var out = _check_src(src, "m5a_origin_union_moco5418.mojo")
    assert_equal(out[0], 0)
    assert_equal(out[1], 0)


def test_m5a_r2_is_register_passable_real_signatures() raises:
    """Item 1 (H4/BG-10/Auditor 1a): Real signature/conformance query for is_register_passable.
    """
    # User-defined memory-only structs named `Pointer` and `Scalar` MUST NOT be RegisterPassable
    var user_mem_only = String(
        "from std.memory import Pointer as StdPtr\n\n"
        "struct Pointer(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "struct Scalar(Movable):\n"
        "    var y: Int\n"
        "    def __init__(out self, y: Int):\n"
        "        self.y = y\n\n"
        "def ok_ptr(p: Pointer) -> StdPtr[Pointer, origin_of(p)]:\n"
        "    return StdPtr(to=p)\n\n"
        "def ok_scalar(s: Scalar) -> StdPtr[Scalar, origin_of(s)]:\n"
        "    return StdPtr(to=s)\n"
    )
    var r_user = _check_src(user_mem_only, "m5a_r2_user_ptr_scalar.mojo")
    assert_equal(r_user[0], 0)
    assert_equal(r_user[1], 0)

    # `__enum MemEnum(not RegisterPassable)` and `struct NotRP(not RegisterPassable, Movable)`
    var neg_rp = String(
        "from std.memory import Pointer\n\n"
        "__enum MemEnum(not RegisterPassable):\n"
        "    case A\n"
        "    case B\n\n"
        "struct NotRP(not RegisterPassable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "def ok_enum(e: MemEnum) -> Pointer[MemEnum, origin_of(e)]:\n"
        "    return Pointer(to=e)\n\n"
        "def ok_not_rp(b: NotRP) -> Pointer[NotRP, origin_of(b)]:\n"
        "    return Pointer(to=b)\n"
    )
    var r_negrp = _check_src(neg_rp, "m5a_r2_not_rp.mojo")
    assert_equal(r_negrp[0], 0)
    assert_equal(r_negrp[1], 0)

    # Conditional `RegisterPassable where ...` -> TriBool.unknown ("might expand")
    var cond_rp = String(
        "from std.memory import Pointer\n\n"
        "struct Box[T: Movable](\n"
        "    Movable, RegisterPassable where conforms_to(T, RegisterPassable)\n"
        "):\n"
        "    var v: Self.T\n"
        "    def __init__(out self, var v: Self.T):\n"
        "        self.v = v^\n\n"
        "def bad[T: Movable](b: Box[T]) -> Pointer[Box[T], origin_of(b)]:\n"
        "    return Pointer(to=b)\n"
    )
    var r_cond = _check_src_msgs(cond_rp, "m5a_r2_cond_rp.mojo")
    assert_equal(r_cond[0], 1)
    assert_true(_has_code(r_cond[3], "E-REG-PASSABLE-ORIGIN-RET"))
    assert_true(
        _has_msg_substr(r_cond[4], "might expand to a RegisterPassable")
    )

    # Concrete `Int` -> TriBool.yes ("has RegisterPassable")
    var concrete_rp = String(
        "from std.memory import Pointer\n\n"
        "def bad(x: Int) -> Pointer[Int, origin_of(x)]:\n"
        "    return Pointer(to=x)\n"
    )
    var r_conc = _check_src_msgs(concrete_rp, "m5a_r2_conc_rp.mojo")
    assert_equal(r_conc[0], 1)
    assert_true(_has_code(r_conc[3], "E-REG-PASSABLE-ORIGIN-RET"))
    assert_true(_has_msg_substr(r_conc[4], "has RegisterPassable"))


def test_m5a_r2_scoped_stdlib_and_user_origin_shadowing() raises:
    """Item 2 (Auditor 1b): Scope-first origin lookup never shadows user params/aliases.
    """
    var src = String(
        "def ok[\n"
        "    MyStaticOrigin: MutOrigin\n"
        "](ref[MyStaticOrigin] x: Int) -> ref[MyStaticOrigin] Int:\n"
        "    return x\n"
    )
    var r = _check_src(src, "m5a_r2_no_shadow.mojo", True)
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)
    assert_equal(r[2], 0)


def test_m5a_r2_phase4_specialization_no_generic_pollution() raises:
    """Item 5 (BG-2): Call-site specialization must not prune arms of generic function body.
    """
    var b1f_02 = String(
        "def f[c: Bool]() -> Int:\n"
        "    comptime if c:\n"
        "        return 1\n"
        "    else:\n"
        "        pass\n\n"
        "def main():\n"
        "    _ = f[True]()\n"
    )
    var r1 = _check_src(b1f_02, "m5a_r2_b1f02.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_code(r1[3], "E-MISSING-RETURN"))

    var b4_14 = String(
        "def f[c: Bool]() -> Int:\n"
        "    comptime if c:\n"
        "        return 1\n"
        "    else:\n"
        "        pass\n\n"
        "def main():\n"
        "    _ = f[False]()\n"
        "    _ = f[True]()\n"
    )
    var r2 = _check_src(b4_14, "m5a_r2_b414.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_code(r2[3], "E-MISSING-RETURN"))

    var b5_04 = String(
        "def boom() raises:\n"
        '    raise Error("x")\n\n'
        "def f[c: Bool]():\n"
        "    comptime if c:\n"
        "        pass\n"
        "    else:\n"
        "        boom()\n\n"
        "def main():\n"
        "    f[True]()\n"
    )
    var r3 = _check_src(b5_04, "m5a_r2_b504.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_code(r3[3], "E-UNHANDLED-RAISES"))

    var b5_05 = String(
        "def f[c: Bool]():\n"
        "    comptime if c:\n"
        "        pass\n"
        "    else:\n"
        "        break\n\n"
        "def main():\n"
        "    f[True]()\n"
    )
    var r4 = _check_src(b5_05, "m5a_r2_b505.mojo")
    assert_equal(r4[0], 1)
    assert_true(_has_code(r4[3], "E-BREAK-OUTSIDE-LOOP"))


def test_m5a_r2_single_arm_comptime_if_and_match() raises:
    """Item 6 (H2/BG-3): Single-arm concrete `comptime if True:` and `comptime match`.
    """
    var c1_01 = String(
        "def f() -> Int:\n"
        "    comptime if True:\n"
        "        return 1\n\n"
        "def main():\n"
        "    _ = f()\n"
    )
    var r1 = _check_src(c1_01, "m5a_r2_c101.mojo")
    assert_equal(r1[0], 0)
    assert_equal(r1[1], 0)

    var c1_04 = String(
        "def f() -> Int:\n"
        "    comptime match 1:\n"
        "        case 1:\n"
        "            return 42\n\n"
        "def main():\n"
        "    _ = f()\n"
    )
    var r2 = _check_src(c1_04, "m5a_r2_c104.mojo")
    assert_equal(r2[0], 0)
    assert_equal(r2[1], 0)


def test_m5a_r2_bare_return_and_return_none() raises:
    """Item 7 (H3/BG-4): Bare `return` in value-returning fns vs `return None` in void fns.
    """
    var c2_05 = String("def f() -> Int:\n    return\n")
    var r1 = _check_src(c2_05, "m5a_r2_c205.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_code(r1[3], "E-MISSING-RETURN"))

    var b5_06 = String(
        "def f(c: Bool) -> Int:\n    if c:\n        return\n    return 1\n"
    )
    var r2 = _check_src(b5_06, "m5a_r2_b506.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_code(r2[3], "E-MISSING-RETURN"))

    var c2_08 = String(
        "def f():\n"
        "    return None\n\n"
        "def g() -> None:\n"
        "    return None\n\n"
        "def main():\n"
        "    f()\n"
        "    g()\n"
    )
    var r3 = _check_src(c2_08, "m5a_r2_c208.mojo")
    assert_equal(r3[0], 0)
    assert_equal(r3[1], 0)


def test_m5a_r2_immutable_capture_and_imm_origin_ref() raises:
    """Item 8 (BG-5): `{imm}` captures (subscript/mut arg/method), `ImmOrigin` ref params, and R3.
    """
    var c2_21 = String(
        "def f():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    def inner() {imm xs}:\n"
        "        xs[0] = 99\n"
        "    inner()\n"
    )
    var r1 = _check_src(c2_21, "m5a_r2_c221.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_code(r1[3], "E-MUTATE-IMMUTABLE"))

    var c2_22 = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n\n"
        "def f():\n"
        "    var c = 0\n"
        "    def inner() {imm c}:\n"
        "        bump(c)\n"
        "    inner()\n"
    )
    var r2 = _check_src(c2_22, "m5a_r2_c222.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_code(r2[3], "E-MUTATE-IMMUTABLE"))

    var c2_23 = String(
        "def f():\n"
        "    var xs = List[Int]()\n"
        "    def inner() {imm xs}:\n"
        "        xs.append(1)\n"
        "    inner()\n"
    )
    var r3 = _check_src(c2_23, "m5a_r2_c223.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_code(r3[3], "E-MUTATE-IMMUTABLE"))

    var b4_09 = String("def bad1[o: ImmOrigin](ref[o] x: Int):\n    x = 5\n")
    var r4 = _check_src(b4_09, "m5a_r2_b409.mojo")
    assert_equal(r4[0], 1)
    assert_true(r4[1] >= 1)

    var b4_11 = String(
        "def bump(mut v: Int):\n"
        "    v += 1\n\n"
        "def bad2[o: ImmOrigin](ref[o] x: Int):\n"
        "    bump(x)\n"
    )
    var r5 = _check_src(b4_11, "m5a_r2_b411.mojo")
    assert_equal(r5[0], 1)
    assert_true(r5[1] >= 1)

    var b4_12 = String(
        "def bad3[o: ImmOrigin](ref[o] xs: List[Int]):\n    xs.append(1)\n"
    )
    var r6 = _check_src(b4_12, "m5a_r2_b412.mojo")
    assert_equal(r6[0], 1)
    assert_true(r6[1] >= 1)

    # R3: Span[Int, MutAnyOrigin] subscript write through `{imm s}` is valid!
    var r3_ok = String(
        "@__allow_legacy_any_origin_fields\n"
        "def ok(s: Span[Int, MutAnyOrigin]):\n"
        "    def inner() {imm s}:\n"
        "        s[0] = 99\n"
        "    inner()\n"
    )
    var r7 = _check_src(r3_ok, "m5a_r2_r3_span.mojo")
    assert_equal(r7[0], 0)
    assert_equal(r7[1], 0)


def test_m5a_r2_origin_eq_in_comptime_match() raises:
    """Item 9 (BG-6): `E-ORIGIN-EQ-COMPTIME-IF` in `comptime match` scrutinee.
    """
    var c3b_10 = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
        "    comptime match o1.equals[o2]:\n"
        "        case True:\n"
        "            return 1\n"
        "        case _:\n"
        "            return 0\n"
    )
    var r1 = _check_src(c3b_10, "m5a_r2_c3b10.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_code(r1[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var b4_04 = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
        "    comptime match o1.contains[o2]:\n"
        "        case True:\n"
        "            return 1\n"
        "        case _:\n"
        "            return 0\n"
    )
    var r2 = _check_src(b4_04, "m5a_r2_b404.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_code(r2[3], "E-ORIGIN-EQ-COMPTIME-IF"))


def test_m5a_r2_raising_operators_and_finally_cloning() raises:
    """Items 10 & 11 (BG-7, M3/BG-8): Raising operators + `finally` cloning & `try_stack` unwinding.
    """
    var ops = String(
        "struct Bomb(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __add__(self, rhs: Self) raises -> Self:\n"
        '        raise Error("boom")\n'
        "    def __neg__(self) raises -> Self:\n"
        '        raise Error("boom")\n'
        "    def __iadd__(mut self, rhs: Self) raises:\n"
        '        raise Error("boom")\n\n'
        "def f1():\n"
        "    var a = Bomb(1)\n"
        "    var b = Bomb(2)\n"
        "    var c = a + b\n"
        "    _ = c\n\n"
        "def f2():\n"
        "    var a = Bomb(1)\n"
        "    var d = -a\n"
        "    _ = d\n\n"
        "def f3():\n"
        "    var a = Bomb(1)\n"
        "    var b = Bomb(2)\n"
        "    a += b\n"
    )
    var r_ops = _check_src(ops, "m5a_r2_raising_ops.mojo")
    assert_equal(r_ops[0], 1)
    assert_equal(r_ops[1], 3)
    assert_true(_has_code(r_ops[3], "E-UNHANDLED-RAISES"))

    var c2_11 = String(
        "from std.os import abort\n"
        "def boom() raises:\n"
        '    raise Error("x")\n'
        "def f():\n"
        "    try:\n"
        "        return\n"
        "    except:\n"
        "        abort()\n"
        "    finally:\n"
        "        boom()\n"
    )
    var r_11 = _check_src(c2_11, "m5a_r2_c211.mojo")
    assert_equal(r_11[0], 1)
    assert_true(_has_code(r_11[3], "E-UNHANDLED-RAISES"))

    var b5_10 = String(
        "from std.os import abort\n"
        "def boom() raises:\n"
        '    raise Error("x")\n'
        "def f():\n"
        "    for _ in range(1):\n"
        "        try:\n"
        "            break\n"
        "        except:\n"
        "            abort()\n"
        "        finally:\n"
        "            boom()\n"
    )
    var r_510 = _check_src(b5_10, "m5a_r2_b510.mojo")
    assert_equal(r_510[0], 1)
    assert_true(_has_code(r_510[3], "E-UNHANDLED-RAISES"))

    var c2_12 = String(
        "def f():\n"
        "    try:\n"
        "        try:\n"
        '            raise Error("x")\n'
        "        finally:\n"
        "            break\n"
        "    except:\n"
        "        pass\n"
    )
    var r_12 = _check_src(c2_12, "m5a_r2_c212.mojo")
    assert_equal(r_12[0], 1)
    assert_true(_has_code(r_12[3], "E-BREAK-OUTSIDE-LOOP"))

    var fin_ret = String(
        "def f() -> Int:\n"
        "    try:\n"
        "        return 1\n"
        "    finally:\n"
        "        return 2\n"
    )
    var r_fr = _check_src(fin_ret, "m5a_r2_fin_ret.mojo")
    assert_equal(r_fr[0], 0)
    assert_equal(r_fr[1], 0)


def test_m5a_r2_any_origin_capture_lambda_and_ref() raises:
    """Item 12 (H5/BG-9): Lambda ancestor suppression + captured `ref[MutAnyOrigin]`.
    """
    var b4_01 = String(
        "from std.memory import Pointer\n\n"
        "@__allow_legacy_any_origin_fields\n"
        "def ok_enclosing(p: Pointer[Int, MutAnyOrigin]) -> Int:\n"
        "    var lam = lambda () -> Int: p[]\n"
        "    return lam()\n"
    )
    var r1 = _check_src(b4_01, "m5a_r2_b401.mojo")
    assert_equal(r1[0], 0)
    assert_equal(r1[1], 0)
    assert_equal(r1[2], 0)

    var ref_cap = String(
        "def f(ref[MutAnyOrigin] x: Int) -> Int:\n"
        "    def inner() {imm x} -> Int:\n"
        "        return x\n"
        "    return inner()\n"
    )
    var r2 = _check_src(ref_cap, "m5a_r2_ref_cap.mojo")
    assert_equal(r2[0], 0)
    assert_equal(r2[1], 0)
    assert_true(r2[2] >= 1)
    assert_true(_has_code(r2[3], "W-ANY-ORIGIN-CAPTURE"))


def test_m5a_r2_m2_m4_m5_foundations() raises:
    """Item 13 (M2/M4/M5): POC::And union mutability, `__init__(out self): return self`, `emit_cf_diags=False`, `DomTree.find_common_dom_op`.
    """
    # M2: OriginArena.intern_union_default computes POC::And for >= 2 parametric mutabilities
    var dm = DeclMaterializer()

    var bool_t = dm.arenas.types.intern(TypeKind.mlir_int_type(1, False))
    var m1 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(10), bool_t)
    )
    var m2 = dm.arenas.param_exprs.intern(
        ParamExprNode.param_decl_ref(DeclId(11), bool_t)
    )
    var o1 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(12), OriginMutability.parametric(m1)
    )
    var o2 = dm.arenas.origins.intern_param_decl_ref(
        DeclId(13), OriginMutability.parametric(m2)
    )
    var uo = intern_origin_union_poc(
        dm.arenas.origins, dm.arenas.param_exprs, dm.arenas.types, [o1, o2]
    )
    var um = dm.arenas.origins.mutability_of(uo)
    var is_and = False
    if case .parametric(mp) = um:
        assert_true(mp != m1 and mp != m2)
        if case .param_op(op_code, _, _) = dm.arenas.param_exprs.nodes[
            Int(mp.raw)
        ]:
            is_and = op_code == ParamOpCode.logical_and
    assert_true(is_and)

    # M4: `__init__(out self): return self` emits `E-OUT-RETURN-BY-NAME`
    var init_ret = String(
        "struct S(TrivialRegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = 1\n"
        "        return self\n"
    )
    var r_init = _check_src(init_ret, "m5a_r2_init_ret.mojo")
    assert_equal(r_init[0], 1)
    assert_true(_has_code(r_init[3], "E-OUT-RETURN-BY-NAME"))

    # M5b: DomTree.find_common_dom_op returns CfgOpId.INVALID when LCA & dominating blocks have 0 ops
    var cfg = SemanticCFG()
    var b0 = cfg.alloc_block()
    var b1 = cfg.alloc_block()
    var b2 = cfg.alloc_block()
    cfg.entry = b0
    var op_b1 = cfg.append_op(b1, _make_noop_op(b1))
    var op_b2 = cfg.append_op(b2, _make_noop_op(b2))
    cfg.terminate(b0, CfgTerminator.cond_branch(ExprId.INVALID, b1, b2))
    cfg.terminate(b1, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    cfg.terminate(b2, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    compute_reachability_and_domtree(cfg)
    assert_equal(cfg.dom.find_common_dom_op(cfg, op_b1, op_b2), CfgOpId.INVALID)

    # M5a: `emit_cf_diags=False` suppresses all lowering diagnostics while still building CFGs
    var dm_s = DeclMaterializer()
    var dm_s_diag = DiagnosticEngine()
    var src_bad = String("def bad_cf() -> Int:\n    break\n")
    var fid = dm_s.files.register_file(
        "build/m5a_r2_silent.mojo",
        src_bad^,
        ModuleId.INVALID,
        dm_s.arenas.interner,
    )
    var f_ai = dm_s.files.ensure_parsed(fid, dm_s.arenas.interner, dm_s_diag)
    assert_true(f_ai != 0xFFFF_FFFF)
    var empty_p3 = Phase3Summary()
    var empty_p4 = Phase4Summary()
    var top_stmts = dm_s.files.asts[Int(f_ai)].module_stmts
    var sv = dm_s.files.asts[Int(f_ai)].view_stmt_ids(top_stmts)
    assert_true(len(sv) > 0)
    var dd_i: UInt32 = 0
    var found_dd = False
    if case .def_decl(d_idx) = dm_s.files.asts[Int(f_ai)].get_stmt(sv[0]).kind:
        dd_i = d_idx
        found_dd = True
    assert_true(found_dd)
    var dd = dm_s.files.asts[Int(f_ai)].get_def_decl(dd_i)
    var empty_sealed = Phase5SealedData()
    var b_silent = LowerSemanticCF(
        DeclId.INVALID, fid, f_ai, dd.span, emit_cf_diags=False
    )
    b_silent.cfg.entry = b_silent.cfg.alloc_block()
    b_silent.cur_bb = b_silent.cfg.entry
    b_silent._lower_stmt_span(
        dd.body, dm_s, empty_sealed, dm_s_diag, empty_p3, empty_p4
    )
    assert_equal(len(dm_s_diag.records), 0)
    # Contrast: `emit_cf_diags=True` on the same body emits `E-BREAK-OUTSIDE-LOOP`
    var b_emit = LowerSemanticCF(
        DeclId.INVALID, fid, f_ai, dd.span, emit_cf_diags=True
    )
    b_emit.cfg.entry = b_emit.cfg.alloc_block()
    b_emit.cur_bb = b_emit.cfg.entry
    b_emit._lower_stmt_span(
        dd.body, dm_s, empty_sealed, dm_s_diag, empty_p3, empty_p4
    )
    assert_true(len(dm_s_diag.records) >= 1)
    assert_equal(dm_s_diag.records[0].code, "E-BREAK-OUTSIDE-LOOP")


def test_m5a_r3_bg1_imm_to_mut_ref_and_pointer_to_imm_cap() raises:
    """R2-BG-1: Immutable values passed to `ref[MutOrigin]`/`ref[MutAnyOrigin]` & `Pointer(to=imm_cap)`.
    """
    # B7: `{imm c}` passed to `ref[o]` (`o: MutOrigin`)
    var b7 = String(
        "def take_mut_ref[o: MutOrigin](ref[o] x: Int):\n"
        "    x = 1\n\n"
        "def f():\n"
        "    var c = 0\n"
        "    def inner() {imm c}:\n"
        "        take_mut_ref(c)\n"
        "    inner()\n"
    )
    var r_b7 = _check_src(b7, "m5a_r3_b7.mojo")
    assert_equal(r_b7[0], 1)
    assert_true(_has_code(r_b7[3], "E-MUTATE-IMMUTABLE"))

    # B8: `ref[ImmOrigin]` param passed to `ref[MutOrigin]`
    var b8 = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n\n"
        "def bad[o: ImmOrigin](ref[o] x: Int):\n"
        "    take_mut_ref(x)\n"
    )
    var r_b8 = _check_src(b8, "m5a_r3_b8.mojo")
    assert_equal(r_b8[0], 1)
    assert_true(_has_code(r_b8[3], "E-MUTATE-IMMUTABLE"))

    # G21: `imm` param passed to `ref[MutOrigin]`
    var g21 = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n\n"
        "def f(x: Int):\n"
        "    take_mut_ref(x)\n"
    )
    var r_g21 = _check_src(g21, "m5a_r3_g21.mojo")
    assert_equal(r_g21[0], 1)
    assert_true(_has_code(r_g21[3], "E-MUTATE-IMMUTABLE"))

    # G22: `{imm c}` passed to `ref[MutAnyOrigin]`
    var g22 = String(
        "def take_mut_any(ref[MutAnyOrigin] v: Int):\n"
        "    v = 1\n\n"
        "def f():\n"
        "    var c = 0\n"
        "    def inner() {imm c}:\n"
        "        take_mut_any(c)\n"
        "    inner()\n"
    )
    var r_g22 = _check_src(g22, "m5a_r3_g22.mojo")
    assert_equal(r_g22[0], 1)
    assert_true(_has_code(r_g22[3], "E-MUTATE-IMMUTABLE"))

    # LOCAL_REF_IMM_TO_MUT_REF: local `ref r = x` bound to `ref[ImmOrigin]` -> `ref[MutOrigin]`
    var loc_ref = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n\n"
        "def bad[o: ImmOrigin](ref[o] x: Int):\n"
        "    ref r = x\n"
        "    take_mut_ref(r)\n"
    )
    var r_lref = _check_src(loc_ref, "m5a_r3_lref.mojo")
    assert_equal(r_lref[0], 1)
    assert_true(_has_code(r_lref[3], "E-MUTATE-IMMUTABLE"))

    # G23: `{imm c}` -> `var p = Pointer(to=c); p[] = 5`
    var g23 = String(
        "from std.memory import Pointer\n\n"
        "def f():\n"
        "    var c = 0\n"
        "    def inner() {imm c}:\n"
        "        var p = Pointer(to=c)\n"
        "        p[] = 5\n"
        "    inner()\n"
    )
    var r_g23 = _check_src(g23, "m5a_r3_g23.mojo")
    assert_equal(r_g23[0], 1)
    assert_true(
        _has_code(r_g23[3], "cannot-mutate-immutable")
        or _has_code(r_g23[3], "E-MUTATE-IMMUTABLE")
    )

    # Positive: mutable local / `mut` arg / `{mut}` capture -> `take_mut_ref` / `take_mut_any` & R3 Span
    var pos = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n\n"
        "def take_mut_any(ref[MutAnyOrigin] v: Int):\n"
        "    v = 1\n\n"
        "def ok(mut a: Int, sp: Span[Int, MutAnyOrigin]):\n"
        "    var loc = 0\n"
        "    take_mut_ref(loc)\n"
        "    take_mut_ref(a)\n"
        "    take_mut_any(loc)\n"
        "    take_mut_any(a)\n"
        "    def inner() {mut loc, imm sp}:\n"
        "        take_mut_ref(loc)\n"
        "        sp[0] = 99\n"
        "    inner()\n"
    )
    var r_pos = _check_src(pos, "m5a_r3_bg1_ok.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m5a_r3_bg2_lambda_imm_captures() raises:
    """R2-BG-2: Lambda explicit `{imm c}`, `{imm xs}`, and default `{imm}` captures emit `E-MUTATE-IMMUTABLE`.
    """
    var b3 = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n\n"
        "def f():\n"
        "    var c = 0\n"
        "    var lam = lambda () {imm c}: bump(c)\n"
        "    lam()\n"
    )
    var r_b3 = _check_src(b3, "m5a_r3_b3.mojo")
    assert_equal(r_b3[0], 1)
    assert_true(_has_code(r_b3[3], "E-MUTATE-IMMUTABLE"))

    var b3b = String(
        "def f():\n"
        "    var xs = List[Int]()\n"
        "    var lam = lambda () {imm xs}: xs.append(1)\n"
        "    lam()\n"
    )
    var r_b3b = _check_src(b3b, "m5a_r3_b3b.mojo")
    assert_equal(r_b3b[0], 1)
    assert_true(_has_code(r_b3b[3], "E-MUTATE-IMMUTABLE"))

    var g24 = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n\n"
        "def f():\n"
        "    var c = 0\n"
        "    var lam = lambda () {imm}: bump(c)\n"
        "    lam()\n"
    )
    var r_g24 = _check_src(g24, "m5a_r3_g24.mojo")
    assert_equal(r_g24[0], 1)
    assert_true(_has_code(r_g24[3], "E-MUTATE-IMMUTABLE"))

    # Positive: `{mut c}` lambda passes
    var lam_ok = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n\n"
        "def f():\n"
        "    var c = 0\n"
        "    var lam = lambda () {mut c}: bump(c)\n"
        "    lam()\n"
    )
    var r_ok = _check_src(lam_ok, "m5a_r3_lam_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_m5a_r3_bg3_exhaustive_parametric_comptime_match_and_elif_true() raises:
    """R2-BG-3: Exhaustive parametric `comptime match` (`Bool`/`__enum`/`Optional`) & `elif True:`.
    """
    var c6 = String(
        "def f[c: Bool]() -> Int:\n"
        "    comptime match c:\n"
        "        case True:\n"
        "            return 1\n"
        "        case False:\n"
        "            return 2\n"
    )
    var r_c6 = _check_src(c6, "m5a_r3_c6.mojo")
    assert_equal(r_c6[0], 0)
    assert_equal(r_c6[1], 0)

    var g30 = String(
        "__enum Color:\n"
        "    case R\n"
        "    case G\n\n"
        "def f1[c: Color]() -> Int:\n"
        "    comptime match c:\n"
        "        case Color.R:\n"
        "            return 1\n"
        "        case Color.G:\n"
        "            return 2\n\n"
        "def f2[c: Color]() -> Int:\n"
        "    comptime match c:\n"
        "        case .R:\n"
        "            return 1\n"
        "        case .G:\n"
        "            return 2\n"
    )
    var r_g30 = _check_src(g30, "m5a_r3_g30.mojo")
    assert_equal(r_g30[0], 0)
    assert_equal(r_g30[1], 0)

    var ct_opt = String(
        "def f[opt: Optional[Int]]() -> Int:\n"
        "    comptime match opt:\n"
        "        case .None:\n"
        "            return 0\n"
        "        case .Some(v):\n"
        "            return v\n"
    )
    var r_opt = _check_src(ct_opt, "m5a_r3_ct_opt.mojo")
    assert_equal(r_opt[0], 0)
    assert_equal(r_opt[1], 0)

    var elif_true = String(
        "def f_ct[c: Bool]() -> Int:\n"
        "    comptime if c:\n"
        "        return 1\n"
        "    elif True:\n"
        "        return 2\n\n"
        "def f_rt(c: Bool) -> Int:\n"
        "    if c:\n"
        "        return 1\n"
        "    elif True:\n"
        "        return 2\n"
    )
    var r_et = _check_src(elif_true, "m5a_r3_elif_true.mojo")
    assert_equal(r_et[0], 0)
    assert_equal(r_et[1], 0)

    # Negatives: non-exhaustive `comptime match` and single-arm `if c:` STILL emit `E-MISSING-RETURN`
    var neg_nonexh = String(
        "def f[c: Bool]() -> Int:\n"
        "    comptime match c:\n"
        "        case True:\n"
        "            return 1\n"
    )
    var r_ne = _check_src(neg_nonexh, "m5a_r3_nonexh.mojo")
    assert_equal(r_ne[0], 1)
    assert_true(_has_code(r_ne[3], "E-MISSING-RETURN"))

    var neg_if = String("def f(c: Bool) -> Int:\n    if c:\n        return 1\n")
    var r_ni = _check_src(neg_if, "m5a_r3_neg_if.mojo")
    assert_equal(r_ni[0], 1)
    assert_true(_has_code(r_ni[3], "E-MISSING-RETURN"))


def test_m5a_r3_bg4_try_finally_after_abort_and_bare_return() raises:
    """R2-BG-4: `try...finally` after `abort()`, bare `return` before `finally: return 1`, & cleanup guard.
    """
    var d1 = String(
        "from std.os import abort\n\n"
        "def boom() raises:\n"
        '    raise Error("x")\n\n'
        "def f():\n"
        "    try:\n"
        "        try:\n"
        "            boom()\n"
        "            abort()\n"
        "        finally:\n"
        "            break\n"
        "    except:\n"
        "        pass\n"
    )
    var r_d1 = _check_src(d1, "m5a_r3_d1.mojo")
    assert_equal(r_d1[0], 1)
    assert_true(_has_code(r_d1[3], "E-BREAK-OUTSIDE-LOOP"))

    var g35 = String(
        "from std.os import abort\n\n"
        "def boom() raises:\n"
        '    raise Error("x")\n\n'
        "def f():\n"
        "    try:\n"
        "        boom()\n"
        "        abort()\n"
        "    except:\n"
        "        abort()\n"
        "    finally:\n"
        "        boom()\n"
    )
    var r_g35 = _check_src(g35, "m5a_r3_g35.mojo")
    assert_equal(r_g35[0], 1)
    assert_true(_has_code(r_g35[3], "E-UNHANDLED-RAISES"))

    var d7 = String(
        "from std.os import abort\n\n"
        "def f():\n"
        "    try:\n"
        "        abort()\n"
        "    finally:\n"
        "        break\n"
    )
    var r_d7 = _check_src(d7, "m5a_r3_d7.mojo")
    assert_equal(r_d7[0], 1)
    assert_true(_has_code(r_d7[3], "E-BREAK-OUTSIDE-LOOP"))

    var d3 = String(
        "def f() -> Int:\n"
        "    try:\n"
        "        return\n"
        "    finally:\n"
        "        return 1\n"
    )
    var r_d3 = _check_src(d3, "m5a_r3_d3.mojo")
    assert_equal(r_d3[0], 1)
    assert_true(_has_code(r_d3[3], "E-MISSING-RETURN"))

    # Positive guard: `try: abort() finally: pass` in `-> Int` NEVER emits false `E-MISSING-RETURN`
    var pos_abort_fin = String(
        "from std.os import abort\n\n"
        "def f() -> Int:\n"
        "    try:\n"
        "        abort()\n"
        "    finally:\n"
        "        pass\n"
    )
    var r_paf = _check_src(pos_abort_fin, "m5a_r3_abort_fin_ok.mojo")
    assert_equal(r_paf[0], 0)
    assert_equal(r_paf[1], 0)


def test_m5a_r3_bg5_imm_capture_nested_block_shadowing() raises:
    """R2-BG-5: Nested-block `var c` must not silence outer `{imm c}` mutation (`F7`), while valid shadowing (`G20`) passes.
    """
    var f7 = String(
        "def f(cond: Bool):\n"
        "    var c = 0\n"
        "    def inner() {imm c, imm cond}:\n"
        "        c = 5\n"
        "        if cond:\n"
        "            var c = 10\n"
        "            _ = c\n"
        "    inner()\n"
    )
    var r_f7 = _check_src(f7, "m5a_r3_f7.mojo")
    assert_equal(r_f7[0], 1)
    assert_true(_has_code(r_f7[3], "E-MUTATE-IMMUTABLE"))

    var g20 = String(
        "def f(cond: Bool):\n"
        "    var c = 0\n"
        "    def inner() {imm c, imm cond}:\n"
        "        if cond:\n"
        "            var c = 10\n"
        "            c = 20\n"
        "            _ = c\n"
        "    inner()\n"
    )
    var r_g20 = _check_src(g20, "m5a_r3_g20.mojo")
    assert_equal(r_g20[0], 0)
    assert_equal(r_g20[1], 0)


def test_m5a_r3_bg6_origin_eq_exprs_dedup_and_unsafe_mut_cast() raises:
    """R2-BG-6 + §4 cleanups: `Origin.equals`/`contains` outside `where`, F1 dedup, and A10 `unsafe_mut_cast`.
    """
    var g1 = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]():\n"
        "    var b = o1.equals[o2]\n"
        "    _ = b\n"
    )
    var r_g1 = _check_src(g1, "m5a_r3_g1.mojo")
    assert_equal(r_g1[0], 1)
    assert_true(_has_code(r_g1[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var g1c = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]():\n"
        "    var b = o1.contains[o2]\n"
        "    _ = b\n"
    )
    var r_g1c = _check_src(g1c, "m5a_r3_g1c.mojo")
    assert_equal(r_g1c[0], 1)
    assert_true(_has_code(r_g1c[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var g2 = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
        "    return 1 if o1.equals[o2] else 0\n"
    )
    var r_g2 = _check_src(g2, "m5a_r3_g2.mojo")
    assert_equal(r_g2[0], 1)
    assert_true(_has_code(r_g2[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var g4 = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]():\n"
        "    comptime assert o1.equals[o2]\n"
    )
    var r_g4 = _check_src(g4, "m5a_r3_g4.mojo")
    assert_equal(r_g4[0], 1)
    assert_true(_has_code(r_g4[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var f2 = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Bool:\n"
        "    return o1.equals[o2]\n"
    )
    var r_f2 = _check_src(f2, "m5a_r3_f2.mojo")
    assert_equal(r_f2[0], 1)
    assert_true(_has_code(r_f2[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    # F1: compound condition emits EXACTLY 1 `E-ORIGIN-EQ-COMPTIME-IF`
    var f1 = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
        "    comptime if o1.equals[o2] and True:\n"
        "        return 1\n"
        "    return 0\n"
    )
    var r_f1 = _check_src(f1, "m5a_r3_f1.mojo")
    assert_equal(r_f1[0], 1)
    var f1_oeq = 0
    for i in range(len(r_f1[3])):
        if r_f1[3][i] == "E-ORIGIN-EQ-COMPTIME-IF":
            f1_oeq += 1
    assert_equal(f1_oeq, 1)

    # Positive: `comptime SAME = o1.equals[o2]` used in `where` stays clean!
    var pos_where = String(
        "comptime SAME[o1: ImmOrigin, o2: ImmOrigin] = o1.equals[o2]\n\n"
        "def f[o1: ImmOrigin, o2: ImmOrigin]() where SAME[o1, o2]:\n"
        "    pass\n"
    )
    var r_pw = _check_src(pos_where, "m5a_r3_where_ok.mojo")
    assert_equal(r_pw[0], 0)
    assert_equal(r_pw[1], 0)

    # A10: `unsafe_mut_cast[True]()` on `ImmutAnyOrigin` still emits `W-UNSAFE-ORIGIN-ERASURE`
    var a10 = String(
        "from std.memory import Pointer\n\ndef bad[o: MutOrigin](p:"
        " Pointer[Int, ImmutAnyOrigin]) -> ref[o] Int:\n    return"
        " p.unsafe_mut_cast[True]()[]\n"
    )
    var r_a10_w = _check_src(a10, "m5a_r3_a10_w.mojo", strict_origins=False)
    assert_equal(r_a10_w[0], 0)
    assert_true(r_a10_w[2] >= 1)
    assert_true(_has_code(r_a10_w[3], "W-UNSAFE-ORIGIN-ERASURE"))

    var r_a10_s = _check_src(a10, "m5a_r3_a10_s.mojo", strict_origins=True)
    assert_equal(r_a10_s[0], 1)
    assert_true(_has_code(r_a10_s[3], "W-UNSAFE-ORIGIN-ERASURE"))


def test_m5a_r4_bg1_non_root_mut_ref_args() raises:
    """R3-BG-1: Reject immutable Pointer/Span derefs, immutable ref call returns,
    and temporary rvalues passed to `ref[MutOrigin]` / `ref[MutAnyOrigin]`, while
    preserving mutable Pointer/Span/`get_mut` positive controls.
    """
    var a3a = String(
        "from std.memory import Pointer\n"
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    def inner() {imm c}:\n"
        "        var p = Pointer(to=c)\n"
        "        take_mut_ref(p[])\n"
        "    inner()\n"
    )
    var r_a3a = _check_src(a3a, "m5a_r4_a3a.mojo")
    assert_equal(r_a3a[0], 1)
    assert_true(_has_code(r_a3a[3], "E-MUTATE-IMMUTABLE"))

    var ptr_imm_param = String(
        "from std.memory import Pointer\n"
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f[o: ImmOrigin](p: Pointer[Int, o]):\n"
        "    take_mut_ref(p[])\n"
    )
    var r_pip = _check_src(ptr_imm_param, "m5a_r4_ptr_imm_param.mojo")
    assert_equal(r_pip[0], 1)
    assert_true(_has_code(r_pip[3], "E-MUTATE-IMMUTABLE"))

    var ptr_imm_any = String(
        "from std.memory import Pointer\n"
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f(p: Pointer[Int, ImmutAnyOrigin]):\n"
        "    take_mut_ref(p[])\n"
    )
    var r_pia = _check_src(ptr_imm_any, "m5a_r4_ptr_imm_any.mojo")
    assert_equal(r_pia[0], 1)
    assert_true(_has_code(r_pia[3], "E-MUTATE-IMMUTABLE"))

    var span_imm_any = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f(sp: Span[Int, ImmutAnyOrigin]):\n"
        "    take_mut_ref(sp[0])\n"
    )
    var r_sia = _check_src(span_imm_any, "m5a_r4_span_imm_any.mojo")
    assert_equal(r_sia[0], 1)
    assert_true(_has_code(r_sia[3], "E-MUTATE-IMMUTABLE"))

    var a7c = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f(sp: Span[Int, ImmutAnyOrigin]):\n"
        "    def inner() {imm sp}:\n"
        "        take_mut_ref(sp[0])\n"
        "    inner()\n"
    )
    var r_a7c = _check_src(a7c, "m5a_r4_a7c.mojo")
    assert_equal(r_a7c[0], 1)
    assert_true(_has_code(r_a7c[3], "E-MUTATE-IMMUTABLE"))

    var imm_ref_ret = String(
        "def get_imm[o: ImmOrigin](ref[o] x: Int) -> ref[o] Int:\n"
        "    return x\n"
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f(x: Int):\n"
        "    take_mut_ref(get_imm(x))\n"
    )
    var r_irr = _check_src(imm_ref_ret, "m5a_r4_imm_ref_ret.mojo")
    assert_equal(r_irr[0], 1)
    assert_true(_has_code(r_irr[3], "E-MUTATE-IMMUTABLE"))

    var temp_lit = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f():\n"
        "    take_mut_ref(42)\n"
    )
    var r_tl = _check_src(temp_lit, "m5a_r4_temp_lit.mojo")
    assert_equal(r_tl[0], 1)
    assert_true(_has_code(r_tl[3], "E-MUTATE-IMMUTABLE"))

    var temp_expr = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f(x: Int):\n"
        "    take_mut_ref(x + 1)\n"
    )
    var r_te = _check_src(temp_expr, "m5a_r4_temp_expr.mojo")
    assert_equal(r_te[0], 1)
    assert_true(_has_code(r_te[3], "E-MUTATE-IMMUTABLE"))

    var temp_mut_any = String(
        "def take_mut_any(ref[MutAnyOrigin] v: Int):\n"
        "    v = 1\n"
        "def f():\n"
        "    take_mut_any(42)\n"
    )
    var r_tma = _check_src(temp_mut_any, "m5a_r4_temp_mut_any.mojo")
    assert_equal(r_tma[0], 1)
    assert_true(_has_code(r_tma[3], "E-MUTATE-IMMUTABLE"))

    # Paired positive controls: mutable Span/Pointer/get_mut pass cleanly
    var pos_mut = String(
        "from std.memory import Pointer\n"
        "def get_mut[o: MutOrigin](ref[o] x: Int) -> ref[o] Int:\n"
        "    return x\n"
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f_span(sp: Span[Int, MutAnyOrigin]):\n"
        "    take_mut_ref(sp[0])\n"
        "def f_ptr(p: Pointer[Int, MutAnyOrigin]):\n"
        "    take_mut_ref(p[])\n"
        "def f_gm():\n"
        "    var x = 1\n"
        "    take_mut_ref(get_mut(x))\n"
    )
    var r_pm = _check_src(pos_mut, "m5a_r4_bg1_pos.mojo")
    assert_equal(r_pm[0], 0)
    assert_equal(r_pm[1], 0)


def test_m5a_r4_bg2_lambda_default_imm_and_mut_escalation() raises:
    """R3-BG-2: Unannotated `lambda ():` defaults to `imm` captures, and `{mut c}`/`{mut}`
    reject escalation of immutable outer bindings across nested lambdas and defs.
    """
    var b2 = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    var lam = lambda (): bump(c)\n"
        "    lam()\n"
    )
    assert_equal(_check_src(b2, "m5a_r4_b2.mojo")[0], 1)

    var lam_append = String(
        "def f():\n"
        "    var xs = List[Int]()\n"
        "    var lam = lambda (): xs.append(1)\n"
        "    lam()\n"
    )
    assert_equal(_check_src(lam_append, "m5a_r4_lam_append.mojo")[0], 1)

    var lam_mut_ref = String(
        "def take_mut_ref[o: MutOrigin](ref[o] v: Int):\n"
        "    v = 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    var lam = lambda (): take_mut_ref(c)\n"
        "    lam()\n"
    )
    var r_lmr = _check_src(lam_mut_ref, "m5a_r4_lam_mut_ref.mojo")
    assert_equal(r_lmr[0], 1)
    assert_true(_has_code(r_lmr[3], "E-MUTATE-IMMUTABLE"))

    var lam_ptr_write = String(
        "from std.memory import Pointer\n"
        "def set_ptr[o: MutOrigin](p: Pointer[Int, o]):\n"
        "    p[] = 5\n"
        "def f():\n"
        "    var c = 0\n"
        "    var lam = lambda (): set_ptr(Pointer(to=c))\n"
        "    lam()\n"
    )
    assert_equal(_check_src(lam_ptr_write, "m5a_r4_lam_ptr_write.mojo")[0], 1)

    var lam_mut_esc = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    def mid() {imm c}:\n"
        "        var l1 = lambda () {mut c}: bump(c)\n"
        "        l1()\n"
        "    mid()\n"
    )
    var r_lme = _check_src(lam_mut_esc, "m5a_r4_lam_mut_esc.mojo")
    assert_equal(r_lme[0], 1)
    assert_true(_has_code(r_lme[3], "E-MUTATE-IMMUTABLE"))

    var lam_mut_def_esc = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    def mid() {imm c}:\n"
        "        var l2 = lambda () {mut}: bump(c)\n"
        "        l2()\n"
        "    mid()\n"
    )
    var r_lmde = _check_src(lam_mut_def_esc, "m5a_r4_lam_mut_def_esc.mojo")
    assert_equal(r_lmde[0], 1)
    assert_true(_has_code(r_lmde[3], "E-MUTATE-IMMUTABLE"))

    var def_mut_def_esc = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    def mid() {imm c}:\n"
        "        def inner() {mut}:\n"
        "            bump(c)\n"
        "        inner()\n"
        "    mid()\n"
    )
    var r_dmde = _check_src(def_mut_def_esc, "m5a_r4_def_mut_def_esc.mojo")
    assert_equal(r_dmde[0], 1)
    assert_true(_has_code(r_dmde[3], "E-MUTATE-IMMUTABLE"))

    var nested_lam_esc = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    var l = lambda () -> None: (lambda () {mut c}: bump(c))()\n"
        "    l()\n"
    )
    assert_equal(_check_src(nested_lam_esc, "m5a_r4_nested_lam_esc.mojo")[0], 1)

    var transitive_def_esc = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    def mid() {imm}:\n"
        "        def inner() {mut c}:\n"
        "            bump(c)\n"
        "        inner()\n"
        "    mid()\n"
    )
    assert_equal(
        _check_src(transitive_def_esc, "m5a_r4_trans_def_esc.mojo")[0], 1
    )

    # Paired positive controls
    var pos_lam = String(
        "def bump(mut x: Int):\n"
        "    x += 1\n"
        "def f():\n"
        "    var c = 0\n"
        "    var l_ro = lambda () -> Int: c\n"
        "    var l_mc = lambda () {mut c}: bump(c)\n"
        "    var l_md = lambda () {mut}: bump(c)\n"
        "    _ = l_ro()\n"
        "    l_mc()\n"
        "    l_md()\n"
        "    def mid() {imm c}:\n"
        "        var c = 10\n"
        "        def inner() {mut}:\n"
        "            bump(c)\n"
        "        inner()\n"
        "    mid()\n"
    )
    var r_pl = _check_src(pos_lam, "m5a_r4_bg2_pos.mojo")
    assert_equal(r_pl[0], 0)
    assert_equal(r_pl[1], 0)


def test_m5a_r4_bg3_param_alias_forward_ref_and_comps_origin_eq() raises:
    """R3-BG-3: Parameterized `comptime` aliases, forward-ref aliases, and comprehensions
    trigger `E-ORIGIN-EQ-COMPTIME-IF` outside `where`, while `where` and `TypeList.contains` pass.
    """
    var f4a = String(
        "comptime SAME[a: ImmOrigin, b: ImmOrigin] = a.equals[b]\n"
        "def ok[o1: ImmOrigin, o2: ImmOrigin]() where SAME[o1, o2]:\n"
        "    pass\n"
        "def bad[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
        "    comptime if SAME[o1, o2]:\n"
        "        return 1\n"
        "    return 0\n"
    )
    var r_f4a = _check_src(f4a, "m5a_r4_f4a.mojo")
    assert_equal(r_f4a[0], 1)
    assert_true(_has_code(r_f4a[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var f4b = String(
        "comptime SAME[a: ImmOrigin, b: ImmOrigin] = a.equals[b]\n"
        "def bad[o1: ImmOrigin, o2: ImmOrigin]():\n"
        "    var b = SAME[o1, o2]\n"
        "    _ = b\n"
    )
    var r_f4b = _check_src(f4b, "m5a_r4_f4b.mojo")
    assert_equal(r_f4b[0], 1)
    assert_true(_has_code(r_f4b[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var f4c = String(
        "comptime SAME[a: ImmOrigin, b: ImmOrigin] = a.equals[b]\n"
        "def bad[o1: ImmOrigin, o2: ImmOrigin]():\n"
        "    comptime assert SAME[o1, o2]\n"
    )
    var r_f4c = _check_src(f4c, "m5a_r4_f4c.mojo")
    assert_equal(r_f4c[0], 1)
    assert_true(_has_code(r_f4c[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var f3_has = String(
        "comptime HAS[a: ImmOrigin, b: ImmOrigin] = a.contains[b]\n"
        "def bad[o1: ImmOrigin, o2: ImmOrigin]():\n"
        "    var b = HAS[o1, o2]\n"
        "    _ = b\n"
    )
    var r_has = _check_src(f3_has, "m5a_r4_f3_has.mojo")
    assert_equal(r_has[0], 1)
    assert_true(_has_code(r_has[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var f5_fwd = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]() -> Int:\n"
        "    comptime if SAME[o1, o2]:\n"
        "        return 1\n"
        "    return 0\n"
        "comptime SAME[a: ImmOrigin, b: ImmOrigin] = a.equals[b]\n"
    )
    var r_f5 = _check_src(f5_fwd, "m5a_r4_f5_fwd.mojo")
    assert_equal(r_f5[0], 1)
    assert_true(_has_code(r_f5[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    var f10_comp = String(
        "def f[o1: ImmOrigin, o2: ImmOrigin]():\n"
        "    var xs = [o1.equals[o2] for _ in range(1)]\n"
        "    _ = xs\n"
    )
    var r_f10 = _check_src(f10_comp, "m5a_r4_f10_comp.mojo")
    assert_equal(r_f10[0], 1)
    assert_true(_has_code(r_f10[3], "E-ORIGIN-EQ-COMPTIME-IF"))

    # Paired positive controls (`where` + R4 `TypeList.contains`)
    var pos_r4 = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime SAME[a: ImmOrigin, b: ImmOrigin] = a.equals[b]\n"
        "def ok_w[o1: ImmOrigin, o2: ImmOrigin]() where SAME[o1, o2]:\n"
        "    pass\n"
        "def f[*Ts: AnyType]() -> Int:\n"
        "    comptime if HAS_INT[*Ts]:\n"
        "        return 1\n"
        "    return 0\n"
        "comptime HAS_INT[*Ts: AnyType] = TypeList.of[*Ts]().contains[Int]()\n"
    )
    var r_pr4 = _check_src(pos_r4, "m5a_r4_bg3_pos.mojo")
    assert_equal(r_pr4[0], 0)
    assert_equal(r_pr4[1], 0)


def test_m5a_r4_bg4_folded_const_true_elif_arms() raises:
    """R3-BG-4: Folded constant-`True` `elif` arms (`not False`, `ALWAYS`, `1 == 1`)
    satisfy return exhaustiveness without false `E-MISSING-RETURN`, while non-exhaustive
    `elif` chains still reject.
    """
    var c9 = String(
        "def f[c: Bool]() -> Int:\n"
        "    comptime if c:\n"
        "        return 1\n"
        "    elif not False:\n"
        "        return 2\n"
        "def main():\n"
        "    _ = f[False]()\n"
    )
    var r_c9 = _check_src(c9, "m5a_r4_c9.mojo")
    assert_equal(r_c9[0], 0)
    assert_equal(r_c9[1], 0)

    var ct_always = String(
        "comptime ALWAYS = True\n"
        "def f[c: Bool]() -> Int:\n"
        "    comptime if c:\n"
        "        return 1\n"
        "    elif ALWAYS:\n"
        "        return 2\n"
        "def main():\n"
        "    _ = f[False]()\n"
    )
    var r_ca = _check_src(ct_always, "m5a_r4_ct_always.mojo")
    assert_equal(r_ca[0], 0)
    assert_equal(r_ca[1], 0)

    var ct_eq = String(
        "def f[c: Bool]() -> Int:\n"
        "    comptime if c:\n"
        "        return 1\n"
        "    elif 1 == 1:\n"
        "        return 2\n"
        "def main():\n"
        "    _ = f[False]()\n"
    )
    var r_ceq = _check_src(ct_eq, "m5a_r4_ct_eq.mojo")
    assert_equal(r_ceq[0], 0)
    assert_equal(r_ceq[1], 0)

    var rt_nf = String(
        "def f(c: Bool) -> Int:\n"
        "    if c:\n"
        "        return 1\n"
        "    elif not False:\n"
        "        return 2\n"
        "def main():\n"
        "    _ = f(False)\n"
    )
    var r_rt = _check_src(rt_nf, "m5a_r4_rt_nf.mojo")
    assert_equal(r_rt[0], 0)
    assert_equal(r_rt[1], 0)

    # Negative controls: non-exhaustive `elif` must still emit `E-MISSING-RETURN`
    var non_ex = String(
        "def f(c: Bool, c2: Bool) -> Int:\n"
        "    if c:\n"
        "        return 1\n"
        "    elif c2:\n"
        "        return 2\n"
    )
    var r_ne = _check_src(non_ex, "m5a_r4_non_ex.mojo")
    assert_equal(r_ne[0], 1)
    assert_true(_has_code(r_ne[3], "E-MISSING-RETURN"))

    var ct_false = String(
        "def f[c: Bool]() -> Int:\n"
        "    comptime if c:\n"
        "        return 1\n"
        "    elif False:\n"
        "        return 2\n"
    )
    var r_cf = _check_src(ct_false, "m5a_r4_ct_false.mojo")
    assert_equal(r_cf[0], 1)
    assert_true(_has_code(r_cf[3], "E-MISSING-RETURN"))


def test_m9_w4_cfg_indices_and_runtime_guard_fallthrough() raises:
    """M9 Wave 4 Hard Acceptance Gate for CFG indices and runtime guard.

    1. `O(1)` `SemanticCFG` indices (`block_op_index`, `decl_to_value`,
       `sym_to_values`, `decl_def_ops`, `op_by_expr`) + `DomTree.dominates_op`.
    2. Runtime `guard` fallthrough (`E-GUARD-ELSE-FALLTHROUGH`, `'guard'` wording,
       unreachable else terminator) + positive diverging `guard` control.
    """
    # 1. Direct `O(1)` `SemanticCFG` indices & `DomTree.dominates_op` verification
    var cfg = SemanticCFG()
    var b0 = cfg.alloc_block()
    var b1 = cfg.alloc_block()
    cfg.entry = b0
    var d_x = DeclId(101)
    var vid_x = cfg.alloc_value(
        CfgValueMeta(
            CfgValueId.INVALID,
            d_x,
            77,
            TypeId.INVALID,
            OriginId.INVALID,
            ArgConvention.owned_var,
            False,
            False,
            False,
            False,
            False,
            FileSpan.INVALID,
        )
    )
    assert_true(d_x in cfg.decl_to_value)
    assert_equal(cfg.decl_to_value[d_x], vid_x)
    assert_true(UInt32(77) in cfg.sym_to_values)
    assert_equal(len(cfg.sym_to_values[UInt32(77)]), 1)
    assert_equal(cfg.sym_to_values[UInt32(77)][0], vid_x)

    var e0 = ExprId(10)
    var e1 = ExprId(11)
    var op0 = cfg.append_op(
        b0,
        CfgOp(
            CfgOpId.INVALID,
            b0,
            CfgOpKind.var_decl,
            StmtId.INVALID,
            e0,
            d_x,
            ExprId.INVALID,
            ExprId.INVALID,
            TypeId.INVALID,
            OriginId.INVALID,
            False,
            False,
            False,
            FileSpan.INVALID,
        ),
    )
    var op1 = cfg.append_op(
        b0,
        CfgOp(
            CfgOpId.INVALID,
            b0,
            CfgOpKind.read_place,
            StmtId.INVALID,
            e1,
            DeclId.INVALID,
            ExprId.INVALID,
            ExprId.INVALID,
            TypeId.INVALID,
            OriginId.INVALID,
            False,
            False,
            False,
            FileSpan.INVALID,
        ),
    )
    var op2 = cfg.append_op(
        b1,
        CfgOp(
            CfgOpId.INVALID,
            b1,
            CfgOpKind.read_place,
            StmtId.INVALID,
            ExprId.INVALID,
            DeclId.INVALID,
            ExprId.INVALID,
            ExprId.INVALID,
            TypeId.INVALID,
            OriginId.INVALID,
            False,
            False,
            False,
            FileSpan.INVALID,
        ),
    )
    cfg.terminate(b0, CfgTerminator.fallthrough(b1))
    cfg.terminate(b1, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    compute_reachability_and_domtree(cfg)
    assert_equal(cfg.block_op_index[Int(op0.raw)], UInt32(0))
    assert_equal(cfg.block_op_index[Int(op1.raw)], UInt32(1))
    assert_equal(cfg.block_op_index[Int(op2.raw)], UInt32(0))
    assert_true(d_x in cfg.decl_def_ops)
    assert_equal(cfg.decl_def_ops[d_x][0], op0)
    assert_true(e0 in cfg.op_by_expr)
    assert_equal(cfg.op_by_expr[e0], op0)
    assert_true(cfg.dom.dominates_op(cfg, op0, op1))
    assert_false(cfg.dom.dominates_op(cfg, op1, op0))
    assert_true(cfg.dom.dominates_op(cfg, op0, op2))
    assert_false(cfg.dom.dominates_op(cfg, op2, op0))

    # 2. Runtime `guard` fallthrough (`E-GUARD-ELSE-FALLTHROUGH`, `'guard'` wording)
    var guard_bad = String(
        "def bad_guard(c: Bool) -> Int:\n"
        "    guard c else:\n"
        "        pass\n"
        "    return 1\n"
    )
    var r_gb = _check_src_msgs(guard_bad, "m9_w4_guard_bad.mojo")
    assert_equal(r_gb[0], 1)
    assert_true(_has_code(r_gb[3], "E-GUARD-ELSE-FALLTHROUGH"))
    assert_true(_has_msg_substr(r_gb[4], "'guard'"))
    assert_false(_has_msg_substr(r_gb[4], "'__guard'"))

    var guard_ok = String(
        "def ok_guard(c: Bool) -> Int:\n"
        "    guard c else:\n"
        "        return 0\n"
        "    return 1\n"
    )
    var r_go = _check_src(guard_ok, "m9_w4_guard_ok.mojo")
    assert_equal(r_go[0], 0)
    assert_equal(r_go[1], 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m5a_cfg_origins", filter)
    runner.run(
        "test_m5a_domtree_diamond_loop_and_unreachable",
        test_m5a_domtree_diamond_loop_and_unreachable,
    )
    runner.run(
        "test_m5a_origin_arena_subtree_stage1_union_and_conventions",
        test_m5a_origin_arena_subtree_stage1_union_and_conventions,
    )
    runner.run(
        "test_m5a_multifile_phase4_stmt_keys_no_collision",
        test_m5a_multifile_phase4_stmt_keys_no_collision,
    )
    runner.run(
        "test_m5a_parametric_comptime_if_retained",
        test_m5a_parametric_comptime_if_retained,
    )
    runner.run(
        "test_m5a_break_outside_loop_and_nested_def_reset",
        test_m5a_break_outside_loop_and_nested_def_reset,
    )
    runner.run(
        "test_m5a_named_out_return_by_name", test_m5a_named_out_return_by_name
    )
    runner.run(
        "test_m5a_missing_return_and_exhaustiveness",
        test_m5a_missing_return_and_exhaustiveness,
    )
    runner.run(
        "test_m5a_unhandled_raises_try_finally_and_never",
        test_m5a_unhandled_raises_try_finally_and_never,
    )
    runner.run(
        "test_m5a_guard_else_fallthrough", test_m5a_guard_else_fallthrough
    )
    runner.run(
        "test_m5a_mutate_immutable_closure_capture_and_ref",
        test_m5a_mutate_immutable_closure_capture_and_ref,
    )
    runner.run(
        "test_m5a_origin_eq_comptime_if_and_r4_non_origin_contains",
        test_m5a_origin_eq_comptime_if_and_r4_non_origin_contains,
    )
    runner.run(
        "test_m5a_any_origin_field_and_r5_param_local_allowlist",
        test_m5a_any_origin_field_and_r5_param_local_allowlist,
    )
    runner.run(
        "test_m5a_any_origin_capture_warning_and_suppression",
        test_m5a_any_origin_capture_warning_and_suppression,
    )
    runner.run(
        "test_m5a_unsafe_ref_conversions_and_strict_origins",
        test_m5a_unsafe_ref_conversions_and_strict_origins,
    )
    runner.run(
        "test_m5a_reg_passable_origin_return_and_r6_guards",
        test_m5a_reg_passable_origin_return_and_r6_guards,
    )
    runner.run(
        "test_m5a_multi_arg_origin_of_and_moco5418_variadic_fn",
        test_m5a_multi_arg_origin_of_and_moco5418_variadic_fn,
    )
    runner.run(
        "test_m5a_r2_is_register_passable_real_signatures",
        test_m5a_r2_is_register_passable_real_signatures,
    )
    runner.run(
        "test_m5a_r2_scoped_stdlib_and_user_origin_shadowing",
        test_m5a_r2_scoped_stdlib_and_user_origin_shadowing,
    )
    runner.run(
        "test_m5a_r2_phase4_specialization_no_generic_pollution",
        test_m5a_r2_phase4_specialization_no_generic_pollution,
    )
    runner.run(
        "test_m5a_r2_single_arm_comptime_if_and_match",
        test_m5a_r2_single_arm_comptime_if_and_match,
    )
    runner.run(
        "test_m5a_r2_bare_return_and_return_none",
        test_m5a_r2_bare_return_and_return_none,
    )
    runner.run(
        "test_m5a_r2_immutable_capture_and_imm_origin_ref",
        test_m5a_r2_immutable_capture_and_imm_origin_ref,
    )
    runner.run(
        "test_m5a_r2_origin_eq_in_comptime_match",
        test_m5a_r2_origin_eq_in_comptime_match,
    )
    runner.run(
        "test_m5a_r2_raising_operators_and_finally_cloning",
        test_m5a_r2_raising_operators_and_finally_cloning,
    )
    runner.run(
        "test_m5a_r2_any_origin_capture_lambda_and_ref",
        test_m5a_r2_any_origin_capture_lambda_and_ref,
    )
    runner.run(
        "test_m5a_r2_m2_m4_m5_foundations", test_m5a_r2_m2_m4_m5_foundations
    )
    runner.run(
        "test_m5a_r3_bg1_imm_to_mut_ref_and_pointer_to_imm_cap",
        test_m5a_r3_bg1_imm_to_mut_ref_and_pointer_to_imm_cap,
    )
    runner.run(
        "test_m5a_r3_bg2_lambda_imm_captures",
        test_m5a_r3_bg2_lambda_imm_captures,
    )
    runner.run(
        "test_m5a_r3_bg3_exhaustive_parametric_comptime_match_and_elif_true",
        test_m5a_r3_bg3_exhaustive_parametric_comptime_match_and_elif_true,
    )
    runner.run(
        "test_m5a_r3_bg4_try_finally_after_abort_and_bare_return",
        test_m5a_r3_bg4_try_finally_after_abort_and_bare_return,
    )
    runner.run(
        "test_m5a_r3_bg5_imm_capture_nested_block_shadowing",
        test_m5a_r3_bg5_imm_capture_nested_block_shadowing,
    )
    runner.run(
        "test_m5a_r3_bg6_origin_eq_exprs_dedup_and_unsafe_mut_cast",
        test_m5a_r3_bg6_origin_eq_exprs_dedup_and_unsafe_mut_cast,
    )
    runner.run(
        "test_m5a_r4_bg1_non_root_mut_ref_args",
        test_m5a_r4_bg1_non_root_mut_ref_args,
    )
    runner.run(
        "test_m5a_r4_bg2_lambda_default_imm_and_mut_escalation",
        test_m5a_r4_bg2_lambda_default_imm_and_mut_escalation,
    )
    runner.run(
        "test_m5a_r4_bg3_param_alias_forward_ref_and_comps_origin_eq",
        test_m5a_r4_bg3_param_alias_forward_ref_and_comps_origin_eq,
    )
    runner.run(
        "test_m5a_r4_bg4_folded_const_true_elif_arms",
        test_m5a_r4_bg4_folded_const_true_elif_arms,
    )
    runner.run(
        "test_m9_w4_cfg_indices_and_runtime_guard_fallthrough",
        test_m9_w4_cfg_indices_and_runtime_guard_fallthrough,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
