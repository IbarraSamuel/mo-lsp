"""Comprehensive unit tests for Milestone M5b: Call-site `ExclusivityChecker`,
flow-sensitive `InteriorOriginTracker`, `OriginSubtree` self-invalidation,
`MOCO-3241` closure capture precision & origin promotion (`mut -> imm`),
`MOCO-5418` variadic pack exclusivity & per-index projections,
`@__unsafe_nested_origins_read_only`, `__accesses(...)` access contracts,
and conservative `#lit.any.origin` `extra_origin_uses` for M5c.
"""

from std.collections import List, Optional, Set
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.eval.assumptions import EvalContext
from mo_check.eval.variadics import (
    variadic_pack_element_origin,
    variadic_pack_element_origin_pe,
)
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    OriginId,
    StmtId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import ParamExprNode, ParamExprStore
from mo_check.ir.traits_ir import TraitRefArena
from mo_check.ir.types import (
    ArgConvention,
    LoweredArgConvention,
    TypeArena,
    TypeKind,
)
from mo_check.lifetimes.cfg import (
    CfgBlockId,
    CfgOp,
    CfgOpId,
    CfgOpKind,
    CfgTerminator,
    CfgValueId,
    CfgValueMeta,
    SemanticCFG,
    compute_reachability_and_domtree,
)
from mo_check.lifetimes.exclusivity import (
    CallArgElement,
    CallArgSpec,
    ExclusivityChecker,
)
from mo_check.lifetimes.interior import (
    InteriorEntry,
    InteriorOriginTracker,
    check_cfg_interior_origins,
)
from mo_check.lifetimes.origin_utils import (
    canonical_origin_key,
    witness_origins_may_overlap,
)
from mo_check.lifetimes.scratch import Phase5Scratch
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import Phase3Summary
from mo_check.sema.phase5_seal import Phase5SealedData


def _check_src_full(
    src: String,
    name: String = "m5b_test.mojo",
    strict_generic_exclusivity: Bool = False,
) -> Tuple[Int, Int, Int, List[String], List[String], List[String]]:
    """Runs full `CheckerDriver.check_files`, returning
    `(exit_code, error_count, warning_count, codes, messages, note_messages)`.
    """
    var cfg = CheckerConfig()
    cfg.strict_generic_exclusivity = strict_generic_exclusivity
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    var msgs = List[String]()
    var notes = List[String]()
    for i in range(len(res.diag.records)):
        ref rec = res.diag.records[i]
        codes.append(rec.code)
        msgs.append(rec.message)
        for ni in range(len(rec.notes)):
            notes.append(rec.notes[ni].message)
    return (
        res.exit_code,
        res.error_count,
        res.warning_count,
        codes^,
        msgs^,
        notes^,
    )


def _has_str(xs: List[String], target: String) -> Bool:
    for i in range(len(xs)):
        if xs[i] == target:
            return True
    return False


def _has_substr(xs: List[String], needle: String) -> Bool:
    for i in range(len(xs)):
        if needle in xs[i]:
            return True
    return False


def _make_noop(bb: CfgBlockId) -> CfgOp:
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


# ============================================================================
# 1. `ExclusivityChecker`: Basic `mut`/`mut`, `mut`/`imm_mem`, `imm_mem`/`imm_mem`
# ============================================================================


def test_m5b_exclusivity_mut_mut_and_mut_imm_mem() raises:
    """`mut`/`mut` and `mut`/`imm_mem` alias violations emit `E-EXCLUSIVITY-ALIAS`;
    `imm_mem`/`imm_mem` succeeds cleanly.
    """
    var bad_mm = String(
        "def take_two_mut(mut a: List[Int], mut b: List[Int]):\n"
        "    a.append(1)\n"
        "    b.append(2)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    take_two_mut(xs, xs)\n"
    )
    var r_mm = _check_src_full(bad_mm, "m5b_mut_mut.mojo")
    assert_equal(r_mm[0], 1)
    assert_true(_has_str(r_mm[3], "E-EXCLUSIVITY-ALIAS"))
    assert_true(_has_substr(r_mm[4], "passed mutably to 'a' argument"))
    assert_true(_has_substr(r_mm[4], "passed mutably to 'b' argument"))

    var bad_mi = String(
        "def take_mut_imm(mut a: List[Int], b: List[Int]):\n"
        "    a.append(len(b))\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    take_mut_imm(xs, xs)\n"
    )
    var r_mi = _check_src_full(bad_mi, "m5b_mut_imm.mojo")
    assert_equal(r_mi[0], 1)
    assert_true(_has_str(r_mi[3], "E-EXCLUSIVITY-ALIAS"))
    assert_true(_has_substr(r_mi[4], "passed mutably"))
    assert_true(_has_substr(r_mi[4], "passed immutably"))

    var good_ii = String(
        "def take_two_imm(a: List[Int], b: List[Int]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    _ = take_two_imm(xs, xs)\n"
    )
    var r_ii = _check_src_full(good_ii, "m5b_imm_imm.mojo")
    assert_equal(r_ii[0], 0)
    assert_equal(r_ii[1], 0)


# ============================================================================
# 2. `ImmReg` vs `ImmMem` (`R7`) & `TrivialRegisterPassable` Embedded Origins
# ============================================================================


def test_m5b_exclusivity_imm_reg_vs_imm_mem_and_embedded_origins() raises:
    """`ImmReg` (`Int`) skips top-level origin (`xs.append(xs[0])` succeeds),
    `ImmMem` (`String`) checks top-level origin (`mut xs` + `xs[0]` fails),
    and `TrivialRegisterPassable` views (`Span`/`ImmSpan`) ALWAYS check embedded origins!
    """
    var good_reg = String(
        "def push_int(mut xs: List[Int], v: Int):\n"
        "    xs.append(v)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(42)\n"
        "    xs.append(xs[0])\n"
        "    push_int(xs, xs[0])\n"
    )
    var r_reg = _check_src_full(good_reg, "m5b_imm_reg.mojo")
    assert_equal(r_reg[0], 0)
    assert_equal(r_reg[1], 0)

    var bad_mem = String(
        "def push_str(mut xs: List[String], s: String):\n"
        "    xs.append(s)\n"
        "def main():\n"
        "    var xs = List[String]()\n"
        "    xs.append(String('hi'))\n"
        "    push_str(xs, xs[0])\n"
    )
    var r_mem = _check_src_full(bad_mem, "m5b_imm_mem.mojo")
    assert_equal(r_mem[0], 1)
    assert_true(_has_str(r_mem[3], "E-EXCLUSIVITY-ALIAS"))

    # `TrivialRegisterPassable` `ImmSpan` STILL checks embedded origin against `mut xs`!
    var bad_span = String(
        "from std.collections import ImmSpan\n"
        "def mutate_with_span(mut xs: List[Int], s: ImmSpan[Int, _]):\n"
        "    xs.append(len(s))\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    mutate_with_span(xs, ImmSpan(xs))\n"
    )
    var r_sp = _check_src_full(bad_span, "m5b_mut_and_span.mojo")
    assert_equal(r_sp[0], 1)
    assert_true(_has_str(r_sp[3], "E-EXCLUSIVITY-ALIAS"))

    # Two `ImmSpan(xs)` arguments do NOT conflict!
    var good_spans = String(
        "from std.collections import ImmSpan\n"
        "def read_two_spans(a: ImmSpan[Int, _], b: ImmSpan[Int, _]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    _ = read_two_spans(ImmSpan(xs), ImmSpan(xs))\n"
    )
    var r_gsp = _check_src_full(good_spans, "m5b_two_imm_spans.mojo")
    assert_equal(r_gsp[0], 0)
    assert_equal(r_gsp[1], 0)

    # `MutSpan(xs)` + `ImmSpan(xs)` conflicts on embedded origin!
    var bad_mspan = String(
        "from std.collections import ImmSpan, MutSpan, Span\n"
        "def mix_spans(a: MutSpan[Int, _], b: ImmSpan[Int, _]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    _ = mix_spans(Span(xs), ImmSpan(xs))\n"
    )
    var r_msp = _check_src_full(bad_mspan, "m5b_mut_imm_spans.mojo")
    assert_equal(r_msp[0], 1)
    assert_true(_has_str(r_msp[3], "E-EXCLUSIVITY-ALIAS"))


# ============================================================================
# 3. Disjoint Sibling Fields (`R1`) vs Whole-Struct / Same-Field Aliasing
# ============================================================================


def test_m5b_exclusivity_disjoint_sibling_fields() raises:
    """Disjoint sibling fields `f(mut s.a, mut s.b)` succeed; same field `f(mut s.a, mut s.a)`
    and ancestor+field `f(mut s, s.a)` emit `E-EXCLUSIVITY-ALIAS`.
    """
    var good_sib = String(
        "struct Pair:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = List[Int]()\n"
        "        self.b = List[Int]()\n"
        "def mutate_both(mut x: List[Int], mut y: List[Int]):\n"
        "    x.append(1)\n"
        "    y.append(2)\n"
        "def main():\n"
        "    var p = Pair()\n"
        "    mutate_both(p.a, p.b)\n"
    )
    var r_ok = _check_src_full(good_sib, "m5b_sibling_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_same = String(
        "struct Pair:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = List[Int]()\n"
        "        self.b = List[Int]()\n"
        "def mutate_both(mut x: List[Int], mut y: List[Int]):\n"
        "    x.append(1)\n"
        "    y.append(2)\n"
        "def main():\n"
        "    var p = Pair()\n"
        "    mutate_both(p.a, p.a)\n"
    )
    var r_same = _check_src_full(bad_same, "m5b_same_field.mojo")
    assert_equal(r_same[0], 1)
    assert_true(_has_str(r_same[3], "E-EXCLUSIVITY-ALIAS"))

    var bad_anc = String(
        "struct Pair:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = List[Int]()\n"
        "        self.b = List[Int]()\n"
        "def take_whole_and_field(mut p: Pair, a: List[Int]):\n"
        "    p.b.append(len(a))\n"
        "def main():\n"
        "    var p = Pair()\n"
        "    take_whole_and_field(p, p.a)\n"
    )
    var r_anc = _check_src_full(bad_anc, "m5b_whole_and_field.mojo")
    assert_equal(r_anc[0], 1)
    assert_true(_has_str(r_anc[3], "E-EXCLUSIVITY-ALIAS"))


# ============================================================================
# 4. Direct Upward Tree Walk: `origin_field`, `interior_origin`, `origin_subtree`, `origin_union`
# ============================================================================


def test_m5b_exclusivity_upward_walk_interior_subtree_and_union() raises:
    """Direct `ExclusivityChecker` unit verification of `07` §3.2 upward walk rules.
    """
    var arena = OriginArena()
    var interner = StringInterner()
    var sym_a = interner.intern("a")
    var sym_b = interner.intern("b")
    var sym_x = interner.intern("x")
    var sym_elt = interner.intern("element")
    var sym_val = interner.intern("value")

    var c_mut = arena.intern_param_decl_ref(DeclId(1), OriginMutability.mut())
    var c_imm = arena.intern_mut_cast(c_mut, OriginMutability.imm())
    var c_a = arena.intern_field(c_mut, sym_a, DeclId(2))
    var c_b = arena.intern_field(c_mut, sym_b, DeclId(3))
    var c_b_imm = arena.intern_mut_cast(c_b, OriginMutability.imm())
    var c_a_x = arena.intern_field(c_a, sym_x, DeclId(4))
    var c_a_x_imm = arena.intern_mut_cast(c_a_x, OriginMutability.imm())
    var c_int_elt = arena.intern_interior(c_mut, sym_elt)
    var c_int_val = arena.intern_interior(c_mut, sym_val)
    var c_sub = arena.intern_subtree(c_mut)
    var c_a_sub = arena.intern_subtree(c_a)
    var c_b_sub = arena.intern_subtree(c_b)

    # Mut interior vs imm container: REJECTED (Mojo 1.3 / BG-R3-2 soundness:
    # `imm c` grants read access to all of `c`, including `c["element"]`, so
    # concurrent `mut c["element"]` must conflict while disjoint tags remain allowed).
    var chk1 = ExclusivityChecker()
    chk1.check_origin_access(arena, Optional[UInt32](0), c_imm)
    chk1.check_origin_access(arena, Optional[UInt32](1), c_int_elt)
    assert_equal(len(chk1.violations), 1)

    # Imm interior vs imm container: ALLOWED (read-only positive control).
    var c_int_elt_imm = arena.intern_mut_cast(c_int_elt, OriginMutability.imm())
    var chk1_imm = ExclusivityChecker()
    chk1_imm.check_origin_access(arena, Optional[UInt32](0), c_imm)
    chk1_imm.check_origin_access(arena, Optional[UInt32](1), c_int_elt_imm)
    assert_equal(len(chk1_imm.violations), 0)

    # Interior vs mut container: REJECTED!
    var chk2 = ExclusivityChecker()
    chk2.check_origin_access(arena, Optional[UInt32](0), c_mut)
    chk2.check_origin_access(arena, Optional[UInt32](1), c_int_elt)
    assert_equal(len(chk2.violations), 1)

    # Distinct interior tags `c["element"]` vs `c["value"]`: ALLOWED!
    var chk3 = ExclusivityChecker()
    chk3.check_origin_access(arena, Optional[UInt32](0), c_int_elt)
    chk3.check_origin_access(arena, Optional[UInt32](1), c_int_val)
    assert_equal(len(chk3.violations), 0)

    # `origin_subtree`: `g(mut c~, imm c.b)` REJECTED!
    var chk4 = ExclusivityChecker()
    chk4.check_origin_access(arena, Optional[UInt32](0), c_sub)
    chk4.check_origin_access(arena, Optional[UInt32](1), c_b_imm)
    assert_equal(len(chk4.violations), 1)

    # `origin_subtree`: `g(mut c.a~, imm c.a.x)` REJECTED!
    var chk5 = ExclusivityChecker()
    chk5.check_origin_access(arena, Optional[UInt32](0), c_a_sub)
    chk5.check_origin_access(arena, Optional[UInt32](1), c_a_x_imm)
    assert_equal(len(chk5.violations), 1)

    # `origin_subtree`: `g(mut c.a~, imm c.b)` ALLOWED (disjoint sibling outside `c.a~`)!
    var chk6 = ExclusivityChecker()
    chk6.check_origin_access(arena, Optional[UInt32](0), c_a_sub)
    chk6.check_origin_access(arena, Optional[UInt32](1), c_b_imm)
    assert_equal(len(chk6.violations), 0)

    # `origin_subtree`: `g(mut c.a~, mut c.b~)` ALLOWED!
    var chk7 = ExclusivityChecker()
    chk7.check_origin_access(arena, Optional[UInt32](0), c_a_sub)
    chk7.check_origin_access(arena, Optional[UInt32](1), c_b_sub)
    assert_equal(len(chk7.violations), 0)

    # `origin_union`: distributes over members
    var d_mut = arena.intern_param_decl_ref(DeclId(5), OriginMutability.mut())
    var e_mut = arena.intern_param_decl_ref(DeclId(6), OriginMutability.mut())
    var u_ops: List[OriginId] = [c_mut, d_mut]
    var u_cd = arena.intern_union_typed(u_ops, OriginMutability.mut())
    var chk8 = ExclusivityChecker()
    chk8.check_origin_access(arena, Optional[UInt32](0), u_cd)
    chk8.check_origin_access(
        arena,
        Optional[UInt32](1),
        arena.intern_mut_cast(d_mut, OriginMutability.imm()),
    )
    assert_equal(len(chk8.violations), 1)

    var chk9 = ExclusivityChecker()
    chk9.check_origin_access(arena, Optional[UInt32](0), u_cd)
    chk9.check_origin_access(arena, Optional[UInt32](1), e_mut)
    assert_equal(len(chk9.violations), 0)

    # `untracked_origin` skipped in O(1)
    var ut = arena.intern_untracked_origin(OriginMutability.mut())
    var chk10 = ExclusivityChecker()
    chk10.check_origin_access(arena, Optional[UInt32](0), ut)
    chk10.check_origin_access(arena, Optional[UInt32](1), ut)
    assert_equal(len(chk10.violations), 0)


# ============================================================================
# 5. `MOCO-3241` Closure Capture Precision & Closure Origin Promotion (`mut -> imm`)
# ============================================================================


def test_m5b_exclusivity_moco_3241_closure_captures() raises:
    """`MOCO-3241`: captures within the same closure never self-conflict, explicit
    args aliasing a capture conflict, and `has_any_origin_access` escalates ONLY
    on genuine `any_origin`.
    """
    var arena = OriginArena()
    var x_mut = arena.intern_param_decl_ref(DeclId(10), OriginMutability.mut())
    var x_imm = arena.intern_mut_cast(x_mut, OriginMutability.imm())
    var y_mut = arena.intern_param_decl_ref(DeclId(11), OriginMutability.mut())

    # Capture set containing `mut x` and `imm x` inside the SAME closure: 0 self-conflicts, no AnyOrigin escalation!
    var caps_same: List[OriginId] = [x_mut, x_imm]
    var cap_span = arena.intern_origin_set(caps_same)
    var chk1 = ExclusivityChecker()
    chk1.check_capture_origins(arena, cap_span)
    assert_equal(len(chk1.violations), 0)
    assert_false(chk1.has_any_origin_access)

    # Explicit arg aliasing capture `x`: VIOLATION (`prev_arg_idx = None`, `cur_arg_idx = Some(0)`)!
    chk1.check_origin_access(arena, Optional[UInt32](0), x_imm)
    assert_equal(len(chk1.violations), 1)
    assert_false(chk1.violations[0].prev_arg_idx.__bool__())
    assert_true(chk1.violations[0].cur_arg_idx == Optional[UInt32](0))

    # Disjoint explicit arg `y`: ALLOWED!
    var chk2 = ExclusivityChecker()
    chk2.check_capture_origins(arena, cap_span)
    chk2.check_origin_access(arena, Optional[UInt32](0), y_mut)
    assert_equal(len(chk2.violations), 0)

    # Genuine `any_origin` capture sets `has_any_origin_access = True`
    var any_o = arena.intern_any_origin(OriginMutability.mut())
    var caps_any: List[OriginId] = [any_o]
    var any_span = arena.intern_origin_set(caps_any)
    var chk3 = ExclusivityChecker()
    chk3.check_capture_origins(arena, any_span)
    assert_true(chk3.has_any_origin_access)

    # End-to-end Mojo source: closure mutating captured `x` called with `x` -> `E-EXCLUSIVITY-ALIAS`!
    var bad_cap = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    def mutate_cap(other: List[Int]) {mut xs}:\n"
        "        xs.append(len(other))\n"
        "    mutate_cap(xs)\n"
    )
    var r_bc = _check_src_full(bad_cap, "m5b_cap_alias.mojo")
    assert_equal(r_bc[0], 1)
    assert_true(_has_str(r_bc[3], "E-EXCLUSIVITY-ALIAS"))
    assert_true(_has_substr(r_bc[4], "captured mutably by closure"))

    # End-to-end Mojo source: closure capturing `{mut xs}` that ONLY READS `xs`
    # gets promoted `mut -> imm`, so `read_cap(xs)` with `imm` arg SUCCEEDS!
    var good_promo = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    def read_cap(other: List[Int]) {mut xs} -> Int:\n"
        "        return len(xs) + len(other)\n"
        "    _ = read_cap(xs)\n"
    )
    var r_gp = _check_src_full(good_promo, "m5b_cap_promo.mojo")
    assert_equal(r_gp[0], 0)
    assert_equal(r_gp[1], 0)


# ============================================================================
# 6. `MOCO-5418` Variadic Packs & Per-Index Projections (`p[0]` vs `p[1]` vs `*p`)
# ============================================================================


def test_m5b_exclusivity_moco_5418_variadic_packs_and_per_index() raises:
    """Locally constructed `mut *Int` pack rejects `f(x, x)` and accepts `f(x, y)`;
    per-index variadic pack projections `p[0]` vs `p[1]` are disjoint while
    `p[0]` vs `p[0]` and `p[0]` vs `*p` conflict cleanly.
    """
    var good_vp = String(
        "def bump_all(mut *args: Int):\n"
        "    pass\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    bump_all(x, y)\n"
    )
    var r_gvp = _check_src_full(good_vp, "m5b_vp_ok.mojo")
    assert_equal(r_gvp[0], 0)
    assert_equal(r_gvp[1], 0)

    var bad_vp = String(
        "def bump_all(mut *args: Int):\n"
        "    pass\n"
        "def main():\n"
        "    var x = 1\n"
        "    bump_all(x, x)\n"
    )
    var r_bvp = _check_src_full(bad_vp, "m5b_vp_alias.mojo")
    assert_equal(r_bvp[0], 1)
    assert_true(_has_str(r_bvp[3], "E-EXCLUSIVITY-ALIAS"))

    # Direct `ExclusivityChecker` + `variadic_pack_element_origin` per-index disjointness
    var arena = OriginArena()
    var exprs = ParamExprStore()
    var types = TypeArena()
    var traits = TraitRefArena()
    var eval_ctx = EvalContext()
    var pack_o = arena.intern_param_decl_ref(DeclId(20), OriginMutability.mut())
    var p0 = variadic_pack_element_origin(
        arena, exprs, types, pack_o, UInt32(0), OriginMutability.mut()
    )
    var p1 = variadic_pack_element_origin(
        arena, exprs, types, pack_o, UInt32(1), OriginMutability.mut()
    )

    # `p[0]` vs `p[1]` -> DISJOINT (0 violations!)
    var chk_disj = ExclusivityChecker()
    chk_disj.check_origin_access_ctx(
        arena, exprs, types, traits, eval_ctx, Optional[UInt32](0), p0
    )
    chk_disj.check_origin_access_ctx(
        arena, exprs, types, traits, eval_ctx, Optional[UInt32](1), p1
    )
    assert_equal(len(chk_disj.violations), 0)

    # `p[0]` vs `p[0]` -> VIOLATION!
    var chk_same = ExclusivityChecker()
    chk_same.check_origin_access_ctx(
        arena, exprs, types, traits, eval_ctx, Optional[UInt32](0), p0
    )
    chk_same.check_origin_access_ctx(
        arena, exprs, types, traits, eval_ctx, Optional[UInt32](1), p0
    )
    assert_equal(len(chk_same.violations), 1)

    # `p[0]` vs `*p` (`is_ref_pack=True`, `pack_mut`) -> VIOLATION!
    var chk_unpack = ExclusivityChecker()
    var elem_p0 = CallArgSpec(
        UInt32(0),
        "a",
        LoweredArgConvention.mut_mem,
        False,
        False,
        False,
        False,
        Optional[OriginId](p0),
        List[OriginId](),
        List[CallArgElement](),
    )
    var elem_star = CallArgSpec(
        UInt32(1),
        "rest",
        LoweredArgConvention.pack_mut,
        False,
        False,
        True,
        False,
        Optional[OriginId](pack_o),
        List[OriginId](),
        List[CallArgElement](),
    )
    chk_unpack.check_argument(arena, elem_p0)
    chk_unpack.check_argument(arena, elem_star)
    assert_equal(len(chk_unpack.violations), 1)


# ============================================================================
# 7. `@__unsafe_nested_origins_read_only` (`R14`) & Self-Method / Operator Exclusivity
# ============================================================================


def test_m5b_exclusivity_nested_origins_read_only_and_operators() raises:
    """`@__unsafe_nested_origins_read_only` forces embedded/ref/capture origins to `imm`
    while keeping top-level `mut` arguments checked; method & binary operator exclusivity
    checks `self` as `arg_idx = 0`.
    """
    # Direct checker with `nested_origins_read_only=True`: embedded `Span(xs)` narrowed to `imm`,
    # while two top-level `mut` args STILL conflict!
    var arena = OriginArena()
    var x_mut = arena.intern_param_decl_ref(DeclId(30), OriginMutability.mut())
    var emb_list: List[OriginId] = [x_mut]
    var arg_sp = CallArgSpec(
        UInt32(0),
        "s1",
        LoweredArgConvention.imm_reg,
        False,
        False,
        False,
        True,
        None,
        emb_list.copy(),
        List[CallArgElement](),
    )
    var arg_sp2 = CallArgSpec(
        UInt32(1),
        "s2",
        LoweredArgConvention.imm_reg,
        False,
        False,
        False,
        True,
        None,
        emb_list.copy(),
        List[CallArgElement](),
    )
    var chk_ro = ExclusivityChecker(nested_origins_read_only=True)
    chk_ro.check_argument(arena, arg_sp)
    chk_ro.check_argument(arena, arg_sp2)
    assert_equal(len(chk_ro.violations), 0)

    # Top-level `mut` + `mut` STILL conflicts under `nested_origins_read_only=True`!
    var chk_ro_mm = ExclusivityChecker(nested_origins_read_only=True)
    var a0 = CallArgSpec(
        UInt32(0),
        "a",
        LoweredArgConvention.mut_mem,
        False,
        False,
        False,
        False,
        Optional[OriginId](x_mut),
        List[OriginId](),
        List[CallArgElement](),
    )
    var a1 = CallArgSpec(
        UInt32(1),
        "b",
        LoweredArgConvention.mut_mem,
        False,
        False,
        False,
        False,
        Optional[OriginId](x_mut),
        List[OriginId](),
        List[CallArgElement](),
    )
    chk_ro_mm.check_argument(arena, a0)
    chk_ro_mm.check_argument(arena, a1)
    assert_equal(len(chk_ro_mm.violations), 1)

    # End-to-end `@__unsafe_nested_origins_read_only` on `.mojo` function
    var good_nro = String(
        "from std.collections import MutSpan, Span\n"
        "@__unsafe_nested_origins_read_only\n"
        "def read_both(a: MutSpan[Int, _], b: MutSpan[Int, _]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    _ = read_both(Span(xs), Span(xs))\n"
    )
    var r_nro = _check_src_full(good_nro, "m5b_nro_ok.mojo")
    assert_equal(r_nro[0], 0)
    assert_equal(r_nro[1], 0)

    # Self-method & binary operator exclusivity (`p1 & p1` fails, `p1 & p2` succeeds)
    var op_neg = String(
        "struct Pipe:\n"
        "    var n: Int\n"
        "    def __init__(out self, n: Int):\n"
        "        self.n = n\n"
        "    def __and__(mut self, mut other: Self) -> Int:\n"
        "        self.n += 1\n"
        "        other.n += 1\n"
        "        return self.n + other.n\n"
        "def main():\n"
        "    var p1 = Pipe(1)\n"
        "    _ = p1 & p1\n"
    )
    var r_opn = _check_src_full(op_neg, "m5b_op_alias.mojo")
    assert_equal(r_opn[0], 1)
    assert_true(_has_str(r_opn[3], "E-EXCLUSIVITY-ALIAS"))
    assert_true(_has_substr(r_opn[4], "'self'"))
    assert_true(_has_substr(r_opn[4], "'other'"))

    var op_pos = String(
        "struct Pipe:\n"
        "    var n: Int\n"
        "    def __init__(out self, n: Int):\n"
        "        self.n = n\n"
        "    def __and__(mut self, mut other: Self) -> Int:\n"
        "        self.n += 1\n"
        "        other.n += 1\n"
        "        return self.n + other.n\n"
        "def main():\n"
        "    var p1 = Pipe(1)\n"
        "    var p2 = Pipe(2)\n"
        "    _ = p1 & p2\n"
    )
    var r_opp = _check_src_full(op_pos, "m5b_op_ok.mojo")
    assert_equal(r_opp[0], 0)
    assert_equal(r_opp[1], 0)


# ============================================================================
# 8. `InteriorEntry` 3-State Lattice & Dominance Merge (`07` §4.1)
# ============================================================================


def test_m5b_interior_lattice_merge() raises:
    """Verifies exact `InteriorEntry` 3-state lattice merges (`NeverInit`, `Valid`, `Invalidated`).
    """
    var cfg = SemanticCFG()
    var b0 = cfg.alloc_block()
    var b1 = cfg.alloc_block()
    var b2 = cfg.alloc_block()
    var b3 = cfg.alloc_block()
    cfg.entry = b0
    var op0 = cfg.append_op(b0, _make_noop(b0))
    var op1 = cfg.append_op(b1, _make_noop(b1))
    var op2 = cfg.append_op(b2, _make_noop(b2))
    cfg.terminate(b0, CfgTerminator.cond_branch(ExprId.INVALID, b1, b2))
    cfg.terminate(b1, CfgTerminator.fallthrough(b3))
    cfg.terminate(b2, CfgTerminator.fallthrough(b3))
    cfg.terminate(b3, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    compute_reachability_and_domtree(cfg)

    var never = InteriorEntry.NEVER_INIT
    var v1 = InteriorEntry(True, op1)
    var v2 = InteriorEntry(True, op2)
    var inv1 = InteriorEntry(False, op1)
    var inv2 = InteriorEntry(False, op2)

    # NeverInit dominates Valid; NeverInit + Invalidated keeps Invalidated(op) per CheckLifetimes.cpp:1733-1746
    assert_true(InteriorEntry.merge_in_cfg(never, v1, cfg).is_never_init())
    assert_true(InteriorEntry.merge_in_cfg(v1, never, cfg).is_never_init())
    var m_ni = InteriorEntry.merge_in_cfg(never, inv1, cfg)
    assert_true(m_ni.is_invalidated())
    assert_equal(m_ni.op, op1)

    # Invalidated overrides Valid
    var m_iv = InteriorEntry.merge_in_cfg(v1, inv2, cfg)
    assert_true(m_iv.is_invalidated())
    assert_equal(m_iv.op, op2)
    var m_vi = InteriorEntry.merge_in_cfg(inv1, v2, cfg)
    assert_true(m_vi.is_invalidated())
    assert_equal(m_vi.op, op1)

    # Valid + Valid -> Valid(common_dom(op1, op2) == op0)
    var m_vv = InteriorEntry.merge_in_cfg(v1, v2, cfg)
    assert_true(m_vv.is_valid)
    assert_equal(m_vv.op, op0)

    # Invalidated + Invalidated -> Invalidated (preserves lhs op per CheckLifetimes.cpp:1745)
    var m_ii = InteriorEntry.merge_in_cfg(inv1, inv2, cfg)
    assert_true(m_ii.is_invalidated())
    assert_equal(m_ii.op, op1)


# ============================================================================
# 9. `InteriorOriginTracker`: Invalidation, Re-Definition Dominance Trap & Diamond CFG
# ============================================================================


def test_m5b_interior_invalidation_and_redef_dominance_trap() raises:
    """Basic invalidation (`origin was invalidated here`), re-definition dominance
    trap (`origin was defined here, after the reference was formed`), valid control
    with two sibling refs, and diamond branch invalidation.
    """
    # 1. Direct invalidation on `List.append`
    var bad_inv = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(10)\n"
        "    ref r = xs[0]\n"
        "    xs.append(20)\n"
        "    _ = r\n"
    )
    var r_inv = _check_src_full(bad_inv, "m5b_int_inv.mojo")
    assert_equal(r_inv[0], 1)
    assert_true(_has_str(r_inv[3], "E-INTERIOR-INVALIDATED"))
    assert_true(_has_substr(r_inv[5], "origin was invalidated here"))

    # 2. Re-definition dominance trap (`07` §4.2):
    # `ref r1 = xs[0]; xs.append(20); ref r2 = xs[1]; _ = r1` -> INVALID!
    var bad_redef = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(10)\n"
        "    ref r1 = xs[0]\n"
        "    xs.append(20)\n"
        "    ref r2 = xs[1]\n"
        "    _ = r2\n"
        "    _ = r1\n"
    )
    var r_rd = _check_src_full(bad_redef, "m5b_int_redef_trap.mojo")
    assert_equal(r_rd[0], 1)
    assert_true(_has_str(r_rd[3], "E-INTERIOR-INVALIDATED"))
    assert_true(
        _has_substr(
            r_rd[5], "origin was defined here, after the reference was formed"
        )
    )

    # 3. Valid control: two refs with NO intervening mutation -> 0 errors!
    var good_two_refs = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(10)\n"
        "    xs.append(20)\n"
        "    ref r1 = xs[0]\n"
        "    ref r2 = xs[1]\n"
        "    _ = r1 + r2\n"
    )
    var r_ok = _check_src_full(good_two_refs, "m5b_int_two_refs_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    # 4. Diamond CFG branch invalidation: mutated on one arm -> invalid after merge!
    var bad_diamond = String(
        "def test_diamond(cond: Bool):\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    if cond:\n"
        "        xs.append(2)\n"
        "    _ = r\n"
    )
    var r_dm = _check_src_full(bad_diamond, "m5b_int_diamond.mojo")
    assert_equal(r_dm[0], 1)
    assert_true(_has_str(r_dm[3], "E-INTERIOR-INVALIDATED"))


# ============================================================================
# 10. Non-Literal Parametric Interior Tag (`E-INTERIOR-NON-LITERAL-TAG`)
# ============================================================================


def test_m5b_interior_non_literal_tag() raises:
    """Parametric (non-literal) interior tag emits `E-INTERIOR-NON-LITERAL-TAG` when used.
    """
    var bad_tag = String(
        "struct Box:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def get_tagged[tag: StaticString](\n"
        "        ref self\n"
        "    ) -> ref[origin_of(self)._get_owned_interior[tag]] Int:\n"
        "        return self.x\n"
        "def use_parametric[tag: StaticString](b: Box) -> Int:\n"
        "    ref r = b.get_tagged[tag]()\n"
        "    return r\n"
    )
    var r_tag = _check_src_full(bad_tag, "m5b_int_non_lit_tag.mojo")
    assert_equal(r_tag[0], 1)
    assert_true(_has_str(r_tag[3], "E-INTERIOR-NON-LITERAL-TAG"))
    assert_true(
        _has_substr(
            r_tag[4],
            (
                "interior origin name must be a string literal, it cannot be"
                " parametric when used"
            ),
        )
    )


# ============================================================================
# 11. `OriginSubtree` Self-Invalidation & Rule 2 Boundary (`07` §4.1)
# ============================================================================


def test_m5b_interior_origin_subtree_self_invalidation() raises:
    """`OriginSubtree` self-invalidation (`r += 1; r += 2`) allows the first mutation
    (Step 1 Check-Use before Step 2 Invalidate) and rejects the second, noting the first!
    Also verifies Rule 2 stops strictly at `interior_origin` (mutating `a.list[]` does
    NOT invalidate `a.list~`, while mutating `a.list.other` DOES invalidate `a.list~`).
    """
    var bad_self_inv = String(
        "struct Holder:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def get_sub(ref self) -> ref[origin_of(self)._subtree] Int:\n"
        "        return self.x\n"
        "def main():\n"
        "    var h = Holder(1)\n"
        "    ref r = h.get_sub()\n"
        "    r += 1\n"
        "    r += 2\n"
    )
    var r_si = _check_src_full(bad_self_inv, "m5b_subtree_self_inv.mojo")
    assert_equal(r_si[0], 1)
    assert_true(_has_str(r_si[3], "E-INTERIOR-INVALIDATED"))
    assert_true(_has_substr(r_si[5], "origin was invalidated here"))

    # Single mutation `r += 1` (dead afterwards): VALID!
    var good_single = String(
        "struct Holder:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def get_sub(ref self) -> ref[origin_of(self)._subtree] Int:\n"
        "        return self.x\n"
        "def main():\n"
        "    var h = Holder(1)\n"
        "    ref r = h.get_sub()\n"
        "    r += 1\n"
    )
    var r_gs = _check_src_full(good_single, "m5b_subtree_single_ok.mojo")
    assert_equal(r_gs[0], 0)
    assert_equal(r_gs[1], 0)

    # Direct `InteriorOriginTracker` Rule 2 boundary check (`07` §4.1):
    # `a.list~` (`a.list["<magic>"]`) is invalidated by `a.list.other` (field under subtree),
    # NOT by `a.list["element"]` (Rule 2 stops strictly at `interior_origin`!).
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var sym_list = dm.arenas.interner.intern("list")
    var sym_other = dm.arenas.interner.intern("other")
    var sym_elt = dm.arenas.interner.intern("element")
    var a_o = dm.arenas.origins.intern_param_decl_ref(
        DeclId(1), OriginMutability.mut()
    )
    var a_list = dm.arenas.origins.intern_field(a_o, sym_list, DeclId(2))
    var a_list_sub = dm.arenas.origins.intern_subtree(a_list)
    var a_list_other = dm.arenas.origins.intern_field(
        a_list, sym_other, DeclId(3)
    )
    var a_list_elt = dm.arenas.origins.intern_interior(a_list, sym_elt)

    var cfg_r2 = SemanticCFG()
    cfg_r2.file_id = FileId(0)
    var rb0 = cfg_r2.alloc_block()
    cfg_r2.entry = rb0
    cfg_r2.values.append(
        CfgValueMeta(
            CfgValueId(0),
            DeclId(10),
            sym_list,
            TypeId.INVALID,
            a_list_sub,
            ArgConvention.owned_var,
            False,
            False,
            False,
            False,
            False,
            FileSpan.INVALID,
        )
    )
    cfg_r2.values.append(
        CfgValueMeta(
            CfgValueId(1),
            DeclId(11),
            sym_other,
            TypeId.INVALID,
            a_list_other,
            ArgConvention.owned_var,
            False,
            False,
            False,
            False,
            False,
            FileSpan.INVALID,
        )
    )
    cfg_r2.values.append(
        CfgValueMeta(
            CfgValueId(2),
            DeclId(12),
            sym_elt,
            TypeId.INVALID,
            a_list_elt,
            ArgConvention.owned_var,
            False,
            False,
            False,
            False,
            False,
            FileSpan.INVALID,
        )
    )
    cfg_r2.terminate(rb0, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    compute_reachability_and_domtree(cfg_r2)

    var p3_empty = Phase3Summary()
    var r2_sealed = Phase5SealedData()
    var r2_origins = dm.arenas.origins.clone()
    var tracker = InteriorOriginTracker()
    tracker.prescan_cfg(cfg_r2, dm, r2_sealed, r2_origins, p3_empty)

    var sub_canon = canonical_origin_key(
        dm.arenas.origins,
        dm.arenas.origins.intern_interior(
            a_list, dm.arenas.origins.subtree_magic_sym()
        ),
    )
    var sub_id_opt = tracker.interior_to_idx.find(sub_canon)
    assert_true(sub_id_opt.__bool__())
    var sub_id = sub_id_opt.value()

    # `a.list.other` MUST invalidate `a.list~` (Rule 2)!
    var other_key = canonical_origin_key(dm.arenas.origins, a_list_other)
    var other_inv = tracker.invalidation_map.find(other_key)
    assert_true(other_inv.__bool__())
    var found_sub_in_other = False
    for ii in range(len(other_inv.value())):
        if other_inv.value()[ii] == sub_id:
            found_sub_in_other = True
    assert_true(found_sub_in_other)

    # `a.list["element"]` MUST NOT invalidate `a.list~` (Rule 2 stops strictly at `interior_origin`!)
    var elt_key = canonical_origin_key(dm.arenas.origins, a_list_elt)
    var found_sub_in_elt = False
    if case .some(elt_inv) = tracker.invalidation_map.find(elt_key):
        for ii in range(len(elt_inv)):
            if elt_inv[ii] == sub_id:
                found_sub_in_elt = True
    assert_false(found_sub_in_elt)

    # Direct `E-INTERIOR-NEVER-INIT` check on a synthetic CFG reading `a.list["element"]` before def
    var cfg_ni = SemanticCFG()
    cfg_ni.file_id = FileId(0)
    var nb0 = cfg_ni.alloc_block()
    cfg_ni.entry = nb0
    _ = cfg_ni.append_op(
        nb0,
        CfgOp(
            CfgOpId.INVALID,
            nb0,
            CfgOpKind.read_place,
            StmtId.INVALID,
            ExprId.INVALID,
            DeclId(12),
            ExprId.INVALID,
            ExprId.INVALID,
            TypeId.INVALID,
            a_list_elt,
            False,
            False,
            False,
            FileSpan.INVALID,
        ),
    )
    cfg_ni.terminate(nb0, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    compute_reachability_and_domtree(cfg_ni)
    var ni_sealed = Phase5SealedData()
    var ni_scratch = Phase5Scratch(dm)
    var ni_res = check_cfg_interior_origins(
        cfg_ni, dm, ni_sealed, ni_scratch, dm_diag, p3_empty
    )
    assert_true(ni_res.diagnostics_emitted >= 1)
    var saw_ni_code = False
    for di in range(len(dm_diag.records)):
        if dm_diag.records[di].code == "E-INTERIOR-NEVER-INIT":
            saw_ni_code = True
    assert_true(saw_ni_code)


# ============================================================================
# 12. `R1` Sibling Fields, `R2` Dead Interior Ref & `R14` `@__unsafe_nested_origins_read_only`
# ============================================================================


def test_m5b_interior_r1_r2_r14_zero_false_positives() raises:
    """Verifies `R1` sibling field mutation precision, `R2` dead interior ref,
    and `R14` `@__unsafe_nested_origins_read_only` non-invalidation.
    """
    # R1: Mutating sibling field `self.b` while holding interior ref into `self.a` -> VALID!
    var r1_src = String(
        "struct Pools:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = List[Int]()\n"
        "        self.b = List[Int]()\n"
        "    def update(mut self) -> Int:\n"
        "        self.a.append(10)\n"
        "        ref r = self.a[0]\n"
        "        self.b.append(99)\n"
        "        return r\n"
        "def main():\n"
        "    var p = Pools()\n"
        "    _ = p.update()\n"
    )
    var r1 = _check_src_full(r1_src, "m5b_r1_sibling.mojo")
    assert_equal(r1[0], 0)
    assert_equal(r1[1], 0)

    # R2: Dead interior ref (`r` is not used after `xs.append(4)`) -> VALID!
    var r2_src = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    var copy_v = r\n"
        "    xs.append(copy_v + 1)\n"
    )
    var r2 = _check_src_full(r2_src, "m5b_r2_dead_ref.mojo")
    assert_equal(r2[0], 0)
    assert_equal(r2[1], 0)

    # R14: `@__unsafe_nested_origins_read_only` call passing `Span(xs)` does NOT invalidate `ref r = xs[0]`!
    var r14_src = String(
        "from std.collections import MutSpan, Span\n"
        "@__unsafe_nested_origins_read_only\n"
        "def peek_span(s: MutSpan[Int, _]) -> Int:\n"
        "    return len(s)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(7)\n"
        "    ref r = xs[0]\n"
        "    var n = peek_span(Span(xs))\n"
        "    _ = r + n\n"
    )
    var r14 = _check_src_full(r14_src, "m5b_r14_nro_interior.mojo")
    assert_equal(r14[0], 0)
    assert_equal(r14[1], 0)


# ============================================================================
# 13. `E-CLOSURE-INTERIOR-ALIAS` & Conservative `#lit.any.origin` `extra_origin_uses`
# ============================================================================


def test_m5b_closure_interior_alias_and_any_origin_extension() raises:
    """Capturing both container `xs` (mutated) and interior ref `r = xs[0]` in a
    closure emits `E-CLOSURE-INTERIOR-ALIAS`; operations touching `AnyOrigin`
    populate `Phase5Summary.extra_origin_uses` for M5c ASAP destruction.
    """
    # 1. `E-CLOSURE-INTERIOR-ALIAS` (`ClosureEmitter.cpp:1401-1408`):
    # Deriving an interior origin from captured `xs` while interior ref `r = xs[0]` is also captured!
    var bad_cl_alias = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    def bad_derive() {imm xs, imm r} -> Int:\n"
        "        return xs[0] + r\n"
        "    _ = bad_derive()\n"
    )
    var r_cla = _check_src_full(bad_cl_alias, "m5b_closure_int_alias.mojo")
    assert_equal(r_cla[0], 1)
    assert_true(_has_str(r_cla[3], "E-CLOSURE-INTERIOR-ALIAS"))
    assert_true(
        _has_substr(
            r_cla[4],
            "cannot derive an interior origin from a captured container",
        )
    )

    # 2. Mutating captured container `xs` inside closure invalidates captured interior ref `r`!
    var bad_cl_mut = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    def bad_mut() {mut xs, imm r}:\n"
        "        xs.append(2)\n"
        "        _ = r\n"
        "    bad_mut()\n"
    )
    var r_clm = _check_src_full(bad_cl_mut, "m5b_closure_int_mut.mojo")
    assert_equal(r_clm[0], 1)
    assert_true(_has_str(r_clm[3], "E-INTERIOR-INVALIDATED"))

    # Read-only closure capturing both `xs` and `r = xs[0]` -> 0 errors!
    var good_cl = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    def ok() {imm xs, imm r} -> Int:\n"
        "        return len(xs) + r\n"
        "    _ = ok()\n"
    )
    var r_gcl = _check_src_full(good_cl, "m5b_closure_int_ok.mojo")
    assert_equal(r_gcl[0], 0)
    assert_equal(r_gcl[1], 0)

    # Conservative `AnyOrigin` extension (`07` §4.4 #2):
    # 1. End-to-end Mojo source using `Pointer[Int, MutAnyOrigin]` compiles cleanly
    var any_src = String(
        "def touch_any(p: Pointer[Int, MutAnyOrigin]):\n"
        "    pass\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(5)\n"
        "    var p = xs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()\n"
        "    touch_any(p)\n"
    )
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/m5b_any_origin_ext.mojo")]
    var srcs: List[String] = [any_src^]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    assert_equal(res.exit_code, 0)
    assert_equal(res.error_count, 0)

    # 2. Direct `check_cfg_interior_origins` verification that an op touching `AnyOrigin`
    #    records every dominating live local value in `InteriorCheckResult.extra_origin_uses`!
    var dm_a = DeclMaterializer()
    var dm_a_diag = DiagnosticEngine()
    var sym_xs = dm_a.arenas.interner.intern("xs")
    var xs_o = dm_a.arenas.origins.intern_param_decl_ref(
        DeclId(50), OriginMutability.mut()
    )
    var any_o = dm_a.arenas.origins.intern_any_origin(OriginMutability.mut())
    var cfg_a = SemanticCFG()
    cfg_a.file_id = FileId(0)
    var ab0 = cfg_a.alloc_block()
    cfg_a.entry = ab0
    cfg_a.values.append(
        CfgValueMeta(
            CfgValueId(0),
            DeclId(50),
            sym_xs,
            TypeId.INVALID,
            xs_o,
            ArgConvention.owned_var,
            False,
            False,
            False,
            False,
            False,
            FileSpan.INVALID,
        )
    )
    _ = cfg_a.append_op(
        ab0,
        CfgOp(
            CfgOpId.INVALID,
            ab0,
            CfgOpKind.var_decl,
            StmtId.INVALID,
            ExprId.INVALID,
            DeclId(50),
            ExprId.INVALID,
            ExprId.INVALID,
            TypeId.INVALID,
            xs_o,
            False,
            False,
            False,
            FileSpan.INVALID,
        ),
    )
    var any_op = cfg_a.append_op(
        ab0,
        CfgOp(
            CfgOpId.INVALID,
            ab0,
            CfgOpKind.call,
            StmtId.INVALID,
            ExprId.INVALID,
            DeclId.INVALID,
            ExprId.INVALID,
            ExprId.INVALID,
            TypeId.INVALID,
            any_o,
            False,
            False,
            False,
            FileSpan.INVALID,
        ),
    )
    cfg_a.terminate(ab0, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    compute_reachability_and_domtree(cfg_a)
    var p3_a = Phase3Summary()
    var a_sealed = Phase5SealedData()
    var a_scratch = Phase5Scratch(dm_a)
    var a_res = check_cfg_interior_origins(
        cfg_a, dm_a, a_sealed, a_scratch, dm_a_diag, p3_a
    )
    assert_true(any_op in a_res.extra_origin_uses)
    var ext_vals = a_res.extra_origin_uses.find(any_op)
    assert_true(ext_vals.__bool__())
    assert_equal(len(ext_vals.value()), 1)
    assert_equal(ext_vals.value()[0], CfgValueId(0))


# ============================================================================
# 13. M5b Round-2 Remediation Regression Tests (Items 1-11)
# ============================================================================


def test_m5b_r2_for_variadic_paths_no_never_init() raises:
    """Item 1 (Reviewer #1): `for p in *paths:` binds `p` at loop-body entry
    without false-positive `E-INTERIOR-NEVER-INIT`.
    """
    var src = String(
        "def f(*paths: String) -> Int:\n"
        "    var n = 0\n"
        "    for p in paths:\n"
        "        n += p.byte_length()\n"
        "    return n\n"
        "def main():\n"
        '    _ = f("a", "b")\n'
    )
    var r = _check_src_full(src, "m5b_r2_for_paths.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)


def test_m5b_r2_interior_merge_commutativity_and_diamond_redef() raises:
    """Item 2 (BG-1 + Reviewer #3): commutative `InteriorEntry.merge` across all
    9 lattice pairs, shorter-lifetime `merge_in_cfg`, and diamond `if` + `try/except`
    invalidation-and-redef traps while preserving valid non-invalidated branches.
    """
    # 1. All 9 pairs of `InteriorEntry.merge` are commutative (is_valid + op)
    var op1 = CfgOpId(1)
    var op2 = CfgOpId(2)
    var states: List[InteriorEntry] = [
        InteriorEntry.NEVER_INIT,
        InteriorEntry(False, op1),
        InteriorEntry(True, op1),
    ]

    def _pick_min(a: CfgOpId, b: CfgOpId) -> CfgOpId:
        return a if a.raw <= b.raw else b

    for i in range(len(states)):
        for j in range(len(states)):
            var lr = InteriorEntry.merge(states[i], states[j], _pick_min)
            var rl = InteriorEntry.merge(states[j], states[i], _pick_min)
            assert_equal(lr.is_valid, rl.is_valid)
            assert_equal(lr.is_never_init(), rl.is_never_init())
            assert_equal(lr.is_invalidated(), rl.is_invalidated())

    # 2. `merge_in_cfg` with `merge_bb` picks later / shorter-lifetime point
    var cfg = SemanticCFG()
    var b0 = cfg.alloc_block()
    var b1 = cfg.alloc_block()
    var b2 = cfg.alloc_block()
    cfg.entry = b0
    var o0 = cfg.append_op(b0, _make_noop(b0))
    var o1 = cfg.append_op(b1, _make_noop(b1))
    cfg.terminate(b0, CfgTerminator.cond_branch(ExprId.INVALID, b1, b2))
    cfg.terminate(b1, CfgTerminator.fallthrough(b2))
    cfg.terminate(b2, CfgTerminator.ret(ExprId.INVALID, FileSpan.INVALID))
    compute_reachability_and_domtree(cfg)
    var m01 = InteriorEntry.merge_in_cfg(
        InteriorEntry(True, o0), InteriorEntry(True, o1), cfg, b2
    )
    var m10 = InteriorEntry.merge_in_cfg(
        InteriorEntry(True, o1), InteriorEntry(True, o0), cfg, b2
    )
    assert_true(m01.is_valid)
    assert_equal(m01.op, m10.op)
    assert_true(m01.op != o0)
    _ = op2

    # 3. `in07` diamond `if` invalidation + redef trap rejects
    var in07 = String(
        "def main(cond: Bool):\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r1 = xs[0]\n"
        "    if cond:\n"
        "        xs.append(2)\n"
        "        ref r2 = xs[1]\n"
        "        _ = r2\n"
        "    _ = r1\n"
    )
    var r_in07 = _check_src_full(in07, "m5b_r2_in07.mojo")
    assert_equal(r_in07[0], 1)
    assert_true(_has_str(r_in07[3], "E-INTERIOR-INVALIDATED"))
    assert_true(_has_substr(r_in07[5], "control structure"))

    # 4. `w8_12` `try/except` invalidation + redef trap rejects
    var w8_12 = String(
        "def may_raise() raises:\n"
        "    pass\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r1 = xs[0]\n"
        "    try:\n"
        "        may_raise()\n"
        "    except:\n"
        "        xs.append(2)\n"
        "        ref r2 = xs[1]\n"
        "        _ = r2\n"
        "    _ = r1\n"
    )
    var r_try = _check_src_full(w8_12, "m5b_r2_w8_12.mojo")
    assert_equal(r_try[0], 1)
    assert_true(_has_str(r_try[3], "E-INTERIOR-INVALIDATED"))

    # 5. Valid control: no invalidation inside `if` keeps `Valid(op1)`
    var valid_if = String(
        "def main(cond: Bool):\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    xs.append(2)\n"
        "    ref r1 = xs[0]\n"
        "    if cond:\n"
        "        ref r2 = xs[1]\n"
        "        _ = r2\n"
        "    _ = r1\n"
    )
    var r_ok = _check_src_full(valid_if, "m5b_r2_valid_if.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_m5b_r2_hof_closure_arg_capture_origins() raises:
    """Item 3 (BG-2): higher-order closure arguments retain capture origins in
    both `ExclusivityChecker` (`w8_01..w8_04`) and `InteriorOriginTracker` (`w8_05`),
    while disjoint sibling capture (`T2-F16-01`) passes.
    """
    var w8_01 = String(
        "@fieldwise_init\n"
        "struct PairS(Movable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "def foo[F: def() -> Int](mut x: Int, f: F):\n"
        "    x += f()\n"
        "def main():\n"
        "    var a = PairS(1, 2)\n"
        "    ref rx = a.x\n"
        "    def cls() {imm rx} -> Int:\n"
        "        return rx\n"
        "    foo(a.x, cls)\n"
    )
    var r1 = _check_src_full(w8_01, "m5b_r2_w8_01.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_str(r1[3], "E-EXCLUSIVITY-ALIAS"))

    var disjoint_ok = String(
        "@fieldwise_init\n"
        "struct PairS(Movable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "def foo[F: def() -> Int](mut y: Int, f: F):\n"
        "    y += f()\n"
        "def main():\n"
        "    var a = PairS(1, 2)\n"
        "    ref rx = a.x\n"
        "    def cls() {imm rx} -> Int:\n"
        "        return rx\n"
        "    foo(a.y, cls)\n"
    )
    var r_ok = _check_src_full(disjoint_ok, "m5b_r2_f16_01.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var w8_02 = String(
        "def bar[F: def() -> Int](mut a: Int, f: F):\n"
        "    a += f()\n"
        "def main():\n"
        "    var x = 1\n"
        "    def rd() {imm x} -> Int:\n"
        "        return x\n"
        "    bar(x, rd)\n"
    )
    var r2 = _check_src_full(w8_02, "m5b_r2_w8_02.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_str(r2[3], "E-EXCLUSIVITY-ALIAS"))

    var w8_03 = String(
        "def call_two[F: def() -> None, G: def() -> None](f: F, g: G):\n"
        "    f()\n"
        "    g()\n"
        "def main():\n"
        "    var x = 1\n"
        "    def c1() {mut x}:\n"
        "        x += 1\n"
        "    def c2() {mut x}:\n"
        "        x += 2\n"
        "    call_two(c1, c2)\n"
    )
    var r3 = _check_src_full(w8_03, "m5b_r2_w8_03.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_str(r3[3], "E-EXCLUSIVITY-ALIAS"))

    var w8_05 = String(
        "def invoke[F: def() -> None](f: F):\n"
        "    f()\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    def mut_xs() {mut xs}:\n"
        "        xs.append(2)\n"
        "    invoke(mut_xs)\n"
        "    _ = r\n"
    )
    var r5 = _check_src_full(w8_05, "m5b_r2_w8_05.mojo")
    assert_equal(r5[0], 1)
    assert_true(_has_str(r5[3], "E-INTERIOR-INVALIDATED"))


def test_m5b_r2_closure_captured_interior_origin_use() raises:
    """Item 4 (Reviewer #2 + BG-3): calling a closure (directly or via HOF arg)
    that captures an invalidated or re-defined interior ref rejects.
    """
    var direct = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    def reader() {imm r} -> Int:\n"
        "        return r\n"
        "    xs.append(2)\n"
        "    _ = reader()\n"
    )
    var rd = _check_src_full(direct, "m5b_r2_reader_inval.mojo")
    assert_equal(rd[0], 1)
    assert_true(_has_str(rd[3], "E-INTERIOR-INVALIDATED"))
    assert_true(_has_substr(rd[5], "origin was invalidated here"))

    var redef = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    def reader() {imm r} -> Int:\n"
        "        return r\n"
        "    xs.append(2)\n"
        "    ref r2 = xs[1]\n"
        "    _ = r2\n"
        "    _ = reader()\n"
    )
    var rr = _check_src_full(redef, "m5b_r2_reader_redef.mojo")
    assert_equal(rr[0], 1)
    assert_true(_has_str(rr[3], "E-INTERIOR-INVALIDATED"))
    assert_true(_has_substr(rr[5], "after the reference was formed"))


def test_m5b_r2_closure_promotion_non_promotion_mutations() raises:
    """Item 5 (BG-4): closure promotion never promotes `mut -> imm` when the
    closure mutates through subscript write (`ex27`), field write (`ex28`),
    field method mutation (`w4_17`), or local ref alias (`w4_18`).
    """
    var ex27 = String(
        "def use_two[F: def() -> None, G: def() -> None](f: F, g: G):\n"
        "    f()\n"
        "    g()\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    def w1() {mut xs}:\n"
        "        xs[0] = 2\n"
        "    def w2() {mut xs}:\n"
        "        xs[0] = 3\n"
        "    use_two(w1, w2)\n"
    )
    var r27 = _check_src_full(ex27, "m5b_r2_ex27.mojo")
    assert_equal(r27[0], 1)
    assert_true(_has_str(r27[3], "E-EXCLUSIVITY-ALIAS"))

    var ex28 = String(
        "struct Box:\n"
        "    var n: Int\n"
        "def use_two[F: def() -> None, G: def() -> None](f: F, g: G):\n"
        "    f()\n"
        "    g()\n"
        "def main():\n"
        "    var b = Box(1)\n"
        "    def w1() {mut b}:\n"
        "        b.n = 2\n"
        "    def w2() {mut b}:\n"
        "        b.n = 3\n"
        "    use_two(w1, w2)\n"
    )
    var r28 = _check_src_full(ex28, "m5b_r2_ex28.mojo")
    assert_equal(r28[0], 1)
    assert_true(_has_str(r28[3], "E-EXCLUSIVITY-ALIAS"))

    var w4_17 = String(
        "struct Wrap:\n"
        "    var xs: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.xs = List[Int]()\n"
        "def use_two[F: def() -> None, G: def() -> None](f: F, g: G):\n"
        "    f()\n"
        "    g()\n"
        "def main():\n"
        "    var w = Wrap()\n"
        "    def w1() {mut w}:\n"
        "        w.xs.append(1)\n"
        "    def w2() {mut w}:\n"
        "        w.xs.append(2)\n"
        "    use_two(w1, w2)\n"
    )
    var r17 = _check_src_full(w4_17, "m5b_r2_w4_17.mojo")
    assert_equal(r17[0], 1)
    assert_true(_has_str(r17[3], "E-EXCLUSIVITY-ALIAS"))

    var w4_18 = String(
        "def use_two[F: def() -> None, G: def() -> None](f: F, g: G):\n"
        "    f()\n"
        "    g()\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    def w1() {mut xs}:\n"
        "        ref a = xs\n"
        "        a.append(1)\n"
        "    def w2() {mut xs}:\n"
        "        ref b = xs\n"
        "        b.append(2)\n"
        "    use_two(w1, w2)\n"
    )
    var r18 = _check_src_full(w4_18, "m5b_r2_w4_18.mojo")
    assert_equal(r18[0], 1)
    assert_true(_has_str(r18[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_r2_bare_polymorphic_ref_mutability() raises:
    """Item 6 (BG-5) updated for Mojo 1.3.0.dev2026121017 (514f99ac31): bare
    polymorphic `ref` defaults to read-only (`imm`) at call sites (`w7_11`,
    `w7_13`, `w7_01`, `w8_11` all pass), while explicit `ref[o: MutOrigin]`
    enforces exclusivity.
    """
    var w7_11 = String(
        "def f(ref a: Int, ref b: Int):\n"
        "    _ = a\n"
        "    _ = b\n"
        "def main():\n"
        "    var x = 1\n"
        "    f(x, x)\n"
    )
    var r11 = _check_src_full(w7_11, "m5b_r2_w7_11.mojo")
    assert_equal(r11[0], 0)

    var w7_13 = String(
        "def f(ref a: List[Int], ref b: List[Int]):\n"
        "    _ = len(a)\n"
        "    _ = len(b)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    f(xs, xs)\n"
    )
    var r13 = _check_src_full(w7_13, "m5b_r2_w7_13.mojo")
    assert_equal(r13[0], 0)

    var w7_01 = String(
        "struct Wrap:\n"
        "    var xs: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.xs = List[Int]()\n"
        "    def ref_method_no_nro(ref self) -> Int:\n"
        "        return len(self.xs)\n"
        "def main():\n"
        "    var w = Wrap()\n"
        "    w.xs.append(1)\n"
        "    ref r = w.xs[0]\n"
        "    _ = w.ref_method_no_nro()\n"
        "    _ = r\n"
    )
    var r01 = _check_src_full(w7_01, "m5b_r2_w7_01.mojo")
    assert_equal(r01[0], 0)

    var explicit_mut_ref = String(
        "def f[o1: MutOrigin, o2: MutOrigin](ref[o1] a: List[Int], ref[o2] b:"
        " List[Int]):\n    _ = len(a)\n    _ = len(b)\ndef main():\n    var"
        " xs = List[Int]()\n    f(xs, xs)\n"
    )
    var r_mut = _check_src_full(explicit_mut_ref, "m5b_r2_explicit_mut.mojo")
    assert_equal(r_mut[0], 1)
    assert_true(_has_str(r_mut[3], "E-EXCLUSIVITY-ALIAS"))

    var w8_11 = String(
        "def f(ref a: Int, ref b: Int):\n"
        "    _ = a\n"
        "    _ = b\n"
        "def caller(x: Int):\n"
        "    f(x, x)\n"
    )
    var rok = _check_src_full(w8_11, "m5b_r2_w8_11.mojo")
    assert_equal(rok[0], 0)
    assert_equal(rok[1], 0)


def test_m5b_r2_subscript_setitem_resolution() raises:
    """Item 7 (BG-6): subscript assignment resolves & records `__setitem__` for
    `Dict` (`w4_01`) and custom `StrVec` (`w7_10`).
    """
    var w4_01 = String(
        "from std.collections import Dict\n"
        "def main() raises:\n"
        "    var d = Dict[String, Int]()\n"
        '    d["a"] = 1\n'
        '    ref r = d["a"]\n'
        '    d["b"] = 2\n'
        "    _ = r\n"
    )
    var rd = _check_src_full(w4_01, "m5b_r2_w4_01.mojo")
    assert_equal(rd[0], 1)
    assert_true(_has_str(rd[3], "E-INTERIOR-INVALIDATED"))

    var w7_10 = String(
        "struct StrVec:\n    var data: List[String]\n    def __init__(out"
        " self):\n        self.data = List[String]()\n    def __getitem__(ref"
        " self, i: Int) ->"
        ' ref[origin_of(self.data)._get_owned_interior["element"]] String:\n   '
        "     return self.data[i]\n    def __setitem__(mut self, i: Int, val:"
        " String):\n        self.data[i] = val\ndef main():\n    var v ="
        ' StrVec()\n    v.data.append("hi")\n    v[0] = v[0]\n'
    )
    var rv = _check_src_full(w7_10, "m5b_r2_w7_10.mojo")
    assert_equal(rv[0], 1)
    assert_true(_has_str(rv[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_r2_custom_imm_origin_view_struct() raises:
    """Item 8 (BG-7): custom `LenView[o: ImmOrigin]` narrows to read-only (`ex21`),
    while `MutView[o: MutOrigin]` still enforces exclusivity.
    """
    var ex21 = String(
        "struct LenView[o: ImmOrigin](TrivialRegisterPassable):\n"
        "    var n: Int\n"
        "    def __init__(out self, ref[Self.o] xs: List[Int]):\n"
        "        self.n = len(xs)\n"
        "def read_two(v1: LenView[_], v2: LenView[_]) -> Int:\n"
        "    return v1.n + v2.n\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    _ = read_two(LenView(xs), LenView(xs))\n"
    )
    var rok = _check_src_full(ex21, "m5b_r2_ex21.mojo")
    assert_equal(rok[0], 0)
    assert_equal(rok[1], 0)

    var mut_v = String(
        "struct MutView[o: MutOrigin](TrivialRegisterPassable):\n"
        "    var n: Int\n"
        "    def __init__(out self, ref[Self.o] xs: List[Int]):\n"
        "        self.n = len(xs)\n"
        "def use_two(v1: MutView[_], v2: MutView[_]) -> Int:\n"
        "    return v1.n + v2.n\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    _ = use_two(MutView(xs), MutView(xs))\n"
    )
    var rbad = _check_src_full(mut_v, "m5b_r2_mut_view.mojo")
    assert_equal(rbad[0], 1)
    assert_true(_has_str(rbad[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_r2_moco_5418_variadic_mut_and_imm() raises:
    """Item 9 (BG-8): `mut *args: Int` indexing (`w8_06`, `ex33` pass; `ex34`,
    `ex35` reject) and `imm *rest: Int` (`PackImmMem` `w4_20`, `ex38` reject).
    """
    var w8_06 = String(
        "def pack_mut(mut *args: Int):\n"
        "    for i in range(len(args)):\n"
        "        args[i] += 1\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    pack_mut(x, y)\n"
    )
    var r06 = _check_src_full(w8_06, "m5b_r2_w8_06.mojo")
    assert_equal(r06[0], 0)
    assert_equal(r06[1], 0)

    var ex33 = String(
        "def take_two(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 1\n"
        "def f(mut *args: Int):\n"
        "    take_two(args[0], args[1])\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    f(x, y)\n"
    )
    var r33 = _check_src_full(ex33, "m5b_r2_ex33.mojo")
    assert_equal(r33[0], 0)
    assert_equal(r33[1], 0)

    var ex34 = String(
        "def take_two(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 1\n"
        "def f(mut *args: Int):\n"
        "    take_two(args[0], args[0])\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    f(x, y)\n"
    )
    var r34 = _check_src_full(ex34, "m5b_r2_ex34.mojo")
    assert_equal(r34[0], 1)
    assert_true(_has_str(r34[3], "E-EXCLUSIVITY-ALIAS"))

    var ex35 = String(
        "def take_one_and_rest(mut a: Int, mut *rest: Int):\n"
        "    a += 1\n"
        "def f(mut *args: Int):\n"
        "    take_one_and_rest(args[0], *args)\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    f(x, y)\n"
    )
    var r35 = _check_src_full(ex35, "m5b_r2_ex35.mojo")
    assert_equal(r35[0], 1)
    assert_true(_has_str(r35[3], "E-EXCLUSIVITY-ALIAS"))

    var w4_20 = String(
        "def f(mut x: Int, *rest: Int):\n"
        "    x += 1\n"
        "def main():\n"
        "    var x = 1\n"
        "    f(x, x)\n"
    )
    var r20 = _check_src_full(w4_20, "m5b_r2_w4_20.mojo")
    assert_equal(r20[0], 1)
    assert_true(_has_str(r20[3], "E-EXCLUSIVITY-ALIAS"))

    var ex38 = String(
        "def f(mut xs: List[Int], *rest: Int):\n"
        "    xs.append(1)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(0)\n"
        "    f(xs, xs[0])\n"
    )
    var r38 = _check_src_full(ex38, "m5b_r2_ex38.mojo")
    assert_equal(r38[0], 1)
    assert_true(_has_str(r38[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_r2_shorthand_ref_subscript_origin() raises:
    """Item 10 (BG-9): shorthand `ref[self.data[0]] String` propagates interior
    origin onto the method return `RefType`.
    """
    var ex49 = String(
        "struct Box:\n"
        "    var data: List[String]\n"
        "    def __init__(out self):\n"
        "        self.data = List[String]()\n"
        "    def first(ref self) -> ref[self.data[0]] String:\n"
        "        return self.data[0]\n"
        "def main():\n"
        "    var b = Box()\n"
        '    b.data.append("a")\n'
        "    ref r = b.first()\n"
        '    b.data.append("b")\n'
        "    _ = r\n"
    )
    var r49 = _check_src_full(ex49, "m5b_r2_ex49.mojo")
    assert_equal(r49[0], 1)
    assert_true(_has_str(r49[3], "E-INTERIOR-INVALIDATED"))


def test_m5b_r2_diag_wording_and_pointer_dedup() raises:
    """Item 11 (Challenger §3 #1 & #2): interior-origin exclusivity wording
    preserves `raw_is_immut` (`passed mutably to 'e' argument`), and
    `Pointer(to=xs[0])` deref deduplicates `E-INTERIOR-INVALIDATED` per `(file, line, origin)`.
    """
    var ex17 = String(
        "def take_mut(mut xs: List[Int], mut e: Int):\n"
        "    xs.append(e)\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    take_mut(xs, xs[0])\n"
    )
    var r17 = _check_src_full(ex17, "m5b_r2_ex17.mojo")
    assert_equal(r17[0], 1)
    assert_true(_has_str(r17[3], "E-EXCLUSIVITY-ALIAS"))
    assert_true(_has_substr(r17[4], "passed mutably to 'e' argument"))

    var ptr_dedup = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    var p = Pointer(to=xs[0])\n"
        "    xs.append(2)\n"
        "    _ = p[]\n"
    )
    var rp = _check_src_full(ptr_dedup, "m5b_r2_ptr_dedup.mojo")
    assert_equal(rp[0], 1)
    assert_equal(rp[1], 1)
    assert_true(_has_str(rp[3], "E-INTERIOR-INVALIDATED"))


def test_m5b_r3_cfg_region_merge_dominance() raises:
    """R3-1 (BG-R2-1 / Reviewer Finding 1): `InteriorEntry.merge_in_cfg` lifts
    divergent branch defs to the common enclosing structured region header
    (`if`/`else`/`try`), catching mid-function interior invalidation while
    allowing fresh refs formed after the control structure.
    """
    var seq_if = String(
        "def f(c1: Bool, c2: Bool) -> Int:\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r1 = xs[0]\n"
        "    var acc = 0\n"
        "    if c1:\n"
        "        acc += r1\n"
        "    ref r_mid = xs[0]\n"
        "    if c2:\n"
        "        xs.append(2)\n"
        "        ref r2 = xs[1]\n"
        "        acc += r2\n"
        "    return r_mid + acc\n"
        "def main():\n"
        "    _ = f(True, True)\n"
    )
    var r1 = _check_src_full(seq_if, "m5b_r3_seq_if.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_str(r1[3], "E-INTERIOR-INVALIDATED"))
    assert_true(
        _has_substr(r1[5], "origin was defined inside this control structure")
    )

    var seq_else = String(
        "def f(c1: Bool, c2: Bool) -> Int:\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r1 = xs[0]\n"
        "    var acc = 0\n"
        "    if c1:\n"
        "        acc += r1\n"
        "    ref r_mid = xs[0]\n"
        "    if c2:\n"
        "        acc += 1\n"
        "    else:\n"
        "        xs.append(2)\n"
        "        ref r2 = xs[1]\n"
        "        acc += r2\n"
        "    return r_mid + acc\n"
        "def main():\n"
        "    _ = f(True, False)\n"
    )
    var r2 = _check_src_full(seq_else, "m5b_r3_seq_else.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_str(r2[3], "E-INTERIOR-INVALIDATED"))

    var seq_try = String(
        "def may_raise() raises:\n"
        "    pass\n"
        "def f(c1: Bool) -> Int:\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r1 = xs[0]\n"
        "    var acc = 0\n"
        "    if c1:\n"
        "        acc += r1\n"
        "    ref r_mid = xs[0]\n"
        "    try:\n"
        "        may_raise()\n"
        "    except:\n"
        "        xs.append(2)\n"
        "        ref r2 = xs[1]\n"
        "        acc += r2\n"
        "    return r_mid + acc\n"
        "def main():\n"
        "    _ = f(True)\n"
    )
    var r3 = _check_src_full(seq_try, "m5b_r3_seq_try.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_str(r3[3], "E-INTERIOR-INVALIDATED"))

    var pos_after = String(
        "def f(c1: Bool, c2: Bool) -> Int:\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    var acc = 0\n"
        "    if c1:\n"
        "        xs.append(2)\n"
        "    if c2:\n"
        "        xs.append(3)\n"
        "        ref r2 = xs[1]\n"
        "        acc += r2\n"
        "    ref r_after = xs[0]\n"
        "    return r_after + acc\n"
        "def main():\n"
        "    _ = f(True, True)\n"
    )
    var r_pos = _check_src_full(pos_after, "m5b_r3_seq_pos.mojo")
    assert_equal(r_pos[0], 0)


def test_m5b_r3_closure_promotion_mutated_roots() raises:
    """R3-2 (BG-R2-2): `_collect_closure_mutated_roots` preserves mutable
    captures mutated via `MutSpan` arguments, local `Span` subscript writes,
    sibling mutating closure calls, and HOF closure calls, while still
    promoting genuinely read-only `{mut xs}` closures.
    """
    var via_mutspan = String(
        "def bump(s: MutSpan[Int, _]):\n"
        "    s[0] = 42\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    def cls(other: List[Int]) {mut xs}:\n"
        "        bump(Span(xs))\n"
        "        _ = len(other)\n"
        "    cls(xs)\n"
    )
    var r1 = _check_src_full(via_mutspan, "m5b_r3_prom_mutspan.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_str(r1[3], "E-EXCLUSIVITY-ALIAS"))

    var via_local_span = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    def cls(other: List[Int]) {mut xs}:\n"
        "        var s = Span(xs)\n"
        "        s[0] = len(other)\n"
        "    cls(xs)\n"
    )
    var r2 = _check_src_full(via_local_span, "m5b_r3_prom_local_span.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_str(r2[3], "E-EXCLUSIVITY-ALIAS"))

    var via_sibling = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    def inner() {mut xs}:\n"
        "        xs.append(1)\n"
        "    def outer(other: List[Int]) {mut xs, imm inner}:\n"
        "        inner()\n"
        "        _ = len(other)\n"
        "    outer(xs)\n"
    )
    var r3 = _check_src_full(via_sibling, "m5b_r3_prom_sibling.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_str(r3[3], "E-EXCLUSIVITY-ALIAS"))

    var via_hof_sibling = String(
        "def run[F: def() -> None](f: F):\n"
        "    f()\n"
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    def inner() {mut xs}:\n"
        "        xs.append(1)\n"
        "    def outer(other: List[Int]) {mut xs, imm inner}:\n"
        "        run(inner)\n"
        "        _ = len(other)\n"
        "    outer(xs)\n"
    )
    var r4 = _check_src_full(via_hof_sibling, "m5b_r3_prom_hof_sibling.mojo")
    assert_equal(r4[0], 1)
    assert_true(_has_str(r4[3], "E-EXCLUSIVITY-ALIAS"))

    var ro_ok = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    def cls(other: List[Int]) {mut xs} -> Int:\n"
        "        return len(xs) + len(other)\n"
        "    _ = cls(xs)\n"
    )
    var r5 = _check_src_full(ro_ok, "m5b_r3_prom_ro_ok.mojo")
    assert_equal(r5[0], 0)


def test_m5b_r3_nested_closures_and_wrapper_struct() raises:
    """R3-3 (BG-R2-3): 2-level nested closures seed transitive captured
    interior origins at entry (preventing false `E-INTERIOR-NEVER-INIT`),
    propagate inner captures transitively across direct & HOF calls, and
    propagate closure captures wrapped inside generic structs (`Holder(c1)`).
    """
    var valid_2lvl = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    ref r = xs[0]\n"
        "    def c1() {imm r} -> Int:\n"
        "        return r\n"
        "    def c2() {imm c1} -> Int:\n"
        "        return c1()\n"
        "    _ = c2()\n"
    )
    var r_ok = _check_src_full(valid_2lvl, "m5b_r3_nested_valid.mojo")
    assert_equal(r_ok[0], 0)

    var inval_2lvl = String(
        "def invoke[F: def() -> Int](f: F) -> Int:\n"
        "    return f()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    ref r = xs[0]\n"
        "    def c1() {imm r} -> Int:\n"
        "        return r\n"
        "    def c2() {imm c1} -> Int:\n"
        "        return c1()\n"
        "    xs.append(3)\n"
        "    _ = invoke(c2)\n"
    )
    var r_inv = _check_src_full(inval_2lvl, "m5b_r3_nested_inval.mojo")
    assert_equal(r_inv[0], 1)
    assert_true(_has_str(r_inv[3], "E-INTERIOR-INVALIDATED"))
    assert_false(_has_str(r_inv[3], "E-INTERIOR-NEVER-INIT"))

    var alias_2lvl = String(
        "def main():\n"
        "    var xs: List[Int] = [1]\n"
        "    def c1() {mut xs}:\n"
        "        xs.append(2)\n"
        "    def c2(other: List[Int]) {imm c1}:\n"
        "        c1()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_al = _check_src_full(alias_2lvl, "m5b_r3_nested_alias.mojo")
    assert_equal(r_al[0], 1)
    assert_true(_has_str(r_al[3], "E-EXCLUSIVITY-ALIAS"))

    var holder_mut = String(
        "struct Holder[F: def() -> None]:\n"
        "    var f: Self.F\n"
        "    def __init__(out self, f: Self.F):\n"
        "        self.f = f\n"
        "def foo[F: def() -> None](mut xs: List[Int], h: Holder[F]):\n"
        "    xs.append(1)\n"
        "    h.f()\n"
        "def main():\n"
        "    var xs: List[Int] = [1]\n"
        "    def c1() {mut xs}:\n"
        "        xs.append(2)\n"
        "    var h = Holder(c1)\n"
        "    foo(xs, h)\n"
    )
    var r_hm = _check_src_full(holder_mut, "m5b_r3_holder_mut.mojo")
    assert_equal(r_hm[0], 1)
    assert_true(_has_str(r_hm[3], "E-EXCLUSIVITY-ALIAS"))

    var holder_imm_ok = String(
        "struct Holder[F: def() -> Int]:\n"
        "    var f: Self.F\n"
        "    def __init__(out self, f: Self.F):\n"
        "        self.f = f\n"
        "def foo[F: def() -> Int](xs: List[Int], h: Holder[F]) -> Int:\n"
        "    return len(xs) + h.f()\n"
        "def main():\n"
        "    var xs: List[Int] = [1]\n"
        "    def c1() {imm xs} -> Int:\n"
        "        return len(xs)\n"
        "    var h = Holder(c1)\n"
        "    _ = foo(xs, h)\n"
    )
    var r_hi = _check_src_full(holder_imm_ok, "m5b_r3_holder_imm.mojo")
    assert_equal(r_hi[0], 0)


def test_m5b_r3_imm_capture_embedded_mut_origins() raises:
    """R3-4 (BG-R2-4): Direct closure calls preserve mutable embedded origins
    of `{imm s}` / `{imm p}` captures (`Span`, `Pointer`) while allowing
    immutable `ImmOrigin` views.
    """
    var cap_span = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def cls(other: List[Int]) {imm s}:\n"
        "        s[0] = len(other)\n"
        "    cls(xs)\n"
    )
    var r1 = _check_src_full(cap_span, "m5b_r3_imm_cap_span.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_str(r1[3], "E-EXCLUSIVITY-ALIAS"))

    var cap_ptr = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var p = Pointer(to=xs)\n"
        "    def cls(other: List[Int]) {imm p}:\n"
        "        p[].append(len(other))\n"
        "    cls(xs)\n"
    )
    var r2 = _check_src_full(cap_ptr, "m5b_r3_imm_cap_ptr.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_str(r2[3], "E-EXCLUSIVITY-ALIAS"))

    var cap_imm_view_ok = String(
        "struct LenView[o: ImmOrigin]:\n"
        "    var n: Int\n"
        "    def __init__(out self, ref[Self.o] xs: List[Int]):\n"
        "        self.n = len(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var v = LenView(xs)\n"
        "    def cls(other: List[Int]) {imm v} -> Int:\n"
        "        return v.n + len(other)\n"
        "    _ = cls(xs)\n"
    )
    var r3 = _check_src_full(cap_imm_view_ok, "m5b_r3_imm_cap_view_ok.mojo")
    assert_equal(r3[0], 0)


def test_m5b_r3_comma_shorthand_ref_tuple() raises:
    """R3-5 (BG-R2-5): Multi-expression comma shorthand `ref[e1, e2, ...]`
    unwraps tuple origin expressions and unions all component origins.
    """
    var pair_fields = String(
        "struct Pair:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = [1]\n"
        "        self.b = [2]\n"
        "    def pick(mut self, flag: Bool) -> ref[self.a[0], self.b[0]] Int:\n"
        "        if flag:\n"
        "            return self.a[0]\n"
        "        return self.b[0]\n"
        "def take2(mut x: Int, mut y: Int):\n"
        "    x += y\n"
        "def main():\n"
        "    var p = Pair()\n"
        "    take2(p.pick(True), p.pick(False))\n"
    )
    var r1 = _check_src_full(pair_fields, "m5b_r3_comma_pair.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_str(r1[3], "E-EXCLUSIVITY-ALIAS"))

    var triple_fields = String(
        "struct Triple:\n    var a: String\n    var b: String\n    var c:"
        ' String\n    def __init__(out self):\n        self.a = "a"\n       '
        ' self.b = "b"\n        self.c = "c"\n    def pick(mut self, k: Int) ->'
        " ref[self.a, self.b, self.c] String:\n        if k == 0:\n           "
        " return self.a\n        if k == 1:\n            return self.b\n       "
        " return self.c\ndef take2(mut x: String, mut y: String):\n    x +="
        " y\ndef main():\n    var t = Triple()\n    take2(t.pick(0),"
        " t.pick(2))\n"
    )
    var r2 = _check_src_full(triple_fields, "m5b_r3_comma_triple.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_str(r2[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_r3_variadic_pack_mut_and_exclusivity() raises:
    """R3-6 (BG-R2-6): Heterogeneous `mut *args: *Ts` (`VariadicPack`) supports
    mutable indexing, rejects same-index aliasing with `E-EXCLUSIVITY-ALIAS`,
    allows disjoint-index calls, and rejects immutable `*args: *Ts` mutation.
    """
    var pack_mut_ok = String(
        "def bump[T: Copyable](mut x: T):\n"
        "    pass\n"
        "def f[*Ts: Copyable](mut *args: *Ts):\n"
        "    bump(args[0])\n"
    )
    var r1 = _check_src_full(pack_mut_ok, "m5b_r3_vpack_mut_ok.mojo")
    assert_equal(r1[0], 0)

    var pack_alias_bad = String(
        "def take_two[T: Copyable](mut a: T, mut b: T):\n"
        "    pass\n"
        "def f[*Ts: Copyable](mut *args: *Ts):\n"
        "    take_two(args[0], args[0])\n"
    )
    var r2 = _check_src_full(pack_alias_bad, "m5b_r3_vpack_alias.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_str(r2[3], "E-EXCLUSIVITY-ALIAS"))

    var pack_disjoint_ok = String(
        "def take_two[T: Copyable](mut a: T, mut b: T):\n"
        "    pass\n"
        "def f[*Ts: Copyable](mut *args: *Ts):\n"
        "    take_two(args[0], args[1])\n"
    )
    var r3 = _check_src_full(pack_disjoint_ok, "m5b_r3_vpack_disjoint.mojo")
    assert_equal(r3[0], 0)

    var pack_imm_bad = String(
        "def bump[T: Copyable](mut x: T):\n"
        "    pass\n"
        "def f[*Ts: Copyable](*args: *Ts):\n"
        "    bump(args[0])\n"
    )
    var r4 = _check_src_full(pack_imm_bad, "m5b_r3_vpack_imm_bad.mojo")
    assert_equal(r4[0], 1)


def test_m5b_r3_polymorphic_origin_param_mutability() raises:
    """R3-7 (BG-R2-7): Unqualified `[o: Origin](ref[o] a: T)` is parametric
    over mutability (NOT `MutOrigin`), accepting immutable callers while still
    enforcing exclusivity when instantiated with a mutable caller argument.
    """
    var imm_single = String(
        "def f[o: Origin](ref[o] a: Int) -> Int:\n"
        "    return a\n"
        "def g(x: Int) -> Int:\n"
        "    return f(x)\n"
        "def main():\n"
        "    _ = g(1)\n"
    )
    var r1 = _check_src_full(imm_single, "m5b_r3_poly_orig_single.mojo")
    assert_equal(r1[0], 0)

    var imm_two = String(
        "def f[o1: Origin, o2: Origin](ref[o1] a: List[Int], ref[o2] b:"
        " List[Int]) -> Int:\n    return len(a) + len(b)\ndef g(xs: List[Int])"
        " -> Int:\n    return f(xs, xs)\ndef main():\n    var xs ="
        " List[Int]()\n    _ = g(xs)\n"
    )
    var r2 = _check_src_full(imm_two, "m5b_r3_poly_orig_two.mojo")
    assert_equal(r2[0], 0)

    # Under Mojo 1.3.0.dev2026121017 (514f99ac31), top-level parametric `ref[o]`
    # defaults to read-only (`imm`) at call sites, so `f(xs, xs)` compiles with 0 errors.
    var poly_ref_imm_default = String(
        "def f[o: Origin](ref[o] a: List[Int], b: List[Int]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    _ = f(xs, xs)\n"
    )
    var r3 = _check_src_full(
        poly_ref_imm_default, "m5b_r3_poly_orig_imm_default.mojo"
    )
    assert_equal(r3[0], 0)

    # Explicit `MutOrigin` or `mut b` still conflicts with aliasing `xs`.
    var explicit_mut_origin = String(
        "def f[o: MutOrigin](ref[o] a: List[Int], b: List[Int]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    _ = f(xs, xs)\n"
    )
    var r4 = _check_src_full(
        explicit_mut_origin, "m5b_r3_explicit_mut_origin_alias.mojo"
    )
    assert_equal(r4[0], 1)
    assert_true(_has_str(r4[3], "E-EXCLUSIVITY-ALIAS"))

    var poly_ref_vs_mut_b = String(
        "def f[o: Origin](ref[o] a: List[Int], mut b: List[Int]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    _ = f(xs, xs)\n"
    )
    var r5 = _check_src_full(
        poly_ref_vs_mut_b, "m5b_r3_poly_orig_vs_mut_b_alias.mojo"
    )
    assert_equal(r5[0], 1)
    assert_true(_has_str(r5[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_2026121017_read_none_vs_read_only() raises:
    """`NESTED_READ_NONE (2)` skips embedded origins completely (no conflict with
    a top-level `mut` arg), whereas `NESTED_READ_ONLY (1)` narrows embedded
    origins to `imm` (still conflicts with a top-level `mut` arg).
    """
    var arena = OriginArena()
    var x_mut = arena.intern_param_decl_ref(DeclId(31), OriginMutability.mut())
    var emb_list: List[OriginId] = [x_mut]
    var arg_emb = CallArgSpec(
        UInt32(0),
        "s",
        LoweredArgConvention.imm_reg,
        False,
        False,
        False,
        True,
        None,
        emb_list.copy(),
        List[CallArgElement](),
    )
    var arg_mut = CallArgSpec(
        UInt32(1),
        "xs",
        LoweredArgConvention.mut_ref,
        False,
        False,
        False,
        False,
        Optional[OriginId](x_mut),
        List[OriginId](),
        List[CallArgElement](),
    )

    # ReadOnly (1): embedded `s` narrowed to `imm`, conflicts with top-level `mut xs`.
    var chk_ro = ExclusivityChecker(nested_origin_access=1)
    chk_ro.check_argument(arena, arg_emb)
    chk_ro.check_argument(arena, arg_mut)
    assert_equal(len(chk_ro.violations), 1)

    # ReadNone (2): embedded `s` skipped entirely, so top-level `mut xs` has 0 conflicts.
    var chk_rn = ExclusivityChecker(nested_origin_access=2)
    chk_rn.check_argument(arena, arg_emb)
    chk_rn.check_argument(arena, arg_mut)
    assert_equal(len(chk_rn.violations), 0)


def test_m5b_r3_span_pointer_subscript_assign_and_mutability() raises:
    """R3-8 (BG-R2-8): `Span(xs)` subscript assignment invalidates container
    interior refs, polymorphic `Span[Int, _]` / `Pointer[Int, _]` writes are
    rejected, `List.unsafe_ptr()` / `List[0:1]` preserve exact receiver
    mutability (mutable vs immutable vs polymorphic), and invalidated slice/ptr
    LHS subscript writes emit `E-INTERIOR-INVALIDATED`.
    """
    var ptr_inval = String(
        "def main():\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    ref r = xs[0]\n"
        "    var p = Pointer(to=xs)\n"
        "    p[].append(3)\n"
        "    _ = r\n"
    )
    var r1 = _check_src_full(ptr_inval, "m5b_r3_span_inval.mojo")
    assert_equal(r1[0], 1)
    assert_true(_has_str(r1[3], "E-INTERIOR-INVALIDATED"))

    var poly_span_bad = String("def f(s: Span[Int, _]):\n    s[0] = 99\n")
    var r2 = _check_src_full(poly_span_bad, "m5b_r3_poly_span_bad.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_str(r2[3], "E-MUTATE-IMMUTABLE"))

    var mut_ptr_and_slice_ok = String(
        "def f(mut xs: List[Int]):\n"
        "    var p = xs.unsafe_ptr()\n"
        "    p[unsafe_offset=0] = 42\n"
        "    def worker() {imm p}:\n"
        "        p[unsafe_offset=0] = 99\n"
        "    worker()\n"
        "    var s = xs[0:1]\n"
        "    s[0] = 7\n"
    )
    var r3 = _check_src_full(mut_ptr_and_slice_ok, "m5b_r3_mut_ptr_slice.mojo")
    assert_equal(r3[0], 0)

    var imm_ptr_bad = String(
        "def f(xs: List[Int]):\n"
        "    var p = xs.unsafe_ptr()\n"
        "    p[unsafe_offset=0] = 42\n"
    )
    var r4 = _check_src_full(imm_ptr_bad, "m5b_r3_imm_ptr_bad.mojo")
    assert_equal(r4[0], 1)
    assert_true(_has_str(r4[3], "E-MUTATE-IMMUTABLE"))

    var ptr_inval_write = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var p = xs.unsafe_ptr()\n"
        "    xs.append(4)\n"
        "    p[unsafe_offset=0] = 99\n"
    )
    var r5 = _check_src_full(ptr_inval_write, "m5b_r3_ptr_inval_write.mojo")
    assert_equal(r5[0], 1)
    assert_true(_has_str(r5[3], "E-INTERIOR-INVALIDATED"))

    var slice_inval_write = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var s = xs[0:2]\n"
        "    xs.append(4)\n"
        "    s[0] = 99\n"
    )
    var r6 = _check_src_full(slice_inval_write, "m5b_r3_slice_inval_write.mojo")
    assert_equal(r6[0], 1)
    assert_true(_has_str(r6[3], "E-INTERIOR-INVALIDATED"))


def test_m5b_r3_reviewer_minor_tightening() raises:
    """R3-9 (Reviewer Minor Test Tightening): non-RegisterPassable `ref a: List[Int]`
    aliasing `b: List[Int]` emits `E-EXCLUSIVITY-ALIAS` while RegisterPassable
    `ref a: Int` aliasing `b: Int` passes, and `v.append_ref(v[0])` through
    shorthand `ref[self.data[0]] String` emits `E-EXCLUSIVITY-ALIAS`.
    """
    # Under Mojo 1.3.0.dev2026121017 (514f99ac31), bare `ref a: List[Int]` defaults
    # to `imm`, so `f(xs, xs)` passes; explicit `ref[o: MutOrigin]` still conflicts.
    var list_ref_alias = String(
        "def f(ref a: List[Int], b: List[Int]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    _ = f(xs, xs)\n"
    )
    var r1 = _check_src_full(list_ref_alias, "m5b_r3_list_ref_alias.mojo")
    assert_equal(r1[0], 0)

    var list_mut_ref_alias = String(
        "def f[o: MutOrigin](ref[o] a: List[Int], b: List[Int]) -> Int:\n"
        "    return len(a) + len(b)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    _ = f(xs, xs)\n"
    )
    var r1_mut = _check_src_full(
        list_mut_ref_alias, "m5b_r3_list_mut_ref_alias.mojo"
    )
    assert_equal(r1_mut[0], 1)
    assert_true(_has_str(r1_mut[3], "E-EXCLUSIVITY-ALIAS"))

    var int_ref_ok = String(
        "def f(ref a: Int, b: Int) -> Int:\n"
        "    return a + b\n"
        "def main():\n"
        "    var x = 1\n"
        "    _ = f(x, x)\n"
    )
    var r2 = _check_src_full(int_ref_ok, "m5b_r3_int_ref_ok.mojo")
    assert_equal(r2[0], 0)

    var shorthand_append_ref = String(
        "struct Vec:\n"
        "    var data: List[String]\n"
        "    def __init__(out self):\n"
        '        self.data = ["a"]\n'
        "    def __getitem__(self, i: Int) -> ref[self.data[0]] String:\n"
        "        return self.data[i]\n"
        "    def append_ref(mut self, s: String):\n"
        "        self.data.append(s)\n"
        "def main():\n"
        "    var v = Vec()\n"
        "    v.append_ref(v[0])\n"
    )
    var r3 = _check_src_full(shorthand_append_ref, "m5b_r3_shorthand_vec.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_str(r3[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_r4_item1_poly_ref_return_mutability() raises:
    """R4 Item 1 (BG-R3-1 Part 1A): polymorphic `ref[o]` / bare `ref` / `ref[a, b]`
    free-function returns upgrade `bvalue -> lvalue` when substituted origin
    resolves to concrete `mut`, while rejecting immutable, mixed-union, rvalue,
    and non-`ref` value returns.
    """
    var p04 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    id(x) = 42\n"
    )
    var r_p04 = _check_src_full(p04, "m5b_r4_i1_p04.mojo")
    assert_equal(r_p04[0], 0)

    var p06 = String(
        "def id[o: Origin](ref[o] a: List[Int]) -> ref[o] List[Int]:\n"
        "    return a\n"
        "def main():\n"
        "    var xs: List[Int] = [1]\n"
        "    id(xs).append(2)\n"
    )
    var r_p06 = _check_src_full(p06, "m5b_r4_i1_p06.mojo")
    assert_equal(r_p06[0], 0)

    var x03 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    ref r = id(x)\n"
        "    r = 42\n"
    )
    var r_x03 = _check_src_full(x03, "m5b_r4_i1_x03.mojo")
    assert_equal(r_x03[0], 0)

    var x04 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def bump(mut v: Int):\n"
        "    v += 1\n"
        "def main():\n"
        "    var x = 1\n"
        "    bump(id(x))\n"
    )
    var r_x04 = _check_src_full(x04, "m5b_r4_i1_x04.mojo")
    assert_equal(r_x04[0], 0)

    var x05 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    id(x) += 1\n"
    )
    var r_x05 = _check_src_full(x05, "m5b_r4_i1_x05.mojo")
    assert_equal(r_x05[0], 0)

    var x06 = String(
        "def id(ref a: Int) -> ref[a] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    id(x) = 42\n"
    )
    var r_x06 = _check_src_full(x06, "m5b_r4_i1_x06.mojo")
    assert_equal(r_x06[0], 0)

    var x08 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[a] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    id(x) = 42\n"
    )
    var r_x08 = _check_src_full(x08, "m5b_r4_i1_x08.mojo")
    assert_equal(r_x08[0], 0)

    var a07_bare = String(
        "def pick(ref a: Int, ref b: Int, cond: Bool) -> ref[a, b] Int:\n"
        "    if cond:\n"
        "        return a\n"
        "    return b\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    pick(x, y, True) = 42\n"
    )
    var r_a07_bare = _check_src_full(a07_bare, "m5b_r4_i1_a07_bare.mojo")
    assert_equal(r_a07_bare[0], 0)

    var a07 = String(
        "def pick[a: Origin, b: Origin](\n"
        "    ref[a] x: Int, ref[b] y: Int, cond: Bool\n"
        ") -> ref[a, b] Int:\n"
        "    if cond:\n"
        "        return x\n"
        "    return y\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    pick(x, y, True) = 42\n"
    )
    var r_a07 = _check_src_full(a07, "m5b_r4_i1_a07.mojo")
    assert_equal(r_a07[0], 0)

    # Negative controls: immutable, mixed mut+imm union, rvalue, non-ref return
    var neg_imm = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def g(x: Int):\n"
        "    id(x) = 42\n"
    )
    var r_n1 = _check_src_full(neg_imm, "m5b_r4_i1_neg_imm.mojo")
    assert_equal(r_n1[0], 1)
    assert_true(_has_str(r_n1[3], "E-MUTATE-IMMUTABLE"))

    var neg_union = String(
        "def pick[a: Origin, b: Origin](\n"
        "    ref[a] x: Int, ref[b] y: Int, cond: Bool\n"
        ") -> ref[a, b] Int:\n"
        "    if cond:\n"
        "        return x\n"
        "    return y\n"
        "def g(mut x: Int, imm_y: Int):\n"
        "    pick(x, imm_y, True) = 42\n"
    )
    var r_n2 = _check_src_full(neg_union, "m5b_r4_i1_neg_union.mojo")
    assert_equal(r_n2[0], 1)
    assert_true(_has_str(r_n2[3], "E-MUTATE-IMMUTABLE"))

    var neg_rval = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    id(1) = 42\n"
    )
    var r_n3 = _check_src_full(neg_rval, "m5b_r4_i1_neg_rval.mojo")
    assert_equal(r_n3[0], 1)
    assert_true(_has_str(r_n3[3], "E-MUTATE-IMMUTABLE"))

    var neg_nonref = String(
        "def copy_int(x: Int) -> Int:\n"
        "    return x\n"
        "def main():\n"
        "    var x = 1\n"
        "    copy_int(x) = 42\n"
    )
    var r_n4 = _check_src_full(neg_nonref, "m5b_r4_i1_neg_nonref.mojo")
    assert_equal(r_n4[0], 1)
    assert_true(_has_str(r_n4[3], "E-MUTATE-IMMUTABLE"))


def test_m5b_r4_item2a_poly_view_factories() raises:
    """R4 Item 2A (Reviewer Finding 1 + BG-R3-1 Part 1B): polymorphic view
    factories returning `Span[Int, o]`, `Pointer[Int, o]`,
    `Span[Int, origin_of(xs)]`, `Span[Int, origin_of(self.data)]`, and
    `Pointer[Self, origin_of(self)]` propagate concrete mutability to mutable
    callers, emit `E-INTERIOR-INVALIDATED` (with zero false
    `cannot-mutate-immutable`), and reject immutable/unconstrained/bare-`ref`
    mutations.
    """
    var p02 = String(
        "def make_span[o: Origin](ref[o] xs: List[Int]) -> Span[Int, o]:\n"
        "    return Span(xs)\n"
        "def f(mut xs: List[Int]):\n"
        "    var s = make_span(xs)\n"
        "    s[0] = 99\n"
        "def main():\n"
        "    var xs: List[Int] = [1]\n"
        "    f(xs)\n"
    )
    var r_p02 = _check_src_full(p02, "m5b_r4_i2a_p02.mojo")
    assert_equal(r_p02[0], 0)

    var q01 = String(
        "def make_ptr[o: Origin](ref[o] x: Int) -> Pointer[Int, o]:\n"
        "    return Pointer(to=x)\n"
        "def f(mut x: Int):\n"
        "    var p = make_ptr(x)\n"
        "    p[] = 99\n"
        "def main():\n"
        "    var x = 1\n"
        "    f(x)\n"
    )
    var r_q01 = _check_src_full(q01, "m5b_r4_i2a_q01.mojo")
    assert_equal(r_q01[0], 0)

    var q03 = String(
        "def make_span(ref xs: List[Int]) -> Span[Int, origin_of(xs)]:\n"
        "    return Span(xs)\n"
        "def f(mut xs: List[Int]):\n"
        "    var s = make_span(xs)\n"
        "    s[0] = 99\n"
        "def main():\n"
        "    var xs: List[Int] = [1]\n"
        "    f(xs)\n"
    )
    var r_q03 = _check_src_full(q03, "m5b_r4_i2a_q03.mojo")
    assert_equal(r_q03[0], 0)

    var z07 = String(
        "struct Buf:\n"
        "    var data: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.data = [1]\n"
        "    def as_span(ref self) -> Span[Int, origin_of(self.data)]:\n"
        "        return Span(self.data)\n"
        "def main():\n"
        "    var b = Buf()\n"
        "    var s = b.as_span()\n"
        "    s[0] = 99\n"
    )
    var r_z07 = _check_src_full(z07, "m5b_r4_i2a_z07.mojo")
    assert_equal(r_z07[0], 0)

    var z10 = String(
        "struct Box:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def as_ptr(ref self) -> Pointer[Self, origin_of(self)]:\n"
        "        return Pointer(to=self)\n"
        "def main():\n"
        "    var b = Box(1)\n"
        "    var p = b.as_ptr()\n"
        "    p[].v = 99\n"
    )
    var r_z10 = _check_src_full(z10, "m5b_r4_i2a_z10.mojo")
    assert_equal(r_z10[0], 0)

    # Interior invalidation via mutable Span factory (zero `cannot-mutate-immutable`)
    var p03 = String(
        "def make_span[o: Origin](ref[o] xs: List[Int]) -> Span[Int, o]:\n"
        "    return Span(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    ref r = xs[0]\n"
        "    var s = make_span(xs)\n"
        "    s[0] = 99\n"
        "    _ = r\n"
    )
    var r_p03 = _check_src_full(p03, "m5b_r4_i2a_p03.mojo")
    assert_equal(r_p03[0], 1)
    assert_equal(r_p03[1], 1)
    assert_true(_has_str(r_p03[3], "E-INTERIOR-INVALIDATED"))
    assert_false(_has_str(r_p03[3], "E-MUTATE-IMMUTABLE"))

    var z07_inval = String(
        "struct Buf:\n"
        "    var data: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.data = [1, 2]\n"
        "    def as_span(ref self) -> Span[Int, origin_of(self.data)]:\n"
        "        return Span(self.data)\n"
        "def main():\n"
        "    var b = Buf()\n"
        "    ref r = b.data[0]\n"
        "    var s = b.as_span()\n"
        "    s[0] = 99\n"
        "    _ = r\n"
    )
    var r_z07_inval = _check_src_full(z07_inval, "m5b_r4_i2a_z07_inval.mojo")
    assert_equal(r_z07_inval[0], 1)
    assert_equal(r_z07_inval[1], 1)
    assert_true(_has_str(r_z07_inval[3], "E-INTERIOR-INVALIDATED"))
    assert_false(_has_str(r_z07_inval[3], "E-MUTATE-IMMUTABLE"))

    # Negative controls: immutable callers, bare-`ref` caller, unconstrained Span, imm slice
    var p01 = String(
        "def make_span[o: Origin](ref[o] xs: List[Int]) -> Span[Int, o]:\n"
        "    return Span(xs)\n"
        "def g(xs: List[Int]):\n"
        "    var s = make_span(xs)\n"
        "    s[0] = 99\n"
    )
    var r_p01 = _check_src_full(p01, "m5b_r4_i2a_p01.mojo")
    assert_equal(r_p01[0], 1)
    assert_true(_has_str(r_p01[3], "E-MUTATE-IMMUTABLE"))

    var q02 = String(
        "def make_ptr[o: Origin](ref[o] x: Int) -> Pointer[Int, o]:\n"
        "    return Pointer(to=x)\n"
        "def g(x: Int):\n"
        "    var p = make_ptr(x)\n"
        "    p[] = 99\n"
    )
    var r_q02 = _check_src_full(q02, "m5b_r4_i2a_q02.mojo")
    assert_equal(r_q02[0], 1)
    assert_true(_has_str(r_q02[3], "E-MUTATE-IMMUTABLE"))

    var q04 = String(
        "def make_span(ref xs: List[Int]) -> Span[Int, origin_of(xs)]:\n"
        "    return Span(xs)\n"
        "def g(xs: List[Int]):\n"
        "    var s = make_span(xs)\n"
        "    s[0] = 99\n"
    )
    var r_q04 = _check_src_full(q04, "m5b_r4_i2a_q04.mojo")
    assert_equal(r_q04[0], 1)
    assert_true(_has_str(r_q04[3], "E-MUTATE-IMMUTABLE"))

    var z07_imm = String(
        "struct Buf:\n"
        "    var data: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.data = [1]\n"
        "    def as_span(ref self) -> Span[Int, origin_of(self.data)]:\n"
        "        return Span(self.data)\n"
        "def g(b: Buf):\n"
        "    var s = b.as_span()\n"
        "    s[0] = 99\n"
    )
    var r_z07_imm = _check_src_full(z07_imm, "m5b_r4_i2a_z07_imm.mojo")
    assert_equal(r_z07_imm[0], 1)
    assert_true(_has_str(r_z07_imm[3], "E-MUTATE-IMMUTABLE"))

    var z10_imm = String(
        "struct Box:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def as_ptr(ref self) -> Pointer[Self, origin_of(self)]:\n"
        "        return Pointer(to=self)\n"
        "def g(b: Box):\n"
        "    var p = b.as_ptr()\n"
        "    p[].v = 99\n"
    )
    var r_z10_imm = _check_src_full(z10_imm, "m5b_r4_i2a_z10_imm.mojo")
    assert_equal(r_z10_imm[0], 1)
    assert_true(_has_str(r_z10_imm[3], "E-MUTATE-IMMUTABLE"))

    var bare_ref_neg = String(
        "def make_span(ref xs: List[Int]) -> Span[Int, origin_of(xs)]:\n"
        "    return Span(xs)\n"
        "def g(ref xs: List[Int]):\n"
        "    var s = make_span(xs)\n"
        "    s[0] = 99\n"
    )
    var r_br = _check_src_full(bare_ref_neg, "m5b_r4_i2a_bare_ref_neg.mojo")
    assert_equal(r_br[0], 1)
    assert_true(_has_str(r_br[3], "E-MUTATE-IMMUTABLE"))

    var unconstr = String("def bad(s: Span[Int, _]):\n    s[0] = 99\n")
    var r_unc = _check_src_full(unconstr, "m5b_r4_i2a_unconstr.mojo")
    assert_equal(r_unc[0], 1)
    assert_true(_has_str(r_unc[3], "E-MUTATE-IMMUTABLE"))

    var imm_slice = String(
        "def g(xs: List[Int]):\n    var s = xs[0:1]\n    s[0] = 99\n"
    )
    var r_isl = _check_src_full(imm_slice, "m5b_r4_i2a_imm_slice.mojo")
    assert_equal(r_isl[0], 1)
    assert_true(_has_str(r_isl[3], "E-MUTATE-IMMUTABLE"))


def test_m5b_r4_item2b_list_slice_and_unsafe_ptr_exclusivity() raises:
    """R4 Item 2B (BG-R3-2): mutable `List` slices (`xs[0:1]`) and
    `xs.unsafe_ptr()` carry concrete `OriginMutability.mut()` embedded origins,
    emitting `E-EXCLUSIVITY-ALIAS` across direct calls, inline slices, closures,
    HOFs, and polymorphic `Origin` parameters while allowing `Origin[mut=False]`.
    """
    var s01 = String(
        "def take[o: MutOrigin](xs: List[Int], s: Span[Int, o]):\n"
        "    s[0] = 99\n"
        "    _ = len(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var s = xs[0:1]\n"
        "    take(xs, s)\n"
    )
    var r_s01 = _check_src_full(s01, "m5b_r4_i2b_s01.mojo")
    assert_equal(r_s01[0], 1)
    assert_true(_has_str(r_s01[3], "E-EXCLUSIVITY-ALIAS"))

    var s02 = String(
        "def take[o: MutOrigin](xs: List[Int], s: Span[Int, o]):\n"
        "    s[0] = 99\n"
        "    _ = len(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    take(xs, xs[0:1])\n"
    )
    var r_s02 = _check_src_full(s02, "m5b_r4_i2b_s02.mojo")
    assert_equal(r_s02[0], 1)
    assert_true(_has_str(r_s02[3], "E-EXCLUSIVITY-ALIAS"))

    var s03 = String(
        "def foo[F: def() -> None](xs: List[Int], f: F):\n"
        "    f()\n"
        "    _ = len(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var s = xs[0:1]\n"
        "    def cls() {imm s}:\n"
        "        s[0] = 99\n"
        "    foo(xs, cls)\n"
    )
    var r_s03 = _check_src_full(s03, "m5b_r4_i2b_s03.mojo")
    assert_equal(r_s03[0], 1)
    assert_true(_has_str(r_s03[3], "E-EXCLUSIVITY-ALIAS"))

    var s05 = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var p = xs.unsafe_ptr()\n"
        "    def cls(other: List[Int]) {imm p}:\n"
        "        p[0] = 99\n"
        "        _ = len(other)\n"
        "    cls(xs)\n"
    )
    var r_s05 = _check_src_full(s05, "m5b_r4_i2b_s05.mojo")
    assert_equal(r_s05[0], 1)
    assert_true(_has_str(r_s05[3], "E-EXCLUSIVITY-ALIAS"))

    var s06 = String(
        "def foo[F: def() -> None](xs: List[Int], f: F):\n"
        "    f()\n"
        "    _ = len(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var p = xs.unsafe_ptr()\n"
        "    def cls() {imm p}:\n"
        "        p[0] = 99\n"
        "    foo(xs, cls)\n"
    )
    var r_s06 = _check_src_full(s06, "m5b_r4_i2b_s06.mojo")
    assert_equal(r_s06[0], 1)
    assert_true(_has_str(r_s06[3], "E-EXCLUSIVITY-ALIAS"))

    var s07 = String(
        "def take[o: Origin](xs: List[Int], s: Span[Int, o]):\n"
        "    _ = len(xs) + len(s)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var s = xs[0:1]\n"
        "    take(xs, s)\n"
    )
    var r_s07 = _check_src_full(s07, "m5b_r4_i2b_s07.mojo")
    assert_equal(r_s07[0], 1)
    assert_true(_has_str(r_s07[3], "E-EXCLUSIVITY-ALIAS"))

    var q05 = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var s = xs[0:1]\n"
        "    def cls(other: List[Int]) {imm s}:\n"
        "        s[0] = 99\n"
        "        _ = len(other)\n"
        "    cls(xs)\n"
    )
    var r_q05 = _check_src_full(q05, "m5b_r4_i2b_q05.mojo")
    assert_equal(r_q05[0], 1)
    assert_true(_has_str(r_q05[3], "E-EXCLUSIVITY-ALIAS"))

    var pos_imm = String(
        "def take_imm[o: Origin[mut=False]](xs: List[Int], s: Span[Int, o]):\n"
        "    _ = len(xs) + len(s)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        "    var s = xs[0:1]\n"
        "    take_imm(xs, s)\n"
    )
    var r_pos = _check_src_full(pos_imm, "m5b_r4_i2b_pos_imm.mojo")
    assert_equal(r_pos[0], 0)


def test_m5b_r4_item3_indirect_closure_alias() raises:
    """R4 Item 3 (Reviewer Finding 2): indirect local closure aliases
    (`var f = cls; f(xs)` and multi-hop `var f2 = f1; f2(xs)`) propagate
    captured origins in `ExclusivityChecker`, while read-only closures pass.
    """
    var p04 = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    def cls(other: List[Int]) {mut xs}:\n"
        "        xs.append(3)\n"
        "        _ = len(other)\n"
        "    var f = cls\n"
        "    f(xs)\n"
    )
    var r_p04 = _check_src_full(p04, "m5b_r4_i3_p04.mojo")
    assert_equal(r_p04[0], 1)
    assert_true(_has_str(r_p04[3], "E-EXCLUSIVITY-ALIAS"))

    var multihop = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    def cls(other: List[Int]) {mut xs}:\n"
        "        xs.append(3)\n"
        "        _ = len(other)\n"
        "    var f1 = cls\n"
        "    var f2 = f1\n"
        "    f2(xs)\n"
    )
    var r_mh = _check_src_full(multihop, "m5b_r4_i3_multihop.mojo")
    assert_equal(r_mh[0], 1)
    assert_true(_has_str(r_mh[3], "E-EXCLUSIVITY-ALIAS"))

    var pos_ro = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = ImmSpan(xs)\n"
        "    def cls(other: List[Int]) {imm s}:\n"
        "        _ = s[0] + len(other)\n"
        "    var f = cls\n"
        "    f(xs)\n"
    )
    var r_ro = _check_src_full(pos_ro, "m5b_r4_i3_pos_ro.mojo")
    assert_equal(r_ro[0], 0)


def test_m5b_r4_item4_variadic_pack_mutability() raises:
    """R4 Item 4 (Reviewer Finding 3 + BG-R3-3): `mut *args: *Ts` validates
    operand mutability and `VariadicPack` `elt_is_mutable` on unpack, rejecting
    immutable/rvalue/mixed operands while allowing mutable/disjoint forwarding.
    """
    var z01 = String(
        "def f[*Ts: AnyType](mut *args: *Ts):\n"
        "    pass\n"
        "def g(x: Int):\n"
        "    f(x)\n"
    )
    var r_z01 = _check_src_full(z01, "m5b_r4_i4_z01.mojo")
    assert_equal(r_z01[0], 1)
    assert_true(_has_str(r_z01[3], "no-matching-overload"))

    var z02 = String(
        "def f[*Ts: AnyType](mut *args: *Ts):\n"
        "    pass\n"
        "def main():\n"
        "    f(1)\n"
    )
    var r_z02 = _check_src_full(z02, "m5b_r4_i4_z02.mojo")
    assert_equal(r_z02[0], 1)
    assert_true(_has_str(r_z02[3], "no-matching-overload"))

    var z03 = String(
        "def f[*Ts: AnyType](mut *args: *Ts):\n"
        "    pass\n"
        "def g(xs: List[Int]):\n"
        "    f(xs)\n"
    )
    var r_z03 = _check_src_full(z03, "m5b_r4_i4_z03.mojo")
    assert_equal(r_z03[0], 1)
    assert_true(_has_str(r_z03[3], "no-matching-overload"))

    var v02 = String(
        "def inner[*Ts: AnyType](mut *args: *Ts):\n"
        "    pass\n"
        "def outer[*Ts: AnyType](*args: *Ts):\n"
        "    inner(*args)\n"
    )
    var r_v02 = _check_src_full(v02, "m5b_r4_i4_v02.mojo")
    assert_equal(r_v02[0], 1)
    assert_true(_has_str(r_v02[3], "no-matching-overload"))

    var b01 = String(
        "def inner[*Ts: AnyType](mut *args: *Ts):\n"
        "    pass\n"
        "def g(mut a: Int, b: Int):\n"
        "    inner(a, b)\n"
    )
    var r_b01 = _check_src_full(b01, "m5b_r4_i4_b01.mojo")
    assert_equal(r_b01[0], 1)
    assert_true(_has_str(r_b01[3], "no-matching-overload"))

    # Positive controls: mut *args -> mut *args, mut *args -> imm *args, disjoint mut args
    var p13 = String(
        "def inner[*Ts: AnyType](mut *args: *Ts):\n"
        "    pass\n"
        "def outer[*Ts: AnyType](mut *args: *Ts):\n"
        "    inner(*args)\n"
        "def main():\n"
        "    var a = 1\n"
        "    var b = 2\n"
        "    outer(a, b)\n"
    )
    var r_p13 = _check_src_full(p13, "m5b_r4_i4_p13.mojo")
    assert_equal(r_p13[0], 0)

    var mut_to_imm = String(
        "def inner[*Ts: AnyType](*args: *Ts):\n"
        "    pass\n"
        "def outer[*Ts: AnyType](mut *args: *Ts):\n"
        "    inner(*args)\n"
        "def main():\n"
        "    var a = 1\n"
        "    outer(a)\n"
    )
    var r_m2i = _check_src_full(mut_to_imm, "m5b_r4_i4_mut_to_imm.mojo")
    assert_equal(r_m2i[0], 0)


def test_m5b_r4_item5_wrapper_struct_capture_and_alias_hygiene() raises:
    """R4 Item 5 (Reviewer Finding 4 + BG-R3-4 + q07 alias_decl hygiene):
    wrapper structs holding closures preserve `capture_origins` through
    `ir/transform.mojo`, catching `{imm h}` aliasing and interior invalidation
    while allowing read-only wrapper captures and comptime alias captures.
    """
    var p15 = String(
        "struct Holder[F: def() -> None](Movable):\n"
        "    var cb: Self.F\n"
        "    def __init__(out self, var cb: Self.F):\n"
        "        self.cb = cb^\n"
        "    def run(self):\n"
        "        self.cb()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    def c1() {mut xs}:\n"
        "        xs.append(3)\n"
        "    var h = Holder(c1)\n"
        "    def c2(other: List[Int]) {imm h}:\n"
        "        h.run()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_p15 = _check_src_full(p15, "m5b_r4_i5_p15.mojo")
    assert_equal(r_p15[0], 1)
    assert_true(_has_str(r_p15[3], "E-EXCLUSIVITY-ALIAS"))

    var w02 = String(
        "struct Holder[F: def() -> None](Movable):\n"
        "    var cb: Self.F\n"
        "    def __init__(out self, var cb: Self.F):\n"
        "        self.cb = cb^\n"
        "    def run(self):\n"
        "        self.cb()\n"
        "def foo[F: def() -> None](xs: List[Int], f: F):\n"
        "    f()\n"
        "    _ = len(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    def c1() {mut xs}:\n"
        "        xs.append(3)\n"
        "    var h = Holder(c1)\n"
        "    def c2() {imm h}:\n"
        "        h.run()\n"
        "    foo(xs, c2)\n"
    )
    var r_w02 = _check_src_full(w02, "m5b_r4_i5_w02.mojo")
    assert_equal(r_w02[0], 1)
    assert_true(_has_str(r_w02[3], "E-EXCLUSIVITY-ALIAS"))

    var x13 = String(
        "struct Holder[F: def() -> None](Movable):\n"
        "    var cb: Self.F\n"
        "    def __init__(out self, var cb: Self.F):\n"
        "        self.cb = cb^\n"
        "    def run(self):\n"
        "        self.cb()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    ref r = xs[0]\n"
        "    def c1() {mut xs}:\n"
        "        xs.append(3)\n"
        "    var h = Holder(c1)\n"
        "    def c2() {imm h}:\n"
        "        h.run()\n"
        "    c2()\n"
        "    _ = r\n"
    )
    var r_x13 = _check_src_full(x13, "m5b_r4_i5_x13.mojo")
    assert_equal(r_x13[0], 1)
    assert_true(_has_str(r_x13[3], "E-INTERIOR-INVALIDATED"))

    var pos_reader = String(
        "struct Holder[F: def() -> None](Movable):\n"
        "    var cb: Self.F\n"
        "    def __init__(out self, var cb: Self.F):\n"
        "        self.cb = cb^\n"
        "    def run(self):\n"
        "        self.cb()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    def reader() {imm xs}:\n"
        "        _ = len(xs)\n"
        "    var h = Holder(reader)\n"
        "    def c2(other: List[Int]) {imm h}:\n"
        "        h.run()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_pos = _check_src_full(pos_reader, "m5b_r4_i5_pos_reader.mojo")
    assert_equal(r_pos[0], 0)

    var alias_ro = String(
        "def main():\n"
        "    comptime K = 42\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    def cls(other: List[Int]) {imm xs}:\n"
        "        _ = K + len(xs) + len(other)\n"
        "    cls(xs)\n"
    )
    var r_aro = _check_src_full(alias_ro, "m5b_r4_i5_alias_ro.mojo")
    assert_equal(r_aro[0], 0)

    var alias_mut = String(
        "def main():\n"
        "    comptime K = 42\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    def cls(other: List[Int]) {mut xs}:\n"
        "        xs.append(K)\n"
        "        _ = len(other)\n"
        "    cls(xs)\n"
    )
    var r_amut = _check_src_full(alias_mut, "m5b_r4_i5_alias_mut.mojo")
    assert_equal(r_amut[0], 1)
    assert_true(_has_str(r_amut[3], "E-EXCLUSIVITY-ALIAS"))


def test_m5b_r5_bg_r4_1_closure_alias_embedded_origins() raises:
    """R5 Fix 1 (BG-R4-1): indirect local closure aliases (`var f = c1`,
    multi-hop `var f1 = c1; var f2 = f1; var f3 = f2`, 2-level `c0 -> c1 -> f`,
    cross-CFG aliases) captured by an outer closure `c2` propagate promoted
    embedded origins (`Span`, `Pointer`, slice, `unsafe_ptr`) across direct
    call exclusivity, HOF exclusivity, and interior invalidation, while
    preserving read-only `ImmSpan` positive controls."""
    var direct_span = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1() {imm s}:\n"
        "        s[0] = 99\n"
        "    var f = c1\n"
        "    def c2(other: List[Int]) {imm f}:\n"
        "        f()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_dir = _check_src_full(direct_span, "m5b_r5_bg1_direct_span.mojo")
    assert_equal(r_dir[0], 1)
    assert_true(_has_str(r_dir[3], "E-EXCLUSIVITY-ALIAS"))

    var inval_span = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    ref r = xs[0]\n"
        "    var p = Pointer(to=xs)\n"
        "    def c1() {imm p}:\n"
        "        p[].append(3)\n"
        "    var f = c1\n"
        "    def c2() {imm f}:\n"
        "        f()\n"
        "    c2()\n"
        "    _ = r\n"
    )
    var r_inv = _check_src_full(inval_span, "m5b_r5_bg1_inval_span.mojo")
    assert_equal(r_inv[0], 1)
    assert_true(_has_str(r_inv[3], "E-INTERIOR-INVALIDATED"))

    var hof_span = String(
        "def foo[F: def() -> None](xs: List[Int], f: F):\n"
        "    _ = len(xs)\n"
        "    f()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1() {imm s}:\n"
        "        s[0] = 99\n"
        "    var f = c1\n"
        "    def c2() {imm f}:\n"
        "        f()\n"
        "    foo(xs, c2)\n"
    )
    var r_hof = _check_src_full(hof_span, "m5b_r5_bg1_hof_span.mojo")
    assert_equal(r_hof[0], 1)
    assert_true(_has_str(r_hof[3], "E-EXCLUSIVITY-ALIAS"))

    var ptr_src = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var p = Pointer(to=xs)\n"
        "    def c1() {imm p}:\n"
        "        p[][0] = 99\n"
        "    var f = c1\n"
        "    def c2(other: List[Int]) {imm f}:\n"
        "        f()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_ptr = _check_src_full(ptr_src, "m5b_r5_bg1_ptr.mojo")
    assert_equal(r_ptr[0], 1)
    assert_true(_has_str(r_ptr[3], "E-EXCLUSIVITY-ALIAS"))

    var slice_src = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var sl = xs[0:1]\n"
        "    def c1() {imm sl}:\n"
        "        sl[0] = 99\n"
        "    var f = c1\n"
        "    def c2(other: List[Int]) {imm f}:\n"
        "        f()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_sl = _check_src_full(slice_src, "m5b_r5_bg1_slice.mojo")
    assert_equal(r_sl[0], 1)
    assert_true(_has_str(r_sl[3], "E-EXCLUSIVITY-ALIAS"))

    var uptr_src = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var p = xs.unsafe_ptr()\n"
        "    def c1() {imm p}:\n"
        "        p[0] = 99\n"
        "    var f = c1\n"
        "    def c2(other: List[Int]) {imm f}:\n"
        "        f()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_up = _check_src_full(uptr_src, "m5b_r5_bg1_unsafe_ptr.mojo")
    assert_equal(r_up[0], 1)
    assert_true(_has_str(r_up[3], "E-EXCLUSIVITY-ALIAS"))

    var two_level = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c0() {imm s}:\n"
        "        s[0] = 99\n"
        "    def c1() {imm c0}:\n"
        "        c0()\n"
        "    var f = c1\n"
        "    def c2(other: List[Int]) {imm f}:\n"
        "        f()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_2l = _check_src_full(two_level, "m5b_r5_bg1_2level.mojo")
    assert_equal(r_2l[0], 1)
    assert_true(_has_str(r_2l[3], "E-EXCLUSIVITY-ALIAS"))

    var three_hop = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1() {imm s}:\n"
        "        s[0] = 99\n"
        "    var f1 = c1\n"
        "    var f2 = f1\n"
        "    var f3 = f2\n"
        "    def c2(other: List[Int]) {imm f3}:\n"
        "        f3()\n"
        "        _ = len(other)\n"
        "    var g = c2\n"
        "    g(xs)\n"
    )
    var r_3h = _check_src_full(three_hop, "m5b_r5_bg1_3hop.mojo")
    assert_equal(r_3h[0], 1)
    assert_true(_has_str(r_3h[3], "E-EXCLUSIVITY-ALIAS"))

    var two_hop_inval = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    ref r = xs[0]\n"
        "    var p = Pointer(to=xs)\n"
        "    def c1() {imm p}:\n"
        "        p[].append(3)\n"
        "    var f1 = c1\n"
        "    var f2 = f1\n"
        "    def c2() {imm f2}:\n"
        "        f2()\n"
        "    c2()\n"
        "    _ = r\n"
    )
    var r_2hi = _check_src_full(two_hop_inval, "m5b_r5_bg1_2hop_inval.mojo")
    assert_equal(r_2hi[0], 1)
    assert_true(_has_str(r_2hi[3], "E-INTERIOR-INVALIDATED"))

    var pos_imm = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = ImmSpan(xs)\n"
        "    def c1() {imm s}:\n"
        "        _ = s[0]\n"
        "    var f = c1\n"
        "    def c2(other: List[Int]) {imm f}:\n"
        "        f()\n"
        "        _ = len(other)\n"
        "    c2(xs)\n"
    )
    var r_pos = _check_src_full(pos_imm, "m5b_r5_bg1_pos_imm_span.mojo")
    assert_equal(r_pos[0], 0)


def test_m5b_r5_bg_r4_2_bound_origin_slot_validation() raises:
    """R5 Fix 2 (BG-R4-2): already-bound `[o: Origin]` / `[o: MutOrigin]` /
    `[o: ImmOrigin]` `ref[o]` slots validate mutability and `OriginArena.covers`
    across explicit bindings (`id[origin_of(x)](...)`) and multi-arg inferred
    bindings (`pick[o: Origin](ref[o] a, ref[o] b)`), rejecting immutable args,
    rvalues, and distinct/forged origins while preserving same-origin, explicit
    union, `mut -> imm` widening, `AnyOrigin`, and generic forwarding controls.
    """
    var e1 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def g(y: Int):\n"
        "    var x = 1\n"
        "    id[origin_of(x)](y) = 42\n"
    )
    assert_equal(_check_src_full(e1, "m5b_r5_bg2_e1.mojo")[0], 1)

    var e2 = String(
        "def make_span[o: Origin](ref[o] xs: List[Int]) -> Span[Int, o]:\n"
        "    return Span(xs)\n"
        "def g(ys: List[Int]):\n"
        "    var xs: List[Int] = [1]\n"
        "    var s = make_span[origin_of(xs)](ys)\n"
        "    s[0] = 99\n"
    )
    assert_equal(_check_src_full(e2, "m5b_r5_bg2_e2.mojo")[0], 1)

    var e3 = String(
        "def id[o: MutOrigin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def g(y: Int):\n"
        "    var x = 1\n"
        "    id[origin_of(x)](y) = 42\n"
    )
    assert_equal(_check_src_full(e3, "m5b_r5_bg2_e3.mojo")[0], 1)

    var e4 = String(
        "def pick[o: Origin](ref[o] a: Int, ref[o] b: Int, c: Bool) -> ref[o]"
        " Int:\n    if c:\n        return a\n    return b\ndef g(y: Int):\n   "
        " var x = 1\n    pick(x, y, False) = 42\n"
    )
    assert_equal(_check_src_full(e4, "m5b_r5_bg2_e4.mojo")[0], 1)

    var e4b = String(
        "def pick[o: Origin](ref[o] a: Int, ref[o] b: Int, c: Bool) -> ref[o]"
        " Int:\n    if c:\n        return a\n    return b\ndef main():\n    var"
        " x = 1\n    var y = 2\n    pick(x, y, True) = 42\n"
    )
    assert_equal(_check_src_full(e4b, "m5b_r5_bg2_e4b.mojo")[0], 1)

    var e5 = String(
        "def pick_span[o: Origin](ref[o] a: List[Int], ref[o] b: List[Int], c:"
        " Bool) -> Span[Int, o]:\n    if c:\n        return Span(a)\n    return"
        " Span(b)\ndef g(ys: List[Int]):\n    var xs: List[Int] = [1]\n    var"
        " s = pick_span(xs, ys, False)\n    s[0] = 99\n"
    )
    assert_equal(_check_src_full(e5, "m5b_r5_bg2_e5.mojo")[0], 1)

    var e6 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    id[origin_of(x)](123) = 42\n"
    )
    assert_equal(_check_src_full(e6, "m5b_r5_bg2_e6.mojo")[0], 1)

    var e10 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    id[origin_of(x)](y) = 42\n"
    )
    assert_equal(_check_src_full(e10, "m5b_r5_bg2_e10.mojo")[0], 1)

    var g4 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def bump2(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 2\n"
        "def main():\n"
        "    var x = 1\n"
        "    var y = 2\n"
        "    bump2(id[origin_of(x)](y), y)\n"
    )
    var r_g4 = _check_src_full(g4, "m5b_r5_bg2_g4.mojo")
    assert_equal(r_g4[0], 1)
    assert_true(_has_str(r_g4[3], "no-matching-overload"))

    var m1 = String(
        "struct S:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def id[o: Origin](self, ref[o] a: Int) -> ref[o] Int:\n"
        "        return a\n"
        "def g(y: Int):\n"
        "    var s = S(0)\n"
        "    var x = 1\n"
        "    s.id[origin_of(x)](y) = 42\n"
    )
    assert_equal(_check_src_full(m1, "m5b_r5_bg2_m1.mojo")[0], 1)

    # Positive controls
    var pos_same = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n    return a\ndef"
        " make_span[o: Origin](ref[o] xs: List[Int]) -> Span[Int, o]:\n   "
        " return Span(xs)\ndef pick[o: Origin](ref[o] a: Int, ref[o] b: Int, c:"
        " Bool) -> ref[o] Int:\n    if c:\n        return a\n    return b\ndef"
        " read_ref[o: ImmOrigin](ref[o] a: Int) -> Int:\n    return a\ndef"
        " read_origin[o: Origin](ref[o] a: Int) -> Int:\n    return a\ndef"
        " inner[o: Origin](ref[o] a: Int) -> ref[o] Int:\n    return a\ndef"
        " outer[o: Origin](ref[o] a: Int) -> ref[o] Int:\n    return"
        " inner[o](a)\ndef main():\n    var x = 1\n    var y = 2\n   "
        " id[origin_of(x)](x) = 42\n    pick[origin_of(x, y)](x, y, True) ="
        " 42\n    var xs: List[Int] = [1]\n    var s ="
        " make_span[origin_of(xs)](xs)\n    s[0] = 99\n    var v1 ="
        " read_ref[origin_of(x)](x)\n    var v2 ="
        " read_ref[ImmOrigin(origin_of(x))](x)\n    var v3 ="
        " read_origin[ImmOrigin(origin_of(x))](x)\n    var v4 ="
        " read_ref[ImmutAnyOrigin](123)\n    outer(x) = 7\n    _ = v1 + v2 + v3"
        " + v4\n"
    )
    assert_equal(
        _check_src_full(pos_same, "m5b_r5_bg2_pos_controls.mojo")[0], 0
    )


def test_m5b_r6_bg1_cross_cfg_closure_and_wrapper_alias_promotion() raises:
    """BG-R5-1: Cross-CFG direct, HOF, invalidation, and wrapper uses of outer
    closure/wrapper aliases (`var f = c1`, `var h = Holder(c1)`) inside nested
    functions must propagate promoted embedded origins while preserving all
    read-only `ImmSpan` positive controls and non-closure sibling origins.
    """
    var holder_def = String(
        "struct Holder[F: Copyable & def() -> None](Copyable):\n"
        "    var f: Self.F\n"
        "    def __init__(out self, var f: Self.F):\n"
        "        self.f = f^\n"
        "    def call(self):\n"
        "        self.f()\n"
    )

    # D01: cross-CFG direct call `f(xs)` inside `mid`
    var d01 = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1(other: List[Int]) {imm s}:\n"
        "        s[0] = 99\n"
        "        _ = len(other)\n"
        "    var f = c1\n"
        "    def mid() {imm f, mut xs}:\n"
        "        f(xs)\n"
        "    mid()\n"
    )
    var r_d01 = _check_src_full(d01, "m5b_r6_bg1_d01.mojo")
    assert_equal(r_d01[0], 1)
    assert_true(_has_str(r_d01[3], "E-EXCLUSIVITY-ALIAS"))

    # B03: cross-CFG HOF `foo(xs, f)` inside `mid`
    var b03 = String(
        "def foo[F: def() -> None](xs: List[Int], f: F):\n"
        "    _ = len(xs)\n"
        "    f()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1() {imm s}:\n"
        "        s[0] = 99\n"
        "    var f = c1\n"
        "    def mid() {imm f, mut xs}:\n"
        "        foo(xs, f)\n"
        "    mid()\n"
    )
    var r_b03 = _check_src_full(b03, "m5b_r6_bg1_b03.mojo")
    assert_equal(r_b03[0], 1)
    assert_true(_has_str(r_b03[3], "E-EXCLUSIVITY-ALIAS"))

    # D02: cross-CFG interior invalidation `ref r = xs[0]; f(); _ = r` in `mid`
    var d02 = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var p = Pointer(to=xs)\n"
        "    def c1() {imm p}:\n"
        "        p[].append(3)\n"
        "    var f = c1\n"
        "    def mid() {imm f, mut xs}:\n"
        "        ref r = xs[0]\n"
        "        f()\n"
        "        _ = r\n"
        "    mid()\n"
    )
    var r_d02 = _check_src_full(d02, "m5b_r6_bg1_d02.mojo")
    assert_equal(r_d02[0], 1)
    assert_true(_has_str(r_d02[3], "E-INTERIOR-INVALIDATED"))

    # B01: cross-CFG `var h = Holder(f); def c2 {imm h}; c2(xs)` in `mid`
    var b01 = holder_def + String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1() {imm s}:\n"
        "        s[0] = 99\n"
        "    var f = c1\n"
        "    def mid() {imm f, mut xs}:\n"
        "        var h = Holder(f)\n"
        "        def c2(other: List[Int]) {imm h}:\n"
        "            h.call()\n"
        "            _ = len(other)\n"
        "        c2(xs)\n"
        "    mid()\n"
    )
    var r_b01 = _check_src_full(b01, "m5b_r6_bg1_b01.mojo")
    assert_equal(r_b01[0], 1)
    assert_true(_has_str(r_b01[3], "E-EXCLUSIVITY-ALIAS"))

    # B02: cross-CFG `var t = (f, 1); def c2 {imm t}; c2(xs)` in `mid`
    var b02 = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1() {imm s}:\n"
        "        s[0] = 99\n"
        "    var f = c1\n"
        "    def mid() {imm f, mut xs}:\n"
        "        var t = (f, 1)\n"
        "        def c2(other: List[Int]) {imm t}:\n"
        "            t[0]()\n"
        "            _ = len(other)\n"
        "        c2(xs)\n"
        "    mid()\n"
    )
    var r_b02 = _check_src_full(b02, "m5b_r6_bg1_b02.mojo")
    assert_equal(r_b02[0], 1)
    assert_true(_has_str(r_b02[3], "E-EXCLUSIVITY-ALIAS"))

    # D03: cross-CFG outer wrapper `var h = Holder(c1)` -> `foo_h(xs, h)` in `mid`
    var d03 = holder_def + String(
        "def foo_h[F: Copyable & def() -> None](xs: List[Int], h: Holder[F]):\n"
        "    _ = len(xs)\n"
        "    h.call()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1() {imm s}:\n"
        "        s[0] = 99\n"
        "    var h = Holder(c1)\n"
        "    def mid() {imm h, mut xs}:\n"
        "        foo_h(xs, h)\n"
        "    mid()\n"
    )
    var r_d03 = _check_src_full(d03, "m5b_r6_bg1_d03.mojo")
    assert_equal(r_d03[0], 1)
    assert_true(_has_str(r_d03[3], "E-EXCLUSIVITY-ALIAS"))

    # Multi-hop 3-level cross-CFG alias chain & outer wrapper invalidation
    var mhop = String(
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = Span(xs)\n"
        "    def c1(other: List[Int]) {imm s}:\n"
        "        s[0] = 99\n"
        "        _ = len(other)\n"
        "    var f1 = c1\n"
        "    def mid1() {imm f1, mut xs}:\n"
        "        var f2 = f1\n"
        "        def mid2() {imm f2, mut xs}:\n"
        "            f2(xs)\n"
        "        mid2()\n"
        "    mid1()\n"
    )
    var r_mhop = _check_src_full(mhop, "m5b_r6_bg1_mhop.mojo")
    assert_equal(r_mhop[0], 1)
    assert_true(_has_str(r_mhop[3], "E-EXCLUSIVITY-ALIAS"))

    # Mixed tuple wrapper `(c1, Span(ys))`: preserves BOTH `Span(ys)` AND `c1`'s `xs`
    var mixed_ys = String(
        "def foo_t[F: Copyable & def() -> None, o: MutOrigin]("
        "ys: List[Int], t: Tuple[F, Span[Int, o]]):\n"
        "    _ = len(ys)\n"
        "    t[0]()\n"
        "    t[1][0] = 7\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var ys: List[Int] = [3, 4]\n"
        "    var sx = Span(xs)\n"
        "    var sy = Span(ys)\n"
        "    def c1() {imm sx}:\n"
        "        sx[0] = 99\n"
        "    var t = (c1, sy)\n"
        "    def mid() {imm t, mut ys}:\n"
        "        foo_t(ys, t)\n"
        "    mid()\n"
    )
    var r_mix = _check_src_full(mixed_ys, "m5b_r6_bg1_mixed_ys.mojo")
    assert_equal(r_mix[0], 1)
    assert_true(_has_str(r_mix[3], "E-EXCLUSIVITY-ALIAS"))

    # Positive controls: D08, D09, B15 (`ImmSpan` read-only closures & Holder in `mid`)
    var pos_ro = holder_def + String(
        "def foo[F: def() -> None](xs: List[Int], f: F):\n"
        "    _ = len(xs)\n"
        "    f()\n"
        "def foo_h[F: Copyable & def() -> None](xs: List[Int], h: Holder[F]):\n"
        "    _ = len(xs)\n"
        "    h.call()\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var ys: List[Int] = [3, 4]\n"
        "    var s = ImmSpan(xs)\n"
        "    var sm = Span(xs)\n"
        "    def reader(other: List[Int]) {imm s}:\n"
        "        _ = s[0] + len(other)\n"
        "    def reader0() {imm s}:\n"
        "        _ = s[0]\n"
        "    def writer(other: List[Int]) {imm sm}:\n"
        "        sm[0] = 99\n"
        "        _ = len(other)\n"
        "    var f = reader\n"
        "    var f0 = reader0\n"
        "    var fw = writer\n"
        "    var h_out = Holder(reader0)\n"
        "    def mid() {imm f, imm f0, imm fw, imm h_out, mut xs, mut ys}:\n"
        "        f(xs)\n"
        "        foo(xs, f0)\n"
        "        ref r = xs[0]\n"
        "        f0()\n"
        "        h_out.call()\n"
        "        _ = r\n"
        "        var h = Holder(f0)\n"
        "        def c2(other: List[Int]) {imm h}:\n"
        "            h.call()\n"
        "            _ = len(other)\n"
        "        c2(xs)\n"
        "        foo_h(xs, h_out)\n"
        "        fw(ys)\n"
        "    mid()\n"
    )
    assert_equal(_check_src_full(pos_ro, "m5b_r6_bg1_pos_controls.mojo")[0], 0)


def test_m5b_r6_bg2_explicit_immut_any_origin_polymorphic_preservation() raises:
    """BG-R5-2: Explicit `[ImmutAnyOrigin]` passed to polymorphic `[o: Origin]`
    functions must preserve immutability in returned `ref[o]` / `Span[Int, o]` /
    `Pointer[Int, o]` without being overwritten by mutable runtime arg origins,
    while allowing read-only uses, `[MutAnyOrigin]`, and concrete `origin_of`.
    """
    # C02: `id[ImmutAnyOrigin](x) = 42`
    var c02 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    id[ImmutAnyOrigin](x) = 42\n"
    )
    var r_c02 = _check_src_full(c02, "m5b_r6_bg2_c02.mojo")
    assert_equal(r_c02[0], 1)
    assert_true(_has_str(r_c02[3], "E-MUTATE-IMMUTABLE"))

    # p13: `ref r = id[ImmutAnyOrigin](x); r = 42`
    var p13 = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def main():\n"
        "    var x = 1\n"
        "    ref r = id[ImmutAnyOrigin](x)\n"
        "    r = 42\n"
    )
    var r_p13 = _check_src_full(p13, "m5b_r6_bg2_p13.mojo")
    assert_equal(r_p13[0], 1)
    assert_true(_has_str(r_p13[3], "E-MUTATE-IMMUTABLE"))

    # C06: `var s = make_span[ImmutAnyOrigin](xs); s[0] = 99`
    var c06 = String(
        "def make_span[o: Origin](ref[o] xs: List[Int]) -> Span[Int, o]:\n"
        "    return Span(xs)\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var s = make_span[ImmutAnyOrigin](xs)\n"
        "    s[0] = 99\n"
    )
    var r_c06 = _check_src_full(c06, "m5b_r6_bg2_c06.mojo")
    assert_equal(r_c06[0], 1)
    assert_true(_has_str(r_c06[3], "E-MUTATE-IMMUTABLE"))

    # `make_ptr[ImmutAnyOrigin](x)[] = 99` and `var p = ...; p[] = 99`
    var ptr_direct = String(
        "def make_ptr[o: Origin](ref[o] x: Int) -> Pointer[Int, o]:\n"
        "    return Pointer(to=x)\n"
        "def main():\n"
        "    var x = 1\n"
        "    make_ptr[ImmutAnyOrigin](x)[] = 99\n"
    )
    var r_ptrd = _check_src_full(ptr_direct, "m5b_r6_bg2_ptr_direct.mojo")
    assert_equal(r_ptrd[0], 1)
    assert_true(_has_str(r_ptrd[3], "E-MUTATE-IMMUTABLE"))

    var ptr_ref = String(
        "def make_ptr[o: Origin](ref[o] x: Int) -> Pointer[Int, o]:\n"
        "    return Pointer(to=x)\n"
        "def main():\n"
        "    var x = 1\n"
        "    var p = make_ptr[ImmutAnyOrigin](x)\n"
        "    ref r = p[]\n"
        "    r = 99\n"
    )
    var r_ptrr = _check_src_full(ptr_ref, "m5b_r6_bg2_ptr_ref.mojo")
    assert_equal(r_ptrr[0], 1)
    assert_true(_has_str(r_ptrr[3], "E-MUTATE-IMMUTABLE"))

    # Passing `id[ImmutAnyOrigin](x)` to a `mut` parameter must also fail
    var pass_mut = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def bump(mut a: Int):\n"
        "    a += 1\n"
        "def main():\n"
        "    var x = 1\n"
        "    bump(id[ImmutAnyOrigin](x))\n"
    )
    assert_equal(_check_src_full(pass_mut, "m5b_r6_bg2_pass_mut.mojo")[0], 1)

    # Positive controls: read-only ImmutAnyOrigin, mutable MutAnyOrigin, concrete origin_of
    var pos = String(
        "def id[o: Origin](ref[o] a: Int) -> ref[o] Int:\n"
        "    return a\n"
        "def make_span[o: Origin](ref[o] xs: List[Int]) -> Span[Int, o]:\n"
        "    return Span(xs)\n"
        "def make_ptr[o: Origin](ref[o] x: Int) -> Pointer[Int, o]:\n"
        "    return Pointer(to=x)\n"
        "def main():\n"
        "    var x = 1\n"
        "    var xs: List[Int] = [1, 2]\n"
        "    var v1 = id[ImmutAnyOrigin](x)\n"
        "    ref r1 = id[ImmutAnyOrigin](x)\n"
        "    var s1 = make_span[ImmutAnyOrigin](xs)\n"
        "    var p1 = make_ptr[ImmutAnyOrigin](x)\n"
        "    _ = v1 + r1 + s1[0] + p1[]\n"
        "    id[MutAnyOrigin](x) = 42\n"
        "    var s2 = make_span[MutAnyOrigin](xs)\n"
        "    s2[0] = 99\n"
        "    make_ptr[MutAnyOrigin](x)[] = 77\n"
        "    id[origin_of(x)](x) = 10\n"
        "    var s3 = make_span[origin_of(xs)](xs)\n"
        "    s3[0] = 20\n"
        "    make_ptr[origin_of(x)](x)[] = 30\n"
    )
    assert_equal(_check_src_full(pos, "m5b_r6_bg2_pos_controls.mojo")[0], 0)


def test_m5b_mojo130_interior_origin_field_and_reg_passable_hint() raises:
    """Mojo 1.3.0 origin parity:
    1. Struct field cannot name an interior origin not named by the struct's
       own type (`E-HIDDEN-INTERIOR-ORIGIN-FIELD`), while declared origins pass.
    2. `E-REG-PASSABLE-ORIGIN-RET` emits `MutOrigin` hint on `mut` arg,
       `ImmOrigin` hint on `imm` arg, and NO `ref` hint on owned `var` arg.
    """
    # 1. Hidden interior origin field rejected
    var hidden_neg = String(
        "struct HiddenElementPointer[origin: MutOrigin]:\n    var ptr:"
        ' Pointer[Int, Self.origin._get_owned_interior["element"]]\n'
    )
    var r_hn = _check_src_full(hidden_neg, "m5b_mojo130_hidden_field_neg.mojo")
    assert_equal(r_hn[0], 1)
    assert_true(_has_str(r_hn[3], "E-HIDDEN-INTERIOR-ORIGIN-FIELD"))

    var valid_ptrs = String(
        "struct TwoPointers[a: MutOrigin, b: MutOrigin]:\n"
        "    var p1: Pointer[Int, Self.a]\n"
        "    var p2: Pointer[Int, Self.b]\n"
    )
    var r_vp = _check_src_full(valid_ptrs, "m5b_mojo130_two_ptrs_pos.mojo")
    assert_equal(r_vp[0], 0)
    assert_equal(r_vp[1], 0)

    # 2. `E-REG-PASSABLE-ORIGIN-RET` hint precision per argument convention
    var mut_ret = String(
        "def bad_mut(mut x: Int) -> Pointer[Int, origin_of(x)]:\n"
        "    return Pointer(to=x)\n"
    )
    var r_mr = _check_src_full(mut_ret, "m5b_mojo130_rp_mut_hint.mojo")
    assert_equal(r_mr[0], 1)
    assert_true(_has_str(r_mr[3], "E-REG-PASSABLE-ORIGIN-RET"))
    assert_true(_has_substr(r_mr[4], "MutOrigin"))
    assert_false(_has_substr(r_mr[4], "ImmOrigin"))

    var imm_ret = String(
        "def bad_imm(x: Int) -> Pointer[Int, origin_of(x)]:\n"
        "    return Pointer(to=x)\n"
    )
    var r_ir = _check_src_full(imm_ret, "m5b_mojo130_rp_imm_hint.mojo")
    assert_equal(r_ir[0], 1)
    assert_true(_has_str(r_ir[3], "E-REG-PASSABLE-ORIGIN-RET"))
    assert_true(_has_substr(r_ir[4], "ImmOrigin"))
    assert_false(_has_substr(r_ir[4], "MutOrigin"))

    var own_ret = String(
        "def bad_own(var x: Int) -> Pointer[Int, origin_of(x)]:\n"
        "    return Pointer(to=x)\n"
    )
    var r_or = _check_src_full(own_ret, "m5b_mojo130_rp_own_no_hint.mojo")
    assert_equal(r_or[0], 1)
    assert_true(_has_str(r_or[3], "E-REG-PASSABLE-ORIGIN-RET"))
    assert_false(_has_substr(r_or[4], "MutOrigin"))
    assert_false(_has_substr(r_or[4], "ImmOrigin"))


def test_m9_origin_element_exclusivity_symbolic_where_and_interior() raises:
    """M9 Wave 1: Element-specific exclusivity (`Tuple` & `VariadicPack`),
    symbolic index disjointness via `WhereAssumptionSet`, and accurate
    `origin_element` interior invalidation without disjoint false positives."""
    # 1. Tuple concrete elements: disjoint PASS, same FAIL, whole vs elem FAIL
    var r_tup_ok = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    var tmp = a\n"
            "    a = b\n"
            "    b = tmp\n"
            "def main():\n"
            "    var tup = (1, 2)\n"
            "    swap(tup[0], tup[1])\n"
        ),
        "m9_tup_disjoint.mojo",
    )
    assert_equal(r_tup_ok[0], 0)
    assert_equal(r_tup_ok[1], 0)

    var r_tup_same = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    pass\n"
            "def main():\n"
            "    var tup = (1, 2)\n"
            "    swap(tup[0], tup[0])\n"
        ),
        "m9_tup_same.mojo",
    )
    assert_equal(r_tup_same[1], 1)
    assert_true(_has_str(r_tup_same[3], "E-EXCLUSIVITY-ALIAS"))

    var r_tup_whole = _check_src_full(
        (
            "def f(mut t: Tuple[Int, Int], mut x: Int):\n"
            "    pass\n"
            "def main():\n"
            "    var tup = (1, 2)\n"
            "    f(tup, tup[0])\n"
        ),
        "m9_tup_whole_mut.mojo",
    )
    assert_equal(r_tup_whole[1], 1)
    assert_true(_has_str(r_tup_whole[3], "E-EXCLUSIVITY-ALIAS"))

    var r_tup_imm_nontriv = _check_src_full(
        (
            "def f(t: Tuple[String, String], mut x: String):\n"
            "    pass\n"
            "def main():\n"
            '    var tup = (String("a"), String("b"))\n'
            "    f(tup, tup[0])\n"
        ),
        "m9_tup_whole_imm.mojo",
    )
    assert_equal(r_tup_imm_nontriv[1], 1)
    assert_true(_has_str(r_tup_imm_nontriv[3], "E-EXCLUSIVITY-ALIAS"))

    # 2. Variadic pack concrete elements: disjoint PASS, same FAIL, elem vs *pack FAIL
    var r_pack_ok = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    pass\n"
            "def f(mut *pack: Int):\n"
            "    swap(pack[0], pack[1])\n"
        ),
        "m9_pack_disjoint.mojo",
    )
    assert_equal(r_pack_ok[0], 0)
    assert_equal(r_pack_ok[1], 0)

    var r_pack_same = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    pass\n"
            "def f(mut *pack: Int):\n"
            "    swap(pack[0], pack[0])\n"
        ),
        "m9_pack_same.mojo",
    )
    assert_equal(r_pack_same[1], 1)
    assert_true(_has_str(r_pack_same[3], "E-EXCLUSIVITY-ALIAS"))

    var r_pack_unpack = _check_src_full(
        (
            "def g(mut a: Int, mut *rest: Int):\n"
            "    pass\n"
            "def f(mut *pack: Int):\n"
            "    g(pack[0], *pack)\n"
        ),
        "m9_pack_unpack.mojo",
    )
    assert_equal(r_pack_unpack[1], 1)
    assert_true(_has_str(r_pack_unpack[3], "E-EXCLUSIVITY-ALIAS"))

    # 3. Symbolic index overlap querying `WhereAssumptionSet`:
    #    `where i != j` PASS, without `where i != j` FAIL (`pack` & `Tuple`)
    var r_psym_ok = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    pass\n"
            "def f[i: Int, j: Int](mut *pack: Int) where i != j:\n"
            "    swap(pack[i], pack[j])\n"
        ),
        "m9_pack_sym_ne.mojo",
    )
    assert_equal(r_psym_ok[0], 0)
    assert_equal(r_psym_ok[1], 0)

    var r_psym_bad = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    pass\n"
            "def f[i: Int, j: Int](mut *pack: Int):\n"
            "    swap(pack[i], pack[j])\n"
        ),
        "m9_pack_sym_overlap.mojo",
    )
    assert_equal(r_psym_bad[1], 1)
    assert_true(_has_str(r_psym_bad[3], "E-EXCLUSIVITY-ALIAS"))

    var r_psym_gt_ok = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    pass\n"
            "def f[i: Int](mut *pack: Int) where i > 0:\n"
            "    swap(pack[i], pack[0])\n"
        ),
        "m9_pack_sym_gt.mojo",
    )
    assert_equal(r_psym_gt_ok[0], 0)
    assert_equal(r_psym_gt_ok[1], 0)

    var r_tsym_ok = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n    pass\ndef f[i: Int, j:"
            " Int](mut tup: Tuple[Int, Int, Int]) where i != j:\n   "
            " swap(tup[i], tup[j])\n"
        ),
        "m9_tup_sym_ne.mojo",
    )
    assert_equal(r_tsym_ok[0], 0)
    assert_equal(r_tsym_ok[1], 0)

    var r_tsym_bad = _check_src_full(
        (
            "def swap(mut a: Int, mut b: Int):\n"
            "    pass\n"
            "def f[i: Int, j: Int](mut tup: Tuple[Int, Int, Int]):\n"
            "    swap(tup[i], tup[j])\n"
        ),
        "m9_tup_sym_overlap.mojo",
    )
    assert_equal(r_tsym_bad[1], 1)
    assert_true(_has_str(r_tsym_bad[3], "E-EXCLUSIVITY-ALIAS"))

    # 4. Interior invalidation on `Tuple` & `VariadicPack` with `origin_element`
    var r_int_tup_ok = _check_src_full(
        (
            "def main():\n"
            "    var l0: List[Int] = [1, 2]\n"
            "    var l1: List[Int] = [3, 4]\n"
            "    var t = (l0^, l1^)\n"
            "    var p = Pointer(to=t[0][0])\n"
            "    t[1].append(5)\n"
            "    _ = p[]\n"
        ),
        "m9_int_tup_ok.mojo",
    )
    assert_equal(r_int_tup_ok[0], 0)
    assert_equal(r_int_tup_ok[1], 0)

    var r_int_tup_same = _check_src_full(
        (
            "def main():\n"
            "    var l0: List[Int] = [1, 2]\n"
            "    var l1: List[Int] = [3, 4]\n"
            "    var t = (l0^, l1^)\n"
            "    var p = Pointer(to=t[0][0])\n"
            "    t[0].append(5)\n"
            "    _ = p[]\n"
        ),
        "m9_int_tup_same.mojo",
    )
    assert_equal(r_int_tup_same[1], 1)
    assert_true(_has_str(r_int_tup_same[3], "E-INTERIOR-INVALIDATED"))

    var r_int_tup_whole = _check_src_full(
        (
            "def main():\n"
            "    var l0: List[Int] = [1, 2]\n"
            "    var l1: List[Int] = [3, 4]\n"
            "    var t = (l0^, l1^)\n"
            "    var p = Pointer(to=t[0][0])\n"
            "    var n0: List[Int] = [9]\n"
            "    var n1: List[Int] = [10]\n"
            "    t = (n0^, n1^)\n"
            "    _ = p[]\n"
        ),
        "m9_int_tup_whole.mojo",
    )
    assert_equal(r_int_tup_whole[1], 1)
    assert_true(_has_str(r_int_tup_whole[3], "E-INTERIOR-INVALIDATED"))

    var r_int_pack_ok = _check_src_full(
        (
            "def f(mut *pack: List[Int]):\n"
            "    var p = Pointer(to=pack[0][0])\n"
            "    pack[1].append(5)\n"
            "    _ = p[]\n"
        ),
        "m9_int_pack_ok.mojo",
    )
    assert_equal(r_int_pack_ok[0], 0)
    assert_equal(r_int_pack_ok[1], 0)

    var r_int_pack_same = _check_src_full(
        (
            "def f(mut *pack: List[Int]):\n"
            "    var p = Pointer(to=pack[0][0])\n"
            "    pack[0].append(5)\n"
            "    _ = p[]\n"
        ),
        "m9_int_pack_same.mojo",
    )
    assert_equal(r_int_pack_same[1], 1)
    assert_true(_has_str(r_int_pack_same[3], "E-INTERIOR-INVALIDATED"))

    var r_int_psym_ok = _check_src_full(
        (
            "def f[i: Int, j: Int](mut *pack: List[Int]) where i != j:\n"
            "    var p = Pointer(to=pack[i][0])\n"
            "    pack[j].append(5)\n"
            "    _ = p[]\n"
        ),
        "m9_int_psym_ok.mojo",
    )
    assert_equal(r_int_psym_ok[0], 0)
    assert_equal(r_int_psym_ok[1], 0)

    var r_int_psym_bad = _check_src_full(
        (
            "def f[i: Int, j: Int](mut *pack: List[Int]):\n"
            "    var p = Pointer(to=pack[i][0])\n"
            "    pack[j].append(5)\n"
            "    _ = p[]\n"
        ),
        "m9_int_psym_bad.mojo",
    )
    assert_equal(r_int_psym_bad[1], 1)
    assert_true(_has_str(r_int_psym_bad[3], "E-INTERIOR-INVALIDATED"))

    # 5. Direct `ExclusivityChecker.check_origin_access_ctx` symbolic overlap test
    var arena = OriginArena()
    var exprs = ParamExprStore()
    var types = TypeArena()
    var traits = TraitRefArena()
    var idx_tid = types.intern(TypeKind.mlir_index_type())
    var pe_i = exprs.intern(ParamExprNode.param_decl_ref(DeclId(80), idx_tid))
    var pe_j = exprs.intern(ParamExprNode.param_decl_ref(DeclId(81), idx_tid))
    var pack_o = arena.intern_param_decl_ref(DeclId(82), OriginMutability.mut())
    var oi = variadic_pack_element_origin_pe(
        arena, pack_o, pe_i, OriginMutability.mut()
    )
    var oj = variadic_pack_element_origin_pe(
        arena, pack_o, pe_j, OriginMutability.mut()
    )
    var ctx_no = EvalContext()
    var chk_no = ExclusivityChecker()
    chk_no.check_origin_access_ctx(
        arena, exprs, types, traits, ctx_no, Optional[UInt32](0), oi
    )
    chk_no.check_origin_access_ctx(
        arena, exprs, types, traits, ctx_no, Optional[UInt32](1), oj
    )
    assert_equal(len(chk_no.violations), 1)

    var ctx_ne = EvalContext()
    ctx_ne.assumptions.add_negated_identical(pe_i, pe_j)
    var chk_ne = ExclusivityChecker()
    chk_ne.check_origin_access_ctx(
        arena, exprs, types, traits, ctx_ne, Optional[UInt32](0), oi
    )
    chk_ne.check_origin_access_ctx(
        arena, exprs, types, traits, ctx_ne, Optional[UInt32](1), oj
    )
    assert_equal(len(chk_ne.violations), 0)


# ============================================================================
# M9 Wave 2: Alpha-Invariant `__accesses(...)` & Shared Access-Contract Engine
# ============================================================================


def test_m9_accesses_signature_validation() raises:
    """Verifies `__accesses(...)` signature validation (`Signatures.cpp:2931-3109`,
    `56ba757423`, `514f99ac31`): valid clauses + all forbidden/widening/overlap errors.
    """
    # Positive: valid field refinement, out self + none Self.origin, wildcard rhs.origin, ref imm/none
    var valid_src = String(
        "struct Pair:\n    var x: Int\n    var y: Int\n    def __init__(out"
        " self, x: Int, y: Int):\n        self.x = x\n        self.y = y\ndef"
        " ok_fields(mut a: Pair, mut b: Pair) __accesses(mut a.x, imm b.y):\n  "
        "  a.x = b.y\nstruct View[o: Origin]:\n    var ptr: Pointer[Int,"
        " Self.o]\n    def __init__(out self, ptr: Pointer[Int, Self.o])"
        " __accesses(none Self.o):\n        self.ptr = ptr\ndef ok_wildcard(p:"
        " Pointer[Int, _]) -> Int __accesses(none p.origin):\n    return 0\ndef"
        " ok_ref_imm(ref p: Pair) -> Int __accesses(imm p.x):\n    return p.x\n"
    )
    var r_ok = _check_src_full(valid_src, "m9_acc_sig_valid.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    # Negative 1: `var` storage argument forbidden in `__accesses(...)`
    var bad_var_src = String(
        "struct S:\n"
        "    var x: Int\n"
        "def bad_var(var s: S) __accesses(imm s):\n"
        "    _ = s.x\n"
    )
    var r_var = _check_src_full(bad_var_src, "m9_acc_sig_bad_var.mojo")
    assert_true(r_var[1] >= 1)
    assert_true(_has_str(r_var[3], "E-ACCESSES-INVALID-ARG"))

    # Negative 2: `out` argument name directly forbidden in `__accesses(...)`
    var bad_out_src = String(
        "struct S:\n"
        "    var x: Int\n"
        "    def __init__(out self) __accesses(none self):\n"
        "        self.x = 0\n"
    )
    var r_out = _check_src_full(bad_out_src, "m9_acc_sig_bad_out.mojo")
    assert_true(r_out[1] >= 1)
    assert_true(_has_str(r_out[3], "E-ACCESSES-INVALID-ARG"))

    # Negative 3: variadic `*args` storage forbidden in `__accesses(...)`
    var bad_vararg_src = String(
        "def bad_va(*args: Int) __accesses(none args):\n    pass\n"
    )
    var r_va = _check_src_full(bad_vararg_src, "m9_acc_sig_bad_va.mojo")
    assert_true(r_va[1] >= 1)
    assert_true(_has_str(r_va[3], "E-ACCESSES-INVALID-ARG"))

    # Negative 4: widening `imm` arg to `mut` forbidden
    var bad_widen_imm_src = String(
        "struct S:\n"
        "    var x: Int\n"
        "def bad_widen(s: S) __accesses(mut s):\n"
        "    _ = s.x\n"
    )
    var r_wi = _check_src_full(bad_widen_imm_src, "m9_acc_sig_widen_imm.mojo")
    assert_true(r_wi[1] >= 1)
    assert_true(_has_str(r_wi[3], "E-ACCESSES-WIDENING"))

    # Negative 5: widening polymorphic `ref` arg to `mut` forbidden (`514f99ac31`)
    var bad_widen_ref_src = String(
        "struct S:\n"
        "    var x: Int\n"
        "def bad_ref_mut(ref s: S) __accesses(mut s):\n"
        "    _ = s.x\n"
    )
    var r_wr = _check_src_full(bad_widen_ref_src, "m9_acc_sig_widen_ref.mojo")
    assert_true(r_wr[1] >= 1)
    assert_true(_has_str(r_wr[3], "E-ACCESSES-WIDENING"))

    # Negative 6: overlapping paths in the same root group forbidden (+ note!)
    var bad_overlap_src = String(
        "struct S:\n"
        "    var x: Int\n"
        "def bad_ov(mut s: S) __accesses(mut s, imm s.x):\n"
        "    _ = s.x\n"
    )
    var r_ov = _check_src_full(bad_overlap_src, "m9_acc_sig_overlap.mojo")
    assert_true(r_ov[1] >= 1)
    assert_true(_has_str(r_ov[3], "E-ACCESSES-OVERLAP"))
    assert_true(_has_substr(r_ov[5], "previous"))

    # Negative 7: forbidden origins (`AnyOrigin`, `OriginUnion`, `OriginSubtree`, `InteriorOrigin`)
    var bad_any_src = String(
        "def bad_any(p: Pointer[Int, MutAnyOrigin]) __accesses(none"
        " MutAnyOrigin):\n    _ = p\n"
    )
    var r_any = _check_src_full(bad_any_src, "m9_acc_sig_any.mojo")
    assert_true(r_any[1] >= 1)
    assert_true(_has_str(r_any[3], "E-ACCESSES-FORBIDDEN-ORIGIN"))

    var bad_union_src = String(
        "def bad_u[o1: MutOrigin, o2: MutOrigin](p: Pointer[Int, origin_of(o1,"
        " o2)]) __accesses(none origin_of(o1, o2)):\n    _ = p\n"
    )
    var r_u = _check_src_full(bad_union_src, "m9_acc_sig_union.mojo")
    assert_true(r_u[1] >= 1)
    assert_true(_has_str(r_u[3], "E-ACCESSES-FORBIDDEN-ORIGIN"))

    # Negative 8: non-origin expression rejected
    var bad_expr_src = String(
        "def bad_e(x: Int) __accesses(none 123):\n    _ = x\n"
    )
    var r_ex = _check_src_full(bad_expr_src, "m9_acc_sig_non_origin.mojo")
    assert_true(r_ex[1] >= 1)
    assert_true(_has_str(r_ex[3], "E-ACCESSES-INVALID-PATH"))

    # Warning: redundant storage-arg specifier (`mut s` on `mut s: S`)
    var warn_red_src = String(
        "struct S:\n"
        "    var x: Int\n"
        "def warn_r(mut s: S) __accesses(mut s):\n"
        "    s.x = 1\n"
    )
    var r_red = _check_src_full(warn_red_src, "m9_acc_sig_redundant.mojo")
    assert_equal(r_red[1], 0)
    assert_true(r_red[2] >= 1)
    assert_true(_has_str(r_red[3], "W-ACCESSES-REDUNDANT"))


def test_m9_accesses_call_site_exclusivity() raises:
    """Verifies call-site exclusivity with `__accesses(...)`:
    - `update_fields(p, p)` with `mut lhs.x, mut rhs.y` PASSES
    - `bad_overlap(p, p)` with `mut lhs.x, imm rhs.x` FAILS
    - `__accesses(imm ptr)` retains embedded `(o, mut)` (no unsound `top_canon` skip!)
    - `__accesses(imm o)` narrows embedded `o` to `imm` and PASSES with `imm x`
    """
    var pos_src = String(
        "struct Point:\n    var x: Int\n    var y: Int\n    def __init__(out"
        " self, x: Int, y: Int):\n        self.x = x\n        self.y = y\ndef"
        " update_fields(mut lhs: Point, mut rhs: Point) __accesses(mut lhs.x,"
        " mut rhs.y):\n    lhs.x += 1\n    rhs.y += 1\ndef ok_ptr_origin[o:"
        " MutOrigin](ptr: Pointer[Int, o], v: Int) __accesses(imm o):\n    _ ="
        " ptr[] + v\ndef main():\n    var p = Point(1, 2)\n    update_fields(p,"
        " p)\n    var x = 10\n    var ptr = Pointer(to=x)\n   "
        " ok_ptr_origin(ptr, x)\n"
    )
    var r_pos = _check_src_full(pos_src, "m9_acc_excl_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Overlapping field accesses across two aliased arguments -> FAIL
    var neg_ov_src = String(
        "struct Point:\n    var x: Int\n    var y: Int\n    def __init__(out"
        " self, x: Int, y: Int):\n        self.x = x\n        self.y = y\ndef"
        " bad_overlap(mut lhs: Point, rhs: Point) __accesses(mut lhs.x, imm"
        " rhs.x):\n    lhs.x = rhs.x + 1\ndef main():\n    var p = Point(1,"
        " 2)\n    bad_overlap(p, p)\n"
    )
    var r_ov = _check_src_full(neg_ov_src, "m9_acc_excl_neg_ov.mojo")
    assert_true(r_ov[1] >= 1)
    assert_true(_has_str(r_ov[3], "E-EXCLUSIVITY-ALIAS"))

    # Critical soundness test: `__accesses(imm ptr)` refines storage of `ptr` ONLY,
    # retaining embedded `(o, mut)` so passing `ptr` alongside `ref x` STILL conflicts!
    var neg_emb_src = String(
        "struct Box:\n    var val: Int\n    def __init__(out self, v: Int):\n  "
        "      self.val = v\ndef sneaky[o: MutOrigin](mut ptr: Pointer[Box, o],"
        " b: Box) __accesses(imm ptr):\n    ptr[].val = b.val\ndef main():\n   "
        " var b = Box(1)\n    var p = Pointer(to=b)\n    sneaky(p, b)\n"
    )
    var r_emb = _check_src_full(neg_emb_src, "m9_acc_excl_neg_emb.mojo")
    assert_true(r_emb[1] >= 1)
    assert_true(_has_str(r_emb[3], "E-EXCLUSIVITY-ALIAS"))


def test_m9_accesses_fn_subtyping() raises:
    """Verifies alpha-invariant `__accesses(...)` function subtyping
    (narrower <= wider passes; wider <= narrower fails; alpha-renaming p vs q matches).
    """
    var pos_sub_src = String(
        "struct Point:\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "def take_any(f: def(mut q: Point) -> None):\n"
        "    _ = f\n"
        "def take_x(f: def(mut q: Point) -> None __accesses(mut q.x)):\n"
        "    _ = f\n"
        "def only_x_mut(mut p: Point) __accesses(mut p.x):\n"
        "    p.x = 1\n"
        "def only_x_imm(mut p: Point) __accesses(imm p.x):\n"
        "    _ = p.x\n"
        "def touch_none(mut p: Point) __accesses(none p):\n"
        "    pass\n"
        "def main():\n"
        "    take_any(only_x_mut)\n"
        "    take_x(only_x_mut)\n"
        "    take_x(only_x_imm)\n"
        "    take_x(touch_none)\n"
    )
    var r_pos = _check_src_full(pos_sub_src, "m9_acc_sub_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Wider callee (unrefined `mut p` or `mut p.y`) cannot satisfy narrower expected `mut q.x`
    var neg_sub_src = String(
        "struct Point:\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "def take_x(f: def(mut q: Point) -> None __accesses(imm q.x)):\n"
        "    _ = f\n"
        "def write_x(mut p: Point) __accesses(mut p.x):\n"
        "    p.x = 1\n"
        "def main():\n"
        "    take_x(write_x)\n"
    )
    var r_neg = _check_src_full(neg_sub_src, "m9_acc_sub_neg.mojo")
    assert_true(r_neg[1] >= 1)


def test_m9_accesses_callee_body_enforcement() raises:
    """Verifies callee body enforcement (`E-ACCESS-CONTRACT-VIOLATION` + note to
    `access_clause_spans`) and zero false positives on reference propagation.
    """
    # Positive: ref propagation (`Pointer(to=x)`, `Span(self)`, `self._len` under
    # `none Self.origin`, `-> ref[o] Int` return, `ref r = ptr[]`)
    var ok_body_src = String(
        "struct Point:\n    var x: Int\n    var y: Int\n    def __init__(out"
        " self, x: Int, y: Int):\n        self.x = x\n        self.y = y\n   "
        " def get_x(self) -> Int __accesses(imm self.x):\n        return"
        " self.x\n    def ptr_to_x(mut self) -> Pointer[Int, origin_of(self.x)]"
        " __accesses(none self):\n        return Pointer(to=self.x)\ndef"
        " get_ref[o: MutOrigin](p: Pointer[Int, o]) -> ref[o] Int"
        " __accesses(none o):\n    ref r = p[]\n    return r\ndef span_len[o:"
        " Origin](s: Span[Int, o]) -> Int __accesses(none o):\n    return"
        " s._len\ndef list_span(mut xs: List[Int]) -> Span[Int,"
        " List[Int]._InteriorOrigin[origin_of(xs)]] __accesses(imm xs):\n   "
        " return Span(xs)\n"
    )
    var r_ok = _check_src_full(ok_body_src, "m9_acc_body_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    # Negative 1: reading disallowed sibling field (`imm self.x` reading `self.y`)
    var bad_load_src = String(
        "struct Point:\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "    def bad_read(self) -> Int __accesses(imm self.x):\n"
        "        return self.y\n"
    )
    var r_ld = _check_src_full(bad_load_src, "m9_acc_body_bad_load.mojo")
    assert_true(r_ld[1] >= 1)
    assert_true(_has_str(r_ld[3], "E-ACCESS-CONTRACT-VIOLATION"))
    assert_true(_has_substr(r_ld[5], "access contract declared here"))

    # Negative 2: mutating under `imm self`
    var bad_store_src = String(
        "struct Point:\n"
        "    var x: Int\n"
        "    def bad_write(mut self) __accesses(imm self):\n"
        "        self.x = 42\n"
    )
    var r_st = _check_src_full(bad_store_src, "m9_acc_body_bad_store.mojo")
    assert_true(r_st[1] >= 1)
    assert_true(_has_str(r_st[3], "E-ACCESS-CONTRACT-VIOLATION"))

    # Negative 3: loading through `ptr[]` under `none o` (non-ref return)
    var bad_deref_src = String(
        "def bad_deref[o: MutOrigin](p: Pointer[Int, o]) -> Int __accesses(none"
        " o):\n    return p[]\n"
    )
    var r_dr = _check_src_full(bad_deref_src, "m9_acc_body_bad_deref.mojo")
    assert_true(r_dr[1] >= 1)
    assert_true(_has_str(r_dr[3], "E-ACCESS-CONTRACT-VIOLATION"))

    # Negative 4: calling helper accessing whole `self` under `imm self.x`
    var bad_call_src = String(
        "struct Point:\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "    def sum(self) -> Int:\n"
        "        return self.x + self.y\n"
        "    def bad_caller(self) -> Int __accesses(imm self.x):\n"
        "        return self.sum()\n"
    )
    var r_cl = _check_src_full(bad_call_src, "m9_acc_body_bad_call.mojo")
    assert_true(r_cl[1] >= 1)
    assert_true(_has_str(r_cl[3], "E-ACCESS-CONTRACT-VIOLATION"))

    # Negative 5: transferring `^self.s` under `imm self`
    var bad_tr_src = String(
        "struct Holder:\n"
        "    var s: String\n"
        "    def bad_move(mut self) -> String __accesses(imm self):\n"
        "        return self.s^\n"
    )
    var r_tr = _check_src_full(bad_tr_src, "m9_acc_body_bad_transfer.mojo")
    assert_true(r_tr[1] >= 1)
    assert_true(_has_str(r_tr[3], "E-ACCESS-CONTRACT-VIOLATION"))


def test_m9_accesses_per_path_interior_invalidation() raises:
    """Verifies per-path interior invalidation driven by `compute_effective_accesses`:
    - `__accesses(imm self)` on a `mut self` method preserves interior refs
    - `__accesses(mut self.a)` preserves interior ref into `self.b`
    - `__accesses(mut self.a)` still invalidates interior ref into `self.a`
    """
    var pos_int_src = String(
        "struct Pools:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = List[Int]()\n"
        "        self.b = List[Int]()\n"
        "    def inspect(mut self) -> Int __accesses(imm self):\n"
        "        return len(self.a)\n"
        "    def mutate_a(mut self) __accesses(mut self.a):\n"
        "        self.a.append(99)\n"
        "def ok_preserve() -> Int:\n"
        "    var p = Pools()\n"
        "    p.a.append(1)\n"
        "    p.b.append(2)\n"
        "    ref ra = p.a[0]\n"
        "    _ = p.inspect()\n"
        "    var v1 = ra\n"
        "    ref rb = p.b[0]\n"
        "    p.mutate_a()\n"
        "    return v1 + rb\n"
    )
    var r_pos = _check_src_full(pos_int_src, "m9_acc_int_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Mutating `self.a` via `__accesses(mut self.a)` MUST invalidate `ra = p.a[0]`!
    var neg_int_src = String(
        "struct Pools:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = List[Int]()\n"
        "        self.b = List[Int]()\n"
        "    def mutate_a(mut self) __accesses(mut self.a):\n"
        "        self.a.append(99)\n"
        "def bad_use_a() -> Int:\n"
        "    var p = Pools()\n"
        "    p.a.append(1)\n"
        "    ref ra = p.a[0]\n"
        "    p.mutate_a()\n"
        "    return ra\n"
    )
    var r_neg = _check_src_full(neg_int_src, "m9_acc_int_neg.mojo")
    assert_true(r_neg[1] >= 1)
    assert_true(_has_str(r_neg[3], "E-INTERIOR-INVALIDATED"))


def test_m9_strict_generic_exclusivity_and_witness_origins() raises:
    """Verifies forward-compat `exclusivity-trait-abstraction.md` seams:
    - `witness_origins_may_overlap` & `ExclusivityChecker` with `witness_origin`
    - `--strict-generic-exclusivity`: `forward(a, b)` PASS vs `duplicate(a)` FAIL
    - Associated `Origin` conformance coverage under `--strict-generic-exclusivity`
    """
    # 1. Direct `witness_origins_may_overlap` & `ExclusivityChecker` unit check
    var origins = OriginArena()
    var t1 = TypeId(10)
    var t2 = TypeId(11)
    var assoc = DeclId(20)
    var local_d = DeclId(30)
    var param_d = DeclId(31)
    var locals = Set[DeclId]()
    locals.add(local_d)

    var w1 = origins.intern_witness_origin(
        t1, assoc, True, OriginMutability.mut()
    )
    var w2 = origins.intern_witness_origin(
        t2, assoc, True, OriginMutability.mut()
    )
    var o_local = origins.intern_param_decl_ref(local_d, OriginMutability.mut())
    var o_param = origins.intern_param_decl_ref(param_d, OriginMutability.mut())
    var o_untr = origins.intern_untracked_origin(OriginMutability.imm())

    assert_true(witness_origins_may_overlap(origins, w1, w1, locals))
    assert_true(witness_origins_may_overlap(origins, w1, w2, locals))
    assert_true(witness_origins_may_overlap(origins, w1, o_param, locals))
    assert_false(witness_origins_may_overlap(origins, w1, o_local, locals))
    assert_false(witness_origins_may_overlap(origins, w1, o_untr, locals))

    # ExclusivityChecker: incoming witness vs fresh local passes; witness vs witness conflicts
    var chk_ok = ExclusivityChecker()
    chk_ok.local_var_decls = locals.copy()
    chk_ok.check_origin_access(origins, Optional[UInt32](0), w1)
    chk_ok.check_origin_access(origins, Optional[UInt32](1), o_local)
    assert_equal(len(chk_ok.violations), 0)

    var chk_bad = ExclusivityChecker()
    chk_bad.local_var_decls = locals.copy()
    chk_bad.check_origin_access(origins, Optional[UInt32](0), w1)
    chk_bad.check_origin_access(origins, Optional[UInt32](1), w2)
    assert_equal(len(chk_bad.violations), 1)

    # 2. `--strict-generic-exclusivity` opaque generic exclusivity:
    #    distinct incoming params (`forward(a, b)`) PASS; aliased copies (`duplicate(a)`) FAIL!
    var gen_ok_src = String(
        "def consume[T: Copyable & Deinitable](a: T, b: T):\n"
        "    pass\n"
        "def forward[T: Copyable & Deinitable](a: T, b: T):\n"
        "    consume(a, b)\n"
    )
    var r_gok = _check_src_full(
        gen_ok_src, "m9_strict_gen_ok.mojo", strict_generic_exclusivity=True
    )
    assert_equal(r_gok[0], 0)
    assert_equal(r_gok[1], 0)

    var gen_dup_direct = String(
        "def consume[T: Copyable & Deinitable](a: T, b: T):\n"
        "    pass\n"
        "def duplicate[T: Copyable & Deinitable](a: T):\n"
        "    var b = a.copy()\n"
        "    consume(a, b)\n"
    )
    # Default mode: compatible with Mojo 1.3.0 (0 errors)
    var r_gdef = _check_src_full(
        gen_dup_direct,
        "m9_strict_gen_def.mojo",
        strict_generic_exclusivity=False,
    )
    assert_equal(r_gdef[1], 0)

    # Strict mode: detects opaque incoming access group aliasing across `a.copy()`!
    var r_gstr = _check_src_full(
        gen_dup_direct,
        "m9_strict_gen_strict.mojo",
        strict_generic_exclusivity=True,
    )
    assert_true(r_gstr[1] >= 1)
    assert_true(_has_str(r_gstr[3], "E-EXCLUSIVITY-GENERIC-ALIAS"))

    # 3. Associated `Origin` conformance coverage under `--strict-generic-exclusivity`
    var assoc_bad_src = String(
        "trait HasOrigin:\n"
        "    comptime origin: MutOrigin\n"
        "struct BadView[o: MutOrigin](HasOrigin):\n"
        "    comptime origin: MutOrigin = MutAnyOrigin\n"
        "    var ptr: Pointer[Int, Self.o]\n"
        "    def __init__(out self, p: Pointer[Int, Self.o]):\n"
        "        self.ptr = p\n"
    )
    var r_ab_def = _check_src_full(
        assoc_bad_src,
        "m9_strict_assoc_def.mojo",
        strict_generic_exclusivity=False,
    )
    assert_equal(r_ab_def[1], 0)
    var r_ab_str = _check_src_full(
        assoc_bad_src,
        "m9_strict_assoc_str.mojo",
        strict_generic_exclusivity=True,
    )
    assert_true(r_ab_str[1] >= 1)
    assert_true(_has_substr(r_ab_str[5], "not covered by nested origins"))

    var assoc_ok_src = String(
        "trait HasOrigin:\n"
        "    comptime origin: MutOrigin\n"
        "struct GoodView[o: MutOrigin](HasOrigin):\n"
        "    comptime origin: MutOrigin = Self.o\n"
        "    var ptr: Pointer[Int, Self.o]\n"
        "    def __init__(out self, p: Pointer[Int, Self.o]):\n"
        "        self.ptr = p\n"
    )
    var r_aok = _check_src_full(
        assoc_ok_src,
        "m9_strict_assoc_ok.mojo",
        strict_generic_exclusivity=True,
    )
    assert_equal(r_aok[0], 0)
    assert_equal(r_aok[1], 0)


def test_m9_w4_predecessor_decl_def_join_and_multi_interior_closures() raises:
    """M9 Wave 4 Hard Acceptance Gate for interior predecessor joins & closures.

    1. Diamond predecessor `decl_def`/`sym_def` join across ALL visited
       reachable predecessors (not solely `idom`).
    2. Multi-interior closure captures using fresh per-capture `local_bases`
       so mutating the SECOND captured interior base triggers `E-CLOSURE-INTERIOR-ALIAS`
       and external invalidation triggers `E-INTERIOR-INVALIDATED`.
    """
    # 1. Diamond predecessor `decl_def` join: both arms rebind `p` after `xs.append(3)`
    var diamond_ok = String(
        "from std.memory import Pointer\n\n"
        "def ok_diamond_rebind(cond: Bool) -> Int:\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    xs.append(2)\n"
        "    var p = Pointer(to=xs[0])\n"
        "    xs.append(3)\n"
        "    if cond:\n"
        "        p = Pointer(to=xs[1])\n"
        "    else:\n"
        "        p = Pointer(to=xs[2])\n"
        "    return p[]\n"
    )
    var r_dok = _check_src_full(diamond_ok, "m9_w4_diamond_rebind_ok.mojo")
    assert_equal(r_dok[0], 0)
    assert_equal(r_dok[1], 0)

    var diamond_bad = String(
        "from std.memory import Pointer\n\n"
        "def bad_diamond_rebind(cond: Bool) -> Int:\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    xs.append(2)\n"
        "    var p = Pointer(to=xs[0])\n"
        "    xs.append(3)\n"
        "    if cond:\n"
        "        p = Pointer(to=xs[1])\n"
        "    return p[]\n"
    )
    var r_dbad = _check_src_full(diamond_bad, "m9_w4_diamond_rebind_bad.mojo")
    assert_equal(r_dbad[0], 1)
    assert_true(_has_str(r_dbad[3], "E-INTERIOR-INVALIDATED"))

    # 2. Multi-interior closure captures: deriving/invalidating the 2nd captured interior base `b`
    var multi_alias_bad = String(
        "def bad_multi_interior_alias() -> Int:\n"
        "    var a = List[Int]()\n"
        "    a.append(1)\n"
        "    var b = List[Int]()\n"
        "    b.append(2)\n"
        "    ref r1 = a[0]\n"
        "    ref r2 = b[0]\n"
        "    def derive_second() {imm r1, imm r2, imm b} -> Int:\n"
        "        return r1 + r2 + b[0]\n"
        "    return derive_second()\n"
    )
    var r_mab = _check_src_full(
        multi_alias_bad, "m9_w4_multi_int_alias_bad.mojo"
    )
    assert_equal(r_mab[0], 1)
    assert_true(_has_str(r_mab[3], "E-CLOSURE-INTERIOR-ALIAS"))

    var multi_inv_bad = String(
        "from std.memory import Pointer\n\n"
        "def bad_multi_interior_ext_inv() -> Int:\n"
        "    var a = List[Int]()\n"
        "    a.append(1)\n"
        "    var b = List[Int]()\n"
        "    b.append(2)\n"
        "    var p1 = Pointer(to=a[0])\n"
        "    var p2 = Pointer(to=b[0])\n"
        "    def read_both() {imm p1, imm p2} -> Int:\n"
        "        return p1[] + p2[]\n"
        "    b.append(3)\n"
        "    return read_both()\n"
    )
    var r_mib = _check_src_full(multi_inv_bad, "m9_w4_multi_int_inv_bad.mojo")
    assert_equal(r_mib[0], 1)
    assert_true(_has_str(r_mib[3], "E-INTERIOR-INVALIDATED"))

    var multi_ok = String(
        "def ok_multi_interior_unrelated() -> Int:\n"
        "    var a = List[Int]()\n"
        "    a.append(1)\n"
        "    var b = List[Int]()\n"
        "    b.append(2)\n"
        "    var c = List[Int]()\n"
        "    c.append(3)\n"
        "    ref r1 = a[0]\n"
        "    ref r2 = b[0]\n"
        "    def derive_unrelated() {imm r1, imm r2, imm c} -> Int:\n"
        "        return r1 + r2 + c[0]\n"
        "    return derive_unrelated()\n"
    )
    var r_mok = _check_src_full(multi_ok, "m9_w4_multi_int_ok.mojo")
    assert_equal(r_mok[0], 0)
    assert_equal(r_mok[1], 0)


def test_m9_w5_imm_self_while_loop_match_slice_view_interior() raises:
    """M9 Wave 5 regression: unrelated interior origin on a call receiver
    (e.g. `fspan` pattern-bound from `match self.nodes[cur]:` calling
    `fspan.view(ImmSpan(self.arg_pool))` inside an immutable-`self` `while`
    loop) must not backdate `self.arg_pool["__interior__"]` to `fspan`, while
    real `self.arg_pool` mutation still emits `E-INTERIOR-INVALIDATED`.
    """
    var hdr = String(
        "struct MySlice(Copyable, Movable, ImplicitlyCopyable):\n"
        "    var start: Int\n"
        "    var count: Int\n"
        "    def __init__(out self, start: Int, count: Int):\n"
        "        self.start = start\n"
        "        self.count = count\n"
        "    def view[T: AnyType, origin: ImmOrigin](\n"
        "        self, pool: ImmSpan[T, origin]\n"
        "    ) -> ImmSpan[T, origin]:\n"
        "        return pool[self.start : self.start + self.count]\n"
        "union Node(Copyable, Movable):\n"
        "    case a(MySlice)\n"
        "    case b(Int)\n"
        "struct Store:\n"
        "    var nodes: List[Node]\n"
        "    var arg_pool: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.nodes = List[Node]()\n"
        "        self.arg_pool = List[Int]()\n"
    )
    var ok_src = hdr + String(
        "    def walk(self) -> Bool:\n"
        "        var stack = List[Int]()\n"
        "        stack.append(0)\n"
        "        while len(stack) > 0:\n"
        "            var cur = stack.pop()\n"
        "            match self.nodes[cur]:\n"
        "                case .a(fspan):\n"
        "                    var view = fspan.view(ImmSpan(self.arg_pool))\n"
        "                    for i in range(len(view)):\n"
        "                        stack.append(view[i])\n"
        "                case .b(_):\n"
        "                    pass\n"
        "        return False\n"
    )
    var r_ok = _check_src_full(ok_src, "m9_w5_imm_self_while_view_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_src = hdr + String(
        "    def walk_bad(mut self) -> Int:\n"
        "        match self.nodes[0]:\n"
        "            case .a(fspan):\n"
        "                var view = fspan.view(ImmSpan(self.arg_pool))\n"
        "                self.arg_pool.append(99)\n"
        "                return view[0]\n"
        "            case .b(_):\n"
        "                return 0\n"
    )
    var r_bad = _check_src_full(bad_src, "m9_w5_imm_self_while_view_bad.mojo")
    assert_equal(r_bad[0], 1)
    assert_true(_has_str(r_bad[3], "E-INTERIOR-INVALIDATED"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m5b_exclusivity_interior", filter)
    runner.run(
        "test_m5b_exclusivity_mut_mut_and_mut_imm_mem",
        test_m5b_exclusivity_mut_mut_and_mut_imm_mem,
    )
    runner.run(
        "test_m5b_exclusivity_imm_reg_vs_imm_mem_and_embedded_origins",
        test_m5b_exclusivity_imm_reg_vs_imm_mem_and_embedded_origins,
    )
    runner.run(
        "test_m5b_exclusivity_disjoint_sibling_fields",
        test_m5b_exclusivity_disjoint_sibling_fields,
    )
    runner.run(
        "test_m5b_exclusivity_upward_walk_interior_subtree_and_union",
        test_m5b_exclusivity_upward_walk_interior_subtree_and_union,
    )
    runner.run(
        "test_m5b_exclusivity_moco_3241_closure_captures",
        test_m5b_exclusivity_moco_3241_closure_captures,
    )
    runner.run(
        "test_m5b_exclusivity_moco_5418_variadic_packs_and_per_index",
        test_m5b_exclusivity_moco_5418_variadic_packs_and_per_index,
    )
    runner.run(
        "test_m5b_exclusivity_nested_origins_read_only_and_operators",
        test_m5b_exclusivity_nested_origins_read_only_and_operators,
    )
    runner.run(
        "test_m5b_interior_lattice_merge", test_m5b_interior_lattice_merge
    )
    runner.run(
        "test_m5b_interior_invalidation_and_redef_dominance_trap",
        test_m5b_interior_invalidation_and_redef_dominance_trap,
    )
    runner.run(
        "test_m5b_interior_non_literal_tag", test_m5b_interior_non_literal_tag
    )
    runner.run(
        "test_m5b_interior_origin_subtree_self_invalidation",
        test_m5b_interior_origin_subtree_self_invalidation,
    )
    runner.run(
        "test_m5b_interior_r1_r2_r14_zero_false_positives",
        test_m5b_interior_r1_r2_r14_zero_false_positives,
    )
    runner.run(
        "test_m5b_closure_interior_alias_and_any_origin_extension",
        test_m5b_closure_interior_alias_and_any_origin_extension,
    )
    runner.run(
        "test_m5b_r2_for_variadic_paths_no_never_init",
        test_m5b_r2_for_variadic_paths_no_never_init,
    )
    runner.run(
        "test_m5b_r2_interior_merge_commutativity_and_diamond_redef",
        test_m5b_r2_interior_merge_commutativity_and_diamond_redef,
    )
    runner.run(
        "test_m5b_r2_hof_closure_arg_capture_origins",
        test_m5b_r2_hof_closure_arg_capture_origins,
    )
    runner.run(
        "test_m5b_r2_closure_captured_interior_origin_use",
        test_m5b_r2_closure_captured_interior_origin_use,
    )
    runner.run(
        "test_m5b_r2_closure_promotion_non_promotion_mutations",
        test_m5b_r2_closure_promotion_non_promotion_mutations,
    )
    runner.run(
        "test_m5b_r2_bare_polymorphic_ref_mutability",
        test_m5b_r2_bare_polymorphic_ref_mutability,
    )
    runner.run(
        "test_m5b_r2_subscript_setitem_resolution",
        test_m5b_r2_subscript_setitem_resolution,
    )
    runner.run(
        "test_m5b_r2_custom_imm_origin_view_struct",
        test_m5b_r2_custom_imm_origin_view_struct,
    )
    runner.run(
        "test_m5b_r2_moco_5418_variadic_mut_and_imm",
        test_m5b_r2_moco_5418_variadic_mut_and_imm,
    )
    runner.run(
        "test_m5b_r2_shorthand_ref_subscript_origin",
        test_m5b_r2_shorthand_ref_subscript_origin,
    )
    runner.run(
        "test_m5b_r2_diag_wording_and_pointer_dedup",
        test_m5b_r2_diag_wording_and_pointer_dedup,
    )
    runner.run(
        "test_m5b_r3_cfg_region_merge_dominance",
        test_m5b_r3_cfg_region_merge_dominance,
    )
    runner.run(
        "test_m5b_r3_closure_promotion_mutated_roots",
        test_m5b_r3_closure_promotion_mutated_roots,
    )
    runner.run(
        "test_m5b_r3_nested_closures_and_wrapper_struct",
        test_m5b_r3_nested_closures_and_wrapper_struct,
    )
    runner.run(
        "test_m5b_r3_imm_capture_embedded_mut_origins",
        test_m5b_r3_imm_capture_embedded_mut_origins,
    )
    runner.run(
        "test_m5b_r3_comma_shorthand_ref_tuple",
        test_m5b_r3_comma_shorthand_ref_tuple,
    )
    runner.run(
        "test_m5b_r3_variadic_pack_mut_and_exclusivity",
        test_m5b_r3_variadic_pack_mut_and_exclusivity,
    )
    runner.run(
        "test_m5b_r3_polymorphic_origin_param_mutability",
        test_m5b_r3_polymorphic_origin_param_mutability,
    )
    runner.run(
        "test_m5b_r3_span_pointer_subscript_assign_and_mutability",
        test_m5b_r3_span_pointer_subscript_assign_and_mutability,
    )
    runner.run(
        "test_m5b_r3_reviewer_minor_tightening",
        test_m5b_r3_reviewer_minor_tightening,
    )
    runner.run(
        "test_m5b_r4_item1_poly_ref_return_mutability",
        test_m5b_r4_item1_poly_ref_return_mutability,
    )
    runner.run(
        "test_m5b_r4_item2a_poly_view_factories",
        test_m5b_r4_item2a_poly_view_factories,
    )
    runner.run(
        "test_m5b_r4_item2b_list_slice_and_unsafe_ptr_exclusivity",
        test_m5b_r4_item2b_list_slice_and_unsafe_ptr_exclusivity,
    )
    runner.run(
        "test_m5b_r4_item3_indirect_closure_alias",
        test_m5b_r4_item3_indirect_closure_alias,
    )
    runner.run(
        "test_m5b_r4_item4_variadic_pack_mutability",
        test_m5b_r4_item4_variadic_pack_mutability,
    )
    runner.run(
        "test_m5b_r4_item5_wrapper_struct_capture_and_alias_hygiene",
        test_m5b_r4_item5_wrapper_struct_capture_and_alias_hygiene,
    )
    runner.run(
        "test_m5b_r5_bg_r4_1_closure_alias_embedded_origins",
        test_m5b_r5_bg_r4_1_closure_alias_embedded_origins,
    )
    runner.run(
        "test_m5b_r5_bg_r4_2_bound_origin_slot_validation",
        test_m5b_r5_bg_r4_2_bound_origin_slot_validation,
    )
    runner.run(
        "test_m5b_r6_bg1_cross_cfg_closure_and_wrapper_alias_promotion",
        test_m5b_r6_bg1_cross_cfg_closure_and_wrapper_alias_promotion,
    )
    runner.run(
        "test_m5b_r6_bg2_explicit_immut_any_origin_polymorphic_preservation",
        test_m5b_r6_bg2_explicit_immut_any_origin_polymorphic_preservation,
    )
    runner.run(
        "test_m5b_2026121017_read_none_vs_read_only",
        test_m5b_2026121017_read_none_vs_read_only,
    )
    runner.run(
        "test_m5b_mojo130_interior_origin_field_and_reg_passable_hint",
        test_m5b_mojo130_interior_origin_field_and_reg_passable_hint,
    )
    runner.run(
        "test_m9_origin_element_exclusivity_symbolic_where_and_interior",
        test_m9_origin_element_exclusivity_symbolic_where_and_interior,
    )
    runner.run(
        "test_m9_accesses_signature_validation",
        test_m9_accesses_signature_validation,
    )
    runner.run(
        "test_m9_accesses_call_site_exclusivity",
        test_m9_accesses_call_site_exclusivity,
    )
    runner.run(
        "test_m9_accesses_fn_subtyping",
        test_m9_accesses_fn_subtyping,
    )
    runner.run(
        "test_m9_accesses_callee_body_enforcement",
        test_m9_accesses_callee_body_enforcement,
    )
    runner.run(
        "test_m9_accesses_per_path_interior_invalidation",
        test_m9_accesses_per_path_interior_invalidation,
    )
    runner.run(
        "test_m9_strict_generic_exclusivity_and_witness_origins",
        test_m9_strict_generic_exclusivity_and_witness_origins,
    )
    runner.run(
        "test_m9_w4_predecessor_decl_def_join_and_multi_interior_closures",
        test_m9_w4_predecessor_decl_def_join_and_multi_interior_closures,
    )
    runner.run(
        "test_m9_w5_imm_self_while_loop_match_slice_view_interior",
        test_m9_w5_imm_self_while_loop_match_slice_view_interior,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
