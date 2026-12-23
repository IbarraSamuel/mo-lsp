"""Unit tests for M4c Phase 3 bidirectional inference (`mo_check.sema.infer`)."""

from std.collections import List
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from std.subprocess import run
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.eval.assumptions import (
    EvalBudget,
    EvalContext,
    WhereAssumptionSet,
)
from mo_check.eval.target_env import DefinesTable
from mo_check.eval.comptime_cf import (
    _get_host_target_descriptor,
    check_mojoc_fn_comptime_asserts,
)
from mo_check.eval.dag_walk import is_symbolic_type_for_bound
from mo_check.mojoc.mlir_bytecode import BytecodeHandleCodec
from mo_check.ir.ids import (
    DeclId,
    FileId,
    FileSpan,
    ParamExprId,
    ScopeId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import PValue, ParamExprNode
from mo_check.ir.types import (
    ArgConvention,
    FnMetadata,
    FnParamSpec,
    PassingKind,
    TypeKind,
)
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder
from mo_check.sema.overload import check_type_param_bounds_deep
from mo_check.sema.solver_ctx import SolverContext


def _check_src(
    src: String, name: String = "m4c_unit.mojo"
) -> Tuple[Int, Int, List[String]]:
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    for i in range(len(res.diag.records)):
        codes.append(res.diag.records[i].code)
    return (res.exit_code, res.error_count, codes^)


def _has_code(codes: List[String], target: String) -> Bool:
    for i in range(len(codes)):
        if codes[i] == target:
            return True
    return False


def test_contextual_member_guided_and_errors() raises:
    var ok_src = String(
        "__enum Color(Copyable, ImplicitlyCopyable, Movable):\n"
        "    case red\n"
        "    case green\n"
        "    case blue\n\n"
        "def take_color(c: Color) -> Int:\n"
        "    match c:\n"
        "        case .red:\n"
        "            return 1\n"
        "        case _:\n"
        "            return 2\n\n"
        "def ret_color() -> Color:\n"
        "    return .blue\n\n"
        "def main():\n"
        "    var c: Color = .red\n"
        "    var a = take_color(.green)\n"
        "    var b = ret_color()\n"
        "    _ = (c, a, b)\n"
    )
    var r_ok = _check_src(ok_src, "m4c_ctx_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var no_ctx = String("def main():\n    var x = .red\n    _ = x\n")
    var r_no = _check_src(no_ctx, "m4c_ctx_no.mojo")
    assert_equal(r_no[0], 1)
    assert_true(_has_code(r_no[2], "inferred-member-no-context"))

    var in_ann = String("def f(x: .red):\n    _ = x\n")
    var r_ann = _check_src(in_ann, "m4c_ctx_ann.mojo")
    assert_equal(r_ann[0], 1)
    assert_true(_has_code(r_ann[2], "inferred-member-in-type-annotation"))

    var amb_src = String(
        "__enum C1(Copyable, ImplicitlyCopyable, Movable):\n"
        "    case red\n"
        "__enum C2(Copyable, ImplicitlyCopyable, Movable):\n"
        "    case red\n"
        "def take(c: C1) -> Int:\n"
        "    return 1\n"
        "def take(c: C2) -> Int:\n"
        "    return 2\n"
        "def main():\n"
        "    var r = take(.red)\n"
        "    _ = r\n"
    )
    var r_amb = _check_src(amb_src, "m4c_ctx_amb.mojo")
    assert_equal(r_amb[0], 1)
    assert_true(_has_code(r_amb[2], "ambiguous-contextual-member"))


def test_initializer_uvalue_guided_and_unguided() raises:
    var ok_src = String(
        "from std.collections import Dict, List\n\n"
        "@fieldwise_init\n"
        "struct Pt(Copyable, ImplicitlyCopyable, Movable):\n"
        "    var x: Int\n"
        "    var y: Int\n\n"
        "def make_pt() -> Pt:\n"
        "    return {1, 2}\n\n"
        "def main():\n"
        "    var xs: List[Int] = [1, 2, 3]\n"
        '    var ds: Dict[String, Int] = {"a": 1}\n'
        "    var p: Pt = make_pt()\n"
        "    _ = (xs, ds, p)\n"
    )
    var r_ok = _check_src(ok_src, "m4c_init_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_src = String("def main():\n    var x = {}\n    _ = x\n")
    var r_bad = _check_src(bad_src, "m4c_init_bad.mojo")
    assert_equal(r_bad[0], 1)


def test_if_expr_common_type_and_incompatible_branches() raises:
    var ok_src = String(
        "def pick(flag: Bool, a: Int, b: Int) -> Int:\n"
        "    return a if flag else b\n\n"
        "def pick_lit(flag: Bool) -> Int:\n"
        "    var x = 1 if flag else 2\n"
        "    return x\n"
    )
    var r_ok = _check_src(ok_src, "m4c_if_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_src = String(
        "def bad_pick(flag: Bool):\n"
        '    var x = 1 if flag else "hello"\n'
        "    _ = x\n"
    )
    var r_bad = _check_src(bad_src, "m4c_if_bad.mojo")
    assert_equal(r_bad[0], 1)
    assert_true(_has_code(r_bad[2], "incompatible-conditional-branches"))


def test_strict_tuples_and_destructuring_traps() raises:
    var ok_src = String(
        "def main():\n"
        '    var a, b = (1, "hi")\n'
        "    var x: Int = a\n"
        "    var y: String = b\n"
        "    _ = (x, y)\n"
    )
    var r_ok = _check_src(ok_src, "m4c_tup_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_arity = String(
        "def main():\n    var a, b = (1, 2, 3)\n    _ = (a, b)\n"
    )
    var r_ar = _check_src(bad_arity, "m4c_tup_arity.mojo")
    assert_equal(r_ar[0], 1)
    assert_true(_has_code(r_ar[2], "tuple-unpack-mismatch"))

    var bad_lhs = String(
        "def main():\n    var a = 0\n    (a, 1) = (2, 3)\n    _ = a\n"
    )
    var r_lhs = _check_src(bad_lhs, "m4c_tup_lhs.mojo")
    assert_equal(r_lhs[0], 1)
    assert_true(_has_code(r_lhs[2], "E-MUTATE-IMMUTABLE"))


def test_literal_barriers_and_metatype_barrier() raises:
    var bad_meta = String("def main():\n    var x: Int = Int\n    _ = x\n")
    var r_meta = _check_src(bad_meta, "m4c_meta_bar.mojo")
    assert_equal(r_meta[0], 1)
    assert_true(_has_code(r_meta[2], "type-mismatch"))

    var ok_lit = String(
        "def main():\n"
        "    var i = 42\n"
        "    var f = 3.14\n"
        '    var s = "hello"\n'
        "    var m = abs(-7)\n"
        "    _ = (i, f, s, m)\n"
    )
    var r_lit = _check_src(ok_lit, "m4c_lit_ok.mojo")
    assert_equal(r_lit[0], 0)
    assert_equal(r_lit[1], 0)


def test_nested_def_captures_and_thin_closures() raises:
    var ok_thin = String(
        "def outer() -> Int:\n"
        "    def inner(a: Int) -> Int:\n"
        "        return a + 1\n"
        "    return inner(41)\n"
    )
    var r_ok = _check_src(ok_thin, "m4c_thin_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_cap = String(
        "def outer(x: Int) -> Int:\n"
        "    def inner() -> Int:\n"
        "        return x\n"
        "    return inner()\n"
    )
    var r_bad = _check_src(bad_cap, "m4c_cap_bad.mojo")
    assert_equal(r_bad[0], 1)
    assert_true(_has_code(r_bad[2], "cannot-infer-capture-convention"))


def test_ctorbox_specialization_and_unannotated_vars() raises:
    var ok_src = String(
        "struct CtorBox[K: Int]:\n"
        "    var v: Int\n"
        "    def __init__(out self) where Self.K == 0:\n"
        "        self.v = 0\n"
        "    def __init__(out self, x: Int) where Self.K == 1:\n"
        "        self.v = x\n\n"
        "def main():\n"
        "    var a = CtorBox[0]()\n"
        "    var b = CtorBox[1](9)\n"
        "    _ = (a.v, b.v)\n"
    )
    var r_ok = _check_src(ok_src, "m4c_ctorbox_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_src = String(
        "struct CtorBox[K: Int]:\n"
        "    var v: Int\n"
        "    def __init__(out self) where Self.K == 0:\n"
        "        self.v = 0\n\n"
        "def main():\n"
        "    var b = CtorBox[1]()\n"
        "    _ = b.v\n"
    )
    var r_bad = _check_src(bad_src, "m4c_ctorbox_bad.mojo")
    assert_equal(r_bad[0], 1)


def test_origins_pointer_span_ref_projection_and_immutability() raises:
    var ok_src = String(
        "from std.collections import List\n\n"
        "struct Boxed(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def mut_ref(mut self) -> ref[self] Self:\n"
        "        return self\n\n"
        "def main():\n"
        "    var v = 1\n"
        "    var p = Pointer(to=v)\n"
        "    p[] = 2\n"
        "    var l: List[Int] = [1, 2, 3]\n"
        "    var sp = Span(l)\n"
        "    sp[0] = 9\n"
        "    var b = Boxed(1)\n"
        "    b.mut_ref().x = 5\n"
        "    _ = (v, l[0], b.x)\n"
    )
    var r_ok = _check_src(ok_src, "m4c_orig_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var bad_ptr = String(
        "def bad_imm_ptr(x: Int):\n    var p = Pointer(to=x)\n    p[] = 2\n"
    )
    var r_bp = _check_src(bad_ptr, "m4c_imm_ptr.mojo")
    assert_equal(r_bp[0], 1)
    assert_true(_has_code(r_bp[2], "E-MUTATE-IMMUTABLE"))

    var bad_span = String(
        "from std.collections import List\n\n"
        "def bad_imm_span(l: List[Int]):\n"
        "    var sp = Span(l)\n"
        "    sp[0] = 9\n"
    )
    var r_bs = _check_src(bad_span, "m4c_imm_span.mojo")
    assert_equal(r_bs[0], 1)
    assert_true(_has_code(r_bs[2], "E-MUTATE-IMMUTABLE"))


def test_outer2_partial_member_alias_and_witness_mismatch() raises:
    var ok_pma = String(
        "struct Outer2[T: AnyType, U: AnyType]:\n"
        "    comptime M = Self.T\n\n"
        "def f() -> Outer2[Int, String].M:\n"
        "    return 42\n"
    )
    var r_pma = _check_src(ok_pma, "m4c_outer2.mojo")
    assert_equal(r_pma[0], 0)
    assert_equal(r_pma[1], 0)

    var bad_wit = String(
        "trait Fooable:\n"
        "    def foo(self, x: Int) -> Int: ...\n\n"
        "struct BadFoo(Fooable):\n"
        "    def foo(self, x: String) -> String:\n"
        "        return x\n"
    )
    var r_wit = _check_src(bad_wit, "m4c_witness_bad.mojo")
    assert_equal(r_wit[0], 1)


def test_async_coroutine_taskgroup_and_run_coro() raises:
    var ok_async = String(
        "from std.runtime._asyncrt import TaskGroup, _run\n\n"
        "__async def worker():\n"
        "    pass\n\n"
        "__async def compute() -> Int:\n"
        "    return 42\n\n"
        "def main():\n"
        "    var tg = TaskGroup()\n"
        "    tg.create_task(worker())\n"
        "    tg.wait()\n"
        "    var ans = _run(compute())\n"
        "    _ = ans\n"
    )
    var r_as = _check_src(ok_async, "m4c_async_ok.mojo")
    assert_equal(r_as[0], 0)
    assert_equal(r_as[1], 0)


def test_r3_uvalue_attr_coercion_and_unknown_type_args() raises:
    var r_ok = _check_src(
        "def main():\n    var x = [1, 2].copy()\n    _ = x\n",
        "m4c_r3_list_copy.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var r_foo = _check_src(
        "def main():\n    var x = [1, 2].foo\n    _ = x\n",
        "m4c_r3_list_foo.mojo",
    )
    assert_equal(r_foo[0], 1)
    assert_true(_has_code(r_foo[2], "undefined-member"))

    var r_app = _check_src(
        'def main():\n    [1, 2].append("bad")\n',
        "m4c_r3_list_append.mojo",
    )
    assert_equal(r_app[0], 1)
    assert_true(_has_code(r_app[2], "undefined-member"))

    var r_dict = _check_src(
        'def main():\n    var x = {"a": 1}.nonexistent\n    _ = x\n',
        "m4c_r3_dict_bad.mojo",
    )
    assert_equal(r_dict[0], 1)
    assert_true(_has_code(r_dict[2], "undefined-member"))

    var box_var = String(
        "struct Box[T: AnyType]:\n"
        "    def __init__(out self): pass\n"
        "def main():\n"
        "    var x: Box[UnknownTypeXYZ] = Box[Int]()\n"
        "    _ = x\n"
    )
    var r_bv = _check_src(box_var, "m4c_r3_box_var.mojo")
    assert_equal(r_bv[0], 1)
    assert_true(_has_code(r_bv[2], "undeclared-identifier"))

    var box_def = String(
        "struct Box[T: AnyType]:\n"
        "    def __init__(out self): pass\n"
        "def f(x: Box[UnknownTypeXYZ]):\n"
        "    pass\n"
    )
    var r_bd = _check_src(box_def, "m4c_r3_box_def.mojo")
    assert_equal(r_bd[0], 1)
    assert_true(_has_code(r_bd[2], "undeclared-identifier"))

    var box_ct = String(
        "struct Box[T: AnyType]:\n"
        "    def __init__(out self): pass\n"
        "comptime BadBox = Box[UnknownTypeXYZ]\n"
    )
    var r_bc = _check_src(box_ct, "m4c_r3_box_ct.mojo")
    assert_equal(r_bc[0], 1)
    assert_true(_has_code(r_bc[2], "undeclared-identifier"))


def test_r3_non_iterable_non_ctx_non_callable_and_ambig() raises:
    var r_for = _check_src(
        "def main():\n    for x in 123:\n        _ = x\n",
        "m4c_r3_for_int.mojo",
    )
    assert_equal(r_for[0], 1)
    assert_true(_has_code(r_for[2], "not-iterable"))

    var r_with = _check_src(
        "def main():\n    with 123 as y:\n        _ = y\n",
        "m4c_r3_with_int.mojo",
    )
    assert_equal(r_with[0], 1)
    assert_true(_has_code(r_with[2], "not-context-manager"))

    var r_call = _check_src(
        "def main():\n    var x = 42\n    x()\n",
        "m4c_r3_call_int.mojo",
    )
    assert_equal(r_call[0], 1)
    assert_true(_has_code(r_call[2], "not-callable"))

    var ambig_src = String(
        "def ambig(a: Int, b: Int = 0) -> Int: return a\n"
        "def ambig(a: Int) -> Int: return a\n"
        "def main():\n"
        "    _ = ambig(1)\n"
    )
    var r_amb = _check_src(ambig_src, "m4c_r3_ambig.mojo")
    assert_equal(r_amb[0], 1)
    assert_true(_has_code(r_amb[2], "ambiguous-overload"))


def test_r3_contextual_dot_member_non_ic_and_comptime_unknown() raises:
    var dot_take = String(
        "struct S(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "    comptime ONE = S(1)\n"
        "def take(s: S): pass\n"
        "def main():\n"
        "    take(.ONE)\n"
    )
    var r_dt = _check_src(dot_take, "m4c_r3_dot_take.mojo")
    assert_equal(r_dt[0], 1)
    assert_true(_has_code(r_dt[2], "comptime-non-implicitly-copyable"))

    var dot_var = String(
        "struct S(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "    comptime ONE = S(1)\n"
        "def main():\n"
        "    var c: S = .ONE\n"
        "    _ = c\n"
    )
    var r_dv = _check_src(dot_var, "m4c_r3_dot_var.mojo")
    assert_equal(r_dv[0], 1)
    assert_true(_has_code(r_dv[2], "comptime-non-implicitly-copyable"))

    var r_ct_plain = _check_src(
        "comptime C = UnknownXYZ\n", "m4c_r3_ct_plain.mojo"
    )
    assert_equal(r_ct_plain[0], 1)
    assert_true(_has_code(r_ct_plain[2], "undeclared-identifier"))

    var r_ct_dead = _check_src(
        "def main():\n    comptime if False:\n        comptime X = Unknown\n",
        "m4c_r3_ct_dead.mojo",
    )
    assert_equal(r_ct_dead[0], 0)
    assert_equal(r_ct_dead[1], 0)


def test_r3_abi_c_imm_to_mutspan_and_variadic_tuple() raises:
    var abi_bad = String(
        "def regular_fn(x: Int) -> Int: return x\n"
        'def take_c(f: def(Int) thin abi("C") -> Int) -> Int: return f(1)\n'
        "def main():\n"
        "    _ = take_c(regular_fn)\n"
    )
    var r_abi = _check_src(abi_bad, "m4c_r3_abi_bad.mojo")
    assert_equal(r_abi[0], 1)

    var imm_mut_direct = String(
        "def take_mut(s: MutSpan[Int, _]): pass\n"
        "def f(read a: List[Int]):\n"
        "    var s_imm = Span(a)\n"
        "    take_mut(s_imm)\n"
    )
    var r_imd = _check_src(imm_mut_direct, "m4c_r3_imm_mut_direct.mojo")
    assert_equal(r_imd[0], 1)

    var imm_mut_tern = String(
        "def take_mut(s: MutSpan[Int, _]): pass\n"
        "def f(c: Bool, read a: List[Int], mut b: List[Int]):\n"
        "    var s_imm = Span(a)\n"
        "    var s_mut = Span(b)\n"
        "    var s = s_mut if c else s_imm\n"
        "    take_mut(s)\n"
    )
    var r_imt = _check_src(imm_mut_tern, "m4c_r3_imm_mut_tern.mojo")
    assert_equal(r_imt[0], 1)

    var tup_bad = String(
        "def take_tup[*Ts: AnyType](t: Tuple[*Ts]): pass\n"
        "def main():\n"
        "    take_tup[Int, String]((1, 2))\n"
    )
    var r_tb = _check_src(tup_bad, "m4c_r3_tup_bad.mojo")
    assert_equal(r_tb[0], 1)

    var tup_ok = String(
        "def take_tup[*Ts: AnyType](t: Tuple[*Ts]): pass\n"
        "def main():\n"
        '    take_tup[Int, String]((1, "ok"))\n'
    )
    var r_tok = _check_src(tup_ok, "m4c_r3_tup_ok.mojo")
    assert_equal(r_tok[0], 0)
    assert_equal(r_tok[1], 0)


def test_r4_gap1_invalid_binops_cmps_unary_and_subscripts() raises:
    var empty_hdr = String(
        "struct Empty(Copyable, Movable):\n    def __init__(out self): pass\n"
    )
    var r1 = _check_src(
        'def main():\n    var x = String("hi") + 1\n    _ = x\n',
        "m4c_r4_g1_str_add_int.mojo",
    )
    assert_equal(r1[0], 1)

    var r2 = _check_src(
        'def main():\n    var x = 1 + String("hi")\n    _ = x\n',
        "m4c_r4_g1_int_add_str.mojo",
    )
    assert_equal(r2[0], 1)

    var r3 = _check_src(
        empty_hdr + "def main():\n    var x = Empty() + 1\n    _ = x\n",
        "m4c_r4_g1_empty_add.mojo",
    )
    assert_equal(r3[0], 1)

    var r4 = _check_src(
        empty_hdr + "def main():\n    var x = 1 + Empty()\n    _ = x\n",
        "m4c_r4_g1_int_add_empty.mojo",
    )
    assert_equal(r4[0], 1)

    var r5 = _check_src(
        empty_hdr + "def main():\n    var x = Empty() == Empty()\n    _ = x\n",
        "m4c_r4_g1_empty_eq.mojo",
    )
    assert_equal(r5[0], 1)
    assert_true(_has_code(r5[2], "undefined-member"))

    var r6 = _check_src(
        empty_hdr + "def main():\n    var x = Empty() < Empty()\n    _ = x\n",
        "m4c_r4_g1_empty_lt.mojo",
    )
    assert_equal(r6[0], 1)
    assert_true(_has_code(r6[2], "undefined-member"))

    var r7 = _check_src(
        empty_hdr
        + "def main():\n    var x = Empty() < Empty() < Empty()\n    _ = x\n",
        "m4c_r4_g1_chained_cmp.mojo",
    )
    assert_equal(r7[0], 1)

    var r8 = _check_src(
        empty_hdr + "def main():\n    var x = -Empty()\n    _ = x\n",
        "m4c_r4_g1_unary_neg.mojo",
    )
    assert_equal(r8[0], 1)
    assert_true(_has_code(r8[2], "undefined-member"))

    var r9 = _check_src(
        empty_hdr + "def main():\n    var x = ~Empty()\n    _ = x\n",
        "m4c_r4_g1_unary_inv.mojo",
    )
    assert_equal(r9[0], 1)
    assert_true(_has_code(r9[2], "undefined-member"))

    var r10 = _check_src(
        empty_hdr
        + "def main():\n    var em = Empty()\n    var x = em[0]\n    _ = x\n",
        "m4c_r4_g1_sub_empty.mojo",
    )
    assert_equal(r10[0], 1)
    assert_true(_has_code(r10[2], "not-subscriptable"))

    var r_pos = _check_src(
        String(
            "struct EqS(Copyable, Movable, Equatable):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "def main():\n"
            "    var a = 1 + 2\n"
            '    var b = String("a") + String("b")\n'
            "    var c = 1 < 2 < 3\n"
            "    var d = -a\n"
            "    var e = ~a\n"
            "    var f = not True\n"
            "    var g = EqS(1) == EqS(2)\n"
            "    var xs = List[Int]()\n"
            "    xs.append(1)\n"
            "    var h = xs[0]\n"
            "    _ = (a, b, c, d, e, f, g, h)\n"
        ),
        "m4c_r4_g1_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_r4_gap2_unknown_types_origins_traits_in_decls() raises:
    var r_f1 = _check_src(
        "struct S1:\n    var x: UnknownTypeXYZ\n", "m4c_r4_g2_f1.mojo"
    )
    assert_equal(r_f1[0], 1)
    assert_true(_has_code(r_f1[2], "undeclared-identifier"))

    var r_f2 = _check_src(
        (
            "struct Box[T: Copyable]:\n    var v: T\n"
            "struct S2:\n    var b: Box[UnknownTypeXYZ]\n"
        ),
        "m4c_r4_g2_f2.mojo",
    )
    assert_equal(r_f2[0], 1)
    assert_true(_has_code(r_f2[2], "undeclared-identifier"))

    var r_f3 = _check_src(
        "struct S3:\n    var x: Tuple[Int, UnknownTypeXYZ]\n",
        "m4c_r4_g2_f3.mojo",
    )
    assert_equal(r_f3[0], 1)
    assert_true(_has_code(r_f3[2], "undeclared-identifier"))

    var r_f4 = _check_src(
        "struct S4:\n    var cb: def(UnknownTypeXYZ) -> Int\n",
        "m4c_r4_g2_f4.mojo",
    )
    assert_equal(r_f4[0], 1)
    assert_true(_has_code(r_f4[2], "undeclared-identifier"))

    var r_fn1 = _check_src(
        "def f1(cb: def(UnknownTypeXYZ) -> Int): pass\n", "m4c_r4_g2_fn1.mojo"
    )
    assert_equal(r_fn1[0], 1)
    assert_true(_has_code(r_fn1[2], "undeclared-identifier"))

    var r_fn2 = _check_src(
        "def f2(cb: def(Int) -> UnknownTypeXYZ): pass\n", "m4c_r4_g2_fn2.mojo"
    )
    assert_equal(r_fn2[0], 1)
    assert_true(_has_code(r_fn2[2], "undeclared-identifier"))

    var r_ct = _check_src(
        "comptime FT = def(UnknownTypeXYZ) -> Int\n", "m4c_r4_g2_ct.mojo"
    )
    assert_equal(r_ct[0], 1)
    assert_true(_has_code(r_ct[2], "undeclared-identifier"))

    var r_ref1 = _check_src(
        "def f3(ref[UnknownOriginXYZ] x: Int): pass\n", "m4c_r4_g2_ref1.mojo"
    )
    assert_equal(r_ref1[0], 1)
    assert_true(_has_code(r_ref1[2], "undeclared-identifier"))

    var r_ref2 = _check_src(
        "def f4(x: Int) -> ref[UnknownOriginXYZ] Int: return x\n",
        "m4c_r4_g2_ref2.mojo",
    )
    assert_equal(r_ref2[0], 1)
    assert_true(_has_code(r_ref2[2], "undeclared-identifier"))

    var r_tr1 = _check_src(
        "def f5[T: UnknownTraitXYZ](x: T): pass\n", "m4c_r4_g2_tr1.mojo"
    )
    assert_equal(r_tr1[0], 1)
    assert_true(_has_code(r_tr1[2], "undeclared-identifier"))

    var r_tr2 = _check_src(
        "struct Bad(UnknownTraitXYZ):\n    def __init__(out self): pass\n",
        "m4c_r4_g2_tr2.mojo",
    )
    assert_equal(r_tr2[0], 1)
    assert_true(_has_code(r_tr2[2], "undeclared-identifier"))

    var r_ok = _check_src(
        String(
            "struct Ok(Copyable, Movable):\n    var x: Int\n    var cb:"
            " def(Int) thin -> Int\n    def __init__(out self, x: Int, cb:"
            " def(Int) thin -> Int):\n        self.x = x\n        self.cb ="
            " cb\ndef f[o: Origin, T: Copyable](ref[o] x: Int, y: T) -> ref[o]"
            " Int:\n    return x\ncomptime FT = def(Int) thin -> Int\n"
        ),
        "m4c_r4_g2_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r4_gap3_fn_to_non_fn_and_mut_convention_coercion() raises:
    var r_int = _check_src(
        (
            "def my_fn(x: Int) -> Int: return x\n"
            "def main():\n    var y: Int = my_fn\n    _ = y\n"
        ),
        "m4c_r4_g3_int.mojo",
    )
    assert_equal(r_int[0], 1)
    assert_true(_has_code(r_int[2], "type-mismatch"))

    var r_str = _check_src(
        (
            "def my_fn(x: Int) -> Int: return x\n"
            "def main():\n    var s: String = my_fn\n    _ = s\n"
        ),
        "m4c_r4_g3_str.mojo",
    )
    assert_equal(r_str[0], 1)
    assert_true(_has_code(r_str[2], "type-mismatch"))

    var r_ret = _check_src(
        "def my_fn(x: Int) -> Int: return x\ndef bad() -> Int: return my_fn\n",
        "m4c_r4_g3_ret.mojo",
    )
    assert_equal(r_ret[0], 1)
    assert_true(_has_code(r_ret[2], "type-mismatch"))

    var r_asgn = _check_src(
        (
            "def my_fn(x: Int) -> Int: return x\n"
            "def main():\n    var z: Int = 0\n    z = my_fn\n    _ = z\n"
        ),
        "m4c_r4_g3_asgn.mojo",
    )
    assert_equal(r_asgn[0], 1)
    assert_true(_has_code(r_asgn[2], "type-mismatch"))

    var r_mut = _check_src(
        (
            "def take_mut(mut x: Int): x += 1\ndef main():\n    var cb:"
            " def(Int) thin -> None = take_mut\n    _ = cb\n"
        ),
        "m4c_r4_g3_mut.mojo",
    )
    assert_equal(r_mut[0], 1)
    assert_true(_has_code(r_mut[2], "type-mismatch"))

    var r_ok = _check_src(
        String(
            "def take_mut(mut x: Int): x += 1\n"
            "def take_read(x: Int): pass\n"
            "def my_fn(x: Int) -> Int: return x\n"
            "def main():\n"
            "    var cb1: def(mut Int) thin -> None = take_mut\n"
            "    var cb2: def(Int) thin -> None = take_read\n"
            "    var cb3: def(mut Int) thin -> None = take_read\n"
            "    var opt: Optional[def(Int) thin -> Int] = my_fn\n"
            "    _ = (cb1, cb2, cb3, opt)\n"
        ),
        "m4c_r4_g3_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r4_gap4_and_gap5_contextual_dot_and_where_ambiguity() raises:
    var s_hdr = String(
        "struct S(Copyable, Movable, ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "    comptime ONE = S(1)\n"
        "def take(s: S): pass\n"
        "struct Consumer:\n"
        "    def __init__(out self): pass\n"
        "    def consume(self, s: S): pass\n"
    )
    var r_c1 = _check_src(
        s_hdr + "def main():\n    take(.DOES_NOT_EXIST)\n",
        "m4c_r4_g4_call.mojo",
    )
    assert_equal(r_c1[0], 1)

    var r_c2 = _check_src(
        s_hdr
        + "def main():\n    var c = Consumer()\n   "
        " c.consume(.DOES_NOT_EXIST)\n",
        "m4c_r4_g4_meth.mojo",
    )
    assert_equal(r_c2[0], 1)

    var r_cok = _check_src(
        s_hdr
        + "def main():\n    take(.ONE)\n    var c = Consumer()\n   "
        " c.consume(.ONE)\n",
        "m4c_r4_g4_ok.mojo",
    )
    assert_equal(r_cok[0], 0)
    assert_equal(r_cok[1], 0)

    var r_w1 = _check_src(
        (
            "def f[N: Int](a: Int) -> Int where N > 0: return a\ndef f[N:"
            " Int](a: Int, b: Int = 0) -> Int where N > 0: return a + b\ndef"
            " main(): _ = f[1](1)\n"
        ),
        "m4c_r4_g5_both.mojo",
    )
    assert_equal(r_w1[0], 1)
    assert_true(_has_code(r_w1[2], "ambiguous-overload"))

    var r_w2 = _check_src(
        (
            "def f[N: Int](a: Int) -> Int where N > 0: return a\n"
            "def f[N: Int](a: Int, b: Int = 0) -> Int: return a + b\n"
            "def main(): _ = f[1](1)\n"
        ),
        "m4c_r4_g5_one.mojo",
    )
    assert_equal(r_w2[0], 1)
    assert_true(_has_code(r_w2[2], "ambiguous-overload"))

    var r_wok = _check_src(
        (
            "def f[N: Int](a: Int) -> Int where N > 0: return a\n"
            "def f[N: Int](a: Int) -> Int where N == 0: return a + 1\n"
            "def main():\n    _ = f[1](1)\n    _ = f[0](1)\n"
        ),
        "m4c_r4_g5_ok.mojo",
    )
    assert_equal(r_wok[0], 0)
    assert_equal(r_wok[1], 0)


def test_r4_gap6_moco4627_and_gap7_cond_implicitly_copyable() raises:
    var r_c2 = _check_src(
        "def f[T: (def() -> None) & (def(Int) -> Int)](x: T):\n    pass\n",
        "m4c_r4_g6_two.mojo",
    )
    assert_equal(r_c2[0], 1)
    assert_true(_has_code(r_c2[2], "closure-trait-composition"))

    var r_c1 = _check_src(
        "def f[T: Copyable & (def(Int) -> Int)](x: T):\n    pass\n",
        "m4c_r4_g6_one.mojo",
    )
    assert_equal(r_c1[0], 0)
    assert_equal(r_c1[1], 0)

    var wrap_hdr = String(
        "struct NonIC(Copyable, Movable):\n    var x: Int\n    def __init__(out"
        " self, x: Int): self.x = x\nstruct Wrap[T: Copyable](\n    Copyable,"
        " Movable, ImplicitlyCopyable where conforms_to(T,"
        " ImplicitlyCopyable)\n):\n    var v: Int\n    def __init__(out self,"
        " v: Int): self.v = v\n"
    )
    var r_wic_ok = _check_src(
        wrap_hdr
        + "comptime W = Wrap[Int](1)\ndef main():\n    var y = W\n    _ = y\n",
        "m4c_r4_g7_int.mojo",
    )
    assert_equal(r_wic_ok[0], 0)
    assert_equal(r_wic_ok[1], 0)

    var r_wic_nested_ok = _check_src(
        wrap_hdr
        + "comptime W = Wrap[Wrap[Int]](1)\ndef main():\n    var y = W\n    _"
        " = y\n",
        "m4c_r4_g7_nested_int.mojo",
    )
    assert_equal(r_wic_nested_ok[0], 0)
    assert_equal(r_wic_nested_ok[1], 0)

    var r_wic_bad = _check_src(
        wrap_hdr
        + "comptime W = Wrap[NonIC](1)\ndef main():\n    var y = W\n    _"
        " = y\n",
        "m4c_r4_g7_nonic.mojo",
    )
    assert_equal(r_wic_bad[0], 1)
    assert_true(_has_code(r_wic_bad[2], "comptime-non-implicitly-copyable"))


def test_r5_gap1_generic_trait_bounds() raises:
    var hdr = String(
        "trait Special:\n"
        "    def tag(self) -> Int: ...\n"
        "trait A:\n"
        "    def a(self) -> Int: ...\n"
        "trait B:\n"
        "    def b(self) -> Int: ...\n"
        "struct Plain(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int = 0): self.x = x\n"
        "struct Good(Copyable, Movable, Special):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int = 0): self.x = x\n"
        "    def tag(self) -> Int: return self.x\n"
        "struct OnlyA(Copyable, Movable, A):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int = 0): self.x = x\n"
        "    def a(self) -> Int: return self.x\n"
        "struct BothAB(Copyable, Movable, A, B):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int = 0): self.x = x\n"
        "    def a(self) -> Int: return self.x\n"
        "    def b(self) -> Int: return self.x\n"
        "struct OnlySpecial[T: Special](Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "def need_special[T: Special](x: T) -> Int: return x.tag()\n"
        "def need_explicit[T: Special]() -> Int: return 1\n"
        "def need_ab[T: A & B](x: T) -> Int: return x.a() + x.b()\n"
    )
    var r_inf_bad = _check_src(
        hdr + "def main(): _ = need_special(Plain())\n", "m4c_r5_g1_inf.mojo"
    )
    assert_equal(r_inf_bad[0], 1)

    var r_exp_bad = _check_src(
        hdr + "def main(): _ = need_explicit[Plain]()\n", "m4c_r5_g1_exp.mojo"
    )
    assert_equal(r_exp_bad[0], 1)

    var r_ab_bad = _check_src(
        hdr + "def main(): _ = need_ab(OnlyA())\n", "m4c_r5_g1_ab.mojo"
    )
    assert_equal(r_ab_bad[0], 1)

    var r_st_bad = _check_src(
        hdr + "def main(): _ = OnlySpecial[Plain](1)\n", "m4c_r5_g1_st.mojo"
    )
    assert_equal(r_st_bad[0], 1)

    var r_ct_bad = _check_src(
        hdr + "comptime BadAlias = OnlySpecial[Plain]\ndef main(): pass\n",
        "m4c_r5_g1_ct.mojo",
    )
    assert_equal(r_ct_bad[0], 1)

    var r_ok = _check_src(
        hdr
        + "comptime GoodAlias = OnlySpecial[Good]\n"
        "def main():\n"
        "    _ = need_special(Good())\n"
        "    _ = need_explicit[Good]()\n"
        "    _ = need_ab(BothAB())\n"
        "    _ = OnlySpecial[Good](1)\n",
        "m4c_r5_g1_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var cond_hdr = String(
        "struct NonIC(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "struct Wrap[T: Copyable](\n"
        "    Copyable, Movable, ImplicitlyCopyable where conforms_to(T,"
        " ImplicitlyCopyable)\n"
        "):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int): self.v = v\n"
        "def take_ic[T: ImplicitlyCopyable](x: T): _ = x\n"
    )
    var r_cic_bad = _check_src(
        cond_hdr + "def main(): take_ic(Wrap[NonIC](1))\n",
        "m4c_r5_g1_cic_bad.mojo",
    )
    assert_equal(r_cic_bad[0], 1)

    var r_cic_ok = _check_src(
        cond_hdr + "def main(): take_ic(Wrap[Int](1))\n",
        "m4c_r5_g1_cic_ok.mojo",
    )
    assert_equal(r_cic_ok[0], 0)
    assert_equal(r_cic_ok[1], 0)

    var r_list_bad = _check_src(
        (
            "def main():\n"
            "    var xs: List[Int] = [1, 2, 3]\n"
            "    _ = xs[String('bad')]\n"
        ),
        "m4c_r5_g1_list_bad.mojo",
    )
    assert_equal(r_list_bad[0], 1)

    var r_list_set_bad = _check_src(
        (
            "def main():\n"
            "    var xs: List[Int] = [1, 2, 3]\n"
            "    xs[String('bad')] = 1\n"
        ),
        "m4c_r5_g1_list_set_bad.mojo",
    )
    assert_equal(r_list_set_bad[0], 1)

    var r_span_bad = _check_src(
        (
            "def main():\n"
            "    var xs: List[Int] = [1, 2, 3]\n"
            "    var sp = Span(xs)\n"
            "    _ = sp[String('bad')]\n"
        ),
        "m4c_r5_g1_span_bad.mojo",
    )
    assert_equal(r_span_bad[0], 1)

    var r_idx_ok = _check_src(
        (
            "def main():\n"
            "    var xs: List[Int] = [1, 2, 3]\n"
            "    xs[0] = 9\n"
            "    var sp = Span(xs)\n"
            "    _ = xs[0] + sp[1]\n"
        ),
        "m4c_r5_g1_idx_ok.mojo",
    )
    assert_equal(r_idx_ok[0], 0)
    assert_equal(r_idx_ok[1], 0)


def test_r5_gap2_augmented_assignments() raises:
    var r_miss = _check_src(
        (
            "struct Empty(Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self): self.x = 0\n"
            "def main():\n"
            "    var em = Empty()\n"
            "    em += 1\n"
        ),
        "m4c_r5_g2_miss.mojo",
    )
    assert_equal(r_miss[0], 1)

    var r_int_str = _check_src(
        "def main():\n    var x: Int = 1\n    x += String('bad')\n",
        "m4c_r5_g2_int_str.mojo",
    )
    assert_equal(r_int_str[0], 1)

    var r_str_sub = _check_src(
        "def main():\n    var s = String('hi')\n    s -= 1\n",
        "m4c_r5_g2_str_sub.mojo",
    )
    assert_equal(r_str_sub[0], 1)

    var r_field_bad = _check_src(
        (
            "struct St:\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int): self.x = x\n"
            "def main():\n"
            "    var st = St(1)\n"
            "    st.x += String('bad')\n"
        ),
        "m4c_r5_g2_field_bad.mojo",
    )
    assert_equal(r_field_bad[0], 1)

    var r_sub_bad = _check_src(
        (
            "def main():\n"
            "    var xs: List[Int] = [1, 2]\n"
            "    xs[0] += String('bad')\n"
        ),
        "m4c_r5_g2_sub_bad.mojo",
    )
    assert_equal(r_sub_bad[0], 1)

    var r_ok = _check_src(
        (
            "struct St:\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int): self.x = x\n"
            "def main():\n"
            "    var x: Int = 1\n"
            "    x += 2\n"
            "    var s = String('hi')\n"
            "    s += String('!')\n"
            "    var st = St(1)\n"
            "    st.x += 3\n"
            "    var xs: List[Int] = [1, 2]\n"
            "    xs[0] += 4\n"
            "    _ = (x, s, st.x, xs[0])\n"
        ),
        "m4c_r5_g2_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r5_gap3_trait_conformance_verification() raises:
    var r_arg = _check_src(
        (
            "trait Doer:\n"
            "    def do_it(self, x: Int) -> Int: ...\n"
            "struct Bad(Doer):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "    def do_it(self, x: String) -> Int: return len(x)\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g3_arg.mojo",
    )
    assert_equal(r_arg[0], 1)
    assert_true(_has_code(r_arg[2], "missing-trait-requirement"))

    var r_miss_ct = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct Bad1(HasN):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g3_miss_ct.mojo",
    )
    assert_equal(r_miss_ct[0], 1)
    assert_true(_has_code(r_miss_ct[2], "missing-trait-requirement"))

    var r_bad_ct = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct Bad2(HasN):\n"
            "    comptime N: String = 'nope'\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g3_bad_ct.mojo",
    )
    assert_equal(r_bad_ct[0], 1)
    assert_true(_has_code(r_bad_ct[2], "missing-trait-requirement"))

    var r_ov_zero = _check_src(
        (
            "trait Over:\n"
            "    def act(self, x: Int) -> Int: ...\n"
            "    def act(self, x: String) -> Int: ...\n"
            "struct BadOv(Over):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g3_ov_zero.mojo",
    )
    assert_equal(r_ov_zero[0], 1)
    assert_true(_has_code(r_ov_zero[2], "missing-trait-requirement"))

    var r_ok = _check_src(
        (
            "trait Doer:\n"
            "    comptime N: Int\n"
            "    def do_it(self, x: Int) -> Int: ...\n"
            "struct Good(Doer):\n"
            "    comptime N: Int = 7\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "    def do_it(self, x: Int) -> Int: return self.v + x\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g3_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r5_gap4_parameterized_member_alias() raises:
    var hdr = String(
        "struct Outer2[T: Copyable]:\n"
        "    comptime M[U: Copyable] = Tuple[Self.T, U]\n"
        "    var x: Int\n"
    )
    var r_bad = _check_src(
        hdr
        + "def main():\n"
        "    var x: Outer2[Int].M[String] = (String('bad'), 1)\n"
        "    _ = x\n",
        "m4c_r5_g4_bad.mojo",
    )
    assert_equal(r_bad[0], 1)

    var r_ok = _check_src(
        hdr
        + "def main():\n"
        "    var y: Outer2[Int].M[String] = (1, String('ok'))\n"
        "    _ = y\n",
        "m4c_r5_g4_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r5_gap5_bool_condition_contexts() raises:
    var empty_hdr = String(
        "struct Empty(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self): self.x = 0\n"
    )
    var r_if = _check_src(
        empty_hdr + "def main():\n    if Empty(): pass\n",
        "m4c_r5_g5_if.mojo",
    )
    assert_equal(r_if[0], 1)

    var r_while = _check_src(
        empty_hdr + "def main():\n    while Empty(): break\n",
        "m4c_r5_g5_while.mojo",
    )
    assert_equal(r_while[0], 1)

    var r_tern = _check_src(
        empty_hdr + "def main():\n    var x = 1 if Empty() else 2\n    _ = x\n",
        "m4c_r5_g5_tern.mojo",
    )
    assert_equal(r_tern[0], 1)

    var r_and = _check_src(
        empty_hdr + "def main():\n    var b = Empty() and True\n    _ = b\n",
        "m4c_r5_g5_and.mojo",
    )
    assert_equal(r_and[0], 1)

    var r_or = _check_src(
        empty_hdr + "def main():\n    var b = False or Empty()\n    _ = b\n",
        "m4c_r5_g5_or.mojo",
    )
    assert_equal(r_or[0], 1)

    var r_ok = _check_src(
        (
            "struct Flag(Boolable, Copyable, Movable):\n"
            "    var v: Bool\n"
            "    def __init__(out self, v: Bool): self.v = v\n"
            "    def __bool__(self) -> Bool: return self.v\n"
            "def main():\n"
            "    var f = Flag(True)\n"
            "    if f: pass\n"
            "    while False: break\n"
            "    var y = 1 if f else 2\n"
            "    var b1 = f and True\n"
            "    var b2 = False or f\n"
            "    var s = String('ok')\n"
            "    if s: pass\n"
            "    _ = (y, b1, b2)\n"
        ),
        "m4c_r5_g5_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r5_gap6_optional_variant_fn_coercion_and_read_to_var() raises:
    var fn_hdr = String(
        "from std.utils import Variant\n"
        "def my_fn(x: Int) -> Int: return x + 1\n"
        "def take_read(x: Int): _ = x\n"
        "def take_mut(mut x: Int): x = 1\n"
        "def take_var(var x: Int): _ = x\n"
    )
    var r_opt_int = _check_src(
        fn_hdr + "def main():\n    var o: Optional[Int] = my_fn\n    _ = o\n",
        "m4c_r5_g6_opt_int.mojo",
    )
    assert_equal(r_opt_int[0], 1)

    var r_opt_fn = _check_src(
        fn_hdr
        + "def main():\n"
        "    var o: Optional[def(String) thin -> Int] = my_fn\n"
        "    _ = o\n",
        "m4c_r5_g6_opt_fn.mojo",
    )
    assert_equal(r_opt_fn[0], 1)

    var r_var_bad = _check_src(
        fn_hdr
        + "def main():\n    var v: Variant[Int, String] = my_fn\n    _ = v\n",
        "m4c_r5_g6_var_bad.mojo",
    )
    assert_equal(r_var_bad[0], 1)

    var r_ret_bad = _check_src(
        fn_hdr + "def bad_ret() -> Optional[Int]:\n    return my_fn\n",
        "m4c_r5_g6_ret_bad.mojo",
    )
    assert_equal(r_ret_bad[0], 1)

    var r_mut_to_read = _check_src(
        fn_hdr
        + "def main():\n"
        "    var cb: def(Int) thin -> None = take_mut\n"
        "    _ = cb\n",
        "m4c_r5_g6_mut_read.mojo",
    )
    assert_equal(r_mut_to_read[0], 1)

    var r_var_to_read = _check_src(
        fn_hdr
        + "def main():\n"
        "    var cb: def(Int) thin -> None = take_var\n"
        "    _ = cb\n",
        "m4c_r5_g6_var_read.mojo",
    )
    assert_equal(r_var_to_read[0], 1)

    var r_mut_to_var = _check_src(
        fn_hdr
        + "def main():\n"
        "    var cb: def(var Int) thin -> None = take_mut\n"
        "    _ = cb\n",
        "m4c_r5_g6_mut_var.mojo",
    )
    assert_equal(r_mut_to_var[0], 1)

    var r_ok = _check_src(
        fn_hdr
        + "def main():\n"
        "    var o: Optional[def(Int) thin -> Int] = my_fn\n"
        "    var v: Variant[Int, def(Int) thin -> Int] = my_fn\n"
        "    var cb: def(var Int) thin -> None = take_read\n"
        "    _ = (o, v, cb)\n",
        "m4c_r5_g6_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r5_gap7_fn_ref_origin_ops_unary_tuple_and_cond_eq() raises:
    var r_def_orig = _check_src(
        "def f(cb: def(ref[UnknownOriginXYZ] Int) -> Int): _ = cb\n",
        "m4c_r5_g7_def_orig.mojo",
    )
    assert_equal(r_def_orig[0], 1)

    var r_ct_orig = _check_src(
        (
            "comptime BadFn = def(ref[UnknownOriginXYZ] Int) -> Int\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g7_ct_orig.mojo",
    )
    assert_equal(r_ct_orig[0], 1)

    var r_fn_add = _check_src(
        (
            "def foo(x: Int) -> Int: return x\n"
            "def main():\n"
            "    var y = foo + 1\n"
            "    _ = y\n"
        ),
        "m4c_r5_g7_fn_add.mojo",
    )
    assert_equal(r_fn_add[0], 1)

    var r_bad_neg = _check_src(
        (
            "struct BadNeg(Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self): self.x = 0\n"
            "    def __neg__(self, extra: Int) -> Int: return extra\n"
            "def main():\n"
            "    var b = BadNeg()\n"
            "    _ = -b\n"
        ),
        "m4c_r5_g7_bad_neg.mojo",
    )
    assert_equal(r_bad_neg[0], 1)

    var r_tup_bad = _check_src(
        "def main():\n    var t = (1, 2)\n    _ = t[String('bad')]\n",
        "m4c_r5_g7_tup_bad.mojo",
    )
    assert_equal(r_tup_bad[0], 1)

    var eq_hdr = String(
        "struct NoEq(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "struct WrapEq[T: Copyable](\n"
        "    Copyable, Movable, Equatable where conforms_to(T, Equatable)\n"
        "):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int): self.v = v\n"
        "    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T,"
        " Equatable): return self.v == other.v\n"
    )
    var r_ceq_bad = _check_src(
        eq_hdr + "def main(): _ = WrapEq[NoEq](1) == WrapEq[NoEq](1)\n",
        "m4c_r5_g7_ceq_bad.mojo",
    )
    assert_equal(r_ceq_bad[0], 1)

    var r_cne_bad = _check_src(
        eq_hdr + "def main(): _ = WrapEq[NoEq](1) != WrapEq[NoEq](1)\n",
        "m4c_r5_g7_cne_bad.mojo",
    )
    assert_equal(r_cne_bad[0], 1)

    var r_ok = _check_src(
        eq_hdr
        + "def main():\n"
        "    var t = (1, 2)\n"
        "    _ = t[0]\n"
        "    _ = WrapEq[Int](1) == WrapEq[Int](1)\n"
        "    _ = WrapEq[Int](1) != WrapEq[Int](1)\n",
        "m4c_r5_g7_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r5_gap8_where_conforms_to_and_gap9_comptime_moco4627() raises:
    var r_g8_fn = _check_src(
        (
            "def f[T: Copyable](x: T) -> Int where conforms_to(T, Copyable):"
            " return 1\n"
            "def f[T: Copyable](x: T, y: Int = 0) -> Int where conforms_to(T,"
            " Movable): return 2\n"
            "def main(): _ = f(1)\n"
        ),
        "m4c_r5_g8_fn.mojo",
    )
    assert_equal(r_g8_fn[0], 1)
    assert_true(_has_code(r_g8_fn[2], "ambiguous-overload"))

    var r_g8_meth = _check_src(
        (
            "struct Box[T: Copyable]:\n    def __init__(out self): pass\n   "
            " def go(self, x: Int) -> Int where conforms_to(Self.T, Copyable):"
            " return x\n    def go(self, x: Int, y: Int = 0) -> Int where"
            " conforms_to(Self.T, Movable): return x + y\ndef main(): _ ="
            " Box[Int]().go(1)\n"
        ),
        "m4c_r5_g8_meth.mojo",
    )
    assert_equal(r_g8_meth[0], 1)
    assert_true(_has_code(r_g8_meth[2], "ambiguous-overload"))

    var r_g8_ok = _check_src(
        (
            "trait Tag:\n    def t(self) -> Int: ...\nstruct HasTag(Copyable,"
            " Movable, Tag):\n    def __init__(out self): pass\n    def t(self)"
            " -> Int: return 1\nstruct NoTag(Copyable, Movable):\n    def"
            " __init__(out self): pass\ndef f[T: Copyable](x: T) -> Int where"
            " conforms_to(T, Tag): return 1\ndef f[T: Copyable](x: T) -> Int"
            " where not conforms_to(T, Tag): return 2\ndef main():\n    _ ="
            " f(HasTag())\n    _ = f(NoTag())\n"
        ),
        "m4c_r5_g8_ok.mojo",
    )
    assert_equal(r_g8_ok[0], 0)
    assert_equal(r_g8_ok[1], 0)

    var r_g9_direct = _check_src(
        (
            "comptime BadTwo = (def() -> None) & (def(Int) -> Int)\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g9_direct.mojo",
    )
    assert_equal(r_g9_direct[0], 1)
    assert_true(_has_code(r_g9_direct[2], "closure-trait-composition"))

    var r_g9_alias = _check_src(
        (
            "comptime F1 = def() -> None\n"
            "comptime F2 = def(Int) -> Int\n"
            "comptime BadViaAlias = F1 & F2\n"
            "def main(): pass\n"
        ),
        "m4c_r5_g9_alias.mojo",
    )
    assert_equal(r_g9_alias[0], 1)
    assert_true(_has_code(r_g9_alias[2], "closure-trait-composition"))

    var r_g9_ok = _check_src(
        "comptime GoodOne = Copyable & (def(Int) -> Int)\ndef main(): pass\n",
        "m4c_r5_g9_ok.mojo",
    )
    assert_equal(r_g9_ok[0], 0)
    assert_equal(r_g9_ok[1], 0)


def test_r6_gap1_trait_self_conformance() raises:
    var r_clone_ok = _check_src(
        (
            "trait MyClone:\n"
            "    def clone(self) -> Self: ...\n"
            "struct GoodClone(MyClone):\n"
            "    def __init__(out self): pass\n"
            "    def clone(self) -> Self: return Self()\n"
        ),
        "m4c_r6_g1_clone_ok.mojo",
    )
    assert_equal(r_clone_ok[0], 0)
    assert_equal(r_clone_ok[1], 0)

    var r_merge_ok = _check_src(
        (
            "trait Mergeable:\n"
            "    def merge(self, other: Self) -> Self: ...\n"
            "struct GoodSelf(Mergeable):\n"
            "    def __init__(out self): pass\n"
            "    def merge(self, other: Self) -> Self: return Self()\n"
            "struct GoodNamed(Mergeable):\n"
            "    def __init__(out self): pass\n"
            "    def merge(self, other: GoodNamed) -> GoodNamed: return"
            " GoodNamed()\n"
        ),
        "m4c_r6_g1_merge_ok.mojo",
    )
    assert_equal(r_merge_ok[0], 0)
    assert_equal(r_merge_ok[1], 0)

    var r_parent_ok = _check_src(
        (
            "trait BaseClone:\n"
            "    def clone(self) -> Self: ...\n"
            "trait SubClone(BaseClone): pass\n"
            "struct GoodSub(SubClone):\n"
            "    def __init__(out self): pass\n"
            "    def clone(self) -> Self: return Self()\n"
        ),
        "m4c_r6_g1_parent_ok.mojo",
    )
    assert_equal(r_parent_ok[0], 0)
    assert_equal(r_parent_ok[1], 0)

    var r_bad_arg = _check_src(
        (
            "trait MyEq:\n"
            "    def eq(self, other: Self) -> Bool: ...\n"
            "struct BadEq(MyEq):\n"
            "    def eq(self, other: Int) -> Bool: return True\n"
        ),
        "m4c_r6_g1_bad_arg.mojo",
    )
    assert_equal(r_bad_arg[0], 1)
    assert_true(_has_code(r_bad_arg[2], "missing-trait-requirement"))

    var r_bad_ret = _check_src(
        (
            "trait MyClone:\n"
            "    def clone(self) -> Self: ...\n"
            "struct BadClone(MyClone):\n"
            "    def clone(self) -> Int: return 1\n"
        ),
        "m4c_r6_g1_bad_ret.mojo",
    )
    assert_equal(r_bad_ret[0], 1)
    assert_true(_has_code(r_bad_ret[2], "missing-trait-requirement"))


def test_r6_gap2_deep_dag_bound_no_depth_cutoff() raises:
    var src = String(
        "trait Special: pass\n"
        "struct Pair[A: AnyType, B: AnyType](Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "comptime U_0 = Int\n"
    )
    for i in range(1, 20):
        src += String(
            "comptime U_",
            String(i),
            " = Pair[U_",
            String(i - 1),
            ", U_",
            String(i - 1),
            "]\n",
        )
    src += (
        "def need_special[T: Special](x: T): pass\n"
        "def main(): need_special(Pair[U_19, U_19]())\n"
    )
    var r_neg = _check_src(src, "m4c_r6_g2_depth19_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "trait-not-implemented"))


def test_r6_gap3_generic_bound_and_val_type_param_bypasses() raises:
    var hdr = String(
        "trait Special: pass\n"
        "struct Plain(Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "struct Good(Special, Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "struct OnlySpecial[T: Special](Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
    )
    var r_def_param = _check_src(
        hdr + "def take(x: OnlySpecial[Plain]): pass\n",
        "m4c_r6_g3_def_param.mojo",
    )
    assert_equal(r_def_param[0], 1)
    assert_true(_has_code(r_def_param[2], "trait-not-implemented"))

    var r_def_ret = _check_src(
        hdr + "def make() -> OnlySpecial[Plain]: return OnlySpecial[Plain]()\n",
        "m4c_r6_g3_def_ret.mojo",
    )
    assert_equal(r_def_ret[0], 1)
    assert_true(_has_code(r_def_ret[2], "trait-not-implemented"))

    var r_field = _check_src(
        hdr + "struct Holder:\n    var f: OnlySpecial[Plain]\n",
        "m4c_r6_g3_field.mojo",
    )
    assert_equal(r_field[0], 1)
    assert_true(_has_code(r_field[2], "trait-not-implemented"))

    var r_alias = _check_src(
        hdr
        + "comptime MyAlias[T: Special] = T\ncomptime Bad = MyAlias[Plain]\n",
        "m4c_r6_g3_alias.mojo",
    )
    assert_equal(r_alias[0], 1)
    assert_true(_has_code(r_alias[2], "trait-not-implemented"))

    var r_nested = _check_src(
        hdr
        + "struct Outer2[A: AnyType]:\n"
        + "    comptime M[B: Special] = B\n"
        + "comptime Bad2 = Outer2[Int].M[Plain]\n",
        "m4c_r6_g3_nested.mojo",
    )
    assert_equal(r_nested[0], 1)
    assert_true(_has_code(r_nested[2], "trait-not-implemented"))

    var r_val_ct = _check_src(
        'struct Fixed[N: Int]: pass\ncomptime Bad = Fixed[String("bad")]\n',
        "m4c_r6_g3_val_ct.mojo",
    )
    assert_equal(r_val_ct[0], 1)
    assert_true(
        _has_code(r_val_ct[2], "invalid-param-args")
        or _has_code(r_val_ct[2], "type-mismatch")
    )

    var r_val_rt = _check_src(
        (
            "struct Fixed[N: Int]:\n"
            "    def __init__(out self): pass\n"
            'def main(): _ = Fixed[String("bad")]()\n'
        ),
        "m4c_r6_g3_val_rt.mojo",
    )
    assert_equal(r_val_rt[0], 1)

    var r_swap_st = _check_src(
        "struct Fixed[N: Int]: pass\ncomptime Bad = Fixed[Int]\n",
        "m4c_r6_g3_swap_st.mojo",
    )
    assert_equal(r_swap_st[0], 1)

    var r_swap_tp = _check_src(
        "struct Box[T: AnyType]: pass\ncomptime Bad = Box[123]\n",
        "m4c_r6_g3_swap_tp.mojo",
    )
    assert_equal(r_swap_tp[0], 1)

    var r_swap_fn1 = _check_src(
        "def f[N: Int](): pass\ndef main(): f[Int]()\n",
        "m4c_r6_g3_swap_fn1.mojo",
    )
    assert_equal(r_swap_fn1[0], 1)

    var r_swap_fn2 = _check_src(
        "def f[T: AnyType](): pass\ndef main(): f[123]()\n",
        "m4c_r6_g3_swap_fn2.mojo",
    )
    assert_equal(r_swap_fn2[0], 1)

    var r_fn_unsat = _check_src(
        hdr + "comptime Bad = OnlySpecial[def(Int) thin -> Int]\n",
        "m4c_r6_g3_fn_unsat.mojo",
    )
    assert_equal(r_fn_unsat[0], 1)
    assert_true(_has_code(r_fn_unsat[2], "trait-not-implemented"))

    var r_simd_diff = _check_src(
        (
            "def take[v: SIMD[DType.float64, 4]](): pass\n"
            "def main(): take[SIMD[DType.int32, 4](1)]()\n"
        ),
        "m4c_r6_g3_simd_diff.mojo",
    )
    assert_equal(r_simd_diff[0], 1)

    var r_valid = _check_src(
        hdr
        + "comptime MyAlias[T: Special] = T\n"
        + "comptime OkAlias = MyAlias[Good]\n"
        + "struct Holder:\n    var f: OnlySpecial[Good]\n"
        + "def take[v: SIMD[DType.float64, 4]](): pass\n"
        + "def main(): take[SIMD[DType.float64, 4](1.0)]()\n",
        "m4c_r6_g3_valid.mojo",
    )
    assert_equal(r_valid[0], 0)
    assert_equal(r_valid[1], 0)


def test_r6_gap4_assoc_comptime_and_mixed_docstring_trait_overloads() raises:
    var r_assoc_bad = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct Bad(HasN):\n"
            '    comptime N = "nope"\n'
        ),
        "m4c_r6_g4_assoc_bad.mojo",
    )
    assert_equal(r_assoc_bad[0], 1)
    assert_true(_has_code(r_assoc_bad[2], "missing-trait-requirement"))

    var r_assoc_ok = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct Good(HasN):\n"
            "    comptime N = 42\n"
        ),
        "m4c_r6_g4_assoc_ok.mojo",
    )
    assert_equal(r_assoc_ok[0], 0)
    assert_equal(r_assoc_ok[1], 0)

    var r_mixed_bad = _check_src(
        (
            "trait Mixed:\n"
            "    def foo(self) -> Int: ...\n"
            "    def foo(self, x: Int) -> Int: return x\n"
            "struct Bad(Mixed):\n"
            "    pass\n"
        ),
        "m4c_r6_g4_mixed_bad.mojo",
    )
    assert_equal(r_mixed_bad[0], 1)
    assert_true(_has_code(r_mixed_bad[2], "missing-trait-requirement"))

    var r_mixed_ok = _check_src(
        (
            "trait Mixed:\n"
            "    def foo(self) -> Int: ...\n"
            "    def foo(self, x: Int) -> Int: return x\n"
            "struct Good(Mixed):\n"
            "    def foo(self) -> Int: return 1\n"
        ),
        "m4c_r6_g4_mixed_ok.mojo",
    )
    assert_equal(r_mixed_ok[0], 0)
    assert_equal(r_mixed_ok[1], 0)

    var r_doc_bad = _check_src(
        (
            "trait DocOv:\n"
            "    def foo(self) -> Int:\n"
            '        """Doc 1."""\n'
            "        ...\n"
            "    def foo(self, x: Int) -> Int:\n"
            '        """Doc 2."""\n'
            "        ...\n"
            "struct Bad(DocOv):\n"
            "    def foo(self) -> Int: return 1\n"
        ),
        "m4c_r6_g4_doc_bad.mojo",
    )
    assert_equal(r_doc_bad[0], 1)
    assert_true(_has_code(r_doc_bad[2], "missing-trait-requirement"))

    var r_doc_ok = _check_src(
        (
            "trait DocOv:\n"
            "    def foo(self) -> Int:\n"
            '        """Doc 1."""\n'
            "        ...\n"
            "    def foo(self, x: Int) -> Int:\n"
            '        """Doc 2."""\n'
            "        ...\n"
            "struct Good(DocOv):\n"
            "    def foo(self) -> Int: return 1\n"
            "    def foo(self, x: Int) -> Int: return x\n"
        ),
        "m4c_r6_g4_doc_ok.mojo",
    )
    assert_equal(r_doc_ok[0], 0)
    assert_equal(r_doc_ok[1], 0)


def test_r6_gap5_bool_cond_variant_call_and_optional_fn_conv() raises:
    var r_if_fn = _check_src(
        (
            "def foo() -> Int: return 1\ndef main():\n    if foo(): pass\n   "
            " if foo: pass\n"
        ),
        "m4c_r6_g5_if_fn.mojo",
    )
    assert_equal(r_if_fn[0], 1)

    var r_bad_bool = _check_src(
        (
            "struct BadBool:\n"
            "    def __init__(out self): pass\n"
            "    def __bool__(self) -> Int: return 1\n"
            "def main():\n"
            "    var b = BadBool()\n"
            "    if b: pass\n"
        ),
        "m4c_r6_g5_bad_bool.mojo",
    )
    assert_equal(r_bad_bool[0], 1)

    var r_var_bad = _check_src(
        (
            "from std.utils import Variant\n"
            "def my_fn(x: Int) -> Int: return x\n"
            "def take(v: Variant[Int, String]): pass\n"
            "def main(): take(my_fn)\n"
        ),
        "m4c_r6_g5_var_bad.mojo",
    )
    assert_equal(r_var_bad[0], 1)

    var r_var_ok = _check_src(
        (
            "from std.utils import Variant\n"
            "def my_fn(x: Int) -> Int: return x\n"
            "def take(v: Variant[Int, def(Int) thin -> Int]): pass\n"
            "def main(): take(my_fn)\n"
        ),
        "m4c_r6_g5_var_ok.mojo",
    )
    assert_equal(r_var_ok[0], 0)
    assert_equal(r_var_ok[1], 0)

    var r_opt_var = _check_src(
        (
            "def take_read(read x: Int): pass\n"
            "def main():\n"
            "    var cb: Optional[def(var Int) thin -> None] = take_read\n"
            "    _ = cb\n"
        ),
        "m4c_r6_g5_opt_var.mojo",
    )
    assert_equal(r_opt_var[0], 1)

    var r_opt_call = _check_src(
        (
            "def take_read(read x: Int): pass\n"
            "def accept(cb: Optional[def(var Int) thin -> None]): pass\n"
            "def main(): accept(take_read)\n"
        ),
        "m4c_r6_g5_opt_call.mojo",
    )
    assert_equal(r_opt_call[0], 1)

    var r_direct_ok = _check_src(
        (
            "def take_read(read x: Int): pass\n"
            "def main():\n"
            "    var cb1: def(var Int) thin -> None = take_read\n"
            "    var cb2: def(mut Int) thin -> None = take_read\n"
            "    _ = (cb1, cb2)\n"
        ),
        "m4c_r6_g5_direct_ok.mojo",
    )
    assert_equal(r_direct_ok[0], 0)
    assert_equal(r_direct_ok[1], 0)


def test_r6_gap6_typed_comptime_decls_and_dict_lit_mismatches() raises:
    var r_mod = _check_src(
        'comptime X: Int = String("bad")\n',
        "m4c_r6_g6_mod.mojo",
    )
    assert_equal(r_mod[0], 1)
    assert_true(_has_code(r_mod[2], "type-mismatch"))

    var r_st = _check_src(
        'struct S:\n    comptime X: Int = String("bad")\n',
        "m4c_r6_g6_st.mojo",
    )
    assert_equal(r_st[0], 1)
    assert_true(_has_code(r_st[2], "type-mismatch"))

    var r_fn = _check_src(
        'def main():\n    comptime X: Int = String("bad")\n',
        "m4c_r6_g6_fn.mojo",
    )
    assert_equal(r_fn[0], 1)
    assert_true(_has_code(r_fn[2], "type-mismatch"))

    var r_dkey = _check_src(
        "def main():\n    var d: Dict[String, Int] = {1: 2}\n    _ = d\n",
        "m4c_r6_g6_dkey.mojo",
    )
    assert_equal(r_dkey[0], 1)
    assert_true(_has_code(r_dkey[2], "type-mismatch"))

    var r_dval = _check_src(
        (
            "def main():\n"
            '    var d: Dict[String, Int] = {"a": String("bad")}\n'
            "    _ = d\n"
        ),
        "m4c_r6_g6_dval.mojo",
    )
    assert_equal(r_dval[0], 1)
    assert_true(_has_code(r_dval[2], "type-mismatch"))

    var r_ok = _check_src(
        (
            "comptime M: Int = 42\n"
            "comptime N: Int32 = -4\n"
            "struct S:\n"
            "    comptime K: UInt32 = 0\n"
            "def main():\n"
            "    comptime L: Int = 7\n"
            '    var d: Dict[String, Int] = {"a": 1, "b": 2}\n'
            "    _ = (M, N, S.K, L, d)\n"
        ),
        "m4c_r6_g6_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r6_gap7_trait_comp_float_tuple_oob_and_simd_bitwise() raises:
    var r_same_cl_ok = _check_src(
        "def f[T: (def(Int) -> Int) & (def(Int) -> Int)](x: T): pass\n",
        "m4c_r6_g7_same_cl_ok.mojo",
    )
    assert_equal(r_same_cl_ok[0], 0)
    assert_equal(r_same_cl_ok[1], 0)

    var r_diff_cl = _check_src(
        "def f[T: (def(Int) -> Int) & (def() -> None)](x: T): pass\n",
        "m4c_r6_g7_diff_cl.mojo",
    )
    assert_equal(r_diff_cl[0], 1)
    assert_true(_has_code(r_diff_cl[2], "closure-trait-composition"))

    var r_nt_ct = _check_src(
        "comptime Bad = Int & Copyable\n",
        "m4c_r6_g7_nt_ct.mojo",
    )
    assert_equal(r_nt_ct[0], 1)
    assert_true(_has_code(r_nt_ct[2], "invalid-trait-composition"))

    var r_thin_ct = _check_src(
        "comptime Bad = (def() thin -> None) & Copyable\n",
        "m4c_r6_g7_thin_ct.mojo",
    )
    assert_equal(r_thin_ct[0], 1)
    assert_true(_has_code(r_thin_ct[2], "invalid-trait-composition"))

    var r_nt_def = _check_src(
        "def f[T: Int & Copyable](x: T): pass\n",
        "m4c_r6_g7_nt_def.mojo",
    )
    assert_equal(r_nt_def[0], 1)
    assert_true(_has_code(r_nt_def[2], "invalid-trait-composition"))

    var r_tup_flt = _check_src(
        "def main():\n    var t = (1, 2)\n    _ = t[1.5]\n",
        "m4c_r6_g7_tup_flt.mojo",
    )
    assert_equal(r_tup_flt[0], 1)

    var r_tup_oob = _check_src(
        "def main():\n    var t = (1, 2)\n    _ = t[5]\n",
        "m4c_r6_g7_tup_oob.mojo",
    )
    assert_equal(r_tup_oob[0], 1)
    assert_true(_has_code(r_tup_oob[2], "tuple-index-out-of-bounds"))

    var r_list_flt = _check_src(
        "def main():\n    var xs: List[Int] = [1, 2]\n    _ = xs[1.5]\n",
        "m4c_r6_g7_list_flt.mojo",
    )
    assert_equal(r_list_flt[0], 1)

    var r_aug_flt = _check_src(
        "def main():\n    var x: Float64 = 1.0\n    x &= 1.0\n",
        "m4c_r6_g7_aug_flt.mojo",
    )
    assert_equal(r_aug_flt[0], 1)
    assert_true(_has_code(r_aug_flt[2], "unsatisfied-where"))

    var r_valid = _check_src(
        (
            "def main():\n"
            "    var t = (1, 2)\n"
            "    _ = t[1]\n"
            "    var xs: List[Int] = [1, 2]\n"
            "    _ = xs[0]\n"
            "    var y: Int32 = 7\n"
            "    y &= 3\n"
        ),
        "m4c_r6_g7_valid.mojo",
    )
    assert_equal(r_valid[0], 0)
    assert_equal(r_valid[1], 0)


def test_r7_gap1_trait_self_fn_default_and_generic_struct() raises:
    var r_fn_self_ok = _check_src(
        (
            "trait MapSelf:\n    def apply(self, f: def(Self) thin -> Self) ->"
            " Self: ...\nstruct Good(Copyable, Movable, MapSelf):\n    def"
            " __init__(out self): pass\n    def apply(self, f: def(Self) thin"
            " -> Self) -> Self: return Self()\ndef main():\n    var g ="
            " Good()\n    _ = g\n"
        ),
        "m4c_r7_g1_fn_self_ok.mojo",
    )
    assert_equal(r_fn_self_ok[0], 0)
    assert_equal(r_fn_self_ok[1], 0)

    var r_fn_exp_ok = _check_src(
        (
            "trait MapSelf:\n    def apply(self, f: def(Self) thin -> Self) ->"
            " Self: ...\nstruct Good(Copyable, Movable, MapSelf):\n    def"
            " __init__(out self): pass\n    def apply(self, f: def(Good) thin"
            " -> Good) -> Good: return Good()\ndef main():\n    var g ="
            " Good()\n    _ = g\n"
        ),
        "m4c_r7_g1_fn_exp_ok.mojo",
    )
    assert_equal(r_fn_exp_ok[0], 0)
    assert_equal(r_fn_exp_ok[1], 0)

    var r_fn_bad = _check_src(
        (
            "trait MapSelf:\n    def apply(self, f: def(Self) thin -> Self) ->"
            " Self: ...\nstruct Bad(Copyable, Movable, MapSelf):\n    def"
            " __init__(out self): pass\n    def apply(self, f: def(Int) thin ->"
            " Self) -> Self: return Self()\n"
        ),
        "m4c_r7_g1_fn_bad.mojo",
    )
    assert_equal(r_fn_bad[0], 1)
    assert_true(_has_code(r_fn_bad[2], "missing-trait-requirement"))

    var r_def_self_ok = _check_src(
        (
            "trait HasDefaultSelf:\n"
            "    def clone(self) -> Self: ...\n"
            "    def clone2(self) -> Self:\n"
            "        return self.clone()\n"
            "trait Mergeable:\n"
            "    def merge(self, other: Self) -> Self: ...\n"
            "    def merge2(self) -> Self:\n"
            "        return self.merge(self)\n"
            "struct S(Copyable, Movable, HasDefaultSelf, Mergeable):\n"
            "    def __init__(out self): pass\n"
            "    def clone(self) -> Self: return Self()\n"
            "    def merge(self, other: Self) -> Self: return Self()\n"
        ),
        "m4c_r7_g1_def_self_ok.mojo",
    )
    assert_equal(r_def_self_ok[0], 0)
    assert_equal(r_def_self_ok[1], 0)

    var r_gen_ok = _check_src(
        (
            "trait MyClone:\n"
            "    def clone(self) -> Self: ...\n"
            "struct Box[T: Copyable & Movable](Copyable, Movable, MyClone):\n"
            "    def __init__(out self): pass\n"
            "    def clone(self) -> Box[Self.T]: return Box[Self.T]()\n"
        ),
        "m4c_r7_g1_gen_ok.mojo",
    )
    assert_equal(r_gen_ok[0], 0)
    assert_equal(r_gen_ok[1], 0)

    var r_gen_int = _check_src(
        (
            "trait MyClone:\n"
            "    def clone(self) -> Self: ...\n"
            "struct Box[T: Copyable & Movable](Copyable, Movable, MyClone):\n"
            "    def __init__(out self): pass\n"
            "    def clone(self) -> Int: return 1\n"
        ),
        "m4c_r7_g1_gen_int.mojo",
    )
    assert_equal(r_gen_int[0], 1)
    assert_true(_has_code(r_gen_int[2], "missing-trait-requirement"))

    var r_gen_box_int = _check_src(
        (
            "trait MyClone:\n"
            "    def clone(self) -> Self: ...\n"
            "struct Box[T: Copyable & Movable](Copyable, Movable, MyClone):\n"
            "    def __init__(out self): pass\n"
            "    def clone(self) -> Box[Int]: return Box[Int]()\n"
        ),
        "m4c_r7_g1_gen_box_int.mojo",
    )
    assert_equal(r_gen_box_int[0], 1)
    assert_true(_has_code(r_gen_box_int[2], "missing-trait-requirement"))

    var r_gen_swap = _check_src(
        (
            "trait Mergeable:\n"
            "    def merge(self, other: Self) -> Self: ...\n"
            "struct Pair2[A: Copyable & Movable, B: Copyable & Movable](\n"
            "    Copyable, Movable, Mergeable\n"
            "):\n"
            "    def __init__(out self): pass\n"
            "    def merge(self, other: Pair2[Self.B, Self.A]) -> Self:\n"
            "        return Self()\n"
        ),
        "m4c_r7_g1_gen_swap.mojo",
    )
    assert_equal(r_gen_swap[0], 1)
    assert_true(_has_code(r_gen_swap[2], "missing-trait-requirement"))


def test_r7_gap2_tier2_container_tuple_and_rigid_param_if() raises:
    var r_t2_04_ok = _check_src(
        (
            "def f() -> List[Tuple[Int, Optional[Int]]]:\n"
            "    return [(1, Optional(2))]\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "m4c_r7_g2_t2_04_ok.mojo",
    )
    assert_equal(r_t2_04_ok[0], 0)
    assert_equal(r_t2_04_ok[1], 0)

    var r_t2_04_neg = _check_src(
        (
            "def f() -> List[Tuple[Int, Optional[Int]]]:\n"
            "    return [(1, 2)]\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "m4c_r7_g2_t2_04_neg.mojo",
    )
    assert_equal(r_t2_04_neg[0], 1)

    var r_t2_10_neg = _check_src(
        (
            "def f[T: Copyable & Movable](c: Bool, xs: List[T], ys:"
            " List[Int]):\n    var z = xs if c else ys\n    _ = z^\n"
        ),
        "m4c_r7_g2_t2_10_neg.mojo",
    )
    assert_equal(r_t2_10_neg[0], 1)
    assert_true(_has_code(r_t2_10_neg[2], "incompatible-conditional-branches"))

    var r_t2_10_ok = _check_src(
        (
            "def f[T: Copyable & Deinitable](c: Bool, xs: List[T], xs2:"
            " List[T]):\n    var z = xs.copy() if c else xs2.copy()\n    _ ="
            " z^\n"
        ),
        "m4c_r7_g2_t2_10_ok.mojo",
    )
    assert_equal(r_t2_10_ok[0], 0)
    assert_equal(r_t2_10_ok[1], 0)


def test_r7_gap3_value_params_literal_exemption_and_nested_bounds() raises:
    var r_fixed_ok = _check_src(
        (
            "struct Fixed[N: Int](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def make() -> Fixed[1]: return Fixed[1]()\n"
            "def main():\n"
            "    var x: Fixed[1] = Fixed[1]()\n"
            "    x = Fixed[1]()\n"
            "    _ = (x, make())\n"
        ),
        "m4c_r7_g3_fixed_ok.mojo",
    )
    assert_equal(r_fixed_ok[0], 0)
    assert_equal(r_fixed_ok[1], 0)

    var r_fixed_var = _check_src(
        (
            "struct Fixed[N: Int](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var x: Fixed[1] = Fixed[2]()\n"
            "    _ = x\n"
        ),
        "m4c_r7_g3_fixed_var.mojo",
    )
    assert_equal(r_fixed_var[0], 1)
    assert_true(_has_code(r_fixed_var[2], "type-mismatch"))

    var r_fixed_assign = _check_src(
        (
            "struct Fixed[N: Int](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var x: Fixed[1] = Fixed[1]()\n"
            "    x = Fixed[2]()\n"
            "    _ = x\n"
        ),
        "m4c_r7_g3_fixed_assign.mojo",
    )
    assert_equal(r_fixed_assign[0], 1)
    assert_true(_has_code(r_fixed_assign[2], "type-mismatch"))

    var r_fixed_ret = _check_src(
        (
            "struct Fixed[N: Int](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def make() -> Fixed[1]: return Fixed[2]()\n"
        ),
        "m4c_r7_g3_fixed_ret.mojo",
    )
    assert_equal(r_fixed_ret[0], 1)
    assert_true(_has_code(r_fixed_ret[2], "type-mismatch"))

    var r_int_to_str = _check_src(
        "def f[S: String](): pass\ndef main(): f[123]()\n",
        "m4c_r7_g3_int_to_str.mojo",
    )
    assert_equal(r_int_to_str[0], 1)

    var r_int_to_bool = _check_src(
        "def f[B: Bool](): pass\ndef main(): f[123]()\n",
        "m4c_r7_g3_int_to_bool.mojo",
    )
    assert_equal(r_int_to_bool[0], 1)

    var r_struct_int_to_str = _check_src(
        (
            "struct TakeStr[S: String](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var x = TakeStr[123]()\n"
            "    _ = x\n"
        ),
        "m4c_r7_g3_struct_int_to_str.mojo",
    )
    assert_equal(r_struct_int_to_str[0], 1)

    var r_fn_param_bnd = _check_src(
        (
            "trait Special: pass\n"
            "struct Plain(Copyable, Movable): pass\n"
            "struct OnlySpecial[T: Special](Copyable, Movable): pass\n"
            "def f(cb: def(OnlySpecial[Plain]) thin -> Int): pass\n"
        ),
        "m4c_r7_g3_fn_param_bnd.mojo",
    )
    assert_equal(r_fn_param_bnd[0], 1)
    assert_true(_has_code(r_fn_param_bnd[2], "trait-not-implemented"))

    var r_fn_ret_bnd = _check_src(
        (
            "trait Special: pass\n"
            "struct Plain(Copyable, Movable): pass\n"
            "struct OnlySpecial[T: Special](Copyable, Movable): pass\n"
            "def f(cb: def(Int) thin -> OnlySpecial[Plain]): pass\n"
        ),
        "m4c_r7_g3_fn_ret_bnd.mojo",
    )
    assert_equal(r_fn_ret_bnd[0], 1)
    assert_true(_has_code(r_fn_ret_bnd[2], "trait-not-implemented"))

    var r_outer2_def = _check_src(
        (
            "trait Special: pass\n"
            "struct Plain(Copyable, Movable): pass\n"
            "struct Outer2[T: Copyable & Movable]:\n"
            "    comptime M[U: Special] = Tuple[Self.T, U]\n"
            "def f(x: Outer2[Int].M[Plain]): pass\n"
        ),
        "m4c_r7_g3_outer2_def.mojo",
    )
    assert_equal(r_outer2_def[0], 1)
    assert_true(_has_code(r_outer2_def[2], "trait-not-implemented"))

    var r_outer2_fld = _check_src(
        (
            "trait Special: pass\n"
            "struct Plain(Copyable, Movable): pass\n"
            "struct Outer2[T: Copyable & Movable]:\n"
            "    comptime M[U: Special] = Tuple[Self.T, U]\n"
            "struct H:\n"
            "    var x: Outer2[Int].M[Plain]\n"
        ),
        "m4c_r7_g3_outer2_fld.mojo",
    )
    assert_equal(r_outer2_fld[0], 1)
    assert_true(_has_code(r_outer2_fld[2], "trait-not-implemented"))


def test_r7_gap4_assoc_comptime_simd_dtype_and_kind() raises:
    var r_bool_int = _check_src(
        (
            "trait HasN:\n    comptime N: Int\nstruct Bad(HasN):\n    comptime"
            " N = True\n"
        ),
        "m4c_r7_g4_bool_int.mojo",
    )
    assert_equal(r_bool_int[0], 1)
    assert_true(_has_code(r_bool_int[2], "missing-trait-requirement"))

    var r_bool_f64 = _check_src(
        (
            "trait HasF:\n    comptime F: Float64\nstruct Bad(HasF):\n   "
            " comptime F = True\n"
        ),
        "m4c_r7_g4_bool_f64.mojo",
    )
    assert_equal(r_bool_f64[0], 1)
    assert_true(_has_code(r_bool_f64[2], "missing-trait-requirement"))

    var r_flt_int = _check_src(
        (
            "trait HasN:\n    comptime N: Int\nstruct Bad(HasN):\n    comptime"
            " N = 1.5\n"
        ),
        "m4c_r7_g4_flt_int.mojo",
    )
    assert_equal(r_flt_int[0], 1)
    assert_true(_has_code(r_flt_int[2], "missing-trait-requirement"))

    var r_type_to_val = _check_src(
        (
            "trait HasN:\n    comptime N: Int\nstruct Bad(HasN):\n    comptime"
            " N = Int\n"
        ),
        "m4c_r7_g4_type_to_val.mojo",
    )
    assert_equal(r_type_to_val[0], 1)
    assert_true(_has_code(r_type_to_val[2], "missing-trait-requirement"))

    var r_val_to_type = _check_src(
        (
            "trait HasT:\n    comptime T: Copyable\nstruct Bad(HasT):\n   "
            " comptime T = 42\n"
        ),
        "m4c_r7_g4_val_to_type.mojo",
    )
    assert_equal(r_val_to_type[0], 1)
    assert_true(_has_code(r_val_to_type[2], "missing-trait-requirement"))

    var r_ok = _check_src(
        (
            "trait HasAll:\n"
            "    comptime T: Copyable\n"
            "    comptime N: Int\n"
            "    comptime F: Float64\n"
            "    comptime B: Bool\n"
            "struct Good(HasAll):\n"
            "    comptime T = Int\n"
            "    comptime N = 42\n"
            "    comptime F = 1.5\n"
            "    comptime B = True\n"
        ),
        "m4c_r7_g4_ok.mojo",
    )
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r7_gap5_call_site_init_lits_and_typed_comptime_kind() raises:
    var r_dict_call = _check_src(
        "def take(d: Dict[String, Int]): pass\ndef main(): take({1: 2})\n",
        "m4c_r7_g5_dict_call.mojo",
    )
    assert_equal(r_dict_call[0], 1)

    var r_dict_box = _check_src(
        (
            "@fieldwise_init\n"
            "struct Box(Movable):\n"
            "    var d: Dict[String, Int]\n"
            "def main():\n"
            "    var b = Box({1: 2})\n"
            "    _ = b^\n"
        ),
        "m4c_r7_g5_dict_box.mojo",
    )
    assert_equal(r_dict_box[0], 1)

    var r_list_call = _check_src(
        'def take(xs: List[Int]): pass\ndef main(): take([1, String("bad")])\n',
        "m4c_r7_g5_list_call.mojo",
    )
    assert_equal(r_list_call[0], 1)

    var r_set_call = _check_src(
        (
            "from std.collections import Set\n"
            "def take(s: Set[Int]): pass\n"
            'def main(): take({String("bad")})\n'
        ),
        "m4c_r7_g5_set_call.mojo",
    )
    assert_equal(r_set_call[0], 1)

    var r_calls_ok = _check_src(
        (
            "from std.collections import Set\n"
            "@fieldwise_init\n"
            "struct Box(Movable):\n"
            "    var d: Dict[String, Int]\n"
            "def take_d(d: Dict[String, Int]): pass\n"
            "def take_l(xs: List[Int]): pass\n"
            "def take_s(s: Set[Int]): pass\n"
            "def main():\n"
            '    take_d({"a": 1})\n'
            '    var b = Box({"a": 1})\n'
            "    _ = b^\n"
            "    take_l([1, 2])\n"
            "    take_s({1, 2})\n"
        ),
        "m4c_r7_g5_calls_ok.mojo",
    )
    assert_equal(r_calls_ok[0], 0)
    assert_equal(r_calls_ok[1], 0)

    var r_ct_tv = _check_src(
        (
            "comptime X: Int = Int\n"
            "struct S:\n"
            "    comptime Y: Int = Int\n"
            "def main():\n"
            "    comptime Z: Int = Int\n"
        ),
        "m4c_r7_g5_ct_tv.mojo",
    )
    assert_equal(r_ct_tv[0], 1)
    assert_equal(r_ct_tv[1], 3)

    var r_ct_tr = _check_src(
        (
            "trait Special: pass\n"
            "struct Plain: pass\n"
            "comptime X: Special = Plain\n"
            "comptime W: Copyable = 42\n"
            "struct S:\n"
            "    comptime Y: Special = Plain\n"
            "def main():\n"
            "    comptime Z: Special = Plain\n"
        ),
        "m4c_r7_g5_ct_tr.mojo",
    )
    assert_equal(r_ct_tr[0], 1)
    assert_equal(r_ct_tr[1], 4)

    var r_ct_ok = _check_src(
        (
            "trait Special: pass\n"
            "struct Good(Special): pass\n"
            "comptime X1: Copyable = Int\n"
            "comptime X2: Special = Good\n"
            "struct S:\n"
            "    comptime Y1: Copyable = Int\n"
            "    comptime Y2: Special = Good\n"
            "def main():\n"
            "    comptime Z1: Copyable = Int\n"
            "    comptime Z2: Special = Good\n"
        ),
        "m4c_r7_g5_ct_ok.mojo",
    )
    assert_equal(r_ct_ok[0], 0)
    assert_equal(r_ct_ok[1], 0)


def test_r7_gap6_non_aug_simd_bitwise_and_bool_indexer() raises:
    var r_f64_bw = _check_src(
        (
            "def main():\n"
            "    var a: Float64 = 1.0\n"
            "    var b: Float64 = 2.0\n"
            "    _ = a & b\n"
            "    _ = a | b\n"
            "    _ = a ^ b\n"
            "    _ = a << 1\n"
            "    _ = a >> 1\n"
            "    _ = ~a\n"
        ),
        "m4c_r7_g6_f64_bw.mojo",
    )
    assert_equal(r_f64_bw[0], 1)
    assert_equal(r_f64_bw[1], 6)
    assert_true(_has_code(r_f64_bw[2], "unsatisfied-where"))

    var r_f32_vec = _check_src(
        (
            "def main():\n"
            "    var a = SIMD[DType.float32, 4](1.0)\n"
            "    var b = SIMD[DType.float32, 4](2.0)\n"
            "    _ = a & b\n"
            "    _ = ~a\n"
        ),
        "m4c_r7_g6_f32_vec.mojo",
    )
    assert_equal(r_f32_vec[0], 1)
    assert_equal(r_f32_vec[1], 2)

    var r_bool_splat = _check_src(
        "def main():\n    var a = SIMD[DType.bool, 4](True)\n    _ = ~a\n",
        "m4c_r7_g6_bool_splat.mojo",
    )
    assert_equal(r_bool_splat[0], 1)

    var r_list_bool = _check_src(
        (
            "def main():\n"
            "    var xs: List[Int] = [1, 2]\n"
            "    var b: Bool = True\n"
            "    _ = xs[b]\n"
        ),
        "m4c_r7_g6_list_bool.mojo",
    )
    assert_equal(r_list_bool[0], 1)

    var r_span_bool = _check_src(
        (
            "def main():\n"
            "    var xs: List[Int] = [1, 2]\n"
            "    var sp = Span(xs)\n"
            "    var b: Bool = True\n"
            "    _ = sp[b]\n"
        ),
        "m4c_r7_g6_span_bool.mojo",
    )
    assert_equal(r_span_bool[0], 1)

    var r_valid = _check_src(
        (
            "def main():\n"
            "    var a: Bool = True\n"
            "    var b: Bool = False\n"
            "    _ = (a & b, a | b, a ^ b, ~a)\n"
            "    var v = SIMD[DType.bool, 4](fill=True)\n"
            "    _ = (v & SIMD[DType.bool, 4](fill=False), ~v)\n"
            "    var xs: List[Int] = [1, 2]\n"
            "    var sp = Span(xs)\n"
            "    var i: Int = 0\n"
            "    var u: UInt = 0\n"
            "    var i32: Int32 = 0\n"
            "    _ = (xs[i], xs[u], xs[i32], sp[i], sp[u], sp[i32])\n"
        ),
        "m4c_r7_g6_valid.mojo",
    )
    assert_equal(r_valid[0], 0)
    assert_equal(r_valid[1], 0)


def test_r8_poisoned_leaf_diamond_alias_dag_511() raises:
    """Reviewer Critical Defect: Poisoned-leaf diamond alias DAG (`U_0 = OnlySpecial[Plain]`,
    `U_k = Pair[U_{k-1}, U_{k-1}]`, `k=1..511`) must evaluate in `O(N)` with zero SIGSEGV
    and emit exactly 1 `trait-not-implemented` diagnostic with zero cascading errors.
    """
    var src = String(
        "trait Special: pass\n"
        "struct Plain(Copyable, Movable): pass\n"
        "struct Pair[A: Copyable & Movable, B: Copyable & Movable](Copyable,"
        " Movable):\n"
        "    def __init__(out self): pass\n"
        "struct OnlySpecial[T: Special](Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "comptime U_0 = OnlySpecial[Plain]\n"
    )
    for k in range(1, 512):
        src += String(
            "comptime U_", k, " = Pair[U_", k - 1, ", U_", k - 1, "]\n"
        )
    src += "def main():\n    var p = Pair[U_511, U_511]()\n    _ = p\n"
    var r = _check_src(src, "m4c_r8_poison_dag_511.mojo")
    assert_equal(r[0], 1)
    assert_equal(r[1], 1)
    assert_true(_has_code(r[2], "trait-not-implemented"))


def test_r8_gap1_inherited_trait_default_self_and_generic_struct() raises:
    """Gap 1: Inherited trait default methods calling `Self`-returning ancestor methods
    (1-level and 2-level) and generic structs using explicit `StructName[Self.T]` in
    method params and nested containers (`List[Box[Self.T]]`)."""
    var r_inh = _check_src(
        (
            "trait BaseClone:\n"
            "    def clone(self) -> Self: ...\n"
            "trait SubClone(BaseClone):\n"
            "    def clone2(self) -> Self:\n"
            "        return self.clone()\n"
            "trait BaseMerge:\n"
            "    def merge(self, other: Self) -> Self: ...\n"
            "trait SubMerge(BaseMerge):\n"
            "    def merge2(self) -> Self:\n"
            "        return self.merge(self)\n"
            "trait A:\n"
            "    def dup(self) -> Self: ...\n"
            "trait B(A): pass\n"
            "trait C(B):\n"
            "    def dup2(self) -> Self:\n"
            "        return self.dup()\n"
            "struct S(Copyable, Movable, SubClone, SubMerge, C):\n"
            "    def __init__(out self): pass\n"
            "    def clone(self) -> Self: return Self()\n"
            "    def merge(self, other: Self) -> Self: return Self()\n"
            "    def dup(self) -> Self: return Self()\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = s.clone2()\n"
            "    _ = s.merge2()\n"
            "    _ = s.dup2()\n"
        ),
        "m4c_r8_g1_inherited_self_pos.mojo",
    )
    assert_equal(r_inh[0], 0)
    assert_equal(r_inh[1], 0)

    var r_gen_pos = _check_src(
        (
            "trait Mergeable:\n"
            "    def merge(self, other: Self) -> Self: ...\n"
            "trait Splitable:\n"
            "    def split(self) -> List[Self]: ...\n"
            "struct Box[T: Copyable & Movable](Copyable, Movable, Mergeable,"
            " Splitable):\n"
            "    def __init__(out self): pass\n"
            "    def merge(self, other: Box[Self.T]) -> Box[Self.T]:\n"
            "        return Box[Self.T]()\n"
            "    def split(self) -> List[Box[Self.T]]:\n"
            "        return List[Box[Self.T]]()\n"
            "struct Pair2[A: Copyable & Movable, B: Copyable & Movable]"
            "(Copyable, Movable, Mergeable):\n"
            "    def __init__(out self): pass\n"
            "    def merge(self, other: Pair2[Self.A, Self.B]) -> Self:\n"
            "        return Self()\n"
            "def main():\n"
            "    var b = Box[Int]()\n"
            "    _ = b.merge(b)\n"
            "    _ = b.split()\n"
            "    var p = Pair2[Int, String]()\n"
            "    _ = p.merge(p)\n"
        ),
        "m4c_r8_g1_generic_self_pos.mojo",
    )
    assert_equal(r_gen_pos[0], 0)
    assert_equal(r_gen_pos[1], 0)

    var r_box_neg = _check_src(
        (
            "trait Mergeable:\n"
            "    def merge(self, other: Self) -> Self: ...\n"
            "struct Box[T: Copyable & Movable](Copyable, Movable, Mergeable):\n"
            "    def __init__(out self): pass\n"
            "    def merge(self, other: Box[Int]) -> Self: return Self()\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g1_box_int_neg.mojo",
    )
    assert_equal(r_box_neg[0], 1)
    assert_true(_has_code(r_box_neg[2], "missing-trait-requirement"))

    var r_pair_neg = _check_src(
        (
            "trait Mergeable:\n"
            "    def merge(self, other: Self) -> Self: ...\n"
            "struct Pair2[A: Copyable & Movable, B: Copyable & Movable]"
            "(Copyable, Movable, Mergeable):\n"
            "    def __init__(out self): pass\n"
            "    def merge(self, other: Pair2[Self.B, Self.A]) -> Self:\n"
            "        return Self()\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g1_pair2_ba_neg.mojo",
    )
    assert_equal(r_pair_neg[0], 1)
    assert_true(_has_code(r_pair_neg[2], "missing-trait-requirement"))


def test_r8_gap2_string_param_struct_canonicalization() raises:
    """Gap 2: Canonicalize string literal parameter values across type annotations
    and expressions (`var x: Tag['a'] = Tag['a']()`)."""
    var r_pos = _check_src(
        (
            "struct Tag[S: String](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            'def take(x: Tag["a"]) -> Tag["a"]:\n'
            '    return Tag["a"]()\n'
            "def main():\n"
            '    var x: Tag["a"] = Tag["a"]()\n'
            '    comptime K: String = "a"\n'
            '    var y: Tag[K] = Tag["a"]()\n'
            '    var z: Tag["a"] = take(Tag["a"]())\n'
            "    _ = x\n"
            "    _ = y\n"
            "    _ = z\n"
        ),
        "m4c_r8_g2_tag_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "struct Tag[S: String](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            '    var x: Tag["a"] = Tag["b"]()\n'
            "    _ = x\n"
        ),
        "m4c_r8_g2_tag_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_r8_gap3_holder26b_typed_comptime_elem_where() raises:
    """Gap 3 (T2-F02-01): Typed `comptime Elem: AnyType = Int` resolves to `Int`
    in `where Self.T == Self.Elem`, passing `Holder26b[Int]` and emitting exact 1
    `unsatisfied-where` on `Holder26b[String]`."""
    var r_pos = _check_src(
        (
            "struct Holder26b[T: Copyable & Deinitable](Defaultable):\n"
            "    comptime Elem: AnyType = Int\n"
            "    def __init__(out self): pass\n"
            "    def check_elem(self) -> Int where Self.T == Self.Elem:\n"
            "        return 1\n"
            "def main():\n"
            "    var r = Holder26b[Int]().check_elem()\n"
            "    _ = r\n"
        ),
        "m4c_r8_g3_holder26b_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "struct Holder26b[T: Copyable & Deinitable](Defaultable):\n"
            "    comptime Elem: AnyType = Int\n"
            "    def __init__(out self): pass\n"
            "    def check_elem(self) -> Int where Self.T == Self.Elem:\n"
            "        return 1\n"
            "def main():\n"
            "    var r = Holder26b[String]().check_elem()\n"
            "    _ = r\n"
        ),
        "m4c_r8_g3_holder26b_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_equal(r_neg[1], 1)
    assert_true(_has_code(r_neg[2], "unsatisfied-where"))


def test_r8_gap4_mojoc_dict_set_keyelement_bounds() raises:
    """Gap 4 (T2-F05-05): Enforce `.mojoc` `type_projection` trait-composition bounds
    (`KeyElement` on `Dict` and `Set`) in constructors and type annotations."""
    var r_dict_ctor = _check_src(
        (
            "@fieldwise_init\n"
            "struct NoKeyStruct(Copyable, Movable):\n"
            "    var x: Int\n"
            "def main():\n"
            "    var d = Dict[NoKeyStruct, Int]()\n"
            "    _ = d\n"
        ),
        "m4c_r8_g4_dict_ctor_neg.mojo",
    )
    assert_equal(r_dict_ctor[0], 1)

    var r_dict_param = _check_src(
        (
            "@fieldwise_init\n"
            "struct NoKeyStruct(Copyable, Movable):\n"
            "    var x: Int\n"
            "def f(d: Dict[NoKeyStruct, Int]):\n"
            "    _ = d\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g4_dict_param_neg.mojo",
    )
    assert_equal(r_dict_param[0], 1)

    var r_set_ctor = _check_src(
        (
            "from std.collections import Set\n"
            "@fieldwise_init\n"
            "struct NoKeyStruct(Copyable, Movable):\n"
            "    var x: Int\n"
            "def main():\n"
            "    var s = Set[NoKeyStruct]()\n"
            "    _ = s\n"
        ),
        "m4c_r8_g4_set_ctor_neg.mojo",
    )
    assert_equal(r_set_ctor[0], 1)

    var r_valid = _check_src(
        (
            "from std.collections import Set\n"
            "from std.hash import Hasher\n"
            "@fieldwise_init\n"
            "struct MyKey(KeyElement):\n"
            "    var x: Int\n"
            "    def __eq__(self, other: Self) -> Bool: return self.x =="
            " other.x\n"
            "    def __hash__[H: Hasher](self, mut hasher: H):"
            " self.x.__hash__(hasher)\n"
            "def main():\n"
            "    var d1 = Dict[Int, String]()\n"
            "    var d2 = Dict[String, Int]()\n"
            "    var s1 = Set[Int]()\n"
            "    var d3 = Dict[MyKey, Int]()\n"
            "    _ = d1\n"
            "    _ = d2\n"
            "    _ = s1\n"
            "    _ = d3\n"
        ),
        "m4c_r8_g4_valid_pos.mojo",
    )
    assert_equal(r_valid[0], 0)
    assert_equal(r_valid[1], 0)


def test_r8_gap5_rigid_val_ternary_comptime_lits_and_assoc_alias() raises:
    """Gap 5: Rigid value-param ternaries (`Fixed[N]` vs `Fixed[M]`/`Fixed[1]`,
    `SIMD[dt1, 1]` vs `SIMD[dt2, 1]`), typed `comptime` initializer literals
    (`List`/`Dict`/`Set`), and associated `comptime` alias indirection."""
    var r_fnm = _check_src(
        (
            "struct Fixed[N: Int](Copyable, ImplicitlyCopyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def f[N: Int, M: Int](c: Bool, a: Fixed[N], b: Fixed[M]):\n"
            "    var x = a if c else b\n"
            "    _ = x\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_fixed_nm_neg.mojo",
    )
    assert_equal(r_fnm[0], 1)
    assert_true(_has_code(r_fnm[2], "incompatible-conditional-branches"))

    var r_fn1 = _check_src(
        (
            "struct Fixed[N: Int](Copyable, ImplicitlyCopyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def f[N: Int](c: Bool, a: Fixed[N], b: Fixed[1]):\n"
            "    var x = a if c else b\n"
            "    _ = x\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_fixed_n1_neg.mojo",
    )
    assert_equal(r_fn1[0], 1)
    assert_true(_has_code(r_fn1[2], "incompatible-conditional-branches"))

    var r_sdt = _check_src(
        (
            "def f[dt1: DType, dt2: DType](c: Bool, a: SIMD[dt1, 1], b:"
            " SIMD[dt2, 1]):\n"
            "    var x = a if c else b\n"
            "    _ = x\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_simd_dt_neg.mojo",
    )
    assert_equal(r_sdt[0], 1)
    assert_true(_has_code(r_sdt[2], "incompatible-conditional-branches"))

    var r_same = _check_src(
        (
            "struct Fixed[N: Int](Copyable, ImplicitlyCopyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def f[N: Int, dt: DType](c: Bool, a: Fixed[N], b: Fixed[N], s1:"
            " SIMD[dt, 1], s2: SIMD[dt, 1]):\n"
            "    var x = a if c else b\n"
            "    var y = s1 if c else s2\n"
            "    _ = x\n"
            "    _ = y\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_same_pos.mojo",
    )
    assert_equal(r_same[0], 0)
    assert_equal(r_same[1], 0)

    var r_ct_list = _check_src(
        'comptime X: List[Int] = [1, String("bad")]\ndef main(): pass\n',
        "m4c_r8_g5_ct_list_neg.mojo",
    )
    assert_equal(r_ct_list[0], 1)

    var r_ct_dict = _check_src(
        (
            "struct S:\n"
            "    comptime X: Dict[String, Int] = {1: 2}\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_ct_dict_neg.mojo",
    )
    assert_equal(r_ct_dict[0], 1)

    var r_ct_set = _check_src(
        (
            "from std.collections import Set\n"
            'comptime X: Set[Int] = {String("bad")}\n'
            "def main(): pass\n"
        ),
        "m4c_r8_g5_ct_set_neg.mojo",
    )
    assert_equal(r_ct_set[0], 1)

    var r_ct_pos = _check_src(
        (
            "from std.collections import Set\n"
            "comptime X1: List[Int] = [1, 2]\n"
            'comptime X2: Dict[String, Int] = {String("a"): 1}\n'
            "comptime X3: Set[Int] = {1, 2}\n"
            "def main():\n"
            "    comptime Y: List[Int] = [3, 4]\n"
        ),
        "m4c_r8_g5_ct_lits_pos.mojo",
    )
    assert_equal(r_ct_pos[0], 0)
    assert_equal(r_ct_pos[1], 0)

    var r_al_t2v = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "comptime MyInt = Int\n"
            "struct Bad(HasN):\n"
            "    comptime N = MyInt\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_alias_t2v_neg.mojo",
    )
    assert_equal(r_al_t2v[0], 1)
    assert_true(_has_code(r_al_t2v[2], "missing-trait-requirement"))

    var r_al_v2t = _check_src(
        (
            "trait HasT:\n"
            "    comptime T: Copyable\n"
            "comptime MyVal = 42\n"
            "struct Bad(HasT):\n"
            "    comptime T = MyVal\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_alias_v2t_neg.mojo",
    )
    assert_equal(r_al_v2t[0], 1)
    assert_true(_has_code(r_al_v2t[2], "missing-trait-requirement"))

    var r_al_pos = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "trait HasT:\n"
            "    comptime T: Copyable\n"
            "comptime MyInt = Int\n"
            "comptime MyVal = 42\n"
            "struct Good(HasN, HasT):\n"
            "    comptime N = MyVal\n"
            "    comptime T = MyInt\n"
            "def main(): pass\n"
        ),
        "m4c_r8_g5_alias_pos.mojo",
    )
    assert_equal(r_al_pos[0], 0)
    assert_equal(r_al_pos[1], 0)


def test_r9_gap1_poisoned_leaf_diamond_alias_dag_all_variants() raises:
    """Gap 1: ALL poisoned-leaf 511-deep diamond alias DAG variants finish in
    linear time with exact 1 primary error, zero SIGSEGV, zero comptime-step-limit,
    and zero duplicate diagnostics on type/field/return annotations."""

    def _make_dag(leaf: String, use_site: String) -> String:
        var s = String(
            "trait Special: pass\n"
            "struct Plain(Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "struct OnlySpecial[T: Special](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "struct NeedPos[N: Int](Copyable, Movable) where N > 0:\n"
            "    def __init__(out self): pass\n"
            "struct Pair[A: Copyable & Movable, B: Copyable & Movable]"
            "(Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
        )
        s += leaf + "\n"
        for i in range(1, 512):
            s += String(
                "comptime U_", i, " = Pair[U_", i - 1, ", U_", i - 1, "]\n"
            )
        s += use_site + "\n"
        return s^

    var use_ctor = String(
        "def main():\n    var p = Pair[U_511, U_511]()\n    _ = p"
    )

    var r_undef = _check_src(
        _make_dag("comptime U_0 = UndefinedLeaf", use_ctor),
        "m4c_r9_dag_undef_511.mojo",
    )
    assert_equal(r_undef[0], 1)
    assert_equal(r_undef[1], 1)
    assert_true(_has_code(r_undef[2], "undeclared-identifier"))
    assert_true(not _has_code(r_undef[2], "comptime-step-limit"))

    var r_div0 = _check_src(
        _make_dag("comptime U_0 = 1 // 0", use_ctor),
        "m4c_r9_dag_div0_511.mojo",
    )
    assert_equal(r_div0[0], 1)
    assert_equal(r_div0[1], 1)
    assert_true(_has_code(r_div0[2], "comptime-div-by-zero"))
    assert_true(not _has_code(r_div0[2], "comptime-step-limit"))

    var r_where = _check_src(
        _make_dag("comptime U_0 = NeedPos[-1]", use_ctor),
        "m4c_r9_dag_where_511.mojo",
    )
    assert_equal(r_where[0], 1)
    assert_equal(r_where[1], 1)
    assert_true(_has_code(r_where[2], "where-violated"))
    assert_true(not _has_code(r_where[2], "comptime-step-limit"))

    var r_arity = _check_src(
        _make_dag("comptime U_0 = Pair[Int]", use_ctor),
        "m4c_r9_dag_arity_511.mojo",
    )
    assert_equal(r_arity[0], 1)
    assert_equal(r_arity[1], 1)
    assert_true(_has_code(r_arity[2], "missing-required-param"))

    var r_type_ann = _check_src(
        _make_dag(
            "comptime U_0 = OnlySpecial[Plain]",
            "def f(p: Pair[U_511, U_511]): pass",
        ),
        "m4c_r9_dag_type_ann_511.mojo",
    )
    assert_equal(r_type_ann[0], 1)
    assert_equal(r_type_ann[1], 1)
    assert_true(_has_code(r_type_ann[2], "trait-not-implemented"))

    var r_field_ann = _check_src(
        _make_dag(
            "comptime U_0 = OnlySpecial[Plain]",
            "struct Holder:\n    var p: Pair[U_511, U_511]",
        ),
        "m4c_r9_dag_field_ann_511.mojo",
    )
    assert_equal(r_field_ann[0], 1)
    assert_equal(r_field_ann[1], 1)
    assert_true(_has_code(r_field_ann[2], "trait-not-implemented"))


def test_r9_gap2_variadic_tuple_box_self_witness() raises:
    """Gap 2: `Tuple[Box[Self.T], Box[Self.T]]` & `List[Tuple[Box[Self.T], Int]]`
    trait witnesses pass while `Tuple[Box[Int], Box[Self.T]]` rejects."""
    var r_pos = _check_src(
        (
            "trait Split2:\n"
            "    def split2(self) -> Tuple[Self, Self]: ...\n"
            "trait SplitList:\n"
            "    def items(self) -> List[Tuple[Self, Int]]: ...\n"
            "struct Box[T: Copyable & Movable]"
            "(Copyable, Movable, Split2, SplitList):\n"
            "    def __init__(out self): pass\n"
            "    def split2(self) -> Tuple[Box[Self.T], Box[Self.T]]:\n"
            "        return (Box[Self.T](), Box[Self.T]())\n"
            "    def items(self) -> List[Tuple[Box[Self.T], Int]]:\n"
            "        return List[Tuple[Box[Self.T], Int]]()\n"
            "def main():\n"
            "    var b = Box[Int]()\n"
            "    _ = b.split2()\n"
            "    _ = b.items()\n"
        ),
        "m4c_r9_g2_tuple_self_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "trait Split2:\n"
            "    def split2(self) -> Tuple[Self, Self]: ...\n"
            "struct Box[T: Copyable & Movable](Copyable, Movable, Split2):\n"
            "    def __init__(out self): pass\n"
            "    def split2(self) -> Tuple[Box[Int], Box[Self.T]]:\n"
            "        return (Box[Int](), Box[Self.T]())\n"
        ),
        "m4c_r9_g2_tuple_wrong_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "missing-trait-requirement"))


def test_r9_gap3_default_string_param_values() raises:
    """Gap 3: Default string parameter values (`S: String = \"a\"` and `'a'`)
    canonicalize quotes consistently with explicit `TagD[\"a\"]`."""
    var r_pos = _check_src(
        (
            'struct TagD[S: String = "a"](Copyable, Movable):\n'
            "    def __init__(out self): pass\n"
            "struct TagS[S: String = 'a'](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            'def take(x: TagD["a"]): pass\n'
            "def main():\n"
            '    var x: TagD["a"] = TagD()\n'
            '    var y: TagD[] = TagD["a"]()\n'
            '    var z: TagS["a"] = TagS()\n'
            "    take(TagD())\n"
            "    _ = x\n"
            "    _ = y\n"
            "    _ = z\n"
        ),
        "m4c_r9_g3_default_str_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            'struct TagD[S: String = "a"](Copyable, Movable):\n'
            "    def __init__(out self): pass\n"
            "def main():\n"
            '    var x: TagD["b"] = TagD()\n'
            "    _ = x\n"
        ),
        "m4c_r9_g3_default_str_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_r9_gap4_compound_where_and_value_alias_self() raises:
    """Gap 4: Compound boolean `where` (`and`/`or`/`not`) and value-typed /
    untyped `Self.<alias>` pass when satisfied and emit exact `unsatisfied-where`
    when violated."""
    var r_pos = _check_src(
        (
            "struct H1[T: Copyable & Movable, N: Int]:\n    comptime Elem:"
            " AnyType = Int\n    def __init__(out self): pass\n    def"
            " ok_and(self) -> Int where Self.T == Self.Elem and Self.N > 0:"
            " return 1\n    def ok_or(self) -> Int where Self.T == Self.Elem or"
            " Self.N > 0: return 1\n    def ok_not(self) -> Int where not"
            " (Self.T == Self.Elem): return 1\nstruct H2[N: Int]:\n    comptime"
            " Target: Int = 4\n    comptime TargetU = 4\n    comptime MinN: Int"
            " = 2\n    def __init__(out self): pass\n    def eq_typed(self) ->"
            " Int where Self.N == Self.Target: return 1\n    def"
            " eq_untyped(self) -> Int where Self.N == Self.TargetU: return 1\n "
            "   def gt_min(self) -> Int where Self.N > Self.MinN: return 1\ndef"
            " main():\n    _ = H1[Int, 2]().ok_and()\n    _ = H1[String,"
            " 2]().ok_or()\n    _ = H1[String, 2]().ok_not()\n    _ ="
            " H2[4]().eq_typed()\n    _ = H2[4]().eq_untyped()\n    _ ="
            " H2[5]().gt_min()\n"
        ),
        "m4c_r9_g4_where_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_and_neg = _check_src(
        (
            "struct H1[T: Copyable & Movable, N: Int]:\n"
            "    comptime Elem: AnyType = Int\n"
            "    def __init__(out self): pass\n"
            "    def ok(self) -> Int where Self.T == Self.Elem and Self.N > 0:"
            " return 1\n"
            "def main(): _ = H1[String, 2]().ok()\n"
        ),
        "m4c_r9_g4_where_and_neg.mojo",
    )
    assert_equal(r_and_neg[0], 1)
    assert_true(_has_code(r_and_neg[2], "unsatisfied-where"))

    var r_not_neg = _check_src(
        (
            "struct H1[T: Copyable & Movable]:\n"
            "    comptime Elem: AnyType = Int\n"
            "    def __init__(out self): pass\n"
            "    def ok(self) -> Int where not (Self.T == Self.Elem):"
            " return 1\n"
            "def main(): _ = H1[Int]().ok()\n"
        ),
        "m4c_r9_g4_where_not_neg.mojo",
    )
    assert_equal(r_not_neg[0], 1)
    assert_true(_has_code(r_not_neg[2], "unsatisfied-where"))

    var r_val_neg = _check_src(
        (
            "struct H2[N: Int]:\n"
            "    comptime Target: Int = 4\n"
            "    def __init__(out self): pass\n"
            "    def ok(self) -> Int where Self.N == Self.Target: return 1\n"
            "def main(): _ = H2[5]().ok()\n"
        ),
        "m4c_r9_g4_where_val_neg.mojo",
    )
    assert_equal(r_val_neg[0], 1)
    assert_true(_has_code(r_val_neg[2], "unsatisfied-where"))


def test_r9_gap5_five_targeted_m4_negatives() raises:
    """Gap 5: fn_type raises bound, unbounded generic K in Dict/Set/MyMap,
    undefined comptime type ann, cross-struct Other.X alias, and Fixed[N] vs Fixed[N+1].
    """
    # 5a: fn_type raises bound
    var r_5a_neg = _check_src(
        (
            "trait Special: pass\n"
            "struct Plain(Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "struct OnlySpecial[T: Special](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def take(f: def() raises OnlySpecial[Plain] -> Int): pass\n"
        ),
        "m4c_r9_g5a_neg.mojo",
    )
    assert_equal(r_5a_neg[0], 1)
    assert_true(_has_code(r_5a_neg[2], "trait-not-implemented"))

    var r_5a_pos = _check_src(
        "def take(f: def() raises Error -> Int): pass\n",
        "m4c_r9_g5a_pos.mojo",
    )
    assert_equal(r_5a_pos[0], 0)

    # 5b: Unbounded generic K in Dict / Set / MyMap
    var r_5b_dict = _check_src(
        (
            "from std.collections import Dict\n"
            "def f[K: Copyable & Movable](d: Dict[K, Int]): pass\n"
        ),
        "m4c_r9_g5b_dict_neg.mojo",
    )
    assert_equal(r_5b_dict[0], 1)

    var r_5b_set = _check_src(
        (
            "from std.collections import Set\n"
            "def f[K: Copyable & Movable](s: Set[K]): pass\n"
        ),
        "m4c_r9_g5b_set_neg.mojo",
    )
    assert_equal(r_5b_set[0], 1)

    var r_5b_pos = _check_src(
        (
            "from std.collections import Dict, Set\n"
            "def f1[K: KeyElement](d: Dict[K, Int], s: Set[K]): pass\n"
            "def f2[K: Copyable & Movable](d: Dict[K, Int])"
            " where conforms_to(K, KeyElement): pass\n"
        ),
        "m4c_r9_g5b_pos.mojo",
    )
    assert_equal(r_5b_pos[0], 0)
    assert_equal(r_5b_pos[1], 0)

    # 5c: Undefined type annotation on comptime decl
    var r_5c_neg = _check_src(
        "comptime X: UndefinedType = 1\n",
        "m4c_r9_g5c_neg.mojo",
    )
    assert_equal(r_5c_neg[0], 1)
    assert_true(_has_code(r_5c_neg[2], "undeclared-identifier"))

    # 5d: Cross-struct associated comptime alias indirection
    var r_5d_neg = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct Other:\n"
            "    comptime X = Int\n"
            "struct Bad(HasN):\n"
            "    comptime N = Other.X\n"
        ),
        "m4c_r9_g5d_neg.mojo",
    )
    assert_equal(r_5d_neg[0], 1)
    assert_true(_has_code(r_5d_neg[2], "missing-trait-requirement"))

    var r_5d_pos = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct Other:\n"
            "    comptime X = 42\n"
            "struct Good(HasN):\n"
            "    comptime N = Other.X\n"
        ),
        "m4c_r9_g5d_pos.mojo",
    )
    assert_equal(r_5d_pos[0], 0)

    # 5e: Computed rigid value-param expression in ternary
    var r_5e_neg = _check_src(
        (
            "struct Fixed[N: Int](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def f[N: Int](c: Bool, a: Fixed[N], b: Fixed[N + 1]):\n"
            "    var r = a.copy() if c else b.copy()\n"
            "    _ = r\n"
        ),
        "m4c_r9_g5e_neg.mojo",
    )
    assert_equal(r_5e_neg[0], 1)
    assert_true(_has_code(r_5e_neg[2], "incompatible-conditional-branches"))

    var r_5e_pos = _check_src(
        (
            "struct Fixed[N: Int](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def f[N: Int](c: Bool, a: Fixed[N + 1], b: Fixed[N + 1]):\n"
            "    var r = a.copy() if c else b.copy()\n"
            "    _ = r\n"
        ),
        "m4c_r9_g5e_pos.mojo",
    )
    assert_equal(r_5e_pos[0], 0)


def test_r10_b1_decoded_mojoc_trait_hierarchy_and_subtrait_aliases() raises:
    """Blocker 1: real decoded `.mojoc` / `.mojo` trait ancestry (no hardcoded
    stdlib table) — rejects drifted stdlib FNs and accepts subtraits of
    `KeyElement` / `mojo_source` trait-intersection aliases."""
    # 4 Auditor stdlib-drift FNs + KeyElement -> Copyable must ALL reject
    var r_mov_deinit = _check_src(
        (
            "struct NeedDeinit[T: Deinitable]: pass\n"
            "def f[T: Movable](x: NeedDeinit[T]): pass\n"
        ),
        "m4c_r10_b1_mov_deinit_neg.mojo",
    )
    assert_equal(r_mov_deinit[0], 1)
    assert_true(_has_code(r_mov_deinit[2], "trait-not-implemented"))

    var r_copy_deinit = _check_src(
        (
            "struct NeedDeinit[T: Deinitable]: pass\n"
            "def f[T: Copyable](x: NeedDeinit[T]): pass\n"
        ),
        "m4c_r10_b1_copy_deinit_neg.mojo",
    )
    assert_equal(r_copy_deinit[0], 1)
    assert_true(_has_code(r_copy_deinit[2], "trait-not-implemented"))

    var r_reg_copy = _check_src(
        (
            "struct NeedCopy[T: Copyable]: pass\n"
            "def f[T: RegisterPassable](x: NeedCopy[T]): pass\n"
        ),
        "m4c_r10_b1_reg_copy_neg.mojo",
    )
    assert_equal(r_reg_copy[0], 1)
    assert_true(_has_code(r_reg_copy[2], "trait-not-implemented"))

    var r_reg_ic = _check_src(
        (
            "struct NeedImpCopy[T: ImplicitlyCopyable]: pass\n"
            "def f[T: RegisterPassable](x: NeedImpCopy[T]): pass\n"
        ),
        "m4c_r10_b1_reg_ic_neg.mojo",
    )
    assert_equal(r_reg_ic[0], 1)
    assert_true(_has_code(r_reg_ic[2], "trait-not-implemented"))

    var r_key_copy = _check_src(
        (
            "struct NeedCopy[T: Copyable]: pass\n"
            "def f[T: KeyElement](x: NeedCopy[T]): pass\n"
        ),
        "m4c_r10_b1_key_copy_neg.mojo",
    )
    assert_equal(r_key_copy[0], 1)
    assert_true(_has_code(r_key_copy[2], "trait-not-implemented"))

    # Positive: subtraits of stdlib `KeyElement` and `mojo_source` intersection aliases
    var r_subkey_pos = _check_src(
        (
            "from std.collections import Dict, Set\n"
            "trait MySubKey(KeyElement): pass\n"
            "struct MyMap[K: KeyElement](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "struct Wrap[K: MySubKey]:\n"
            "    var m: MyMap[Self.K]\n"
            "    def __init__(out self):\n"
            "        self.m = MyMap[Self.K]()\n"
            "def f1[K: MySubKey](d: Dict[K, Int], s: Set[K], m: MyMap[K]):"
            " pass\n"
        ),
        "m4c_r10_b1_subkey_pos.mojo",
    )
    assert_equal(r_subkey_pos[0], 0)
    assert_equal(r_subkey_pos[1], 0)

    var r_subab_pos = _check_src(
        (
            "trait A: pass\n"
            "trait B: pass\n"
            "comptime AB = A & B\n"
            "trait SubAB(AB): pass\n"
            "struct NeedA[T: A](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "struct NeedB[T: B](Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def f3[K: SubAB](a: NeedA[K], b: NeedB[K]): pass\n"
        ),
        "m4c_r10_b1_subab_pos.mojo",
    )
    assert_equal(r_subab_pos[0], 0)
    assert_equal(r_subab_pos[1], 0)

    # Positive: real std.mojoc implications still hold
    var r_std_pos = _check_src(
        (
            "struct NeedMov[T: Movable]: pass\n"
            "struct NeedCopy[T: Copyable]: pass\n"
            "struct NeedReg[T: RegisterPassable]: pass\n"
            "struct NeedIC[T: ImplicitlyCopyable]: pass\n"
            "def f1[T: Copyable](x: NeedMov[T]): pass\n"
            "def f2[T: ImplicitlyCopyable](x: NeedCopy[T], y: NeedMov[T]):"
            " pass\n"
            "def f3[T: TrivialRegisterPassable](x: NeedReg[T], y: NeedIC[T]):"
            " pass\n"
        ),
        "m4c_r10_b1_std_pos.mojo",
    )
    assert_equal(r_std_pos[0], 0)
    assert_equal(r_std_pos[1], 0)


def test_r10_b2_method_where_conforms_to_enclosing_struct_param() raises:
    """Blocker 2: method-level `where conforms_to(Self.K, Trait)` passes on
    enclosing struct params while depth-0 method params and depth-1 struct
    params never alias each other."""
    var r_pos = _check_src(
        (
            "from std.collections import Dict\n"
            "trait Special: pass\n"
            "struct OnlySpecial[T: Special](Copyable):\n"
            "    def __init__(out self): pass\n"
            "struct Box[K: Copyable]:\n"
            "    def __init__(out self): pass\n"
            "    def use_dict(self, d: Dict[Self.K, Int])"
            " where conforms_to(Self.K, KeyElement): pass\n"
            "    def use_spec(self, x: OnlySpecial[Self.K])"
            " where conforms_to(Self.K, Special): pass\n"
            "    def use_both(self, d: Dict[Self.K, Int],"
            " x: OnlySpecial[Self.K])"
            " where conforms_to(Self.K, KeyElement)"
            " and conforms_to(Self.K, Special): pass\n"
        ),
        "m4c_r10_b2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative depth-confusion 1: method param M has KeyElement, NOT Self.K
    var r_neg1 = _check_src(
        (
            "from std.collections import Dict\n"
            "struct Box[K: Copyable]:\n"
            "    def __init__(out self): pass\n"
            "    def bad[M: Copyable](self, d: Dict[Self.K, Int])"
            " where conforms_to(M, KeyElement): pass\n"
        ),
        "m4c_r10_b2_depth_confuse1_neg.mojo",
    )
    assert_equal(r_neg1[0], 1)
    assert_true(_has_code(r_neg1[2], "trait-not-implemented"))

    # Negative depth-confusion 2: Self.K has KeyElement, NOT method param M
    var r_neg2 = _check_src(
        (
            "from std.collections import Dict\n"
            "struct Box[K: Copyable]:\n"
            "    def __init__(out self): pass\n"
            "    def bad2[M: Copyable](self, d: Dict[M, Int])"
            " where conforms_to(Self.K, KeyElement): pass\n"
        ),
        "m4c_r10_b2_depth_confuse2_neg.mojo",
    )
    assert_equal(r_neg2[0], 1)
    assert_true(_has_code(r_neg2[2], "trait-not-implemented"))


def test_r10_b3_where_reassoc_commute_and_3way_chained_cmp() raises:
    """Blocker 3 + Gap 4c: right-associated `and`/`or`, commuted arithmetic, and
    3-way `chained_cmp` (`Self.MinN <= Self.N <= Self.MaxN`) in `where`."""
    var r_pos = _check_src(
        (
            "struct H[T: Copyable, N: Int]:\n"
            "    comptime Elem: AnyType = Int\n"
            "    comptime MinN: Int = 2\n"
            "    def __init__(out self): pass\n"
            "    def ok1(self) -> Int where Self.T == Self.Elem"
            " and (Self.N > Self.MinN and Self.N < 99): return 1\n"
            "    def ok2(self) -> Int where Self.T == Float64"
            " or (Self.T == Self.Elem or Self.N > 10): return 1\n"
            "    def ok3(self) -> Int where Self.N > 0"
            " and (Self.N > Self.MinN and Self.N < 10): return 1\n"
            "    def ok4(self) -> Int where 1 + Self.MinN == Self.N:"
            " return 1\n"
            "    def ok5(self) -> Int where"
            " (Self.T == Self.Elem or Self.T == Float64)"
            " and (Self.N > Self.MinN and not (Self.N == 99)): return 1\n"
            "def main():\n"
            "    _ = H[Int, 5]().ok1()\n"
            "    _ = H[Int, 0]().ok2()\n"
            "    _ = H[Int, 5]().ok3()\n"
            "    _ = H[Int, 3]().ok4()\n"
            "    _ = H[Float64, 5]().ok5()\n"
        ),
        "m4c_r10_b3_ok1_to_ok5_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_c3_pos = _check_src(
        (
            "struct H4[N: Int]:\n"
            "    comptime MinN: Int = 1\n"
            "    comptime MaxN: Int = 5\n"
            "    def __init__(out self): pass\n"
            "    def ok(self) -> Int where Self.MinN <= Self.N <= Self.MaxN:"
            " return 1\n"
            "def main():\n"
            "    _ = H4[3]().ok()\n"
        ),
        "m4c_r10_b3_chained3_pos.mojo",
    )
    assert_equal(r_c3_pos[0], 0)
    assert_equal(r_c3_pos[1], 0)

    var r_c3_neg = _check_src(
        (
            "struct H4[N: Int]:\n"
            "    comptime MinN: Int = 1\n"
            "    comptime MaxN: Int = 5\n"
            "    def __init__(out self): pass\n"
            "    def ok(self) -> Int where Self.MinN <= Self.N <= Self.MaxN:"
            " return 1\n"
            "def main():\n"
            "    _ = H4[9]().ok()\n"
        ),
        "m4c_r10_b3_chained3_neg.mojo",
    )
    assert_equal(r_c3_neg[0], 1)
    assert_true(_has_code(r_c3_neg[2], "unsatisfied-where"))


def test_r10_b4_witness_tuple_nested_self_default_str_alias_and_generic_other() raises:
    """Blocker 4 (4a, 4b, 4d, 4e): Tuple witness param soundness, nested def
    `Self.T`, default string alias `DEF_S`, and generic cross-struct
    `Other[Int].X`."""
    # 4a negative & positive
    var r_4a_neg = _check_src(
        (
            "trait Combine:\n"
            "    def combine(self, x: Tuple[Self, Self]) -> Tuple[Self, Int]:"
            " ...\n"
            "@fieldwise_init\n"
            "struct Box[T: Copyable & Deinitable](Combine, Copyable):\n"
            "    var v: Self.T\n"
            "    def combine(self, x: Tuple[Box[Int], Box[Self.T]])"
            " -> Tuple[Box[Self.T], Int]:\n"
            "        return (self.copy(), 1)\n"
        ),
        "m4c_r10_b4a_neg.mojo",
    )
    assert_equal(r_4a_neg[0], 1)
    assert_true(_has_code(r_4a_neg[2], "missing-trait-requirement"))

    var r_4a_pos = _check_src(
        (
            "trait Combine:\n"
            "    def combine(self, x: Tuple[Self, Self]) -> Tuple[Self, Int]:"
            " ...\n"
            "@fieldwise_init\n"
            "struct Box[T: Copyable & Deinitable](Combine, Copyable):\n"
            "    var v: Self.T\n"
            "    def combine(self, x: Tuple[Box[Self.T], Box[Self.T]])"
            " -> Tuple[Box[Self.T], Int]:\n"
            "        return (self.copy(), 1)\n"
        ),
        "m4c_r10_b4a_pos.mojo",
    )
    assert_equal(r_4a_pos[0], 0)
    assert_equal(r_4a_pos[1], 0)

    # 4b positive: nested def referencing enclosing struct's Self.T
    var r_4b_pos = _check_src(
        (
            "@fieldwise_init\n"
            "struct Box[T: Copyable & Deinitable](Copyable):\n"
            "    var v: Self.T\n"
            "    def make_cb(self) -> Int:\n"
            "        def cb(t: Tuple[Box[Self.T], Int]) -> Box[Self.T]:\n"
            "            return Box[Self.T](t[0].v.copy())\n"
            "        var f: def(Tuple[Box[Self.T], Int]) thin -> Box[Self.T]"
            " = cb\n"
            "        _ = f\n"
            "        return 0\n"
            "def main():\n"
            "    _ = Box[Int](1).make_cb()\n"
        ),
        "m4c_r10_b4b_pos.mojo",
    )
    assert_equal(r_4b_pos[0], 0)
    assert_equal(r_4b_pos[1], 0)

    # 4d negative & positive: default string param referencing comptime alias
    var r_4d_neg = _check_src(
        (
            'comptime DEF_S: String = "a"\n'
            "struct TagRef[S: String = DEF_S]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            '    var x: TagRef["b"] = TagRef()\n'
        ),
        "m4c_r10_b4d_neg.mojo",
    )
    assert_equal(r_4d_neg[0], 1)

    var r_4d_pos = _check_src(
        (
            'comptime DEF_S: String = "a"\n'
            "struct TagRef[S: String = DEF_S]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            '    var y: TagRef["a"] = TagRef()\n'
            "    _ = y\n"
        ),
        "m4c_r10_b4d_pos.mojo",
    )
    assert_equal(r_4d_pos[0], 0)
    assert_equal(r_4d_pos[1], 0)

    # 4e negative & positive: generic cross-struct comptime alias
    var r_4e_neg = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct Other[T: AnyType]:\n"
            "    comptime X = Self.T\n"
            "struct Bad(HasN):\n"
            "    comptime N = Other[Int].X\n"
        ),
        "m4c_r10_b4e_neg.mojo",
    )
    assert_equal(r_4e_neg[0], 1)
    assert_true(_has_code(r_4e_neg[2], "missing-trait-requirement"))

    var r_4e_pos = _check_src(
        (
            "trait HasN:\n"
            "    comptime N: Int\n"
            "struct OtherV[V: Int]:\n"
            "    comptime X = Self.V\n"
            "struct Good(HasN):\n"
            "    comptime N = OtherV[7].X\n"
        ),
        "m4c_r10_b4e_pos.mojo",
    )
    assert_equal(r_4e_pos[0], 0)
    assert_equal(r_4e_pos[1], 0)


def test_r10_polish_raises_dedup_and_raising_fn_leaf_dag() raises:
    """Minor Polish: exact 1 diagnostic on `def f() raises Pair[U_15, U_15]` and
    on `comptime U_0 = raising_fn()` diamond alias DAG without step-limit."""
    var src_raises = String(
        "trait Special: pass\n"
        "struct Plain: pass\n"
        "struct OnlySpecial[T: Special]: pass\n"
        "struct Pair[A: AnyType, B: AnyType]: pass\n"
        "comptime U_0 = OnlySpecial[Plain]\n"
    )
    for i in range(1, 16):
        src_raises += String(
            "comptime U_", i, " = Pair[U_", i - 1, ", U_", i - 1, "]\n"
        )
    src_raises += "def f() raises Pair[U_15, U_15]: pass\n"
    var r_raises = _check_src(src_raises, "m4c_r10_polish_raises_dag.mojo")
    assert_equal(r_raises[0], 1)
    assert_equal(r_raises[1], 1)
    assert_true(_has_code(r_raises[2], "trait-not-implemented"))

    var src_rf = String(
        "struct Pair[A: AnyType, B: AnyType]: pass\n"
        "def raising_fn() raises -> Int: return 1\n"
        "comptime U_0 = raising_fn()\n"
    )
    for i in range(1, 16):
        src_rf += String(
            "comptime U_", i, " = Pair[U_", i - 1, ", U_", i - 1, "]\n"
        )
    src_rf += "def f():\n    var x: Pair[U_15, U_15]\n"
    var r_rf = _check_src(src_rf, "m4c_r10_polish_raising_fn_dag.mojo")
    assert_equal(r_rf[0], 1)
    assert_equal(r_rf[1], 1)
    assert_true(_has_code(r_rf[2], "comptime-raising-call"))
    assert_false(_has_code(r_rf[2], "comptime-step-limit"))


def test_r11_gap1_nominal_struct_and_extension_subtrait_aliases() raises:
    """Gap 1: Nominal structs and `__extension`s conforming to subtraits of trait
    aliases / intersections (`MySubKey(KeyElement)`, `SubKey2(MySubKey)`,
    `SubAB(AB)`, `Sub2(Sub1(ABC))`) imply ancestor traits while non-conforming
    structs/extensions still reject."""
    var r_mykey = _check_src(
        (
            "from std.hash.hasher import Hasher\n"
            "trait MySubKey(KeyElement): pass\n"
            "trait SubKey2(MySubKey): pass\n"
            "struct MyKey(MySubKey):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "    def __eq__(self, other: Self) -> Bool: return self.v =="
            " other.v\n"
            "    def __hash__[H: Hasher](self, mut hasher: H): pass\n"
            "struct MyKey2(SubKey2):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int): self.v = v\n"
            "    def __eq__(self, other: Self) -> Bool: return self.v =="
            " other.v\n"
            "    def __hash__[H: Hasher](self, mut hasher: H): pass\n"
            "def f(d1: Dict[MyKey, Int], d2: Dict[MyKey2, Int]): pass\n"
        ),
        "m4c_r11_g1_mykey_pos.mojo",
    )
    assert_equal(r_mykey[0], 0)
    assert_equal(r_mykey[1], 0)

    var r_subab = _check_src(
        (
            "trait A: pass\n"
            "trait B: pass\n"
            "trait C: pass\n"
            "comptime AB = A & B\n"
            "comptime ABC = AB & C\n"
            "trait SubAB(AB): pass\n"
            "trait Sub1(ABC): pass\n"
            "trait Sub2(Sub1): pass\n"
            "struct S1(SubAB):\n"
            "    def __init__(out self): pass\n"
            "struct S2(Sub2):\n"
            "    def __init__(out self): pass\n"
            "struct S3:\n"
            "    def __init__(out self): pass\n"
            "__extension S3(SubAB): pass\n"
            "struct NeedA[T: A]:\n"
            "    def __init__(out self): pass\n"
            "struct NeedAB[T: AB]:\n"
            "    def __init__(out self): pass\n"
            "struct NeedC[T: C]:\n"
            "    def __init__(out self): pass\n"
            "def g(a: NeedA[S1], ab: NeedAB[S1], c: NeedC[S2], ea: NeedA[S3]):"
            " pass\n"
        ),
        "m4c_r11_g1_subab_pos.mojo",
    )
    assert_equal(r_subab[0], 0)
    assert_equal(r_subab[1], 0)

    var r_neg1 = _check_src(
        (
            "trait A: pass\n"
            "trait B: pass\n"
            "comptime AB = A & B\n"
            "trait SubA(A): pass\n"
            "struct S(SubA):\n"
            "    def __init__(out self): pass\n"
            "struct NeedAB[T: AB]:\n"
            "    def __init__(out self): pass\n"
            "def g(ab: NeedAB[S]): pass\n"
        ),
        "m4c_r11_g1_suba_needab_neg.mojo",
    )
    assert_equal(r_neg1[0], 1)
    assert_true(_has_code(r_neg1[2], "trait-not-implemented"))

    var r_neg2 = _check_src(
        (
            "trait A: pass\n"
            "trait B: pass\n"
            "trait SubA(A): pass\n"
            "struct S:\n"
            "    def __init__(out self): pass\n"
            "__extension S(SubA): pass\n"
            "struct NeedB[T: B]:\n"
            "    def __init__(out self): pass\n"
            "def g(b: NeedB[S]): pass\n"
        ),
        "m4c_r11_g1_ext_suba_needb_neg.mojo",
    )
    assert_equal(r_neg2[0], 1)
    assert_true(_has_code(r_neg2[2], "trait-not-implemented"))


def test_r11_gap2_trait_assoc_type_in_containers() raises:
    """Gap 2: Trait associated types `Self.Elem` nested inside `Tuple`,
    `Optional`, and `List` (params and return types, generic and concrete
    structs, single-trait / intersection / `AnyType` bounds) pass while genuine
    element-type mismatches still reject."""
    var r_pos = _check_src(
        (
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def ft(self, x: Tuple[Self.Elem, Int]) -> Self.Elem: ...\n"
            "    def fo(self, x: Optional[Self.Elem]) -> Bool: ...\n"
            "    def fl(self, x: List[Self.Elem]) -> Int: ...\n"
            "    def fr(self, x: Self.Elem) -> Tuple[Self.Elem, Int]: ...\n"
            "struct WrapG[T: Copyable & Movable](HasElem, Copyable, Movable):\n"
            "    comptime Elem = Self.T\n"
            "    def __init__(out self): pass\n"
            "    def ft(self, x: Tuple[Self.T, Int]) -> Self.T: return"
            " x[0].copy()\n"
            "    def fo(self, x: Optional[Self.T]) -> Bool: return Bool(x)\n"
            "    def fl(self, x: List[Self.T]) -> Int: return len(x)\n"
            "    def fr(self, x: Self.T) -> Tuple[Self.T, Int]: return"
            " (x.copy(), 1)\n"
            "struct WrapC(HasElem, Copyable, Movable):\n"
            "    comptime Elem = Int\n"
            "    def __init__(out self): pass\n"
            "    def ft(self, x: Tuple[Int, Int]) -> Int: return x[0]\n"
            "    def fo(self, x: Optional[Int]) -> Bool: return Bool(x)\n"
            "    def fl(self, x: List[Int]) -> Int: return len(x)\n"
            "    def fr(self, x: Int) -> Tuple[Int, Int]: return (x, 1)\n"
            "trait HasAny:\n"
            "    comptime Elem: AnyType\n"
            "    def f(self, x: Tuple[Self.Elem, Int]) -> Int: ...\n"
            "struct WrapAny(HasAny):\n"
            "    comptime Elem = Int\n"
            "    def __init__(out self): pass\n"
            "    def f(self, x: Tuple[Int, Int]) -> Int: return x[1]\n"
        ),
        "m4c_r11_g2_assoc_containers_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg_slot0 = _check_src(
        (
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def f(self, x: Tuple[Self.Elem, Int]) -> Self.Elem: ...\n"
            "struct Wrap(HasElem, Copyable, Movable):\n"
            "    comptime Elem = Int\n"
            "    def __init__(out self): pass\n"
            "    def f(self, x: Tuple[String, Int]) -> Int: return x[1]\n"
        ),
        "m4c_r11_g2_concrete_slot0_neg.mojo",
    )
    assert_equal(r_neg_slot0[0], 1)
    assert_true(_has_code(r_neg_slot0[2], "missing-trait-requirement"))

    var r_neg_slot1 = _check_src(
        (
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def f(self, x: Tuple[Self.Elem, Int]) -> Self.Elem: ...\n"
            "struct Wrap[T: Copyable & Movable](HasElem, Copyable, Movable):\n"
            "    comptime Elem = Self.T\n"
            "    def __init__(out self): pass\n"
            "    def f(self, x: Tuple[Self.T, String]) -> Self.T: return"
            " x[0].copy()\n"
        ),
        "m4c_r11_g2_generic_slot1_neg.mojo",
    )
    assert_equal(r_neg_slot1[0], 1)
    assert_true(_has_code(r_neg_slot1[2], "missing-trait-requirement"))

    var r_neg_ret = _check_src(
        (
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def f(self, x: Self.Elem) -> Tuple[Self.Elem, Int]: ...\n"
            "struct Wrap(HasElem, Copyable, Movable):\n"
            "    comptime Elem = Int\n"
            "    def __init__(out self): pass\n"
            '    def f(self, x: Int) -> Tuple[Int, String]: return (x, "bad")\n'
        ),
        "m4c_r11_g2_ret_neg.mojo",
    )
    assert_equal(r_neg_ret[0], 1)
    assert_true(_has_code(r_neg_ret[2], "missing-trait-requirement"))


def test_r11_gap3_bit_not_and_struct_chained_where() raises:
    """Gap 3: Unary `~` (`bit_not`) two's complement folding (`~0 == -1`,
    `~5 == -6`, `~(-1) == 0`, `~Self.X == Self.N`) and struct-level 3-way
    `chained_cmp` `where` constraints (`0 <= N <= 10`, `LO <= N <= HI`)."""
    var r_pos = _check_src(
        (
            "comptime LO: Int = 2\n"
            "comptime HI: Int = 8\n"
            "def go0[N: Int]() -> Int where ~0 == N: return 1\n"
            "def go5[N: Int]() -> Int where ~5 == N: return 1\n"
            "def go_m1[N: Int]() -> Int where ~(-1) == N: return 1\n"
            "struct BN[N: Int]:\n"
            "    comptime X: Int = 0\n"
            "    def __init__(out self): pass\n"
            "    def go(self) -> Int where ~Self.X == Self.N: return 1\n"
            "struct Ranged[N: Int] where 0 <= N <= 10:\n"
            "    def __init__(out self): pass\n"
            "struct RangedA[N: Int] where LO <= N <= HI:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    _ = go0[-1]()\n"
            "    _ = go5[-6]()\n"
            "    _ = go_m1[0]()\n"
            "    _ = BN[-1]().go()\n"
            "    _ = Ranged[5]()\n"
            "    _ = RangedA[5]()\n"
        ),
        "m4c_r11_g3_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_bn_neg = _check_src(
        (
            "def go[N: Int]() -> Int where ~0 == N: return 1\n"
            "def main():\n"
            "    _ = go[0]()\n"
        ),
        "m4c_r11_g3_bitnot_neg.mojo",
    )
    assert_equal(r_bn_neg[0], 1)
    assert_true(_has_code(r_bn_neg[2], "where-violated"))

    var r_bn_self_neg = _check_src(
        (
            "struct BN[N: Int]:\n"
            "    comptime X: Int = 0\n"
            "    def __init__(out self): pass\n"
            "    def go(self) -> Int where ~Self.X == Self.N: return 1\n"
            "def main():\n"
            "    _ = BN[0]().go()\n"
        ),
        "m4c_r11_g3_bitnot_self_neg.mojo",
    )
    assert_equal(r_bn_self_neg[0], 1)
    assert_true(_has_code(r_bn_self_neg[2], "unsatisfied-where"))

    var r_ranged_neg = _check_src(
        (
            "struct Ranged[N: Int] where 0 <= N <= 10:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    _ = Ranged[12]()\n"
        ),
        "m4c_r11_g3_ranged_neg.mojo",
    )
    assert_equal(r_ranged_neg[0], 1)
    assert_true(_has_code(r_ranged_neg[2], "where-violated"))

    var r_rangeda_neg = _check_src(
        (
            "comptime LO: Int = 2\n"
            "comptime HI: Int = 8\n"
            "struct RangedA[N: Int] where LO <= N <= HI:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    _ = RangedA[12]()\n"
        ),
        "m4c_r11_g3_rangeda_neg.mojo",
    )
    assert_equal(r_rangeda_neg[0], 1)
    assert_true(_has_code(r_rangeda_neg[2], "where-violated"))


def test_r11_gap4_struct_scoped_and_computed_string_defaults() raises:
    """Gap 4: Struct-scoped comptime alias defaults (`Cfg.S`, `Cfg.N`) and
    computed string concatenation comptime alias defaults (`\"a\" + \"b\"`)."""
    var r_pos = _check_src(
        (
            "struct Cfg:\n"
            '    comptime S: String = "a"\n'
            "    comptime N: Int = 4\n"
            'comptime S1: String = "a" + "b"\n'
            'comptime L1 = "a" + "b"\n'
            'comptime L2 = L1 + "c"\n'
            "struct TagCfg[S: String = Cfg.S]:\n"
            "    def __init__(out self): pass\n"
            "struct ArrCfg[N: Int = Cfg.N]:\n"
            "    def __init__(out self): pass\n"
            "struct TagRef[S: String = S1]:\n"
            "    def __init__(out self): pass\n"
            "struct TagLit[S: String = L2]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            '    var a: TagCfg["a"] = TagCfg()\n'
            "    var b: ArrCfg[4] = ArrCfg()\n"
            '    var c: TagRef["ab"] = TagRef()\n'
            '    var d: TagLit["abc"] = TagLit()\n'
            "    _ = a\n"
            "    _ = b\n"
            "    _ = c\n"
            "    _ = d\n"
        ),
        "m4c_r11_g4_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_cfg_s_neg = _check_src(
        (
            "struct Cfg:\n"
            '    comptime S: String = "a"\n'
            "struct TagCfg[S: String = Cfg.S]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            '    var a: TagCfg["b"] = TagCfg()\n'
        ),
        "m4c_r11_g4_cfg_s_neg.mojo",
    )
    assert_equal(r_cfg_s_neg[0], 1)

    var r_cfg_n_neg = _check_src(
        (
            "struct Cfg:\n"
            "    comptime N: Int = 4\n"
            "struct ArrCfg[N: Int = Cfg.N]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var b: ArrCfg[5] = ArrCfg()\n"
        ),
        "m4c_r11_g4_cfg_n_neg.mojo",
    )
    assert_equal(r_cfg_n_neg[0], 1)

    var r_str_cat_neg = _check_src(
        (
            'comptime S1: String = "a" + "b"\n'
            "struct TagRef[S: String = S1]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            '    var x: TagRef["ac"] = TagRef()\n'
        ),
        "m4c_r11_g4_str_cat_neg.mojo",
    )
    assert_equal(r_str_cat_neg[0], 1)


def _rm_rf_m4c(path: String) raises:
    if not exists(path):
        return
    if isdir(path):
        var items = listdir(path)
        for i in range(len(items)):
            _rm_rf_m4c(join(path, items[i]))
        rmdir(path)
    else:
        remove(path)


def _check_multi_src(
    dir_name: String,
    var rel_paths: List[String],
    var srcs: List[String],
) raises -> Tuple[Int, Int, List[String]]:
    var root = join("build", dir_name)
    _rm_rf_m4c(root)
    makedirs(root, exist_ok=True)
    var abs_paths = List[String](capacity=len(rel_paths))
    try:
        for i in range(len(rel_paths)):
            var p = join(root, rel_paths[i])
            with open(p, "w") as fh:
                fh.write(srcs[i])
            abs_paths.append(p)
        var cfg = CheckerConfig()
        cfg.include_roots.append(root)
        var target_idx = len(abs_paths) - 1
        var t_paths: List[String] = [abs_paths[target_idx]]
        var t_srcs: List[String] = [srcs[target_idx].copy()]
        var res = CheckerDriver.check_files(cfg, t_paths^, t_srcs^)
        var codes = List[String]()
        for i in range(len(res.diag.records)):
            codes.append(res.diag.records[i].code)
        return (res.exit_code, res.error_count, codes^)
    finally:
        _rm_rf_m4c(root)


def test_r12_gap1_cross_module_trait_assoc_types() raises:
    """Gap 1: Cross-module trait methods referencing `Self.<alias>` alongside
    types, aliases, structs, and non-prelude imports (`Set`) from the trait's
    defining module resolve non-`Self` names in the trait method's own scope."""
    var trait_mod = String(
        "from std.collections import Set\n"
        "comptime LocalInt = Int\n"
        "comptime Shadow = Int\n"
        "struct Tag(Copyable, Movable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int): self.v = v\n"
        "trait HasElem:\n"
        "    comptime Elem: Copyable & Movable\n"
        "    def f(self, x: Tuple[Self.Elem, LocalInt]) -> Int: ...\n"
        "    def g(self, x: Tuple[Self.Elem, Set[Int]]) -> Int: ...\n"
        "    def h(self, x: Tuple[Self.Elem, Shadow]) -> Int: ...\n"
        "    def tag(self) -> Tuple[Self.Elem, Tag]: ...\n"
    )
    var main_pos = String(
        "from mod_trait import HasElem, Tag as MyTag\n"
        "from std.collections import Set as MySet\n"
        "comptime Shadow = String\n"
        "struct Wrap(HasElem):\n"
        "    comptime Elem = Int\n"
        "    def __init__(out self): pass\n"
        "    def f(self, x: Tuple[Int, Int]) -> Int: return x[0]\n"
        "    def g(self, x: Tuple[Int, MySet[Int]]) -> Int: return x[0]\n"
        "    def h(self, x: Tuple[Int, Int]) -> Int: return x[0]\n"
        "    def tag(self) -> Tuple[Int, MyTag]: return (1, MyTag(2))\n"
        "def main(): pass\n"
    )
    var r_pos = _check_multi_src(
        "test_tmp_m4c_r12_g1_pos",
        [String("mod_trait.mojo"), String("main.mojo")],
        [trait_mod.copy(), main_pos^],
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var main_neg = String(
        "from mod_trait import HasElem, Tag as MyTag\n"
        "from std.collections import Set as MySet\n"
        "comptime Shadow = String\n"
        "struct Wrap(HasElem):\n"
        "    comptime Elem = Int\n"
        "    def __init__(out self): pass\n"
        "    def f(self, x: Tuple[Int, Int]) -> Int: return x[0]\n"
        "    def g(self, x: Tuple[Int, MySet[Int]]) -> Int: return x[0]\n"
        "    def h(self, x: Tuple[Int, String]) -> Int: return x[0]\n"
        "    def tag(self) -> Tuple[Int, MyTag]: return (1, MyTag(2))\n"
        "def main(): pass\n"
    )
    var r_neg = _check_multi_src(
        "test_tmp_m4c_r12_g1_neg",
        [String("mod_trait.mojo"), String("main.mojo")],
        [trait_mod^, main_neg^],
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "missing-trait-requirement"))


def test_r12_gap2_named_out_trait_assoc_tuple() raises:
    """Gap 2: Named `out` trait methods with `Tuple[Self.Elem, Int]` match
    conforming witnesses and reject mismatched element types."""
    var r_pos = _check_src(
        (
            "trait HasElem:\n    comptime Elem: Copyable & Movable\n    def"
            " make(self, out res: Tuple[Self.Elem, Int]): ...\n    def"
            " make2(self, x: Self.Elem, out res: Tuple[Self.Elem, Int]):"
            " ...\nstruct Wrap(HasElem):\n    comptime Elem = Int\n    def"
            " __init__(out self): pass\n    def make(self, out res: Tuple[Int,"
            " Int]): res = (1, 2)\n    def make2(self, x: Int, out res:"
            " Tuple[Int, Int]): res = (x, 2)\ndef main(): pass\n"
        ),
        "m4c_r12_g2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def make(self, out res: Tuple[Self.Elem, Int]): ...\n"
            "struct Wrap(HasElem):\n"
            "    comptime Elem = Int\n"
            "    def __init__(out self): pass\n"
            '    def make(self, out res: Tuple[String, Int]): res = ("a", 2)\n'
            "def main(): pass\n"
        ),
        "m4c_r12_g2_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "missing-trait-requirement"))


def test_r12_gap3_variadic_containers_trait_assoc_types() raises:
    """Gap 3: Variadic generic containers (`std.utils.Variant[*Ts]`, generic
    struct `Wrap[T]`, and user-defined `MyVar[*Ts]` / `Tagged[Tag, *Ts]`)
    normalize variadic `ParamExprSpan`s consistently across Phase 2 and Phase 3.
    """
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct MyVar[*Ts: Copyable & Movable]:\n"
            "    def __init__(out self): pass\n"
            "struct Tagged[Tag: Int, *Ts: Copyable & Movable]:\n"
            "    def __init__(out self): pass\n"
            "trait HasVar:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def f2(self, x: Variant[Self.Elem, Int]) -> Int: ...\n"
            "    def f1(self, x: Variant[Self.Elem]) -> Int: ...\n"
            "    def fu(self, x: MyVar[Self.Elem, Int]) -> Int: ...\n"
            "    def ft(self, x: Tagged[1, Self.Elem, Int]) -> Int: ...\n"
            "struct Wrap(HasVar):\n"
            "    comptime Elem = String\n"
            "    def __init__(out self): pass\n"
            "    def f2(self, x: Variant[String, Int]) -> Int: return 0\n"
            "    def f1(self, x: Variant[String]) -> Int: return 0\n"
            "    def fu(self, x: MyVar[String, Int]) -> Int: return 0\n"
            "    def ft(self, x: Tagged[1, String, Int]) -> Int: return 0\n"
            "struct GenWrap[T: Copyable & Movable](HasVar):\n"
            "    comptime Elem = Self.T\n"
            "    def __init__(out self): pass\n"
            "    def f2(self, x: Variant[Self.T, Int]) -> Int: return 0\n"
            "    def f1(self, x: Variant[Self.T]) -> Int: return 0\n"
            "    def fu(self, x: MyVar[Self.T, Int]) -> Int: return 0\n"
            "    def ft(self, x: Tagged[1, Self.T, Int]) -> Int: return 0\n"
            "def main(): pass\n"
        ),
        "m4c_r12_g3_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg_var = _check_src(
        (
            "from std.utils import Variant\n"
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def f(self, x: Variant[Self.Elem, Int]) -> Int: ...\n"
            "struct Wrap(HasElem):\n"
            "    comptime Elem = String\n"
            "    def __init__(out self): pass\n"
            "    def f(self, x: Variant[Bool, Int]) -> Int: return 0\n"
            "def main(): pass\n"
        ),
        "m4c_r12_g3_var_neg.mojo",
    )
    assert_equal(r_neg_var[0], 1)
    assert_true(_has_code(r_neg_var[2], "missing-trait-requirement"))

    var r_neg_arity = _check_src(
        (
            "from std.utils import Variant\n"
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def f(self, x: Variant[Self.Elem, Int]) -> Int: ...\n"
            "struct Wrap(HasElem):\n"
            "    comptime Elem = String\n"
            "    def __init__(out self): pass\n"
            "    def f(self, x: Variant[String]) -> Int: return 0\n"
            "def main(): pass\n"
        ),
        "m4c_r12_g3_arity_neg.mojo",
    )
    assert_equal(r_neg_arity[0], 1)
    assert_true(_has_code(r_neg_arity[2], "missing-trait-requirement"))

    var r_neg_user = _check_src(
        (
            "struct MyVar[*Ts: Copyable & Movable]:\n"
            "    def __init__(out self): pass\n"
            "trait HasElem:\n"
            "    comptime Elem: Copyable & Movable\n"
            "    def f(self, x: MyVar[Self.Elem, Int]) -> Int: ...\n"
            "struct Wrap(HasElem):\n"
            "    comptime Elem = String\n"
            "    def __init__(out self): pass\n"
            "    def f(self, x: MyVar[Bool, Int]) -> Int: return 0\n"
            "def main(): pass\n"
        ),
        "m4c_r12_g3_user_neg.mojo",
    )
    assert_equal(r_neg_user[0], 1)
    assert_true(_has_code(r_neg_user[2], "missing-trait-requirement"))


def test_r12_gap4_param_struct_aliases_and_bool_bitnot() raises:
    """Gap 4 & Minor #1: Parameterized struct-scoped comptime aliases
    (`Cfg[3].N`, `Cfg[2].LO`, `Cfg[2].HI`, chained/const/string/bool) in
    struct/fn defaults & `where` constraints, plus symbolic `~B` on `Bool`."""
    var r_pos = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N: Int = Self.K + 1\n"
            "    comptime C: Int = 4\n"
            "    comptime B: Int = Self.N * 2\n"
            '    comptime S: String = "x" + "y"\n'
            "    comptime LO: Int = Self.K\n"
            "    comptime HI: Int = Self.K + 5\n"
            "struct Arr[N: Int = Cfg[3].N]:\n"
            "    def __init__(out self): pass\n"
            "struct ArrC[N: Int = Cfg[3].C]:\n"
            "    def __init__(out self): pass\n"
            "struct ArrB[N: Int = Cfg[3].B]:\n"
            "    def __init__(out self): pass\n"
            "struct Tag[S: String = Cfg[1].S]:\n"
            "    def __init__(out self): pass\n"
            "struct Ranged[N: Int] where Cfg[2].LO <= N <= Cfg[2].HI:\n"
            "    def __init__(out self): pass\n"
            "def mk_arr[N: Int = Cfg[3].N]() -> Arr[N]:\n"
            "    return Arr[N]()\n"
            "def chk[N: Int]() -> Int where Cfg[2].LO <= N <= Cfg[2].HI:\n"
            "    return N\n"
            "def fb[B: Bool]() -> Int where ~B == False:\n"
            "    return 1\n"
            "def main():\n"
            "    var a: Arr[4] = Arr()\n"
            "    var c: ArrC[4] = ArrC()\n"
            "    var b: ArrB[8] = ArrB()\n"
            '    var t: Tag["xy"] = Tag()\n'
            "    var m: Arr[4] = mk_arr()\n"
            "    _ = (a, c, b, t, m)\n"
            "    _ = Ranged[5]()\n"
            "    _ = chk[5]()\n"
            "    _ = fb[True]()\n"
        ),
        "m4c_r12_g4_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_def_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N: Int = Self.K + 1\n"
            "struct Arr[N: Int = Cfg[3].N]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var a: Arr[5] = Arr()\n"
            "    _ = a\n"
        ),
        "m4c_r12_g4_def_neg.mojo",
    )
    assert_equal(r_def_neg[0], 1)
    assert_true(_has_code(r_def_neg[2], "type-mismatch"))

    var r_const_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N: Int = 4\n"
            "struct Arr[N: Int = Cfg[3].N]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var a: Arr[5] = Arr()\n"
            "    _ = a\n"
        ),
        "m4c_r12_g4_const_neg.mojo",
    )
    assert_equal(r_const_neg[0], 1)
    assert_true(_has_code(r_const_neg[2], "type-mismatch"))

    var r_where_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime LO: Int = Self.K\n"
            "    comptime HI: Int = Self.K + 5\n"
            "struct Ranged[N: Int] where Cfg[2].LO <= N <= Cfg[2].HI:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    _ = Ranged[10]()\n"
        ),
        "m4c_r12_g4_where_neg.mojo",
    )
    assert_equal(r_where_neg[0], 1)
    assert_true(_has_code(r_where_neg[2], "where-violated"))

    var r_fn_where_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime LO: Int = Self.K\n"
            "    comptime HI: Int = Self.K + 5\n"
            "def chk[N: Int]() -> Int where Cfg[2].LO <= N <= Cfg[2].HI:\n"
            "    return N\n"
            "def main():\n"
            "    _ = chk[10]()\n"
        ),
        "m4c_r12_g4_fn_where_neg.mojo",
    )
    assert_equal(r_fn_where_neg[0], 1)
    assert_true(_has_code(r_fn_where_neg[2], "where-violated"))

    var r_bool_bn_neg = _check_src(
        (
            "def fb[B: Bool]() -> Int where ~B == False:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = fb[False]()\n"
        ),
        "m4c_r12_m1_bool_bn_neg.mojo",
    )
    assert_equal(r_bool_bn_neg[0], 1)
    assert_true(_has_code(r_bool_bn_neg[2], "where-violated"))


def test_r14_gap1_post_subst_symbolic_struct_extract_named() raises:
    """Gap 1: Post-substitution evaluation of symbolic/dependent
    `struct_extract_named` in fn `where`, struct `where`, dependent & chained
    defaults, nested extractions, compound bounds, and cyclic definitions."""
    var r_pos = _check_src(
        (
            "struct Cfg[K: Int]:\n    comptime N = Self.K + 1\n    comptime LO"
            " = Self.K\n    comptime HI = Self.K * 3\nstruct CfgB[N: Int]:\n   "
            " comptime OK = Self.N > 2\ndef chk_eq[K: Int, N: Int]() where N =="
            " Cfg[K].N: pass\ndef chk_b[N: Int]() where CfgB[N].OK: pass\ndef"
            " chk_r[K: Int, N: Int]() where Cfg[K].LO <= N <= Cfg[K].HI:\n   "
            " pass\ndef chk_cmp[K: Int, N: Int]() where Cfg[K].LO + 1 <= N and"
            " N <= Cfg[K].HI - 1:\n    pass\ndef chk_nest[K: Int, M: Int]()"
            " where M == Cfg[Cfg[K].N].N: pass\nstruct Checked[N: Int] where"
            " CfgB[N].OK:\n    def __init__(out self): pass\nstruct Ranged[K:"
            " Int, N: Int] where Cfg[K].LO <= N <= Cfg[K].HI:\n    def"
            " __init__(out self): pass\nstruct StructEq[K: Int, N: Int] where N"
            " == Cfg[K].N:\n    def __init__(out self): pass\nstruct ArrDep[M:"
            " Int, N: Int = Cfg[M].N]:\n    def __init__(out self):"
            " pass\nstruct Triple[M: Int, N: Int = Cfg[M].N, P: Int ="
            " Cfg[N].N]:\n    def __init__(out self): pass\nstruct Arr[N:"
            " Int]:\n    def __init__(out self): pass\ndef make[M: Int, N: Int"
            " = Cfg[M].N]() -> Arr[N]:\n    return Arr[N]()\ndef main():\n   "
            " chk_eq[3, 4]()\n    chk_b[5]()\n    chk_r[2, 5]()\n    chk_cmp[2,"
            " 4]()\n    chk_nest[3, 5]()\n    var c = Checked[5]()\n    var r ="
            " Ranged[2, 5]()\n    var s = StructEq[3, 4]()\n    var a:"
            " ArrDep[3, 4] = ArrDep[3]()\n    var t: Triple[3, 4, 5] ="
            " Triple[3]()\n    var m: Arr[4] = make[3]()\n    _ = (c, r, s, a,"
            " t, m)\n"
        ),
        "m4c_r14_g1_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_fn_eq_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "def chk[K: Int, N: Int]() where N == Cfg[K].N: pass\n"
            "def main():\n"
            "    chk[3, 5]()\n"
        ),
        "m4c_r14_g1_fn_eq_neg.mojo",
    )
    assert_equal(r_fn_eq_neg[0], 1)
    assert_true(_has_code(r_fn_eq_neg[2], "where-violated"))

    var r_fn_b_neg = _check_src(
        (
            "struct CfgB[N: Int]:\n"
            "    comptime OK = Self.N > 2\n"
            "def chk[N: Int]() where CfgB[N].OK: pass\n"
            "def main():\n"
            "    chk[1]()\n"
        ),
        "m4c_r14_g1_fn_b_neg.mojo",
    )
    assert_equal(r_fn_b_neg[0], 1)
    assert_true(_has_code(r_fn_b_neg[2], "where-violated"))

    var r_fn_r_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime LO = Self.K\n"
            "    comptime HI = Self.K * 3\n"
            "def chk[K: Int, N: Int]() where Cfg[K].LO <= N <= Cfg[K].HI:\n"
            "    pass\n"
            "def main():\n"
            "    chk[2, 10]()\n"
        ),
        "m4c_r14_g1_fn_r_neg.mojo",
    )
    assert_equal(r_fn_r_neg[0], 1)
    assert_true(_has_code(r_fn_r_neg[2], "where-violated"))

    var r_fn_nest_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "def chk[K: Int, M: Int]() where M == Cfg[Cfg[K].N].N: pass\n"
            "def main():\n"
            "    chk[3, 4]()\n"
        ),
        "m4c_r14_g1_fn_nest_neg.mojo",
    )
    assert_equal(r_fn_nest_neg[0], 1)
    assert_true(_has_code(r_fn_nest_neg[2], "where-violated"))

    var r_st_b_neg = _check_src(
        (
            "struct CfgB[N: Int]:\n"
            "    comptime OK = Self.N > 2\n"
            "struct Checked[N: Int] where CfgB[N].OK:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    _ = Checked[1]()\n"
        ),
        "m4c_r14_g1_st_b_neg.mojo",
    )
    assert_equal(r_st_b_neg[0], 1)
    assert_true(_has_code(r_st_b_neg[2], "where-violated"))

    var r_st_r_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime LO = Self.K\n"
            "    comptime HI = Self.K * 3\n"
            "struct Ranged[K: Int, N: Int] where Cfg[K].LO <= N <= Cfg[K].HI:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    _ = Ranged[2, 10]()\n"
        ),
        "m4c_r14_g1_st_r_neg.mojo",
    )
    assert_equal(r_st_r_neg[0], 1)
    assert_true(_has_code(r_st_r_neg[2], "where-violated"))

    var r_st_eq_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "struct StructEq[K: Int, N: Int] where N == Cfg[K].N:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    _ = StructEq[3, 5]()\n"
        ),
        "m4c_r14_g1_st_eq_neg.mojo",
    )
    assert_equal(r_st_eq_neg[0], 1)
    assert_true(_has_code(r_st_eq_neg[2], "where-violated"))

    var r_dep_st_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "struct ArrDep[M: Int, N: Int = Cfg[M].N]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var a: ArrDep[3, 5] = ArrDep[3]()\n"
            "    _ = a\n"
        ),
        "m4c_r14_g1_dep_st_neg.mojo",
    )
    assert_equal(r_dep_st_neg[0], 1)
    assert_true(_has_code(r_dep_st_neg[2], "type-mismatch"))

    var r_chain_st_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "struct Triple[M: Int, N: Int = Cfg[M].N, P: Int = Cfg[N].N]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var t: Triple[3, 4, 6] = Triple[3]()\n"
            "    _ = t\n"
        ),
        "m4c_r14_g1_chain_st_neg.mojo",
    )
    assert_equal(r_chain_st_neg[0], 1)
    assert_true(_has_code(r_chain_st_neg[2], "type-mismatch"))

    var r_dep_fn_neg = _check_src(
        (
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "struct Arr[N: Int]:\n"
            "    def __init__(out self): pass\n"
            "def make[M: Int, N: Int = Cfg[M].N]() -> Arr[N]:\n"
            "    return Arr[N]()\n"
            "def main():\n"
            "    var a: Arr[5] = make[3]()\n"
            "    _ = a\n"
        ),
        "m4c_r14_g1_dep_fn_neg.mojo",
    )
    assert_equal(r_dep_fn_neg[0], 1)
    assert_true(_has_code(r_dep_fn_neg[2], "type-mismatch"))

    var r_cyc_neg = _check_src(
        (
            "struct Cyc[K: Int]:\n"
            "    comptime N = Cyc[Self.K].N\n"
            "def chk[K: Int, N: Int]() where N == Cyc[K].N: pass\n"
            "def main():\n"
            "    chk[3, 4]()\n"
        ),
        "m4c_r14_g1_cyc_neg.mojo",
    )
    assert_equal(r_cyc_neg[0], 1)
    assert_true(_has_code(r_cyc_neg[2], "recursive-decl-cycle"))


def test_r14_gap2_mojoc_generic_ctor_variant_and_implicit() raises:
    """Gap 2: `.mojoc` generic constructor & `@implicit` De Bruijn slot shift
    and `kgen.param.assert` soundness on `Variant[...](val)` & `@implicit`."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct Foo(Copyable):\n"
            "    var x: Int\n"
            "    def __init__(out self):\n"
            "        self.x = 1\n"
            "def take_v(v: Variant[String, Int]):\n"
            "    _ = v\n"
            "def make_v() -> Variant[String, Int]:\n"
            "    return 42\n"
            "def wrap[T: Copyable](var x: T) -> Variant[T, Int]:\n"
            "    return Variant[T, Int](x^)\n"
            "def main():\n"
            "    var v1 = Variant[String, Int](1)\n"
            "    var v2 = Variant[Int, String](1)\n"
            '    var v3 = Variant[String](String("hi"))\n'
            '    var v4 = Variant[String, Int]("hi")\n'
            "    var v5 = Variant[Foo, Int](Foo())\n"
            "    var v6: Variant[String, Int] = 1\n"
            '    var s = String("hi")\n'
            "    var v7: Variant[String, Int] = s^\n"
            "    var v8 = Variant[String, Int].__init__(1)\n"
            "    var v9 = Variant[String, Int, Float64](1.5)\n"
            "    var v10 = make_v()\n"
            '    var v11 = wrap[String](String("ok"))\n'
            "    take_v(42)\n"
            '    take_v(String("ok"))\n'
            "    _ = (v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)\n"
        ),
        "m4c_r14_g2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg1 = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v = Variant[String, Int](True)\n"
            "    _ = v\n"
        ),
        "m4c_r14_g2_neg1.mojo",
    )
    assert_equal(r_neg1[0], 1)
    assert_true(_has_code(r_neg1[2], "comptime-assert-failed"))

    var r_neg2 = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v = Variant[String, Bool](42)\n"
            "    _ = v\n"
        ),
        "m4c_r14_g2_neg2.mojo",
    )
    assert_equal(r_neg2[0], 1)
    assert_true(_has_code(r_neg2[2], "comptime-assert-failed"))

    var r_neg3 = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v: Variant[String, Bool] = 42\n"
            "    _ = v\n"
        ),
        "m4c_r14_g2_neg3.mojo",
    )
    assert_equal(r_neg3[0], 1)
    assert_true(_has_code(r_neg3[2], "type-mismatch"))

    var r_neg4 = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v: Variant[String, Int] = True\n"
            "    _ = v\n"
        ),
        "m4c_r14_g2_neg4.mojo",
    )
    assert_equal(r_neg4[0], 1)
    assert_true(_has_code(r_neg4[2], "type-mismatch"))

    var r_neg5 = _check_src(
        (
            "from std.utils import Variant\n"
            "struct Foo(Copyable):\n"
            "    var x: Int\n"
            "    def __init__(out self):\n"
            "        self.x = 1\n"
            "def main():\n"
            '    var v = Variant[Foo, Int](String("no"))\n'
            "    _ = v\n"
        ),
        "m4c_r14_g2_neg5.mojo",
    )
    assert_equal(r_neg5[0], 1)
    assert_true(_has_code(r_neg5[2], "comptime-assert-failed"))

    var r_neg6 = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v = Variant[String, Int].__init__(True)\n"
            "    _ = v\n"
        ),
        "m4c_r14_g2_neg6.mojo",
    )
    assert_equal(r_neg6[0], 1)
    assert_true(_has_code(r_neg6[2], "comptime-assert-failed"))

    var r_neg7 = _check_src(
        (
            "from std.utils import Variant\n"
            "def take_v(v: Variant[String, Int]):\n"
            "    _ = v\n"
            "def main():\n"
            "    take_v(True)\n"
        ),
        "m4c_r14_g2_neg7.mojo",
    )
    assert_equal(r_neg7[0], 1)
    assert_true(_has_code(r_neg7[2], "type-mismatch"))

    var r_neg8 = _check_src(
        (
            "from std.utils import Variant\n"
            "def make_v() -> Variant[String, Int]:\n"
            "    return True\n"
            "def main():\n"
            "    _ = make_v()\n"
        ),
        "m4c_r14_g2_neg8.mojo",
    )
    assert_equal(r_neg8[0], 1)
    assert_true(_has_code(r_neg8[2], "type-mismatch"))


def test_r14_gap3_param_struct_type_aliases() raises:
    """Gap 3: Parameterized struct-scoped TYPE aliases (`CfgT[Int].Elem`,
    `CfgCond[1].Elem`, `BoxDep[T, U = CfgT[T].Elem]`, `take_dep`, `where`)."""
    var r_pos = _check_src(
        (
            "struct CfgT[T: AnyType]:\n    comptime Elem = Self.T\nstruct"
            " CfgCond[N: Int]:\n    comptime Elem = Int if Self.N == 1 else"
            " String\nstruct OuterT[T: AnyType]:\n    comptime Elem ="
            " CfgT[Self.T].Elem\nstruct Box1[U: AnyType = CfgT[Int].Elem]:\n   "
            " def __init__(out self): pass\nstruct BoxC1[U: AnyType ="
            " CfgCond[1].Elem]:\n    def __init__(out self): pass\nstruct"
            " BoxC0[U: AnyType = CfgCond[0].Elem]:\n    def __init__(out self):"
            " pass\nstruct BoxDep[T: AnyType, U: AnyType = CfgT[T].Elem]:\n   "
            " def __init__(out self): pass\nstruct BoxDepC[N: Int, U: AnyType ="
            " CfgCond[N].Elem]:\n    def __init__(out self): pass\nstruct"
            " Holder:\n    var v: CfgT[Int].Elem\n    def __init__(out self, v:"
            " CfgT[Int].Elem):\n        self.v = v\nstruct Pair[A: AnyType, B:"
            " AnyType]:\n    def __init__(out self): pass\nstruct Outer2[A:"
            " AnyType]:\n    comptime M[B: AnyType] = Pair[Self.A, B]\ndef"
            " take(x: CfgT[Int].Elem) -> Int:\n    return x\ndef take_chain(x:"
            " OuterT[Int].Elem) -> Int:\n    return x\ndef take_dep[T:"
            " Copyable](x: CfgT[T].Elem) -> T:\n    return x.copy()\ndef"
            " get_elem() -> CfgT[Int].Elem:\n    var x: CfgT[Int].Elem = 7\n   "
            " return x\ndef only_intable[T: AnyType]() where"
            " conforms_to(CfgT[T].Elem, Intable):\n    pass\ndef main():\n    _"
            " = take(42)\n    _ = take_chain(42)\n    var d1: Int ="
            " take_dep[Int](42)\n    var d2: Int = take_dep(42)\n    var b1:"
            " Box1[Int] = Box1()\n    var bc1: BoxC1[Int] = BoxC1()\n    var"
            " bc0: BoxC0[String] = BoxC0()\n    var bd: BoxDep[Int, Int] ="
            " BoxDep[Int]()\n    var bdc1: BoxDepC[1, Int] = BoxDepC[1]()\n   "
            " var bdc0: BoxDepC[0, String] = BoxDepC[0]()\n    var h ="
            " Holder(get_elem())\n    var hv: Int = h.v\n    var p:"
            " Outer2[Int].M[String] = Pair[Int, String]()\n   "
            " only_intable[Int]()\n    _ = (d1, d2, b1, bc1, bc0, bd, bdc1,"
            " bdc0, hv, p)\n"
        ),
        "m4c_r14_g3_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_take_neg = _check_src(
        (
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "def take(x: CfgT[Int].Elem) -> Int:\n"
            "    return x\n"
            "def main():\n"
            '    _ = take("hi")\n'
        ),
        "m4c_r14_g3_take_neg.mojo",
    )
    assert_equal(r_take_neg[0], 1)
    assert_true(_has_code(r_take_neg[2], "type-mismatch"))

    var r_box_neg = _check_src(
        (
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "struct Box[U: AnyType = CfgT[Int].Elem]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var b: Box[String] = Box()\n"
            "    _ = b\n"
        ),
        "m4c_r14_g3_box_neg.mojo",
    )
    assert_equal(r_box_neg[0], 1)
    assert_true(_has_code(r_box_neg[2], "type-mismatch"))

    var r_cond1_neg = _check_src(
        (
            "struct CfgCond[N: Int]:\n"
            "    comptime Elem = Int if Self.N == 1 else String\n"
            "struct Box[U: AnyType = CfgCond[1].Elem]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var b: Box[String] = Box()\n"
            "    _ = b\n"
        ),
        "m4c_r14_g3_cond1_neg.mojo",
    )
    assert_equal(r_cond1_neg[0], 1)
    assert_true(_has_code(r_cond1_neg[2], "type-mismatch"))

    var r_cond0_neg = _check_src(
        (
            "struct CfgCond[N: Int]:\n"
            "    comptime Elem = Int if Self.N == 1 else String\n"
            "struct Box[U: AnyType = CfgCond[0].Elem]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var b: Box[Int] = Box()\n"
            "    _ = b\n"
        ),
        "m4c_r14_g3_cond0_neg.mojo",
    )
    assert_equal(r_cond0_neg[0], 1)
    assert_true(_has_code(r_cond0_neg[2], "type-mismatch"))

    var r_dep_neg = _check_src(
        (
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "struct BoxDep[T: AnyType, U: AnyType = CfgT[T].Elem]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var b: BoxDep[Int, String] = BoxDep[Int]()\n"
            "    _ = b\n"
        ),
        "m4c_r14_g3_dep_neg.mojo",
    )
    assert_equal(r_dep_neg[0], 1)
    assert_true(_has_code(r_dep_neg[2], "type-mismatch"))

    var r_dep_cond_neg = _check_src(
        (
            "struct CfgCond[N: Int]:\n"
            "    comptime Elem = Int if Self.N == 1 else String\n"
            "struct BoxDepC[N: Int, U: AnyType = CfgCond[N].Elem]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var b: BoxDepC[1, String] = BoxDepC[1]()\n"
            "    _ = b\n"
        ),
        "m4c_r14_g3_dep_cond_neg.mojo",
    )
    assert_equal(r_dep_cond_neg[0], 1)
    assert_true(_has_code(r_dep_cond_neg[2], "type-mismatch"))

    var r_fn_dep_neg = _check_src(
        (
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "def take_dep[T: Copyable](x: CfgT[T].Elem) -> T:\n"
            "    return x.copy()\n"
            "def main():\n"
            '    _ = take_dep[Int]("hi")\n'
        ),
        "m4c_r14_g3_fn_dep_neg.mojo",
    )
    assert_equal(r_fn_dep_neg[0], 1)
    assert_true(_has_code(r_fn_dep_neg[2], "type-mismatch"))

    var r_where_neg = _check_src(
        (
            "struct CfgT[T: AnyType]:\n    comptime Elem = Self.T\nstruct"
            " NoInt:\n    pass\ndef only_intable[T: AnyType]() where"
            " conforms_to(CfgT[T].Elem, Intable):\n    pass\ndef main():\n   "
            " only_intable[NoInt]()\n"
        ),
        "m4c_r14_g3_where_neg.mojo",
    )
    assert_equal(r_where_neg[0], 1)
    assert_true(_has_code(r_where_neg[2], "where-violated"))

    var r_outer2_neg = _check_src(
        (
            "struct Pair[A: AnyType, B: AnyType]:\n"
            "    def __init__(out self): pass\n"
            "struct Outer2[A: AnyType]:\n"
            "    comptime M[B: AnyType] = Pair[Self.A, B]\n"
            "def main():\n"
            "    var p: Outer2[Int].M[String] = Pair[Int, Bool]()\n"
            "    _ = p\n"
        ),
        "m4c_r14_g3_outer2_neg.mojo",
    )
    assert_equal(r_outer2_neg[0], 1)
    assert_true(_has_code(r_outer2_neg[2], "type-mismatch"))

    var r_tcyc_neg = _check_src(
        (
            "struct CycT[T: AnyType]:\n"
            "    comptime Elem = CycT[Self.T].Elem\n"
            "def main():\n"
            "    var x: CycT[Int].Elem = 1\n"
            "    _ = x\n"
        ),
        "m4c_r14_g3_tcyc_neg.mojo",
    )
    assert_equal(r_tcyc_neg[0], 1)
    assert_true(_has_code(r_tcyc_neg[2], "recursive-decl-cycle"))


def test_r15_nested_struct_type_alias_projections() raises:
    """Wave-12 Defect 1: Nested parameterized struct-scoped type aliases
    must resolve inner base projections before substituting and never leak
    raw `ParamDeclType(T)`."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "struct CfgCond[N: Int]:\n"
            "    comptime Elem = Int if Self.N == 1 else String\n"
            "def take2(x: CfgT[CfgT[Int].Elem].Elem) -> Int:\n"
            "    return x\n"
            "def take3(x: CfgT[CfgT[CfgT[Int].Elem].Elem].Elem) -> Int:\n"
            "    return x\n"
            "def take_cond(x: CfgT[CfgCond[1].Elem].Elem) -> Int:\n"
            "    return x\n"
            "def ret2() -> CfgT[CfgT[Int].Elem].Elem:\n"
            "    return 42\n"
            "struct Holder:\n"
            "    var x: CfgT[CfgT[Int].Elem].Elem\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    var a = take2(1) + take3(2) + take_cond(3)\n"
            "    var b: Int = ret2()\n"
            "    var h = Holder(7)\n"
            "    var c: Int = h.x\n"
            "    var xs = List[CfgT[CfgT[Int].Elem].Elem]()\n"
            "    xs.append(9)\n"
            "    var v = Variant[CfgT[CfgT[Int].Elem].Elem, String](11)\n"
            "    _ = (a, b, c, xs[0], v^)\n"
        ),
        "m4c_r15_d1_nested_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg_call = _check_src(
        (
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "def take2(x: CfgT[CfgT[Int].Elem].Elem) -> Int:\n"
            "    return x\n"
            "def main():\n"
            '    _ = take2(String("bad"))\n'
        ),
        "m4c_r15_d1_nested_call_neg.mojo",
    )
    assert_equal(r_neg_call[0], 1)
    assert_true(_has_code(r_neg_call[2], "type-mismatch"))

    var r_neg_ret = _check_src(
        (
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "def ret2() -> CfgT[CfgT[Int].Elem].Elem:\n"
            '    return String("bad")\n'
            "def main():\n"
            "    _ = ret2()\n"
        ),
        "m4c_r15_d1_nested_ret_neg.mojo",
    )
    assert_equal(r_neg_ret[0], 1)
    assert_true(_has_code(r_neg_ret[2], "type-mismatch"))

    var r_neg_var = _check_src(
        (
            "from std.utils import Variant\n"
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "def main():\n"
            "    var v = Variant[CfgT[CfgT[Int].Elem].Elem, String](True)\n"
            "    _ = v^\n"
        ),
        "m4c_r15_d1_nested_var_neg.mojo",
    )
    assert_equal(r_neg_var[0], 1)
    assert_true(_has_code(r_neg_var[2], "comptime-assert-failed"))


def test_r15_composite_dag_alias_resolution_and_fn_type_defaults() raises:
    """Wave-12 Defect 2: Composite `TypeKind` (`.fn_type`, `.simd_type`, etc.)
    and `ParamExprNode` (`.value(.param_list_val)`, etc.) traversal without
    stale clean-set poisoning, plus `fn_type` lowering in signatures and struct
    defaults."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct Cfg[N: Int]:\n"
            "    comptime W = Self.N + 1\n"
            "struct CfgT[T: Copyable]:\n"
            "    comptime Elem = Self.T\n"
            "struct CfgCond[K: Int]:\n"
            "    comptime Elem = Int if Self.K > 0 else String\n"
            "struct MyVals[*Ns: Int](Copyable):\n"
            "    def __init__(out self): pass\n"
            "struct MyVar[*Ts: Copyable](Copyable):\n"
            "    def __init__(out self): pass\n"
            "struct FnBox[T: Copyable, F: AnyType = def(CfgT[T].Elem) thin ->"
            " CfgT[T].Elem]:\n"
            "    def __init__(out self): pass\n"
            "def take_vals(x: MyVals[Cfg[3].W, 5]):\n"
            "    _ = x\n"
            "def take_var(m: MyVar[CfgT[Int].Elem, String]):\n"
            "    _ = m\n"
            "def take_simd(v: SIMD[DType.float32, Cfg[3].W]):\n"
            "    _ = v\n"
            "def apply_t[T: Copyable](f: def(CfgT[T].Elem) thin -> Int,"
            " x: T) -> Int:\n"
            "    return f(x)\n"
            "def apply_k[K: Int](f: def(CfgCond[K].Elem) thin -> Int,"
            " x: CfgCond[K].Elem) -> Int:\n"
            "    return f(x)\n"
            "def inc(x: Int) -> Int:\n"
            "    return x + 1\n"
            "def slen(x: String) -> Int:\n"
            "    return x.byte_length()\n"
            "def main():\n"
            "    take_vals(MyVals[4, 5]())\n"
            "    take_var(MyVar[Int, String]())\n"
            "    take_simd(SIMD[DType.float32, 4](1.0))\n"
            "    var a = apply_t[Int](inc, 41)\n"
            "    var b = apply_k[1](inc, 41)\n"
            '    var c = apply_k[0](slen, String("ok"))\n'
            "    var fb: FnBox[String, def(String) thin -> String] ="
            " FnBox[String]()\n"
            "    var v: Variant[CfgCond[1].Elem, Float64] = 42\n"
            "    _ = (a, b, c, fb, v^)\n"
        ),
        "m4c_r15_d2_comp_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg_fn = _check_src(
        (
            "struct CfgCond[K: Int]:\n"
            "    comptime Elem = Int if Self.K > 0 else String\n"
            "def apply[K: Int](f: def(CfgCond[K].Elem) thin -> Int,"
            " x: CfgCond[K].Elem) -> Int:\n"
            "    return f(x)\n"
            "def inc(x: Int) -> Int:\n"
            "    return x + 1\n"
            "def main():\n"
            '    _ = apply[0](inc, String("no"))\n'
        ),
        "m4c_r15_d2_fn_neg.mojo",
    )
    assert_equal(r_neg_fn[0], 1)
    assert_true(_has_code(r_neg_fn[2], "type-mismatch"))

    var r_neg_fnbox = _check_src(
        (
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "struct FnBox[T: AnyType, F: AnyType = def(CfgT[T].Elem) thin ->"
            " CfgT[T].Elem]:\n"
            "    def __init__(out self): pass\n"
            "def main():\n"
            "    var b: FnBox[Int, def(String) thin -> String] = FnBox[Int]()\n"
            "    _ = b\n"
        ),
        "m4c_r15_d2_fnbox_neg.mojo",
    )
    assert_equal(r_neg_fnbox[0], 1)
    assert_true(_has_code(r_neg_fnbox[2], "type-mismatch"))

    var r_neg_var_cond = _check_src(
        (
            "from std.utils import Variant\n"
            "struct CfgCond[K: Int]:\n"
            "    comptime Elem = Int if Self.K == 1 else String\n"
            "def main():\n"
            "    var v: Variant[CfgCond[1].Elem, Float64] = String('bad')\n"
            "    _ = v^\n"
        ),
        "m4c_r15_d2_var_cond_neg.mojo",
    )
    assert_equal(r_neg_var_cond[0], 1)
    assert_true(_has_code(r_neg_var_cond[2], "type-mismatch"))


def test_r15_variadic_struct_param_list_alignment() raises:
    """Wave-12 Defect 3: `_try_align_mojoc_struct_params` must align
    `PValue.param_list_val` arity and elements recursively for `Variant`,
    `MyVar`, `Vals`, and `Tagged`."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct MyVar[*Ts: Copyable](Copyable):\n"
            "    def __init__(out self): pass\n"
            "struct Vals[*Ns: Int](Copyable):\n"
            "    def __init__(out self): pass\n"
            "struct Tagged[Tag: Int, *Ts: Copyable](Copyable):\n"
            "    def __init__(out self): pass\n"
            "def take(v: Variant[Int, String]): _ = v\n"
            "def main():\n"
            "    var v1: Variant[Int, String] = Variant[Int, String](42)\n"
            "    take(Variant[Int, String](1))\n"
            "    var m: MyVar[Int, String] = MyVar[Int, String]()\n"
            "    var n: Vals[1, 2] = Vals[1, 2]()\n"
            "    var t: Tagged[1, Int, String] = Tagged[1, Int, String]()\n"
            "    _ = (v1^, m, n, t)\n"
        ),
        "m4c_r15_d3_var_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_cases = List[Tuple[String, String]]()
    neg_cases.append(
        (
            "assign",
            (
                "from std.utils import Variant\ndef main():\n    var v:"
                " Variant[Int, String] = Variant[Bool, String](True)\n    _ ="
                " v^\n"
            ),
        )
    )
    neg_cases.append(
        (
            "swap",
            (
                "from std.utils import Variant\n"
                "def main():\n"
                "    var a = Variant[String, Int](1)\n"
                "    var b: Variant[Int, String] = a^\n"
                "    _ = b^\n"
            ),
        )
    )
    neg_cases.append(
        (
            "arity",
            (
                "from std.utils import Variant\n"
                "def main():\n"
                "    var a: Variant[Bool] = True\n"
                "    var b: Variant[Int, String] = a^\n"
                "    _ = b^\n"
            ),
        )
    )
    neg_cases.append(
        (
            "direct_ctor",
            (
                "from std.utils import Variant\n"
                "def main():\n"
                "    var a = Variant[Bool, String](True)\n"
                "    var b = Variant[Int, String](a^)\n"
                "    _ = b^\n"
            ),
        )
    )
    neg_cases.append(
        (
            "fn_arg",
            (
                "from std.utils import Variant\n"
                "def take(v: Variant[Int, String]): _ = v\n"
                "def main():\n"
                "    take(Variant[Bool, String](True))\n"
            ),
        )
    )
    neg_cases.append(
        (
            "list_append",
            (
                "from std.utils import Variant\n"
                "def main():\n"
                "    var xs = List[Variant[Int, String]]()\n"
                "    xs.append(Variant[Bool, String](True))\n"
                "    _ = xs^\n"
            ),
        )
    )
    neg_cases.append(
        (
            "myvar",
            (
                "struct MyVar[*Ts: Copyable](Copyable):\n"
                "    def __init__(out self): pass\n"
                "def main():\n"
                "    var a: MyVar[Bool, String] = MyVar[Bool, String]()\n"
                "    var b: MyVar[Int, String] = a^\n"
                "    _ = b\n"
            ),
        )
    )
    neg_cases.append(
        (
            "vals_int",
            (
                "struct Vals[*Ns: Int](Copyable):\n"
                "    def __init__(out self): pass\n"
                "def main():\n"
                "    var a: Vals[1, 2] = Vals[1, 2]()\n"
                "    var b: Vals[3, 4] = a^\n"
                "    _ = b\n"
            ),
        )
    )
    neg_cases.append(
        (
            "vals_arity",
            (
                "struct Vals[*Ns: Int](Copyable):\n"
                "    def __init__(out self): pass\n"
                "def main():\n"
                "    var a: Vals[1] = Vals[1]()\n"
                "    var b: Vals[1, 2] = a^\n"
                "    _ = b\n"
            ),
        )
    )
    neg_cases.append(
        (
            "tagged",
            (
                "struct Tagged[Tag: Int, *Ts: Copyable](Copyable):\n    def"
                " __init__(out self): pass\ndef main():\n    var a: Tagged[1,"
                " Bool, String] = Tagged[1, Bool, String]()\n    var b:"
                " Tagged[1, Int, String] = a^\n    _ = b\n"
            ),
        )
    )
    for i in range(len(neg_cases)):
        var r = _check_src(
            neg_cases[i][1], String("m4c_r15_d3_", neg_cases[i][0], ".mojo")
        )
        assert_equal(r[0], 1)


def test_r15_generic_free_fn_container_type_projections() raises:
    """Wave-12 Defect 4: `_try_resolve_mojoc_ref_args` must substitute bound
    fn slots (preserving unbound slots) and resolve struct type projections
    inside container argument types (`Arr`, `List`, `Optional`, `Pair`,
    `MyVar`, `Tuple`, `Variant`)."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "struct CfgCond[K: Int]:\n"
            "    comptime Elem = Int if Self.K > 0 else String\n"
            "struct Arr[N: Int](Copyable):\n"
            "    def __init__(out self): pass\n"
            "def f_arr[K: Int](a: Arr[Cfg[K].N]): _ = a\n"
            "def f_list[K: Int, T: Copyable](xs: List[CfgCond[K].Elem],"
            " extra: T) -> T:\n"
            "    return extra.copy()\n"
            "def f_var[K: Int](v: Variant[CfgCond[K].Elem, Float64]): _ = v\n"
            "def main():\n"
            "    f_arr[3](Arr[4]())\n"
            "    var xs = List[String]()\n"
            "    _ = f_list[0](xs, 7)\n"
            "    f_var[1](Variant[Int, Float64](42))\n"
        ),
        "m4c_r15_d4_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_cases = List[Tuple[String, String]]()
    neg_cases.append(
        (
            "arr",
            (
                "struct Cfg[K: Int]:\n"
                "    comptime N = Self.K + 1\n"
                "struct Arr[N: Int](Copyable):\n"
                "    def __init__(out self): pass\n"
                "def f[K: Int](a: Arr[Cfg[K].N]): _ = a\n"
                "def main():\n"
                "    f[3](Arr[9]())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "list",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def f[K: Int](xs: List[CfgCond[K].Elem]): _ = xs\n"
                "def main():\n"
                "    f[0](List[Int]())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "opt",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def f[K: Int](o: Optional[CfgCond[K].Elem]): _ = o\n"
                "def main():\n"
                "    f[0](Optional[Int](1))\n"
            ),
        )
    )
    neg_cases.append(
        (
            "tuple",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def f[K: Int](t: Tuple[CfgCond[K].Elem, Bool]): _ = t\n"
                "def main():\n"
                "    f[0]((1, True))\n"
            ),
        )
    )
    neg_cases.append(
        (
            "variant_cond",
            (
                "from std.utils import Variant\n"
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def f[K: Int](v: Variant[CfgCond[K].Elem, Float64]): _ = v\n"
                "def main():\n"
                "    f[1](Variant[Bool, Float64](True))\n"
            ),
        )
    )
    for i in range(len(neg_cases)):
        var r = _check_src(
            neg_cases[i][1], String("m4c_r15_d4_", neg_cases[i][0], ".mojo")
        )
        assert_equal(r[0], 1)


def test_r15_mojoc_comptime_asserts_ref_mut_budget_and_non_sfinae() raises:
    """Wave-12 Defect 5: `ref`/`mut self` `.mojoc` methods (`unsafe_get`,
    `__getitem__`, `set`), high-arity `Variant` (`N=20`) without budget/cache
    poisoning, and non-SFINAE overload resolution on body `comptime assert`."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "def pick(v: Variant[String, Int]) -> Int: return 1\n"
            "def pick(x: Bool) -> Int: return 2\n"
            "def main():\n"
            "    var v = Variant[String, Int](42)\n"
            "    var a = v.unsafe_get[Int]()\n"
            "    var b = v[Int]\n"
            '    v.set(String("ok"))\n'
            "    var c = pick(True)\n"
            "    _ = (a, b, c, v^)\n"
        ),
        "m4c_r15_d5_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_ug = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v = Variant[String, Int](42)\n"
            "    var x = v.unsafe_get[Bool]()\n"
            "    _ = (x, v^)\n"
        ),
        "m4c_r15_d5_ug_neg.mojo",
    )
    assert_equal(r_ug[0], 1)
    assert_true(_has_code(r_ug[2], "comptime-assert-failed"))

    var r_gi = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v = Variant[String, Int](42)\n"
            "    var x = v[Bool]\n"
            "    _ = (x, v^)\n"
        ),
        "m4c_r15_d5_gi_neg.mojo",
    )
    assert_equal(r_gi[0], 1)
    assert_true(_has_code(r_gi[2], "comptime-assert-failed"))

    var r_set = _check_src(
        (
            "from std.utils import Variant\n"
            "def main():\n"
            "    var v = Variant[String, Int](42)\n"
            "    v.set(True)\n"
            "    _ = v^\n"
        ),
        "m4c_r15_d5_set_neg.mojo",
    )
    assert_equal(r_set[0], 1)
    assert_true(_has_code(r_set[2], "comptime-assert-failed"))

    var r_n20_neg = _check_src(
        (
            "from std.utils import Variant\n"
            "struct T0(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T1(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T2(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T3(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T4(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T5(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T6(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T7(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T8(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T9(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T10(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T11(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T12(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T13(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T14(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T15(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T16(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T17(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T18(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct T19(Copyable, Movable):\n    def __init__(out self): pass\n"
            "struct Bad(Copyable, Movable):\n    def __init__(out self): pass\n"
            "def main():\n"
            "    var v = Variant[T0,T1,T2,T3,T4,T5,T6,T7,T8,T9,"
            "T10,T11,T12,T13,T14,T15,T16,T17,T18,T19](Bad())\n"
            "    _ = v^\n"
        ),
        "m4c_r15_d5_n20_neg.mojo",
    )
    assert_equal(r_n20_neg[0], 1)
    assert_true(_has_code(r_n20_neg[2], "comptime-assert-failed"))

    var r_amb_a = _check_src(
        (
            "from std.utils import Variant\n"
            "def pick(v: Variant[String, Int]) -> Int: return 1\n"
            "def pick(v: Variant[Float64, Bool]) -> Int: return 2\n"
            "def main():\n"
            "    _ = pick(True)\n"
        ),
        "m4c_r15_d5_amb_a.mojo",
    )
    assert_equal(r_amb_a[0], 1)
    assert_true(_has_code(r_amb_a[2], "ambiguous-overload"))

    var r_amb_b = _check_src(
        (
            "from std.utils import Variant\n"
            "def pick(v: Variant[Float64, Bool]) -> Int: return 2\n"
            "def pick(v: Variant[String, Int]) -> Int: return 1\n"
            "def main():\n"
            "    _ = pick(True)\n"
        ),
        "m4c_r15_d5_amb_b.mojo",
    )
    assert_equal(r_amb_b[0], 1)
    assert_true(_has_code(r_amb_b[2], "ambiguous-overload"))


def test_r16_gap1_where_overload_imp_assert_replay() raises:
    """Wave-13 Gap 1: replay `picked.imp_checks` with `check_body_asserts=True`
    in the `len(survivors) > 1` branch of `_try_resolve_mojoc_ref_args`, and do
    not suppress `ambiguous-overload` on tied `mojo_source` implicit-conversion
    overloads solely because a candidate has `where_constraints`."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where K > 0:"
            " return 1\n"
            "def pick(v: Variant[Float64, Bool]) -> Int: return 2\n"
            "def dis[K: Int = 1](v: Variant[Int, String]) -> Int where K == 1:"
            " return 1\n"
            "def dis[K: Int = 1](v: Variant[Float64, Bool]) -> Int where K =="
            " 2: return 2\n"
            "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def pick[K: Int = 1](self, v: Variant[Int, String]) -> Int"
            " where K > 0: return 1\n"
            "    def pick(self, v: Variant[Float64, Bool]) -> Int: return 2\n"
            "    def __add__[K: Int = 1](self, v: Variant[Int, String]) -> Int"
            " where K > 0: return 1\n"
            "    def __add__(self, v: Variant[Float64, Bool]) -> Int:"
            " return 2\n"
            "def main():\n"
            "    _ = pick[1](Variant[Int, String](1))\n"
            "    _ = pick(Variant[Int, String](1))\n"
            "    _ = pick(Variant[Float64, Bool](True))\n"
            "    _ = dis(42)\n"
            "    _ = dis[2](True)\n"
            "    var s = S()\n"
            "    _ = s.pick[1](Variant[Int, String](1))\n"
            "    _ = s + Variant[Int, String](1)\n"
        ),
        "m4c_r16_g1_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_cases = List[Tuple[String, String]]()
    neg_cases.append(
        (
            "bad_order_a",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where"
                " K > 0: return 1\n"
                "def pick(v: Variant[Float64, Bool]) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Bad())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "bad_order_b",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "def pick(v: Variant[Float64, Bool]) -> Int: return 2\n"
                "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where"
                " K > 0: return 1\n"
                "def main():\n"
                "    _ = pick(Bad())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "method_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def pick[K: Int = 1](self, v: Variant[Int, String]) -> Int"
                " where K > 0: return 1\n"
                "    def pick(self, v: Variant[Float64, Bool]) -> Int:"
                " return 2\n"
                "def main():\n"
                "    var s = S()\n"
                "    _ = s.pick(Bad())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "ab_cd_where_a",
            (
                "from std.utils import Variant\n"
                "struct A(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "struct B(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "struct C(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "struct D(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "def pick[K: Int = 1](v: Variant[A, B]) -> Int where K > 0:"
                " return 1\n"
                "def pick[K: Int = 1](v: Variant[C, D]) -> Int where K > 0:"
                " return 2\n"
                "def main():\n"
                "    _ = pick(C())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "ab_cd_where_b",
            (
                "from std.utils import Variant\n"
                "struct A(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "struct B(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "struct C(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "struct D(Copyable, Movable):\n    def __init__(out self):"
                " pass\n"
                "def pick[K: Int = 1](v: Variant[C, D]) -> Int where K > 0:"
                " return 2\n"
                "def pick[K: Int = 1](v: Variant[A, B]) -> Int where K > 0:"
                " return 1\n"
                "def main():\n"
                "    _ = pick(C())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "true_both_where_a",
            (
                "from std.utils import Variant\n"
                "def pick[K: Int = 1](v: Variant[String, Int]) -> Int where"
                " K > 0: return 1\n"
                "def pick[K: Int = 1](v: Variant[Float64, Bool]) -> Int where"
                " K > 0: return 2\n"
                "def main():\n"
                "    _ = pick(True)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "true_both_where_b",
            (
                "from std.utils import Variant\n"
                "def pick[K: Int = 1](v: Variant[Float64, Bool]) -> Int where"
                " K > 0: return 2\n"
                "def pick[K: Int = 1](v: Variant[String, Int]) -> Int where"
                " K > 0: return 1\n"
                "def main():\n"
                "    _ = pick(True)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "one_where_true",
            (
                "from std.utils import Variant\n"
                "def pick[K: Int = 1](v: Variant[String, Int]) -> Int where"
                " K > 0: return 1\n"
                "def pick(v: Variant[Float64, Bool]) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(True)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "op_where_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def __add__[K: Int = 1](self, v: Variant[Int, String]) ->"
                " Int where K > 0: return 1\n"
                "    def __add__(self, v: Variant[Float64, Bool]) -> Int:"
                " return 2\n"
                "def main():\n"
                "    var s = S()\n"
                "    _ = s + Bad()\n"
            ),
        )
    )
    neg_cases.append(
        (
            "disjoint_where_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where"
                " K == 1: return 1\n"
                "def pick[K: Int = 1](v: Variant[Float64, Bool]) -> Int where"
                " K == 2: return 2\n"
                "def main():\n"
                "    _ = pick(Bad())\n"
            ),
        )
    )
    for i in range(len(neg_cases)):
        var r = _check_src(
            neg_cases[i][1], String("m4c_r16_g1_", neg_cases[i][0], ".mojo")
        )
        assert_equal(r[0], 1)


def test_r16_gap2_default_param_free_fn_deferred_revalidation() raises:
    """Wave-13 Gap 2: after Stage-5 default fn-parameter filling binds
    previously-unbound fn slots, re-substitute and re-validate deferred runtime
    arguments (`List`, `Arr`, `Variant`, `Optional`, `Pair`, `Tuple`, `MyVar`,
    `Vals`, `SIMD`, `fn_type`, and direct projections) without breaking valid
    defaulted calls or `String.join`."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct Cfg[K: Int]:\n"
            "    comptime N = Self.K + 1\n"
            "struct CfgT[T: AnyType]:\n"
            "    comptime Elem = Self.T\n"
            "struct CfgCond[K: Int]:\n"
            "    comptime Elem = Int if Self.K > 0 else String\n"
            "struct Arr[N: Int](Copyable):\n"
            "    def __init__(out self): pass\n"
            "struct Pair[A: AnyType, B: AnyType]:\n"
            "    def __init__(out self): pass\n"
            "struct MyVar[*Ts: AnyType]:\n"
            "    def __init__(out self): pass\n"
            "struct Vals[*Ns: Int]:\n"
            "    def __init__(out self): pass\n"
            "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def take[K: Int = 1](self, xs: List[CfgCond[K].Elem]):"
            " _ = xs\n"
            "def f_int(x: Int) -> Int: return x + 1\n"
            "def t_list[K: Int = 1](xs: List[CfgCond[K].Elem]): _ = xs\n"
            "def t_arr[K: Int = 3](a: Arr[Cfg[K].N]): _ = a\n"
            "def t_var[K: Int = 1](v: Variant[CfgCond[K].Elem, Float64]):"
            " _ = v\n"
            "def t_opt[K: Int = 1](o: Optional[CfgCond[K].Elem]): _ = o\n"
            "def t_pair[K: Int = 1](p: Pair[CfgCond[K].Elem, Bool]): _ = p\n"
            "def t_tup[K: Int = 1](t: Tuple[CfgCond[K].Elem, Bool]): _ = t\n"
            "def t_mvar[K: Int = 1](m: MyVar[CfgCond[K].Elem, Bool]): _ = m\n"
            "def t_vals[K: Int = 3](v: Vals[Cfg[K].N, 5]): _ = v\n"
            "def t_simd[K: Int = 3](v: SIMD[DType.int32, Cfg[K].N]): _ = v\n"
            "def t_dir[K: Int = 1](x: CfgCond[K].Elem): _ = x\n"
            "def t_nest[K: Int = 1](xs: List[CfgT[CfgCond[K].Elem].Elem]):"
            " _ = xs\n"
            "def t_fn[K: Int = 1](f: def(CfgCond[K].Elem) thin -> Int):"
            " _ = f\n"
            "def main():\n"
            "    t_list(List[Int]())\n"
            "    t_list[0](List[String]())\n"
            "    t_arr(Arr[4]())\n"
            "    t_var(Variant[Int, Float64](1))\n"
            "    t_var(42)\n"
            '    t_var[0](String("ok"))\n'
            "    t_opt(Optional[Int](1))\n"
            "    t_opt(42)\n"
            "    t_pair(Pair[Int, Bool]())\n"
            "    t_tup((Int(1), True))\n"
            "    t_mvar(MyVar[Int, Bool]())\n"
            "    t_vals(Vals[4, 5]())\n"
            "    t_simd(SIMD[DType.int32, 4](1))\n"
            "    t_dir(Int(42))\n"
            "    t_nest(List[Int]())\n"
            "    t_fn(f_int)\n"
            "    var s = S()\n"
            "    s.take(List[Int]())\n"
            "    var parts = List[String]()\n"
            '    parts.append(String("a"))\n'
            '    _ = String(",").join(parts)\n'
        ),
        "m4c_r16_g2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_cases = List[Tuple[String, String]]()
    neg_cases.append(
        (
            "list_default",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def take[K: Int = 1](xs: List[CfgCond[K].Elem]): _ = xs\n"
                "def main():\n"
                "    take(List[String]())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "arr_default",
            (
                "struct Cfg[K: Int]:\n"
                "    comptime N = Self.K + 1\n"
                "struct Arr[N: Int]:\n"
                "    def __init__(out self): pass\n"
                "def take[K: Int = 3](a: Arr[Cfg[K].N]): _ = a\n"
                "def main():\n"
                "    take(Arr[5]())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "variant_default",
            (
                "from std.utils import Variant\n"
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def take[K: Int = 1](v: Variant[CfgCond[K].Elem, Float64]):"
                " _ = v\n"
                "def main():\n"
                '    take(Variant[String, Float64](String("no")))\n'
            ),
        )
    )
    neg_cases.append(
        (
            "variant_implicit_default",
            (
                "from std.utils import Variant\n"
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def take[K: Int = 1](v: Variant[CfgCond[K].Elem, Float64]):"
                " _ = v\n"
                "def main():\n"
                '    take(String("no"))\n'
            ),
        )
    )
    neg_cases.append(
        (
            "optional_default",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def take[K: Int = 1](o: Optional[CfgCond[K].Elem]): _ = o\n"
                "def main():\n"
                '    take(Optional[String](String("no")))\n'
            ),
        )
    )
    neg_cases.append(
        (
            "pair_default",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "struct Pair[A: AnyType, B: AnyType]:\n"
                "    def __init__(out self): pass\n"
                "def take[K: Int = 1](p: Pair[CfgCond[K].Elem, Bool]): _ = p\n"
                "def main():\n"
                "    take(Pair[String, Bool]())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "tuple_default",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def take[K: Int = 1](t: Tuple[CfgCond[K].Elem, Bool]): _ = t\n"
                "def main():\n"
                '    take((String("no"), True))\n'
            ),
        )
    )
    neg_cases.append(
        (
            "myvar_default",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "struct MyVar[*Ts: AnyType]:\n"
                "    def __init__(out self): pass\n"
                "def take[K: Int = 1](m: MyVar[CfgCond[K].Elem, Bool]):"
                " _ = m\n"
                "def main():\n"
                "    take(MyVar[String, Bool]())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "fn_type_default",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def f_str(x: String) -> Int: return len(x)\n"
                "def apply[K: Int = 1](f: def(CfgCond[K].Elem) thin -> Int):"
                " _ = f\n"
                "def main():\n"
                "    apply(f_str)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "fn_type_unrelated_default",
            (
                "def f_str(x: String) -> Int: return len(x)\n"
                "def apply[K: Int = 1](f: def(Int) thin -> Int): _ = f\n"
                "def main():\n"
                "    apply(f_str)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "explicit_override_mismatch",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def take[K: Int = 1](xs: List[CfgCond[K].Elem]): _ = xs\n"
                "def main():\n"
                "    take[0](List[Int]())\n"
            ),
        )
    )
    neg_cases.append(
        (
            "method_default_mismatch",
            (
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def take[K: Int = 1](self, xs: List[CfgCond[K].Elem]):"
                " _ = xs\n"
                "def main():\n"
                "    var s = S()\n"
                "    s.take(List[String]())\n"
            ),
        )
    )
    for i in range(len(neg_cases)):
        var r = _check_src(
            neg_cases[i][1], String("m4c_r16_g2_", neg_cases[i][0], ".mojo")
        )
        assert_equal(r[0], 1)


def test_r17_gap1_same_target_variant_where_and_param_list_eq() raises:
    """Wave-14 Blocking Gap 1: Guard Gap 2 Pass 2 against mutating non-dependent
    `Variant` `TypeId`s via redundant `_resolve_type_projection` AND structurally
    compare `param_list_val` elements in `_imp_target_types_distinct` so
    same-target `where`-constrained `Variant` overloads (`R1a..R1e`) pass while
    `Bad()` arguments and distinct variadic targets still reject."""
    var pos_cases = List[Tuple[String, String]]()
    pos_cases.append(
        (
            "r1a_order_a",
            (
                "from std.utils import Variant\n"
                "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where"
                " K > 0: return 1\n"
                "def pick(v: Variant[Int, String]) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Int(1))\n"
                "    _ = pick(1)\n"
                '    _ = pick(String("a"))\n'
            ),
        )
    )
    pos_cases.append(
        (
            "r1a_order_b",
            (
                "from std.utils import Variant\n"
                "def pick(v: Variant[Int, String]) -> Int: return 2\n"
                "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where"
                " K > 0: return 1\n"
                "def main():\n"
                "    _ = pick(Int(1))\n"
                "    _ = pick(1)\n"
                '    _ = pick(String("a"))\n'
            ),
        )
    )
    pos_cases.append(
        (
            "r1b_alias_both_where",
            (
                "from std.utils import Variant\n"
                "comptime V = Variant[Int, String]\n"
                "def pick[K: Int = 1](v: V) -> Int where K > 0: return 1\n"
                "def pick(v: V) -> Int where True: return 2\n"
                "def main():\n"
                "    _ = pick(Int(1))\n"
            ),
        )
    )
    pos_cases.append(
        (
            "r1c_generic_t_k1_vs_t",
            (
                "from std.utils import Variant\n"
                "comptime V = Variant[Int, String]\n"
                "def pick[T: AnyType, K: Int = 1](x: T, v: V) -> Int where"
                " K > 0: return 1\n"
                "def pick[T: AnyType](x: T, v: V) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Int(0), Int(1))\n"
            ),
        )
    )
    pos_cases.append(
        (
            "r1d_cfgcond_vs_plain_and_nested",
            (
                "from std.utils import Variant\n"
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def pick_a[K: Int = 1](v: Variant[CfgCond[K].Elem, String])"
                " -> Int where K > 0: return 1\n"
                "def pick_a(v: Variant[Int, String]) -> Int: return 2\n"
                "def pick_b(v: Variant[Int, String]) -> Int: return 2\n"
                "def pick_b[K: Int = 1](v: Variant[CfgCond[K].Elem, String])"
                " -> Int where K > 0: return 1\n"
                "def pick_n[K: Int = 1](v: Variant[Variant[CfgCond[K].Elem,"
                " Bool], String]) -> Int where K > 0: return 1\n"
                "def pick_n(v: Variant[Variant[Int, Bool], String]) -> Int:"
                " return 2\n"
                "def main():\n"
                "    _ = pick_a(Int(1))\n"
                "    _ = pick_b(Int(1))\n"
                '    _ = pick_n(String("ok"))\n'
            ),
        )
    )
    pos_cases.append(
        (
            "r1e_1elem_and_method",
            (
                "from std.utils import Variant\n"
                "def pick[K: Int = 1](v: Variant[Int]) -> Int where K > 0:"
                " return 1\n"
                "def pick(v: Variant[Int]) -> Int: return 2\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def pick[K: Int = 1](self, v: Variant[Int, String]) -> Int"
                " where K > 0: return 1\n"
                "    def pick(self, v: Variant[Int, String]) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Int(1))\n"
                "    var s = S()\n"
                "    _ = s.pick(Int(1))\n"
            ),
        )
    )
    for i in range(len(pos_cases)):
        var r = _check_src(
            pos_cases[i][1], String("m4c_r17_g1_pos_", pos_cases[i][0], ".mojo")
        )
        assert_equal(r[0], 0)
        assert_equal(r[1], 0)

    var neg_bad = List[Tuple[String, String]]()
    neg_bad.append(
        (
            "r1a_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where"
                " K > 0: return 1\n"
                "def pick(v: Variant[Int, String]) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Bad())\n"
            ),
        )
    )
    neg_bad.append(
        (
            "r1b_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "comptime V = Variant[Int, String]\n"
                "def pick[K: Int = 1](v: V) -> Int where K > 0: return 1\n"
                "def pick(v: V) -> Int where True: return 2\n"
                "def main():\n"
                "    _ = pick(Bad())\n"
            ),
        )
    )
    neg_bad.append(
        (
            "r1c_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "comptime V = Variant[Int, String]\n"
                "def pick[T: AnyType, K: Int = 1](x: T, v: V) -> Int where"
                " K > 0: return 1\n"
                "def pick[T: AnyType](x: T, v: V) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Int(0), Bad())\n"
            ),
        )
    )
    neg_bad.append(
        (
            "r1d_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "struct CfgCond[K: Int]:\n"
                "    comptime Elem = Int if Self.K > 0 else String\n"
                "def pick[K: Int = 1](v: Variant[CfgCond[K].Elem, String]) ->"
                " Int where K > 0: return 1\n"
                "def pick(v: Variant[Int, String]) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Bad())\n"
            ),
        )
    )
    neg_bad.append(
        (
            "r1e_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "def pick[K: Int = 1](v: Variant[Int]) -> Int where K > 0:"
                " return 1\n"
                "def pick(v: Variant[Int]) -> Int: return 2\n"
                "def main():\n"
                "    _ = pick(Bad())\n"
            ),
        )
    )
    for i in range(len(neg_bad)):
        var r = _check_src(
            neg_bad[i][1], String("m4c_r17_g1_bad_", neg_bad[i][0], ".mojo")
        )
        assert_equal(r[0], 1)

    var neg_distinct = List[Tuple[String, String]]()
    neg_distinct.append(
        (
            "swapped_order",
            (
                "from std.utils import Variant\n"
                "def pick[K: Int = 1](v: Variant[Int, String]) -> Int where"
                " K > 0: return 1\n"
                "def pick[K: Int = 1](v: Variant[String, Int]) -> Int where"
                " K > 0: return 2\n"
                "def main():\n"
                "    _ = pick(Int(1))\n"
            ),
        )
    )
    neg_distinct.append(
        (
            "distinct_arity",
            (
                "from std.utils import Variant\n"
                "struct A(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "struct B(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "def pick[K: Int = 1](v: Variant[A]) -> Int where K > 0:"
                " return 1\n"
                "def pick[K: Int = 1](v: Variant[A, B]) -> Int where K > 0:"
                " return 2\n"
                "def main():\n"
                "    _ = pick(A())\n"
            ),
        )
    )
    for i in range(len(neg_distinct)):
        var r = _check_src(
            neg_distinct[i][1],
            String("m4c_r17_g1_dist_", neg_distinct[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "ambiguous-overload"))


def test_r17_gap2_order_independent_variant_op_subscript_ambiguity() raises:
    """Wave-14 Blocking Gap 2: Tied `mojo_source` `Variant` operators (`__add__`,
    `__radd__`) and subscripts (`__getitem__`) with distinct implicit-conversion
    targets must reject in BOTH declaration orders (with or without `where`),
    while disjoint-`where`, exact-`Variant`, and same-target `where` counterparts
    still pass."""
    var r_pos = _check_src(
        (
            "from std.utils import Variant\n"
            "struct CfgCond[K: Int]:\n"
            "    comptime Elem = Int if Self.K > 0 else String\n"
            "struct SDisj:\n"
            "    def __init__(out self): pass\n"
            "    def __add__[K: Int = 1](self, v: Variant[Int, String]) -> Int"
            " where K == 1: return 1\n"
            "    def __add__[K: Int = 1](self, v: Variant[Float64, Bool]) ->"
            " Int where K == 2: return 2\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[Int, String]) ->"
            " Int where K == 1: return 1\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[Float64, Bool])"
            " -> Int where K == 2: return 2\n"
            "struct SExact:\n"
            "    def __init__(out self): pass\n"
            "    def __add__[K: Int = 1](self, v: Variant[Int, String]) -> Int"
            " where K > 0: return 1\n"
            "    def __add__(self, v: Variant[Float64, Bool]) -> Int:"
            " return 2\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[Int, String]) ->"
            " Int where K > 0: return 1\n"
            "    def __getitem__(self, v: Variant[Float64, Bool]) -> Int:"
            " return 2\n"
            "struct SSame:\n"
            "    def __init__(out self): pass\n"
            "    def __add__[K: Int = 1](self, v: Variant[CfgCond[K].Elem,"
            " String]) -> Int where K > 0: return 1\n"
            "    def __add__(self, v: Variant[Int, String]) -> Int: return 2\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[CfgCond[K].Elem,"
            " String]) -> Int where K > 0: return 1\n"
            "    def __getitem__(self, v: Variant[Int, String]) -> Int:"
            " return 2\n"
            "def main():\n"
            "    var sd = SDisj()\n"
            "    _ = sd + Int(1)\n"
            "    _ = sd[Int(1)]\n"
            "    var se = SExact()\n"
            "    _ = se + Variant[Int, String](1)\n"
            "    _ = se + Variant[Float64, Bool](True)\n"
            "    _ = se[Variant[Int, String](1)]\n"
            "    _ = se[Variant[Float64, Bool](True)]\n"
            "    var ss = SSame()\n"
            "    _ = ss + Int(1)\n"
            "    _ = ss[Int(1)]\n"
        ),
        "m4c_r17_g2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var abcd = String(
        "from std.utils import Variant\n"
        "struct A(Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "struct B(Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "struct C(Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
        "struct D(Copyable, Movable):\n"
        "    def __init__(out self): pass\n"
    )
    var neg_cases = List[Tuple[String, String]]()
    neg_cases.append(
        (
            "g2a_op_where_a",
            abcd
            + "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def __add__[K: Int = 1](self, v: Variant[A, B]) -> Int"
            " where K > 0: return 1\n"
            "    def __add__[K: Int = 1](self, v: Variant[C, D]) -> Int"
            " where K > 0: return 2\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = s + C()\n",
        )
    )
    neg_cases.append(
        (
            "g2a_op_where_b",
            abcd
            + "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def __add__[K: Int = 1](self, v: Variant[C, D]) -> Int"
            " where K > 0: return 2\n"
            "    def __add__[K: Int = 1](self, v: Variant[A, B]) -> Int"
            " where K > 0: return 1\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = s + C()\n",
        )
    )
    neg_cases.append(
        (
            "g2a_op_nowhere_b",
            abcd
            + "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def __add__(self, v: Variant[C, D]) -> Int: return 2\n"
            "    def __add__(self, v: Variant[A, B]) -> Int: return 1\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = s + C()\n",
        )
    )
    neg_cases.append(
        (
            "g2b_sub_where_a",
            abcd
            + "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[A, B]) -> Int"
            " where K > 0: return 1\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[C, D]) -> Int"
            " where K > 0: return 2\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = s[C()]\n",
        )
    )
    neg_cases.append(
        (
            "g2b_sub_where_b",
            abcd
            + "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[C, D]) -> Int"
            " where K > 0: return 2\n"
            "    def __getitem__[K: Int = 1](self, v: Variant[A, B]) -> Int"
            " where K > 0: return 1\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = s[C()]\n",
        )
    )
    neg_cases.append(
        (
            "g2b_sub_nowhere_b",
            abcd
            + "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def __getitem__(self, v: Variant[C, D]) -> Int: return 2\n"
            "    def __getitem__(self, v: Variant[A, B]) -> Int: return 1\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = s[C()]\n",
        )
    )
    neg_cases.append(
        (
            "g2c_op_true_a",
            (
                "from std.utils import Variant\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def __add__[K: Int = 1](self, v: Variant[String, Int]) ->"
                " Int where K > 0: return 1\n"
                "    def __add__(self, v: Variant[Float64, Bool]) -> Int:"
                " return 2\n"
                "def main():\n"
                "    var s = S()\n"
                "    _ = s + True\n"
            ),
        )
    )
    neg_cases.append(
        (
            "g2c_op_true_b",
            (
                "from std.utils import Variant\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def __add__(self, v: Variant[Float64, Bool]) -> Int:"
                " return 2\n"
                "    def __add__[K: Int = 1](self, v: Variant[String, Int]) ->"
                " Int where K > 0: return 1\n"
                "def main():\n"
                "    var s = S()\n"
                "    _ = s + True\n"
            ),
        )
    )
    neg_cases.append(
        (
            "g2c_sub_true_a",
            (
                "from std.utils import Variant\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def __getitem__[K: Int = 1](self, v: Variant[String, Int])"
                " -> Int where K > 0: return 1\n"
                "    def __getitem__(self, v: Variant[Float64, Bool]) -> Int:"
                " return 2\n"
                "def main():\n"
                "    var s = S()\n"
                "    _ = s[True]\n"
            ),
        )
    )
    neg_cases.append(
        (
            "g2c_sub_true_b",
            (
                "from std.utils import Variant\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def __getitem__(self, v: Variant[Float64, Bool]) -> Int:"
                " return 2\n"
                "    def __getitem__[K: Int = 1](self, v: Variant[String, Int])"
                " -> Int where K > 0: return 1\n"
                "def main():\n"
                "    var s = S()\n"
                "    _ = s[True]\n"
            ),
        )
    )
    neg_cases.append(
        (
            "g2_radd_b",
            abcd
            + "struct S:\n"
            "    def __init__(out self): pass\n"
            "    def __radd__[K: Int = 1](self, v: Variant[C, D]) -> Int"
            " where K > 0: return 2\n"
            "    def __radd__[K: Int = 1](self, v: Variant[A, B]) -> Int"
            " where K > 0: return 1\n"
            "def main():\n"
            "    var s = S()\n"
            "    _ = C() + s\n",
        )
    )
    neg_cases.append(
        (
            "g2_same_target_op_bad",
            (
                "from std.utils import Variant\n"
                "struct Bad(Copyable, Movable):\n"
                "    def __init__(out self): pass\n"
                "struct S:\n"
                "    def __init__(out self): pass\n"
                "    def __add__[K: Int = 1](self, v: Variant[Int, String]) ->"
                " Int where K > 0: return 1\n"
                "    def __add__(self, v: Variant[Int, String]) -> Int:"
                " return 2\n"
                "def main():\n"
                "    var s = S()\n"
                "    _ = s + Bad()\n"
            ),
        )
    )
    for i in range(len(neg_cases)):
        var r = _check_src(
            neg_cases[i][1], String("m4c_r17_g2_", neg_cases[i][0], ".mojo")
        )
        assert_equal(r[0], 1)


def test_m4_gate_r2_gap1_outer2_partial_member_alias() raises:
    """Gap 1 (T2-E2 / T2-F07-01): Outer2[Int].M rigidly binds Self.T = Int
    and rejects silent override while allowing default and inferred U."""
    var decls_hdr = (
        "@fieldwise_init\n"
        "struct PairBox[A: Copyable & Deinitable, B: Copyable & Deinitable]"
        "(Copyable, Movable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n"
        "@fieldwise_init\n"
        "struct BoxWrap[T: Copyable & Deinitable](Copyable, Movable):\n"
        "    var inner: Self.T\n"
        "struct Outer2[T: Copyable & Deinitable]:\n"
        "    comptime M[U: Copyable & Deinitable = String] ="
        " BoxWrap[PairBox[Self.T, U]]\n"
    )
    var r_pos = _check_src(
        decls_hdr
        + "def main():\n"
        + '    var b1: Outer2[Int].M = BoxWrap(PairBox[Int, String](1, "ok"))\n'
        + "    var b2: Outer2[Int].M = BoxWrap(PairBox[Int, Float64](1, 2.0))\n"
        + "    _ = b1.inner.a\n"
        + "    _ = b2.inner.a\n",
        "m4c_gate_r2_g1_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg1 = _check_src(
        decls_hdr
        + "def main():\n"
        + '    var b4: Outer2[Int].M = BoxWrap(PairBox[String, Float64]("bad",'
        + " 2.0))\n"
        + "    _ = b4\n",
        "m4c_gate_r2_g1_neg1.mojo",
    )
    assert_equal(r_neg1[0], 1)
    assert_true(_has_code(r_neg1[2], "type-mismatch"))

    var r_neg2 = _check_src(
        decls_hdr
        + "def main():\n"
        + '    var b: Outer2[Int].M = BoxWrap(PairBox[String, String]("bad",'
        + ' "ok"))\n'
        + "    _ = b\n",
        "m4c_gate_r2_g1_neg2.mojo",
    )
    assert_equal(r_neg2[0], 1)
    assert_true(_has_code(r_neg2[2], "type-mismatch"))


def test_m4_gate_r2_gap2_moco4470_raises_never_and_none_fn_arg() raises:
    """Gap 2 (MOCO-4470 / T2-F13-04): raises Never normalizes to non-raising
    and explicit `-> None` functions stay canonical NoneType in fn arguments."""
    var r_pos = _check_src(
        (
            "def no_raise() raises Never -> None:\n"
            "    pass\n"
            "def plain_fn() -> None:\n"
            "    pass\n"
            "def f1(x: Int) raises Never -> Int:\n"
            "    return x\n"
            "def f1_none(x: Int) -> None:\n"
            "    _ = x\n"
            "def take_non_raising(f: def() thin -> None):\n"
            "    f()\n"
            "def take_raising(f: def() thin raises Error -> None) raises:\n"
            "    f()\n"
            "def take_int(f: def(Int) thin -> Int) -> Int:\n"
            "    return f(1)\n"
            "def take_int_none(f: def(Int) thin -> None):\n"
            "    f(1)\n"
            "def main() raises:\n"
            "    take_non_raising(no_raise)\n"
            "    take_non_raising(plain_fn)\n"
            "    take_raising(plain_fn)\n"
            "    var g: def(Int) thin -> Int = f1\n"
            "    _ = g(1)\n"
            "    _ = take_int(f1)\n"
            "    take_int_none(f1_none)\n"
        ),
        "m4c_gate_r2_g2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "def may_raise() raises -> None:\n"
            "    pass\n"
            "def take_non_raising(f: def() thin -> None):\n"
            "    f()\n"
            "def main():\n"
            "    take_non_raising(may_raise)\n"
        ),
        "m4c_gate_r2_g2_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_m4_gate_r2_gap3_paramlist_and_typelist_of() raises:
    """Gap 3 (MOCO-2742 / T2-F11-07 & T2-F11-08): ParameterList.of and
    TypeList.of infer element type cleanly without De Bruijn conflation."""
    var r_pos = _check_src(
        (
            "from std.builtin.variadics import ParameterList, TypeList\n"
            "def take_ints(xs: ParameterList[type=Int, _]):\n"
            "    _ = len(xs)\n"
            "def take_tl(tl: TypeList[Trait=AnyType, _]):\n"
            "    _ = len(tl)\n"
            "def main():\n"
            "    take_ints(ParameterList.of[1, 2, 3]())\n"
            "    take_tl(TypeList.of[Trait=AnyType, Int, String]())\n"
        ),
        "m4c_gate_r2_g3_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "from std.builtin.variadics import ParameterList\n"
            "def take_ints(xs: ParameterList[type=Int, _]):\n"
            "    _ = len(xs)\n"
            "def main():\n"
            '    take_ints(ParameterList.of["a"]())\n'
        ),
        "m4c_gate_r2_g3_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))
    assert_false(_has_code(r_neg[2], "param-unbound-member-alias"))


def test_m4_gate_r2_gap4_span_and_pointer_element_mismatch() raises:
    """Gap 4: Span and Pointer element-type mismatch is rejected across var
    init, wildcard, alias, and generic-origin calls while preserving mut->imm
    variance and StringSpan(unsafe_from_utf8=bytes[0:1])."""
    var r_pos = _check_src(
        (
            "from std.memory import Pointer\n"
            "comptime MyAliasSpan[O: Origin] = Span[Int, O]\n"
            "def takes_wildcard(s: Span[Int, _]) -> Int:\n"
            "    return len(s)\n"
            "def takes_alias[O: Origin](s: MyAliasSpan[O]) -> Int:\n"
            "    return len(s)\n"
            "def make_span_2[A: Int, o: Origin](s: Span[Int, o]) ->"
            " Span[Int, o]:\n"
            "    return s\n"
            "def slice_utf8(bytes: Span[Byte, _]):\n"
            "    var s1 = StringSpan(unsafe_from_utf8=bytes)\n"
            "    var sl = bytes[0:1]\n"
            "    var s2 = StringSpan(unsafe_from_utf8=sl)\n"
            "    _ = s1; _ = s2\n"
            "def caller(sp: Span[Int, MutAnyOrigin], p: Pointer[Int,"
            " MutAnyOrigin]):\n"
            "    var sp_imm: Span[Int, ImmutAnyOrigin] = sp\n"
            "    var p_imm: Pointer[Int, ImmutAnyOrigin] = p\n"
            "    _ = takes_wildcard(sp)\n"
            "    _ = takes_alias(sp)\n"
            "    _ = make_span_2[4](sp)\n"
            "    _ = sp_imm; _ = p_imm\n"
        ),
        "m4c_gate_r2_g4_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_cases = List[Tuple[String, String]]()
    neg_cases.append(
        (
            "span_var",
            (
                "def caller(sp: Span[String, MutAnyOrigin]):\n"
                "    var sp2: Span[Int, MutAnyOrigin] = sp\n"
                "    _ = sp2\n"
            ),
        )
    )
    neg_cases.append(
        (
            "span_imm_var",
            (
                "def caller(sp: Span[String, MutAnyOrigin]):\n"
                "    var sp2: Span[Int, ImmutAnyOrigin] = sp\n"
                "    _ = sp2\n"
            ),
        )
    )
    neg_cases.append(
        (
            "span_wild",
            (
                "def takes_wildcard(s: Span[Int, _]) -> Int:\n"
                "    return len(s)\n"
                "def caller(sp: Span[String, MutAnyOrigin]):\n"
                "    _ = takes_wildcard(sp)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "span_alias",
            (
                "comptime MyAliasSpan[O: Origin] = Span[Int, O]\n"
                "def takes_alias[O: Origin](s: MyAliasSpan[O]) -> Int:\n"
                "    return len(s)\n"
                "def caller(sp: Span[String, MutAnyOrigin]):\n"
                "    _ = takes_alias(sp)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "span_make_span_2",
            (
                "def make_span_2[A: Int, o: Origin](s: Span[Int, o]) ->"
                " Span[Int, o]:\n"
                "    return s\n"
                "def caller(sp: Span[String, MutAnyOrigin]):\n"
                "    _ = make_span_2[4](sp)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "ptr_var",
            (
                "from std.memory import Pointer\n"
                "def caller(p: Pointer[String, MutAnyOrigin]):\n"
                "    var p2: Pointer[Int, MutAnyOrigin] = p\n"
                "    _ = p2\n"
            ),
        )
    )
    neg_cases.append(
        (
            "ptr_call",
            (
                "from std.memory import Pointer\n"
                "def takes_p(p: Pointer[Int, MutAnyOrigin]):\n"
                "    _ = p\n"
                "def caller(p: Pointer[String, MutAnyOrigin]):\n"
                "    takes_p(p)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "ptr_wild",
            (
                "from std.memory import Pointer\n"
                "def takes_p(p: Pointer[Int, _]):\n"
                "    _ = p\n"
                "def caller(p: Pointer[String, MutAnyOrigin]):\n"
                "    takes_p(p)\n"
            ),
        )
    )
    neg_cases.append(
        (
            "ptr_origin_param",
            (
                "from std.memory import Pointer\n"
                "def takes_p[O: Origin](p: Pointer[Int, O]):\n"
                "    _ = p\n"
                "def caller(p: Pointer[String, MutAnyOrigin]):\n"
                "    takes_p(p)\n"
            ),
        )
    )
    for i in range(len(neg_cases)):
        var r = _check_src(
            neg_cases[i][1], String("m4c_gate_r2_g4_", neg_cases[i][0], ".mojo")
        )
        assert_equal(r[0], 1)


def test_m4_gate_r2_gap5_moco4635_tuple_splat_map() raises:
    """Gap 5 (MOCO-4635 / T2-F11-05): Tuple[*Args.map[ToPtr]()] evaluates the
    transformed variadic element types instead of matching raw Args."""
    var r_pos = _check_src(
        (
            "from std.memory import Pointer\n"
            "comptime ToPtr[T: AnyType]: ImplicitlyCopyable & Deinitable ="
            " Pointer[T, MutAnyOrigin]\n"
            "def take_ptr[T: AnyType](p: Pointer[T, MutAnyOrigin]):\n"
            "    _ = p\n"
            "def test[*Args: AnyType](ps: Tuple[*Args.map[ToPtr]()]):\n"
            "    comptime for i in range(Args.length):\n"
            "        take_ptr[Args[i]](ps[i])\n"
            "def main():\n"
            "    var a: Int = 1\n"
            "    var b: Float64 = 2.0\n"
            "    var p1 = Pointer(to=a).unsafe_origin_cast[MutAnyOrigin]()\n"
            "    var p2 = Pointer(to=b).unsafe_origin_cast[MutAnyOrigin]()\n"
            "    test[Int, Float64]((p1, p2))\n"
        ),
        "m4c_gate_r2_g5_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "from std.memory import Pointer\n"
            "comptime ToPtr[T: AnyType]: ImplicitlyCopyable & Deinitable ="
            " Pointer[T, MutAnyOrigin]\n"
            "def test[*Args: AnyType](ps: Tuple[*Args.map[ToPtr]()]):\n"
            "    _ = ps\n"
            "def main():\n"
            "    var a: Int = 1\n"
            "    var p1 = Pointer(to=a).unsafe_origin_cast[MutAnyOrigin]()\n"
            "    test[Int, Float64]((p1, p1))\n"
        ),
        "m4c_gate_r2_g5_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_m4_gate_r2_gap6_moco5418_variadic_fn_param() raises:
    """Gap 6 (MOCO-5418): unnamed variadic fn-type param `def(mut *Int) thin
    -> None` resolves element type Int and enforces it on trailing args."""
    var r_pos = _check_src(
        (
            "def take_var(f: def(mut *Int) thin -> None):\n"
            "    var x = 10\n"
            "    var y = 20\n"
            "    f(x, y)\n"
            "def main():\n"
            "    pass\n"
        ),
        "m4c_gate_r2_g6_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_neg = _check_src(
        (
            "def take_var(f: def(mut *Int) thin -> None):\n"
            "    var x = 10\n"
            '    f(x, "bad")\n'
            "def main():\n"
            "    pass\n"
        ),
        "m4c_gate_r2_g6_neg.mojo",
    )
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_m4_gate_r2_gap7_moco3300_dependent_comptime_param_check() raises:
    """Gap 7 (MOCO-3300 / T2-F13-02): dependent explicit comptime argument
    types are checked against substituted prior slots while valid inference
    and defaults remain accepted."""
    var r_pos = _check_src(
        (
            "def store2[dt: DType, w: Int = 1, val: SIMD[dt, w] ="
            " SIMD[dt, w](0)]():\n"
            "    _ = val\n"
            "def main():\n"
            "    store2[val=SIMD[DType.float32, 4](1.0)]()\n"
            "    store2[dt=DType.int32, val=SIMD[DType.int32, 4](1)]()\n"
            "    store2[DType.int32, 4, SIMD[DType.int32, 4](1)]()\n"
            "    store2[dt=DType.float32]()\n"
        ),
        "m4c_gate_r2_g7_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_calls = List[Tuple[String, String]]()
    neg_calls.append(
        (
            "kw_dt_val",
            "store2[dt=DType.int32, val=SIMD[DType.float32, 4](1.0)]()",
        )
    )
    neg_calls.append(
        (
            "kw_all",
            "store2[dt=DType.int32, w=4, val=SIMD[DType.float32, 4](1.0)]()",
        )
    )
    neg_calls.append(
        ("pos_all", "store2[DType.int32, 4, SIMD[DType.float32, 4](1.0)]()")
    )
    for i in range(len(neg_calls)):
        var r = _check_src(
            (
                "def store2[dt: DType, w: Int = 1, val: SIMD[dt, w] ="
                " SIMD[dt, w](0)]():\n"
                "    _ = val\n"
                "def main():\n"
                "    "
                + neg_calls[i][1]
                + "\n"
            ),
            String("m4c_gate_r2_g7_", neg_calls[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "type-mismatch"))


def test_m4_gate_r3_item1_no_hardcoded_origin_bypass() raises:
    """Auditor V1: No hardcoded struct-name origin bypass for `ByteSpanCursor`,
    `Pointer`, `Span`, or `StringSlice`; user `NoneType` does not alias `None`.
    """
    var names: List[String] = [
        String("ByteSpanCursor"),
        String("MyGenericCursor"),
        String("Pointer"),
        String("Span"),
    ]
    for i in range(len(names)):
        var nm = names[i]
        var r_neg = _check_src(
            String(
                "struct ",
                nm,
                "[origin: ImmOrigin](Copyable, Movable):\n",
                "    var x: Int\n",
                "    def __init__(out self, x: Int):\n",
                "        self.x = x\n",
                "def main():\n",
                "    var b = ",
                nm,
                "(1)\n",
                "    _ = b\n",
            ),
            String("m4c_gate_r3_i1_neg_", nm, ".mojo"),
        )
        assert_equal(r_neg[0], 1)
        assert_true(_has_code(r_neg[2], "no-matching-overload"))

    var r_none_neg = _check_src(
        (
            "struct NoneType(Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int): self.x = x\n"
            "def ret_user_none() -> NoneType:\n"
            "    return NoneType(1)\n"
            "def take_none_fn(f: def() -> None):\n"
            "    f()\n"
            "def main():\n"
            "    take_none_fn(ret_user_none)\n"
        ),
        "m4c_gate_r3_i1_user_nonetype_neg.mojo",
    )
    assert_equal(r_none_neg[0], 1)
    assert_true(_has_code(r_none_neg[2], "type-mismatch"))

    var r_pos = _check_src(
        (
            "from std.collections import ImmSpan, List\n"
            "struct ByteSpanCursor[origin: ImmOrigin](Copyable, Movable):\n"
            "    var data: ImmSpan[UInt8, Self.origin]\n"
            "    def __init__(out self, data: ImmSpan[UInt8, Self.origin]):\n"
            "        self.data = data\n"
            "struct MyGenericCursor[origin: ImmOrigin](Copyable, Movable):\n"
            "    var data: ImmSpan[UInt8, Self.origin]\n"
            "    def __init__(out self, data: ImmSpan[UInt8, Self.origin]):\n"
            "        self.data = data\n"
            "def main():\n"
            "    var buf = List[UInt8]()\n"
            "    var b1 = ByteSpanCursor(ImmSpan(buf))\n"
            "    var b2 = MyGenericCursor(ImmSpan(buf))\n"
            "    _ = b1; _ = b2\n"
        ),
        "m4c_gate_r3_i1_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m4_gate_r3_item2_unbound_outer_param_in_member_alias() raises:
    """Challenger Gap 1: Genuine unbound outer parameter references in member
    aliases emit `unbound-outer-param-in-member-alias` in both runtime and
    `comptime` contexts without false-positiving on static aliases or
    `ParameterList.of` / `TypeList.of`."""
    var outer2 = String(
        "@fieldwise_init\n"
        "struct PairBox[A: Copyable & Deinitable, B: Copyable &"
        " Deinitable](Copyable, Movable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n"
        "@fieldwise_init\n"
        "struct BoxWrap[T: Copyable & Deinitable](Copyable, Movable):\n"
        "    var inner: Self.T\n"
        "struct Outer2[T: Copyable & Deinitable]:\n"
        "    comptime M[U: Copyable & Deinitable = String] ="
        " BoxWrap[PairBox[Self.T, U]]\n"
    )
    var neg_bodies: List[Tuple[String, String]] = [
        (
            "var_ok_t",
            outer2
            + "def main():\n    var x: Outer2.M[String] = BoxWrap(PairBox[Int,"
            ' String](1, "ok"))\n    _ = x\n',
        ),
        (
            "var_bad_t",
            outer2
            + "def main():\n    var y: Outer2.M[String] ="
            ' BoxWrap(PairBox[Float64, String](1.0, "ok"))\n    _ = y\n',
        ),
        (
            "ct_m",
            outer2
            + "def main():\n    comptime Bad1 = Outer2.M\n    _ = Bad1\n",
        ),
        (
            "ct_m_str",
            outer2
            + "def main():\n    comptime Bad2 = Outer2.M[String]\n    _ ="
            " Bad2\n",
        ),
        (
            "rt_m_str",
            outer2 + "def main():\n    _ = Outer2.M[String]\n",
        ),
        (
            "rt_pair2",
            (
                "struct Pair2[A: Copyable & Deinitable, B: Copyable &"
                " Deinitable]:\n"
                "    comptime M = Tuple[Self.A, Self.B]\n"
                "def main():\n"
                "    _ = Pair2[Int].M\n"
            ),
        ),
        (
            "ct_outer_alias",
            (
                "struct Outer[T: Copyable & Deinitable]:\n"
                "    comptime Alias = Self.T\n"
                "def main():\n"
                "    comptime Bad = Outer.Alias\n"
                "    _ = Bad\n"
            ),
        ),
        (
            "rt_outer_alias",
            (
                "struct Outer[T: Copyable & Deinitable]:\n"
                "    comptime Alias = Self.T\n"
                "def main():\n"
                "    _ = Outer.Alias\n"
            ),
        ),
        (
            "var_outer_alias",
            (
                "struct Outer[T: Copyable & Deinitable]:\n"
                "    comptime Alias = Self.T\n"
                "def main():\n"
                "    var z: Outer.Alias = 1\n"
                "    _ = z\n"
            ),
        ),
    ]
    for i in range(len(neg_bodies)):
        var r = _check_src(
            neg_bodies[i][1],
            String("m4c_gate_r3_i2_neg_", neg_bodies[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "param-unbound-member-alias"))

    var r_pos = _check_src(
        (
            outer2
            + "from std.builtin.variadics import ParameterList,"
            " TypeList\nstruct StaticOnly[T: AnyType]:\n    comptime Const ="
            " 42\nstruct SelfUser[T: Copyable & Deinitable]:\n    comptime"
            " Alias = Self.T\n    def use_alias(self, x: Self.Alias):\n      "
            "  var y: Self.Alias = x.copy()\n        _ = y\ndef main():\n   "
            " comptime C = StaticOnly.Const\n    var c_rt: Int ="
            " StaticOnly.Const\n    var m1: Outer2[Int].M ="
            ' BoxWrap(PairBox[Int, String](1, "ok"))\n    var pl ='
            " ParameterList.of[1, 2, 3]()\n    var tl ="
            " TypeList.of[Trait=Copyable, Int, String]()\n    _ = C; _ ="
            " c_rt; _ = m1; _ = len(pl); _ = len(tl)\n"
        ),
        "m4c_gate_r3_i2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m4_gate_r3_item3_paramlist_typelist_of_validation() raises:
    """Challenger Gap 2: Validate all elements and `type=` / `Trait=` bounds in
    `ParameterList.of[...]` and `TypeList.of[...]` (runtime, comptime, and
    call/dest trait refinement)."""
    var r_pos = _check_src(
        (
            "from std.builtin.variadics import ParameterList, TypeList\ndef"
            " take_ints(xs: ParameterList[type=Int, _]):\n    _ = len(xs)\ndef"
            " take_tl(tl: TypeList[Trait=AnyType, _]):\n    _ = len(tl)\ndef"
            " take_copy(tl: TypeList[Trait=Copyable, _]):\n    _ = len(tl)\ndef"
            " main():\n    take_ints(ParameterList.of[1, 2, 3]())\n   "
            " take_tl(TypeList.of[Trait=AnyType, Int, String]())\n   "
            " take_tl(TypeList.of[Trait=Copyable, Int, String]())\n   "
            " take_copy(TypeList.of[Trait=Copyable, Int, String]())\n   "
            " take_copy(TypeList.of[Trait=ImplicitlyCopyable, Int, String]())\n"
        ),
        "m4c_gate_r3_i3_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var pl_negs: List[Tuple[String, String]] = [
        (
            "hetero_call",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def take_ints(xs: ParameterList[type=Int, _]): _ = len(xs)\n"
                'def main(): take_ints(ParameterList.of[1, "a"]())\n'
            ),
        ),
        (
            "hetero_var",
            (
                "from std.builtin.variadics import ParameterList\n"
                'def main(): var xs = ParameterList.of[1, "a"](); _ = len(xs)\n'
            ),
        ),
        (
            "hetero_int_bool",
            (
                "from std.builtin.variadics import ParameterList\ndef main():"
                " var xs = ParameterList.of[1, True](); _ = len(xs)\n"
            ),
        ),
        (
            "explicit_type_var",
            (
                "from std.builtin.variadics import ParameterList\ndef main():"
                ' var xs = ParameterList.of[type=Int, "a"](); _ = len(xs)\n'
            ),
        ),
        (
            "comptime_hetero",
            (
                "from std.builtin.variadics import ParameterList\ndef main():"
                ' comptime CXS = ParameterList.of[1, "a"](); _ = CXS\n'
            ),
        ),
        (
            "comptime_explicit",
            (
                "from std.builtin.variadics import ParameterList\ndef main():"
                ' comptime CXS = ParameterList.of[type=Int, "a"](); _ = CXS\n'
            ),
        ),
    ]
    for i in range(len(pl_negs)):
        var r = _check_src(
            pl_negs[i][1],
            String("m4c_gate_r3_i3_pl_", pl_negs[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "invalid-param-value"))

    var noncopy = String(
        "from std.builtin.variadics import TypeList\n"
        "struct NonCopy(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
    )
    var tl_elem_negs: List[Tuple[String, String]] = [
        (
            "call",
            noncopy
            + "def take_copy(tl: TypeList[Trait=Copyable, _]): _ = len(tl)\n"
            + "def main(): take_copy(TypeList.of[Trait=Copyable, Int,"
            " NonCopy]())\n",
        ),
        (
            "var",
            noncopy
            + "def main(): var tl = TypeList.of[Trait=Copyable, Int,"
            " NonCopy](); _ = len(tl)\n",
        ),
        (
            "comptime",
            noncopy
            + "def main(): comptime CTL = TypeList.of[Trait=Copyable, Int,"
            " NonCopy](); _ = CTL\n",
        ),
    ]
    for i in range(len(tl_elem_negs)):
        var r = _check_src(
            tl_elem_negs[i][1],
            String("m4c_gate_r3_i3_tl_nc_", tl_elem_negs[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "trait-not-implemented"))

    var r_tr_call = _check_src(
        (
            "from std.builtin.variadics import TypeList\n"
            "def take_copy(tl: TypeList[Trait=Copyable, _]): _ = len(tl)\n"
            "def main(): take_copy(TypeList.of[Trait=AnyType, Int, String]())\n"
        ),
        "m4c_gate_r3_i3_tl_any_to_copy.mojo",
    )
    assert_equal(r_tr_call[0], 1)
    assert_true(_has_code(r_tr_call[2], "type-mismatch"))

    var r_tr_var = _check_src(
        (
            "from std.builtin.variadics import TypeList\ndef main():\n    var"
            " tl: TypeList[Trait=Copyable, _] = TypeList.of[Trait=AnyType, Int,"
            " String]()\n    _ = len(tl)\n"
        ),
        "m4c_gate_r3_i3_tl_any_to_copy_var.mojo",
    )
    assert_equal(r_tr_var[0], 1)
    assert_true(_has_code(r_tr_var[2], "type-mismatch"))

    var r_str_to_ints = _check_src(
        (
            "from std.builtin.variadics import ParameterList\n"
            "def take_ints(xs: ParameterList[type=Int, _]): _ = len(xs)\n"
            'def main(): take_ints(ParameterList.of["a"]())\n'
        ),
        "m4c_gate_r3_i3_str_to_ints.mojo",
    )
    assert_equal(r_str_to_ints[0], 1)
    assert_false(_has_code(r_str_to_ints[2], "param-unbound-member-alias"))


def test_m4_gate_r3_item4_imm_to_mut_span_and_ptr_rejection() raises:
    """Challenger Gap 3: Reject immutable `Span` / `Pointer` (including
    `ImmutAnyOrigin` lowered as `struct_val(Origin[mut=False])`) converting to
    `MutAnyOrigin` or `MutSpan[Int, _]`, while preserving valid conversions."""
    var r_pos = _check_src(
        (
            "from std.memory import Pointer\ndef take_imm(s: Span[Int,"
            " ImmutAnyOrigin]): _ = len(s)\ndef take_any(s: Span[Int, _]): _ ="
            " len(s)\ndef take_mut(s: MutSpan[Int, _]): _ = len(s)\ndef"
            " take_imm_ptr(p: Pointer[Int, ImmutAnyOrigin]): _ = p\ndef"
            " caller(sp: Span[Int, MutAnyOrigin], p: Pointer[Int,"
            " MutAnyOrigin]):\n    take_imm(sp)\n    take_any(sp)\n   "
            " take_mut(sp)\n    var sp2: Span[Int, ImmutAnyOrigin] = sp\n   "
            " take_imm_ptr(p)\n    var p2: Pointer[Int, ImmutAnyOrigin] = p\n  "
            "  _ = sp2; _ = p2\n"
        ),
        "m4c_gate_r3_i4_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var negs: List[Tuple[String, String]] = [
        (
            "mutspan_from_imm",
            (
                "def take_mut_span(s: MutSpan[Int, _]): _ = len(s)\n"
                "def caller(sp: Span[Int, ImmutAnyOrigin]): take_mut_span(sp)\n"
            ),
        ),
        (
            "span_imm_to_mut_var",
            (
                "def caller(sp: Span[Int, ImmutAnyOrigin]):\n"
                "    var sp2: Span[Int, MutAnyOrigin] = sp\n"
                "    _ = sp2\n"
            ),
        ),
        (
            "span_imm_to_mut_call",
            (
                "def take_mut(s: Span[Int, MutAnyOrigin]): _ = len(s)\n"
                "def caller(sp: Span[Int, ImmutAnyOrigin]): take_mut(sp)\n"
            ),
        ),
        (
            "ptr_imm_to_mut_var",
            (
                "from std.memory import Pointer\n"
                "def caller(p: Pointer[Int, ImmutAnyOrigin]):\n"
                "    var p2: Pointer[Int, MutAnyOrigin] = p\n"
                "    _ = p2\n"
            ),
        ),
        (
            "ptr_imm_to_mut_call",
            (
                "from std.memory import Pointer\n"
                "def take_mut(p: Pointer[Int, MutAnyOrigin]): _ = p\n"
                "def caller(p: Pointer[Int, ImmutAnyOrigin]): take_mut(p)\n"
            ),
        ),
        (
            "imm_ref_span_to_mut",
            (
                "def take_mut(s: Span[Int, MutAnyOrigin]): _ = len(s)\n"
                "def caller(l: List[Int]): take_mut(Span(l))\n"
            ),
        ),
        (
            "imm_arg_ptr_to_mut",
            (
                "from std.memory import Pointer\n"
                "def take_mut(p: Pointer[Int, MutAnyOrigin]): _ = p\n"
                "def caller(x: Int): take_mut(Pointer(to=x))\n"
            ),
        ),
    ]
    for i in range(len(negs)):
        var r = _check_src(
            negs[i][1],
            String("m4c_gate_r3_i4_neg_", negs[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)


def test_m4_gate_r3_item5_partial_member_alias_fn_param_calls() raises:
    """Challenger Gap 4: Valid calls to `def take(x: Outer2[Int].M)` (and
    generic `def take_gen[T](x: Outer2[T].M)`) unwrap and validate the partial
    member alias `generator_type` while rejecting enclosing-param overrides."""
    var outer2 = String(
        "@fieldwise_init\n"
        "struct PairBox[A: Copyable & Deinitable, B: Copyable &"
        " Deinitable](Copyable, Movable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n"
        "@fieldwise_init\n"
        "struct BoxWrap[T: Copyable & Deinitable](Copyable, Movable):\n"
        "    var inner: Self.T\n"
        "struct Outer2[T: Copyable & Deinitable]:\n"
        "    comptime M[U: Copyable & Deinitable = String] ="
        " BoxWrap[PairBox[Self.T, U]]\n"
    )
    var r_pos = _check_src(
        (
            outer2
            + "def take(x: Outer2[Int].M): _ = x\n"
            "def take_gen[T: Copyable & Deinitable](x: Outer2[T].M): _ = x\n"
            "def main():\n"
            '    take(BoxWrap(PairBox[Int, String](1, "ok")))\n'
            "    take(BoxWrap(PairBox[Int, Float64](1, 2.0)))\n"
            "    take_gen[Int](BoxWrap(PairBox[Int, Float64](1, 2.0)))\n"
        ),
        "m4c_gate_r3_i5_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_calls: List[Tuple[String, String]] = [
        (
            "bad_t_float",
            'take(BoxWrap(PairBox[String, Float64]("bad", 2.0)))',
        ),
        (
            "bad_t_str",
            'take(BoxWrap(PairBox[String, String]("bad", "ok")))',
        ),
        (
            "bad_gen_t",
            'take_gen[Int](BoxWrap(PairBox[String, Float64]("bad", 2.0)))',
        ),
    ]
    for i in range(len(neg_calls)):
        var r = _check_src(
            (
                outer2
                + "def take(x: Outer2[Int].M): _ = x\n"
                "def take_gen[T: Copyable & Deinitable](x: Outer2[T].M):"
                " _ = x\n"
                "def main():\n"
                "    "
                + neg_calls[i][1]
                + "\n"
            ),
            String("m4c_gate_r3_i5_neg_", neg_calls[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "type-mismatch"))


def test_m4_gate_r4_gap1_nonetype_std_decl_guard_fn_vars() raises:
    """Wave-3 Gap 1: User-defined `struct NoneType` is never conflated with
    stdlib `None` in `var` function-type initializers (`_fn_types_structurally_compatible`
    and `_is_none_or_none_struct_type` gated with `dm.is_std_package_decl`)."""
    var user_none_prefix = String(
        "struct NoneType(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int): self.x = x\n"
        "def ret_user_none() -> NoneType: return NoneType(1)\n"
        "def real_none() -> None: pass\n"
    )
    var negs: List[Tuple[String, String]] = [
        (
            "thin_user_to_none",
            user_none_prefix
            + "def main():\n    var f1: def() thin -> None = ret_user_none\n"
            "    f1()\n",
        ),
        (
            "nonthin_user_to_none",
            user_none_prefix
            + "def main():\n    var f2: def() -> None = ret_user_none\n"
            "    f2()\n",
        ),
        (
            "real_none_to_user_none",
            user_none_prefix
            + "def main():\n    var f3: def() thin -> NoneType = real_none\n"
            "    _ = f3()\n",
        ),
    ]
    for i in range(len(negs)):
        var r = _check_src(
            negs[i][1],
            String("m4c_gate_r4_g1_neg_", negs[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "type-mismatch"))

    var r_pos = _check_src(
        (
            "def f() -> None: pass\n"
            "def f_impl(): pass\n"
            "def f_raise() raises Error -> None: pass\n"
            "def take_thin(g: def() thin -> None): g()\n"
            "def take_c[F: def() -> None](g: F): g()\n"
            "def main():\n"
            "    var a: def() thin -> None = f\n"
            "    var b: def() thin -> None = f_impl\n"
            "    var c: def() thin raises Error -> None = f_raise\n"
            "    take_thin(f)\n"
            "    take_thin(f_impl)\n"
            "    take_c(f)\n"
            "    take_c(f_impl)\n"
            "    a(); b(); _ = c\n"
        ),
        "m4c_gate_r4_g1_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_user_same = _check_src(
        (
            user_none_prefix
            + "def main():\n    var f1: def() thin -> NoneType ="
            " ret_user_none\n"
            "    _ = f1()\n"
        ),
        "m4c_gate_r4_g1_user_same_pos.mojo",
    )
    assert_equal(r_user_same[0], 0)
    assert_equal(r_user_same[1], 0)


def test_m4_gate_r4_gap2_explicit_member_alias_fn_param_and_return() raises:
    """Wave-3 Gap 2: Explicitly parameterized `Outer2[Int].M[String]` /
    `Outer2[Int].M[Float64]` / `Outer2[Int].M[]` / multi-arg & generic member
    aliases expand in function parameter and return types while rejecting
    mismatched `T` or `U` arguments."""
    var outer2 = String(
        "@fieldwise_init\n"
        "struct PairBox[A: Copyable & Deinitable, B: Copyable &"
        " Deinitable](Copyable, Movable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n"
        "@fieldwise_init\n"
        "struct BoxWrap[T: Copyable & Deinitable](Copyable, Movable):\n"
        "    var inner: Self.T\n"
        "struct Outer2[T: Copyable & Deinitable]:\n"
        "    comptime M[U: Copyable & Deinitable = String] ="
        " BoxWrap[PairBox[Self.T, U]]\n"
    )
    var r_pos = _check_src(
        (
            outer2
            + "def take_str(x: Outer2[Int].M[String]): _ = x\n"
            "def take_flt(x: Outer2[Int].M[Float64]): _ = x\n"
            "def take_def(x: Outer2[Int].M[]): _ = x\n"
            "def make_str() -> Outer2[Int].M[String]:\n"
            '    return BoxWrap(PairBox[Int, String](1, "ok"))\n'
            "def make_def() -> Outer2[Int].M[]:\n"
            '    return BoxWrap(PairBox[Int, String](1, "ok"))\n'
            "def take_tup(x: Tuple[Int, Outer2[Int].M[Float64]]): _ = x\n"
            "def main():\n"
            '    take_str(BoxWrap(PairBox[Int, String](1, "ok")))\n'
            "    take_flt(BoxWrap(PairBox[Int, Float64](1, 2.0)))\n"
            '    take_def(BoxWrap(PairBox[Int, String](1, "ok")))\n'
            "    var s: Outer2[Int].M[String] = make_str()\n"
            "    var d: Outer2[Int].M[] = make_def()\n"
            "    take_tup((1, BoxWrap(PairBox[Int, Float64](2, 3.0))))\n"
            "    _ = s; _ = d\n"
        ),
        "m4c_gate_r4_g2_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var r_multi_pos = _check_src(
        (
            "@fieldwise_init\n"
            "struct Triple[A: Copyable & Deinitable, B: Copyable &"
            " Deinitable, C: Copyable & Deinitable](Copyable, Movable):\n"
            "    var a: Self.A\n"
            "    var b: Self.B\n"
            "    var c: Self.C\n"
            "struct Outer3[T: Copyable & Deinitable]:\n"
            "    comptime M[U: Copyable & Deinitable, V: Copyable &"
            " Deinitable = Float64] = Triple[Self.T, U, V]\n"
            "def take_t(x: Outer3[Int].M[String, Bool]): _ = x\n"
            "def take_d(x: Outer3[Int].M[String]): _ = x\n"
            "def take_gen[K: Copyable & Deinitable](x: Outer3[K].M[String,"
            " Bool]): _ = x\n"
            "def main():\n"
            '    take_t(Triple[Int, String, Bool](1, "a", True))\n'
            '    take_d(Triple[Int, String, Float64](1, "a", 2.0))\n'
            '    take_gen[Int](Triple[Int, String, Bool](1, "a", True))\n'
        ),
        "m4c_gate_r4_g2_multi_pos.mojo",
    )
    assert_equal(r_multi_pos[0], 0)
    assert_equal(r_multi_pos[1], 0)

    var r_neg_u = _check_src(
        (
            outer2
            + "def take_str(x: Outer2[Int].M[String]): _ = x\n"
            "def main():\n"
            "    take_str(BoxWrap(PairBox[Int, Float64](1, 2.0)))\n"
        ),
        "m4c_gate_r4_g2_neg_u.mojo",
    )
    assert_equal(r_neg_u[0], 1)
    assert_true(_has_code(r_neg_u[2], "type-mismatch"))

    var r_neg_t = _check_src(
        (
            outer2
            + "def take_str(x: Outer2[Int].M[String]): _ = x\n"
            "def main():\n"
            '    take_str(BoxWrap(PairBox[String, String]("bad", "ok")))\n'
        ),
        "m4c_gate_r4_g2_neg_t.mojo",
    )
    assert_equal(r_neg_t[0], 1)
    assert_true(_has_code(r_neg_t[2], "type-mismatch"))

    var r_neg_ret = _check_src(
        (
            outer2
            + "def make_str() -> Outer2[Int].M[String]:\n"
            "    return BoxWrap(PairBox[Int, Float64](1, 2.0))\n"
            "def main(): _ = make_str()\n"
        ),
        "m4c_gate_r4_g2_neg_ret.mojo",
    )
    assert_equal(r_neg_ret[0], 1)
    assert_true(_has_code(r_neg_ret[2], "type-mismatch"))


def test_m4_gate_r4_gap3_variadic_of_validation_holes() raises:
    """Wave-3 Gap 3: Close all 3 validation holes in `TypeList.of[...]` and
    `ParameterList.of[...]` across both runtime and comptime:
    3A: non-type values in `TypeList.of[1, 2]()` without `Trait=`;
    3B: type arguments passed as values in `ParameterList.of[...]`;
    3C: real stdlib `.mojoc` conformance checking (`OwnedPointer[Int]` /
        `List[Int]` / conditional `List[OwnedPointer[Int]]` / linear types)."""
    var val_err_cases: List[Tuple[String, String]] = [
        (
            "tl_vals_rt",
            (
                "from std.builtin.variadics import TypeList\n"
                "def main(): var tl = TypeList.of[1, 2](); _ = tl\n"
            ),
        ),
        (
            "tl_vals_ct",
            (
                "from std.builtin.variadics import TypeList\n"
                "def main(): comptime CTL = TypeList.of[1, 2](); _ = CTL\n"
            ),
        ),
        (
            "tl_mixed_rt",
            (
                "from std.builtin.variadics import TypeList\n"
                "def main(): var tl = TypeList.of[Int, 2](); _ = tl\n"
            ),
        ),
        (
            "tl_mixed_ct",
            (
                "from std.builtin.variadics import TypeList\n"
                "def main(): comptime CTL = TypeList.of[Int, 2](); _ = CTL\n"
            ),
        ),
        (
            "pl_explicit_type_rt",
            (
                "from std.builtin.variadics import ParameterList\ndef main():"
                " var pl = ParameterList.of[type=Int, Int](); _ = pl\n"
            ),
        ),
        (
            "pl_explicit_type_ct",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def main(): comptime CPL = ParameterList.of[type=Int, Int]();"
                " _ = CPL\n"
            ),
        ),
        (
            "pl_val_then_type_rt",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def main(): var pl = ParameterList.of[1, Int](); _ = pl\n"
            ),
        ),
        (
            "pl_val_then_type_ct",
            (
                "from std.builtin.variadics import ParameterList\ndef main():"
                " comptime CPL = ParameterList.of[1, Int](); _ = CPL\n"
            ),
        ),
        (
            "pl_type_then_val_rt",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def main(): var pl = ParameterList.of[Int, 1](); _ = pl\n"
            ),
        ),
        (
            "pl_type_then_val_ct",
            (
                "from std.builtin.variadics import ParameterList\ndef main():"
                " comptime CPL = ParameterList.of[Int, 1](); _ = CPL\n"
            ),
        ),
        (
            "pl_only_types_rt",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def main(): var pl = ParameterList.of[Int, String](); _ = pl\n"
            ),
        ),
        (
            "pl_only_types_ct",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def main(): comptime CPL = ParameterList.of[Int, String]();"
                " _ = CPL\n"
            ),
        ),
        (
            "pl_trait_as_type_rt",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def main(): var pl = ParameterList.of[type=Copyable, Int]();"
                " _ = pl\n"
            ),
        ),
        (
            "pl_trait_as_type_ct",
            (
                "from std.builtin.variadics import ParameterList\n"
                "def main(): comptime CPL = ParameterList.of[type=Copyable,"
                " Int](); _ = CPL\n"
            ),
        ),
    ]
    for i in range(len(val_err_cases)):
        var r = _check_src(
            val_err_cases[i][1],
            String("m4c_gate_r4_g3_val_", val_err_cases[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "invalid-param-value"))

    var conf_err_cases: List[Tuple[String, String]] = [
        (
            "copy_ownedptr_rt",
            (
                "from std.builtin.variadics import TypeList\n"
                "from std.memory import OwnedPointer\n"
                "def main():\n"
                "    var tl = TypeList.of[Trait=Copyable, Int,"
                " OwnedPointer[Int]]()\n"
                "    _ = tl\n"
            ),
        ),
        (
            "copy_ownedptr_ct",
            (
                "from std.builtin.variadics import TypeList\n"
                "from std.memory import OwnedPointer\n"
                "def main():\n"
                "    comptime CTL = TypeList.of[Trait=Copyable, Int,"
                " OwnedPointer[Int]]()\n"
                "    _ = CTL\n"
            ),
        ),
        (
            "impcopy_list_rt",
            (
                "from std.builtin.variadics import TypeList\n"
                "def main():\n"
                "    var tl = TypeList.of[Trait=ImplicitlyCopyable, Int,"
                " List[Int]]()\n"
                "    _ = tl\n"
            ),
        ),
        (
            "impcopy_list_ct",
            (
                "from std.builtin.variadics import TypeList\n"
                "def main():\n"
                "    comptime CTL = TypeList.of[Trait=ImplicitlyCopyable, Int,"
                " List[Int]]()\n"
                "    _ = CTL\n"
            ),
        ),
        (
            "copy_list_ownedptr_rt",
            (
                "from std.builtin.variadics import TypeList\n"
                "from std.memory import OwnedPointer\n"
                "def main():\n"
                "    var tl = TypeList.of[Trait=Copyable, Int,"
                " List[OwnedPointer[Int]]]()\n"
                "    _ = tl\n"
            ),
        ),
        (
            "copy_list_ownedptr_ct",
            (
                "from std.builtin.variadics import TypeList\n"
                "from std.memory import OwnedPointer\n"
                "def main():\n"
                "    comptime CTL = TypeList.of[Trait=Copyable, Int,"
                " List[OwnedPointer[Int]]]()\n"
                "    _ = CTL\n"
            ),
        ),
    ]
    for i in range(len(conf_err_cases)):
        var r = _check_src(
            conf_err_cases[i][1],
            String("m4c_gate_r4_g3_conf_", conf_err_cases[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "trait-not-implemented"))

    var r_pos = _check_src(
        (
            "from std.builtin.variadics import TypeList, ParameterList\n"
            "from std.memory import OwnedPointer\n"
            "def main():\n"
            "    var tl1 = TypeList.of[Trait=Copyable, Int, List[Int]]()\n"
            "    comptime CTL1 = TypeList.of[Trait=Copyable, Int,"
            " List[Int]]()\n"
            "    var tl2 = TypeList.of[Trait=Movable, Int,"
            " OwnedPointer[Int]]()\n"
            "    comptime CTL2 = TypeList.of[Trait=Movable, Int,"
            " OwnedPointer[Int]]()\n"
            "    var tl3 = TypeList.of[Trait=Copyable, Int, String]()\n"
            "    comptime CTL3 = TypeList.of[Trait=Copyable, Int, String]()\n"
            "    var tl4 = TypeList.of[Trait=ImplicitlyCopyable, Int,"
            " String]()\n"
            "    comptime CTL4 = TypeList.of[Trait=ImplicitlyCopyable, Int,"
            " String]()\n"
            "    var tl5 = TypeList.of[Trait=KeyElement, Int, String]()\n"
            "    comptime CTL5 = TypeList.of[Trait=KeyElement, Int, String]()\n"
            "    var tl6 = TypeList.of[Int, String]()\n"
            "    comptime CTL6 = TypeList.of[Int, String]()\n"
            "    var pl1 = ParameterList.of[1, 2, 3]()\n"
            "    comptime CPL1 = ParameterList.of[1, 2, 3]()\n"
            "    var pl2 = ParameterList.of[type=Int, 1, 2]()\n"
            "    comptime CPL2 = ParameterList.of[type=Int, 1, 2]()\n"
            "    _ = tl1; _ = tl2; _ = tl3; _ = tl4; _ = tl5; _ = tl6;"
            " _ = pl1; _ = pl2\n"
        ),
        "m4c_gate_r4_g3_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m4_gate_r4_gap4_unbound_outer_param_struct_fields_and_fn_sigs() raises:
    """Wave-3 Gap 4: Emit `unbound-outer-param-in-member-alias` on struct field
    annotations (`Outer.Alias`, `Outer2.M[String]`, `List[Outer.Alias]`) and
    function parameter/return annotations while accepting all bound outer params
    and `Self.Alias`."""
    var prefix = String(
        "@fieldwise_init\n"
        "struct PairBox[A: Copyable & Deinitable, B: Copyable &"
        " Deinitable](Copyable, Movable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n"
        "@fieldwise_init\n"
        "struct BoxWrap[T: Copyable & Deinitable](Copyable, Movable):\n"
        "    var inner: Self.T\n"
        "struct Outer[T: Copyable & Deinitable]:\n"
        "    comptime Alias = Self.T\n"
        "struct Outer2[T: Copyable & Deinitable]:\n"
        "    comptime M[U: Copyable & Deinitable = String] ="
        " BoxWrap[PairBox[Self.T, U]]\n"
    )
    var negs: List[Tuple[String, String]] = [
        (
            "field_outer_alias",
            prefix
            + "struct Holder1:\n    var x: Outer.Alias\ndef main(): pass\n",
        ),
        (
            "field_outer2_m_str",
            prefix
            + "struct Holder2:\n    var x: Outer2.M[String]\ndef main():"
            " pass\n",
        ),
        (
            "field_list_outer_alias",
            prefix
            + "struct Holder3:\n    var xs: List[Outer.Alias]\ndef main():"
            " pass\n",
        ),
        (
            "fn_param_outer_alias",
            prefix + "def f(x: Outer.Alias): _ = x\ndef main(): pass\n",
        ),
        (
            "fn_param_list_outer_alias",
            prefix + "def f(xs: List[Outer.Alias]): _ = xs\ndef main(): pass\n",
        ),
        (
            "fn_ret_outer_alias",
            prefix
            + "def g(x: Int) -> Outer.Alias:\n    return x\ndef main(): pass\n",
        ),
        (
            "fn_ret_outer2_m_str",
            prefix
            + "def g() -> Outer2.M[String]:\n"
            '    return BoxWrap(PairBox[Int, String](1, "ok"))\n'
            "def main(): pass\n",
        ),
    ]
    for i in range(len(negs)):
        var r = _check_src(
            negs[i][1],
            String("m4c_gate_r4_g4_neg_", negs[i][0], ".mojo"),
        )
        assert_equal(r[0], 1)
        assert_true(_has_code(r[2], "param-unbound-member-alias"))

    var r_pos = _check_src(
        (
            prefix
            + "struct HolderOk1:\n    var x: Outer[Int].Alias\n"
            "struct HolderOk2:\n    var x: Outer2[Int].M[String]\n"
            "struct HolderOk3[T: Copyable & Deinitable]:\n"
            "    var x: Outer[Self.T].Alias\n"
            "struct HolderOk4[T: Copyable & Deinitable]:\n"
            "    var x: Outer2[Self.T].M[String]\n"
            "struct S[T: Copyable & Deinitable]:\n"
            "    comptime Alias = Self.T\n"
            "    var x: Self.Alias\n"
            "    def __init__(out self, var x: Self.Alias): self.x = x^\n"
            "    def get(self) -> Self.Alias: return self.x.copy()\n"
            "def f_ok(x: Outer[Int].Alias): _ = x\n"
            "def g_ok(x: Int) -> Outer[Int].Alias: return x\n"
            "def main():\n"
            "    f_ok(1)\n"
            "    _ = g_ok(2)\n"
            "    var s = S[Int](42)\n"
            "    _ = s.get()\n"
        ),
        "m4c_gate_r4_g4_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m4_5a_r2_stale_erroneous_epoch_invalidation() raises:
    """Reviewer B1: `DeclArena.erroneous_epoch` invalidates SolverContext symbolic/bounds caches.
    """
    var src = String(
        "trait Special: pass\n"
        "struct Pair[A: AnyType, B: AnyType]:\n"
        "    pass\n"
        "struct OnlySpecial[T: Special]:\n"
        "    pass\n"
        "def f1(p: Pair[Bad, Int]):\n"
        "    _ = p\n"
        "def f2(o: OnlySpecial[Bad]):\n"
        "    _ = o\n"
        "struct Bad(Copyable, not Copyable):\n"
        "    pass\n"
    )
    var r = _check_src(src, "m4_5a_r2_stale_erroneous.mojo")
    assert_equal(r[0], 1)
    assert_equal(r[1], 1)
    assert_true(_has_code(r[2], "negated-trait-contradiction"))
    assert_false(_has_code(r[2], "trait-not-implemented"))


def test_m4_5a_r2_closure_trait_intersection_params_in_args() raises:
    """Challenger B1: `_eval_type_expr` `.fn_type` binds `param_specs_ast` before `arg_specs_ast`.
    """
    var reg1 = String(
        "def apply[\n"
        "    FuncType: Copyable & def[width: Int](SIMD[DType.float32, width])"
        " -> SIMD[DType.float32, width],\n"
        "](f: FuncType):\n"
        "    _ = f\n"
        "def main():\n"
        "    pass\n"
    )
    var r1 = _check_src(reg1, "m4_5a_r2_reg1_closure_width.mojo")
    assert_equal(r1[0], 0)
    assert_equal(r1[1], 0)

    var reg2 = String(
        "def apply[\n"
        "    FuncType: ImplicitlyCopyable & RegisterPassable & def[dtype:"
        " DType, width: Int](SIMD[dtype, width], SIMD[dtype, width]) ->"
        " SIMD[dtype, width],\n"
        "](f: FuncType):\n"
        "    _ = f\n"
        "def main():\n"
        "    pass\n"
    )
    var r2 = _check_src(reg2, "m4_5a_r2_reg2_closure_dtype_width.mojo")
    assert_equal(r2[0], 0)
    assert_equal(r2[1], 0)

    var reg3 = String(
        "struct Box[T: Copyable]:\n"
        "    pass\n"
        "def apply[\n"
        "    FuncType: Copyable & def[T: Copyable](Box[T]) -> Box[T],\n"
        "](f: FuncType):\n"
        "    _ = f\n"
        "def main():\n"
        "    pass\n"
    )
    var r3 = _check_src(reg3, "m4_5a_r2_reg3_closure_type_param.mojo")
    assert_equal(r3[0], 0)
    assert_equal(r3[1], 0)

    var reg_raises = String(
        "def apply[\n"
        "    FuncType: Copyable & def[E: Copyable](Int) raises E -> Int,\n"
        "](f: FuncType):\n"
        "    _ = f\n"
        "def main():\n"
        "    pass\n"
    )
    var r4 = _check_src(reg_raises, "m4_5a_r2_reg4_closure_raises_param.mojo")
    assert_equal(r4[0], 0)
    assert_equal(r4[1], 0)


def test_m4_5a_r2_struct_val_deferred_type_empty_list() raises:
    """Challenger B2: `_IsSymbolicOrDeferredPredHook` ignores `PValue.struct_val` type slot.
    """
    var sv2_src = String(
        "comptime _raw_t[N: Int] = __mlir_type.`index`\n"
        "@fieldwise_init\n"
        "struct Tag[N: Int, v: _raw_t[N]](Copyable, ImplicitlyCopyable):\n"
        "    pass\n"
        "comptime MyTag = Tag[1, __mlir_attr.`1 : index`]()\n"
        "struct Wrap[t: Tag[1, __mlir_attr.`1 : index`]](Copyable,"
        " ImplicitlyCopyable):\n"
        "    pass\n"
        "struct Holder:\n"
        "    var items: List[Wrap[MyTag]]\n"
        "    def __init__(out self):\n"
        "        self.items = []\n"
        "def main():\n"
        "    pass\n"
    )
    var r = _check_src(sv2_src, "m4_5a_r2_sv2_clean.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)


def test_m4_5a_r2_verified_bounds_types_no_symbolic_fn_poisoning() raises:
    """Challenger B3 / R3 decoupled cache admission: `_IsSymbolicForBoundPredHook`
    does NOT descend into `fn_type` binders, while `check_type_param_bounds_deep`
    conservatively excludes `fn_type` from `verified_bounds_types` so the cache
    is never poisoned by a symbolic `fn_type`."""
    var src = String(
        "trait Foo: pass\n"
        "struct Box[T: Foo]: pass\n"
        "def good[T: Foo](): pass\n"
        "def bad[U: AnyType](): pass\n"
    )
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "build/m4_5a_r2_vbt_poison.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        dm_diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("m4_5a_r2_vbt_poison"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var box_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("Box").value()
    )[0]
    var good_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("good").value()
    )[0]
    var bad_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("bad").value()
    )[0]
    _ = dm.resolve_decl_signature(dm_diag, box_d, FileSpan.INVALID)
    _ = dm.resolve_decl_signature(dm_diag, good_d, FileSpan.INVALID)
    _ = dm.resolve_decl_signature(dm_diag, bad_d, FileSpan.INVALID)

    var pi0 = dm.arenas.types.intern(TypeKind.param_index_type(0, 0))
    var box_pi0 = dm.arenas.types.intern(
        TypeKind.struct_type(
            box_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(pi0)]
            ),
        )
    )
    var meta_id = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            False,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var arg_spec = FnParamSpec(
        0,
        box_pi0,
        ArgConvention.imm,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var fn_t = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            dm.arenas.types.intern_fn_param_slice([arg_spec]),
            dm.arenas.types.none_type(),
            meta_id,
        )
    )

    assert_true(is_symbolic_type_for_bound(dm, box_pi0))
    assert_false(is_symbolic_type_for_bound(dm, fn_t))

    var s_ctrl = SolverContext()
    var d_ctrl = DiagnosticEngine()
    var r_ctrl = check_type_param_bounds_deep(
        fn_t, s_ctrl, dm, d_ctrl, FileSpan.INVALID, enc_decl=bad_d
    )
    assert_false(r_ctrl[0])

    var s_shared = SolverContext()
    var d_shared = DiagnosticEngine()
    var r_good = check_type_param_bounds_deep(
        fn_t, s_shared, dm, d_shared, FileSpan.INVALID, enc_decl=good_d
    )
    assert_true(r_good[0])
    assert_false(fn_t in s_shared.verified_bounds_types)
    assert_false(box_pi0 in s_shared.verified_bounds_types)
    var r_bad_after = check_type_param_bounds_deep(
        fn_t, s_shared, dm, d_shared, FileSpan.INVALID, enc_decl=bad_d
    )
    assert_false(r_bad_after[0])

    # Also verify non-lifecycle trait bound on symbolic fn_type is still rejected
    var fn_bound_neg = String(
        "trait Special: pass\n"
        "struct OnlySpecial[T: Special]: pass\n"
        "def f[T: AnyType](x: OnlySpecial[def(T) thin -> T]):\n"
        "    _ = x\n"
    )
    var r_fn_neg = _check_src(fn_bound_neg, "m4_5a_r2_sym_fn_trait_neg.mojo")
    assert_equal(r_fn_neg[0], 1)


def test_m4_5a_r3_binder_non_descent_no_ambiguous_len_or_false_neg() raises:
    """R3 regression: `_IsSymbolicForBoundPredHook` must not descend into
    `generator_type` or `fn_type` binders, preventing false-positive
    `ambiguous-overload` on `my_len` and silent `rc=0` false negatives on
    `need_special`."""
    var clean_id_origin = String(
        "trait MySized:\n    def __len__(self) -> Int: ...\ntrait"
        " MySizedRaising:\n    def __len__(self) raises -> Int: ...\ndef"
        " my_len[T: MySized](v: T) -> Int:\n    return v.__len__()\ndef"
        " my_len[T: MySizedRaising](v: T) raises -> Int:\n    return"
        " v.__len__()\nstruct MyList[T: Copyable](MySized):\n    def"
        " __init__(out self): pass\n    def __len__(self) -> Int: return"
        " 0\nstruct MySpan[mut: Bool, //, origin: Origin[mut=mut]](Copyable,"
        " Movable):\n    pass\nstruct MyStr:\n    comptime _IdOrigin[origin:"
        " Origin] = origin\n    def split(self) ->"
        " MyList[MySpan[Self._IdOrigin[origin_of(self)]]]:\n        return"
        " {}\ndef f(s: MyStr):\n    var parts = s.split()\n    _ ="
        " my_len(parts)\ndef main():\n    pass\n"
    )
    var r_id = _check_src(clean_id_origin, "m4_5a_r3_clean_id_origin.mojo")
    assert_equal(r_id[0], 0)
    assert_equal(r_id[1], 0)

    var fp_poly_fn = String(
        "trait MySized:\n"
        "    def __len__(self) -> Int: ...\n"
        "trait MySizedRaising:\n"
        "    def __len__(self) raises -> Int: ...\n"
        "def my_len[T: MySized](v: T) -> Int:\n"
        "    return v.__len__()\n"
        "def my_len[T: MySizedRaising](v: T) raises -> Int:\n"
        "    return v.__len__()\n"
        "struct MyList[T: AnyType](MySized):\n"
        "    def __init__(out self): pass\n"
        "    def __len__(self) -> Int: return 0\n"
        "def f(xs: MyList[def[width: Int](SIMD[DType.float32, width]) thin ->"
        " SIMD[DType.float32, width]]):\n"
        "    _ = my_len(xs)\n"
        "def main():\n"
        "    pass\n"
    )
    var r_poly_len = _check_src(
        fp_poly_fn, "m4_5a_r3_fp_poly_fn_in_list_len.mojo"
    )
    assert_equal(r_poly_len[0], 0)
    assert_equal(r_poly_len[1], 0)

    var fn_neg_gen = String(
        "trait Special:\n    pass\nstruct MyList[T: Copyable](Copyable,"
        " Movable):\n    def __init__(out self): pass\nstruct MySpan[mut: Bool,"
        " //, origin: Origin[mut=mut]](Copyable, Movable):\n    pass\nstruct"
        " MyStr:\n    comptime _IdOrigin[origin: Origin] = origin\n    def"
        " split(self) -> MyList[MySpan[Self._IdOrigin[origin_of(self)]]]:\n    "
        "    return {}\ndef need_special[T: Special](x: T):\n    _ = x\ndef"
        " f(s: MyStr):\n    var parts = s.split()\n    need_special(parts)\ndef"
        " main():\n    pass\n"
    )
    var r_neg_gen = _check_src(
        fn_neg_gen, "m4_5a_r3_fn_false_neg_gen_in_list.mojo"
    )
    assert_equal(r_neg_gen[0], 1)
    assert_true(_has_code(r_neg_gen[2], "trait-not-implemented"))

    var fn_neg_poly = String(
        "trait Special:\n"
        "    pass\n"
        "struct MyList[T: AnyType]:\n"
        "    def __init__(out self): pass\n"
        "def need_special[T: Special](x: T):\n"
        "    _ = x\n"
        "def f(xs: MyList[def[width: Int](SIMD[DType.float32, width]) thin ->"
        " SIMD[DType.float32, width]]):\n"
        "    need_special(xs)\n"
        "def main():\n"
        "    pass\n"
    )
    var r_neg_poly = _check_src(
        fn_neg_poly, "m4_5a_r3_fn_false_neg_poly_fn_in_list.mojo"
    )
    assert_equal(r_neg_poly[0], 1)
    assert_true(_has_code(r_neg_poly[2], "trait-not-implemented"))

    var fn_neg_poly_t = String(
        "trait Special:\n"
        "    pass\n"
        "struct MyList[T: AnyType]:\n"
        "    def __init__(out self): pass\n"
        "def need_special[T: Special](x: T):\n"
        "    _ = x\n"
        "def f(xs: MyList[def[T: Copyable](T) thin -> T]):\n"
        "    need_special(xs)\n"
        "def main():\n"
        "    pass\n"
    )
    var r_neg_poly_t = _check_src(
        fn_neg_poly_t, "m4_5a_r3_fn_false_neg_poly_type_fn_in_list.mojo"
    )
    assert_equal(r_neg_poly_t[0], 1)
    assert_true(_has_code(r_neg_poly_t[2], "trait-not-implemented"))


def test_m4_5a_r3_decoupled_bounds_cache_non_poisoning_and_ground_hit() raises:
    """R3 regression: `check_type_param_bounds_deep` never caches `Tuple[fn_t]`,
    `Box[struct_extract]`, `Box[param_list_get]`, `Box[origin_val]`, or
    `Box[error_pval]`, while still caching concrete ground `Pair[Pair[Int, Int], ...]`.
    """
    var src = String(
        "trait Foo: pass\n"
        "struct Box[T: Foo]: pass\n"
        "struct ValBox[N: Int]: pass\n"
        "struct Plain: pass\n"
        "struct Pair[A: AnyType, B: AnyType]: pass\n"
        "def good[T: Foo](): pass\n"
        "def bad[U: AnyType](): pass\n"
    )
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "build/m4_5a_r3_vbt_decoupled.mojo",
        src.copy(),
        mod_id,
        dm.arenas.interner,
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        dm_diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("m4_5a_r3_vbt_decoupled"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var box_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("Box").value()
    )[0]
    var valbox_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("ValBox").value()
    )[0]
    var plain_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("Plain").value()
    )[0]
    var pair_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("Pair").value()
    )[0]
    var good_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("good").value()
    )[0]
    var bad_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("bad").value()
    )[0]
    _ = dm.resolve_decl_signature(dm_diag, box_d, FileSpan.INVALID)
    _ = dm.resolve_decl_signature(dm_diag, valbox_d, FileSpan.INVALID)
    _ = dm.resolve_decl_signature(dm_diag, plain_d, FileSpan.INVALID)
    _ = dm.resolve_decl_signature(dm_diag, pair_d, FileSpan.INVALID)
    _ = dm.resolve_decl_signature(dm_diag, good_d, FileSpan.INVALID)
    _ = dm.resolve_decl_signature(dm_diag, bad_d, FileSpan.INVALID)

    var pi0 = dm.arenas.types.intern(TypeKind.param_index_type(0, 0))
    var box_pi0 = dm.arenas.types.intern(
        TypeKind.struct_type(
            box_d,
            dm.arenas.types.intern_param_slice(
                [dm.arenas.param_exprs.make_type(pi0)]
            ),
        )
    )
    var meta_id = dm.arenas.types.intern_fn_metadata(
        FnMetadata(
            False,
            TypeId.INVALID,
            False,
            False,
            False,
            False,
            False,
            False,
            0,
            SliceSpan.EMPTY,
            False,
            -1,
            False,
            SliceSpan.EMPTY,
        )
    )
    var arg_spec = FnParamSpec(
        0,
        box_pi0,
        ArgConvention.imm,
        PassingKind.pos_or_kw,
        False,
        ParamExprId.INVALID,
    )
    var fn_t = dm.arenas.types.intern(
        TypeKind.fn_type(
            SliceSpan.EMPTY,
            dm.arenas.types.intern_fn_param_slice([arg_spec]),
            dm.arenas.types.none_type(),
            meta_id,
        )
    )
    var tup_fn_t = dm.arenas.types.intern(
        TypeKind.tuple_type(dm.arenas.types.intern_type_slice([fn_t]))
    )

    var s = SolverContext()
    var d = DiagnosticEngine()
    var r_tup_good = check_type_param_bounds_deep(
        tup_fn_t, s, dm, d, FileSpan.INVALID, enc_decl=good_d
    )
    assert_true(r_tup_good[0])
    assert_false(tup_fn_t in s.verified_bounds_types)
    assert_false(fn_t in s.verified_bounds_types)
    assert_false(box_pi0 in s.verified_bounds_types)
    var r_tup_bad = check_type_param_bounds_deep(
        tup_fn_t, s, dm, d, FileSpan.INVALID, enc_decl=bad_d
    )
    assert_false(r_tup_bad[0])

    # Non-ground ParamExprNodes must never enter verified_bounds_types
    var pi_ref = dm.arenas.param_exprs.intern(
        ParamExprNode.param_index_ref(0, 0, TypeId.INVALID)
    )
    var pe_extract = dm.arenas.param_exprs.intern(
        ParamExprNode.struct_extract(pi_ref, 0, TypeId.INVALID)
    )
    var pe_pl_get = dm.arenas.param_exprs.intern(
        ParamExprNode.param_list_get(
            pi_ref,
            dm.arenas.param_exprs.make_int(0, TypeId.INVALID),
            TypeId.INVALID,
        )
    )
    var sym_oid = dm.arenas.origins.intern_param_index_ref(
        0, 0, OriginMutability.imm()
    )
    var pe_origin = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.origin_val(sym_oid))
    )
    var err_did = d.emit(
        "synthetic-test-error", FileSpan.INVALID, "synthetic error for Rule E1"
    )
    assert_true(err_did.is_valid())
    var pe_err = dm.arenas.param_exprs.intern(
        ParamExprNode.value(PValue.error_pval(err_did))
    )
    var uncacheable_pes: List[ParamExprId] = [
        pe_extract,
        pe_pl_get,
        pe_origin,
        pe_err,
    ]
    for i in range(len(uncacheable_pes)):
        var vb_t = dm.arenas.types.intern(
            TypeKind.struct_type(
                valbox_d,
                dm.arenas.types.intern_param_slice([uncacheable_pes[i]]),
            )
        )
        var r_vb = check_type_param_bounds_deep(
            vb_t, s, dm, d, FileSpan.INVALID
        )
        assert_true(r_vb[0])
        assert_false(vb_t in s.verified_bounds_types)

    # Concrete ground DAG (`Pair[Pair[Plain, Plain], Pair[Plain, Plain]]`) MUST cache
    var plain_t = dm.arenas.types.intern(
        TypeKind.struct_type(plain_d, SliceSpan.EMPTY)
    )
    var p1 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_d,
            dm.arenas.types.intern_param_slice(
                [
                    dm.arenas.param_exprs.make_type(plain_t),
                    dm.arenas.param_exprs.make_type(plain_t),
                ]
            ),
        )
    )
    var p2 = dm.arenas.types.intern(
        TypeKind.struct_type(
            pair_d,
            dm.arenas.types.intern_param_slice(
                [
                    dm.arenas.param_exprs.make_type(p1),
                    dm.arenas.param_exprs.make_type(p1),
                ]
            ),
        )
    )
    var r_ground = check_type_param_bounds_deep(p2, s, dm, d, FileSpan.INVALID)
    assert_true(r_ground[0])
    assert_true(plain_t in s.verified_bounds_types)
    assert_true(p1 in s.verified_bounds_types)
    assert_true(p2 in s.verified_bounds_types)


def test_m4_5a_r2_gen_body_subst_value_param_depth_shift() raises:
    """Co-Fix 2: `_GenBodySubstHook.pre_pe` shifts `bd + depth` for nested `fn_type` aliases.
    """
    var prefix = String(
        "struct Sized[N: Int](Copyable, Movable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "comptime FnOf[N: Int] = def(Sized[N]) thin -> Sized[N]\n"
        "comptime OuterFn[A: Int, B: Int] = def(FnOf[B], Sized[A]) thin ->"
        " Sized[B]\n"
        "def id4(x: Sized[4]) -> Sized[4]:\n"
        "    return x.copy()\n"
        "def id8(x: Sized[8]) -> Sized[8]:\n"
        "    return x.copy()\n"
    )
    var r_neg = _check_src(
        prefix
        + "def use_bad(g: OuterFn[4, 8]):\n"
        + "    _ = g(id4, Sized[4](2))\n",
        "m4_5a_r2_gb3_01_neg.mojo",
    )
    assert_equal(r_neg[0], 1)

    var r_pos = _check_src(
        prefix
        + "def use_ok(g: OuterFn[4, 8]):\n"
        + "    _ = g(id8, Sized[4](2))\n",
        "m4_5a_r2_gb3_01_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def _rm_tree_m4_5b(path: String) raises:
    if not exists(path):
        return
    if isdir(path):
        var entries = listdir(path)
        for i in range(len(entries)):
            _rm_tree_m4_5b(join(path, entries[i]))
        rmdir(path)
    else:
        remove(path)


def test_m4_5b_c1_user_span_ternary_rejected() raises:
    """§3A(d): User-defined `struct Span[...]` / `struct Pointer[...]` must NOT
    falsely trigger `find_common_type` Step 2b std origin-union merging."""
    var neg_span = String(
        "struct Span[T: AnyType](Copyable, Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def pick(c: Bool):\n"
        "    var x = Span[Int]() if c else Span[String]()\n"
        "    _ = x\n"
    )
    var r1 = _check_src(neg_span, "m4_5b_user_span_diff_t_neg.mojo")
    assert_equal(r1[0], 1)

    var neg_span_flag = String(
        "struct Span[T: AnyType, flag: Bool](Copyable, Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def pick(c: Bool):\n"
        "    var x = Span[Int, True]() if c else Span[Int, False]()\n"
        "    _ = x\n"
    )
    var r2 = _check_src(neg_span_flag, "m4_5b_user_span_diff_flag_neg.mojo")
    assert_equal(r2[0], 1)

    var neg_ptr_flag = String(
        "struct Pointer[T: AnyType, flag: Bool](Copyable, Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def pick(c: Bool):\n"
        "    var x = Pointer[Int, True]() if c else Pointer[Int, False]()\n"
        "    _ = x\n"
    )
    var r3 = _check_src(neg_ptr_flag, "m4_5b_user_ptr_diff_flag_neg.mojo")
    assert_equal(r3[0], 1)

    # Real std `Span` ternary still merges cleanly via `dm.is_std_package_decl`.
    var pos_std_span = String(
        "def pick_std(c: Bool, a: List[Int], mut b: List[Int]):\n"
        "    var s1 = Span(a)\n"
        "    var s2 = Span(b)\n"
        "    var s = s1 if c else s2\n"
        "    _ = s\n"
    )
    var r4 = _check_src(pos_std_span, "m4_5b_std_span_pos.mojo")
    assert_equal(r4[0], 0)
    assert_equal(r4[1], 0)


def test_m4_5b_c1_mojoc_assert_defines_forwarding_and_cache() raises:
    """§3A(a): `-D` defines forward into `check_mojoc_fn_comptime_asserts` and
    distinct `-D` values do NOT poison `dm.mojoc_assert_cache`."""
    var root = String("/tmp/mo_check_test_m4_5b_c1_defines")
    _rm_tree_m4_5b(root)
    var pkg_dir = join(root, "m45b_defpkg")
    var mojoc_inc = join(root, "mojoc_inc")
    makedirs(pkg_dir, exist_ok=True)
    makedirs(mojoc_inc, exist_ok=True)
    try:
        var pkg_init = join(pkg_dir, "__init__.mojo")
        with open(pkg_init, "w") as f:
            f.write(
                "from std.sys.defines import get_defined_int, is_defined\n"
                "def check_flag[N: Int]():\n"
                '    comptime assert is_defined["M45B_ALLOW"]() or N <= 4,'
                ' "M45B_ALLOW required"\n'
                "def check_limit[N: Int]():\n"
                '    comptime assert N <= get_defined_int["M45B_LIMIT", 4](),'
                ' "exceeded M45B_LIMIT"\n'
            )
        var pkg_mojoc = join(mojoc_inc, "m45b_defpkg.mojoc")
        _ = run("pixi run mojo precompile " + pkg_dir + " -o " + pkg_mojoc)

        var use_flag = String(
            "from m45b_defpkg import check_flag\n"
            "def main():\n"
            "    check_flag[8]()\n"
        )
        var cfg_no_d = CheckerConfig()
        cfg_no_d.include_roots.append(mojoc_inc)
        var res_no_d = CheckerDriver.check_files(
            cfg_no_d,
            [String("build/m45b_def_no_d.mojo")],
            [use_flag.copy()],
        )
        assert_equal(res_no_d.exit_code, 1)
        var codes_no_d = List[String]()
        for i in range(len(res_no_d.diag.records)):
            codes_no_d.append(res_no_d.diag.records[i].code)
        assert_true(_has_code(codes_no_d, "comptime-assert-failed"))

        var cfg_with_d = CheckerConfig()
        cfg_with_d.include_roots.append(mojoc_inc)
        cfg_with_d.defines.append("M45B_ALLOW")
        var res_with_d = CheckerDriver.check_files(
            cfg_with_d,
            [String("build/m45b_def_with_d.mojo")],
            [use_flag.copy()],
        )
        assert_equal(res_with_d.exit_code, 0)
        assert_equal(res_with_d.error_count, 0)

        # Direct cache-hygiene check on ONE shared DeclMaterializer across distinct -D configs:
        var dm = DeclMaterializer()
        var dm_diag = DiagnosticEngine()
        CheckerDriver._configure_materializer(cfg_no_d, dm)
        var reg = CheckerDriver._register_target_file(
            dm,
            dm_diag,
            String("build/m45b_cache_probe.mojo"),
            String(
                "from m45b_defpkg import check_limit\n"
                "def main():\n"
                "    check_limit[8]()\n"
            ),
        )
        var checked = List[DeclId]()
        CheckerDriver._run_phase1_and_2(dm, dm_diag, [reg[1]], checked)
        var lim_d = DeclId.INVALID
        for i in range(Int(dm.arenas.decls.count())):
            var ent = dm.arenas.decls.get_entry(DeclId(UInt32(i))).copy()
            if (
                String(dm.arenas.interner.resolve_ref(ent.name_sym))
                == "check_limit"
                and BytecodeHandleCodec.region_offset(ent.bytecode_handle) != 0
            ):
                lim_d = DeclId(UInt32(i))
                break
        assert_true(lim_d.is_valid())
        _ = dm.resolve_decl_signature(dm_diag, lim_d, FileSpan.INVALID)

        var idx_t = dm.arenas.types.intern(TypeKind.mlir_index_type())
        var n8 = dm.arenas.param_exprs.make_int(8, idx_t)
        var ctx = EvalContext(
            EvalBudget.default_checker(), WhereAssumptionSet.empty()
        )
        var host_t = _get_host_target_descriptor()

        var d_ok = DefinesTable()
        d_ok.set_define("M45B_LIMIT", "10")
        var v1 = check_mojoc_fn_comptime_asserts(
            lim_d,
            DeclId.INVALID,
            SliceSpan.EMPTY,
            [n8],
            dm,
            dm_diag,
            ctx,
            FileSpan.INVALID,
            d_ok,
            host_t,
        )
        assert_false(v1.__bool__())

        var d_bad = DefinesTable()
        d_bad.set_define("M45B_LIMIT", "4")
        var v2 = check_mojoc_fn_comptime_asserts(
            lim_d,
            DeclId.INVALID,
            SliceSpan.EMPTY,
            [n8],
            dm,
            dm_diag,
            ctx,
            FileSpan.INVALID,
            d_bad,
            host_t,
        )
        assert_true(v2.__bool__())

        # Re-querying with M45B_LIMIT=10 must still pass (no cross-define cache poisoning).
        var v3 = check_mojoc_fn_comptime_asserts(
            lim_d,
            DeclId.INVALID,
            SliceSpan.EMPTY,
            [n8],
            dm,
            dm_diag,
            ctx,
            FileSpan.INVALID,
            d_ok,
            host_t,
        )
        assert_false(v3.__bool__())

        var d_empty = DefinesTable()
        var v4 = check_mojoc_fn_comptime_asserts(
            lim_d,
            DeclId.INVALID,
            SliceSpan.EMPTY,
            [n8],
            dm,
            dm_diag,
            ctx,
            FileSpan.INVALID,
            d_empty,
            host_t,
        )
        assert_true(v4.__bool__())
    finally:
        _rm_tree_m4_5b(root)


def test_m4_5b_c2_phase2_boundary_normalization_abi_thin_out_self_assoc() raises:
    """M4.5b Commit 2: Phase-2 boundary normalization for `abi("C")`, top-level
    `is_thin`, non-`__init__` `out` result promotion, bare `Self.Assoc` in trait
    methods, `fn_decl` `set_param_specs`, and `.mojoc` non-raising `never_type()`.
    """
    var src = String(
        "trait Producer:\n"
        "    comptime Elem: Copyable\n"
        "    def produce(self) -> Self.Elem: ...\n"
        "struct IntProd(Producer):\n"
        "    comptime Elem = Int\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def produce(self) -> Int:\n"
        "        return 42\n"
        "def make_out(out res: Int, x: Int):\n"
        "    res = x + 1\n"
        "def generic_fn[N: Int](x: Int) -> Int:\n"
        "    return x + N\n"
        "def take_thin(f: def(Int) thin -> Int) -> Int:\n"
        "    return f(1)\n"
        "def plain_inc(x: Int) -> Int:\n"
        "    return x + 1\n"
        'def use_c_abi(f: def(Int) abi("C") -> Int) -> Int:\n'
        "    return f(2)\n"
        "def main():\n"
        "    var p = IntProd()\n"
        "    var a: Int = p.produce()\n"
        "    var b: Int = make_out(a)\n"
        "    var c: Int = take_thin(plain_inc)\n"
        "    var d: Int = generic_fn[3](b + c)\n"
        "    _ = d\n"
    )
    var r = _check_src(src, "m4_5b_c2_phase2_boundary.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)

    # Verify Phase-2 IR metadata directly on DeclMaterializer
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    var cfg = CheckerConfig()
    CheckerDriver._configure_materializer(cfg, dm)
    var reg = CheckerDriver._register_target_file(
        dm, dm_diag, String("build/m4_5b_c2_ir_probe.mojo"), src.copy()
    )
    var checked = List[DeclId]()
    CheckerDriver._run_phase1_and_2(dm, dm_diag, [reg[1]], checked)
    var mscope = dm.arenas.decls.get_signature(reg[1]).members_scope

    var plain_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("plain_inc").value()
    )[0]
    _ = dm.resolve_decl_signature(dm_diag, plain_d, FileSpan.INVALID)
    var plain_ft = dm.arenas.decls.get_signature(plain_d).type_id
    if case .fn_type(_, _, _, plain_midx) = dm.arenas.types.get(plain_ft).kind:
        assert_true(dm.arenas.types.fn_metadata(plain_midx).is_thin)
    else:
        assert_true(False)

    var out_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("make_out").value()
    )[0]
    _ = dm.resolve_decl_signature(dm_diag, out_d, FileSpan.INVALID)
    var out_ft = dm.arenas.decls.get_signature(out_d).type_id
    var out_args_sp_c = SliceSpan.EMPTY
    var out_ret_c = TypeId.INVALID
    var out_midx_c: UInt32 = 0
    if case .fn_type(_, out_args_sp, out_ret, out_midx) = dm.arenas.types.get(
        out_ft
    ).kind:
        out_args_sp_c = out_args_sp
        out_ret_c = out_ret
        out_midx_c = out_midx
    else:
        assert_true(False)
    assert_equal(Int(out_args_sp_c.count), 1)
    assert_equal(
        Int(dm.arenas.types.fn_metadata(out_midx_c).named_out_arg_idx), -1
    )
    assert_true(out_ret_c != dm.arenas.types.none_type())

    var gen_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("generic_fn").value()
    )[0]
    _ = dm.resolve_decl_signature(dm_diag, gen_d, FileSpan.INVALID)
    assert_equal(Int(dm.arenas.decls.get_param_specs(gen_d).count), 1)

    var c_abi_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.lookup("use_c_abi").value()
    )[0]
    _ = dm.resolve_decl_signature(dm_diag, c_abi_d, FileSpan.INVALID)
    var c_ft = dm.arenas.decls.get_signature(c_abi_d).type_id
    var c_args_sp_c = SliceSpan.EMPTY
    if case .fn_type(_, c_args_sp, _, _) = dm.arenas.types.get(c_ft).kind:
        c_args_sp_c = c_args_sp
    else:
        assert_true(False)
    var c_args = dm.arenas.types.fn_param_slice_view(c_args_sp_c)
    assert_equal(len(c_args), 1)
    var fp_tid = c_args[0].type_id
    if case .fn_type(_, _, _, fp_midx) = dm.arenas.types.get(fp_tid).kind:
        assert_true(dm.arenas.types.fn_metadata(fp_midx).is_c_abi)
    else:
        assert_true(False)


def test_m4_5b_c2_unified_resolver_simd_trait_self_and_span_origin() raises:
    """M4.5b Commit 2: Unified `OverloadResolver` (zero `.mojoc` shadow path)
    handles SIMD/Scalar/Float64 unification, `.mojoc` `Copyable._Self` in
    `Box[Self.T](x.copy())`, `Span(l)` / `Pointer(to=x)` origin alignment, and
    `TypeList.of[Int, String]()`."""
    var pos_src = String(
        "from std.memory import unsafe_memcpy\nfrom std.sys import"
        " simd_width_of\ncomptime SIMD_W = simd_width_of[DType.float32]()\ndef"
        " take_f64_simd(x: SIMD[DType.float64, 1]) -> Float64:\n    return"
        " x\ndef take_scalar[dt: DType](x: Scalar[dt]) -> Scalar[dt]:\n   "
        " return x\ndef take_mut_ptr(p: Pointer[Int, MutUntrackedOrigin]):\n   "
        " _ = p\ndef store_simd[ep: Int, w: Int](\n    c_row:"
        " MutPointer[Float32, _],\n    aux_row: ImmPointer[Float32, _],\n   "
        " acc: SIMD[DType.float32, w],\n):\n    _ = c_row\n    _ = aux_row\n   "
        " _ = acc\ndef check_ptr_simd[ep: Int](\n    mut buf: Array[Byte,"
        " 64],\n    cp: MutPointer[Float32, _],\n    bp: ImmPointer[Float32,"
        " _],\n    u8p: ImmPointer[UInt8, _],\n):\n    comptime s: StaticString"
        ' = "abc"\n    var lit_s: StaticString = materialize[s]()\n   '
        " unsafe_memcpy(\n        dest=buf.unsafe_ptr().unsafe_offset(0),\n    "
        "    src=lit_s.unsafe_ptr(),\n        count=3,\n    )\n    var nl ="
        " SIMD[DType.uint8, 16](10)\n    _ ="
        " u8p.unsafe_load[width=16](0).eq(nl)\n    var acc ="
        " SIMD[DType.float32, SIMD_W](0.0)\n    store_simd[ep,"
        " SIMD_W](cp.unsafe_offset(0), bp.unsafe_offset(0), acc)\n    var arr ="
        " Array[Int, 2](fill=0)\n    var q ="
        " Pointer(to=arr[0]).unsafe_origin_cast[MutUntrackedOrigin]()\n   "
        " take_mut_ptr(q)\nstruct Wrap[T: Copyable](Copyable, Movable):\n   "
        " var v: Self.T\n    def __init__(out self, var v: Self.T):\n       "
        " self.v = v^\ndef clone_wrap[T: Copyable](w: Wrap[T]) -> Wrap[T]:\n   "
        " return Wrap[T](w.v.copy())\ndef main():\n    var f: Float64 = 1.5\n  "
        "  var a: Float64 = take_f64_simd(f)\n    var b: Float64 ="
        " take_scalar(f)\n    var c: Scalar[DType.float64] = take_f64_simd(b)\n"
        "    _ = a + c\n    var xs = List[Int]()\n    xs.append(7)\n    var sp"
        " = Span(xs)\n    var p = Pointer(to=xs)\n    _ = len(sp) + len(p[])\n "
        "   var w = Wrap[Int](3)\n    var w2 = clone_wrap(w)\n    _ = w2.v\n   "
        " comptime ts = TypeList.of[Int, String]()\n    _ = ts\n"
    )
    var r_pos = _check_src(pos_src, "m4_5b_c2_unified_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative check 1: imm Span cannot bind to mut Span parameter
    var neg_src = String(
        "def need_mut_span(s: Span[mut=True, Int, _]):\n"
        "    _ = len(s)\n"
        "def bad(xs: List[Int]):\n"
        "    var imm_sp = Span(xs)\n"
        "    need_mut_span(imm_sp)\n"
    )
    var r_neg = _check_src(neg_src, "m4_5b_c2_unified_imm_to_mut_neg.mojo")
    assert_equal(r_neg[0], 1)

    # Negative check 2: mismatched concrete SIMD widths still rejected
    var neg_simd = String(
        "def need_simd8(v: SIMD[DType.float32, 8]):\n"
        "    _ = v\n"
        "def bad_w():\n"
        "    var v4 = SIMD[DType.float32, 4](0.0)\n"
        "    need_simd8(v4)\n"
    )
    var r_neg_simd = _check_src(
        neg_simd, "m4_5b_c2_unified_simd_width_neg.mojo"
    )
    assert_equal(r_neg_simd[0], 1)


def test_m4_5b_r2_gap1_read_vs_ref_overload_disambiguation() raises:
    """M4.5b R2 Gap 1: `.mojo` source `ref` args account for their implicit
    origin parameter (`+1` `num_param_bindings`), so `read` beats `ref` for
    free functions, generic `rebind`-style functions, and struct methods."""
    var src = String(
        "def take(x: Int) -> Int:\n    return x\ndef take(ref x: Int) -> Int:\n"
        "    return x\ndef my_rebind[dest_type: AnyType, src_type:"
        " AnyType](src: src_type) -> dest_type:\n    return src\ndef"
        " my_rebind[dest_type: AnyType, src_type: AnyType](ref src: src_type)"
        " -> ref[src] dest_type:\n    return src\ndef same_bound[T:"
        " Copyable](x: T) -> Int:\n    return 1\ndef same_bound[T:"
        " Copyable](ref x: T) -> Int:\n    return 2\ndef use_read_param[T:"
        " Copyable](x: T) -> T:\n    return my_rebind[T](x)\nstruct"
        " Getter(Copyable, Movable):\n    var k: Int\n    def __init__(out"
        " self):\n        self.k = 0\n    def get(self, x: Int) -> Int:\n      "
        "  return x\n    def get(self, ref x: Int) -> Int:\n        return x +"
        " 1\ndef main():\n    var a: Int = 7\n    var b = take(a)\n    var c ="
        " take(3)\n    var d = my_rebind[Int](a)\n    var e = same_bound(a)\n  "
        "  var f = use_read_param(a)\n    var g = Getter()\n    var h ="
        " g.get(a)\n    _ = b + c + d + e + f + h\n"
    )
    var r = _check_src(src, "m4_5b_r2_g1_read_vs_ref.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)


def test_m4_5b_r2_gap2_concrete_int_vs_some_indexer_and_subscript() raises:
    """M4.5b R2 Gap 2: `Some[Trait]` / trait-bound targets count `+1` param
    binding so concrete `idx: Int` strictly beats `idx: Some[Indexer]` in
    `__getitem__` (both read and subscript write lookup)."""
    var pos_src = String(
        "struct MyBoxA(Copyable, Movable):\n    var val: Int\n    def"
        " __init__(out self, v: Int):\n        self.val = v\n    def"
        " __getitem__(ref self, idx: Int, /) -> ref[self.val] Int:\n       "
        " return self.val\n    def __getitem__(ref self, idx: Some[Indexer]) ->"
        " ref[self.val] Int:\n        return self.val\nstruct MyList[T:"
        " Equatable & Copyable](Copyable, Movable):\n    var item: Self.T\n   "
        " def __init__(out self, var item: Self.T):\n        self.item ="
        " item^\n    def __getitem__(ref self, idx: Int, /) -> ref[self.item]"
        " Self.T:\n        return self.item\n    def __getitem__(ref self, idx:"
        " Some[Indexer]) -> ref[self.item] Self.T:\n        return self.item\n "
        "   def find_idx(ref self, val: Self.T) -> Int:\n        for i in"
        " range(1):\n            if self[i] == val:\n                return i\n"
        "        return -1\ndef main():\n    var b = MyBoxA(42)\n    var i: Int"
        " = 0\n    var x = b[i]\n    var xs = MyList[Int](9)\n    var idx ="
        " xs.find_idx(9)\n    _ = x + idx\n"
    )
    var r_pos = _check_src(pos_src, "m4_5b_r2_g2_int_vs_some_indexer.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var assign_src = String(
        "struct MyBoxW(Copyable, Movable):\n    var val: Int\n    def"
        " __init__(out self, v: Int):\n        self.val = v\n    def"
        " __getitem__(ref self, idx: Int, /) -> ref[self.val] Int:\n       "
        " return self.val\n    def __getitem__(ref self, idx: Some[Indexer]) ->"
        " ref[self.val] Int:\n        return self.val\ndef f(mut b: MyBoxW, i:"
        " Int):\n    b[i] = 42\n"
    )
    var r_assign = _check_src(
        assign_src, "m4_5b_r2_g2_int_vs_some_indexer_assign.mojo"
    )
    assert_true(not _has_code(r_assign[2], "not-subscriptable"))
    assert_true(not _has_code(r_assign[2], "ambiguous-overload"))


def test_m4_5b_r2_gap3_where_iter_var_vs_ref_and_span_list_for_loop() raises:
    """M4.5b R2 Gap 3: Zero-conversion `where`-constrained `var self` vs
    `ref self` `__iter__` disambiguates cleanly in `for`-loops without false
    `not-iterable`, and `Span`/`List`/`range` loop variables preserve concrete
    element types."""
    var pos_src = String(
        "struct MyIter(Copyable, Movable):\n"
        "    var n: Int\n"
        "    def __init__(out self, n: Int):\n"
        "        self.n = n\n"
        "    def __next__(mut self) raises StopIteration -> Int:\n"
        "        if self.n <= 0:\n"
        "            raise StopIteration()\n"
        "        self.n -= 1\n"
        "        return self.n\n"
        "struct MySpan[addr: Int](Copyable, Movable):\n"
        "    comptime _is_gen = Self.addr == 0\n"
        "    var len_v: Int\n"
        "    def __init__(out self, n: Int):\n"
        "        self.len_v = n\n"
        "    def __iter__(var self) -> MyIter where Self._is_gen:\n"
        "        return MyIter(self.len_v)\n"
        "    def __iter__(ref self) -> MyIter where Self._is_gen:\n"
        "        return MyIter(self.len_v)\n"
        "def main():\n"
        "    var sp = MySpan[0](3)\n"
        "    var acc: Int = 0\n"
        "    for v in sp:\n"
        "        acc += v\n"
        "    for v2 in MySpan[0](2):\n"
        "        acc += v2\n"
        '    var s = String("abc")\n'
        "    for ch in s.as_bytes():\n"
        "        acc += Int(ch)\n"
        "    var xs = List[Int]()\n"
        "    xs.append(1)\n"
        "    for elem in xs:\n"
        "        acc += elem\n"
        "    _ = acc\n"
    )
    var r_pos = _check_src(pos_src, "m4_5b_r2_g3_where_iter_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m4_5b_r2_gap4_variadic_trait_bounds_and_list_ctor_mismatch() raises:
    """M4.5b R2 Gap 4: `*Ts: Trait` variadic parameter trait bounds (e.g.
    `String.__init__[*Ts: Writable]` and `print[*Ts: Writable]`) are enforced
    on concrete elements, and `List[String]` rejects `List[Int]` both
    implicitly (`type-mismatch`) and explicitly (`no-matching-overload`)."""
    var pos_src = String(
        "def main():\n"
        '    var s = String("a", 1, True)\n'
        '    print("ok", 42, s)\n'
        "    var xs = List[Int]()\n"
        "    var ys = List[Int](xs)\n"
        "    _ = ys\n"
    )
    var r_pos = _check_src(pos_src, "m4_5b_r2_g4_variadic_writable_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_imp_str = _check_src(
        (
            "struct NotWritable(Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    var s: String = NotWritable(1)\n"
            "    _ = s\n"
        ),
        "m4_5b_r2_g4_string_imp_neg.mojo",
    )
    assert_equal(neg_imp_str[0], 1)
    assert_true(_has_code(neg_imp_str[2], "type-mismatch"))

    var neg_exp_str = _check_src(
        (
            "struct NotWritable(Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    var s = String(NotWritable(1))\n"
            "    _ = s\n"
        ),
        "m4_5b_r2_g4_string_exp_neg.mojo",
    )
    assert_equal(neg_exp_str[0], 1)
    assert_true(_has_code(neg_exp_str[2], "no-matching-overload"))

    var neg_print = _check_src(
        (
            "struct NotWritable(Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    print(NotWritable(1))\n"
        ),
        "m4_5b_r2_g4_print_neg.mojo",
    )
    assert_equal(neg_print[0], 1)
    assert_true(_has_code(neg_print[2], "trait-not-implemented"))

    var neg_list_imp = _check_src(
        (
            "def main():\n"
            "    var xs = List[Int]()\n"
            "    var ys: List[String] = xs^\n"
            "    _ = ys\n"
        ),
        "m4_5b_r2_g4_list_imp_neg.mojo",
    )
    assert_equal(neg_list_imp[0], 1)
    assert_true(_has_code(neg_list_imp[2], "type-mismatch"))

    var neg_list_exp = _check_src(
        (
            "def main():\n"
            "    var xs = List[Int]()\n"
            "    var ys = List[String](xs)\n"
            "    _ = ys\n"
        ),
        "m4_5b_r2_g4_list_exp_neg.mojo",
    )
    assert_equal(neg_list_exp[0], 1)
    assert_true(_has_code(neg_list_exp[2], "no-matching-overload"))


def test_m4_5c_2_hygiene_gates_and_nb2() raises:
    """M4.5c-2 hygiene polish:
    (1) Challenger M4.5b R2 NB-2: unconditional `.meta_type(struct_type)` such as
        `Scalar[dtype]` is rejected for value parameter `dtype: DType` even when
        symbolic, cleanly selecting the `type: AnyType` overload.
    (2) User-defined `struct Span[T, flag: Bool]` with `flag=False` is NOT
        falsely treated as stdlib immutable `Span` during subscript assignment.
    """
    var pos_nb2 = _check_src(
        (
            "def my_alloc[count: Int, dtype: DType, /, align: Int = 8]() ->"
            " String:\n"
            '    return "wrong"\n'
            "def my_alloc[count: Int, type: AnyType, /, name: String ="
            ' "", align: Int = 8]() -> Int:\n'
            "    return count + align\n"
            "def wrap[count: Int, dtype: DType, align: Int = 8]() -> Int:\n"
            "    return my_alloc[count, Scalar[dtype], align=align]()\n"
        ),
        "m4_5c_2_nb2_symbolic_metatype_vs_val_param.mojo",
    )
    assert_equal(pos_nb2[0], 0)
    assert_equal(pos_nb2[1], 0)

    var pos_user_span_setitem = _check_src(
        (
            "struct Span[T: AnyType, flag: Bool](Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "    def __setitem__(mut self, idx: Int, val: Int):\n"
            "        self.x = idx + val\n"
            "def main():\n"
            "    var s = Span[Int, False](0)\n"
            "    s[0] = 42\n"
        ),
        "m4_5c_2_user_span_setitem_not_std.mojo",
    )
    assert_equal(pos_user_span_setitem[0], 0)
    assert_equal(pos_user_span_setitem[1], 0)


def test_m8_sema_soundness_closure_e2e_unit() raises:
    """M8 Wave 2A: End-to-end Phase 3 soundness checks covering MOCO-4470,
    MOCO-4525 dead-arm skip, MOCO-5244 3-barrier discharge, closure/trait/generic
    TriBool.no and ParamOpCode.select escapes, and multi-inconclusive overload ambiguity.
    """
    # 1. MOCO-4525 dead-arm skip: False and <bad>, True or <bad>, 1 if True else <bad>
    var r_4525_pos = _check_src(
        (
            "def only_int(x: Int) -> Bool: return x > 0\n"
            "def main():\n"
            '    var a = False and only_int("dead")\n'
            '    var b = True or only_int("dead")\n'
            '    var c = 1 if True else only_int("dead")\n'
            '    var d = only_int("dead") if False else 2\n'
            "    _ = a\n"
            "    _ = b\n"
            "    _ = c\n"
            "    _ = d\n"
        ),
        "m8_moco4525_pos.mojo",
    )
    assert_equal(r_4525_pos[0], 0)
    assert_equal(r_4525_pos[1], 0)

    # MOCO-4525 negative: runtime var Bool must still check both ternary arms
    var r_4525_rt_neg = _check_src(
        (
            "def main():\n    var flag = True\n    var x = 1 if flag else"
            ' "bad"\n    _ = x\n'
        ),
        "m8_moco4525_rt_neg.mojo",
    )
    assert_equal(r_4525_rt_neg[0], 1)
    assert_true(
        _has_code(r_4525_rt_neg[2], "incompatible-conditional-branches")
    )

    # 2. MOCO-4470: `raises Never` sets cursor.fn_raises = False
    var r_4470_pos = _check_src(
        (
            "def safe_never() raises Never -> Int:\n"
            "    return 42\n"
            "def main():\n"
            "    var x = safe_never()\n"
            "    _ = x\n"
        ),
        "m8_moco4470_pos.mojo",
    )
    assert_equal(r_4470_pos[0], 0)
    assert_equal(r_4470_pos[1], 0)

    var r_4470_neg = _check_src(
        (
            "def bad_never() raises Never:\n"
            '    raise Error("cannot raise in raises Never")\n'
        ),
        "m8_moco4470_neg.mojo",
    )
    assert_equal(r_4470_neg[0], 1)

    # 3. MOCO-5244: Barrier 1 discharges inside `comptime if`; Barrier 2 rejects undischarged at exit
    var r_5244_pos = _check_src(
        (
            "def needs_pos[N: Int]() where N > 0: pass\n"
            "def ok_guarded[N: Int]():\n"
            "    comptime if N > 0:\n"
            "        needs_pos[N]()\n"
            "def ok_assumed[N: Int]() where N > 0:\n"
            "    needs_pos[N]()\n"
        ),
        "m8_moco5244_pos.mojo",
    )
    assert_equal(r_5244_pos[0], 0)
    assert_equal(r_5244_pos[1], 0)

    var r_5244_neg = _check_src(
        (
            "def needs_pos[N: Int]() where N > 0: pass\n"
            "def bad_unguarded[N: Int]():\n"
            "    needs_pos[N]()\n"
        ),
        "m8_moco5244_neg.mojo",
    )
    assert_equal(r_5244_neg[0], 1)
    assert_true(_has_code(r_5244_neg[2], "where-inconclusive"))

    # 4. Closure/trait bypass closed + TriBool.no rejected inside uninstantiated generic
    var r_cl_bad_sig = _check_src(
        (
            "def wrong_fn(s: String) -> Int: return 0\n"
            "def take_cb(f: Some[def(Int) -> Int]): pass\n"
            "def main():\n"
            "    take_cb(wrong_fn)\n"
        ),
        "m8_closure_bad_sig.mojo",
    )
    assert_equal(r_cl_bad_sig[0], 1)
    assert_true(_has_code(r_cl_bad_sig[2], "trait-not-implemented"))

    var r_cl_ret_bad_sig = _check_src(
        (
            "def wrong_fn(s: String) -> Int: return 0\n"
            "def make_cb() -> Some[def(Int) -> Int]:\n"
            "    return wrong_fn\n"
        ),
        "m8_closure_ret_bad_sig.mojo",
    )
    assert_equal(r_cl_ret_bad_sig[0], 1)
    assert_true(_has_code(r_cl_ret_bad_sig[2], "type-mismatch"))

    var r_cl_non_fn = _check_src(
        "def make_cb() -> Some[def(Int) -> Int]:\n    return 42\n",
        "m8_closure_non_fn.mojo",
    )
    assert_equal(r_cl_non_fn[0], 1)
    assert_true(_has_code(r_cl_non_fn[2], "type-mismatch"))

    var r_cl_ok = _check_src(
        (
            "def good_fn(x: Int) -> Int: return x\n"
            "def take_cb(f: Some[def(Int) -> Int]): pass\n"
            "def make_cb() -> Some[def(Int) -> Int]:\n"
            "    return good_fn\n"
            "def main():\n"
            "    take_cb(good_fn)\n"
            "    _ = make_cb()\n"
        ),
        "m8_closure_ok.mojo",
    )
    assert_equal(r_cl_ok[0], 0)
    assert_equal(r_cl_ok[1], 0)

    var r_fn_to_user_trait = _check_src(
        (
            "trait MySpecial: pass\n"
            "def helper(x: Int) -> Int: return x\n"
            "def take_sp(x: Some[MySpecial]): pass\n"
            "def main():\n"
            "    take_sp(helper)\n"
        ),
        "m8_fn_to_user_trait.mojo",
    )
    assert_equal(r_fn_to_user_trait[0], 1)
    assert_true(_has_code(r_fn_to_user_trait[2], "trait-not-implemented"))

    var r_gen_tribool_no = _check_src(
        (
            "trait MySpecial: pass\n"
            "struct Plain(Copyable, Movable):\n"
            "    def __init__(out self): pass\n"
            "def bad_gen[T: AnyType]() -> Some[MySpecial]:\n"
            "    return Plain()\n"
        ),
        "m8_gen_tribool_no.mojo",
    )
    assert_equal(r_gen_tribool_no[0], 1)
    assert_true(_has_code(r_gen_tribool_no[2], "trait-not-implemented"))

    # Zero-regression checks: 3-clause .mojoc Dict.copy(), generic ImmSpan, __union payload match
    var r_selfhost_reg = _check_src(
        (
            "from std.collections import Dict, ImmSpan, List\n"
            "__union Kind(Copyable, ImplicitlyCopyable, Movable):\n"
            "    case a(Int)\n"
            "    case b(String)\n"
            "def ok_dict_copy(d: Dict[UInt64, Int]) -> Dict[UInt64, Int]:\n"
            "    return d.copy()\n"
            "def ok_generic_immspan[T: AnyType](xs: List[Int]) -> Int:\n"
            "    var sp = ImmSpan(xs)\n"
            "    return len(sp)\n"
            "def ok_union_match(k: Kind) -> Int:\n"
            "    match k:\n"
            "        case .a(n):\n"
            "            return n + 1\n"
            "        case .b(s):\n"
            "            return len(s)\n"
        ),
        "m8_selfhost_reg.mojo",
    )
    assert_equal(r_selfhost_reg[0], 0)
    assert_equal(r_selfhost_reg[1], 0)

    # 5. ParamOpCode.select wildcard closed (non-matching type rejected; proven arm accepted)
    var r_sel_neg = _check_src(
        (
            "def bad_sel[pw: AnyType, da: AnyType](x: da) where da == (String"
            " if pw == Int8 else Int):\n"
            "    var bad: Float64 = x\n"
            "    _ = bad\n"
        ),
        "m8_select_wildcard_neg.mojo",
    )
    assert_equal(r_sel_neg[0], 1)

    var r_sel_pos = _check_src(
        (
            "def ok_sel[pw: AnyType, da: AnyType](x: da) where da == (String"
            " if pw == Int8 else Int) and pw == Int8:\n"
            "    var ok: String = x\n"
            "    _ = ok\n"
        ),
        "m8_select_proven_pos.mojo",
    )
    assert_equal(r_sel_pos[0], 0)
    assert_equal(r_sel_pos[1], 0)

    # 6. Multi-inconclusive overload ties emit ambiguous-overload
    var r_amb_inc = _check_src(
        (
            "def amb[N: Int]() -> Int where N > 0: return 1\n"
            "def amb[N: Int]() -> Int where N < 10: return 2\n"
            "def caller[N: Int]():\n"
            "    _ = amb[N]()\n"
        ),
        "m8_ambiguous_inconclusive.mojo",
    )
    assert_equal(r_amb_inc[0], 1)
    assert_true(_has_code(r_amb_inc[2], "ambiguous-overload"))


def test_m9_w3_partially_untyped_lambdas() raises:
    """M9 Wave 3: Partially untyped lambdas (`partially-untyped-lambda.md`):
    paren-less/mixed typed+untyped args, omitted return/effects, overload
    probing, generic param deduction, `PassingKind.implicit` skip, comptime
    parameter lambdas, self-referential untyped param ban, unguided untyped
    arg/param errors, capture-list vs `thin` rejection, and unguided borrowed
    non-`ImplicitlyCopyable` rvalue decay error.
    """
    # Positive suite: all supported contextual & unguided partial lambda forms
    var pos_src = String(
        "def apply_int(f: def(Int) -> Int, x: Int) -> Int:\n    return"
        " f(x)\ndef apply_some(f: Some[def(Int) -> Int], x: Int) -> Int:\n   "
        " return f(x)\ndef pick_ov(f: def(Int, Int) -> Int) -> Int:\n    return"
        " f(1, 2)\ndef pick_ov(f: def(String, Int) -> Int) -> Int:\n    return"
        " f('a', 2)\ndef take_pair[T: Copyable](f: Some[def(T, T) -> T], a: T,"
        " b: T) -> T:\n    return f(a, b)\ndef apply_raises(f: Some[def(Int)"
        " raises -> Int], x: Int) raises -> Int:\n    return f(x)\ndef"
        " apply_ct[T: Copyable, //, f: def(T) thin -> Int](x: T) -> Int:\n   "
        " return f(x)\ndef may_raise(x: Int) raises -> Int:\n    if x < 0:\n   "
        "     raise Error('neg')\n    return x\ndef test_all() raises:\n    var"
        " a: Int = apply_int(lambda x: x + 1, 10)\n    var b: Int ="
        " apply_some(lambda x: x * 2, a)\n    var c: Int = pick_ov(lambda (x:"
        " Int, y): x + y)\n    var d: Int = take_pair(lambda (x: Int, y): x +"
        " y, b, c)\n    var e: Int = apply_raises(lambda x: may_raise(x), d)\n "
        "   var g: Int = apply_ct[lambda (v: Int) -> Int: v + 1](e)\n    var xs"
        " = List[Int](length=3, fill_with=lambda i: i + g)\n    var arr ="
        " Array[Int, 2](fill_with=lambda i: i + 1)\n    var unguided_ok ="
        " lambda (x: Int): x + 1\n    _ = unguided_ok(arr[0] + len(xs))\n"
    )
    var r_pos = _check_src(pos_src, "m9_w3_partial_lambda_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: self-referential untyped parameter (`E-LAMBDA-SELF-REF-UNTYPED`)
    var r_selfref = _check_src(
        (
            "def take_gen(f: Some[def[T: Copyable](x: T) -> T]):\n"
            "    _ = f\n"
            "def bad():\n"
            "    take_gen(lambda [T](x: T): x)\n"
        ),
        "m9_w3_lambda_selfref.mojo",
    )
    assert_equal(r_selfref[0], 1)
    assert_true(_has_code(r_selfref[2], "E-LAMBDA-SELF-REF-UNTYPED"))

    # Negative 2: unguided untyped argument (`E-LAMBDA-UNTYPED-NO-CTX`)
    var r_noctx_arg = _check_src(
        "def bad():\n    var f = lambda x: x + 1\n    _ = f\n",
        "m9_w3_lambda_noctx_arg.mojo",
    )
    assert_equal(r_noctx_arg[0], 1)
    assert_true(_has_code(r_noctx_arg[2], "E-LAMBDA-UNTYPED-NO-CTX"))

    # Negative 3: unguided untyped parameter (`E-LAMBDA-UNTYPED-NO-CTX`)
    var r_noctx_param = _check_src(
        "def bad():\n    var f = lambda [i](): i\n    _ = f\n",
        "m9_w3_lambda_noctx_param.mojo",
    )
    assert_equal(r_noctx_param[0], 1)
    assert_true(_has_code(r_noctx_param[2], "E-LAMBDA-UNTYPED-NO-CTX"))

    # Negative 4: ambiguous overload when untyped lambda matches two candidates
    var r_amb = _check_src(
        (
            "def amb(f: def(Int, Int) -> Int) -> Int:\n"
            "    return f(1, 2)\n"
            "def amb(f: def(Float64, Float64) -> Float64) -> Float64:\n"
            "    return f(1.0, 2.0)\n"
            "def bad():\n"
            "    _ = amb(lambda (x, y): x)\n"
        ),
        "m9_w3_lambda_ambig.mojo",
    )
    assert_equal(r_amb[0], 1)
    assert_true(_has_code(r_amb[2], "ambiguous-overload"))

    # Negative 5: capture-list lambda rejected for `thin` function pointer
    var r_thin = _check_src(
        (
            "def take_thin(f: def(Int) thin -> Int) -> Int:\n"
            "    return f(1)\n"
            "def bad():\n"
            "    var k = 5\n"
            "    _ = take_thin(lambda (x) {ref}: x + k)\n"
        ),
        "m9_w3_lambda_thin_cap.mojo",
    )
    assert_equal(r_thin[0], 1)

    # Negative 6: unguided borrowed non-ImplicitlyCopyable rvalue decay
    var r_nc = _check_src(
        (
            "struct NoCopy(Movable):\n"
            "    var v: Int\n"
            "    def __init__(out self, v: Int):\n"
            "        self.v = v\n"
            "def bad():\n"
            "    var f = lambda (x: NoCopy): x\n"
            "    _ = f\n"
        ),
        "m9_w3_lambda_nocopy_ret.mojo",
    )
    assert_equal(r_nc[0], 1)
    assert_true(_has_code(r_nc[2], "E-NON-IMPLICITLY-COPYABLE"))


def test_m9_w3_heterogeneous_typed_except_and_gh7819() raises:
    """M9 Wave 3: Heterogeneous typed `except` (`typed-raises-heterogenous.md`)
    and `#7819` exact error preservation across `finally` & bare `raise`:
    ordered `TryRaiseSet` subtraction, exact & 1-hop `@implicit` catch,
    `W-UNREACHABLE-EXCEPT`, `E-TRY-ERROR-UNIFY`, `E-UNHANDLED-RAISES`, and
    `#7819` `finally` / bare `raise` preservation.
    """
    var err_defs = String(
        "struct ErrA(Copyable, Movable):\n"
        "    var code: Int\n"
        "    def __init__(out self, code: Int):\n"
        "        self.code = code\n"
        "struct ErrB(Copyable, Movable):\n"
        "    var msg: Int\n"
        "    def __init__(out self, msg: Int):\n"
        "        self.msg = msg\n"
        "struct ErrSuper(Copyable, Movable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    @implicit\n"
        "    def __init__(out self, e: ErrA):\n"
        "        self.v = e.code\n"
        "def raise_a() raises ErrA:\n"
        "    raise ErrA(1)\n"
        "def raise_b() raises ErrB:\n"
        "    raise ErrB(2)\n"
    )

    # Positive 1: ordered subtraction, 1-hop @implicit catch, trailing catch-all
    # after subtraction, escaping remainder into `raises ErrB` & outer `try`,
    # and `#7819` `finally` + bare `raise` exact type preservation.
    var pos_src = err_defs + String(
        "def ordered_both() -> Int:\n"
        "    try:\n"
        "        raise_a()\n"
        "        raise_b()\n"
        "    except ErrA as a:\n"
        "        return a.code\n"
        "    except ErrB as b:\n"
        "        return b.msg\n"
        "    return 0\n"
        "def implicit_catch() -> Int:\n"
        "    try:\n"
        "        raise_a()\n"
        "    except ErrSuper as s:\n"
        "        return s.v\n"
        "    return 0\n"
        "def subtract_then_catchall() -> Int:\n"
        "    try:\n"
        "        raise_a()\n"
        "        raise_b()\n"
        "    except ErrA as a:\n"
        "        return a.code\n"
        "    except as b:\n"
        "        return b.msg\n"
        "    return 0\n"
        "def escape_to_fn() raises ErrB:\n"
        "    try:\n"
        "        raise_a()\n"
        "        raise_b()\n"
        "    except ErrA:\n"
        "        pass\n"
        "def escape_to_outer_try():\n"
        "    try:\n"
        "        try:\n"
        "            raise_a()\n"
        "            raise_b()\n"
        "        except ErrA:\n"
        "            pass\n"
        "    except ErrB as b:\n"
        "        _ = b.msg\n"
        "def gh7819_finally_preserves_types():\n"
        "    var x = 0\n"
        "    try:\n"
        "        try:\n"
        "            raise_a()\n"
        "            raise_b()\n"
        "        finally:\n"
        "            x = 1\n"
        "    except ErrA as a:\n"
        "        _ = a.code + x\n"
        "    except ErrB as b:\n"
        "        _ = b.msg + x\n"
        "def gh7819_bare_reraise_ok() raises ErrA:\n"
        "    try:\n"
        "        raise_a()\n"
        "    except ErrA:\n"
        "        raise\n"
    )
    var r_pos = _check_src(pos_src, "m9_w3_except_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)
    assert_false(_has_code(r_pos[2], "W-UNREACHABLE-EXCEPT"))

    # Negative/Warning 1: `W-UNREACHABLE-EXCEPT` on non-matching & shadowed clauses
    var r_unreach = _check_src(
        err_defs
        + String(
            "def warn_unreach():\n"
            "    try:\n"
            "        raise_a()\n"
            "    except ErrA:\n"
            "        pass\n"
            "    except ErrB:\n"
            "        pass\n"
        ),
        "m9_w3_except_unreach.mojo",
    )
    assert_equal(r_unreach[0], 0)
    assert_true(_has_code(r_unreach[2], "W-UNREACHABLE-EXCEPT"))

    # Negative 2: `E-TRY-ERROR-UNIFY` on incompatible catch-all merge
    var r_unify = _check_src(
        err_defs
        + String(
            "def bad_unify():\n"
            "    try:\n"
            "        raise_a()\n"
            "        raise_b()\n"
            "    except as e:\n"
            "        _ = e\n"
        ),
        "m9_w3_except_unify.mojo",
    )
    assert_equal(r_unify[0], 1)
    assert_true(_has_code(r_unify[2], "E-TRY-ERROR-UNIFY"))

    # Negative 3: `E-UNHANDLED-RAISES` on escaping remainder in non-raising fn
    var r_unhandled = _check_src(
        err_defs
        + String(
            "def bad_unhandled():\n"
            "    try:\n"
            "        raise_a()\n"
            "        raise_b()\n"
            "    except ErrA:\n"
            "        pass\n"
        ),
        "m9_w3_except_unhandled.mojo",
    )
    assert_equal(r_unhandled[0], 1)
    assert_true(_has_code(r_unhandled[2], "E-UNHANDLED-RAISES"))

    # Negative 4: `#7819` bare `raise` inside `except ErrA:` incompatible with `raises ErrB`
    var r_bare_bad = _check_src(
        err_defs
        + String(
            "def bad_bare_reraise() raises ErrB:\n"
            "    try:\n"
            "        raise_a()\n"
            "    except ErrA:\n"
            "        raise\n"
        ),
        "m9_w3_except_bare_bad.mojo",
    )
    assert_equal(r_bare_bad[0], 1)
    assert_true(_has_code(r_bare_bad[2], "E-UNHANDLED-RAISES"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m4c_infer", filter)
    runner.run(
        "test_contextual_member_guided_and_errors",
        test_contextual_member_guided_and_errors,
    )
    runner.run(
        "test_initializer_uvalue_guided_and_unguided",
        test_initializer_uvalue_guided_and_unguided,
    )
    runner.run(
        "test_if_expr_common_type_and_incompatible_branches",
        test_if_expr_common_type_and_incompatible_branches,
    )
    runner.run(
        "test_strict_tuples_and_destructuring_traps",
        test_strict_tuples_and_destructuring_traps,
    )
    runner.run(
        "test_literal_barriers_and_metatype_barrier",
        test_literal_barriers_and_metatype_barrier,
    )
    runner.run(
        "test_nested_def_captures_and_thin_closures",
        test_nested_def_captures_and_thin_closures,
    )
    runner.run(
        "test_ctorbox_specialization_and_unannotated_vars",
        test_ctorbox_specialization_and_unannotated_vars,
    )
    runner.run(
        "test_origins_pointer_span_ref_projection_and_immutability",
        test_origins_pointer_span_ref_projection_and_immutability,
    )
    runner.run(
        "test_outer2_partial_member_alias_and_witness_mismatch",
        test_outer2_partial_member_alias_and_witness_mismatch,
    )
    runner.run(
        "test_async_coroutine_taskgroup_and_run_coro",
        test_async_coroutine_taskgroup_and_run_coro,
    )
    runner.run(
        "test_r3_uvalue_attr_coercion_and_unknown_type_args",
        test_r3_uvalue_attr_coercion_and_unknown_type_args,
    )
    runner.run(
        "test_r3_non_iterable_non_ctx_non_callable_and_ambig",
        test_r3_non_iterable_non_ctx_non_callable_and_ambig,
    )
    runner.run(
        "test_r3_contextual_dot_member_non_ic_and_comptime_unknown",
        test_r3_contextual_dot_member_non_ic_and_comptime_unknown,
    )
    runner.run(
        "test_r3_abi_c_imm_to_mutspan_and_variadic_tuple",
        test_r3_abi_c_imm_to_mutspan_and_variadic_tuple,
    )
    runner.run(
        "test_r4_gap1_invalid_binops_cmps_unary_and_subscripts",
        test_r4_gap1_invalid_binops_cmps_unary_and_subscripts,
    )
    runner.run(
        "test_r4_gap2_unknown_types_origins_traits_in_decls",
        test_r4_gap2_unknown_types_origins_traits_in_decls,
    )
    runner.run(
        "test_r4_gap3_fn_to_non_fn_and_mut_convention_coercion",
        test_r4_gap3_fn_to_non_fn_and_mut_convention_coercion,
    )
    runner.run(
        "test_r4_gap4_and_gap5_contextual_dot_and_where_ambiguity",
        test_r4_gap4_and_gap5_contextual_dot_and_where_ambiguity,
    )
    runner.run(
        "test_r4_gap6_moco4627_and_gap7_cond_implicitly_copyable",
        test_r4_gap6_moco4627_and_gap7_cond_implicitly_copyable,
    )
    runner.run(
        "test_r5_gap1_generic_trait_bounds", test_r5_gap1_generic_trait_bounds
    )
    runner.run(
        "test_r5_gap2_augmented_assignments", test_r5_gap2_augmented_assignments
    )
    runner.run(
        "test_r5_gap3_trait_conformance_verification",
        test_r5_gap3_trait_conformance_verification,
    )
    runner.run(
        "test_r5_gap4_parameterized_member_alias",
        test_r5_gap4_parameterized_member_alias,
    )
    runner.run(
        "test_r5_gap5_bool_condition_contexts",
        test_r5_gap5_bool_condition_contexts,
    )
    runner.run(
        "test_r5_gap6_optional_variant_fn_coercion_and_read_to_var",
        test_r5_gap6_optional_variant_fn_coercion_and_read_to_var,
    )
    runner.run(
        "test_r5_gap7_fn_ref_origin_ops_unary_tuple_and_cond_eq",
        test_r5_gap7_fn_ref_origin_ops_unary_tuple_and_cond_eq,
    )
    runner.run(
        "test_r5_gap8_where_conforms_to_and_gap9_comptime_moco4627",
        test_r5_gap8_where_conforms_to_and_gap9_comptime_moco4627,
    )
    runner.run(
        "test_r6_gap1_trait_self_conformance",
        test_r6_gap1_trait_self_conformance,
    )
    runner.run(
        "test_r6_gap2_deep_dag_bound_no_depth_cutoff",
        test_r6_gap2_deep_dag_bound_no_depth_cutoff,
    )
    runner.run(
        "test_r6_gap3_generic_bound_and_val_type_param_bypasses",
        test_r6_gap3_generic_bound_and_val_type_param_bypasses,
    )
    runner.run(
        "test_r6_gap4_assoc_comptime_and_mixed_docstring_trait_overloads",
        test_r6_gap4_assoc_comptime_and_mixed_docstring_trait_overloads,
    )
    runner.run(
        "test_r6_gap5_bool_cond_variant_call_and_optional_fn_conv",
        test_r6_gap5_bool_cond_variant_call_and_optional_fn_conv,
    )
    runner.run(
        "test_r6_gap6_typed_comptime_decls_and_dict_lit_mismatches",
        test_r6_gap6_typed_comptime_decls_and_dict_lit_mismatches,
    )
    runner.run(
        "test_r6_gap7_trait_comp_float_tuple_oob_and_simd_bitwise",
        test_r6_gap7_trait_comp_float_tuple_oob_and_simd_bitwise,
    )
    runner.run(
        "test_r7_gap1_trait_self_fn_default_and_generic_struct",
        test_r7_gap1_trait_self_fn_default_and_generic_struct,
    )
    runner.run(
        "test_r7_gap2_tier2_container_tuple_and_rigid_param_if",
        test_r7_gap2_tier2_container_tuple_and_rigid_param_if,
    )
    runner.run(
        "test_r7_gap3_value_params_literal_exemption_and_nested_bounds",
        test_r7_gap3_value_params_literal_exemption_and_nested_bounds,
    )
    runner.run(
        "test_r7_gap4_assoc_comptime_simd_dtype_and_kind",
        test_r7_gap4_assoc_comptime_simd_dtype_and_kind,
    )
    runner.run(
        "test_r7_gap5_call_site_init_lits_and_typed_comptime_kind",
        test_r7_gap5_call_site_init_lits_and_typed_comptime_kind,
    )
    runner.run(
        "test_r7_gap6_non_aug_simd_bitwise_and_bool_indexer",
        test_r7_gap6_non_aug_simd_bitwise_and_bool_indexer,
    )
    runner.run(
        "test_r8_poisoned_leaf_diamond_alias_dag_511",
        test_r8_poisoned_leaf_diamond_alias_dag_511,
    )
    runner.run(
        "test_r8_gap1_inherited_trait_default_self_and_generic_struct",
        test_r8_gap1_inherited_trait_default_self_and_generic_struct,
    )
    runner.run(
        "test_r8_gap2_string_param_struct_canonicalization",
        test_r8_gap2_string_param_struct_canonicalization,
    )
    runner.run(
        "test_r8_gap3_holder26b_typed_comptime_elem_where",
        test_r8_gap3_holder26b_typed_comptime_elem_where,
    )
    runner.run(
        "test_r8_gap4_mojoc_dict_set_keyelement_bounds",
        test_r8_gap4_mojoc_dict_set_keyelement_bounds,
    )
    runner.run(
        "test_r8_gap5_rigid_val_ternary_comptime_lits_and_assoc_alias",
        test_r8_gap5_rigid_val_ternary_comptime_lits_and_assoc_alias,
    )
    runner.run(
        "test_r9_gap1_poisoned_leaf_diamond_alias_dag_all_variants",
        test_r9_gap1_poisoned_leaf_diamond_alias_dag_all_variants,
    )
    runner.run(
        "test_r9_gap2_variadic_tuple_box_self_witness",
        test_r9_gap2_variadic_tuple_box_self_witness,
    )
    runner.run(
        "test_r9_gap3_default_string_param_values",
        test_r9_gap3_default_string_param_values,
    )
    runner.run(
        "test_r9_gap4_compound_where_and_value_alias_self",
        test_r9_gap4_compound_where_and_value_alias_self,
    )
    runner.run(
        "test_r9_gap5_five_targeted_m4_negatives",
        test_r9_gap5_five_targeted_m4_negatives,
    )
    runner.run(
        "test_r10_b1_decoded_mojoc_trait_hierarchy_and_subtrait_aliases",
        test_r10_b1_decoded_mojoc_trait_hierarchy_and_subtrait_aliases,
    )
    runner.run(
        "test_r10_b2_method_where_conforms_to_enclosing_struct_param",
        test_r10_b2_method_where_conforms_to_enclosing_struct_param,
    )
    runner.run(
        "test_r10_b3_where_reassoc_commute_and_3way_chained_cmp",
        test_r10_b3_where_reassoc_commute_and_3way_chained_cmp,
    )
    runner.run(
        "test_r10_b4_witness_tuple_nested_self_default_str_alias_and_generic_other",
        test_r10_b4_witness_tuple_nested_self_default_str_alias_and_generic_other,
    )
    runner.run(
        "test_r10_polish_raises_dedup_and_raising_fn_leaf_dag",
        test_r10_polish_raises_dedup_and_raising_fn_leaf_dag,
    )
    runner.run(
        "test_r11_gap1_nominal_struct_and_extension_subtrait_aliases",
        test_r11_gap1_nominal_struct_and_extension_subtrait_aliases,
    )
    runner.run(
        "test_r11_gap2_trait_assoc_type_in_containers",
        test_r11_gap2_trait_assoc_type_in_containers,
    )
    runner.run(
        "test_r11_gap3_bit_not_and_struct_chained_where",
        test_r11_gap3_bit_not_and_struct_chained_where,
    )
    runner.run(
        "test_r11_gap4_struct_scoped_and_computed_string_defaults",
        test_r11_gap4_struct_scoped_and_computed_string_defaults,
    )
    runner.run(
        "test_r12_gap1_cross_module_trait_assoc_types",
        test_r12_gap1_cross_module_trait_assoc_types,
    )
    runner.run(
        "test_r12_gap2_named_out_trait_assoc_tuple",
        test_r12_gap2_named_out_trait_assoc_tuple,
    )
    runner.run(
        "test_r12_gap3_variadic_containers_trait_assoc_types",
        test_r12_gap3_variadic_containers_trait_assoc_types,
    )
    runner.run(
        "test_r12_gap4_param_struct_aliases_and_bool_bitnot",
        test_r12_gap4_param_struct_aliases_and_bool_bitnot,
    )
    runner.run(
        "test_r14_gap1_post_subst_symbolic_struct_extract_named",
        test_r14_gap1_post_subst_symbolic_struct_extract_named,
    )
    runner.run(
        "test_r14_gap2_mojoc_generic_ctor_variant_and_implicit",
        test_r14_gap2_mojoc_generic_ctor_variant_and_implicit,
    )
    runner.run(
        "test_r14_gap3_param_struct_type_aliases",
        test_r14_gap3_param_struct_type_aliases,
    )
    runner.run(
        "test_r15_nested_struct_type_alias_projections",
        test_r15_nested_struct_type_alias_projections,
    )
    runner.run(
        "test_r15_composite_dag_alias_resolution_and_fn_type_defaults",
        test_r15_composite_dag_alias_resolution_and_fn_type_defaults,
    )
    runner.run(
        "test_r15_variadic_struct_param_list_alignment",
        test_r15_variadic_struct_param_list_alignment,
    )
    runner.run(
        "test_r15_generic_free_fn_container_type_projections",
        test_r15_generic_free_fn_container_type_projections,
    )
    runner.run(
        "test_r15_mojoc_comptime_asserts_ref_mut_budget_and_non_sfinae",
        test_r15_mojoc_comptime_asserts_ref_mut_budget_and_non_sfinae,
    )
    runner.run(
        "test_r16_gap1_where_overload_imp_assert_replay",
        test_r16_gap1_where_overload_imp_assert_replay,
    )
    runner.run(
        "test_r16_gap2_default_param_free_fn_deferred_revalidation",
        test_r16_gap2_default_param_free_fn_deferred_revalidation,
    )
    runner.run(
        "test_r17_gap1_same_target_variant_where_and_param_list_eq",
        test_r17_gap1_same_target_variant_where_and_param_list_eq,
    )
    runner.run(
        "test_r17_gap2_order_independent_variant_op_subscript_ambiguity",
        test_r17_gap2_order_independent_variant_op_subscript_ambiguity,
    )
    runner.run(
        "test_m4_gate_r2_gap1_outer2_partial_member_alias",
        test_m4_gate_r2_gap1_outer2_partial_member_alias,
    )
    runner.run(
        "test_m4_gate_r2_gap2_moco4470_raises_never_and_none_fn_arg",
        test_m4_gate_r2_gap2_moco4470_raises_never_and_none_fn_arg,
    )
    runner.run(
        "test_m4_gate_r2_gap3_paramlist_and_typelist_of",
        test_m4_gate_r2_gap3_paramlist_and_typelist_of,
    )
    runner.run(
        "test_m4_gate_r2_gap4_span_and_pointer_element_mismatch",
        test_m4_gate_r2_gap4_span_and_pointer_element_mismatch,
    )
    runner.run(
        "test_m4_gate_r2_gap5_moco4635_tuple_splat_map",
        test_m4_gate_r2_gap5_moco4635_tuple_splat_map,
    )
    runner.run(
        "test_m4_gate_r2_gap6_moco5418_variadic_fn_param",
        test_m4_gate_r2_gap6_moco5418_variadic_fn_param,
    )
    runner.run(
        "test_m4_gate_r2_gap7_moco3300_dependent_comptime_param_check",
        test_m4_gate_r2_gap7_moco3300_dependent_comptime_param_check,
    )
    runner.run(
        "test_m4_gate_r3_item1_no_hardcoded_origin_bypass",
        test_m4_gate_r3_item1_no_hardcoded_origin_bypass,
    )
    runner.run(
        "test_m4_gate_r3_item2_unbound_outer_param_in_member_alias",
        test_m4_gate_r3_item2_unbound_outer_param_in_member_alias,
    )
    runner.run(
        "test_m4_gate_r3_item3_paramlist_typelist_of_validation",
        test_m4_gate_r3_item3_paramlist_typelist_of_validation,
    )
    runner.run(
        "test_m4_gate_r3_item4_imm_to_mut_span_and_ptr_rejection",
        test_m4_gate_r3_item4_imm_to_mut_span_and_ptr_rejection,
    )
    runner.run(
        "test_m4_gate_r3_item5_partial_member_alias_fn_param_calls",
        test_m4_gate_r3_item5_partial_member_alias_fn_param_calls,
    )
    runner.run(
        "test_m4_gate_r4_gap1_nonetype_std_decl_guard_fn_vars",
        test_m4_gate_r4_gap1_nonetype_std_decl_guard_fn_vars,
    )
    runner.run(
        "test_m4_gate_r4_gap2_explicit_member_alias_fn_param_and_return",
        test_m4_gate_r4_gap2_explicit_member_alias_fn_param_and_return,
    )
    runner.run(
        "test_m4_gate_r4_gap3_variadic_of_validation_holes",
        test_m4_gate_r4_gap3_variadic_of_validation_holes,
    )
    runner.run(
        "test_m4_gate_r4_gap4_unbound_outer_param_struct_fields_and_fn_sigs",
        test_m4_gate_r4_gap4_unbound_outer_param_struct_fields_and_fn_sigs,
    )
    runner.run(
        "test_m4_5a_r2_stale_erroneous_epoch_invalidation",
        test_m4_5a_r2_stale_erroneous_epoch_invalidation,
    )
    runner.run(
        "test_m4_5a_r2_closure_trait_intersection_params_in_args",
        test_m4_5a_r2_closure_trait_intersection_params_in_args,
    )
    runner.run(
        "test_m4_5a_r2_struct_val_deferred_type_empty_list",
        test_m4_5a_r2_struct_val_deferred_type_empty_list,
    )
    runner.run(
        "test_m4_5a_r2_verified_bounds_types_no_symbolic_fn_poisoning",
        test_m4_5a_r2_verified_bounds_types_no_symbolic_fn_poisoning,
    )
    runner.run(
        "test_m4_5a_r3_binder_non_descent_no_ambiguous_len_or_false_neg",
        test_m4_5a_r3_binder_non_descent_no_ambiguous_len_or_false_neg,
    )
    runner.run(
        "test_m4_5a_r3_decoupled_bounds_cache_non_poisoning_and_ground_hit",
        test_m4_5a_r3_decoupled_bounds_cache_non_poisoning_and_ground_hit,
    )
    runner.run(
        "test_m4_5a_r2_gen_body_subst_value_param_depth_shift",
        test_m4_5a_r2_gen_body_subst_value_param_depth_shift,
    )
    runner.run(
        "test_m4_5b_c1_user_span_ternary_rejected",
        test_m4_5b_c1_user_span_ternary_rejected,
    )
    runner.run(
        "test_m4_5b_c1_mojoc_assert_defines_forwarding_and_cache",
        test_m4_5b_c1_mojoc_assert_defines_forwarding_and_cache,
    )
    runner.run(
        "test_m4_5b_c2_phase2_boundary_normalization_abi_thin_out_self_assoc",
        test_m4_5b_c2_phase2_boundary_normalization_abi_thin_out_self_assoc,
    )
    runner.run(
        "test_m4_5b_c2_unified_resolver_simd_trait_self_and_span_origin",
        test_m4_5b_c2_unified_resolver_simd_trait_self_and_span_origin,
    )
    runner.run(
        "test_m4_5b_r2_gap1_read_vs_ref_overload_disambiguation",
        test_m4_5b_r2_gap1_read_vs_ref_overload_disambiguation,
    )
    runner.run(
        "test_m4_5b_r2_gap2_concrete_int_vs_some_indexer_and_subscript",
        test_m4_5b_r2_gap2_concrete_int_vs_some_indexer_and_subscript,
    )
    runner.run(
        "test_m4_5b_r2_gap3_where_iter_var_vs_ref_and_span_list_for_loop",
        test_m4_5b_r2_gap3_where_iter_var_vs_ref_and_span_list_for_loop,
    )
    runner.run(
        "test_m4_5b_r2_gap4_variadic_trait_bounds_and_list_ctor_mismatch",
        test_m4_5b_r2_gap4_variadic_trait_bounds_and_list_ctor_mismatch,
    )
    runner.run(
        "test_m4_5c_2_hygiene_gates_and_nb2", test_m4_5c_2_hygiene_gates_and_nb2
    )
    runner.run(
        "test_m8_sema_soundness_closure_e2e_unit",
        test_m8_sema_soundness_closure_e2e_unit,
    )
    runner.run(
        "test_m9_w3_partially_untyped_lambdas",
        test_m9_w3_partially_untyped_lambdas,
    )
    runner.run(
        "test_m9_w3_heterogeneous_typed_except_and_gh7819",
        test_m9_w3_heterogeneous_typed_except_and_gh7819,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
