"""Comprehensive unit tests for Milestone M5c Part 2:
Sum types (`sum_types.mojo`: `__enum` & `__union` syntax/payload/trait rules)
and `MatchCoveringSpace` (`match_space.mojo`: `Bool`, closed `__enum`/`__union`,
`_enum_is_exhaustive`, `Optional[T]`, `EnumLike`, `Tuple` products capped at
`1024`, `LiteralSet`, guards, OR-patterns, `W-UNREACHABLE-MATCH-ARM`,
`W-NON-EXHAUSTIVE-MATCH`, and CFG `E-MISSING-RETURN` / `E-UNINIT-READ` synergy).
"""

from std.collections import List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckResult, CheckerConfig, CheckerDriver


def _check_res(src: String, name: String = "m5c_sum_test.mojo") -> CheckResult:
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    return CheckerDriver.check_files(cfg, paths^, srcs^)


def _has_code(res: CheckResult, code: String) -> Bool:
    for i in range(len(res.diag.records)):
        if res.diag.records[i].code == code:
            return True
    return False


def _has_msg_substr(res: CheckResult, sub: String) -> Bool:
    for i in range(len(res.diag.records)):
        if sub in res.diag.records[i].message:
            return True
    return False


def test_m5c_enum_validation_and_synthesized_eq() raises:
    """`__enum` implicit `Equatable`, `E-ENUM-CASE-PAYLOAD`, duplicates, stored `var`, `@fieldwise_init`.
    """
    var ok_enum = String(
        "enum Dir:\n"
        "    case North\n"
        "    case South\n"
        "    case East\n"
        "    case West\n\n"
        "def main():\n"
        "    var a = Dir.North\n"
        "    var b = Dir.South\n"
        "    _ = a == b\n"
        "    _ = a != b\n"
    )
    var r_ok = _check_res(ok_enum, "m5c_enum_ok.mojo")
    assert_equal(r_ok.error_count, 0)
    assert_equal(r_ok.warning_count, 0)

    var payload_err = String("__enum BadEnum:\n    case A(Int)\n    case B\n")
    var r_pe = _check_res(payload_err, "m5c_enum_payload.mojo")
    assert_true(r_pe.error_count >= 1)
    assert_true(_has_code(r_pe, "E-ENUM-CASE-PAYLOAD"))
    assert_true(_has_msg_substr(r_pe, "declare 'BadEnum' with 'union'"))

    var empty_parens_err = String("__enum BadEmpty:\n    case A()\n")
    var r_ep = _check_res(empty_parens_err, "m5c_enum_empty_parens.mojo")
    assert_true(r_ep.error_count >= 1)
    assert_true(_has_code(r_ep, "E-ENUM-CASE-PAYLOAD"))

    var dup_and_var = String(
        "@fieldwise_init\n"
        "__enum BadMisc:\n"
        "    var x: Int\n"
        "    case A\n"
        "    case A\n"
    )
    var r_dm = _check_res(dup_and_var, "m5c_enum_misc.mojo")
    assert_true(r_dm.error_count >= 3)


def test_m5c_union_validation_and_payload_traits() raises:
    """`__union` 0-arg & multi-payload cases, `E-UNION-CASE-PARENS`, `E-UNION-NON-MOVABLE`, trait checks.
    """
    var ok_union = String(
        "union Val:\n"
        "    case Empty()\n"
        "    case Num(Int)\n"
        "    case Pair(Int, String)\n\n"
        "def eval_val(var v: Val) -> Int:\n"
        "    match v^:\n"
        "        case .Empty():\n"
        "            return 0\n"
        "        case .Num(n):\n"
        "            return n\n"
        "        case .Pair(a, var s):\n"
        "            return a + len(s)\n\n"
        "def main():\n"
        "    _ = eval_val(Val.Empty())\n"
        "    _ = eval_val(Val.Num(42))\n"
        "    _ = eval_val(Val.Pair(1, 'hi'))\n"
    )
    var r_ok = _check_res(ok_union, "m5c_union_ok.mojo")
    assert_equal(r_ok.error_count, 0)
    assert_equal(r_ok.warning_count, 0)

    var bare_err = String(
        "__union BadBare:\n    case Empty\n    case Num(Int)\n"
    )
    var r_be = _check_res(bare_err, "m5c_union_bare.mojo")
    assert_true(r_be.error_count >= 1)
    assert_true(_has_code(r_be, "E-UNION-CASE-PARENS"))

    var non_mov = String(
        "struct Pinned(not Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "__union BadMov:\n"
        "    case X(Pinned)\n"
    )
    var r_nm = _check_res(non_mov, "m5c_union_non_mov.mojo")
    assert_true(r_nm.error_count >= 1)
    assert_true(_has_code(r_nm, "E-UNION-NON-MOVABLE"))
    assert_true(_has_msg_substr(r_nm, "non-'Movable' payload type 'Pinned'"))

    var non_copy = String(
        "struct MoveOnly(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "__union BadCopy(Copyable):\n"
        "    case M(MoveOnly)\n"
    )
    var r_nc = _check_res(non_copy, "m5c_union_non_copy.mojo")
    assert_true(r_nc.error_count >= 1)
    assert_true(_has_msg_substr(r_nc, "non-'Copyable' payload type 'MoveOnly'"))

    var non_deinit = String(
        "struct Lin(not Deinitable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "__union BadDeinit:\n"
        "    case L(Lin)\n"
    )
    var r_nd = _check_res(non_deinit, "m5c_union_non_deinit.mojo")
    assert_true(r_nd.error_count >= 1)
    assert_true(_has_msg_substr(r_nd, "non-'Deinitable' payload type 'Lin'"))

    var non_trp = String(
        "__union BadTrp(TrivialRegisterPassable):\n    case S(String)\n"
    )
    var r_nt = _check_res(non_trp, "m5c_union_non_trp.mojo")
    assert_true(r_nt.error_count >= 1)
    assert_true(
        _has_msg_substr(r_nt, "non-'TrivialRegisterPassable' payload type")
    )

    var rec_and_misc = String(
        "@fieldwise_init\n"
        "__union BadRec:\n"
        "    var f: Int\n"
        "    case SelfRef(BadRec)\n"
        "    case __init__()\n"
        "    case Dup()\n"
        "    case Dup()\n"
    )
    var r_rm = _check_res(rec_and_misc, "m5c_union_rec_misc.mojo")
    assert_true(r_rm.error_count >= 4)


def test_m5c_match_space_bool_enum_optional_and_open_enum() raises:
    """`MatchCoveringSpace` for `Bool`, closed `__enum`, `_enum_is_exhaustive = False`, `Optional[Bool]`.
    """
    var exh_ok = String(
        "enum Color:\n"
        "    case R\n"
        "    case G\n"
        "    case B\n\n"
        "def from_bool(b: Bool) -> Int:\n"
        "    match b:\n"
        "        case True:\n"
        "            return 1\n"
        "        case False:\n"
        "            return 0\n\n"
        "def from_color(c: Color) -> Int:\n"
        "    match c:\n"
        "        case .R:\n"
        "            return 1\n"
        "        case .G:\n"
        "            return 2\n"
        "        case .B:\n"
        "            return 3\n\n"
        "def from_opt_bool(ob: Optional[Bool]) -> Int:\n"
        "    match ob:\n"
        "        case .None:\n"
        "            return 0\n"
        "        case .Some(True):\n"
        "            return 1\n"
        "        case .Some(False):\n"
        "            return 2\n"
    )
    var r_ok = _check_res(exh_ok, "m5c_match_exh_ok.mojo")
    assert_equal(r_ok.error_count, 0)
    assert_equal(r_ok.warning_count, 0)

    # Missing cases on Bool, Color, Optional[Bool], and `_enum_is_exhaustive = False`
    var non_exh = String(
        "enum Tri:\n"
        "    case A\n"
        "    case B\n"
        "    case C\n\n"
        "enum OpenE:\n"
        "    comptime _enum_is_exhaustive = False\n"
        "    case X\n"
        "    case Y\n\n"
        "def warn_tri(t: Tri):\n"
        "    match t:\n"
        "        case .A:\n"
        "            pass\n"
        "        case .B:\n"
        "            pass\n\n"
        "def warn_open(o: OpenE):\n"
        "    match o:\n"
        "        case .X:\n"
        "            pass\n"
        "        case .Y:\n"
        "            pass\n\n"
        "def warn_opt_bool(ob: Optional[Bool]):\n"
        "    match ob:\n"
        "        case .None:\n"
        "            pass\n"
        "        case .Some(True):\n"
        "            pass\n"
    )
    var r_ne = _check_res(non_exh, "m5c_match_non_exh.mojo")
    assert_equal(r_ne.error_count, 0)
    assert_equal(r_ne.warning_count, 3)
    assert_true(_has_code(r_ne, "W-NON-EXHAUSTIVE-MATCH"))
    assert_true(_has_msg_substr(r_ne, "'C'"))


def test_m5c_match_products_guards_or_literals_and_unreachable() raises:
    """Tuple product spaces (`<= 1024` & `> 1024`), guarded arms, OR-patterns, literals, unreachable arms.
    """
    var prod_ok = String(
        "def pair_bool(a: Bool, b: Bool) -> Int:\n"
        "    match (a, b):\n"
        "        case (True, True):\n"
        "            return 3\n"
        "        case (True, False):\n"
        "            return 2\n"
        "        case (False, True):\n"
        "            return 1\n"
        "        case (False, False):\n"
        "            return 0\n"
    )
    var r_pok = _check_res(prod_ok, "m5c_prod_ok.mojo")
    assert_equal(r_pok.error_count, 0)
    assert_equal(r_pok.warning_count, 0)

    var prod_miss = String(
        "def pair_miss(a: Bool, b: Bool):\n"
        "    match (a, b):\n"
        "        case (True, True):\n"
        "            pass\n"
        "        case (True, False):\n"
        "            pass\n"
        "        case (False, False):\n"
        "            pass\n"
    )
    var r_pm = _check_res(prod_miss, "m5c_prod_miss.mojo")
    assert_equal(r_pm.error_count, 0)
    assert_equal(r_pm.warning_count, 1)
    assert_true(_has_code(r_pm, "W-NON-EXHAUSTIVE-MATCH"))

    # Guarded arm is non-covering; OR-pattern covers multiple; duplicate/post-wildcard is unreachable
    var guard_or_unreach = String(
        "enum AB:\n"
        "    case A\n"
        "    case B\n\n"
        "def test_guard(x: AB, cond: Bool):\n"
        "    match x:\n"
        "        case .A if cond:\n"
        "            pass\n"
        "        case .B:\n"
        "            pass\n\n"
        "def test_or_unreach(x: AB):\n"
        "    match x:\n"
        "        case .A | .B:\n"
        "            pass\n"
        "        case .A:\n"
        "            pass\n\n"
        "def test_lit_dup(n: Int):\n"
        "    match n:\n"
        "        case 1:\n"
        "            pass\n"
        "        case 1:\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
    )
    var r_gou = _check_res(guard_or_unreach, "m5c_guard_or_unreach.mojo")
    assert_equal(r_gou.error_count, 0)
    assert_true(_has_code(r_gou, "W-NON-EXHAUSTIVE-MATCH"))
    assert_true(_has_code(r_gou, "W-UNREACHABLE-MATCH-ARM"))
    assert_equal(r_gou.warning_count, 3)

    # Product cap `> 1024` (11-tuple of Bool = 2048 > 1024) degrades gracefully to `too_complex`
    var huge_prod = String(
        "def huge(b: Bool):\n"
        "    match (b, b, b, b, b, b, b, b, b, b, b):\n"
        "        case _:\n"
        "            pass\n"
    )
    var r_hp = _check_res(huge_prod, "m5c_huge_prod.mojo")
    assert_equal(r_hp.error_count, 0)
    assert_equal(r_hp.warning_count, 0)


def test_m5c_exhaustive_match_uninit_and_comptime_param() raises:
    """Exhaustive `match` & `comptime match` on `param_decl` definitively initialize locals.
    """
    var init_match = String(
        "enum Mode:\n"
        "    case Fast\n"
        "    case Safe\n\n"
        "def rt_init(m: Mode) -> Int:\n"
        "    var res: Int\n"
        "    match m:\n"
        "        case .Fast:\n"
        "            res = 1\n"
        "        case .Safe:\n"
        "            res = 2\n"
        "    return res\n\n"
        "def ct_init[m: Mode]() -> Int:\n"
        "    var res: Int\n"
        "    comptime match m:\n"
        "        case .Fast:\n"
        "            res = 10\n"
        "        case .Safe:\n"
        "            res = 20\n"
        "    return res\n"
    )
    var r_im = _check_res(init_match, "m5c_match_init_ok.mojo")
    assert_equal(r_im.error_count, 0)
    assert_equal(r_im.warning_count, 0)


def test_m5c_r2_guard_pinned_ref_rp_union_trp_and_cross_arm() raises:
    """R2 Items 7, 8, 9 (`P14`), & Advisory 2: `__guard case` borrowing `Pinned`,
    `ref` pattern on `imm` RP param vs call rvalue, `__union(TrivialRegisterPassable)`
    custom `__deinit__`, and cross-arm `ref x` vs `var x` isolation.
    """
    # Item 7 (`M22`, `D01`, `M20`): borrowing `ref x`/`x` allowed on `Pinned`; owned `var x` rejected
    var guard_pinned = String(
        "struct Pinned(not Movable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n\n"
        "def ok_ref(opt: Optional[Pinned]):\n"
        "    __guard case .Some(ref x) = opt else:\n"
        "        return\n"
        "    _ = x.v\n\n"
        "def ok_imm(opt: Optional[Pinned]):\n"
        "    __guard case .Some(x) = opt else:\n"
        "        return\n"
        "    _ = x.v\n\n"
        "def bad_var(var opt: Optional[Pinned]):\n"
        "    __guard case .Some(var x) = opt^ else:\n"
        "        return\n"
        "    _ = x.v\n"
    )
    var r_gp = _check_res(guard_pinned, "m5c_r2_guard_pinned.mojo")
    assert_equal(r_gp.error_count, 1)
    assert_true(_has_code(r_gp, "guard-non-movable-binding"))

    # Item 8 (`D02a`, `D02b`, `M23`, `D02c`, `M24`): `ref` pattern on RP subjects
    var ref_rp = String(
        "def mk() -> Int:\n"
        "    return 1\n\n"
        "def bad_imm(x: Int):\n"
        "    match x:\n"
        "        case ref y:\n"
        "            _ = y\n\n"
        "def bad_lit():\n"
        "    match 42:\n"
        "        case ref y:\n"
        "            _ = y\n\n"
        "def bad_ctor():\n"
        "    match Int(42):\n"
        "        case ref y:\n"
        "            _ = y\n\n"
        "def ok_var(var x: Int):\n"
        "    match x:\n"
        "        case ref y:\n"
        "            _ = y\n\n"
        "def ok_call():\n"
        "    match mk():\n"
        "        case ref y:\n"
        "            _ = y\n"
    )
    var r_rrp = _check_res(ref_rp, "m5c_r2_ref_rp.mojo")
    assert_equal(r_rrp.error_count, 3)
    assert_true(_has_code(r_rrp, "ref-pattern-rp-rvalue"))

    # Item 9 (`P14`): `__union(TrivialRegisterPassable)` custom `__deinit__` rejected
    var bad_union_trp = String(
        "__union BadUnionTRP(TrivialRegisterPassable):\n"
        "    case A(Int)\n"
        "    def __deinit__(deinit self):\n"
        "        pass\n"
    )
    var r_ut = _check_res(bad_union_trp, "m5c_r2_union_trp.mojo")
    assert_equal(r_ut.error_count, 1)
    assert_true(_has_code(r_ut, "invalid-trp-special-method"))

    # Advisory 2: cross-arm `ref x` vs `var x` must not collide
    var cross_arm = String(
        "from std.os import abort\n\n"
        'struct Lin(not Deinitable else "close me", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_cross(var opt: Optional[Lin], cond: Bool):\n"
        "    match opt^:\n"
        "        case .Some(ref x) if cond:\n"
        "            _ = x.v\n"
        "            abort()\n"
        "        case .Some(var x):\n"
        "            _ = x.v\n"
        "        case .None:\n"
        "            abort()\n\n"
        "def ok_cross(var opt: Optional[Lin], cond: Bool):\n"
        "    match opt^:\n"
        "        case .Some(ref x) if cond:\n"
        "            _ = x.v\n"
        "            abort()\n"
        "        case .Some(var x):\n"
        "            x^.close()\n"
        "        case .None:\n"
        "            abort()\n"
    )
    var r_ca = _check_res(cross_arm, "m5c_r2_cross_arm.mojo")
    assert_equal(r_ca.error_count, 1)
    assert_true(_has_code(r_ca, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_ca, "'x' abandoned"))


def test_m5c_r3_union_self_ctor_rp_trp_and_custom_copy_override() raises:
    """R3 Fix 1 on `__union`: reject `copy: Self` on `TrivialRegisterPassable`
    and `deinit move: Self` on `RegisterPassable`, while honoring custom
    `copy: Self` overrides for non-`Copyable` payloads (`F08`).
    """
    var bad_unions = String(
        "__union BadUnionRP(RegisterPassable):\n"
        "    case A(Int)\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        self = move^\n\n"
        "__union BadUnionTRP(TrivialRegisterPassable):\n"
        "    case A(Int)\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        self = copy\n"
    )
    var r_bu = _check_res(bad_unions, "m5c_r3_bad_union_rp_trp.mojo")
    assert_equal(r_bu.error_count, 2)
    assert_true(_has_code(r_bu, "invalid-rp-special-method"))
    assert_true(_has_code(r_bu, "invalid-trp-special-method"))

    # Positive control (`F08`): custom `copy: Self` overrides non-`Copyable` payload
    var ok_union_copy = String(
        "struct NoCopy(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "__union CustomCopyU(Copyable, Movable):\n"
        "    case A(NoCopy)\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        self = Self.A(NoCopy(0))\n"
    )
    assert_equal(
        _check_res(
            ok_union_copy, "m5c_r3_ok_union_custom_copy.mojo"
        ).error_count,
        0,
    )


def test_m5c_r3_ref_pattern_rp_scrutinee_precision() raises:
    """R3 Fix 4: exact `ref` pattern RP scrutinee rules — reject comptime/literal
    RP expressions (`comptime C`, `param N`, `1 + 2`, `-42`, `not True`,
    `Int(C)`, `Int()`, `S.X`), while accepting runtime ctors & runtime ops
    (`MyRP(1)`, `MyRP(x)`, `Int(x)`, `Bool(True)`, `Float64(1.5)`, `x + 1`,
    `-x`, `Int(True)`, `StringLiteral`).
    """
    var neg_src = String(
        "struct MyRP(TrivialRegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "struct Holder:\n"
        "    comptime X: Int = 42\n\n"
        "comptime C = 42\n"
        "comptime CT: Int = 42\n"
        "comptime CM = MyRP(1)\n\n"
        "def bad_comptime():\n"
        "    match C:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match CT:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match CM:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Holder.X:\n"
        "        case ref y:\n"
        "            _ = y\n\n"
        "def bad_param[N: Int]():\n"
        "    match N:\n"
        "        case ref y:\n"
        "            _ = y\n\n"
        "def bad_ops_and_int_ctor():\n"
        "    match 1 + 2:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match -42:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match not True:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Int(C):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Int():\n"
        "        case ref y:\n"
        "            _ = y\n"
    )
    var r_neg = _check_res(neg_src, "m5c_r3_ref_rp_neg.mojo")
    assert_equal(r_neg.error_count, 10)
    assert_true(_has_code(r_neg, "ref-pattern-rp-rvalue"))

    var pos_src = String(
        "struct MyRP(TrivialRegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        'comptime SL = "hi"\n\n'
        "def ok_ctors_and_ops(x: Int, var vx: Int):\n"
        "    match MyRP(1):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match MyRP(vx):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Int(vx):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Int(x):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Bool(True):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Float64(1.5):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match x + 1:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match -x:\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match Int(True):\n"
        "        case ref y:\n"
        "            _ = y\n"
        "    match SL:\n"
        "        case ref y:\n"
        "            _ = y\n"
    )
    assert_equal(_check_res(pos_src, "m5c_r3_ref_rp_pos.mojo").error_count, 0)


def test_m5c_mojo130_string_span_match_open_domain() raises:
    """Mojo 1.3.0: `StringSpan` is an open literal match domain alongside
    `StringSlice`, warning when `case _` is missing and clean when covered.
    """
    var warn_src = String(
        "def classify(s: StringSpan[_]) -> Int:\n"
        "    match s:\n"
        '        case "a":\n'
        "            return 1\n"
        '        case "b":\n'
        "            return 2\n"
        "    return 0\n"
    )
    var r_w = _check_res(warn_src, "m5c_mojo130_strspan_warn.mojo")
    assert_equal(r_w.error_count, 0)
    assert_true(r_w.warning_count >= 1)
    assert_true(_has_code(r_w, "W-NON-EXHAUSTIVE-MATCH"))

    var ok_src = String(
        "def classify(s: StringSpan[_]) -> Int:\n"
        "    match s:\n"
        '        case "a":\n'
        "            return 1\n"
        "        case _:\n"
        "            return 0\n"
    )
    var r_ok = _check_res(ok_src, "m5c_mojo130_strspan_ok.mojo")
    assert_equal(r_ok.error_count, 0)
    assert_equal(r_ok.warning_count, 0)


def test_m9_w4_multi_arg_union_product_and_literal_splitting() raises:
    """M9 Wave 4 Hard Acceptance Gate for MatchCoveringSpace completeness.

    1. Multi-arg `union` payloads lowered to `CoveringSpace.product` (concrete +
       generic `pspan`-substituted `GenPair[Bool, Bool]`).
    2. `CoveringSpace.single_literal(String)` + recursive `_intersect_space`
       detecting literal product splitting & redundant wildcard arms.
    """
    # 1. Concrete multi-arg `union` `.product` exhaustiveness (all 4 vs missing 1)
    var union_prod_ok = String(
        "union PairFlag(Copyable, Movable):\n"
        "    case P(Bool, Bool)\n\n"
        "def ok_pair(x: PairFlag) -> Int:\n"
        "    match x:\n"
        "        case .P(False, False):\n"
        "            return 0\n"
        "        case .P(False, True):\n"
        "            return 1\n"
        "        case .P(True, False):\n"
        "            return 2\n"
        "        case .P(True, True):\n"
        "            return 3\n"
    )
    var r_up_ok = _check_res(union_prod_ok, "m9_w4_union_prod_ok.mojo")
    assert_equal(r_up_ok.error_count, 0)
    assert_equal(r_up_ok.warning_count, 0)

    var union_prod_miss = String(
        "union PairFlag(Copyable, Movable):\n"
        "    case P(Bool, Bool)\n\n"
        "def miss_pair(x: PairFlag) -> Int:\n"
        "    match x:\n"
        "        case .P(False, False):\n"
        "            return 0\n"
        "        case .P(False, True):\n"
        "            return 1\n"
        "        case .P(True, False):\n"
        "            return 2\n"
        "    return 9\n"
    )
    var r_up_miss = _check_res(union_prod_miss, "m9_w4_union_prod_miss.mojo")
    assert_equal(r_up_miss.error_count, 0)
    assert_true(_has_code(r_up_miss, "W-NON-EXHAUSTIVE-MATCH"))

    # 2. Generic multi-arg `union` (`subst_struct_field_type` + `.product`)
    var gen_union_ok = String(
        "union GenPair[\n"
        "    A: Copyable & Movable & Deinitable,\n"
        "    B: Copyable & Movable & Deinitable,\n"
        "](Copyable, Movable):\n"
        "    case P(Self.A, Self.B)\n\n"
        "def ok_gen(x: GenPair[Bool, Bool]) -> Int:\n"
        "    match x:\n"
        "        case .P(False, _):\n"
        "            return 0\n"
        "        case .P(True, False):\n"
        "            return 1\n"
        "        case .P(True, True):\n"
        "            return 2\n"
    )
    var r_gu_ok = _check_res(gen_union_ok, "m9_w4_gen_union_ok.mojo")
    assert_equal(r_gu_ok.error_count, 0)
    assert_equal(r_gu_ok.warning_count, 0)

    var gen_union_miss = String(
        "union GenPair[\n"
        "    A: Copyable & Movable & Deinitable,\n"
        "    B: Copyable & Movable & Deinitable,\n"
        "](Copyable, Movable):\n"
        "    case P(Self.A, Self.B)\n\n"
        "def miss_gen(x: GenPair[Bool, Bool]) -> Int:\n"
        "    match x:\n"
        "        case .P(False, _):\n"
        "            return 0\n"
        "        case .P(True, False):\n"
        "            return 1\n"
        "    return 9\n"
    )
    var r_gu_miss = _check_res(gen_union_miss, "m9_w4_gen_union_miss.mojo")
    assert_equal(r_gu_miss.error_count, 0)
    assert_true(_has_code(r_gu_miss, "W-NON-EXHAUSTIVE-MATCH"))

    # 3. Literal product splitting (`CoveringSpace.single_literal` + recursive `_intersect_space`)
    var lit_split_unreach = String(
        "def split_unreach(t: Tuple[Int, Bool]) -> Int:\n"
        "    match t:\n"
        "        case (1, True):\n"
        "            return 1\n"
        "        case (1, False):\n"
        "            return 2\n"
        "        case (1, _):\n"
        "            return 3\n"
        "        case _:\n"
        "            return 0\n"
    )
    var r_lsu = _check_res(lit_split_unreach, "m9_w4_lit_split_unreach.mojo")
    assert_equal(r_lsu.error_count, 0)
    assert_true(_has_code(r_lsu, "W-UNREACHABLE-MATCH-ARM"))

    var lit_split_ok = String(
        "def split_ok(t: Tuple[Int, Bool]) -> Int:\n"
        "    match t:\n"
        "        case (1, True):\n"
        "            return 1\n"
        "        case (1, False):\n"
        "            return 2\n"
        "        case (2, _):\n"
        "            return 3\n"
        "        case _:\n"
        "            return 0\n"
    )
    var r_lsok = _check_res(lit_split_ok, "m9_w4_lit_split_ok.mojo")
    assert_equal(r_lsok.error_count, 0)
    assert_equal(r_lsok.warning_count, 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m5c_sum_types_match", filter)
    runner.run(
        "test_m5c_enum_validation_and_synthesized_eq",
        test_m5c_enum_validation_and_synthesized_eq,
    )
    runner.run(
        "test_m5c_union_validation_and_payload_traits",
        test_m5c_union_validation_and_payload_traits,
    )
    runner.run(
        "test_m5c_match_space_bool_enum_optional_and_open_enum",
        test_m5c_match_space_bool_enum_optional_and_open_enum,
    )
    runner.run(
        "test_m5c_match_products_guards_or_literals_and_unreachable",
        test_m5c_match_products_guards_or_literals_and_unreachable,
    )
    runner.run(
        "test_m5c_exhaustive_match_uninit_and_comptime_param",
        test_m5c_exhaustive_match_uninit_and_comptime_param,
    )
    runner.run(
        "test_m5c_r2_guard_pinned_ref_rp_union_trp_and_cross_arm",
        test_m5c_r2_guard_pinned_ref_rp_union_trp_and_cross_arm,
    )
    runner.run(
        "test_m5c_r3_union_self_ctor_rp_trp_and_custom_copy_override",
        test_m5c_r3_union_self_ctor_rp_trp_and_custom_copy_override,
    )
    runner.run(
        "test_m5c_r3_ref_pattern_rp_scrutinee_precision",
        test_m5c_r3_ref_pattern_rp_scrutinee_precision,
    )
    runner.run(
        "test_m5c_mojo130_string_span_match_open_domain",
        test_m5c_mojo130_string_span_match_open_domain,
    )
    runner.run(
        "test_m9_w4_multi_arg_union_product_and_literal_splitting",
        test_m9_w4_multi_arg_union_product_and_literal_splitting,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
