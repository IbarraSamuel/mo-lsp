"""Permanent unit regression suite for Phase 1 Step 1.1 Tier 1 Clusters B1-B7.

Covers:
- B1: Multi-clause `if`/`elif`/`__guard`/`while` short-circuit pattern lowering
      (including `Optional[Linear]` ownership & zero false `E-UNINIT-READ`)
- B2: Re-exported overload sibling expansion & Phase 4 `where`-disambiguated selection
- B3a/b/c: Diagnostic wording (actual/expected type names, required trait names,
           and failed `where` constraint proposition summaries)
- B4a/b/c/d: Forward param ref (`undeclared-param`), unqualified struct param
             (`param-unqualified-struct`), bare generic struct in concrete position
             (`param-not-concrete`), and unified `param-pos-after-ellipsis`
- B5: Partially specialized struct alias with `_` hole constructor call
- B6: Local `comptime T = type_of(rt)` & local `comptime` tuple destructuring
- B7: `ImmOrigin -> MutOrigin` mutability escalation rejection, `MutOrigin -> ImmOrigin`
      narrowing, `comptime for` Phase 3 checking, and `MutPointer[Float32, _]` auto-param
"""

from std.collections import List
from std.os import makedirs, remove, rmdir, listdir
from std.os.path import isdir, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver


def _rm_rf(path: String):
    try:
        if not isdir(path):
            try:
                remove(path)
            except:
                pass
            return
        var ents = listdir(path)
        for i in range(len(ents)):
            _rm_rf(join(path, ents[i]))
        rmdir(path)
    except:
        pass


def _write_file(path: String, text: String) raises:
    with open(path, "w") as f:
        f.write(text)


def _check_src(
    src: String,
    name: String = "t1_fix_test.mojo",
) -> Tuple[Int, Int, List[String], List[String]]:
    """Checks `src` via `CheckerDriver.check_files` and returns
    `(exit_code, error_count, codes, all_messages_and_notes)`."""
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    var texts = List[String]()
    for i in range(len(res.diag.records)):
        codes.append(res.diag.records[i].code)
        texts.append(res.diag.records[i].message)
        for ni in range(len(res.diag.records[i].notes)):
            texts.append(res.diag.records[i].notes[ni].message)
    return (res.exit_code, res.error_count, codes^, texts^)


def _has_code(codes: List[String], target: String) -> Bool:
    for i in range(len(codes)):
        if codes[i] == target:
            return True
    return False


def _has_substr(texts: List[String], needle: String) -> Bool:
    for i in range(len(texts)):
        if needle in texts[i]:
            return True
    return False


def test_b1_multi_clause_short_circuit_patterns() raises:
    # Positive: multi-clause if / elif / __guard with pattern bindings & Optional[Linear]
    var pos_src = String(
        "from std.os import abort\n\n"
        'struct Lin(not Deinitable else "must consume", Movable):\n'
        "    var tag: Int\n"
        "    def __init__(out self, tag: Int):\n"
        "        self.tag = tag\n"
        "    def consume(deinit self) -> Int:\n"
        "        return self.tag\n\n"
        "def use_clauses(\n"
        "    a: Optional[Int],\n"
        "    b: Optional[Int],\n"
        "    var opt_lin: Optional[Lin],\n"
        ") -> Int:\n"
        "    var total = 0\n"
        "    if case .Some(x) = a; case .Some(y) = b; x + y > 0:\n"
        "        total += x + y\n"
        "    elif case .Some(x2) = a; x2 == 0:\n"
        "        total += 1\n"
        "    if case .Some(var lin) = opt_lin^:\n"
        "        total += lin^.consume()\n"
        "    else:\n"
        "        abort()\n"
        "    __guard case .Some(p) = a; case .Some(q) = b; p >= 0 else:\n"
        "        return total\n"
        "    return total + p + q\n"
    )
    var r_pos = _check_src(pos_src, "b1_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: linear value bound by value in pattern clause and abandoned without consume
    var neg_src = String(
        "from std.os import abort\n\n"
        'struct Lin(not Deinitable else "must consume", Movable):\n'
        "    var tag: Int\n"
        "    def __init__(out self, tag: Int):\n"
        "        self.tag = tag\n"
        "    def consume(deinit self):\n"
        "        pass\n\n"
        "def bad(var opt_lin: Optional[Lin]):\n"
        "    if case .Some(var lin) = opt_lin^; lin.tag > 0:\n"
        "        pass\n"
        "    else:\n"
        "        abort()\n"
    )
    var r_neg = _check_src(neg_src, "b1_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "E-LINEAR-ABANDONED"))


def test_b2_reexported_overload_siblings_and_where_selection() raises:
    var root = "build/test_tmp_final_t1_b2"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var mod_a = join(root, "mod_a.mojo")
        var mod_b = join(root, "mod_b.mojo")
        var pos_main = join(root, "pos_main.mojo")
        var neg_main = join(root, "neg_main.mojo")
        var pos_main_src = String(
            "from mod_b import pick\n\n"
            "comptime POS = pick[5]()\n"
            "comptime NEG = pick[-2]()\n\n"
            "def main():\n"
            "    comptime assert POS == 1\n"
            "    comptime assert NEG == -1\n"
        )
        var neg_main_src = String(
            "from mod_b import pick\n\n"
            "comptime POS = pick[5]()\n\n"
            "def main():\n"
            "    comptime assert POS == -1\n"
        )
        _write_file(
            mod_a,
            (
                "def pick[N: Int]() -> Int where N > 0:\n"
                "    return 1\n\n"
                "def pick[N: Int]() -> Int where N <= 0:\n"
                "    return -1\n"
            ),
        )
        _write_file(mod_b, "from mod_a import pick\n")
        _write_file(pos_main, pos_main_src)
        _write_file(neg_main, neg_main_src)

        var cfg_p = CheckerConfig()
        cfg_p.include_roots.append(root)
        var res_p = CheckerDriver.check_files(cfg_p, [pos_main], [pos_main_src])
        assert_equal(res_p.exit_code, 0)
        assert_equal(res_p.error_count, 0)

        var cfg_n = CheckerConfig()
        cfg_n.include_roots.append(root)
        var res_n = CheckerDriver.check_files(cfg_n, [neg_main], [neg_main_src])
        assert_equal(res_n.exit_code, 1)
        var n_codes = List[String]()
        for i in range(len(res_n.diag.records)):
            n_codes.append(res_n.diag.records[i].code)
        assert_true(_has_code(n_codes, "comptime-assert-failed"))
    finally:
        _rm_rf(root)


def test_b3_diagnostic_wording_types_traits_where() raises:
    # B3a: Argument type mismatch includes concrete actual & expected type names ('String', 'Float64')
    var b3a_src = String(
        "def takes_f64(x: Float64):\n"
        "    pass\n\n"
        "def main():\n"
        '    takes_f64("not_a_float")\n'
    )
    var r_a = _check_src(b3a_src, "b3a.mojo")
    assert_equal(r_a[0], 1)
    assert_true(_has_code(r_a[2], "type-mismatch"))
    assert_true(_has_substr(r_a[3], "Float64"))
    assert_true(_has_substr(r_a[3], "String"))

    # B3b: Trait bound failure includes required trait name ('Greet')
    var b3b_src = String(
        "trait Greet:\n"
        "    def say(self) -> Int:\n"
        "        ...\n\n"
        "def call_greet[T: Greet](x: T) -> Int:\n"
        "    return x.say()\n\n"
        "def main():\n"
        "    _ = call_greet(42)\n"
    )
    var r_b = _check_src(b3b_src, "b3b.mojo")
    assert_equal(r_b[0], 1)
    assert_true(_has_code(r_b[2], "trait-not-implemented"))
    assert_true(_has_substr(r_b[3], "Greet"))

    # B3c: Failed `where` constraint includes proposition/trait name ('Deinitable')
    var b3c_src = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        'struct Wrap[T: Movable](not Deinitable else "must drop", Movable):\n'
        "    var v: Self.T\n"
        "    def __init__(out self, var v: Self.T):\n"
        "        self.v = v^\n"
        "    def drop_it(deinit self) where conforms_to(Self.T, Deinitable):\n"
        "        pass\n\n"
        "def main():\n"
        "    var w = Wrap(Lin(1))\n"
        "    w^.drop_it()\n"
    )
    var r_c = _check_src(b3c_src, "b3c.mojo")
    assert_equal(r_c[0], 1)
    assert_true(_has_code(r_c[2], "unsatisfied-where"))
    assert_true(_has_substr(r_c[3], "Deinitable"))


def test_b4_param_scoping_and_passing_kinds() raises:
    # B4a: Forward parameter ref in type and default expression -> `undeclared-param`
    var fwd_type = String(
        "def bad[x: SIMD[DType.float32, N], N: Int]():\n    pass\n"
    )
    var r_ft = _check_src(fwd_type, "b4a_type.mojo")
    assert_equal(r_ft[0], 1)
    assert_true(_has_code(r_ft[2], "undeclared-param"))

    var fwd_def = String("def bad_def[A: Int = B, B: Int = 1]():\n    pass\n")
    var r_fd = _check_src(fwd_def, "b4a_def.mojo")
    assert_equal(r_fd[0], 1)
    assert_true(_has_code(r_fd[2], "undeclared-param"))

    var fwd_ok = String(
        "def good[N: Int, x: SIMD[DType.float32, N]]():\n    pass\n"
    )
    assert_equal(_check_src(fwd_ok, "b4a_ok.mojo")[0], 0)

    # B4b: Unqualified struct param in field / method body -> `param-unqualified-struct`
    var unq_field = String(
        "struct Box[T: Copyable & Deinitable](Copyable, Deinitable):\n"
        "    var v: T\n"
    )
    var r_uf = _check_src(unq_field, "b4b_field.mojo")
    assert_equal(r_uf[0], 1)
    assert_true(_has_code(r_uf[2], "param-unqualified-struct"))
    assert_true(_has_substr(r_uf[3], "Self.T"))

    var unq_body = String(
        "struct S[N: Int](Copyable, Deinitable):\n"
        "    def get(self) -> Int:\n"
        "        return N\n"
    )
    var r_ub = _check_src(unq_body, "b4b_body.mojo")
    assert_equal(r_ub[0], 1)
    assert_true(_has_code(r_ub[2], "param-unqualified-struct"))
    assert_true(_has_substr(r_ub[3], "Self.N"))

    # B4b positive: bare param legal in struct header (`M: Int = N`, `where N > 0`),
    # `Self.N` legal in body, and shadowed method param `N` legal in method body.
    var unq_ok = String(
        "struct S[N: Int, M: Int = N](Copyable, Deinitable) where N > 0:\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = Self.N + Self.M\n"
        "    def shadow[N: Int](self) -> Int:\n"
        "        return N + Self.N\n"
    )
    assert_equal(_check_src(unq_ok, "b4b_ok.mojo")[0], 0)

    # B4c: Bare generic struct in concrete positions -> `param-not-concrete`
    var nc_field = String(
        "struct DefBox[n: Int = 4](Copyable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = Self.n\n\n"
        "struct Holder(Copyable, Deinitable):\n"
        "    var b: DefBox\n"
    )
    var r_ncf = _check_src(nc_field, "b4c_field.mojo")
    assert_equal(r_ncf[0], 1)
    assert_true(_has_code(r_ncf[2], "param-not-concrete"))

    var nc_ret = String(
        "struct DefBox[n: Int = 4](Copyable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = Self.n\n\n"
        "def make() -> DefBox:\n"
        "    return DefBox()\n"
    )
    var r_ncr = _check_src(nc_ret, "b4c_ret.mojo")
    assert_equal(r_ncr[0], 1)
    assert_true(_has_code(r_ncr[2], "param-not-concrete"))

    var nc_uninit = String(
        "struct DefBox[n: Int = 4](Copyable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = Self.n\n\n"
        "def main():\n"
        "    var b: DefBox\n"
    )
    var r_ncu = _check_src(nc_uninit, "b4c_uninit.mojo")
    assert_equal(r_ncu[0], 1)
    assert_true(_has_code(r_ncu[2], "param-not-concrete"))

    # B4c positive: `DefBox[]` in field/return, initialized `var b: DefBox = DefBox()`,
    # and auto-parameterized `def take(x: DefBox)` are all valid Mojo 1.3.
    var nc_ok = String(
        "struct DefBox[n: Int = 4](Copyable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = Self.n\n\n"
        "struct Holder(Copyable, Deinitable):\n"
        "    var b: DefBox[]\n\n"
        "def make() -> DefBox[]:\n"
        "    return DefBox()\n\n"
        "def take(x: DefBox) -> Int:\n"
        "    return x.x\n\n"
        "def main():\n"
        "    var b: DefBox = DefBox()\n"
        "    _ = take(b)\n"
        "    _ = make()\n"
    )
    assert_equal(_check_src(nc_ok, "b4c_ok.mojo")[0], 0)

    # B4d: Positional parameter after `...` -> unified `param-pos-after-ellipsis`
    var ell_fn = String(
        "def f[a: Int, b: Int, c: Int]():\n"
        "    pass\n\n"
        "def main():\n"
        "    f[1, ..., 2]()\n"
    )
    var r_ef = _check_src(ell_fn, "b4d_fn.mojo")
    assert_equal(r_ef[0], 1)
    assert_true(_has_code(r_ef[2], "param-pos-after-ellipsis"))

    var ell_ty = String(
        "struct S[a: Int, b: Int, c: Int]:\n"
        "    pass\n\n"
        "def main():\n"
        "    comptime T = S[1, ..., 2]\n"
    )
    var r_et = _check_src(ell_ty, "b4d_ty.mojo")
    assert_equal(r_et[0], 1)
    assert_true(_has_code(r_et[2], "param-pos-after-ellipsis"))

    var ell_ok = String(
        "def f[a: Int, b: Int, c: Int]():\n"
        "    pass\n\n"
        "def main():\n"
        "    f[1, 2, ..., c=3]()\n"
    )
    assert_equal(_check_src(ell_ok, "b4d_ok.mojo")[0], 0)


def test_b5_partial_struct_alias_hole_ctor() raises:
    var pos_src = String(
        "@fieldwise_init\n"
        "struct Pair[A: Copyable & Deinitable, B: Copyable & Deinitable](\n"
        "    Copyable, Deinitable\n"
        "):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n\n"
        "comptime WithInt = Pair[Int, _]\n\n"
        "def main():\n"
        '    var p = WithInt(1, "hi")\n'
        "    _ = p.a\n"
        "    _ = p.b\n"
    )
    var r_pos = _check_src(pos_src, "b5_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_src = String(
        "@fieldwise_init\n"
        "struct Pair[A: Copyable & Deinitable, B: Copyable & Deinitable](\n"
        "    Copyable, Deinitable\n"
        "):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n\n"
        "comptime WithInt = Pair[Int, _]\n\n"
        "def main():\n"
        '    var bad = WithInt("wrong", "hi")\n'
        "    _ = bad\n"
    )
    var r_neg = _check_src(neg_src, "b5_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(
        _has_code(r_neg[2], "type-mismatch")
        or _has_code(r_neg[2], "no-matching-overload")
    )


def test_b6_local_comptime_type_of_and_tuple_unpack() raises:
    var pos_src = String(
        "def check_rt(x: Int) -> Int:\n"
        "    comptime T = type_of(x)\n"
        "    var y: T = x\n"
        "    comptime C, D = (1, 2)\n"
        "    comptime assert C + D == 3\n"
        "    return y + C + D\n\n"
        "def main():\n"
        "    _ = check_rt(7)\n"
    )
    var r_pos = _check_src(pos_src, "b6_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: prove `T = type_of(x)` resolved to `Int`, NOT placeholder `AnyType`
    var neg_src = String(
        "def check_rt(x: Int):\n"
        "    comptime T = type_of(x)\n"
        '    var bad: T = "not_an_int"\n'
        "    _ = bad\n"
    )
    var r_neg = _check_src(neg_src, "b6_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_b7_imm_to_mut_origin_escalation() raises:
    # Negative explicit: ImmStaticOrigin passed to MutOrigin parameter
    var neg_exp = String(
        "def need_mut[o: MutOrigin]():\n"
        "    pass\n\n"
        "def main():\n"
        "    need_mut[ImmStaticOrigin]()\n"
    )
    var r_exp = _check_src(neg_exp, "b7_exp.mojo")
    assert_equal(r_exp[0], 1)
    assert_true(_has_code(r_exp[2], "type-mismatch"))
    assert_true(_has_substr(r_exp[3], "ImmOrigin"))
    assert_true(_has_substr(r_exp[3], "MutOrigin"))

    # Positive narrowing: MutAnyOrigin passed to ImmOrigin parameter
    var pos_nar = String(
        "def need_imm[o: ImmOrigin]():\n"
        "    pass\n\n"
        "def main():\n"
        "    need_imm[MutAnyOrigin]()\n"
    )
    assert_equal(_check_src(pos_nar, "b7_nar.mojo")[0], 0)

    # Negative inside `comptime for` (T3-04 regression guard)
    var neg_cf = String(
        "from std.memory import Pointer\n\nstruct OuterWrap[T: Copyable &"
        " Deinitable]:\n    comptime MutView[o: MutOrigin] = Pointer[Self.T,"
        " o]\n\ndef write_slot[o: MutOrigin](p: OuterWrap[Int].MutView[o], val:"
        " Int):\n    p[] = val\n\ndef run(imm_a: Int):\n    var b = 2\n   "
        " comptime for _i in range(2):\n        var p_imm = Pointer(to=imm_a)\n"
        "        write_slot(p_imm, b)\n"
    )
    var r_cf = _check_src(neg_cf, "b7_cf.mojo")
    assert_equal(r_cf[0], 1)
    assert_true(_has_code(r_cf[2], "type-mismatch"))

    # Positive: `MutPointer[Float32, _]` auto-parameterized dependent `Origin[mut=True]`
    var pos_mp = String(
        "from std.memory import MutPointer\n\n"
        "def load_vec(zp: MutPointer[Float32, _]) -> SIMD[DType.float32, 4]:\n"
        "    return zp.unsafe_load[width=4](0)\n"
    )
    var r_mp = _check_src(pos_mp, "b7_mp.mojo")
    assert_equal(r_mp[0], 0)
    assert_equal(r_mp[1], 0)


def test_r2_auditor_shadowed_range_and_anytype() raises:
    # Auditor 8.1: user-shadowed `range` in `comptime for` must NOT be treated as std.builtin.range
    var sh_range = String(
        "def range(n: Int) -> List[String]:\n"
        "    var out = List[String]()\n"
        '    out.append("hi")\n'
        "    return out^\n\n"
        "def main():\n"
        "    comptime for x in range(1):\n"
        "        _ = x\n"
    )
    var r_sr = _check_src(sh_range, "r2_aud81_shadow_range.mojo")
    assert_equal(r_sr[0], 0)
    assert_equal(r_sr[1], 0)

    # Auditor 8.2: user-shadowed `AnyType` struct in local `comptime T = AnyType`
    var sh_any_ok = String(
        "struct AnyType:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n\n"
        "def main():\n"
        "    comptime T = AnyType\n"
        "    var a: T = AnyType(1)\n"
        "    var n: Int = a.v\n"
        "    _ = n\n"
    )
    var r_ao = _check_src(sh_any_ok, "r2_aud82_shadow_anytype_ok.mojo")
    assert_equal(r_ao[0], 0)
    assert_equal(r_ao[1], 0)

    var sh_any_neg = String(
        "struct AnyType:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n\n"
        "def main():\n"
        "    comptime T = AnyType\n"
        '    var bad: T = "wrong"\n'
        "    _ = bad\n"
    )
    var r_an = _check_src(sh_any_neg, "r2_aud82_shadow_anytype_neg.mojo")
    assert_equal(r_an[0], 1)
    assert_true(_has_code(r_an[2], "type-mismatch"))


def test_r2_gap1_dtype_int_uint_formatting() raises:
    var exp_src = String(
        "def t_int(x: Int): pass\n"
        "def t_uint(x: UInt): pass\n"
        "def t_i16(x: Int16): pass\n"
        "def t_i32(x: Int32): pass\n\n"
        "def main():\n"
        '    t_int("a")\n'
        '    t_uint("a")\n'
        '    t_i16("a")\n'
        '    t_i32("a")\n'
    )
    var r_exp = _check_src(exp_src, "r2_gap1_exp.mojo")
    assert_equal(r_exp[0], 1)
    assert_true(_has_substr(r_exp[3], "expected type 'Int'"))
    assert_true(_has_substr(r_exp[3], "expected type 'UInt'"))
    assert_true(_has_substr(r_exp[3], "expected type 'Int16'"))
    assert_true(_has_substr(r_exp[3], "expected type 'Int32'"))

    var act_int_src = String(
        "def take_str(s: String): pass\n\n"
        "def main():\n"
        "    var x: Int = 5\n"
        "    take_str(x)\n"
    )
    var r_ai = _check_src(act_int_src, "r2_gap1_act_int.mojo")
    assert_equal(r_ai[0], 1)
    assert_true(_has_substr(r_ai[3], "type 'Int'"))
    assert_false(_has_substr(r_ai[3], "'Int16'"))

    var act_uint_src = String(
        "def take_str(s: String): pass\n\n"
        "def main():\n"
        "    var x: UInt = 5\n"
        "    take_str(x)\n"
    )
    var r_au = _check_src(act_uint_src, "r2_gap1_act_uint.mojo")
    assert_equal(r_au[0], 1)
    assert_true(_has_substr(r_au[3], "type 'UInt'"))
    assert_false(_has_substr(r_au[3], "'Int32'"))


def test_r2_gap2_imm_to_mut_origin_subscripts_and_codes() raises:
    var mv_hdr = String(
        "struct MutView[T: AnyType, o: MutOrigin]:\n"
        "    var p: Pointer[Self.T, Self.o]\n"
        "    def __init__(out self, p: Pointer[Self.T, Self.o]):\n"
        "        self.p = p\n\n"
    )
    # 1. var v: MutView[Int, o_imm]
    var r1 = _check_src(
        mv_hdr
        + "def bad[o_imm: ImmOrigin](p: Pointer[Int, o_imm]):\n"
        + "    var v: MutView[Int, o_imm]\n"
        + "    _ = p\n",
        "r2_gap2_1.mojo",
    )
    assert_equal(r1[0], 1)
    assert_true(_has_code(r1[2], "type-mismatch"))
    assert_false(_has_code(r1[2], "trait-not-implemented"))

    # 2. var v: MutView[Int, ImmStaticOrigin]
    var r2 = _check_src(
        mv_hdr + "def bad():\n    var v: MutView[Int, ImmStaticOrigin]\n",
        "r2_gap2_2.mojo",
    )
    assert_equal(r2[0], 1)
    assert_true(_has_code(r2[2], "type-mismatch"))

    # 3. var p: MutPointer[Int, o_imm]
    var r3 = _check_src(
        "def bad[o_imm: ImmOrigin]():\n    var p: MutPointer[Int, o_imm]\n",
        "r2_gap2_3.mojo",
    )
    assert_equal(r3[0], 1)
    assert_true(_has_code(r3[2], "type-mismatch"))

    # 4. var m: MutSpan[Int, ImmStaticOrigin]
    var r4 = _check_src(
        (
            "def bad(s: Span[Int, ImmStaticOrigin]):\n"
            "    var m: MutSpan[Int, ImmStaticOrigin]\n"
            "    _ = s\n"
        ),
        "r2_gap2_4.mojo",
    )
    assert_equal(r4[0], 1)
    assert_true(_has_code(r4[2], "type-mismatch"))

    # 5. comptime Bad = MutView[Int, ImmStaticOrigin]
    var r5 = _check_src(
        mv_hdr + "comptime Bad = MutView[Int, ImmStaticOrigin]\n",
        "r2_gap2_5.mojo",
    )
    assert_equal(r5[0], 1)
    assert_true(_has_code(r5[2], "type-mismatch"))

    # 6-8. Fn param, MutPointer param, struct field emit `type-mismatch` (NOT `trait-not-implemented`)
    var r6 = _check_src(
        mv_hdr + "def bad[o_imm: ImmOrigin](v: MutView[Int, o_imm]): pass\n",
        "r2_gap2_6.mojo",
    )
    assert_equal(r6[0], 1)
    assert_true(_has_code(r6[2], "type-mismatch"))
    assert_false(_has_code(r6[2], "trait-not-implemented"))

    var r7 = _check_src(
        "def bad(p: MutPointer[Int, ImmStaticOrigin]): pass\n",
        "r2_gap2_7.mojo",
    )
    assert_equal(r7[0], 1)
    assert_true(_has_code(r7[2], "type-mismatch"))
    assert_false(_has_code(r7[2], "trait-not-implemented"))

    var r8 = _check_src(
        mv_hdr
        + "struct BadHolder:\n    var v: MutView[Int, ImmStaticOrigin]\n",
        "r2_gap2_8.mojo",
    )
    assert_equal(r8[0], 1)
    assert_true(_has_code(r8[2], "type-mismatch"))
    assert_false(_has_code(r8[2], "trait-not-implemented"))


def test_r2_gap3_ambiguous_comptime_overload() raises:
    var root = String("/tmp/mo_check_test_r2_gap3_ambig")
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        _write_file(
            join(root, "mod_a.mojo"),
            (
                "def pick[N: Int]() -> Int where N >= 0:\n"
                "    return 1\n\n"
                "def pick[N: Int]() -> Int where N <= 10:\n"
                "    return 2\n"
            ),
        )
        _write_file(join(root, "mod_b.mojo"), "from mod_a import pick\n")
        var main_p = join(root, "main.mojo")
        var main_src = String(
            "from mod_b import pick\n"
            "comptime Z = pick[5]()\n"
            "def main():\n"
            "    _ = Z\n"
        )
        _write_file(main_p, main_src)
        var cfg = CheckerConfig()
        cfg.include_roots.append(root)
        var res = CheckerDriver.check_files(cfg, [main_p], [main_src])
        var codes = List[String]()
        var msgs = List[String]()
        for i in range(len(res.diag.records)):
            codes.append(res.diag.records[i].code)
            msgs.append(res.diag.records[i].message)
        assert_equal(res.exit_code, 1)
        assert_true(_has_code(codes, "ambiguous-overload"))
        assert_true(_has_substr(msgs, "ambiguous call to 'pick'"))
    finally:
        _rm_rf(root)

    # Direct fn-level ambiguous comptime call
    var fn_ambig = String(
        "def pick[N: Int]() -> Int where N >= 0:\n"
        "    return 1\n\n"
        "def pick[N: Int]() -> Int where N <= 10:\n"
        "    return 2\n\n"
        "def main():\n"
        "    comptime Z = pick[5]()\n"
        "    _ = Z\n"
    )
    var r_fa = _check_src(fn_ambig, "r2_gap3_fn.mojo")
    assert_equal(r_fa[0], 1)
    assert_true(_has_code(r_fa[2], "ambiguous-overload"))

    # Disjoint where clauses remain unambiguous
    var disjoint_ok = String(
        "def pick[N: Int]() -> Int where N < 0:\n"
        "    return 1\n\n"
        "def pick[N: Int]() -> Int where N > 0:\n"
        "    return 2\n\n"
        "comptime Z = pick[5]()\n"
        "def main():\n"
        "    comptime assert Z == 2\n"
    )
    assert_equal(_check_src(disjoint_ok, "r2_gap3_ok.mojo")[0], 0)


def test_r2_gap4_self_referential_param_defaults() raises:
    var fn_self = String(
        "def f[N: Int = N]() -> Int:\n"
        "    return N\n\n"
        "def main():\n"
        "    _ = f()\n"
    )
    var r_fn = _check_src(fn_self, "r2_gap4_fn.mojo")
    assert_equal(r_fn[0], 1)
    assert_true(_has_code(r_fn[2], "undeclared-param"))

    var st_self = String("struct S[T: AnyType = T]:\n    pass\n")
    var r_st = _check_src(st_self, "r2_gap4_st.mojo")
    assert_equal(r_st[0], 1)
    assert_true(_has_code(r_st[2], "undeclared-param"))

    var ok_back = String(
        "def g[A: Int, B: Int = A]() -> Int:\n"
        "    return B\n\n"
        "def main():\n"
        "    _ = g[3]()\n"
    )
    assert_equal(_check_src(ok_back, "r2_gap4_ok.mojo")[0], 0)


def test_r2_gap5_nested_method_type_ann_and_local_comptime() raises:
    var nested_t = String(
        "struct S[T: Copyable & Deinitable]:\n"
        "    def mk(self):\n"
        "        var xs: List[T] = List[Self.T]()\n"
        "        _ = xs\n"
    )
    var r_nt = _check_src(nested_t, "r2_gap5_nested.mojo")
    assert_equal(r_nt[0], 1)
    assert_true(_has_code(r_nt[2], "param-unqualified-struct"))
    assert_true(_has_substr(r_nt[3], "Self.T"))

    var local_ct = String(
        "struct S[N: Int]:\n"
        "    def mk(self) -> Int:\n"
        "        comptime M = N + 1\n"
        "        return M\n"
    )
    var r_ct = _check_src(local_ct, "r2_gap5_local_ct.mojo")
    assert_equal(r_ct[0], 1)
    assert_true(_has_code(r_ct[2], "param-unqualified-struct"))
    assert_true(_has_substr(r_ct[3], "Self.N"))

    var ok_src = String(
        "struct S[T: Copyable & Deinitable, N: Int]:\n"
        "    def mk(self) -> Int:\n"
        "        var xs: List[Self.T] = List[Self.T]()\n"
        "        _ = xs\n"
        "        comptime M = Self.N + 1\n"
        "        return M\n"
        "    def shadowed[N: Int](self) -> Int:\n"
        "        comptime M = N + 1\n"
        "        return M\n"
    )
    assert_equal(_check_src(ok_src, "r2_gap5_ok.mojo")[0], 0)


def test_r2_gap6_nested_bare_generic_struct_and_reqbox_init() raises:
    var defbox_hdr = String(
        "struct DefBox[T: Copyable & Deinitable = Int](Copyable, Deinitable):\n"
        "    var x: Self.T\n"
        "    def __init__(out self, var x: Self.T):\n"
        "        self.x = x^\n\n"
    )
    var r_fld = _check_src(
        defbox_hdr + "struct Holder:\n    var bs: List[DefBox]\n",
        "r2_gap6_fld.mojo",
    )
    assert_equal(r_fld[0], 1)
    assert_true(_has_code(r_fld[2], "param-not-concrete"))

    var r_ret = _check_src(
        defbox_hdr + "def mk() -> Optional[DefBox]:\n    return None\n",
        "r2_gap6_ret.mojo",
    )
    assert_equal(r_ret[0], 1)
    assert_true(_has_code(r_ret[2], "param-not-concrete"))

    var r_var = _check_src(
        defbox_hdr
        + "def main():\n"
        + "    var bs: List[DefBox] = List[DefBox[Int]]()\n"
        + "    _ = bs\n",
        "r2_gap6_var.mojo",
    )
    assert_equal(r_var[0], 1)
    assert_true(_has_code(r_var[2], "param-not-concrete"))

    var reqbox_ok = String(
        "struct ReqBox[T: Copyable & Deinitable](Copyable, Deinitable):\n"
        "    var x: Self.T\n"
        "    def __init__(out self, var x: Self.T):\n"
        "        self.x = x^\n\n"
        "def main():\n"
        "    var b: ReqBox = ReqBox[Int](1)\n"
        "    var n: Int = b.x\n"
        "    _ = n\n"
    )
    var r_req = _check_src(reqbox_ok, "r2_gap6_req_ok.mojo")
    assert_equal(r_req[0], 0)
    assert_equal(r_req[1], 0)


def test_r2_gap7_rigid_generic_type_of_var_init() raises:
    var neg_src = String(
        "def f[U: Copyable & Deinitable](x: U):\n"
        "    comptime T = type_of(x)\n"
        '    var bad: T = "wrong"\n'
        "    _ = bad\n\n"
        "def main():\n"
        "    f(42)\n"
    )
    var r_neg = _check_src(neg_src, "r2_gap7_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "type-mismatch"))

    var pos_src = String(
        "def f[U: Copyable & Deinitable](x: U):\n"
        "    comptime T = type_of(x)\n"
        "    var ok: T = x.copy()\n"
        "    _ = ok\n\n"
        "def main():\n"
        "    f(42)\n"
    )
    var r_pos = _check_src(pos_src, "r2_gap7_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_final_tier1_fixes", filter)
    runner.run(
        "test_b1_multi_clause_short_circuit_patterns",
        test_b1_multi_clause_short_circuit_patterns,
    )
    runner.run(
        "test_b2_reexported_overload_siblings_and_where_selection",
        test_b2_reexported_overload_siblings_and_where_selection,
    )
    runner.run(
        "test_b3_diagnostic_wording_types_traits_where",
        test_b3_diagnostic_wording_types_traits_where,
    )
    runner.run(
        "test_b4_param_scoping_and_passing_kinds",
        test_b4_param_scoping_and_passing_kinds,
    )
    runner.run(
        "test_b5_partial_struct_alias_hole_ctor",
        test_b5_partial_struct_alias_hole_ctor,
    )
    runner.run(
        "test_b6_local_comptime_type_of_and_tuple_unpack",
        test_b6_local_comptime_type_of_and_tuple_unpack,
    )
    runner.run(
        "test_b7_imm_to_mut_origin_escalation",
        test_b7_imm_to_mut_origin_escalation,
    )
    runner.run(
        "test_r2_auditor_shadowed_range_and_anytype",
        test_r2_auditor_shadowed_range_and_anytype,
    )
    runner.run(
        "test_r2_gap1_dtype_int_uint_formatting",
        test_r2_gap1_dtype_int_uint_formatting,
    )
    runner.run(
        "test_r2_gap2_imm_to_mut_origin_subscripts_and_codes",
        test_r2_gap2_imm_to_mut_origin_subscripts_and_codes,
    )
    runner.run(
        "test_r2_gap3_ambiguous_comptime_overload",
        test_r2_gap3_ambiguous_comptime_overload,
    )
    runner.run(
        "test_r2_gap4_self_referential_param_defaults",
        test_r2_gap4_self_referential_param_defaults,
    )
    runner.run(
        "test_r2_gap5_nested_method_type_ann_and_local_comptime",
        test_r2_gap5_nested_method_type_ann_and_local_comptime,
    )
    runner.run(
        "test_r2_gap6_nested_bare_generic_struct_and_reqbox_init",
        test_r2_gap6_nested_bare_generic_struct_and_reqbox_init,
    )
    runner.run(
        "test_r2_gap7_rigid_generic_type_of_var_init",
        test_r2_gap7_rigid_generic_type_of_var_init,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
