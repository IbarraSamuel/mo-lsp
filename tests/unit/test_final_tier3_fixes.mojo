"""Permanent unit regression suite for Stage 4 FINAL Step 1.3 Tier 3 Clusters B13-B16.

Covers:
- B13: Live `motoml.mojoc` symbol materialization parity — unit `__enum` cases
       (`KindTag.String` -> parent enum type `KindTag`), non-DAG `OneOf[Int, String]`
       return type materialization, `StaticString` value-param overload disambiguation
       for `Toml.__getitem_param__[Kind.*]`, and `__functions_in_module()` synthesis.
- B14a: Heterogeneous variadic pack function types (`def(mut *args: *IntPair) thin -> None`),
        pack expansion in structural compatibility and indirect calls, convention checks
        (`mut -> imm` rejected, contravariant `imm -> mut` accepted), and arity/element
        mismatch diagnostics.
- B14b: `//` infer-only return-type inference from function-typed arguments
        (`Res[T, E].map[O, //](func: def(var Self.T) thin -> O)`), including single-overload,
        multi-overload, depth-aware enclosing-param normalization, arg mismatch rejection,
        and trait-bound enforcement on inferred `O`.
- B15a: `ParameterList[vals.values].length` and `TypeList[Args.values].length` comptime
        reduction inside `where` clauses (positive, violated `> 5`, and empty variadic
        pack `length == 0` -> `where-violated`).
- B15b: Concrete variadic type-pack subscripting `Args[0]` / `Args[1]` in call parameter
        and return types (`def map_first[*Args](element: Args[0]) -> Boxed[Args[0]]`),
        including strict `type-mismatch` rejection on wrong element types.
- B15c: `TypeList[Args.values].map[ToTrait=AnyType, WrapBox]()[0]` — `//` infer-only
        `Trait` parameter inference without false `param-unbound-member-alias`, variadic
        pack return-type specialization, while preserving genuine `param-unbound-member-alias`
        for unbound explicit outer parameters (`Outer2.M`).
- B16: Conditional trait conformances — ancestor trait propagation (`ChildTag(ParentTag)`
       on `CondBox10[A..I, J](ChildTag where J == Int)` with symbolic `A..I` and failing
       concrete `J = String` -> `trait-not-implemented`), and inherited default trait method
       enforcement (`OneOfLike[Int, NonCopy].copy()` failing `where Ts.all_conforms_to[Copyable]()`
       with diagnostic naming `'Copyable'`).
"""

from std.collections import List, Optional
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from std.time import perf_counter_ns
from mo_check.driver.checker import CheckerConfig, CheckerDriver


def _rm_rf_r15(path: String):
    try:
        if not isdir(path):
            try:
                remove(path)
            except:
                pass
            return
        var ents = listdir(path)
        for i in range(len(ents)):
            _rm_rf_r15(join(path, ents[i]))
        rmdir(path)
    except:
        pass


def _check_src(
    src: String,
    name: String = "t3_fix_test.mojo",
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
        if res.diag.is_discarded[i]:
            continue
        codes.append(res.diag.records[i].code)
        texts.append(res.diag.records[i].message)
        for ni in range(len(res.diag.records[i].notes)):
            texts.append(res.diag.records[i].notes[ni].message)
    return (res.exit_code, res.error_count, codes^, texts^)


def _check_with_config(
    cfg: CheckerConfig,
    path: String,
    src: String,
) -> Tuple[Int, Int, List[String], List[String]]:
    var paths: List[String] = [path.copy()]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    var texts = List[String]()
    for i in range(len(res.diag.records)):
        if res.diag.is_discarded[i]:
            continue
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


def test_b13_mojoc_enum_cases_oneof_and_kind_subscript() raises:
    comptime CKSUM_20261121 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var motoml_dir = String("/Users/samuel/coding/mojo/motoml/tests")
    var motoml_mojoc = join(motoml_dir, "motoml.mojoc")

    if exists(motoml_mojoc):
        # Positive: OneOf return type, unit enum case KindTag.String,
        # Toml[...][Kind.String]/[Kind.Integer], and __functions_in_module()
        var pos_src = String(
            "from std.testing import TestSuite\n"
            "from motoml import Kind, KindTag, Mode, OneOf, try_parse_toml\n\n"
            "def wrap_one[mode: Mode](x: Int) -> OneOf[Int, String]:\n"
            "    return OneOf[Int, String](x)\n\n"
            "def pick_tag[idx: Int, /](tag: KindTag, dummy: Int) -> Int where"
            " idx >= 0:\n"
            "    return idx + dummy\n\n"
            "def test_ok() raises:\n"
            "    var one = wrap_one[Mode.Eager](7)\n"
            "    _ = one.isa[Int]()\n"
            "    _ = pick_tag[0](KindTag.String, 1)\n"
            '    comptime DOC = try_parse_toml[Mode.Eager](\'s = "hi"\\nn ='
            " 42\\n')\n"
            "    comptime S = DOC.value()['s'][Kind.String]\n"
            "    comptime N = DOC.value()['n'][Kind.Integer]\n"
            "    _ = len(S) + N\n\n"
            "def main() raises:\n"
            "    TestSuite.discover_tests[__functions_in_module()]().run()\n"
        )
        var cfg_pos = CheckerConfig()
        cfg_pos.include_roots.append(motoml_dir.copy())
        cfg_pos.expected_mlir_checksum = Optional[String](
            String(CKSUM_20261121)
        )
        var r_pos = _check_with_config(cfg_pos, "build/b13_pos.mojo", pos_src)
        assert_equal(r_pos[0], 0)
        assert_equal(r_pos[1], 0)

        # Negative 1: passing Int where KindTag is expected MUST fail
        var neg_tag_src = String(
            "from motoml import KindTag\n\n"
            "def take_tag(tag: KindTag) -> Int:\n"
            "    return 1\n\n"
            "def main():\n"
            "    _ = take_tag(123)\n"
        )
        var cfg_nt = CheckerConfig()
        cfg_nt.include_roots.append(motoml_dir.copy())
        cfg_nt.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var r_nt = _check_with_config(
            cfg_nt, "build/b13_neg_tag.mojo", neg_tag_src
        )
        assert_equal(r_nt[0], 1)
        assert_true(r_nt[1] >= 1)
        assert_true(_has_code(r_nt[2], "type-mismatch"))

        # Negative 2: nonexistent member on materialized OneOf MUST emit undefined-member
        var neg_mem_src = String(
            "from motoml import Mode, OneOf\n\n"
            "def wrap_one[mode: Mode](x: Int) -> OneOf[Int, String]:\n"
            "    return OneOf[Int, String](x)\n\n"
            "def main():\n"
            "    var one = wrap_one[Mode.Eager](7)\n"
            "    _ = one.no_such_member()\n"
        )
        var cfg_nm = CheckerConfig()
        cfg_nm.include_roots.append(motoml_dir.copy())
        cfg_nm.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var r_nm = _check_with_config(
            cfg_nm, "build/b13_neg_mem.mojo", neg_mem_src
        )
        assert_equal(r_nm[0], 1)
        assert_true(_has_code(r_nm[2], "undefined-member"))
        assert_true(_has_substr(r_nm[3], "no_such_member"))


def test_b14a_heterogeneous_variadic_fn_pack() raises:
    # Positive: assignment, indirect call, passing to fn param, and imm->mut contravariance
    var pos_src = String(
        "from std.builtin.variadics import TypeList\n\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "comptime MixedPair = TypeList.of[Trait=AnyType, Int, String]()\n\n"
        "def two_mut(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 2\n\n"
        "def two_imm(a: Int, b: Int):\n"
        "    _ = a + b\n\n"
        "def mixed_mut(mut a: Int, mut b: String):\n"
        "    a += 1\n"
        "    _ = b\n\n"
        "def take_pack(\n"
        "    f: def(mut *args: *IntPair) thin -> None, mut x: Int, mut y: Int\n"
        "):\n"
        "    f(x, y)\n\n"
        "def main():\n"
        "    var fp: def(mut *args: *IntPair) thin -> None = two_mut\n"
        "    var fp_widen: def(mut *args: *IntPair) thin -> None = two_imm\n"
        "    var fp_mix: def(mut *args: *MixedPair) thin -> None = mixed_mut\n"
        "    var u: Int = 1\n"
        "    var v: Int = 2\n"
        "    var s = String('hi')\n"
        "    fp(u, v)\n"
        "    fp_widen(u, v)\n"
        "    fp_mix(u, s)\n"
        "    take_pack(two_mut, u, v)\n"
    )
    var r_pos = _check_src(pos_src, "b14a_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: wrong arity on fn assignment
    var neg_arity = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "def one_mut(mut a: Int):\n"
        "    a += 1\n"
        "def main():\n"
        "    var fp: def(mut *args: *IntPair) thin -> None = one_mut\n"
        "    _ = fp\n"
    )
    var r_na = _check_src(neg_arity, "b14a_neg_arity.mojo")
    assert_equal(r_na[0], 1)
    assert_true(_has_code(r_na[2], "type-mismatch"))

    # Negative 2: wrong element type on fn assignment
    var neg_elem = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "def bad_elem(mut a: Int, mut b: String):\n"
        "    a += 1\n"
        "    _ = b\n"
        "def main():\n"
        "    var fp: def(mut *args: *IntPair) thin -> None = bad_elem\n"
        "    _ = fp\n"
    )
    var r_ne = _check_src(neg_elem, "b14a_neg_elem.mojo")
    assert_equal(r_ne[0], 1)
    assert_true(_has_code(r_ne[2], "type-mismatch"))

    # Negative 3: wrong convention (mut -> imm is forbidden)
    var neg_conv = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "def two_mut(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 2\n"
        "def main():\n"
        "    var fp: def(*args: *IntPair) thin -> None = two_mut\n"
        "    _ = fp\n"
    )
    var r_nc = _check_src(neg_conv, "b14a_neg_conv.mojo")
    assert_equal(r_nc[0], 1)
    assert_true(_has_code(r_nc[2], "type-mismatch"))

    # Negative 4: indirect call too few arguments
    var neg_few = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "def two_mut(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 2\n"
        "def main():\n"
        "    var fp: def(mut *args: *IntPair) thin -> None = two_mut\n"
        "    var u: Int = 1\n"
        "    fp(u)\n"
    )
    var r_nf = _check_src(neg_few, "b14a_neg_few.mojo")
    assert_equal(r_nf[0], 1)
    assert_true(_has_code(r_nf[2], "missing-argument"))

    # Negative 5: indirect call wrong argument type
    var neg_arg_ty = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "def two_mut(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 2\n"
        "def main():\n"
        "    var fp: def(mut *args: *IntPair) thin -> None = two_mut\n"
        "    var u: Int = 1\n"
        '    fp(u, "bad")\n'
    )
    var r_nat = _check_src(neg_arg_ty, "b14a_neg_arg_ty.mojo")
    assert_equal(r_nat[0], 1)
    assert_true(_has_code(r_nat[2], "type-mismatch"))


def test_b14b_fn_arg_infer_only_return_type() raises:
    # Positive: both single-overload and multi-overload methods infer `//` return type `O`
    var pos_src = String(
        "struct ResOne[T: Movable & Deinitable, E: Movable & Deinitable](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    var val: Self.T\n"
        "    def __init__(out self, var val: Self.T):\n"
        "        self.val = val^\n"
        "    def map[O: Movable & Deinitable, //](\n"
        "        var self, func: def(var Self.T) thin -> O\n"
        "    ) -> ResOne[O, Self.E]:\n"
        "        return ResOne[O, Self.E](func(self.val^))\n\n"
        "struct ResTwo[T: Movable & Deinitable, E: Movable & Deinitable](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    var val: Self.T\n"
        "    def __init__(out self, var val: Self.T):\n"
        "        self.val = val^\n"
        "    def map[O: Movable & Deinitable, //](\n"
        "        var self, func: def(var Self.T) thin -> O\n"
        "    ) -> ResTwo[O, Self.E]:\n"
        "        return ResTwo[O, Self.E](func(self.val^))\n"
        "    def map[O: Movable & Deinitable, //](\n"
        "        var self, func: def(var Self.T) raises thin -> O\n"
        "    ) raises -> ResTwo[O, Self.E]:\n"
        "        return ResTwo[O, Self.E](func(self.val^))\n\n"
        "def double_int(var x: Int) -> Int:\n"
        "    return x * 2\n\n"
        "def int_to_str(var x: Int) -> String:\n"
        '    return String("ok")\n\n'
        "def main():\n"
        "    var r1 = ResOne[Int, String](10)\n"
        "    var r2 = r1^.map(double_int)\n"
        "    var r3 = r2^.map(int_to_str)\n"
        "    _ = len(r3.val)\n"
        "    var t1 = ResTwo[Int, String](10)\n"
        "    var t2 = t1^.map(double_int)\n"
        "    _ = t2.val + 1\n"
    )
    var r_pos = _check_src(pos_src, "b14b_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: callback argument type mismatch (`Self.T` is Int, callback takes String)
    var neg_arg = String(
        "struct ResOne[T: Movable & Deinitable, E: Movable & Deinitable](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    var val: Self.T\n"
        "    def __init__(out self, var val: Self.T):\n"
        "        self.val = val^\n"
        "    def map[O: Movable & Deinitable, //](\n"
        "        var self, func: def(var Self.T) thin -> O\n"
        "    ) -> ResOne[O, Self.E]:\n"
        "        return ResOne[O, Self.E](func(self.val^))\n\n"
        "def takes_str(var s: String) -> Int:\n"
        "    return len(s)\n\n"
        "def main():\n"
        "    var r1 = ResOne[Int, String](10)\n"
        "    var _bad = r1^.map(takes_str)\n"
    )
    var r_na = _check_src(neg_arg, "b14b_neg_arg.mojo")
    assert_equal(r_na[0], 1)
    assert_true(_has_code(r_na[2], "type-mismatch"))

    # Negative 2: inferred `O` violates trait bound `MyTag`
    var neg_bound = String(
        "trait MyTag:\n"
        "    pass\n\n"
        "struct Plain(Movable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "struct ResTag[T: Movable & Deinitable](Movable, Deinitable):\n"
        "    var val: Self.T\n"
        "    def __init__(out self, var val: Self.T):\n"
        "        self.val = val^\n"
        "    def map[O: MyTag & Movable & Deinitable, //](\n"
        "        var self, func: def(var Self.T) thin -> O\n"
        "    ) -> ResTag[O]:\n"
        "        return ResTag[O](func(self.val^))\n\n"
        "def make_plain(var x: Int) -> Plain:\n"
        "    return Plain(x)\n\n"
        "def main():\n"
        "    var r = ResTag[Int](1)\n"
        "    var _bad = r^.map(make_plain)\n"
    )
    var r_nb = _check_src(neg_bound, "b14b_neg_bound.mojo")
    assert_equal(r_nb[0], 1)
    assert_true(_has_code(r_nb[2], "trait-not-implemented"))

    # Regression guard: struct fn-param `Self.F` called inside a parameterized method
    # `[p0: Int, p1: String]` MUST keep `Self.O` bound to the struct param (not method param `p1`)
    var self_fn_param_src = String(
        "struct FnWrap[\n    i: Movable & Deinitable,\n    o: Movable &"
        " Deinitable,\n    F: def(i) thin -> o,\n]:\n    comptime I = Self.i\n "
        "   comptime O = Self.o\n    @staticmethod\n    def"
        " run_with_method_params[in_orig: ImmOrigin, out_orig: MutOrigin](\n   "
        "     x: Self.I\n    ) -> Self.O:\n        return Self.F(x)\n"
    )
    var r_sfp = _check_src(self_fn_param_src, "b14b_self_fn_param.mojo")
    assert_equal(r_sfp[0], 0)
    assert_equal(r_sfp[1], 0)


def test_b15a_param_list_length_where() raises:
    # Positive: ParameterList[vals.values].length > 0 and TypeList[Args.values].length > 0
    var pos_src = String(
        "from std.builtin.variadics import ParameterList, TypeList\n\n"
        "def sum_pack[scale: Int, //, *vals: Int](base: Int) -> Int where"
        " ParameterList[vals.values].length > 0:\n"
        "    return base + scale\n\n"
        "def count_types[*Args: AnyType]() -> Int where"
        " TypeList[Args.values].length == 2:\n"
        "    return 2\n\n"
        "def main():\n"
        "    _ = sum_pack[scale=2, 3, 4, 5](1)\n"
        "    _ = count_types[Int, String]()\n"
    )
    var r_pos = _check_src(pos_src, "b15a_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: length > 5 violated when 3 values passed
    var neg_gt5 = String(
        "from std.builtin.variadics import ParameterList\n\n"
        "def sum_gt5[scale: Int, //, *vals: Int](base: Int) -> Int where"
        " ParameterList[vals.values].length > 5:\n"
        "    return base + scale\n\n"
        "def main():\n"
        "    _ = sum_gt5[scale=2, 3, 4, 5](1)\n"
    )
    var r_n5 = _check_src(neg_gt5, "b15a_neg_gt5.mojo")
    assert_equal(r_n5[0], 1)
    assert_true(_has_code(r_n5[2], "where-violated"))

    # Negative 2: empty variadic pack violates length > 0
    var neg_empty = String(
        "from std.builtin.variadics import ParameterList\n\n"
        "def sum_gt0[scale: Int, //, *vals: Int](base: Int) -> Int where"
        " ParameterList[vals.values].length > 0:\n"
        "    return base + scale\n\n"
        "def main():\n"
        "    _ = sum_gt0[scale=2](1)\n"
    )
    var r_ne = _check_src(neg_empty, "b15a_neg_empty.mojo")
    assert_equal(r_ne[0], 1)
    assert_true(_has_code(r_ne[2], "where-violated"))

    # Negative 3: TypeList[Args.values].length == 2 violated when 1 type passed
    var neg_tl = String(
        "from std.builtin.variadics import TypeList\n\n"
        "def count_types[*Args: AnyType]() -> Int where"
        " TypeList[Args.values].length == 2:\n"
        "    return 2\n\n"
        "def main():\n"
        "    _ = count_types[Int]()\n"
    )
    var r_ntl = _check_src(neg_tl, "b15a_neg_tl.mojo")
    assert_equal(r_ntl[0], 1)
    assert_true(_has_code(r_ntl[2], "where-violated"))


def test_b15b_typelist_pack_subscript_args() raises:
    # Positive: Args[0] and Args[1] reduce cleanly in param and return types
    var pos_src = String(
        "@fieldwise_init\n"
        "struct Boxed[T: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable,"
        " Deinitable):\n"
        "    var value: Self.T\n\n"
        "def map_first[*Args: ImplicitlyCopyable & Deinitable](element:"
        " Args[0]) -> Boxed[Args[0]]:\n"
        "    return Boxed[Args[0]](element)\n\n"
        "def map_second[*Args: ImplicitlyCopyable & Deinitable](element:"
        " Args[1]) -> Boxed[Args[1]]:\n"
        "    return Boxed[Args[1]](element)\n\n"
        "def main():\n"
        "    var b0 = map_first[Int, String](42)\n"
        '    var b1 = map_second[Int, String](String("hi"))\n'
        "    _ = b0.value + len(b1.value)\n"
    )
    var r_pos = _check_src(pos_src, "b15b_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: Args[0] expects Int, passed StringLiteral -> type-mismatch
    var neg0 = String(
        "@fieldwise_init\n"
        "struct Boxed[T: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable,"
        " Deinitable):\n"
        "    var value: Self.T\n\n"
        "def map_first[*Args: ImplicitlyCopyable & Deinitable](element:"
        " Args[0]) -> Boxed[Args[0]]:\n"
        "    return Boxed[Args[0]](element)\n\n"
        "def main():\n"
        '    _ = map_first[Int, String]("bad")\n'
    )
    var r_n0 = _check_src(neg0, "b15b_neg0.mojo")
    assert_equal(r_n0[0], 1)
    assert_true(_has_code(r_n0[2], "type-mismatch"))

    # Negative 2: Args[1] expects String, passed Int -> type-mismatch
    var neg1 = String(
        "@fieldwise_init\n"
        "struct Boxed[T: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable,"
        " Deinitable):\n"
        "    var value: Self.T\n\n"
        "def map_second[*Args: ImplicitlyCopyable & Deinitable](element:"
        " Args[1]) -> Boxed[Args[1]]:\n"
        "    return Boxed[Args[1]](element)\n\n"
        "def main():\n"
        "    _ = map_second[Int, String](99)\n"
    )
    var r_n1 = _check_src(neg1, "b15b_neg1.mojo")
    assert_equal(r_n1[0], 1)
    assert_true(_has_code(r_n1[2], "type-mismatch"))


def test_b15c_typelist_map_infer_only_and_unbound_member_alias() raises:
    # Positive: TypeList[Args.values].map[ToTrait=AnyType, WrapBox]()[0]
    var pos_src = String(
        "from std.builtin.variadics import TypeList\n\n"
        "@fieldwise_init\n"
        "struct Boxed[T: Copyable & Deinitable](Copyable, Deinitable):\n"
        "    var val: Self.T\n\n"
        "comptime WrapBox[T: Copyable & Deinitable] = Boxed[T]\n\n"
        "def build_mapped[*Args: Copyable & Deinitable](first: Boxed[Args[0]])"
        " -> TypeList[Args.values].map[ToTrait=AnyType, WrapBox]()[0]:\n"
        "    return first\n\n"
        "def main():\n"
        "    var b = build_mapped[Int, String](Boxed[Int](7))\n"
        "    _ = b.val + 1\n"
    )
    var r_pos = _check_src(pos_src, "b15c_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: genuine unbound explicit outer param MUST still emit param-unbound-member-alias
    var neg_src = String(
        "struct Outer2[T: AnyType]:\n"
        "    comptime M = Self.T\n\n"
        "def main():\n"
        "    var _bad: Outer2.M = 1\n"
    )
    var r_neg = _check_src(neg_src, "b15c_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "param-unbound-member-alias"))


def test_b16_conditional_conformance_ancestor_and_inherited_default() raises:
    # Positive: J == Int satisfies ChildTag(ParentTag), and assumed `where J == Int` defers cleanly
    var pos_anc = String(
        "trait ParentTag:\n"
        "    pass\n\n"
        "trait ChildTag(ParentTag):\n"
        "    pass\n\n"
        "struct CondBox10[\n"
        "    A: AnyType, B: AnyType, C: AnyType, D: AnyType, E: AnyType,\n"
        "    F: AnyType, G: AnyType, H: AnyType, I: AnyType, J: AnyType,\n"
        "](ChildTag where J == Int, Movable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "def need_parent[T: ParentTag & Deinitable](var v: T):\n"
        "    pass\n\n"
        "def ok_concrete[\n"
        "    A: AnyType, B: AnyType, C: AnyType, D: AnyType, E: AnyType,\n"
        "    F: AnyType, G: AnyType, H: AnyType, I: AnyType,\n"
        "](var b: CondBox10[A, B, C, D, E, F, G, H, I, Int]):\n"
        "    need_parent(b^)\n\n"
        "def ok_assumed[\n"
        "    A: AnyType, B: AnyType, C: AnyType, D: AnyType, E: AnyType,\n"
        "    F: AnyType, G: AnyType, H: AnyType, I: AnyType, J: AnyType,\n"
        "](var b: CondBox10[A, B, C, D, E, F, G, H, I, J]) where J == Int:\n"
        "    need_parent(b^)\n"
    )
    var r_pa = _check_src(pos_anc, "b16_pos_anc.mojo")
    assert_equal(r_pa[0], 0)
    assert_equal(r_pa[1], 0)

    # Negative: symbolic A..I with concrete failing J = String MUST emit trait-not-implemented
    var neg_anc = String(
        "trait ParentTag:\n"
        "    pass\n\n"
        "trait ChildTag(ParentTag):\n"
        "    pass\n\n"
        "struct CondBox10[\n"
        "    A: AnyType, B: AnyType, C: AnyType, D: AnyType, E: AnyType,\n"
        "    F: AnyType, G: AnyType, H: AnyType, I: AnyType, J: AnyType,\n"
        "](ChildTag where J == Int, Movable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "def need_parent[T: ParentTag & Deinitable](var v: T):\n"
        "    pass\n\n"
        "def bad_concrete[\n"
        "    A: AnyType, B: AnyType, C: AnyType, D: AnyType, E: AnyType,\n"
        "    F: AnyType, G: AnyType, H: AnyType, I: AnyType,\n"
        "](var b: CondBox10[A, B, C, D, E, F, G, H, I, String]):\n"
        "    need_parent(b^)\n"
    )
    var r_na = _check_src(neg_anc, "b16_neg_anc.mojo")
    assert_equal(r_na[0], 1)
    assert_true(_has_code(r_na[2], "trait-not-implemented"))

    # Positive & Negative: inherited default method `Copyable.copy` gated by conditional
    # `Copyable where Ts.all_conforms_to[Copyable]()`
    var pos_copy = String(
        "struct OneOfLike[*Ts: Movable & Deinitable](\n"
        "    Copyable where Ts.all_conforms_to[Copyable](),\n"
        "    Movable,\n"
        "    Deinitable,\n"
        "):\n"
        "    var tag: Int\n"
        "    def __init__(out self, tag: Int):\n"
        "        self.tag = tag\n"
        "    def __init__(out self, *, copy: Self) where"
        " Self.Ts.all_conforms_to[Copyable]():\n"
        "        self.tag = copy.tag\n\n"
        "def main():\n"
        "    var a = OneOfLike[Int, String](1)\n"
        "    var b = a.copy()\n"
        "    _ = b.tag\n"
    )
    var r_pc = _check_src(pos_copy, "b16_pos_copy.mojo")
    assert_equal(r_pc[0], 0)
    assert_equal(r_pc[1], 0)

    var neg_copy = String(
        "struct NonCopy(Movable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "struct OneOfLike[*Ts: Movable & Deinitable](\n"
        "    Copyable where Ts.all_conforms_to[Copyable](),\n"
        "    Movable,\n"
        "    Deinitable,\n"
        "):\n"
        "    var tag: Int\n"
        "    def __init__(out self, tag: Int):\n"
        "        self.tag = tag\n"
        "    def __init__(out self, *, copy: Self) where"
        " Self.Ts.all_conforms_to[Copyable]():\n"
        "        self.tag = copy.tag\n\n"
        "def main():\n"
        "    var a = OneOfLike[Int, NonCopy](1)\n"
        "    var b = a.copy()\n"
        "    _ = b.tag\n"
    )
    var r_nc = _check_src(neg_copy, "b16_neg_copy.mojo")
    assert_equal(r_nc[0], 1)
    assert_true(_has_code(r_nc[2], "unsatisfied-where"))
    assert_true(_has_substr(r_nc[3], "Copyable"))


def test_r2_rev_block_1_dag_memoized_fn_type_u511() raises:
    # REV-BLOCK-1: 20-level diamond (2^19 = 524,288 paths) inside fn_type
    # MUST run in O(|V|) without exponential blowup for both call_only and apply[O, //]
    var src = String(
        "struct Pair[A: Copyable & Movable & Deinitable, B: Copyable & Movable"
        " & Deinitable](Copyable, Movable, Deinitable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n"
        "    def __init__(out self, var a: Self.A, var b: Self.B):\n"
        "        self.a = a^\n"
        "        self.b = b^\n"
        "comptime U0 = Int\n"
        "comptime U1 = Pair[U0, U0]\n"
        "comptime U2 = Pair[U1, U1]\n"
        "comptime U3 = Pair[U2, U2]\n"
        "comptime U4 = Pair[U3, U3]\n"
        "comptime U5 = Pair[U4, U4]\n"
        "comptime U6 = Pair[U5, U5]\n"
        "comptime U7 = Pair[U6, U6]\n"
        "comptime U8 = Pair[U7, U7]\n"
        "comptime U9 = Pair[U8, U8]\n"
        "comptime U10 = Pair[U9, U9]\n"
        "comptime U11 = Pair[U10, U10]\n"
        "comptime U12 = Pair[U11, U11]\n"
        "comptime U13 = Pair[U12, U12]\n"
        "comptime U14 = Pair[U13, U13]\n"
        "comptime U15 = Pair[U14, U14]\n"
        "comptime U16 = Pair[U15, U15]\n"
        "comptime U17 = Pair[U16, U16]\n"
        "comptime U18 = Pair[U17, U17]\n"
        "comptime U19 = Pair[U18, U18]\n"
        "def f_u19(x: U19) -> Int:\n"
        "    return 1\n"
        "def call_only(f: def(U19) thin -> Int, x: U19) -> Int:\n"
        "    return f(x)\n"
        "def apply[O: Movable & Deinitable, //](f: def(U19) thin -> O, x: U19)"
        " -> O:\n"
        "    return f(x)\n"
        "def use_both(x: U19) -> Int:\n"
        "    var a = call_only(f_u19, x)\n"
        "    var b = apply(f_u19, x)\n"
        "    return a + b\n"
    )
    var r = _check_src(src, "r2_rev_block_1_u19.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)


def test_r2_gap1_infer_only_bound_reference_and_deduction() raises:
    # Negative 1: MyWrap3[1].M leaves infer_only T unbound (x: Int does not mention T)
    var neg3 = String(
        "struct Box[T: AnyType]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct MyWrap3[T: AnyType, //, x: Int, y: Box[T]]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime X = MyWrap3[1].M\n"
        "    var v: X = 42\n"
        "    _ = v\n"
    )
    var r3 = _check_src(neg3, "r2_gap1_mywrap3_unbound.mojo")
    assert_equal(r3[0], 1)
    assert_true(_has_code(r3[2], "param-unbound-member-alias"))
    assert_true(_has_substr(r3[3], "'T'"))

    # Negative 2: MyWrap2[1].M has NO explicit param mentioning T
    var neg2 = String(
        "struct MyWrap2[T: AnyType, //, x: Int]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime X = MyWrap2[1].M\n"
        "    var v: X = 42\n"
        "    _ = v\n"
    )
    var r2 = _check_src(neg2, "r2_gap1_mywrap2_unbound.mojo")
    assert_equal(r2[0], 1)
    assert_true(_has_code(r2[2], "param-unbound-member-alias"))

    # Positive + type-check: MyWrap3[1, Box[Int]()].M deduces T = Int
    var pos_src = String(
        "struct Box[T: AnyType]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct MyWrap3[T: AnyType, //, x: Int, y: Box[T]]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime X = MyWrap3[1, Box[Int]()].M\n"
        "    var v: X = 42\n"
        "    _ = v + 1\n"
    )
    var rp = _check_src(pos_src, "r2_gap1_mywrap3_pos.mojo")
    assert_equal(rp[0], 0)
    assert_equal(rp[1], 0)

    var bad_ty = String(
        "struct Box[T: AnyType]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct MyWrap3[T: AnyType, //, x: Int, y: Box[T]]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime X = MyWrap3[1, Box[Int]()].M\n"
        '    var bad: X = "not_int"\n'
        "    _ = bad\n"
    )
    var rb = _check_src(bad_ty, "r2_gap1_mywrap3_bad_ty.mojo")
    assert_equal(rb[0], 1)
    assert_true(_has_code(rb[2], "type-mismatch"))


def test_r2_gap2_param_list_conforms_and_mojoc_oneof_parity() raises:
    # GAP-2A: General param_list_val expansion inside type_conforms_to_trait
    var bv_src = String(
        "struct NoEq(Movable, Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "struct BoxVar[*Ts: Movable & Deinitable](Movable, Deinitable):\n"
        "    var tag: Int\n"
        "    def __init__(out self, tag: Int):\n"
        "        self.tag = tag\n"
        "    def __eq__(self, other: Self) -> Bool where"
        " Self.Ts.all_conforms_to[Equatable]():\n"
        "        return self.tag == other.tag\n"
        "def main():\n"
        "    var a = BoxVar[Int, NoEq](1)\n"
        "    var b = BoxVar[Int, NoEq](2)\n"
        "    _ = a.__eq__(b)\n"
        "    _ = a == b\n"
    )
    var r_bv = _check_src(bv_src, "r2_gap2_boxvar.mojo")
    assert_equal(r_bv[0], 1)
    assert_true(_has_code(r_bv[2], "unsatisfied-where"))
    assert_false(_has_code(r_bv[2], "where-inconclusive"))

    comptime CKSUM_20261121 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var motoml_dir = String("/Users/samuel/coding/mojo/motoml/tests")
    if exists(join(motoml_dir, "motoml.mojoc")):
        # GAP-2A on motoml.mojoc: OneOf[Int, NoEq] == and .__eq__
        var eq_src = String(
            "from motoml import OneOf\n"
            "struct NoEq(Movable, Deinitable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    var a = OneOf[Int, NoEq](NoEq(1))\n"
            "    var b = OneOf[Int, NoEq](NoEq(2))\n"
            "    _ = a == b\n"
            "    _ = a.__eq__(b)\n"
        )
        var cfg_eq = CheckerConfig()
        cfg_eq.include_roots.append(motoml_dir.copy())
        cfg_eq.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var r_eq = _check_with_config(cfg_eq, "build/r2_gap2a_eq.mojo", eq_src)
        assert_equal(r_eq[0], 1)
        assert_true(_has_code(r_eq[2], "unsatisfied-where"))
        assert_true(_has_substr(r_eq[3], "Equatable"))

        # GAP-2B on motoml.mojoc: OneOf[Int, NonCopy].copy() and OneOf(copy=o)
        var cp_src = String(
            "from motoml import OneOf\n"
            "struct NonCopy(Movable, Deinitable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    var o = OneOf[Int, NonCopy](NonCopy(1))\n"
            "    var c = o.copy()\n"
            "    var c2 = OneOf[Int, NonCopy](copy=o)\n"
            "    _ = c\n"
            "    _ = c2\n"
        )
        var cfg_cp = CheckerConfig()
        cfg_cp.include_roots.append(motoml_dir.copy())
        cfg_cp.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var r_cp = _check_with_config(cfg_cp, "build/r2_gap2b_cp.mojo", cp_src)
        assert_equal(r_cp[0], 1)
        assert_equal(r_cp[1], 2)
        assert_true(_has_code(r_cp[2], "unsatisfied-where"))
        assert_true(_has_substr(r_cp[3], "Copyable"))

        # GAP-2C on motoml.mojoc: nested OneOf[Int, OneOf[Int, NonCopy]](inner^)
        # MUST construct cleanly (no false comptime-assert-failed) and reject outer.copy()
        var nest_src = String(
            "from motoml import OneOf\n"
            "struct NonCopy(Movable, Deinitable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "def main():\n"
            "    var inner = OneOf[Int, NonCopy](NonCopy(1))\n"
            "    var outer = OneOf[Int, OneOf[Int, NonCopy]](inner^)\n"
            "    var c = outer.copy()\n"
            "    _ = c\n"
        )
        var cfg_n = CheckerConfig()
        cfg_n.include_roots.append(motoml_dir.copy())
        cfg_n.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var r_n = _check_with_config(
            cfg_n, "build/r2_gap2c_nest.mojo", nest_src
        )
        assert_equal(r_n[0], 1)
        assert_equal(r_n[1], 1)
        assert_false(_has_code(r_n[2], "comptime-assert-failed"))
        assert_true(_has_code(r_n[2], "unsatisfied-where"))
        assert_true(_has_substr(r_n[3], "Copyable"))


def test_r2_gap3_mojoc_result_map_and_then_parity() raises:
    comptime CKSUM_20261121 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var motoml_dir = String("/Users/samuel/coding/mojo/motoml/tests")
    if exists(join(motoml_dir, "motoml.mojoc")):
        var pos_src = String(
            "from motoml import Result\n"
            "def _double(var x: Int) -> Int:\n"
            "    return x * 2\n"
            "def _wrap(var x: Int) -> Result[String, String]:\n"
            '    return Result[String, String].Ok(String("ok"))\n'
            "def main():\n"
            "    var r1 = Result[Int, String].Ok(21)\n"
            "    var r2 = r1^.map(_double)\n"
            "    var r3 = r2^.and_then(_wrap)\n"
            "    r3^.forget()\n"
        )
        var cfg_p = CheckerConfig()
        cfg_p.include_roots.append(motoml_dir.copy())
        cfg_p.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var rp = _check_with_config(cfg_p, "build/r2_gap3_pos.mojo", pos_src)
        assert_equal(rp[0], 0)
        assert_equal(rp[1], 0)

        var neg_src = String(
            "from motoml import Result\n"
            "def _bad(var s: String) -> Int:\n"
            "    return len(s)\n"
            "def main():\n"
            "    var r1 = Result[Int, String].Ok(21)\n"
            "    var r2 = r1^.map(_bad)\n"
            "    _ = r2\n"
        )
        var cfg_n = CheckerConfig()
        cfg_n.include_roots.append(motoml_dir.copy())
        cfg_n.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var rn = _check_with_config(cfg_n, "build/r2_gap3_neg.mojo", neg_src)
        assert_equal(rn[0], 1)
        assert_true(rn[1] >= 1)


def test_r2_gap4_unproven_symbolic_conditional_conformances() raises:
    # Unproven inherited default trait method -> where-inconclusive
    var neg_a = String(
        "trait Tr:\n"
        "    def helper(self) -> Int:\n"
        "        return 1\n"
        "struct S[T: AnyType](Tr where T == Int):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "def bad_gen[T: AnyType](x: S[T]) -> Int:\n"
        "    return x.helper()\n"
    )
    var ra = _check_src(neg_a, "r2_gap4_a_neg.mojo")
    assert_equal(ra[0], 1)
    assert_true(_has_code(ra[2], "where-inconclusive"))
    assert_true(_has_substr(ra[3], "lacking evidence to prove correctness"))

    var pos_a = String(
        "trait Tr:\n"
        "    def helper(self) -> Int:\n"
        "        return 1\n"
        "struct S[T: AnyType](Tr where T == Int):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "def ok_gen[T: AnyType](x: S[T]) -> Int where T == Int:\n"
        "    return x.helper()\n"
    )
    var rpa = _check_src(pos_a, "r2_gap4_a_pos.mojo")
    assert_equal(rpa[0], 0)
    assert_equal(rpa[1], 0)

    # Unproven conditional conformance passed to trait-bounded callee -> trait-not-implemented
    var neg_c = String(
        "trait Grand:\n"
        "    pass\n"
        "trait Child(Grand):\n"
        "    pass\n"
        "struct CondBox[T: AnyType, U: AnyType](Child where U == Int):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def need_grand[X: Grand](x: X):\n"
        "    pass\n"
        "def bad_caller[A: AnyType, J: AnyType]():\n"
        "    var c = CondBox[A, J]()\n"
        "    need_grand(c)\n"
    )
    var rc = _check_src(neg_c, "r2_gap4_c_neg.mojo")
    assert_equal(rc[0], 1)
    assert_true(_has_code(rc[2], "trait-not-implemented"))

    var pos_c = String(
        "trait Grand:\n"
        "    pass\n"
        "trait Child(Grand):\n"
        "    pass\n"
        "struct CondBox[T: AnyType, U: AnyType](Child where U == Int):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def need_grand[X: Grand](x: X):\n"
        "    pass\n"
        "def ok_caller[A: AnyType, J: AnyType]() where J == Int:\n"
        "    var c = CondBox[A, J]()\n"
        "    need_grand(c)\n"
    )
    var rpc = _check_src(pos_c, "r2_gap4_c_pos.mojo")
    assert_equal(rpc[0], 0)
    assert_equal(rpc[1], 0)

    # Live motoml.mojoc OneOf[Int, T].copy() parity: unproven T rejected, Copyable T accepted
    comptime CKSUM_20261121 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var motoml_dir = String("/Users/samuel/coding/mojo/motoml/tests")
    if exists(join(motoml_dir, "motoml.mojoc")):
        var neg_b = String(
            "from motoml import OneOf\n"
            "def bad_copy[T: Movable & Deinitable](x: OneOf[Int, T]) ->"
            " OneOf[Int, T]:\n"
            "    return x.copy()\n"
        )
        var cfg_nb = CheckerConfig()
        cfg_nb.include_roots.append(motoml_dir.copy())
        cfg_nb.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var rnb = _check_with_config(cfg_nb, "build/r2_gap4_b_neg.mojo", neg_b)
        assert_equal(rnb[0], 1)
        assert_true(_has_code(rnb[2], "where-inconclusive"))

        var pos_b = String(
            "from motoml import OneOf\n"
            "def ok_copy[T: Copyable & Movable & Deinitable](x: OneOf[Int, T])"
            " -> OneOf[Int, T]:\n"
            "    return x.copy()\n"
        )
        var cfg_pb = CheckerConfig()
        cfg_pb.include_roots.append(motoml_dir.copy())
        cfg_pb.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var rpb = _check_with_config(cfg_pb, "build/r2_gap4_b_pos.mojo", pos_b)
        assert_equal(rpb[0], 0)
        assert_equal(rpb[1], 0)


def test_r2_gap5_struct_variadic_param_list_length_where() raises:
    var neg_empty = String(
        "from std.builtin.variadics import ParameterList\n"
        "struct NonEmpty[*vals: Int] where ParameterList[vals.values].length"
        " > 0:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def main():\n"
        "    var a = NonEmpty[]()\n"
        "    _ = a\n"
    )
    var rne = _check_src(neg_empty, "r2_gap5_empty.mojo")
    assert_equal(rne[0], 1)
    assert_true(_has_code(rne[2], "where-violated"))

    var neg_one = String(
        "from std.builtin.variadics import ParameterList\n"
        "struct NeedsTwo[*vals: Int] where ParameterList[vals.values].length"
        " == 2:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def main():\n"
        "    var a = NeedsTwo[1]()\n"
        "    _ = a\n"
    )
    var rno = _check_src(neg_one, "r2_gap5_one.mojo")
    assert_equal(rno[0], 1)
    assert_true(_has_code(rno[2], "where-violated"))

    var pos_src = String(
        "from std.builtin.variadics import ParameterList\n"
        "struct NonEmpty[*vals: Int] where ParameterList[vals.values].length"
        " > 0:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct NeedsTwo[*vals: Int] where ParameterList[vals.values].length"
        " == 2:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def main():\n"
        "    var a = NonEmpty[1, 2]()\n"
        "    var b = NeedsTwo[1, 2]()\n"
        "    _ = a\n"
        "    _ = b\n"
    )
    var rp = _check_src(pos_src, "r2_gap5_pos.mojo")
    assert_equal(rp[0], 0)
    assert_equal(rp[1], 0)


def test_r2_gap6_indirect_fn_type_mut_mutability_check() raises:
    # Heterogeneous variadic mut pack: rvalue args rejected
    var neg_rval = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "def two_mut(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 2\n"
        "def main():\n"
        "    var fp: def(mut *args: *IntPair) thin -> None = two_mut\n"
        "    fp(1, 2)\n"
    )
    var rr = _check_src(neg_rval, "r2_gap6_rval.mojo")
    assert_equal(rr[0], 1)
    assert_true(_has_code(rr[2], "E-MUTATE-IMMUTABLE"))

    # Heterogeneous variadic mut pack: immutable read params rejected
    var neg_read = String(
        "from std.builtin.variadics import TypeList\n"
        "comptime IntPair = TypeList.of[Trait=AnyType, Int, Int]()\n"
        "def two_mut(mut a: Int, mut b: Int):\n"
        "    a += 1\n"
        "    b += 2\n"
        "def bad_read(x: Int, y: Int):\n"
        "    var fp: def(mut *args: *IntPair) thin -> None = two_mut\n"
        "    fp(x, y)\n"
    )
    var rrd = _check_src(neg_read, "r2_gap6_read.mojo")
    assert_equal(rrd[0], 1)
    assert_true(_has_code(rrd[2], "E-MUTATE-IMMUTABLE"))

    # Plain def(mut Int) thin -> None: rvalue rejected
    var neg_plain = String(
        "def inc(mut a: Int):\n"
        "    a += 1\n"
        "def main():\n"
        "    var fp: def(mut Int) thin -> None = inc\n"
        "    fp(42)\n"
    )
    var rpl = _check_src(neg_plain, "r2_gap6_plain.mojo")
    assert_equal(rpl[0], 1)
    assert_true(_has_code(rpl[2], "E-MUTATE-IMMUTABLE"))


def test_r2_gap7_and_cleanups_struct_args0_fnwrap_obs2_nb2() raises:
    # GAP-7A: struct Head[*Args]: Self.Args[0] field + __init__
    var head_pos = String(
        "struct Head[*Args: Copyable & Movable & Deinitable]:\n"
        "    var first: Self.Args[0]\n"
        "    def __init__(out self, var first: Self.Args[0]):\n"
        "        self.first = first^\n"
        "def main():\n"
        "    var h = Head[Int, String](42)\n"
        "    var ok: Int = h.first\n"
        "    _ = ok\n"
    )
    var rhp = _check_src(head_pos, "r2_gap7a_pos.mojo")
    assert_equal(rhp[0], 0)
    assert_equal(rhp[1], 0)

    var head_neg = String(
        "struct Head[*Args: Copyable & Movable & Deinitable]:\n"
        "    var first: Self.Args[0]\n"
        "    def __init__(out self, var first: Self.Args[0]):\n"
        "        self.first = first^\n"
        "def main():\n"
        "    var h = Head[Int, String](42)\n"
        "    var bad: String = h.first\n"
        "    _ = bad\n"
    )
    var rhn = _check_src(head_neg, "r2_gap7a_neg.mojo")
    assert_equal(rhn[0], 1)
    assert_equal(rhn[1], 1)

    # GAP-7B: FnWrap[Int, String, itos]() instance ctor + parameterized method
    var fnw_src = String(
        "def itos(x: Int) -> String:\n"
        '    return String("ok")\n'
        "struct FnWrap[\n"
        "    i: Movable & Deinitable,\n"
        "    o: Movable & Deinitable,\n"
        "    F: def(i) thin -> o,\n"
        "]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def run_local[p0: Int, p1: String](self, x: Self.i) -> Self.o:\n"
        "        return Self.F(x)\n"
        "def main():\n"
        "    var w = FnWrap[Int, String, itos]()\n"
        '    var s: String = w.run_local[1, "a"](5)\n'
        "    _ = s\n"
    )
    var rfw = _check_src(fnw_src, "r2_gap7b_fnwrap.mojo")
    assert_equal(rfw[0], 0)
    assert_equal(rfw[1], 0)

    # Obs #2: indirect call Self.F(123) displays 'i', not '<type>'
    var obs2_src = String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]:\n"
        "    @staticmethod\n"
        "    def bad() -> Self.o:\n"
        "        return Self.F(123)\n"
    )
    var ro2 = _check_src(obs2_src, "r2_obs2.mojo")
    assert_equal(ro2[0], 1)
    assert_true(_has_substr(ro2[3], "'i'"))
    assert_false(_has_substr(ro2[3], "'<type>'"))

    # Non-Blocking #2: __functions_in_module(1) rejects non-zero arity
    var nb2_src = String("def main():\n    _ = __functions_in_module(1)\n")
    var rnb2 = _check_src(nb2_src, "r2_nb2.mojo")
    assert_equal(rnb2[0], 1)
    assert_true(_has_code(rnb2[2], "too-many-arguments"))


def test_r3_gap1_fnwrap_local_self_f_debruijn_soundness() raises:
    # R2-GAP-1: var g = Self.F must retain FnWrap's i/o param decls and never
    # misbind De Bruijn indices to enclosing method params P / P0 / P1 / p0.
    var neg_misbind = String(
        "struct FnWrap[\n"
        "    i: Copyable & Movable & Deinitable,\n"
        "    o: Copyable & Movable & Deinitable,\n"
        "    F: def(i) thin -> o,\n"
        "](Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def bad_misbind[P: Copyable & Movable & Deinitable](self, y: P)"
        " -> Self.o:\n"
        "        var g = Self.F\n"
        "        return g(y)\n"
        "    def bad_ret[\n"
        "        P0: Copyable & Movable & Deinitable,\n"
        "        P1: Copyable & Movable & Deinitable,\n"
        "    ](self, x: P0) -> P1:\n"
        "        var g = Self.F\n"
        "        return g(x)\n"
        "    def bad_ret_only[\n"
        "        P0: Copyable & Movable & Deinitable,\n"
        "        P1: Copyable & Movable & Deinitable,\n"
        "    ](self, x: Self.i) -> P1:\n"
        "        var g = Self.F\n"
        "        return g(x)\n"
        "    def bad_local[p0: Int](self) -> Self.o:\n"
        "        var g = Self.F\n"
        "        return g(123)\n"
    )
    var r_neg = _check_src(neg_misbind, "r3_gap1_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_equal(r_neg[1], 4)
    assert_true(_has_code(r_neg[2], "type-mismatch"))
    assert_true(_has_substr(r_neg[3], "'P'"))
    assert_true(_has_substr(r_neg[3], "'P0'"))
    assert_true(_has_substr(r_neg[3], "'i'"))
    assert_true(_has_substr(r_neg[3], "'P1'"))
    assert_false(_has_substr(r_neg[3], "'p0'"))

    var pos_src = String(
        "struct FnWrap[\n"
        "    i: Copyable & Movable & Deinitable,\n"
        "    o: Copyable & Movable & Deinitable,\n"
        "    F: def(i) thin -> o,\n"
        "](Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def run_local[a: Int, b: StringLiteral](self, x: Self.i) ->"
        " Self.o:\n"
        "        var g = Self.F\n"
        "        return g(x)\n"
        "    def ok_where[P: Copyable & Movable & Deinitable](self, y: P) ->"
        " Self.o where P == Self.i:\n"
        "        var g = Self.F\n"
        "        return g(y)\n"
        "def itos(x: Int) -> String:\n"
        "    return String(x)\n"
        "def main():\n"
        "    var w = FnWrap[Int, String, itos]()\n"
        '    _ = w.run_local[1, "a"](5)\n'
    )
    var r_pos = _check_src(pos_src, "r3_gap1_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_r3_gap2_unproven_generic_cmp_and_mojoc_src_parity() raises:
    # Self-contained generic BoxVar/BoxC ==, .__eq__, <
    var bv_neg = String(
        "struct BoxVar[*Ts: Movable & Deinitable](\n"
        "    Equatable where Ts.all_conforms_to[Equatable]()\n"
        "):\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = 0\n"
        "    def __eq__(self, other: Self) -> Bool where"
        " Self.Ts.all_conforms_to[Equatable]():\n"
        "        return self.x == other.x\n"
        "struct BoxC[T: Copyable & Movable & Deinitable](\n"
        "    Comparable where conforms_to(T, Comparable)\n"
        "):\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = 0\n"
        "    def __lt__(self, other: Self) -> Bool where conforms_to(Self.T,"
        " Comparable):\n"
        "        return self.x < other.x\n"
        "    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T,"
        " Comparable):\n"
        "        return self.x == other.x\n"
        "def bad_bv[T: Movable & Deinitable](a: BoxVar[Int, T], b:"
        " BoxVar[Int, T]) -> Bool:\n"
        "    return a == b\n"
        "def bad_bv_d[T: Movable & Deinitable](a: BoxVar[Int, T], b:"
        " BoxVar[Int, T]) -> Bool:\n"
        "    return a.__eq__(b)\n"
        "def bad_bc[T: Copyable & Movable & Deinitable](a: BoxC[T], b:"
        " BoxC[T]) -> Bool:\n"
        "    return a < b\n"
        "def ok_all[T: Copyable & Movable & Deinitable & Equatable &"
        " Comparable](\n"
        "    a: BoxVar[Int, T], b: BoxVar[Int, T], c: BoxC[T], d: BoxC[T]\n"
        ") -> Bool:\n"
        "    return (a == b) and a.__eq__(b) and (c < d)\n"
    )
    var r_bv = _check_src(bv_neg, "r3_gap2_bv.mojo")
    assert_equal(r_bv[0], 1)
    assert_equal(r_bv[1], 3)
    assert_true(_has_code(r_bv[2], "where-inconclusive"))

    # Live std.mojoc: Optional[T] == / !=, List[T] ==, Tuple[Int, T] ==, plus Optional[T] == None
    var std_src = String(
        "def bad_opt_eq[T: Copyable & Movable & Deinitable](a: Optional[T], b:"
        " Optional[T]) -> Bool:\n"
        "    return a == b\n"
        "def bad_opt_ne[T: Copyable & Movable & Deinitable](a: Optional[T], b:"
        " Optional[T]) -> Bool:\n"
        "    return a != b\n"
        "def bad_list_eq[T: Copyable & Movable & Deinitable](a: List[T], b:"
        " List[T]) -> Bool:\n"
        "    return a == b\n"
        "def bad_tup_eq[T: Copyable & Movable & Deinitable](a: Tuple[Int, T],"
        " b: Tuple[Int, T]) -> Bool:\n"
        "    return a == b\n"
        "def ok_none[T: Copyable & Movable & Deinitable](a: Optional[T]) ->"
        " Bool:\n"
        "    return (a == None) and (a != None)\n"
        "def ok_eq[T: Copyable & Movable & Deinitable & Equatable](\n"
        "    o1: Optional[T], o2: Optional[T], l1: List[T], l2: List[T],\n"
        "    t1: Tuple[Int, T], t2: Tuple[Int, T],\n"
        ") -> Bool:\n"
        "    return (o1 == o2) and (o1 != o2) and (l1 == l2) and (t1 == t2)\n"
    )
    var r_std = _check_src(std_src, "r3_gap2_std.mojo")
    assert_equal(r_std[0], 1)
    assert_equal(r_std[1], 4)
    assert_true(_has_code(r_std[2], "where-inconclusive"))

    # Live motoml/src vs motoml.mojoc exact parity on OneOf[Int, T] ==, !=, .__eq__, .__ne__
    comptime CKSUM_20261121 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var motoml_root = String("/Users/samuel/coding/mojo/motoml")
    var motoml_tests = String("/Users/samuel/coding/mojo/motoml/tests")
    if exists(join(motoml_root, "src/types/one_of.mojo")):
        var src_oneof = String(
            "from src.types.one_of import OneOf\n"
            "def b1[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a == b\n"
            "def b2[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a != b\n"
            "def b3[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a.__eq__(b)\n"
            "def b4[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a.__ne__(b)\n"
            "def ok[T: Movable & Deinitable & Equatable](a: OneOf[Int, T], b:"
            " OneOf[Int, T]) -> Bool:\n"
            "    return (a == b) and (a != b) and a.__eq__(b) and a.__ne__(b)\n"
        )
        var cfg_s = CheckerConfig()
        cfg_s.include_roots.append(motoml_root.copy())
        var rs = _check_with_config(cfg_s, "build/r3_gap2_src.mojo", src_oneof)
        assert_equal(rs[0], 1)
        assert_equal(rs[1], 4)
        assert_true(_has_code(rs[2], "where-inconclusive"))

    if exists(join(motoml_tests, "motoml.mojoc")):
        var mj_oneof = String(
            "from motoml import OneOf\n"
            "def b1[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a == b\n"
            "def b2[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a != b\n"
            "def b3[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a.__eq__(b)\n"
            "def b4[T: Movable & Deinitable](a: OneOf[Int, T], b: OneOf[Int,"
            " T]) -> Bool:\n"
            "    return a.__ne__(b)\n"
            "def ok[T: Movable & Deinitable & Equatable](a: OneOf[Int, T], b:"
            " OneOf[Int, T]) -> Bool:\n"
            "    return (a == b) and (a != b) and a.__eq__(b) and a.__ne__(b)\n"
        )
        var cfg_m = CheckerConfig()
        cfg_m.include_roots.append(motoml_tests.copy())
        cfg_m.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var rm = _check_with_config(cfg_m, "build/r3_gap2_mojoc.mojo", mj_oneof)
        assert_equal(rm[0], 1)
        assert_equal(rm[1], 4)
        assert_true(_has_code(rm[2], "where-inconclusive"))


def test_r3_gap3_fn_typed_value_param_bounds() raises:
    var src = String(
        "struct FnWrap[\n"
        "    i: Copyable & Movable & Deinitable,\n"
        "    o: Copyable & Movable & Deinitable,\n"
        "    F: def(i) thin -> o,\n"
        "](Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    @staticmethod\n"
        "    def run(x: Self.i) -> Self.o:\n"
        "        return Self.F(x)\n"
        "def itos(x: Int) -> String:\n"
        "    return String(x)\n"
        "def wrong_fn(x: String) -> Int:\n"
        "    return x.byte_length()\n"
        "def wrong_ret(x: Int) -> Int:\n"
        "    return x\n"
        "def takes_mut(mut x: Int) -> String:\n"
        "    return String(x)\n"
        "def apply_p[\n"
        "    i: Copyable & Movable & Deinitable,\n"
        "    o: Copyable & Movable & Deinitable,\n"
        "    F: def(i) thin -> o,\n"
        "](x: i) -> o:\n"
        "    return F(x)\n"
        "def take_ok(w: FnWrap[Int, String, itos]):\n"
        "    pass\n"
        "def take_bad(w: FnWrap[Int, String, wrong_fn]):\n"
        "    pass\n"
        "def main():\n"
        "    var ok = FnWrap[Int, String, itos]()\n"
        "    _ = FnWrap[Int, String, itos].run(5)\n"
        "    _ = apply_p[Int, String, itos](5)\n"
        "    _ = ok\n"
        "    var b1 = FnWrap[Int, String, wrong_fn]()\n"
        "    var b2 = FnWrap[Int, String, wrong_ret]()\n"
        "    var b3 = FnWrap[Int, String, takes_mut]()\n"
        "    _ = FnWrap[Int, String, wrong_fn].run(5)\n"
        "    _ = apply_p[Int, String, wrong_fn](5)\n"
        "    _ = b1\n"
        "    _ = b2\n"
        "    _ = b3\n"
    )
    var r = _check_src(src, "r3_gap3_fnwrap.mojo")
    assert_equal(r[0], 1)
    assert_equal(r[1], 6)
    assert_true(_has_code(r[2], "type-mismatch"))
    assert_true(_has_substr(r[3], "parameter 'F'"))


def test_r3_gap4_mojoc_result_map_raising_parity() raises:
    comptime CKSUM_20261121 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    var motoml_dir = String("/Users/samuel/coding/mojo/motoml/tests")
    if exists(join(motoml_dir, "motoml.mojoc")):
        var pos_src = String(
            "from motoml import Result\n"
            "def ok_raises(var x: Int) raises -> Int:\n"
            "    return x * 2\n"
            "def main() raises:\n"
            "    var r1 = Result[Int, Error].Ok(21)\n"
            "    var r2 = r1^.map(ok_raises)\n"
            "    _ = r2^.unsafe_take_value()\n"
        )
        var cfg_p = CheckerConfig()
        cfg_p.include_roots.append(motoml_dir.copy())
        cfg_p.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var rp = _check_with_config(cfg_p, "build/r3_gap4_pos.mojo", pos_src)
        assert_equal(rp[0], 0)
        assert_equal(rp[1], 0)

        var unhand_src = String(
            "from motoml import Result\n"
            "def ok_raises(var x: Int) raises -> Int:\n"
            "    return x * 2\n"
            "def main():\n"
            "    var r1 = Result[Int, Error].Ok(21)\n"
            "    var r2 = r1^.map(ok_raises)\n"
            "    _ = r2^.unsafe_take_value()\n"
        )
        var cfg_u = CheckerConfig()
        cfg_u.include_roots.append(motoml_dir.copy())
        cfg_u.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var ru = _check_with_config(
            cfg_u, "build/r3_gap4_unhand.mojo", unhand_src
        )
        assert_equal(ru[0], 1)
        assert_true(_has_code(ru[2], "E-UNHANDLED-RAISES"))

        var bad_at_src = String(
            "from motoml import Result\n"
            "def bad_raises(var x: Int) raises -> Result[Int, Error]:\n"
            "    return Result[Int, Error].Ok(x * 2)\n"
            "def main() raises:\n"
            "    var r1 = Result[Int, Error].Ok(21)\n"
            "    var r2 = r1^.and_then(bad_raises)\n"
            "    _ = r2^.unsafe_take_value()\n"
        )
        var cfg_b = CheckerConfig()
        cfg_b.include_roots.append(motoml_dir.copy())
        cfg_b.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var rb = _check_with_config(
            cfg_b, "build/r3_gap4_bad_at.mojo", bad_at_src
        )
        assert_equal(rb[0], 1)
        assert_true(rb[1] >= 1)


def test_r3_gap5_infer_only_deduce_mismatch_conflict_dag_fn() raises:
    # 5a: wrong explicit arg type for y: Box[T] -> type-mismatch
    var src_5a = String(
        "struct Box[T: AnyType](ImplicitlyCopyable, Copyable, Movable,"
        " Deinitable):\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "struct MyWrap3[T: AnyType, //, x: Int, y: Box[T]]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime X = MyWrap3[1, 123].M\n"
    )
    var r5a = _check_src(src_5a, "r3_gap5a.mojo")
    assert_equal(r5a[0], 1)
    assert_true(r5a[1] >= 1)

    # 5b: conflicting // deductions A=Int vs A=String -> type-mismatch
    var src_5b = String(
        "struct Box[T: AnyType](ImplicitlyCopyable, Copyable, Movable,"
        " Deinitable):\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "struct Pair[A: AnyType, B: AnyType](ImplicitlyCopyable, Copyable,"
        " Movable, Deinitable):\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "struct Chain[A: AnyType, B: AnyType, //, x: Box[A], y: Pair[A, B]]:\n"
        "    comptime M = Self.B\n"
        "def main():\n"
        "    comptime X = Chain[Box[Int](), Pair[String, Float64]()].M\n"
    )
    var r5b = _check_src(src_5b, "r3_gap5b.mojo")
    assert_equal(r5b[0], 1)
    assert_true(_has_code(r5b[2], "type-mismatch"))

    # 5c: DAG-memoized WrapDeep[Pair[String, U10]()].M deduces T = String
    var src_5c = String(
        "struct Pair[A: AnyType, B: AnyType](ImplicitlyCopyable, Copyable,"
        " Movable, Deinitable):\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "comptime U0 = Pair[Int, Int]\n"
        "comptime U1 = Pair[U0, U0]\n"
        "comptime U2 = Pair[U1, U1]\n"
        "comptime U3 = Pair[U2, U2]\n"
        "comptime U4 = Pair[U3, U3]\n"
        "comptime U5 = Pair[U4, U4]\n"
        "comptime U6 = Pair[U5, U5]\n"
        "comptime U7 = Pair[U6, U6]\n"
        "comptime U8 = Pair[U7, U7]\n"
        "comptime U9 = Pair[U8, U8]\n"
        "comptime U10 = Pair[U9, U9]\n"
        "struct WrapDeep[T: AnyType, //, p: Pair[T, U10]]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime X = WrapDeep[Pair[String, U10]()].M\n"
        '    var ok: X = "hi"\n'
        "    var bad: X = 123\n"
        "    _ = ok\n"
        "    _ = bad\n"
    )
    var r5c = _check_src(src_5c, "r3_gap5c.mojo")
    assert_equal(r5c[0], 1)
    assert_equal(r5c[1], 1)

    # 5d: fn_type / generator_val deduction FnInfer[take_str].M -> String + conflict check
    var src_5d = String(
        "struct FnInfer[T: AnyType, //, F: def(T) thin -> Int]:\n"
        "    comptime M = Self.T\n"
        "def take_str(s: String) -> Int:\n"
        "    return s.byte_length()\n"
        "def main():\n"
        "    comptime X = FnInfer[take_str].M\n"
        '    var ok: X = "hi"\n'
        "    var bad: X = 123\n"
        "    _ = ok\n"
        "    _ = bad\n"
    )
    var r5d = _check_src(src_5d, "r3_gap5d.mojo")
    assert_equal(r5d[0], 1)
    assert_equal(r5d[1], 1)

    var src_5d_conf = String(
        "struct FnConflict[T: AnyType, //, F: def(T) thin -> T]:\n"
        "    comptime M = Self.T\n"
        "def itos(x: Int) -> String:\n"
        "    return String(x)\n"
        "def main():\n"
        "    comptime X = FnConflict[itos].M\n"
    )
    var r5dc = _check_src(src_5d_conf, "r3_gap5d_conf.mojo")
    assert_equal(r5dc[0], 1)
    assert_true(_has_code(r5dc[2], "type-mismatch"))


def test_r4_gap1_dag_memoized_n511_unify_and_comptime() raises:
    # R3-GAP-1 / REV-R3-BLOCK-1(1): O(|V|) DAG memoization at N=511 across
    # _ct_types_match_concrete, SolverContext.unify, and ParamMatcher.
    var none_hdr = String(
        "struct Pair[A: AnyType, B: AnyType](Movable, Deinitable):\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "comptime A0 = NoneType\n"
        "comptime B0 = type_of(None)\n"
    )
    for i in range(1, 512):
        none_hdr += String(
            "comptime A", i, " = Pair[A", i - 1, ", A", i - 1, "]\n"
        )
        none_hdr += String(
            "comptime B", i, " = Pair[B", i - 1, ", B", i - 1, "]\n"
        )
    none_hdr += String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]:\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def take_b(x: B511) -> Int:\n"
        "    return 0\n"
    )
    var none_ct = (
        none_hdr + "def main():\n    comptime X = FnWrap[A511, Int, take_b].M\n"
    )
    var r_nct = _check_src(none_ct, "r4_gap1_none_ct_511.mojo")
    assert_equal(r_nct[0], 0)
    assert_equal(r_nct[1], 0)

    var none_ctor = (
        none_hdr
        + "def main():\n    var w = FnWrap[A511, Int, take_b]()\n    _ = w\n"
    )
    var r_nctor = _check_src(none_ctor, "r4_gap1_none_ctor_511.mojo")
    assert_equal(r_nctor[0], 0)
    assert_equal(r_nctor[1], 0)

    var none_dir = (
        none_hdr + "def main():\n    var x: A511 = B511()\n    _ = x\n"
    )
    var r_ndir = _check_src(none_dir, "r4_gap1_none_dir_511.mojo")
    assert_equal(r_ndir[0], 0)
    assert_equal(r_ndir[1], 0)

    # Box[1] vs Box[2] at N=511 must reject with type-mismatch in O(|V|)
    var box_hdr = String(
        "struct Box[N: Int]:\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "struct Pair[A: AnyType, B: AnyType]:\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "comptime A0 = Box[1]\n"
        "comptime B0 = Box[2]\n"
    )
    for i in range(1, 512):
        box_hdr += String(
            "comptime A", i, " = Pair[A", i - 1, ", A", i - 1, "]\n"
        )
        box_hdr += String(
            "comptime B", i, " = Pair[B", i - 1, ", B", i - 1, "]\n"
        )
    box_hdr += String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]:\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def take_b(x: B511) -> Int:\n"
        "    return 0\n"
    )
    var box_ct = (
        box_hdr + "def main():\n    comptime X = FnWrap[A511, Int, take_b].M\n"
    )
    var r_bct = _check_src(box_ct, "r4_gap1_box_ct_511.mojo")
    assert_equal(r_bct[0], 1)
    assert_true(_has_code(r_bct[2], "type-mismatch"))

    # u511_fnwrap_comptime_only & u511_fnwrap_ctor_only with --disable-prebuilt-packages
    var u_hdr = String(
        "struct Pair[A: AnyType, B: AnyType](ImplicitlyCopyable, Copyable,"
        " Movable, Deinitable):\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = 0\n"
        "comptime U0 = Pair[Int, Int]\n"
    )
    for i in range(1, 512):
        u_hdr += String(
            "comptime U", i, " = Pair[U", i - 1, ", U", i - 1, "]\n"
        )
    u_hdr += String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]:\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def take_u(x: U511) -> Int:\n"
        "    return 0\n"
    )
    var u_ct = (
        u_hdr + "def main():\n    comptime X = FnWrap[U511, Int, take_u].M\n"
    )
    var u_ctor = (
        u_hdr
        + "def main():\n    var w = FnWrap[U511, Int, take_u]()\n    _ = w\n"
    )

    var cfg_np = CheckerConfig()
    cfg_np.disable_prebuilt_packages = True
    var t0 = perf_counter_ns()
    _ = _check_with_config(cfg_np, "build/r4_u511_ct_np.mojo", u_ct)
    var dt_ct_ms = (perf_counter_ns() - t0) // 1_000_000
    assert_true(dt_ct_ms < 500)

    var t1 = perf_counter_ns()
    _ = _check_with_config(cfg_np, "build/r4_u511_ctor_np.mojo", u_ctor)
    var dt_ctor_ms = (perf_counter_ns() - t1) // 1_000_000
    assert_true(dt_ctor_ms < 500)

    var r_uct_std = _check_src(u_ct, "r4_u511_ct_std.mojo")
    assert_equal(r_uct_std[0], 0)
    var r_uctor_std = _check_src(u_ctor, "r4_u511_ctor_std.mojo")
    assert_equal(r_uctor_std[0], 0)


def test_r4_gap2_inherited_default_cmp_ops_conditional_conformance() raises:
    # R3-GAP-2: inherited default trait comparison operators (!=, <=, >, >=) on
    # generic conditional-conformance structs must match direct .__ne__/.__le__ calls.
    var neg_gen = String(
        "struct BoxVar[*Ts: Movable & Deinitable](\n"
        "    Equatable where Ts.all_conforms_to[Equatable]()\n"
        "):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def __eq__(self, other: Self) -> Bool where"
        " Self.Ts.all_conforms_to[Equatable]():\n"
        "        return True\n"
        "struct BoxC[T: Copyable & Movable & Deinitable](\n"
        "    Comparable where conforms_to(T, Comparable)\n"
        "):\n"
        "    var v: Self.T\n"
        "    def __init__(out self, var v: Self.T):\n"
        "        self.v = v^\n"
        "    def __lt__(self, other: Self) -> Bool where conforms_to(Self.T,"
        " Comparable):\n"
        "        return False\n"
        "    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T,"
        " Comparable):\n"
        "        return True\n"
        "def bad_bv_ne[T: Movable & Deinitable](a: BoxVar[Int, T], b:"
        " BoxVar[Int, T]) -> Bool:\n"
        "    return a != b\n"
        "def bad_bc_le[T: Copyable & Movable & Deinitable](a: BoxC[T], b:"
        " BoxC[T]) -> Bool:\n"
        "    return a <= b\n"
        "def bad_bc_gt[T: Copyable & Movable & Deinitable](a: BoxC[T], b:"
        " BoxC[T]) -> Bool:\n"
        "    return a > b\n"
        "def bad_bc_ge[T: Copyable & Movable & Deinitable](a: BoxC[T], b:"
        " BoxC[T]) -> Bool:\n"
        "    return a >= b\n"
        "def ok_proven[T: Comparable & Copyable & Movable & Deinitable](\n"
        "    a: BoxVar[Int, T], b: BoxVar[Int, T], c: BoxC[T], d: BoxC[T]\n"
        ") -> Bool:\n"
        "    return (a != b) and (c <= d) and (c > d) and (c >= d)\n"
    )
    var rg = _check_src(neg_gen, "r4_gap2_gen.mojo")
    assert_equal(rg[0], 1)
    assert_equal(rg[1], 4)
    assert_true(_has_code(rg[2], "where-inconclusive"))

    # Concrete violated conditional conformance: unsatisfied-where (not undefined-member)
    var neg_conc = String(
        "struct NoEq(Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct BoxVar[*Ts: Movable & Deinitable](\n"
        "    Equatable where Ts.all_conforms_to[Equatable]()\n"
        "):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def __eq__(self, other: Self) -> Bool where"
        " Self.Ts.all_conforms_to[Equatable]():\n"
        "        return True\n"
        "struct BoxC[T: Copyable & Movable & Deinitable](\n"
        "    Comparable where conforms_to(T, Comparable)\n"
        "):\n"
        "    var v: Self.T\n"
        "    def __init__(out self, var v: Self.T):\n"
        "        self.v = v^\n"
        "    def __lt__(self, other: Self) -> Bool where conforms_to(Self.T,"
        " Comparable):\n"
        "        return False\n"
        "    def __eq__(self, other: Self) -> Bool where conforms_to(Self.T,"
        " Comparable):\n"
        "        return True\n"
        "def main():\n"
        "    var a = BoxVar[Int, NoEq]()\n"
        "    var b = BoxVar[Int, NoEq]()\n"
        "    _ = a != b\n"
        "    var c = BoxC[NoEq](NoEq())\n"
        "    var d = BoxC[NoEq](NoEq())\n"
        "    _ = c <= d\n"
        "    _ = c > d\n"
        "    _ = c >= d\n"
    )
    var rc = _check_src(neg_conc, "r4_gap2_conc.mojo")
    assert_equal(rc[0], 1)
    assert_equal(rc[1], 4)
    assert_true(_has_code(rc[2], "unsatisfied-where"))
    assert_false(_has_code(rc[2], "undefined-member"))


def test_r4_gap3_comptime_fnwrap_and_deduce_infer_only_soundness() raises:
    # 3A: non-type value param mismatch in comptime FnWrap
    var s3a_neg = String(
        "struct Fixed[N: Int]:\n"
        "    pass\n"
        "struct FnWrap[T: AnyType, F: def(T) thin -> Int]:\n"
        "    comptime M = Self.T\n"
        "def takes_fixed_2(x: Fixed[2]) -> Int:\n"
        "    return 2\n"
        "def main():\n"
        "    comptime X = FnWrap[Fixed[1], takes_fixed_2].M\n"
    )
    var r3a_n = _check_src(s3a_neg, "r4_gap3a_neg.mojo")
    assert_equal(r3a_n[0], 1)
    assert_true(_has_code(r3a_n[2], "type-mismatch"))

    var s3a_pos = String(
        "struct Fixed[N: Int]:\n"
        "    pass\n"
        "struct FnWrap[T: AnyType, F: def(T) thin -> Int]:\n"
        "    comptime M = Self.T\n"
        "def takes_fixed_2(x: Fixed[2]) -> Int:\n"
        "    return 2\n"
        "def main():\n"
        "    comptime X = FnWrap[Fixed[2], takes_fixed_2].M\n"
    )
    var r3a_p = _check_src(s3a_pos, "r4_gap3a_pos.mojo")
    assert_equal(r3a_p[0], 0)

    # 3B: raising error type mismatches (bare raises vs MyErr, ErrA vs ErrB, custom Error)
    var s3b_neg = String(
        "struct ErrA(Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct ErrB(Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct FnWrapR[F: def(Int) raises thin -> String]:\n"
        "    comptime M = Int\n"
        "struct FnWrapA[i: AnyType, o: AnyType, F: def(i) raises ErrA thin ->"
        " o]:\n"
        "    comptime M = Self.o\n"
        "def f_err_b(x: Int) raises ErrB -> String:\n"
        "    return String(x)\n"
        "def f_default(x: Int) raises -> String:\n"
        "    return String(x)\n"
        "def main():\n"
        "    comptime X1 = FnWrapR[f_err_b].M\n"
        "    comptime X2 = FnWrapA[Int, String, f_err_b].M\n"
        "    comptime OK = FnWrapR[f_default].M\n"
    )
    var r3b = _check_src(s3b_neg, "r4_gap3b.mojo")
    assert_equal(r3b[0], 1)
    assert_equal(r3b[1], 2)
    assert_true(_has_code(r3b[2], "type-mismatch"))

    # 3C: specialized generic function in comptime FnWrap
    var s3c = String(
        "struct FnWrap[\n"
        "    i: Copyable & Movable & Deinitable,\n"
        "    o: Copyable & Movable & Deinitable,\n"
        "    F: def(i) thin -> o,\n"
        "](Movable, Deinitable):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def gen_bad[T: AnyType](x: T) -> Int:\n"
        "    return 1\n"
        "def gen_ok[T: AnyType](x: T) -> String:\n"
        '    return "ok"\n'
        "def main():\n"
        "    comptime OK = FnWrap[Int, String, gen_ok[Int]].M\n"
        "    comptime BAD = FnWrap[Int, String, gen_bad[Int]].M\n"
    )
    var r3c = _check_src(s3c, "r4_gap3c.mojo")
    assert_equal(r3c[0], 1)
    assert_equal(r3c[1], 1)
    assert_true(_has_code(r3c[2], "type-mismatch"))

    # 3D.1: ChainBA non-type struct param conflict
    var s3d1 = String(
        "struct Arr[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct ChainBA[T: AnyType, //, x: Box[T], y: Box[T]]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime OK = ChainBA[Box[Arr[1]](), Box[Arr[1]]()].M\n"
        "    comptime BAD = ChainBA[Box[Arr[1]](), Box[Arr[2]]()].M\n"
    )
    var r3d1 = _check_src(s3d1, "r4_gap3d1.mojo")
    assert_equal(r3d1[0], 1)
    assert_equal(r3d1[1], 1)
    assert_true(_has_code(r3d1[2], "type-mismatch"))

    # 3D.2: ChainF fn_type conflict
    var s3d2 = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct ChainF[T: AnyType, //, x: Box[T], y: Box[T]]:\n"
        "    comptime M = Self.T\n"
        "def main():\n"
        "    comptime OK = ChainF[Box[def(Int) thin -> Int](), Box[def(Int)"
        " thin -> Int]()].M\n"
        "    comptime BAD = ChainF[Box[def(Int) thin -> Int](), Box[def(String)"
        " thin -> Int]()].M\n"
    )
    var r3d2 = _check_src(s3d2, "r4_gap3d2.mojo")
    assert_equal(r3d2[0], 1)
    assert_equal(r3d2[1], 1)
    assert_true(_has_code(r3d2[2], "type-mismatch"))

    # 3D.3: MyWrap3[1, Int].K rejects non-fn type passed to non-meta value param
    var s3d3 = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct MyWrap3[T: AnyType, //, x: Int, y: Box[T]]:\n"
        "    comptime K = 42\n"
        "def main():\n"
        "    comptime OK = MyWrap3[1, Box[Int]()].K\n"
        "    comptime BAD = MyWrap3[1, Int].K\n"
    )
    var r3d3 = _check_src(s3d3, "r4_gap3d3.mojo")
    assert_equal(r3d3[0], 1)
    assert_equal(r3d3[1], 1)
    assert_true(_has_code(r3d3[2], "type-mismatch"))

    # 3D.4: FnInfer[gen_len[String]].M deduces T = String
    var s3d4 = String(
        "struct FnInfer[T: AnyType, //, F: def(T) thin -> Int]:\n"
        "    comptime M = Self.T\n"
        "def gen_len[U: AnyType](x: U) -> Int:\n"
        "    return 1\n"
        "def main():\n"
        "    comptime X = FnInfer[gen_len[String]].M\n"
        '    var ok: X = "hi"\n'
        "    var bad: X = 123\n"
        "    _ = ok\n"
        "    _ = bad\n"
    )
    var r3d4 = _check_src(s3d4, "r4_gap3d4.mojo")
    assert_equal(r3d4[0], 1)
    assert_equal(r3d4[1], 1)


def test_r5_gap1_fnbox_dag_n511_memo_and_slot_epoch() raises:
    """Round 5 R4-GAP-1: `Box[def(A_{i-1}, A_{i-1}) thin -> Int]` DAGs stay O(|V|)
    at N=511 in both comptime `.M` and ctor `()` with zero stack overflow, and
    slot-bound nested `fn_type`s respect De Bruijn unshifting + slot epochs."""
    var hdr = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct Num[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "comptime A0 = Num[1]\n"
        "comptime B0 = Num[2]\n"
    )
    for i in range(1, 512):
        hdr += String(
            "comptime A",
            i,
            " = Box[def(A",
            i - 1,
            ", A",
            i - 1,
            ") thin -> Int]\n",
        )
        hdr += String(
            "comptime B",
            i,
            " = Box[def(B",
            i - 1,
            ", B",
            i - 1,
            ") thin -> Int]\n",
        )
    hdr += (
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def take_b(x: B511) -> Int:\n"
        "    return 0\n"
    )
    var s_ctor = (
        hdr
        + "def main():\n    var w = FnWrap[A511, Int, take_b]()\n    _ = w\n"
    )
    var t0 = perf_counter_ns()
    var r_ctor = _check_src(s_ctor, "r5_gap1_fnbox_ctor_511.mojo")
    var dt_ctor_ms = Float64(perf_counter_ns() - t0) / 1e6
    assert_equal(r_ctor[0], 1)
    assert_equal(r_ctor[1], 1)
    assert_true(_has_code(r_ctor[2], "type-mismatch"))
    assert_true(dt_ctor_ms < 5000.0)

    var s_ct = (
        hdr + "def main():\n    comptime X = FnWrap[A511, Int, take_b].M\n"
    )
    var r_ct = _check_src(s_ct, "r5_gap1_fnbox_ct_511.mojo")
    assert_equal(r_ct[0], 1)
    assert_equal(r_ct[1], 1)
    assert_true(_has_code(r_ct[2], "type-mismatch"))

    var s_eq = (
        hdr
        + "def take_a(x: A511) -> Int:\n    return 0\n"
        + "def main():\n    var w = FnWrap[A511, Int, take_a]()\n    _ = w\n"
    )
    var r_eq = _check_src(s_eq, "r5_gap1_fnbox_ctor_511_eq.mojo")
    assert_equal(r_eq[0], 0)
    assert_equal(r_eq[1], 0)

    # Slot-epoch soundness + De Bruijn unshift for nested Box[def(T) -> Int]
    var s_slot_ok = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n    def"
        " __init__(out self):\n        pass\nstruct Pair[A: AnyType, B:"
        " AnyType](Copyable, Movable, Deinitable):\n    def __init__(out"
        " self):\n        pass\ndef f[T: AnyType](p: Pair[Box[def(T) thin ->"
        " Int], Box[def(T) thin -> Int]]):\n    pass\ndef main():\n    var p ="
        " Pair[Box[def(Int) thin -> Int], Box[def(Int) thin -> Int]]()\n   "
        " f(p)\n"
    )
    var r_sok = _check_src(s_slot_ok, "r5_gap1_slot_ok.mojo")
    assert_equal(r_sok[0], 0)
    assert_equal(r_sok[1], 0)

    var s_slot_bad = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n    def"
        " __init__(out self):\n        pass\nstruct Pair[A: AnyType, B:"
        " AnyType](Copyable, Movable, Deinitable):\n    def __init__(out"
        " self):\n        pass\ndef f[T: AnyType](p: Pair[Box[def(T) thin ->"
        " Int], Box[def(T) thin -> Int]]):\n    pass\ndef main():\n    var p ="
        " Pair[Box[def(Int) thin -> Int], Box[def(String) thin -> Int]]()\n   "
        " f(p)\n"
    )
    var r_sbad = _check_src(s_slot_bad, "r5_gap1_slot_bad.mojo")
    assert_equal(r_sbad[0], 1)
    assert_equal(r_sbad[1], 1)
    assert_true(_has_code(r_sbad[2], "type-mismatch"))


def test_r5_gap2_kw_default_variadics_box_fn_invariance_none() raises:
    """Round 5 R4-GAP-2A/2B/2C: keyword-specialized leading-default generic fns,
    variadic struct mismatches (Tuple/Variant/VBox) in `.M` & `()`, nested
    `Box[fn_type]` invariance, and `_ct_deduced_types_conflict` `none_type`."""
    # 2A: FnInfer[gen_kw[U=String]].M accepts String, rejects Int
    var s2a_ok = String(
        "struct FnInfer[T: AnyType, //, F: def(T) thin -> Int]:\n"
        "    comptime M = Self.T\n"
        "def gen_kw[A: Int = 1, U: AnyType = Int](x: U) -> Int:\n"
        "    return A\n"
        "def main():\n"
        "    comptime X = FnInfer[gen_kw[U=String]].M\n"
        '    var ok: X = "hi"\n'
        "    _ = ok\n"
    )
    var r2a_ok = _check_src(s2a_ok, "r5_gap2a_infer_ok.mojo")
    assert_equal(r2a_ok[0], 0)
    assert_equal(r2a_ok[1], 0)

    var s2a_bad = String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n   "
        " Movable, Deinitable\n):\n    comptime M = Self.o\n    def"
        " __init__(out self):\n        pass\ndef gen_kw[T: AnyType = Int, U:"
        " ImplicitlyCopyable = String](x: T) -> U:\n    return"
        " rebind[U](1)\ndef main():\n    comptime OK = FnWrap[Int, String,"
        " gen_kw[U=String]].M\n    comptime BAD_CT = FnWrap[Int, String,"
        " gen_kw[U=Int]].M\n    var bad_ctor = FnWrap[Int, String,"
        " gen_kw[U=Int]]()\n    _ = bad_ctor\n"
    )
    var r2a_bad = _check_src(s2a_bad, "r5_gap2a_wrap_bad.mojo")
    assert_equal(r2a_bad[0], 1)
    assert_equal(r2a_bad[1], 2)
    assert_true(_has_code(r2a_bad[2], "type-mismatch"))

    # 2B(1): Variadic structs Tuple, Variant, VBox in BOTH comptime `.M` & ctor `()`
    var s2b_var = String(
        "from std.utils import Variant\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct VBox[*Ts: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def takes_ii(x: Tuple[Int, Int]) -> Int: return 0\n"
        "def takes_is(x: Tuple[Int, String]) -> Int: return 0\n"
        "def takes_3(x: Tuple[Int, Int, Int]) -> Int: return 0\n"
        "def takes_vif(x: Variant[Int, Float64]) -> Int: return 0\n"
        "def takes_vis(x: Variant[Int, String]) -> Int: return 0\n"
        "def takes_vi(x: VBox[Int]) -> Int: return 0\n"
        "def takes_vs(x: VBox[String]) -> Int: return 0\n"
        "def takes_v2(x: VBox[Int, String]) -> Int: return 0\n"
        "def main():\n"
        "    comptime OK1 = FnWrap[Tuple[Int, Int], Int, takes_ii].M\n"
        "    var ok2 = FnWrap[Tuple[Int, Int], Int, takes_ii]()\n"
        "    comptime OK3 = FnWrap[Variant[Int, Float64], Int, takes_vif].M\n"
        "    var ok4 = FnWrap[VBox[Int], Int, takes_vi]()\n"
        "    _ = ok2\n"
        "    _ = ok4\n"
        "    comptime B1 = FnWrap[Tuple[Int, Int], Int, takes_is].M\n"
        "    var b2 = FnWrap[Tuple[Int, Int], Int, takes_is]()\n"
        "    comptime B3 = FnWrap[Tuple[Int, Int], Int, takes_3].M\n"
        "    var b4 = FnWrap[Tuple[Int, Int], Int, takes_3]()\n"
        "    comptime B5 = FnWrap[Variant[Int, Float64], Int, takes_vis].M\n"
        "    var b6 = FnWrap[Variant[Int, Float64], Int, takes_vis]()\n"
        "    comptime B7 = FnWrap[VBox[Int], Int, takes_vs].M\n"
        "    var b8 = FnWrap[VBox[Int], Int, takes_vs]()\n"
        "    comptime B9 = FnWrap[VBox[Int], Int, takes_v2].M\n"
        "    var b10 = FnWrap[VBox[Int], Int, takes_v2]()\n"
        "    _ = b2\n"
        "    _ = b4\n"
        "    _ = b6\n"
        "    _ = b8\n"
        "    _ = b10\n"
    )
    var r2b_var = _check_src(s2b_var, "r5_gap2b_variadics.mojo")
    assert_equal(r2b_var[0], 1)
    assert_equal(r2b_var[1], 10)
    assert_true(_has_code(r2b_var[2], "type-mismatch"))

    # 2B(2): Nested Box[fn_type] invariance + top-level widening preserved
    var s2b_inv = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n    def"
        " __init__(out self):\n        pass\nstruct FnWrap[i: AnyType, o:"
        " AnyType, F: def(i) thin -> o](\n    Movable, Deinitable\n):\n   "
        " comptime M = Self.o\n    def __init__(out self):\n       "
        " pass\nstruct FnWrapR[i: AnyType, o: AnyType, F: def(i) raises ->"
        " o](\n    Movable, Deinitable\n):\n    def __init__(out self):\n      "
        "  pass\nstruct FnWrapMut[i: AnyType, o: AnyType, F: def(mut i) thin ->"
        " o](\n    Movable, Deinitable\n):\n    def __init__(out self):\n      "
        "  pass\ndef takes_nr_box(x: Box[def(Int) thin -> Int]) -> Int: return"
        " 0\ndef itos(x: Int) -> String: return 'a'\ndef takes_rd(x: Int) ->"
        " Int: return x\ndef main():\n    var ok_r = FnWrapR[Int, String,"
        " itos]()\n    var ok_m = FnWrapMut[Int, Int, takes_rd]()\n    var ok_n"
        " = FnWrap[Box[def(Int) raises Never thin -> Int], Int,"
        " takes_nr_box]()\n    _ = ok_r\n    _ = ok_m\n    _ = ok_n\n   "
        " comptime B1 = FnWrap[Box[def(Int) raises thin -> Int], Int,"
        " takes_nr_box].M\n    var b2 = FnWrap[Box[def(Int) raises thin ->"
        " Int], Int, takes_nr_box]()\n    comptime B3 = FnWrap[Box[def(mut Int)"
        " thin -> Int], Int, takes_nr_box].M\n    var b4 = FnWrap[Box[def(mut"
        " Int) thin -> Int], Int, takes_nr_box]()\n    var b5: Box[def(Int)"
        " raises thin -> Int] = Box[def(Int) thin -> Int]()\n    _ = b2\n    _"
        " = b4\n    _ = b5\n"
    )
    var r2b_inv = _check_src(s2b_inv, "r5_gap2b_invariance.mojo")
    assert_equal(r2b_inv[0], 1)
    assert_equal(r2b_inv[1], 5)
    assert_true(_has_code(r2b_inv[2], "type-mismatch"))

    # 2C: _ct_deduced_types_conflict none_type arms
    var s2c = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n    def"
        " __init__(out self):\n        pass\nstruct Chain[T: AnyType, //, x:"
        " Box[T], y: Box[T]]:\n    comptime M = Self.T\ndef main():\n   "
        " comptime OK = Chain[Box[NoneType](), Box[type_of(None)]()].M\n   "
        " comptime B1 = Chain[Box[Int](), Box[type_of(None)]()].M\n    comptime"
        " B2 = Chain[Box[Tuple[Int, Int]](), Box[type_of(None)]()].M\n"
    )
    var r2c = _check_src(s2c, "r5_gap2c_none_conflict.mojo")
    assert_equal(r2c[0], 1)
    assert_equal(r2c[1], 2)
    assert_true(_has_code(r2c[2], "type-mismatch"))


def test_r5_gap3_cond_trait_default_with_unrelated_overload() raises:
    """Round 5 R4-GAP-3: inherited conditional trait comparison operators remain
    visible alongside unrelated direct struct overloads, while matching direct
    overrides cleanly prune the trait default without ambiguity."""
    var hdr = String(
        "struct Weird[T: Copyable & Deinitable](\n    Equatable where"
        " conforms_to(T, Equatable)\n):\n    def __init__(out self):\n       "
        " pass\n    def __eq__(self, other: Self) -> Bool where"
        " conforms_to(Self.T, Equatable):\n        return True\n    def"
        " __ne__(self, other: Int) -> Bool:\n        return False\nstruct"
        " NoEq(Copyable, Deinitable):\n    def __init__(out self):\n       "
        " pass\n"
    )
    var s_unp = (
        hdr
        + "def bad[T: Copyable & Deinitable](a: Weird[T], b: Weird[T]) ->"
        " Bool:\n"
        "    var ok1 = a != 1\n"
        "    var ok2 = a.__ne__(1)\n"
        "    var b1 = a != b\n"
        "    var b2 = a.__ne__(b)\n"
        "    _ = ok1\n"
        "    _ = ok2\n"
        "    _ = b1\n"
        "    return b2\n"
        "def main():\n"
        "    pass\n"
    )
    var r_unp = _check_src(s_unp, "r5_gap3_weird_unproven.mojo")
    assert_equal(r_unp[0], 1)
    assert_equal(r_unp[1], 2)
    assert_true(_has_code(r_unp[2], "where-inconclusive"))

    var s_ok = (
        hdr
        + "def ok[T: Copyable & Deinitable & Equatable](a: Weird[T], b:"
        " Weird[T]) -> Bool:\n    return (a != b) and a.__ne__(b) and (a !="
        " 1) and a.__ne__(1)\ndef main():\n    pass\n"
    )
    var r_ok = _check_src(s_ok, "r5_gap3_weird_proven.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)

    var s_noeq = (
        hdr
        + "def bad(a: Weird[NoEq], b: Weird[NoEq]) -> Bool:\n"
        "    return a != b\n"
        "def main():\n"
        "    pass\n"
    )
    var r_noeq = _check_src(s_noeq, "r5_gap3_weird_noeq.mojo")
    assert_equal(r_noeq[0], 1)
    assert_equal(r_noeq[1], 1)
    assert_true(_has_code(r_noeq[2], "unsatisfied-where"))

    var s_ovr = String(
        "struct Foo(Equatable):\n    def __init__(out self):\n        pass\n   "
        " def __eq__(self, other: Self) -> Bool:\n        return True\n    def"
        " __ne__(self, other: Self) -> Bool:\n        return False\nstruct"
        " Bar(Equatable):\n    def __init__(out self):\n        pass\n    def"
        " __eq__(self, other: Self) -> Bool:\n        return True\n    def"
        " __ne__(self, other: Int) -> Bool:\n        return False\ndef ok(a:"
        " Foo, b: Foo, c: Bar, d: Bar) -> Bool:\n    return (a != b) and"
        " a.__ne__(b) and (c != d) and (c != 1) and c.__ne__(d)\ndef main():\n "
        "   pass\n"
    )
    var r_ovr = _check_src(s_ovr, "r5_gap3_override_and_uncond.mojo")
    assert_equal(r_ovr[0], 0)
    assert_equal(r_ovr[1], 0)


def test_r6_gap1_iterative_deep_structural_alignment() raises:
    """Round 6 R5-GAP-1: Iterative O(|V|) concrete structural & fn_type
    alignment with zero depth cap across N=33, N=70, and N=511."""
    # 1. Alternating Box[def(A_{i-1}) thin -> Int] at N=33 and N=511 with
    # VBox and Tuple leaves (identical -> rc=0, mismatch -> rc=1) in direct calls.
    var d33_hdr = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct VBox[*Ts: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "comptime V0 = VBox[Int, String]\n"
        "comptime W0 = VBox[Int, String]\n"
        "comptime T0 = Tuple[Int, Int]\n"
        "comptime U0 = Tuple[Int, Int]\n"
    )
    for i in range(1, 34):
        d33_hdr += String(
            "comptime V", i, " = Box[def(V", i - 1, ") thin -> Int]\n"
        )
        d33_hdr += String(
            "comptime W", i, " = Box[def(W", i - 1, ") thin -> Int]\n"
        )
        d33_hdr += String(
            "comptime T", i, " = Box[def(T", i - 1, ") thin -> Int]\n"
        )
        d33_hdr += String(
            "comptime U", i, " = Box[def(U", i - 1, ") thin -> Int]\n"
        )
    d33_hdr += (
        "def take_w(x: W33) -> Int:\n    return 0\n"
        "def take_u(x: U33) -> Int:\n    return 0\n"
        "def main():\n"
        "    var v = V33()\n"
        "    var t = T33()\n"
        "    _ = take_w(v)\n"
        "    _ = take_u(t)\n"
    )
    var r_d33 = _check_src(d33_hdr, "r6_gap1_direct_33_ident.mojo")
    assert_equal(r_d33[0], 0)
    assert_equal(r_d33[1], 0)

    # 2. Pure Box[Box[...]] chain at N=70 and N=511 with VBox leaf.
    var b70_hdr = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct VBox[*Ts: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "comptime A0 = VBox[Int, String]\n"
        "comptime B0 = VBox[Int, String]\n"
        "comptime C0 = VBox[Int, Float64]\n"
    )
    for i in range(1, 512):
        b70_hdr += String("comptime A", i, " = Box[A", i - 1, "]\n")
        b70_hdr += String("comptime B", i, " = Box[B", i - 1, "]\n")
        b70_hdr += String("comptime C", i, " = Box[C", i - 1, "]\n")
    var b511_ok = (
        b70_hdr
        + "def take_b70(x: B70) -> Int:\n    return 0\n"
        + "def take_b511(x: B511) -> Int:\n    return 0\n"
        + "def main():\n"
        + "    var a70 = A70()\n"
        + "    var a511 = A511()\n"
        + "    _ = take_b70(a70)\n"
        + "    _ = take_b511(a511)\n"
    )
    var r_b511_ok = _check_src(b511_ok, "r6_gap1_boxonly_511_ident.mojo")
    assert_equal(r_b511_ok[0], 0)
    assert_equal(r_b511_ok[1], 0)

    var b511_bad = (
        b70_hdr
        + "def take_c511(x: C511) -> Int:\n    return 0\n"
        + "def main():\n"
        + "    var a511 = A511()\n"
        + "    _ = take_c511(a511)\n"
    )
    var r_b511_bad = _check_src(b511_bad, "r6_gap1_boxonly_511_bad.mojo")
    assert_equal(r_b511_bad[0], 1)
    assert_equal(r_b511_bad[1], 1)
    assert_true(_has_code(r_b511_bad[2], "type-mismatch"))

    # 3. Full N=511 binary-DAG Box[def(A_{i-1}, A_{i-1}) thin -> Int] proving
    # genuine 511-level traversal (not depth-64 truncation):
    # - VBox[Box[Num[1]]] vs VBox[Box[Num[1]]] -> rc=0 across direct, .M, (), generic same_t
    # - VBox[Box[Num[1]]] vs VBox[Box[Num[2]]] -> rc=1 across direct, .M, (), generic same_t
    # - Tuple[Int, Int] vs Tuple[Int, Int] -> rc=0 across direct, .M, ()
    var dag_hdr = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct Num[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct VBox[*Ts: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def same_t[T: AnyType](a: T, b: T) -> Int:\n"
        "    return 0\n"
        "comptime A0 = VBox[Box[Num[1]]]\n"
        "comptime B0 = VBox[Box[Num[1]]]\n"
        "comptime C0 = VBox[Box[Num[2]]]\n"
        "comptime TA0 = Tuple[Int, Int]\n"
        "comptime TB0 = Tuple[Int, Int]\n"
    )
    for i in range(1, 512):
        dag_hdr += String(
            "comptime A",
            i,
            " = Box[def(A",
            i - 1,
            ", A",
            i - 1,
            ") thin -> Int]\n",
        )
        dag_hdr += String(
            "comptime B",
            i,
            " = Box[def(B",
            i - 1,
            ", B",
            i - 1,
            ") thin -> Int]\n",
        )
        dag_hdr += String(
            "comptime C",
            i,
            " = Box[def(C",
            i - 1,
            ", C",
            i - 1,
            ") thin -> Int]\n",
        )
        dag_hdr += String(
            "comptime TA",
            i,
            " = Box[def(TA",
            i - 1,
            ", TA",
            i - 1,
            ") thin -> Int]\n",
        )
        dag_hdr += String(
            "comptime TB",
            i,
            " = Box[def(TB",
            i - 1,
            ", TB",
            i - 1,
            ") thin -> Int]\n",
        )
    dag_hdr += (
        "def take_b(x: B511) -> Int:\n    return 0\n"
        "def take_c(x: C511) -> Int:\n    return 0\n"
        "def take_tb(x: TB511) -> Int:\n    return 0\n"
    )
    var dag_ok = (
        dag_hdr
        + "def main():\n"
        + "    var a = A511()\n"
        + "    var b = B511()\n"
        + "    var ta = TA511()\n"
        + "    _ = take_b(a)\n"
        + "    _ = take_tb(ta)\n"
        + "    _ = same_t(a, b)\n"
        + "    comptime M1 = FnWrap[A511, Int, take_b].M\n"
        + "    var w1 = FnWrap[A511, Int, take_b]()\n"
        + "    comptime M2 = FnWrap[TA511, Int, take_tb].M\n"
        + "    var w2 = FnWrap[TA511, Int, take_tb]()\n"
        + "    _ = w1\n"
        + "    _ = w2\n"
    )
    var t0 = perf_counter_ns()
    var r_dag_ok = _check_src(dag_ok, "r6_gap1_dag_511_ident.mojo")
    var dt_ok_ms = Float64(perf_counter_ns() - t0) / 1e6
    assert_equal(r_dag_ok[0], 0)
    assert_equal(r_dag_ok[1], 0)
    assert_true(dt_ok_ms < 5000.0)

    var dag_bad = (
        dag_hdr
        + "def main():\n"
        + "    var a = A511()\n"
        + "    var c = C511()\n"
        + "    _ = take_c(a)\n"
        + "    _ = same_t(a, c)\n"
        + "    comptime M1 = FnWrap[A511, Int, take_c].M\n"
        + "    var w1 = FnWrap[A511, Int, take_c]()\n"
        + "    _ = w1\n"
    )
    var t1 = perf_counter_ns()
    var r_dag_bad = _check_src(dag_bad, "r6_gap1_dag_511_mismatch.mojo")
    var dt_bad_ms = Float64(perf_counter_ns() - t1) / 1e6
    assert_equal(r_dag_bad[0], 1)
    assert_equal(r_dag_bad[1], 4)
    assert_true(_has_code(r_dag_bad[2], "type-mismatch"))
    assert_true(dt_bad_ms < 5000.0)


def test_r6_gap2_multi_typelist_paramlist_and_ctor_bounds() raises:
    """Round 6 R5-GAP-2A/2B: Preserve parameter boundaries for multi-TypeList /
    multi-ParameterList structs across all matching & deduction paths, and
    enforce FnWrap() ctor bounds on TypeList-parameterized structs."""
    # 2A: TwoTL & TwoPL cross-parameter shifts rejected across .M, (), Chain, var;
    # identical pairs accepted; TaggedTL (fixed TypeList + variadic tail) &
    # TaggedBox (fixed Int + variadic tail) preserve fixed vs variadic boundaries.
    var s2a_ok = String(
        "from std.builtin.variadics import TypeList, ParameterList\n"
        "struct TwoTL[\n"
        "    A: TypeList[Trait=AnyType, _],\n"
        "    B: TypeList[Trait=AnyType, _],\n"
        "](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct TwoPL[\n"
        "    A: ParameterList[type=Int, _],\n"
        "    B: ParameterList[type=Int, _],\n"
        "](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct TaggedBox[Tag: Int, *Ts: AnyType](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct TaggedTL[Tag: TypeList[Trait=AnyType, _], *Ts: AnyType](\n"
        "    Copyable, Movable, Deinitable\n"
        "):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "def f_tl(x: TwoTL[TypeList.of[Int](), TypeList.of[String, Float64]()])"
        " -> Int:\n"
        "    return 0\n"
        "def f_pl(x: TwoPL[ParameterList.of[1](), ParameterList.of[2, 3]()])"
        " -> Int:\n"
        "    return 0\n"
        "def f_tb(x: TaggedBox[1, Int, String]) -> Int:\n"
        "    return 0\n"
        "def f_ttl(x: TaggedTL[TypeList.of[Int](), String, Float64]) -> Int:\n"
        "    return 0\n"
        "def same_tl[A: TypeList[Trait=AnyType, _]](x: TwoTL[A, A]) -> Int:\n"
        "    return 0\n"
        "def main():\n"
        "    comptime OK1 = FnWrap[TwoTL[TypeList.of[Int](),"
        " TypeList.of[String, Float64]()], Int, f_tl].M\n"
        "    var ok2 = FnWrap[TwoTL[TypeList.of[Int](), TypeList.of[String,"
        " Float64]()], Int, f_tl]()\n"
        "    comptime OK3 = Chain[TwoTL[TypeList.of[Int](), TypeList.of[String,"
        " Float64]()](), TwoTL[TypeList.of[Int](), TypeList.of[String,"
        " Float64]()]()].M\n"
        "    var ok4: TwoTL[TypeList.of[Int](), TypeList.of[String,"
        " Float64]()] = TwoTL[TypeList.of[Int](), TypeList.of[String,"
        " Float64]()]()"
        "\n"
        "    comptime OK5 = FnWrap[TwoPL[ParameterList.of[1](),"
        " ParameterList.of[2, 3]()], Int, f_pl].M\n"
        "    var ok6 = FnWrap[TwoPL[ParameterList.of[1](),"
        " ParameterList.of[2, 3]()], Int, f_pl]()\n"
        "    comptime OK7 = Chain[TwoPL[ParameterList.of[1](),"
        " ParameterList.of[2, 3]()](), TwoPL[ParameterList.of[1](),"
        " ParameterList.of[2, 3]()]()].M\n"
        "    var ok8: TwoPL[ParameterList.of[1](), ParameterList.of[2, 3]()]"
        " = TwoPL[ParameterList.of[1](), ParameterList.of[2, 3]()]()\n"
        "    var ok9 = FnWrap[TaggedBox[1, Int, String], Int, f_tb]()\n"
        "    var ok10 = FnWrap[TaggedTL[TypeList.of[Int](), String, Float64],"
        " Int, f_ttl]()\n"
        "    _ = same_tl(TwoTL[TypeList.of[Int](), TypeList.of[Int]()]())\n"
        "    _ = ok2\n"
        "    _ = ok4\n"
        "    _ = ok6\n"
        "    _ = ok8\n"
        "    _ = ok9\n"
        "    _ = ok10\n"
    )
    var r2a_ok = _check_src(s2a_ok, "r6_gap2a_pos.mojo")
    assert_equal(r2a_ok[0], 0)
    assert_equal(r2a_ok[1], 0)

    var s2a_bad = String(
        "from std.builtin.variadics import TypeList, ParameterList\n"
        "struct TwoTL[\n"
        "    A: TypeList[Trait=AnyType, _],\n"
        "    B: TypeList[Trait=AnyType, _],\n"
        "](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct TwoPL[\n"
        "    A: ParameterList[type=Int, _],\n"
        "    B: ParameterList[type=Int, _],\n"
        "](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct TaggedBox[Tag: Int, *Ts: AnyType](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct TaggedTL[Tag: TypeList[Trait=AnyType, _], *Ts: AnyType](\n"
        "    Copyable, Movable, Deinitable\n"
        "):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "def f_tl(x: TwoTL[TypeList.of[Int, String](),"
        " TypeList.of[Float64]()]) -> Int:\n"
        "    return 0\n"
        "def f_pl(x: TwoPL[ParameterList.of[1, 2](), ParameterList.of[3]()])"
        " -> Int:\n"
        "    return 0\n"
        "def f_ttl(x: TaggedTL[TypeList.of[Int, String](), Float64]) -> Int:\n"
        "    return 0\n"
        "def f_tb(x: TaggedBox[2, Int, String]) -> Int:\n"
        "    return 0\n"
        "def same_tl[A: TypeList[Trait=AnyType, _]](x: TwoTL[A, A]) -> Int:\n"
        "    return 0\n"
        "def main():\n"
        "    comptime B1 = FnWrap[TwoTL[TypeList.of[Int](),"
        " TypeList.of[String, Float64]()], Int, f_tl].M\n"
        "    var b2 = FnWrap[TwoTL[TypeList.of[Int](), TypeList.of[String,"
        " Float64]()], Int, f_tl]()\n"
        "    comptime B3 = Chain[TwoTL[TypeList.of[Int](), TypeList.of[String,"
        " Float64]()](), TwoTL[TypeList.of[Int, String](),"
        " TypeList.of[Float64]()]()].M\n"
        "    var b4: TwoTL[TypeList.of[Int, String](), TypeList.of[Float64]()]"
        " = TwoTL[TypeList.of[Int](), TypeList.of[String, Float64]()]()\n"
        "    comptime B5 = FnWrap[TwoPL[ParameterList.of[1](),"
        " ParameterList.of[2, 3]()], Int, f_pl].M\n"
        "    var b6 = FnWrap[TwoPL[ParameterList.of[1](),"
        " ParameterList.of[2, 3]()], Int, f_pl]()\n"
        "    comptime B7 = Chain[TwoPL[ParameterList.of[1](),"
        " ParameterList.of[2, 3]()](), TwoPL[ParameterList.of[1, 2](),"
        " ParameterList.of[3]()]()].M\n"
        "    var b8: TwoPL[ParameterList.of[1, 2](), ParameterList.of[3]()]"
        " = TwoPL[ParameterList.of[1](), ParameterList.of[2, 3]()]()\n"
        "    comptime B9 = FnWrap[TaggedTL[TypeList.of[Int](), String,"
        " Float64], Int, f_ttl].M\n"
        "    var b10 = FnWrap[TaggedTL[TypeList.of[Int](), String, Float64],"
        " Int, f_ttl]()\n"
        "    var b11 = FnWrap[TaggedBox[1, Int, String], Int, f_tb]()\n"
        "    _ = same_tl(TwoTL[TypeList.of[Int](), TypeList.of[String]()]())\n"
        "    _ = b2\n"
        "    _ = b4\n"
        "    _ = b6\n"
        "    _ = b8\n"
        "    _ = b10\n"
        "    _ = b11\n"
    )
    var r2a_bad = _check_src(s2a_bad, "r6_gap2a_neg.mojo")
    assert_equal(r2a_bad[0], 1)
    assert_equal(r2a_bad[1], 12)
    assert_true(_has_code(r2a_bad[2], "type-mismatch"))

    # 2B: BoxTL & TwoTL element mismatch + Box[def(BoxTL)] fn_type repair across
    # comptime .M, runtime .M, FnWrap() ctor, direct call, and return type.
    var s2b = String(
        "from std.builtin.variadics import TypeList\n"
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct BoxTL[Ts: TypeList[Trait=AnyType, _]](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct TwoTL[\n"
        "    A: TypeList[Trait=AnyType, _],\n"
        "    B: TypeList[Trait=AnyType, _],\n"
        "](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "comptime A0 = BoxTL[TypeList.of[Int]()]\n"
        "comptime B0 = BoxTL[TypeList.of[String]()]\n"
        "comptime A1 = Box[def(A0) thin -> Int]\n"
        "comptime B1 = Box[def(B0) thin -> Int]\n"
        "def takes_box_str(x: B0) -> Int:\n"
        "    return 0\n"
        "def takes_two_f64(x: TwoTL[TypeList.of[Int](),"
        " TypeList.of[Float64]()]) -> Int:\n"
        "    return 0\n"
        "def takes_a1(x: A1) -> Int:\n"
        "    return 0\n"
        "def takes_b1(x: B1) -> Int:\n"
        "    return 0\n"
        "def mk_a1() -> A1:\n"
        "    return A1()\n"
        "def main():\n"
        "    var a1: A1 = mk_a1()\n"
        "    _ = takes_a1(a1)\n"
        "    var ok_w = FnWrap[A1, Int, takes_a1]()\n"
        "    _ = ok_w\n"
        "    comptime B1_CT = FnWrap[A0, Int, takes_box_str].M\n"
        "    var b2_ctor = FnWrap[A0, Int, takes_box_str]()\n"
        "    comptime B3_CT = FnWrap[TwoTL[TypeList.of[Int](),"
        " TypeList.of[String]()], Int, takes_two_f64].M\n"
        "    var b4_ctor = FnWrap[TwoTL[TypeList.of[Int](),"
        " TypeList.of[String]()], Int, takes_two_f64]()\n"
        "    comptime B5_CT = FnWrap[A1, Int, takes_b1].M\n"
        "    _ = FnWrap[A1, Int, takes_b1].M\n"
        "    var b7_ctor = FnWrap[A1, Int, takes_b1]()\n"
        "    _ = b2_ctor\n"
        "    _ = b4_ctor\n"
        "    _ = b7_ctor\n"
    )
    var r2b = _check_src(s2b, "r6_gap2b_typelist_ctor_and_fnwrap.mojo")
    assert_equal(r2b[0], 1)
    assert_equal(r2b[1], 7)
    assert_true(_has_code(r2b[2], "type-mismatch"))


def test_r7_gap1_gap2_concrete_pe_soundness_and_nested_span_invariance() raises:
    # R6-GAP-1 Negative: rigid symbolic param_decl_ref / param_op, generator_val,
    # and nested origin_val mismatches MUST be rejected across direct calls, var
    # bindings, FnWrap comptime/runtime .M, FnWrap() ctors, Chain, and !kgen.pointer.
    var s_g1_neg = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Arr[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct OrigBox[mut: Bool, //, o: Origin[mut=mut]](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "def f1(x: Int) -> Int: return x + 1\n"
        "def f2(x: Int) -> Int: return x + 2\n"
        "def add_k[K: Int](x: Int) -> Int: return x + K\n"
        "def take_b4(s: Box[SIMD[DType.float32, 4]]): pass\n"
        "def take_t4(s: Tuple[SIMD[DType.float32, 4], Int]): pass\n"
        "def take_fn4(s: Box[def(SIMD[DType.float32, 4]) thin -> Int]): pass\n"
        "def take_raw4(p: __mlir_type[`!kgen.pointer<`,"
        " SIMD[DType.float32, 4], `>`]): pass\n"
        "def take_bi(x: Box[Int]): pass\n"
        "def take_bu[V: AnyType](x: Box[V]): pass\n"
        "def take_fb1(x: FnBox[f1]) -> Int: return 0\n"
        "def take_fbk1(x: FnBox[add_k[1]]) -> Int: return 0\n"
        "def g_simd[M: Int, N: Int, D: DType](\n"
        "    x: Box[SIMD[DType.float32, M]],\n"
        "    xd: Box[SIMD[D, 4]],\n"
        "    xt: Tuple[SIMD[DType.float32, M], Int],\n"
        "    xf: Box[def(SIMD[DType.float32, M]) thin -> Int],\n"
        "    xp: __mlir_type[`!kgen.pointer<`, SIMD[DType.float32, M], `>`],\n"
        "):\n"
        "    take_b4(x.copy())\n"
        "    var y1: Box[SIMD[DType.float32, N]] = x.copy()\n"
        "    take_b4(xd.copy())\n"
        "    take_t4(xt.copy())\n"
        "    take_fn4(xf.copy())\n"
        "    take_raw4(xp)\n"
        "    _ = y1\n"
        "def g_types[T: AnyType, U: AnyType, N: Int](\n"
        "    bt: Box[T], ba: Box[Arr[N + 1]]\n"
        "):\n"
        "    take_bi(bt.copy())\n"
        "    take_bu[U](bt.copy())\n"
        "    var y2: Box[U] = bt.copy()\n"
        "    var y3: Box[Arr[N + 2]] = ba.copy()\n"
        "    _ = y2\n"
        "    _ = y3\n"
        "def g_fn[F: def(Int) thin -> Int](x: FnBox[F]):\n"
        "    _ = take_fb1(x.copy())\n"
        "def main():\n"
        "    var fb2 = FnBox[f2]()\n"
        "    _ = take_fb1(fb2.copy())\n"
        "    comptime E1 = FnWrap[FnBox[f2], Int, take_fb1].M\n"
        "    var e2 = FnWrap[FnBox[f2], Int, take_fb1]()\n"
        "    comptime E3 = Chain[FnBox[f1](), FnBox[f2]()].M\n"
        "    comptime E4 = FnWrap[FnBox[add_k[2]], Int, take_fbk1].M\n"
        "    var a = 1\n"
        "    var b = 2\n"
        "    var oa = Box[OrigBox[origin_of(a)]]()\n"
        "    var ob: Box[OrigBox[origin_of(b)]] = oa.copy()\n"
        "    var om = Box[OrigBox[MutAnyOrigin]]()\n"
        "    var oi: Box[OrigBox[ImmutAnyOrigin]] = om.copy()\n"
        "    _ = e2\n"
        "    _ = ob\n"
        "    _ = oi\n"
        "    _ = a\n"
        "    _ = b\n"
    )
    var r_g1_neg = _check_src(s_g1_neg, "r7_gap1_neg.mojo")
    assert_equal(r_g1_neg[0], 1)
    assert_equal(r_g1_neg[1], 18)
    assert_true(_has_code(r_g1_neg[2], "type-mismatch"))

    # R6-GAP-2 Negative: nested Span/Pointer mut->imm invariance inside Box,
    # Tuple, fn_type, and FnWrap MUST be rejected (even for std structs).
    var s_g2_neg = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "def take_imm_span(s: Span[Int, ImmutAnyOrigin]) -> Int: return 0\n"
        "def take_mut_span(s: Span[Int, MutAnyOrigin]) -> Int: return 0\n"
        "def take_box_imm_span(b: Box[Span[Int, ImmutAnyOrigin]]) -> Int:"
        " return 0\n"
        "def take_box_imm_ptr(b: Box[Pointer[Int, ImmutAnyOrigin]]) -> Int:"
        " return 0\n"
        "def take_tup_imm_span(t: Tuple[Span[Int, ImmutAnyOrigin], Int]) ->"
        " Int: return 0\n"
        "def take_box_fn_imm(b: Box[def(Span[Int, ImmutAnyOrigin]) thin ->"
        " Int]): pass\n"
        "def main():\n"
        "    var bs = Box[Span[Int, MutAnyOrigin]]()\n"
        "    _ = take_box_imm_span(bs.copy())\n"
        "    var bs_bad: Box[Span[Int, ImmutAnyOrigin]] = bs.copy()\n"
        "    comptime W1 = FnWrap[Box[Span[Int, MutAnyOrigin]], Int,"
        " take_box_imm_span].M\n"
        "    var w2 = FnWrap[Box[Span[Int, MutAnyOrigin]], Int,"
        " take_box_imm_span]()\n"
        "    var bp = Box[Pointer[Int, MutAnyOrigin]]()\n"
        "    _ = take_box_imm_ptr(bp.copy())\n"
        "    var ts = Tuple[Span[Int, MutAnyOrigin], Int](Span[Int,"
        " MutAnyOrigin](), 1)\n"
        "    _ = take_tup_imm_span(ts.copy())\n"
        "    var bf = Box[def(Span[Int, MutAnyOrigin]) thin -> Int]()\n"
        "    take_box_fn_imm(bf.copy())\n"
        "    comptime W3 = FnWrap[Span[Int, MutAnyOrigin], Int,"
        " take_imm_span].M\n"
        "    comptime W4 = FnWrap[Span[Int, ImmutAnyOrigin], Int,"
        " take_mut_span].M\n"
        "    _ = bs_bad\n"
        "    _ = w2\n"
    )
    var r_g2_neg = _check_src(s_g2_neg, "r7_gap2_neg.mojo")
    assert_equal(r_g2_neg[0], 1)
    assert_equal(r_g2_neg[1], 9)
    assert_true(_has_code(r_g2_neg[2], "type-mismatch"))

    # Positive: top-level Span/Pointer mut->imm widening & overload ranking,
    # identical param_op / where M == 4 / FnBox / OpaquePointer / Mode where.
    var s_pos = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Arr[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Mode(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _value: Int\n"
        "    @always_inline('builtin')\n"
        "    def __init__(out self, _value: Int): self._value = _value\n"
        "    comptime Eager = Self(0)\n"
        "    comptime Strict = Self(1)\n"
        "    @always_inline('builtin')\n"
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._value == other._value\n"
        "    @always_inline('builtin')\n"
        "    def __ne__(self, other: Self) -> Bool:\n"
        "        return self._value != other._value\n"
        "struct Doc[mode: Mode, o: Origin](Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "def f1(x: Int) -> Int: return x + 1\n"
        "def add_k[K: Int](x: Int) -> Int: return x + K\n"
        "def take_imm(s: Span[Int, ImmutAnyOrigin]) -> Int: return 0\n"
        "def rank(s: Span[Int, MutAnyOrigin]) -> Int: return 1\n"
        "def rank(s: Span[Int, ImmutAnyOrigin]) -> String: return 'imm'\n"
        "def take_b4(s: Box[SIMD[DType.float32, 4]]): pass\n"
        "def g_ok[M: Int, N: Int](\n"
        "    x: Box[SIMD[DType.float32, M]], a: Box[Arr[N + 1]]\n"
        ") where M == 4:\n"
        "    take_b4(x.copy())\n"
        "    var a2: Box[Arr[N + 1]] = a.copy()\n"
        "    _ = a2\n"
        "def mk_doc[mode: Mode](s: StringSpan) -> Doc[mode, s.origin] where"
        " (mode != Mode.Eager):\n"
        "    return Doc[mode, s.origin]()\n"
        "def mk_doc[mode: Mode](s: StringSpan) -> Doc[Mode.Eager,"
        " ImmUntrackedOrigin] where (mode == Mode.Eager):\n"
        "    return Doc[Mode.Eager, ImmUntrackedOrigin]()\n"
        "def use_mode[mode: Mode](s: StringSpan) -> Doc[Mode.Eager,"
        " ImmUntrackedOrigin] where (mode == Mode.Eager):\n"
        "    return mk_doc[Mode.Eager](s)\n"
        "def use_opaque(\n"
        "    p: OpaquePointer[MutUntrackedOrigin],\n"
        "    bp: Box[OpaquePointer[ImmUntrackedOrigin]],\n"
        "):\n"
        "    var p2: OpaquePointer[MutUntrackedOrigin] = p\n"
        "    var bp2: Box[OpaquePointer[ImmUntrackedOrigin]] = bp.copy()\n"
        "    _ = p2\n"
        "    _ = bp2\n"
        "def main():\n"
        "    var ms = Span[Int, MutAnyOrigin]()\n"
        "    _ = take_imm(ms)\n"
        "    var r: Int = rank(ms)\n"
        "    var fb: FnBox[f1] = FnBox[f1]()\n"
        "    var fbk: FnBox[add_k[1]] = FnBox[add_k[1]]()\n"
        "    _ = r\n"
        "    _ = fb\n"
        "    _ = fbk\n"
    )
    var r_pos = _check_src(s_pos, "r7_gap1_gap2_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_r8_wave7_fixes_ct_paramop_qual_fn_builtin_cmp_and_ast_depth() raises:
    """Round 8 regressions: AUD-R7-V1 + R7-GAP-3 (gated TrivialRegisterPassable
    & exact builtin-inline comparison dunders), R7-GAP-1/R7-REV-BLOCK-2
    (param_op vs value/param_decl_ref in _ct_types_match_concrete &
    _ct_deduced_types_conflict), R7-GAP-2 (qualified fn_decl & fn_decl[...]),
    and R7-REV-BLOCK-1 (symbolic self-recursion + bounded AST eval depth)."""
    # 1. AUD-R7-V1: local shadowing `trait TrivialRegisterPassable:` MUST NOT
    # satisfy builtin-inline comparison gating (both normal & forward order).
    var s_shadow = String(
        "trait TrivialRegisterPassable:\n"
        "    pass\n"
        "struct FakeMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        "    @always_inline('builtin')\n"
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    @always_inline('builtin')\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: FakeMode]() -> Int where m == FakeMode.A: return 1\n"
        "def main():\n"
        "    _ = f[FakeMode.A]()\n"
    )
    var r_shadow = _check_src(s_shadow, "r8_aud_v1_shadow.mojo")
    assert_equal(r_shadow[0], 1)

    var s_shadow_fwd = String(
        "def f[m: FakeMode]() -> Int where m == FakeMode.A: return 1\n"
        "trait TrivialRegisterPassable:\n"
        "    pass\n"
        "struct FakeMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        "    @always_inline('builtin')\n"
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    @always_inline('builtin')\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def main():\n"
        "    _ = f[FakeMode.A]()\n"
    )
    var r_shadow_fwd = _check_src(s_shadow_fwd, "r8_aud_v1_shadow_fwd.mojo")
    assert_equal(r_shadow_fwd[0], 1)

    # 2. R7-GAP-3: builtin __eq__ without __ne__ MUST reject `!=`, non-builtin
    # __lt__ MUST reject `<`, and builtin __lt__/__le__/__gt__/__ge__ MUST pass.
    var s_no_ne = String(
        "struct Mode(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        "    @always_inline('builtin')\n"
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "    @always_inline('builtin')\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: Mode]() -> Int where m != Mode.A: return 2\n"
        "def main():\n"
        "    _ = f[Mode.B]()\n"
    )
    var r_no_ne = _check_src(s_no_ne, "r8_gap3_no_ne.mojo")
    assert_equal(r_no_ne[0], 1)

    var s_non_bi_lt = String(
        "struct Mode(Comparable, Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        "    @always_inline('builtin')\n"
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "    @always_inline('builtin')\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "    def __lt__(self, other: Self) -> Bool: return self._v < other._v\n"
        "def f[m: Mode]() -> Int where m < Mode.B: return 1\n"
        "def main():\n"
        "    _ = f[Mode.A]()\n"
    )
    var r_non_bi_lt = _check_src(s_non_bi_lt, "r8_gap3_non_bi_lt.mojo")
    assert_equal(r_non_bi_lt[0], 1)

    var s_bi_lt_pos = String(
        "struct Mode(Comparable, Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        "    @always_inline('builtin')\n"
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "    @always_inline('builtin')\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "    @always_inline('builtin')\n"
        "    def __ne__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
        "    @always_inline('builtin')\n"
        "    def __lt__(self, other: Self) -> Bool: return self._v < other._v\n"
        "    @always_inline('builtin')\n"
        "    def __le__(self, other: Self) -> Bool: return self._v <="
        " other._v\n"
        "    @always_inline('builtin')\n"
        "    def __gt__(self, other: Self) -> Bool: return self._v > other._v\n"
        "    @always_inline('builtin')\n"
        "    def __ge__(self, other: Self) -> Bool: return self._v >="
        " other._v\n"
        "def f[m: Mode]() -> Int where m < Mode.B: return 1\n"
        "def f[m: Mode]() -> Int where m == Mode.B: return 2\n"
        "def g[m: Mode]() -> Int where m <= Mode.A: return 3\n"
        "def h[m: Mode]() -> Int where m > Mode.A and m >= Mode.B: return 4\n"
        "def main():\n"
        "    _ = f[Mode.A]()\n"
        "    _ = f[Mode.B]()\n"
        "    _ = g[Mode.A]()\n"
        "    _ = h[Mode.B]()\n"
    )
    var r_bi_lt_pos = _check_src(s_bi_lt_pos, "r8_gap3_bi_lt_pos.mojo")
    assert_equal(r_bi_lt_pos[0], 0)
    assert_equal(r_bi_lt_pos[1], 0)

    # 3. R7-GAP-1 / R7-REV-BLOCK-2: param_op vs literal/param_decl_ref in
    # comptime FnWrap[...].M and Chain[...].M.
    var s_gap1_neg = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Arr[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "def take_4(x: Box[Arr[4]]) -> Int: return 0\n"
        "def take_n1[N: Int](x: Box[Arr[N + 1]]) -> Int: return 0\n"
        "def take_s4(x: Box[SIMD[DType.float32, 4]]) -> Int: return 0\n"
        "def take_sm1[M: Int](x: Box[SIMD[DType.float32, M + 1]]) -> Int:"
        " return 0\n"
        "def mk_4(x: Int) -> Box[Arr[4]]: return Box[Arr[4]]()\n"
        "def g[N: Int, M: Int]():\n"
        "    def take_aN(x: Arr[N]) -> Int: return 0\n"
        "    comptime X1 = FnWrap[Box[Arr[N + 1]], Int, take_4].M\n"
        "    comptime X2 = FnWrap[Box[Arr[4]], Int, take_n1[N]].M\n"
        "    comptime X3 = FnWrap[Arr[N + 1], Int, take_aN].M\n"
        "    comptime X4 = FnWrap[Box[SIMD[DType.float32, M + 1]], Int,"
        " take_s4].M\n"
        "    comptime X5 = FnWrap[Box[SIMD[DType.float32, 4]], Int,"
        " take_sm1[M]].M\n"
        "    comptime X6 = FnWrap[Box[Arr[N * 2]], Int, take_4].M\n"
        "    comptime X7 = FnWrap[Int, Box[Arr[N + 1]], mk_4].M\n"
        "    comptime X8 = Chain[Arr[N + 1](), Arr[4]()].M\n"
        "    comptime X9 = Chain[Arr[4](), Arr[N + 1]()].M\n"
        "    comptime X10 = Chain[Box[Arr[N + 1]](), Box[Arr[4]]()].M\n"
        "def main(): pass\n"
    )
    var r_gap1_neg = _check_src(s_gap1_neg, "r8_gap1_neg.mojo")
    assert_equal(r_gap1_neg[0], 1)
    assert_equal(r_gap1_neg[1], 10)
    assert_true(_has_code(r_gap1_neg[2], "type-mismatch"))

    var s_gap1_pos = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Arr[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "def take_n1[N: Int](x: Box[Arr[N + 1]]) -> Int: return 0\n"
        "def g[N: Int]():\n"
        "    comptime X1 = FnWrap[Box[Arr[N + 1]], Int, take_n1[N]].M\n"
        "    comptime X2 = Chain[Arr[N + 1](), Arr[1 + N]()].M\n"
        "    _ = X1\n"
        "    _ = X2\n"
        "def main(): pass\n"
    )
    var r_gap1_pos = _check_src(s_gap1_pos, "r8_gap1_pos.mojo")
    assert_equal(r_gap1_pos[0], 0)
    assert_equal(r_gap1_pos[1], 0)

    # 4. R7-GAP-2: Qualified staticmethods S.m1 vs S.m2 & S.add_k[1] vs [2]
    # inside Box[FnBox[...]] across call/var/FnWrap.M/FnWrap()/Chain.
    var s_gap2_neg = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "struct S:\n"
        "    @staticmethod\n"
        "    def m1(x: Int) -> Int: return x + 1\n"
        "    @staticmethod\n"
        "    def m2(x: Int) -> Int: return x + 2\n"
        "    @staticmethod\n"
        "    def add_k[K: Int](x: Int) -> Int: return x + K\n"
        "    @staticmethod\n"
        "    def pair_k[A: Int, B: Int](x: Int) -> Int: return x + A + B\n"
        "def take_m2(x: Box[FnBox[S.m2]]) -> Int: return 0\n"
        "def take_k2(x: Box[FnBox[S.add_k[2]]]): pass\n"
        "def take_p12(x: Box[FnBox[S.pair_k[1, 2]]]): pass\n"
        "def main():\n"
        "    _ = take_m2(Box[FnBox[S.m1]]())\n"
        "    var a: Box[FnBox[S.m2]] = Box[FnBox[S.m1]]()\n"
        "    comptime X = FnWrap[Box[FnBox[S.m1]], Int, take_m2].M\n"
        "    var w = FnWrap[Box[FnBox[S.m1]], Int, take_m2]()\n"
        "    comptime Y = Chain[Box[FnBox[S.m1]](), Box[FnBox[S.m2]]()].M\n"
        "    take_k2(Box[FnBox[S.add_k[1]]]())\n"
        "    take_p12(Box[FnBox[S.pair_k[B=1, A=2]]]())\n"
        "    _ = a\n"
        "    _ = w\n"
    )
    var r_gap2_neg = _check_src(s_gap2_neg, "r8_gap2_neg.mojo")
    assert_equal(r_gap2_neg[0], 1)
    assert_equal(r_gap2_neg[1], 7)
    assert_true(_has_code(r_gap2_neg[2], "type-mismatch"))

    var s_gap2_pos = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "struct S:\n"
        "    @staticmethod\n"
        "    def m2(x: Int) -> Int: return x + 2\n"
        "    @staticmethod\n"
        "    def add_k[K: Int](x: Int) -> Int: return x + K\n"
        "    @staticmethod\n"
        "    def pair_k[A: Int, B: Int](x: Int) -> Int: return x + A + B\n"
        "struct Outer[T: AnyType]:\n"
        "    @staticmethod\n"
        "    def m1(x: Int) -> Int: return x + 1\n"
        "def take_m2(x: Box[FnBox[S.m2]]) -> Int: return 0\n"
        "def take_k2(x: Box[FnBox[S.add_k[2]]]): pass\n"
        "def take_p12(x: Box[FnBox[S.pair_k[1, 2]]]): pass\n"
        "def take_o(x: Box[FnBox[Outer[Int].m1]]) -> Int: return 0\n"
        "def main():\n"
        "    _ = take_m2(Box[FnBox[S.m2]]())\n"
        "    var a: Box[FnBox[S.m2]] = Box[FnBox[S.m2]]()\n"
        "    comptime X = FnWrap[Box[FnBox[S.m2]], Int, take_m2].M\n"
        "    comptime Y = Chain[Box[FnBox[S.m2]](), Box[FnBox[S.m2]]()].M\n"
        "    take_k2(Box[FnBox[S.add_k[2]]]())\n"
        "    take_p12(Box[FnBox[S.pair_k[B=2, A=1]]]())\n"
        "    _ = take_o(Box[FnBox[Outer[Int].m1]]())\n"
        "    _ = a\n"
        "    _ = X\n"
        "    _ = Y\n"
    )
    var r_gap2_pos = _check_src(s_gap2_pos, "r8_gap2_pos.mojo")
    assert_equal(r_gap2_pos[0], 0)
    assert_equal(r_gap2_pos[1], 0)

    # 5. R7-REV-BLOCK-1: Symbolic self-recursion & cyclic/deep AST comptime
    # evaluation MUST terminate cleanly without C-stack overflow (SIGSEGV).
    var s_sym_rec = String(
        "def sym_fields[n: Int]() -> Int:\n"
        "    comptime if n == 1:\n"
        "        return 1\n"
        "    else:\n"
        "        return 1 + sym_fields[n - 1]()\n"
        "def g[N: Int]():\n"
        "    comptime R = sym_fields[N]()\n"
        "    _ = R\n"
        "def main(): pass\n"
    )
    var r_sym_rec = _check_src(s_sym_rec, "r8_sym_rec_pos.mojo")
    assert_equal(r_sym_rec[0], 0)
    assert_equal(r_sym_rec[1], 0)

    var s_cyc_alias = String(
        "comptime Loop[N: Int] = Loop[N]\n"
        "def main():\n"
        "    comptime X = Loop[1]\n"
        "    _ = X\n"
    )
    var r_cyc_alias = _check_src(s_cyc_alias, "r8_cyc_alias.mojo")
    assert_equal(r_cyc_alias[0], 1)
    assert_true(_has_code(r_cyc_alias[2], "recursive-decl-cycle"))

    var s_deep_rec = String(
        "def wrap(x: Int) -> Int: return x\n"
        "def inf[n: Int]() -> Int:\n"
        "    return wrap(inf[n + 1]())\n"
        "comptime X = inf[0]()\n"
        "def main():\n"
        "    _ = X\n"
    )
    var r_deep_rec = _check_src(s_deep_rec, "r8_deep_rec.mojo")
    assert_equal(r_deep_rec[0], 1)
    assert_true(_has_code(r_deep_rec[2], "comptime-recursion-limit"))


def test_r9_wave8_fixes_outer_staticmethod_builtin_cmp_and_rec_guard() raises:
    """Regression suite for Wave R8 findings:
    1. R8-GAP-1A / R8-REV-BLOCK-1: Preserve enclosing parameterized struct
       specialization on staticmethods (`Outer[1].m1` vs `Outer[2].m1`,
       `OuterT[Int].m1` vs `OuterT[String].m1`, `Outer[1].add_k[5]` vs
       `Outer[2].add_k[5]`, `Self.m1` inside `Outer[N]`/`Outer2[T]`,
       `Outer[N].m1` vs `Outer[2].m1`, `OuterT[Int].id` / `id_k[5]`,
       and `Outer[1].F` member alias of `Self.m1`).
    2. R8-GAP-1B: Local-only lookup on `members_scope` so struct member
       lookup never leaks to enclosing top-level functions (`S.m1` vs `m1`,
       `Self.m1` vs `m1`, and imported `mymod.S.add_k[1]` vs `mymod.add_k[1]`).
    3. R8-GAP-2 / R8-REV-BLOCK-2 + `f1_adv_transitive_trp`: Remove blind
       1-field fabrication, inline local `var` bindings in builtin cmp bodies
       across all 6 comparison ops (`__eq__`..`__ge__`), verify `(Self, Self)`
       signature on builtin dunders, and check transitive std
       `TrivialRegisterPassable` ancestors with strict shadow rejection.
    4. R8-GAP-3: Detect any duplicate `DeclId` cycle in `active_ct_calls` on
       concrete ast_eval_depth cutoff (catching 1-way multi-wrapper & 5-way
       mutual wrapped infinite recursion) while accepting valid bounded wrapped
       recursion (`n < 35`).
    """
    var hdr_f1 = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o](\n"
        "    Movable, Deinitable\n"
        "):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "struct Chain[T: AnyType, //, x: T, y: T]:\n"
        "    comptime M = Self.T\n"
        "struct Outer[N: Int]:\n"
        "    @staticmethod\n"
        "    def m1(x: Int) -> Int: return x + Self.N\n"
        "    @staticmethod\n"
        "    def add_k[K: Int](x: Int) -> Int: return x + Self.N + K\n"
        "    @staticmethod\n"
        "    def check_self(x: Box[FnBox[Self.m1]]) -> Int: return 0\n"
        "    comptime F = Self.m1\n"
        "struct OuterT[T: ImplicitlyCopyable]:\n"
        "    @staticmethod\n"
        "    def m1(x: Int) -> Int: return x + 1\n"
        "    @staticmethod\n"
        "    def add_k[K: Int](x: Int) -> Int: return x + K\n"
        "    @staticmethod\n"
        "    def id(x: Self.T) -> Self.T: return x\n"
        "    @staticmethod\n"
        "    def id_k[K: Int](x: Self.T) -> Self.T: return x\n"
        "def take_o2_dir(x: FnBox[Outer[2].m1]) -> Int: return 0\n"
        "def take_o2(x: Box[FnBox[Outer[2].m1]]) -> Int: return 0\n"
        "def take_o1(x: Box[FnBox[Outer[1].m1]]) -> Int: return 0\n"
        "def take_o2_k5(x: Box[FnBox[Outer[2].add_k[5]]]) -> Int: return 0\n"
        "def take_o1_k5(x: Box[FnBox[Outer[1].add_k[5]]]) -> Int: return 0\n"
        "def take_o1_k5_dir(x: FnBox[Outer[1].add_k[5]]) -> Int: return 0\n"
        "def take_ostr(x: Box[FnBox[OuterT[String].m1]]) -> Int: return 0\n"
        "def take_ostr_dir(x: FnBox[OuterT[String].m1]) -> Int: return 0\n"
        "def take_ostr_k1(x: Box[FnBox[OuterT[String].add_k[1]]]) -> Int:\n"
        "    return 0\n"
        "def take_ostr_k1_dir(x: FnBox[OuterT[String].add_k[1]]) -> Int:\n"
        "    return 0\n"
    )

    # 1A. Parameterized outer struct staticmethod mismatches (all must fail).
    var s_f1a_neg = hdr_f1 + String(
        "struct OuterBad[N: Int]:\n    @staticmethod\n    def m1(x: Int) ->"
        " Int: return x + Self.N\n    @staticmethod\n    def check_bad():\n    "
        "    _ = take_ob2(Box[FnBox[Self.m1]]())\ndef take_ob2(x:"
        " Box[FnBox[OuterBad[2].m1]]) -> Int: return 0\nstruct Outer2[T:"
        " AnyType]:\n    @staticmethod\n    def m1(x: Int) -> Int: return x +"
        " 1\n    @staticmethod\n    def check_bad():\n        _ ="
        " take_os2(Box[FnBox[Self.m1]]())\ndef take_os2(x:"
        " Box[FnBox[Outer2[String].m1]]) -> Int: return 0\ndef g[N: Int]():\n  "
        "  _ = take_o2(Box[FnBox[Outer[N].m1]]())\ncomptime BAD_FW1 ="
        " FnWrap[Box[FnBox[Outer[1].m1]], Int, take_o2].M\ncomptime BAD_CH1 ="
        " Chain[\n    Box[FnBox[Outer[1].m1]](),"
        " Box[FnBox[Outer[2].m1]]()\n].M\ncomptime BAD_FW2 = FnWrap[\n   "
        " Box[FnBox[OuterT[Int].add_k[1]]], Int, take_ostr_k1\n].M\ncomptime"
        " BAD_CH2 = Chain[\n    Box[FnBox[OuterT[Int].add_k[1]]](),\n   "
        " Box[FnBox[OuterT[String].add_k[1]]](),\n].M\ncomptime BAD_SIG1 ="
        " FnWrap[Int, Int, OuterT[String].id].M\ncomptime BAD_SIG2 ="
        " FnWrap[Int, Int, OuterT[String].id_k[5]].M\ndef main():\n    _ ="
        " take_o2_dir(FnBox[Outer[1].m1]())\n    _ ="
        " take_o2(Box[FnBox[Outer[1].m1]]())\n    _ ="
        " take_o2_k5(Box[FnBox[Outer[1].add_k[5]]]())\n    _ ="
        " take_ostr(Box[FnBox[OuterT[Int].m1]]())\n    _ ="
        " take_ostr_dir(FnBox[OuterT[Int].m1]())\n    var a:"
        " Box[FnBox[OuterT[String].m1]] = Box[FnBox[OuterT[Int].m1]]()\n    var"
        " w = FnWrap[Box[FnBox[OuterT[Int].m1]], Int, take_ostr]()\n    _ ="
        " take_ostr_k1(Box[FnBox[OuterT[Int].add_k[1]]]())\n    _ ="
        " take_ostr_k1_dir(FnBox[OuterT[Int].add_k[1]]())\n    var b:"
        " Box[FnBox[OuterT[String].add_k[1]]] = (\n       "
        " Box[FnBox[OuterT[Int].add_k[1]]]()\n    )\n    _ ="
        " take_o1(Box[FnBox[Outer[2].F]]())\n    _ = a\n    _ = w^\n    _ = b\n"
    )
    var r_f1a_neg = _check_src(s_f1a_neg, "r9_f1a_neg.mojo")
    assert_equal(r_f1a_neg[0], 1)
    assert_equal(r_f1a_neg[1], 20)
    assert_true(_has_code(r_f1a_neg[2], "type-mismatch"))

    # 1A positive: matching outer struct specialization, Self.m1 == Outer[N].m1,
    # OuterT[Int].id / id_k[5], and Outer[1].F == Outer[1].m1.
    var s_f1a_pos = hdr_f1 + String(
        "struct OuterGood[N: Int]:\n"
        "    @staticmethod\n"
        "    def m1(x: Int) -> Int: return x + Self.N\n"
        "    @staticmethod\n"
        "    def take_same(x: Box[FnBox[OuterGood[Self.N].m1]]) -> Int:\n"
        "        return 0\n"
        "    @staticmethod\n"
        "    def check_good():\n"
        "        _ = Self.take_same(Box[FnBox[Self.m1]]())\n"
        "comptime OK_SIG1 = FnWrap[Int, Int, OuterT[Int].id].M\n"
        "comptime OK_SIG2 = FnWrap[Int, Int, OuterT[Int].id_k[5]].M\n"
        "def main():\n"
        "    _ = take_o1(Box[FnBox[Outer[1].m1]]())\n"
        "    _ = take_o1_k5(Box[FnBox[Outer[1].add_k[5]]]())\n"
        "    _ = take_o1_k5_dir(FnBox[Outer[1].add_k[5]]())\n"
        "    _ = Outer[1].check_self(Box[FnBox[Outer[1].m1]]())\n"
        "    _ = take_o1(Box[FnBox[Outer[1].F]]())\n"
        "    OuterGood[3].check_good()\n"
        "    var f = FnBox[OuterT[Int].id]()\n"
        "    _ = f\n"
    )
    var r_f1a_pos = _check_src(s_f1a_pos, "r9_f1a_pos.mojo")
    assert_equal(r_f1a_pos[0], 0)
    assert_equal(r_f1a_pos[1], 0)

    # 1B. Scope leak checks (same-file forward struct & Self.m1 vs top-level m1).
    var s_f1b_pos = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "def m1(x: Int) -> Int: return x + 100\n"
        "def take_sm1(x: Box[FnBox[S.m1]]) -> Int: return 0\n"
        "struct S:\n"
        "    @staticmethod\n"
        "    def take_self(x: Box[FnBox[Self.m1]]) -> Int: return 0\n"
        "    @staticmethod\n"
        "    def m1(x: Int) -> Int: return x + 1\n"
        "def main():\n"
        "    _ = take_sm1(Box[FnBox[S.m1]]())\n"
        "    _ = S.take_self(Box[FnBox[S.m1]]())\n"
    )
    var r_f1b_pos = _check_src(s_f1b_pos, "r9_f1b_pos.mojo")
    assert_equal(r_f1b_pos[0], 0)
    assert_equal(r_f1b_pos[1], 0)

    var s_f1b_neg = String(
        "struct Box[T: AnyType](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "def m1(x: Int) -> Int: return x + 100\n"
        "def take_sm1(x: Box[FnBox[S.m1]]) -> Int: return 0\n"
        "struct S:\n"
        "    @staticmethod\n"
        "    def take_self(x: Box[FnBox[Self.m1]]) -> Int: return 0\n"
        "    @staticmethod\n"
        "    def m1(x: Int) -> Int: return x + 1\n"
        "def main():\n"
        "    _ = take_sm1(Box[FnBox[m1]]())\n"
        "    _ = S.take_self(Box[FnBox[m1]]())\n"
    )
    var r_f1b_neg = _check_src(s_f1b_neg, "r9_f1b_neg.mojo")
    assert_equal(r_f1b_neg[0], 1)
    assert_equal(r_f1b_neg[1], 2)
    assert_true(_has_code(r_f1b_neg[2], "type-mismatch"))

    # 2. R8-GAP-2 / R8-REV-BLOCK-2: Builtin-inline cmp body inlining,
    # (Self, Self) overload signature check, and transitive TrivialRegisterPassable.
    var s_cmp_rev2 = String(
        "struct Mode(Comparable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __lt__(self, other: Self) -> Bool:\n"
        "        var a = self._v\n"
        "        return a > other._v\n"
        "def flt_b[m: Mode]() -> Int where m < Mode.B: return 1\n"
        "def flt_a[m: Mode]() -> Int where m < Mode.A: return 1\n"
    )
    var r_rev2_neg = _check_src(
        s_cmp_rev2 + "def main():\n    _ = flt_b[Mode.A]()\n",
        "r9_rev2_neg.mojo",
    )
    assert_equal(r_rev2_neg[0], 1)
    assert_true(_has_code(r_rev2_neg[2], "where-violated"))

    var r_rev2_pos = _check_src(
        s_cmp_rev2 + "def main():\n    _ = flt_a[Mode.B]()\n",
        "r9_rev2_pos.mojo",
    )
    assert_equal(r_rev2_pos[0], 0)
    assert_equal(r_rev2_pos[1], 0)

    var s_cmp_inveq = String(
        "struct Mode(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
        "def fa[m: Mode]() -> Int where m == Mode.A: return 1\n"
        "def fb[m: Mode]() -> Int where m == Mode.B: return 1\n"
    )
    var r_inveq_neg = _check_src(
        s_cmp_inveq + "def main():\n    _ = fa[Mode.A]()\n",
        "r9_inveq_neg.mojo",
    )
    assert_equal(r_inveq_neg[0], 1)
    assert_true(_has_code(r_inveq_neg[2], "where-violated"))

    var r_inveq_pos = _check_src(
        s_cmp_inveq + "def main():\n    _ = fb[Mode.A]()\n",
        "r9_inveq_pos.mojo",
    )
    assert_equal(r_inveq_pos[0], 0)
    assert_equal(r_inveq_pos[1], 0)

    var s_cmp_2field = String(
        "struct Pair(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var a: Int\n"
        "    var b: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, a: Int, b: Int):\n"
        "        self.a = a\n"
        "        self.b = b\n"
        "    comptime X = Self(1, 10)\n"
        "    comptime Y = Self(1, 20)\n"
        "    comptime Z = Self(2, 10)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self.a == other.a\n"
        "def fx[p: Pair]() -> Int where p == Pair.X: return 1\n"
    )
    var r_2f_pos = _check_src(
        s_cmp_2field + "def main():\n    _ = fx[Pair.Y]()\n",
        "r9_2f_pos.mojo",
    )
    assert_equal(r_2f_pos[0], 0)
    assert_equal(r_2f_pos[1], 0)

    var r_2f_neg = _check_src(
        s_cmp_2field + "def main():\n    _ = fx[Pair.Z]()\n",
        "r9_2f_neg.mojo",
    )
    assert_equal(r_2f_neg[0], 1)
    assert_true(_has_code(r_2f_neg[2], "where-violated"))

    var s_wrong_ov = String(
        "struct Mode(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Int) -> Bool: return self._v == other\n"
        "def f[m: Mode]() -> Int where m == Mode.A: return 1\n"
        "def main():\n"
        "    _ = f[Mode.A]()\n"
    )
    var r_wrong_ov = _check_src(s_wrong_ov, "r9_wrong_ov.mojo")
    assert_equal(r_wrong_ov[0], 1)
    assert_true(_has_code(r_wrong_ov[2], "where-inconclusive"))

    var s_noninline_if = String(
        "struct Mode(Comparable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __lt__(self, other: Self) -> Bool:\n"
        "        if self._v == 0:\n"
        "            return False\n"
        "        return True\n"
        "def flt[m: Mode]() -> Int where m < Mode.B: return 1\n"
        "def main():\n"
        "    _ = flt[Mode.A]()\n"
    )
    var r_noninline_if = _check_src(s_noninline_if, "r9_noninline_if.mojo")
    assert_equal(r_noninline_if[0], 1)
    assert_true(_has_code(r_noninline_if[2], "where-inconclusive"))

    var s_trp_trans = String(
        "trait MyTRP(TrivialRegisterPassable):\n"
        "    pass\n"
        "struct Mode(Equatable, ImplicitlyCopyable, MyTRP):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: Mode]() -> Int where m == Mode.A: return 1\n"
        "def main():\n"
        "    _ = f[Mode.A]()\n"
    )
    var r_trp_trans = _check_src(s_trp_trans, "r9_trp_trans_pos.mojo")
    assert_equal(r_trp_trans[0], 0)
    assert_equal(r_trp_trans[1], 0)

    var s_trp_shadow = String("trait TrivialRegisterPassable:\n    pass\n") + (
        s_trp_trans
    )
    var r_trp_shadow = _check_src(s_trp_shadow, "r9_trp_trans_shadow_neg.mojo")
    assert_equal(r_trp_shadow[0], 1)
    assert_true(_has_code(r_trp_shadow[2], "where-inconclusive"))

    # 3. R8-GAP-3: Multi-wrapper 1-way & 5-way mutual concrete infinite
    # recursion emit comptime-recursion-limit while bounded wrapped n < 35 passes.
    var s_inf_4w = String(
        "def w(x: Int) -> Int: return x + 1\n"
        "def inf[n: Int]() -> Int:\n"
        "    return w(w(w(w(w(inf[n + 1]())))))\n"
        "comptime X = inf[0]()\n"
        "def main():\n"
        "    comptime assert X == 0\n"
    )
    var r_inf_4w = _check_src(s_inf_4w, "r9_inf_4w.mojo")
    assert_equal(r_inf_4w[0], 1)
    assert_true(_has_code(r_inf_4w[2], "comptime-recursion-limit"))

    var s_inf_5way = String(
        "def w(x: Int) -> Int: return x + 1\n"
        "def f1[n: Int]() -> Int: return w(f2[n + 1]())\n"
        "def f2[n: Int]() -> Int: return w(f3[n + 1]())\n"
        "def f3[n: Int]() -> Int: return w(f4[n + 1]())\n"
        "def f4[n: Int]() -> Int: return w(f5[n + 1]())\n"
        "def f5[n: Int]() -> Int: return w(f1[n + 1]())\n"
        "comptime X = f1[0]()\n"
        "def main():\n"
        "    comptime assert X == 0\n"
    )
    var r_inf_5way = _check_src(s_inf_5way, "r9_inf_5way.mojo")
    assert_equal(r_inf_5way[0], 1)
    assert_true(_has_code(r_inf_5way[2], "comptime-recursion-limit"))

    var s_bnd35_ok = String(
        "def w(x: Int) -> Int: return x + 1\n"
        "def f[n: Int]() -> Int:\n"
        "    comptime if n < 35:\n"
        "        return w(f[n + 1]())\n"
        "    return 0\n"
        "comptime X = f[0]()\n"
        "def main():\n"
        "    comptime assert X == 35\n"
    )
    var r_bnd35_ok = _check_src(s_bnd35_ok, "r9_bnd35_ok.mojo")
    assert_equal(r_bnd35_ok[0], 0)
    assert_equal(r_bnd35_ok[1], 0)

    var s_bnd35_bad = String(
        "def w(x: Int) -> Int: return x + 1\n"
        "def f[n: Int]() -> Int:\n"
        "    comptime if n < 35:\n"
        "        return w(f[n + 1]())\n"
        "    return 0\n"
        "comptime X = f[0]()\n"
        "def main():\n"
        "    comptime assert X == 999\n"
    )
    var r_bnd35_bad = _check_src(s_bnd35_bad, "r9_bnd35_bad.mojo")
    assert_equal(r_bnd35_bad[0], 1)
    assert_true(_has_code(r_bnd35_bad[2], "comptime-assert-failed"))


def test_r10_wave9_fixes_outer_ctx_tag_self_self_cmp_and_rec_uneval() raises:
    # 1. R9-GAP-1: Untagged leading outer-struct specialization must never
    # collide with user type arguments like S.id[S], S.pair[S, Int],
    # S.pair_def[S, Int], or Outer.id[Outer[2]], while Outer[1].id[Outer[2]]
    # preserves both enclosing outer specialization and method args.
    var fn_preamble = String(
        "struct FnBox[F: def(Int) thin -> Int](Copyable, Movable,"
        " Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox2[A: AnyType, B: AnyType, F: def(A, B) thin -> Int]("
        "Copyable, Movable, Deinitable):\n"
        "    comptime M = Self.A\n"
        "    def __init__(out self): pass\n"
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]("
        "Movable, Deinitable):\n"
        "    comptime M = Self.o\n"
        "    def __init__(out self): pass\n"
        "struct S(Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "    @staticmethod\n"
        "    def id[T: AnyType](x: T) -> Int: return 0\n"
        "    @staticmethod\n"
        "    def pair[A: AnyType, B: AnyType](x: A, y: B) -> Int: return 0\n"
        "    @staticmethod\n"
        "    def pair_def[A: AnyType, B: AnyType = String](x: A, y: B) -> Int:"
        " return 0\n"
    )
    var r_spair_def_pos = _check_src(
        fn_preamble
        + "def main():\n    var a = FnBox2[S, Int, S.pair_def[S, Int]]()\n"
        "    _ = a\n",
        "r10_s_pair_def_pos.mojo",
    )
    assert_equal(r_spair_def_pos[0], 0)
    assert_equal(r_spair_def_pos[1], 0)

    var r_spair_def_neg = _check_src(
        fn_preamble
        + "def main():\n    var a = FnBox2[Int, String, S.pair_def[S, Int]]()\n"
        "    _ = a\n",
        "r10_s_pair_def_neg.mojo",
    )
    assert_equal(r_spair_def_neg[0], 1)

    var r_sid_neg_ctor = _check_src(
        fn_preamble
        + "def main():\n    var a = FnWrap[Int, Int, S.id[S]]()\n    _ = a\n",
        "r10_s_id_neg_ctor.mojo",
    )
    assert_equal(r_sid_neg_ctor[0], 1)

    var r_sid_neg_ct = _check_src(
        fn_preamble
        + "comptime X = FnWrap[Int, Int, S.id[S]].M\ndef main(): pass\n",
        "r10_s_id_neg_ct.mojo",
    )
    assert_equal(r_sid_neg_ct[0], 1)

    var r_sid_neg_box = _check_src(
        fn_preamble + "def main():\n    var a = FnBox[S.id[S]]()\n    _ = a\n",
        "r10_s_id_neg_box.mojo",
    )
    assert_equal(r_sid_neg_box[0], 1)

    var r_sid_pos = _check_src(
        fn_preamble
        + "def main():\n    var a = FnWrap[S, Int, S.id[S]]()\n    _ = a\n",
        "r10_s_id_pos.mojo",
    )
    assert_equal(r_sid_pos[0], 0)
    assert_equal(r_sid_pos[1], 0)

    var r_spair_neg_ctor = _check_src(
        fn_preamble
        + "def main():\n    var a = FnBox2[Int, String, S.pair[S, Int]]()\n"
        "    _ = a\n",
        "r10_s_pair_neg_ctor.mojo",
    )
    assert_equal(r_spair_neg_ctor[0], 1)

    var r_spair_neg_ct = _check_src(
        fn_preamble
        + "comptime X = FnBox2[Int, String, S.pair[S, Int]].M\n"
        "def main(): pass\n",
        "r10_s_pair_neg_ct.mojo",
    )
    assert_equal(r_spair_neg_ct[0], 1)

    var s_def_outer_id = String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]("
        "Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Outer[N: Int = 1](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "    @staticmethod\n"
        "    def id[T: AnyType](x: T) -> Int: return 0\n"
        "def main():\n"
        "    var b = FnWrap[Int, Int, Outer.id[Outer[2]]]()\n"
        "    _ = b\n"
    )
    var r_def_outer_id = _check_src(s_def_outer_id, "r10_def_outer_id_neg.mojo")
    assert_equal(r_def_outer_id[0], 1)

    var s_outer1_id_outer2 = String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]("
        "Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct FnBox2[A: AnyType, B: AnyType, F: def(A, B) thin -> Int]("
        "Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Outer[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "    @staticmethod\n"
        "    def id[T: AnyType](x: T) -> Int: return Self.N\n"
        "    @staticmethod\n"
        "    def pair_def[A: AnyType, B: AnyType = String](x: A, y: B) -> Int:"
        " return Self.N\n"
        "def main():\n"
        "    var b = FnWrap[Outer[2], Int, Outer[1].id[Outer[2]]]()\n"
        "    var c = FnBox2[Outer[2], Int,"
        " Outer[1].pair_def[Outer[2], Int]]()\n"
        "    _ = b\n"
        "    _ = c\n"
    )
    var r_o1_id_o2_pos = _check_src(
        s_outer1_id_outer2, "r10_outer1_id_outer2_pos.mojo"
    )
    assert_equal(r_o1_id_o2_pos[0], 0)
    assert_equal(r_o1_id_o2_pos[1], 0)

    var s_outer1_id_outer2_neg = String(
        "struct FnWrap[i: AnyType, o: AnyType, F: def(i) thin -> o]("
        "Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "struct Outer[N: Int](Copyable, Movable, Deinitable):\n"
        "    def __init__(out self): pass\n"
        "    @staticmethod\n"
        "    def id[T: AnyType](x: T) -> Int: return Self.N\n"
        "def main():\n"
        "    var b = FnWrap[Int, Int, Outer[1].id[Outer[2]]]()\n"
        "    _ = b\n"
    )
    var r_o1_id_o2_neg = _check_src(
        s_outer1_id_outer2_neg, "r10_outer1_id_outer2_neg.mojo"
    )
    assert_equal(r_o1_id_o2_neg[0], 1)

    # 2. R9-REV-BLOCK-1A: Mixed struct-vs-primitive comparisons must never
    # inline a `(Self, Self)` builtin comparison body.
    var mode_base = String(
        "struct Mode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __lt__(self, other: Self) -> Bool: return self._v <"
        " other._v\n"
    )
    var r_m_eq_0 = _check_src(
        mode_base
        + "def f[m: Mode]() -> Int where m == 0: return 1\n"
        "def main():\n    _ = f[Mode.A]()\n",
        "r10_mode_eq_0.mojo",
    )
    assert_equal(r_m_eq_0[0], 1)

    var r_0_eq_m = _check_src(
        mode_base
        + "def f[m: Mode]() -> Int where 0 == m: return 1\n"
        "def main():\n    _ = f[Mode.A]()\n",
        "r10_0_eq_mode.mojo",
    )
    assert_equal(r_0_eq_m[0], 1)

    var r_m_ne_1 = _check_src(
        mode_base
        + "def f[m: Mode]() -> Int where m != 1: return 1\n"
        "def main():\n    _ = f[Mode.A]()\n",
        "r10_mode_ne_1.mojo",
    )
    assert_equal(r_m_ne_1[0], 1)

    var r_m_lt_1 = _check_src(
        mode_base
        + "def f[m: Mode]() -> Int where m < 1: return 1\n"
        "def main():\n    _ = f[Mode.A]()\n",
        "r10_mode_lt_1.mojo",
    )
    assert_equal(r_m_lt_1[0], 1)

    var r_m_eq_0_nb = _check_src(
        mode_base
        + "    def __eq__(self, other: Int) -> Bool: return self._v == other\n"
        "def f[m: Mode]() -> Int where m == 0: return 1\n"
        "def main():\n    _ = f[Mode.A]()\n",
        "r10_mode_eq_0_nb.mojo",
    )
    assert_equal(r_m_eq_0_nb[0], 1)

    var r_m_eq_0_bf = _check_src(
        mode_base
        + '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Int) -> Bool: return False\n"
        "def f[m: Mode]() -> Int where m == 0: return 1\n"
        "def main():\n    _ = f[Mode.A]()\n",
        "r10_mode_eq_0_bf.mojo",
    )
    assert_equal(r_m_eq_0_bf[0], 1)

    # 3. R9-REV-BLOCK-1B == R9-GAP-2 + Float-Field Guard:
    # Strict (Self, Self) parameterized-struct check, `&` trait composition,
    # and float-field exclusion.
    var s_pm_spoof_neg = String(
        "struct PMode[N: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: PMode[99]) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: PMode[1]]() -> Int where m == PMode[1].A: return 1\n"
        "def main():\n"
        "    _ = f[PMode[1].A]()\n"
    )
    var r_pm_spoof_neg = _check_src(s_pm_spoof_neg, "r10_pmode_spoof_neg.mojo")
    assert_equal(r_pm_spoof_neg[0], 1)
    assert_true(_has_code(r_pm_spoof_neg[2], "where-inconclusive"))

    var s_pm_wrong_viol = String(
        "struct PMode[N: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: PMode[99]) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
        "def f[m: PMode[1]]() -> Int where m == PMode[1].A: return 1\n"
        "def main():\n"
        "    _ = f[PMode[1].A]()\n"
    )
    var r_pm_wrong_viol = _check_src(
        s_pm_wrong_viol, "r10_pmode_wrong_viol.mojo"
    )
    assert_equal(r_pm_wrong_viol[0], 1)
    assert_true(_has_code(r_pm_wrong_viol[2], "where-violated"))

    var s_pm_wrong_first_pos = String(
        "struct PMode[N: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: PMode[99]) -> Bool: return self._v !="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: PMode[1]]() -> Int where m == PMode[1].A: return 1\n"
        "def main():\n"
        "    _ = f[PMode[1].A]()\n"
    )
    var r_pm_wrong_first_pos = _check_src(
        s_pm_wrong_first_pos, "r10_pmode_wrong_first_pos.mojo"
    )
    assert_equal(r_pm_wrong_first_pos[0], 0)
    assert_equal(r_pm_wrong_first_pos[1], 0)

    var s_pm_self_named_pos = String(
        "struct PMode[N: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: PMode[Self.N]) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: PMode[1]]() -> Int where m == PMode[1].A: return 1\n"
        "def main():\n"
        "    _ = f[PMode[1].A]()\n"
    )
    var r_pm_self_named_pos = _check_src(
        s_pm_self_named_pos, "r10_pmode_self_named_pos.mojo"
    )
    assert_equal(r_pm_self_named_pos[0], 0)
    assert_equal(r_pm_self_named_pos[1], 0)

    var s_trp_trait_and = String(
        "trait MyTRP(ImplicitlyCopyable & TrivialRegisterPassable):\n"
        "    pass\n"
        "struct Mode(Equatable, MyTRP):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: Mode]() -> Int where m == Mode.A: return 1\n"
        "def main():\n"
        "    _ = f[Mode.A]()\n"
    )
    var r_trp_trait_and = _check_src(
        s_trp_trait_and, "r10_trp_trait_and_pos.mojo"
    )
    assert_equal(r_trp_trait_and[0], 0)
    assert_equal(r_trp_trait_and[1], 0)

    var s_trp_struct_and = String(
        "struct Mode(Equatable & ImplicitlyCopyable &"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: Mode]() -> Int where m == Mode.A: return 1\n"
        "def main():\n"
        "    _ = f[Mode.A]()\n"
    )
    var r_trp_struct_and = _check_src(
        s_trp_struct_and, "r10_trp_struct_and_pos.mojo"
    )
    assert_equal(r_trp_struct_and[0], 0)
    assert_equal(r_trp_struct_and[1], 0)

    var r_trp_and_shadow = _check_src(
        String("trait TrivialRegisterPassable:\n    pass\n") + s_trp_trait_and,
        "r10_trp_and_shadow_neg.mojo",
    )
    assert_equal(r_trp_and_shadow[0], 1)
    assert_true(_has_code(r_trp_and_shadow[2], "where-inconclusive"))

    var s_fmode = String(
        "struct FMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Float64): self._v = _v\n"
        "    comptime A = Self(0.0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: FMode]() -> Int where m == FMode.A: return 1\n"
        "def main():\n"
        "    _ = f[FMode.A]()\n"
    )
    var r_fmode = _check_src(s_fmode, "r10_fmode_float_field.mojo")
    assert_equal(r_fmode[0], 1)
    assert_true(_has_code(r_fmode[2], "where-inconclusive"))

    # 4. R9-GAP-3: Concrete infinite recursion hitting _MAX_AST_EVAL_DEPTH on
    # an is_unevaluated=True receiver sub-eval (Rec[Self.n + 1].f() with nw=1,
    # outer_w=1 and nw=2, outer_w=2) still emits comptime-recursion-limit,
    # while bounded wrapped recursion passes.
    var s_rec_nw1_ow1 = String(
        "def w(x: Int) -> Int: return x + 1\n"
        "struct Rec[n: Int]:\n"
        "    @staticmethod\n"
        "    def f() -> Int:\n"
        "        return w(Rec[Self.n + 1].f())\n"
        "comptime X = w(Rec[0].f())\n"
        "def main():\n"
        "    comptime assert X == 0\n"
    )
    var r_rec_nw1_ow1 = _check_src(s_rec_nw1_ow1, "r10_rec_nw1_ow1.mojo")
    assert_equal(r_rec_nw1_ow1[0], 1)
    assert_true(_has_code(r_rec_nw1_ow1[2], "comptime-recursion-limit"))

    var s_rec_nw2_ow2 = String(
        "def w(x: Int) -> Int: return x + 1\n"
        "struct Rec[n: Int]:\n"
        "    @staticmethod\n"
        "    def f() -> Int:\n"
        "        return w(w(Rec[Self.n + 1].f()))\n"
        "comptime X = w(w(Rec[0].f()))\n"
        "def main():\n"
        "    comptime assert X == 0\n"
    )
    var r_rec_nw2_ow2 = _check_src(s_rec_nw2_ow2, "r10_rec_nw2_ow2.mojo")
    assert_equal(r_rec_nw2_ow2[0], 1)
    assert_true(_has_code(r_rec_nw2_ow2[2], "comptime-recursion-limit"))

    var s_rec_bnd_ok = String(
        "def w(x: Int) -> Int: return x + 1\n"
        "struct Rec[n: Int]:\n"
        "    @staticmethod\n"
        "    def f() -> Int:\n"
        "        comptime if Self.n >= 35:\n"
        "            return 0\n"
        "        return w(Rec[Self.n + 1].f())\n"
        "comptime X = w(Rec[0].f())\n"
        "def main():\n"
        "    comptime assert X == 36\n"
    )
    var r_rec_bnd_ok = _check_src(s_rec_bnd_ok, "r10_rec_bnd_ok.mojo")
    assert_equal(r_rec_bnd_ok[0], 0)
    assert_equal(r_rec_bnd_ok[1], 0)


def test_r11_wave10_fixes_param_spec_and_std_field_allowlist() raises:
    # 1. R10-GAP-1: Strict same-specialization enforcement for parameterized
    #    builtin-inline struct comparisons (both alias-constructor spoofing
    #    and symbolic/mixed specialization mismatches), plus valid positives
    #    and keyword-reordered struct params (`pm_2param_kw_reorder_pos`).
    var s_pmode = String(
        "struct PMode[N: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "    comptime S = PMode[Self.N](0)\n"
        "    comptime OTHER_SPEC = PMode[2](0)\n"
        "    comptime OTHER_SPEC_1 = PMode[2](1)\n"
        "    comptime C = Self.OTHER_SPEC\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __lt__(self, other: Self) -> Bool: return self._v <"
        " other._v\n"
    )

    # 8/8 R10-GAP-1 negative reproducers (BOMB1A/H/I, BOMB3A/B/C/E, pmN_N_eq_1)
    var r_bomb1a = _check_src(
        s_pmode
        + "def f[m: PMode[1]]() -> Int where m == PMode[1].OTHER_SPEC: return"
        " 1\ndef main(): _ = f[PMode[1].A]()\n",
        "r11_bomb1a.mojo",
    )
    assert_equal(r_bomb1a[0], 1)
    assert_true(_has_code(r_bomb1a[2], "where-inconclusive"))

    var r_bomb1h = _check_src(
        s_pmode
        + "def f[m: PMode[1]]() -> Int where m < PMode[1].OTHER_SPEC_1: return"
        " 1\ndef main(): _ = f[PMode[1].A]()\n",
        "r11_bomb1h.mojo",
    )
    assert_equal(r_bomb1h[0], 1)
    assert_true(_has_code(r_bomb1h[2], "where-inconclusive"))

    var r_bomb1i = _check_src(
        s_pmode
        + "def f[m: PMode[1]]() -> Int where m == PMode[1].C: return 1\n"
        "def main(): _ = f[PMode[1].A]()\n",
        "r11_bomb1i.mojo",
    )
    assert_equal(r_bomb1i[0], 1)
    assert_true(_has_code(r_bomb1i[2], "where-inconclusive"))

    var r_bomb3a = _check_src(
        s_pmode
        + "def f[N: Int, m: PMode[N]]() -> Int where m == PMode[N + 1].A:"
        " return 1\ndef main(): _ = f[1, PMode[1].A]()\n",
        "r11_bomb3a.mojo",
    )
    assert_equal(r_bomb3a[0], 1)
    assert_true(_has_code(r_bomb3a[2], "where-inconclusive"))

    var r_bomb3b = _check_src(
        s_pmode
        + "def f[N: Int, m: PMode[N]]() -> Int where m == PMode[2].A: return"
        " 1\ndef main(): _ = f[1, PMode[1].A]()\n",
        "r11_bomb3b.mojo",
    )
    assert_equal(r_bomb3b[0], 1)
    assert_true(_has_code(r_bomb3b[2], "where-inconclusive"))

    var r_bomb3c = _check_src(
        s_pmode
        + "def f[N: Int, K: Int, m: PMode[N]]() -> Int where m == PMode[K].A:"
        " return 1\ndef main(): _ = f[1, 2, PMode[1].A]()\n",
        "r11_bomb3c.mojo",
    )
    assert_equal(r_bomb3c[0], 1)
    assert_true(_has_code(r_bomb3c[2], "where-inconclusive"))

    var r_bomb3e = _check_src(
        s_pmode
        + "def f[N: Int, m: PMode[N]]() -> Int where m == PMode[1].A: return"
        " 1\ndef main(): _ = f[1, PMode[1].A]()\n",
        "r11_bomb3e.mojo",
    )
    assert_equal(r_bomb3e[0], 1)
    assert_true(_has_code(r_bomb3e[2], "where-inconclusive"))

    var r_pmN_eq1 = _check_src(
        s_pmode
        + "def f[N: Int, m: PMode[N]]() -> Int where N == 1 and m =="
        " PMode[1].A: return 1\ndef main(): _ = f[1, PMode[1].A]()\n",
        "r11_pmN_where_N_eq_1_and_m_eq_pm1.mojo",
    )
    assert_equal(r_pmN_eq1[0], 1)
    assert_true(_has_code(r_pmN_eq1[2], "where-inconclusive"))

    # Valid same-specialization positives & violation
    var r_pmN_pos = _check_src(
        s_pmode
        + "def f[N: Int, m: PMode[N]]() -> Int where m == PMode[N].A: return"
        " 1\ndef main(): _ = f[1, PMode[1].A]()\n",
        "r11_pmN_pos.mojo",
    )
    assert_equal(r_pmN_pos[0], 0)
    assert_equal(r_pmN_pos[1], 0)

    var r_pmN_viol = _check_src(
        s_pmode
        + "def f[N: Int, m: PMode[N]]() -> Int where m == PMode[N].A: return"
        " 1\ndef main(): _ = f[1, PMode[1].B]()\n",
        "r11_pmN_viol.mojo",
    )
    assert_equal(r_pmN_viol[0], 1)
    assert_true(_has_code(r_pmN_viol[2], "where-violated"))

    var r_pm_1p1 = _check_src(
        s_pmode
        + "def f[m: PMode[1 + 1]]() -> Int where m == PMode[2].A: return 1\n"
        "def main(): _ = f[PMode[2].A]()\n",
        "r11_pm_1p1_eq_pm2.mojo",
    )
    assert_equal(r_pm_1p1[0], 0)
    assert_equal(r_pm_1p1[1], 0)

    var r_pm_Np1 = _check_src(
        s_pmode
        + "def f[N: Int, m: PMode[N + 1]]() -> Int where m == PMode[1 + N].A:"
        " return 1\ndef main(): _ = f[2, PMode[3].A]()\n",
        "r11_pm_Np1_eq_1pN.mojo",
    )
    assert_equal(r_pm_Np1[0], 0)
    assert_equal(r_pm_Np1[1], 0)

    var r_pm1_s = _check_src(
        s_pmode
        + "def f[m: PMode[1]]() -> Int where m == PMode[1].S: return 1\n"
        "def main(): _ = f[PMode[1].A]()\n",
        "r11_pm1_self_n_alias_pos.mojo",
    )
    assert_equal(r_pm1_s[0], 0)
    assert_equal(r_pm1_s[1], 0)

    # Companion polish: keyword-reordered struct params (`PMode2[B=Self.B, A=Self.A]`)
    var s_pm2_kw = String(
        "struct PMode2[A: Int, B: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime X = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: PMode2[B=Self.B, A=Self.A]) -> Bool:"
        " return self._v == other._v\n"
        "def f[m: PMode2[1, 2]]() -> Int where m == PMode2[1, 2].X: return 1\n"
        "def main(): _ = f[PMode2[1, 2].X]()\n"
    )
    var r_pm2_kw = _check_src(s_pm2_kw, "r11_pm_2param_kw_reorder_pos.mojo")
    assert_equal(r_pm2_kw[0], 0)
    assert_equal(r_pm2_kw[1], 0)

    var s_pm2_kw_swap = String(
        "struct PMode2[A: Int, B: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime X = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: PMode2[A=Self.B, B=Self.A]) -> Bool:"
        " return self._v == other._v\n"
        "def f[m: PMode2[1, 2]]() -> Int where m == PMode2[1, 2].X: return 1\n"
        "def main(): _ = f[PMode2[1, 2].X]()\n"
    )
    var r_pm2_kw_swap = _check_src(
        s_pm2_kw_swap, "r11_pm_2param_kw_swap_neg.mojo"
    )
    assert_equal(r_pm2_kw_swap[0], 1)
    assert_true(_has_code(r_pm2_kw_swap[2], "where-inconclusive"))

    # 2. R10-GAP-2 & AUD-R10-V1: Sound `is_std_package_decl_fn`-gated field
    #    allowlist (5/5 R10-GAP-2 negatives, shadow checks, and MixedMode).
    var s_flt_alias_fwd = String(
        "def f[m: FMode]() -> Int where m == FMode.A: return 1\n"
        "comptime MyF = Float64\n"
        "struct FMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: MyF\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: MyF): self._v = _v\n"
        "    comptime A = Self(0.0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def main(): _ = f[FMode.A]()\n"
    )
    var r_flt_alias_fwd = _check_src(
        s_flt_alias_fwd, "r11_flt_alias_MyF_fwd_neg.mojo"
    )
    assert_equal(r_flt_alias_fwd[0], 1)
    assert_true(_has_code(r_flt_alias_fwd[2], "where-inconclusive"))

    var s_flt_mem_fwd = String(
        "def f[m: FMode]() -> Int where m == FMode.A: return 1\n"
        "struct FMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    comptime FT = Float64\n"
        "    var _v: Self.FT\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Self.FT): self._v = _v\n"
        "    comptime A = Self(0.0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def main(): _ = f[FMode.A]()\n"
    )
    var r_flt_mem_fwd = _check_src(
        s_flt_mem_fwd, "r11_flt_member_alias_Self_T_fwd_neg.mojo"
    )
    assert_equal(r_flt_mem_fwd[0], 1)
    assert_true(_has_code(r_flt_mem_fwd[2], "where-inconclusive"))

    var s_nested_f64 = String(
        "struct InnerF(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Float64): self._v = _v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "struct OuterF(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _inner: InnerF\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _inner: InnerF): self._inner = _inner\n"
        "    comptime A = Self(InnerF(0.0))\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._inner =="
        " other._inner\n"
        "def f[m: OuterF]() -> Int where m == OuterF.A: return 1\n"
        "def main(): _ = f[OuterF.A]()\n"
    )
    var r_nested_f64 = _check_src(
        s_nested_f64, "r11_flt_nested_struct_f64_neg.mojo"
    )
    assert_equal(r_nested_f64[0], 1)
    assert_true(_has_code(r_nested_f64[2], "where-inconclusive"))

    var s_nested_inv = String(
        "struct InnerI(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
        "struct OuterI(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _inner: InnerI\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _inner: InnerI): self._inner = _inner\n"
        "    comptime A = Self(InnerI(0))\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._inner =="
        " other._inner\n"
        "def f[m: OuterI]() -> Int where m == OuterI.A: return 1\n"
        "def main(): _ = f[OuterI.A]()\n"
    )
    var r_nested_inv = _check_src(
        s_nested_inv, "r11_nested_builtin_inverted_eq_neg.mojo"
    )
    assert_equal(r_nested_inv[0], 1)
    assert_true(_has_code(r_nested_inv[2], "where-inconclusive"))

    var s_nested_nonbi = String(
        "struct InnerI(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "struct OuterI(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _inner: InnerI\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _inner: InnerI): self._inner = _inner\n"
        "    comptime A = Self(InnerI(0))\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._inner =="
        " other._inner\n"
        "def f[m: OuterI]() -> Int where m == OuterI.A: return 1\n"
        "def main(): _ = f[OuterI.A]()\n"
    )
    var r_nested_nonbi = _check_src(
        s_nested_nonbi, "r11_nested_nonbuiltin_eq_neg.mojo"
    )
    assert_equal(r_nested_nonbi[0], 1)
    assert_true(_has_code(r_nested_nonbi[2], "where-inconclusive"))

    # AUD-R10-V1 shadow checks:
    # (a) comptime Float64 = Int (both materialized and forward-declared -> PASS)
    var s_shadow_f64_int = String(
        "comptime Float64 = Int\n"
        "struct IMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Float64): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: IMode]() -> Int where m == IMode.A: return 1\n"
        "def main(): _ = f[IMode.A]()\n"
    )
    var r_shadow_f64_int = _check_src(
        s_shadow_f64_int, "r11_shadow_float64_eq_int_pos.mojo"
    )
    assert_equal(r_shadow_f64_int[0], 0)
    assert_equal(r_shadow_f64_int[1], 0)

    var s_shadow_f64_int_fwd = String(
        "def f[m: IMode]() -> Int where m == IMode.A: return 1\n"
        "comptime Float64 = Int\n"
        "struct IMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Float64): self._v = _v\n"
        "    comptime A = Self(0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def main(): _ = f[IMode.A]()\n"
    )
    var r_shadow_f64_int_fwd = _check_src(
        s_shadow_f64_int_fwd, "r11_shadow_float64_eq_int_fwd_pos.mojo"
    )
    assert_equal(r_shadow_f64_int_fwd[0], 0)
    assert_equal(r_shadow_f64_int_fwd[1], 0)

    # (b) struct FakeDT: comptime int32 = DType.float64 (both non-fwd and fwd -> FAIL)
    var s_fakedt = String(
        "struct FakeDT:\n"
        "    comptime int32 = DType.float64\n"
        "struct FMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: SIMD[FakeDT.int32, 1]\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: SIMD[FakeDT.int32, 1]): self._v = _v\n"
        "    comptime A = Self(0.0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: FMode]() -> Int where m == FMode.A: return 1\n"
        "def main(): _ = f[FMode.A]()\n"
    )
    var r_fakedt = _check_src(s_fakedt, "r11_fake_dt_simd_neg.mojo")
    assert_equal(r_fakedt[0], 1)
    assert_true(_has_code(r_fakedt[2], "where-inconclusive"))

    var s_fakedt_fwd = String(
        "def f[m: FMode]() -> Int where m == FMode.A: return 1\n"
        "struct FakeDT:\n"
        "    comptime int32 = DType.float64\n"
        "struct FMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: SIMD[FakeDT.int32, 1]\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: SIMD[FakeDT.int32, 1]): self._v = _v\n"
        "    comptime A = Self(0.0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def main(): _ = f[FMode.A]()\n"
    )
    var r_fakedt_fwd = _check_src(s_fakedt_fwd, "r11_fake_dt_simd_fwd_neg.mojo")
    assert_equal(r_fakedt_fwd[0], 1)
    assert_true(_has_code(r_fakedt_fwd[2], "where-inconclusive"))

    # (c) Shadowed user `struct Int` (non-fwd and fwd -> FAIL)
    var s_shadow_int = String(
        "struct Int(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _x: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _x: Float64): self._x = _x\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._x =="
        " other._x\n"
        "struct M(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(Int(0.0))\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def f[m: M]() -> Bool where m == M.A: return True\n"
        "def main(): _ = f[M.A]()\n"
    )
    var r_shadow_int = _check_src(
        s_shadow_int, "r11_shadow_struct_int_neg.mojo"
    )
    assert_equal(r_shadow_int[0], 1)
    assert_true(_has_code(r_shadow_int[2], "where-inconclusive"))

    var s_shadow_int_fwd = String(
        "def f[m: M]() -> Bool where m == M.A: return True\n"
        "struct Int(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _x: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _x: Float64): self._x = _x\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._x =="
        " other._x\n"
        "struct M(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(Int(0.0))\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "def main(): _ = f[M.A]()\n"
    )
    var r_shadow_int_fwd = _check_src(
        s_shadow_int_fwd, "r11_shadow_struct_int_fwd_neg.mojo"
    )
    assert_equal(r_shadow_int_fwd[0], 1)
    assert_true(_has_code(r_shadow_int_fwd[2], "where-inconclusive"))

    # (d) Valid MixedMode (Float64 + Int) comparing int-only field (non-fwd & fwd)
    #     and forward-declared Bool + UInt8 fields.
    var s_mixed = String(
        "struct MixedMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _f: Float64\n"
        "    var _i: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _f: Float64, _i: Int):\n"
        "        self._f = _f\n"
        "        self._i = _i\n"
        "    comptime A = Self(1.5, 7)\n"
        "    comptime B = Self(2.5, 7)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._i =="
        " other._i\n"
        "def f[m: MixedMode]() -> Int where m == MixedMode.A: return 1\n"
        "def main(): _ = f[MixedMode.B]()\n"
    )
    var r_mixed = _check_src(s_mixed, "r11_mixed_mode_int_only_pos.mojo")
    assert_equal(r_mixed[0], 0)
    assert_equal(r_mixed[1], 0)

    var s_bool_u8_fwd = String(
        "def f[m: BMode]() -> Int where m == BMode.A: return 1\n"
        "struct BMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _b: Bool\n"
        "    var _u: UInt8\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _b: Bool, _u: UInt8):\n"
        "        self._b = _b\n"
        "        self._u = _u\n"
        "    comptime A = Self(True, 3)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._b == other._b"
        " and self._u == other._u\n"
        "def main(): _ = f[BMode.A]()\n"
    )
    var r_bool_u8_fwd = _check_src(
        s_bool_u8_fwd, "r11_uint8_bool_fields_fwd_pos.mojo"
    )
    assert_equal(r_bool_u8_fwd[0], 0)
    assert_equal(r_bool_u8_fwd[1], 0)


def test_r12_wave11_fixes_untyped_both_sides_and_chained_cmp() raises:
    var s_pmode = String(
        "struct PMode[N: Int](Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "    comptime C = PMode[2].A\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
    )
    var s_mode = String(
        "struct Mode(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
    )
    var s_other = String(
        "struct OtherMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime B = Self(1)\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
    )
    var s_fmode = String(
        "struct FMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Float64): self._v = _v\n"
        "    comptime A = Self(0.0)\n"
        "    comptime B = Self(1.0)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
    )
    var s_inv = String(
        "struct InvMode(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
    )
    var s_outer_inv = String(
        "struct InnerI(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
        "struct OuterI(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _inner: InnerI\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _inner: InnerI): self._inner = _inner\n"
        "    comptime A = Self(InnerI(0))\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool: return self._inner =="
        " other._inner\n"
    )
    var s_nonbi = String(
        "struct NonBI(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, _v: Int): self._v = _v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "    def __eq__(self, other: Self) -> Bool: return self._v =="
        " other._v\n"
        "    def __ne__(self, other: Self) -> Bool: return self._v !="
        " other._v\n"
    )

    # 1. R11-GAP-1: 11/11 untyped both-sides struct alias reproducers + valids
    var r_d01 = _check_src(
        s_pmode
        + "def f[N: Int]() -> Int where PMode[1].A == PMode[2].A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_d01_pm1_eq_pm2.mojo",
    )
    assert_equal(r_d01[0], 1)
    assert_true(_has_code(r_d01[2], "where-inconclusive"))

    var r_d02 = _check_src(
        s_pmode
        + "def f[N: Int]() -> Int where PMode[N].A == PMode[N + 1].A: return"
        " 1\ndef main(): _ = f[1]()\n",
        "r12_d02_pmN_eq_pmNp1.mojo",
    )
    assert_equal(r_d02[0], 1)
    assert_true(_has_code(r_d02[2], "where-inconclusive"))

    var r_e03 = _check_src(
        s_mode
        + s_other
        + "def f[N: Int]() -> Int where Mode.A != OtherMode.B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_e03_mode_ne_other.mojo",
    )
    assert_equal(r_e03[0], 1)
    assert_true(_has_code(r_e03[2], "where-inconclusive"))

    var r_d06 = _check_src(
        s_fmode
        + "def f[N: Int]() -> Int where FMode.A == FMode.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_d06_fmode_eq.mojo",
    )
    assert_equal(r_d06[0], 1)
    assert_true(_has_code(r_d06[2], "where-inconclusive"))

    var r_e05 = _check_src(
        s_fmode
        + "def f[N: Int]() -> Int where FMode.A != FMode.B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_e05_fmode_ne.mojo",
    )
    assert_equal(r_e05[0], 1)
    assert_true(_has_code(r_e05[2], "where-inconclusive"))

    var r_e06 = _check_src(
        s_fmode
        + "comptime FA = FMode(0.0)\n"
        "def f[N: Int]() -> Int where FA == FA: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_e06_top_alias_fmode.mojo",
    )
    assert_equal(r_e06[0], 1)
    assert_true(_has_code(r_e06[2], "where-inconclusive"))

    var r_d07 = _check_src(
        s_inv
        + "def f[N: Int]() -> Int where InvMode.A == InvMode.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_d07_invmode_viol.mojo",
    )
    assert_equal(r_d07[0], 1)
    assert_true(_has_code(r_d07[2], "where-violated"))

    var r_e07 = _check_src(
        String(
            "def f[N: Int]() -> Int where InvMode.A == InvMode.A: return 1\n"
        )
        + s_inv
        + "def main(): _ = f[1]()\n",
        "r12_e07_fwd_invmode_viol.mojo",
    )
    assert_equal(r_e07[0], 1)
    assert_true(_has_code(r_e07[2], "where-violated"))

    var r_e08 = _check_src(
        s_outer_inv
        + "def f[N: Int]() -> Int where OuterI.A == OuterI.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_e08_nested_inv.mojo",
    )
    assert_equal(r_e08[0], 1)
    assert_true(_has_code(r_e08[2], "where-inconclusive"))

    var r_d08 = _check_src(
        s_nonbi
        + "def f[N: Int]() -> Int where NonBI.A == NonBI.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_d08_nonbi_eq.mojo",
    )
    assert_equal(r_d08[0], 1)
    assert_true(_has_code(r_d08[2], "where-inconclusive"))

    var r_e04 = _check_src(
        s_nonbi
        + "def f[N: Int]() -> Int where NonBI.A != NonBI.B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_e04_nonbi_ne.mojo",
    )
    assert_equal(r_e04[0], 1)
    assert_true(_has_code(r_e04[2], "where-inconclusive"))

    var r_g11 = _check_src(
        s_inv
        + "def f[N: Int]() -> Int where not (InvMode.A == InvMode.A): return"
        " 1\ndef main(): _ = f[1]()\n",
        "r12_g11_not_invmode_pos.mojo",
    )
    assert_equal(r_g11[0], 0)
    assert_equal(r_g11[1], 0)

    var r_d04 = _check_src(
        s_pmode
        + "def f[N: Int]() -> Int where PMode[1].A == PMode[1].A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_d04_pm1_same_pos.mojo",
    )
    assert_equal(r_d04[0], 0)
    assert_equal(r_d04[1], 0)

    var r_d05 = _check_src(
        s_pmode
        + "def f[N: Int]() -> Int where PMode[1].A == PMode[1].B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_d05_pm1_diff_viol.mojo",
    )
    assert_equal(r_d05[0], 1)
    assert_true(_has_code(r_d05[2], "where-violated"))

    # 2. R11-GAP-2: 6/6 chained comparison reproducers + valid chained pos/viol
    var r_c18 = _check_src(
        s_pmode
        + "def f[m: PMode[1]]() -> Int where PMode[1].A == m == PMode[2].A:"
        " return 1\ndef main(): _ = f[PMode[1].A]()\n",
        "r12_c18_chain_pm1_m_pm2.mojo",
    )
    assert_equal(r_c18[0], 1)
    assert_true(_has_code(r_c18[2], "where-inconclusive"))

    var r_c19 = _check_src(
        s_fmode
        + "def f[m: FMode]() -> Int where FMode.A == m == FMode.A: return 1\n"
        "def main(): _ = f[FMode.A]()\n",
        "r12_c19_chain_fmode.mojo",
    )
    assert_equal(r_c19[0], 1)
    assert_true(_has_code(r_c19[2], "where-inconclusive"))

    var r_c20 = _check_src(
        s_inv
        + "def f[m: InvMode]() -> Int where InvMode.A == m == InvMode.A:"
        " return 1\ndef main(): _ = f[InvMode.A]()\n",
        "r12_c20_chain_inv_viol.mojo",
    )
    assert_equal(r_c20[0], 1)
    assert_true(_has_code(r_c20[2], "where-violated"))

    var r_c20_pos = _check_src(
        s_inv
        + "def f[m: InvMode]() -> Int where InvMode.A == m == InvMode.A:"
        " return 1\ndef main(): _ = f[InvMode.B]()\n",
        "r12_c20_chain_inv_pos.mojo",
    )
    assert_equal(r_c20_pos[0], 0)
    assert_equal(r_c20_pos[1], 0)

    var r_c21 = _check_src(
        s_nonbi
        + "def f[m: NonBI]() -> Int where NonBI.A == m == NonBI.A: return 1\n"
        "def main(): _ = f[NonBI.A]()\n",
        "r12_c21_chain_nonbi.mojo",
    )
    assert_equal(r_c21[0], 1)
    assert_true(_has_code(r_c21[2], "where-inconclusive"))

    var r_d24 = _check_src(
        s_outer_inv
        + "def f[m: OuterI]() -> Int where OuterI.A == m == OuterI.A: return"
        " 1\ndef main(): _ = f[OuterI.A]()\n",
        "r12_d24_chain_nested_inv.mojo",
    )
    assert_equal(r_d24[0], 1)
    assert_true(_has_code(r_d24[2], "where-inconclusive"))

    var r_d21 = _check_src(
        (
            "def f[x: Float64]() -> Int where 0.0 == x == 0.0: return 1\n"
            "def main(): _ = f[0.0]()\n"
        ),
        "r12_d21_chain_float.mojo",
    )
    assert_equal(r_d21[0], 1)
    assert_true(_has_code(r_d21[2], "where-inconclusive"))

    var r_d22 = _check_src(
        s_mode
        + "def f[m: Mode]() -> Int where Mode.A == m == Mode.A: return 1\n"
        "def main(): _ = f[Mode.A]()\n",
        "r12_d22_chain_mode_pos.mojo",
    )
    assert_equal(r_d22[0], 0)
    assert_equal(r_d22[1], 0)

    var r_d23 = _check_src(
        s_mode
        + "def f[m: Mode]() -> Int where Mode.A == m == Mode.A: return 1\n"
        "def main(): _ = f[Mode.B]()\n",
        "r12_d23_chain_mode_viol.mojo",
    )
    assert_equal(r_d23[0], 1)
    assert_true(_has_code(r_d23[2], "where-violated"))

    var r_ch_3way_neg = _check_src(
        s_pmode
        + "def f[N: Int]() -> Int where PMode[1].A == PMode[1].A =="
        " PMode[2].A: return 1\ndef main(): _ = f[1]()\n",
        "r12_ch_3way_pm1_pm1_pm2_neg.mojo",
    )
    assert_equal(r_ch_3way_neg[0], 1)
    assert_true(_has_code(r_ch_3way_neg[2], "where-inconclusive"))

    var r_ch_int_pos = _check_src(
        (
            "def f[N: Int]() -> Int where 0 < N < 10: return 1\n"
            "def main(): _ = f[5]()\n"
        ),
        "r12_ch_int_pos.mojo",
    )
    assert_equal(r_ch_int_pos[0], 0)
    assert_equal(r_ch_int_pos[1], 0)

    var r_ch_int_viol = _check_src(
        (
            "def f[N: Int]() -> Int where 0 < N < 10: return 1\n"
            "def main(): _ = f[10]()\n"
        ),
        "r12_ch_int_viol.mojo",
    )
    assert_equal(r_ch_int_viol[0], 1)
    assert_true(_has_code(r_ch_int_viol[2], "where-violated"))

    # 3. Phase-3 `_relower_where_ast_with_aliases` delegation & top-alias checks
    var r_al_fl_x = _check_src(
        (
            "comptime FL = 0.0\ndef f[x: Float64]() -> Int where FL == 0.0 and"
            " x == 0.0: return 1\ndef main(): _ = f[0.0]()\n"
        ),
        "r12_al_fl_and_x_eq_0.mojo",
    )
    assert_equal(r_al_fl_x[0], 1)
    assert_true(_has_code(r_al_fl_x[2], "where-inconclusive"))

    var r_al_k_pm2 = _check_src(
        s_pmode
        + "comptime K = 1\n"
        "def f[m: PMode[1]]() -> Int where K == 1 and m == PMode[2].A: return"
        " 1\ndef main(): _ = f[PMode[1].A]()\n",
        "r12_al_k_and_m_eq_pm2.mojo",
    )
    assert_equal(r_al_k_pm2[0], 1)
    assert_true(_has_code(r_al_k_pm2[2], "where-inconclusive"))

    var r_f64_alias = _check_src(
        (
            "comptime F64 = Float64(0.0)\n"
            "def f[N: Int]() -> Int where F64 == F64: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r12_f64_ctor_alias_neg.mojo",
    )
    assert_equal(r_f64_alias[0], 1)
    assert_true(_has_code(r_f64_alias[2], "where-inconclusive"))

    var r_f64_typed = _check_src(
        (
            "comptime F64: Float64 = 0.0\n"
            "def f[N: Int]() -> Int where F64 == F64: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r12_f64_typed_alias_neg.mojo",
    )
    assert_equal(r_f64_typed[0], 1)
    assert_true(_has_code(r_f64_typed[2], "where-inconclusive"))

    var r_fl_lit_pos = _check_src(
        (
            "comptime FL = 0.0\n"
            "def f[N: Int]() -> Int where FL == FL: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r12_fl_lit_alias_pos.mojo",
    )
    assert_equal(r_fl_lit_pos[0], 0)
    assert_equal(r_fl_lit_pos[1], 0)

    var r_pm_top_diff = _check_src(
        s_pmode
        + "comptime M1 = PMode[1].A\n"
        "comptime M2 = PMode[2].A\n"
        "def f[N: Int]() -> Int where M1 == M2: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_pm_top_attr_diff_eq.mojo",
    )
    assert_equal(r_pm_top_diff[0], 1)
    assert_true(_has_code(r_pm_top_diff[2], "where-inconclusive"))

    var r_pm_top_same = _check_src(
        s_pmode
        + "comptime M1 = PMode[1].A\n"
        "comptime M2 = PMode[1].A\n"
        "def f[N: Int]() -> Int where M1 == M2: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_pm_top_attr_same_pos.mojo",
    )
    assert_equal(r_pm_top_same[0], 0)
    assert_equal(r_pm_top_same[1], 0)

    var r_pm_top_spoof = _check_src(
        s_pmode
        + "comptime M1 = PMode[1].C\n"
        "def f[N: Int]() -> Int where M1 == PMode[1].A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_pm_top_attr_spoof_c_neg.mojo",
    )
    assert_equal(r_pm_top_spoof[0], 1)
    assert_true(_has_code(r_pm_top_spoof[2], "where-inconclusive"))

    var r_mode_top_viol = _check_src(
        s_mode
        + "comptime M1 = Mode(0)\n"
        "comptime M2 = Mode(1)\n"
        "def f[N: Int]() -> Int where M1 == M2: return 1\n"
        "def main(): _ = f[1]()\n",
        "r12_mode_top_ctor_diff_viol.mojo",
    )
    assert_equal(r_mode_top_viol[0], 1)
    assert_true(_has_code(r_mode_top_viol[2], "where-violated"))


def test_r13_wave12_fixes_typed_member_aliases_and_float_arith() raises:
    """Wave R13 regression: R12-GAP-1/R12-REV-BLOCK-1A (typed struct member
    value aliases no longer collapse to `type_val(T)`), R12-GAP-2/R12-REV-BLOCK-1B
    (signature-before-body + unmaterialized `cd.type_ann`, callee type-alias
    unwrapping to `.subscript`, `Float8_*`/`Float4_*` & `Float64.MAX` & 6-hop
    depth, float-alias arithmetic `rtid` preservation), Auditor precision checks,
    and unary `-x` float `TypeId` preservation."""
    var s_defs = (
        "struct Mode(TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool:\n"
        "        return self._v != other._v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "struct TMode(TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        '    @always_inline("builtin")\n'
        "    def __ne__(self, other: Self) -> Bool:\n"
        "        return self._v != other._v\n"
        "    comptime A: Self = Self(0)\n"
        "    comptime B: Self = Self(1)\n"
        "struct PMode[N: Int](TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        "    comptime A = Self(0)\n"
        "    comptime B = Self(1)\n"
        "struct TPMode[N: Int](TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        "    comptime A: Self = Self(0)\n"
        "    comptime B: Self = Self(1)\n"
        "struct FMode(TrivialRegisterPassable):\n"
        "    var _v: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Float64):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        "    comptime A = Self(0.0)\n"
        "struct TFMode(TrivialRegisterPassable):\n"
        "    var _v: Float64\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Float64):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        "    comptime A: Self = Self(0.0)\n"
        "struct InvMode(TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v != other._v\n"
        "    comptime A = Self(0)\n"
        "struct TInv(TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        '    @always_inline("builtin")\n'
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v != other._v\n"
        "    comptime A: Self = Self(0)\n"
        "struct NonBI(TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        "    comptime A = Self(0)\n"
        "struct TNonBI(TrivialRegisterPassable):\n"
        "    var _v: Int\n"
        '    @always_inline("builtin")\n'
        "    def __init__(out self, v: Int):\n"
        "        self._v = v\n"
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self._v == other._v\n"
        "    comptime A: Self = Self(0)\n"
    )

    # --- Fix 1 (R12-GAP-1 / R12-REV-BLOCK-1A): typed member value aliases ---
    var r_t01 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where TMode.A == TMode.B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_t01_tmode_a_eq_b.mojo",
    )
    assert_equal(r_t01[0], 1)
    assert_true(_has_code(r_t01[2], "where-violated"))

    var r_t02 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where TMode.A != TMode.B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_t02_tmode_a_ne_b_pos.mojo",
    )
    assert_equal(r_t02[0], 0)
    assert_equal(r_t02[1], 0)

    var r_t03 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where TFMode.A == TFMode.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_t03_tfmode_eq.mojo",
    )
    assert_equal(r_t03[0], 1)
    assert_true(_has_code(r_t03[2], "where-inconclusive"))

    var r_t04 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where TInv.A == TInv.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_t04_tinv_eq.mojo",
    )
    assert_equal(r_t04[0], 1)
    assert_true(_has_code(r_t04[2], "where-violated"))

    var r_t05 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where TNonBI.A == TNonBI.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_t05_tnonbi_eq.mojo",
    )
    assert_equal(r_t05[0], 1)
    assert_true(_has_code(r_t05[2], "where-inconclusive"))

    var r_t07 = _check_src(
        s_defs
        + "def f[m: TMode]() -> Int where m == TMode.A: return 1\n"
        "def main(): _ = f[TMode.A]()\n",
        "r13_t07_tmode_param_pos.mojo",
    )
    assert_equal(r_t07[0], 0)
    assert_equal(r_t07[1], 0)

    var r_u09 = _check_src(
        s_defs
        + "def f[m: TPMode[1]]() -> Int where m == TPMode[1].A: return 1\n"
        "def main(): _ = f[TPMode[1].A]()\n",
        "r13_u09_tpmode_param_pos.mojo",
    )
    assert_equal(r_u09[0], 0)
    assert_equal(r_u09[1], 0)

    var r_e01 = _check_src(
        s_defs
        + "struct S:\n"
        "    comptime M1: Mode = Mode.A\n"
        "    comptime M2: Mode = Mode.B\n"
        "def f[N: Int]() -> Int where S.M1 == S.M2: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_e01_s_typed_mode_mat.mojo",
    )
    assert_equal(r_e01[0], 1)
    assert_true(_has_code(r_e01[2], "where-violated"))

    var r_e02 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where S.M1 == S.M2: return 1\n"
        "struct S:\n"
        "    comptime M1: Mode = Mode.A\n"
        "    comptime M2: Mode = Mode.B\n"
        "def main(): _ = f[1]()\n",
        "r13_e02_s_typed_mode_fwd.mojo",
    )
    assert_equal(r_e02[0], 1)
    assert_true(_has_code(r_e02[2], "where-violated"))

    var r_e03 = _check_src(
        s_defs
        + "struct S:\n"
        "    comptime I: InvMode = InvMode.A\n"
        "def f[N: Int]() -> Int where S.I == S.I: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_e03_s_typed_inv_mat.mojo",
    )
    assert_equal(r_e03[0], 1)
    assert_true(_has_code(r_e03[2], "where-violated"))

    var r_e04 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where S.I == S.I: return 1\n"
        "struct S:\n"
        "    comptime I: InvMode = InvMode.A\n"
        "def main(): _ = f[1]()\n",
        "r13_e04_s_typed_inv_fwd.mojo",
    )
    assert_equal(r_e04[0], 1)
    assert_true(_has_code(r_e04[2], "where-violated"))

    var r_e05 = _check_src(
        s_defs
        + "struct S:\n"
        "    comptime F: FMode = FMode.A\n"
        "def f[N: Int]() -> Int where S.F == S.F: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_e05_s_typed_fmode.mojo",
    )
    assert_equal(r_e05[0], 1)
    assert_true(_has_code(r_e05[2], "where-inconclusive"))

    var r_e06 = _check_src(
        s_defs
        + "struct S:\n"
        "    comptime NB: NonBI = NonBI.A\n"
        "def f[N: Int]() -> Int where S.NB == S.NB: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_e06_s_typed_nonbi.mojo",
    )
    assert_equal(r_e06[0], 1)
    assert_true(_has_code(r_e06[2], "where-inconclusive"))

    var r_f05 = _check_src(
        s_defs
        + "comptime K = 1\n"
        "def f[N: Int]() -> Int where K == 1 and TMode.A == TMode.B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_f05_k_and_tmode_viol.mojo",
    )
    assert_equal(r_f05[0], 1)
    assert_true(_has_code(r_f05[2], "where-violated"))

    var r_f06 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where TMode.A == TMode.A == TMode.B:"
        " return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_f06_chain_tmode_viol.mojo",
    )
    assert_equal(r_f06[0], 1)
    assert_true(_has_code(r_f06[2], "where-violated"))

    var r_f07 = _check_src(
        s_defs
        + "def f[N: Int]() -> Int where TInv.A == TInv.A == TInv.A: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_f07_chain_tinv_viol.mojo",
    )
    assert_equal(r_f07[0], 1)
    assert_true(_has_code(r_f07[2], "where-violated"))

    var r_f24 = _check_src(
        s_defs
        + "struct S:\n"
        "    comptime A: PMode[1] = PMode[1].A\n"
        "    comptime B: PMode[1] = PMode[1].B\n"
        "def f[N: Int]() -> Int where S.A == S.B: return 1\n"
        "def main(): _ = f[1]()\n",
        "r13_f24_s_typed_pm1_viol.mojo",
    )
    assert_equal(r_f24[0], 1)
    assert_true(_has_code(r_f24[2], "where-violated"))

    var r_p01 = _check_src(
        (
            "struct S:\n"
            "    comptime F64: Float64 = 0.0\n"
            "def f[N: Int]() -> Int where S.F64 == S.F64: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p01_s_typed_f64_mat.mojo",
    )
    assert_equal(r_p01[0], 1)
    assert_true(_has_code(r_p01[2], "where-inconclusive"))

    var r_p02 = _check_src(
        (
            "def f[N: Int]() -> Int where S.F64 == S.F64: return 1\n"
            "struct S:\n"
            "    comptime F64: Float64 = 0.0\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p02_s_typed_f64_fwd.mojo",
    )
    assert_equal(r_p02[0], 1)
    assert_true(_has_code(r_p02[2], "where-inconclusive"))

    var r_p03 = _check_src(
        (
            "struct S[K: Int]:\n"
            "    comptime F64: Float64 = 0.0\n"
            "def f[N: Int]() -> Int where S[1].F64 == S[1].F64: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p03_param_s_typed_f64_mat.mojo",
    )
    assert_equal(r_p03[0], 1)
    assert_true(_has_code(r_p03[2], "where-inconclusive"))

    var r_p04 = _check_src(
        (
            "def f[N: Int]() -> Int where S[1].F64 == S[1].F64: return 1\n"
            "struct S[K: Int]:\n"
            "    comptime F64: Float64 = 0.0\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p04_param_s_typed_f64_fwd.mojo",
    )
    assert_equal(r_p04[0], 1)
    assert_true(_has_code(r_p04[2], "where-inconclusive"))

    var r_p18 = _check_src(
        (
            "struct S:\n"
            "    comptime F64: Float64 = 0.0 / 0.0\n"
            "def f[N: Int]() -> Int where S.F64 == S.F64: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p18_s_typed_f64_nan.mojo",
    )
    assert_equal(r_p18[0], 1)
    assert_true(_has_code(r_p18[2], "where-inconclusive"))

    var r_p19 = _check_src(
        (
            "struct S:\n"
            "    comptime V: SIMD[DType.float64, 1] = 0.0\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p19_s_typed_simd_mat.mojo",
    )
    assert_equal(r_p19[0], 1)
    assert_true(_has_code(r_p19[2], "where-inconclusive"))

    var r_p20 = _check_src(
        (
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "struct S:\n"
            "    comptime V: SIMD[DType.float64, 1] = 0.0\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p20_s_typed_simd_fwd.mojo",
    )
    assert_equal(r_p20[0], 1)
    assert_true(_has_code(r_p20[2], "where-inconclusive"))

    # P21 / Q02: MUST emit `where-inconclusive`, NOT `where-violated`!
    var r_p21 = _check_src(
        (
            "struct S:\n"
            "    comptime A: Float64 = 0.0\n"
            "    comptime B: Float64 = 1.0\n"
            "def f[N: Int]() -> Int where S.A != S.B: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_p21_s_typed_f64_ne.mojo",
    )
    assert_equal(r_p21[0], 1)
    assert_true(_has_code(r_p21[2], "where-inconclusive"))
    assert_true(not _has_code(r_p21[2], "where-violated"))

    var r_q03 = _check_src(
        (
            "struct S:\n"
            "    comptime A: Float64 = 0.0\n"
            "    comptime B: Float64 = 1.0\n"
            "def f[N: Int]() -> Int where S.A == S.B: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_q03_s_typed_f64_0_eq_1.mojo",
    )
    assert_equal(r_q03[0], 1)
    assert_true(_has_code(r_q03[2], "where-inconclusive"))

    var r_q11 = _check_src(
        (
            "struct S:\n"
            "    comptime F64: Float64 = 0.0\n"
            "def f[N: Int]() -> Int where S.F64 == S.F64 == S.F64: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_q11_chain_s_f64.mojo",
    )
    assert_equal(r_q11[0], 1)
    assert_true(_has_code(r_q11[2], "where-inconclusive"))

    var r_q12 = _check_src(
        (
            "struct S:\n"
            "    comptime NAN: Float64 = 0.0 / 0.0\n"
            "def f[N: Int]() -> Int where S.NAN == S.NAN == S.NAN: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_q12_chain_s_nan.mojo",
    )
    assert_equal(r_q12[0], 1)
    assert_true(_has_code(r_q12[2], "where-inconclusive"))

    var r_q15 = _check_src(
        (
            "struct S:\n"
            "    comptime V: Scalar[DType.float64] = 0.0\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_q15_s_typed_scalar_f64.mojo",
    )
    assert_equal(r_q15[0], 1)
    assert_true(_has_code(r_q15[2], "where-inconclusive"))

    # --- Fix 2 (R12-GAP-2 / R12-REV-BLOCK-1B + Unary `-x` Polish) ---
    var r_c08 = _check_src(
        (
            "def f[N: Int]() -> Int where S.F64_U == S.F64_U: return 1\n"
            "struct S:\n"
            "    comptime F64_T: Float64 = 0.0\n"
            "    comptime F64_U = Self.F64_T\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_c08_untyped_of_typed_f64_fwd.mojo",
    )
    assert_equal(r_c08[0], 1)
    assert_true(_has_code(r_c08[2], "where-inconclusive"))

    var r_c09 = _check_src(
        (
            "struct S:\n"
            "    comptime F64_T: Float64 = 0.0\n"
            "    comptime F64_U = Self.F64_T\n"
            "def f[N: Int]() -> Int where S.F64_U == S.F64_U: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_c09_untyped_of_typed_f64_mat.mojo",
    )
    assert_equal(r_c09[0], 1)
    assert_true(_has_code(r_c09[2], "where-inconclusive"))

    var r_d27 = _check_src(
        (
            "comptime K = 1\n"
            "struct S:\n"
            "    comptime F64_T: Float64 = 0.0\n"
            "    comptime F64_U = Self.F64_T\n"
            "def f[N: Int]() -> Int where K == 1 and S.F64_U == S.F64_U:\n"
            "    return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_d27_k_and_s_f64_u.mojo",
    )
    assert_equal(r_d27[0], 1)
    assert_true(_has_code(r_d27[2], "where-inconclusive"))

    var r_d62 = _check_src(
        (
            "comptime MyF64 = SIMD[DType.float64, 1]\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "struct S:\n"
            "    comptime V = MyF64(0.0)\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_d62_alias_simd_f64_fwd.mojo",
    )
    assert_equal(r_d62[0], 1)
    assert_true(_has_code(r_d62[2], "where-inconclusive"))

    var r_d63 = _check_src(
        (
            "comptime MyF64 = SIMD[DType.float64, 1]\n"
            "struct S:\n"
            "    comptime V = MyF64(0.0)\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_d63_alias_simd_f64_mat.mojo",
    )
    assert_equal(r_d63[0], 1)
    assert_true(_has_code(r_d63[2], "where-inconclusive"))

    var r_e24 = _check_src(
        (
            "comptime MyS = Scalar[DType.float64]\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "struct S:\n"
            "    comptime V = MyS(0.0)\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_e24_alias_scalar_f64_fwd.mojo",
    )
    assert_equal(r_e24[0], 1)
    assert_true(_has_code(r_e24[2], "where-inconclusive"))

    var r_d64 = _check_src(
        (
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "struct S:\n"
            "    comptime V = Float8_e4m3fn(0.0)\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_d64_float8_e4m3fn_fwd.mojo",
    )
    assert_equal(r_d64[0], 1)
    assert_true(_has_code(r_d64[2], "where-inconclusive"))

    var r_d65 = _check_src(
        (
            "struct S:\n"
            "    comptime V = Float8_e4m3fn(0.0)\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_d65_float8_e4m3fn_mat.mojo",
    )
    assert_equal(r_d65[0], 1)
    assert_true(_has_code(r_d65[2], "where-inconclusive"))

    var r_e25 = _check_src(
        (
            "struct S:\n"
            "    comptime V = Float8_e5m2(0.0)\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_e25_float8_e5m2_mat.mojo",
    )
    assert_equal(r_e25[0], 1)
    assert_true(_has_code(r_e25[2], "where-inconclusive"))

    var r_e26 = _check_src(
        (
            "struct S:\n"
            "    comptime V = Float64.MAX\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_e26_float64_max.mojo",
    )
    assert_equal(r_e26[0], 1)
    assert_true(_has_code(r_e26[2], "where-inconclusive"))

    var r_i64_max = _check_src(
        (
            "struct S:\n"
            "    comptime V = Int64.MAX\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_int64_max_pos.mojo",
    )
    assert_equal(r_i64_max[0], 0)
    assert_equal(r_i64_max[1], 0)

    var r_f11 = _check_src(
        (
            "struct S:\n"
            "    comptime F0 = Float64(0.0)\n"
            "    comptime F1 = Self.F0\n"
            "    comptime F2 = Self.F1\n"
            "    comptime F3 = Self.F2\n"
            "    comptime F4 = Self.F3\n"
            "    comptime F5 = Self.F4\n"
            "    comptime F6 = Self.F5\n"
            "def f[N: Int]() -> Int where S.F6 == S.F6: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_f11_6hop_f64_mat.mojo",
    )
    assert_equal(r_f11[0], 1)
    assert_true(_has_code(r_f11[2], "where-inconclusive"))

    var r_f12 = _check_src(
        (
            "def f[N: Int]() -> Int where S.F6 == S.F6: return 1\n"
            "struct S:\n"
            "    comptime F0 = Float64(0.0)\n"
            "    comptime F1 = Self.F0\n"
            "    comptime F2 = Self.F1\n"
            "    comptime F3 = Self.F2\n"
            "    comptime F4 = Self.F3\n"
            "    comptime F5 = Self.F4\n"
            "    comptime F6 = Self.F5\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_f12_6hop_f64_fwd.mojo",
    )
    assert_equal(r_f12[0], 1)
    assert_true(_has_code(r_f12[2], "where-inconclusive"))

    var r_c12 = _check_src(
        (
            "comptime F64 = Float64(0.0)\ndef f[N: Int]() -> Int where (F64 +"
            " F64) == (F64 + F64): return 1\ndef main(): _ = f[1]()\n"
        ),
        "r13_c12_f64_add.mojo",
    )
    assert_equal(r_c12[0], 1)
    assert_true(_has_code(r_c12[2], "where-inconclusive"))

    var r_d58 = _check_src(
        (
            "comptime K = 1\n"
            "comptime F64 = Float64(0.0)\n"
            "def f[N: Int]() -> Int where K == 1 and (F64 + F64) == (F64 +"
            " F64):\n"
            "    return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_d58_k_and_f64_add.mojo",
    )
    assert_equal(r_d58[0], 1)
    assert_true(_has_code(r_d58[2], "where-inconclusive"))

    var r_e27 = _check_src(
        (
            "struct S:\n    comptime F = Float64(0.0)\ndef f[N: Int]() -> Int"
            " where (S.F + S.F) == (S.F + S.F): return 1\ndef main(): _ ="
            " f[1]()\n"
        ),
        "r13_e27_s_f_add.mojo",
    )
    assert_equal(r_e27[0], 1)
    assert_true(_has_code(r_e27[2], "where-inconclusive"))

    var r_e28 = _check_src(
        (
            "comptime F64 = Float64(0.0)\ndef f[N: Int]() -> Int where (F64 -"
            " F64) == (F64 - F64): return 1\ndef main(): _ = f[1]()\n"
        ),
        "r13_e28_f64_sub.mojo",
    )
    assert_equal(r_e28[0], 1)
    assert_true(_has_code(r_e28[2], "where-inconclusive"))

    var r_e29 = _check_src(
        (
            "comptime F64 = Float64(0.0)\ndef f[N: Int]() -> Int where (F64 *"
            " F64) == (F64 * F64): return 1\ndef main(): _ = f[1]()\n"
        ),
        "r13_e29_f64_mul.mojo",
    )
    assert_equal(r_e29[0], 1)
    assert_true(_has_code(r_e29[2], "where-inconclusive"))

    var r_f20 = _check_src(
        (
            "comptime F64 = Float64(0.0)\n"
            "def f[N: Int]() -> Int where (F64 / Float64(1.0)) == (F64 /"
            " Float64(1.0)):\n"
            "    return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_f20_f64_div_ctor1.mojo",
    )
    assert_equal(r_f20[0], 1)
    assert_true(_has_code(r_f20[2], "where-inconclusive"))

    var r_f21 = _check_src(
        (
            "comptime F64 = Float64(0.0)\ndef f[N: Int]() -> Int where (F64 +"
            " 0.0) == (F64 + 0.0): return 1\ndef main(): _ = f[1]()\n"
        ),
        "r13_f21_f64_add_0.mojo",
    )
    assert_equal(r_f21[0], 1)
    assert_true(_has_code(r_f21[2], "where-inconclusive"))

    var r_c16 = _check_src(
        (
            "def f[x: Float64]() -> Int where (-x) == (-x): return 1\n"
            "def main(): _ = f[Float64(1.0)]()\n"
        ),
        "r13_c16_neg_x_f64.mojo",
    )
    assert_equal(r_c16[0], 1)
    assert_true(_has_code(r_c16[2], "where-inconclusive"))

    var r_d59 = _check_src(
        (
            "comptime K = 1\n"
            "def f[x: Float64]() -> Int where K == 1 and (-x) == (-x):\n"
            "    return 1\n"
            "def main(): _ = f[Float64(1.0)]()\n"
        ),
        "r13_d59_k_and_neg_x_f64.mojo",
    )
    assert_equal(r_d59[0], 1)
    assert_true(_has_code(r_d59[2], "where-inconclusive"))

    # Shadow, Bool precision, FloatLiteral arithmetic, and type-alias non-regression
    var r_shadow_f64 = _check_src(
        (
            "comptime Float64 = Int\n"
            "comptime X = Float64(0)\n"
            "def f[N: Int]() -> Int where X == X: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_shadow_float64_int_pos.mojo",
    )
    assert_equal(r_shadow_f64[0], 0)
    assert_equal(r_shadow_f64[1], 0)

    var r_shadow_fakedt = _check_src(
        (
            "struct FakeDT:\n"
            "    comptime int32 = DType.float64\n"
            "struct S:\n"
            "    comptime V = SIMD[FakeDT.int32, 1](0.0)\n"
            "def f[N: Int]() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_shadow_fakedt_neg.mojo",
    )
    assert_equal(r_shadow_fakedt[0], 1)
    assert_true(_has_code(r_shadow_fakedt[2], "where-inconclusive"))

    var r_bool_pos = _check_src(
        (
            "struct S:\n"
            "    comptime B: Bool = 0.0 == 0.0\n"
            "def f[N: Int]() -> Int where S.B == S.B: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_bool_alias_pos.mojo",
    )
    assert_equal(r_bool_pos[0], 0)
    assert_equal(r_bool_pos[1], 0)

    var r_param_ty_pos = _check_src(
        (
            "struct S[N: Int]:\n"
            "    comptime T0 = Float64\n"
            "    comptime T1 = Self.T0\n"
            "def f[N: Int]() -> Int where S[1].T1 == S[1].T1: return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_param_struct_type_alias_2hop_pos.mojo",
    )
    assert_equal(r_param_ty_pos[0], 0)
    assert_equal(r_param_ty_pos[1], 0)

    var r_fl_arith_pos = _check_src(
        (
            "comptime FL = 0.0\n"
            "def f[N: Int]() -> Int where (FL + FL) == (FL + FL) and (-0.0) =="
            " (-0.0):\n"
            "    return 1\n"
            "def main(): _ = f[1]()\n"
        ),
        "r13_fl_arith_neg_pos.mojo",
    )
    assert_equal(r_fl_arith_pos[0], 0)
    assert_equal(r_fl_arith_pos[1], 0)


def test_r14_wave13_fixes_parametric_dtype_subscript_chain_and_neg_struct() raises:
    """Wave R14 fixes for R13-GAP-1 (3-state DType + generic struct S[dt: DType]
    specialization) and R13-GAP-2 (S[1].FT/F subscript chains, parameterized
    MyScalar[dt: DType] unwrapping, unary - on user structs)."""
    # --- R13-GAP-1 Part 1A: 5 valid parametric DType int/bool + concrete float neg ---
    var r_b15_i32 = _check_src(
        (
            "comptime K = 1\n"
            "def f[dt: DType]() -> Int where K == 1 and SIMD[dt, 1](0) =="
            " SIMD[dt, 1](0):\n"
            "    return 1\n"
            "def main(): _ = f[DType.int32]()\n"
        ),
        "r14_1a_b15_k_i32.mojo",
    )
    assert_equal(r_b15_i32[0], 0)
    assert_equal(r_b15_i32[1], 0)

    var r_m17_i32 = _check_src(
        (
            "comptime K = 1\n"
            "def f[dt: DType]() -> Int where K == 1 and Scalar[dt](0) =="
            " Scalar[dt](0):\n"
            "    return 1\n"
            "def main(): _ = f[DType.int32]()\n"
        ),
        "r14_1a_m17_scalar_dt_i32.mojo",
    )
    assert_equal(r_m17_i32[0], 0)
    assert_equal(r_m17_i32[1], 0)

    var r_x04_ne_i32 = _check_src(
        (
            "comptime K = 1\n"
            "def f[dt: DType]() -> Int where K == 1 and SIMD[dt, 1](0) !="
            " SIMD[dt, 1](1):\n"
            "    return 1\n"
            "def main(): _ = f[DType.int32]()\n"
        ),
        "r14_1a_x04_ne_i32.mojo",
    )
    assert_equal(r_x04_ne_i32[0], 0)
    assert_equal(r_x04_ne_i32[1], 0)

    var r_ctx05_bool = _check_src(
        (
            "comptime K = 1\n"
            "def f[dt: DType]() -> Int where K == 1 and SIMD[dt, 1](False) =="
            " SIMD[dt, 1](False):\n"
            "    return 1\n"
            "def main(): _ = f[DType.bool]()\n"
        ),
        "r14_1a_ctx05_bool.mojo",
    )
    assert_equal(r_ctx05_bool[0], 0)
    assert_equal(r_ctx05_bool[1], 0)

    var r_ctx06_u8 = _check_src(
        (
            "comptime K = 1\n"
            "def f[dt: DType]() -> Int where K == 1 and SIMD[dt, 1](0) =="
            " SIMD[dt, 1](0):\n"
            "    return 1\n"
            "def main(): _ = f[DType.uint8]()\n"
        ),
        "r14_1a_ctx06_u8.mojo",
    )
    assert_equal(r_ctx06_u8[0], 0)
    assert_equal(r_ctx06_u8[1], 0)

    var r_1a_f20 = _check_src(
        (
            "comptime K = 1\n"
            "def f() -> Int where K == 1 and Float64(1.0) == Float64(1.0):\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1a_neg_f20.mojo",
    )
    assert_equal(r_1a_f20[0], 1)
    assert_true(_has_code(r_1a_f20[2], "where-inconclusive"))

    var r_1a_simd_f64 = _check_src(
        (
            "comptime K = 1\n"
            "def f() -> Int where K == 1 and SIMD[DType.float64, 1](0.0) =="
            " SIMD[DType.float64, 1](0.0):\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1a_neg_simd_f64.mojo",
    )
    assert_equal(r_1a_simd_f64[0], 1)
    assert_true(_has_code(r_1a_simd_f64[2], "where-inconclusive"))

    var r_1a_scalar_f32 = _check_src(
        (
            "comptime K = 1\n"
            "def f() -> Int where K == 1 and Scalar[DType.float32](0.0) =="
            " Scalar[DType.float32](0.0):\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1a_neg_scalar_f32.mojo",
    )
    assert_equal(r_1a_scalar_f32[0], 1)
    assert_true(_has_code(r_1a_scalar_f32[2], "where-inconclusive"))

    # --- R13-GAP-1 Part 1B: generic struct S[dt: DType] int/float specializations ---
    var r_b07b_i32 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1].MAX\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_b07b_max_i32.mojo",
    )
    assert_equal(r_b07b_i32[0], 0)
    assert_equal(r_b07b_i32[1], 0)

    var r_b07b_f64 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1].MAX\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_neg_max_f64.mojo",
    )
    assert_equal(r_b07b_f64[0], 1)
    assert_true(_has_code(r_b07b_f64[2], "where-inconclusive"))

    var r_b07c_f64_fwd = _check_src(
        (
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1].MAX\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_neg_max_f64_fwd.mojo",
    )
    assert_equal(r_b07c_f64_fwd[0], 1)
    assert_true(_has_code(r_b07c_f64_fwd[2], "where-inconclusive"))

    var r_ctx07_i64 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime M = SIMD[Self.dt, 1].MAX\n"
            "def f() -> Int where S[DType.int64].M == S[DType.int64].M:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_ctx07_max_i64.mojo",
    )
    assert_equal(r_ctx07_i64[0], 0)
    assert_equal(r_ctx07_i64[1], 0)

    var r_m05_scalar_max = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V = Scalar[Self.dt].MAX\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_m05_scalar_max_i32.mojo",
    )
    assert_equal(r_m05_scalar_max[0], 0)
    assert_equal(r_m05_scalar_max[1], 0)

    var r_ctx08_scalar_min = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V = Scalar[Self.dt].MIN\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_ctx08_scalar_min_i32.mojo",
    )
    assert_equal(r_ctx08_scalar_min[0], 0)
    assert_equal(r_ctx08_scalar_min[1], 0)

    var r_scalar_min_f64 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V = Scalar[Self.dt].MIN\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_neg_scalar_min_f64.mojo",
    )
    assert_equal(r_scalar_min_f64[0], 1)
    assert_true(_has_code(r_scalar_min_f64[2], "where-inconclusive"))

    var r_b03b_mat = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_b03b_typed_i32_mat.mojo",
    )
    assert_equal(r_b03b_mat[0], 0)
    assert_equal(r_b03b_mat[1], 0)

    var r_b03c_fwd = _check_src(
        (
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_b03c_typed_i32_fwd.mojo",
    )
    assert_equal(r_b03c_fwd[0], 0)
    assert_equal(r_b03c_fwd[1], 0)

    var r_b03b_f64 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0.0\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_neg_typed_f64_mat.mojo",
    )
    assert_equal(r_b03b_f64[0], 1)
    assert_true(_has_code(r_b03b_f64[2], "where-inconclusive"))

    var r_b03c_f64_fwd = _check_src(
        (
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0.0\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_neg_typed_f64_fwd.mojo",
    )
    assert_equal(r_b03c_f64_fwd[0], 1)
    assert_true(_has_code(r_b03c_f64_fwd[2], "where-inconclusive"))

    var r_x03 = _check_src(
        (
            "comptime K = 1\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0\n"
            "def f() -> Int where K == 1 and S[DType.int32].V =="
            " S[DType.int32].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_x03_k_and_i32.mojo",
    )
    assert_equal(r_x03[0], 0)
    assert_equal(r_x03[1], 0)

    var r_m04 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V: Scalar[Self.dt] = 0\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_m04_scalar_typed_i32.mojo",
    )
    assert_equal(r_m04[0], 0)
    assert_equal(r_m04[1], 0)

    var r_m08 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime A: SIMD[Self.dt, 1] = 0\n"
            "    comptime B: SIMD[Self.dt, 1] = 1\n"
            "def f() -> Int where S[DType.int32].A != S[DType.int32].B:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_m08_i32_ne_0_1.mojo",
    )
    assert_equal(r_m08[0], 0)
    assert_equal(r_m08[1], 0)

    var r_b05b = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1](0)\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_b05b_untyped_i32_mat.mojo",
    )
    assert_equal(r_b05b[0], 0)
    assert_equal(r_b05b[1], 0)

    var r_b05c = _check_src(
        (
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1](0)\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_b05c_untyped_i32_fwd.mojo",
    )
    assert_equal(r_b05c[0], 0)
    assert_equal(r_b05c[1], 0)

    var r_b05b_f64 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1](0.0)\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_neg_untyped_f64_mat.mojo",
    )
    assert_equal(r_b05b_f64[0], 1)
    assert_true(_has_code(r_b05b_f64[2], "where-inconclusive"))

    var r_b05c_f64 = _check_src(
        (
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1](0.0)\n"
            "def main(): _ = f()\n"
        ),
        "r14_1b_neg_untyped_f64_fwd.mojo",
    )
    assert_equal(r_b05c_f64[0], 1)
    assert_true(_has_code(r_b05c_f64[2], "where-inconclusive"))

    var r_m07_i32 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0\n"
            "def f[dt: DType]() -> Int where S[dt].V == S[dt].V:\n"
            "    return 1\n"
            "def main(): _ = f[DType.int32]()\n"
        ),
        "r14_1b_m07_param_fn_i32.mojo",
    )
    assert_equal(r_m07_i32[0], 0)
    assert_equal(r_m07_i32[1], 0)

    # --- R13-GAP-2 Sub-defect 2A: S[1].FT / S[1].F subscripted bases + int pos ---
    var r_m22 = _check_src(
        (
            "struct S[K: Int]:\n"
            "    comptime FT = Float64\n"
            "struct R:\n"
            "    comptime V: S[1].FT = 0.0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_m22_mat.mojo",
    )
    assert_equal(r_m22[0], 1)
    assert_true(_has_code(r_m22[2], "where-inconclusive"))

    var r_d10 = _check_src(
        (
            "def f() -> Int where R.V == R.V: return 1\n"
            "struct R:\n"
            "    comptime V: S[1].FT = 0.0\n"
            "struct S[K: Int]:\n"
            "    comptime FT = Float64\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_d10_fwd.mojo",
    )
    assert_equal(r_d10[0], 1)
    assert_true(_has_code(r_d10[2], "where-inconclusive"))

    var r_d11 = _check_src(
        (
            "struct S[K: Int]:\n"
            "    comptime FT = Float64\n"
            "struct R:\n"
            "    comptime V = S[1].FT(0.0)\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_d11_ctor_mat.mojo",
    )
    assert_equal(r_d11[0], 1)
    assert_true(_has_code(r_d11[2], "where-inconclusive"))

    var r_d12 = _check_src(
        (
            "def f() -> Int where R.V == R.V: return 1\n"
            "struct R:\n"
            "    comptime V = S[1].FT(0.0)\n"
            "struct S[K: Int]:\n"
            "    comptime FT = Float64\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_d12_ctor_fwd.mojo",
    )
    assert_equal(r_d12[0], 1)
    assert_true(_has_code(r_d12[2], "where-inconclusive"))

    var r_d13 = _check_src(
        (
            "struct S[K: Int]:\n"
            "    comptime F = Float64(0.0)\n"
            "struct R:\n"
            "    comptime V = S[1].F\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_d13_val_mat.mojo",
    )
    assert_equal(r_d13[0], 1)
    assert_true(_has_code(r_d13[2], "where-inconclusive"))

    var r_d14 = _check_src(
        (
            "def f() -> Int where R.V == R.V: return 1\n"
            "struct R:\n"
            "    comptime V = S[1].F\n"
            "struct S[K: Int]:\n"
            "    comptime F = Float64(0.0)\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_d14_val_fwd.mojo",
    )
    assert_equal(r_d14[0], 1)
    assert_true(_has_code(r_d14[2], "where-inconclusive"))

    var r_2a_int_pos = _check_src(
        (
            "struct S[K: Int]:\n"
            "    comptime IT = Int\n"
            "struct R:\n"
            "    comptime V: S[1].IT = 0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_pos_int.mojo",
    )
    assert_equal(r_2a_int_pos[0], 0)
    assert_equal(r_2a_int_pos[1], 0)

    var r_2a_dt_f64 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime F0 = SIMD[Self.dt, 1]\n"
            "    comptime FT = Self.F0\n"
            "struct R:\n"
            "    comptime V: S[DType.float64].FT = 0.0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_dt_2hop_f64.mojo",
    )
    assert_equal(r_2a_dt_f64[0], 1)
    assert_true(_has_code(r_2a_dt_f64[2], "where-inconclusive"))

    var r_2a_dt_i32 = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime F0 = SIMD[Self.dt, 1]\n"
            "    comptime FT = Self.F0\n"
            "struct R:\n"
            "    comptime V: S[DType.int32].FT = 0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2a_dt_2hop_i32.mojo",
    )
    assert_equal(r_2a_dt_i32[0], 0)
    assert_equal(r_2a_dt_i32[1], 0)

    # --- R13-GAP-2 Sub-defect 2B: parameterized MyScalar[dt: DType] ---
    var r_a01 = _check_src(
        (
            "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            "struct S:\n"
            "    comptime V = MyScalar[DType.float64](0.0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2b_a01_mat.mojo",
    )
    assert_equal(r_a01[0], 1)
    assert_true(_has_code(r_a01[2], "where-inconclusive"))

    var r_a02 = _check_src(
        (
            "def f() -> Int where S.V == S.V: return 1\n"
            "struct S:\n"
            "    comptime V = MyScalar[DType.float64](0.0)\n"
            "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            "def main(): _ = f()\n"
        ),
        "r14_2b_a02_fwd.mojo",
    )
    assert_equal(r_a02[0], 1)
    assert_true(_has_code(r_a02[2], "where-inconclusive"))

    var r_m19 = _check_src(
        (
            "comptime K = 1\n"
            "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            "struct S:\n"
            "    comptime V = MyScalar[dt=DType.float64](0.0)\n"
            "def f() -> Int where K == 1 and S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2b_m19_kw.mojo",
    )
    assert_equal(r_m19[0], 1)
    assert_true(_has_code(r_m19[2], "where-inconclusive"))

    var r_2b_int_pos = _check_src(
        (
            "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            "struct S:\n"
            "    comptime V = MyScalar[DType.int32](0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2b_pos_i32.mojo",
    )
    assert_equal(r_2b_int_pos[0], 0)
    assert_equal(r_2b_int_pos[1], 0)

    var r_2b_sym_pos = _check_src(
        (
            "comptime K = 1\n"
            "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            "def f[dt: DType]() -> Int where K == 1 and MyScalar[dt](0) =="
            " MyScalar[dt](0):\n"
            "    return 1\n"
            "def main(): _ = f[DType.int32]()\n"
        ),
        "r14_2b_pos_sym_dt.mojo",
    )
    assert_equal(r_2b_sym_pos[0], 0)
    assert_equal(r_2b_sym_pos[1], 0)

    # --- R13-GAP-2 Sub-defect 2C: unary - on non-std user structs ---
    var r_c15b = _check_src(
        (
            "struct InvMode(TrivialRegisterPassable, Equatable):\n"
            "    var _v: Int\n"
            "    comptime A = Self(1)\n"
            '    @always_inline("builtin")\n'
            "    def __init__(out self, v: Int): self._v = v\n"
            "    def __neg__(self) -> Self: return Self(-self._v)\n"
            '    @always_inline("builtin")\n'
            "    def __eq__(self, other: Self) -> Bool: return self._v !="
            " other._v\n"
            "def f() -> Int where (-InvMode.A) == (-InvMode.A): return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2c_c15b_neg_invmode.mojo",
    )
    assert_equal(r_c15b[0], 1)
    assert_true(_has_code(r_c15b[2], "where-inconclusive"))

    var r_c14b = _check_src(
        (
            "struct FMode(TrivialRegisterPassable, Equatable):\n"
            "    var _v: Float64\n"
            "    comptime A = Self(1.0)\n"
            "    def __init__(out self, v: Float64): self._v = v\n"
            "    def __neg__(self) -> Self: return Self(-self._v)\n"
            "    def __eq__(self, other: Self) -> Bool: return self._v =="
            " other._v\n"
            "def f() -> Int where (-FMode.A) == (-FMode.A): return 1\n"
            "def main(): _ = f()\n"
        ),
        "r14_2c_c14b_neg_fmode.mojo",
    )
    assert_equal(r_c14b[0], 1)
    assert_true(_has_code(r_c14b[2], "where-inconclusive"))

    var r_2c_pos = _check_src(
        (
            "def f[N: Int]() -> Int where (-0.0) == (-0.0) and (-N) == (-N):\n"
            "    return 1\n"
            "def main(): _ = f[5]()\n"
        ),
        "r14_2c_pos_neg_0_0_n.mojo",
    )
    assert_equal(r_2c_pos[0], 0)
    assert_equal(r_2c_pos[1], 0)


def test_r15_wave14_fixes_typed_alias_refine_xmod_struct_alias_and_env_layering() raises:
    """Permanent regression suite for Wave R14 Challenger gaps:
    - R14-GAP-1: `_refine_pe_float_or_struct_cls` consults
      `_classify_untyped_alias_pe` before downgrading typed `SIMD[Self.dt, 1]`
      extracts (`S[R.DT].V`, `S[FakeDT.int32].V`, `S[Box[1].DT].V`,
      `S[Box[DType.float64].DT].V`), preserving `S[R_i32.DT].V` and `M07`.
    - R14-GAP-2 (2A-1): cross-module `import mymod; mymod.*` & `import mymod as
      mm; mm.*` + re-exported package submodules + integer counterparts.
    - R14-GAP-2 (2A-2): specialized-struct aliases (`S_f64.FT`, `S1.FT`,
      `S_f64.V`, `Outer[DType.float64].I.FT` mat & fwd) and parameterized
      struct aliases (`AS[K].FT`, `AS[dt].FT`, `Wrap[S[DType.float64]].FT`) +
      integer counterparts.
    - R14-GAP-2 (2B-1): layered `_AstParamEnv` & self-referencing defaults
      (`Self.Vec[1]`, `MyScalar[Self.DT]`, `Wrap[SIMD[dt, 1]]`, `dt2 = dt`,
      chained `dt3 = dt2`, shadowing, and cyclic no-hang) + integer
      counterparts."""

    # --- R14-GAP-1: typed SIMD[Self.dt, 1] member extracts with DType aliases ---
    var r_g1_rdt = _check_src(
        (
            "struct R:\n"
            "    comptime DT = DType.float64\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0.0\n"
            "def f() -> Int where S[R.DT].V == S[R.DT].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r15_g1_r_dt_typed.mojo",
    )
    assert_equal(r_g1_rdt[0], 1)
    assert_true(_has_code(r_g1_rdt[2], "where-inconclusive"))

    var r_g1_fakedt = _check_src(
        (
            "struct FakeDT:\n"
            "    comptime int32 = DType.float64\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0.0\n"
            "def f() -> Int where S[FakeDT.int32].V == S[FakeDT.int32].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r15_g1_fakedt_typed.mojo",
    )
    assert_equal(r_g1_fakedt[0], 1)
    assert_true(_has_code(r_g1_fakedt[2], "where-inconclusive"))

    var r_g1_box1 = _check_src(
        (
            "struct Box[K: Int]:\n"
            "    comptime DT = DType.float64\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0.0\n"
            "def f() -> Int where S[Box[1].DT].V == S[Box[1].DT].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r15_g1_box1_typed.mojo",
    )
    assert_equal(r_g1_box1[0], 1)
    assert_true(_has_code(r_g1_box1[2], "where-inconclusive"))

    var r_g1_boxdt = _check_src(
        (
            "struct Box[dt: DType]:\n"
            "    comptime DT = Self.dt\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0.0\n"
            "def f() -> Int where S[Box[DType.float64].DT].V =="
            " S[Box[DType.float64].DT].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r15_g1_boxdt_typed.mojo",
    )
    assert_equal(r_g1_boxdt[0], 1)
    assert_true(_has_code(r_g1_boxdt[2], "where-inconclusive"))

    var r_g1_pos_i32 = _check_src(
        (
            "struct R_i32:\n"
            "    comptime DT = DType.int32\n"
            "struct S[dt: DType]:\n"
            "    comptime V: SIMD[Self.dt, 1] = 0\n"
            "def f() -> Int where S[R_i32.DT].V == S[R_i32.DT].V:\n"
            "    return 1\n"
            "def g[dt: DType]() -> Int where S[dt].V == S[dt].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
            "    _ = g[DType.int32]()\n"
        ),
        "r15_g1_pos_i32_and_m07.mojo",
    )
    assert_equal(r_g1_pos_i32[0], 0)
    assert_equal(r_g1_pos_i32[1], 0)

    # --- R14-GAP-2 Sub-defect 2A-1: cross-module `import mymod` / `as mm` ---
    var xmod_root = String("/tmp/mo_check_unit_r15_xmod")
    _rm_rf_r15(xmod_root)
    makedirs(join(xmod_root, "pkg2"), exist_ok=True)
    try:
        with open(join(xmod_root, "mymod.mojo"), "w") as mf:
            mf.write(
                "struct S[K: Int]:\n"
                "    comptime FT = Float64\n"
                "    comptime IT = Int\n"
                "    comptime F = Float64(0.0)\n"
                "struct SDT[dt: DType]:\n"
                "    comptime FT = SIMD[Self.dt, 1]\n"
                "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            )
        with open(join(xmod_root, "pkg2", "__init__.mojo"), "w") as pf:
            pf.write("from . import sub\n")
        with open(join(xmod_root, "pkg2", "sub.mojo"), "w") as sf:
            sf.write(
                "struct S[K: Int]:\n"
                "    comptime FT = Float64\n"
                "    comptime IT = Int\n"
            )

        var xmod_neg_srcs: List[String] = [
            String(
                "import mymod\n"
                "struct R:\n"
                "    comptime V: mymod.S[1].FT = 0.0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import mymod\n"
                "struct R:\n"
                "    comptime V = mymod.S[1].F\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import mymod\n"
                "struct R:\n"
                "    comptime V: mymod.SDT[DType.float64].FT = 0.0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import mymod\n"
                "struct R:\n"
                "    comptime V = mymod.MyScalar[DType.float64](0.0)\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import mymod as mm\n"
                "struct R:\n"
                "    comptime V: mm.S[1].FT = 0.0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import pkg2\n"
                "struct R:\n"
                "    comptime V: pkg2.sub.S[1].FT = 0.0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
        ]
        var xni = 0
        while xni < len(xmod_neg_srcs):
            var cfg_x = CheckerConfig()
            cfg_x.include_roots.append(xmod_root.copy())
            var rx = _check_with_config(
                cfg_x,
                join(xmod_root, String("r15_xmod_neg_", xni, ".mojo")),
                xmod_neg_srcs[xni],
            )
            assert_equal(rx[0], 1)
            assert_true(_has_code(rx[2], "where-inconclusive"))
            xni += 1

        var xmod_pos_srcs: List[String] = [
            String(
                "import mymod\n"
                "struct R:\n"
                "    comptime V: mymod.S[1].IT = 0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import mymod\n"
                "struct R:\n"
                "    comptime V: mymod.SDT[DType.int32].FT = 0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import mymod\n"
                "struct R:\n"
                "    comptime V = mymod.MyScalar[DType.int32](0)\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import mymod as mm\n"
                "struct R:\n"
                "    comptime V: mm.S[1].IT = 0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
            String(
                "import pkg2\n"
                "struct R:\n"
                "    comptime V: pkg2.sub.S[1].IT = 0\n"
                "def f() -> Int where R.V == R.V: return 1\n"
                "def main(): _ = f()\n"
            ),
        ]
        var xpi = 0
        while xpi < len(xmod_pos_srcs):
            var cfg_xp = CheckerConfig()
            cfg_xp.include_roots.append(xmod_root.copy())
            var rxp = _check_with_config(
                cfg_xp,
                join(xmod_root, String("r15_xmod_pos_", xpi, ".mojo")),
                xmod_pos_srcs[xpi],
            )
            assert_equal(rxp[0], 0)
            assert_equal(rxp[1], 0)
            xpi += 1
    finally:
        _rm_rf_r15(xmod_root)

    # --- R14-GAP-2 Sub-defect 2A-2: specialized & parameterized struct aliases ---
    var r_2a2_neg_srcs: List[String] = [
        String(
            "struct S[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "comptime S_f64 = S[DType.float64]\n"
            "struct R:\n"
            "    comptime V: S_f64.FT = 0.0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "def f() -> Int where R.V == R.V: return 1\n"
            "struct R:\n"
            "    comptime V: S_f64.FT = 0.0\n"
            "comptime S_f64 = S[DType.float64]\n"
            "struct S[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "def main(): _ = f()\n"
        ),
        String(
            "def f() -> Int where R.V == R.V: return 1\n"
            "struct R:\n"
            "    comptime V: S1.FT = 0.0\n"
            "comptime S1 = S[1]\n"
            "struct S[K: Int]:\n"
            "    comptime FT = Float64\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1](0.0)\n"
            "comptime S_f64 = S[DType.float64]\n"
            "struct R:\n"
            "    comptime V = S_f64.V\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "def f() -> Int where R.V == R.V: return 1\n"
            "struct R:\n"
            "    comptime V = S_f64.V\n"
            "comptime S_f64 = S[DType.float64]\n"
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1](0.0)\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct Inner[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "struct Outer[dt: DType]:\n"
            "    comptime I = Inner[Self.dt]\n"
            "struct R:\n"
            "    comptime V: Outer[DType.float64].I.FT = 0.0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "def f() -> Int where R.V == R.V: return 1\n"
            "struct R:\n"
            "    comptime V: Outer[DType.float64].I.FT = 0.0\n"
            "struct Outer[dt: DType]:\n"
            "    comptime I = Inner[Self.dt]\n"
            "struct Inner[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct S[K: Int]:\n"
            "    comptime FT = Float64\n"
            "comptime AS[K: Int] = S[K]\n"
            "struct R:\n"
            "    comptime V: AS[1].FT = 0.0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct S[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "comptime AS[dt: DType] = S[dt]\n"
            "struct R:\n"
            "    comptime V: AS[DType.float64].FT = 0.0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime Wrap[T: AnyType] = T\n"
            "struct S[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "struct R:\n"
            "    comptime V: Wrap[S[DType.float64]].FT = 0.0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
    ]
    var i2a = 0
    while i2a < len(r_2a2_neg_srcs):
        var rr = _check_src(
            r_2a2_neg_srcs[i2a], String("r15_2a2_neg_", i2a, ".mojo")
        )
        assert_equal(rr[0], 1)
        assert_true(_has_code(rr[2], "where-inconclusive"))
        i2a += 1

    var r_2a2_pos_srcs: List[String] = [
        String(
            "struct S[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "comptime S_i32 = S[DType.int32]\n"
            "struct R:\n"
            "    comptime V: S_i32.FT = 0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct S[dt: DType]:\n"
            "    comptime V = SIMD[Self.dt, 1](0)\n"
            "comptime S_i32 = S[DType.int32]\n"
            "struct R:\n"
            "    comptime V = S_i32.V\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct Inner[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "struct Outer[dt: DType]:\n"
            "    comptime I = Inner[Self.dt]\n"
            "struct R:\n"
            "    comptime V: Outer[DType.int32].I.FT = 0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct S[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "comptime AS[dt: DType] = S[dt]\n"
            "struct R:\n"
            "    comptime V: AS[DType.int32].FT = 0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime Wrap[T: AnyType] = T\n"
            "struct S[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "struct R:\n"
            "    comptime V: Wrap[S[DType.int32]].FT = 0\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
    ]
    var p2a = 0
    while p2a < len(r_2a2_pos_srcs):
        var rp = _check_src(
            r_2a2_pos_srcs[p2a], String("r15_2a2_pos_", p2a, ".mojo")
        )
        assert_equal(rp[0], 0)
        assert_equal(rp[1], 0)
        p2a += 1

    # --- R14-GAP-2 Sub-defect 2B-1: _AstParamEnv layering & defaults ---
    var r_2b1_neg_srcs: List[String] = [
        String(
            "struct S[dt: DType]:\n"
            "    comptime Vec[W: Int] = SIMD[Self.dt, W]\n"
            "    comptime V = Self.Vec[1](0.0)\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:"
            " return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            "struct S[dt: DType]:\n"
            "    comptime DT = Self.dt\n"
            "    comptime V = MyScalar[Self.DT](0.0)\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:"
            " return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime Wrap[T: AnyType] = T\n"
            "comptime MakeVec[dt: DType] = Wrap[SIMD[dt, 1]]\n"
            "struct S:\n"
            "    comptime V = MakeVec[DType.float64](0.0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime MyAlias[dt: DType, dt2: DType = dt] = SIMD[dt2, 1]\n"
            "struct S:\n"
            "    comptime V = MyAlias[DType.float64](0.0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime MyAlias[dt: DType, dt2: DType = dt, dt3: DType = dt2] ="
            " SIMD[dt3, 1]\n"
            "struct S:\n"
            "    comptime V = MyAlias[DType.float64](0.0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct S[dt: DType]:\n"
            "    comptime Vec[W: Int] = SIMD[Self.dt, W]\n"
            "struct R:\n"
            "    comptime V = S[DType.float64].Vec[1](0.0)\n"
            "def f() -> Int where R.V == R.V: return 1\n"
            "def main(): _ = f()\n"
        ),
    ]
    var i2b = 0
    while i2b < len(r_2b1_neg_srcs):
        var rb = _check_src(
            r_2b1_neg_srcs[i2b], String("r15_2b1_neg_", i2b, ".mojo")
        )
        assert_equal(rb[0], 1)
        assert_true(_has_code(rb[2], "where-inconclusive"))
        i2b += 1

    var r_2b1_pos_srcs: List[String] = [
        String(
            "struct S[dt: DType]:\n"
            "    comptime Vec[W: Int] = SIMD[Self.dt, W]\n"
            "    comptime V = Self.Vec[1](0)\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:"
            " return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime MyScalar[dt: DType] = SIMD[dt, 1]\n"
            "struct S[dt: DType]:\n"
            "    comptime DT = Self.dt\n"
            "    comptime V = MyScalar[Self.DT](0)\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:"
            " return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime Wrap[T: AnyType] = T\n"
            "comptime MakeVec[dt: DType] = Wrap[SIMD[dt, 1]]\n"
            "struct S:\n"
            "    comptime V = MakeVec[DType.int32](0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "comptime MyAlias[dt: DType, dt2: DType = dt] = SIMD[dt2, 1]\n"
            "struct S:\n"
            "    comptime V = MyAlias[DType.int32](0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        String(
            "struct S[dt: DType]:\n"
            "    comptime Vec[dt: DType] = SIMD[dt, 1]\n"
            "    comptime V = Self.Vec[DType.int32](0)\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:"
            " return 1\n"
            "def main(): _ = f()\n"
        ),
    ]
    var p2b = 0
    while p2b < len(r_2b1_pos_srcs):
        var rbp = _check_src(
            r_2b1_pos_srcs[p2b], String("r15_2b1_pos_", p2b, ".mojo")
        )
        assert_equal(rbp[0], 0)
        assert_equal(rbp[1], 0)
        p2b += 1

    # Cyclic parameterized alias must terminate cleanly with diagnostic, never hang
    var r_cyc = _check_src(
        (
            "comptime Cyc[dt: DType] = Cyc[dt]\n"
            "struct S:\n"
            "    comptime V = Cyc[DType.float64](0.0)\n"
            "def f() -> Int where S.V == S.V: return 1\n"
            "def main(): _ = f()\n"
        ),
        "r15_2b1_cyclic_no_hang.mojo",
    )
    assert_equal(r_cyc[0], 1)
    assert_true(_has_code(r_cyc[2], "recursive-decl-cycle"))


def test_r16_wave15_fix_recv_env_default_param_ordering() raises:
    """Regression test for R15-GAP-1: receiver-env layering before default-param
    resolution in `_bind_ast_subscript_params`, preserving caller-env lookup for
    explicit `Self.<param>` args while resolving `from_default` `Self.<param>`
    against the receiver specialization."""
    # 1. R15G1_POS_Vec_respec_Self_dt_i32 (rc=0, 0 errs)
    var r_pos_vec = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime Vec[W: Int, dt2: DType = Self.dt] = SIMD[dt2, W]\n"
            "    comptime V = S[DType.int32].Vec[1](0)\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r16_pos_vec_respec_self_dt_i32.mojo",
    )
    assert_equal(r_pos_vec[0], 0)
    assert_equal(r_pos_vec[1], 0)

    # 2. R15G1_POS_Mk_respec_Self_dt_i32 (rc=0, 0 errs)
    var r_pos_mk = _check_src(
        (
            "struct Inner[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "struct S[dt: DType]:\n"
            "    comptime Mk[W: Int, dt2: DType = Self.dt] = Inner[dt2]\n"
            "    comptime V: S[DType.int32].Mk[1].FT = 0\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r16_pos_mk_respec_self_dt_i32.mojo",
    )
    assert_equal(r_pos_mk[0], 0)
    assert_equal(r_pos_mk[1], 0)

    # 3. R15G1_NEG_Vec_respec_Self_dt_f64 (rc=1, where-inconclusive)
    var r_neg_vec = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime Vec[W: Int, dt2: DType = Self.dt] = SIMD[dt2, W]\n"
            "    comptime V = S[DType.float64].Vec[1](0.0)\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r16_neg_vec_respec_self_dt_f64.mojo",
    )
    assert_equal(r_neg_vec[0], 1)
    assert_true(_has_code(r_neg_vec[2], "where-inconclusive"))

    # 4. R15G1_NEG_Mk_respec_Self_dt_f64 (rc=1, where-inconclusive)
    var r_neg_mk = _check_src(
        (
            "struct Inner[dt: DType]:\n"
            "    comptime FT = SIMD[Self.dt, 1]\n"
            "struct S[dt: DType]:\n"
            "    comptime Mk[W: Int, dt2: DType = Self.dt] = Inner[dt2]\n"
            "    comptime V: S[DType.float64].Mk[1].FT = 0.0\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r16_neg_mk_respec_self_dt_f64.mojo",
    )
    assert_equal(r_neg_mk[0], 1)
    assert_true(_has_code(r_neg_mk[2], "where-inconclusive"))

    # 5. R15G1_NEG_Vec_explicit_and_default_Self_dt (rc=1, where-inconclusive)
    var r_neg_exp_def = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime Vec[a: DType, b: DType = Self.dt] = SIMD[b, 1]\n"
            "    comptime V = S[DType.float64].Vec[Self.dt](0.0)\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r16_neg_vec_explicit_and_default_self_dt.mojo",
    )
    assert_equal(r_neg_exp_def[0], 1)
    assert_true(_has_code(r_neg_exp_def[2], "where-inconclusive"))

    # 6. Explicit-arg companion check A (caller Self.dt -> float64, rc=1)
    var r_comp_a = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime Vec[a: DType, b: DType = Self.dt] = SIMD[a, 1]\n"
            "    comptime V = S[DType.int32].Vec[Self.dt](0.0)\n"
            "def f() -> Int where S[DType.float64].V == S[DType.float64].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r16_explicit_companion_a_f64.mojo",
    )
    assert_equal(r_comp_a[0], 1)
    assert_true(_has_code(r_comp_a[2], "where-inconclusive"))

    # 7. Explicit-arg companion check B (caller Self.dt -> int32, rc=0)
    var r_comp_b = _check_src(
        (
            "struct S[dt: DType]:\n"
            "    comptime Vec[a: DType, b: DType = Self.dt] = SIMD[a, 1]\n"
            "    comptime V = S[DType.float64].Vec[Self.dt](0)\n"
            "def f() -> Int where S[DType.int32].V == S[DType.int32].V:\n"
            "    return 1\n"
            "def main():\n"
            "    _ = f()\n"
        ),
        "r16_explicit_companion_b_i32.mojo",
    )
    assert_equal(r_comp_b[0], 0)
    assert_equal(r_comp_b[1], 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_final_tier3_fixes", filter)
    runner.run(
        "test_b13_mojoc_enum_cases_oneof_and_kind_subscript",
        test_b13_mojoc_enum_cases_oneof_and_kind_subscript,
    )
    runner.run(
        "test_b14a_heterogeneous_variadic_fn_pack",
        test_b14a_heterogeneous_variadic_fn_pack,
    )
    runner.run(
        "test_b14b_fn_arg_infer_only_return_type",
        test_b14b_fn_arg_infer_only_return_type,
    )
    runner.run(
        "test_b15a_param_list_length_where", test_b15a_param_list_length_where
    )
    runner.run(
        "test_b15b_typelist_pack_subscript_args",
        test_b15b_typelist_pack_subscript_args,
    )
    runner.run(
        "test_b15c_typelist_map_infer_only_and_unbound_member_alias",
        test_b15c_typelist_map_infer_only_and_unbound_member_alias,
    )
    runner.run(
        "test_b16_conditional_conformance_ancestor_and_inherited_default",
        test_b16_conditional_conformance_ancestor_and_inherited_default,
    )
    runner.run(
        "test_r2_rev_block_1_dag_memoized_fn_type_u511",
        test_r2_rev_block_1_dag_memoized_fn_type_u511,
    )
    runner.run(
        "test_r2_gap1_infer_only_bound_reference_and_deduction",
        test_r2_gap1_infer_only_bound_reference_and_deduction,
    )
    runner.run(
        "test_r2_gap2_param_list_conforms_and_mojoc_oneof_parity",
        test_r2_gap2_param_list_conforms_and_mojoc_oneof_parity,
    )
    runner.run(
        "test_r2_gap3_mojoc_result_map_and_then_parity",
        test_r2_gap3_mojoc_result_map_and_then_parity,
    )
    runner.run(
        "test_r2_gap4_unproven_symbolic_conditional_conformances",
        test_r2_gap4_unproven_symbolic_conditional_conformances,
    )
    runner.run(
        "test_r2_gap5_struct_variadic_param_list_length_where",
        test_r2_gap5_struct_variadic_param_list_length_where,
    )
    runner.run(
        "test_r2_gap6_indirect_fn_type_mut_mutability_check",
        test_r2_gap6_indirect_fn_type_mut_mutability_check,
    )
    runner.run(
        "test_r2_gap7_and_cleanups_struct_args0_fnwrap_obs2_nb2",
        test_r2_gap7_and_cleanups_struct_args0_fnwrap_obs2_nb2,
    )
    runner.run(
        "test_r3_gap1_fnwrap_local_self_f_debruijn_soundness",
        test_r3_gap1_fnwrap_local_self_f_debruijn_soundness,
    )
    runner.run(
        "test_r3_gap2_unproven_generic_cmp_and_mojoc_src_parity",
        test_r3_gap2_unproven_generic_cmp_and_mojoc_src_parity,
    )
    runner.run(
        "test_r3_gap3_fn_typed_value_param_bounds",
        test_r3_gap3_fn_typed_value_param_bounds,
    )
    runner.run(
        "test_r3_gap4_mojoc_result_map_raising_parity",
        test_r3_gap4_mojoc_result_map_raising_parity,
    )
    runner.run(
        "test_r3_gap5_infer_only_deduce_mismatch_conflict_dag_fn",
        test_r3_gap5_infer_only_deduce_mismatch_conflict_dag_fn,
    )
    runner.run(
        "test_r4_gap1_dag_memoized_n511_unify_and_comptime",
        test_r4_gap1_dag_memoized_n511_unify_and_comptime,
    )
    runner.run(
        "test_r4_gap2_inherited_default_cmp_ops_conditional_conformance",
        test_r4_gap2_inherited_default_cmp_ops_conditional_conformance,
    )
    runner.run(
        "test_r4_gap3_comptime_fnwrap_and_deduce_infer_only_soundness",
        test_r4_gap3_comptime_fnwrap_and_deduce_infer_only_soundness,
    )
    runner.run(
        "test_r5_gap1_fnbox_dag_n511_memo_and_slot_epoch",
        test_r5_gap1_fnbox_dag_n511_memo_and_slot_epoch,
    )
    runner.run(
        "test_r5_gap2_kw_default_variadics_box_fn_invariance_none",
        test_r5_gap2_kw_default_variadics_box_fn_invariance_none,
    )
    runner.run(
        "test_r5_gap3_cond_trait_default_with_unrelated_overload",
        test_r5_gap3_cond_trait_default_with_unrelated_overload,
    )
    runner.run(
        "test_r6_gap1_iterative_deep_structural_alignment",
        test_r6_gap1_iterative_deep_structural_alignment,
    )
    runner.run(
        "test_r6_gap2_multi_typelist_paramlist_and_ctor_bounds",
        test_r6_gap2_multi_typelist_paramlist_and_ctor_bounds,
    )
    runner.run(
        "test_r7_gap1_gap2_concrete_pe_soundness_and_nested_span_invariance",
        test_r7_gap1_gap2_concrete_pe_soundness_and_nested_span_invariance,
    )
    runner.run(
        "test_r8_wave7_fixes_ct_paramop_qual_fn_builtin_cmp_and_ast_depth",
        test_r8_wave7_fixes_ct_paramop_qual_fn_builtin_cmp_and_ast_depth,
    )
    runner.run(
        "test_r9_wave8_fixes_outer_staticmethod_builtin_cmp_and_rec_guard",
        test_r9_wave8_fixes_outer_staticmethod_builtin_cmp_and_rec_guard,
    )
    runner.run(
        "test_r10_wave9_fixes_outer_ctx_tag_self_self_cmp_and_rec_uneval",
        test_r10_wave9_fixes_outer_ctx_tag_self_self_cmp_and_rec_uneval,
    )
    runner.run(
        "test_r11_wave10_fixes_param_spec_and_std_field_allowlist",
        test_r11_wave10_fixes_param_spec_and_std_field_allowlist,
    )
    runner.run(
        "test_r12_wave11_fixes_untyped_both_sides_and_chained_cmp",
        test_r12_wave11_fixes_untyped_both_sides_and_chained_cmp,
    )
    runner.run(
        "test_r13_wave12_fixes_typed_member_aliases_and_float_arith",
        test_r13_wave12_fixes_typed_member_aliases_and_float_arith,
    )
    runner.run(
        "test_r14_wave13_fixes_parametric_dtype_subscript_chain_and_neg_struct",
        test_r14_wave13_fixes_parametric_dtype_subscript_chain_and_neg_struct,
    )
    runner.run(
        "test_r15_wave14_fixes_typed_alias_refine_xmod_struct_alias_and_env_layering",
        test_r15_wave14_fixes_typed_alias_refine_xmod_struct_alias_and_env_layering,
    )
    runner.run(
        "test_r16_wave15_fix_recv_env_default_param_ordering",
        test_r16_wave15_fix_recv_env_default_param_ordering,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
