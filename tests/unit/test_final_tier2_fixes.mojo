"""Permanent unit regression suite for Phase 1 Step 1.2 Tier 2 Clusters B8-B12.

Covers:
- B8: Bundled fallback `std.mojoc` native checksum validation vs user `-I`
      `--expected-mlir-checksum` enforcement (strict enforcement preserved for
      all user `-I` archives including explicitly supplied `std.mojoc`)
- B9: `SourceDir` dotted submodule member access (`sub.leaf.LEAF_VAL`,
      multi-level `a.b.c.DEEP_VAL`, `SourceDir -> SourcePackage`, and
      `undefined-member` on nonexistent child modules)
- B10: Deferred Finding 1 negative parity — concrete type equality ternary
       folding (`String if pw == Int8 else Int`) and REV-order
       `WhereAssumptionSet` type contradiction (`where-violated` at body call)
- B11a: Guided container tuple `List[Tuple[Int, Optional[Int]]]` with
        `[(1, 1 if c else None)]` while preserving strict `T2-E3` non-widening
- B11b: Deferred `if_else` contextual `.member` probing in call arguments
        (`takes_color(.red if cond else .blue)`) while preserving
        `inferred-member-no-context` on unguided/generic uses
- B11c: Explicit param `.member` probe error preservation (`undefined-member`
        naming the missing member) and unique-candidate `where-violated`
        reporting (`req_red[.blue]()`)
- B11d: `synthetic_base_override` `undefined-member` emission on missing member
        in overloaded call (`pick(1, .missing_member)`) with zero cascade
- B12: Cross-trait and inherited `diamond-default-conflict` with ancestor
       override pruning, explicit struct override, overloaded defaults, and
       abstract-vs-default non-conflict
"""

from std.collections import List, Optional
from std.os import listdir, makedirs, remove, rmdir, symlink
from std.os.path import dirname, exists, isdir, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.mojoc.mpkg import find_default_std_mojoc_path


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
    name: String = "t2_fix_test.mojo",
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
) -> Tuple[Int, Int, Int, List[String], List[String]]:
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
    return (res.exit_code, res.error_count, res.warning_count, codes^, texts^)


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


def _count_code(codes: List[String], target: String) -> Int:
    var n = 0
    for i in range(len(codes)):
        if codes[i] == target:
            n += 1
    return n


def test_b8_bundled_std_native_checksum_vs_user_override() raises:
    comptime CKSUM_20261121 = (
        "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
    )
    comptime CKSUM_WRONG = (
        "0000000000000000000000000000000000000000000000000000000000000000"
    )
    var motoml_dir = String("/Users/samuel/coding/mojo/motoml/tests")
    var motoml_mojoc = join(motoml_dir, "motoml.mojoc")

    if exists(motoml_mojoc):
        var src = String(
            "from motoml import Date, Kind, Mode, Time, try_parse_toml\n\n"
            "def main():\n"
            '    comptime RES = try_parse_toml[Mode.Eager]("k = 1\\n")\n'
            "    _ = RES\n"
        )
        # Positive: user -I supplies motoml.mojoc matching override; bundled std.mojoc uses native checksum
        var cfg_ok = CheckerConfig()
        cfg_ok.include_roots.append(motoml_dir.copy())
        cfg_ok.expected_mlir_checksum = Optional[String](String(CKSUM_20261121))
        var r_ok = _check_with_config(cfg_ok, "build/b8_ok.mojo", src)
        assert_equal(r_ok[0], 0)
        assert_equal(r_ok[1], 0)
        assert_false(_has_code(r_ok[3], "mpkg-incompatible-version"))

        # Negative 1: user -I motoml.mojoc with mismatched checksum MUST still be strictly rejected
        var cfg_bad_user = CheckerConfig()
        cfg_bad_user.include_roots.append(motoml_dir.copy())
        cfg_bad_user.expected_mlir_checksum = Optional[String](
            String(CKSUM_WRONG)
        )
        var r_bad_user = _check_with_config(
            cfg_bad_user, "build/b8_bad_user.mojo", src
        )
        assert_equal(r_bad_user[0], 1)
        assert_true(_has_code(r_bad_user[3], "mpkg-incompatible-version"))

    # Negative 2: explicitly supplying bundled std.mojoc dir via -I with wrong checksum MUST reject it
    if case .some(std_path) = find_default_std_mojoc_path():
        var std_dir = dirname(std_path)
        var simple_src = String("def main():\n    var x: Int = 1\n    _ = x\n")
        var cfg_explicit_std = CheckerConfig()
        cfg_explicit_std.include_roots.append(std_dir.copy())
        cfg_explicit_std.expected_mlir_checksum = Optional[String](
            String(CKSUM_WRONG)
        )
        var r_exp = _check_with_config(
            cfg_explicit_std, "build/b8_explicit_std.mojo", simple_src
        )
        assert_equal(r_exp[0], 1)
        assert_true(_has_code(r_exp[3], "mpkg-incompatible-version"))


def test_b9_sourcedir_dotted_submodule_member_access() raises:
    var root = String("build/test_tmp_final_t2_b9")
    _rm_rf(root)
    makedirs(join(root, "sub"), exist_ok=True)
    makedirs(join(root, "a", "b"), exist_ok=True)
    makedirs(join(root, "ns", "pkg"), exist_ok=True)
    try:
        _write_file(
            join(root, "sub", "leaf.mojo"),
            "comptime LEAF_VAL: Int = 11\n",
        )
        _write_file(
            join(root, "a", "b", "c.mojo"),
            "comptime DEEP_VAL: Int = 99\n",
        )
        _write_file(
            join(root, "ns", "pkg", "__init__.mojo"),
            "comptime PKG_VAL: Int = 42\n",
        )

        # Positive 1: dual-mount alias warning + SourceDir dotted access `sub.leaf.LEAF_VAL`
        var alias_src = String(
            "import sub.leaf\n"
            "import leaf\n\n"
            "def main():\n"
            "    _ = sub.leaf.LEAF_VAL + leaf.LEAF_VAL\n"
        )
        var cfg_alias = CheckerConfig()
        cfg_alias.include_roots.append(root.copy())
        cfg_alias.include_roots.append(join(root, "sub"))
        var r_alias = _check_with_config(
            cfg_alias, join(root, "main_alias.mojo"), alias_src
        )
        assert_equal(r_alias[0], 0)
        assert_equal(r_alias[1], 0)
        assert_true(r_alias[2] >= 1)
        assert_true(_has_code(r_alias[3], "import-alias-warning"))
        assert_true(_has_substr(r_alias[4], "name the same"))

        # Positive 2: multi-level SourceDir chain `a.b.c.DEEP_VAL`
        var deep_src = String(
            "import a.b.c\n\n"
            "def main():\n"
            "    var v: Int = a.b.c.DEEP_VAL\n"
            "    _ = v\n"
        )
        var cfg_deep = CheckerConfig()
        cfg_deep.include_roots.append(root.copy())
        var r_deep = _check_with_config(
            cfg_deep, join(root, "main_deep.mojo"), deep_src
        )
        assert_equal(r_deep[0], 0)
        assert_equal(r_deep[1], 0)

        # Positive 3: SourceDir -> SourcePackage `ns.pkg.PKG_VAL`
        var pkg_src = String(
            "import ns.pkg\n\n"
            "def main():\n"
            "    var v: Int = ns.pkg.PKG_VAL\n"
            "    _ = v\n"
        )
        var cfg_pkg = CheckerConfig()
        cfg_pkg.include_roots.append(root.copy())
        var r_pkg = _check_with_config(
            cfg_pkg, join(root, "main_pkg.mojo"), pkg_src
        )
        assert_equal(r_pkg[0], 0)
        assert_equal(r_pkg[1], 0)

        # Negative: nonexistent child module on SourceDir emits `undefined-member`
        var bad_src = String(
            "import sub.leaf\n\ndef main():\n    _ = sub.nonexistent.LEAF_VAL\n"
        )
        var cfg_bad = CheckerConfig()
        cfg_bad.include_roots.append(root.copy())
        var r_bad = _check_with_config(
            cfg_bad, join(root, "main_bad.mojo"), bad_src
        )
        assert_equal(r_bad[0], 1)
        assert_true(_has_code(r_bad[3], "undefined-member"))
    finally:
        _rm_rf(root)


def test_b10_df1_concrete_type_select_and_rev_contradiction() raises:
    # Negative 1: DF1 REV-order parity — call site discharges cleanly, body emits where-violated
    var rev_neg_src = String(
        "def need_str[T: AnyType]() where T == String:\n   "
        " pass\n\n@fieldwise_init\nstruct TypeBox[T: AnyType](Copyable,"
        " Deinitable):\n    pass\n\n@fieldwise_init\nstruct OuterBox[T:"
        " AnyType](Copyable, Deinitable):\n    pass\n\ndef check_neg_rev[\n   "
        " pw: AnyType, da: AnyType, d1: AnyType, d2: AnyType,\n    d3: AnyType,"
        " d4: AnyType, d5: AnyType, d6: AnyType, db: AnyType,\n]() where (\n   "
        " da == (String if pw == Int8 else Int)\n    and d1 == Int and d2 =="
        " Int and d3 == Int\n    and d4 == Int and d5 == Int and d6 == Int\n   "
        " and db == (String if pw == Int16 else Int)\n    and pw =="
        " OuterBox[TypeBox[Int]]\n    and pw == OuterBox[TypeBox[db]]\n    and"
        " pw == OuterBox[TypeBox[Int]]\n    and pw == OuterBox[TypeBox[d6]]\n  "
        "  and pw == OuterBox[TypeBox[d5]]\n    and pw =="
        " OuterBox[TypeBox[d4]]\n    and pw == OuterBox[TypeBox[d3]]\n    and"
        " pw == OuterBox[TypeBox[d2]]\n    and pw == OuterBox[TypeBox[d1]]\n   "
        " and pw == OuterBox[TypeBox[da]]\n):\n    need_str[da]()\n\ndef"
        " main():\n    check_neg_rev[\n        OuterBox[TypeBox[Int]], Int,"
        " Int, Int, Int, Int, Int, Int, Int\n    ]()\n"
    )
    var r_rev = _check_src(rev_neg_src, "b10_rev_neg.mojo")
    assert_equal(r_rev[0], 1)
    assert_equal(r_rev[1], 1)
    assert_true(_has_code(r_rev[2], "where-violated"))
    assert_false(_has_code(r_rev[2], "where-inconclusive"))

    # Negative 2: true branch taken (pw == Int8 -> da == String -> need_int fails)
    var true_neg_src = String(
        "def need_int[T: AnyType]() where T == Int:\n"
        "    pass\n\n"
        "def check_true[pw: AnyType, da: AnyType]() where (\n"
        "    da == (String if pw == Int8 else Int) and pw == Int8\n"
        "):\n"
        "    need_int[da]()\n\n"
        "def main():\n"
        "    check_true[Int8, String]()\n"
    )
    var r_true = _check_src(true_neg_src, "b10_true_neg.mojo")
    assert_equal(r_true[0], 1)
    assert_equal(r_true[1], 1)
    assert_true(_has_code(r_true[2], "where-violated"))

    # Positive: both true and false concrete instantiations of select where-clause succeed
    var pos_src = String(
        "def check_sym[pw: AnyType, da: AnyType]() where (\n"
        "    da == (String if pw == Int8 else Int)\n"
        "):\n"
        "    pass\n\n"
        "def main():\n"
        "    check_sym[Int8, String]()\n"
        "    check_sym[Float64, Int]()\n"
    )
    var r_pos = _check_src(pos_src, "b10_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_b11a_guided_container_tuple_and_strict_non_widening() raises:
    # Positive 1: guided Tuple inside List literal (`[(1, 1 if c else None)]`)
    var pos_tup = String(
        "def g(c: Bool) -> List[Tuple[Int, Optional[Int]]]:\n"
        "    return [(1, 1 if c else None)]\n\n"
        "def main():\n"
        "    _ = g(True)\n"
    )
    var r_tup = _check_src(pos_tup, "b11a_pos_tup.mojo")
    assert_equal(r_tup[0], 0)
    assert_equal(r_tup[1], 0)

    # Positive 2: guided top-level if_else inside List literal
    var pos_list = String(
        "def h(c: Bool) -> List[Optional[Int]]:\n"
        "    return [1 if c else None]\n\n"
        "def main():\n"
        "    _ = h(False)\n"
    )
    var r_list = _check_src(pos_list, "b11a_pos_list.mojo")
    assert_equal(r_list[0], 0)
    assert_equal(r_list[1], 0)

    # Negative (T2-E3): concrete tuple `[(1, 2)]` MUST NOT widen to `List[Tuple[Int, Optional[Int]]]`
    var neg_widen = String(
        "def bad() -> List[Tuple[Int, Optional[Int]]]:\n"
        "    return [(1, 2)]\n\n"
        "def main():\n"
        "    _ = bad()\n"
    )
    var r_bad = _check_src(neg_widen, "b11a_neg_widen.mojo")
    assert_equal(r_bad[0], 1)
    assert_true(r_bad[1] >= 1)


def test_b11b_contextual_member_in_call_if_else() raises:
    # Positive: takes_color(.red if cond else .blue) and overloaded ov_take(.only_c2)
    var pos_src = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n\n"
        "__enum C1:\n"
        "    case only_c1\n\n"
        "__enum C2:\n"
        "    case only_c2\n\n"
        "def takes_color(c: Color):\n"
        "    _ = c\n\n"
        "def ov_take(c: C1):\n"
        "    _ = c\n\n"
        "def ov_take(c: C2):\n"
        "    _ = c\n\n"
        "def main():\n"
        "    var cond = True\n"
        "    var c: Color = .red\n"
        "    takes_color(.red if cond else .blue)\n"
        "    ov_take(.only_c2)\n"
        "    ov_take(.only_c1 if cond else .only_c1)\n"
        "    _ = c\n"
    )
    var r_pos = _check_src(pos_src, "b11b_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: unguided `var x = .red if cond else .blue` MUST reject
    var neg_unguided = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n\n"
        "def main():\n"
        "    var cond = True\n"
        "    var x = .red if cond else .blue\n"
        "    _ = x\n"
    )
    var r_ung = _check_src(neg_unguided, "b11b_neg_unguided.mojo")
    assert_equal(r_ung[0], 1)
    assert_true(_has_code(r_ung[2], "inferred-member-no-context"))

    # Negative 2: generic param `takes_any(.red if cond else .blue)` MUST reject
    var neg_gen = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n\n"
        "def takes_any[T: AnyType](x: T):\n"
        "    pass\n\n"
        "def main():\n"
        "    var cond = True\n"
        "    takes_any(.red if cond else .blue)\n"
    )
    var r_gen = _check_src(neg_gen, "b11b_neg_gen.mojo")
    assert_equal(r_gen[0], 1)
    assert_true(_has_code(r_gen[2], "inferred-member-no-context"))


def test_b11c_b11d_param_member_probe_and_undefined_member() raises:
    # B11c Positive: explicit param `.float32` satisfying `where dt == DType.float32`
    var p_ok = String(
        "def req_f32[dt: DType]() where dt == DType.float32:\n"
        "    pass\n\n"
        "def main():\n"
        "    req_f32[.float32]()\n"
    )
    var r_pok = _check_src(p_ok, "b11c_pos.mojo")
    assert_equal(r_pok[0], 0)
    assert_equal(r_pok[1], 0)

    # B11c Negative 1: explicit param `.int32` resolves cleanly then fails `where` -> `where-violated`
    var p_where_fail = String(
        "def req_f32[dt: DType]() where dt == DType.float32:\n"
        "    pass\n\n"
        "def main():\n"
        "    req_f32[.int32]()\n"
    )
    var r_pw = _check_src(p_where_fail, "b11c_where_fail.mojo")
    assert_equal(r_pw[0], 1)
    assert_true(_has_code(r_pw[2], "where-violated"))
    assert_false(_has_code(r_pw[2], "missing-required-param"))

    # B11c Negative 2: explicit param `.BAD_DTYPE` fails lookup -> `undefined-member` naming `'BAD_DTYPE'`
    var p_bad_mem = String(
        "def use_dt[dt: DType]():\n"
        "    pass\n\n"
        "def main():\n"
        "    use_dt[dt=.BAD_DTYPE]()\n"
    )
    var r_pbm = _check_src(p_bad_mem, "b11c_bad_mem.mojo")
    assert_equal(r_pbm[0], 1)
    assert_true(_has_code(r_pbm[2], "undefined-member"))
    assert_true(_has_substr(r_pbm[3], "BAD_DTYPE"))
    assert_false(_has_code(r_pbm[2], "missing-required-param"))

    # B11d Negative: overloaded call with missing `.member` -> exact 1 `undefined-member`, zero `no-matching-overload`
    var d_src = String(
        "@fieldwise_init\n"
        "struct C1(ImplicitlyCopyable, Deinitable):\n"
        "    var tag: Int\n"
        "    comptime valid_c1 = Self(1)\n\n"
        "@fieldwise_init\n"
        "struct C2(ImplicitlyCopyable, Deinitable):\n"
        "    var tag: Int\n"
        "    comptime valid_c2 = Self(2)\n\n"
        "def pick(k: Int, c: C1) -> Int:\n"
        "    return k + c.tag\n\n"
        "def pick(k: String, c: C2) -> Int:\n"
        "    return k.byte_length() + c.tag\n\n"
        "def main():\n"
        "    _ = pick(1, .missing_member)\n"
    )
    var r_d = _check_src(d_src, "b11d_neg.mojo")
    assert_equal(r_d[0], 1)
    assert_equal(r_d[1], 1)
    assert_true(_has_code(r_d[2], "undefined-member"))
    assert_true(_has_substr(r_d[3], "missing_member"))
    assert_false(_has_code(r_d[2], "no-matching-overload"))


def test_b12_cross_trait_diamond_default_conflict() raises:
    # Negative 1: direct cross-trait diamond conflict (`struct DiamondBad(T1, T2)`)
    var bad_direct = String(
        "trait T1:\n"
        "    def foo(self) -> Int:\n"
        "        return 1\n\n"
        "trait T2:\n"
        "    def foo(self) -> Int:\n"
        "        return 2\n\n"
        "@fieldwise_init\n"
        "struct DiamondBad(T1, T2, Copyable, Deinitable):\n"
        "    var x: Int\n\n"
        "def main():\n"
        "    var s = DiamondBad(1)\n"
        "    _ = s.foo()\n"
    )
    var r_bd = _check_src(bad_direct, "b12_bad_direct.mojo")
    assert_equal(r_bd[0], 1)
    assert_equal(r_bd[1], 1)
    assert_true(_has_code(r_bd[2], "diamond-default-conflict"))
    assert_true(_has_substr(r_bd[3], "T1"))
    assert_true(_has_substr(r_bd[3], "T2"))

    # Negative 2: inherited diamond conflict (`trait Both(Left, Right): pass`)
    var bad_inherited = String(
        "trait Left:\n"
        "    def foo(self) -> Int:\n"
        "        return 1\n\n"
        "trait Right:\n"
        "    def foo(self) -> Int:\n"
        "        return 2\n\n"
        "trait Both(Left, Right):\n"
        "    pass\n\n"
        "@fieldwise_init\n"
        "struct InheritedBad(Both, Copyable, Deinitable):\n"
        "    var x: Int\n\n"
        "def main():\n"
        "    pass\n"
    )
    var r_bi = _check_src(bad_inherited, "b12_bad_inherited.mojo")
    assert_equal(r_bi[0], 1)
    assert_true(_has_code(r_bi[2], "diamond-default-conflict"))

    # Positive 1: explicit override on struct resolves conflict cleanly
    var good_override = String(
        "trait T1:\n"
        "    def foo(self) -> Int:\n"
        "        return 1\n\n"
        "trait T2:\n"
        "    def foo(self) -> Int:\n"
        "        return 2\n\n"
        "@fieldwise_init\n"
        "struct DiamondGood(T1, T2, Copyable, Deinitable):\n"
        "    var x: Int\n"
        "    def foo(self) -> Int:\n"
        "        return self.x\n\n"
        "def main():\n"
        "    var g = DiamondGood(7)\n"
        "    _ = g.foo()\n"
    )
    var r_go = _check_src(good_override, "b12_good_override.mojo")
    assert_equal(r_go[0], 0)
    assert_equal(r_go[1], 0)

    # Positive 2: derived trait overriding ancestor default MUST NOT false-conflict
    var good_anc_override = String(
        "trait Base:\n"
        "    def foo(self) -> Int:\n"
        "        return 1\n\n"
        "trait Derived(Base):\n"
        "    def foo(self) -> Int:\n"
        "        return 2\n\n"
        "@fieldwise_init\n"
        "struct Sub1(Derived, Copyable, Deinitable):\n"
        "    var x: Int\n\n"
        "@fieldwise_init\n"
        "struct Sub2(Base, Derived, Copyable, Deinitable):\n"
        "    var x: Int\n\n"
        "def main():\n"
        "    pass\n"
    )
    var r_ao = _check_src(good_anc_override, "b12_good_anc_override.mojo")
    assert_equal(r_ao[0], 0)
    assert_equal(r_ao[1], 0)

    # Positive 3: distinct signatures (overloaded defaults) and abstract-vs-default MUST NOT false-conflict
    var good_distinct = String(
        "trait A:\n"
        "    def bar(self, x: Int) -> Int:\n"
        "        return x\n\n"
        "trait B:\n"
        "    def bar(self, x: String) -> Int:\n"
        "        return 0\n\n"
        "trait Abs:\n"
        "    def baz(self) -> Int:\n"
        "        ...\n\n"
        "trait Def:\n"
        "    def baz(self) -> Int:\n"
        "        return 1\n\n"
        "@fieldwise_init\n"
        "struct Clean(A, B, Abs, Def, Copyable, Deinitable):\n"
        "    var x: Int\n\n"
        "def main():\n"
        "    pass\n"
    )
    var r_gd = _check_src(good_distinct, "b12_good_distinct.mojo")
    assert_equal(r_gd[0], 0)
    assert_equal(r_gd[1], 0)


def test_r2_gap1_strict_explicit_import_submodule_visibility() raises:
    """GAP-1 (B9): unimported sibling/package/bare-SourceDir submodules MUST reject
    with `undefined-member`; explicitly imported dotted chains continue to resolve.
    """
    var root = String("build/test_tmp_final_t2_r2_gap1")
    _rm_rf(root)
    makedirs(join(root, "sub"), exist_ok=True)
    makedirs(join(root, "realpkg"), exist_ok=True)
    try:
        _write_file(
            join(root, "sub", "leaf.mojo"),
            "comptime LEAF_VAL: Int = 42\n",
        )
        _write_file(
            join(root, "sub", "secret.mojo"),
            "comptime SECRET: Int = 99\n",
        )
        _write_file(
            join(root, "realpkg", "__init__.mojo"),
            "comptime RP_INIT: Int = 11\n",
        )
        _write_file(
            join(root, "realpkg", "unimported.mojo"),
            "comptime RP_UNIMP: Int = 22\n",
        )

        # Negative 1: unimported sibling in SourceDir
        var neg1 = String(
            "import sub.leaf\n\n"
            "def main():\n"
            "    var x: Int = sub.secret.SECRET\n"
            "    _ = x\n"
        )
        var cfg1 = CheckerConfig()
        cfg1.include_roots.append(root.copy())
        var r1 = _check_with_config(cfg1, join(root, "g1_neg1.mojo"), neg1)
        assert_equal(r1[0], 1)
        assert_true(_has_code(r1[3], "undefined-member"))

        # Negative 2: unimported submodule on normal SourcePackage
        var neg2 = String(
            "import realpkg\n\n"
            "def main():\n"
            "    var x: Int = realpkg.unimported.RP_UNIMP\n"
            "    _ = x\n"
        )
        var cfg2 = CheckerConfig()
        cfg2.include_roots.append(root.copy())
        var r2 = _check_with_config(cfg2, join(root, "g1_neg2.mojo"), neg2)
        assert_equal(r2[0], 1)
        assert_true(_has_code(r2[3], "undefined-member"))

        # Negative 3: bare SourceDir import accessing unimported child
        var neg3 = String(
            "import sub\n\n"
            "def main():\n"
            "    var x: Int = sub.leaf.LEAF_VAL\n"
            "    _ = x\n"
        )
        var cfg3 = CheckerConfig()
        cfg3.include_roots.append(root.copy())
        var r3 = _check_with_config(cfg3, join(root, "g1_neg3.mojo"), neg3)
        assert_equal(r3[0], 1)
        assert_true(_has_code(r3[3], "undefined-member"))

        # Negative 4: cross-function lexical isolation
        var neg4 = String(
            "def f():\n"
            "    import sub.leaf\n"
            "    _ = sub.leaf.LEAF_VAL\n\n"
            "def g():\n"
            "    import sub\n"
            "    _ = sub.leaf.LEAF_VAL\n"
        )
        var cfg4 = CheckerConfig()
        cfg4.include_roots.append(root.copy())
        var r4 = _check_with_config(cfg4, join(root, "g1_neg4.mojo"), neg4)
        assert_equal(r4[0], 1)
        assert_true(_has_code(r4[3], "undefined-member"))

        # Positive: explicit alias `import sub.leaf as sl` and two explicit siblings
        var pos1 = String(
            "import sub.leaf as sl\n\n"
            "def main():\n"
            "    var x: Int = sl.LEAF_VAL\n"
            "    _ = x\n"
        )
        var cfg5 = CheckerConfig()
        cfg5.include_roots.append(root.copy())
        var r5 = _check_with_config(cfg5, join(root, "g1_pos1.mojo"), pos1)
        assert_equal(r5[0], 0)
        assert_equal(r5[1], 0)

        var pos2 = String(
            "import sub.leaf\n"
            "import sub.secret\n\n"
            "def main():\n"
            "    var x: Int = sub.leaf.LEAF_VAL + sub.secret.SECRET\n"
            "    _ = x\n"
        )
        var cfg6 = CheckerConfig()
        cfg6.include_roots.append(root.copy())
        var r6 = _check_with_config(cfg6, join(root, "g1_pos2.mojo"), pos2)
        assert_equal(r6[0], 0)
        assert_equal(r6[1], 0)
    finally:
        _rm_rf(root)


def test_r2_gap2_user_symlink_std_mojoc_strict_checksum() raises:
    """GAP-2 (B8): file symlink to bundled `std.mojoc` inside a user `-I` dir
    with wrong `--expected-mlir-checksum` MUST strictly emit `mpkg-incompatible-version`.
    """
    comptime CKSUM_WRONG = (
        "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
    )
    if case .some(std_path) = find_default_std_mojoc_path():
        var root = String("build/test_tmp_final_t2_r2_gap2")
        _rm_rf(root)
        makedirs(root, exist_ok=True)
        try:
            symlink(std_path, join(root, "std.mojoc"))
            var simple_src = String(
                "def main():\n    var x: Int = 1\n    _ = x\n"
            )
            var cfg = CheckerConfig()
            cfg.include_roots.append(root.copy())
            cfg.expected_mlir_checksum = Optional[String](String(CKSUM_WRONG))
            var r = _check_with_config(
                cfg, "build/b8_symlink_std.mojo", simple_src
            )
            assert_equal(r[0], 1)
            assert_true(_has_code(r[3], "mpkg-incompatible-version"))
        finally:
            _rm_rf(root)


def test_r2_gap3_dag_defer_flush_and_if_else_undefined_member() raises:
    """GAP-3a/3b & Rule E1 (B11b): deep DAG fast-path never swallows deferred
    `if_else` errors, and concrete-target bad `.member` in ternary emits
    `undefined-member` rather than misleading `inferred-member-no-context`."""
    # GAP-3a Negative: deep shared DAG call with undeclared var + bogus member
    var dag_neg = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "struct Pair[A: AnyType, B: AnyType]:\n"
        "    pass\n"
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
        "comptime U11 = Pair[U10, U10]\n"
        "comptime U12 = Pair[U11, U11]\n"
        "def take_dag[T: AnyType](c: Color):\n"
        "    pass\n"
        "def main():\n"
        "    take_dag[U12](.red if UNDEFINED_VAR else .bogus)\n"
    )
    var r_dn = _check_src(dag_neg, "r2_gap3a_dag_neg.mojo")
    assert_equal(r_dn[0], 1)
    assert_true(r_dn[1] >= 1)
    assert_true(_has_code(r_dn[2], "undeclared-identifier"))

    # GAP-3a Positive: valid contextual ternary on deep shared DAG call
    var dag_pos = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "struct Pair[A: AnyType, B: AnyType]:\n"
        "    pass\n"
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
        "comptime U11 = Pair[U10, U10]\n"
        "comptime U12 = Pair[U11, U11]\n"
        "def take_dag[T: AnyType](c: Color):\n"
        "    pass\n"
        "def main():\n"
        "    var cond = True\n"
        "    take_dag[U12](.red if cond else .blue)\n"
    )
    var r_dp = _check_src(dag_pos, "r2_gap3a_dag_pos.mojo")
    assert_equal(r_dp[0], 0)
    assert_equal(r_dp[1], 0)

    # GAP-3b Negative 1: `.red if cond else .bogus` -> exact 1 `undefined-member`
    var b1 = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "def takes_color(c: Color):\n"
        "    _ = c\n"
        "def main():\n"
        "    var cond = True\n"
        "    takes_color(.red if cond else .bogus)\n"
    )
    var r_b1 = _check_src(b1, "r2_gap3b_else_bogus.mojo")
    assert_equal(r_b1[0], 1)
    assert_equal(r_b1[1], 1)
    assert_true(_has_code(r_b1[2], "undefined-member"))
    assert_false(_has_code(r_b1[2], "inferred-member-no-context"))
    assert_true(_has_substr(r_b1[3], "bogus"))

    # GAP-3b Negative 2: `.bogus if cond else .red` -> exact 1 `undefined-member`
    var b2 = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "def takes_color(c: Color):\n"
        "    _ = c\n"
        "def main():\n"
        "    var cond = True\n"
        "    takes_color(.bogus if cond else .red)\n"
    )
    var r_b2 = _check_src(b2, "r2_gap3b_then_bogus.mojo")
    assert_equal(r_b2[0], 1)
    assert_equal(r_b2[1], 1)
    assert_true(_has_code(r_b2[2], "undefined-member"))
    assert_false(_has_code(r_b2[2], "inferred-member-no-context"))

    # GAP-3b Negative 3: two-arg call with second arg bogus -> exact 1 `undefined-member`
    var b3 = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "def takes_two(a: Color, b: Color):\n"
        "    _ = a\n"
        "    _ = b\n"
        "def main():\n"
        "    var cond = True\n"
        "    takes_two(.red if cond else .blue, .red if cond else .bogus)\n"
    )
    var r_b3 = _check_src(b3, "r2_gap3b_two_args.mojo")
    assert_equal(r_b3[0], 1)
    assert_equal(r_b3[1], 1)
    assert_true(_has_code(r_b3[2], "undefined-member"))
    assert_false(_has_code(r_b3[2], "inferred-member-no-context"))


def test_r2_gap4_struct_ctor_explicit_member_param() raises:
    """GAP-4 (B11c): struct constructor explicit `.member` parameter probing
    (`Box[.float32]()`, `Box[dt=.float32]()`, and `Box[.bogus]()` -> `undefined-member`).
    """
    var pos_src = String(
        "struct Box[dt: DType]:\n"
        "    def __init__(out self):\n"
        "        pass\n\n"
        "@fieldwise_init\n"
        "struct FwBox[dt: DType]:\n"
        "    var x: Int\n\n"
        "def main():\n"
        "    var b1 = Box[.float32]()\n"
        "    var b2 = Box[dt=.int32]()\n"
        "    var b3 = FwBox[.float64](7)\n"
        "    _ = b1\n"
        "    _ = b2\n"
        "    _ = b3\n"
    )
    var r_pos = _check_src(pos_src, "r2_gap4_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_src = String(
        "struct Box[dt: DType]:\n"
        "    def __init__(out self):\n"
        "        pass\n\n"
        "def main():\n"
        "    var b = Box[.bogus]()\n"
        "    _ = b\n"
    )
    var r_neg = _check_src(neg_src, "r2_gap4_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_equal(r_neg[1], 1)
    assert_true(_has_code(r_neg[2], "undefined-member"))
    assert_true(_has_substr(r_neg[3], "bogus"))
    assert_false(_has_code(r_neg[2], "no-matching-overload"))


def test_r2_gap5_trait_method_call_filtering_and_diamond_dedup() raises:
    """GAP-5a/5b/5c (B12): abstract-vs-default method calls in both trait orderings,
    derived-trait default override consistency on `s.foo()`, and single-error
    deduplication for indirect and 3-way `diamond-default-conflict`."""
    # GAP-5a: calling `c.baz()` on `Clean(Abs, Def)` AND `CleanRev(Def, Abs)`
    var abs_def_src = String(
        "trait Abs:\n"
        "    def baz(self) -> Int:\n"
        "        ...\n"
        "trait Def:\n"
        "    def baz(self) -> Int:\n"
        "        return 1\n"
        "@fieldwise_init\n"
        "struct Clean1(Abs, Def, Copyable, Deinitable):\n"
        "    var x: Int\n"
        "@fieldwise_init\n"
        "struct Clean2(Def, Abs, Copyable, Deinitable):\n"
        "    var x: Int\n"
        "def main():\n"
        "    var c1 = Clean1(1)\n"
        "    var c2 = Clean2(2)\n"
        "    _ = c1.baz() + c2.baz()\n"
    )
    var r_ad = _check_src(abs_def_src, "r2_gap5a_abs_def.mojo")
    assert_equal(r_ad[0], 0)
    assert_equal(r_ad[1], 0)

    # GAP-5b: `Sub1(Derived)` and `Sub2(Base, Derived)` calling `s.foo()` cleanly
    # plus preserving distinct overloads between `Base` and `Derived`
    var der_src = String(
        "trait Base:\n"
        "    def foo(self) -> Int:\n"
        "        return 1\n"
        "    def bar(self, x: Int) -> Int:\n"
        "        return x\n"
        "trait Derived(Base):\n"
        "    def foo(self) -> Int:\n"
        "        return 2\n"
        "    def bar(self, x: String) -> Int:\n"
        "        return 0\n"
        "@fieldwise_init\n"
        "struct Sub1(Derived, Copyable, Deinitable):\n"
        "    var x: Int\n"
        "@fieldwise_init\n"
        "struct Sub2(Base, Derived, Copyable, Deinitable):\n"
        "    var x: Int\n"
        "def main():\n"
        "    var s1 = Sub1(1)\n"
        "    var s2 = Sub2(2)\n"
        '    _ = s1.foo() + s2.foo() + s1.bar(1) + s1.bar("hi")\n'
    )
    var r_der = _check_src(der_src, "r2_gap5b_derived_call.mojo")
    assert_equal(r_der[0], 0)
    assert_equal(r_der[1], 0)

    # GAP-5c Negative 1: indirect ancestor diamond `struct Bad(B, C)` -> EXACT 1 error
    var ind_src = String(
        "trait A:\n"
        "    def foo(self) -> Int:\n"
        "        return 1\n"
        "trait B(A):\n"
        "    pass\n"
        "trait C:\n"
        "    def foo(self) -> Int:\n"
        "        return 2\n"
        "struct Bad(B, C):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def main():\n"
        "    pass\n"
    )
    var r_ind = _check_src(ind_src, "r2_gap5c_indirect.mojo")
    assert_equal(r_ind[0], 1)
    assert_equal(r_ind[1], 1)
    assert_equal(_count_code(r_ind[2], "diamond-default-conflict"), 1)

    # GAP-5c Negative 2: 3-way diamond `struct Bad3(T1, T2, T3)` -> EXACT 1 error
    var three_src = String(
        "trait T1:\n"
        "    def foo(self) -> Int:\n"
        "        return 1\n"
        "trait T2:\n"
        "    def foo(self) -> Int:\n"
        "        return 2\n"
        "trait T3:\n"
        "    def foo(self) -> Int:\n"
        "        return 3\n"
        "struct Bad3(T1, T2, T3):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def main():\n"
        "    pass\n"
    )
    var r_3 = _check_src(three_src, "r2_gap5c_threeway.mojo")
    assert_equal(r_3[0], 1)
    assert_equal(r_3[1], 1)
    assert_equal(_count_code(r_3[2], "diamond-default-conflict"), 1)


def test_r2_item6_user_tuple_struct_shadow_not_std_tuple() raises:
    """Auditor hardening tip: user-defined `struct Tuple` MUST NOT masquerade
    as `std.builtin.Tuple` in `is_tuple_struct_type`."""
    var shadow_src = String(
        "@fieldwise_init\n"
        "struct Tuple[A: AnyType, B: AnyType](Copyable, Deinitable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n\n"
        "def g(c: Bool) -> List[Tuple[Int, Optional[Int]]]:\n"
        "    return [(1, 1 if c else None)]\n\n"
        "def main():\n"
        "    _ = g(True)\n"
    )
    var r_sh = _check_src(shadow_src, "r2_item6_tuple_shadow.mojo")
    assert_equal(r_sh[0], 1)
    assert_true(r_sh[1] >= 1)


def test_r3_gap1_trait_method_overload_and_intersection() raises:
    """R2-GAP-1 (B12): abstract `.mojo` trait methods are ONLY dropped when a
    concrete candidate matches their signature via `FnWitnessMatcher`,
    and `trait_intersection` routes through `filter_struct_trait_method_candidates`.
    """
    # A-1: single trait with overloaded abstract + concrete default (distinct signatures)
    var a1 = String(
        "trait T:\n"
        "    def f(self, x: Int) -> Int:\n"
        "        ...\n"
        "    def f(self, s: String) -> Int:\n"
        "        return 2\n"
        "def g[U: T](x: U) -> Int:\n"
        '    return x.f(42) + x.f("hi")\n'
        "def main():\n"
        "    pass\n"
    )
    var r_a1 = _check_src(a1, "r3_gap1_a1.mojo")
    assert_equal(r_a1[0], 0)
    assert_equal(r_a1[1], 0)

    # A-2: derived trait adding concrete default overload over abstract base method
    var a2 = String(
        "trait Base:\n"
        "    def f(self, x: Int) -> Int:\n"
        "        ...\n"
        "trait Derived(Base):\n"
        "    def f(self, s: String) -> Int:\n"
        "        return 2\n"
        "def g[U: Derived](x: U) -> Int:\n"
        '    return x.f(42) + x.f("hi")\n'
        "def main():\n"
        "    pass\n"
    )
    var r_a2 = _check_src(a2, "r3_gap1_a2.mojo")
    assert_equal(r_a2[0], 0)
    assert_equal(r_a2[1], 0)

    # A-3: trait intersection `Abs & Def` and `Def & Abs` calling `x.baz()`
    var a3 = String(
        "trait Abs:\n"
        "    def baz(self) -> Int:\n"
        "        ...\n"
        "trait Def:\n"
        "    def baz(self) -> Int:\n"
        "        return 1\n"
        "def g1[U: Abs & Def](x: U) -> Int:\n"
        "    return x.baz()\n"
        "def g2[U: Def & Abs](x: U) -> Int:\n"
        "    return x.baz()\n"
        "def main():\n"
        "    pass\n"
    )
    var r_a3 = _check_src(a3, "r3_gap1_a3.mojo")
    assert_equal(r_a3[0], 0)
    assert_equal(r_a3[1], 0)

    # Negative: two conflicting concrete defaults on intersection still report ambiguity
    var neg_def12 = String(
        "trait Def1:\n"
        "    def baz(self) -> Int:\n"
        "        return 1\n"
        "trait Def2:\n"
        "    def baz(self) -> Int:\n"
        "        return 2\n"
        "def g[U: Def1 & Def2](x: U) -> Int:\n"
        "    return x.baz()\n"
        "def main():\n"
        "    pass\n"
    )
    var r_neg = _check_src(neg_def12, "r3_gap1_neg_ambig.mojo")
    assert_equal(r_neg[0], 1)
    assert_true(_has_code(r_neg[2], "ambiguous-overload"))


def test_r3_gap2_module_scope_isolation_and_mojoc_std_packages() raises:
    """R2-GAP-2 (B9): module attribute lookup stays strictly inside `init_scope`
    (never walking up into `pkg_scope`/`top_level_scope`), and nested `.mojoc`
    packages (`std.os`, `std.os.path`, `std.math`) bind `__init__` exports."""
    var root = String("build/test_tmp_final_t2_r3_gap2")
    _rm_rf(root)
    makedirs(join(root, "rp"), exist_ok=True)
    try:
        _write_file(join(root, "rp", "__init__.mojo"), "comptime INIT_V = 1\n")
        _write_file(join(root, "rp", "sub.mojo"), "comptime SUB_V = 2\n")
        _write_file(
            join(root, "helper.mojo"),
            "import rp.sub\ndef use_sub() -> Int:\n    return rp.sub.SUB_V\n",
        )
        _write_file(join(root, "other_mod.mojo"), "comptime OTHER_VAL = 999\n")

        # Negative 1: cross-function SourcePackage leak
        var neg_fn = String(
            "def f():\n"
            "    import rp.sub\n"
            "    var a: Int = rp.sub.SUB_V\n"
            "    _ = a\n"
            "def g():\n"
            "    import rp\n"
            "    var b: Int = rp.sub.SUB_V\n"
            "    _ = b\n"
            "def main():\n"
            "    f()\n"
            "    g()\n"
        )
        var cfg1 = CheckerConfig()
        cfg1.include_roots.append(root.copy())
        var r1 = _check_with_config(cfg1, join(root, "r3_g2_fn.mojo"), neg_fn)
        assert_equal(r1[0], 1)
        assert_true(_has_code(r1[3], "undefined-member"))

        # Negative 2: cross-file SourcePackage leak in one check_files call
        var cfg2 = CheckerConfig()
        cfg2.include_roots.append(root.copy())
        var p_ab: List[String] = [
            join(root, "r3_g2_a.mojo"),
            join(root, "r3_g2_b.mojo"),
        ]
        var s_ab: List[String] = [
            String(
                "import rp.sub\ndef f():\n    var a: Int = rp.sub.SUB_V\n    _"
                " = a\n"
            ),
            String(
                "import rp\ndef g():\n    var b: Int = rp.sub.SUB_V\n    _"
                " = b\n"
            ),
        ]
        var res_ab = CheckerDriver.check_files(cfg2, p_ab^, s_ab^)
        assert_equal(res_ab.exit_code, 1)
        assert_true(res_ab.error_count >= 1)

        # Negative 3: transitive module leak
        var neg_tr = String(
            "import helper\n"
            "import rp\n"
            "def main():\n"
            "    var a: Int = helper.use_sub()\n"
            "    var b: Int = rp.sub.SUB_V\n"
            "    _ = a + b\n"
        )
        var cfg3 = CheckerConfig()
        cfg3.include_roots.append(root.copy())
        var r3 = _check_with_config(cfg3, join(root, "r3_g2_tr.mojo"), neg_tr)
        assert_equal(r3[0], 1)
        assert_true(_has_code(r3[3], "undefined-member"))

        # Negative 4: unrelated top-level module leak via top_level_scope
        var neg_top = String(
            "import rp\n"
            "import other_mod\n"
            "def main():\n"
            "    var x: Int = rp.other_mod.OTHER_VAL\n"
            "    _ = x\n"
        )
        var cfg4 = CheckerConfig()
        cfg4.include_roots.append(root.copy())
        var r4 = _check_with_config(cfg4, join(root, "r3_g2_top.mojo"), neg_top)
        assert_equal(r4[0], 1)
        assert_true(_has_code(r4[3], "undefined-member"))

        # Negative 5: comptime cross-function SourcePackage leak
        var neg_ct = String(
            "def f():\n"
            "    import rp.sub\n"
            "    comptime A = rp.sub.SUB_V\n"
            "    _ = A\n"
            "def g():\n"
            "    import rp\n"
            "    comptime B = rp.sub.SUB_V\n"
            "    _ = B\n"
        )
        var cfg5 = CheckerConfig()
        cfg5.include_roots.append(root.copy())
        var r5 = _check_with_config(cfg5, join(root, "r3_g2_ct.mojo"), neg_ct)
        assert_equal(r5[0], 1)
        assert_true(_has_code(r5[3], "undefined-member"))

        # Positive 6-8: nested `.mojoc` stdlib packages `std.os`, `std.os.path`, `std.math`
        var std_pos = String(
            "import std.os\n"
            "import std.os.path\n"
            "import std.math\n"
            "def main():\n"
            '    _ = std.os.getenv("PATH")\n'
            '    _ = std.os.path.join("a", "b")\n'
            "    _ = std.math.sqrt(Float64(4.0))\n"
        )
        var r_std_pos = _check_src(std_pos, "r3_g2_std_pos.mojo")
        assert_equal(r_std_pos[0], 0)
        assert_equal(r_std_pos[1], 0)

        # Negative 9: unimported `.mojoc` submodule `std.os.env`
        var std_neg = String(
            'import std.os\ndef main():\n    _ = std.os.env.getenv("PATH")\n'
        )
        var r_std_neg = _check_src(std_neg, "r3_g2_std_neg.mojo")
        assert_equal(r_std_neg[0], 1)
        assert_true(_has_code(r_std_neg[2], "undefined-member"))
    finally:
        _rm_rf(root)


def test_r3_gap3_dag_fast_path_uvalue_and_arg_validation() raises:
    """R2-GAP-3 (B11b): `_call_has_deep_shared_dag` fast-path validates ALL
    direct `.member` explicit param & runtime UValues and concrete non-DAG args.
    """
    var hdr = String(
        "__enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "struct Pair[A: AnyType, B: AnyType]:\n"
        "    pass\n"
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
        "comptime U11 = Pair[U10, U10]\n"
        "comptime U12 = Pair[U11, U11]\n"
        "def take_dag[T: AnyType](c: Color):\n"
        "    pass\n"
        "def take_dag_p[T: AnyType, dt: DType]():\n"
        "    pass\n"
    )
    # Negative 1: direct bogus runtime `.member`
    var r_c1 = _check_src(
        hdr + "def main():\n    take_dag[U12](.bogus)\n", "r3_g3_c1.mojo"
    )
    assert_equal(r_c1[0], 1)
    assert_equal(r_c1[1], 1)
    assert_true(_has_code(r_c1[2], "undefined-member"))
    assert_true(_has_substr(r_c1[3], "bogus"))

    # Negative 2: direct bogus explicit param `.member`
    var r_c2 = _check_src(
        hdr + "def main():\n    take_dag_p[U12, .bogus]()\n", "r3_g3_c2.mojo"
    )
    assert_equal(r_c2[0], 1)
    assert_equal(r_c2[1], 1)
    assert_true(_has_code(r_c2[2], "undefined-member"))
    assert_true(_has_substr(r_c2[3], "bogus"))

    # Negative 3: concrete type mismatch on DAG runtime arg
    var r_c3 = _check_src(
        hdr + "def main():\n    take_dag[U12](123)\n", "r3_g3_c3.mojo"
    )
    assert_equal(r_c3[0], 1)
    assert_equal(r_c3[1], 1)
    assert_true(_has_code(r_c3[2], "type-mismatch"))

    # Positive: valid direct `.member` runtime & explicit param args on DAG call
    var r_pos = _check_src(
        hdr
        + "def main():\n    take_dag[U12](.red)\n    take_dag_p[U12,"
        " .float32]()\n",
        "r3_g3_pos.mojo",
    )
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_r3_gap4_parametric_type_alias_ctor_member_param() raises:
    """R2-GAP-4 (B11c): parametric type alias struct constructors (`GenAlias[.float32]()`)
    probe explicit param `.member` operands against the alias's `generator_type` params.
    """
    var pos_src = String(
        "struct Box[dt: DType]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "@fieldwise_init\n"
        "struct PairBox[T: AnyType, dt: DType](Copyable, Deinitable):\n"
        "    var x: Int\n"
        "comptime GenAlias[dt: DType] = Box[dt]\n"
        "comptime PairAlias[T: AnyType, dt: DType] = PairBox[T, dt]\n"
        "comptime RevAlias[dt: DType, T: AnyType] = PairBox[T, dt]\n"
        "def main():\n"
        "    var b1 = GenAlias[.float32]()\n"
        "    var b2 = GenAlias[dt=.int32]()\n"
        "    var p1 = PairAlias[Int, .float32](1)\n"
        "    var p2 = RevAlias[.float64, Int](2)\n"
        "    _ = b1\n"
        "    _ = b2\n"
        "    _ = p1\n"
        "    _ = p2\n"
    )
    var r_pos = _check_src(pos_src, "r3_g4_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_src = String(
        "struct Box[dt: DType]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "comptime GenAlias[dt: DType] = Box[dt]\n"
        "def main():\n"
        "    var b = GenAlias[.bogus]()\n"
        "    _ = b\n"
    )
    var r_neg = _check_src(neg_src, "r3_g4_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_equal(r_neg[1], 1)
    assert_true(_has_code(r_neg[2], "undefined-member"))
    assert_true(_has_substr(r_neg[3], "DType"))
    assert_true(_has_substr(r_neg[3], "bogus"))
    assert_false(_has_code(r_neg[2], "no-matching-overload"))
    assert_false(_has_code(r_neg[2], "inferred-member-no-context"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_final_tier2_fixes", filter)
    runner.run(
        "test_b8_bundled_std_native_checksum_vs_user_override",
        test_b8_bundled_std_native_checksum_vs_user_override,
    )
    runner.run(
        "test_b9_sourcedir_dotted_submodule_member_access",
        test_b9_sourcedir_dotted_submodule_member_access,
    )
    runner.run(
        "test_b10_df1_concrete_type_select_and_rev_contradiction",
        test_b10_df1_concrete_type_select_and_rev_contradiction,
    )
    runner.run(
        "test_b11a_guided_container_tuple_and_strict_non_widening",
        test_b11a_guided_container_tuple_and_strict_non_widening,
    )
    runner.run(
        "test_b11b_contextual_member_in_call_if_else",
        test_b11b_contextual_member_in_call_if_else,
    )
    runner.run(
        "test_b11c_b11d_param_member_probe_and_undefined_member",
        test_b11c_b11d_param_member_probe_and_undefined_member,
    )
    runner.run(
        "test_b12_cross_trait_diamond_default_conflict",
        test_b12_cross_trait_diamond_default_conflict,
    )
    runner.run(
        "test_r2_gap1_strict_explicit_import_submodule_visibility",
        test_r2_gap1_strict_explicit_import_submodule_visibility,
    )
    runner.run(
        "test_r2_gap2_user_symlink_std_mojoc_strict_checksum",
        test_r2_gap2_user_symlink_std_mojoc_strict_checksum,
    )
    runner.run(
        "test_r2_gap3_dag_defer_flush_and_if_else_undefined_member",
        test_r2_gap3_dag_defer_flush_and_if_else_undefined_member,
    )
    runner.run(
        "test_r2_gap4_struct_ctor_explicit_member_param",
        test_r2_gap4_struct_ctor_explicit_member_param,
    )
    runner.run(
        "test_r2_gap5_trait_method_call_filtering_and_diamond_dedup",
        test_r2_gap5_trait_method_call_filtering_and_diamond_dedup,
    )
    runner.run(
        "test_r2_item6_user_tuple_struct_shadow_not_std_tuple",
        test_r2_item6_user_tuple_struct_shadow_not_std_tuple,
    )
    runner.run(
        "test_r3_gap1_trait_method_overload_and_intersection",
        test_r3_gap1_trait_method_overload_and_intersection,
    )
    runner.run(
        "test_r3_gap2_module_scope_isolation_and_mojoc_std_packages",
        test_r3_gap2_module_scope_isolation_and_mojoc_std_packages,
    )
    runner.run(
        "test_r3_gap3_dag_fast_path_uvalue_and_arg_validation",
        test_r3_gap3_dag_fast_path_uvalue_and_arg_validation,
    )
    runner.run(
        "test_r3_gap4_parametric_type_alias_ctor_member_param",
        test_r3_gap4_parametric_type_alias_ctor_member_param,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
