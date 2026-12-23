"""Unit tests for M4c CheckerDriver Phase 3 + Phase 4 coordination, deduplication, and DeclResolvedness preservation."""

from std.collections import List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.ir.decls import DeclResolvedness
from mo_check.ir.ids import DeclId


def _check_single(
    src: String, name: String = "phase3_test.mojo"
) -> Tuple[Int, Int, List[String]]:
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var committed = res.diag.committed_records()
    var codes = List[String](capacity=len(committed))
    for i in range(len(committed)):
        codes.append(committed[i].code)
    return (res.exit_code, res.error_count, codes^)


def _has_code(codes: List[String], target: String) -> Bool:
    for i in range(len(codes)):
        if codes[i] == target:
            return True
    return False


def test_phase3_clean_valid_program() raises:
    var src = String(
        "trait Scorable:\n"
        "    def score(self) -> Int: ...\n\n"
        "@fieldwise_init\n"
        "struct Item(Copyable, ImplicitlyCopyable, Movable, Scorable):\n"
        "    var x: Int\n"
        "    def score(self) -> Int:\n"
        "        return self.x\n\n"
        "def run[T: Scorable](v: T) -> Int:\n"
        "    return v.score()\n\n"
        "def main():\n"
        "    var it = Item(42)\n"
        "    var s = run(it)\n"
        "    _ = s\n"
    )
    var out = _check_single(src, "p3_clean.mojo")
    assert_equal(out[0], 0)
    assert_equal(out[1], 0)


def test_phase3_phase4_dedup_broken_var_decl() raises:
    var src = String(
        "def main():\n"
        '    var x: Int = "not_an_int"\n'
        "    var y = x + 1\n"
        "    _ = y\n"
    )
    var out = _check_single(src, "p3_broken_var.mojo")
    assert_equal(out[0], 1)
    assert_equal(out[1], 1)
    assert_true(_has_code(out[2], "type-mismatch"))


def test_phase3_phase4_dedup_poisoned_fn_decl() raises:
    var src = String(
        "def bad_fn(x: Int) -> Int:\n"
        '    return "wrong"\n\n'
        "def main():\n"
        "    var r = bad_fn(1)\n"
        "    _ = r\n"
    )
    var out = _check_single(src, "p3_poisoned_fn.mojo")
    assert_equal(out[0], 1)
    assert_equal(out[1], 1)
    assert_true(_has_code(out[2], "type-mismatch"))


def test_phase3_phase4_dedup_needs_even_size_single_error() raises:
    var src = String(
        "def needs_even_size[N: Int]() -> Int where N % 2 == 0:\n"
        "    return N\n\n"
        "def main():\n"
        "    var x = needs_even_size[3]()\n"
        "    _ = x\n"
    )
    var out = _check_single(src, "p3_needs_even.mojo")
    assert_equal(out[0], 1)
    assert_equal(out[1], 1)
    # Direct-call `where` violations commit `"where-violated"` via `_align_direct_call_where_diag`
    # (matching `test_driver_phase4.mojo` and `tier2/f11_where_mod_neg.mojo.fixture`).
    assert_true(_has_code(out[2], "where-violated"))


def test_phase3_phase4_dedup_holder26b_single_unsatisfied_where() raises:
    var src = String(
        "struct Holder26b[T: Copyable & Movable]:\n    def __init__(out"
        " self):\n        pass\n    def check_elem(self) -> Int where"
        " conforms_to(Self.T, TrivialRegisterPassable):\n        return"
        " 1\n\ndef main():\n    var h = Holder26b[String]()\n    var r ="
        " h.check_elem()\n    _ = r\n"
    )
    var out = _check_single(src, "p3_holder26b.mojo")
    assert_equal(out[0], 1)
    assert_equal(out[1], 1)
    assert_true(_has_code(out[2], "unsatisfied-where"))


def test_phase3_phase4_dedup_cannot_mutate_immutable() raises:
    var src = String("def f(x: Int):\n    x = 5\n\ndef main():\n    f(1)\n")
    var out = _check_single(src, "p3_imm_param.mojo")
    assert_equal(out[0], 1)
    assert_equal(out[1], 1)
    assert_true(_has_code(out[2], "E-MUTATE-IMMUTABLE"))


def test_phase3_phase4_dedup_non_implicitly_copyable_comptime() raises:
    var src = String(
        "struct NoImp(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "comptime C_NO_IMP = NoImp(9)\n\n"
        "def main():\n"
        "    var v = C_NO_IMP\n"
        "    _ = v.x\n"
    )
    var out = _check_single(src, "p3_no_imp_ct.mojo")
    assert_equal(out[0], 1)
    assert_equal(out[1], 1)
    assert_true(_has_code(out[2], "comptime-non-implicitly-copyable"))


def test_phase3_decl_resolvedness_body_preserved_across_set_signature() raises:
    var src = String(
        "struct Pair:\n"
        "    var a: Int\n"
        "    def __init__(out self, a: Int):\n"
        "        self.a = a\n\n"
        "def make_pair() -> Pair:\n"
        "    var p = Pair(7)\n"
        "    return p^\n"
    )
    var cfg = CheckerConfig()
    var paths: List[String] = ["build/p3_res_body.mojo"]
    var srcs: List[String] = [src^]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    assert_equal(res.exit_code, 0)
    assert_equal(res.error_count, 0)
    var found_make_pair = False
    for di in range(Int(res.arenas.decls.count())):
        var d = DeclId(UInt32(di))
        ref ent = res.arenas.decls.get_entry(d)
        var nm = res.arenas.interner.resolve_ref(ent.name_sym)
        if nm == "make_pair":
            found_make_pair = True
            assert_true(res.arenas.decls.has_body(d))
            assert_true(ent.resolvedness == DeclResolvedness.body)
            break
    assert_true(found_make_pair)


def test_phase3_decl_resolvedness_body_preserved_on_repaired_fn() raises:
    var src = String(
        "def helper(mut s: MutSpan[Int, _]) -> Int:\n"
        "    return len(s)\n\n"
        'def c_cb(x: Int) abi("C") -> Int:\n'
        "    return x + 1\n\n"
        "def main():\n"
        "    var xs = [1, 2, 3]\n"
        "    var sp = Span(xs)\n"
        "    _ = helper(sp)\n"
        "    _ = c_cb(10)\n"
    )
    var cfg = CheckerConfig()
    var paths: List[String] = ["build/p3_repaired_fn_body.mojo"]
    var srcs: List[String] = [src^]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    assert_equal(res.exit_code, 0)
    assert_equal(res.error_count, 0)
    var found_helper = False
    var found_ccb = False
    for di in range(Int(res.arenas.decls.count())):
        var d = DeclId(UInt32(di))
        ref ent = res.arenas.decls.get_entry(d)
        var nm = res.arenas.interner.resolve_ref(ent.name_sym)
        if nm == "helper":
            found_helper = True
            assert_true(res.arenas.decls.has_body(d))
            assert_true(ent.resolvedness == DeclResolvedness.body)
        elif nm == "c_cb":
            found_ccb = True
            assert_true(res.arenas.decls.has_body(d))
            assert_true(ent.resolvedness == DeclResolvedness.body)
    assert_true(found_helper)
    assert_true(found_ccb)


def test_phase3_comptime_unknown_under_disable_prebuilt_packages() raises:
    var cfg_bad = CheckerConfig()
    cfg_bad.disable_prebuilt_packages = True
    var p_bad: List[String] = ["build/p3_nopkg_bad.mojo"]
    var s_bad: List[String] = ["comptime C = UnknownXYZ\n"]
    var r_bad = CheckerDriver.check_files(cfg_bad, p_bad^, s_bad^)
    assert_equal(r_bad.exit_code, 1)
    var bad_committed = r_bad.diag.committed_records()
    var bad_codes = List[String](capacity=len(bad_committed))
    for i in range(len(bad_committed)):
        bad_codes.append(bad_committed[i].code)
    assert_true(_has_code(bad_codes, "undeclared-identifier"))

    var cfg_ok = CheckerConfig()
    cfg_ok.disable_prebuilt_packages = True
    var p_ok: List[String] = ["build/p3_nopkg_dead.mojo"]
    var s_ok: List[String] = [
        "def main():\n    comptime if False:\n        comptime X = Unknown\n"
    ]
    var r_ok = CheckerDriver.check_files(cfg_ok, p_ok^, s_ok^)
    assert_equal(r_ok.exit_code, 0)
    assert_equal(r_ok.error_count, 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_driver_phase3", filter)
    runner.run(
        "test_phase3_clean_valid_program", test_phase3_clean_valid_program
    )
    runner.run(
        "test_phase3_phase4_dedup_broken_var_decl",
        test_phase3_phase4_dedup_broken_var_decl,
    )
    runner.run(
        "test_phase3_phase4_dedup_poisoned_fn_decl",
        test_phase3_phase4_dedup_poisoned_fn_decl,
    )
    runner.run(
        "test_phase3_phase4_dedup_needs_even_size_single_error",
        test_phase3_phase4_dedup_needs_even_size_single_error,
    )
    runner.run(
        "test_phase3_phase4_dedup_holder26b_single_unsatisfied_where",
        test_phase3_phase4_dedup_holder26b_single_unsatisfied_where,
    )
    runner.run(
        "test_phase3_phase4_dedup_cannot_mutate_immutable",
        test_phase3_phase4_dedup_cannot_mutate_immutable,
    )
    runner.run(
        "test_phase3_phase4_dedup_non_implicitly_copyable_comptime",
        test_phase3_phase4_dedup_non_implicitly_copyable_comptime,
    )
    runner.run(
        "test_phase3_decl_resolvedness_body_preserved_across_set_signature",
        test_phase3_decl_resolvedness_body_preserved_across_set_signature,
    )
    runner.run(
        "test_phase3_decl_resolvedness_body_preserved_on_repaired_fn",
        test_phase3_decl_resolvedness_body_preserved_on_repaired_fn,
    )
    runner.run(
        "test_phase3_comptime_unknown_under_disable_prebuilt_packages",
        test_phase3_comptime_unknown_under_disable_prebuilt_packages,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
