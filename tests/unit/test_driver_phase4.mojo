"""End-to-end Phase 2 and Phase 4 unit tests for CheckerDriver and run_cli_with_args."""

from std.collections import List
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from std.subprocess import run
from std.sys.info import CompilationTarget
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.cli.main import run_cli_with_args
from mo_check.driver.checker import CheckerConfig, CheckerDriver


def _rm_rf(path: String) raises:
    if not exists(path):
        return
    if isdir(path):
        var items = listdir(path)
        for i in range(len(items)):
            _rm_rf(join(path, items[i]))
        rmdir(path)
    else:
        remove(path)


def _write_text(path: String, content: String) raises:
    with open(path, "w") as fh:
        fh.write(content)


def test_driver_defines_target_unroll_warn_and_struct_destructure() raises:
    var root = "build/test_tmp_drv_p4_defs"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Valid -D KEY=VAL, -D FLAG, and CompilationTarget queries
        var def_ok = join(root, "def_ok.mojo")
        _write_text(
            def_ok,
            (
                "from std.sys.defines import get_defined_int,"
                " get_defined_string, is_defined\ncomptime N ="
                ' get_defined_int["COUNT"]()\ncomptime MODE ='
                ' get_defined_string["MODE"]()\ncomptime HAS_FEAT ='
                ' is_defined["FEAT"]()\ndef check_ok():\n    comptime assert N'
                ' == 4\n    comptime assert MODE == "fast"\n    comptime assert'
                " HAS_FEAT\n"
            ),
        )
        var out_ok = run_cli_with_args(
            [
                "-D",
                "COUNT=4",
                "-D",
                "MODE=fast",
                "-D",
                "FEAT",
                def_ok,
            ]
        )
        assert_equal(out_ok.exit_code, 0)

        # 2. Invalid define value for get_defined_int -> [comptime-invalid-define]
        var def_bad = join(root, "def_bad.mojo")
        _write_text(
            def_bad,
            (
                "from std.sys.defines import get_defined_int\n"
                'comptime BAD_N = get_defined_int["COUNT"]()\n'
            ),
        )
        var out_bad = run_cli_with_args(
            [
                "-D",
                "COUNT=not_an_int",
                "--output-format",
                "json",
                def_bad,
            ]
        )
        assert_equal(out_bad.exit_code, 1)
        assert_true('"code":"comptime-invalid-define"' in out_bad.stdout_text)

        # 3. Malformed CLI -D flag rejected with exit code 2
        var bad_cli = run_cli_with_args(["-D", "=BAD", def_ok])
        assert_equal(bad_cli.exit_code, 2)

        # 4. --loop-unrolling-warn-threshold emits warning (0 normally, 1 with --warnings-as-errors)
        var unroll_p = join(root, "unroll.mojo")
        _write_text(
            unroll_p,
            (
                "def loop_work():\n"
                "    comptime for i in range(6):\n"
                "        var v = i\n"
            ),
        )
        var out_warn = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--loop-unrolling-warn-threshold",
                "4",
                "--output-format",
                "json",
                unroll_p,
            ]
        )
        assert_equal(out_warn.exit_code, 0)
        assert_true('"code":"comptime-unroll-warning"' in out_warn.stdout_text)

        var out_strict = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--loop-unrolling-warn-threshold",
                "4",
                "--warnings-as-errors",
                unroll_p,
            ]
        )
        assert_equal(out_strict.exit_code, 1)

        # 5. [comptime-struct-destructure] inside struct/trait
        var destr_p = join(root, "destr.mojo")
        _write_text(
            destr_p,
            "struct S:\n    comptime (A, B) = (1, 2)\n",
        )
        var out_destr = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                destr_p,
            ]
        )
        assert_equal(out_destr.exit_code, 1)
        assert_true(
            '"code":"comptime-struct-destructure"' in out_destr.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_phase4_comptime_diagnostics_and_gates() raises:
    var root = "build/test_tmp_drv_p4_diags"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. [comptime-assert-failed] + custom message + [cannot-mutate-immutable] + [comptime-nested-comptime]
        var p_basic = join(root, "basic_errs.mojo")
        _write_text(
            p_basic,
            (
                "def f_assert():\n"
                '    comptime assert 1 == 2, "expected mismatch"\n'
                "def f_mut():\n"
                "    comptime for i in range(2):\n"
                "        i = 5\n"
                "def f_nested():\n"
                "    var x = comptime(comptime(3))\n"
            ),
        )
        var out_basic = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_basic,
            ]
        )
        assert_equal(out_basic.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_basic.stdout_text)
        assert_true("expected mismatch" in out_basic.stdout_text)
        assert_true('"code":"cannot-mutate-immutable"' in out_basic.stdout_text)
        assert_true(
            '"code":"comptime-nested-comptime"' in out_basic.stdout_text
        )

        # 2. [comptime-step-limit] on unbounded loop inside comptime call
        var p_inf = join(root, "inf_loop.mojo")
        _write_text(
            p_inf,
            (
                "def spin() -> Int:\n"
                "    var i = 0\n"
                "    while True:\n"
                "        i += 1\n"
                "    return i\n"
                "comptime X = spin()\n"
            ),
        )
        var out_inf = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_inf]
        )
        assert_equal(out_inf.exit_code, 1)
        assert_true('"code":"comptime-step-limit"' in out_inf.stdout_text)

        # 3. [comptime-raising-call] and [comptime-async-call]
        var p_elig = join(root, "elig.mojo")
        _write_text(
            p_elig,
            (
                "def may_raise() raises -> Int:\n"
                "    return 1\n"
                "async def do_async() -> Int:\n"
                "    return 2\n"
                "comptime R1 = may_raise()\n"
                "comptime R2 = do_async()\n"
            ),
        )
        var out_elig = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_elig]
        )
        assert_equal(out_elig.exit_code, 1)
        assert_true('"code":"comptime-raising-call"' in out_elig.stdout_text)
        assert_true('"code":"comptime-async-call"' in out_elig.stdout_text)

        # 4. [comptime-external-call] blocked by default and w/ --allow-comptime-ffi alone;
        # permitted only with BOTH --allow-comptime-ffi AND --interpreter-libs
        var p_ffi = join(root, "ffi.mojo")
        _write_text(
            p_ffi,
            (
                "def call_c() -> Int:\n"
                '    return external_call["my_c_fn", Int](4, 5)\n'
                "comptime V = call_c()\n"
            ),
        )
        var out_ffi_block = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_ffi]
        )
        assert_equal(out_ffi_block.exit_code, 1)
        assert_true(
            '"code":"comptime-external-call"' in out_ffi_block.stdout_text
        )

        var out_ffi_no_libs = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--allow-comptime-ffi",
                "--output-format",
                "json",
                p_ffi,
            ]
        )
        assert_equal(out_ffi_no_libs.exit_code, 1)
        assert_true(
            '"code":"comptime-external-call"' in out_ffi_no_libs.stdout_text
        )

        var c_ffi_src = join(root, "drv_ffi.c")
        var ext_lib = (
            "libdrv_ffi.dylib" if CompilationTarget.is_macos() else "libdrv_ffi.so"
        )
        var lib_ffi_path = join(root, ext_lib)
        _write_text(
            c_ffi_src,
            (
                "#include <stdint.h>\n"
                "int64_t my_c_fn(int64_t a, int64_t b) {\n"
                "    return a + b;\n"
                "}\n"
            ),
        )
        _ = run("cc -shared -fPIC " + c_ffi_src + " -o " + lib_ffi_path)
        var out_ffi_ok = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--allow-comptime-ffi",
                "--interpreter-libs",
                lib_ffi_path,
                p_ffi,
            ]
        )
        assert_equal(out_ffi_ok.exit_code, 0)

        # 5. [non-comptime-value-in-comptime]
        var p_rt = join(root, "rt_err.mojo")
        _write_text(
            p_rt,
            "def use_rt(n: Int):\n    comptime BAD = n + 1\n",
        )
        var out_rt = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_rt]
        )
        assert_equal(out_rt.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_rt.stdout_text
        )

        # 6. [comptime-non-implicitly-copyable] + materialize[V]() + [comptime-dangling-memref] + [variadic-pack-runtime-index]
        var p_mat = join(root, "mat_mem.mojo")
        _write_text(
            p_mat,
            (
                "from std.builtin.variadics import VariadicPack\nfrom"
                " std.memory import Layout, alloc, dealloc\ndef bad_pack[*Ts:"
                " AnyType](\n    pack: VariadicPack[\n       "
                " elt_is_mutable=False,\n        origin=ImmutAnyOrigin,\n      "
                "  element_trait=AnyType,\n        False,\n        *Ts,\n   "
                " ],\n    idx: Int,\n):\n    _ = pack[idx]\nstruct"
                " OnlyMove(Deinitable, Movable):\n    var x: Int\n    def"
                " __init__(out self, x: Int):\n        self.x = x\ncomptime"
                " UVAL = OnlyMove(7)\ndef bad_use():\n    var u = UVAL\n    _ ="
                " u.x\ndef ok_use():\n    var u = materialize[UVAL]()\n    _ ="
                " u.x\ndef mk_dangling() -> Span[Int, MutUntrackedOrigin]:\n   "
                " var allocation = alloc(Layout[Int](length=1))\n    var ptr ="
                " allocation.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()\n"
                "    ptr.unsafe_write(42)\n    dealloc(allocation^)\n    return"
                " Span[Int, MutUntrackedOrigin](unsafe_ptr=ptr, length=1)\ndef"
                " bad_mem():\n    comptime S = mk_dangling()\n    var s ="
                " materialize[S]()\n    _ = s[0]\n"
            ),
        )
        var out_mat = run_cli_with_args(["--output-format", "json", p_mat])
        assert_equal(out_mat.exit_code, 1)
        assert_true(
            '"code":"variadic-pack-runtime-index"' in out_mat.stdout_text
        )
        assert_true(
            '"code":"comptime-non-implicitly-copyable"' in out_mat.stdout_text
        )
        assert_true('"code":"comptime-dangling-memref"' in out_mat.stdout_text)

        # 7. Phase 4 `where` discharge & `*args: *Ts` [variadic-pack-runtime-index]
        var p_where_bad = join(root, "where_bad.mojo")
        _write_text(
            p_where_bad,
            (
                "def needs_even_size[n: Int]() where n % 2 == 0:\n    pass\ndef"
                ' require_pos[N: Int]() where N > 0 else "N must be'
                ' positive":\n    pass\ndef pred(n: Int) -> Bool:\n    return n'
                " > 0\ndef g[N: Int]() where pred(N):\n    pass\ndef"
                " f_even():\n    needs_even_size[3]()\ndef f_pos():\n   "
                " require_pos[0]()\ndef f_inc():\n    g[4]()\n"
            ),
        )
        var out_where_bad = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_where_bad,
            ]
        )
        assert_equal(out_where_bad.exit_code, 1)
        assert_true('"code":"where-violated"' in out_where_bad.stdout_text)
        assert_true("N must be positive" in out_where_bad.stdout_text)
        assert_true('"code":"where-inconclusive"' in out_where_bad.stdout_text)

        var p_vpack_ts = join(root, "vpack_ts.mojo")
        _write_text(
            p_vpack_ts,
            "def f[*Ts: Copyable](*args: *Ts, idx: Int):\n    _ = args[idx]\n",
        )
        var out_vpack_ts = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_vpack_ts,
            ]
        )
        assert_equal(out_vpack_ts.exit_code, 1)
        assert_true(
            '"code":"variadic-pack-runtime-index"' in out_vpack_ts.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_valid_generic_mojo_zero_false_positives() raises:
    var root = "build/test_tmp_drv_p4_valid"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var valid_p = join(root, "valid_generic.mojo")
        var valid_src = String(
            "trait MyCopyable:\n"
            "    pass\n"
            "struct Box[T: MyCopyable](MyCopyable):\n"
            "    var val: Self.T\n"
            "def fib(n: Int) -> Int:\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
            "comptime FIB10 = fib(10)\n"
            "def helper_raises(flag: Bool) raises -> Int:\n"
            "    if flag:\n"
            "        raise Error('boom')\n"
            "    return 1\n"
            "def generic_fn[N: Int](flag: Bool) raises -> Int:\n"
            "    comptime assert FIB10 == 55\n"
            "    comptime if N > 0:\n"
            "        comptime assert N >= 1\n"
            "    comptime for i in range(N):\n"
            "        var k = i\n"
            "    var rt = helper_raises(flag)\n"
            "    return rt\n"
        )
        _write_text(valid_p, valid_src)

        var cfg = CheckerConfig()
        cfg.disable_prebuilt_packages = True
        var paths: List[String] = [valid_p]
        var srcs: List[String] = [valid_src]
        var res = CheckerDriver.check_files(cfg, paths^, srcs^)
        assert_equal(res.exit_code, 0)
        assert_equal(res.error_count, 0)
        assert_equal(res.warning_count, 0)
    finally:
        _rm_rf(root)


def test_driver_r3_spec_key_reflect_default_nested_def_multi_where_and_ffi_state() raises:
    var root = "build/test_tmp_drv_p4_r3"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. spec_key string collision regression
        var p_spec = join(root, "spec_s.mojo")
        _write_text(
            p_spec,
            (
                "def check_s[S: String]():\n"
                '    comptime assert S == "ok"\n'
                "def main():\n"
                '    check_s["ok"]()\n'
                '    check_s["bad"]()\n'
            ),
        )
        var out_spec = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_spec]
        )
        assert_equal(out_spec.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_spec.stdout_text)

        # 2. reflect[T].field_count() in concrete generic call
        var p_refl = join(root, "refl_fc.mojo")
        _write_text(
            p_refl,
            (
                "from std.reflection import reflect\n"
                "struct B:\n"
                "    var x: Int\n"
                "def check_fc[T: AnyType]():\n"
                "    comptime assert reflect[T].field_count() == 2\n"
                "def main():\n"
                "    check_fc[B]()\n"
            ),
        )
        var out_refl = run_cli_with_args(["--output-format", "json", p_refl])
        assert_equal(out_refl.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_refl.stdout_text)

        # 3. Default param generic call without [...]
        var p_def = join(root, "def_where.mojo")
        _write_text(
            p_def,
            (
                "def f[N: Int = 0]() where N > 0:\n"
                "    pass\n"
                "def main():\n"
                "    f()\n"
            ),
        )
        var out_def = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_def]
        )
        assert_equal(out_def.exit_code, 1)
        assert_true('"code":"where-violated"' in out_def.stdout_text)

        # 4. Nested def in taken comptime if & function body
        var p_nd = join(root, "nested_def.mojo")
        _write_text(
            p_nd,
            (
                "def outer():\n"
                "    comptime if True:\n"
                "        def inner():\n"
                "            comptime assert False\n"
            ),
        )
        var out_nd = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_nd]
        )
        assert_equal(out_nd.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_nd.stdout_text)

        # 5. Multiple bad where calls in same function emit 2 diagnostics + stateful C dylib FFI
        var p_multi = join(root, "multi_where.mojo")
        _write_text(
            p_multi,
            (
                "def needs_even[n: Int]() where n % 2 == 0:\n"
                "    pass\n"
                "def f1():\n"
                "    _ = needs_even[3]()\n"
                "    _ = needs_even[5]()\n"
            ),
        )
        var out_multi = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_multi]
        )
        assert_equal(out_multi.exit_code, 1)
        assert_true('"errors":2' in out_multi.stdout_text)

        var c_path = join(root, "drv_state.c")
        var ext_lib = (
            "libdrv_state.dylib" if CompilationTarget.is_macos() else "libdrv_state.so"
        )
        var lib_path = join(root, ext_lib)
        _write_text(
            c_path,
            (
                "#include <stdint.h>\n"
                "static int64_t counter = 100;\n"
                "int64_t c_get_counter(void) { return counter; }\n"
                "void c_bump(int64_t delta) { counter += delta; }\n"
            ),
        )
        _ = run("cc -shared -fPIC " + c_path + " -o " + lib_path)
        var p_ffi = join(root, "ffi_state.mojo")
        _write_text(
            p_ffi,
            (
                "from std.ffi import external_call\n"
                "def bump_and_read() -> Int64:\n"
                '    _ = external_call["c_bump", NoneType](7)\n'
                '    return external_call["c_get_counter", Int64]()\n'
                "comptime G = bump_and_read()\n"
                "def main():\n"
                "    comptime assert G == 107\n"
            ),
        )
        var out_ffi = run_cli_with_args(
            [
                "--allow-comptime-ffi",
                "--interpreter-libs",
                lib_path,
                "--output-format",
                "json",
                p_ffi,
            ]
        )
        assert_equal(out_ffi.exit_code, 0)
    finally:
        _rm_rf(root)


def test_driver_r4_prelude_types_nested_generic_kw_bare_comptime_overload_and_reflect_subscript() raises:
    var root = "build/test_tmp_drv_p4_r4"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Nested def inside instantiated generic outer[MyInt]() and outer[Int]()
        var p_ng_myint = join(root, "ng_myint.mojo")
        _write_text(
            p_ng_myint,
            (
                "struct MyInt:\n"
                "    var v: Int\n"
                "def outer[T: AnyType]():\n"
                "    def inner():\n"
                "        comptime assert False\n"
                "    inner()\n"
                "def main():\n"
                "    outer[MyInt]()\n"
            ),
        )
        var out_ng_m = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_ng_myint,
            ]
        )
        assert_equal(out_ng_m.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_ng_m.stdout_text)

        var p_ng_int = join(root, "ng_int.mojo")
        _write_text(
            p_ng_int,
            (
                "def outer[T: AnyType]():\n"
                "    def inner():\n"
                "        comptime assert False\n"
                "    inner()\n"
                "def main():\n"
                "    outer[Int]()\n"
            ),
        )
        var out_ng_i = run_cli_with_args(["--output-format", "json", p_ng_int])
        assert_equal(out_ng_i.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_ng_i.stdout_text)

        var p_ng_uninst = join(root, "ng_uninst.mojo")
        _write_text(
            p_ng_uninst,
            (
                "def outer[T: AnyType]():\n"
                "    def inner():\n"
                "        comptime assert False\n"
                "    inner()\n"
            ),
        )
        var out_ng_u = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_ng_uninst,
            ]
        )
        assert_equal(out_ng_u.exit_code, 0)

        # 2. Prelude stdlib types (Int, String, Float64) & check_box[Int]()
        var p_t_std = join(root, "t_std.mojo")
        _write_text(
            p_t_std,
            (
                "def check_int[T: AnyType]():\n"
                "    comptime assert T != Int\n"
                "def check_str[T: AnyType]():\n"
                "    comptime assert T != String\n"
                "def check_f64[T: AnyType]():\n"
                "    comptime assert T != Float64\n"
                "def main():\n"
                "    check_int[Int]()\n"
                "    check_str[String]()\n"
                "    check_f64[Float64]()\n"
            ),
        )
        var out_ts = run_cli_with_args(["--output-format", "json", p_t_std])
        assert_equal(out_ts.exit_code, 1)
        assert_true('"errors":3' in out_ts.stdout_text)
        assert_true('"code":"comptime-assert-failed"' in out_ts.stdout_text)

        var p_box = join(root, "box_int.mojo")
        _write_text(
            p_box,
            (
                "from std.reflection import reflect\n"
                "struct Box[T: AnyType]:\n"
                "    var x: Self.T\n"
                "def check_box[T: AnyType]():\n"
                "    comptime assert reflect[Box[T]].field_count() == 2\n"
                "def main():\n"
                "    check_box[Int]()\n"
            ),
        )
        var out_box = run_cli_with_args(["--output-format", "json", p_box])
        assert_equal(out_box.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_box.stdout_text)

        # 3. Keyword parameter arguments [B=10] pass/fail
        var p_kw_ok = join(root, "kw_ok.mojo")
        _write_text(
            p_kw_ok,
            (
                "def g[A: Int = 2, B: Int = 3]() where B > 5:\n"
                "    pass\n"
                "def main():\n"
                "    g[B=10]()\n"
            ),
        )
        var out_kw_ok = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_kw_ok]
        )
        assert_equal(out_kw_ok.exit_code, 0)

        var p_kw_bad = join(root, "kw_bad.mojo")
        _write_text(
            p_kw_bad,
            (
                "def g[A: Int = 2, B: Int = 3]() where A > 5:\n"
                "    pass\n"
                "def main():\n"
                "    g[B=10]()\n"
            ),
        )
        var out_kw_bad = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_kw_bad]
        )
        assert_equal(out_kw_bad.exit_code, 1)
        assert_true('"code":"where-violated"' in out_kw_bad.stdout_text)

        # 4. Bare default-parameterized calls inside comptime expressions
        var p_bare_ok = join(root, "bare_ok.mojo")
        _write_text(
            p_bare_ok,
            (
                "def f[N: Int = 1]() -> Int where N > 0:\n"
                "    return N\n"
                "def main():\n"
                "    comptime X = f()\n"
                "    comptime assert X == 1\n"
            ),
        )
        var out_bare_ok = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_bare_ok,
            ]
        )
        assert_equal(out_bare_ok.exit_code, 0)

        var p_bare_bad = join(root, "bare_bad.mojo")
        _write_text(
            p_bare_bad,
            (
                "def f[N: Int = 0]() -> Int where N > 0:\n"
                "    return N\n"
                "def main():\n"
                "    comptime X = f()\n"
            ),
        )
        var out_bare_bad = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_bare_bad,
            ]
        )
        assert_equal(out_bare_bad.exit_code, 1)
        assert_true('"code":"where-violated"' in out_bare_bad.stdout_text)

        # 5. Overload order: generic defaulted before non-generic
        var p_ovr_ok = join(root, "ovr_ok.mojo")
        _write_text(
            p_ovr_ok,
            (
                "def f[N: Int = 0](a: Int) where N > 0:\n"
                "    pass\n"
                "def f(a: Int):\n"
                "    pass\n"
                "def main():\n"
                "    f(42)\n"
            ),
        )
        var out_ovr_ok = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_ovr_ok]
        )
        assert_equal(out_ovr_ok.exit_code, 0)

        var p_ovr_bad = join(root, "ovr_bad.mojo")
        _write_text(
            p_ovr_bad,
            (
                "def f[N: Int = 0]() where N > 0:\n"
                "    pass\n"
                "def f(a: Int):\n"
                "    pass\n"
                "def main():\n"
                "    f()\n"
            ),
        )
        var out_ovr_bad = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_ovr_bad,
            ]
        )
        assert_equal(out_ovr_bad.exit_code, 1)
        assert_true('"code":"where-violated"' in out_ovr_bad.stdout_text)

        # 6. reflect[T].field_names()[0] and field_types()[0]
        var p_sub_refl = join(root, "sub_refl.mojo")
        _write_text(
            p_sub_refl,
            (
                "from std.reflection import reflect\n"
                "struct B:\n"
                "    var alpha: Int\n"
                "def check_fn[T: AnyType]():\n"
                '    comptime assert reflect[T].field_names()[0] == "beta"\n'
                "def check_ft[T: AnyType]():\n"
                "    comptime assert reflect[T].field_types()[0] == String\n"
                "def main():\n"
                "    check_fn[B]()\n"
                "    check_ft[B]()\n"
            ),
        )
        var out_sub_refl = run_cli_with_args(
            ["--output-format", "json", p_sub_refl]
        )
        assert_equal(out_sub_refl.exit_code, 1)
        assert_true('"errors":2' in out_sub_refl.stdout_text)
        assert_true(
            '"code":"comptime-assert-failed"' in out_sub_refl.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_r5_challenger_r4_fixes() raises:
    var root = "build/test_tmp_drv_p4_r5"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1a. Uncalled outer[T] calling inner[B]() exits 0
        var p_b1a = join(root, "b1a.mojo")
        _write_text(
            p_b1a,
            (
                "struct A:\n"
                "    var x: Int\n"
                "struct B:\n"
                "    var y: Int\n"
                "def outer[T: AnyType]():\n"
                "    def inner[U: AnyType]():\n"
                "        comptime assert U == A\n"
                "    inner[B]()\n"
                "def main():\n"
                "    pass\n"
            ),
        )
        var out_b1a = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_b1a]
        )
        assert_equal(out_b1a.exit_code, 0)

        # 1b. outer[A]() -> inner[B]() -> comptime assert T == U fails
        var p_b1b = join(root, "b1b.mojo")
        _write_text(
            p_b1b,
            (
                "struct A:\n"
                "    var x: Int\n"
                "struct B:\n"
                "    var y: Int\n"
                "def outer[T: AnyType]():\n"
                "    def inner[U: AnyType]():\n"
                "        comptime assert T == U\n"
                "    inner[B]()\n"
                "def main():\n"
                "    outer[A]()\n"
            ),
        )
        var out_b1b = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_b1b]
        )
        assert_equal(out_b1b.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_b1b.stdout_text)

        # 1c. outer[B](); outer[A]() checks inner[B]() with outer[A] binding
        var p_ba = join(root, "outer_ba.mojo")
        _write_text(
            p_ba,
            (
                "struct A:\n"
                "    var x: Int\n"
                "struct B:\n"
                "    var y: Int\n"
                "def outer[T: AnyType]():\n"
                "    def inner[U: AnyType]():\n"
                "        comptime assert T == U\n"
                "    inner[B]()\n"
                "def main():\n"
                "    outer[B]()\n"
                "    outer[A]()\n"
            ),
        )
        var out_ba = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_ba]
        )
        assert_equal(out_ba.exit_code, 1)
        assert_true('"errors":1' in out_ba.stdout_text)

        # 2. DType.float32 == DType.float64 (fail), Int == SIMD[DType.int, 1] (pass),
        #    and f[DType.float64, 1]() checking SIMD[dt, w] == Float32 (fail)
        var p_dt_fail = join(root, "b2_dt.mojo")
        _write_text(
            p_dt_fail,
            "def main():\n    comptime assert DType.float32 == DType.float64\n",
        )
        var out_dt_fail = run_cli_with_args(
            ["--output-format", "json", p_dt_fail]
        )
        assert_equal(out_dt_fail.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_dt_fail.stdout_text
        )

        var p_int_simd = join(root, "b2_int_simd.mojo")
        _write_text(
            p_int_simd,
            "def main():\n    comptime assert Int == SIMD[DType.int, 1]\n",
        )
        var out_int_simd = run_cli_with_args(
            ["--output-format", "json", p_int_simd]
        )
        assert_equal(out_int_simd.exit_code, 0)

        var p_simd_param = join(root, "b2_simd_param.mojo")
        _write_text(
            p_simd_param,
            (
                "def f[dt: DType, w: Int]():\n"
                "    comptime assert SIMD[dt, w] == Float32\n"
                "def main():\n"
                "    f[DType.float64, 1]()\n"
            ),
        )
        var out_simd_param = run_cli_with_args(
            ["--output-format", "json", p_simd_param]
        )
        assert_equal(out_simd_param.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_simd_param.stdout_text
        )

        # 3. reflect[Box[Int]].field_types()[0] (direct and in check_box[Int]())
        var p_box_dir = join(root, "b3_direct.mojo")
        _write_text(
            p_box_dir,
            (
                "from std.reflection import reflect\nstruct Box[T:"
                " TrivialRegisterPassable]:\n    var val: Self.T\ndef main():\n"
                "    comptime assert reflect[Box[Int]].field_types()[0] =="
                " Int\n    comptime assert reflect[Box[Int]].field_types()[0]"
                " == String\n"
            ),
        )
        var out_box_dir = run_cli_with_args(
            ["--output-format", "json", p_box_dir]
        )
        assert_equal(out_box_dir.exit_code, 1)
        assert_true('"errors":1' in out_box_dir.stdout_text)
        assert_true(
            '"code":"comptime-assert-failed"' in out_box_dir.stdout_text
        )

        var p_box_gen = join(root, "b3_gen.mojo")
        _write_text(
            p_box_gen,
            (
                "from std.reflection import reflect\nstruct Box[T:"
                " TrivialRegisterPassable]:\n    var val: Self.T\ndef"
                " check_box[T: TrivialRegisterPassable]():\n    comptime assert"
                " reflect[Box[T]].field_types()[0] == String\ndef main():\n   "
                " check_box[Int]()\n"
            ),
        )
        var out_box_gen = run_cli_with_args(
            ["--output-format", "json", p_box_gen]
        )
        assert_equal(out_box_gen.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_box_gen.stdout_text
        )

        # 4. Invalid / duplicate / conflicting / missing-required kw params + runtime-inferred deferral
        var p_kw_unk = join(root, "b4_unk.mojo")
        _write_text(
            p_kw_unk,
            (
                "def g[A: Int = 2, B: Int = 3]():\n"
                "    comptime assert False\n"
                "def main():\n"
                "    g[BOGUS=10]()\n"
            ),
        )
        var out_kw_unk = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_kw_unk]
        )
        assert_equal(out_kw_unk.exit_code, 1)
        assert_true(
            '"code":"unexpected-keyword-param"' in out_kw_unk.stdout_text
        )

        var p_kw_dup = join(root, "b4_dup.mojo")
        _write_text(
            p_kw_dup,
            (
                "def g[A: Int = 2, B: Int = 3]():\n"
                "    pass\n"
                "def main():\n"
                "    g[A=1, A=2]()\n"
            ),
        )
        var out_kw_dup = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_kw_dup]
        )
        assert_equal(out_kw_dup.exit_code, 1)
        assert_true(
            '"code":"duplicate-keyword-param"' in out_kw_dup.stdout_text
        )

        var p_kw_conf = join(root, "b4_conf.mojo")
        _write_text(
            p_kw_conf,
            (
                "def g[A: Int = 2, B: Int = 3]():\n"
                "    pass\n"
                "def main():\n"
                "    g[1, A=2]()\n"
            ),
        )
        var out_kw_conf = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_kw_conf,
            ]
        )
        assert_equal(out_kw_conf.exit_code, 1)
        assert_true(
            '"code":"duplicate-keyword-param"' in out_kw_conf.stdout_text
        )

        var p_kw_miss = join(root, "b4_miss.mojo")
        _write_text(
            p_kw_miss,
            (
                "def g[A: Int, B: Int = 3]():\n"
                "    pass\n"
                "def main():\n"
                "    g[B=10]()\n"
            ),
        )
        var out_kw_miss = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_kw_miss,
            ]
        )
        assert_equal(out_kw_miss.exit_code, 1)
        assert_true(
            '"code":"missing-required-param"' in out_kw_miss.stdout_text
        )

        var p_kw_rt_fail = join(root, "b4_rt_infer_fail.mojo")
        _write_text(
            p_kw_rt_fail,
            (
                "def g[A: Int, B: Int = 3](x: Int):\n"
                "    pass\n"
                "def main():\n"
                "    g[B=10](42)\n"
            ),
        )
        var out_kw_rt_fail = run_cli_with_args(
            [
                "--disable-prebuilt-packages",
                "--output-format",
                "json",
                p_kw_rt_fail,
            ]
        )
        assert_equal(out_kw_rt_fail.exit_code, 1)
        assert_true(
            '"code":"missing-required-param"' in out_kw_rt_fail.stdout_text
        )

        var p_kw_rt = join(root, "b4_rt_infer.mojo")
        _write_text(
            p_kw_rt,
            (
                "struct Box[N: Int]:\n"
                "    pass\n"
                "def g[A: Int, B: Int = 3](x: Box[A]):\n"
                "    pass\n"
                "def main():\n"
                "    g[B=10](Box[42]())\n"
            ),
        )
        var out_kw_rt = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_kw_rt]
        )
        assert_equal(out_kw_rt.exit_code, 0)

        # 5. Unary minus on Float64
        var p_fneg = join(root, "b5_fneg.mojo")
        _write_text(
            p_fneg,
            (
                "def f[X: Float64]():\n"
                "    comptime assert X > 0.0\n"
                "def chk_eq():\n"
                "    comptime assert -2.0 == -1.0\n"
                "def chk_gt():\n"
                "    comptime assert -1.0 > 0.0\n"
                "def main():\n"
                "    f[-1.0]()\n"
            ),
        )
        var out_fneg = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_fneg]
        )
        assert_equal(out_fneg.exit_code, 1)
        assert_true('"errors":3' in out_fneg.stdout_text)
        assert_true('"code":"comptime-assert-failed"' in out_fneg.stdout_text)
    finally:
        _rm_rf(root)


def test_driver_r6_kw_posonly_bare_struct_where_typelist_and_box() raises:
    var root = "build/test_tmp_drv_r6_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Passing kinds + pos-after-kw
        var p_pk = join(root, "r6_pk.mojo")
        _write_text(
            p_pk,
            (
                "struct Sized[n: Int](Copyable, Deinitable):\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "def calc[scale: Int, //, a: Int, /, b: Int = 2](\n"
                "    x: Sized[scale], /, y: Int, *, z: Int = 1\n"
                ") -> Int:\n"
                "    return scale * (a + b) + y + z\n"
                "def g[A: Int, B: Int = 3]() -> Int:\n"
                "    return A + B\n"
                "def main():\n"
                "    var s4 = Sized[4]()\n"
                "    var s2 = Sized[2]()\n"
                "    _ = calc[10, b=3](s4, 2, z=4)\n"
                "    _ = calc[scale=2, 10, 3](s2, y=2, z=4)\n"
                "    _ = g[B=10, 1]()\n"
            ),
        )
        var out_pk = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_pk]
        )
        assert_equal(out_pk.exit_code, 0)

        var p_pk_dup = join(root, "r6_pk_dup.mojo")
        _write_text(
            p_pk_dup,
            (
                "def g[A: Int, B: Int = 3]() -> Int:\n"
                "    return A + B\n"
                "def main():\n"
                "    _ = g[A=1, 2]()\n"
            ),
        )
        var out_pk_dup = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_pk_dup]
        )
        assert_equal(out_pk_dup.exit_code, 1)
        assert_true(
            '"code":"duplicate-keyword-param"' in out_pk_dup.stdout_text
        )

        # 2. pos_only keyword rejection
        var p_po = join(root, "r6_po.mojo")
        _write_text(
            p_po,
            (
                "def f[a: Int, /]() -> Int:\n"
                "    return a\n"
                "def main():\n"
                "    _ = f[a=1]()\n"
            ),
        )
        var out_po = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_po]
        )
        assert_equal(out_po.exit_code, 1)
        assert_true('"code":"unexpected-keyword-param"' in out_po.stdout_text)
        assert_true("'a'" in out_po.stdout_text)

        # 3. Bare 0-arg calls vs defaulted runtime arg inference
        var p_bare = join(root, "r6_bare.mojo")
        _write_text(
            p_bare,
            "def g[A: Int, B: Int = 3]():\n    pass\ndef main():\n    g()\n",
        )
        var out_bare = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_bare]
        )
        assert_equal(out_bare.exit_code, 1)
        assert_true('"code":"missing-required-param"' in out_bare.stdout_text)

        var p_rt_def = join(root, "r6_rt_def.mojo")
        _write_text(
            p_rt_def,
            (
                "struct S[N: Int](Copyable, Deinitable):\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "def f[N: Int](x: S[N] = S[5]()) -> Int:\n"
                "    return N\n"
                "def main():\n"
                "    _ = f()\n"
            ),
        )
        var out_rt_def = run_cli_with_args(
            ["--disable-prebuilt-packages", "--output-format", "json", p_rt_def]
        )
        assert_equal(out_rt_def.exit_code, 0)

        # 4. Struct subscripts (SIMD + PairBox)
        var p_simd_bogus = join(root, "r6_simd_bogus.mojo")
        _write_text(
            p_simd_bogus,
            (
                "def main():\n"
                "    comptime assert SIMD[dtype=DType.float32, BOGUS=1] =="
                " Float32\n"
            ),
        )
        var out_simd_bogus = run_cli_with_args(
            ["--output-format", "json", p_simd_bogus]
        )
        assert_equal(out_simd_bogus.exit_code, 1)
        assert_true(
            '"code":"unexpected-keyword-param"' in out_simd_bogus.stdout_text
        )

        var p_simd_miss = join(root, "r6_simd_miss.mojo")
        _write_text(
            p_simd_miss,
            "def main():\n    comptime assert SIMD[DType.float32] == Float32\n",
        )
        var out_simd_miss = run_cli_with_args(
            ["--output-format", "json", p_simd_miss]
        )
        assert_equal(out_simd_miss.exit_code, 1)
        assert_true(
            '"code":"missing-required-param"' in out_simd_miss.stdout_text
        )

        var p_simd_ok = join(root, "r6_simd_ok.mojo")
        _write_text(
            p_simd_ok,
            (
                "def main():\n"
                "    comptime assert SIMD[DType.float32, 4] =="
                " SIMD[DType.float32, 4]\n"
            ),
        )
        var out_simd_ok = run_cli_with_args(
            ["--output-format", "json", p_simd_ok]
        )
        assert_equal(out_simd_ok.exit_code, 0)

        var p_pb_bogus = join(root, "r6_pb_bogus.mojo")
        _write_text(
            p_pb_bogus,
            (
                "struct PairBox[A: AnyType, B: AnyType = Int]:\n"
                "    pass\n"
                "def main():\n"
                "    comptime T = PairBox[Int, BOGUS=String]\n"
            ),
        )
        var out_pb_bogus = run_cli_with_args(
            ["--output-format", "json", p_pb_bogus]
        )
        assert_equal(out_pb_bogus.exit_code, 1)
        assert_true(
            '"code":"unexpected-keyword-param"' in out_pb_bogus.stdout_text
        )

        var p_pb_miss = join(root, "r6_pb_miss.mojo")
        _write_text(
            p_pb_miss,
            (
                "struct PairBox[A: AnyType, B: AnyType = Int]:\n"
                "    pass\n"
                "def main():\n"
                "    comptime T = PairBox[B=String]\n"
            ),
        )
        var out_pb_miss = run_cli_with_args(
            ["--output-format", "json", p_pb_miss]
        )
        assert_equal(out_pb_miss.exit_code, 1)
        assert_true(
            '"code":"missing-required-param"' in out_pb_miss.stdout_text
        )

        var p_pb_ok = join(root, "r6_pb_ok.mojo")
        _write_text(
            p_pb_ok,
            (
                "struct PairBox[A: AnyType, B: AnyType = Int]:\n"
                "    pass\n"
                "def main():\n"
                "    comptime T = PairBox[String]\n"
            ),
        )
        var out_pb_ok = run_cli_with_args(["--output-format", "json", p_pb_ok])
        assert_equal(out_pb_ok.exit_code, 0)

        # 5. TypeList / ParameterList + non-aliasing fallback
        var p_tl = join(root, "r6_typelist.mojo")
        _write_text(
            p_tl,
            (
                "def count_types[*Ts: Movable]() -> Int:\n"
                "    comptime assert Ts.all_conforms_to[Movable]()\n"
                "    return Ts.length\n"
                "def main():\n"
                "    comptime Ts = TypeList.of[Trait=AnyType, Int, String]()\n"
                "    comptime Ps = ParameterList.of[type=Int, 10, 20, 30]()\n"
                "    comptime assert Ts.length == 2\n"
                "    comptime assert Ps.length == 3\n"
                "    comptime assert Ps[1] == 20\n"
                "    comptime assert unknown1() == 2\n"
                "    comptime assert unknown2() == 3\n"
                "    _ = count_types[Int, String]()\n"
            ),
        )
        var out_tl = run_cli_with_args(["--output-format", "json", p_tl])
        assert_equal(out_tl.exit_code, 0)

        # 6. Concrete DType & Type eq/ne where clauses
        var p_dt_ne = join(root, "r6_dt_ne.mojo")
        _write_text(
            p_dt_ne,
            (
                "def f[dt: DType]() where dt != DType.float64:\n"
                "    pass\n"
                "def main():\n"
                "    f[DType.float32]()\n"
            ),
        )
        var out_dt_ne = run_cli_with_args(["--output-format", "json", p_dt_ne])
        assert_equal(out_dt_ne.exit_code, 0)

        var p_dt_eq = join(root, "r6_dt_eq.mojo")
        _write_text(
            p_dt_eq,
            (
                "def f[dt: DType]() where dt == DType.float32:\n"
                "    pass\n"
                "def main():\n"
                "    f[DType.float64]()\n"
            ),
        )
        var out_dt_eq = run_cli_with_args(["--output-format", "json", p_dt_eq])
        assert_equal(out_dt_eq.exit_code, 1)
        assert_true('"code":"where-violated"' in out_dt_eq.stdout_text)

        var p_dt_or_ok = join(root, "r6_dt_or_ok.mojo")
        _write_text(
            p_dt_or_ok,
            (
                "def f[dt: DType]() where (\n"
                "    dt == DType.float32 or dt == DType.float16\n"
                "):\n"
                "    pass\n"
                "def main():\n"
                "    f[DType.float32]()\n"
                "    f[DType.float16]()\n"
            ),
        )
        var out_dt_or_ok = run_cli_with_args(
            ["--output-format", "json", p_dt_or_ok]
        )
        assert_equal(out_dt_or_ok.exit_code, 0)

        var p_dt_or_fail = join(root, "r6_dt_or_fail.mojo")
        _write_text(
            p_dt_or_fail,
            (
                "def f[dt: DType]() where (\n"
                "    dt == DType.float32 or dt == DType.float16\n"
                "):\n"
                "    pass\n"
                "def main():\n"
                "    f[DType.float64]()\n"
            ),
        )
        var out_dt_or_fail = run_cli_with_args(
            ["--output-format", "json", p_dt_or_fail]
        )
        assert_equal(out_dt_or_fail.exit_code, 1)
        assert_true('"code":"where-violated"' in out_dt_or_fail.stdout_text)

        var p_type_eq = join(root, "r6_type_eq.mojo")
        _write_text(
            p_type_eq,
            (
                "def f[T: AnyType]() where T == Int:\n"
                "    pass\n"
                "def g[T: AnyType]() where T != String:\n"
                "    pass\n"
                "def main():\n"
                "    g[Int]()\n"
                "    f[String]()\n"
            ),
        )
        var out_type_eq = run_cli_with_args(
            ["--output-format", "json", p_type_eq]
        )
        assert_equal(out_type_eq.exit_code, 1)
        assert_true('"errors":1' in out_type_eq.stdout_text)
        assert_true('"code":"where-violated"' in out_type_eq.stdout_text)

        # 7. Box[__mlir_type.i64].S reflect[Self.T].base_name()
        var p_box_ok = join(root, "r6_box_ok.mojo")
        _write_text(
            p_box_ok,
            (
                "struct Box[T: AnyType]:\n"
                "    var a: __mlir_type.i64\n"
                "    var val: Self.T\n"
                "    comptime S = reflect[Self.T].base_name()\n"
                "def main():\n"
                "    comptime assert Box[__mlir_type.i64].S =="
                ' "__mlir_type.i64"\n'
            ),
        )
        var out_box_ok = run_cli_with_args(
            ["--output-format", "json", p_box_ok]
        )
        assert_equal(out_box_ok.exit_code, 0)

        var p_box_fail = join(root, "r6_box_fail.mojo")
        _write_text(
            p_box_fail,
            (
                "struct Box[T: AnyType]:\n"
                "    var a: __mlir_type.i64\n"
                "    var val: Self.T\n"
                "    comptime S = reflect[Self.T].base_name()\n"
                "def main():\n"
                '    comptime assert Box[__mlir_type.i64].S == "BOGUS"\n'
            ),
        )
        var out_box_fail = run_cli_with_args(
            ["--output-format", "json", p_box_fail]
        )
        assert_equal(out_box_fail.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_box_fail.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_r7_nan_math_float64_where_staged_ellipsis_default_infer_and_mlir_type() raises:
    var root = "build/test_tmp_drv_r7_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # Bug 1a: nan[DType.float64]() != nan passes; == fails
        var p_nan_ok = join(root, "r7_nan_ok.mojo")
        _write_text(
            p_nan_ok,
            (
                "from std.math import nan\n"
                "def main():\n"
                "    comptime N = nan[DType.float64]()\n"
                "    comptime assert N != N\n"
            ),
        )
        var out_nan_ok = run_cli_with_args(
            ["--output-format", "json", p_nan_ok]
        )
        assert_equal(out_nan_ok.exit_code, 0)

        var p_nan_fail = join(root, "r7_nan_fail.mojo")
        _write_text(
            p_nan_fail,
            (
                "from std.math import nan\n"
                "def main():\n"
                "    comptime N = nan[DType.float64]()\n"
                "    comptime assert N == N\n"
            ),
        )
        var out_nan_fail = run_cli_with_args(
            ["--output-format", "json", p_nan_fail]
        )
        assert_equal(out_nan_fail.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_nan_fail.stdout_text
        )

        # Bug 1c: Float64(0.0) / Float64(0.0) -> NaN, no comptime-div-by-zero
        var p_f64_div = join(root, "r7_f64_div.mojo")
        _write_text(
            p_f64_div,
            (
                "def main():\n"
                "    comptime N = Float64(0.0) / Float64(0.0)\n"
                "    comptime assert N != N\n"
            ),
        )
        var out_f64_div = run_cli_with_args(
            ["--output-format", "json", p_f64_div]
        )
        assert_equal(out_f64_div.exit_code, 0)

        # Bug 1b + Challenge 3: Float64 where x == x inconclusive on call, ok uncalled
        var p_f64_where = join(root, "r7_f64_where.mojo")
        _write_text(
            p_f64_where,
            (
                "from std.math import nan\n"
                "def f[x: Float64]() where x == x:\n"
                "    pass\n"
                "def main():\n"
                "    f[nan[DType.float64]()]()\n"
            ),
        )
        var out_f64_where = run_cli_with_args(
            ["--output-format", "json", p_f64_where]
        )
        assert_equal(out_f64_where.exit_code, 1)
        assert_true('"code":"where-inconclusive"' in out_f64_where.stdout_text)

        var p_f64_uncalled = join(root, "r7_f64_uncalled.mojo")
        _write_text(
            p_f64_uncalled,
            "def f[x: Float64]() where x == x:\n    pass\n",
        )
        var out_f64_uncalled = run_cli_with_args(
            ["--output-format", "json", p_f64_uncalled]
        )
        assert_equal(out_f64_uncalled.exit_code, 0)

        var p_fl_where = join(root, "r7_fl_where.mojo")
        _write_text(
            p_fl_where,
            (
                "def f[x: FloatLiteral]() where x == x:\n"
                "    pass\n"
                "def main():\n"
                "    f[1.0]()\n"
                "    f[0.0 / 0.0]()\n"
            ),
        )
        var out_fl_where = run_cli_with_args(
            ["--output-format", "json", p_fl_where]
        )
        assert_equal(out_fl_where.exit_code, 1)
        assert_true('"errors":1' in out_fl_where.stdout_text)
        assert_true('"code":"where-violated"' in out_fl_where.stdout_text)

        # Bug 2 & Reviewer r6 Finding 2: trailing ... vs single-slot _
        var p_ell_ok = join(root, "r7_ell_ok.mojo")
        _write_text(
            p_ell_ok,
            (
                "struct Nested3[A: Int, B: Int, C: Int]:\n    pass\ndef"
                " main():\n    comptime assert Nested3[5, ...][7, 9] =="
                " Nested3[5, 7, 9]\n    comptime assert Nested3[C=9, ...][5, 7]"
                " == Nested3[5, 7, 9]\n"
            ),
        )
        var out_ell_ok = run_cli_with_args(
            ["--output-format", "json", p_ell_ok]
        )
        assert_equal(out_ell_ok.exit_code, 0)

        var p_disc_fail = join(root, "r7_disc_fail.mojo")
        _write_text(
            p_disc_fail,
            (
                "struct Nested3[A: Int, B: Int, C: Int]:\n"
                "    pass\n"
                "def main():\n"
                "    comptime T = Nested3[5, _][7, 9]\n"
            ),
        )
        var out_disc_fail = run_cli_with_args(
            ["--output-format", "json", p_disc_fail]
        )
        assert_equal(out_disc_fail.exit_code, 1)
        assert_true(
            '"code":"missing-required-param"' in out_disc_fail.stdout_text
        )

        # Bug 3: extra subscript after holes filled
        var p_extra = join(root, "r7_extra.mojo")
        _write_text(
            p_extra,
            (
                "struct Nested3[A: Int, B: Int, C: Int]:\n"
                "    pass\n"
                "def main():\n"
                "    comptime T = Nested3[5, _, _][7, 8][9]\n"
            ),
        )
        var out_extra = run_cli_with_args(["--output-format", "json", p_extra])
        assert_equal(out_extra.exit_code, 1)
        assert_true('"code":"invalid-param-args"' in out_extra.stdout_text)

        # Bug 4: per-parameter runtime default inference
        var p_def_part = join(root, "r7_def_part.mojo")
        _write_text(
            p_def_part,
            (
                "struct S[N: Int](Copyable, Deinitable):\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "def f[N: Int, M: Int](x: S[N] = S[5]()) -> Int:\n"
                "    return N + M\n"
                "def main():\n"
                "    _ = f()\n"
            ),
        )
        var out_def_part = run_cli_with_args(
            ["--output-format", "json", p_def_part]
        )
        assert_equal(out_def_part.exit_code, 1)
        assert_true(
            '"code":"missing-required-param"' in out_def_part.stdout_text
        )

        # Bug 5: __mlir_type.<bogus> vs __mlir_type.f64
        var p_mlir_bad = join(root, "r7_mlir_bad.mojo")
        _write_text(
            p_mlir_bad,
            "def main():\n    comptime T = __mlir_type.bogus\n",
        )
        var out_mlir_bad = run_cli_with_args(
            ["--output-format", "json", p_mlir_bad]
        )
        assert_equal(out_mlir_bad.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_mlir_bad.stdout_text)

        var p_mlir_ok = join(root, "r7_mlir_ok.mojo")
        _write_text(
            p_mlir_ok,
            (
                "struct S:\n"
                "    var x: __mlir_type.f64\n"
                "def main():\n"
                "    comptime T = __mlir_type.bf16\n"
            ),
        )
        var out_mlir_ok = run_cli_with_args(
            ["--output-format", "json", p_mlir_ok]
        )
        assert_equal(out_mlir_ok.exit_code, 0)
    finally:
        _rm_rf(root)


def test_driver_r8_mojoc_nan_provenance_scalar_nan_infer_ellipsis_mlir() raises:
    var root = "build/test_tmp_drv_r8_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Anti-facade custom_nan_pkg.mojoc + real std.math.nan/inf
        var pkg_dir = join(root, "custom_nan_pkg")
        makedirs(pkg_dir, exist_ok=True)
        _write_text(
            join(pkg_dir, "__init__.mojo"),
            "def nan[dtype: DType]() -> Int:\n    return 42\n",
        )
        var pkg_out = join(root, "custom_nan_pkg.mojoc")
        _ = run("pixi run mojo package " + pkg_dir + " -o " + pkg_out)
        var p_custom = join(root, "r8_custom_nan.mojo")
        _write_text(
            p_custom,
            (
                "from custom_nan_pkg import nan\n"
                "def main():\n"
                "    comptime X = nan[DType.float64]()\n"
                "    comptime assert X != X\n"
            ),
        )
        var out_custom = run_cli_with_args(
            ["-I", root, "--output-format", "json", p_custom]
        )
        assert_equal(out_custom.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_custom.stdout_text)

        var p_nan_int = join(root, "r8_nan_int32.mojo")
        _write_text(
            p_nan_int,
            (
                "from std.math import nan\n"
                "def main():\n"
                "    var x = nan[DType.int32]()\n"
                "    _ = x\n"
            ),
        )
        var out_nan_int = run_cli_with_args(
            ["--output-format", "json", p_nan_int]
        )
        assert_equal(out_nan_int.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_nan_int.stdout_text
        )

        var p_nan_sub64 = join(root, "r8_nan_sub64.mojo")
        _write_text(
            p_nan_sub64,
            (
                "from std.math import nan, inf\n"
                "def main():\n"
                "    comptime N32 = nan[DType.float32]()\n"
                "    comptime N16 = nan[DType.float16]()\n"
                "    comptime NBF = nan[DType.bfloat16]()\n"
                "    comptime I64 = inf[DType.float64]()\n"
                "    comptime assert N32 != N32\n"
                "    comptime assert N16 != N16\n"
                "    comptime assert NBF != NBF\n"
                "    comptime assert I64 > 0.0\n"
            ),
        )
        var out_nan_sub64 = run_cli_with_args(
            ["--output-format", "json", p_nan_sub64]
        )
        assert_equal(out_nan_sub64.exit_code, 0)

        var p_inf_fail = join(root, "r8_inf_fail.mojo")
        _write_text(
            p_inf_fail,
            (
                "from std.math import inf\n"
                "def main():\n"
                "    comptime I = inf[DType.float64]()\n"
                "    comptime assert I < 0.0\n"
            ),
        )
        var out_inf_fail = run_cli_with_args(
            ["--output-format", "json", p_inf_fail]
        )
        assert_equal(out_inf_fail.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_inf_fail.stdout_text
        )

        # 2. Scalar[DType.float64] + NaN assumptions + FloatLiteral / 0.0
        var p_scalar_ok = join(root, "r8_scalar_ok.mojo")
        _write_text(
            p_scalar_ok,
            (
                "def main():\n    comptime assert Scalar[DType.float64] =="
                " SIMD[DType.float64, 1]\n    comptime N ="
                " Scalar[DType.float64](0.0) / Scalar[DType.float64](0.0)\n   "
                " comptime assert N != N\n    comptime X = 1.0 / 0.0\n   "
                " comptime assert X != X and not (X == X) and not (X > 0.0)\n  "
                "  comptime assert (1.0 // 0.0) != (1.0 // 0.0)\n    comptime"
                " assert (1.0 % 0.0) != (1.0 % 0.0)\n    comptime Y ="
                " Float64(1.0) / Float64(0.0)\n    comptime assert Y == Y and Y"
                " > 0.0\n"
            ),
        )
        var out_scalar_ok = run_cli_with_args(
            ["--output-format", "json", p_scalar_ok]
        )
        assert_equal(out_scalar_ok.exit_code, 0)

        var p_scalar_nan_fail = join(root, "r8_scalar_nan_fail.mojo")
        _write_text(
            p_scalar_nan_fail,
            (
                "from std.math import nan\n"
                "def h[X: Scalar[DType.float64]]():\n"
                "    comptime assert X == X\n"
                "def main():\n"
                "    h[nan[DType.float64]()]()\n"
            ),
        )
        var out_scalar_nan_fail = run_cli_with_args(
            ["--output-format", "json", p_scalar_nan_fail]
        )
        assert_equal(out_scalar_nan_fail.exit_code, 1)

        var p_neg_lt = join(root, "r8_neg_lt.mojo")
        _write_text(
            p_neg_lt,
            (
                "from std.math import nan\n"
                "def f[X: Float64]() where not (X < 0.0):\n"
                "    comptime assert X >= 0.0\n"
                "def main():\n"
                "    f[nan[DType.float64]()]()\n"
            ),
        )
        var out_neg_lt = run_cli_with_args(
            ["--output-format", "json", p_neg_lt]
        )
        assert_equal(out_neg_lt.exit_code, 1)

        # 3. Bug 2 deducible inference + Dict self-ref default + Pointer[S.O, orig]
        var p_infer_ok = join(root, "r8_infer_ok.mojo")
        _write_text(
            p_infer_ok,
            (
                "from std.collections import Dict\n@fieldwise_init\nstruct S[N:"
                " Int](Copyable, Movable):\n    pass\ntrait Tr:\n    comptime"
                " O: AnyType\nstruct MyS(Tr):\n    comptime O = Int\ndef"
                " f_dict[N: Int](x: Dict[Int, S[N]] = Dict[Int, S[N]]()):\n   "
                " pass\ndef f_ptr[T: Tr, out_orig: MutOrigin](p: Pointer[T.O,"
                " out_orig]):\n    pass\ndef main():\n    f_dict(Dict[Int,"
                " S[5]]())\n    var v = 1\n    f_ptr[MyS](Pointer(to=v))\n"
            ),
        )
        var out_infer_ok = run_cli_with_args(
            ["--output-format", "json", p_infer_ok]
        )
        assert_equal(out_infer_ok.exit_code, 0)

        var p_dict_fail = join(root, "r8_dict_fail.mojo")
        _write_text(
            p_dict_fail,
            (
                "from std.collections import Dict\n"
                "@fieldwise_init\n"
                "struct S[N: Int](Copyable, Movable):\n"
                "    pass\n"
                "def f_dict[N: Int](x: Dict[Int, S[N]] = Dict[Int, S[N]]()):\n"
                "    pass\n"
                "def main():\n"
                "    f_dict()\n"
            ),
        )
        var out_dict_fail = run_cli_with_args(
            ["--output-format", "json", p_dict_fail]
        )
        assert_equal(out_dict_fail.exit_code, 1)
        assert_true(
            '"code":"missing-required-param"' in out_dict_fail.stdout_text
        )

        # 4. Bug 3 & Bug 4
        var p_ell_mlir_ok = join(root, "r8_ell_mlir_ok.mojo")
        _write_text(
            p_ell_mlir_ok,
            (
                "struct V[A: Int, *Ts: AnyType]:\n"
                "    pass\n"
                "def main():\n"
                "    comptime T = V[5, ...][Int, String]\n"
                "    comptime I0 = __mlir_type.i0\n"
                "    comptime Imax = __mlir_type.i16777215\n"
                "    comptime V4 = __mlir_type.`vector<4 x bf16>`\n"
                "    comptime PA = __mlir_type[`!pop.array<1, `, Int, `>`]\n"
            ),
        )
        var out_ell_mlir_ok = run_cli_with_args(
            ["--output-format", "json", p_ell_mlir_ok]
        )
        assert_equal(out_ell_mlir_ok.exit_code, 0)

        var p_ell_mid_fail = join(root, "r8_ell_mid.mojo")
        _write_text(
            p_ell_mid_fail,
            (
                "struct Nested3[A: Int, B: Int, C: Int]:\n"
                "    pass\n"
                "def main():\n"
                "    comptime T = Nested3[5, ..., 9]\n"
            ),
        )
        var out_ell_mid_fail = run_cli_with_args(
            ["--output-format", "json", p_ell_mid_fail]
        )
        assert_equal(out_ell_mid_fail.exit_code, 1)
        assert_true(
            '"code":"param-pos-after-ellipsis"' in out_ell_mid_fail.stdout_text
        )

        var p_mlir_bad = join(root, "r8_mlir_bad.mojo")
        _write_text(
            p_mlir_bad,
            "def main():\n    comptime T = __mlir_type[`!pop.scalar<si64>`]\n",
        )
        var out_mlir_bad = run_cli_with_args(
            ["--output-format", "json", p_mlir_bad]
        )
        assert_equal(out_mlir_bad.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_mlir_bad.stdout_text)
    finally:
        _rm_rf(root)


def test_driver_r9_int_where_float_literal_list_for_mojoc_lit_fn_and_mlir() raises:
    var root = "build/test_tmp_drv_r9_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Bug 1: Int/UInt/SIMD/Scalar where WITHOUT --disable-prebuilt-packages (std.mojoc loaded)
        var p_b1_ok = join(root, "r9_b1_ok.mojo")
        _write_text(
            p_b1_ok,
            (
                "struct MyStruct(Equatable, ImplicitlyCopyable):\n    def"
                " __init__(out self): pass\n    def __eq__(self, o: Self) ->"
                " Bool: return True\ndef req_pos[N: Int]() where N > 0:"
                " pass\ndef req_multi[X: Int]() where X == 5 and X != 0 and X <"
                " 10 and X >= 0 and not (X < 0): pass\ndef req_refl[N: Int]()"
                " where N == N: pass\ndef req_uint[N: UInt]() where N > 0:"
                " pass\ndef req_simd[N: SIMD[DType.int64, 1]]() where N > 0:"
                " pass\ndef req_fl[x: FloatLiteral]() where x == x: pass\ndef"
                " req_f64_uncalled[x: Float64]() where x == x: pass\ndef"
                " req_ms_uncalled[T: MyStruct]() where T == MyStruct():"
                " pass\ndef main():\n    req_pos[5]()\n    req_multi[5]()\n   "
                " req_refl[5]()\n    req_uint[5]()\n    req_simd[5]()\n   "
                " req_fl[1.0]()\n"
            ),
        )
        var out_b1_ok = run_cli_with_args(["--output-format", "json", p_b1_ok])
        assert_equal(out_b1_ok.exit_code, 0)

        var p_b1_int_bad = join(root, "r9_b1_int_bad.mojo")
        _write_text(
            p_b1_int_bad,
            (
                "def req_pos[N: Int]() where N > 0: pass\ndef main():\n   "
                " req_pos[0]()\n"
            ),
        )
        var out_b1_int_bad = run_cli_with_args(
            ["--output-format", "json", p_b1_int_bad]
        )
        assert_equal(out_b1_int_bad.exit_code, 1)
        assert_true('"code":"where-violated"' in out_b1_int_bad.stdout_text)

        var p_b1_ms_bad = join(root, "r9_b1_ms_bad.mojo")
        _write_text(
            p_b1_ms_bad,
            (
                "struct MyStruct(Equatable, ImplicitlyCopyable):\n"
                "    def __init__(out self): pass\n"
                "    def __eq__(self, o: Self) -> Bool: return True\n"
                "def req_ms[T: MyStruct]() where T == MyStruct(): pass\n"
                "def main():\n"
                "    req_ms[MyStruct()]()\n"
            ),
        )
        var out_b1_ms_bad = run_cli_with_args(
            ["--output-format", "json", p_b1_ms_bad]
        )
        assert_equal(out_b1_ms_bad.exit_code, 1)
        assert_true('"code":"where-inconclusive"' in out_b1_ms_bad.stdout_text)

        # 2. Bug 2: FloatLiteral special constants & precompiled rationals
        var fl_pkg_dir = join(root, "r9_fl_pkg")
        var inc_dir = join(root, "mojoc_inc")
        makedirs(fl_pkg_dir, exist_ok=True)
        makedirs(inc_dir, exist_ok=True)
        _write_text(
            join(fl_pkg_dir, "__init__.mojo"),
            (
                "comptime FL_HALF = 0.5\n"
                "comptime FL_NEG1 = -1.0\n"
                "comptime FL_NEG_HALF = -0.5\n"
                "comptime FL_PI = 3.14\n"
                "comptime FL_NEG_PI = -3.14\n"
                "comptime FL_BIG = 1e100\n"
                "comptime FL_TINY = 1e-100\n"
                "comptime FL_NAN = FloatLiteral.nan\n"
                "comptime FL_INF = FloatLiteral.infinity\n"
                "comptime FL_NINF = FloatLiteral.negative_infinity\n"
                "comptime FL_NZ = FloatLiteral.negative_zero\n"
            ),
        )
        var fl_mojoc = join(inc_dir, "r9_fl_pkg.mojoc")
        _ = run("pixi run mojo precompile " + fl_pkg_dir + " -o " + fl_mojoc)

        var p_b2_ok = join(root, "r9_b2_ok.mojo")
        _write_text(
            p_b2_ok,
            (
                "from r9_fl_pkg import *\n"
                "def main():\n"
                "    comptime assert FloatLiteral.nan != FloatLiteral.nan\n"
                "    comptime assert FloatLiteral.infinity > 1e100\n"
                "    comptime assert FloatLiteral.negative_infinity < -1e100\n"
                "    comptime assert FloatLiteral.negative_zero == 0.0\n"
                "    comptime assert FloatLiteral.nan.is_nan()\n"
                "    comptime assert FloatLiteral.negative_zero.is_neg_zero()\n"
                "    comptime assert FL_HALF == 0.5\n"
                "    comptime assert FL_NEG1 == -1.0\n"
                "    comptime assert FL_NEG_HALF == -0.5\n"
                "    comptime assert FL_PI == 3.14\n"
                "    comptime assert FL_NEG_PI == -3.14\n"
                "    comptime assert FL_BIG > 1e50\n"
                "    comptime assert FL_TINY > 0.0 and FL_TINY < 1e-50\n"
                "    comptime assert FL_NAN != FL_NAN\n"
                "    comptime assert FL_INF > 1e100\n"
                "    comptime assert FL_NINF < -1e100\n"
                "    comptime assert FL_NZ == 0.0 and FL_NZ.is_neg_zero()\n"
            ),
        )
        var out_b2_ok = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b2_ok]
        )
        assert_equal(out_b2_ok.exit_code, 0)

        var p_b2_bad = join(root, "r9_b2_bad.mojo")
        _write_text(
            p_b2_bad,
            (
                "def c1():\n"
                "    comptime assert FloatLiteral.nan == 0.0\n"
                "def c2():\n"
                "    comptime assert FloatLiteral.infinity < 1.0\n"
                "def c3():\n"
                "    comptime assert FloatLiteral.nan == FloatLiteral.nan\n"
            ),
        )
        var out_b2_bad = run_cli_with_args(
            ["--output-format", "json", p_b2_bad]
        )
        assert_equal(out_b2_bad.exit_code, 1)
        assert_true('"errors":3' in out_b2_bad.stdout_text)

        # 3. Bug 3: comptime for over [...] with std.math.nan
        var p_b3_ok = join(root, "r9_b3_ok.mojo")
        _write_text(
            p_b3_ok,
            (
                "from std.math import nan\n"
                "def main():\n"
                "    comptime for dt in [DType.float32, DType.float64]:\n"
                "        comptime N = nan[dt]()\n"
                "        comptime assert N != N\n"
                "    comptime dts = [DType.float32, DType.float64]\n"
                "    comptime for dt in dts:\n"
                "        comptime M = nan[dt]()\n"
                "        comptime assert M != M\n"
            ),
        )
        var out_b3_ok = run_cli_with_args(["--output-format", "json", p_b3_ok])
        assert_equal(out_b3_ok.exit_code, 0)

        var p_b3_bad = join(root, "r9_b3_bad.mojo")
        _write_text(
            p_b3_bad,
            (
                "def main():\n    comptime for x in [1, 2]:\n        comptime"
                " assert x == 999\n"
            ),
        )
        var out_b3_bad = run_cli_with_args(
            ["--output-format", "json", p_b3_bad]
        )
        assert_equal(out_b3_bad.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_b3_bad.stdout_text)

        # 4. Bug 4 + Minor #2: .mojoc lit.fn w/ runtime params, Int ops, props.message
        var dt_pkg_dir = join(root, "r9_dt_pkg")
        makedirs(dt_pkg_dir, exist_ok=True)
        _write_text(
            join(dt_pkg_dir, "__init__.mojo"),
            (
                "def ct_dt_rt[dt: DType](x: Int = 0) -> Int:\n"
                '    comptime assert dt.is_floating_point(), "must be float"\n'
                "    return x\n"
                "def ct_assert_direct[a: Int]() -> Int:\n"
                '    comptime assert a >= 0, "negative a"\n'
                "    return 1\n"
                "def ct_add[a: Int, b: Int]() -> Int:\n"
                "    comptime if a < 0:\n"
                '        comptime assert False, "negative a"\n'
                "    return a + b\n"
            ),
        )
        var dt_mojoc = join(inc_dir, "r9_dt_pkg.mojoc")
        _ = run("pixi run mojo precompile " + dt_pkg_dir + " -o " + dt_mojoc)

        var p_b4_ok = join(root, "r9_b4_ok.mojo")
        _write_text(
            p_b4_ok,
            (
                "from r9_dt_pkg import ct_dt_rt, ct_add\n"
                "def main():\n"
                "    var v = ct_dt_rt[DType.float32]()\n"
                "    comptime X = ct_add[1, 4]()\n"
                "    comptime assert X == 5\n"
                "    _ = v\n"
            ),
        )
        var out_b4_ok = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b4_ok]
        )
        assert_equal(out_b4_ok.exit_code, 0)

        var p_b4_dt_fail = join(root, "r9_b4_dt_fail.mojo")
        _write_text(
            p_b4_dt_fail,
            (
                "from r9_dt_pkg import ct_dt_rt\ndef main():\n    var v ="
                " ct_dt_rt[DType.int32]()\n    _ = v\n"
            ),
        )
        var out_b4_dt_fail = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b4_dt_fail]
        )
        assert_equal(out_b4_dt_fail.exit_code, 1)
        assert_true("must be float" in out_b4_dt_fail.stdout_text)

        var p_b4_dir_fail = join(root, "r9_b4_dir_fail.mojo")
        _write_text(
            p_b4_dir_fail,
            (
                "from r9_dt_pkg import ct_assert_direct\ndef main():\n    var v"
                " = ct_assert_direct[-1]()\n    _ = v\n"
            ),
        )
        var out_b4_dir_fail = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b4_dir_fail]
        )
        assert_equal(out_b4_dir_fail.exit_code, 1)
        assert_true("negative a" in out_b4_dir_fail.stdout_text)

        var p_b4_add_fail = join(root, "r9_b4_add_fail.mojo")
        _write_text(
            p_b4_add_fail,
            (
                "from r9_dt_pkg import ct_add\ndef main():\n    var v ="
                " ct_add[-1, 4]()\n    _ = v\n"
            ),
        )
        var out_b4_add_fail = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b4_add_fail]
        )
        assert_equal(out_b4_add_fail.exit_code, 1)
        assert_true("negative a" in out_b4_add_fail.stdout_text)

        var p_b4_nan_msg = join(root, "r9_b4_nan_msg.mojo")
        _write_text(
            p_b4_nan_msg,
            (
                "from std.math import nan\ndef main():\n    var x ="
                " nan[DType.int32]()\n    _ = x\n"
            ),
        )
        var out_b4_nan_msg = run_cli_with_args(
            ["--output-format", "json", p_b4_nan_msg]
        )
        assert_equal(out_b4_nan_msg.exit_code, 1)
        assert_true(
            "Only floating point dtypes support NaN."
            in out_b4_nan_msg.stdout_text
        )

        # 5. Bug 5 + Minor #1: dynamic __mlir_type, !kgen.none<1>, Scalar[DType.float64, ...]
        var p_b5_ok = join(root, "r9_b5_ok.mojo")
        _write_text(
            p_b5_ok,
            (
                "def main():\n    comptime T0 = __mlir_type.`!kgen.none<1>`\n  "
                "  comptime T1 = __mlir_type[`vector<4 x `, __mlir_type.f32,"
                " `>`]\n    comptime T2 = __mlir_type[`!pop.array<1, `, Int,"
                " `>`]\n    comptime T3 = __mlir_type[`!kgen.pointer<`, Int,"
                " `>`]\n    comptime assert Scalar[DType.float64, ...] =="
                " Float64\n"
            ),
        )
        var out_b5_ok = run_cli_with_args(["--output-format", "json", p_b5_ok])
        assert_equal(out_b5_ok.exit_code, 0)

        var p_b5_vec_bad = join(root, "r9_b5_vec_bad.mojo")
        _write_text(
            p_b5_vec_bad,
            (
                "def main():\n    comptime T = __mlir_type[`vector<4 x `, Int,"
                " `>`]\n"
            ),
        )
        var out_b5_vec_bad = run_cli_with_args(
            ["--output-format", "json", p_b5_vec_bad]
        )
        assert_equal(out_b5_vec_bad.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_b5_vec_bad.stdout_text)

        var p_b5_sc_bad = join(root, "r9_b5_sc_bad.mojo")
        _write_text(
            p_b5_sc_bad,
            (
                "def main():\n    comptime T = __mlir_type[`!kgen.scalar<`,"
                " Int, `>`]\n"
            ),
        )
        var out_b5_sc_bad = run_cli_with_args(
            ["--output-format", "json", p_b5_sc_bad]
        )
        assert_equal(out_b5_sc_bad.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_b5_sc_bad.stdout_text)

        var p_b5_ell_bad = join(root, "r9_b5_ell_bad.mojo")
        _write_text(
            p_b5_ell_bad,
            "def main():\n    comptime T = Scalar[DType.float64, ..., ...]\n",
        )
        var out_b5_ell_bad = run_cli_with_args(
            ["--output-format", "json", p_b5_ell_bad]
        )
        assert_equal(out_b5_ell_bad.exit_code, 1)
        assert_true(
            '"code":"param-pos-after-ellipsis"' in out_b5_ell_bad.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_r10_mojoc_if_return_lit_call_where_for_and_mlir() raises:
    var root = "build/test_tmp_drv_r10_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var inc_dir = join(root, "inc")
        makedirs(inc_dir, exist_ok=True)

        # 1. Bugs 1 & 3: .mojoc lit.fn hlcf.comptime.if + lit.return & nested lit.call
        var pkg_dir = join(root, "r10_nested_pkg")
        makedirs(pkg_dir, exist_ok=True)
        _write_text(
            join(pkg_dir, "__init__.mojo"),
            (
                "def ct_else_rt[dt: DType](x: Int) -> Int:\n"
                "    comptime if dt.is_floating_point():\n"
                "        return x\n"
                "    else:\n"
                '        comptime assert False, "else branch fail"\n'
                "        return 0\n"
                "def ct_helper[k: Int]() -> Int:\n"
                '    comptime assert k > 0, "helper k"\n'
                "    return k\n"
                "def ct_caller[k: Int](x: Int) -> Int:\n"
                "    return ct_helper[k]() + x\n"
            ),
        )
        var pkg_mojoc = join(inc_dir, "r10_nested_pkg.mojoc")
        _ = run("pixi run mojo precompile " + pkg_dir + " -o " + pkg_mojoc)

        var p_b1_pos = join(root, "r10_b1_pos.mojo")
        _write_text(
            p_b1_pos,
            (
                "from r10_nested_pkg import ct_else_rt, ct_caller\n"
                "def main():\n"
                "    var a = ct_else_rt[DType.float64](5)\n"
                "    var b = ct_caller[2](5)\n"
                "    _ = a\n"
                "    _ = b\n"
            ),
        )
        var out_b1_pos = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b1_pos]
        )
        assert_equal(out_b1_pos.exit_code, 0)

        var p_b1_neg = join(root, "r10_b1_neg.mojo")
        _write_text(
            p_b1_neg,
            (
                "from r10_nested_pkg import ct_else_rt\n"
                "def main():\n"
                "    var a = ct_else_rt[DType.int32](5)\n"
                "    _ = a\n"
            ),
        )
        var out_b1_neg = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b1_neg]
        )
        assert_equal(out_b1_neg.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_b1_neg.stdout_text)
        assert_true("else branch fail" in out_b1_neg.stdout_text)

        var p_b3_neg = join(root, "r10_b3_neg.mojo")
        _write_text(
            p_b3_neg,
            (
                "from r10_nested_pkg import ct_caller\n"
                "def main():\n"
                "    var b = ct_caller[-1](5)\n"
                "    _ = b\n"
            ),
        )
        var out_b3_neg = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_b3_neg]
        )
        assert_equal(out_b3_neg.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_b3_neg.stdout_text)
        assert_true("helper k" in out_b3_neg.stdout_text)

        # 2. Bug 2: Concrete UInt, Scalar[DType.float64], FloatLiteral.is_nan(), and runtime-inferred std.math.cos/exp
        var p_b2_ok = join(root, "r10_b2_ok.mojo")
        _write_text(
            p_b2_ok,
            (
                "from std.math import cos, exp\n"
                "def req_u[N: UInt]() where N > 0: pass\n"
                "def req_nan[x: FloatLiteral]() where x.is_nan(): pass\n"
                "def main():\n"
                "    req_u[UInt(5)]()\n"
                "    req_nan[FloatLiteral.nan]()\n"
                "    _ = cos(1.0)\n"
                "    _ = exp(Float32(1.0))\n"
            ),
        )
        var out_b2_ok = run_cli_with_args(["--output-format", "json", p_b2_ok])
        assert_equal(out_b2_ok.exit_code, 0)

        var p_b2_uint0 = join(root, "r10_b2_uint0.mojo")
        _write_text(
            p_b2_uint0,
            (
                "def req_u[N: UInt]() where N > 0: pass\n"
                "def main():\n"
                "    req_u[UInt(0)]()\n"
            ),
        )
        var out_b2_uint0 = run_cli_with_args(
            ["--output-format", "json", p_b2_uint0]
        )
        assert_equal(out_b2_uint0.exit_code, 1)
        assert_true('"code":"where-violated"' in out_b2_uint0.stdout_text)

        var p_b2_sf64 = join(root, "r10_b2_sf64.mojo")
        _write_text(
            p_b2_sf64,
            (
                "def req_s[x: Scalar[DType.float64]]() where x == x: pass\ndef"
                " main():\n    req_s[Scalar[DType.float64](0.0) /"
                " Scalar[DType.float64](0.0)]()\n"
            ),
        )
        var out_b2_sf64 = run_cli_with_args(
            ["--output-format", "json", p_b2_sf64]
        )
        assert_equal(out_b2_sf64.exit_code, 1)
        assert_true('"code":"where-inconclusive"' in out_b2_sf64.stdout_text)

        var p_b2_isnan = join(root, "r10_b2_isnan.mojo")
        _write_text(
            p_b2_isnan,
            (
                "def req_n[x: FloatLiteral]() where x.is_nan(): pass\n"
                "def main():\n"
                "    req_n[1.0]()\n"
            ),
        )
        var out_b2_isnan = run_cli_with_args(
            ["--output-format", "json", p_b2_isnan]
        )
        assert_equal(out_b2_isnan.exit_code, 1)
        assert_true('"code":"where-violated"' in out_b2_isnan.stdout_text)

        # 3. Bug 4: comptime for arity mismatch, scalar unpack, List[Int]([1, 2])
        var p_b4_arity = join(root, "r10_b4_arity.mojo")
        _write_text(
            p_b4_arity,
            (
                "def main():\n    comptime for x, y, z in [(1, 2)]:\n       "
                " pass\n"
            ),
        )
        var out_b4_arity = run_cli_with_args(
            ["--output-format", "json", p_b4_arity]
        )
        assert_equal(out_b4_arity.exit_code, 1)
        assert_true(
            '"code":"comptime-unpack-arity"' in out_b4_arity.stdout_text
        )

        var p_b4_scalar = join(root, "r10_b4_scalar.mojo")
        _write_text(
            p_b4_scalar,
            "def main():\n    comptime for x, y in [1, 2]:\n        pass\n",
        )
        var out_b4_scalar = run_cli_with_args(
            ["--output-format", "json", p_b4_scalar]
        )
        assert_equal(out_b4_scalar.exit_code, 1)
        assert_true(
            '"code":"comptime-unpack-type"' in out_b4_scalar.stdout_text
        )

        var p_b4_list = join(root, "r10_b4_list.mojo")
        _write_text(
            p_b4_list,
            (
                "def main():\n"
                "    comptime for x in List[Int]([1, 2]):\n"
                "        comptime assert x == 99\n"
            ),
        )
        var out_b4_list = run_cli_with_args(
            ["--output-format", "json", p_b4_list]
        )
        assert_equal(out_b4_list.exit_code, 1)
        assert_true(
            '"code":"comptime-assert-failed"' in out_b4_list.stdout_text
        )

        # 4. Bug 5: MutAnyOrigin in !lit.ref, comptime N in !kgen.pointer, Scalar[...][]
        var p_b5_ok = join(root, "r10_b5_ok.mojo")
        _write_text(
            p_b5_ok,
            (
                "comptime T = Int\ndef f(x: __mlir_type[`!kgen.pointer<`, T,"
                " `>`]): pass\ndef main():\n    comptime R ="
                " __mlir_type[`!lit.ref<`, Int, `, `, MutAnyOrigin, `>`]\n"
            ),
        )
        var out_b5_ok = run_cli_with_args(["--output-format", "json", p_b5_ok])
        assert_equal(out_b5_ok.exit_code, 0)

        var p_b5_ptr = join(root, "r10_b5_ptr.mojo")
        _write_text(
            p_b5_ptr,
            (
                "comptime N = 42\n"
                "def f(x: __mlir_type[`!kgen.pointer<`, N, `>`]): pass\n"
            ),
        )
        var out_b5_ptr = run_cli_with_args(
            ["--output-format", "json", p_b5_ptr]
        )
        assert_equal(out_b5_ptr.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_b5_ptr.stdout_text)

        var p_b5_scalar = join(root, "r10_b5_scalar.mojo")
        _write_text(
            p_b5_scalar,
            "def main():\n    comptime T = Scalar[DType.float64, ...][]\n",
        )
        var out_b5_scalar = run_cli_with_args(
            ["--output-format", "json", p_b5_scalar]
        )
        assert_equal(out_b5_scalar.exit_code, 1)
        assert_true('"code":"invalid-param-args"' in out_b5_scalar.stdout_text)
    finally:
        _rm_rf(root)


def test_driver_r11_dag30_origins_nested_cross_mojoc_wildcards_and_uint_default() raises:
    var root = "build/test_tmp_drv_r11_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var inc_dir = join(root, "inc")
        makedirs(inc_dir, exist_ok=True)

        # 1. Bug 1: Forward & reverse DAG30 and cycle detection
        var dag_fwd = String("comptime L0 = 1\n")
        for i in range(1, 31):
            dag_fwd += (
                "comptime L"
                + String(i)
                + " = L"
                + String(i - 1)
                + " + L"
                + String(i - 1)
                + "\n"
            )
        dag_fwd += "def main():\n    comptime assert L30 == 1073741824\n"
        var p_dag_fwd = join(root, "r11_dag30_fwd.mojo")
        _write_text(p_dag_fwd, dag_fwd)
        var out_dag_fwd = run_cli_with_args(
            ["--output-format", "json", p_dag_fwd]
        )
        assert_equal(out_dag_fwd.exit_code, 0)

        var dag_rev = String("")
        var ri = 30
        while ri >= 1:
            dag_rev += (
                "comptime L"
                + String(ri)
                + " = L"
                + String(ri - 1)
                + " + L"
                + String(ri - 1)
                + "\n"
            )
            ri -= 1
        dag_rev += (
            "comptime L0 = 1\ndef main():\n    comptime assert L30 =="
            " 1073741824\n"
        )
        var p_dag_rev = join(root, "r11_dag30_rev.mojo")
        _write_text(p_dag_rev, dag_rev)
        var out_dag_rev = run_cli_with_args(
            ["--output-format", "json", p_dag_rev]
        )
        assert_equal(out_dag_rev.exit_code, 0)

        var p_cyc = join(root, "r11_cyc.mojo")
        _write_text(
            p_cyc,
            "comptime CycA = CycB\ncomptime CycB = CycA\ndef main(): pass\n",
        )
        var out_cyc = run_cli_with_args(["--output-format", "json", p_cyc])
        assert_equal(out_cyc.exit_code, 1)

        # 2. Bug 2: MutOrigin/Origin[mut=...]/MutAnyOrigin/alias in !lit.ref vs spoofed & !kgen.pointer<mut_o>
        var p_orig_ok = join(root, "r11_orig_ok.mojo")
        _write_text(
            p_orig_ok,
            (
                "comptime MyMut = MutOrigin\n"
                "def f_body[mut_o: MutOrigin]():\n"
                "    comptime T = __mlir_type[`!lit.ref<`, Int, `, `, mut_o,"
                " `>`]\n"
                "def f_sig[mut_o: MutOrigin](x: __mlir_type[`!lit.ref<`, Int,"
                " `, `, mut_o, `>`]): pass\n"
                "def f_mut_t[o: Origin[mut=True]](x: __mlir_type[`!lit.ref<`,"
                " Int, `, `, o, `>`]): pass\n"
                "def f_mut_f[o: Origin[mut=False]](x: __mlir_type[`!lit.ref<`,"
                " Int, `, `, o, `>`]): pass\n"
                "def f_alias[o: MyMut](x: __mlir_type[`!lit.ref<`, Int, `, `,"
                " o, `>`]): pass\n"
                "def main():\n"
                "    comptime R = __mlir_type[`!lit.ref<`, Int, `, `,"
                " MutAnyOrigin, `>`]\n"
            ),
        )
        var out_orig_ok = run_cli_with_args(
            ["--output-format", "json", p_orig_ok]
        )
        assert_equal(out_orig_ok.exit_code, 0)

        var p_orig_spoof = join(root, "r11_orig_spoof.mojo")
        _write_text(
            p_orig_spoof,
            (
                "struct MutOrigin:\n    pass\n"
                "def f[mut_o: MutOrigin]():\n"
                "    comptime T = __mlir_type[`!lit.ref<`, Int, `, `, mut_o,"
                " `>`]\n"
            ),
        )
        var out_orig_spoof = run_cli_with_args(
            ["--output-format", "json", p_orig_spoof]
        )
        assert_equal(out_orig_spoof.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_orig_spoof.stdout_text)

        var p_orig_ptr_bad = join(root, "r11_orig_ptr_bad.mojo")
        _write_text(
            p_orig_ptr_bad,
            (
                "def f[mut_o: MutOrigin]():\n"
                "    comptime T = __mlir_type[`!kgen.pointer<`, mut_o, `>`]\n"
            ),
        )
        var out_orig_ptr_bad = run_cli_with_args(
            ["--output-format", "json", p_orig_ptr_bad]
        )
        assert_equal(out_orig_ptr_bad.exit_code, 1)
        assert_true(
            '"code":"invalid-mlir-type"' in out_orig_ptr_bad.stdout_text
        )

        # 3. Bug 5: Computed IntLiteral aliases in !kgen.pointer & vector vs valid stdlib forms
        var p_b5_bad1 = join(root, "r11_b5_ptr_40_2.mojo")
        _write_text(
            p_b5_bad1,
            (
                "comptime N = 40 + 2\n"
                "def f(x: __mlir_type[`!kgen.pointer<`, N, `>`]): pass\n"
            ),
        )
        var out_b5_bad1 = run_cli_with_args(
            ["--output-format", "json", p_b5_bad1]
        )
        assert_equal(out_b5_bad1.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_b5_bad1.stdout_text)

        var p_b5_bad2 = join(root, "r11_b5_vec_2_2.mojo")
        _write_text(
            p_b5_bad2,
            (
                "comptime N = 2 + 2\n"
                "def f(x: __mlir_type[`vector<`, N, ` x f32>`]): pass\n"
            ),
        )
        var out_b5_bad2 = run_cli_with_args(
            ["--output-format", "json", p_b5_bad2]
        )
        assert_equal(out_b5_bad2.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_b5_bad2.stdout_text)

        var p_b5_bad3 = join(root, "r11_b5_chain.mojo")
        _write_text(
            p_b5_bad3,
            (
                "comptime A = 40 + 2\ncomptime B = A\n"
                "def f(x: __mlir_type[`!kgen.pointer<`, B, `>`]): pass\n"
            ),
        )
        var out_b5_bad3 = run_cli_with_args(
            ["--output-format", "json", p_b5_bad3]
        )
        assert_equal(out_b5_bad3.exit_code, 1)
        assert_true('"code":"invalid-mlir-type"' in out_b5_bad3.stdout_text)

        # 4. Reviewer r10 Major #1, Bug 3, Reviewer r10 Minor #2: Nested & cross-package .mojoc lit.call
        var pkg1 = join(root, "r11_adv_pkg1")
        var pkg2 = join(root, "r11_adv_pkg2")
        makedirs(pkg1, exist_ok=True)
        makedirs(pkg2, exist_ok=True)
        _write_text(
            join(pkg1, "__init__.mojo"),
            (
                "def ct_helper[k: Int]() -> Int:\n"
                '    comptime assert k > 0, "helper k"\n'
                "    return k\n"
                "def ct_bool_helper[b: Bool]() -> Int:\n"
                '    comptime assert b, "helper bool"\n'
                "    return 1\n"
                "def ct_caller_plus1[k: Int](x: Int) -> Int:\n"
                "    return ct_helper[k + 1]() + x\n"
                "def ct_sub1[k: Int](x: Int) -> Int:\n"
                "    return ct_helper[k - 1]() + x\n"
                "def ct_neg_k[k: Int](x: Int) -> Int:\n"
                "    return ct_helper[-k]() + x\n"
                "def ct_dt_caller[dt: DType](x: Int) -> Int:\n"
                "    return ct_bool_helper[dt.is_floating_point()]() + x\n"
                "def ct_c_leaf[z: Int]() -> Int:\n"
                '    comptime assert z > 10, "leaf z"\n'
                "    return z\n"
                "def ct_b_mid[y: Int]() -> Int:\n"
                "    return ct_c_leaf[y * 2]()\n"
                "def ct_a_top[x: Int]() -> Int:\n"
                "    return ct_b_mid[x + 1]()\n"
                "def ct_caller_expr[k: Int](x: Int) -> Int:\n"
                "    return ct_helper[k - 5]() + x\n"
                "def ct_noparam_bad() -> Int:\n"
                '    comptime assert False, "noparam fail"\n'
                "    return 1\n"
                "def ct_calls_noparam[k: Int]() -> Int:\n"
                "    return ct_noparam_bad() + k\n"
            ),
        )
        var pkg1_mojoc = join(inc_dir, "r11_adv_pkg1.mojoc")
        _ = run("pixi run mojo precompile " + pkg1 + " -o " + pkg1_mojoc)

        _write_text(
            join(pkg2, "__init__.mojo"),
            (
                "from r11_adv_pkg1 import ct_helper\n"
                "def cross_caller[k: Int]() -> Int:\n"
                "    return ct_helper[k]()\n"
            ),
        )
        var pkg2_mojoc = join(inc_dir, "r11_adv_pkg2.mojoc")
        _ = run(
            "pixi run mojo precompile -I "
            + inc_dir
            + " "
            + pkg2
            + " -o "
            + pkg2_mojoc
        )

        var mojoc_neg_srcs: List[String] = [
            (
                "from r11_adv_pkg1 import ct_caller_plus1\ndef main(): _ ="
                " ct_caller_plus1[-2](5)\n"
            ),
            "from r11_adv_pkg1 import ct_sub1\ndef main(): _ = ct_sub1[1](5)\n",
            (
                "from r11_adv_pkg1 import ct_neg_k\ndef main(): _ ="
                " ct_neg_k[1](5)\n"
            ),
            (
                "from r11_adv_pkg1 import ct_dt_caller\ndef main(): _ ="
                " ct_dt_caller[DType.int32](5)\n"
            ),
            (
                "from r11_adv_pkg1 import ct_a_top\ndef main(): _ ="
                " ct_a_top[3]()\n"
            ),
            (
                "from r11_adv_pkg1 import ct_caller_expr\ndef main(): _ ="
                " ct_caller_expr[2](5)\n"
            ),
            (
                "from r11_adv_pkg1 import ct_calls_noparam\ndef main(): _ ="
                " ct_calls_noparam[1]()\n"
            ),
            (
                "from r11_adv_pkg1 import ct_noparam_bad\ndef main(): _ ="
                " ct_noparam_bad()\n"
            ),
            (
                "from r11_adv_pkg2 import cross_caller\ndef main(): _ ="
                " cross_caller[-1]()\n"
            ),
        ]
        for i in range(len(mojoc_neg_srcs)):
            var fp = join(root, "r11_mojoc_neg_" + String(i) + ".mojo")
            _write_text(fp, mojoc_neg_srcs[i])
            var out_mn = run_cli_with_args(
                ["-I", inc_dir, "--output-format", "json", fp]
            )
            assert_equal(out_mn.exit_code, 1)
            assert_true('"code":"comptime-assert-failed"' in out_mn.stdout_text)

        var p_mojoc_pos = join(root, "r11_mojoc_pos.mojo")
        _write_text(
            p_mojoc_pos,
            (
                "from r11_adv_pkg1 import ct_caller_plus1, ct_dt_caller,"
                " ct_a_top\n"
                "from r11_adv_pkg2 import cross_caller\n"
                "def main():\n"
                "    _ = ct_caller_plus1[0](5)\n"
                "    _ = ct_dt_caller[DType.float64](5)\n"
                "    _ = ct_a_top[5]()\n"
                "    _ = cross_caller[2]()\n"
            ),
        )
        var out_mp = run_cli_with_args(
            ["-I", inc_dir, "--output-format", "json", p_mojoc_pos]
        )
        assert_equal(out_mp.exit_code, 0)

        # 5. Bug 4: comptime for wildcard _ arity
        var p_b4_wild = join(root, "r11_b4_wild.mojo")
        _write_text(
            p_b4_wild,
            "def main():\n    comptime for _, _ in [(1, 2, 3)]: pass\n",
        )
        var out_b4_wild = run_cli_with_args(
            ["--output-format", "json", p_b4_wild]
        )
        assert_equal(out_b4_wild.exit_code, 1)
        assert_true('"code":"comptime-unpack-arity"' in out_b4_wild.stdout_text)

        # 6. Bug 6: Defaulted UInt(0) in where M > 0
        var p_b6_bad1 = join(root, "r11_b6_bad1.mojo")
        _write_text(
            p_b6_bad1,
            (
                "def f[N: Int, M: UInt = UInt(0)]() where M > 0: pass\n"
                "def main(): f[1]()\n"
            ),
        )
        var out_b6_bad1 = run_cli_with_args(
            ["--output-format", "json", p_b6_bad1]
        )
        assert_equal(out_b6_bad1.exit_code, 1)
        assert_true('"code":"where-violated"' in out_b6_bad1.stdout_text)

        var p_b6_bad2 = join(root, "r11_b6_bad2.mojo")
        _write_text(
            p_b6_bad2,
            "def g[M: UInt = UInt(0)]() where M > 0: pass\ndef main(): g()\n",
        )
        var out_b6_bad2 = run_cli_with_args(
            ["--output-format", "json", p_b6_bad2]
        )
        assert_equal(out_b6_bad2.exit_code, 1)
        assert_true('"code":"where-violated"' in out_b6_bad2.stdout_text)

        var p_b6_ok = join(root, "r11_b6_ok.mojo")
        _write_text(
            p_b6_ok,
            "def g[M: UInt = UInt(5)]() where M > 0: pass\ndef main(): g()\n",
        )
        var out_b6_ok = run_cli_with_args(["--output-format", "json", p_b6_ok])
        assert_equal(out_b6_ok.exit_code, 0)

        # 7. Caveat #2: User-defined struct List shadowing
        var p_list_sh = join(root, "r11_list_sh.mojo")
        _write_text(
            p_list_sh,
            (
                "struct List[T: AnyType]:\n    pass\ndef main():\n    comptime"
                " for x in List[Int]():\n        pass\n"
            ),
        )
        var out_list_sh = run_cli_with_args(
            ["--output-format", "json", p_list_sh]
        )
        assert_equal(out_list_sh.exit_code, 0)
    finally:
        _rm_rf(root)


def test_driver_r12_nested_tuples_struct_methods_origins_and_where_if() raises:
    var root = join(".mo-check-test-tmp", "driver_r12_regressions")
    var src_inc = join(root, "src_inc")
    var mojoc_inc = join(root, "mojoc_inc")
    _rm_rf(root)
    makedirs(src_inc, exist_ok=True)
    makedirs(mojoc_inc, exist_ok=True)
    try:
        # 1. Bug 1: Nested tuple destructuring + empty List[Tuple[...]]()
        var p_b1_ok = join(root, "r12_b1_ok.mojo")
        _write_text(
            p_b1_ok,
            (
                "comptime MX, (MY, MZ) = (1, (2, 3))\n"
                "def main():\n"
                "    comptime for x, (y, z) in [(1, (2, 3))]:\n"
                "        comptime assert x + y + z == 6\n"
                "    comptime for (a, b), c in [((4, 5), 6)]:\n"
                "        comptime assert a + b + c == 15\n"
                "    comptime for p, (_, q) in List[Tuple[Int, Tuple[Int,"
                " Int]]]([(7, (8, 9))]):\n"
                "        comptime assert p + q == 16\n"
                "    comptime for _ in List[Int]():\n"
                "        pass\n"
                "    comptime assert MX == 1 and MY == 2 and MZ == 3\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b1_ok]).exit_code,
            0,
        )

        var b1_arity_srcs: List[String] = [
            (
                "def main():\n    comptime for _, _ in List[Tuple[Int, Int,"
                " Int]]():\n        pass\n"
            ),
            (
                "def main():\n    comptime for x, y in List[Tuple[Int, Int,"
                " Int]]():\n        pass\n"
            ),
            (
                "def main():\n    comptime for x, (y, z) in List[Tuple[Int,"
                " Tuple[Int, Int, Int]]]():\n        pass\n"
            ),
            "def main():\n    comptime x, y, z = (1, 2)\n",
        ]
        for i in range(len(b1_arity_srcs)):
            var fp = join(root, "r12_b1_arity_" + String(i) + ".mojo")
            _write_text(fp, b1_arity_srcs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true('"code":"comptime-unpack-arity"' in out.stdout_text)

        var p_b1_type = join(root, "r12_b1_type.mojo")
        _write_text(p_b1_type, "def main():\n    comptime x, y = 1\n")
        var out_b1_type = run_cli_with_args(
            ["--output-format", "json", p_b1_type]
        )
        assert_equal(out_b1_type.exit_code, 1)
        assert_true('"code":"comptime-unpack-type"' in out_b1_type.stdout_text)

        # 2. Bug 2: Parameterized struct static/bound methods (.mojo + .mojoc)
        var box_pkg = join(src_inc, "r12_box_pkg")
        makedirs(box_pkg, exist_ok=True)
        _write_text(
            join(box_pkg, "__init__.mojo"),
            (
                "struct BoxS[A: Int](Copyable, Deinitable):\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "    @staticmethod\n"
                "    def m_eq_count[B: Int]():\n"
                "        comptime assert Self.A > 0\n"
                "        comptime assert B > 0\n"
                "    @staticmethod\n"
                "    def m_lt_count[B: Int]():\n"
                "        comptime assert Self.A > 10\n"
                "    @staticmethod\n"
                "    def m_where_eq[B: Int]() where Self.A > 0 and B > 0:\n"
                "        pass\n"
                "    @staticmethod\n"
                "    def m_noparam_assert():\n"
                "        comptime assert Self.A > 100\n"
                "    def m_inst(self):\n"
                "        comptime assert Self.A > 0\n"
                "struct MathBox[N: Int]:\n"
                "    @staticmethod\n"
                "    def val() -> Int:\n"
                "        return Self.N * 2\n"
            ),
        )
        var box_mojoc = join(mojoc_inc, "r12_box_pkg.mojoc")
        _ = run("pixi run mojo precompile " + box_pkg + " -o " + box_mojoc)

        var b2_assert_negs: List[String] = [
            (
                "from r12_box_pkg import BoxS\ndef main():\n   "
                " BoxS[0].m_eq_count[1]()\n"
            ),
            (
                "from r12_box_pkg import BoxS\ndef main():\n   "
                " BoxS[1].m_eq_count[0]()\n"
            ),
            (
                "from r12_box_pkg import BoxS\ndef main():\n   "
                " BoxS[5].m_lt_count[1]()\n"
            ),
            (
                "from r12_box_pkg import BoxS\ndef main():\n   "
                " BoxS[5].m_noparam_assert()\n"
            ),
            (
                "import r12_box_pkg\ndef main():\n   "
                " r12_box_pkg.BoxS[0].m_eq_count[1]()\n"
            ),
            (
                "import r12_box_pkg\ncomptime MyBox = r12_box_pkg.BoxS[0]\ndef"
                " main():\n    MyBox.m_eq_count[1]()\n"
            ),
        ]
        for i in range(len(b2_assert_negs)):
            var fp = join(root, "r12_b2_neg_" + String(i) + ".mojo")
            _write_text(fp, b2_assert_negs[i])
            var out_src = run_cli_with_args(
                ["-I", src_inc, "--output-format", "json", fp]
            )
            assert_equal(out_src.exit_code, 1)
            assert_true(
                '"code":"comptime-assert-failed"' in out_src.stdout_text
            )
            var out_mc = run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", fp]
            )
            assert_equal(out_mc.exit_code, 1)
            assert_true('"code":"comptime-assert-failed"' in out_mc.stdout_text)

        var p_b2_math = join(root, "r12_b2_math_neg.mojo")
        _write_text(
            p_b2_math,
            (
                "from r12_box_pkg import MathBox\ncomptime V ="
                " MathBox[5].val()\ndef main():\n    comptime assert V == 999\n"
            ),
        )
        var out_math = run_cli_with_args(
            ["-I", src_inc, "--output-format", "json", p_b2_math]
        )
        assert_equal(out_math.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_math.stdout_text)

        var p_b2_where = join(root, "r12_b2_where.mojo")
        _write_text(
            p_b2_where,
            (
                "from r12_box_pkg import BoxS\ndef main():\n   "
                " BoxS[0].m_where_eq[1]()\n"
            ),
        )
        var out_ws = run_cli_with_args(
            ["-I", src_inc, "--output-format", "json", p_b2_where]
        )
        assert_equal(out_ws.exit_code, 1)
        assert_true('"code":"where-violated"' in out_ws.stdout_text)
        var out_wm = run_cli_with_args(
            ["-I", mojoc_inc, "--output-format", "json", p_b2_where]
        )
        assert_equal(out_wm.exit_code, 1)
        assert_true('"code":"where-violated"' in out_wm.stdout_text)

        var p_b2_inst = join(root, "r12_b2_inst.mojo")
        _write_text(
            p_b2_inst,
            (
                "from r12_box_pkg import BoxS\ndef main():\n   "
                " BoxS[0]().m_inst()\n"
            ),
        )
        var out_inst = run_cli_with_args(
            ["-I", src_inc, "--output-format", "json", p_b2_inst]
        )
        assert_equal(out_inst.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_inst.stdout_text)

        var p_b2_ok = join(root, "r12_b2_ok.mojo")
        _write_text(
            p_b2_ok,
            (
                "from r12_box_pkg import BoxS, MathBox\n"
                "comptime V = MathBox[5].val()\n"
                "def main():\n"
                "    BoxS[1].m_eq_count[1]()\n"
                "    BoxS[11].m_lt_count[1]()\n"
                "    BoxS[1].m_where_eq[1]()\n"
                "    BoxS[101].m_noparam_assert()\n"
                "    BoxS[1]().m_inst()\n"
                "    comptime assert V == 10\n"
            ),
        )
        var p_b2_ok_mc = join(root, "r12_b2_ok_mc.mojo")
        _write_text(
            p_b2_ok_mc,
            (
                "from r12_box_pkg import BoxS\n"
                "def main():\n"
                "    BoxS[1].m_eq_count[1]()\n"
                "    BoxS[11].m_lt_count[1]()\n"
                "    BoxS[1].m_where_eq[1]()\n"
                "    BoxS[101].m_noparam_assert()\n"
                "    BoxS[1]().m_inst()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(
                ["-I", src_inc, "--output-format", "json", p_b2_ok]
            ).exit_code,
            0,
        )
        assert_equal(
            run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", p_b2_ok_mc]
            ).exit_code,
            0,
        )

        # 3. Bug 3: MutOrigin type vs origin param in !lit.ref
        var b3_bad_srcs: List[String] = [
            (
                "def f(x: __mlir_type['!lit.ref<', Int, ', ', MutOrigin, '>']):"
                " pass\n"
            ),
            (
                "comptime MyMut = MutOrigin\ndef f(x: __mlir_type['!lit.ref<',"
                " Int, ', ', MyMut, '>']): pass\n"
            ),
            (
                "def f(x: __mlir_type['!lit.ref<', Int, ', ', Origin[mut=True],"
                " '>']): pass\n"
            ),
        ]
        for i in range(len(b3_bad_srcs)):
            var fp = join(root, "r12_b3_bad_" + String(i) + ".mojo")
            _write_text(fp, b3_bad_srcs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true('"code":"invalid-mlir-type"' in out.stdout_text)

        var p_b3_ok = join(root, "r12_b3_ok.mojo")
        _write_text(
            p_b3_ok,
            (
                "comptime MyMut = MutOrigin\n"
                "def f1[mut_o: MutOrigin](x: __mlir_type['!lit.ref<', Int,"
                " ', ', mut_o, '>']): pass\n"
                "def f2[o: Origin[mut=False]](x: __mlir_type['!lit.ref<', Int,"
                " ', ', o, '>']): pass\n"
                "def f3[o: MyMut](x: __mlir_type['!lit.ref<', Int, ', ', o,"
                " '>']): pass\n"
                "def f4(x: __mlir_type['!lit.ref<', Int, ', ', MutAnyOrigin,"
                " '>']): pass\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b3_ok]).exit_code,
            0,
        )

        # 4. Bug 4: Parametric comptime if refuted where-violated
        var p_b4_neg = join(root, "r12_b4_neg.mojo")
        _write_text(
            p_b4_neg,
            (
                "def need_pos[K: Int]() where K > 0: pass\n"
                "def f[n: Int]():\n"
                "    comptime if n > 0:\n"
                "        pass\n"
                "    else:\n"
                "        need_pos[n]()\n"
            ),
        )
        var out_4n = run_cli_with_args(["--output-format", "json", p_b4_neg])
        assert_equal(out_4n.exit_code, 1)
        assert_true('"code":"where-violated"' in out_4n.stdout_text)

        var p_b4_pos = join(root, "r12_b4_pos.mojo")
        _write_text(
            p_b4_pos,
            (
                "def need_pos[K: Int]() where K > 0: pass\n"
                "def f[n: Int]():\n"
                "    comptime if n > 0:\n"
                "        need_pos[n]()\n"
                "def main():\n"
                "    f[1]()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b4_pos]).exit_code,
            0,
        )
    finally:
        _rm_rf(root)


def test_driver_r13_defaulted_struct_params_instances_origin_sub_alias_and_field_rt() raises:
    var root = "build/test_tmp_drv_r13_all"
    _rm_rf(root)
    var src_inc = join(root, "src_inc")
    var mojoc_inc = join(root, "mojoc_inc")
    makedirs(src_inc, exist_ok=True)
    makedirs(mojoc_inc, exist_ok=True)
    try:
        var def_pkg = join(src_inc, "r13_def_pkg")
        makedirs(def_pkg, exist_ok=True)
        _write_text(
            join(def_pkg, "__init__.mojo"),
            (
                "struct DefBox[A: Int = 0](ImplicitlyCopyable):\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "    @staticmethod\n"
                "    def m[B: Int]():\n"
                "        comptime assert Self.A > 0\n"
                "    def m_inst(self):\n"
                "        comptime assert Self.A > 0\n"
                "struct DefBox2[A: Int, B: Int = 0](ImplicitlyCopyable):\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "    @staticmethod\n"
                "    def m():\n"
                "        comptime assert Self.B > 0\n"
                "    def m_inst(self):\n"
                "        comptime assert Self.B > 0\n"
            ),
        )
        var def_mojoc = join(mojoc_inc, "r13_def_pkg.mojoc")
        _ = run("pixi run mojo precompile " + def_pkg + " -o " + def_mojoc)

        # 1. Bugs A & B (.mojo + .mojoc)
        var ab_negs: List[String] = [
            "from r13_def_pkg import DefBox\ndef main():\n    DefBox.m[1]()\n",
            (
                "from r13_def_pkg import DefBox\ndef main():\n   "
                " DefBox().m_inst()\n"
            ),
            (
                "from r13_def_pkg import DefBox2\ndef main():\n   "
                " DefBox2[1].m()\n"
            ),
            (
                "from r13_def_pkg import DefBox\ndef main():\n    comptime b ="
                " DefBox[0]()\n    b.m_inst()\n"
            ),
            (
                "from r13_def_pkg import DefBox\ndef main():\n    var b:"
                " DefBox[0] = DefBox[0]()\n    b.m_inst()\n"
            ),
            (
                "from r13_def_pkg import DefBox\ndef main():\n    var b: DefBox"
                " = DefBox()\n    b.m_inst()\n"
            ),
            (
                "import r13_def_pkg\ndef main():\n    comptime b ="
                " r13_def_pkg.DefBox[0]()\n    b.m_inst()\n"
            ),
        ]
        for i in range(len(ab_negs)):
            var fp = join(root, "r13_ab_neg_" + String(i) + ".mojo")
            _write_text(fp, ab_negs[i])
            var out_src = run_cli_with_args(
                ["-I", src_inc, "--output-format", "json", fp]
            )
            assert_equal(out_src.exit_code, 1)
            assert_true(
                '"code":"comptime-assert-failed"' in out_src.stdout_text
            )
            var out_mc = run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", fp]
            )
            assert_equal(out_mc.exit_code, 1)
            assert_true('"code":"comptime-assert-failed"' in out_mc.stdout_text)

        var p_ab_pos = join(root, "r13_ab_pos.mojo")
        _write_text(
            p_ab_pos,
            (
                "from r13_def_pkg import DefBox, DefBox2\n"
                "def main():\n"
                "    DefBox[1].m[1]()\n"
                "    DefBox[1]().m_inst()\n"
                "    DefBox2[1, 1].m()\n"
                "    var b: DefBox[1] = DefBox[1]()\n"
                "    b.m_inst()\n"
                "    comptime b2 = DefBox[1]()\n"
                "    b2.m_inst()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(
                ["-I", src_inc, "--output-format", "json", p_ab_pos]
            ).exit_code,
            0,
        )
        assert_equal(
            run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", p_ab_pos]
            ).exit_code,
            0,
        )

        # 2. Bug C: Subscripted / chained / unsubscripted Origin type aliases in !lit.ref
        var c_negs: List[String] = [
            (
                "comptime MyOrig = Origin[mut=True]\ndef f(x:"
                " __mlir_type['!lit.ref<', __mlir_type.index, ', ', MyOrig,"
                " '>']):\n    pass\n"
            ),
            (
                "comptime MyOrig = Origin[mut=False]\ndef f(x:"
                " __mlir_type['!lit.ref<', __mlir_type.index, ', ', MyOrig,"
                " '>']):\n    pass\n"
            ),
            (
                "comptime MyOrig = Origin[mut=True]\ncomptime MyOrig2 ="
                " MyOrig\ndef f(x: __mlir_type['!lit.ref<', __mlir_type.index,"
                " ', ', MyOrig2, '>']):\n    pass\n"
            ),
            (
                "comptime MyOrig = Origin\ndef f(x: __mlir_type['!lit.ref<',"
                " __mlir_type.index, ', ', MyOrig, '>']):\n    pass\n"
            ),
            (
                "comptime MyOrig = Origin[mut=True]\ndef main():\n    comptime"
                " T = __mlir_type['!lit.ref<', __mlir_type.index, ', ',"
                " MyOrig, '>']\n"
            ),
        ]
        for i in range(len(c_negs)):
            var fp = join(root, "r13_c_neg_" + String(i) + ".mojo")
            _write_text(fp, c_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true('"code":"invalid-mlir-type"' in out.stdout_text)

        var p_c_pos = join(root, "r13_c_pos.mojo")
        _write_text(
            p_c_pos,
            (
                "comptime MyOrig = Origin[mut=True]\n"
                "comptime MyVal = MutAnyOrigin\n"
                "def f1[o: MyOrig](x: __mlir_type['!lit.ref<',"
                " __mlir_type.index, ', ', o, '>']):\n"
                "    pass\n"
                "def f2[o: Origin[mut=True]](x: __mlir_type['!lit.ref<',"
                " __mlir_type.index, ', ', o, '>']):\n"
                "    pass\n"
                "def f3(x: __mlir_type['!lit.ref<', __mlir_type.index, ', ',"
                " MyVal, '>']):\n"
                "    pass\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_c_pos]).exit_code,
            0,
        )

        # 3. Tightening: p.x in comptime & module-scope wildcard destructuring
        var p_px_neg = join(root, "r13_px_neg.mojo")
        _write_text(
            p_px_neg,
            (
                "struct PairX(ImplicitlyCopyable):\n"
                "    var x: Int\n"
                "    def __init__(out self, x: Int):\n"
                "        self.x = x\n"
                "def bad(p: PairX):\n"
                "    comptime V = p.x\n"
            ),
        )
        var out_px = run_cli_with_args(["--output-format", "json", p_px_neg])
        assert_equal(out_px.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_px.stdout_text
        )

        var p_mw_neg = join(root, "r13_mw_neg.mojo")
        _write_text(p_mw_neg, "comptime _, _ = (1, 2, 3)\ndef main(): pass\n")
        var out_mw = run_cli_with_args(["--output-format", "json", p_mw_neg])
        assert_equal(out_mw.exit_code, 1)
        assert_true('"code":"comptime-unpack-arity"' in out_mw.stdout_text)
    finally:
        _rm_rf(root)


def test_driver_r14_implicitly_copyable_comptime_scope_and_nested_field_provenance() raises:
    var root = "build/test_tmp_drv_r14_all"
    _rm_rf(root)
    var src_inc = join(root, "src_inc")
    var mojoc_inc = join(root, "mojoc_inc")
    makedirs(src_inc, exist_ok=True)
    makedirs(mojoc_inc, exist_ok=True)
    try:
        var pkg_dir = join(src_inc, "r14_pkg")
        makedirs(pkg_dir, exist_ok=True)
        _write_text(
            join(pkg_dir, "__init__.mojo"),
            (
                "struct InnerB[A: Int](ImplicitlyCopyable):\n"
                "    var x: Int\n"
                "    comptime K = 42\n"
                "    def __init__(out self):\n"
                "        self.x = 1\n"
                "    def m_inst(self):\n"
                "        comptime assert Self.A > 0\n"
                "struct OuterB(ImplicitlyCopyable):\n"
                "    var inner: InnerB[0]\n"
                "    def __init__(out self):\n"
                "        self.inner = InnerB[0]()\n"
                "struct OuterGen[A: Int](ImplicitlyCopyable):\n"
                "    var inner: InnerB[Self.A]\n"
                "    def __init__(out self):\n"
                "        self.inner = InnerB[Self.A]()\n"
            ),
        )
        var pkg_mojoc = join(mojoc_inc, "r14_pkg.mojoc")
        _ = run("pixi run mojo precompile " + pkg_dir + " -o " + pkg_mojoc)

        # 1. Bug 1: ImplicitlyCopyable (incl. stdlib Int/Bool/String/SIMD & CondBox) vs NonCopy/Copyable/RegisterPassable/__enum/__union
        var p_b1_ok = join(root, "r14_b1_ok.mojo")
        _write_text(
            p_b1_ok,
            (
                "struct BoxIC(ImplicitlyCopyable):\n"
                "    def __init__(out self): pass\n"
                "struct BoxTRP(TrivialRegisterPassable):\n"
                "    var x: Int\n"
                "    def __init__(out self, x: Int): self.x = x\n"
                "struct CondBox[T: AnyType](ImplicitlyCopyable where"
                " conforms_to(T, ImplicitlyCopyable)):\n"
                "    def __init__(out self): pass\n"
                "__enum MyE:\n"
                "    case A\n"
                "__union MyU(ImplicitlyCopyable):\n"
                "    case A(Int)\n"
                "def main():\n"
                "    comptime b_ic = BoxIC()\n"
                "    comptime b_trp = BoxTRP(1)\n"
                "    comptime b_cint = CondBox[Int]()\n"
                "    comptime e = MyE.A\n"
                "    comptime u = MyU.A(1)\n"
                "    comptime s_i = Int(42)\n"
                "    comptime s_b = Bool(True)\n"
                '    comptime s_s = String("hi")\n'
                "    comptime s_simd = SIMD[DType.float32, 4](1.0)\n"
                "    var v1 = b_ic\n"
                "    var v2 = b_trp\n"
                "    var v3 = b_cint\n"
                "    var v4 = e\n"
                "    var v5 = u\n"
                "    var v6 = s_i\n"
                "    var v7 = s_b\n"
                "    var v8 = s_s\n"
                "    var v9 = s_simd\n"
                "    _ = (v1, v2, v3, v4, v5, v6, v7, v8, v9)\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b1_ok]).exit_code,
            0,
        )

        var b1_negs: List[String] = [
            (
                "struct NonCopy:\n"
                "    def __init__(out self): pass\n"
                "def main():\n"
                "    comptime b = NonCopy()\n"
                "    var x = b\n"
                "    _ = x\n"
            ),
            (
                "struct NonCopy:\n"
                "    def __init__(out self): pass\n"
                "struct CondBox[T: AnyType](ImplicitlyCopyable where"
                " conforms_to(T, ImplicitlyCopyable)):\n"
                "    def __init__(out self): pass\n"
                "def main():\n"
                "    comptime b = CondBox[NonCopy]()\n"
                "    var x = b\n"
                "    _ = x\n"
            ),
            (
                "__enum MyE(not ImplicitlyCopyable):\n"
                "    case A\n"
                "def main():\n"
                "    comptime e = MyE.A\n"
                "    var x = e\n"
                "    _ = x\n"
            ),
            (
                "__union MyU2:\n"
                "    case A(Int)\n"
                "    case B(Float64)\n"
                "def main():\n"
                "    comptime u = MyU2.A(1)\n"
                "    var x = u\n"
                "    _ = x\n"
            ),
        ]
        for i in range(len(b1_negs)):
            var fp = join(root, "r14_b1_neg_" + String(i) + ".mojo")
            _write_text(fp, b1_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        # 2. Bug 2: comptime if/match/for scope isolation
        var p_b2_ok = join(root, "r14_b2_ok.mojo")
        _write_text(
            p_b2_ok,
            (
                "struct LocalBox[A: Int](ImplicitlyCopyable):\n"
                "    def __init__(out self): pass\n"
                "    def m_inst(self): comptime assert Self.A > 0\n"
                "def main():\n"
                "    var b: LocalBox[1] = LocalBox[1]()\n"
                "    comptime if True:\n"
                "        var b: LocalBox[0] = LocalBox[0]()\n"
                "        _ = b\n"
                "    comptime for i in range(2):\n"
                "        var b: LocalBox[0] = LocalBox[0]()\n"
                "        _ = b\n"
                "    comptime match 1:\n"
                "        case 1:\n"
                "            var b: LocalBox[0] = LocalBox[0]()\n"
                "            _ = b\n"
                "    b.m_inst()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b2_ok]).exit_code,
            0,
        )

        var p_b2_neg = join(root, "r14_b2_neg.mojo")
        _write_text(
            p_b2_neg,
            (
                "struct LocalBox[A: Int](ImplicitlyCopyable):\n"
                "    def __init__(out self): pass\n"
                "    def m_inst(self): comptime assert Self.A > 0\n"
                "def main():\n"
                "    var b: LocalBox[0] = LocalBox[0]()\n"
                "    comptime if True:\n"
                "        var b = 5\n"
                "        _ = b\n"
                "    b.m_inst()\n"
            ),
        )
        var out_b2n = run_cli_with_args(["--output-format", "json", p_b2_neg])
        assert_equal(out_b2n.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_b2n.stdout_text)

        # 3. Bug 3: Nested runtime fields & chained methods across .mojo & .mojoc + List subscript .copy()
        var p_b3_mojoc_neg1 = join(root, "r14_b3_mc_neg1.mojo")
        _write_text(
            p_b3_mojoc_neg1,
            (
                "from r14_pkg import OuterB\ndef main():\n    var s: OuterB ="
                " OuterB()\n    s.inner.m_inst()\n"
            ),
        )
        var p_b3_mojoc_neg2 = join(root, "r14_b3_mc_neg2.mojo")
        _write_text(
            p_b3_mojoc_neg2,
            (
                "from r14_pkg import OuterGen\ndef main():\n    var s:"
                " OuterGen[0] = OuterGen[0]()\n    s.inner.m_inst()\n"
            ),
        )
        for fp in [p_b3_mojoc_neg1, p_b3_mojoc_neg2]:
            var out_s = run_cli_with_args(
                ["-I", src_inc, "--output-format", "json", fp]
            )
            assert_equal(out_s.exit_code, 1)
            assert_true('"code":"comptime-assert-failed"' in out_s.stdout_text)
            var out_m = run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", fp]
            )
            assert_equal(out_m.exit_code, 1)
            assert_true('"code":"comptime-assert-failed"' in out_m.stdout_text)

        var p_b3_ok = join(root, "r14_b3_ok.mojo")
        _write_text(
            p_b3_ok,
            (
                "from r14_pkg import OuterGen\n"
                "def main():\n"
                "    var s: OuterGen[1] = OuterGen[1]()\n"
                "    s.inner.m_inst()\n"
                "    var xs: List[List[Int]] = [[1, 2]]\n"
                "    _ = xs[0].copy()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(
                ["-I", src_inc, "--output-format", "json", p_b3_ok]
            ).exit_code,
            0,
        )
        assert_equal(
            run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", p_b3_ok]
            ).exit_code,
            0,
        )

        var p_b3_tup_neg = join(root, "r14_b3_tup_neg.mojo")
        _write_text(
            p_b3_tup_neg,
            (
                "from r14_pkg import InnerB\n"
                "struct OuterTup(ImplicitlyCopyable):\n"
                "    var tup: Tuple[InnerB[0], Int]\n"
                "    def __init__(out self, tup: Tuple[InnerB[0], Int]):"
                " self.tup = tup\n"
                "def main():\n"
                "    var s: OuterTup = OuterTup((InnerB[0](), 2))\n"
                "    s.tup[0].m_inst()\n"
            ),
        )
        var out_tup = run_cli_with_args(
            ["-I", mojoc_inc, "--output-format", "json", p_b3_tup_neg]
        )
        assert_equal(out_tup.exit_code, 1)
        assert_true('"code":"comptime-assert-failed"' in out_tup.stdout_text)

        var p_b3_tup_x_neg = join(root, "r14_b3_tup_x_neg.mojo")
        _write_text(
            p_b3_tup_x_neg,
            (
                "from r14_pkg import InnerB\n"
                "struct OuterTupX(ImplicitlyCopyable):\n"
                "    var tup: Tuple[InnerB[0], Int]\n"
                "    def __init__(out self, tup: Tuple[InnerB[0], Int]):"
                " self.tup = tup\n"
                "def main():\n"
                "    var s: OuterTupX = OuterTupX((InnerB[0](), 2))\n"
                "    comptime V = s.tup[0].x\n"
            ),
        )
        var out_tup_x = run_cli_with_args(
            ["-I", mojoc_inc, "--output-format", "json", p_b3_tup_x_neg]
        )
        assert_equal(out_tup_x.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_tup_x.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_r15_member_alias_tuple_mojoc_unparam_method_and_dyn_tuple_idx() raises:
    var root = "build/test_tmp_drv_r15_all"
    _rm_rf(root)
    var src_inc = join(root, "src_inc")
    var mojoc_inc = join(root, "mojoc_inc")
    makedirs(src_inc, exist_ok=True)
    makedirs(mojoc_inc, exist_ok=True)
    try:
        var pkg_dir = join(src_inc, "r15_pkg")
        makedirs(pkg_dir, exist_ok=True)
        _write_text(
            join(pkg_dir, "__init__.mojo"),
            (
                "struct NonCopy:\n"
                "    def __init__(out self): pass\n"
                "struct BoxIC(ImplicitlyCopyable):\n"
                "    def __init__(out self): pass\n"
                "struct Holder:\n"
                "    comptime B = NonCopy()\n"
                "    comptime C = BoxIC()\n"
                "struct CondBox[T: AnyType](ImplicitlyCopyable where"
                " conforms_to(T, ImplicitlyCopyable)):\n"
                "    def __init__(out self): pass\n"
                "struct InnerB[A: Int](ImplicitlyCopyable):\n"
                "    var x: Int\n"
                "    def __init__(out self, x: Int = 1): self.x = x\n"
                "    def m_inst(self): comptime assert Self.A > 0\n"
                "struct OuterB(ImplicitlyCopyable):\n"
                "    var inner: InnerB[0]\n"
                "    def __init__(out self): self.inner = InnerB[0]()\n"
                "    def m_bad(self): self.inner.m_inst()\n"
            ),
        )
        var pkg_mojoc = join(mojoc_inc, "r15_pkg.mojoc")
        _ = run("pixi run mojo precompile " + pkg_dir + " -o " + pkg_mojoc)

        # 1. Bug 1: Member aliases (local, generic, pkg.Holder.B across .mojo & .mojoc), Tuples, and .mojoc_bytecode structs
        var b1_negs: List[Tuple[String, String]] = [
            (
                (
                    "struct NonCopy:\n"
                    "    def __init__(out self): pass\n"
                    "struct Holder:\n"
                    "    comptime B = NonCopy()\n"
                    "def main():\n"
                    "    var x = Holder.B\n"
                    "    _ = x\n"
                ),
                String(""),
            ),
            (
                (
                    "struct NonCopy:\n"
                    "    def __init__(out self): pass\n"
                    "struct Holder[A: Int]:\n"
                    "    comptime B = NonCopy()\n"
                    "def main():\n"
                    "    var x = Holder[0].B\n"
                    "    _ = x\n"
                ),
                String(""),
            ),
            (
                (
                    "import r15_pkg\ndef main():\n    var x ="
                    " r15_pkg.Holder.B\n    _ = x\n"
                ),
                src_inc,
            ),
            (
                (
                    "import r15_pkg\ndef main():\n    var x ="
                    " r15_pkg.Holder.B\n    _ = x\n"
                ),
                mojoc_inc,
            ),
            (
                (
                    "from r15_pkg import Holder\ndef main():\n    var x ="
                    " Holder.B\n    _ = x\n"
                ),
                mojoc_inc,
            ),
            (
                (
                    "struct NonCopy:\n"
                    "    def __init__(out self): pass\n"
                    "def main():\n"
                    "    comptime t = (NonCopy(), 1)\n"
                    "    var x = t\n"
                    "    _ = x\n"
                ),
                String(""),
            ),
            (
                (
                    "struct NonCopy:\n"
                    "    def __init__(out self): pass\n"
                    "def main():\n"
                    "    comptime t = (NonCopy(), 1)\n"
                    "    var x, y = t\n"
                    "    _ = (x, y)\n"
                ),
                String(""),
            ),
            (
                (
                    "struct NonCopy:\n"
                    "    def __init__(out self): pass\n"
                    "def main():\n"
                    "    comptime t = ((NonCopy(), 2), 1)\n"
                    "    var x = t\n"
                    "    _ = x\n"
                ),
                String(""),
            ),
            (
                (
                    "from r15_pkg import NonCopy\ndef main():\n    comptime b ="
                    " NonCopy()\n    var x = b\n    _ = x\n"
                ),
                mojoc_inc,
            ),
            (
                (
                    "from r15_pkg import NonCopy, CondBox\ndef main():\n   "
                    " comptime b = CondBox[NonCopy]()\n    var x = b\n    _"
                    " = x\n"
                ),
                mojoc_inc,
            ),
            (
                (
                    "def main():\n    comptime l = List[Int]()\n    var x = l\n"
                    "    _ = x\n"
                ),
                String(""),
            ),
            (
                (
                    "struct NonCopy:\n"
                    "    def __init__(out self): pass\n"
                    "def main():\n"
                    "    comptime o = Optional[NonCopy]()\n"
                    "    var x = o\n"
                    "    _ = x\n"
                ),
                String(""),
            ),
        ]
        for i in range(len(b1_negs)):
            var fp = join(root, "r15_b1_neg_" + String(i) + ".mojo")
            _write_text(fp, b1_negs[i][0])
            var cmd = List[String]()
            if b1_negs[i][1] != "":
                cmd.append("-I")
                cmd.append(b1_negs[i][1])
            cmd.append("--output-format")
            cmd.append("json")
            cmd.append(fp)
            var out = run_cli_with_args(cmd)
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        var p_b1_ok = join(root, "r15_b1_ok.mojo")
        _write_text(
            p_b1_ok,
            (
                "from r15_pkg import Holder, BoxIC, CondBox\n"
                "def main():\n"
                "    var hc = Holder.C\n"
                "    comptime b1 = BoxIC()\n"
                "    comptime b2 = CondBox[Int]()\n"
                "    comptime t = (BoxIC(), 1)\n"
                "    comptime o = Optional[Int](1)\n"
                "    var x1 = b1\n"
                "    var x2 = b2\n"
                "    var xt = t\n"
                "    var xo = o\n"
                "    _ = (hc, x1, x2, xt, xo)\n"
            ),
        )
        assert_equal(
            run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", p_b1_ok]
            ).exit_code,
            0,
        )

        # 2. Bug 2: Unparameterized OuterB.m_bad() (same-file + imported .mojo package)
        var b2_hdr = (
            "struct InnerB[A: Int](ImplicitlyCopyable):\n"
            "    def __init__(out self): pass\n"
            "    def m_inst(self): comptime assert Self.A > 0\n"
            "struct OuterB(ImplicitlyCopyable):\n"
            "    var inner: InnerB[0]\n"
            "    def __init__(out self): self.inner = InnerB[0]()\n"
            "    def m_bad(self): self.inner.m_inst()\n"
        )
        var b2_negs: List[Tuple[String, String]] = [
            (
                b2_hdr
                + "def main():\n    var s: OuterB = OuterB()\n    s.m_bad()\n",
                String(""),
            ),
            (b2_hdr + "def main():\n    OuterB().m_bad()\n", String("")),
            (
                b2_hdr
                + "def bad(s: OuterB): s.m_bad()\ndef main(): bad(OuterB())\n",
                String(""),
            ),
            (
                (
                    "from r15_pkg import OuterB\ndef main():\n    var s:"
                    " OuterB = OuterB()\n    s.m_bad()\n"
                ),
                src_inc,
            ),
        ]
        for i in range(len(b2_negs)):
            var fp = join(root, "r15_b2_neg_" + String(i) + ".mojo")
            _write_text(fp, b2_negs[i][0])
            var cmd = List[String]()
            if b2_negs[i][1] != "":
                cmd.append("-I")
                cmd.append(b2_negs[i][1])
            cmd.append("--output-format")
            cmd.append("json")
            cmd.append(fp)
            var out = run_cli_with_args(cmd)
            assert_equal(out.exit_code, 1)
            assert_true('"code":"comptime-assert-failed"' in out.stdout_text)

        # 3. Bug 3: Dynamic index into runtime Tuple field (s.tup[i].x, comptime assert s.tup[i].x == 1, s.tup[i].m_inst())
        var b3_hdr = (
            "from r15_pkg import InnerB\nstruct"
            " HolderTup(ImplicitlyCopyable):\n    var tup: Tuple[InnerB[1],"
            " InnerB[1]]\n    def __init__(out self): self.tup = (InnerB[1](1),"
            " InnerB[1](2))\n"
        )
        var b3_negs: List[String] = [
            (
                b3_hdr
                + "def main():\n    var s: HolderTup = HolderTup()\n    var i:"
                " Int = 0\n    comptime V = s.tup[i].x\n"
            ),
            (
                b3_hdr
                + "def main():\n    var s: HolderTup = HolderTup()\n    var i:"
                " Int = 0\n    comptime assert s.tup[i].x == 1\n"
            ),
            (
                b3_hdr
                + "def main():\n    var s: HolderTup = HolderTup()\n    var i:"
                " Int = 0\n    s.tup[i].m_inst()\n"
            ),
        ]
        for i in range(len(b3_negs)):
            var fp = join(root, "r15_b3_neg_" + String(i) + ".mojo")
            _write_text(fp, b3_negs[i])
            var out = run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", fp]
            )
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_b3_ok = join(root, "r15_b3_ok.mojo")
        _write_text(
            p_b3_ok,
            (
                b3_hdr
                + "def main():\n    var s: HolderTup = HolderTup()\n   "
                " s.tup[0].m_inst()\n    _ = s.tup[0].x\n"
            ),
        )
        assert_equal(
            run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", p_b3_ok]
            ).exit_code,
            0,
        )
    finally:
        _rm_rf(root)


def test_driver_r16_implicit_deinit_order_comptime_cf_tuples_materialization_and_shadowing() raises:
    var root = "build/test_tmp_drv_r16_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    var mojoc_inc = join(root, "mojoc_inc")
    try:
        makedirs(mojoc_inc, exist_ok=True)
        var pkg_dir = join(root, "r16_pkg")
        makedirs(pkg_dir, exist_ok=True)
        _write_text(
            join(pkg_dir, "__init__.mojo"),
            (
                "struct MNorm(Movable):\n    def __init__(out self):"
                " pass\nstruct MLin(not Deinitable):\n    def __init__(out"
                " self): pass\n__enum MEnum:\n    case A\n__union MUnion:\n   "
                " case A(Int)\nstruct MCondCopy[T: AnyType](Copyable where"
                " conforms_to(T, Copyable)):\n    def __init__(out self):"
                " pass\nstruct MNonCopy:\n    var x: Int\n    def __init__(out"
                " self): self.x = 1\nstruct MHolder:\n    comptime B ="
                " MNonCopy()\n    comptime T = (MNonCopy(), 1)\n"
            ),
        )
        var pkg_mojoc = join(mojoc_inc, "r16_pkg.mojoc")
        _ = run("pixi run mojo precompile " + pkg_dir + " -o " + pkg_mojoc)

        # 1. Bug 1 & Reviewer r15 Finding 1: order-independent AnyType/Deinitable (NO prior touch!) + Dict.clear + CondCopy[Lin] + .mojoc
        var b1_pos: List[String] = [
            (
                "struct Plain:\n    def __init__(out self): pass\ndef"
                " req_deinit[T: AnyType]() where conforms_to(T, Deinitable):"
                " pass\ndef req_any[T: AnyType]() where conforms_to(T,"
                " AnyType): pass\ndef main():\n    req_deinit[Plain]()\n   "
                " req_any[Plain]()\n"
            ),
            (
                "struct Plain(Movable):\n"
                "    var x: Int\n"
                "    def __init__(out self): self.x = 0\n"
                "struct HolderDict:\n"
                "    var d: Dict[Int, Plain]\n"
                "    def __init__(out self): self.d = Dict[Int, Plain]()\n"
                "    def clear_it(mut self): self.d.clear()\n"
                "def main():\n"
                "    var h = HolderDict()\n"
                "    h.clear_it()\n"
            ),
            (
                "struct Lin(not Deinitable):\n    def __init__(out self):"
                " pass\nstruct CondCopy[T: AnyType](Copyable where"
                " conforms_to(T, Copyable)):\n    def __init__(out self):"
                " pass\ndef req_deinit[T: AnyType]() where conforms_to(T,"
                " Deinitable): pass\ndef req_any[T: AnyType]() where"
                " conforms_to(T, AnyType): pass\ndef main():\n    var c ="
                " CondCopy[Lin]()\n    _ = c\n    req_deinit[CondCopy[Lin]]()\n"
                "    req_any[CondCopy[Lin]]()\n    req_any[Lin]()\n"
            ),
            (
                "from r16_pkg import MNorm, MLin, MEnum, MUnion, MCondCopy\ndef"
                " main():\n    var d = Dict[Int, MNorm]()\n    d.clear()\n   "
                " req_deinit[MNorm]()\n    req_any[MNorm]()\n   "
                " req_deinit[MEnum]()\n    req_deinit[MUnion]()\n   "
                " req_deinit[MCondCopy[MLin]]()\n    req_any[MLin]()\ndef"
                " req_deinit[T: AnyType]() where conforms_to(T, Deinitable):"
                " pass\ndef req_any[T: AnyType]() where conforms_to(T,"
                " AnyType): pass\n"
            ),
        ]
        for i in range(len(b1_pos)):
            var fp = join(root, "r16_b1_pos_" + String(i) + ".mojo")
            _write_text(fp, b1_pos[i])
            assert_equal(
                run_cli_with_args(
                    ["-I", mojoc_inc, "--output-format", "json", fp]
                ).exit_code,
                0,
            )

        var b1_neg = join(root, "r16_b1_mlin_neg.mojo")
        _write_text(
            b1_neg,
            (
                "from r16_pkg import MLin\ndef req_deinit[T: AnyType]() where"
                " conforms_to(T, Deinitable): pass\ndef main():\n   "
                " req_deinit[MLin]()\n"
            ),
        )
        var out_b1n = run_cli_with_args(
            ["-I", mojoc_inc, "--output-format", "json", b1_neg]
        )
        assert_equal(out_b1n.exit_code, 1)
        assert_true('"code":"where-violated"' in out_b1n.stdout_text)

        # 2. Bugs 2 & 3: comptime if/guard/match runtime rejection & dynamic Tuple indexing with List[Tuple[...]] & ParameterList
        var b23_negs: List[String] = [
            (
                "struct Inner:\n    var x: Int\n    def __init__(out self, x:"
                " Int): self.x = x\nstruct Holder:\n    var tup: Tuple[Inner,"
                " Int]\n    def __init__(out self): self.tup = (Inner(1),"
                " 2)\ndef f(s: Holder, i: Int):\n    comptime if s.tup[i].x =="
                " 1:\n        pass\n"
            ),
            (
                "struct Inner:\n    var x: Int\n    def __init__(out self, x:"
                " Int): self.x = x\nstruct Holder:\n    var tup: Tuple[Inner,"
                " Int]\n    def __init__(out self): self.tup = (Inner(1),"
                " 2)\ndef f(s: Holder):\n    comptime if s.tup[0].x == 1:\n    "
                "    pass\n"
            ),
            (
                "struct Inner:\n    var x: Int\n    def __init__(out self, x:"
                " Int): self.x = x\nstruct Holder:\n    var tup: Tuple[Inner,"
                " Int]\n    def __init__(out self): self.tup = (Inner(1),"
                " 2)\ndef f(s: Holder, i: Int):\n    comptime __guard"
                " s.tup[i].x == 1 else:\n        return\n"
            ),
            (
                "struct Inner:\n    var x: Int\n    def __init__(out self, x:"
                " Int): self.x = x\nstruct Holder:\n    var tup: Tuple[Inner,"
                " Int]\n    def __init__(out self): self.tup = (Inner(1),"
                " 2)\ndef f(s: Holder, i: Int):\n    comptime match"
                " s.tup[i].x:\n        case 1:\n            pass\n        case"
                " _:\n            pass\n"
            ),
            (
                "def main():\n    comptime t = Tuple(1, 2)\n    var i: Int ="
                " 0\n    var x = t[i]\n    _ = x\n"
            ),
            (
                "def main():\n    var xs = List[Tuple[Int, Int]]()\n   "
                " xs.append((1, 2))\n    var i: Int = 0\n    var x = xs[0][i]\n"
                "    _ = x\n"
            ),
            (
                "def main():\n    var xs = [(1, 2), (3, 4)]\n    var i: Int ="
                " 0\n    var x = xs[0][i]\n    _ = x\n"
            ),
        ]
        for i in range(len(b23_negs)):
            var fp = join(root, "r16_b23_neg_" + String(i) + ".mojo")
            _write_text(fp, b23_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var b3_pos = join(root, "r16_b3_pos.mojo")
        _write_text(
            b3_pos,
            (
                "from std.builtin.variadics import ParameterList\n"
                "def f[N: Int]():\n    comptime if N > 0:\n        pass\n"
                "def main():\n"
                "    f[1]()\n"
                "    comptime ps = ParameterList.of[1, 2]()\n"
                "    var i: Int = 0\n"
                "    var p = ps[i]\n"
                "    _ = p\n"
                "    var arr = [1, 2]\n"
                "    var a = arr[i]\n"
                "    _ = a\n"
                "    var xs = List[Tuple[Int, Int]]()\n"
                "    xs.append((1, 2))\n"
                "    var e = xs[i][0]\n"
                "    _ = e\n"
                "    var ll: List[List[Int]] = [[1, 2]]\n"
                "    var c = ll[i].copy()\n"
                "    _ = c\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", b3_pos]).exit_code,
            0,
        )

        # 3. Bug 4 & Bug 5 across .mojo and .mojoc
        var b4_mojoc_negs: List[String] = [
            (
                "from r16_pkg import MHolder\ndef main():\n    var x ="
                " MHolder.T[0]\n    _ = x\n"
            ),
            (
                "from r16_pkg import MHolder, MNonCopy\ndef take(x: MNonCopy):"
                " pass\ndef main():\n    take(MHolder.B)\n"
            ),
            (
                "from r16_pkg import MNonCopy\ndef make() -> MNonCopy:\n   "
                " comptime b = MNonCopy()\n    return b\ndef main(): pass\n"
            ),
        ]
        for i in range(len(b4_mojoc_negs)):
            var fp = join(root, "r16_b4_mc_neg_" + String(i) + ".mojo")
            _write_text(fp, b4_mojoc_negs[i])
            var out = run_cli_with_args(
                ["-I", mojoc_inc, "--output-format", "json", fp]
            )
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        var b5_neg = join(root, "r16_b5_neg.mojo")
        _write_text(
            b5_neg,
            (
                "def main():\n"
                "    comptime b = 0\n"
                "    if True:\n"
                "        var b = 5\n"
                "        _ = b\n"
                "        comptime assert b == 0\n"
            ),
        )
        var out_b5n = run_cli_with_args(["--output-format", "json", b5_neg])
        assert_equal(out_b5n.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_b5n.stdout_text
        )

        var b5_neg_field = join(root, "r16_b5_neg_field.mojo")
        _write_text(
            b5_neg_field,
            (
                "struct LocalBox[A: Int](ImplicitlyCopyable):\n"
                "    var v: Int\n"
                "    def __init__(out self, v: Int): self.v = v\n"
                "def main():\n"
                "    comptime b = LocalBox[0](10)\n"
                "    comptime if True:\n"
                "        var b: LocalBox[1] = LocalBox[1](20)\n"
                "        _ = b\n"
                "        comptime assert b.v == 10\n"
            ),
        )
        var out_b5nf = run_cli_with_args(
            ["--output-format", "json", b5_neg_field]
        )
        assert_equal(out_b5nf.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_b5nf.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_r17_shortcircuit_elif_alias_copy_mat_subexpr_and_rt_shadowing() raises:
    var root = "build/test_tmp_drv_r17_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Bug A: short-circuit and/or + untaken elif runtime-var checks
        var a_negs: List[String] = [
            (
                "def main():\n    var i: Int = 0\n    comptime if False and i"
                " == 0:\n        pass\n"
            ),
            (
                "def main():\n    var i: Int = 0\n    comptime if True or i =="
                " 0:\n        pass\n"
            ),
            (
                "def main():\n    var i: Int = 0\n    comptime assert True or i"
                " == 0\n"
            ),
            (
                "def rt(i: Int) -> Bool:\n    return i == 0\ndef main():\n   "
                " var i: Int = 0\n    comptime if False and rt(i):\n       "
                " pass\n"
            ),
            (
                "def main():\n    var i: Int = 0\n    comptime if True:\n      "
                "  pass\n    elif i == 0:\n        pass\n"
            ),
        ]
        for i in range(len(a_negs)):
            var fp = join(root, "r17_a_neg_" + String(i) + ".mojo")
            _write_text(fp, a_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_a_ok = join(root, "r17_a_ok.mojo")
        _write_text(
            p_a_ok,
            (
                "def f[N: Int]():\n"
                "    comptime if N == 0 or 1 // N > 0:\n"
                "        pass\n"
                "    comptime if N == 0:\n"
                "        pass\n"
                "    elif 1 // N > 0:\n"
                "        pass\n"
                "def main():\n"
                "    f[0]()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_a_ok]).exit_code,
            0,
        )

        # 2. Bug B: var t2 = t and var t2 = (t) alias copy propagation
        var b_negs: List[String] = [
            (
                "def main():\n    var t = (1, 2)\n    var t2 = t\n    var i:"
                " Int = 0\n    var x = t2[i]\n    _ = x\n"
            ),
            (
                "def main():\n    var t = (1, 2)\n    var t2 = (t)\n    var i:"
                " Int = 0\n    var x = t2[i]\n    _ = x\n"
            ),
        ]
        for i in range(len(b_negs)):
            var fp = join(root, "r17_b_neg_" + String(i) + ".mojo")
            _write_text(fp, b_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        # 3. Bug C + Minor Finding 1: [b], take([b]), b if c else NonCopy(), t[1] + 1
        var c_negs: List[String] = [
            (
                "struct NonCopy(Movable):\n    def __init__(out self):"
                " pass\ndef main():\n    comptime b = NonCopy()\n    var xs ="
                " [b]\n    _ = xs\n"
            ),
            (
                "struct NonCopy(Movable):\n    def __init__(out self):"
                " pass\ndef take(xs: List[NonCopy]): pass\ndef main():\n   "
                " comptime b = NonCopy()\n    take([b])\n"
            ),
            (
                "struct NonCopy(Movable):\n    def __init__(out self):"
                " pass\ndef main():\n    comptime b = NonCopy()\n    var c ="
                " True\n    var x = b if c else NonCopy()\n    _ = x\n"
            ),
            (
                "struct NonCopy(Movable):\n    def __init__(out self):"
                " pass\ndef make(c: Bool) -> NonCopy:\n    comptime b ="
                " NonCopy()\n    return b if c else NonCopy()\ndef main():"
                " pass\n"
            ),
            (
                "struct NonCopy(Movable):\n    def __init__(out self):"
                " pass\ndef main():\n    comptime t = (NonCopy(), 1)\n    var x"
                " = t[1] + 1\n    _ = x\n"
            ),
        ]
        for i in range(len(c_negs)):
            var fp = join(root, "r17_c_neg_" + String(i) + ".mojo")
            _write_text(fp, c_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        var p_c_ok = join(root, "r17_c_ok.mojo")
        _write_text(
            p_c_ok,
            (
                "struct NonCopy(Movable):\n"
                "    def __init__(out self): pass\n"
                "def main():\n"
                "    comptime t = (NonCopy(), 1)\n"
                "    var x = comptime(t[1]) + 1\n"
                "    _ = x\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_c_ok]).exit_code,
            0,
        )

        # 4. Bug D: runtime for, with, if case, match, except shadowing + post-scope restoration
        var d_negs: List[String] = [
            (
                "def main():\n    comptime k = 0\n    for k in range(2):\n     "
                "   _ = k\n        comptime assert k == 0\n"
            ),
            (
                "struct Ctx:\n    def __init__(out self): pass\n    def"
                " __enter__(self) -> Int: return 1\n    def __exit__(self):"
                " pass\ndef main():\n    comptime x = 0\n    with Ctx() as x:\n"
                "        _ = x\n        comptime assert x == 0\n"
            ),
            (
                "def main():\n    comptime x = 0\n    var opt ="
                " Optional[Int](5)\n    if case .Some(x) = opt:\n        _ ="
                " x\n        comptime assert x == 0\n"
            ),
            (
                "def main():\n    comptime x = 0\n    var v: Int = 5\n    match"
                " v:\n        case x:\n            _ = x\n            comptime"
                " assert x == 0\n"
            ),
            (
                "def may_raise() raises: pass\ndef main():\n    comptime e ="
                " True\n    try:\n        may_raise()\n    except e:\n       "
                " comptime if e:\n            pass\n"
            ),
        ]
        for i in range(len(d_negs)):
            var fp = join(root, "r17_d_neg_" + String(i) + ".mojo")
            _write_text(fp, d_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_d_ok = join(root, "r17_d_ok.mojo")
        _write_text(
            p_d_ok,
            (
                "__enum Color:\n"
                "    case Red\n"
                "    case Blue\n"
                "struct Ctx:\n"
                "    def __init__(out self): pass\n"
                "    def __enter__(self) -> Int: return 1\n"
                "    def __exit__(self): pass\n"
                "def may_raise() raises: pass\n"
                "def main():\n"
                "    comptime x = 0\n"
                "    for x in range(2): _ = x\n"
                "    comptime assert x == 0\n"
                "    with Ctx() as x: _ = x\n"
                "    comptime assert x == 0\n"
                "    var opt = Optional[Int](5)\n"
                "    if case .Some(x) = opt: _ = x\n"
                "    comptime assert x == 0\n"
                "    var v: Int = 5\n"
                "    match v:\n"
                "        case x: _ = x\n"
                "    comptime assert x == 0\n"
                "    try:\n"
                "        may_raise()\n"
                "    except x:\n"
                "        _ = x\n"
                "    comptime assert x == 0\n"
                "    comptime Red = 0\n"
                "    var c = Color.Red\n"
                "    match c:\n"
                "        case Color.Red:\n"
                "            comptime assert Red == 0\n"
                "        case _:\n"
                "            pass\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_d_ok]).exit_code,
            0,
        )
    finally:
        _rm_rf(root)


def test_driver_r18_materialization_subexprs_ternary_dead_branch_and_where_rt() raises:
    var root = "build/test_tmp_drv_r18_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Bug 1 + reviewer_r17 Minor: dict_lit, set_init_lit, slice_lit, subscript sub_s, call subexprs
        var b1_negs: List[String] = [
            (
                "struct NonImplic(Copyable, Movable):\n    var x: Int\n    def"
                " __init__(out self): self.x = 1\ndef main():\n    comptime b ="
                ' NonImplic()\n    var d = {"k": b}\n    _ = d\n'
            ),
            (
                "struct NonImplic(Copyable, Movable):\n    var x: Int\n    def"
                " __init__(out self): self.x = 1\ndef main():\n    comptime b ="
                " NonImplic()\n    var d = {1: b}\n    _ = d\n"
            ),
            (
                "struct NonImplicHash(Copyable, Movable, Hashable,"
                " Equatable):\n    var x: Int\n    def __init__(out self):"
                " self.x = 1\n    def __eq__(self, other: Self) -> Bool: return"
                " self.x == other.x\n    def __hash__(self, mut hasher:"
                " Some[Hasher]): hasher.update(self.x)\ndef main():\n   "
                " comptime b = NonImplicHash()\n    var d = {b: 1}\n    _ = d\n"
            ),
            (
                "struct NonImplicHash(Copyable, Movable, Hashable,"
                " Equatable):\n    var x: Int\n    def __init__(out self):"
                " self.x = 1\n    def __eq__(self, other: Self) -> Bool: return"
                " self.x == other.x\n    def __hash__(self, mut hasher:"
                " Some[Hasher]): hasher.update(self.x)\ndef main():\n   "
                " comptime b = NonImplicHash()\n    var s = {b}\n    _ = s\n"
            ),
            (
                "struct NonCopy(Movable):\n    var x: Int\n    def __init__(out"
                " self): self.x = 1\n    def __index__(self) -> Int: return"
                " self.x\ndef main():\n    comptime t = (1, NonCopy())\n    var"
                " xs = [1, 2, 3]\n    var ys = xs[t[1]:2]\n    _ = ys\n"
            ),
            (
                "struct NonCopy(Movable):\n    var x: Int\n    def __init__(out"
                " self): self.x = 1\n    def __index__(self) -> Int: return"
                " self.x\ndef main():\n    comptime t = (1, NonCopy())\n    var"
                " xs = [1, 2, 3]\n    var v = xs[t[1]]\n    _ = v\n"
            ),
            (
                "struct NonCopy(Movable):\n    var x: Int\n    def __init__(out"
                " self): self.x = 1\n    def get(self) -> Int: return"
                " self.x\ndef take_ret(v: NonCopy) -> Int: return v.x\ndef"
                " main():\n    comptime b = NonCopy()\n    var ys ="
                " [take_ret(b)]\n    _ = ys\n"
            ),
            (
                "struct NonCopy(Movable):\n    var x: Int\n    def __init__(out"
                " self): self.x = 1\n    def get(self) -> Int: return"
                " self.x\ndef main():\n    comptime b = NonCopy()\n    var ys ="
                " [b.get()]\n    _ = ys\n"
            ),
        ]
        for i in range(len(b1_negs)):
            var fp = join(root, "r18_b1_neg_" + String(i) + ".mojo")
            _write_text(fp, b1_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        var p_b1_ok = join(root, "r18_b1_ok.mojo")
        _write_text(
            p_b1_ok,
            (
                "struct NonCopy(Movable):\n"
                "    var x: Int\n"
                "    def __init__(out self): self.x = 1\n"
                "struct Box[v: NonCopy]:\n"
                "    def __init__(out self): pass\n"
                "def foo[v: NonCopy]() -> Int: return 1\n"
                "def main():\n"
                "    comptime b = NonCopy()\n"
                "    var ys = [Box[b]()]\n"
                "    var zs = [foo[b]()]\n"
                "    var ws = [comptime(b.x)]\n"
                "    _ = (ys, zs, ws)\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b1_ok]).exit_code,
            0,
        )

        # 2. Bug 2: short-circuited ternary if_else dead branch runtime variable scan
        var b2_negs: List[String] = [
            (
                "def main():\n    var i: Int = 0\n    comptime if (False if"
                " True else i == 0):\n        pass\n"
            ),
            (
                "def main():\n    var i: Int = 0\n    comptime assert (True if"
                " True else i == 0)\n"
            ),
            (
                "def main():\n    var i: Int = 0\n    comptime if (i == 0 if"
                " False else True):\n        pass\n"
            ),
            (
                "def f[N: Int](i: Int):\n    comptime if (False if N == 0 else"
                " i == 0):\n        pass\ndef main():\n    pass\n"
            ),
        ]
        for i in range(len(b2_negs)):
            var fp = join(root, "r18_b2_neg_" + String(i) + ".mojo")
            _write_text(fp, b2_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_b2_ok = join(root, "r18_b2_ok.mojo")
        _write_text(
            p_b2_ok,
            (
                "def f[N: Int]():\n"
                "    comptime if (True if N == 0 else (1 // N > 0)):\n"
                "        pass\n"
                "def main():\n"
                "    f[0]()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b2_ok]).exit_code,
            0,
        )

        # 3. Bug 3: function where clauses rejecting runtime parameters (instantiated & uninstantiated)
        var b3_negs: List[String] = [
            (
                "def f[N: Int](i: Int) where i == 0:\n    pass\ndef main():\n  "
                "  f[1](0)\n"
            ),
            (
                "def f[N: Int](i: Int) where False and i == 0:\n    pass\ndef"
                " main():\n    f[1](0)\n"
            ),
            (
                "def f[N: Int](i: Int) where i == 0:\n    pass\ndef main():\n  "
                "  pass\n"
            ),
            (
                "def f[N: Int](i: Int) where False and i == 0:\n    pass\ndef"
                " main():\n    pass\n"
            ),
            (
                "comptime i = 0\ndef f[N: Int](i: Int) where i == 0:\n   "
                " pass\ndef main():\n    f[1](0)\n"
            ),
        ]
        for i in range(len(b3_negs)):
            var fp = join(root, "r18_b3_neg_" + String(i) + ".mojo")
            _write_text(fp, b3_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_b3_ok = join(root, "r18_b3_ok.mojo")
        _write_text(
            p_b3_ok,
            (
                "def f[N: Int]() where N == 0 or (1 == 1 and 1 // N > 0):\n"
                "    pass\n"
                "def g[N: Int](i: Int) where type_of(i) == Int:\n"
                "    pass\n"
                "def main():\n"
                "    f[0]()\n"
                "    g[1](0)\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b3_ok]).exit_code,
            0,
        )
    finally:
        _rm_rf(root)


def test_driver_r19_challenger_r18_and_parity_gaps() raises:
    var root = "build/test_tmp_drv_r19_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Bug 1: Nested comptime declarations where-clause runtime checks
        var b1_negs: List[String] = [
            (
                "def outer(i: Int):\n    comptime X[N: Int] where i == 0 ="
                " N\ndef main(): pass\n"
            ),
            (
                "def main():\n    var i: Int = 0\n    comptime X[N: Int] where"
                " i == 0 = N\n"
            ),
            (
                "def outer(i: Int):\n    comptime X where i == 0 = 1\ndef"
                " main(): pass\n"
            ),
        ]
        for i in range(len(b1_negs)):
            var fp = join(root, "r19_b1_neg_" + String(i) + ".mojo")
            _write_text(fp, b1_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_b1_ok = join(root, "r19_b1_ok.mojo")
        _write_text(
            p_b1_ok,
            (
                "struct S:\n    comptime K = 1\n    var x: Int\n    def"
                " __init__(out self): self.x = 0\ndef outer(N: Int):\n   "
                " comptime X[N: Int] where N == 0 = N\ndef main():\n    var s:"
                " S = S()\n    comptime X[N: Int] where s.K == 1 = N\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b1_ok]).exit_code,
            0,
        )

        # 2. Bug 2: Comprehensions in materialization, comptime CF, and where
        var mat_hdr = (
            "from std.hash import Hasher\nstruct NonImplic(Copyable,"
            " Movable):\n    var x: Int\n    def __init__(out self): self.x ="
            " 1\nstruct NonImplicHash(Copyable, Movable, Hashable,"
            " Equatable):\n    var x: Int\n    def __init__(out self): self.x ="
            " 1\n    def __eq__(self, other: Self) -> Bool: return self.x =="
            " other.x\n    def __hash__[H: Hasher](self, mut hasher: H):"
            " self.x.__hash__(hasher)\n"
        )
        var b2_mat_negs: List[String] = [
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    var xs = [b for _"
            " in range(1)]\n    _ = xs\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    var xs ="
            " [b.copy() for _ in range(1)]\n    _ = xs\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    var d = {k: b for"
            " k in range(1)}\n    _ = d\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplicHash()\n    var s = {b"
            " for _ in range(1)}\n    _ = s\n",
        ]
        for i in range(len(b2_mat_negs)):
            var fp = join(root, "r19_b2_mat_neg_" + String(i) + ".mojo")
            _write_text(fp, b2_mat_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        var b2_ct_negs: List[String] = [
            (
                "def main():\n    comptime if [x for x in range(1)][0] == 0:\n "
                "       pass\n"
            ),
            (
                "def main():\n    comptime if (True if True else [x for x in"
                " range(1)][0] == 0):\n        pass\n"
            ),
            (
                "def f[N: Int]() where [x for x in range(1)][0] == 0:\n   "
                " pass\ndef main(): pass\n"
            ),
        ]
        for i in range(len(b2_ct_negs)):
            var fp = join(root, "r19_b2_ct_neg_" + String(i) + ".mojo")
            _write_text(fp, b2_ct_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_b2_ok = join(root, "r19_b2_ok.mojo")
        _write_text(
            p_b2_ok,
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    var xs1 = [b.x"
            " for _ in range(1)]\n    var xs2 = [b for b in range(1)]\n    _"
            " = (xs1, xs2)\n",
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b2_ok]).exit_code,
            0,
        )

        # 3. Bug 3: external_call runtime-arg materialization & 14-deep nested container
        var b3_negs: List[String] = [
            (
                "from std.ffi import external_call\nstruct NonCopy(Movable):\n "
                "   var x: Int\n    def __init__(out self): self.x = 1\ndef"
                " main():\n    comptime b = NonCopy()\n    var x ="
                ' external_call["foo", Int](b)\n    _ = x\n'
            ),
            (
                "struct NonCopy(Movable):\n    var x: Int\n    def __init__(out"
                " self): self.x = 1\ndef main():\n    comptime b = NonCopy()\n "
                "   var z = [[[[[[[[[[[[[[b]]]]]]]]]]]]]]\n    _ = z\n"
            ),
        ]
        for i in range(len(b3_negs)):
            var fp = join(root, "r19_b3_neg_" + String(i) + ".mojo")
            _write_text(fp, b3_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        # 4. Parity gaps (a)-(e)
        var p_a_ok = join(root, "r19_a_ok.mojo")
        _write_text(
            p_a_ok,
            (
                "struct S:\n    var x: Int\n    def __init__(out self, x: Int):"
                " self.x = x\n    @staticmethod\n    def ok() -> Bool: return"
                " True\ndef main():\n    var s: S = S(1)\n    comptime if False"
                " and s.ok():\n        pass\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_a_ok]).exit_code, 0
        )

        var p_a_bad = join(root, "r19_a_bad.mojo")
        _write_text(
            p_a_bad,
            (
                "struct S:\n    var x: Int\n    def __init__(out self, x: Int):"
                " self.x = x\n    @staticmethod\n    def ok(i: Int) -> Bool:"
                " return True\ndef main():\n    var i: Int = 0\n    var s: S ="
                " S(1)\n    comptime if False and s.ok(i):\n        pass\n"
            ),
        )
        var out_a_bad = run_cli_with_args(["--output-format", "json", p_a_bad])
        assert_equal(out_a_bad.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_a_bad.stdout_text
        )

        var p_b_bad = join(root, "r19_b_bad.mojo")
        _write_text(
            p_b_bad,
            (
                "def main():\n    var i: Int = 0\n    comptime match 1:\n      "
                "  case 1:\n            pass\n        case 2 if i == 0:\n      "
                "      pass\n"
            ),
        )
        var out_b_bad = run_cli_with_args(["--output-format", "json", p_b_bad])
        assert_equal(out_b_bad.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_b_bad.stdout_text
        )

        var p_b_ok = join(root, "r19_b_ok.mojo")
        _write_text(
            p_b_ok,
            (
                "def f[N: Int]():\n    comptime match 1:\n        case 1:\n    "
                "        pass\n        case 2 if 1 // N > 0:\n           "
                " pass\ndef main():\n    f[0]()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b_ok]).exit_code, 0
        )

        var p_c_bad = join(root, "r19_c_bad.mojo")
        _write_text(
            p_c_bad,
            (
                "def main():\n    comptime k = 0\n    var opt ="
                " Optional[Int](1)\n    __guard case .Some(k) = opt else:\n    "
                "    return\n    comptime assert k == 0\n"
            ),
        )
        var out_c_bad = run_cli_with_args(["--output-format", "json", p_c_bad])
        assert_equal(out_c_bad.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_c_bad.stdout_text
        )

        var p_d_bad = join(root, "r19_d_bad.mojo")
        _write_text(
            p_d_bad,
            (
                "struct NonIC(Copyable, Movable):\n    var x: Int\n    def"
                " __init__(out self, x: Int): self.x = x\n    def __iadd__(mut"
                " self, other: Self): self.x += other.x\ndef main():\n   "
                " comptime t = (1, NonIC(2))\n    var y = NonIC(1)\n    y +="
                " t[1]\n"
            ),
        )
        var out_d_bad = run_cli_with_args(["--output-format", "json", p_d_bad])
        assert_equal(out_d_bad.exit_code, 1)
        assert_true(
            '"code":"comptime-non-implicitly-copyable"' in out_d_bad.stdout_text
        )

        var e_negs: List[String] = [
            (
                "def main():\n    var t = (1, 2)\n    var t2 = t^\n    var i:"
                " Int = 0\n    _ = t2[i]\n"
            ),
            (
                "def main():\n    var c: Bool = True\n    var t = (1, 2)\n   "
                " var t2 = t if c else (3, 4)\n    var i: Int = 0\n    _ ="
                " t2[i]\n"
            ),
            (
                "def main():\n    var xs = [(1, 2), (3, 4)]\n    var i: Int ="
                " 0\n    for t in xs:\n        _ = t[i]\n"
            ),
            (
                "def main():\n    var xs = [((1, 2), 3)]\n    var i: Int = 0\n "
                "   for (a, b) in xs:\n        _ = a[i]\n"
            ),
        ]
        for i in range(len(e_negs)):
            var fp = join(root, "r19_e_neg_" + String(i) + ".mojo")
            _write_text(fp, e_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )
    finally:
        _rm_rf(root)


def test_driver_r20_challenger_r19_bugs1_to_4() raises:
    var root = "build/test_tmp_drv_r20_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # 1. Bug 1: direct non-@staticmethod instance-method calls on runtime receivers
        var s_hdr = (
            "trait T:\n"
            "    @staticmethod\n"
            "    def ok() -> Bool: ...\n"
            "    def inst_ok(self) -> Bool: ...\n"
            "struct S(T):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int): self.x = x\n"
            "    def inst_ok(self) -> Bool: return self.x == 1\n"
            "    def inst_ok_p[N: Int](self) -> Bool: return self.x == N\n"
            "    @staticmethod\n"
            "    def ok() -> Bool: return True\n"
            "    @staticmethod\n"
            "    def static_ok() -> Bool: return True\n"
        )
        var b1_negs: List[String] = [
            s_hdr
            + "def main():\n    var s: S = S(1)\n    comptime if s.inst_ok():"
            " pass\n",
            s_hdr
            + "def main():\n    var s: S = S(1)\n    comptime if"
            " s.inst_ok_p[1](): pass\n",
            s_hdr
            + "def f[U: T](u: U):\n    comptime if u.inst_ok(): pass\ndef"
            " main(): pass\n",
            s_hdr
            + "def main():\n    var s: S = S(1)\n    comptime assert"
            " s.inst_ok()\n",
            s_hdr
            + "def f(s: S):\n    comptime X = s.inst_ok()\ndef main(): pass\n",
        ]
        for i in range(len(b1_negs)):
            var fp = join(root, "r20_b1_neg_" + String(i) + ".mojo")
            _write_text(fp, b1_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"non-comptime-value-in-comptime"' in out.stdout_text
            )

        var p_b1_ok = join(root, "r20_b1_ok.mojo")
        _write_text(
            p_b1_ok,
            s_hdr
            + "def f_static[U: T](u: U):\n"
            "    comptime if u.ok(): pass\n"
            "def main():\n"
            "    var s: S = S(1)\n"
            "    comptime if s.ok(): pass\n"
            "    comptime if type_of(s.inst_ok()) == Bool: pass\n"
            "    comptime if S.static_ok(): pass\n"
            "    comptime c = S(1)\n"
            "    comptime if c.inst_ok(): pass\n"
            "    comptime if c.inst_ok_p[1](): pass\n",
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b1_ok]).exit_code,
            0,
        )

        # 2. Bug 2: _ = <container/comp/tuple> and bare <container/comp/tuple>
        var mat_hdr = (
            "struct NonImplic(Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self): self.x = 1\n"
        )
        var b2_negs: List[String] = [
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    _ = [b]\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    _ = [b for _ in"
            " range(1)]\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    _ = {k: b for k"
            " in range(1)}\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    _ = {b for _ in"
            " range(1)}\n",
            mat_hdr
            + 'def main():\n    comptime b = NonImplic()\n    _ = {"a": b}\n',
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    _ = (b, 1)\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    _ = (b,)\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    _ = (1, [b])\n",
            mat_hdr + "def main():\n    comptime b = NonImplic()\n    [b]\n",
            mat_hdr
            + "def main():\n    comptime b = NonImplic()\n    [b for _ in"
            " range(1)]\n",
            mat_hdr + "def main():\n    comptime b = NonImplic()\n    (b, 1)\n",
        ]
        for i in range(len(b2_negs)):
            var fp = join(root, "r20_b2_neg_" + String(i) + ".mojo")
            _write_text(fp, b2_negs[i])
            var out = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(out.exit_code, 1)
            assert_true(
                '"code":"comptime-non-implicitly-copyable"' in out.stdout_text
            )

        var p_b2_ok = join(root, "r20_b2_ok.mojo")
        _write_text(
            p_b2_ok,
            mat_hdr
            + "def main():\n"
            "    comptime b = NonImplic()\n"
            "    _ = b\n"
            "    _ = (b)\n"
            "    _ = b.x\n"
            "    b\n"
            "    (b)\n"
            "    b.x\n",
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b2_ok]).exit_code,
            0,
        )

        # 3. Bug 3: trait-bound @staticmethod receiver in where clauses
        var p_b3_ok = join(root, "r20_b3_ok.mojo")
        _write_text(
            p_b3_ok,
            s_hdr
            + "def f_where1[U: T](u: U) where u.ok(): pass\n"
            "def f_where2[U: T](u: U) where True or u.ok(): pass\n"
            "def main():\n"
            "    var s: S = S(1)\n"
            "    f_where2(s)\n",
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b3_ok]).exit_code,
            0,
        )

        var p_b3_bad = join(root, "r20_b3_bad.mojo")
        _write_text(
            p_b3_bad,
            s_hdr
            + "def f_bad[U: T](u: U) where u.inst_ok(): pass\ndef main():"
            " pass\n",
        )
        var out_b3_bad = run_cli_with_args(
            ["--output-format", "json", p_b3_bad]
        )
        assert_equal(out_b3_bad.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_b3_bad.stdout_text
        )

        # 4. Bug 4: __guard else: scope isolation against outer module/enclosing comptime
        var p_b4_ok = join(root, "r20_b4_ok.mojo")
        _write_text(
            p_b4_ok,
            (
                "comptime k = 0\n"
                "def f_guard_multi():\n"
                "    var opt: Optional[Int] = 1\n"
                "    __guard opt.__bool__(); case .Some(k) = opt else:\n"
                "        comptime assert k == 0\n"
                "        return\n"
                "def main():\n"
                "    var opt: Optional[Int] = 1\n"
                "    if True:\n"
                "        __guard case .Some(k) = opt else:\n"
                "            comptime assert k == 0\n"
                "            return\n"
                "    comptime assert k == 0\n"
                "    f_guard_multi()\n"
            ),
        )
        assert_equal(
            run_cli_with_args(["--output-format", "json", p_b4_ok]).exit_code,
            0,
        )

        var p_b4_bad = join(root, "r20_b4_bad.mojo")
        _write_text(
            p_b4_bad,
            (
                "comptime k = 0\n"
                "def main():\n"
                "    var opt: Optional[Int] = 1\n"
                "    __guard case .Some(k) = opt else:\n"
                "        comptime assert k == 0\n"
                "        return\n"
                "    comptime assert k == 0\n"
            ),
        )
        var out_b4_bad = run_cli_with_args(
            ["--output-format", "json", p_b4_bad]
        )
        assert_equal(out_b4_bad.exit_code, 1)
        assert_true(
            '"code":"non-comptime-value-in-comptime"' in out_b4_bad.stdout_text
        )
    finally:
        _rm_rf(root)


def test_driver_r21_parity_fixes_all_9() raises:
    var root = "build/test_tmp_drv_r21_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        # Positive parity cases across FP#1, 2a, 2b-overload, 2c, FP#3, FP#4, multi-clause __guard, type_of(method())
        var p_ok = join(root, "r21_ok.mojo")
        _write_text(
            p_ok,
            (
                "struct MyIdx:\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "    def __getitem__(self, i: Int) -> Int:\n"
                "        return i\n"
                "struct NonICStatic:\n"
                "    var x: Int\n"
                "    def __init__(out self, x: Int = 1):\n"
                "        self.x = x\n"
                "    @staticmethod\n"
                "    def ok() -> Bool:\n"
                "        return True\n"
                "    @staticmethod\n"
                "    def ok[N: Int]() -> Bool:\n"
                "        return N > 0\n"
                "    def inst_ok(self) -> Bool:\n"
                "        return True\n"
                "struct SO:\n"
                "    def __init__(out self):\n"
                "        pass\n"
                "    @staticmethod\n"
                "    def ok() -> Bool:\n"
                "        return True\n"
                "    def ok(self, a: Int) -> Bool:\n"
                "        return a > 0\n"
                "def get_s() -> NonICStatic:\n"
                "    return NonICStatic(1)\n"
                "def f_over[N: Int](s: SO) where N == 1 or s.ok():\n"
                "    pass\n"
                "comptime k = 0\n"
                "def f_fp4(opt: Optional[Int]):\n"
                "    comptime assert k == 0\n"
                "    var k = 1\n"
                "    _ = k\n"
                "def f_fp4_guard(opt: Optional[Int]):\n"
                "    comptime assert k == 0\n"
                "    __guard case .Some(k) = opt else:\n"
                "        return\n"
                "    _ = k\n"
                "def f_guard_pre(opt: Optional[Int]):\n"
                "    __guard opt.__bool__(); case .Some(k) = opt else:\n"
                "        comptime assert k == 0\n"
                "        return\n"
                "def f_fp3(x: Int):\n"
                "    comptime match (1, 2):\n"
                "        case (x, y) if x == 0:\n"
                "            comptime assert False\n"
                "        case (1, 2):\n"
                "            pass\n"
                "        case _:\n"
                "            comptime assert False\n"
                "    comptime match ((1, 2), 3):\n"
                "        case ((a, b), c) if a == 2:\n"
                "            comptime assert False\n"
                "        case (1, x):\n"
                "            comptime assert False\n"
                "        case _:\n"
                "            pass\n"
                "def main():\n"
                "    var c = True\n"
                "    var i = 0\n"
                "    _ = c\n"
                "    _ = i\n"
                "    comptime b = NonICStatic()\n"
                "    var y1 = b.ok()\n"
                "    var y2 = b.ok[3]()\n"
                "    _ = y1\n"
                "    _ = y2\n"
                "    var s: NonICStatic = NonICStatic()\n"
                "    comptime if False and s.ok():\n"
                "        pass\n"
                "    comptime if False and get_s().ok():\n"
                "        pass\n"
                "    comptime assert type_of(s.inst_ok()) == Bool\n"
                "    comptime assert type_of(s.ok()) == Bool\n"
                "    f_over[1](SO())\n"
                "    f_fp4(Optional[Int](1))\n"
                "    f_fp4_guard(Optional[Int](1))\n"
                "    f_guard_pre(Optional[Int](1))\n"
                "    f_fp3(5)\n"
            ),
        )
        var res_ok = run_cli_with_args(["--output-format", "json", p_ok])
        assert_equal(res_ok.exit_code, 0, msg=res_ok.stdout_text)

        # Negative parity cases (all expected exit_code == 1)
        var neg_files: List[Tuple[String, String]] = [
            (
                "r21_fp1_both_tuple.mojo",
                (
                    "def main():\n"
                    "    var c = True\n"
                    "    var i = 0\n"
                    "    var t = (1, 2)\n"
                    "    var t2 = t if c else (3, 4)\n"
                    "    _ = t2[i]\n"
                ),
            ),
            (
                "r21_2a_arg.mojo",
                (
                    "struct B:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "    @staticmethod\n"
                    "    def take(v: B):\n"
                    "        pass\n"
                    "def main():\n"
                    "    comptime b = B()\n"
                    "    b.take(b)\n"
                ),
            ),
            (
                "r21_2c_short_call.mojo",
                (
                    "struct S:\n"
                    "    @staticmethod\n"
                    "    def ok() -> Bool:\n"
                    "        return True\n"
                    "def get_s(i: Int) -> S:\n"
                    "    return S()\n"
                    "def main():\n"
                    "    var i = 1\n"
                    "    comptime if False and get_s(i).ok():\n"
                    "        pass\n"
                ),
            ),
            (
                "r21_2c_live_call.mojo",
                (
                    "struct S:\n"
                    "    @staticmethod\n"
                    "    def ok() -> Bool:\n"
                    "        return True\n"
                    "def get_s(i: Int) -> S:\n"
                    "    return S()\n"
                    "def main():\n"
                    "    var i = 1\n"
                    "    comptime if get_s(i).ok():\n"
                    "        pass\n"
                ),
            ),
            (
                "r21_2c_field.mojo",
                (
                    "struct S:\n"
                    "    @staticmethod\n"
                    "    def ok() -> Bool:\n"
                    "        return True\n"
                    "struct H:\n"
                    "    var field: S\n"
                    "    def __init__(out self):\n"
                    "        self.field = S()\n"
                    "def main():\n"
                    "    var h = H()\n"
                    "    comptime if False and h.field.ok():\n"
                    "        pass\n"
                ),
            ),
            (
                "r21_guard_post.mojo",
                (
                    "comptime k = 0\n"
                    "def f_guard_multi(opt: Optional[Int]):\n"
                    "    __guard case .Some(k) = opt; k > 0 else:\n"
                    "        comptime assert k == 0\n"
                    "        return\n"
                    "def main():\n"
                    "    f_guard_multi(Optional[Int](1))\n"
                ),
            ),
            (
                "r21_fn5_for_comp.mojo",
                (
                    "struct NonIC:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "def main():\n"
                    "    comptime b = NonIC()\n"
                    "    for x in [b for _ in range(1)]:\n"
                    "        _ = x.x\n"
                ),
            ),
            (
                "r21_fn5_for_list.mojo",
                (
                    "struct NonIC:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "def main():\n"
                    "    comptime b = NonIC()\n"
                    "    for x in [b]:\n"
                    "        _ = x.x\n"
                ),
            ),
            (
                "r21_fn5_if_comp.mojo",
                (
                    "struct NonIC:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "def main():\n"
                    "    comptime b = NonIC()\n"
                    "    if [b for _ in range(1)]:\n"
                    "        pass\n"
                ),
            ),
            (
                "r21_fn5_while_comp.mojo",
                (
                    "struct NonIC:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "def main():\n"
                    "    comptime b = NonIC()\n"
                    "    while [b for _ in range(1)]:\n"
                    "        break\n"
                ),
            ),
            (
                "r21_fn5_nested_lhs.mojo",
                (
                    "struct NonIC:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "    def __int__(self) -> Int:\n"
                    "        return self.x\n"
                    "def main():\n"
                    "    comptime b = NonIC()\n"
                    "    var g = [[1, 2]]\n"
                    "    g[Int(b)][0] += 1\n"
                ),
            ),
            (
                "r21_fn5_nested_lhs_direct.mojo",
                (
                    "struct NonIC:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "def main():\n"
                    "    comptime b = NonIC()\n"
                    "    var g = [[1, 2]]\n"
                    "    g[b][0] = 1\n"
                ),
            ),
            (
                "r21_fn5_nested_attr_lhs.mojo",
                (
                    "struct Box:\n"
                    "    var x: Int\n"
                    "    def __init__(out self):\n"
                    "        self.x = 0\n"
                    "struct NonIC:\n"
                    "    var x: Int\n"
                    "    def __init__(out self, x: Int = 1):\n"
                    "        self.x = x\n"
                    "def main():\n"
                    "    comptime b = NonIC()\n"
                    "    var xs = [Box()]\n"
                    "    xs[b].x += 1\n"
                ),
            ),
            (
                "r21_fn6_list_comp.mojo",
                (
                    "def main():\n"
                    "    comptime for x in [1 for _ in range(1)]:\n"
                    "        _ = x\n"
                ),
            ),
            (
                "r21_fn6_set_comp.mojo",
                (
                    "def main():\n"
                    "    comptime for x in {1 for _ in range(1)}:\n"
                    "        _ = x\n"
                ),
            ),
            (
                "r21_fn6_dict_comp.mojo",
                (
                    "def main():\n"
                    "    comptime for x in {1: 2 for _ in range(1)}:\n"
                    "        _ = x\n"
                ),
            ),
            (
                "r21_fn6_rt_list.mojo",
                (
                    "def main():\n"
                    "    var i = 1\n"
                    "    comptime for x in [i]:\n"
                    "        _ = x\n"
                ),
            ),
            (
                "r21_fn7_span_comp.mojo",
                (
                    "def f(xs: Span[Tuple[Int, Int], _], i: Int):\n"
                    "    var ys = [t[i] for t in xs]\n"
                    "    _ = ys\n"
                    "def main():\n"
                    "    var v = [(1, 2)]\n"
                    "    f(Span(v), 0)\n"
                ),
            ),
            (
                "r21_fn8_local_mut.mojo",
                "def main():\n    comptime x = 1\n    x += 1\n",
            ),
            (
                "r21_fn8_mod_mut.mojo",
                "comptime X = 1\ndef main():\n    X = 2\n",
            ),
            (
                "r21_fn8_nested_comptime.mojo",
                (
                    "def outer(i: Int):\n"
                    "    comptime X[N: Int = i] = N\n"
                    "def main():\n"
                    "    outer(1)\n"
                ),
            ),
            (
                "r21_fn8_nested_fn.mojo",
                (
                    "def outer(i: Int):\n"
                    "    def inner[N: Int = i]():\n"
                    "        pass\n"
                    "def main():\n"
                    "    outer(1)\n"
                ),
            ),
        ]
        for ni in range(len(neg_files)):
            var np = join(root, neg_files[ni][0])
            _write_text(np, neg_files[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_files[ni][0],
            )
            assert_true(
                "E-PARSE-" not in nres.stdout_text,
                msg="Unexpected parse error in "
                + neg_files[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_r22_regression_fixes_all_6() raises:
    var root = "build/test_tmp_drv_r22_all"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var hdr = (
            "struct NonICStatic(Copyable, Movable):\n"
            "    var x: Int\n"
            "    comptime InnerAlias[v: NonICStatic] = Inner[v]\n"
            "    def __init__(out self, x: Int = 1):\n"
            "        self.x = x\n"
            "    @staticmethod\n"
            "    def make[v: NonICStatic]() -> Int:\n"
            "        return v.x\n"
            "    @staticmethod\n"
            "    def ok[v: NonICStatic]() -> Bool:\n"
            "        return True\n"
            "    def inst_ok[v: NonICStatic](self) -> Bool:\n"
            "        return self.x == v.x\n"
            "struct Inner[v: NonICStatic](Copyable, Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self):\n"
            "        self.x = 1\n"
            "struct Maker(Copyable, Movable):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "    def make_other(self) -> NonICStatic:\n"
            "        return NonICStatic(1)\n"
            "struct G[T: AnyType](Copyable, Movable):\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "    def inst_ok[v: NonICStatic](self) -> Bool:\n"
            "        return True\n"
            "    def caller(self) -> Bool:\n"
            "        comptime b = NonICStatic()\n"
            "        return self.inst_ok[b]()\n"
            "struct MyIdx:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "    def __getitem__(self, i: Int) -> Int:\n"
            "        return i\n"
            "struct P0[N: Int = 1]:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct P2[N: Int = 1, M: Int = N + 1]:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct P3[T: AnyType = Int, N: Int = 4]:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct S:\n"
            "    def __init__(out self, x: Int):\n"
            "        pass\n"
            "struct PUninf[T: AnyType]:\n"
            "    def __init__(out self):\n"
            "        pass\n"
        )
        var p_ok = join(root, "r22_ok.mojo")
        _write_text(
            p_ok,
            hdr
            + "comptime B = NonICStatic\n"
            "comptime k = 0\n"
            "def f_nested_where():\n"
            "    def inner() where k == 0:\n"
            "        pass\n"
            "    var k = 1\n"
            "    _ = k\n"
            "    inner()\n"
            "def f_destruct_ok():\n"
            "    var a = 0\n"
            "    var b = 0\n"
            "    (a, b) = (1, 2)\n"
            "def f_shadow_mut():\n"
            "    comptime x = 1\n"
            "    def inner(mut x: Int):\n"
            "        x = 2\n"
            "    var v = 0\n"
            "    inner(v)\n"
            "def main():\n"
            "    comptime b = NonICStatic()\n"
            "    var s = NonICStatic(1)\n"
            "    var m = Maker()\n"
            "    _ = NonICStatic.make[b]()\n"
            "    _ = b.ok[b]()\n"
            "    _ = s.inst_ok[b]()\n"
            "    _ = B.ok[b]()\n"
            "    _ = b.InnerAlias[b]()\n"
            "    _ = m.make_other().inst_ok[b]()\n"
            "    _ = G[Int]().caller()\n"
            "    if b.ok[b]():\n"
            "        pass\n"
            "    if type_of(b) == NonICStatic:\n"
            "        pass\n"
            "    if type_of(s.inst_ok[b]()) == Bool:\n"
            "        pass\n"
            "    f_nested_where()\n"
            "    comptime assert type_of(P0()) == P0[1]\n"
            "    comptime assert type_of(P2()) == P2[1, 2]\n"
            "    comptime assert type_of(P3()) == P3[Int, 4]\n"
            "    comptime assert type_of(S(1)) == S\n"
            "    f_destruct_ok()\n"
            "    f_shadow_mut()\n",
        )
        var res_ok = run_cli_with_args(["--output-format", "json", p_ok])
        assert_equal(res_ok.exit_code, 0, msg=res_ok.stdout_text)

        var neg_files: List[Tuple[String, String, String]] = [
            (
                "r22_hfns_b.mojo",
                hdr
                + "def fn1() -> Int:\n    return 1\nstruct Holder:\n    var"
                " fns: List[def() -> Int]\n    def __init__(out self):\n       "
                " self.fns = [fn1]\ndef main():\n    comptime b ="
                " NonICStatic()\n    var h = Holder()\n    _ = h.fns[b]()\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_fns_b.mojo",
                hdr
                + "def fn1() -> Int:\n    return 1\ndef main():\n    comptime"
                " b = NonICStatic()\n    var fns: List[def() -> Int] = [fn1]\n "
                "   _ = fns[b]()\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_dict_if.mojo",
                hdr
                + 'def main():\n    comptime b = NonICStatic()\n    if {"a":'
                " b}:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_dict_for.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    for k in"
                ' {"a": b}:\n        _ = k\n',
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_dict_guard.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    __guard"
                ' {"a": b} else:\n        return\n',
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_dict_match.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    match"
                ' {"a": b}:\n        case _:\n            pass\n',
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_if_sub_list.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    if"
                " [b][0]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_if_sub_comp.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    if [b for"
                " _ in range(1)][0]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_if_sub_tup.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    if (b,"
                " 1)[0]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_for_sub_nested.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    for x in"
                " [[b]][0]:\n        _ = x.x\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_where_violated.mojo",
                (
                    "comptime k = 0\ndef f():\n    def inner() where k == 1:\n "
                    "       pass\n    var k = 1\n    _ = k\n    inner()\ndef"
                    " main():\n    f()\n"
                ),
                "where-violated",
            ),
            (
                "r22_where_after_var.mojo",
                (
                    "comptime k = 0\ndef f():\n    var k = 1\n    def inner()"
                    " where k == 0:\n        pass\n    _ = k\n    inner()\ndef"
                    " main():\n    f()\n"
                ),
                "non-comptime-value-in-comptime",
            ),
            (
                "r22_typeof_puninf.mojo",
                hdr
                + "def main():\n    comptime assert type_of(PUninf()) =="
                " PUninf[Int]\n",
                "comptime-assert-failed",
            ),
            (
                "r22_ternary_tup.mojo",
                (
                    "def f(c: Bool, i: Int):\n    _ = ((1, 2) if c else (3,"
                    " 4))[i]\n"
                ),
                "non-comptime-value-in-comptime",
            ),
            (
                "r22_mutspan_explicit.mojo",
                (
                    "def f(i: Int, s: MutSpan[Tuple[Int, Int],"
                    " MutAnyOrigin]):\n    for t in s:\n        _ = t[i]\n"
                ),
                "non-comptime-value-in-comptime",
            ),
            (
                "r22_mutspan_infer.mojo",
                (
                    "def f(i: Int, s: MutSpan[Tuple[Int, Int], _]):\n    for t"
                    " in s:\n        _ = t[i]\n"
                ),
                "non-comptime-value-in-comptime",
            ),
            (
                "r22_immspan_explicit.mojo",
                (
                    "def f(i: Int, s: ImmSpan[Tuple[Int, Int],"
                    " ImmutAnyOrigin]):\n    for t in s:\n        _ = t[i]\n"
                ),
                "non-comptime-value-in-comptime",
            ),
            (
                "r22_span_infer.mojo",
                (
                    "def f(i: Int, s: Span[Tuple[Int, Int], _]):\n    for t in"
                    " s:\n        _ = t[i]\n"
                ),
                "non-comptime-value-in-comptime",
            ),
            (
                "r22_param_assign.mojo",
                "def f[X: Int]():\n    X = 2\n",
                "cannot-mutate-immutable",
            ),
            (
                "r22_param_aug.mojo",
                "def f[X: Int]():\n    X += 1\n",
                "cannot-mutate-immutable",
            ),
            (
                "r21_ternary_incompat_myidx_lhs.mojo",
                (
                    "struct MyIdx:\n"
                    "    def __init__(out self): pass\n"
                    "    def __getitem__(self, i: Int) -> Int: return i\n"
                    "def main():\n"
                    "    var c = True\n"
                    "    var i = 0\n"
                    "    var x1 = (1, 2) if c else MyIdx()\n"
                    "    _ = x1[i]\n"
                ),
                "incompatible-conditional-branches",
            ),
            (
                "r21_ternary_incompat_myidx_rhs.mojo",
                (
                    "struct MyIdx:\n"
                    "    def __init__(out self): pass\n"
                    "    def __getitem__(self, i: Int) -> Int: return i\n"
                    "def main():\n"
                    "    var c = True\n"
                    "    var i = 0\n"
                    "    var x2 = MyIdx() if c else (1, 2)\n"
                    "    _ = x2[i]\n"
                ),
                "incompatible-conditional-branches",
            ),
            (
                "r21_ternary_incompat_list.mojo",
                (
                    "def main():\n"
                    "    var c = True\n"
                    "    var i = 0\n"
                    "    var t = (1, 2)\n"
                    "    var m = [3, 4]\n"
                    "    var x3 = t if c else m.copy()\n"
                    "    _ = x3[i]\n"
                ),
                "incompatible-conditional-branches",
            ),
            (
                "r22_ternary_incompat_neg.mojo",
                (
                    "struct MyIdx:\n"
                    "    def __init__(out self): pass\n"
                    "    def __getitem__(self, i: Int) -> Int: return i\n"
                    "def f_ternary_neg(c: Bool, i: Int):\n"
                    "    _ = ((1, 2) if c else MyIdx())[i]\n"
                ),
                "incompatible-conditional-branches",
            ),
            (
                "r22_param_spec.mojo",
                "def f[X: Int]():\n    X = 2\ndef main():\n    f[1]()\n",
                "cannot-mutate-immutable",
            ),
            (
                "r22_destruct_imm.mojo",
                (
                    "def main():\n    comptime x = 1\n    var y = 0\n    (x, y)"
                    " = (2, 3)\n"
                ),
                "cannot-mutate-immutable",
            ),
            (
                "r22_typeof_list_b.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    if"
                " type_of([b]) == List[NonICStatic]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r22_typeof_tup_b.mojo",
                hdr
                + "def main():\n    comptime b = NonICStatic()\n    if"
                " type_of((b, 1)) == Tuple[NonICStatic, Int]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
        ]
        for ni in range(len(neg_files)):
            var np = join(root, neg_files[ni][0])
            _write_text(np, neg_files[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_files[ni][0],
            )
            assert_true(
                '"code":"' + neg_files[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_files[ni][2]
                + " in "
                + neg_files[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_r23_regression_findings_1_to_5() raises:
    var root = "build/test_tmp_drv_r23_findings"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var hdr = (
            "struct NonIC(Movable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int = 1):\n"
            "        self.x = x\n"
            "    def inst_ok(self) -> Bool:\n"
            "        return True\n"
            "struct NonICBool(Movable):\n"
            "    var flag: Bool\n"
            "    def __init__(out self):\n"
            "        self.flag = True\n"
            "    def __bool__(self) -> Bool:\n"
            "        return self.flag\n"
            "    @staticmethod\n"
            "    def ok[v: Self]() -> Bool:\n"
            "        return True\n"
            "struct H(Movable):\n"
            "    var b: NonICBool\n"
            "    var x: Int\n"
            "    comptime B = NonICBool()\n"
            "    def __init__(out self):\n"
            "        self.b = NonICBool()\n"
            "        self.x = 1\n"
            "struct Inner[v: Int]:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct S:\n"
            "    comptime InnerAlias[v: Int] = Inner[v]\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "struct S2:\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
            "struct PtIC(Copyable, Movable, ImplicitlyCopyable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.x = x\n"
        )
        var p_ok = join(root, "r23_ok.mojo")
        _write_text(
            p_ok,
            hdr
            + "comptime k = 0\n"
            "def f_nested_ct_after():\n"
            "    def inner() where k == 0:\n"
            "        pass\n"
            "    comptime k = 1\n"
            "    _ = k\n"
            "    inner()\n"
            "def f_span[s: MutSpan[Int, MutAnyOrigin]]():\n"
            "    s[0] = 3\n"
            "def main():\n"
            "    comptime b = NonIC()\n"
            "    comptime nb = NonICBool()\n"
            "    comptime h = H()\n"
            "    var s = NonIC()\n"
            "    if type_of(b) == NonIC:\n"
            "        pass\n"
            "    comptime assert type_of(b) == NonIC\n"
            "    if type_of(s.inst_ok()) == Bool:\n"
            "        pass\n"
            "    if nb.flag:\n"
            "        pass\n"
            "    if nb.ok[nb]():\n"
            "        pass\n"
            "    if h.x > 0:\n"
            "        pass\n"
            "    var h_rt = H()\n"
            "    if h_rt.b:\n"
            "        pass\n"
            "    match nb:\n"
            "        case _:\n"
            "            pass\n"
            "    _ = S.InnerAlias[1]()\n"
            "    var s2 = S2(0)\n"
            "    s2.x = 2\n"
            "    var xs: List[Int] = [1, 2]\n"
            "    xs[0] = 3\n"
            "    f_nested_ct_after()\n",
        )
        var res_ok = run_cli_with_args(["--output-format", "json", p_ok])
        assert_equal(res_ok.exit_code, 0, msg=res_ok.stdout_text)

        var neg_files: List[Tuple[String, String, String]] = [
            (
                "r23_f1_if_typeof_list.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if type_of([b])"
                " == List[NonIC]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f1_var_typeof_list.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    var _t ="
                " type_of([b])\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f1_assert_typeof_list.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    comptime assert"
                " type_of([b]) == Array[NonIC, 1]\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f1_if_typeof_tup.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if type_of((b,"
                " 1)) == Tuple[NonIC, Int]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f2_if_nb.mojo",
                hdr
                + "def main():\n    comptime nb = NonICBool()\n    if nb:\n   "
                "     pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f2_while_nb.mojo",
                hdr
                + "def main():\n    comptime nb = NonICBool()\n    while"
                " nb:\n        break\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f2_guard_nb.mojo",
                hdr
                + "def main():\n    comptime nb = NonICBool()\n    __guard nb"
                " else:\n        return\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f2_if_HB.mojo",
                hdr + "def main():\n    if H.B:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f2_if_hb.mojo",
                hdr
                + "def main():\n    comptime h = H()\n    if h.b:\n       "
                " pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r23_f3_s_alias_rt.mojo",
                hdr
                + "def main():\n    var i = 1\n    var s = S()\n    _ ="
                " s.InnerAlias[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r23_f3_S_alias_rt.mojo",
                hdr + "def main():\n    var i = 1\n    _ = S.InnerAlias[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r23_f4_ct_field_ic.mojo",
                hdr + "def main():\n    comptime p = PtIC(1)\n    p.x = 2\n",
                "cannot-mutate-immutable",
            ),
            (
                "r23_f4_param_field_ic.mojo",
                hdr
                + "def f[p: PtIC]():\n    p.x = 2\ndef main():\n   "
                " f[PtIC(1)]()\n",
                "cannot-mutate-immutable",
            ),
            (
                "r23_f4_ct_tup_sub.mojo",
                "def main():\n    comptime tup = (1, 2)\n    tup[0] = 3\n",
                "cannot-mutate-immutable",
            ),
            (
                "r23_f4_ct_arr_sub.mojo",
                "def main():\n    comptime arr = [1, 2]\n    arr[0] = 3\n",
                "cannot-mutate-immutable",
            ),
            (
                "r23_f4_param_list_sub.mojo",
                (
                    "def f[arr: List[Int]]():\n    arr[0] = 3\ndef main():\n   "
                    " f[[1, 2]]()\n"
                ),
                "cannot-mutate-immutable",
            ),
            (
                "r23_f4_self_param.mojo",
                (
                    "struct SX[X: Int]:\n    def __init__(out self):\n       "
                    " pass\n    def m(self):\n        Self.X = 2\n"
                ),
                "cannot-mutate-immutable",
            ),
            (
                "r23_f5_where_after_ct.mojo",
                (
                    "comptime k = 0\ndef f():\n    comptime k = 1\n    def"
                    " inner() where k == 0:\n        pass\n    _ = k\n   "
                    " inner()\ndef main():\n    f()\n"
                ),
                "where-violated",
            ),
        ]
        for ni in range(len(neg_files)):
            var np = join(root, neg_files[ni][0])
            _write_text(np, neg_files[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_files[ni][0],
            )
            assert_true(
                '"code":"' + neg_files[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_files[ni][2]
                + " in "
                + neg_files[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_r24_regression_findings_and_twists() raises:
    var root = "build/test_tmp_drv_r24_findings"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var hdr = (
            "struct NonIC(Movable):\n"
            "    var flag: Bool\n"
            "    def __init__(out self, x: Int = 1):\n"
            "        self.flag = x > 0\n"
            "    def __bool__(self) -> Bool:\n"
            "        return self.flag\n"
            "struct Holder(Movable):\n"
            "    var b: NonIC\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int):\n"
            "        self.b = NonIC(x)\n"
            "        self.x = x\n"
            "def make_h() -> Holder:\n"
            "    return Holder(1)\n"
            "struct Inner(Movable):\n"
            "    var b: NonIC\n"
            "    def __init__(out self):\n"
            "        self.b = NonIC(1)\n"
            "struct Outer(Movable):\n"
            "    var inner: Inner\n"
            "    def __init__(out self):\n"
            "        self.inner = Inner()\n"
            "struct SA:\n"
            "    comptime X = 1\n"
            "    var field: Int\n"
            "    def __init__(out self):\n"
            "        self.field = 0\n"
            "struct SX[X: Int]:\n"
            "    def __init__(out self):\n"
            "        pass\n"
        )
        var p_ok = join(root, "r24_ok.mojo")
        _write_text(
            p_ok,
            hdr
            + "comptime b_mod = NonIC(1)\n"
            "comptime T_mod_ok = type_of(b_mod)\n"
            "def f_mutspan[s: MutSpan[Int, MutAnyOrigin]]():\n"
            "    s[0] = 3\n"
            "def f_span_mut[s: Span[Int, MutAnyOrigin]]():\n"
            "    s[0] = 3\n"
            "def f_ptr_mut[p: Pointer[Int, MutAnyOrigin]]():\n"
            "    p[] = 3\n"
            "def f_mutptr[p: MutPointer[Int, MutAnyOrigin]]():\n"
            "    p[] = 3\n"
            "def f_o_mut[o: MutOrigin, s: Span[Int, o]]():\n"
            "    s[0] = 3\n"
            "def main():\n"
            "    var h_rt = Holder(1)\n"
            "    if h_rt.b:\n"
            "        pass\n"
            "    comptime h_ct = Holder(1)\n"
            "    if h_ct.x > 0:\n"
            "        pass\n"
            "    if make_h().b:\n"
            "        pass\n"
            "    if type_of(b_mod) == NonIC:\n"
            "        pass\n"
            "    if type_of(h_ct.b) == NonIC:\n"
            "        pass\n"
            "    var sa = SA()\n"
            "    sa.field = 2\n",
        )
        var res_ok = run_cli_with_args(["--output-format", "json", p_ok])
        assert_equal(res_ok.exit_code, 0, msg=res_ok.stdout_text)

        var neg_files: List[Tuple[String, String, String]] = [
            (
                "r24_f1_if_hb_arg.mojo",
                hdr
                + "def main():\n    comptime h = Holder(1)\n    if h.b:\n      "
                "  pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f1_while_hb_arg.mojo",
                hdr
                + "def main():\n    comptime h = Holder(1)\n    while h.b:\n   "
                "     break\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f1_guard_hb_arg.mojo",
                hdr
                + "def main():\n    comptime h = Holder(1)\n    __guard h.b"
                " else:\n        return\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f1_if_hb_fn.mojo",
                hdr
                + "def main():\n    comptime h = make_h()\n    if h.b:\n       "
                " pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f1_if_nested_o_inner_b.mojo",
                hdr
                + "def main():\n    comptime o = Outer()\n    if o.inner.b:\n  "
                "      pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f2_mod_alias_list.mojo",
                hdr
                + "comptime b = NonIC(1)\ncomptime T = type_of([b])\ndef"
                " main(): pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f2_fn_alias_list.mojo",
                hdr
                + "def main():\n    comptime b = NonIC(1)\n    comptime T ="
                " type_of([b])\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f2_fn_alias_tup.mojo",
                hdr
                + "def main():\n    comptime b = NonIC(1)\n    comptime T ="
                " type_of((b, 1))\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f2_comptime_for_list.mojo",
                hdr
                + "def main():\n    comptime b = NonIC(1)\n    comptime for"
                " _ in"
                " [type_of([b])]:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f2_if_typeof_ternary.mojo",
                hdr
                + "def main():\n    comptime b = NonIC(1)\n    if type_of(b if"
                " True else b) == NonIC:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f2_var_typeof_ternary.mojo",
                hdr
                + "def main():\n    comptime b = NonIC(1)\n    var _t ="
                " type_of(b if True else b)\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f2_if_typeof_cond_b.mojo",
                hdr
                + "def main():\n    comptime b = NonIC(1)\n    if type_of(1 if"
                " b else 2) == Int:\n        pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r24_f3_immspan.mojo",
                "def f[s: ImmSpan[Int, ImmutAnyOrigin]]():\n    s[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r24_f3_span_immut.mojo",
                "def f[s: Span[Int, ImmutAnyOrigin]]():\n    s[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r24_f3_ptr_immut.mojo",
                "def f[p: Pointer[Int, ImmutAnyOrigin]]():\n    p[] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r24_f3_immptr.mojo",
                "def f[p: ImmPointer[Int, MutAnyOrigin]]():\n    p[] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r24_f3_rt_immspan.mojo",
                "def f(s: ImmSpan[Int, ImmutAnyOrigin]):\n    s[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r24_f3_o_imm.mojo",
                "def f[o: ImmOrigin, s: Span[Int, o]]():\n    s[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r24_f4_sa_x.mojo",
                hdr + "def main():\n    SA.X = 2\n",
                "cannot-mutate-immutable",
            ),
            (
                "r24_f4_sx_1_x.mojo",
                hdr + "def main():\n    SX[1].X = 2\n",
                "cannot-mutate-immutable",
            ),
            (
                "r24_f4_inst_x.mojo",
                hdr + "def main():\n    var s = SA()\n    s.X = 2\n",
                "cannot-mutate-immutable",
            ),
            (
                "r24_f4_inst_param_x.mojo",
                hdr + "def main():\n    var s = SX[1]()\n    s.X = 2\n",
                "cannot-mutate-immutable",
            ),
        ]
        for ni in range(len(neg_files)):
            var np = join(root, neg_files[ni][0])
            _write_text(np, neg_files[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_files[ni][0],
            )
            assert_true(
                '"code":"' + neg_files[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_files[ni][2]
                + " in "
                + neg_files[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_r25_clusters_1_to_6() raises:
    var root = "build/test_tmp_drv_r25_clusters"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var hdr = (
            "struct NonIC(Movable):\n"
            "    var flag: Bool\n"
            "    def __init__(out self, x: Int = 1):\n"
            "        self.flag = x > 0\n"
            "    def __bool__(self) -> Bool:\n"
            "        return self.flag\n"
            "    def inst_bool(self) -> Bool:\n"
            "        return self.flag\n"
            "    @staticmethod\n"
            "    def static_ok() -> Int:\n"
            "        return 1\n"
            "    def __eq__(self, other: Self) -> Bool:\n"
            "        return True\n"
            "struct PairNonIC(Movable):\n"
            "    var a: NonIC\n"
            "    var b: NonIC\n"
            "    def __init__(out self):\n"
            "        self.a = NonIC()\n"
            "        self.b = NonIC()\n"
            "struct Holder(Movable):\n"
            "    var b: NonIC\n"
            "    def __init__(out self):\n"
            "        self.b = NonIC()\n"
            "struct P0(ImplicitlyCopyable):\n"
            "    def __init__(out self): pass\n"
            "    def inst_ok[T: AnyType](self) -> Int: return 1\n"
            "    def inst_nonic(self) -> NonIC: return NonIC()\n"
            "struct W[T: AnyType](ImplicitlyCopyable):\n"
            "    comptime OK = 1\n"
            "    def __init__(out self): pass\n"
            "struct Inner[N: Int](ImplicitlyCopyable):\n"
            "    def __init__(out self): pass\n"
            "struct Inner2[A: Int, B: Int](ImplicitlyCopyable):\n"
            "    def __init__(out self): pass\n"
            "comptime TopGen = Inner\n"
            "struct SGen(ImplicitlyCopyable):\n"
            "    comptime C = 1\n"
            "    comptime AliasToStruct = Inner\n"
            "    comptime InnerAlias = Inner\n"
            "    def __init__(out self): pass\n"
            "struct GGen[T: AnyType](ImplicitlyCopyable):\n"
            "    def __init__(out self): pass\n"
            "    def make_s(self) -> SGen: return SGen()\n"
            "struct SA:\n"
            "    comptime ARR = [1, 2]\n"
            "struct SX[X: Int]:\n"
            "    comptime C = 1\n"
            "    var x: Int\n"
            "    def __init__(out self): self.x = 0\n"
            "    def m_ok(mut self): self.x = 2\n"
            "struct PtIC(ImplicitlyCopyable):\n"
            "    var x: Int\n"
            "    def __init__(out self, x: Int): self.x = x\n"
            "struct Wrap[o: MutOrigin]:\n"
            "    var s: Span[Int, Self.o]\n"
            "    def __init__(out self, var s: Span[Int, Self.o]): self.s = s\n"
            "    def m(mut self): self.s[0] = 3\n"
            "def take(v: NonIC) -> Int: return 1\n"
            "comptime k_mod = 0\n"
        )
        var p_ok = join(root, "r25_ok.mojo")
        _write_text(
            p_ok,
            hdr
            + "def c1_guard_ok():\n"
            "    comptime b = NonIC()\n"
            "    comptime h = Holder()\n"
            "    __guard case _ = b else: return\n"
            "    __guard case _ = h.b else: return\n"
            "def c2_shadow_ok():\n"
            "    comptime assert k_mod == 0\n"
            "    comptime m = k_mod\n"
            "    comptime assert m == 0\n"
            "    comptime if k_mod == 0:\n"
            "        pass\n"
            "    else:\n"
            "        comptime assert False\n"
            "    comptime k_mod = 1\n"
            "    comptime assert k_mod == 1\n"
            "    if True:\n"
            "        comptime k_mod = 2\n"
            "        comptime assert k_mod == 2\n"
            "    comptime assert k_mod == 1\n"
            "def c2_where_ok():\n"
            "    def inner() where k_mod == 0: pass\n"
            "    def k_mod(): pass\n"
            "    inner()\n"
            "    k_mod()\n"
            "def c5_ok[T: AnyType, N: Int](xs: List[T], ys: Array[Int, N]):\n"
            "    _ = xs\n"
            "    _ = ys\n"
            "def main():\n"
            "    comptime b = NonIC()\n"
            "    comptime h = Holder()\n"
            "    comptime p = PairNonIC()\n"
            "    comptime t = (NonIC(), NonIC())\n"
            "    if case _ = b: pass\n"
            "    if case (_) = b: pass\n"
            "    if case var _ = b: pass\n"
            "    if case ref _ = b: pass\n"
            "    if case _ | _ = b: pass\n"
            "    while case _ = b: break\n"
            "    match b:\n"
            "        case _:\n"
            "            pass\n"
            "    if case (_, _) = t: pass\n"
            "    match t:\n"
            "        case (_, _):\n"
            "            pass\n"
            "    if case PairNonIC(a=_, b=_) = p: pass\n"
            "    if case NonIC() = b: pass\n"
            "    if case _ = h.b: pass\n"
            "    comptime p0 = P0()\n"
            "    if type_of(b) == NonIC: pass\n"
            "    if type_of(h.b) == NonIC: pass\n"
            "    if type_of(comptime(b)) == NonIC: pass\n"
            "    if type_of(b.static_ok()) == Int: pass\n"
            "    if type_of(p0.inst_ok[NonIC]()) == Int: pass\n"
            "    if type_of(p0.inst_nonic()) == NonIC: pass\n"
            "    comptime xs = [1, 2]\n"
            "    comptime assert xs[0] == 1\n"
            "    comptime v = xs[0]\n"
            "    var y = v\n"
            "    _ = y\n"
            "    comptime n = len(xs)\n"
            "    if n > 0: pass\n"
            "    if comptime(xs[0]) > 0: pass\n"
            "    comptime for x in xs:\n"
            "        _ = x\n"
            "    var i = 1\n"
            "    _ = W[type_of(i)]()\n"
            "    _ = Inner[SGen.C]()\n"
            "    var sx = SX[1]()\n"
            "    sx.m_ok()\n",
        )
        var res_ok = run_cli_with_args(["--output-format", "json", p_ok])
        assert_equal(res_ok.exit_code, 0, msg=res_ok.stdout_text)

        var neg_files: List[Tuple[String, String, String]] = [
            # Cluster 1
            (
                "r25_c1_if_as_y.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if case _ as y ="
                " b: _ = y\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c1_guard_as_y.mojo",
                hdr
                + "def f():\n    comptime b = NonIC()\n    __guard case _ as y"
                " = b else: return\n    _ = y\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c1_match_opt_wild.mojo",
                hdr
                + "def main():\n    comptime opt = Optional[NonIC](NonIC())\n  "
                "  match opt:\n        case .Some(_):\n            pass\n    "
                "    case .None:\n            pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c1_match_guard_b.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    match 1:\n       "
                " case _ if b:\n            pass\n        case _:\n          "
                "  pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c1_if_wild_take_b.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if case _ ="
                " take(b): pass\n",
                "comptime-non-implicitly-copyable",
            ),
            # Cluster 3
            (
                "r25_c3_where_typeof.mojo",
                hdr
                + "comptime b = NonIC()\ndef f() where type_of([b]) =="
                " Array[NonIC, 1]: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_fn_param_typeof.mojo",
                hdr + "comptime b = NonIC()\ndef f(x: type_of([b])): _ = x\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_fn_ret_typeof.mojo",
                hdr
                + "comptime b = NonIC()\ndef f() -> type_of([b]): return"
                " [NonIC()]\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_var_annot_typeof.mojo",
                hdr
                + "comptime b = NonIC()\ndef main():\n    var x: type_of([b]) ="
                " [NonIC()]\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_comptime_match_typeof.mojo",
                hdr
                + "comptime b = NonIC()\ndef main():\n    comptime match"
                " type_of([b]):\n        case _:\n            pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_origin_of_list.mojo",
                hdr + "comptime b = NonIC()\ncomptime O = origin_of([b])\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_typeof_origin_of.mojo",
                hdr
                + "comptime b = NonIC()\ndef main():\n    if"
                " type_of(origin_of([b])) == ImmutAnyOrigin: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_typeof_take_b.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if"
                " type_of(take(b)) == Int: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_typeof_inst_bool.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if"
                " type_of(b.inst_bool()) == Bool: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_typeof_not_b.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if type_of(not b)"
                " == Bool: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c3_typeof_eq_b.mojo",
                hdr
                + "def main():\n    comptime b = NonIC()\n    if type_of(b =="
                " b) == Bool: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            # Cluster 4
            (
                "r25_c4_arr_sub0.mojo",
                hdr
                + "def main():\n    comptime xs = [1, 2]\n    if xs[0] > 0:"
                " pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_arr_len.mojo",
                hdr
                + "def main():\n    comptime xs = [1, 2]\n    if len(xs) > 0:"
                " pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_arr_for.mojo",
                hdr
                + "def main():\n    comptime xs = [1, 2]\n    for x in xs: _"
                " = x\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_arr_var_sub0.mojo",
                hdr
                + "def main():\n    comptime xs = [1, 2]\n    var v = xs[0]\n  "
                "  _ = v\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_sa_arr_copy.mojo",
                hdr + "def main():\n    var a = SA.ARR.copy()\n    _ = a\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_list_typed_sub0.mojo",
                hdr
                + "def main():\n    comptime xs: List[Int] = [1, 2]\n    if"
                " xs[0] > 0: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_list_typed_if.mojo",
                hdr
                + "def main():\n    comptime xs: List[Int] = [1, 2]\n    if xs:"
                " pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_list_typed_for.mojo",
                hdr
                + "def main():\n    comptime xs: List[Int] = [1, 2]\n    for x"
                " in xs: _ = x\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r25_c4_typeof_xs0.mojo",
                hdr
                + "def main():\n    comptime xs = [1, 2]\n    if type_of(xs[0])"
                " == Int: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            # Cluster 5
            (
                "r25_c5_inner_i.mojo",
                hdr + "def main():\n    var i = 1\n    _ = Inner[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_inner2_i.mojo",
                hdr + "def main():\n    var i = 1\n    _ = Inner2[1, i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_topgen_i.mojo",
                hdr + "def main():\n    var i = 1\n    _ = TopGen[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_sgen_alias_i.mojo",
                hdr
                + "def main():\n    var i = 1\n    _ ="
                " SGen.AliasToStruct[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_inst_sgen_alias_i.mojo",
                hdr
                + "def main():\n    var i = 1\n    var s = SGen()\n    _ ="
                " s.AliasToStruct[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_chained_call_alias_i.mojo",
                hdr
                + "def main():\n    var i = 1\n    var g = GGen[Int]()\n    _ ="
                " g.make_s().InnerAlias[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_var_annot_i.mojo",
                hdr
                + "def main():\n    var i = 1\n    var x: Inner[i] ="
                " Inner[1]()\n    _ = x\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_var_annot_alias_i.mojo",
                hdr
                + "def main():\n    var i = 1\n    var x: SGen.InnerAlias[i] ="
                " Inner[1]()\n    _ = x\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_nested_def_param_i.mojo",
                hdr + "def f(i: Int):\n    def g(x: Inner[i]): _ = x\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r25_c5_nested_def_ret_i.mojo",
                hdr
                + "def f(i: Int):\n    def g() -> Inner[i]: return"
                " Inner[1]()\n",
                "non-comptime-value-in-comptime",
            ),
            # Cluster 6
            (
                "r25_c6_mut_self_X.mojo",
                hdr
                + "struct SX2[X: Int]:\n    def __init__(out self): pass\n   "
                " def m(mut self): self.X = 2\n",
                "cannot-mutate-immutable",
            ),
            (
                "r25_c6_mut_self_C.mojo",
                hdr
                + "struct SX3[X: Int]:\n    comptime C = 1\n    def"
                " __init__(out self): pass\n    def m(mut self): self.C"
                " = 2\n",
                "cannot-mutate-immutable",
            ),
            (
                "r25_c6_mut_self_P_x.mojo",
                hdr
                + "struct HP2[P: PtIC]:\n    def __init__(out self): pass\n   "
                " def m(mut self): self.P.x = 2\n",
                "cannot-mutate-immutable",
            ),
        ]
        for ni in range(len(neg_files)):
            var np = join(root, neg_files[ni][0])
            _write_text(np, neg_files[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_files[ni][0],
            )
            assert_true(
                '"code":"' + neg_files[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_files[ni][2]
                + " in "
                + neg_files[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_r26_challenges() raises:
    var root = "build/test_tmp_drv_r26"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var hdr = (
            "from std.collections import Dict, List, Set\n"
            "struct Inner[N: Int](ImplicitlyCopyable):\n"
            "    comptime V: Int = Self.N\n"
            "    def __init__(out self): pass\n"
            "struct SGen(ImplicitlyCopyable):\n"
            "    comptime C = 1\n"
            "    comptime InnerAlias = Inner\n"
            "    def __init__(out self): pass\n"
            "struct Box[T: AnyType](ImplicitlyCopyable):\n"
            "    def __init__(out self): pass\n"
            "    def check_box_eq[T2: AnyType](self) where Box[T2] =="
            " Box[Int]: pass\n"
            "    def check_self_eq[T2: AnyType](self) where Box[Self.T] =="
            " Box[Int]: pass\n"
            "def where_box_eq[T: AnyType]() where Box[T] == Box[Int]: pass\n"
            "def where_list_eq[T: AnyType]() where List[T] == List[Int]: pass\n"
            "comptime k_mod = 0\n"
        )
        var p_ok = join(root, "r26_ok.mojo")
        _write_text(
            p_ok,
            hdr
            + "def c1_ok(i: Int):\n"
            "    def g1(x: Int = 1): _ = x\n"
            "    def g2[X: Int](x: Int = Inner[X].V): _ = x\n"
            "    def g3[N: Int = 42](): comptime assert N == 42\n"
            "    comptime x1: Inner[1] = Inner[1]()\n"
            "    _ = x1\n"
            "    g1()\n"
            "    g2[2]()\n"
            "    g3()\n"
            "def main():\n"
            "    c1_ok(1)\n"
            "    comptime d = {1: 2}\n"
            "    comptime d2 = d\n"
            "    comptime s = {1, 2}\n"
            "    comptime assert len(d) == 1\n"
            "    comptime assert len(d2) == 1\n"
            "    comptime assert type_of(d) == Dict[Int, Int]\n"
            "    comptime n = len(s)\n"
            "    comptime assert n == 2\n"
            "    comptime assert type_of(s) == Set[Int]\n"
            "    where_box_eq[Int]()\n"
            "    Box[Int]().check_box_eq[Int]()\n"
            "    Box[Int]().check_self_eq[Int]()\n"
            "    where_list_eq[Int]()\n"
            "    comptime m = k_mod\n"
            "    comptime assert m == 0\n"
            "    comptime k_mod = 1\n"
            "    comptime assert k_mod == 1\n",
        )
        var res_ok = run_cli_with_args(["--output-format", "json", p_ok])
        assert_equal(res_ok.exit_code, 0, msg=res_ok.stdout_text)

        var neg_files: List[Tuple[String, String, String]] = [
            # Challenge 1
            (
                "r26_c1_def_arg_default_i.mojo",
                hdr + "def f(i: Int):\n    def g(x: Int = Inner[i].V): _ = x\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r26_c1_def_param_default_i.mojo",
                hdr
                + "def f(i: Int):\n    def g[N: Int = Inner[i].V](): pass\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r26_c1_local_ct_ann_i.mojo",
                hdr + "def f(i: Int):\n    comptime x: Inner[i] = Inner[1]()\n",
                "non-comptime-value-in-comptime",
            ),
            # Challenge 2
            (
                "r26_c2_dict_lit_rt.mojo",
                "comptime d = {1: 2}\ndef main():\n    if len(d) > 0: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r26_c2_dict_typed_rt.mojo",
                hdr
                + "comptime d: Dict[Int, Int] = {1: 2}\ndef main():\n    if"
                " len(d) > 0: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r26_c2_set_lit_rt.mojo",
                "comptime s = {1, 2}\ndef main():\n    if len(s) > 0: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r26_c2_dict_ctor_rt.mojo",
                hdr
                + "comptime d = Dict[Int, Int]()\ndef main():\n    if len(d) >"
                " 0: pass\n",
                "comptime-non-implicitly-copyable",
            ),
            (
                "r26_c2_set_ctor_rt.mojo",
                hdr
                + "comptime s = Set[Int]()\ndef main():\n    if len(s) > 0:"
                " pass\n",
                "comptime-non-implicitly-copyable",
            ),
            # Challenge 3
            (
                "r26_c3_box_eq_neg.mojo",
                hdr + "def main():\n    where_box_eq[String]()\n",
                "where-violated",
            ),
            (
                "r26_c3_list_eq_neg.mojo",
                hdr + "def main():\n    where_list_eq[String]()\n",
                "where-violated",
            ),
            # Challenge 4
            (
                "r26_c4_self_shadow_k.mojo",
                hdr
                + "def f():\n    comptime k_mod = k_mod + 1\n    comptime"
                " assert k_mod == 1\n",
                "recursive-decl-cycle",
            ),
            (
                "r26_c4_unshadowed_k.mojo",
                "def f():\n    comptime k = k + 1\n",
                "recursive-decl-cycle",
            ),
            (
                "r26_c4_mod_self_x.mojo",
                "comptime x = x\n",
                "recursive-decl-cycle",
            ),
            # Minor Finding 1
            (
                "r26_m1_ifelse_alias_i.mojo",
                hdr
                + "def f(c: Bool, i: Int):\n    _ = (SGen() if c else"
                " SGen()).InnerAlias[i]()\n",
                "non-comptime-value-in-comptime",
            ),
            (
                "r26_m1_ifelse_const_assign.mojo",
                hdr + "def f(c: Bool):\n    (SGen() if c else SGen()).C = 2\n",
                "cannot-mutate-immutable",
            ),
        ]
        for ni in range(len(neg_files)):
            var np = join(root, neg_files[ni][0])
            _write_text(np, neg_files[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_files[ni][0],
            )
            assert_true(
                '"code":"' + neg_files[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_files[ni][2]
                + " in "
                + neg_files[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_r27_regressions() raises:
    var root = "build/test_tmp_drv_r27"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var u_lines = List[String]()
        u_lines.append("struct Pair[A: AnyType, B: AnyType]:\n    pass\n")
        u_lines.append("struct Box[A: AnyType]:\n    pass\n")
        u_lines.append("comptime U_0[T: AnyType] = Box[T]\n")
        for ui in range(1, 512):
            u_lines.append(
                "comptime U_"
                + String(ui)
                + "[T: AnyType] = Pair[U_"
                + String(ui - 1)
                + "[T], U_"
                + String(ui - 1)
                + "[T]]\n"
            )
        var u_hdr = "".join(u_lines)
        var p_dag_pos = join(root, "r27_u511_pos.mojo")
        _write_text(
            p_dag_pos,
            u_hdr
            + "def f_pair[T: AnyType]() where Pair[U_511[T], U_511[T]] =="
            " Pair[U_511[Int], U_511[Int]]: pass\n"
            "def f_box[T: AnyType]() where Box[U_511[T]] =="
            " Box[U_511[Int]]: pass\n"
            "def main():\n"
            "    f_pair[Int]()\n"
            "    f_box[Int]()\n",
        )
        var res_dag_pos = run_cli_with_args(
            ["--output-format", "json", p_dag_pos]
        )
        assert_equal(
            res_dag_pos.exit_code,
            0,
            msg="Expected r27_u511_pos pass, got: " + res_dag_pos.stdout_text,
        )

        var p_dag_neg = join(root, "r27_u511_neg.mojo")
        _write_text(
            p_dag_neg,
            u_hdr
            + "def f_box[T: AnyType]() where Box[U_511[T]] =="
            " Box[U_511[Int]]: pass\n"
            "def main():\n"
            "    f_box[String]()\n",
        )
        var res_dag_neg = run_cli_with_args(
            ["--output-format", "json", p_dag_neg]
        )
        assert_equal(res_dag_neg.exit_code, 1)
        assert_true('"code":"where-violated"' in res_dag_neg.stdout_text)

        var hdr = (
            "struct BoxDef[T: AnyType, N: Int = 1]:\n"
            "    def __init__(out self): pass\n"
            "struct BoxDep[N: Int, M: Int = N + 1]:\n"
            "    def __init__(out self): pass\n"
            "def need_boxdef_eq[T: AnyType]() where BoxDef[T] =="
            " BoxDef[Int, 1]: pass\n"
            "def need_boxdep[N: Int]() where BoxDep[N] == BoxDep[3, 4]:"
            " pass\n"
            "struct SWhere[T: AnyType] where T == Int:\n"
            "    def __init__(out self): pass\n"
            "struct EqDefBad[n: Int = 3] where n == 4:\n"
            "    def __init__(out self): pass\n"
            "struct Inner[N: Int]:\n"
            "    comptime V = Self.N + 1\n"
            "    var x: Int\n"
            "    def __init__(out self): self.x = 1\n"
            "struct SGen:\n"
            "    var x: Int\n"
            "    var P: Inner[1]\n"
            "    def __init__(out self):\n"
            "        self.x = 1\n"
            "        self.P = Inner[1]()\n"
            "    def make_s(self) -> SGen: return SGen()\n"
            "    def make_self_imm_ref(self) -> ref[self] SGen: return self\n"
            "    def make_self_mut_ref(mut self) -> ref[self] SGen: return"
            " self\n"
            "def get_pt(mut p: SGen) -> ref[p] SGen: return p\n"
        )
        var p_ok = join(root, "r27_ok.mojo")
        _write_text(
            p_ok,
            hdr
            + "def f_nested_ok[i: Int]():\n"
            "    def mid():\n"
            "        def g(x: Int = Inner[i].V):\n"
            "            comptime assert Inner[i].V == 2\n"
            "        g()\n"
            "    mid()\n"
            "def main():\n"
            "    need_boxdef_eq[Int]()\n"
            "    need_boxdep[3]()\n"
            "    _ = SWhere[Int]()\n"
            "    comptime k = 0\n"
            "    def f_destr():\n"
            "        comptime (k, m) = (k + 1, 2)\n"
            "        comptime assert k == 1 and m == 2\n"
            "    f_destr()\n"
            "    var a = SGen()\n"
            "    var b = SGen()\n"
            "    var c = True\n"
            "    (a if c else b).P.x = 2\n"
            "    a.make_self_mut_ref().x = 2\n"
            "    get_pt(a).x = 2\n"
            "    f_nested_ok[1]()\n",
        )
        var res_ok = run_cli_with_args(["--output-format", "json", p_ok])
        assert_equal(
            res_ok.exit_code,
            0,
            msg="Expected r27_ok exit_code=0, got: " + res_ok.stdout_text,
        )

        var neg_files = [
            (
                "r27_drv_boxdef_neg.mojo",
                hdr + "def main():\n    need_boxdef_eq[String]()\n",
                "where-violated",
            ),
            (
                "r27_drv_swhere_neg.mojo",
                hdr + "def main():\n    _ = SWhere[String]()\n",
                "where-violated",
            ),
            (
                "r27_drv_eqdef_neg.mojo",
                hdr + "def main():\n    _ = EqDefBad()\n",
                "where-violated",
            ),
            (
                "r27_drv_self_ann.mojo",
                hdr + "def main():\n    comptime k: Inner[k] = Inner[1]()\n",
                "recursive-decl-cycle",
            ),
            (
                "r27_drv_redef.mojo",
                hdr + "def main():\n    comptime k = 0\n    comptime k = 1\n",
                "invalid-redefinition",
            ),
            (
                "r27_drv_rvalue_x.mojo",
                hdr + "def main():\n    SGen().x = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r27_drv_self_imm.mojo",
                hdr
                + "def main():\n    var s = SGen()\n    s.make_self_imm_ref().x"
                " = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r27_drv_nested_rt.mojo",
                hdr
                + "def f(i: Int):\n    def mid():\n        def g(x: Int ="
                " Inner[i].V): pass\n        g()\n    mid()\n",
                "non-comptime-value-in-comptime",
            ),
        ]
        for ni in range(len(neg_files)):
            var np = join(root, neg_files[ni][0])
            _write_text(np, neg_files[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_files[ni][0],
            )
            assert_true(
                '"code":"' + neg_files[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_files[ni][2]
                + " in "
                + neg_files[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_r28_challenges_1_2_3() raises:
    var root = "build/test_tmp_drv_r28"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var u_lines = List[String]()
        u_lines.append("struct Pair[A: AnyType, B: AnyType]:\n    pass\n")
        u_lines.append("struct Box[A: AnyType]:\n    pass\n")
        u_lines.append("comptime U_0[T: AnyType] = Pair[T, T]\n")
        for ui in range(1, 512):
            u_lines.append(
                "comptime U_"
                + String(ui)
                + "[T: AnyType] = Pair[U_"
                + String(ui - 1)
                + "[T], U_"
                + String(ui - 1)
                + "[T]]\n"
            )
        var u_hdr = "".join(u_lines)
        var c1_files = [
            (
                "r28_c1_take.mojo",
                u_hdr
                + "def take[T: AnyType]() where T == U_511[Int]: pass\n"
                + "def main(): take[U_511[Int]]()\n",
            ),
            (
                "r28_c1_var.mojo",
                u_hdr + "def main():\n    var x: U_511[Int]\n",
            ),
            (
                "r28_c1_alias.mojo",
                u_hdr + "comptime X = U_511[Int]\ndef main(): _ = X\n",
            ),
            (
                "r28_c1_nested.mojo",
                u_hdr + "comptime X = U_511[U_511[Int]]\ndef main(): _ = X\n",
            ),
            (
                "r28_c1_if.mojo",
                u_hdr
                + "def f[c: Bool]():\n    comptime if c:\n        var x:"
                " U_511[Int]\n"
                + "def main(): f[True]()\n",
            ),
        ]
        for fi in range(len(c1_files)):
            var fp = join(root, c1_files[fi][0])
            _write_text(fp, c1_files[fi][1])
            var res = run_cli_with_args(["--output-format", "json", fp])
            assert_equal(
                res.exit_code,
                0,
                msg="Expected exit_code=0 for "
                + c1_files[fi][0]
                + ": "
                + res.stdout_text,
            )

        var hdr23 = (
            "struct Box[T: AnyType]:\n    def __init__(out self): pass\nstruct"
            " Eq4[n: Int] where n == 4:\n    def __init__(out self):"
            " pass\nstruct Inner:\n    var x: Int\n    def __init__(out self):"
            " self.x = 1\nstruct SGen:\n    var x: Int\n    var P: Inner\n   "
            " def __init__(out self):\n        self.x = 1\n        self.P ="
            " Inner()\n    def get_imm_p(self, p: SGen) -> ref[p] SGen: return"
            " p\n    def get_mut_p(self, mut p: SGen) -> ref[p] SGen: return"
            " p\ndef get_imm_pt(p: SGen) -> ref[p] SGen: return p\ndef"
            " get_mut_pt(mut p: SGen) -> ref[p] SGen: return p\ndef"
            " get_imm_orig(p: SGen) -> ref[origin_of(p)] SGen: return p\ndef"
            " get_mut_orig(mut p: SGen) -> ref[origin_of(p)] SGen: return"
            " p\ndef pick_mixed(mut a: SGen, b: SGen) -> ref[origin_of(a, b)]"
            " SGen: return a\ndef pick_both(mut a: SGen, mut b: SGen) ->"
            " ref[origin_of(a, b)] SGen: return a\ndef get_ref_imm[o:"
            " ImmOrigin](ref[o] p: SGen) -> ref[p] SGen: return p\ndef"
            " get_ref_mut[o: MutOrigin](ref[o] p: SGen) -> ref[p] SGen:"
            " return p\n"
        )
        var p_pos = join(root, "r28_c23_pos.mojo")
        _write_text(
            p_pos,
            hdr23
            + "def f_ok[T: AnyType = Eq4[4]](): pass\n"
            + "struct S_ok[T: AnyType = Eq4[4]]:\n    def __init__(out self):"
            " pass\n"
            + "comptime A_ok[T: AnyType = Eq4[4]] = Box[T]\n"
            + "def g[N: Int, T: AnyType = Eq4[N]](): pass\n"
            + "struct SG[N: Int, T: AnyType = Eq4[N]]:\n    def __init__(out"
            " self): pass\n"
            + "comptime AG[N: Int, T: AnyType = Eq4[N]] = Box[T]\n"
            + "def f_or[N: Int]() where N == 4 or Eq4[N] == Eq4[4]: pass\n"
            + "def main():\n"
            + "    f_ok()\n"
            + "    _ = S_ok()\n"
            + "    _ = A_ok()\n"
            + "    g[4]()\n"
            + "    _ = SG[4]()\n"
            + "    _ = AG[4]\n"
            + "    f_or[4]()\n"
            + "    var s = SGen()\n"
            + "    var p = SGen()\n"
            + "    get_mut_pt(s).x = 2\n"
            + "    get_mut_orig(s).x = 2\n"
            + "    pick_both(s, p).x = 2\n"
            + "    s.get_mut_p(p).x = 2\n"
            + "    get_ref_mut(s).x = 2\n",
        )
        var res_pos = run_cli_with_args(["--output-format", "json", p_pos])
        assert_equal(
            res_pos.exit_code,
            0,
            msg="Expected r28_c23_pos exit_code=0, got: " + res_pos.stdout_text,
        )

        var neg_cases = [
            (
                "r28_drv_c2_def.mojo",
                hdr23 + "def f[T: AnyType = Eq4[3]](): pass\n",
                "where-violated",
            ),
            (
                "r28_drv_c2_struct.mojo",
                hdr23
                + "struct S[T: AnyType = Eq4[3]]:\n    def __init__(out self):"
                " pass\n",
                "where-violated",
            ),
            (
                "r28_drv_c2_alias.mojo",
                hdr23 + "comptime A[T: AnyType = Eq4[3]] = Box[T]\n",
                "where-violated",
            ),
            (
                "r28_drv_c2_g3.mojo",
                hdr23
                + "def g[N: Int, T: AnyType = Eq4[N]](): pass\ndef main():"
                " g[3]()\n",
                "where-violated",
            ),
            (
                "r28_drv_c2_sg3.mojo",
                hdr23
                + "struct SG[N: Int, T: AnyType = Eq4[N]]:\n    def"
                " __init__(out self): pass\ndef main(): _ = SG[3]()\n",
                "where-violated",
            ),
            (
                "r28_drv_c2_ag3.mojo",
                hdr23
                + "comptime AG[N: Int, T: AnyType = Eq4[N]] = Box[T]\ndef"
                " main(): _ = AG[3]\n",
                "where-violated",
            ),
            (
                "r28_drv_c3_imm.mojo",
                hdr23
                + "def main():\n    var s = SGen()\n    get_imm_pt(s).x = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r28_drv_c3_orig.mojo",
                hdr23
                + "def main():\n    var s = SGen()\n    get_imm_orig(s).x"
                " = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r28_drv_c3_pick.mojo",
                hdr23
                + "def main():\n    var a = SGen()\n    var b = SGen()\n   "
                " pick_mixed(a, b).x = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r28_drv_c3_ref_imm.mojo",
                hdr23
                + "def main():\n    var s = SGen()\n    get_ref_imm(s).x = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r28_drv_c1_cyc.mojo",
                hdr23 + "comptime Cyc[T: AnyType] = Box[Cyc[T]]\n",
                "recursive-decl-cycle",
            ),
        ]
        for ni in range(len(neg_cases)):
            var np = join(root, neg_cases[ni][0])
            _write_text(np, neg_cases[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_cases[ni][0],
            )
            assert_true(
                '"code":"' + neg_cases[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_cases[ni][2]
                + " in "
                + neg_cases[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_m3b_r29_regressions() raises:
    var root = "build/test_tmp_drv_r29"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var f1_and = (
            "struct Box[B: Bool]:\n    pass\n"
            + "struct NotEq4[M: Int] where M != 4:\n    def __init__(out self):"
            " pass\n"
            + "struct S[N: Int]:\n"
            + "    var a: Box[Self.N == 4 and (1 // 0 == 0)]\n"
            + "    var b: NotEq4[Self.N]\n"
            + "    def foo(self):\n"
            + "        var c: NotEq4[Self.N]\n"
        )
        var f1_or = (
            "struct Box[B: Bool]:\n    pass\n"
            + "struct Eq4[M: Int] where M == 4:\n    def __init__(out self):"
            " pass\n"
            + "struct S[N: Int]:\n"
            + "    var a: Box[Self.N == 4 or (1 // 0 == 0)]\n"
            + "    var b: Eq4[Self.N]\n"
            + "    def foo(self):\n"
            + "        var c: Eq4[Self.N]\n"
        )
        var hdr = (
            "struct Eq4[N: Int] where N == 4:\n    def __init__(out self):"
            " pass\n"
            + "comptime AliasDef[N: Int = 4] = Eq4[N]\n"
            + "struct SGen(ImplicitlyCopyable, Movable):\n"
            + "    var x: Int\n"
            + "    def __init__(out self): self.x = 1\n"
            + "    def get_imm_self(self) -> ref[self] SGen: return self\n"
            + "    def get_mut_self(mut self) -> ref[self] SGen: return self\n"
            + "struct Boxed:\n"
            + "    var val: Int\n"
            + "    def __init__(out self): self.val = 1\n"
            + "    def get_imm_subtree(self) ->"
            " ref[origin_of(self.val)._subtree] Int: return self.val\n"
            + "    def get_mut_subtree(mut self) ->"
            " ref[origin_of(self.val)._subtree] Int: return self.val\n"
            + "def get_imm_pt(p: SGen) -> ref[p] SGen: return p\n"
            + "def get_mut_pt(mut p: SGen) -> ref[p] SGen: return p\n"
            + "def get_field_imm(p: SGen) -> ref[origin_of(p.x)] Int: return"
            " p.x\n"
            + "def make_int() -> Int: return 1\n"
            + "def make_s() -> SGen: return SGen()\n"
            + "def get_mut_ptr[o: MutOrigin](ref[o] x: Int) -> MutPointer[Int,"
            " o]: return Pointer(to=x)\n"
            + "def make_mut_span(mut lst: List[Int]) -> MutSpan[Int,"
            " List[Int]._InteriorOrigin[origin_of(lst)]]: return Span(lst)\n"
        )
        var f2_pos = (
            hdr
            + "comptime AliasInstOk = AliasDef[]\n"
            + "def main():\n"
            + "    var s = SGen()\n"
            + "    var s2 = SGen()\n"
            + "    var b = Boxed()\n"
            + "    var x = 1\n"
            + "    var lst: List[Int] = [1, 2]\n"
            + "    var c = True\n"
            + "    _ = AliasInstOk\n"
            + "    get_mut_pt(s) = SGen()\n"
            + "    get_mut_pt(s).x = 2\n"
            + "    s.get_mut_self() = SGen()\n"
            + "    b.get_mut_subtree() = 2\n"
            + "    get_mut_ptr(x)[] = 3\n"
            + "    make_mut_span(lst)[0] = 3\n"
            + "    (s if c else s2) = SGen()\n"
        )
        var pos_cases = [
            ("r29_drv_f1_and.mojo", f1_and),
            ("r29_drv_f1_or.mojo", f1_or),
            ("r29_drv_f2_pos.mojo", f2_pos),
        ]
        for pi in range(len(pos_cases)):
            var pp = join(root, pos_cases[pi][0])
            _write_text(pp, pos_cases[pi][1])
            var pres = run_cli_with_args(["--output-format", "json", pp])
            assert_equal(
                pres.exit_code,
                0,
                msg="Expected exit_code=0 for "
                + pos_cases[pi][0]
                + ": "
                + pres.stdout_text,
            )

        var neg_cases = [
            (
                "r29_drv_imm_pt.mojo",
                hdr
                + "def main():\n    var s = SGen()\n    get_imm_pt(s) ="
                " SGen()\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r29_drv_imm_self.mojo",
                hdr
                + "def main():\n    var s = SGen()\n    s.get_imm_self() ="
                " SGen()\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r29_drv_imm_subtree.mojo",
                hdr
                + "def main():\n    var b = Boxed()\n    b.get_imm_subtree()"
                " = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r29_drv_field_imm.mojo",
                hdr
                + "def main():\n    var s = SGen()\n    get_field_imm(s) = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r29_drv_make_int.mojo",
                hdr + "def main():\n    make_int() = 2\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r29_drv_make_s.mojo",
                hdr + "def main():\n    make_s() = SGen()\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r29_drv_tern_imm.mojo",
                hdr
                + "def main():\n    var s = SGen()\n    var c = True\n   "
                " (get_imm_pt(s) if c else s) = SGen()\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r29_drv_alias_bad.mojo",
                hdr
                + "comptime AliasBad[N: Int = 3] = Eq4[N]\n"
                + "comptime Bad = AliasBad[]\n",
                "where-violated",
            ),
        ]
        for ni in range(len(neg_cases)):
            var np = join(root, neg_cases[ni][0])
            _write_text(np, neg_cases[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_cases[ni][0],
            )
            assert_true(
                '"code":"' + neg_cases[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_cases[ni][2]
                + " in "
                + neg_cases[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_m3b_r30_regressions() raises:
    var root = "build/test_tmp_drv_r30"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var spin_rt = (
            "def spin[n: Int]() -> Int:\n"
            + "    return spin[n + 1]()\n"
            + "def main():\n"
            + "    _ = spin[0]()\n"
        )
        var spin_ct = (
            "def spin[n: Int]() -> Int:\n"
            + "    return spin[n + 1]()\n"
            + "comptime X = spin[0]()\n"
            + "def main():\n"
            + "    _ = X\n"
        )
        var spin_bounded = (
            "def spin[n: Int]() -> Int:\n"
            + "    comptime if n < 50:\n"
            + "        return spin[n + 1]()\n"
            + "    return n\n"
            + "comptime X = spin[0]()\n"
            + "def main():\n"
            + "    _ = X\n"
            + "    _ = spin[0]()\n"
        )
        var hdr = (
            "struct SGen(ImplicitlyCopyable, Movable):\n"
            + "    var x: Int\n"
            + "    def __init__(out self): self.x = 1\n"
            + "def get_imm_pt(p: SGen) -> ref[p] SGen: return p\n"
            + "def get_mut_pt(mut p: SGen) -> ref[p] SGen: return p\n"
            + "def make_int() -> Int: return 1\n"
            + "def get_imm_list(p: List[Int]) -> ref[p] List[Int]: return p\n"
            + "def get_mut_list(mut p: List[Int]) -> ref[p] List[Int]:"
            " return p\n"
            + "def make_list() -> List[Int]: return [1, 2]\n"
            + "def make_imm_span(lst: List[Int]) -> ImmSpan[Int,"
            " List[Int]._InteriorOrigin[origin_of(lst)]]: return Span(lst)\n"
            + "def make_imm_span_direct(lst: List[Int]) -> Span[Int,"
            " List[Int]._InteriorOrigin[origin_of(lst)]]: return Span(lst)\n"
            + "def make_mut_span(mut lst: List[Int]) -> Span[Int,"
            " List[Int]._InteriorOrigin[origin_of(lst)]]: return Span(lst)\n"
        )
        var f23_pos = (
            hdr
            + "def main():\n"
            + "    var s = SGen()\n"
            + "    var a = SGen()\n"
            + "    var l: List[Int] = [1, 2]\n"
            + "    get_mut_list(l)[0] = 3\n"
            + "    make_mut_span(l)[0] = 3\n"
            + "    (a, get_mut_pt(s)) = (SGen(), SGen())\n"
        )
        var pos_cases = [
            ("r30_drv_spin_rt.mojo", spin_rt),
            ("r30_drv_spin_bounded.mojo", spin_bounded),
            ("r30_drv_f23_pos.mojo", f23_pos),
        ]
        for pi in range(len(pos_cases)):
            var pp = join(root, pos_cases[pi][0])
            _write_text(pp, pos_cases[pi][1])
            var pres = run_cli_with_args(["--output-format", "json", pp])
            assert_equal(
                pres.exit_code,
                0,
                msg="Expected exit_code=0 for "
                + pos_cases[pi][0]
                + ": "
                + pres.stdout_text,
            )

        var neg_cases = [
            (
                "r30_drv_spin_ct.mojo",
                spin_ct,
                "comptime-recursion-limit",
            ),
            (
                "r30_drv_tup_imm_pt.mojo",
                hdr
                + "def main():\n    var s = SGen()\n    var a = SGen()\n    (a,"
                " get_imm_pt(s)) = (SGen(), SGen())\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r30_drv_tup_imm_tern.mojo",
                hdr
                + "def main():\n    var s = SGen()\n    var a = SGen()\n    var"
                " c = True\n    (a, (get_imm_pt(s) if c else a)) = (SGen(),"
                " SGen())\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r30_drv_tup_make_int.mojo",
                hdr
                + "def main():\n    var a = 1\n    (a, make_int()) = (2, 3)\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r30_drv_imm_list_sub.mojo",
                hdr
                + "def main():\n    var l: List[Int] = [1, 2]\n   "
                " get_imm_list(l)[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r30_drv_make_list_sub.mojo",
                hdr + "def main():\n    make_list()[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r30_drv_make_imm_span.mojo",
                hdr
                + "def main():\n    var l: List[Int] = [1, 2]\n   "
                " make_imm_span(l)[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
            (
                "r30_drv_make_imm_span_dir.mojo",
                hdr
                + "def main():\n    var l: List[Int] = [1, 2]\n   "
                " make_imm_span_direct(l)[0] = 3\n",
                "E-MUTATE-IMMUTABLE",
            ),
        ]
        for ni in range(len(neg_cases)):
            var np = join(root, neg_cases[ni][0])
            _write_text(np, neg_cases[ni][1])
            var nres = run_cli_with_args(["--output-format", "json", np])
            assert_equal(
                nres.exit_code,
                1,
                msg="Expected exit_code=1 for " + neg_cases[ni][0],
            )
            assert_true(
                '"code":"' + neg_cases[ni][2] + '"' in nres.stdout_text,
                msg="Expected "
                + neg_cases[ni][2]
                + " in "
                + neg_cases[ni][0]
                + ": "
                + nres.stdout_text,
            )
    finally:
        _rm_rf(root)


def test_driver_m9_w5_missing_stdlib_type_decl_error_recovery() raises:
    """M9 Wave 5 regression: unguarded `TypeId.INVALID` dereference in
    `resolve_struct_or_alias_type` during `_check_type_decl_phase3` under
    missing-stdlib (`--expected-mlir-checksum` mismatch) / broken-alias
    recovery must exit cleanly with diagnostics rather than SIGTRAPing.
    """
    var root = "build/test_tmp_drv_m9_w5_recovery"
    _rm_rf(root)
    makedirs(root, exist_ok=True)
    try:
        var p_rec = join(root, "m9_w5_recovery.mojo")
        _write_text(
            p_rec,
            (
                "comptime Error = MissingType\n"
                "struct Parser:\n"
                "    def parse(self) raises:\n"
                "        pass\n"
            ),
        )
        # 1. Missing-stdlib recovery via mismatched `--expected-mlir-checksum`
        var res_std = run_cli_with_args(
            [
                "--expected-mlir-checksum",
                "0000000000000000000000000000000000000000000000000000000000000000",
                "--output-format",
                "json",
                p_rec,
            ]
        )
        assert_equal(res_std.exit_code, 1)
        assert_true('"diagnostics":[' in res_std.stdout_text)

        # 2. Broken-alias `Error` recovery with normal stdlib
        var res_alias = run_cli_with_args(["--output-format", "json", p_rec])
        assert_equal(res_alias.exit_code, 1)
        assert_true('"diagnostics":[' in res_alias.stdout_text)
    finally:
        _rm_rf(root)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_driver_phase4", filter)
    runner.run(
        "test_driver_defines_target_unroll_warn_and_struct_destructure",
        test_driver_defines_target_unroll_warn_and_struct_destructure,
    )
    runner.run(
        "test_driver_phase4_comptime_diagnostics_and_gates",
        test_driver_phase4_comptime_diagnostics_and_gates,
    )
    runner.run(
        "test_driver_valid_generic_mojo_zero_false_positives",
        test_driver_valid_generic_mojo_zero_false_positives,
    )
    runner.run(
        "test_driver_r3_spec_key_reflect_default_nested_def_multi_where_and_ffi_state",
        test_driver_r3_spec_key_reflect_default_nested_def_multi_where_and_ffi_state,
    )
    runner.run(
        "test_driver_r4_prelude_types_nested_generic_kw_bare_comptime_overload_and_reflect_subscript",
        test_driver_r4_prelude_types_nested_generic_kw_bare_comptime_overload_and_reflect_subscript,
    )
    runner.run(
        "test_driver_r5_challenger_r4_fixes", test_driver_r5_challenger_r4_fixes
    )
    runner.run(
        "test_driver_r6_kw_posonly_bare_struct_where_typelist_and_box",
        test_driver_r6_kw_posonly_bare_struct_where_typelist_and_box,
    )
    runner.run(
        "test_driver_r7_nan_math_float64_where_staged_ellipsis_default_infer_and_mlir_type",
        test_driver_r7_nan_math_float64_where_staged_ellipsis_default_infer_and_mlir_type,
    )
    runner.run(
        "test_driver_r8_mojoc_nan_provenance_scalar_nan_infer_ellipsis_mlir",
        test_driver_r8_mojoc_nan_provenance_scalar_nan_infer_ellipsis_mlir,
    )
    runner.run(
        "test_driver_r9_int_where_float_literal_list_for_mojoc_lit_fn_and_mlir",
        test_driver_r9_int_where_float_literal_list_for_mojoc_lit_fn_and_mlir,
    )
    runner.run(
        "test_driver_r10_mojoc_if_return_lit_call_where_for_and_mlir",
        test_driver_r10_mojoc_if_return_lit_call_where_for_and_mlir,
    )
    runner.run(
        "test_driver_r11_dag30_origins_nested_cross_mojoc_wildcards_and_uint_default",
        test_driver_r11_dag30_origins_nested_cross_mojoc_wildcards_and_uint_default,
    )
    runner.run(
        "test_driver_r12_nested_tuples_struct_methods_origins_and_where_if",
        test_driver_r12_nested_tuples_struct_methods_origins_and_where_if,
    )
    runner.run(
        "test_driver_r13_defaulted_struct_params_instances_origin_sub_alias_and_field_rt",
        test_driver_r13_defaulted_struct_params_instances_origin_sub_alias_and_field_rt,
    )
    runner.run(
        "test_driver_r14_implicitly_copyable_comptime_scope_and_nested_field_provenance",
        test_driver_r14_implicitly_copyable_comptime_scope_and_nested_field_provenance,
    )
    runner.run(
        "test_driver_r15_member_alias_tuple_mojoc_unparam_method_and_dyn_tuple_idx",
        test_driver_r15_member_alias_tuple_mojoc_unparam_method_and_dyn_tuple_idx,
    )
    runner.run(
        "test_driver_r16_implicit_deinit_order_comptime_cf_tuples_materialization_and_shadowing",
        test_driver_r16_implicit_deinit_order_comptime_cf_tuples_materialization_and_shadowing,
    )
    runner.run(
        "test_driver_r17_shortcircuit_elif_alias_copy_mat_subexpr_and_rt_shadowing",
        test_driver_r17_shortcircuit_elif_alias_copy_mat_subexpr_and_rt_shadowing,
    )
    runner.run(
        "test_driver_r18_materialization_subexprs_ternary_dead_branch_and_where_rt",
        test_driver_r18_materialization_subexprs_ternary_dead_branch_and_where_rt,
    )
    runner.run(
        "test_driver_r19_challenger_r18_and_parity_gaps",
        test_driver_r19_challenger_r18_and_parity_gaps,
    )
    runner.run(
        "test_driver_r20_challenger_r19_bugs1_to_4",
        test_driver_r20_challenger_r19_bugs1_to_4,
    )
    runner.run(
        "test_driver_r21_parity_fixes_all_9", test_driver_r21_parity_fixes_all_9
    )
    runner.run(
        "test_driver_r22_regression_fixes_all_6",
        test_driver_r22_regression_fixes_all_6,
    )
    runner.run(
        "test_driver_r23_regression_findings_1_to_5",
        test_driver_r23_regression_findings_1_to_5,
    )
    runner.run(
        "test_driver_r24_regression_findings_and_twists",
        test_driver_r24_regression_findings_and_twists,
    )
    runner.run(
        "test_driver_r25_clusters_1_to_6", test_driver_r25_clusters_1_to_6
    )
    runner.run("test_driver_r26_challenges", test_driver_r26_challenges)
    runner.run("test_driver_r27_regressions", test_driver_r27_regressions)
    runner.run(
        "test_driver_r28_challenges_1_2_3", test_driver_r28_challenges_1_2_3
    )
    runner.run(
        "test_driver_m3b_r29_regressions", test_driver_m3b_r29_regressions
    )
    runner.run(
        "test_driver_m3b_r30_regressions", test_driver_m3b_r30_regressions
    )
    runner.run(
        "test_driver_m9_w5_missing_stdlib_type_decl_error_recovery",
        test_driver_m9_w5_missing_stdlib_type_decl_error_recovery,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
