"""Unit tests for M4 D2: decorators, `__del__` deprecation + FixIt, ABI,
constant-condition dead-code warnings (with comptime ternary skip),
explicit materialization, and `var` address-space diagnostics.

Uses package-root imports only (`mo_v4.base`, `mo_v4.cli`, `mo_v4.engine`).
"""

from _harness import TestRunner, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics


def _make_cfg() -> CheckerConfig:
    var cfg = CheckerConfig()
    cfg.enable_lints = True
    cfg.check_decorator_syntax = True
    cfg.check_unavailable = True
    cfg.check_deprecated = False
    cfg.check_api_author = True
    return cfg^


def _check_src(path: String, source: String) -> FileDiagnostics:
    var engine = CheckerEngine(_make_cfg())
    var fid = engine.file_id_for_path(path)
    return engine.check_single_file_text(fid, source, UInt64(1), path)


def _has_diag(res: FileDiagnostics, sev: Severity, needle: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if d.severity == sev and needle in d.message:
            return True
    return False


def _has_note(res: FileDiagnostics, needle: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        for ni in range(len(d.notes)):
            if needle in d.notes[ni].message:
                return True
    return False


def _has_fixit(res: FileDiagnostics, text: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        for fi in range(len(d.fix_its)):
            if d.fix_its[fi].text == text:
                return True
    return False


def test_del_deprecation_and_json_fixit() raises:
    var src = String(
        "struct Old:\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = 0\n"
        "    def __del__(deinit self):\n"
        "        pass\n"
        "struct New:\n"
        "    var x: Int\n"
        "    def __init__(out self):\n"
        "        self.x = 0\n"
        "    def __deinit__(deinit self):\n"
        "        pass\n"
    )
    var res = _check_src("/tmp/d2_del.mojo", src)
    assert_true(_has_diag(res, Severity.WARNING, "'__del__' is deprecated; use '__deinit__'"))
    assert_true(_has_fixit(res, "__deinit__"))
    var json_out = res.diags.render_modular_json()
    assert_true('"fixIts":[{' in json_out)
    assert_true('"text":"__deinit__"' in json_out)
    assert_true(res.diags.error_count() == 0)


def test_align_decorator() raises:
    var src = String(
        "@align(0)\nstruct Z(Movable where False):\n    var x: Int\n"
        "@align(-1)\nstruct N(Movable where False):\n    var x: Int\n"
        "@align(3)\nstruct P(Movable where False):\n    var x: Int\n"
        "@align\nstruct M(Movable where False):\n    var x: Int\n"
        "@align(64, 128)\nstruct T(Movable where False):\n    var x: Int\n"
        '@align("64")\nstruct S(Movable where False):\n    var x: Int\n'
        "@align(1073741824)\nstruct E(Movable where False):\n    var x: Int\n"
        "@align(1)\nstruct Ok1(Movable where False):\n    var x: Int\n"
        "@align(16)\nstruct Ok16(Movable where False):\n    var x: Int\n"
        "@align(Self.x)\nstruct BadSelf[x: Int](Movable where False):\n    pass\n"
    )
    var res = _check_src("/tmp/d2_align.mojo", src)
    assert_true(_has_diag(res, Severity.ERROR, "@align value must be a positive power of 2"))
    assert_true(_has_diag(res, Severity.ERROR, "@align requires exactly one argument"))
    assert_true(_has_diag(res, Severity.ERROR, "does not implement the '__mlir_index__' method"))
    assert_true(_has_diag(res, Severity.ERROR, "@align value exceeds maximum alignment (2^29)"))
    assert_true(_has_diag(res, Severity.ERROR, "'Self' type is not available in this context"))


def test_annotation_and_transparent_wrapper() raises:
    var src = String(
        "@__annotation\nstruct Bare:\n    var v: Int\n"
        "@__annotation(x=1)\nstruct Kw:\n    var v: Int\n"
        "comptime pk = (1, 2)\n"
        "@__annotation(*pk)\nstruct Sp:\n    var v: Int\n"
        "@__annotation(1)\ndef bad_fn():\n    pass\n"
        "@__annotation(1)\ntrait BadT:\n    pass\n"
        "@__annotation(1)\ncomptime bad_a = 3\n"
        "@__annotation(Int)\nstruct TyVal:\n    var v: Int\n"
        "struct BadField:\n"
        "    @__annotation(Self.Missing)\n"
        "    var wrong: Int\n"
        "@__transparent_wrapper\nstruct NoF(TrivialRegisterPassable):\n    pass\n"
        "@align(16)\n@__transparent_wrapper\nstruct Al(TrivialRegisterPassable):\n    var v: Int\n"
        "@__transparent_wrapper\nstruct Mem(Movable where False):\n    var v: Int\n"
        "@__transparent_wrapper\nstruct OkW(TrivialRegisterPassable):\n    var v: Int\n"
    )
    var res = _check_src("/tmp/d2_ann_tw.mojo", src)
    assert_true(_has_diag(res, Severity.ERROR, "@__annotation requires at least one value"))
    assert_true(_has_diag(res, Severity.ERROR, "@__annotation does not accept keyword arguments"))
    assert_true(_has_diag(res, Severity.ERROR, "@__annotation does not accept unpacked arguments"))
    assert_true(_has_diag(res, Severity.ERROR, "@__annotation is only supported on structs and struct fields"))
    assert_true(_has_diag(res, Severity.ERROR, "unrecognized body decorators"))
    assert_true(_has_diag(res, Severity.ERROR, "decorator on this statement is unsupported"))
    assert_true(_has_diag(res, Severity.ERROR, "@__annotation value must be a value, not a type"))
    assert_true(_has_diag(res, Severity.ERROR, "'BadField' value has no attribute 'Missing'"))
    assert_true(_has_diag(res, Severity.ERROR, "@__transparent_wrapper is only valid on structs with a single field"))
    assert_true(_has_diag(res, Severity.ERROR, "@__transparent_wrapper is not valid on a struct with @align"))
    assert_true(_has_diag(res, Severity.ERROR, "@__transparent_wrapper is only valid on structs that unconditionally conform to 'RegisterPassable'"))


def test_export_name_and_abi() raises:
    var src = String(
        '@export("noabi")\ndef no_abi():\n    ...\n'
        '@export("my_foo")\ndef foo() abi(.c):\n    ...\n'
        '@export("my_foo")\ndef bar() abi(.c):\n    ...\n'
        '@export("my+foo", ABI="C")\ndef bad_name():\n    ...\n'
        '@__name("a")\n@export("b")\ndef conflict() abi(.c):\n    ...\n'
        '@__name\ndef no_nm():\n    ...\n'
        'def bad_s(x: Int) abi("fastcall") -> Int:\n    return x\n'
        "def bad_m(x: Int) abi(.fastcall) -> Int:\n    return x\n"
        "def bad_i(x: Int) abi(1) -> Int:\n    return x\n"
        "def bad_r(x: Int) raises abi(CallingConvention.c) -> Int:\n    return x\n"
        'def ok_c(x: Int) abi("C") -> Int:\n    return x\n'
        "def ok_m(x: Int) abi(.mojo) -> Int:\n    return x\n"
    )
    var res = _check_src("/tmp/d2_exp_abi.mojo", src)
    assert_true(_has_diag(res, Severity.WARNING, "@export requires an explicit 'abi()' effect"))
    assert_true(_has_diag(res, Severity.ERROR, "invalid re-export of my_foo"))
    assert_true(_has_note(res, "previous export here"))
    assert_true(_has_diag(res, Severity.WARNING, 'ABI="C" is deprecated; use abi("C") instead'))
    assert_true(_has_diag(res, Severity.ERROR, "my+foo is not a valid C identifier"))
    assert_true(_has_diag(res, Severity.ERROR, "conflicting linkage name"))
    assert_true(_has_diag(res, Severity.ERROR, "@__name must have at least 1 argument"))
    assert_true(_has_diag(res, Severity.ERROR, "StringLiteral[\"fastcall\"]"))
    assert_true(_has_diag(res, Severity.ERROR, "'CallingConvention' value has no attribute 'fastcall'"))
    assert_true(_has_diag(res, Severity.ERROR, "IntLiteral[1]"))
    assert_true(_has_diag(res, Severity.ERROR, "'abi(\"C\")' function may not be marked 'raises'"))


def test_dead_code_warnings_and_comptime_ternary_skip() raises:
    var src = String(
        "comptime ct_ok = 1 if False else 0\n"
        "def raising_int() raises -> Int:\n    return 1\n"
        "def raising_bool() raises -> Bool:\n    return True\n"
        "def test():\n"
        "    _ = 0 and 1\n"
        "    _ = 1 or 0\n"
        "    _ = 0 or 1\n"
        "    _ = 1 and 0\n"
        "    _ = 1 if 1 else 0\n"
        "    _ = 1 if 0 else 0\n"
        "    if 0:\n"
        "        _ = raising_int()\n"
        "    elif 0:\n"
        "        _ = raising_int()\n"
        "    elif 1:\n"
        "        pass\n"
        "    _ = 0 and raising_bool()\n"
    )
    var res = _check_src("/tmp/d2_dead.mojo", src)
    assert_true(_has_diag(res, Severity.WARNING, "unreachable code on right side of 'False and ...'"))
    assert_true(_has_diag(res, Severity.WARNING, "unreachable code on right side of 'True or ...'"))
    assert_true(_has_diag(res, Severity.WARNING, "constant value on left side of 'False or ...'"))
    assert_true(_has_diag(res, Severity.WARNING, "constant value on left side of 'True and ...'"))
    assert_true(_has_diag(res, Severity.WARNING, "right hand side expression of 'if True' is dead"))
    assert_true(_has_diag(res, Severity.WARNING, "left hand side expression of 'if False' is dead"))
    assert_true(_has_diag(res, Severity.WARNING, "'if' condition always evaluates to 'False'; 'if' branch is unreachable"))
    assert_true(_has_diag(res, Severity.WARNING, "'if' condition always evaluates to 'True'; 'else' branch is unreachable"))
    assert_true(res.diags.error_count() == 0)

    var ct_only = String("comptime x = 1 if False else 0\ncomptime y = 2 if True else 3\n")
    var ct_res = _check_src("/tmp/d2_dead_ct.mojo", ct_only)
    assert_true(ct_res.diags.warning_count() == 0)
    assert_true(ct_res.diags.error_count() == 0)


def test_explicit_materialization_and_address_space() raises:
    var src = String(
        "struct NonEM(Movable where False):\n"
        "    def __init__(out self):\n        pass\n"
        "struct TrivialTable(Copyable):\n"
        "    def __init__(out self):\n        pass\n"
        "struct NonTrivialTable(Copyable):\n"
        "    def __init__(out self):\n        pass\n"
        "    def __init__(out self, *, copy: Self):\n        pass\n"
        "def f1(x: NonEM = NonEM()):\n    pass\n"
        "def f2(t: TrivialTable):\n    pass\n"
        "def f3(t: NonTrivialTable):\n    pass\n"
        "def run_mat():\n"
        "    f1()\n"
        "    comptime x = NonEM()\n"
        "    f1(x)\n"
        "    comptime t1 = TrivialTable()\n"
        "    f2(t1)\n"
        "    comptime t2 = NonTrivialTable()\n"
        "    f3(t2)\n"
        "struct HasDeinit:\n"
        "    var x: Int\n"
        "    def __deinit__(deinit self):\n        pass\n"
        "struct SharedOnly:\n"
        "    var x: Int\n"
        "    def __init__(out[AddressSpace.shared] self):\n"
        "        self.x = 0\n"
        "def bad_as():\n"
        "    @__address_space(.shared)\n"
        "    var d: HasDeinit\n"
        "    var a = SharedOnly()\n"
        "    @__address_space(.local)\n"
        "    var b = SharedOnly()\n"
    )
    var res = _check_src("/tmp/d2_mat_as.mojo", src)
    assert_true(_has_diag(res, Severity.ERROR, "cannot materialize comptime value of type 'NonEM'"))
    assert_true(_has_diag(res, Severity.ERROR, "cannot materialize comptime value of type 'TrivialTable'"))
    assert_true(_has_diag(res, Severity.ERROR, "cannot materialize comptime value of type 'NonTrivialTable'"))
    assert_true(_has_note(res, "use 'materialize' to materialize into a mutable stack object"))
    assert_true(_has_note(res, "or use 'global_constant' to materialize into global constant memory"))
    assert_true(_has_diag(res, Severity.ERROR, "must have a trivially deinitable type, not 'HasDeinit'"))
    assert_true(_has_diag(res, Severity.ERROR, "address space '0' with an initializer for address space '2'"))
    assert_true(_has_diag(res, Severity.ERROR, "address space '4' with an initializer for address space '2'"))
    var ok_mat = _check_src(
        "/tmp/d2_mat_ok.mojo",
        String(
            "struct NonEM(Movable where False):\n"
            "    def __init__(out self):\n        pass\n"
            "def f1(x: NonEM = NonEM()):\n    pass\n"
            "def run_ok():\n    f1()\n"
        ),
    )
    assert_true(ok_mat.diags.error_count() == 0)


def test_fixit_materialize_anchors_arg_not_call() raises:
    var src = String(
        "struct NonEM(Movable where False):\n"
        "    def __init__(out self):\n        pass\n"
        "def func(x: NonEM):\n    pass\n"
        "def main():\n"
        "    comptime x = NonEM()\n"
        "    func(x)\n"
    )
    var res = _check_src("/tmp/d2_mat_fixit.mojo", src)
    assert_true(_has_diag(res, Severity.ERROR, "cannot materialize comptime value of type 'NonEM'"))
    assert_true(_has_fixit(res, "materialize[x]()"))
    # Line 8 is `    func(x)` (cols 5..12); arg `x` is at col 10..11.
    var json_out = res.diags.render_modular_json()
    assert_true('"start":{"column":10,"line":8}' in json_out)
    assert_true('"end":{"column":11,"line":8}' in json_out)
    assert_true(not ('"start":{"column":5,"line":8},"text":"materialize[x]()"' in json_out))


def test_live_if_true_and_1_raises_not_suppressed() raises:
    var s1 = String(
        "def r() raises -> Int:\n    return 1\n"
        "def f1():\n    if 1:\n        raise Error(\"boom\")\n"
    )
    var r1 = _check_src("/tmp/d2_live_if1_raise.mojo", s1)
    assert_true(r1.diags.error_count() == 1)

    var s2 = String(
        "def r() raises -> Int:\n    return 1\n"
        "def f2():\n    if True:\n        _ = r()\n"
    )
    var r2 = _check_src("/tmp/d2_live_iftrue_call.mojo", s2)
    assert_true(r2.diags.error_count() == 1)
    assert_true(_has_diag(r2, Severity.ERROR, "cannot call function that may raise"))

    var s3 = String(
        "def r() raises -> Int:\n    return 1\n"
        "def f3(cond: Bool):\n    if 1:\n        if cond:\n            _ = r()\n"
    )
    var r3 = _check_src("/tmp/d2_live_if1_nested.mojo", s3)
    assert_true(r3.diags.error_count() == 1)

    var s4 = String(
        "def r() raises -> Int:\n    return 1\n"
        "def f4():\n"
        "    if 1:\n        raise Error(\"live\")\n"
        "    else:\n        raise Error(\"dead\")\n"
        "    if 0:\n        raise Error(\"dead0\")\n"
    )
    var r4 = _check_src("/tmp/d2_live_if1_dead_else.mojo", s4)
    assert_true(r4.diags.error_count() == 1)
    var idxs4 = r4.diags.ordered_deduplicated_indices()
    var saw_line5 = False
    for i in range(len(idxs4)):
        ref d = r4.diags.records[idxs4[i]]
        if d.severity == Severity.ERROR and d.span.line == UInt32(5):
            saw_line5 = True
    assert_true(saw_line5)


def test_chained_short_circuit_booleans() raises:
    var s_and = String(
        "def r() raises -> Bool:\n    return True\n"
        "def f():\n    _ = 0 and r() and r()\n"
    )
    var r_and = _check_src("/tmp/d2_chain_and.mojo", s_and)
    assert_true(r_and.diags.error_count() == 0)
    assert_true(_has_diag(r_and, Severity.WARNING, "unreachable code on right side of 'False and ...'"))

    var s_or = String(
        "def r() raises -> Bool:\n    return True\n"
        "def f():\n    _ = 1 or r() or r()\n"
    )
    var r_or = _check_src("/tmp/d2_chain_or.mojo", s_or)
    assert_true(r_or.diags.error_count() == 0)
    assert_true(_has_diag(r_or, Severity.WARNING, "unreachable code on right side of 'True or ...'"))

    var s_mix = String(
        "def r() raises -> Bool:\n    return True\n"
        "def f():\n    _ = 0 and r() or r()\n"
    )
    var r_mix = _check_src("/tmp/d2_chain_mix.mojo", s_mix)
    assert_true(r_mix.diags.error_count() == 1)
    assert_true(_has_diag(r_mix, Severity.ERROR, "cannot call function that may raise"))


def test_ref_arg_addr_space_index_and_kwargs() raises:
    var ok_src = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "def takes_second_local(a: Int, ref[_, AddressSpace.local] b: S):\n    pass\n"
        "def ok(i: Int):\n"
        "    @__address_space(.local)\n"
        "    var ok_local = S()\n"
        "    takes_second_local(i, ok_local)\n"
        "    takes_second_local(b=ok_local, a=i)\n"
    )
    var r_ok = _check_src("/tmp/d2_ref_as_ok.mojo", ok_src)
    assert_true(r_ok.diags.error_count() == 0)

    var bad_src = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "def takes_second_local(a: Int, ref[_, AddressSpace.local] b: S):\n    pass\n"
        "def bad(i: Int):\n"
        "    var bad_default = S()\n"
        "    takes_second_local(i, bad_default)\n"
    )
    var r_bad = _check_src("/tmp/d2_ref_as_bad.mojo", bad_src)
    assert_true(_has_diag(r_bad, Severity.ERROR, "cannot be converted from 'S' to ref 'S'"))
    assert_true(not _has_diag(r_bad, Severity.ERROR, "from 'Int' to ref 'Int'"))

    var bad_kw = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "def takes_second_local(a: Int, ref[_, AddressSpace.local] b: S):\n    pass\n"
        "def bad(i: Int):\n"
        "    var bad_default = S()\n"
        "    takes_second_local(b=bad_default, a=i)\n"
    )
    var r_bad_kw = _check_src("/tmp/d2_ref_as_bad_kw.mojo", bad_kw)
    assert_true(_has_diag(r_bad_kw, Severity.ERROR, "cannot be converted from 'S' to ref 'S'"))


def test_doc_inline_export_tw_where_and_floating_decs() raises:
    var di_def = _check_src("/tmp/d2_di_def.mojo", String("@__doc_inline\ndef f():\n    pass\n"))
    assert_true(_has_diag(di_def, Severity.ERROR, "@__doc_inline is only supported on import statements"))
    var di_st = _check_src("/tmp/d2_di_st.mojo", String("@__doc_inline\nstruct S:\n    var x: Int\n"))
    assert_true(_has_diag(di_st, Severity.ERROR, "@__doc_inline is only supported on import statements"))
    var di_arg = _check_src("/tmp/d2_di_arg.mojo", String("@__doc_inline(123)\nfrom std.math import abs\n"))
    assert_true(_has_diag(di_arg, Severity.ERROR, "@__doc_inline does not accept arguments"))

    var exp_c = _check_src(
        "/tmp/d2_exp_c.mojo",
        String('@export("not-a-c-id")\ndef f() abi("C"):\n    ...\n'),
    )
    assert_true(_has_diag(exp_c, Severity.ERROR, "not-a-c-id is not a valid C identifier"))

    var exp_nm_dup = _check_src(
        "/tmp/d2_exp_nm_dup.mojo",
        String(
            '@export\n@__name("dup")\ndef f1() abi(.c):\n    ...\n'
            '@export("dup")\ndef f2() abi(.c):\n    ...\n'
        ),
    )
    assert_true(_has_diag(exp_nm_dup, Severity.ERROR, "invalid re-export of dup"))

    var exp_mojo_raises = _check_src(
        "/tmp/d2_exp_mr.mojo",
        String(
            '@export("dup_r")\ndef f1() raises abi("Mojo"):\n    ...\n'
            '@export("dup_r")\ndef f2() abi("Mojo"):\n    ...\n'
        ),
    )
    assert_true(_has_diag(exp_mojo_raises, Severity.ERROR, "invalid re-export of dup_r"))

    var tw_false = _check_src(
        "/tmp/d2_tw_f.mojo",
        String("@__transparent_wrapper\nstruct W[T: AnyType](RegisterPassable where False):\n    var v: Int\n"),
    )
    assert_true(
        _has_diag(
            tw_false,
            Severity.ERROR,
            "@__transparent_wrapper is only valid on structs that unconditionally conform to 'RegisterPassable'",
        )
    )
    var tw_cond = _check_src(
        "/tmp/d2_tw_c.mojo",
        String("@__transparent_wrapper\nstruct W[T: AnyType](RegisterPassable where T is Int):\n    var v: Int\n"),
    )
    assert_true(
        _has_diag(
            tw_cond,
            Severity.ERROR,
            "@__transparent_wrapper is only valid on structs that unconditionally conform to 'RegisterPassable'",
        )
    )

    var w_bad = _check_src(
        "/tmp/d2_where_bad.mojo",
        String(
            "def bad_where[T: AnyType, U: AnyType]() where is_trivially_deinitable[U]:\n"
            "    @__address_space(.local)\n"
            "    var x: T\n"
        ),
    )
    assert_true(_has_diag(w_bad, Severity.ERROR, "must have a trivially deinitable type"))

    var w_ok = _check_src(
        "/tmp/d2_where_ok.mojo",
        String(
            "def ok_where[T: AnyType, U: AnyType]() where is_trivially_deinitable[T]:\n"
            "    @__address_space(.local)\n"
            "    var x: T\n"
        ),
    )
    assert_true(w_ok.diags.error_count() == 0)

    var sl = _check_src("/tmp/d2_sameline.mojo", String("@always_inline def f(): pass\n"))
    assert_true(_has_diag(sl, Severity.ERROR, "decorators must be on their own line"))

    var eof_m = _check_src("/tmp/d2_eof_m.mojo", String("@always_inline\n"))
    assert_true(_has_diag(eof_m, Severity.ERROR, "decorator must be followed by a definition"))

    var eof_s = _check_src("/tmp/d2_eof_s.mojo", String("struct S:\n    var x: Int\n    @always_inline\n"))
    assert_true(_has_diag(eof_s, Severity.ERROR, "decorator must be followed by a definition"))


def test_ref_arg_addr_space_overloads_b1() raises:
    var ov_ok_1 = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "def foo(a: Int, ref[_, AddressSpace.local] b: S):\n    pass\n"
        "def foo(a: Int, b: Int):\n    pass\n"
        "def test(i: Int, j: Int):\n"
        "    foo(i, j)\n"
        "    foo(b=j, a=i)\n"
    )
    var r1 = _check_src("/tmp/d2_b1_ov1.mojo", ov_ok_1)
    assert_true(r1.diags.error_count() == 0)

    var ov_ok_2 = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "def foo(a: Int, b: Int):\n    pass\n"
        "def foo(a: Int, ref[_, AddressSpace.local] b: S):\n    pass\n"
        "def test(i: Int, j: Int):\n"
        "    foo(i, j)\n"
        "    foo(b=j, a=i)\n"
    )
    var r2 = _check_src("/tmp/d2_b1_ov2.mojo", ov_ok_2)
    assert_true(r2.diags.error_count() == 0)

    var ov_bad = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "def foo(a: Int, b: Int):\n    pass\n"
        "def foo(a: Int, ref[_, AddressSpace.local] b: S):\n    pass\n"
        "def test(i: Int):\n"
        "    var bad = S()\n"
        "    foo(i, i)\n"
        "    foo(i, bad)\n"
    )
    var r_bad = _check_src("/tmp/d2_b1_ov_bad.mojo", ov_bad)
    assert_true(r_bad.diags.error_count() == 1)
    assert_true(_has_diag(r_bad, Severity.ERROR, "cannot be converted from 'S' to ref 'S'"))
    assert_true(not _has_diag(r_bad, Severity.ERROR, "from 'Int' to ref 'Int'"))

    var ov_kw_arity = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "def foo(ref[_, AddressSpace.local] a: S):\n    pass\n"
        "def foo(b: Int, a: S):\n    pass\n"
        "def test():\n"
        "    var s = S()\n"
        "    foo(b=1, a=s)\n"
    )
    var r_kw = _check_src("/tmp/d2_b1_kw_arity.mojo", ov_kw_arity)
    assert_true(r_kw.diags.error_count() == 0)


def test_ref_arg_addr_space_methods_b2() raises:
    var src_ok = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "struct Host:\n"
        "    var v: Int\n"
        "    def __init__(out self):\n        self.v = 0\n"
        "    def take_local(self, a: Int, ref[_, AddressSpace.local] b: S):\n        pass\n"
        "    @staticmethod\n"
        "    def take_s(a: Int, ref[_, AddressSpace.local] b: S):\n        pass\n"
        "def ok(i: Int):\n"
        "    var h = Host()\n"
        "    @__address_space(.local)\n"
        "    var l = S()\n"
        "    h.take_local(i, l)\n"
        "    h.take_local(b=l, a=i)\n"
        "    Host.take_s(i, l)\n"
    )
    var r_ok = _check_src("/tmp/d2_b2_ok.mojo", src_ok)
    assert_true(r_ok.diags.error_count() == 0)

    var src_bad = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "struct Host:\n"
        "    var v: Int\n"
        "    def __init__(out self):\n        self.v = 0\n"
        "    def take_local(self, a: Int, ref[_, AddressSpace.local] b: S):\n        pass\n"
        "    @staticmethod\n"
        "    def take_s(a: Int, ref[_, AddressSpace.local] b: S):\n        pass\n"
        "def bad(i: Int):\n"
        "    var h = Host()\n"
        "    var bad_d = S()\n"
        "    h.take_local(i, bad_d)\n"
        "    h.take_local(b=bad_d, a=i)\n"
        "    Host.take_s(i, bad_d)\n"
    )
    var r_bad = _check_src("/tmp/d2_b2_bad.mojo", src_bad)
    assert_true(r_bad.diags.error_count() == 3)
    assert_true(_has_diag(r_bad, Severity.ERROR, "cannot be converted from 'S' to ref 'S'"))

    var src_two = String(
        "struct S:\n    var x: Int\n    def __init__(out self):\n        self.x = 0\n"
        "struct A:\n"
        "    var v: Int\n"
        "    def __init__(out self):\n        self.v = 0\n"
        "    def take(self, a: Int, ref[_, AddressSpace.local] b: S):\n        pass\n"
        "struct B:\n"
        "    var v: Int\n"
        "    def __init__(out self):\n        self.v = 0\n"
        "    def take(self, a: Int, ref[_, AddressSpace.shared] b: S):\n        pass\n"
        "def f(i: Int):\n"
        "    var a = A()\n"
        "    var b = B()\n"
        "    @__address_space(.local)\n"
        "    var l = S()\n"
        "    @__address_space(.shared)\n"
        "    var sh = S()\n"
        "    a.take(i, l)\n"
        "    b.take(i, sh)\n"
        "    a.take(i, sh)\n"
        "    b.take(i, l)\n"
    )
    var r_two = _check_src("/tmp/d2_b2_two.mojo", src_two)
    assert_true(r_two.diags.error_count() == 2)
    assert_true(_has_note(r_two, "operand address space '2' doesn't match expected address space '4'"))
    assert_true(_has_note(r_two, "operand address space '4' doesn't match expected address space '2'"))


def test_name_above_bare_export_b3() raises:
    var dup1 = _check_src(
        "/tmp/d2_b3_dup1.mojo",
        String(
            '@__name("dup_nm")\n@export\ndef f1() abi(.c):\n    pass\n'
            '@export("dup_nm")\ndef f2() abi(.c):\n    pass\n'
        ),
    )
    assert_true(_has_diag(dup1, Severity.ERROR, "invalid re-export of dup_nm"))

    var dup2 = _check_src(
        "/tmp/d2_b3_dup2.mojo",
        String(
            '@__name("dup_nm")\n@export\ndef f1() abi(.c):\n    pass\n'
            '@__name("dup_nm")\n@export\ndef f2() abi(.c):\n    pass\n'
        ),
    )
    assert_true(_has_diag(dup2, Severity.ERROR, "invalid re-export of dup_nm"))

    var bad_cid = _check_src(
        "/tmp/d2_b3_cid.mojo",
        String('@__name("bad-id")\n@export\ndef f1() abi(.c):\n    pass\n'),
    )
    assert_true(_has_diag(bad_cid, Severity.ERROR, "bad-id is not a valid C identifier"))


def test_module_and_struct_compound_decorators_b4() raises:
    var m_if = _check_src("/tmp/d2_b4_m_if.mojo", String("@always_inline\nif True:\n    pass\n"))
    assert_true(_has_diag(m_if, Severity.ERROR, "'if' statement does not support decorators"))
    var m_for = _check_src("/tmp/d2_b4_m_for.mojo", String("@always_inline\nfor i in range(3):\n    pass\n"))
    assert_true(_has_diag(m_for, Severity.ERROR, "'for' statement does not support decorators"))
    var m_while = _check_src("/tmp/d2_b4_m_while.mojo", String("@always_inline\nwhile False:\n    pass\n"))
    assert_true(_has_diag(m_while, Severity.ERROR, "'while' statement does not support decorators"))
    var m_try = _check_src("/tmp/d2_b4_m_try.mojo", String("@always_inline\ntry:\n    pass\nexcept:\n    pass\n"))
    assert_true(_has_diag(m_try, Severity.ERROR, "'try' statement does not support decorators"))
    var m_ct_if = _check_src("/tmp/d2_b4_m_ctif.mojo", String("@always_inline\ncomptime if True:\n    pass\n"))
    assert_true(_has_diag(m_ct_if, Severity.ERROR, "'if' statement does not support decorators"))

    var s_if = _check_src("/tmp/d2_b4_s_if.mojo", String("struct S:\n    var x: Int\n    @always_inline\n    if True:\n        pass\n"))
    assert_true(_has_diag(s_if, Severity.ERROR, "'if' statement does not support decorators"))
    var s_ct_if = _check_src("/tmp/d2_b4_s_ctif.mojo", String("struct S:\n    var x: Int\n    @always_inline\n    comptime if True:\n        pass\n"))
    assert_true(_has_diag(s_ct_if, Severity.ERROR, "'if' statement does not support decorators"))


def test_dead_elif_and_call_arg_int_literal_nb() raises:
    var dead_elif = _check_src(
        "/tmp/d2_nb1.mojo",
        String(
            "def r() raises -> Bool:\n    return True\n"
            "def f():\n"
            "    if 1:\n        pass\n"
            "    elif r():\n        raise Error(\"dead\")\n"
        ),
    )
    assert_true(dead_elif.diags.error_count() == 0)

    var dep_call = _check_src(
        "/tmp/d2_nb2.mojo",
        String(
            "struct W:\n"
            "    var x: Int\n"
            "    @implicit(deprecated=True)\n"
            "    def __init__(out self, x: Int):\n        self.x = x\n"
            "def take(w: W):\n    pass\n"
            "def f():\n"
            "    take(42)\n"
        ),
    )
    assert_true(_has_diag(dep_call, Severity.WARNING, "deprecated implicit conversion from 'IntLiteral[42]' to 'W'"))


def test_implicit_init_non_self_out_arg() raises:
    var ok_src = String(
        "struct DepValue[a: Int](Movable where False):\n"
        "    pass\n"
        "struct DepUser[b: Int](Movable where False):\n"
        "    @implicit\n"
        "    def __init__[x: Int](value: DepValue[x], out result: DepUser[x+1]):\n"
        "        pass\n"
    )
    var ok_res = _check_src("/tmp/d2_impl_out_ok.mojo", ok_src)
    assert_true(ok_res.diags.error_count() == 0, "non-self out arg must not count as extra positional arg")

    var bad_src = String(
        "struct TwoArg(Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out result: Self, a: Int, b: Int):\n"
        "        pass\n"
    )
    var bad_res = _check_src("/tmp/d2_impl_out_bad.mojo", bad_src)
    assert_true(
        _has_diag(
            bad_res,
            Severity.ERROR,
            "'@implicit' initializers must accept a single positional argument value",
        ),
        "two positional args with non-self out must still emit E_DECORATOR",
    )


def main() raises:
    var r = TestRunner("test_decorators_d2")
    r.run("test_del_deprecation_and_json_fixit", test_del_deprecation_and_json_fixit)
    r.run("test_align_decorator", test_align_decorator)
    r.run("test_annotation_and_transparent_wrapper", test_annotation_and_transparent_wrapper)
    r.run("test_export_name_and_abi", test_export_name_and_abi)
    r.run("test_dead_code_warnings_and_comptime_ternary_skip", test_dead_code_warnings_and_comptime_ternary_skip)
    r.run("test_explicit_materialization_and_address_space", test_explicit_materialization_and_address_space)
    r.run("test_fixit_materialize_anchors_arg_not_call", test_fixit_materialize_anchors_arg_not_call)
    r.run("test_live_if_true_and_1_raises_not_suppressed", test_live_if_true_and_1_raises_not_suppressed)
    r.run("test_chained_short_circuit_booleans", test_chained_short_circuit_booleans)
    r.run("test_ref_arg_addr_space_index_and_kwargs", test_ref_arg_addr_space_index_and_kwargs)
    r.run("test_doc_inline_export_tw_where_and_floating_decs", test_doc_inline_export_tw_where_and_floating_decs)
    r.run("test_ref_arg_addr_space_overloads_b1", test_ref_arg_addr_space_overloads_b1)
    r.run("test_ref_arg_addr_space_methods_b2", test_ref_arg_addr_space_methods_b2)
    r.run("test_name_above_bare_export_b3", test_name_above_bare_export_b3)
    r.run("test_module_and_struct_compound_decorators_b4", test_module_and_struct_compound_decorators_b4)
    r.run("test_dead_elif_and_call_arg_int_literal_nb", test_dead_elif_and_call_arg_int_literal_nb)
    r.run("test_implicit_init_non_self_out_arg", test_implicit_init_non_self_out_arg)
    r.finish()
