"""Unit tests for M4 D3: closures, capture lists, function effects, `__accesses`,
partial lambdas, marker trait refinements, explicit `def(...)` conformance,
`abi("C")` rules, and `matchFunctionTypes`.

All end-to-end checks run with `enable_lints = False` to confirm D3 semantics
are always-on (not gated behind lint flags). Uses package-root imports only.
"""

from _harness import TestRunner, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.sema_expr import (
    are_argument_accesses_subtype,
    can_rebind_closure_convention,
    match_fn_type_sigs,
    parse_partial_lambda_sig,
)
from mo_v4.sig import (
    ABI_C,
    CLOSURE_CONV_IMM,
    CLOSURE_CONV_MUT,
    NESTED_ORIGINS_READ_NONE,
    NESTED_ORIGINS_READ_ONLY,
    format_variadic_elem_type,
    parse_fn_type_sig,
    print_fn_type_sig,
)


def _check_always_on(path: String, source: String) -> FileDiagnostics:
    var cfg = CheckerConfig()
    cfg.enable_lints = False
    var engine = CheckerEngine(cfg^)
    var fid = engine.file_id_for_path(path)
    return engine.check_single_file_text(fid, source, UInt64(1), path)


def _check_with_lints(path: String, source: String) -> FileDiagnostics:
    var cfg = CheckerConfig()
    cfg.enable_lints = True
    var engine = CheckerEngine(cfg^)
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


def _error_count(res: FileDiagnostics) -> Int:
    var cnt = 0
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        if res.diags.records[indices[i]].severity == Severity.ERROR:
            cnt += 1
    return cnt


def _assert_eq_str(a: String, b: String, msg: String) raises:
    assert_true(a == b, String(msg, " (got '", a, "', want '", b, "')"))


def _assert_eq_int(a: Int, b: Int, msg: String) raises:
    assert_true(
        a == b, String(msg, " (got ", String(a), ", want ", String(b), ")")
    )


def test_sig_fn_type_roundtrip() raises:
    var s1 = parse_fn_type_sig(
        String("def foo(a: Int, b: Bool) raises thin -> Int")
    )
    assert_true(Bool(s1), "parse thin raises fn type")
    _assert_eq_str(
        print_fn_type_sig(s1.value()),
        String("def foo(a: Int, b: Bool) raises thin -> Int"),
        "print thin raises fn type",
    )

    var s2 = parse_fn_type_sig(String("def(Int) thin abi(.c) -> Int"))
    assert_true(Bool(s2), "parse abi(.c) thin")
    assert_true(s2.value().abi_kind == ABI_C, "abi_kind is ABI_C")
    _assert_eq_str(
        print_fn_type_sig(s2.value()),
        String('def(Int) abi("C") thin -> Int'),
        'abi("C") prints before thin',
    )

    var s3 = parse_fn_type_sig(String("def(*args: * ArgTypes) thin -> None"))
    assert_true(Bool(s3), "parse pack variadic")
    _assert_eq_str(
        print_fn_type_sig(s3.value()),
        String("def(*args: *ArgTypes) thin -> None"),
        "compact *ArgTypes spacing",
    )

    var s4 = parse_fn_type_sig(String("Some[RegisterPassable & def() -> None]"))
    assert_true(Bool(s4), "parse Some intersection")
    assert_true(s4.value().is_some_wrapped, "is_some_wrapped")
    _assert_eq_int(
        len(s4.value().extra_intersection_traits), 1, "one extra trait"
    )
    _assert_eq_str(
        format_variadic_elem_type(String("type_of(MyStruct)")),
        String("AnyStruct[MyStruct]"),
        "type_of formats as AnyStruct",
    )


def test_match_fn_types_and_accesses() raises:
    assert_true(
        not can_rebind_closure_convention(CLOSURE_CONV_MUT, CLOSURE_CONV_IMM),
        "mut closure cannot rebind to imm",
    )
    assert_true(
        can_rebind_closure_convention(CLOSURE_CONV_IMM, CLOSURE_CONV_IMM),
        "imm closure rebinds to imm",
    )

    var a_alpha = (
        parse_fn_type_sig(
            String("def[w: Int](v: SIMD[.uint32, w]) -> SIMD[.uint32, w]")
        )
        .value()
        .copy()
    )
    var b_alpha = (
        parse_fn_type_sig(
            String("def[n: Int](v: SIMD[.uint32, n]) -> SIMD[.uint32, n]")
        )
        .value()
        .copy()
    )
    assert_true(
        match_fn_type_sigs(a_alpha, b_alpha).matched,
        "alpha-equivalent generic params match",
    )

    var ro_fn = (
        parse_fn_type_sig(
            String(
                'def(Int) thin __accesses("__unsafe_nested_origins_read_only")'
                " -> Int"
            )
        )
        .value()
        .copy()
    )
    var rn_fn = (
        parse_fn_type_sig(
            String(
                'def(Int) thin __accesses("__unsafe_nested_origins_read_none")'
                " -> Int"
            )
        )
        .value()
        .copy()
    )
    assert_true(
        ro_fn.nested_origin_access == NESTED_ORIGINS_READ_ONLY,
        "parsed read_only",
    )
    assert_true(
        rn_fn.nested_origin_access == NESTED_ORIGINS_READ_NONE,
        "parsed read_none",
    )
    var ro_vs_rn = match_fn_type_sigs(ro_fn, rn_fn)
    assert_true(not ro_vs_rn.matched, "read_only cannot pass to read_none")
    assert_true(
        "function may access nested origins" in ro_vs_rn.reason,
        "nested origin mismatch reason",
    )

    var mut_all = (
        parse_fn_type_sig(String("def(mut p: Point) thin -> None"))
        .value()
        .copy()
    )
    var imm_x = (
        parse_fn_type_sig(
            String("def(mut p: Point) thin __accesses(imm p.x) -> None")
        )
        .value()
        .copy()
    )
    assert_true(
        not are_argument_accesses_subtype(mut_all, 0, imm_x, 0),
        "unrestricted not subtype of imm p.x",
    )
    assert_true(
        are_argument_accesses_subtype(imm_x, 0, mut_all, 0),
        "imm p.x is subtype of unrestricted",
    )

    var lam_imp = (
        parse_partial_lambda_sig(String("lambda (s: String) -> String"))
        .value()
        .copy()
    )
    assert_true(
        not lam_imp.args[0].has_explicit_conv, "implicit lambda arg conv"
    )
    var lam_exp = (
        parse_partial_lambda_sig(String("lambda (mut x)")).value().copy()
    )
    assert_true(lam_exp.args[0].has_explicit_conv, "explicit lambda arg conv")
    var lam_bare = (
        parse_partial_lambda_sig(String("lambda x, -> Int")).value().copy()
    )
    _assert_eq_int(len(lam_bare.args), 1, "bare lambda arg parsed before ->")


def test_legacy_decorators_and_effects_always_on() raises:
    var src = """
def outer(x: Int):
    @__parameter
    def a() {var}:
        _ = x
    @parameter
    def b() {var}:
        _ = x
    @__copy_capture
    def c() {var}:
        _ = x
    @__move_capture
    def d() {var}:
        _ = x
    def e() escaping:
        pass
    def f() capturing:
        pass
    def g() register_passable -> Int:
        return 1
"""
    var res = _check_always_on(String("legacy.mojo"), String(src))
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("'@__parameter' closures are no longer supported"),
        ),
        "@__parameter error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("'@parameter' closures are no longer supported"),
        ),
        "@parameter error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("'@__copy_capture' is no longer supported"),
        ),
        "@__copy_capture error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("'@__move_capture' is no longer supported"),
        ),
        "@__move_capture error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("the 'escaping' function effect is no longer supported"),
        ),
        "escaping error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("the 'capturing' function effect is no longer supported"),
        ),
        "capturing error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.WARNING,
            String(
                "the 'register_passable' function effect is no longer supported"
            ),
        ),
        "register_passable warning",
    )


def test_capture_lists_and_recursion_and_abi() raises:
    var src = """
def test_caps(x: Int, imm_s: String):
    var m = 0
    def ok_mut() {mut m}:
        m += 1
    def ok_bare_move() {m^}:
        _ = m
    def bad_ref_caret() {ref m^}:
        pass
    def bad_read() {read x}:
        x = 5
    def bad_mut_rp() {mut x}:
        pass
    def bad_mut_immut() {mut imm_s}:
        pass
    def rec():
        rec()
    def c_cap() abi(.c) {imm x}:
        _ = x
"""
    var res = _check_always_on(String("caps.mojo"), String(src))
    assert_true(
        _has_diag(res, Severity.ERROR, String("'^' requires 'var' convention")),
        "ref m^ rejected",
    )
    assert_true(
        _has_diag(res, Severity.ERROR, String("'read' was removed; use 'imm'")),
        "read rejected",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("expression must be mutable in assignment"),
        ),
        "read stays imm",
    )
    assert_true(
        _has_diag(res, Severity.ERROR, String("register passible value 'x'")),
        "immutable RP mut error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("Cannot capture imm_s by mut because it could be immutable"),
        ),
        "immut by mut error",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String(
                "recursive references to nested functions are not supported"
            ),
        ),
        "nested recursion error",
    )
    assert_true(
        _has_note(res, String("nested function declared here")),
        "nested recursion note",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String('a abi("C") function cannot capture variables'),
        ),
        "abi C capture error",
    )


def test_accesses_and_explicit_conformance() raises:
    var src = """
comptime ExpandedImm = def(imm y: String) thin __accesses(mut y)

def bad_empty() __accesses():
    pass

def redef_fn(x: Int) -> Int:
    return x

def redef_fn(x: Int) abi(.c) -> Int:
    return x

struct BadCallable(def(String) -> Int):
    def __call__(self, x: String) -> Bool:
        return True

def good_fn():
    pass

def takes_plain(f: def() -> None):
    pass
"""
    var res = _check_always_on(String("acc.mojo"), String(src))
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String(
                "access specification may not expand the argument's default"
                " access"
            ),
        ),
        "expr-pos expanded access",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("'__accesses' requires at least one access specifier"),
        ),
        "empty accesses",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String(
                "redefinition of function 'redef_fn' with identical signature"
            ),
        ),
        "ABI-agnostic redef",
    )
    assert_true(
        _has_note(res, String("previous definition here")), "redef note"
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String(
                "'BadCallable' does not implement all requirements for"
                " 'def(String) -> Int'"
            ),
        ),
        "explicit fn trait conformance",
    )
    assert_true(
        _has_note(
            res,
            String(
                "no '__call__' candidates have type 'def(BadCallable, String)"
                " thin -> Int'"
            ),
        ),
        "expected __call__ note",
    )


def test_valid_closures_and_fn_types_clean() raises:
    var src = """
def take_cb[F: def(Int) -> Int](f: F) -> Int:
    return f(1)

def ok_caller():
    var k = 10
    def add_k(v: Int) {imm k} -> Int:
        return v + k
    _ = take_cb(add_k)
"""
    var res = _check_always_on(String("clean.mojo"), String(src))
    _assert_eq_int(_error_count(res), 0, "valid closure has zero errors")


def test_corpus_fp_regressions() raises:
    var src = """
struct ErrorEq[E: Equatable, origin: ImmOrigin](def(E) -> Bool, Movable):
    var _expected: Pointer[Self.E, Self.origin]
    def __init__(out self, ref[Self.origin] expected: Self.E):
        self._expected = Pointer(to=expected)
    def __call__(self, error: Self.E) -> Bool:
        return error == self._expected[]

struct GenSpan[T: AnyType, origin: Origin]:
    @__unsafe_nested_origins_read_only
    def __eq__(self, rhs: Self) -> Bool:
        return True

struct _ErasedW[origin: Origin]:
    pass

struct CbHolder[origin: Origin]:
    var _cb: def(ImmPointer[NoneType, _], var _ErasedW[_]) thin -> None
    def __init__(out self):
        def write_to(data: ImmPointer[NoneType, _], var writer: _ErasedW[_]):
            pass
        self._cb = write_to

trait OutputTr:
    pass

def refined_capture(output: Some[OutputTr]):
    comptime assert conforms_to(type_of(output), TrivialRegisterPassable)
    def inner() {var output}:
        _ = output
    _ = inner

def explicit_cap_default_imm(x: Int, y: Int):
    var acc = 0
    def step(i: Int) {x, y, mut}:
        acc += x + y + i
    step(1)

def comptime_if_outer_and_shadow(a: Int, b: Int):
    var array = 0
    def inner() -> Int:
        var array = 1
        comptime if a == 1:
            return array
        elif b == 2:
            return array
        comptime for k in range(2):
            def use_k() -> Int:
                return k
            _ = use_k()
        return array
    _ = inner()
    _ = array

def capturable_closure_vs_thin(k: Int):
    def helper() {imm k} -> Int:
        return k
    def outer() {var helper} -> Int:
        return helper()
    _ = outer()
"""
    var res = _check_always_on(String("corpus_fp_reg.mojo"), String(src))
    _assert_eq_int(
        _error_count(res), 0, "corpus FP regressions have zero errors"
    )
    var warn_cnt = 0
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        if res.diags.records[indices[i]].severity == Severity.WARNING:
            warn_cnt += 1
    _assert_eq_int(warn_cnt, 0, "corpus FP regressions have zero warnings")


def test_d3_fix2_soundness_and_fp_regressions() raises:
    # 1. Whole-token wildcard matching (arg & return): T vs Tuple, I vs Int, S vs String.
    var s_wild_bad = """
def apply_t[T: AnyType, F: def(Tuple[Int, Int]) thin -> None](f: F):
    pass
def apply_r[T: AnyType, F: def() thin -> Tuple[Int, Int]](f: F):
    pass
def apply_i[I: AnyType, F: def(Int) -> Int](f: F, x: I):
    pass
def apply_s[S: AnyType, F: def(String) -> Int](f: F, x: S):
    pass
def bad_str(s: String):
    pass
def bad_ret() -> String:
    return "oops"
def caller():
    apply_t(bad_str)
    apply_r(bad_ret)
    var k = 1
    def c_i(x: Int) {imm k} -> String:
        return String(x + k)
    def c_s(x: Bool) {imm k} -> Int:
        return k
    apply_i(c_i, 1)
    apply_s(c_s, 1)
"""
    var r_wild = _check_always_on(String("fix2_wild.mojo"), String(s_wild_bad))
    _assert_eq_int(
        _error_count(r_wild), 4, "wildcard substring false negatives rejected"
    )

    # 2. KW_LAMBDA capture save/restore + top-level brace scan.
    var s_lam = """
def take_cb[F: def() imm -> Int](f: F):
    pass
def take_fn(f: def(Int) -> Int):
    pass
def lam_ok():
    var x = 1
    take_cb(lambda () {x}: x)
    x = 2
    take_fn(lambda(a: Int = len("{read y}")): a)
"""
    var r_lam = _check_always_on(String("fix2_lam.mojo"), String(s_lam))
    _assert_eq_int(
        _error_count(r_lam),
        0,
        "lambda capture does not poison enclosing var or scan quotes",
    )

    # 3. Overloaded method lambda-return fallback respects arity & arg position.
    var s_ov = """
struct Runner:
    def __init__(out self):
        pass
    def run(mut self, f: def() -> None):
        pass
    def run[T: Copyable](mut self, x: T, f: def() -> Int):
        pass
def ok_ov():
    var r = Runner()
    var k = 1
    r.run(k, lambda () {k}: k + 1)
"""
    var r_ov = _check_always_on(String("fix2_ov.mojo"), String(s_ov))
    _assert_eq_int(
        _error_count(r_ov),
        0,
        "unrelated 1-arg run(None) does not reject 2-arg lambda",
    )

    # 4. Primitive marker fast-path restricted to the 6 marker traits + .call @implicit __init__ check.
    var s_mkr = """
trait Animal:
    pass
def fn_int(x: Int) -> Int:
    return x
def take_animals[ArgTypes: TypeList[Trait=Animal, ...], //, func: def(*args: *ArgTypes) thin -> Int]():
    pass
def dev_fn(a: Int, b: Bool) -> Int:
    return a
struct DevFn[*ArgTypes: TrivialRegisterPassable]:
    def __init__(out self):
        pass
    def call(self, *args: *Self.ArgTypes) -> Int:
        return 0
def compile_fn[ArgTypes: TypeList[Trait=TrivialRegisterPassable, ...], //, func: def(*args: *ArgTypes) thin -> Int]() -> DevFn[*ArgTypes]:
    return DevFn[*ArgTypes]()
def caller_mkr():
    take_animals[fn_int]()
    var t = compile_fn[dev_fn]()
    var v: Int = 99
    _ = t.call(42, v)
"""
    var r_mkr = _check_always_on(String("fix2_mkr.mojo"), String(s_mkr))
    var saw_animal_mismatch = False
    var mkr_idxs = r_mkr.diags.ordered_deduplicated_indices()
    for mi in range(len(mkr_idxs)):
        ref md = r_mkr.diags.records[mkr_idxs[mi]]
        if (
            md.severity == Severity.ERROR
            and md.code == "E_FN_TYPE_MISMATCH"
            and "Animal" in md.message
        ):
            saw_animal_mismatch = True
    assert_true(
        saw_animal_mismatch, "Animal rejects Int with E_FN_TYPE_MISMATCH"
    )
    assert_true(
        _has_diag(
            r_mkr,
            Severity.ERROR,
            String("cannot be converted from 'Int' to 'Bool'"),
        ),
        ".call rejects Int for Bool",
    )

    # 7a. _local_refined_traits rejects concrete NonCopy, branch leaks, and shadow leaks.
    var s_ref = """
struct NonCopy(Movable):
    var x: Int
    def __init__(out self, x: Int):
        self.x = x
def ref_concrete():
    var a = NonCopy(1)
    comptime assert conforms_to(type_of(a), TrivialRegisterPassable)
    def inner() {var a}:
        _ = a
def ref_branch(flag: Bool):
    var a: Some[SomeTr]
    if flag:
        comptime assert conforms_to(type_of(a), TrivialRegisterPassable)
    def inner() {var a}:
        _ = a
trait SomeTr:
    pass
def ref_shadow(flag: Bool):
    var a: Some[SomeTr]
    comptime assert conforms_to(type_of(a), TrivialRegisterPassable)
    if flag:
        var a = NonCopy(1)
        def inner() {var a}:
            _ = a
"""
    var r_ref = _check_always_on(String("fix2_ref.mojo"), String(s_ref))
    var ref_nc_cnt = 0
    var ref_idxs = r_ref.diags.ordered_deduplicated_indices()
    for ri in range(len(ref_idxs)):
        ref rd = r_ref.diags.records[ref_idxs[ri]]
        if (
            rd.severity == Severity.ERROR
            and "cannot capture a by copy because it is not copyable."
            in rd.message
        ):
            ref_nc_cnt += 1
    _assert_eq_int(
        ref_nc_cnt,
        3,
        (
            "refinement cannot override concrete NonCopy or leak across"
            " branch/shadow"
        ),
    )

    # 7b. dst_known_non_fn resolves comptime aliases.
    var s_alias = """
comptime MyInt = Int
def my_fn() -> None:
    pass
def alias_assign():
    var y: MyInt = my_fn
"""
    var r_alias = _check_always_on(String("fix2_alias.mojo"), String(s_alias))
    assert_true(
        _has_diag(r_alias, Severity.ERROR, String("cannot implicitly convert")),
        "comptime MyInt alias rejects fn value",
    )

    # 7c. Single-line nested closure returning captured closure call emits 0 errors.
    var s_1l = """
def f():
    var y = 1
    def helper() {imm y} -> Int: return y
    def g() {imm helper} -> Int: return helper()
"""
    var r_1l = _check_always_on(String("fix2_1l.mojo"), String(s_1l))
    _assert_eq_int(
        _error_count(r_1l),
        0,
        "single-line nested closure return helper() is clean",
    )

    # 8. Unreferenced comptime alias: parametric nested def stays clean, non-parametric diagnoses.
    var s_uct = """
trait MyIface:
    pass
def outer_p[T: MyIface](x: Int) -> Int:
    def inner_p[U: MyIface](a: U):
        comptime X = A
        pass
    return x
def outer_np():
    def inner_np():
        comptime BAD = totally_undefined_xyz
        pass
"""
    var r_uct = _check_always_on(String("fix2_uct.mojo"), String(s_uct))
    assert_true(
        _has_diag(r_uct, Severity.ERROR, String("totally_undefined_xyz")),
        "non-parametric unreferenced comptime alias diagnoses unknown",
    )
    assert_true(
        not _has_diag(r_uct, Severity.ERROR, String("'A'")),
        "parametric unreferenced comptime alias stays silent",
    )


def test_d2_fn_with_decorator_carryover() raises:
    var src = """
def f():
    var x = 1
    @always_inline
    with x:
        pass
"""
    var res = _check_with_lints(String("fix2_fn_with.mojo"), String(src))
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("'with' statement does not support decorators"),
        ),
        "fn-body @always_inline on with emits decorator error",
    )


def test_fn_type_arg_convention_subtyping() raises:
    var imm_fn = (
        parse_fn_type_sig(String("def(imm MemType) thin -> None"))
        .value()
        .copy()
    )
    var mut_fn = (
        parse_fn_type_sig(String("def(mut MemType) thin -> None"))
        .value()
        .copy()
    )
    var var_fn = (
        parse_fn_type_sig(String("def(var MemType) thin -> None"))
        .value()
        .copy()
    )
    assert_true(
        match_fn_type_sigs(imm_fn, mut_fn).matched,
        "def(imm T) -> None must convert to def(mut T) -> None",
    )
    assert_true(
        not match_fn_type_sigs(mut_fn, imm_fn).matched,
        "def(mut T) -> None must NOT convert to def(imm T) -> None",
    )
    assert_true(
        not match_fn_type_sigs(var_fn, mut_fn).matched,
        "def(var T) -> None must NOT convert to def(mut T) -> None",
    )
    assert_true(
        not match_fn_type_sigs(imm_fn, var_fn).matched,
        "def(imm T) -> None must NOT convert to def(var T) -> None",
    )


def test_accesses_comments_quotes_ws_and_spans() raises:
    # 1. Comment-only __accesses(...) must emit E_ACCESSES_EMPTY.
    var empty_src = String(
        "def f(x: Int) __accesses(\n"
        "    # just a comment, with ) inside\n"
        "):\n"
        "    _ = x\n"
    )
    var r_empty = _check_always_on(String("acc_empty.mojo"), empty_src)
    assert_true(
        _has_diag(
            r_empty,
            Severity.ERROR,
            String("'__accesses' requires at least one access specifier"),
        ),
        "comment-only __accesses must emit E_ACCESSES_EMPTY",
    )

    # 2. Leading/trailing comments with ',' and ')' + newline ws after permission keyword.
    var ok_src = String(
        "struct Pair:\n"
        "    var a: Int\n"
        "    var b: Int\n"
        "def g(mut p: Pair) __accesses(\n"
        "    # leading comment, with ) paren\n"
        "    mut\n"
        "    p.a # trailing comment, with ) paren\n"
        "    , read\n"
        "    p.b\n"
        "):\n"
        "    p.a = p.b\n"
    )
    var r_ok = _check_always_on(String("acc_ok.mojo"), ok_src)
    assert_true(
        not _has_diag(r_ok, Severity.ERROR, String("access")),
        "valid multiline commented __accesses must not emit access errors",
    )

    # 3. Span accuracy: leading/trailing comments must NOT widen E_ACCESSES_EXPAND span.
    var span_src = String(
        "def h(read a: Int) __accesses(\n"
        "    # leading comment\n"
        "    mut a # trailing comment\n"
        "):\n"
        "    _ = a\n"
    )
    var r_span = _check_always_on(String("acc_span.mojo"), span_src)
    var target = String("mut a")
    var expected_s_opt = span_src.find(target)
    assert_true(Bool(expected_s_opt), "target substring missing")
    var expected_s = UInt32(expected_s_opt.value())
    var expected_e = expected_s + UInt32(target.byte_length())
    var found_span_err = False
    var idxs = r_span.diags.ordered_deduplicated_indices()
    for i in range(len(idxs)):
        ref d = r_span.diags.records[idxs[i]]
        if d.code == "E_ACCESSES_EXPAND":
            found_span_err = True
            assert_true(
                d.span.start_byte == expected_s
                and d.span.end_byte == expected_e,
                String(
                    t"expected E_ACCESSES_EXPAND span"
                    t" {expected_s}..{expected_e}, got"
                    t" {d.span.start_byte}..{d.span.end_byte}"
                ),
            )
    assert_true(found_span_err, "expected E_ACCESSES_EXPAND diagnostic")

    # 4. Quoted '#' and ',' must stay intact; unknown annotation reports exact text.
    var q_src = String('def q(x: Int) __accesses("foo#bar,baz"):\n    _ = x\n')
    var r_q = _check_always_on(String("acc_quote.mojo"), q_src)
    assert_true(
        _has_diag(
            r_q,
            Severity.ERROR,
            String('unsupported experimental access set "foo#bar,baz"'),
        ),
        "quoted # and , in __accesses must not be stripped or split",
    )

    # 5. '__accesses()' inside comment or string before header must be ignored.
    var str_src = String(
        "# __accesses()\n"
        "def s(x: Int) -> StaticString:\n"
        '    return "__accesses()"\n'
    )
    var r_str = _check_always_on(String("acc_str.mojo"), str_src)
    assert_true(
        not _has_diag(r_str, Severity.ERROR, String("__accesses")),
        "__accesses() inside comment/string must be ignored",
    )

    # 6. Parity cases: comment_before_dot, nested_brackets_comma, bare_mut_comment, space_before_paren.
    var dot_src = String(
        "struct Pair:\n"
        "    var a: Int\n"
        "def f_dot(mut p: Pair) __accesses(mut p # c\n"
        ".a):\n"
        "    p.a = 1\n"
    )
    var r_dot = _check_always_on(String("acc_dot.mojo"), dot_src)
    assert_true(
        _has_diag(r_dot, Severity.ERROR, String("access origin")),
        "comment before dot in __accesses must emit E_ACCESSES_PATH",
    )

    var nest_src = String(
        "def f_nest(read a: List[Int], mut b: Int) __accesses(mut a[0, 1], read"
        " b):\n    _ = a\n    _ = b\n"
    )
    var r_nest = _check_always_on(String("acc_nest.mojo"), nest_src)
    assert_true(
        _has_diag(r_nest, Severity.ERROR, String("expand")),
        "nested bracket comma entry must still validate 'mut a[0, 1]'",
    )
    assert_true(
        not _has_diag(r_nest, Severity.ERROR, String("access origin")),
        "nested bracket comma entry must not trigger E_ACCESSES_PATH",
    )

    var bare_src = String(
        "def f_bare(mut a: Int) __accesses(mut # comment\n):\n    a = 1\n"
    )
    var r_bare = _check_always_on(String("acc_bare.mojo"), bare_src)
    assert_true(
        _has_diag(
            r_bare, Severity.ERROR, String("invalid __accesses entry 'mut'")
        ),
        "bare mut followed by comment must be rejected",
    )

    var sp_src = String(
        "def f_sp(read a: Int) __accesses (mut a):\n    _ = a\n"
    )
    var r_sp = _check_always_on(String("acc_sp.mojo"), sp_src)
    assert_true(
        _has_diag(r_sp, Severity.ERROR, String("expand")),
        "space before '(' in __accesses (mut a) must still be validated",
    )

    var unbal_src = String(
        "def f_unbal(mut a: List[Int], read b: Int) __accesses(mut a[0, )], mut"
        " b):\n    _ = a\n    _ = b\n"
    )
    var r_unbal = _check_always_on(String("acc_unbal.mojo"), unbal_src)
    assert_true(
        _has_diag(r_unbal, Severity.ERROR, String("access origin")),
        (
            "unbalanced ')' inside brackets must be rejected by"
            " validate_accesses_clause"
        ),
    )
    assert_true(
        _has_diag(r_unbal, Severity.ERROR, String("expand")),
        (
            "unbalanced ')' inside brackets must NOT truncate and drop sibling"
            " 'mut b'"
        ),
    )

    var brace_paren_src = String(
        "def f_bp(mut a: List[Int], read b: Int) __accesses(mut a[0, {1: 2)],"
        " mut b):\n    _ = a\n    _ = b\n"
    )
    var r_bp = _check_always_on(String("acc_brace_paren.mojo"), brace_paren_src)
    assert_true(
        _has_diag(r_bp, Severity.ERROR, String("access origin")),
        "mismatched '{1: 2)' inside brackets must emit E_ACCESSES_PATH",
    )
    assert_true(
        _has_diag(r_bp, Severity.ERROR, String("expand")),
        (
            "mismatched '{1: 2)' inside brackets must NOT truncate and drop"
            " sibling 'mut b'"
        ),
    )

    var unbal_outer_src = String(
        "def f_uo(mut a: List[Int], read b: Int) __accesses(mut a[0, (1, 2],"
        " read b:\n    _ = a\n    _ = b\n"
    )
    var r_uo = _check_always_on(String("acc_unbal_outer.mojo"), unbal_outer_src)
    assert_true(
        _has_diag(
            r_uo, Severity.ERROR, String("unclosed '(' in '__accesses' clause")
        ),
        "unclosed outer '(' in __accesses must emit E_ACCESSES_PATH",
    )

    var mism_src = String(
        "def f_mism(mut a: List[Int], read b: Int) __accesses(mut a[0, (1, 2],"
        " read b)):\n    _ = a\n    _ = b\n"
    )
    var r_mism = _check_always_on(String("acc_mism.mojo"), mism_src)
    assert_true(
        _has_diag(r_mism, Severity.ERROR, String("access origin")),
        (
            "mismatched ']' closing '(' inside brackets must be rejected by"
            " validate_accesses_clause"
        ),
    )

    var ident_src = String("def __accesses_foo(mut a: Int):\n    a = 1\n")
    var r_ident = _check_always_on(String("acc_ident.mojo"), ident_src)
    assert_true(
        not _has_diag(r_ident, Severity.ERROR, String("__accesses")),
        "__accesses_foo must not trigger __accesses diagnostics",
    )


def main() raises:
    var runner = TestRunner("test_closures_d3")
    runner.run("sig_fn_type_roundtrip", test_sig_fn_type_roundtrip)
    runner.run("match_fn_types_and_accesses", test_match_fn_types_and_accesses)
    runner.run(
        "legacy_decorators_and_effects_always_on",
        test_legacy_decorators_and_effects_always_on,
    )
    runner.run(
        "capture_lists_and_recursion_and_abi",
        test_capture_lists_and_recursion_and_abi,
    )
    runner.run(
        "accesses_and_explicit_conformance",
        test_accesses_and_explicit_conformance,
    )
    runner.run(
        "valid_closures_and_fn_types_clean",
        test_valid_closures_and_fn_types_clean,
    )
    runner.run("corpus_fp_regressions", test_corpus_fp_regressions)
    runner.run(
        "d3_fix2_soundness_and_fp_regressions",
        test_d3_fix2_soundness_and_fp_regressions,
    )
    runner.run(
        "d2_fn_with_decorator_carryover", test_d2_fn_with_decorator_carryover
    )
    runner.run(
        "fn_type_arg_convention_subtyping",
        test_fn_type_arg_convention_subtyping,
    )
    runner.run(
        "accesses_comments_quotes_ws_and_spans",
        test_accesses_comments_quotes_ws_and_spans,
    )
    runner.finish()
