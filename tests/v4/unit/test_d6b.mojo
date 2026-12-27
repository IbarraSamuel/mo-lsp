"""Unit tests for M4 D6b: keyword fn/param/kwarg/var/import names,
union & enum declaration diagnostics (ellipsis methods, @fieldwise_init,
deprecation, semicolon-separated cases, bare generic params, defaulted
struct params, IC opt-out materialization), lookup direct-member &
unqualified struct param diagnostics, var decl & redef recovery,
__setitem__ asymmetry & arity, recursive SIMD.__init__ where cycle,
raise typed/untyped checks, comptime elif & deprecated semicolon/as
warnings, t-string template & lex errors, NB-F1-2 float literal
non-overflow, and multi-file diagnose_module_lookup.

Uses unseen renamed identifiers and package-root imports only.
"""

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.resolve import diagnose_module_lookup
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _check_src(path: String, source: String) -> FileDiagnostics:
    var cfg = CheckerConfig()
    cfg.enable_lints = True
    var engine = CheckerEngine(cfg^)
    var fid = engine.file_id_for_path(path)
    return engine.check_single_file_text(fid, source, UInt64(1), path)


def _count_errors(res: FileDiagnostics) -> Int:
    var n = 0
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        if res.diags.records[indices[i]].severity == Severity.ERROR:
            n += 1
    return n


def _has_diag(res: FileDiagnostics, sev: Severity, needle: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if d.severity == sev and needle in d.message:
            return True
    return False


def _has_diag_line(
    res: FileDiagnostics, sev: Severity, line: Int, needle: String
) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if (
            d.severity == sev
            and Int(d.span.line) == line
            and needle in d.message
        ):
            return True
    return False


def _has_note_line(res: FileDiagnostics, line: Int, needle: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        for ni in range(len(d.notes)):
            ref n = d.notes[ni]
            if Int(n.span.line) == line and needle in n.message:
                return True
    return False


def test_keyword_names_and_decl_guards() raises:
    var neg_src = """
def _():
    pass

def def():
    pass

def async():
    pass

def bad_param(union: Int):
    pass

def call_bad():
    bad_param(union=1)
    var union = 2
    comptime enum = 3
    alias union = 4
    ref enum = 5
    import union
"""
    var res = _check_src(String("d6b_kw_neg.mojo"), neg_src)
    assert_true(_has_diag_line(res, Severity.ERROR, 2, String("'_' cannot be used as a function name")), "underscore fn")
    assert_true(_has_diag_line(res, Severity.ERROR, 5, String("'def' cannot be used as a function name")), "def fn")
    assert_true(_has_diag_line(res, Severity.ERROR, 8, String("'async' cannot be used as a function name")), "async fn")
    assert_true(_has_diag_line(res, Severity.ERROR, 11, String("expected argument name")), "union param")
    assert_true(_has_diag_line(res, Severity.ERROR, 16, String("unexpected token in expression")), "var union")
    assert_true(_has_diag_line(res, Severity.ERROR, 17, String("'comptime' cannot be used with 'enum'")), "comptime enum")
    assert_true(_has_diag_line(res, Severity.ERROR, 18, String("'alias' cannot be used with 'union'")), "alias union")
    assert_true(_has_diag_line(res, Severity.ERROR, 19, String("expected name for 'ref' declaration")), "ref enum")
    assert_true(_has_diag_line(res, Severity.ERROR, 20, String("expected module name")), "import union")

    var pos_src = """
def accept_kw(`union`: Int) -> Int:
    return `union`

def invoke_kw() -> Int:
    return accept_kw(`union`=7)
"""
    var pos_res = _check_src(String("d6b_kw_pos.mojo"), pos_src)
    assert_equal(_count_errors(pos_res), 0, "escaped backtick keyword valid")


def test_union_enum_decls_and_generics() raises:
    var pos_src = """
struct OptBox[Q: AnyType = Int]:
    pass

union MultiCase[Z: Movable]:
    case raw(Z); case boxed(OptBox[]); case bare_opt(OptBox)
    case `union`()

enum ColorTag:
    case alpha
    case beta

def pick_color(c: ColorTag) -> Int:
    match c:
        case .alpha:
            return 1
        case .beta:
            return 2
"""
    var pos_res = _check_src(String("d6b_ue_pos.mojo"), pos_src)
    assert_equal(_count_errors(pos_res), 0, "generic bare param, semi cases, escaped case valid")

    var neg_src = """
__enum OldKind:
    case one

@fieldwise_init
enum FwKind:
    case a

enum BadPay:
    case item(Int)

enum NoCopyKind(not ImplicitlyCopyable):
    case solo

def ret_nocopy() -> NoCopyKind:
    return NoCopyKind.solo

struct NeedArg[K: AnyType]:
    pass

union BrokenShape:
    case bare
    case labeled(val: Int)
    case need(NeedArg)
    @always_inline
    case dec()
    def stub(self):
        ...
"""
    var neg_res = _check_src(String("d6b_ue_neg.mojo"), neg_src)
    assert_true(_has_diag_line(neg_res, Severity.WARNING, 2, String("'__enum' is deprecated; use 'enum'")), "dep enum")
    assert_true(_has_diag(neg_res, Severity.ERROR, String("'@fieldwise_init' cannot be applied to an enum")), "fw enum")
    assert_true(_has_diag_line(neg_res, Severity.ERROR, 10, String("enum case 'item' must not have a payload; declare 'BadPay' with 'union'")), "enum payload")
    assert_true(_has_diag_line(neg_res, Severity.ERROR, 16, String("cannot materialize comptime value of type 'NoCopyKind'")), "ic opt-out return")
    assert_true(_has_diag_line(neg_res, Severity.ERROR, 22, String("union case 'bare' must have parentheses")), "union parens")
    assert_true(_has_diag_line(neg_res, Severity.ERROR, 23, String("labeled payloads in union cases are not supported")), "union label")
    assert_true(_has_diag_line(neg_res, Severity.ERROR, 24, String("'NeedArg[_]' is not concrete")), "union unbound struct")
    assert_true(_has_note_line(neg_res, 24, String("missing parameter 'K'")), "missing param note on use line")
    assert_true(_has_diag_line(neg_res, Severity.ERROR, 26, String("'case' statement does not support decorators")), "decorator on case line")
    assert_true(_has_diag_line(neg_res, Severity.ERROR, 28, String("union methods must have a body; '...' is reserved")), "ellipsis method")


def test_lookup_var_setitem_and_params() raises:
    var src = """
struct Holder(Movable where False):
    comptime kVal: Int = 9
    var fld: Int

    def show(self) -> Int:
        var a = fld
        _ = kVal
        return helper()

    def helper(self) -> Int:
        return 1

def read_cls():
    _ = Holder.fld

struct SetterOnly(Movable where False):
    def __setitem__(mut self, idx: Int, val: Int):
        pass

struct EmptySetter(Movable where False):
    def __setitem__(self):
        pass

def use_setter(mut s: SetterOnly, i: Int):
    s[i] = 1

def bad_vars():
    var missing
    var dup = "hi"
    var dup: Int
    var lit_ty: 123
"""
    var res = _check_src(String("d6b_lvs.mojo"), src)
    assert_true(_has_diag_line(res, Severity.ERROR, 7, String("cannot access instance field 'fld' directly; did you mean 'self.'?")), "direct field")
    assert_true(_has_diag_line(res, Severity.ERROR, 9, String("cannot access method 'helper' directly; did you mean 'self.'?")), "direct method")
    assert_true(_has_diag_line(res, Severity.ERROR, 15, String("cannot access instance field 'fld' without an instance of 'Holder'")), "field on type")
    assert_true(_has_diag_line(res, Severity.ERROR, 22, String("__setitem__ must take at least one argument")), "empty setitem")
    assert_true(_has_diag_line(res, Severity.ERROR, 26, String("'SetterOnly' has '__setitem__' but no '__getitem__' method")), "setter only")
    assert_true(_has_diag_line(res, Severity.ERROR, 29, String("cannot declare 'missing' without a contextual type")), "var no type")
    assert_true(_has_diag_line(res, Severity.ERROR, 31, String("invalid redefinition of 'dup'")), "var redef")
    assert_true(_has_diag_line(res, Severity.ERROR, 32, String("expected a type, not a value")), "var literal type")


def test_control_flow_raise_tstrings_and_float_where() raises:
    var src = """
def cond_checks(flag: Bool):
    if flag; flag:
        pass
    guard flag; flag else:
        return
    comptime if 1:
        pass
    elif flag:
        pass

def typed_err() raises Float64:
    raise 2.5

def untyped_err() raises:
    raise 7

def catch_dep():
    try:
        untyped_err()
    except __as ex:
        _ = ex

def bad_tstr(v: Int):
    _ = t"a {}"
    _ = t"{v:.3}"
    _ = t"\\u00{v}"

def float_where[w: Float64]() where w > 1.99999999999999999999:
    pass

def generic_ret[P: ImplicitlyCopyable, Q: ImplicitlyCopyable](v: P) -> Q:
    return v
"""
    var res = _check_src(String("d6b_misc.mojo"), src)
    assert_true(_has_diag_line(res, Severity.WARNING, 3, String("semicolon-separated clauses in 'if' and 'guard'")), "semi if warn")
    assert_true(_has_diag_line(res, Severity.WARNING, 5, String("semicolon-separated clauses in 'if' and 'guard'")), "semi guard warn")
    assert_true(_has_diag_line(res, Severity.ERROR, 9, String("cannot use a dynamic value in 'comptime if' condition")), "dyn comptime elif")
    assert_false(_has_diag_line(res, Severity.ERROR, 13, String("cannot implicitly convert")), "typed raise ok")
    assert_true(_has_diag_line(res, Severity.ERROR, 16, String("cannot implicitly convert 'IntLiteral[7]' value to 'Error'")), "untyped raise int")
    assert_true(_has_diag_line(res, Severity.WARNING, 21, String("'__as' is deprecated; use 'as'")), "dep __as")
    assert_true(_has_diag_line(res, Severity.ERROR, 25, String("t-string expression must not be empty")), "tstr empty")
    assert_true(_has_diag_line(res, Severity.ERROR, 26, String("format specifiers are not supported in t-strings")), "tstr fmt")
    assert_true(_has_diag_line(res, Severity.ERROR, 27, String("\\u requires exactly four hex digits")), "tstr unicode")
    assert_false(_has_diag_line(res, Severity.ERROR, 29, String("overflow")), "NB-F1-2 float literal non-overflow")
    assert_true(_has_diag_line(res, Severity.ERROR, 33, String("cannot implicitly convert 'P' value to 'Q'")), "generic T->U")

    var ts_unclosed_brace = _check_src(String("d6b_ts_brace.mojo"), String('def f(x: Int):\n    _ = rt"Unclosed {x\n'))
    assert_true(_has_diag_line(ts_unclosed_brace, Severity.ERROR, 2, String("unterminated t-string (missing closing quote)")), "rt unclosed brace")
    var ts_missing_close = _check_src(String("d6b_ts_miss.mojo"), String('def f(x: Int):\n    _ = rt"Missing {x"\n'))
    assert_true(_has_diag_line(ts_missing_close, Severity.ERROR, 2, String("unterminated t-string (missing closing quote)")), "rt missing close brace")
    var ts_bare_nl = _check_src(String("d6b_ts_nl.mojo"), String('def f():\n    _ = t"Hello\n'))
    assert_true(_has_diag_line(ts_bare_nl, Severity.ERROR, 2, String("t-string cannot contain unescaped newline (use triple quotes or escape as \\n)")), "tstr bare newline")
    var err_typed_neg = _check_src(String("d6b_raise_err.mojo"), String("def f() raises Error:\n    raise 42\n"))
    assert_true(_has_diag_line(err_typed_neg, Severity.ERROR, 2, String("cannot implicitly convert 'IntLiteral[42]' value to 'Error'")), "raises Error int")


def test_recursive_simd_init_where_cycle() raises:
    var src = """
@fieldwise_init
struct TagWrap(ImplicitlyCopyable, RegisterPassable):
    pass

def always_ok(v: Int) -> Bool:
    return True

__extension SIMD:
    @implicit
    def __init__(out self, tag: TagWrap) where always_ok(0):
        self = {}
"""
    var res = _check_src(String("d6b_rec.mojo"), src)
    assert_true(
        _has_diag_line(
            res,
            Severity.ERROR,
            11,
            String("attempt to resolve a recursive reference to declaration '__init__'"),
        ),
        "SIMD.__init__ self-recursive where cycle",
    )


def test_diagnose_module_lookup_ambiguous_and_shadowed() raises:
    var mem = InMemoryFileSystem()
    mem.write_file(String("/r1/ns/leaf.mojo"), String("def a():\n    pass\n"))
    mem.write_file(String("/r2/ns/leaf.mojo"), String("def b():\n    pass\n"))
    mem.write_file(String("/r1/ns/mod/sub.mojo"), String("def s():\n    pass\n"))
    mem.write_file(String("/r2/ns/mod.mojo"), String("def m():\n    pass\n"))
    var vfs = VfsStore.in_memory(mem^)
    var roots = List[String]()
    roots.append(String("/r1"))
    roots.append(String("/r2"))
    var amb = diagnose_module_lookup(vfs, String("ns.leaf"), roots, String("/"), True)
    assert_true("ambiguous import 'leaf': found" in amb, String(t"expected ambiguous diag, got: {amb}"))
    var sh = diagnose_module_lookup(vfs, String("ns.mod.sub"), roots, String("/"), True)
    assert_true(
        "'mod' is a module, not a package; it has no nested module or package 'sub'" in sh,
        String(t"expected module-not-package diag, got: {sh}"),
    )


def test_fix2_regressions() raises:
    var try_pos_src = """
def catch_scalar_untyped() raises:
    try:
        raise 1
    except ex_a:
        var v_a: Int = ex_a
        _ = v_a

def catch_scalar_typed_err() raises Error:
    try:
        raise 42
    except ex_b:
        var v_b: Int = ex_b
        _ = v_b

def catch_and_rethrow() raises:
    try:
        raise 1
    except ex_c:
        _ = ex_c
        raise Error("rethrow")
"""
    var try_pos_res = _check_src(String("d6b_fix2_try_pos.mojo"), try_pos_src)
    assert_equal(
        _count_errors(try_pos_res),
        0,
        "try: raise <scalar> except: inside raises/raises Error valid",
    )

    var try_neg_src = """
def raise_in_except() raises Error:
    try:
        pass
    except ex_d:
        _ = ex_d
        raise 42
"""
    var try_neg_res = _check_src(String("d6b_fix2_try_neg.mojo"), try_neg_src)
    assert_true(
        _has_diag_line(
            try_neg_res,
            Severity.ERROR,
            7,
            String("cannot implicitly convert 'IntLiteral[42]' value to 'Error'"),
        ),
        "raise 42 inside except handler still errors",
    )

    var cstr_pos_src = """
from std.ffi import CStringSpan

def widen_cstr_var():
    var widened: CStringSpan[ImmAnyOrigin] = StaticString("abc").as_c_string_span()
    var raw_cs = StaticString("xyz").as_c_string_span()
    var widened_two: CStringSpan[ImmAnyOrigin] = raw_cs
    _ = (widened, widened_two)

def widen_cstr_ret() -> CStringSpan[ImmAnyOrigin]:
    return StaticString("ret").as_c_string_span()
"""
    var cstr_pos_res = _check_src(String("d6b_fix2_cstr_pos.mojo"), cstr_pos_src)
    assert_equal(
        _count_errors(cstr_pos_res),
        0,
        "StaticString.as_c_string_span widened to CStringSpan[ImmAnyOrigin] valid",
    )

    var cstr_neg_src = """
from std.ffi import CStringSpan

def reject_cstr_bad():
    var mut_cs: CStringSpan[MutOrigin] = StaticString("bad").as_c_string_span()
    var bool_cs: Bool = StaticString("bad").as_c_string_span()
    _ = (mut_cs, bool_cs)
"""
    var cstr_neg_res = _check_src(String("d6b_fix2_cstr_neg.mojo"), cstr_neg_src)
    assert_true(
        _has_diag_line(
            cstr_neg_res,
            Severity.ERROR,
            5,
            String("cannot implicitly convert 'CStringSpan[ImmStaticOrigin]' value to 'CStringSpan[MutOrigin]'"),
        ),
        "as_c_string_span -> CStringSpan[MutOrigin] rejected",
    )
    assert_true(
        _has_diag_line(
            cstr_neg_res,
            Severity.ERROR,
            6,
            String("cannot implicitly convert 'CStringSpan[ImmStaticOrigin]' value to 'Bool'"),
        ),
        "as_c_string_span -> Bool rejected",
    )


def main() raises:
    var r = TestRunner("test_d6b")
    r.run("keyword_names_and_decl_guards", test_keyword_names_and_decl_guards)
    r.run("union_enum_decls_and_generics", test_union_enum_decls_and_generics)
    r.run("lookup_var_setitem_and_params", test_lookup_var_setitem_and_params)
    r.run("control_flow_raise_tstrings_and_float_where", test_control_flow_raise_tstrings_and_float_where)
    r.run("recursive_simd_init_where_cycle", test_recursive_simd_init_where_cycle)
    r.run("diagnose_module_lookup_ambiguous_and_shadowed", test_diagnose_module_lookup_ambiguous_and_shadowed)
    r.run("fix2_regressions", test_fix2_regressions)
    r.finish()
