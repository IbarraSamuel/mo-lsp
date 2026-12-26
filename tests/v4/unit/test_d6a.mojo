"""Unit tests for M4 D6a: --disable-builtins, Wave 2/3 cleanup items, and
frontend diagnostics (outside-fn control flow/try, tuple literal types,
parametric __call__ shadowing, EnumLike payloads, match list Sized/subscript,
__mlir_attr scalar mismatches, fn-type where notes, and return-type deferral).

Uses unseen renamed identifiers and package-root imports only.
"""

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import FileId, Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.resolve import (
    ModuleScope,
    PRELUDE_MODULE_NAME,
    ResolverContext,
    ScopeKind,
    module_scope,
    resolve_path,
)
from mo_v4.sema_traits import is_trait_name_in_scope
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _check_src(
    path: String, source: String, disable_builtins: Bool = False
) -> FileDiagnostics:
    var cfg = CheckerConfig()
    cfg.enable_lints = True
    cfg.disable_builtins = disable_builtins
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


def test_disable_builtins_flag() raises:
    var cfg = CheckerConfig()
    cfg.disable_builtins = True
    var engine = CheckerEngine(cfg^)
    assert_true(engine.base_image_info.image.__bool__(), "base image stays loaded")
    var prel = module_scope(engine.resolver, String(PRELUDE_MODULE_NAME))
    assert_true(prel.is_known(), "prelude module query stays known")
    assert_equal(len(prel.value.value().bindings), 0, "prelude scope is empty")
    assert_equal(prel.value.value().reexport_count(), 0, "prelude reexports empty")
    assert_equal(
        len(resolve_path(engine.resolver, prel.value.value(), "Int").unwrap()),
        0,
        "Int absent when disable_builtins=True",
    )
    assert_false(
        prel.value.value().has_prelude_fallback, "no prelude fallback"
    )

    var cfg_on = CheckerConfig()
    cfg_on.disable_builtins = False
    var engine_on = CheckerEngine(cfg_on^)
    var prel_on = module_scope(engine_on.resolver, String(PRELUDE_MODULE_NAME))
    assert_true(prel_on.is_known(), "default prelude known")
    assert_true(
        prel_on.value.value().reexport_count() >= 50,
        "default prelude has reexports",
    )
    assert_true(
        len(resolve_path(engine_on.resolver, prel_on.value.value(), "Int").unwrap()) >= 1,
        "Int resolves when disable_builtins=False",
    )

    # Confirm missing-segment helper factors dotted prefix lookup cleanly.
    var fs = InMemoryFileSystem()
    fs.write_file(String("/ws/pkg/__init__.mojo"), String(""))
    var roots = List[String]()
    roots.append(String("/ws"))
    var rctx = ResolverContext(
        VfsStore.in_memory(fs^), include_roots=roots^
    )
    assert_equal(
        rctx.state.first_missing_module_segment(String("pkg.absent.sub")),
        String("absent"),
        "reports first missing dotted segment",
    )


def test_nb_w3_trait_classification() raises:
    var cfg = CheckerConfig()
    var engine = CheckerEngine(cfg^)
    var sc_a = ModuleScope(
        ScopeKind.SOURCE_MODULE,
        String(""),
        file_id=FileId(UInt32(10)),
        has_prelude_fallback=True,
    )
    var sc_b = ModuleScope(
        ScopeKind.SOURCE_MODULE,
        String(""),
        file_id=FileId(UInt32(20)),
        has_prelude_fallback=True,
    )
    assert_equal(
        is_trait_name_in_scope(engine.resolver, sc_a, String("True")),
        2,
        "True classified non-trait",
    )
    assert_equal(
        is_trait_name_in_scope(engine.resolver, sc_a, String("False")),
        2,
        "False classified non-trait",
    )
    assert_equal(
        is_trait_name_in_scope(engine.resolver, sc_a, String("None")),
        2,
        "None classified non-trait",
    )
    assert_equal(
        is_trait_name_in_scope(engine.resolver, sc_b, String("DType.float32")),
        2,
        "DType.float32 classified non-trait via full dotted lookup",
    )


def test_outside_fn_control_flow_and_try() raises:
    var src = """
if True:
    pass
for j in range(3):
    pass
while True:
    pass
with ctx_obj:
    pass
comptime if True:
    pass
comptime for j in range(2):
    pass
struct SBox(Movable where False):
    if True:
        pass
    try:
        pass
    except:
        pass
"""
    var res = _check_src(String("d6a_cf.mojo"), src)
    assert_true(_has_diag_line(res, Severity.ERROR, 2, String("'if' must be contained in a function")), "mod if")
    assert_true(_has_diag_line(res, Severity.ERROR, 4, String("'for' must be contained in a function")), "mod for")
    assert_true(_has_diag_line(res, Severity.ERROR, 6, String("'while' must be contained in a function")), "mod while")
    assert_true(_has_diag_line(res, Severity.ERROR, 8, String("'with' must be contained in a function")), "mod with")
    assert_true(_has_diag_line(res, Severity.ERROR, 10, String("'comptime if' must be contained in a function")), "mod ct if")
    assert_true(_has_diag_line(res, Severity.ERROR, 12, String("'comptime for' must be contained in a function")), "mod ct for")
    assert_true(_has_diag_line(res, Severity.ERROR, 15, String("'if' must be contained in a function")), "struct if")
    assert_true(_has_diag_line(res, Severity.ERROR, 17, String("'try' must be contained in a function")), "struct try")
    assert_true(_has_diag_line(res, Severity.ERROR, 19, String("unexpected token in expression")), "struct except")


def test_tuple_types_call_sugar_and_mlir_mismatch() raises:
    var src = """
def bad_ret() -> (Int, Int):
    return (1, 2)

def bad_arg(p: (Int, Int)):
    pass

def bad_local():
    var q: (Int,)
    _ = q

def bad_empty() -> ():
    return ()

struct ShadowedCall(Movable where False):
    def __init__(out self):
        pass
    def __call__[k: Int](ref self, y: Int) -> Int:
        return k + y
    def __getitem__(ref self, y: Int) -> Int:
        return y

def use_shadowed():
    var sc = ShadowedCall()
    _ = sc[1](2)

def want_idx(x: __mlir_type.index):
    pass

def call_mlir():
    var `!` = __mlir_attr.`1 : si32`
    want_idx(`!`)
"""
    var res = _check_src(String("d6a_misc.mojo"), src)
    assert_true(_has_diag_line(res, Severity.ERROR, 2, String("use 'Tuple[...]'")), "tuple ret")
    assert_true(_has_diag_line(res, Severity.ERROR, 5, String("use 'Tuple[...]'")), "tuple arg")
    assert_true(_has_diag_line(res, Severity.ERROR, 9, String("use 'Tuple[...]'")), "1-tuple local")
    assert_true(_has_diag_line(res, Severity.ERROR, 12, String("use 'Tuple[...]'")), "empty tuple ret")
    assert_true(_has_diag_line(res, Severity.WARNING, 18, String("parametric '__call__' method cannot be called directly")), "shadow warn")
    assert_true(_has_note_line(res, 20, String("__getitem__ defined here")), "shadow note")
    assert_true(_has_diag_line(res, Severity.ERROR, 25, String("'Int' does not implement the '__call__' method")), "int not callable")
    assert_true(_has_diag_line(res, Severity.ERROR, 32, String("invalid call to 'want_idx'")), "backtick mlir mismatch")


def test_match_list_and_enumlike_payloads() raises:
    var src = """
from std.builtin._enum import EnumLike

struct LenOnly(Sized):
    def __len__(self) -> Int:
        return 1

def check_list(a: Int, b: LenOnly):
    match a:
    case [elem]:
        _ = elem
    case _:
        pass
    match b:
    case [_]:
        pass
    case [(x, y)]:
        _ = x + y
    case _:
        pass

struct NoNames(EnumLike):
    comptime _enum_case_types = TypeList.of[Tuple[]].values
    def _get_enum_discriminant(self) -> Int:
        return 0
    def _unsafe_get_enum_payload[id: Int](ref self) -> ref[self] TypeList[Self._enum_case_types]()[id]:
        while True:
            pass

struct RawPayload(EnumLike):
    comptime _enum_case_names = ParameterList.of["num".value].values
    comptime _enum_case_types = TypeList.of[Int].values
    def _get_enum_discriminant(self) -> Int:
        return 0
    def _unsafe_get_enum_payload[id: Int](ref self) -> ref[self] TypeList[Self._enum_case_types]()[id]:
        while True:
            pass

def use_raw(r: RawPayload):
    match r:
        case .num(v):
            pass
        case _:
            pass
"""
    var res = _check_src(String("d6a_match.mojo"), src)
    assert_true(_has_diag_line(res, Severity.ERROR, 10, String("does not conform to 'Sized'")), "list Sized")
    assert_true(_has_diag_line(res, Severity.ERROR, 17, String("'LenOnly' is not subscriptable")), "list subscript")
    assert_true(_has_diag(res, Severity.ERROR, String("has no attribute '_enum_case_names'")), "missing case names")
    assert_true(_has_diag(res, Severity.ERROR, String("does not implement all requirements for 'EnumLike'")), "missing EnumLike req")
    assert_true(_has_diag_line(res, Severity.ERROR, 41, String("payload type for case 'num' must be a 'Tuple', found 'Int'")), "raw payload")


def test_fn_type_where_returned_and_param_notes() raises:
    var src = """
def call_f[
    F: def[k: Int](Int) thin -> None where (k > 0, "k positive")
]():
    F[0](0)

def ret_f[m: Int]() -> def() thin -> None where m > 0:
    def inner():
        pass
    return inner

def invoke_ret():
    ret_f[0]()()
"""
    var res = _check_src(String("d6a_fnw.mojo"), src)
    assert_true(_has_diag_line(res, Severity.ERROR, 5, String("violated constraint")), "param fn where err")
    assert_true(_has_note_line(res, 3, String("k positive")), "param fn where note line 3")
    assert_true(_has_diag_line(res, Severity.ERROR, 13, String("invalid indirect call: violated constraint")), "ret fn where err line 13")
    assert_true(_has_note_line(res, 7, String("constraint declared here evaluated to False")), "ret fn where note line 7")


def test_enumlike_tuple_payload_arity() raises:
    var src = """
from std.builtin._enum import EnumLike

struct PairEnum(EnumLike):
    comptime _enum_case_names = ParameterList.of["pair".value].values
    comptime _enum_case_types = TypeList.of[Tuple[Int, String]].values
    def _get_enum_discriminant(self) -> Int:
        return 0
    def _unsafe_get_enum_payload[id: Int](ref self) -> ref[self] TypeList[Self._enum_case_types]()[id]:
        while True:
            pass

struct PairEnumCap(EnumLike):
    comptime _enum_case_names = ParameterList.Of["pair".value].values
    comptime _enum_case_types = TypeList.Of[Tuple[Int, String]].values
    def _get_enum_discriminant(self) -> Int:
        return 0
    def _unsafe_get_enum_payload[id: Int](ref self) -> ref[self] TypeList[Self._enum_case_types]()[id]:
        while True:
            pass

def ok_pair(p: PairEnum, q: PairEnumCap):
    match p:
        case .pair(a, b):
            _ = a
            _ = b
        case _:
            pass
    match q:
        case .pair(x, y):
            _ = x
            _ = y
        case _:
            pass

def bad_pair(p: PairEnum, q: PairEnumCap):
    match p:
        case .pair(t):
            _ = t
        case _:
            pass
    match q:
        case .pair(u):
            _ = u
        case _:
            pass
"""
    var res = _check_src(String("d6a_enum_arity.mojo"), src)
    assert_true(
        _has_diag_line(
            res,
            Severity.ERROR,
            38,
            String("expected 2 subpatterns for enum case 'pair', found 1"),
        ),
        "PairEnum .pair(t) expects 2 subpatterns",
    )
    assert_true(
        _has_diag_line(
            res,
            Severity.ERROR,
            43,
            String("expected 2 subpatterns for enum case 'pair', found 1"),
        ),
        "PairEnumCap .Of .pair(u) expects 2 subpatterns",
    )
    var ok_errs = 0
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if d.severity == Severity.ERROR and Int(d.span.line) >= 22 and Int(d.span.line) <= 34:
            ok_errs += 1
    assert_equal(ok_errs, 0, "valid .pair(a, b) and .Of .pair(x, y) emit 0 errors")


def main() raises:
    var r = TestRunner("test_d6a")
    r.run("test_disable_builtins_flag", test_disable_builtins_flag)
    r.run("test_nb_w3_trait_classification", test_nb_w3_trait_classification)
    r.run("test_outside_fn_control_flow_and_try", test_outside_fn_control_flow_and_try)
    r.run("test_tuple_types_call_sugar_and_mlir_mismatch", test_tuple_types_call_sugar_and_mlir_mismatch)
    r.run("test_match_list_and_enumlike_payloads", test_match_list_and_enumlike_payloads)
    r.run("test_fn_type_where_returned_and_param_notes", test_fn_type_where_returned_and_param_notes)
    r.run("test_enumlike_tuple_payload_arity", test_enumlike_tuple_payload_arity)
    r.finish()
