"""Unit tests for M4 D5: carried D4c polish (Part A), comptime/conditional-type/
refinement/parameter/autoparam/cycle checks (Part B), and dual-mount/import/define
diagnostics (Part C).

Uses unseen renamed identifiers and package-root imports only.
"""

from _harness import TestRunner, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.sema_traits import (
    WhereClause,
    build_branch_assumption,
    check_where_clause,
    parse_where_clause,
    select_cond_type_arm,
)
from mo_v4.sema_infer import InferenceState
from mo_v4.resolve import ResolverContext
from mo_v4.vfs import VfsStore, InMemoryFileSystem
from std.collections import List


def _check_src(
    path: String, source: String, defines: List[String] = List[String]()
) -> FileDiagnostics:
    var cfg = CheckerConfig()
    cfg.enable_lints = False
    cfg.defines = defines.copy()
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


def _has_fixit(res: FileDiagnostics, text: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        for fi in range(len(d.fix_its)):
            if d.fix_its[fi].text == text:
                return True
    return False


def test_part_a_polish_and_constraints() raises:
    # NB-5: double negation unwraps cleanly.
    var a = build_branch_assumption(String("not (not conforms_to(Q, Copyable))"), False)
    assert_true(not a.is_negated, "double negation unwraps is_negated=False")
    assert_true(a.is_conforms_to and a.subject_name == "Q" and a.trait_name == "Copyable", "double negation preserves conforms_to")

    var b = parse_where_clause(String("not (not (a == b))"))
    assert_true(not b.is_negated, "parse_where_clause unwraps double negation")

    # NB-6: DType.int vs DType.int64 must NOT be disproven as distinct.
    var fs = InMemoryFileSystem()
    var ctx = ResolverContext(VfsStore.in_memory(fs^))
    var st = InferenceState(fuel_limit=UInt32(256))
    var cr = check_where_clause(ctx, st, parse_where_clause(String("DType.int == DType.int64")))
    assert_true(not cr.is_does_not_conform(), "DType.int == DType.int64 is not falsely disproven")

    # Conditional type arm selection helper.
    var ass = List[WhereClause]()
    ass.append(build_branch_assumption(String("flag"), False))
    var s1 = select_cond_type_arm(String("Alpha if flag else Beta"), ass)
    assert_true(s1[1] and s1[0] == "Alpha", "select_cond_type_arm selects then arm")
    var ass2 = List[WhereClause]()
    ass2.append(build_branch_assumption(String("flag"), True))
    var s2 = select_cond_type_arm(String("Alpha if flag else Beta"), ass2)
    assert_true(s2[1] and s2[0] == "Beta", "select_cond_type_arm selects else arm")
    var s3 = select_cond_type_arm(String("Alpha if other else Beta"), ass)
    assert_true(not s3[1], "select_cond_type_arm leaves unrelated cond unrefined")

    # Inline def scanner ignores ':' in string literal / comment.
    var src_inline = """
def ok_str():
    var s = ": def nope"  # : def also nope
    _ = s
"""
    var r_inline = _check_src(String("d5_inline.mojo"), src_inline)
    assert_true(not _has_diag(r_inline, Severity.ERROR, String("must be on its own line")), "colon in string/comment ignored")

    # Conditional default method type-arg substitution & alias '=' skipping '=='.
    var src_cond = """
trait Ping:
    def ping(self):
        pass

struct Holder[ok: Bool](Ping where ok):
    pass

comptime EqFlag[x: Int, y: Int] = x == y

def test_holder():
    var good = Holder[True]()
    good.ping()
    var bad = Holder[False]()
    bad.ping()
"""
    var r_cond = _check_src(String("d5_cond.mojo"), src_cond)
    assert_true(_has_diag(r_cond, Severity.ERROR, String("lacking evidence")), "Holder[False].ping() diagnosed")


def test_part_b_comptime_refinement_and_params() raises:
    var src = """
struct Left:
    def go_left(self):
        pass

struct Right:
    def go_right(self):
        pass

def unguarded_sel[flag: Bool](v: Left if flag else Right):
    v.go_left()

def guarded_sel[flag: Bool](v: Left if flag else Right):
    comptime guard flag else:
        v.go_right()
        return
    v.go_left()

struct NotBool:
    pass

struct BadPlace[flag: Bool]:
    comptime assert flag

def bad_asserts[nb: NotBool](x: Int, y: Int):
    comptime assert nb
    comptime assert x == y
    comptime assert True, 99
    comptime if __is_run_in_comptime_interpreter:
        pass
    comptime z = __is_run_in_comptime_interpreter

struct RaisSub:
    def __getitem_param__[T: AnyType](self) raises:
        pass

def call_rais_sub():
    var r = RaisSub()
    _ = r[Int]

def bad_kw(**extras: Int):
    pass

struct PairBox[p: Int, q: Int]:
    pass

struct NeedsBox[p: Int, q: Int, box: PairBox[p, q]]:
    pass

struct BadAuto[m: Int, Z: NeedsBox[m, m, _]]:
    pass

struct WrapVal:
    var n: Int

struct GateNum:
    var n: Int
    @implicit
    def __init__(out self, w: WrapVal) where gate_pred():
        self.n = w.n

def use_gate(g: GateNum):
    pass

def gate_pred() -> Bool where use_gate(WrapVal(0)):
    return True
"""
    var res = _check_src(String("d5_b.mojo"), src)
    assert_true(_has_diag(res, Severity.ERROR, String("has no attribute 'go_left'")), "unguarded conditional type attr")
    assert_true(_has_diag(res, Severity.ERROR, String("'comptime assert' must be inside a function")), "comptime assert in struct")
    assert_true(_has_diag(res, Severity.ERROR, String("'NotBool' does not implement the '__bool__' method")), "non-bool comptime assert")
    assert_true(_has_diag(res, Severity.ERROR, String("dynamic value in 'comptime assert'")), "dynamic comptime assert")
    assert_true(_has_diag(res, Severity.ERROR, String("cannot implicitly convert")), "non-string comptime assert msg")
    assert_true(_has_diag(res, Severity.ERROR, String("dynamic value in 'comptime if' condition")), "__is_run_in_comptime_interpreter in comptime if")
    assert_true(_has_diag(res, Severity.ERROR, String("dynamic value in comptime initializer")), "__is_run_in_comptime_interpreter in comptime init")
    assert_true(_has_diag(res, Severity.ERROR, String("cannot call function that may raise")), "raising __getitem_param__")
    assert_true(_has_diag(res, Severity.ERROR, String("only support the 'var' convention")), "bare **kwargs error")
    assert_true(_has_fixit(res, String("var ")), "bare **kwargs fix-it")
    assert_true(_has_diag(res, Severity.ERROR, String("cannot depend on non-inferred parameter 'm'")), "autoparam dep error")
    assert_true(_has_diag(res, Severity.ERROR, String("attempt to resolve a recursive reference to declaration")), "recursive where cycle")
    var src_guarded = """
struct Left:
    def go_left(self):
        pass

struct Right:
    def go_right(self):
        pass

def guarded_sel[flag: Bool](v: Left if flag else Right):
    comptime guard flag else:
        v.go_right()
        return
    v.go_left()
"""
    var r_gs = _check_src(String("d5_gs.mojo"), src_guarded)
    assert_true(not _has_diag(r_gs, Severity.ERROR, String("has no attribute 'go_right'")), "guarded_sel else branch refines to Right")
    assert_true(not _has_diag(r_gs, Severity.ERROR, String("has no attribute 'go_left'")), "guarded_sel continuation refines to Left")


def test_part_c_duplicate_defines() raises:
    var defs = List[String]()
    defs.append(String("ALPHA=1"))
    defs.append(String("ALPHA=2"))
    var res = _check_src(String("d5_defs.mojo"), String("def entry():\n    pass\n"), defs)
    assert_true(_has_diag(res, Severity.ERROR, String("'ALPHA=2' was defined more than once")), "duplicate -D diagnosed")


def test_wave1_fix_regressions() raises:
    # 1. Constant integer comparison in conditional type call arg.
    var src_cond_cmp = """
@fieldwise_init
struct BoxN[k: Int](Movable):
    var v: Int

@fieldwise_init
struct AltDrop(Movable):
    var v: Int

def take_n[k: Int](var x: BoxN[k] if k > 0 else AltDrop) -> Int:
    comptime if k > 0:
        return x.v
    return 0

def take_eq[k: Int](var x: BoxN[k] if k == 2 else AltDrop) -> Int:
    comptime if k == 2:
        return x.v
    return 0

def take_ne[k: Int](var x: BoxN[k] if k != 0 else AltDrop) -> Int:
    comptime if k != 0:
        return x.v
    return 0

def take_le[k: Int](var x: BoxN[k] if k <= 1 else AltDrop) -> Int:
    comptime if k <= 1:
        return x.v
    return 0

def take_ge[k: Int](var x: BoxN[k] if k >= 3 else AltDrop) -> Int:
    comptime if k >= 3:
        return x.v
    return 0

def call_cmp() -> Int:
    return (
        take_n[1](BoxN[1](7))
        + take_n[0](AltDrop(3))
        + take_eq[2](BoxN[2](1))
        + take_eq[1](AltDrop(2))
        + take_ne[5](BoxN[5](3))
        + take_ne[0](AltDrop(4))
        + take_le[1](BoxN[1](5))
        + take_le[2](AltDrop(6))
        + take_ge[3](BoxN[3](7))
        + take_ge[2](AltDrop(8))
    )
"""
    var r_cmp = _check_src(String("d5_cmp.mojo"), src_cond_cmp)
    assert_true(not _has_diag(r_cmp, Severity.ERROR, String("cannot be converted")), "const int cmp cond type call arg")

    # Overflowing constant comparison must not emit a bogus E_IMPLICIT_CONVERT.
    var src_cond_ovf = """
@fieldwise_init
struct BigA(Movable):
    var v: Int

@fieldwise_init
struct BigB(Movable):
    var v: Int

def take_ovf[k: Int](var x: BigA if 99999999999999999999999999 > 0 else BigB) -> Int:
    return 0

def call_ovf() -> Int:
    return take_ovf[1](BigA(1))
"""
    var r_ovf = _check_src(String("d5_ovf.mojo"), src_cond_ovf)
    assert_true(not _has_diag(r_ovf, Severity.ERROR, String("cannot be converted")), "overflow cond cmp skips bogus E_IMPLICIT_CONVERT")

    # 2. '**' exponentiation in signatures vs bare '**kwargs'.
    var src_pow = """
def pow_def1(a: Int = 2 ** 3) -> Int:
    return a

def pow_def2(a: Int = (1 + 1)**4) -> Int:
    return a

def pow_simd[N: Int](x: SIMD[DType.float32, 2 ** N]):
    _ = x

def pow_with_var_kw(a: Int = 2 ** 3, var **extras: Int):
    _ = a
    _ = extras

def bad_mut_kw(a: Int = 2 ** 3, mut **extras: Int):
    _ = a
    _ = extras
"""
    var r_pow = _check_src(String("d5_pow.mojo"), src_pow)
    var p_idxs = r_pow.diags.ordered_deduplicated_indices()
    var kw_errs = 0
    for i in range(len(p_idxs)):
        if r_pow.diags.records[p_idxs[i]].code == "E_VARIADIC_KWARGS_CONV":
            kw_errs += 1
    assert_true(kw_errs == 1, "only mut **extras triggers E_VARIADIC_KWARGS_CONV")

    # 3. comptime assert origin_of(x) (valid) vs b.runtime_flag (dynamic error).
    var src_orig = """
struct FlagBox:
    var runtime_flag: Bool

def check_orig(x: Int, b: FlagBox):
    comptime assert origin_of(x) == origin_of(x)
    comptime assert b.runtime_flag
"""
    var r_orig = _check_src(String("d5_orig.mojo"), src_orig)
    assert_true(not _has_diag(r_orig, Severity.ERROR, String("origin_of")), "origin_of is not dynamic")
    var orig_dyn_cnt = 0
    var o_idxs = r_orig.diags.ordered_deduplicated_indices()
    for i in range(len(o_idxs)):
        if r_orig.diags.records[o_idxs[i]].code == "E_DYNAMIC_IN_COMPTIME":
            orig_dyn_cnt += 1
    assert_true(orig_dyn_cnt == 1, "only b.runtime_flag triggers E_DYNAMIC_IN_COMPTIME")

    # 4. Unrefined conditional type with trait default method & __getattr__.
    var src_ct_attr = """
trait HasBeep:
    def beep(self) -> Int:
        return 1

struct BeepA(HasBeep):
    pass

struct BeepB:
    def beep(self) -> Int:
        return 2

struct DynAttr:
    def __getattr__[name: StaticString](self) -> Int:
        return 0

struct StatAttr:
    var slot: Int

def call_beep[c: Bool](x: BeepA if c else BeepB) -> Int:
    return x.beep()

def call_dyn[c: Bool](x: DynAttr if c else StatAttr) -> Int:
    return x.slot
"""
    var r_cta = _check_src(String("d5_cta.mojo"), src_ct_attr)
    assert_true(not _has_diag(r_cta, Severity.ERROR, String("has no attribute 'beep'")), "cond type trait default method")
    assert_true(not _has_diag(r_cta, Severity.ERROR, String("has no attribute 'slot'")), "cond type __getattr__")

    # 5. Nested kgen.struct.extract arity.
    var src_ext = """
def ok_nested(s: __mlir_type.`!kgen.struct<(!kgen.struct<(index, index)>, index)>`) -> __mlir_type.index:
    return __mlir_op.`kgen.struct.extract`[indices=[1]](s)

def bad_nested(s: __mlir_type.`!kgen.struct<(!kgen.struct<(index, index)>, index)>`) -> __mlir_type.index:
    return __mlir_op.`kgen.struct.extract`[indices=[2]](s)
"""
    var r_ext = _check_src(String("d5_ext.mojo"), src_ext)
    assert_true(not _has_diag(r_ext, Severity.ERROR, String("element index 1")), "nested struct extract [1] valid")
    assert_true(_has_diag(r_ext, Severity.ERROR, String("element index 2 out of bounds (>=2)")), "nested struct extract [2] reports >=2")

    # 6. Blank line between decorator and def (struct, top-level, fn-scoped, stacked) vs col-0 comment.
    var src_dec_blank = """
struct S1:
    @implicit

    def __init__(out self, x: Int):
        pass

struct S2:
    @implicit
# col0 comment with no blank line
    def __init__(out self, x: Int):
        pass

@always_inline

def top_blank():
    pass

def outer_fn():
    @always_inline

    def inner_blank():
        pass

struct S3:
    @always_inline

    @implicit
    def __init__(out self, x: Int):
        pass
"""
    var r_dec = _check_src(String("d5_dec.mojo"), src_dec_blank)
    var dec_cnt = 0
    var d_idxs = r_dec.diags.ordered_deduplicated_indices()
    for i in range(len(d_idxs)):
        ref dd = r_dec.diags.records[d_idxs[i]]
        if dd.code == "E_DECORATOR" and "remove any blank lines" in dd.message:
            dec_cnt += 1
    assert_true(dec_cnt == 4, "4 blank-line decorators diagnosed; col-0 comment allowed")

    # 7. String literal matching __mlir_deferred_type[...] & interpolated dot-syntax.
    var src_def_str = """
def take_str(s: StaticString = "__mlir_deferred_type[`!llvm.array<4 x f32>`]"):
    _ = s
"""
    var r_dstr = _check_src(String("d5_dstr.mojo"), src_def_str)
    assert_true(not _has_diag(r_dstr, Severity.WARNING, String("trivially constructable")), "no deferred warning on string literal")


def test_wave2_fix_regressions() raises:
    # 1. B-W2-1: is_trait_name_in_scope distinguishes real traits/trait aliases from struct/def/value aliases.
    var src_bw21_traits = """
trait FooTr:
    pass

trait BarTr:
    pass

comptime AliasCopy = Copyable

def req_foo[T: FooTr]():
    pass

def req_copy[T: Copyable]():
    pass

def req_comp[T: FooTr & BarTr]():
    pass

def req_alias_copy[T: AliasCopy]():
    pass

def bad_foo[U: AnyType]():
    req_foo[U]()

def bad_copy[U: AnyType]():
    req_copy[U]()

def bad_comp[U: AnyType]():
    req_comp[U]()

def bad_alias_copy[U: AnyType]():
    req_alias_copy[U]()
"""
    var r_t = _check_src(String("d5_w2_traits.mojo"), src_bw21_traits)
    var t_idxs = r_t.diags.ordered_deduplicated_indices()
    var tr_err_cnt = 0
    for i in range(len(t_idxs)):
        if r_t.diags.records[t_idxs[i]].code == "E_TRAIT_CONFORMANCE":
            tr_err_cnt += 1
    assert_true(tr_err_cnt == 4, "real trait, Copyable, T1 & T2, and trait alias emit E_TRAIT_CONFORMANCE")

    var src_bw21_nontraits = """
struct NotTrS:
    pass

def NotTrF():
    pass

comptime AliasInt = Int
comptime AliasOne = 1

def ok_s[T: NotTrS]():
    pass

def ok_f[T: NotTrF]():
    pass

def ok_ai[T: AliasInt]():
    pass

def ok_a1[T: AliasOne]():
    pass

def call_ok[U: AnyType]():
    ok_s[U]()
    ok_f[U]()
    ok_ai[U]()
    ok_a1[U]()
"""
    var r_nt = _check_src(String("d5_w2_nontraits.mojo"), src_bw21_nontraits)
    assert_true(not _has_diag(r_nt, Severity.ERROR, String("expects '")), "struct, def, comptime Int, and comptime 1 skip trait bound check")

    # 2. B-W2-2: nested fn-type param list bare **kwargs vs valid exponentiation / var **kwargs.
    var src_bw22 = """
def bad_cb(cb: def(**kwargs: Int) -> None):
    _ = cb

def bad_cb_gen(cb: def[T: Copyable](x: T, **kwargs: Int) -> None):
    _ = cb

def ok_cb(cb: def(var **kwargs: Int) -> None):
    _ = cb

def ok_pow(x: Int = 2 ** 3, y: (Int, Int) = (2 ** 2, 3 ** 3)):
    _ = x
    _ = y
"""
    var r_kw = _check_src(String("d5_w2_kw.mojo"), src_bw22)
    var kw_idxs = r_kw.diags.ordered_deduplicated_indices()
    var kw_cnt = 0
    for i in range(len(kw_idxs)):
        if r_kw.diags.records[kw_idxs[i]].code == "E_VARIADIC_KWARGS_CONV":
            kw_cnt += 1
    assert_true(kw_cnt == 2, "nested def(**kwargs) and def[...](..., **kwargs) emit E_VARIADIC_KWARGS_CONV")

    # 3. NB-W2-1: fallthrough after select_cond_type_arm uses refined type.
    var src_nb1 = """
struct PA[N: Int]:
    var x: Int

struct PB:
    var y: Int

def f_ok(v: PA[1] if 0 > 0 else PB):
    _ = v.y

def f_bad(v: PA[1] if 0 > 0 else PB):
    _ = v.z
"""
    var r_nb1 = _check_src(String("d5_w2_nb1.mojo"), src_nb1)
    assert_true(not _has_diag(r_nb1, Severity.ERROR, String("has no attribute 'y'")), "refined parametric cond type finds else-arm attr y")
    assert_true(_has_diag(r_nb1, Severity.ERROR, String("'PB' value has no attribute 'z'")), "refined parametric cond type error displays PB")

    # 4. NB-W2-3: reset _dec_saw_comment on subsequent DECORATOR.
    var src_nb3 = """
struct S4:
    @always_inline
    # c
    @implicit

    def __init__(out self, x: Int):
        pass
"""
    var r_nb3 = _check_src(String("d5_w2_nb3.mojo"), src_nb3)
    assert_true(_has_diag(r_nb3, Severity.ERROR, String("remove any blank lines")), "comment between stacked decorators does not mask blank line after second decorator")

    # 5. sig/builder.mojo:1096: ==, !=, <=, >= in conditional parameter types.
    var src_eq = """
@fieldwise_init
struct ZA[n: Int](Movable):
    var v: Int

@fieldwise_init
struct ZB(Movable):
    var v: Int

def acc_eq[n: Int](var v: ZA[n] if 2 == 5 else ZB) -> Int:
    return 0

def acc_ne[n: Int](var v: ZA[n] if 2 != 2 else ZB) -> Int:
    return 0

def acc_le[n: Int](var v: ZA[n] if 5 <= 2 else ZB) -> Int:
    return 0

def acc_ge[n: Int](var v: ZA[n] if 2 >= 5 else ZB) -> Int:
    return 0

def call_bad():
    _ = acc_eq[1](ZA[1](1))
    _ = acc_ne[1](ZA[1](1))
    _ = acc_le[1](ZA[1](1))
    _ = acc_ge[1](ZA[1](1))
"""
    var r_eq = _check_src(String("d5_w2_eq.mojo"), src_eq)
    var eq_idxs = r_eq.diags.ordered_deduplicated_indices()
    var eq_cnt = 0
    for i in range(len(eq_idxs)):
        if r_eq.diags.records[eq_idxs[i]].code == "E_IMPLICIT_CONVERT":
            eq_cnt += 1
    assert_true(eq_cnt == 4, "==, !=, <=, >= in cond-type param emit E_IMPLICIT_CONVERT")


def main() raises:
    var runner = TestRunner("test_d5_comptime_imports")
    runner.run("part_a_polish_and_constraints", test_part_a_polish_and_constraints)
    runner.run("part_b_comptime_refinement_and_params", test_part_b_comptime_refinement_and_params)
    runner.run("part_c_duplicate_defines", test_part_c_duplicate_defines)
    runner.run("wave1_fix_regressions", test_wave1_fix_regressions)
    runner.run("wave2_fix_regressions", test_wave2_fix_regressions)
    runner.finish()
