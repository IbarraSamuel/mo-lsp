"""Unit tests for M4 D4a: `where` message parsing/validation, proposition
proving (conjunctions, never splitting `or`, Pythonic ternaries, union-find
equality transitivity and ex-falso contradictions), upstream multi-note
formatting, generic `ref[AS]` triviality, and parser diagnostics (`nested struct
in a trait`, `expected ':' in function definition`, stray `else ""`).

Uses package-root imports only and verifies `enable_lints = False` behavior.
"""

from _harness import TestRunner, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.resolve import ModuleScope, ResolverContext, ScopeKind
from mo_v4.sema_expr import (
    expand_bool_alias_in_prop,
    is_type_trivially_copyable_under_assumptions,
)
from mo_v4.sema_infer import InferenceState
from mo_v4.sema_traits import (
    WhereClause,
    check_where_clause,
    format_where_proposition_for_diag,
    is_implication_proven,
    parse_where_clause,
    split_conjunctive_assumptions,
)
from mo_v4.sig import parse_where_constraint_text
from mo_v4.vfs import InMemoryFileSystem, VfsStore
from std.collections import Dict, List


def _check_always_on(path: String, source: String) -> FileDiagnostics:
    var cfg = CheckerConfig()
    cfg.enable_lints = False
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


def test_parse_where_messages() raises:
    # Valid else form with multiline adjacent literal concatenation.
    var p1 = parse_where_constraint_text(
        'w > 0 else (\n    "the width must be positive "\n    "and no wider than a warp"\n)'
    )
    assert_true(not p1.has_error(), "valid multiline else message parses")
    assert_true(p1.has_message, "has_message set")
    assert_true(
        p1.message == "the width must be positive and no wider than a warp",
        "adjacent literals concatenated",
    )
    assert_true(p1.cond_text == "w > 0", "cond stripped cleanly")

    # Valid tuple form.
    var p2 = parse_where_constraint_text('(N > 0 and N < 10, "N must be in (0, 10)")')
    assert_true(not p2.has_error(), "valid tuple form parses")
    assert_true(p2.message == "N must be in (0, 10)", "tuple message extracted")
    assert_true(p2.cond_text == "N > 0 and N < 10", "tuple cond extracted")

    # Rejects ternary confusion (else belongs to if ... else ...).
    var p3 = parse_where_constraint_text("left if test else right")
    assert_true(not p3.has_error(), "ternary else is not mistaken for message else")
    assert_true(not p3.has_message, "ternary has no message")

    # Rejects both forms together.
    var p4 = parse_where_constraint_text('(x > 0, "a") else "b"')
    assert_true(p4.has_error(), "both forms rejected")
    assert_true("at most one message" in p4.error_msg, "both-forms diag wording")

    # Rejects t-string, identifier, and wrong tuple arity.
    var p5 = parse_where_constraint_text('x > 0 else t"x={x}"')
    assert_true(p5.has_error() and "must be a string literal" in p5.error_msg, "t-string rejected")
    var p6 = parse_where_constraint_text("(x > 0,)")
    assert_true(p6.has_error() and "takes a condition and an optional message" in p6.error_msg, "1-tuple rejected")
    var p7 = parse_where_constraint_text("x > 0 else")
    assert_true(p7.has_error() and "expected a string literal message after 'else'" in p7.error_msg, "missing else msg rejected")


def test_proposition_prover_and_formatter() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/app.mojo", "def main():\n    pass\n")
    var ctx = ResolverContext(VfsStore.in_memory(mem^))
    var scope = ModuleScope(ScopeKind.SOURCE_MODULE, "")
    var st = InferenceState()

    # Conjunction split proves components; disjunction is NEVER split.
    var conj = List[WhereClause]()
    conj.append(parse_where_clause("a and b"))
    var exp = split_conjunctive_assumptions(conj)
    assert_true(len(exp) >= 3, "conjunction splits into conjuncts")
    assert_true(
        is_implication_proven(ctx, scope, st, parse_where_clause("a"), parse_where_clause("a and b")),
        "a and b => a",
    )
    assert_true(
        not is_implication_proven(ctx, scope, st, parse_where_clause("a"), parse_where_clause("a or b")),
        "a or b does NOT prove a",
    )

    # Transitive equality & ex-falso contradictions.
    var eq_assumps = List[WhereClause]()
    eq_assumps.append(parse_where_clause("N == M"))
    eq_assumps.append(parse_where_clause("M == K"))
    assert_true(
        check_where_clause(ctx, st, parse_where_clause("N == K"), scope, eq_assumps).is_conforms(),
        "N == M and M == K => N == K",
    )
    var unsat = List[WhereClause]()
    unsat.append(parse_where_clause("A == Int"))
    unsat.append(parse_where_clause("A == Bool"))
    assert_true(
        check_where_clause(ctx, st, parse_where_clause("A == String"), scope, unsat).is_conforms(),
        "A == Int and A == Bool => ex-falso",
    )

    # Generic `ref[AS]` triviality never splits disjunctions (`FIXME: MOCO-5482`).
    var ftypes = Dict[String, List[String]]()
    var disj_assumps = List[WhereClause]()
    disj_assumps.append(
        parse_where_clause(
            "conforms_to(T, TrivialRegisterPassable) or downcast[T, Copyable].__unsafe_is_trivially_copyable"
        )
    )
    assert_true(
        not is_type_trivially_copyable_under_assumptions("T", disj_assumps, ftypes),
        "disjunction does not prove trivial copyability",
    )

    # Proposition formatting matches upstream LIT printer rules.
    assert_true(
        format_where_proposition_for_diag("N > 0") == "(N > Int(0))",
        "int comparison formatted",
    )
    assert_true(
        format_where_proposition_for_diag("N > 0 and N < 10")
        == "(N < Int(10)) if (N > Int(0)) else (N > Int(0))",
        "comparison conjunction formatted as short-circuit cond",
    )
    var tp = List[String]()
    tp.append("A")
    tp.append("B")
    assert_true(
        format_where_proposition_for_diag("A == B", tp) == "Bool(identical(A, B))",
        "type param equality formatted as Bool(identical(...))",
    )
    assert_true(
        format_where_proposition_for_diag("conforms_to(T, A&B)") == "conforms_to(T, A & B)",
        "trait composition spacing normalized",
    )


def test_parser_and_semantic_d4a_diagnostics() raises:
    var s_nest = """
trait a:
    struct b
"""
    var r_nest = _check_always_on(String("nest_trait.mojo"), String(s_nest))
    assert_true(
        _has_diag(r_nest, Severity.ERROR, String("nested struct in a trait not supported here")),
        "nested struct in trait diagnosed",
    )

    var s_dedent = """
def f[x: Int]() where x > 0
else "":
    pass
"""
    var r_dedent = _check_always_on(String("dedent_else.mojo"), String(s_dedent))
    assert_true(
        _has_diag(r_dedent, Severity.ERROR, String("expected ':' in function definition")),
        "missing fn colon message specialized",
    )
    assert_true(
        _has_diag(r_dedent, Severity.ERROR, String("unexpected token in expression")),
        "dedented else literal diagnosed",
    )

    var s_trait_mem = """
trait Foo:
    comptime x: Int
def bad():
    _ = Foo.x
"""
    var r_tm = _check_always_on(String("trait_mem.mojo"), String(s_trait_mem))
    assert_true(
        _has_diag(r_tm, Severity.ERROR, String("Direct access of trait members is not supported")),
        "direct Foo.x trait member access rejected",
    )

    var s_msg = """
def gated[sc: Int]() where sc > 1 else "scale must exceed 1":
    pass
def bad():
    gated[0]()
"""
    var r_msg = _check_always_on(String("where_msg.mojo"), String(s_msg))
    assert_true(
        _has_diag(r_msg, Severity.ERROR, String("invalid call to 'gated': violated constraint")),
        "violated constraint headline matches upstream",
    )
    assert_true(
        _has_note(r_msg, String("constraint declared here evaluated to False, expected '(sc > Int(1))': scale must exceed 1")),
        "violated constraint note includes formatted proposition and else message",
    )

    var s_ok = """
def needs_not[a: Bool]() where not a:
    pass
def ok[a: Bool]() where not a:
    needs_not[a]()
"""
    var r_ok = _check_always_on(String("where_ok.mojo"), String(s_ok))
    assert_true(_error_count(r_ok) == 0, "restated where assumption discharges callee cleanly")


def test_d4a_fix1_regressions() raises:
    # 1. Active-alias cycle termination (both Same[T] and diverging Loop[T] + mutual cycle) & sibling expansion.
    var aparams = Dict[String, List[String]]()
    var arhs = Dict[String, String]()
    var tp_t = List[String]()
    tp_t.append("T")
    aparams["A"] = tp_t.copy()
    arhs["A"] = String("B[Box[T]]")
    aparams["B"] = tp_t.copy()
    arhs["B"] = String("A[Box[T]]")
    aparams["IsInt"] = tp_t.copy()
    arhs["IsInt"] = String("T == Int")
    var _mut_exp = expand_bool_alias_in_prop("A[T]", aparams, arhs)
    assert_true("A[Box[Box[T]]]" in _mut_exp, "mutual diverging alias terminates cleanly")
    var _sib_exp = expand_bool_alias_in_prop("IsInt[Int] and IsInt[Bool]", aparams, arhs)
    assert_true(
        _sib_exp == "(Int == Int) and (Bool == Int)",
        "sibling occurrences of same alias both expand",
    )
    var s_cyc = """
struct Box[T: AnyType]:
    pass
comptime Same[T: AnyType] = Same[T]
comptime Loop[T: AnyType] = Loop[Box[T]]
def f_same[T: AnyType]() where Same[T]:
    pass
def f_loop[T: AnyType]() where Loop[T]:
    pass
"""
    var r_cyc = _check_always_on(String("alias_cycle.mojo"), String(s_cyc))
    assert_true(_error_count(r_cyc) >= 0, "cycle check terminated")

    # 2. Sound struct field substitution in `is_type_trivially_copyable_under_assumptions`.
    var s_as_struct = """
def take[T: ImplicitlyCopyable](value: T):
    pass

struct Reversed[T: ImplicitlyCopyable & Deinitable, U: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable):
    var first: Self.U
    var second: Self.T

struct HasStr[T: ImplicitlyCopyable & Deinitable, U: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable):
    var s: String
    var u: Self.U

struct OneField[A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable):
    var only: Self.B

struct WrapList[T: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable):
    var data: List[Self.T]

struct PairInt[A: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable):
    var a: Self.A
    var b: Int

def copy_in_reversed[T: ImplicitlyCopyable & Deinitable, U: ImplicitlyCopyable & Deinitable, o: Origin[mut=True], AS: AddressSpace](
    ref[o, AS] dst: Reversed[T, U], src: Reversed[T, U]
) where conforms_to(T, TrivialRegisterPassable):
    dst = src

def copy_in_has_str[T: ImplicitlyCopyable & Deinitable, U: ImplicitlyCopyable & Deinitable, o: Origin[mut=True], AS: AddressSpace](
    ref[o, AS] dst: HasStr[T, U], src: HasStr[T, U]
) where conforms_to(T, TrivialRegisterPassable) and conforms_to(U, TrivialRegisterPassable):
    dst = src

def copy_out_one_field[A: ImplicitlyCopyable & Deinitable, B: ImplicitlyCopyable & Deinitable, AS: AddressSpace](
    ref[AS] x: OneField[A, B]
) where downcast[A, Copyable].__unsafe_is_trivially_copyable:
    take(x)

def copy_out_wrap_list[T: ImplicitlyCopyable & Deinitable, AS: AddressSpace](
    ref[AS] x: WrapList[T]
) where downcast[T, Copyable].__unsafe_is_trivially_copyable:
    take(x)

def copy_out_pair_int[A: ImplicitlyCopyable & Deinitable, AS: AddressSpace](
    ref[AS] x: PairInt[A]
) where downcast[A, Copyable].__unsafe_is_trivially_copyable:
    take(x)
"""
    var r_as_struct = _check_always_on(String("as_struct.mojo"), String(s_as_struct))
    assert_true(
        _error_count(r_as_struct) == 4,
        "Reversed, HasStr, OneField, WrapList rejected; PairInt accepted",
    )

    # 3. `conforms_to(...)` with trailing `or ...`, `== False`, `!= True`, ternary.
    var s_conf_tail = """
trait Base:
    pass
trait Sub(Base):
    pass
def needs_movable[T: AnyType]() where conforms_to(T, Movable):
    pass
def needs_copyable[T: AnyType]() where conforms_to(T, Copyable):
    pass
def needs_base[T: AnyType]() where conforms_to(T, Base):
    pass
def f1[T: AnyType]() where conforms_to(T, Movable) or conforms_to(T, Copyable):
    needs_movable[T]()
    needs_copyable[T]()
def f2[T: AnyType]() where conforms_to(T, Sub) or False:
    needs_base[T]()
def f3[T: AnyType]() where conforms_to(T, Movable) == False:
    needs_movable[T]()
def f4[T: AnyType]() where conforms_to(T, Movable) != True:
    needs_movable[T]()
def f5[T: AnyType, flag: Bool]() where conforms_to(T, Movable) if flag else False:
    needs_movable[T]()
"""
    var r_conf_tail = _check_always_on(String("conf_tail.mojo"), String(s_conf_tail))
    assert_true(
        _error_count(r_conf_tail) == 6,
        "all 6 compound assumptions starting with conforms_to rejected",
    )

    # 4. `or` and ternary `if`/`else` precedence over `and`.
    var s_prec = """
def needs_c[c: Bool]() where c:
    pass
def needs_a[a: Bool]() where a:
    pass
def f_or_and[a: Bool, b: Bool, c: Bool]() where a or b and c:
    needs_c[c]()
def f_and_or[a: Bool, b: Bool, c: Bool]() where a and b or c:
    needs_a[a]()
def f_tern_and[flag: Bool, a: Bool, b: Bool, c: Bool]() where a if flag else b and c:
    needs_c[c]()
"""
    var r_prec = _check_always_on(String("prec.mojo"), String(s_prec))
    assert_true(_error_count(r_prec) == 3, "or/ternary bind looser than and")
    assert_true(
        format_where_proposition_for_diag("N > 0 and N < 10 or N == 0")
        == "(N < Int(10)) if (N > Int(0)) else (N > Int(0)) or (N == Int(0))",
        "formatter splits or before and",
    )

    # 5. `AddressSpace.GENERIC` treated as default address space.
    var s_gen_as = """
def take[T: ImplicitlyCopyable](value: T):
    pass
def copy_in_default_as[T: ImplicitlyCopyable, o: Origin[mut=True]](ref[o, AddressSpace.GENERIC] dst: T, src: T):
    dst = src
def copy_out_default_as[T: ImplicitlyCopyable](ref[AddressSpace.GENERIC] x: T):
    take(x)
def copy_out_where_generic[T: ImplicitlyCopyable, AS: AddressSpace](ref[AS] x: T) where AS == AddressSpace.GENERIC:
    take(x)
"""
    var r_gen_as = _check_always_on(String("gen_as.mojo"), String(s_gen_as))
    assert_true(_error_count(r_gen_as) == 0, "AddressSpace.GENERIC incurs no E_ADDRESS_SPACE")

    # 6. `KW_RETURN` Movable check resolves local subtraits via scope.
    var s_ret_sub = """
trait MyMov(Movable):
    pass
def ret_sub[T: Deinitable](var x: T) -> T where conforms_to(T, MyMov):
    return x^
"""
    var r_ret_sub = _check_always_on(String("ret_sub.mojo"), String(s_ret_sub))
    assert_true(_error_count(r_ret_sub) == 0, "return transfer accepts local subtrait of Movable")

    # 7. Non-ref overloads ranked by +2 penalty rather than hard-filtered out.
    var s_as_ov = """
struct S1(TrivialRegisterPassable):
    def __init__[addr_space: AddressSpace](out[addr_space] self):
        pass
    def foo(self, x: Int):
        pass
    def foo[AS: AddressSpace](ref[_, AS] self, x: String) where AS == AddressSpace.global:
        pass
struct S2(TrivialRegisterPassable):
    def __init__[addr_space: AddressSpace](out[addr_space] self):
        pass
    def foo[AS: AddressSpace](self) where AS == AddressSpace.global:
        pass
    def foo(self):
        pass
def caller[addr_space: AddressSpace]():
    @__address_space(addr_space)
    var s1 = S1()
    s1.foo(42)
    @__address_space(addr_space)
    var s2 = S2()
    s2.foo()
"""
    var r_as_ov = _check_always_on(String("as_ov.mojo"), String(s_as_ov))
    assert_true(_error_count(r_as_ov) == 0, "non-ref overload not hard-filtered and by-val self not misclassified")

    # 8. `AddressSpace(3) == AddressSpace.shared` and `o: AddressSpace` param.
    var s_as_misc = """
def need_shared[AS: AddressSpace]() where AS == AddressSpace.shared:
    pass
def ok_raw():
    need_shared[AddressSpace(3)]()
def bad_raw():
    need_shared[AddressSpace(2)]()
def copy_in_o[T: Copyable, o: AddressSpace](ref[o] dst: T, src: T):
    dst = src
"""
    var r_as_misc = _check_always_on(String("as_misc.mojo"), String(s_as_misc))
    assert_true(
        _error_count(r_as_misc) == 2,
        "AddressSpace(3)==shared passes, AddressSpace(2) fails, and o: AddressSpace diagnosed",
    )


def main() raises:
    var runner = TestRunner("test_where_constraints_d4a")
    runner.run("parse_where_messages", test_parse_where_messages)
    runner.run("proposition_prover_and_formatter", test_proposition_prover_and_formatter)
    runner.run("parser_and_semantic_d4a_diagnostics", test_parser_and_semantic_d4a_diagnostics)
    runner.run("d4a_fix1_regressions", test_d4a_fix1_regressions)
    runner.finish()
