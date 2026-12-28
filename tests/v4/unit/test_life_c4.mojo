"""Unit tests for M3 Sub-Milestone C4: match exhaustiveness, pattern legality,
or-pattern binding agreement, struct/tuple/enum/union/Optional checks,
guard/if case name lookup, comptime match, linear var implicit copy, and
non-memory ref binding.

Uses package-root imports only (`mo_v4.base`, `mo_v4.engine`, `mo_v4.lifetimes`).
"""

from std.collections import List
from std.sys import argv

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.lifetimes import (
    AccessKind,
    MatchCaseInput,
    PatternSpace,
    check_match_exhaustiveness,
    parse_accesses_contract,
)


def _make_engine() raises -> CheckerEngine:
    var cfg = CheckerConfig()
    return CheckerEngine(cfg^)


def _check_text(
    mut engine: CheckerEngine, path: String, source: String
) -> FileDiagnostics:
    var fid = engine.file_id_for_path(path)
    return engine.check_single_file_text(fid, source, UInt64(1), path)


def _count_severity(res: FileDiagnostics, sev: Severity) -> Int:
    var indices = res.diags.ordered_deduplicated_indices()
    var n = 0
    for i in range(len(indices)):
        if res.diags.records[indices[i]].severity == sev:
            n += 1
    return n


def _has_diag_substr(
    res: FileDiagnostics, sev: Severity, needle: String
) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if d.severity == sev and needle in d.message:
            return True
    return False


def _has_diag_note(res: FileDiagnostics, needle: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        for ni in range(len(d.notes)):
            if needle in d.notes[ni].message:
                return True
    return False


def _format_diags(res: FileDiagnostics) -> String:
    var out = String("")
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        if i > 0:
            out += "; "
        ref d = res.diags.records[indices[i]]
        out += String(
            d.span.line,
            ":",
            d.span.col,
            " [",
            d.code,
            "] ",
            d.message,
        )
    return out^


def test_top_level_and_dunder_match() raises:
    var engine = _make_engine()
    var src = (
        "match 1:\n"
        "    case 0:\n"
        "        pass\n"
        "def f(x: Int):\n"
        "    __match x:\n"
        "        case _:\n"
        "            pass\n"
    )
    var res = _check_text(engine, String("top_match.mojo"), src)
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("'match' must be contained in a function"),
        ),
        _format_diags(res),
    )
    assert_false(
        _has_diag_substr(res, Severity.WARNING, String("not exhaustive")),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("'__match' is deprecated; use 'match'"),
        ),
        _format_diags(res),
    )


def test_pattern_expr_eq_var_ref_and_as() raises:
    var engine = _make_engine()
    var src = (
        "def f(a: Int, pair: Tuple[Int, Int], value: String):\n"
        "    match a:\n"
        "        case -(2):\n"
        "            pass\n"
        "        case pair[0]:\n"
        "            pass\n"
        "        case -a:\n"
        "            pass\n"
        "        case -(1 + 0):\n"
        "            pass\n"
        "        case == 0:\n"
        "            pass\n"
        "        case == -1:\n"
        "            pass\n"
        "        case -1:\n"
        "            pass\n"
        "        case 0 as 1:\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    match pair:\n"
        "        case (_, pair[1] + 1):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    match value:\n"
        "        case var ref x:\n"
        "            _ = x\n"
        "    match value:\n"
        "        case ref var y:\n"
        "            _ = y\n"
        "    match value:\n"
        "        case _ as s:\n"
        "            _ = s.byte_length()\n"
        "    match value:\n"
        '        case == "a":\n'
        "            pass\n"
        "        case _:\n"
        "            pass\n"
    )
    var res = _check_text(engine, String("pat_legality.mojo"), src)
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("expression is not a valid match pattern"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("'==' is redundant when matching a literal"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("nested 'var' or 'ref' patterns are redundant"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res, Severity.ERROR, String("expected a name after 'as'")
        ),
        _format_diags(res),
    )
    assert_false(
        _has_diag_substr(
            res, Severity.ERROR, String("unknown declaration 's'")
        ),
        _format_diags(res),
    )


def test_or_pattern_binding_agreement() raises:
    var engine = _make_engine()
    var src = (
        "def f(point: Tuple[Int, Int], mixed: Tuple[Int, String], opt:"
        " Optional[Int]):\n    match point:\n        case (0, var x) | (1,"
        " 2):\n            pass\n        case _:\n            pass\n    match"
        " point:\n        case (0, var x) | (ref x, 1):\n            pass\n    "
        "    case _:\n            pass\n    match mixed:\n        case (0, var"
        " x) | (var x, _):\n            pass\n        case _:\n           "
        " pass\n    match point:\n        case (2, ref x) | (ref x, 3):\n      "
        "      _ = x\n        case _:\n            pass\n    match (opt,"
        " opt):\n        case (.some(x), .none) | (.none, .some(x)):\n         "
        "   _ = x\n        case _:\n            pass\n"
    )
    var res = _check_text(engine, String("or_pat.mojo"), src)
    assert_true(
        _has_diag_substr(
            res, Severity.ERROR, String("must bind the same names; 'x'")
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res, Severity.ERROR, String("must use the same 'var'/'ref' kind")
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("has incompatible types across alternatives"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_note(
            res,
            String(
                "first alternative has type 'String', this alternative has type"
                " 'Int'"
            ),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(res, Severity.WARNING, String("case is unreachable")),
        _format_diags(res),
    )


def test_tuple_and_struct_patterns() raises:
    var engine = _make_engine()
    var src = (
        "@fieldwise_init\n"
        "struct Vec3:\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "    var z: Int\n"
        "def f(a: Int, point: Tuple[Int, Int], v: Vec3, s: String):\n"
        "    match point:\n"
        "        case (0, 0, 0):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    match a:\n"
        "        case 0 | (1, 2):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    match v:\n"
        "        case Int(x=0):\n"
        "            pass\n"
        "        case Vec3(w=0):\n"
        "            pass\n"
        "        case Vec3(x=0, x=1):\n"
        "            pass\n"
        "        case Vec3(0, y=1):\n"
        "            pass\n"
        "        case Vec3(x=0, *y):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    match s:\n"
        "        case String():\n"
        "            pass\n"
        "def g[*Ts: Movable](t: Tuple[*Ts]):\n"
        "    match t:\n"
        "        case (a, b):\n"
        "            pass\n"
    )
    var res = _check_text(engine, String("tup_struct.mojo"), src)
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("of 2 elements against a pattern with 3 elements"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("expected a tuple type to match against, got 'Int'"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String(
                "cannot match value of type 'Vec3' against pattern type 'Int'"
            ),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res, Severity.ERROR, String("'w' is not a field of 'Vec3'")
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res, Severity.ERROR, String("keyword argument 'x' was already used")
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String(
                "struct patterns do not support positional or unpacked"
                " arguments"
            ),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("struct pattern without subpatterns does not test anything"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("cannot match value of parametric tuple type"),
        ),
        _format_diags(res),
    )
    assert_false(
        _has_diag_substr(res, Severity.WARNING, String("not exhaustive")),
        _format_diags(res),
    )


def test_enum_union_optional_and_guard_case() raises:
    var engine = _make_engine()
    var src = (
        "union Tok(ImplicitlyCopyable):\n"
        "    case eof()\n"
        "    case word(String)\n"
        "    case span(Int, Int)\n"
        "def f(opt: Optional[Int], t: Tok):\n"
        "    match opt:\n"
        "        case Optional.none():\n"
        "            pass\n"
        "        case Optional.some():\n"
        "            pass\n"
        "        case Optional.Nope:\n"
        "            pass\n"
        "        case .some(a, b):\n"
        "            pass\n"
        "        case .some(w=_):\n"
        "            pass\n"
        "        case .some(*rest):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    match t:\n"
        "        case .eof(x):\n"
        "            pass\n"
        "        case .word():\n"
        "            pass\n"
        "        case .span(a):\n"
        "            pass\n"
        "        case .word(w=_):\n"
        "            pass\n"
        "        case .span(*rest):\n"
        "            pass\n"
        "        case .line():\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    guard case .Word(_) = t else:\n"
        "        return\n"
        "    __guard case .Some(v) = opt else:\n"
        "        return\n"
    )
    var res = _check_text(engine, String("enum_union.mojo"), src)
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("enum case 'none' has no associated value"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String(
                "enum case 'some' requires a payload pattern inside the"
                " parentheses"
            ),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("'Nope' is not a case of 'Optional[Int]'"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("expected 1 subpattern for enum case 'some', found 2"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("enum case patterns do not support keyword arguments"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("enum case patterns do not support unpacked arguments"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("expected 0 subpatterns for union case 'eof', found 1"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("expected 1 subpattern for union case 'word', found 0"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("expected 2 subpatterns for union case 'span', found 1"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("union case patterns do not support keyword arguments"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("union case patterns do not support unpacked arguments"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res, Severity.ERROR, String("'line' is not a case of 'Tok'")
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("'Word' is not a case of 'Tok'; did you mean 'word'?"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String(
                "'Some' is not a case of 'Optional[Int]'; did you mean 'some'?"
            ),
        ),
        _format_diags(res),
    )


def test_open_enum_parametric_exhaustivity_and_bool11() raises:
    var engine = _make_engine()
    var src = (
        "enum OpenColor(ImplicitlyCopyable):\n    case red\n    case green\n   "
        " comptime _enum_is_exhaustive = False\nenum ParamColor[is_exhaustive:"
        " Bool](ImplicitlyCopyable):\n    case red\n    case green\n   "
        " comptime _enum_is_exhaustive ="
        " Self.is_exhaustive\n@fieldwise_init\nstruct Vec3:\n    var x: Int\n  "
        "  var y: Int\n    var z: Int\ndef f[ex: Bool](c: OpenColor, p:"
        " ParamColor[ex], flag: Bool, v: Vec3):\n    match c:\n        case"
        " .red:\n            pass\n        case .red:\n            pass\n   "
        " match p:\n        case .red:\n            pass\n    match (flag,"
        " flag, flag, flag, flag, flag, flag, flag, flag, flag, flag):\n       "
        " case (True, True, True, True, True, True, True, True, True, True,"
        " True):\n            pass\n    match v:\n        case Vec3(x=0, y=0,"
        " z=0):\n            pass\n"
    )
    var res = _check_text(engine, String("exh.mojo"), src)
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("case is unreachable; 'red' is already covered"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("'_enum_is_exhaustive' must be statically known"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("'match' is too complex to check for exhaustivity"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("'match' is not exhaustive; add a '_' case"),
        ),
        _format_diags(res),
    )


def test_match_space_product_literal_set_and_open_enum() raises:
    var elems = List[PatternSpace]()
    elems.append(PatternSpace.bool_space())
    elems.append(PatternSpace.int_space())
    var prod = PatternSpace.tuple_space(elems)
    var cases = List[MatchCaseInput]()
    cases.append(MatchCaseInput.from_text(String("(True, 0)")))
    var r = check_match_exhaustiveness(prod, cases)
    assert_false(r.is_too_complex)
    assert_false(r.is_exhaustive)
    assert_equal(len(r.diagnostics), 1)
    assert_true("add a '_' case" in r.diagnostics[0].message)

    var open_names = List[String]()
    open_names.append(String("red"))
    open_names.append(String("green"))
    var open_sp = PatternSpace.enum_space(
        String("OpenColor"), open_names, is_exhaustive=False
    )
    var ocases = List[MatchCaseInput]()
    ocases.append(MatchCaseInput.from_text(String(".red")))
    ocases.append(MatchCaseInput.from_text(String(".red")))
    var or_res = check_match_exhaustiveness(open_sp, ocases)
    assert_equal(len(or_res.unreachable_arm_indices), 1)
    assert_false(or_res.is_exhaustive)


def test_comptime_match_rules() raises:
    var engine = _make_engine()
    var src = (
        "def f1[x: Int]():\n"
        "    comptime match x:\n"
        "        case var y:\n"
        "            pass\n"
        "def f2[x: Int]():\n"
        "    comptime match x:\n"
        "        case ref y:\n"
        "            pass\n"
        "def f3[flag: Bool]():\n"
        "    comptime match flag:\n"
        "        case True:\n"
        "            pass\n"
        "        case False:\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "def f4[x: Tuple[Int, Int]]():\n"
        "    comptime match x:\n"
        "        case (0, y) | (1, 2):\n"
        "            pass\n"
    )
    var res = _check_text(engine, String("ct_match.mojo"), src)
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("'var' bindings are not supported in 'comptime match'"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("'ref' bindings are not supported in 'comptime match'"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("case is unreachable; previous cases cover every value"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.WARNING,
            String("'match' is not exhaustive; add a '_' case"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("or-pattern alternatives must bind the same names; 'y'"),
        ),
        _format_diags(res),
    )


def test_linear_var_binding_implicit_copy() raises:
    var engine = _make_engine()
    var src = (
        "struct SomeLinearType(Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        pass\n"
        "    def consume(deinit self):\n"
        "        pass\n"
        "def make_pair() -> Tuple[SomeLinearType, SomeLinearType]:\n"
        "    return SomeLinearType(), SomeLinearType()\n"
        "def bad1(var v: SomeLinearType, cond: Bool):\n"
        "    match v^:\n"
        "        case var x if cond:\n"
        "            x^.consume()\n"
        "        case _:\n"
        "            pass\n"
        "def bad2(pair: Tuple[SomeLinearType, SomeLinearType]):\n"
        "    match pair:\n"
        "        case (var x, _):\n"
        "            x^.consume()\n"
        "def bad3():\n"
        "    match make_pair():\n"
        "        case (var value, ref reference):\n"
        "            _ = reference\n"
        "def good(var pair: Tuple[SomeLinearType, SomeLinearType], n: Int):\n"
        "    match pair^:\n"
        "        case (var x, _):\n"
        "            x^.consume()\n"
        "    match n:\n"
        "        case var m:\n"
        "            _ = m\n"
    )
    var res = _check_text(engine, String("lin_match.mojo"), src)
    var indices = res.diags.ordered_deduplicated_indices()
    var copy_errs = 0
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if (
            d.severity == Severity.ERROR
            and "cannot be implicitly copied" in d.message
        ):
            copy_errs += 1
    assert_equal(copy_errs, 3, _format_diags(res))
    assert_false(
        _has_diag_substr(
            res, Severity.ERROR, String("doesn't have a memory origin")
        ),
        _format_diags(res),
    )


def test_non_memory_ref_binding() raises:
    var engine = _make_engine()
    var src = (
        "def bad():\n"
        "    match Int():\n"
        "        case ref z:\n"
        "            _ = z\n"
        "def good(s: String):\n"
        "    match s:\n"
        "        case ref z:\n"
        "            _ = z\n"
        "    match 42:\n"
        "        case _ as x:\n"
        "            _ = x + 1\n"
    )
    var res = _check_text(engine, String("ref_match.mojo"), src)
    var indices = res.diags.ordered_deduplicated_indices()
    var orig_errs = 0
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if (
            d.severity == Severity.ERROR
            and "doesn't have a memory origin in 'ref' binding" in d.message
        ):
            orig_errs += 1
    assert_equal(orig_errs, 1, _format_diags(res))


def test_duplicate_binding_and_invalid_init_pattern() raises:
    var engine = _make_engine()
    var src = (
        "@fieldwise_init\n"
        "struct SourceRange:\n"
        "    var start: Int\n"
        "    var end: Int\n"
        "union Token:\n"
        "    case eof()\n"
        "    case source_range(SourceRange)\n"
        "def f(point: Tuple[Int, Int], tok: Token):\n"
        "    match point:\n"
        "        case (var x, var x):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "    match tok:\n"
        "        case .source_range({0, 5}):\n"
        "            pass\n"
        "        case .eof():\n"
        "            pass\n"
    )
    var res = _check_text(engine, String("dup_init.mojo"), src)
    assert_true(
        _has_diag_substr(
            res, Severity.ERROR, String("invalid redefinition of 'x'")
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_note(res, String("previous definition here")),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res,
            Severity.ERROR,
            String("initializer-list patterns require field names"),
        ),
        _format_diags(res),
    )
    assert_true(
        _has_diag_substr(
            res, Severity.WARNING, String("missing case for 'source_range'")
        ),
        _format_diags(res),
    )


def test_valid_corpus_match_patterns_zero_diags() raises:
    var engine = _make_engine()
    var src = (
        "@fieldwise_init\nstruct CustomInfo(ImplicitlyCopyable):\n    var kind:"
        " Int\n    var msg: String\nunion Kind(ImplicitlyCopyable):\n    case"
        " eof()\n    case error()\n    case some(Int)\n    case"
        " custom(CustomInfo)\nstruct MyEnumLike(Equatable, ImplicitlyCopyable,"
        " TrivialRegisterPassable):\n    var _value: Int\n    comptime a ="
        " Self(0)\n    comptime b = Self(1)\n    def"
        " _get_enum_discriminant(self) -> Int:\n        return self._value\ndef"
        " ok(k: Kind, opt: Optional[Int], s: String, out_axis: Int, me:"
        " MyEnumLike):\n    match k:\n        case (\n            .eof()\n     "
        "       | .error()\n        ):\n            pass\n        case"
        " .some(val) if val == out_axis:\n            _ = val\n        case"
        " .custom({kind = kind}):\n            _ = kind\n        case _:\n     "
        "       pass\n    match k:\n        case .eof():\n            pass\n   "
        "     case .error():\n            pass\n        case .some(_):\n       "
        "     pass\n        case .custom({kind = kind}):\n            _ ="
        " kind\n    match opt:\n        case Optional.some(ref elt):\n         "
        "   _ = elt\n        case Optional.none:\n            pass\n    match"
        " me:\n        case .a:\n            pass\n        case .b:\n          "
        '  pass\n    match s:\n        case == (String("hello")):\n           '
        " pass\n        case _:\n            pass\n    guard case .some(v) ="
        " opt else:\n        return\n    _ = v\n"
    )
    var res = _check_text(engine, String("valid_corpus.mojo"), src)
    assert_equal(_count_severity(res, Severity.ERROR), 0, _format_diags(res))
    assert_equal(_count_severity(res, Severity.WARNING), 0, _format_diags(res))


def test_parametric_enum_concrete_exhaustivity() raises:
    var engine = _make_engine()
    var src = (
        "enum PE[ex: Bool](ImplicitlyCopyable):\n"
        "    case a\n"
        "    case b\n"
        "    comptime _enum_is_exhaustive = Self.ex\n"
        "enum PEDef[ex: Bool = True](ImplicitlyCopyable):\n"
        "    case a\n"
        "    case b\n"
        "    comptime _enum_is_exhaustive = Self.ex\n"
        "def ok_true(p: PE[True]):\n"
        "    match p:\n"
        "        case .a:\n"
        "            pass\n"
        "        case .b:\n"
        "            pass\n"
        "def ok_kw_true(p: PE[ex=True]):\n"
        "    match p:\n"
        "        case .a:\n"
        "            pass\n"
        "        case .b:\n"
        "            pass\n"
        "def ok_false(p: PE[False]):\n"
        "    match p:\n"
        "        case .a:\n"
        "            pass\n"
        "        case .b:\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "def ok_def(p: PEDef):\n"
        "    match p:\n"
        "        case .a:\n"
        "            pass\n"
        "        case .b:\n"
        "            pass\n"
    )
    var ok_res = _check_text(engine, String("pe_ok.mojo"), src)
    assert_equal(
        _count_severity(ok_res, Severity.ERROR), 0, _format_diags(ok_res)
    )
    assert_equal(
        _count_severity(ok_res, Severity.WARNING), 0, _format_diags(ok_res)
    )

    var bad_src = (
        "enum PE[ex: Bool](ImplicitlyCopyable):\n"
        "    case a\n"
        "    case b\n"
        "    comptime _enum_is_exhaustive = Self.ex\n"
        "def warn_true(p: PE[True]):\n"
        "    match p:\n"
        "        case .a:\n"
        "            pass\n"
        "def warn_false(p: PE[False]):\n"
        "    match p:\n"
        "        case .a:\n"
        "            pass\n"
        "        case .b:\n"
        "            pass\n"
        "def bad_unknown[ex: Bool](p: PE[ex]):\n"
        "    match p:\n"
        "        case .a:\n"
        "            pass\n"
    )
    var bad_res = _check_text(engine, String("pe_bad.mojo"), bad_src)
    assert_equal(
        _count_severity(bad_res, Severity.ERROR), 1, _format_diags(bad_res)
    )
    assert_true(
        _has_diag_substr(
            bad_res,
            Severity.ERROR,
            String("'_enum_is_exhaustive' must be statically known"),
        ),
        _format_diags(bad_res),
    )
    assert_true(
        _has_diag_substr(
            bad_res, Severity.WARNING, String("missing case for 'b'")
        ),
        _format_diags(bad_res),
    )
    assert_true(
        _has_diag_substr(bad_res, Severity.WARNING, String("add a '_' case")),
        _format_diags(bad_res),
    )


def test_brace_init_finite_struct_exhaustiveness() raises:
    var engine = _make_engine()
    var ok_src = (
        "@fieldwise_init\n"
        "struct Flags(ImplicitlyCopyable):\n"
        "    var a: Bool\n"
        "    var b: Bool\n"
        "def ok_wild(fl: Flags):\n"
        "    match fl:\n"
        "        case {a = _}:\n"
        "            pass\n"
        "def ok_split(fl: Flags):\n"
        "    match fl:\n"
        "        case {a = True}:\n"
        "            pass\n"
        "        case {a = False}:\n"
        "            pass\n"
    )
    var ok_res = _check_text(engine, String("flags_ok.mojo"), ok_src)
    assert_equal(
        _count_severity(ok_res, Severity.ERROR), 0, _format_diags(ok_res)
    )
    assert_equal(
        _count_severity(ok_res, Severity.WARNING), 0, _format_diags(ok_res)
    )

    var warn_src = (
        "@fieldwise_init\n"
        "struct Flags(ImplicitlyCopyable):\n"
        "    var a: Bool\n"
        "    var b: Bool\n"
        "def warn_missing(fl: Flags):\n"
        "    match fl:\n"
        "        case {a = True}:\n"
        "            pass\n"
        "def warn_dup(fl: Flags):\n"
        "    match fl:\n"
        "        case {a = _}:\n"
        "            pass\n"
        "        case {a = True}:\n"
        "            pass\n"
    )
    var warn_res = _check_text(engine, String("flags_warn.mojo"), warn_src)
    assert_equal(
        _count_severity(warn_res, Severity.ERROR), 0, _format_diags(warn_res)
    )
    assert_true(
        _has_diag_substr(warn_res, Severity.WARNING, String("False, False")),
        _format_diags(warn_res),
    )
    assert_true(
        _has_diag_substr(warn_res, Severity.WARNING, String("unreachable")),
        _format_diags(warn_res),
    )


def test_type_alias_struct_pattern() raises:
    var engine = _make_engine()
    var ok_src = (
        "@fieldwise_init\n"
        "struct Vec3(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "comptime VecAlias = Vec3\n"
        "def ok_pat(v: Vec3):\n"
        "    match v:\n"
        "        case VecAlias(x=0):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "def ok_subj(v: VecAlias):\n"
        "    match v:\n"
        "        case Vec3(x=0):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
    )
    var ok_res = _check_text(engine, String("alias_pat_ok.mojo"), ok_src)
    assert_equal(
        _count_severity(ok_res, Severity.ERROR), 0, _format_diags(ok_res)
    )
    assert_equal(
        _count_severity(ok_res, Severity.WARNING), 0, _format_diags(ok_res)
    )

    var bad_src = (
        "@fieldwise_init\n"
        "struct Vec3(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "@fieldwise_init\n"
        "struct Other(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "comptime OtherAlias = Other\n"
        "def bad_alias(v: Vec3):\n"
        "    match v:\n"
        "        case OtherAlias(x=0):\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
    )
    var bad_res = _check_text(engine, String("alias_pat_bad.mojo"), bad_src)
    assert_equal(
        _count_severity(bad_res, Severity.ERROR), 1, _format_diags(bad_res)
    )
    assert_true(
        _has_diag_substr(
            bad_res,
            Severity.ERROR,
            String(
                "cannot match value of type 'Vec3' against pattern type"
                " 'OtherAlias'"
            ),
        ),
        _format_diags(bad_res),
    )


def test_move_consuming_tuple_matches() raises:
    var engine = _make_engine()
    var ok_src = (
        "struct NC(Movable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        self.v = move.v\n"
        "    def take(deinit self) -> Int:\n"
        "        return self.v\n"
        "def ok_multi(var a: NC, var b: NC):\n"
        "    match a^, b^:\n"
        "        case (var x, var y):\n"
        "            _ = x^.take() + y^.take()\n"
        "def ok_paren(var a: NC, var b: NC):\n"
        "    match (a^, b^):\n"
        "        case (var x, var y):\n"
        "            _ = x^.take() + y^.take()\n"
    )
    var ok_res = _check_text(engine, String("tup_take_ok.mojo"), ok_src)
    assert_equal(
        _count_severity(ok_res, Severity.ERROR), 0, _format_diags(ok_res)
    )
    assert_equal(
        _count_severity(ok_res, Severity.WARNING), 0, _format_diags(ok_res)
    )

    var bad_src = (
        "struct NC(Movable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        self.v = move.v\n"
        "    def take(deinit self) -> Int:\n"
        "        return self.v\n"
        "def bad_unconsumed(var a: NC, var b: NC):\n"
        "    match a, b:\n"
        "        case (var x, var y):\n"
        "            _ = x^.take() + y^.take()\n"
        "def bad_mixed(var a: NC, b: NC):\n"
        "    match a^, b:\n"
        "        case (var x, var y):\n"
        "            _ = x^.take() + y^.take()\n"
    )
    var bad_res = _check_text(engine, String("tup_take_bad.mojo"), bad_src)
    var ic_errs = 0
    var indices = bad_res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = bad_res.diags.records[indices[i]]
        if (
            d.severity == Severity.ERROR
            and "cannot be implicitly copied" in d.message
        ):
            ic_errs += 1
    assert_true(ic_errs >= 3, _format_diags(bad_res))


def test_parse_accesses_contract_comments_and_quotes() raises:
    var c_ok = parse_accesses_contract(
        String(
            "__accesses(\n"
            "    # comment, with ) ignored\n"
            "    mut pair.first # inline # comment\n"
            "    , read pair.second\n"
            ")"
        )
    )
    assert_equal(c_ok.parse_error, "", c_ok.parse_error)
    assert_true(c_ok.has_contract, "expected has_contract=True")
    assert_equal(len(c_ok.entries), 2)
    assert_equal(c_ok.entries[0].path, "pair.first")
    assert_true(c_ok.entries[0].kind == AccessKind.MUT)
    assert_equal(c_ok.entries[1].path, "pair.second")
    assert_true(c_ok.entries[1].kind == AccessKind.READ)

    var c_q = parse_accesses_contract(String('__accesses("foo#bar,baz")'))
    assert_true(
        "foo#bar,baz" in c_q.parse_error,
        String(
            t"expected quoted # and , preserved in error, got:"
            t" {c_q.parse_error}"
        ),
    )

    var c_ro = parse_accesses_contract(
        String('__accesses("__unsafe_nested_origins_read_only" # trailing\n)')
    )
    assert_equal(c_ro.parse_error, "", c_ro.parse_error)
    assert_true(c_ro.has_contract and c_ro.nested_read_only)

    var c_empty = parse_accesses_contract(
        String("__accesses(\n    # only comment\n)")
    )
    assert_equal(c_empty.parse_error, "", c_empty.parse_error)
    assert_false(c_empty.has_contract)

    # Parity cases: comment_before_dot, nested_brackets_comma, bare_mut_comment, space_before_paren.
    var c_dot = parse_accesses_contract(String("__accesses(mut p # c\n.a)"))
    assert_true(
        c_dot.parse_error.byte_length() > 0,
        "comment before dot must be rejected by parse_accesses_contract",
    )
    assert_false(c_dot.has_contract)

    var c_nest = parse_accesses_contract(
        String("__accesses(mut a[0, 1], read b)")
    )
    assert_equal(c_nest.parse_error, "", c_nest.parse_error)
    assert_true(c_nest.has_contract)
    assert_equal(len(c_nest.entries), 2)
    assert_equal(c_nest.entries[0].path, "a[0, 1]")
    assert_true(c_nest.entries[0].kind == AccessKind.MUT)
    assert_equal(c_nest.entries[1].path, "b")
    assert_true(c_nest.entries[1].kind == AccessKind.READ)

    var c_bare = parse_accesses_contract(String("__accesses(mut # comment\n)"))
    assert_true(
        "invalid __accesses entry 'mut'" in c_bare.parse_error,
        String(t"expected bare mut error, got: {c_bare.parse_error}"),
    )
    assert_false(c_bare.has_contract)

    var c_sp = parse_accesses_contract(String("__accesses (mut a)"))
    assert_equal(c_sp.parse_error, "", c_sp.parse_error)
    assert_true(c_sp.has_contract)
    assert_equal(len(c_sp.entries), 1)
    assert_equal(c_sp.entries[0].path, "a")

    var c_unbal = parse_accesses_contract(
        String("__accesses(mut a[0, )], read b)")
    )
    assert_true(
        "invalid origin path 'a[0, )]'" in c_unbal.parse_error,
        String(
            t"expected invalid origin path error for a[0, )], got:"
            t" {c_unbal.parse_error}"
        ),
    )
    assert_equal(len(c_unbal.entries), 1)
    assert_equal(c_unbal.entries[0].path, "b")

    var c_mism = parse_accesses_contract(
        String("__accesses(mut a[0, (1, 2], read b))")
    )
    assert_true(
        "invalid origin path" in c_mism.parse_error,
        String(
            t"expected invalid origin path error for c_mism, got:"
            t" {c_mism.parse_error}"
        ),
    )
    assert_false(c_mism.has_contract)

    var c_ident = parse_accesses_contract(String("__accesses_foo (mut a)"))
    assert_true(
        "unknown access permission '__accesses_foo'" in c_ident.parse_error,
        String(
            t"expected unknown access permission '__accesses_foo', got:"
            t" {c_ident.parse_error}"
        ),
    )
    assert_false(c_ident.has_contract)


def main() raises:
    var args = argv()
    var filt = String(args[1]) if len(args) > 1 else String("")
    var r = TestRunner(String("test_life_c4"), filt)
    r.run("test_top_level_and_dunder_match", test_top_level_and_dunder_match)
    r.run(
        "test_pattern_expr_eq_var_ref_and_as",
        test_pattern_expr_eq_var_ref_and_as,
    )
    r.run(
        "test_or_pattern_binding_agreement", test_or_pattern_binding_agreement
    )
    r.run("test_tuple_and_struct_patterns", test_tuple_and_struct_patterns)
    r.run(
        "test_enum_union_optional_and_guard_case",
        test_enum_union_optional_and_guard_case,
    )
    r.run(
        "test_open_enum_parametric_exhaustivity_and_bool11",
        test_open_enum_parametric_exhaustivity_and_bool11,
    )
    r.run(
        "test_match_space_product_literal_set_and_open_enum",
        test_match_space_product_literal_set_and_open_enum,
    )
    r.run("test_comptime_match_rules", test_comptime_match_rules)
    r.run(
        "test_linear_var_binding_implicit_copy",
        test_linear_var_binding_implicit_copy,
    )
    r.run("test_non_memory_ref_binding", test_non_memory_ref_binding)
    r.run(
        "test_duplicate_binding_and_invalid_init_pattern",
        test_duplicate_binding_and_invalid_init_pattern,
    )
    r.run(
        "test_valid_corpus_match_patterns_zero_diags",
        test_valid_corpus_match_patterns_zero_diags,
    )
    r.run(
        "test_parametric_enum_concrete_exhaustivity",
        test_parametric_enum_concrete_exhaustivity,
    )
    r.run(
        "test_brace_init_finite_struct_exhaustiveness",
        test_brace_init_finite_struct_exhaustiveness,
    )
    r.run("test_type_alias_struct_pattern", test_type_alias_struct_pattern)
    r.run(
        "test_move_consuming_tuple_matches", test_move_consuming_tuple_matches
    )
    r.run(
        "test_parse_accesses_contract_comments_and_quotes",
        test_parse_accesses_contract_comments_and_quotes,
    )
    r.finish()
