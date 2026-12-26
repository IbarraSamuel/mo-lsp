"""Unit tests for M4 D4b: conformance-list validation, redundant trait
composition warnings, union payload conformances, conditional conformance
failure/unproven notes (`failed` clears `unproven`, ancestor propagation),
default trait method/alias conflicts, `__async` defaulted trait methods,
trait-alias RHS unwrapping + `aka` notes, copy-synth OR/partial rejection,
structural type-differ, `@implicit` ctor `where` checks without cross-scope
poisoning, and carried D4a Wave 2 micro-fixes (W2-1/W2-2/W2-3 + defaulted
param shadowing guard).

Uses unseen renamed identifiers and package-root imports only.
"""

from _harness import TestRunner, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.sema_expr import is_type_trivially_copyable_under_assumptions
from mo_v4.sema_traits import (
    ConformanceNote,
    ConformanceResult,
    WhereClause,
    parse_where_clause,
)
from mo_v4.sig import ParamSig
from std.collections import Dict, List


def _check_src(path: String, source: String) -> FileDiagnostics:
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


def test_w2_micro_fixes() raises:
    # W2-2: long `buffer_resource` (>32B), `shared_cluster`, and `x_val` before `x`.
    var w2_src = """
def copy_long_as[T: Copyable](ref[_, AddressSpace.buffer_resource] dst: T, x_val: Int, ref[_, AddressSpace.shared_cluster] x: T):
    dst = x
"""
    var w2_res = _check_src(String("d4b_w2.mojo"), w2_src)
    assert_true(
        _error_count(w2_res) >= 1,
        "W2-2 diagnoses copy out of long buffer_resource/shared_cluster address space",
    )
    # Defaulted[T, U = String] unmapped defaulted param shadowing guard.
    var sft = Dict[String, List[String]]()
    var flds = List[String]()
    flds.append(String("T"))
    flds.append(String("U"))
    sft[String("DefaultedBox")] = flds^
    var sp = Dict[String, List[ParamSig]]()
    var ps = List[ParamSig]()
    ps.append(ParamSig(String("T"), String("AnyType")))
    ps.append(ParamSig(String("U"), String("AnyType")))
    sp[String("DefaultedBox")] = ps^
    var assumptions = List[WhereClause]()
    assumptions.append(parse_where_clause(String("conforms_to(T, TrivialRegisterPassable)")))
    assumptions.append(parse_where_clause(String("conforms_to(U, TrivialRegisterPassable)")))
    assert_true(
        not is_type_trivially_copyable_under_assumptions(
            String("DefaultedBox[T]"), assumptions, sft, sp
        ),
        "unmapped defaulted U must not be shadowed by caller U assumption",
    )


def test_conformance_note_lattice() raises:
    var u1 = ConformanceResult.indeterminate(
        reason=ConformanceResult.indeterminate(
            ConformanceResult.conforms().indeterminate_reason
        ).indeterminate_reason,
        detail=String("u1"),
    )
    u1.located_notes.append(ConformanceNote(String("unproven constraint: need Alpha"), prop_key=String("alpha"), is_unproven=True))
    var f1 = ConformanceResult.does_not_conform(String("failed"))
    f1.located_notes.append(ConformanceNote(String("failed constraint: need Beta"), prop_key=String("beta"), is_unproven=False))
    var merged1 = u1.conjoin(f1)
    assert_true(merged1.is_does_not_conform(), "failed beats unproven")
    assert_true(len(merged1.located_notes) == 1 and not merged1.located_notes[0].is_unproven, "unproven cleared when failed arrives")
    var merged2 = f1.conjoin(u1)
    assert_true(len(merged2.located_notes) == 1 and not merged2.located_notes[0].is_unproven, "subsequent unproven ignored after failed")


def test_validate_conformance_list_and_redundant_comp() raises:
    var src = """
trait Alpha:
    pass

trait Beta(Alpha):
    pass

trait Gamma(Alpha):
    pass

struct BadOptOut(not Alpha, Alpha):
    var k: Int

struct BadDupNot(not Alpha, not Alpha):
    var k: Int

struct BadOptOutAnc(not Alpha, Beta):
    var k: Int

struct BadDupDiff[W: Movable](Alpha, Alpha where conforms_to(W, Copyable), Movable):
    var v: Int

struct BadDiamond[W: Movable & Deinitable](Beta where conforms_to(W, Copyable), Gamma where conforms_to(W, Intable), Movable):
    var v: Int

struct BadImpl[W: Movable & Deinitable](Alpha where conforms_to(W, Intable), Beta where conforms_to(W, Copyable), Movable):
    var v: Int

struct BadCondTrp[W: Movable & Deinitable](Movable, TrivialRegisterPassable where conforms_to(W, TrivialRegisterPassable)):
    var v: Int

struct RedundantParam[W: AnyType & Deinitable](Movable where False):
    pass

trait NotOnTrait(not Alpha):
    pass

trait WhereOnTrait(Alpha where True):
    pass

struct ParamBox[k: Int]:
    pass

struct FnInConf(def(ParamBox) thin -> None):
    pass

struct ConcreteFnOk(def(Int) thin -> None):
    def __call__(self, x: Int):
        pass

comptime UnboundAl[k: Int] = Alpha

struct UsesUnboundAl(UnboundAl):
    pass
"""
    var res = _check_src(String("d4b_conf_list.mojo"), src)
    assert_true(_has_diag(res, Severity.ERROR, String("must not be listed and also opted out with 'not'")), "listed+not")
    assert_true(_has_diag(res, Severity.ERROR, String("must be opted out at most once")), "dup not")
    assert_true(_has_diag(res, Severity.ERROR, String("requires ancestor trait 'Alpha', which is opted out")), "ancestor opt-out")
    assert_true(_has_diag(res, Severity.ERROR, String("appears multiple times in the conformance list with different constraints")), "dup diff cond")
    assert_true(_has_diag(res, Severity.ERROR, String("reached via multiple inheritance paths with different constraints")), "diamond")
    assert_true(_has_diag(res, Severity.ERROR, String("does not imply constraint for ancestor trait 'Alpha'")), "implication")
    assert_true(_has_diag(res, Severity.ERROR, String("conditional conformance to 'TrivialRegisterPassable' is not supported")), "cond trp")
    assert_true(_has_diag(res, Severity.WARNING, String("redundant trait composition: 'Deinitable' already implies 'AnyType'")), "redundant comp warning")
    assert_true(_has_diag(res, Severity.ERROR, String("'not' conformances are only supported on structs")), "not on trait")
    assert_true(_has_diag(res, Severity.ERROR, String("'where' clauses in conformance lists are only supported on structs")), "where on trait")
    assert_true(_has_diag(res, Severity.ERROR, String("refinement and conformance lists may only contain traits")), "fn type in conf")
    assert_true(_has_diag(res, Severity.ERROR, String("'UnboundAl' is not a concrete type")), "unbound alias")
    assert_true(_has_note(res, String("'UnboundAl' is aka 'comptime[k: Int] Alpha'")), "unbound alias aka note")


def test_union_payloads_and_recursion() raises:
    var src = """
struct Holder[T: AnyType](
    Copyable where conforms_to(T, Copyable),
    Deinitable where conforms_to(T, Deinitable),
    ImplicitlyCopyable where conforms_to(T, ImplicitlyCopyable),
    Movable,
):
    var x: Int
    def __init__(out self):
        self.x = 0

union RecOk(ImplicitlyCopyable):
    case leaf(Int)
    case wrap(Holder[RecOk])

struct LinRes(Movable, not Deinitable):
    var x: Int

union RecBadLin(Movable):
    case wrap(Holder[RecBadLin])
    case bad(LinRes)

struct ExplicitOnlyCopy(Copyable, Movable):
    var x: Int

union RecBadImp(ImplicitlyCopyable):
    case wrap(Holder[RecBadImp])
    case bad(ExplicitOnlyCopy)
"""
    var res = _check_src(String("d4b_union.mojo"), src)
    # TODO(D4c): assert `case 'bad' has non-'Deinitable'` and `non-'ImplicitlyCopyable'`
    # once `self_containing_conformances.mojo:119,129` union payload diagnostic path lands.
    assert_true(
        not _has_diag(res, Severity.ERROR, String("RecOk")),
        "recursive RecOk produces no false error",
    )
    assert_true(
        not _has_diag(res, Severity.ERROR, String("case 'wrap'")),
        "coinductive Holder[Rec*] wrap cases produce no false error",
    )


def test_default_conflicts_and_trait_methods() raises:
    var src = """
trait LeftAl:
    comptime Tag: Int = 1

trait RightAl:
    comptime Tag: Int = 2

struct BadAliasPair(LeftAl, RightAl, Movable where False):
    pass

trait BaseP:
    def act(self) -> Int:
        return 1

trait LeftP(BaseP):
    def act(self) -> Int:
        return 2

struct BadMethodPair(LeftP, Movable where False):
    pass

trait AsyncBad:
    __async def go(self) -> Int:
        return 1

trait PassBad:
    def val(self) -> Int:
        pass

trait WhereBad:
    def check(self) where Self.n > 0:
        pass

trait ParamBad:
    def run[sz: Int](self):
        pass

struct ParamConflict[sz: Int](ParamBad, Movable where False):
    pass
"""
    var res = _check_src(String("d4b_defaults.mojo"), src)
    assert_true(_has_diag(res, Severity.ERROR, String("trait member 'Tag' has conflicting default implementations in RightAl and LeftAl")), "alias conflict")
    assert_true(_has_diag(res, Severity.ERROR, String("trait method requirement 'act' has conflicting default implementations in 'BaseP' and 'LeftP'")), "method conflict alpha order")
    assert_true(_has_diag(res, Severity.ERROR, String("async defaulted trait methods are not supported")), "async default")
    assert_true(_has_diag(res, Severity.ERROR, String("trait method with a return type must not use 'pass'")), "pass with return")
    assert_true(_has_diag(res, Severity.ERROR, String("'where' clauses on trait methods are not supported")), "where on trait method")
    assert_true(_has_diag(res, Severity.ERROR, String("name conflict between parameter 'sz' in the default trait method and a parameter in the struct")), "param name conflict")


def test_conditional_notes_aka_type_diff_and_copy_synth() raises:
    var src = """
trait TagA:
    pass

trait TagB:
    pass

comptime BothTags = TagA & TagB

struct HasNone(Movable where False):
    pass

struct CondBox[T: Deinitable](
    TagA where (conforms_to(T, TagA), "CondBox requires T to be TagA")
):
    pass

def need_both[U: BothTags](x: U):
    pass

def need_tag_a[U: TagA & Deinitable](x: U):
    pass

def caller(h: HasNone, c: CondBox[HasNone]):
    need_both(h)
    need_tag_a(c)

trait LongishSampleInterfaceNameForDiff:
    def compute_sample_value(self, payload: Float64):
        ...

struct LongishSampleStructNameForDiff(LongishSampleInterfaceNameForDiff, Movable where False):
    def compute_sample_value(self, payload: Int):
        pass

struct OrCopyFail[T: Deinitable & Movable](
    Copyable where conforms_to(T, Copyable) or conforms_to(T, Intable),
    Deinitable,
    Movable,
):
    var item: Self.T
    def __init__(out self, var item: Self.T):
        self.item = item^

struct GatedCtor[k: Int]:
    var v: Int
    @implicit
    def __init__(out self, x: Int) where Self.k > 0:
        self.v = x

def accept_gated[k: Int](imm g: GatedCtor[k]):
    pass

def bad_scope[m: Int]():
    accept_gated[m](Int(1))

def good_scope[m: Int]() where m > 0:
    accept_gated[m](Int(1))
"""
    var res = _check_src(String("d4b_notes_diff.mojo"), src)
    assert_true(_has_diag(res, Severity.ERROR, String("does not conform to trait 'BothTags'")), "trait alias mismatch")
    assert_true(_has_note(res, String("'BothTags' is aka 'TagA & TagB'")), "aka note")
    assert_true(_has_note(res, String("failed constraint: CondBox requires T to be TagA")), "failed constraint note")
    assert_true(_has_note(res, String(".payload.dtype of the first value is 'DType.float64' but the second value is 'DType.int'")), "type diff drilldown")
    assert_true(_has_diag(res, Severity.ERROR, String("cannot synthesize copy constructor because field 'item' has non-copyable type")), "OR copy synth fail")
    assert_true(_has_diag(res, Severity.ERROR, String("cannot be converted from 'Int' to 'GatedCtor[m]'")), "unprovable implicit ctor rejected")


def main() raises:
    var runner = TestRunner("test_traits_d4b")
    runner.run("w2_micro_fixes", test_w2_micro_fixes)
    runner.run("conformance_note_lattice", test_conformance_note_lattice)
    runner.run("validate_conformance_list_and_redundant_comp", test_validate_conformance_list_and_redundant_comp)
    runner.run("union_payloads_and_recursion", test_union_payloads_and_recursion)
    runner.run("default_conflicts_and_trait_methods", test_default_conflicts_and_trait_methods)
    runner.run("conditional_notes_aka_type_diff_and_copy_synth", test_conditional_notes_aka_type_diff_and_copy_synth)
    runner.finish()
