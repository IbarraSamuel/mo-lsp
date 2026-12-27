"""Unit tests for M4 D4c: deferred signature body-constraint collection and
discharge, trait-slot obligations (incl. conditional reduction & concrete
rejection), auto-parameterized `_` holes, multi-candidate deferral rejection,
specialized multi-var/partial/curried aliases, union payload conformances with
manual lifecycle exemption, lazy conformance member cycle/missing/type checks,
inline fn-type `where` & generator `where`-shedding, multi-candidate
inconclusive overloads, conditional default trait method wrappers, `where False`
opt-out attribute removal, and carried D4b Wave 1 fixes (NB-1/NB-2/NB-3,
Reviewer #1, Auditor #2/#3).

Uses unseen renamed identifiers and package-root imports only.
"""

from _harness import TestRunner, assert_true
from mo_v4.base import Severity
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.resolve import ModuleScope, ResolverContext, ScopeKind
from mo_v4.sema_infer import InferenceState
from mo_v4.sema_traits import (
    WhereClause,
    check_where_clause,
    parse_where_clause,
    validate_fn_type_inline_where,
)
from mo_v4.vfs import VfsStore
from std.collections import List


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


def test_signature_deferral_and_discharge() raises:
    var src = """
struct PositiveGate[M: Int](Movable where False) where M > 0:
    pass

struct NeedsCopySlot[Q: Copyable](Movable where False):
    pass

struct CondCopyWrap[W: Movable & Deinitable](
    Copyable where conforms_to(W, Copyable), Movable
):
    var item: Self.W
    def __init__(out self, var item: Self.W):
        self.item = item^

struct StrictMoveOnly(Movable):
    pass

def ok_ret[K: Int]() -> PositiveGate[K] where K > 0:
    pass

def bad_param[K: Int, X: PositiveGate[K]]():
    pass

def bad_arg[K: Int](x: PositiveGate[K]):
    pass

def bad_ret[K: Int]() -> PositiveGate[K]:
    pass

def bad_throws[K: Int]() raises PositiveGate[K]:
    pass

struct BadStructParam[K: Int, X: PositiveGate[K]](Movable where False):
    pass

def ok_slot_cond_via_inner[U: Movable & Deinitable]() -> NeedsCopySlot[CondCopyWrap[U]]
    where conforms_to(U, Copyable):
    pass

def ok_slot_cond_via_outer[U: Movable & Deinitable]() -> NeedsCopySlot[CondCopyWrap[U]]
    where conforms_to(CondCopyWrap[U], Copyable):
    pass

def bad_slot_cond[U: Movable & Deinitable]() -> NeedsCopySlot[CondCopyWrap[U]]:
    pass

def bad_slot_concrete() -> NeedsCopySlot[StrictMoveOnly]:
    pass

def ok_hole(x: PositiveGate[_]):
    pass

def multi_ov[K: Int](v: Int) -> Int where K > 0:
    return v

def multi_ov[K: Int](v: Int) -> Int where K < 99:
    return v

struct SlotBox[N: Int](Movable where False):
    pass

def multi_reject[K: Int](b: SlotBox[multi_ov[K](0)]):
    pass
"""
    var res = _check_src(String("d4c_defer.mojo"), src)
    assert_true(
        _has_diag(res, Severity.ERROR, String("invalid bindings in signature")),
        "undischarged signature body constraints error",
    )
    assert_true(
        _has_note(res, String("add a trailing 'where' clause that requires 'conforms_to(U, Copyable)'")),
        "compound conditional slot obligation reduces to inner condition",
    )
    assert_true(
        _has_note(res, String("body constraints cannot be deferred because more than one candidate is inconclusive")),
        "multi-candidate inconclusive call in signature rejects deferral",
    )
    assert_true(
        _has_diag(
            res,
            Severity.ERROR,
            String("'NeedsCopySlot' parameter 'Q' has 'Copyable' type, but value has type 'AnyStruct[StrictMoveOnly]'"),
        ),
        "concrete non-conforming slot emits E_TYPE_MISMATCH",
    )


def test_specialized_multi_var_and_partial_alias() raises:
    var src = """
comptime sum_ordered[a: Int, b: Int] where a < b = a + b
comptime need_first_pos[a: Int, b: Int] where a > 0 = a + b

def test_bad():
    comptime e1 = sum_ordered[9, 2]
    comptime e2 = need_first_pos[-3, _]

def test_curried_ok():
    comptime cur = sum_ordered[2, _]
    comptime done = cur[7]
"""
    var res = _check_src(String("d4c_alias_spec.mojo"), src)
    assert_true(
        _error_count(res) == 2,
        "multi-var violation and partial bind violation error while curried valid bind passes",
    )


def test_union_payload_conformances_and_manual_lifecycle() raises:
    var src = """
struct BoxHolder[E: AnyType](
    Copyable where conforms_to(E, Copyable),
    Deinitable where conforms_to(E, Deinitable),
    ImplicitlyCopyable where conforms_to(E, ImplicitlyCopyable),
    Movable,
):
    var raw: Int
    def __init__(out self):
        self.raw = 0

union RecGood(ImplicitlyCopyable):
    case num(Int)
    case child(BoxHolder[RecGood])

struct LinearPayload(Movable, not Deinitable):
    var v: Int

union RecBadDeinit(Movable):
    case child(BoxHolder[RecBadDeinit])
    case lin(LinearPayload)

struct ExplicitCopyPayload(Copyable, Movable):
    var v: Int

union RecBadImp(ImplicitlyCopyable):
    case child(BoxHolder[RecBadImp])
    case exp(ExplicitCopyPayload)

struct NonCopyPayload(Movable):
    var v: Int
    def __init__(out self):
        self.v = 0

union ManualCopyUnion(Copyable):
    case keep(NonCopyPayload)
    def __init__(out self, *, copy: Self):
        self = Self.keep(NonCopyPayload())
"""
    var res = _check_src(String("d4c_union_payload.mojo"), src)
    assert_true(
        _has_diag(res, Severity.ERROR, String("case 'lin' has non-'Deinitable' payload type 'LinearPayload'")),
        "union rejects non-Deinitable payload",
    )
    assert_true(
        _has_diag(res, Severity.ERROR, String("case 'exp' has non-'ImplicitlyCopyable' payload type 'ExplicitCopyPayload'")),
        "union rejects non-ImplicitlyCopyable payload",
    )
    assert_true(
        not _has_diag(res, Severity.ERROR, String("case 'keep'")),
        "manual copy init lifts union Copyable payload requirement",
    )
    assert_true(
        _error_count(res) == 2,
        "only lin and exp fail in union payload test",
    )


def test_lazy_conformance_members() raises:
    var src = """
trait PairProto:
    comptime alpha: Int
    comptime beta: Int

comptime pull_beta[P: PairProto]: Int = P.beta

struct CycleImpl(PairProto):
    comptime alpha = 1
    comptime beta = pull_beta[Self]

struct BadLitImpl(PairProto):
    comptime alpha = "oops"
    comptime beta = 2

struct MissingBoth(PairProto):
    pass

trait BaseDefault:
    comptime Tag: AnyType

trait SubDefault(BaseDefault):
    comptime Tag: AnyType = Int

struct HonorsSubDefault(SubDefault, Movable where False):
    pass
"""
    var res = _check_src(String("d4c_lazy.mojo"), src)
    assert_true(
        _has_diag(res, Severity.ERROR, String("attempt to resolve a recursive reference to declaration 'CycleImpl.beta'")),
        "witness self-cycle detected",
    )
    assert_true(
        _has_note(res, String("comptime member 'alpha' type 'StringLiteral[\"oops\"]' does not conform to trait's required type 'Int'")),
        "associated alias literal type mismatch detected",
    )
    assert_true(
        _has_note(res, String("required member 'alpha' is not specified")),
        "missing required alias reported",
    )
    assert_true(
        not _has_diag(res, Severity.ERROR, String("HonorsSubDefault")),
        "refining trait defaulted alias satisfies ancestor requirement",
    )


def test_fn_type_where_and_shedding() raises:
    var inline_p = validate_fn_type_inline_where(
        String("def[k: Int where k > 0]() thin -> None"), UInt32(0), UInt32(39)
    )
    assert_true(
        len(inline_p) == 1 and "no longer supported" in inline_p[0].message,
        "inline where inside fn-type params rejected",
    )
    var inline_a = validate_fn_type_inline_where(
        String("def(z: Int where z > 0) thin -> None"), UInt32(0), UInt32(36)
    )
    assert_true(
        len(inline_a) == 1 and "cannot be used with arguments" in inline_a[0].message,
        "inline where inside fn-type args rejected",
    )

    var src = """
trait TagMark:
    pass

def gated_fn[T: AnyType](x: Int) where conforms_to(T, TagMark):
    pass

def take_plain_fn[F: def[T: AnyType](Int) thin -> None]():
    pass

comptime plain_g[U: AnyType] = U
comptime gated_g[U: AnyType] where conforms_to(U, TagMark) = U
comptime PlainGType = type_of(plain_g)

def take_plain_g[G: PlainGType]():
    pass

def call_bad():
    take_plain_fn[gated_fn]()
    take_plain_g[gated_g]()
"""
    var res = _check_src(String("d4c_shed.mojo"), src)
    assert_true(
        _has_diag(res, Severity.ERROR, String("parameter 'F' has 'def[T: AnyType](Int) thin -> None' type")),
        "constrained fn cannot shed where clause",
    )
    assert_true(
        _has_diag(res, Severity.ERROR, String("parameter 'G' has 'PlainGType' type")),
        "constrained non-fn generator cannot shed where clause",
    )
    assert_true(
        _has_note(res, String("'PlainGType' is aka '__generator_type[U: AnyType] AnyType'")),
        "generator shedding attaches aka note",
    )


def test_nb2_enum_refutation_and_overload_and_cond_defaults() raises:
    var ctx = ResolverContext(VfsStore())
    var scope = ModuleScope(ScopeKind.SOURCE_MODULE, String("nb2"))
    var assumps = List[WhereClause]()
    assumps.append(parse_where_clause(String("space == AddressSpace.global")))
    var r = check_where_clause(
        ctx,
        InferenceState(fuel_limit=UInt32(64)),
        parse_where_clause(String("space == AddressSpace.shared")),
        scope=scope,
        assumptions=assumps,
    )
    assert_true(
        r.is_does_not_conform(),
        "AddressSpace.global refutes AddressSpace.shared",
    )

    var src = """
trait PingTrait:
    def ping(self) -> Int:
        return 7

struct CondPing[T: Movable](
    PingTrait where conforms_to(T, Copyable),
    Movable,
):
    def __init__(out self):
        pass

def call_cond_ping[T: Movable](p: CondPing[T]):
    _ = p.ping()

struct NoCopyStruct(Movable, Copyable where False):
    var n: Int
    def __init__(out self, n: Int):
        self.n = n

struct SilentPing(PingTrait where False, Movable where False):
    var n: Int
    def __init__(out self, n: Int):
        self.n = n

def call_opted_out():
    var a = NoCopyStruct(1)
    _ = a.copy()
    var b = SilentPing(1)
    _ = b.ping()

def opaque_ok(k: Int) -> Bool:
    return k > 0

def ov_tie[k: Int]() where opaque_ok(k):
    pass

def ov_tie[k: Int]() where k >= 0:
    pass

def call_ov_tie():
    ov_tie[2]()
"""
    var res = _check_src(String("d4c_cond_ov.mojo"), src)
    assert_true(
        _has_note(res, String("# note - generated function")),
        "conditional default trait method emits generated function note",
    )
    assert_true(
        _has_diag(res, Severity.ERROR, String("'NoCopyStruct' value has no attribute 'copy'")),
        "Copyable where False removes copy attribute",
    )
    assert_true(
        _has_diag(res, Severity.ERROR, String("'SilentPing' value has no attribute 'ping'")),
        "PingTrait where False removes default method attribute",
    )
    assert_true(
        _has_diag(res, Severity.ERROR, String("ambiguous call to 'ov_tie': lacking evidence to select candidate")),
        "multi-candidate equal-fitness inconclusive overload emits ambiguity diag",
    )


def test_d4b_wave1_comptime_if_else_and_arity() raises:
    var src = """
trait HasCompute:
    def compute[A: Int, B: Int = 0](self) -> Int:
        ...

struct ShortWitness(HasCompute, Movable where False):
    def compute[A: Int](self) -> Int:
        return A

trait HasMaskLike:
    def mask[dt: DType, w: Int, //](self, x: SIMD[dt, w]) -> SIMD[dt, w]:
        ...

struct NoSepWitness(HasMaskLike, Movable where False):
    def mask[dt: DType, w: Int](self, x: SIMD[dt, w]) -> SIMD[dt, w]:
        return x

def pick_mode[m: Int]() where m == 0:
    pass

def pick_mode[m: Int]() where m != 0:
    pass

def use_mode[m: Int]():
    comptime if m == 0:
        pick_mode[m]()
    else:
        pick_mode[m]()
"""
    var res = _check_src(String("d4c_wave1.mojo"), src)
    assert_true(
        _has_diag(res, Severity.ERROR, String("'ShortWitness' does not implement all requirements for 'HasCompute'")),
        "witness with fewer comptime params than trait requirement rejected",
    )
    assert_true(
        not _has_diag(res, Severity.ERROR, String("NoSepWitness")),
        "witness omitting '//' matches trait method inferred params",
    )
    assert_true(
        not _has_diag(res, Severity.ERROR, String("pick_mode")),
        "comptime if/else propagates positive and negated assumptions",
    )


def main() raises:
    var runner = TestRunner("test_deferral_d4c")
    runner.run("test_signature_deferral_and_discharge", test_signature_deferral_and_discharge)
    runner.run("test_specialized_multi_var_and_partial_alias", test_specialized_multi_var_and_partial_alias)
    runner.run("test_union_payload_conformances_and_manual_lifecycle", test_union_payload_conformances_and_manual_lifecycle)
    runner.run("test_lazy_conformance_members", test_lazy_conformance_members)
    runner.run("test_fn_type_where_and_shedding", test_fn_type_where_and_shedding)
    runner.run("test_nb2_enum_refutation_and_overload_and_cond_defaults", test_nb2_enum_refutation_and_overload_and_cond_defaults)
    runner.run("test_d4b_wave1_comptime_if_else_and_arity", test_d4b_wave1_comptime_if_else_and_arity)
    runner.finish()
