"""Comprehensive unit tests for Milestone M5c Part 1:
Lifecycle traits (`lifecycle.mojo`), implicit `Movable`, `ImplicitlyDestructible`,
`E-CONDITIONAL-TRP`, `RP`/`TRP` checks, `@explicit_destroy`, `mut` default-arg
rejection, unified `.mojo`/`.mojoc` `Deinitable` + custom `else` messages,
field-sensitive `InitBitvectorState` & `StructLayout` flattening
(`value_sema_layout.mojo`), forward uninit/`out`/partial-move/`MaybeUninit`
dataflow, reverse ASAP + borrow extension (`extra_origin_uses`),
`E-LINEAR-ABANDONED`, sound `pattern_move_out` (`09` §3.1), `__guard case`,
and `RaiseContext` (`E-TRY-ERROR-UNIFY`, `E-TRY-ERROR-ORIGIN-ESCAPE`).
"""

from std.collections import List, Optional
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.driver.checker import CheckResult, CheckerConfig, CheckerDriver
from mo_check.eval.comptime_core import Phase4Summary
from mo_check.eval.stage1_fold import EvalContext
from mo_check.ir.ids import (
    DeclId,
    FileSpan,
    SliceSpan,
    TriBool,
    TypeId,
)
from mo_check.ir.types import ArgConvention, TypeKind
from mo_check.lifetimes.lifecycle import is_trivially_deinitable
from mo_check.lifetimes.pipeline import run_phase5_lifetimes
from mo_check.lifetimes.value_sema_layout import (
    DestroyMode,
    InitBitvectorState,
    ValueSpanBits,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import Phase3Summary
from mo_check.sema.phase5_seal import seal_for_phase5


def _check_res(src: String, name: String = "m5c_lin_test.mojo") -> CheckResult:
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    return CheckerDriver.check_files(cfg, paths^, srcs^)


def _has_code(res: CheckResult, code: String) -> Bool:
    for i in range(len(res.diag.records)):
        if res.diag.records[i].code == code:
            return True
    return False


def _has_msg_substr(res: CheckResult, sub: String) -> Bool:
    for i in range(len(res.diag.records)):
        if sub in res.diag.records[i].message:
            return True
    return False


def _has_else_substr(res: CheckResult, sub: String) -> Bool:
    for i in range(len(res.diag.records)):
        if case .some(ce) = res.diag.records[i].custom_else_msg:
            if sub in ce:
                return True
    return False


def _has_note_substr(res: CheckResult, sub: String) -> Bool:
    for i in range(len(res.diag.records)):
        ref notes = res.diag.records[i].notes
        for ni in range(len(notes)):
            if sub in notes[ni].message:
                return True
    return False


def test_m5c_implicit_movable_pinned_and_imp_dest() raises:
    """Plain struct implicitly conforms to `Movable`; `not Movable` and `ImplicitlyDestructible` work.
    """
    var ok_src = String(
        "struct Plain:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "struct Pinned(not Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "comptime ImplicitlyDestructible = Deinitable\n\n"
        "struct ImpDest(ImplicitlyDestructible):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "def take_plain(var p: Plain) -> Int:\n"
        "    return p.x\n\n"
        "def main():\n"
        "    var a = Plain(1)\n"
        "    var b = a^\n"
        "    _ = take_plain(b^)\n"
        "    var p = Pinned(2)\n"
        "    _ = p.x\n"
        "    var d = ImpDest(3)\n"
        "    _ = d.x\n"
    )
    var r_ok = _check_res(ok_src, "m5c_imp_mov.mojo")
    assert_equal(r_ok.error_count, 0)
    assert_equal(r_ok.warning_count, 0)

    # `not ImplicitlyDestructible` opts out of `Deinitable` (linear type)
    var lin_id = String(
        "comptime ImplicitlyDestructible = Deinitable\n\n"
        "struct LegacyLin(not ImplicitlyDestructible, Movable):\n"
        "    var fd: Int\n"
        "    def __init__(out self, fd: Int):\n"
        "        self.fd = fd\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad():\n"
        "    var h = LegacyLin(1)\n"
        "    _ = h.fd\n"
    )
    var r_lin = _check_res(lin_id, "m5c_legacy_lin.mojo")
    assert_equal(r_lin.error_count, 1)
    assert_true(_has_code(r_lin, "E-LINEAR-ABANDONED"))
    assert_true(_has_note_substr(r_lin, "call 'close(...)'"))


def test_m5c_conditional_trp_and_rp_validation() raises:
    """`E-CONDITIONAL-TRP`, non-TRP/RP fields, and custom `__deinit__` in TRP struct.
    """
    var cond_trp = String(
        "struct BadCondTRP[T: AnyType](\n    TrivialRegisterPassable where"
        " conforms_to(T, TrivialRegisterPassable)\n):\n    var v: Int\n    def"
        " __init__(out self, v: Int):\n        self.v = v\n"
    )
    var r_ctrp = _check_res(cond_trp, "m5c_cond_trp.mojo")
    assert_true(r_ctrp.error_count >= 1)
    assert_true(_has_code(r_ctrp, "E-CONDITIONAL-TRP"))
    assert_true(
        _has_msg_substr(
            r_ctrp,
            (
                "conditional conformance to 'TrivialRegisterPassable' is not"
                " supported"
            ),
        )
    )

    var bad_trp_field = String(
        "struct BadTrpField(TrivialRegisterPassable):\n"
        "    var s: String\n"
        "    def __init__(out self, var s: String):\n"
        "        self.s = s^\n"
    )
    var r_bf = _check_res(bad_trp_field, "m5c_bad_trp_field.mojo")
    assert_true(r_bf.error_count >= 1)
    assert_true(_has_msg_substr(r_bf, "must be 'TrivialRegisterPassable'"))

    var bad_trp_dtor = String(
        "struct BadTrpDtor(TrivialRegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __deinit__(deinit self):\n"
        "        pass\n"
    )
    var r_bd = _check_res(bad_trp_dtor, "m5c_bad_trp_dtor.mojo")
    assert_true(r_bd.error_count >= 1)
    assert_true(_has_msg_substr(r_bd, "cannot define a custom '__deinit__'"))

    var bad_rp_field = String(
        "struct BadRpField(RegisterPassable):\n"
        "    var s: String\n"
        "    def __init__(out self, var s: String):\n"
        "        self.s = s^\n"
    )
    var r_brp = _check_res(bad_rp_field, "m5c_bad_rp_field.mojo")
    assert_true(r_brp.error_count >= 1)
    assert_true(_has_msg_substr(r_brp, "must be 'RegisterPassable'"))

    var ok_rp = String(
        "struct GoodTRP(TrivialRegisterPassable):\n"
        "    var x: Int\n"
        "    var y: Bool\n"
        "    def __init__(out self, x: Int, y: Bool):\n"
        "        self.x = x\n"
        "        self.y = y\n"
    )
    var r_ok = _check_res(ok_rp, "m5c_good_trp.mojo")
    assert_equal(r_ok.error_count, 0)


def test_m5c_explicit_destroy_and_mut_default() raises:
    """`@explicit_destroy` deprecation/conflict diagnostics and `mut` default-arg error.
    """
    var dep_src = String(
        '@explicit_destroy("must call finish()")\n'
        "struct OldLin(not Deinitable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def finish(deinit self):\n"
        "        pass\n\n"
        "def bad():\n"
        "    var o = OldLin(1)\n"
        "    _ = o.x\n"
    )
    var r_dep = _check_res(dep_src, "m5c_exp_dest_dep.mojo")
    assert_true(_has_code(r_dep, "W-EXPLICIT-DESTROY-DEPRECATED"))
    assert_true(_has_code(r_dep, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_dep, "must call finish()"))

    var conflict_src = String(
        '@explicit_destroy("msg A")\n'
        'struct ConflictLin(not Deinitable else "msg B", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
    )
    var r_cf = _check_res(conflict_src, "m5c_exp_dest_conflict.mojo")
    assert_true(r_cf.error_count >= 1)

    var on_deinit_src = String(
        "@explicit_destroy\n"
        "struct NotLinear(Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
    )
    var r_od = _check_res(on_deinit_src, "m5c_exp_dest_on_deinit.mojo")
    assert_true(r_od.error_count >= 1)

    var mut_def = String("def bad_mut_def(mut x: Int = 5):\n    x += 1\n")
    var r_md = _check_res(mut_def, "m5c_mut_def.mojo")
    assert_true(r_md.error_count >= 1)
    assert_true(
        _has_msg_substr(r_md, "cannot specify default value for 'mut' argument")
    )


def test_m5c_deinitable_mojoc_containers_and_generics() raises:
    """Unified `.mojo`/`.mojoc` `Deinitable` with `Tuple`/`Optional`/`List`, `A & B`, `where`.
    """
    var tup_neg = String(
        'struct Lin(not Deinitable else "consume me", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_tup():\n"
        "    var t = Tuple(Lin(1), 2)\n"
        "    _ = t[1]\n"
    )
    var r_tup = _check_res(tup_neg, "m5c_tup_lin.mojo")
    assert_equal(r_tup.error_count, 1)
    assert_true(_has_code(r_tup, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_tup, "deinit_with()"))
    assert_true(_has_else_substr(r_tup, "deinit_with()"))

    var opt_neg = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_opt():\n"
        "    var opt = Optional[Lin](Lin(1))\n"
        "    _ = Bool(opt)\n"
    )
    var r_opt = _check_res(opt_neg, "m5c_opt_lin.mojo")
    assert_equal(r_opt.error_count, 1)
    assert_true(_has_code(r_opt, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_opt, "Optional"))
    assert_false(_has_msg_substr(r_opt, "Variant"))
    assert_true(_has_msg_substr(r_opt, "must close"))
    assert_true(_has_note_substr(r_opt, "deinit_with(...)"))

    var list_neg = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "def bad_list():\n"
        "    var xs = List[Lin]()\n"
        "    _ = len(xs)\n"
    )
    var r_list = _check_res(list_neg, "m5c_list_lin.mojo")
    assert_equal(r_list.error_count, 1)
    assert_true(_has_code(r_list, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_list, "deinit_with()"))

    # Trait intersection `A & B` (Deinitable if ANY member refines Deinitable) + `where` assumption
    var gen_ok = String(
        "def ok_inter[T: AnyType & Deinitable](var x: T):\n"
        "    pass\n\n"
        "def ok_where[T: AnyType](var x: T) where conforms_to(T, Deinitable):\n"
        "    pass\n\n"
        "def ok_containers():\n"
        "    var xs = List[Tuple[Int, Int]]()\n"
        "    var t = Tuple(1, String('a'))\n"
        "    _ = len(xs) + t[0]\n"
    )
    var r_gok = _check_res(gen_ok, "m5c_gen_deinit_ok.mojo")
    assert_equal(r_gok.error_count, 0)

    var gen_bad = String("def bad_any[T: AnyType](var x: T):\n    pass\n")
    var r_gbad = _check_res(gen_bad, "m5c_gen_deinit_bad.mojo")
    assert_equal(r_gbad.error_count, 1)
    assert_true(_has_code(r_gbad, "E-LINEAR-ABANDONED"))


def test_m5c_linear_abandonment_paths_finally_and_deinit_self() raises:
    """Linear consumption, early return, overwrite, bare rvalue, throw note, `finally:`, `deinit self`.
    """
    var paths_src = String(
        'struct Handle(not Deinitable else "must close", Movable):\n'
        "    var fd: Int\n"
        "    def __init__(out self, fd: Int):\n"
        "        self.fd = fd\n"
        "    def close(deinit self):\n"
        "        _ = self.fd\n\n"
        "def make_h() -> Handle:\n"
        "    return Handle(1)\n\n"
        "def may_fail() raises:\n"
        "    raise Error('boom')\n\n"
        "def ok_finally() raises:\n"
        "    var h = Handle(1)\n"
        "    try:\n"
        "        may_fail()\n"
        "    finally:\n"
        "        h^.close()\n\n"
        "def ok_try_except_consume():\n"
        "    var h = Handle(1)\n"
        "    try:\n"
        "        may_fail()\n"
        "        h^.close()\n"
        "    except _:\n"
        "        h^.close()\n\n"
        "def bad_early_ret(c: Bool):\n"
        "    var h = Handle(1)\n"
        "    if c:\n"
        "        return\n"
        "    h^.close()\n\n"
        "def bad_overwrite():\n"
        "    var h = Handle(1)\n"
        "    h = Handle(2)\n"
        "    h^.close()\n\n"
        "def bad_rvalue():\n"
        "    make_h()\n\n"
        "def bad_throw() raises:\n"
        "    var h = Handle(1)\n"
        "    may_fail()\n"
        "    h^.close()\n"
    )
    var r = _check_res(paths_src, "m5c_lin_paths.mojo")
    # Exactly 4 errors: bad_early_ret, bad_overwrite, bad_rvalue, bad_throw (`ok_finally` is 0!)
    assert_equal(r.error_count, 4)
    assert_true(_has_code(r, "E-LINEAR-ABANDONED"))
    assert_true(
        _has_note_substr(r, "value was not consumed when an error is thrown")
    )

    # `deinit self` leaving a linear field unconsumed must fail; consuming it must pass
    var deinit_field_src = String(
        'struct Inner(not Deinitable else "close inner", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        'struct Outer(not Deinitable else "close outer", Movable):\n'
        "    var a: Inner\n"
        "    var b: Int\n"
        "    def __init__(out self, var a: Inner, b: Int):\n"
        "        self.a = a^\n"
        "        self.b = b\n"
        "    def ok_close(deinit self):\n"
        "        self.a^.close()\n"
        "    def bad_close(deinit self):\n"
        "        _ = self.b\n"
    )
    var r_df = _check_res(deinit_field_src, "m5c_deinit_field.mojo")
    assert_equal(r_df.error_count, 1)
    assert_true(_has_code(r_df, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_df, "self.a"))


def test_m5c_init_bitvector_state_and_layout_flattening() raises:
    """Direct unit tests of `InitBitvectorState` lattice ops and `FnLifetimeLayout` bit spans.
    """
    # Bit 0 = reachability sentinel; bits 1..4 = fields a (1), b (2), whole (3)
    var s1 = InitBitvectorState(4, reachable=True)
    var s2 = InitBitvectorState(4, reachable=True)
    var unreach = InitBitvectorState(4, reachable=False)

    var slot = ValueSpanBits(
        value_id=0,
        decl_id=DeclId.INVALID,
        name_sym=1,
        type_id=TypeId.INVALID,
        convention=ArgConvention.owned_var,
        start_bit=1,
        end_bit=4,
        is_indirect=False,
        is_full_obj_live_on_entry=False,
        is_param=False,
        is_named_out=False,
        is_ref_binding=False,
        is_capture=False,
        is_owned_obligation=True,
        fields_span=SliceSpan.EMPTY,
        span=FileSpan.INVALID,
    )

    s1.mark_range_bits(1, 3, True)
    assert_false(s1.is_whole_obj_present(slot))
    s1.promote_whole_obj_if_all_leaves_present(slot)
    assert_true(s1.is_whole_obj_present(slot))
    assert_true(s1.is_all_present(slot))

    # `merge_join` with unreachable state is identity
    var j_un = unreach.copy()
    j_un.merge_join(s1)
    assert_true(j_un.is_reachable())
    assert_true(j_un.is_all_present(slot))

    # `merge_join` intersects (`must_init`), `merge_may_be_live` unions (`may_live`)
    s2.mark_range_bits(1, 2, True)
    var must_j = s1.copy()
    must_j.merge_join(s2)
    assert_true(must_j.is_all_present_range(1, 2))
    assert_false(must_j.is_all_present_range(2, 3))

    var may_j = s2.copy()
    may_j.merge_may_be_live(s1)
    assert_true(may_j.is_all_present(slot))

    # `mark_whole_obj_only` clears only `end_bit - 1`
    may_j.mark_whole_obj_only(slot, False)
    assert_false(may_j.is_whole_obj_present(slot))
    assert_true(may_j.is_all_present_range(1, 3))


def test_m5c_forward_uninit_out_partial_move_and_intrinsics() raises:
    """`E-UNINIT-READ`, left-to-right call args, `E-UNINIT-OUT-RETURN`, empty struct, partial move, `MaybeUninit`.
    """
    var uninit_src = String(
        "def bad_uninit() -> Int:\n    var x: Int\n    return x\n"
    )
    var r_un = _check_res(uninit_src, "m5c_uninit_read.mojo")
    assert_equal(r_un.error_count, 1)
    assert_true(_has_code(r_un, "E-UNINIT-READ"))

    # Left-to-right arg eval OK (`Pair(s.byte_length(), s^)`) vs right-to-left UAM ERROR
    var lr_ok = String(
        "struct Pair(Movable):\n"
        "    var n: Int\n"
        "    var s: String\n"
        "    def __init__(out self, n: Int, var s: String):\n"
        "        self.n = n\n"
        "        self.s = s^\n\n"
        "struct Empty:\n"
        "    def __init__(out self):\n"
        "        pass\n\n"
        "def ok_lr() -> Pair:\n"
        "    var s = String('hello')\n"
        "    var e = Empty()\n"
        "    _ = e\n"
        "    return Pair(s.byte_length(), s^)\n"
    )
    var r_lr = _check_res(lr_ok, "m5c_lr_ok.mojo")
    assert_equal(r_lr.error_count, 0)

    # Uninit `out self` field + named `out res`
    var out_bad = String(
        "struct Two:\n"
        "    var a: Int\n"
        "    var b: Int\n"
        "    def __init__(out self):\n"
        "        self.a = 1\n\n"
        "def bad_named(out res: Int):\n"
        "    pass\n"
    )
    var r_out = _check_res(out_bad, "m5c_out_bad.mojo")
    assert_equal(r_out.error_count, 2)
    assert_true(_has_code(r_out, "E-UNINIT-OUT-RETURN"))
    assert_true(_has_msg_substr(r_out, "field 'b' of 'self'"))
    assert_true(_has_msg_substr(r_out, "uninitialized 'out' argument 'res'"))

    # Partial move-out rejected on non-trivially-deinitable struct, allowed when reinit or in `deinit move` or raising `__init__`
    var pm_ok = String(
        "struct TwoStr(Movable):\n"
        "    var a: String\n"
        "    var b: String\n"
        "    def __init__(out self, var a: String, var b: String) raises:\n"
        "        self.a = a^\n"
        "        if len(b) == 0:\n"
        "            raise Error('empty')\n"
        "        self.b = b^\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        self.a = move.a^\n"
        "        self.b = move.b^\n\n"
        "def ok_reinit() raises:\n"
        "    var p = TwoStr('x', 'y')\n"
        "    var moved = p.a^\n"
        "    p.a = moved^\n"
    )
    var r_pmok = _check_res(pm_ok, "m5c_pm_ok.mojo")
    assert_equal(r_pmok.error_count, 0)

    var pm_bad = String(
        "struct TwoStr(Movable):\n"
        "    var a: String\n"
        "    var b: String\n"
        "    def __init__(out self, var a: String, var b: String):\n"
        "        self.a = a^\n"
        "        self.b = b^\n\n"
        "def bad_pm():\n"
        "    var p = TwoStr('x', 'y')\n"
        "    var moved = p.a^\n"
        "    _ = moved\n"
    )
    var r_pmbad = _check_res(pm_bad, "m5c_pm_bad.mojo")
    assert_equal(r_pmbad.error_count, 1)
    assert_true(_has_code(r_pmbad, "E-PARTIAL-MOVE-DTOR"))

    # `MaybeUninit[Linear]` (`unsafe_write`, `unsafe_assume_init`, `unsafe_forget`) & `MaybeUninit[Int].write`
    var mu_src = String(
        "from std.memory import MaybeUninit\n\n"
        'struct Lin(not Deinitable else "close me", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def ok_mu():\n"
        "    var slot = MaybeUninit[Lin]()\n"
        "    slot.unsafe_write(Lin(7))\n"
        "    var x = slot^.unsafe_assume_init()\n"
        "    x^.close()\n"
        "    var islot = MaybeUninit[Int]()\n"
        "    islot.write(42)\n"
        "    _ = islot^.unsafe_assume_init()\n\n"
        "def ok_mu_forget():\n"
        "    var slot = MaybeUninit[Lin]()\n"
        "    slot^.unsafe_forget()\n"
    )
    var r_mu = _check_res(mu_src, "m5c_mu_ok.mojo")
    assert_equal(r_mu.error_count, 0)


def test_m5c_reverse_asap_borrow_extension_and_move_while_borrowed() raises:
    """Borrow-extended ASAP last-use points & rejecting `x^` while borrowed."""
    var bad_borrow_move = String(
        "def bad_ref_move():\n"
        "    var x = String('hello')\n"
        "    ref r = x\n"
        "    var y = x^\n"
        "    _ = len(r) + len(y)\n"
    )
    var r_bm = _check_res(bad_borrow_move, "m5c_move_borrowed.mojo")
    assert_equal(r_bm.error_count, 1)
    assert_true(_has_code(r_bm, "E-UNINIT-READ"))
    assert_true(
        _has_msg_substr(r_bm, "cannot transfer 'x' while it is still borrowed")
    )

    var bad_span_move = String(
        "def bad_span_move():\n"
        "    var s = String('hello')\n"
        "    var sp = s.as_bytes()\n"
        "    var t = s^\n"
        "    _ = len(sp) + len(t)\n"
    )
    var r_sm = _check_res(bad_span_move, "m5c_span_move_borrowed.mojo")
    assert_true(r_sm.error_count >= 1)
    assert_true(
        _has_msg_substr(r_sm, "cannot transfer 's' while it is still borrowed")
    )

    # Borrow last-used BEFORE transfer -> 0 errors!
    var ok_asap = String(
        "def ok_after_borrow():\n"
        "    var x = String('hello')\n"
        "    ref r = x\n"
        "    _ = len(r)\n"
        "    var y = x^\n"
        "    _ = len(y)\n"
    )
    var r_ok = _check_res(ok_asap, "m5c_asap_ok.mojo")
    assert_equal(r_ok.error_count, 0)

    # Verify `ValueSemaResult.asap_last_use` populated for borrow-extended owner
    var cfg = CheckerConfig()
    var dm = DeclMaterializer()
    var dm_diag = DiagnosticEngine()
    CheckerDriver._configure_materializer(cfg, dm)
    var reg = CheckerDriver._register_target_file(
        dm, dm_diag, "build/m5c_asap_inspect.mojo", ok_asap
    )
    var fdecls: List[DeclId] = [reg[1]]
    var checked = List[DeclId]()
    CheckerDriver._run_phase1_and_2(dm, dm_diag, fdecls, checked)
    var p3 = CheckerDriver._run_phase3_deferred(cfg, dm, dm_diag, checked)
    var p4 = CheckerDriver._run_phase4_deferred(cfg, dm, dm_diag, checked, p3)
    var sealed = seal_for_phase5(dm, dm_diag, checked, p3, p4)
    var p5 = run_phase5_lifetimes(dm, sealed, dm_diag, checked, p3, p4)
    assert_true(len(p5.value_sema_results) >= 1)
    assert_true(len(p5.value_sema_results[0].asap_last_use) >= 1)


def test_m5c_pattern_move_out_and_guard_case() raises:
    """Sound `pattern_move_out` (`09` §3.1 `mark_range`) & `__guard case` rules.
    """
    # Optional[Deinitable] pass + UAF reject
    var opt_d_pos = String(
        "def ok_opt_str():\n"
        "    var opt = Optional[String]('hi')\n"
        "    match opt^:\n"
        "        case .Some(var s):\n"
        "            _ = s\n"
        "        case .None:\n"
        "            pass\n"
    )
    assert_equal(_check_res(opt_d_pos, "m5c_opt_d_pos.mojo").error_count, 0)

    var opt_d_uaf = String(
        "def bad_opt_uaf():\n"
        "    var opt = Optional[String]('hi')\n"
        "    match opt^:\n"
        "        case .Some(var s):\n"
        "            _ = s\n"
        "        case .None:\n"
        "            pass\n"
        "    _ = opt\n"
    )
    var r_uaf = _check_res(opt_d_uaf, "m5c_opt_d_uaf.mojo")
    assert_equal(r_uaf.error_count, 1)
    assert_true(_has_code(r_uaf, "E-UNINIT-READ"))

    # Optional[Linear]: `.Some` + `abort()` passes; `.None: pass` blames `'Optional'` (NOT `'Variant'`)
    var opt_l_pos = String(
        "from std.os import abort\n\n"
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def ok_opt_lin(var opt: Optional[Lin]):\n"
        "    match opt^:\n"
        "        case .Some(var x):\n"
        "            x^.close()\n"
        "        case .None:\n"
        "            abort()\n"
    )
    assert_equal(_check_res(opt_l_pos, "m5c_opt_l_pos.mojo").error_count, 0)

    var opt_l_neg = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_opt_lin(var opt: Optional[Lin]):\n"
        "    match opt^:\n"
        "        case .Some(var x):\n"
        "            x^.close()\n"
        "        case .None:\n"
        "            pass\n"
    )
    var r_oln = _check_res(opt_l_neg, "m5c_opt_l_neg.mojo")
    assert_equal(r_oln.error_count, 1)
    assert_true(_has_code(r_oln, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_oln, "Optional"))
    assert_false(_has_msg_substr(r_oln, "Variant"))
    assert_true(_has_msg_substr(r_oln, "must close"))

    # `__union` MOCO-5454 move-out + `__guard case` fallthrough + non-Movable Pinned
    var union_moco = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "__union MaybeLin(not Deinitable, Movable):\n"
        "    case Empty()\n"
        "    case Owned(Lin)\n\n"
        "def ok_union_move(var m: MaybeLin):\n"
        "    match m^:\n"
        "        case .Empty():\n"
        "            pass\n"
        "        case .Owned(var h):\n"
        "            h^.close()\n"
    )
    assert_equal(_check_res(union_moco, "m5c_union_moco.mojo").error_count, 0)

    var guard_fall = String(
        "def bad_guard(opt: Optional[Int]) -> Int:\n"
        "    __guard case .Some(x) = opt else:\n"
        "        pass\n"
        "    return x\n"
    )
    var r_gf = _check_res(guard_fall, "m5c_guard_fall.mojo")
    assert_true(_has_code(r_gf, "E-GUARD-ELSE-FALLTHROUGH"))


def test_m5c_raise_context_unify_and_origin_escape() raises:
    """`RaiseContext` `E-TRY-ERROR-UNIFY` & `E-TRY-ERROR-ORIGIN-ESCAPE`."""
    var unify_bad = String(
        "struct ErrA(Copyable, Movable):\n"
        "    var code: Int\n"
        "    def __init__(out self, code: Int):\n"
        "        self.code = code\n\n"
        "struct ErrB(Copyable, Movable):\n"
        "    var tag: Int\n"
        "    def __init__(out self, tag: Int):\n"
        "        self.tag = tag\n\n"
        "def bad_unify(c: Bool):\n"
        "    try:\n"
        "        if c:\n"
        "            raise ErrA(1)\n"
        "        else:\n"
        "            raise ErrB(2)\n"
        "    except e:\n"
        "        _ = e\n"
    )
    var r_ub = _check_res(unify_bad, "m5c_try_unify_bad.mojo")
    assert_equal(r_ub.error_count, 1)
    assert_true(_has_code(r_ub, "E-TRY-ERROR-UNIFY"))
    assert_true(_has_msg_substr(r_ub, "cannot find a unified error type"))

    var unify_ok = String(
        "def ok_unify(c: Bool):\n"
        "    try:\n"
        "        if c:\n"
        "            raise Error('a')\n"
        "        else:\n"
        "            raise 'b'\n"
        "    except e:\n"
        "        _ = e\n"
    )
    assert_equal(_check_res(unify_ok, "m5c_try_unify_ok.mojo").error_count, 0)

    var esc_bad = String(
        "from std.memory import Pointer\n\n"
        "def bad_escape():\n"
        "    try:\n"
        "        var local_val = 42\n"
        "        raise Pointer(to=local_val)\n"
        "    except e:\n"
        "        _ = e\n"
    )
    var r_eb = _check_res(esc_bad, "m5c_try_esc_bad.mojo")
    assert_equal(r_eb.error_count, 1)
    assert_true(_has_code(r_eb, "E-TRY-ERROR-ORIGIN-ESCAPE"))
    assert_true(_has_msg_substr(r_eb, "local_val"))

    var esc_ok = String(
        "from std.memory import Pointer\n\n"
        "def ok_escape(outer_val: Int):\n"
        "    try:\n"
        "        raise Pointer(to=outer_val)\n"
        "    except e:\n"
        "        _ = e\n"
    )
    assert_equal(_check_res(esc_ok, "m5c_try_esc_ok.mojo").error_count, 0)


def test_m5c_r2_maybe_uninit_no_spurious_diag_and_symbolic_deinit() raises:
    """R2 Items 1 & 2: zero spurious `derived-ancestor-implication` on `.mojoc`
    `MaybeUninit[Int]` and `08` §1.2 #2 conservative linear treatment for
    unprovable symbolic conditional `Deinitable` (`CondBox[N]`, `Wrap[T]`,
    `CondLin[T]`, `Optional[T]`, `MaybeUninit[T]`).
    """
    # Item 1: valid live `MaybeUninit[Int]()` (doc example & bare) -> 0 errors
    var mu_int_ok = String(
        "from std.memory import MaybeUninit\n\n"
        "def ok_mu_int():\n"
        "    var m = MaybeUninit[Int]()\n"
        "    m.write(42)\n"
        "    _ = m.unsafe_assume_init()\n"
        "    var bare = MaybeUninit[Int]()\n"
        "    _ = bare\n"
    )
    var r_mi = _check_res(mu_int_ok, "m5c_r2_mu_int_ok.mojo")
    assert_equal(r_mi.error_count, 0)
    assert_equal(r_mi.warning_count, 0)

    # Item 1: live `MaybeUninit[String]()` -> exact 1 error `E-LINEAR-ABANDONED`, 0 `derived-ancestor-implication`
    var mu_str_neg = String(
        "from std.memory import MaybeUninit\n\n"
        "def bad_mu_str():\n"
        "    var m = MaybeUninit[String]()\n"
        "    _ = m\n"
    )
    var r_ms = _check_res(mu_str_neg, "m5c_r2_mu_str_neg.mojo")
    assert_equal(r_ms.error_count, 1)
    assert_true(_has_code(r_ms, "E-LINEAR-ABANDONED"))
    assert_false(_has_code(r_ms, "derived-ancestor-implication"))
    assert_true(_has_msg_substr(r_ms, "T must be trivially deinitable"))

    # Item 2: symbolic `CondBox[N]` (`Deinitable where N > 0`) negative & positive
    var cond_box_neg = String(
        "struct CondBox[N: Int](Deinitable where N > 0):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "def bad_cb[N: Int](var b: CondBox[N]):\n"
        "    pass\n"
    )
    var r_cbn = _check_res(cond_box_neg, "m5c_r2_cond_box_neg.mojo")
    assert_equal(r_cbn.error_count, 1)
    assert_true(_has_code(r_cbn, "E-LINEAR-ABANDONED"))

    var cond_box_pos = String(
        "struct CondBox[N: Int](Deinitable where N > 0):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "def ok_cb[N: Int](var b: CondBox[N]) where N > 0:\n"
        "    pass\n"
    )
    assert_equal(
        _check_res(cond_box_pos, "m5c_r2_cond_box_pos.mojo").error_count, 0
    )

    # Item 2: symbolic `CondLin[T: AnyType]` & `Wrap[T]` negative + positive
    var cond_lin_neg = String(
        "struct CondLin[T: AnyType](\n"
        "    Deinitable where conforms_to(T, Deinitable), Movable\n"
        "):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_cond[T: AnyType]():\n"
        "    var c = CondLin[T](1)\n"
        "    _ = c.x\n"
    )
    var r_cln = _check_res(cond_lin_neg, "m5c_r2_cond_lin_neg.mojo")
    assert_equal(r_cln.error_count, 1)
    assert_true(_has_code(r_cln, "E-LINEAR-ABANDONED"))
    assert_true(_has_note_substr(r_cln, "call 'close(...)'"))

    var cond_lin_pos = String(
        "struct CondLin[T: AnyType](\n"
        "    Deinitable where conforms_to(T, Deinitable), Movable\n"
        "):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def ok_cond[T: AnyType]() where conforms_to(T, Deinitable):\n"
        "    var c = CondLin[T](1)\n"
        "    _ = c.x\n"
    )
    assert_equal(
        _check_res(cond_lin_pos, "m5c_r2_cond_lin_pos.mojo").error_count, 0
    )

    # Item 2: `Optional[T]` (`T: AnyType` -> linear, `T: Deinitable` -> ok)
    var opt_any_neg = String(
        "def bad_opt_any[T: AnyType](var x: Optional[T]):\n    pass\n"
    )
    var r_oan = _check_res(opt_any_neg, "m5c_r2_opt_any_neg.mojo")
    assert_equal(r_oan.error_count, 1)
    assert_true(_has_code(r_oan, "E-LINEAR-ABANDONED"))

    var opt_deinit_pos = String(
        "def ok_opt_deinit[T: Deinitable](var x: Optional[T]):\n    pass\n"
    )
    assert_equal(
        _check_res(opt_deinit_pos, "m5c_r2_opt_deinit_pos.mojo").error_count, 0
    )

    # Item 2: `MaybeUninit[T]` (`T: Movable` / `T: Deinitable` -> linear with custom else; `T: TRP` / `unsafe_forget` -> ok)
    var mu_gen_neg = String(
        "from std.memory import MaybeUninit\n\n"
        "def bad_mu_mov[T: Movable]():\n"
        "    var m = MaybeUninit[T]()\n"
        "    _ = m\n\n"
        "def bad_mu_deinit[T: Deinitable]():\n"
        "    var m = MaybeUninit[T]()\n"
        "    _ = m\n"
    )
    var r_mgn = _check_res(mu_gen_neg, "m5c_r2_mu_gen_neg.mojo")
    assert_equal(r_mgn.error_count, 2)
    assert_true(_has_code(r_mgn, "E-LINEAR-ABANDONED"))
    assert_true(_has_msg_substr(r_mgn, "T must be trivially deinitable"))

    var mu_gen_pos = String(
        "from std.memory import MaybeUninit\n\n"
        "def ok_mu_forget[T: Movable]():\n"
        "    var m = MaybeUninit[T]()\n"
        "    m^.unsafe_forget()\n\n"
        "def ok_mu_trp[T: TrivialRegisterPassable]():\n"
        "    var m = MaybeUninit[T]()\n"
        "    _ = m\n"
    )
    assert_equal(
        _check_res(mu_gen_pos, "m5c_r2_mu_gen_pos.mojo").error_count, 0
    )


def test_m5c_r2_nested_try_finally_and_loop_continue() raises:
    """R2 Items 3 & 6: nested `try: try: ... finally: h^.close() except _: pass`
    unwind simulation and `while True:` `continue` linear abandonment (`B30`).
    """
    var nested_ok = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def may_fail() raises:\n"
        "    raise Error('boom')\n\n"
        "def ok_nested():\n"
        "    var h = Lin(1)\n"
        "    try:\n"
        "        try:\n"
        "            may_fail()\n"
        "        finally:\n"
        "            h^.close()\n"
        "    except _:\n"
        "        pass\n"
    )
    assert_equal(
        _check_res(nested_ok, "m5c_r2_nested_fin_ok.mojo").error_count, 0
    )

    var nested_bad = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def may_fail() raises:\n"
        "    raise Error('boom')\n\n"
        "def bad_nested():\n"
        "    var h = Lin(1)\n"
        "    try:\n"
        "        try:\n"
        "            may_fail()\n"
        "        finally:\n"
        "            pass\n"
        "    except _:\n"
        "        pass\n"
    )
    var r_nb = _check_res(nested_bad, "m5c_r2_nested_fin_bad.mojo")
    assert_equal(r_nb.error_count, 1)
    assert_true(_has_code(r_nb, "E-LINEAR-ABANDONED"))

    # Item 6 (`B30`): loop `continue` linear abandonment vs valid close-before-continue
    var loop_bad = String(
        'struct Lin(not Deinitable else "close me", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_loop():\n"
        "    var n = 0\n"
        "    while True:\n"
        "        var l = Lin(n)\n"
        "        n += 1\n"
        "        if n < 2:\n"
        "            continue\n"
        "        l^.close()\n"
        "        break\n"
    )
    var r_lb = _check_res(loop_bad, "m5c_r2_loop_cont_bad.mojo")
    assert_equal(r_lb.error_count, 1)
    assert_true(_has_code(r_lb, "E-LINEAR-ABANDONED"))

    var loop_ok = String(
        'struct Lin(not Deinitable else "close me", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def ok_loop():\n"
        "    var n = 0\n"
        "    while True:\n"
        "        var l = Lin(n)\n"
        "        n += 1\n"
        "        if n < 2:\n"
        "            l^.close()\n"
        "            continue\n"
        "        l^.close()\n"
        "        break\n"
    )
    assert_equal(_check_res(loop_ok, "m5c_r2_loop_cont_ok.mojo").error_count, 0)


def test_m5c_r2_mut_param_invariants_and_ptr_deref_overwrite() raises:
    """R2 Item 5 (`BG-3`): `mut` param exit initialization (`D47`, `D49`),
    live `mut` linear overwrite (`D45` vs `D48`), and `p[] = linear` (`D46`).
    """
    var mut_str_bad = String(
        "def bad_mut_str(mut s: String):\n    var t = s^\n    _ = t\n"
    )
    var r_ms = _check_res(mut_str_bad, "m5c_r2_mut_str_bad.mojo")
    assert_equal(r_ms.error_count, 1)
    assert_true(_has_code(r_ms, "E-UNINIT-OUT-RETURN"))

    var mut_lin_cases = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_d47(mut x: Lin):\n"
        "    x^.close()\n\n"
        "def ok_d48(mut x: Lin):\n"
        "    x^.close()\n"
        "    x = Lin(2)\n\n"
        "def bad_d45(mut x: Lin):\n"
        "    x = Lin(2)\n\n"
        "def bad_d46():\n"
        "    var l = Lin(1)\n"
        "    var p = Pointer(to=l)\n"
        "    p[] = Lin(2)\n"
        "    l^.close()\n"
    )
    var r_ml = _check_res(mut_lin_cases, "m5c_r2_mut_lin.mojo")
    assert_equal(r_ml.error_count, 3)
    assert_true(_has_code(r_ml, "E-UNINIT-OUT-RETURN"))
    assert_true(_has_code(r_ml, "E-LINEAR-ABANDONED"))
    assert_true(
        _has_msg_substr(
            r_ml, "value abandoned without being explicitly destroyed"
        )
    )


def test_m5c_r2_rp_trp_ctors_generic_escape_and_bare_explicit_destroy() raises:
    """R2 Items 9, 10, 11 (`BG-7`, `BG-8`, `BG-9`): non-kw-only `copy`/`move`
    ctors & `take` (`P13`, `P09`), generic raising call `E-TRY-ERROR-ORIGIN-ESCAPE`
    (`D22`, `D22c`), and bare `@explicit_destroy` missing argument (`D27`, `P17`).
    """
    # Item 9 (`P13` & `P09`): valid TRP constructors + `take` not a move ctor
    var trp_ok = String(
        "struct GoodTRP(TrivialRegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, copy: Int):\n"
        "        self.x = copy\n"
        "    def __init__(out self, move: Float64):\n"
        "        self.x = Int(move)\n\n"
        "struct TakeRP(RegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __init__(out self, *, deinit take: Self):\n"
        "        self.x = take.x\n\n"
        "def use_trp():\n"
        "    var a = GoodTRP(1)\n"
        "    var b = GoodTRP(2.0)\n"
        "    _ = a.x + b.x\n"
    )
    var r_tok = _check_res(trp_ok, "m5c_r2_trp_ok.mojo")
    assert_equal(r_tok.error_count, 0)

    # Item 10 (`D22` & `D22c`): generic raising call origin escape
    var gen_esc_bad = String(
        "struct MyErr[o: Origin](Movable):\n"
        "    var p: Pointer[Int, Self.o]\n"
        "    def __init__(out self, p: Pointer[Int, Self.o]):\n"
        "        self.p = p\n\n"
        "def r_loc[o: Origin](p: Pointer[Int, o]) raises Pointer[Int, o]:\n"
        "    raise p\n\n"
        "def r_wrap[o: Origin](p: Pointer[Int, o]) raises MyErr[o]:\n"
        "    raise MyErr(p)\n\n"
        "def bad_d22():\n"
        "    try:\n"
        "        var loc = 1\n"
        "        r_loc(Pointer(to=loc))\n"
        "    except e:\n"
        "        _ = e\n\n"
        "def bad_d22c():\n"
        "    try:\n"
        "        var loc = 1\n"
        "        r_wrap(Pointer(to=loc))\n"
        "    except e:\n"
        "        _ = e\n\n"
        "def ok_outer():\n"
        "    var outer = 1\n"
        "    try:\n"
        "        r_loc(Pointer(to=outer))\n"
        "    except e:\n"
        "        _ = e\n"
    )
    var r_ge = _check_res(gen_esc_bad, "m5c_r2_gen_escape.mojo")
    assert_equal(r_ge.error_count, 2)
    assert_true(_has_code(r_ge, "E-TRY-ERROR-ORIGIN-ESCAPE"))

    # Item 11 (`D27`, `P17`, trait): bare `@explicit_destroy` requires argument
    var bare_ed = String(
        "@explicit_destroy\n"
        "struct S1(not Deinitable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "@explicit_destroy\n"
        'struct S2(not Deinitable else "m2"):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "@explicit_destroy\n"
        "trait T1:\n"
        "    pass\n"
    )
    var r_bed = _check_res(bare_ed, "m5c_r2_bare_ed.mojo")
    assert_equal(r_bed.error_count, 3)
    assert_true(_has_code(r_bed, "explicit-destroy-missing-arg"))
    assert_true(
        _has_msg_substr(r_bed, "@explicit_destroy requires an argument")
    )


def test_m5c_r3_self_ctor_rp_trp_and_method_where_depth1() raises:
    """R3 Fixes 1 & 2: `Self`-typed copy/move ctor detection on `RP`/`TRP`
    (incl. non-`deinit` `move:`) and De Bruijn depth-1 `Self.T` / `Self.N`
    method `where` clauses when the method has 0 own type parameters.
    """
    # Fix 1: `Self`-typed copy/move ctors on `RP`/`TRP` rejected (`RC=1`)
    var bad_self_ctors = String(
        "struct BadTRP(TrivialRegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        self.x = copy.x\n\n"
        "struct BadRP(RegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        self.x = move.x\n\n"
        "struct BadRPNoDeinit(RegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __init__(out self, *, move: Self):\n"
        "        self.x = move.x\n\n"
        "struct BadRPOwnerNoDeinit(RegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __init__(out self, *, move: BadRPOwnerNoDeinit):\n"
        "        self.x = move.x\n\n"
        "struct GenRP[T: TrivialRegisterPassable](RegisterPassable):\n"
        "    var x: Self.T\n"
        "    def __init__(out self, x: Self.T):\n"
        "        self.x = x\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        self.x = move.x\n"
    )
    var r_bsc = _check_res(bad_self_ctors, "m5c_r3_bad_self_ctors.mojo")
    assert_equal(r_bsc.error_count, 5)
    assert_true(_has_code(r_bsc, "invalid-trp-special-method"))
    assert_true(_has_code(r_bsc, "invalid-rp-special-method"))

    # Fix 1 positive control: `RegisterPassable` allows custom `copy: Self`
    var ok_rp_copy = String(
        "struct GoodRP(RegisterPassable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        self.x = copy.x\n"
    )
    assert_equal(
        _check_res(ok_rp_copy, "m5c_r3_ok_rp_copy.mojo").error_count, 0
    )

    # Fix 2: method `where` with `Self.T` / `Self.N` at De Bruijn depth 1 (`F04`, `G03`, `G04`, `F05`)
    var ok_method_where = String(
        "struct CondLin[T: AnyType](\n    Deinitable where conforms_to(T,"
        " Deinitable), Movable\n):\n    var x: Int\n    def __init__(out self,"
        " x: Int):\n        self.x = x\n    def close(deinit self):\n       "
        " pass\n\nstruct CondBox[N: Int](Deinitable where N > 0):\n    var x:"
        " Int\n    def __init__(out self, x: Int):\n        self.x ="
        " x\n\nstruct SOpt[T: AnyType]:\n    var k: Int\n    def __init__(out"
        " self):\n        self.k = 0\n    def m_opt(self, var x:"
        " Optional[Self.T]) where conforms_to(Self.T, Deinitable):\n       "
        " pass\n    def m_cond(self) where conforms_to(Self.T, Deinitable):\n  "
        "      var c = CondLin[Self.T](1)\n        _ = c.x\n\nstruct SBox[N:"
        " Int]:\n    var k: Int\n    def __init__(out self):\n        self.k ="
        " 0\n    def m_box(self, var b: CondBox[Self.N]) where Self.N > 0:\n   "
        "     pass\n\nstruct SStructWhere[T: AnyType] where conforms_to(T,"
        " Deinitable):\n    var k: Int\n    def __init__(out self):\n       "
        " self.k = 0\n    def m_gen[U: AnyType](self, var x:"
        " Optional[Self.T]):\n        pass\n"
    )
    assert_equal(
        _check_res(ok_method_where, "m5c_r3_ok_method_where.mojo").error_count,
        0,
    )

    # Fix 2 negative controls: missing `where` (`F06`) & no depth-0 leak from struct `where` to method `[U]`
    var bad_method_where = String(
        "struct SNoWhere[T: AnyType]:\n    var k: Int\n    def __init__(out"
        " self):\n        self.k = 0\n    def m(self, var x:"
        " Optional[Self.T]):\n        pass\n\nstruct SNoLeak[T: AnyType] where"
        " conforms_to(T, Deinitable):\n    var k: Int\n    def __init__(out"
        " self):\n        self.k = 0\n    def m[U: AnyType](self, var x:"
        " Optional[Self.T], var y: Optional[U]):\n        pass\n"
    )
    var r_bmw = _check_res(bad_method_where, "m5c_r3_bad_method_where.mojo")
    assert_equal(r_bmw.error_count, 2)
    assert_true(_has_code(r_bmw, "E-LINEAR-ABANDONED"))


def test_m5c_r3_tuple_variant_parametric_and_variadic_pack_linear() raises:
    """R3 Fix 3: `Tuple[T, Int]`, `Tuple[Int, T]`, `Tuple[*Ts]`, `Variant[T, Int]`,
    and `Variant[*Ts]` non-`Deinitable` linear detection + positive controls.
    """
    var neg_src = String(
        "from std.utils import Variant\n\n"
        "def bad_t_int[T: AnyType](var t: Tuple[T, Int]):\n"
        "    pass\n\n"
        "def bad_int_t[T: AnyType](var t: Tuple[Int, T]):\n"
        "    pass\n\n"
        "def bad_pack_any[*Ts: AnyType](var t: Tuple[*Ts]):\n"
        "    pass\n\n"
        "def bad_pack_mov[*Ts: Movable](var t: Tuple[*Ts]):\n"
        "    pass\n\n"
        "def bad_pack_copy[*Ts: Copyable](var t: Tuple[*Ts]):\n"
        "    pass\n\n"
        "def bad_var_t_int[T: AnyType](var v: Variant[T, Int]):\n"
        "    pass\n\n"
        "def bad_var_pack_any[*Ts: AnyType](var v: Variant[*Ts]):\n"
        "    pass\n"
    )
    var r_neg = _check_res(neg_src, "m5c_r3_tuple_variant_neg.mojo")
    assert_equal(r_neg.error_count, 7)
    assert_true(_has_code(r_neg, "E-LINEAR-ABANDONED"))

    var pos_src = String(
        "from std.utils import Variant\n\n"
        "def ok_tuple_concrete(var t: Tuple[Int, String]):\n"
        "    pass\n\n"
        "def ok_tuple_empty(var t: Tuple[]):\n"
        "    pass\n\n"
        "def ok_tuple_pack_deinit[*Ts: Deinitable](var t: Tuple[*Ts]):\n"
        "    pass\n\n"
        "def ok_tuple_pack_where[*Ts: AnyType](\n"
        "    var t: Tuple[*Ts]\n"
        ") where Ts.all_conforms_to[Deinitable]():\n"
        "    pass\n\n"
        "def ok_tuple_t_deinit[T: Deinitable](var t: Tuple[T, Int]):\n"
        "    pass\n\n"
        "def ok_tuple_t_where[T: AnyType](\n"
        "    var t: Tuple[T, Int]\n"
        ") where conforms_to(T, Deinitable):\n"
        "    pass\n\n"
        "def ok_var_concrete(var v: Variant[Int, String]):\n"
        "    pass\n\n"
        "def ok_var_t_deinit[T: Deinitable](var v: Variant[T, Int]):\n"
        "    pass\n\n"
        "def ok_var_pack_deinit[*Ts: Deinitable](var v: Variant[*Ts]):\n"
        "    pass\n\n"
        "def ok_var_pack_where[*Ts: AnyType](\n"
        "    var v: Variant[*Ts]\n"
        ") where Ts.all_conforms_to[Deinitable]():\n"
        "    pass\n"
    )
    assert_equal(
        _check_res(pos_src, "m5c_r3_tuple_variant_pos.mojo").error_count, 0
    )


def test_m5c_mojo130_legacy_triviality_ignored_and_gh7759_loop_field_store() raises:
    """Mojo 1.3.0:
    1. Legacy `__del__is_trivial` is ignored on `.mojo_source` structs, whereas
       `__unsafe_is_trivially_deinitable = True` is honored.
    2. `#7759` (`fc980268d5`): when a variable's last use in a `for`/`while`
       loop is a field store (`v.field = x`), keep `v` live across the back-edge
       and record a single exit-block destruction (while whole-var overwrite
       `v = Box(i)` is NOT kept live across the back-edge).
    """
    # 1. Legacy `__del__is_trivial = True` ignored vs `__unsafe_is_trivially_deinitable = True`
    var triv_src = String(
        "struct LegacyFlag:\n"
        "    comptime __del__is_trivial = True\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __deinit__(deinit self):\n"
        "        pass\n"
        "struct NewFlag:\n"
        "    comptime __unsafe_is_trivially_deinitable = True\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __deinit__(deinit self):\n"
        "        pass\n"
    )
    var cfg_t = CheckerConfig()
    var dm_t = DeclMaterializer()
    var diag_t = DiagnosticEngine()
    CheckerDriver._configure_materializer(cfg_t, dm_t)
    var reg_t = CheckerDriver._register_target_file(
        dm_t, diag_t, "build/m5c_mojo130_triv_flags.mojo", triv_src
    )
    var fdecls_t: List[DeclId] = [reg_t[1]]
    var checked_t = List[DeclId]()
    CheckerDriver._run_phase1_and_2(dm_t, diag_t, fdecls_t, checked_t)
    var mod_scope = dm_t.arenas.decls.get_signature(reg_t[1]).members_scope
    var leg_hits = dm_t.arenas.scopes.lookup_local(
        mod_scope, dm_t.arenas.interner.intern("LegacyFlag")
    )
    var new_hits = dm_t.arenas.scopes.lookup_local(
        mod_scope, dm_t.arenas.interner.intern("NewFlag")
    )
    assert_equal(len(leg_hits), 1)
    assert_equal(len(new_hits), 1)
    var leg_tid = dm_t.arenas.types.intern(
        TypeKind.struct_type(leg_hits[0], SliceSpan.EMPTY)
    )
    var new_tid = dm_t.arenas.types.intern(
        TypeKind.struct_type(new_hits[0], SliceSpan.EMPTY)
    )
    var eval_ctx = EvalContext()
    var sealed_t = seal_for_phase5(
        dm_t, diag_t, checked_t, Phase3Summary(), Phase4Summary()
    )
    assert_equal(
        is_trivially_deinitable(leg_tid, dm_t, sealed_t, eval_ctx),
        TriBool.no,
    )
    assert_equal(
        is_trivially_deinitable(new_tid, dm_t, sealed_t, eval_ctx),
        TriBool.yes,
    )

    # 2. `#7759`: Loop field-store keeps `b` live across back-edge with single exit destruction
    var loop_store_src = String(
        "struct Box:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def __deinit__(deinit self):\n"
        "        pass\n"
        "def field_store_for():\n"
        "    var b = Box(0)\n"
        "    for i in range(3):\n"
        "        b.x = i\n"
        "def field_store_while(n: Int):\n"
        "    var b = Box(0)\n"
        "    var k = 0\n"
        "    while k < n:\n"
        "        b.x = k\n"
        "        k += 1\n"
        "    b = Box(99)\n"
        "def whole_overwrite_for():\n"
        "    var b = Box(0)\n"
        "    for i in range(3):\n"
        "        b = Box(i)\n"
    )
    var cfg_l = CheckerConfig()
    var dm_l = DeclMaterializer()
    var diag_l = DiagnosticEngine()
    CheckerDriver._configure_materializer(cfg_l, dm_l)
    var reg_l = CheckerDriver._register_target_file(
        dm_l, diag_l, "build/m5c_mojo130_gh7759.mojo", loop_store_src
    )
    var fdecls_l: List[DeclId] = [reg_l[1]]
    var checked_l = List[DeclId]()
    CheckerDriver._run_phase1_and_2(dm_l, diag_l, fdecls_l, checked_l)
    var p3_l = CheckerDriver._run_phase3_deferred(
        cfg_l, dm_l, diag_l, checked_l
    )
    var p4_l = CheckerDriver._run_phase4_deferred(
        cfg_l, dm_l, diag_l, checked_l, p3_l
    )
    var sealed_l = seal_for_phase5(dm_l, diag_l, checked_l, p3_l, p4_l)
    var p5_l = run_phase5_lifetimes(
        dm_l, sealed_l, diag_l, checked_l, p3_l, p4_l
    )
    assert_equal(diag_l.committed_error_count(), 0)
    assert_equal(diag_l.committed_warning_count(), 0)
    var saw_for_live = False
    var saw_while_live = False
    var saw_overwrite_clean = False
    for ri in range(len(p5_l.value_sema_results)):
        ref vsr = p5_l.value_sema_results[ri]
        var fdecl = p5_l.cfgs[ri].fn_decl
        if not dm_l.arenas.decls.is_valid_id(fdecl):
            continue
        var fn_nm = String(
            dm_l.arenas.interner.resolve_ref(
                dm_l.arenas.decls.get_entry(fdecl).name_sym
            )
        )
        if fn_nm == "field_store_for":
            assert_true(len(vsr.loop_live_backedge_values) >= 1)
            assert_true(len(vsr.loop_exit_destroy_blocks) >= 1)
            saw_for_live = True
        elif fn_nm == "field_store_while":
            assert_true(len(vsr.loop_live_backedge_values) >= 1)
            assert_true(len(vsr.loop_exit_destroy_blocks) >= 1)
            saw_while_live = True
        elif fn_nm == "whole_overwrite_for":
            assert_equal(len(vsr.loop_live_backedge_values), 0)
            saw_overwrite_clean = True
    assert_true(saw_for_live)
    assert_true(saw_while_live)
    assert_true(saw_overwrite_clean)


def test_m9_w3_typed_except_origin_escape_with_and_gh7767() raises:
    """M9 Wave 3 Phase 5:
    1. `E-TRY-ERROR-ORIGIN-ESCAPE` across BOTH typed and untyped `except` clauses.
    2. `with` no-copy borrow on non-Copyable manager, `with cm^:` transfer,
       consuming `__exit__(var self)` and `__exit__(deinit self)` (and error
       overloads `__exit__(var/deinit self, err: Error) -> Bool`) on linear
       managers without false `E-LINEAR-ABANDONED`, use-after-`with` error,
       `E-WITH-CONSUMING-ENTER-AND-EXIT`, and `invalid-with-exit`.
    3. `#7767` mixed `ref`+`var` temporary tuple destructuring/matching:
       `ImplicitlyCopyable` PASS, non-`ImplicitlyCopyable` FAIL, all-`var`
       rvalue split on linear elements PASS.
    """
    # 1a. Positive: typed `except` with origin from outside `try`
    var exc_ok_src = String(
        "struct BorrowedErr[o: ImmOrigin]:\n"
        "    var p: Pointer[Int, Self.o]\n"
        "    def __init__(out self, p: Pointer[Int, Self.o]):\n"
        "        self.p = p\n"
        "def ok_outer():\n"
        "    var outer = 42\n"
        "    try:\n"
        "        raise BorrowedErr(Pointer(to=outer))\n"
        "    except BorrowedErr[origin_of(outer)] as e:\n"
        "        _ = e.p[]\n"
    )
    var r_exc_ok = _check_res(exc_ok_src, "m9_w3_typed_exc_ok.mojo")
    assert_equal(r_exc_ok.error_count, 0)

    # 1b. Negative: typed `except` capturing origin of local declared inside `try`
    var exc_esc_src = String(
        "struct BorrowedErr[o: ImmOrigin]:\n"
        "    var p: Pointer[Int, Self.o]\n"
        "    def __init__(out self, p: Pointer[Int, Self.o]):\n"
        "        self.p = p\n"
        "def bad_typed_escape():\n"
        "    try:\n"
        "        var local_x = 7\n"
        "        raise BorrowedErr(Pointer(to=local_x))\n"
        "    except BorrowedErr[origin_of(local_x)] as e:\n"
        "        _ = e\n"
    )
    var r_exc_esc = _check_res(exc_esc_src, "m9_w3_typed_exc_escape.mojo")
    assert_true(_has_code(r_exc_esc, "E-TRY-ERROR-ORIGIN-ESCAPE"))

    # 2a. Positive: `with` borrows non-Copyable manager in place AND consumes
    # linear manager via `__exit__(var self)` / `__exit__(deinit self)` on normal,
    # early-return, and raising paths without false `E-LINEAR-ABANDONED`.
    var with_ok_src = String(
        "struct CountingCM(Movable):\n    var depth: Int\n    def __init__(out"
        " self):\n        self.depth = 0\n    def __enter__(mut self) -> Int:\n"
        "        self.depth += 1\n        return self.depth\n    def"
        " __exit__(mut self):\n        self.depth -="
        " 1\n\nstruct LinearVarExitCM(Movable,"
        " not Deinitable):\n    var id: Int\n    def __init__(out self, id:"
        " Int):\n        self.id = id\n    def __enter__(self) -> Int:\n       "
        " return self.id\n    def _drop(deinit self):\n        pass\n    def"
        " __exit__(var self):\n        self^._drop()\n    def __exit__(var"
        " self, err: Error) -> Bool:\n        self^._drop()\n"
        "        return True\n\nstruct"
        " LinearDeinitExitCM(Movable, not Deinitable):\n    var id: Int\n   "
        " def __init__(out self, id: Int):\n        self.id = id\n    def"
        " __enter__(self) -> Int:\n        return self.id\n    def"
        " __exit__(deinit self):\n        pass\n    def __exit__(deinit self,"
        " err: Error) -> Bool:\n        return True\n\ndef may_fail() raises:\n"
        "    raise Error('boom')\n\ndef test_with_ok(flag: Bool) raises ->"
        " Int:\n    var cm = CountingCM()\n    with cm as d:\n        _ = d\n  "
        "  _ = cm.depth\n    with cm^:\n        pass\n    var lv1 ="
        " LinearVarExitCM(1)\n    with lv1 as x:\n        if flag:\n           "
        " return x\n    var lv2 = LinearVarExitCM(2)\n    with lv2:\n       "
        " may_fail()\n    var ld1 = LinearDeinitExitCM(3)\n    with ld1 as y:\n"
        "        _ = y\n    var ld2 = LinearDeinitExitCM(4)\n    with ld2:\n   "
        "     may_fail()\n    return 0\n"
    )
    var r_with_ok = _check_res(with_ok_src, "m9_w3_with_ok.mojo")
    assert_equal(r_with_ok.error_count, 0)

    # 2b. Negative: reading linear manager AFTER `with lcm:` consumed it
    var with_uaf_src = String(
        "struct LinearDeinitExitCM(Movable, not Deinitable):\n"
        "    var id: Int\n"
        "    def __init__(out self, id: Int):\n"
        "        self.id = id\n"
        "    def __enter__(self) -> Int:\n"
        "        return self.id\n"
        "    def __exit__(deinit self):\n"
        "        pass\n"
        "def bad_use_after_with():\n"
        "    var cm = LinearDeinitExitCM(1)\n"
        "    with cm:\n"
        "        pass\n"
        "    _ = cm.id\n"
    )
    var r_with_uaf = _check_res(with_uaf_src, "m9_w3_with_uaf.mojo")
    assert_true(_has_code(r_with_uaf, "E-UNINIT-READ"))

    # 2c. Negative: consuming `__enter__(var self)` + `__exit__` conflict
    var with_both_src = String(
        "struct BadBothCM(Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def __enter__(var self):\n"
        "        pass\n"
        "    def __exit__(self):\n"
        "        pass\n"
        "def bad_both():\n"
        "    with BadBothCM():\n"
        "        pass\n"
    )
    var r_with_both = _check_res(with_both_src, "m9_w3_with_both.mojo")
    assert_true(_has_code(r_with_both, "E-WITH-CONSUMING-ENTER-AND-EXIT"))

    # 2d. Negative: invalid `__exit__` signature (missing 0-arg `__exit__` & non-Boolable return)
    var with_bad_sig_src = String(
        "struct NotBool(Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "struct BadExitCM(Movable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def __enter__(self):\n"
        "        pass\n"
        "    def __exit__(self, err: Error) -> NotBool:\n"
        "        return NotBool()\n"
        "def bad_sig() raises:\n"
        "    with BadExitCM():\n"
        "        raise Error('x')\n"
    )
    var r_with_bad_sig = _check_res(with_bad_sig_src, "m9_w3_with_bad_sig.mojo")
    assert_true(_has_code(r_with_bad_sig, "invalid-with-exit"))

    # 3a. Positive `#7767`: mixed `ref`+`var` temporary tuple on ImplicitlyCopyable
    # elements AND all-`var` rvalue split on linear elements PASS.
    var gh7767_ok_src = String(
        "struct Lin(Movable, not Deinitable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def consume(deinit self):\n"
        "        pass\n"
        "def make_str_pair() -> Tuple[String, String]:\n"
        "    return ('hello', 'world')\n"
        "def make_int_pair() -> Tuple[Int, Int]:\n"
        "    return (1, 2)\n"
        "def make_lin_pair() -> Tuple[Lin, Lin]:\n"
        "    return (Lin(1), Lin(2))\n"
        "def test_ok():\n"
        "    (ref r1, var s1) = make_str_pair()\n"
        "    _ = len(r1) + len(s1)\n"
        "    var a, ref b = make_int_pair()\n"
        "    _ = a + b\n"
        "    match make_str_pair():\n"
        "        case (var ms, ref mr):\n"
        "            _ = len(ms) + len(mr)\n"
        "    var (l1, l2) = make_lin_pair()\n"
        "    l1^.consume()\n"
        "    l2^.consume()\n"
    )
    var r_7767_ok = _check_res(gh7767_ok_src, "m9_w3_gh7767_ok.mojo")
    assert_equal(r_7767_ok.error_count, 0)

    # 3b. Negative `#7767`: mixed `ref`+`var` temporary tuple on non-ImplicitlyCopyable
    # element fails across `(ref r, var x) = ...`, `var x, ref r = ...`, and `match`.
    var nc_defs = String(
        "struct NonCopy(Movable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "def make_nc_pair() -> Tuple[NonCopy, NonCopy]:\n"
        "    return (NonCopy(1), NonCopy(2))\n"
    )
    var r_7767_bad1 = _check_res(
        nc_defs
        + "def bad1():\n"
        + "    (ref r, var x) = make_nc_pair()\n"
        + "    _ = r.v + x.v\n",
        "m9_w3_gh7767_bad1.mojo",
    )
    assert_true(_has_code(r_7767_bad1, "E-NON-IMPLICITLY-COPYABLE"))

    var r_7767_bad2 = _check_res(
        nc_defs
        + "def bad2():\n"
        + "    var x, ref r = make_nc_pair()\n"
        + "    _ = r.v + x.v\n",
        "m9_w3_gh7767_bad2.mojo",
    )
    assert_true(_has_code(r_7767_bad2, "E-NON-IMPLICITLY-COPYABLE"))

    var r_7767_bad3 = _check_res(
        nc_defs
        + "def bad3():\n"
        + "    match make_nc_pair():\n"
        + "        case (var x, ref r):\n"
        + "            _ = r.v + x.v\n",
        "m9_w3_gh7767_bad3.mojo",
    )
    assert_true(_has_code(r_7767_bad3, "E-NON-IMPLICITLY-COPYABLE"))


def test_m9_w4_generic_box_terminator_borrows_destroy_mode_and_cfg() raises:
    """M9 Wave 4 Hard Acceptance Gate for layout, borrows, DestroyMode, and CFG.

    1. Generic `pspan` substitution (`Box[Linear]` in layout & lifecycle)
    2. Reverse ASAP terminator borrows (`return r[]`, `if r[] > 0:`, `ref r = x`)
    3. `DestroyMode.{whole_obj_only, full_range}` (`forget_deinit` field UAF,
       `MaybeUninit.unsafe_forget`, `MOCO-5454` multi-arg `union` `pattern_move_out`)
    4. Mid-`try` per-op invoke unwind splits (linear init/consume before vs after
       raising op + typed `except` mid-`try` cleanup)
    5. `comptime for` backedges (`range(2)` & symbolic trip count vs `range(1)` pass)
    """
    # 1. Generic `Box[Linear]` (`subst_struct_field_type` in layout & lifecycle)
    var box_pos = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "struct Box[T: Movable](Movable):\n"
        "    var val: Self.T\n"
        "    def __init__(out self, var val: Self.T):\n"
        "        self.val = val^\n"
        "    def take(deinit self) -> Self.T:\n"
        "        return self.val^\n\n"
        "def ok_box_int():\n"
        "    var bi = Box[Int](42)\n"
        "    _ = bi.val\n\n"
        "def ok_box_lin_take():\n"
        "    var bl = Box[Lin](Lin(1))\n"
        "    bl^.take().close()\n"
    )
    assert_equal(_check_res(box_pos, "m9_w4_box_pos.mojo").error_count, 0)

    var box_neg = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "struct Box[T: Movable](Movable):\n"
        "    var val: Self.T\n"
        "    def __init__(out self, var val: Self.T):\n"
        "        self.val = val^\n\n"
        "def bad_box_lin_abandon():\n"
        "    var bl = Box[Lin](Lin(1))\n"
        "    _ = bl.val.v\n\n"
        "def bad_box_lin_field_uaf():\n"
        "    var bl = Box[Lin](Lin(1))\n"
        "    var h = bl.val^\n"
        "    _ = bl.val.v\n"
        "    h^.close()\n"
    )
    var r_bneg = _check_res(box_neg, "m9_w4_box_neg.mojo")
    assert_true(_has_code(r_bneg, "E-LINEAR-ABANDONED"))
    assert_true(_has_code(r_bneg, "E-UNINIT-READ"))

    # 2. Terminator borrows (`return r[]`, `if r[] > 0:`, `ref r = x`)
    var term_pos = String(
        "from std.memory import Pointer\n\n"
        "def ok_ret_ptr() -> Int:\n"
        "    var x = 42\n"
        "    var r = Pointer(to=x)\n"
        "    return r[]\n\n"
        "def ok_if_ptr() -> Int:\n"
        "    var x = 7\n"
        "    var r = Pointer(to=x)\n"
        "    if r[] > 0:\n"
        "        return 1\n"
        "    return 0\n"
    )
    assert_equal(_check_res(term_pos, "m9_w4_term_pos.mojo").error_count, 0)

    var term_neg = String(
        "from std.memory import Pointer\n\n"
        "def bad_ret_ptr() -> Int:\n"
        "    var x = 42\n"
        "    var r = Pointer(to=x)\n"
        "    var y = x^\n"
        "    _ = y\n"
        "    return r[]\n\n"
        "def bad_if_ptr() -> Int:\n"
        "    var x = 7\n"
        "    var r = Pointer(to=x)\n"
        "    var y = x^\n"
        "    _ = y\n"
        "    if r[] > 0:\n"
        "        return 1\n"
        "    return 0\n\n"
        "def bad_ret_ref() -> Int:\n"
        "    var x = 9\n"
        "    ref r = x\n"
        "    var y = x^\n"
        "    _ = y\n"
        "    return r\n"
    )
    var r_tneg = _check_res(term_neg, "m9_w4_term_neg.mojo")
    assert_equal(r_tneg.error_count, 3)
    assert_true(_has_code(r_tneg, "E-UNINIT-READ"))

    # 3. Direct `DestroyMode.{whole_obj_only, full_range}` unit check +
    #    `forget_deinit` field UAF, `MaybeUninit.unsafe_forget`, `MOCO-5454`
    var slot_dm = ValueSpanBits(
        0,
        DeclId.INVALID,
        0,
        TypeId.INVALID,
        ArgConvention.owned_var,
        0,
        3,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
        SliceSpan.EMPTY,
        FileSpan.INVALID,
    )
    var bv_whole = InitBitvectorState(3, reachable=True)
    bv_whole.mark_range(slot_dm, True)
    bv_whole.mark_destroyed(slot_dm, DestroyMode.whole_obj_only)
    assert_false(bv_whole.is_whole_obj_present(slot_dm))
    assert_true(bv_whole.is_all_present_range(0, 2))
    var bv_full = InitBitvectorState(3, reachable=True)
    bv_full.mark_range(slot_dm, True)
    bv_full.mark_destroyed(slot_dm, DestroyMode.full_range)
    assert_false(bv_full.is_any_present(slot_dm))

    var forget_uaf_src = String(
        "from std.memory import MaybeUninit, forget_deinit\n\n"
        "struct Pair(Movable):\n"
        "    var a: Int\n"
        "    var b: Int\n"
        "    def __init__(out self, a: Int, b: Int):\n"
        "        self.a = a\n"
        "        self.b = b\n\n"
        "def bad_forget_field_uaf() -> Int:\n"
        "    var p = Pair(1, 2)\n"
        "    forget_deinit(p)\n"
        "    return p.a\n\n"
        "def bad_mu_forget_uaf() -> Int:\n"
        "    var m = MaybeUninit[Int](10)\n"
        "    m^.unsafe_forget()\n"
        "    return m.unsafe_assume_init()\n"
    )
    var r_fuaf = _check_res(forget_uaf_src, "m9_w4_forget_uaf.mojo")
    assert_equal(r_fuaf.error_count, 2)
    assert_true(_has_code(r_fuaf, "E-UNINIT-READ"))

    var moco5454_src = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "union PairLin(not Deinitable, Movable):\n"
        "    case Empty()\n"
        "    case Two(Lin, Lin)\n\n"
        "def ok_multi_union_move(var u: PairLin):\n"
        "    match u^:\n"
        "        case .Empty():\n"
        "            pass\n"
        "        case .Two(var a, var b):\n"
        "            a^.close()\n"
        "            b^.close()\n"
    )
    assert_equal(_check_res(moco5454_src, "m9_w4_moco5454.mojo").error_count, 0)

    # 4. Mid-`try` per-op invoke unwind splits (before vs after linear init/consume)
    var try_pos = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def may_raise() raises:\n"
        "    pass\n\n"
        "def ok_init_after_raise():\n"
        "    try:\n"
        "        may_raise()\n"
        "        var x = Lin(1)\n"
        "        x^.close()\n"
        "    except:\n"
        "        pass\n\n"
        "def ok_close_before_raise():\n"
        "    try:\n"
        "        var x = Lin(1)\n"
        "        x^.close()\n"
        "        may_raise()\n"
        "    except:\n"
        "        pass\n\n"
        "def ok_outer_close_in_except():\n"
        "    var x = Lin(1)\n"
        "    try:\n"
        "        may_raise()\n"
        "        x^.close()\n"
        "    except:\n"
        "        x^.close()\n"
    )
    assert_equal(_check_res(try_pos, "m9_w4_try_pos.mojo").error_count, 0)

    var try_neg = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def may_raise() raises:\n"
        "    pass\n\n"
        "def bad_mid_try_abandon():\n"
        "    try:\n"
        "        var x = Lin(1)\n"
        "        may_raise()\n"
        "        x^.close()\n"
        "    except:\n"
        "        pass\n\n"
        "def bad_double_close_after_second_raise():\n"
        "    var x = Lin(1)\n"
        "    try:\n"
        "        may_raise()\n"
        "        x^.close()\n"
        "        may_raise()\n"
        "    except:\n"
        "        x^.close()\n"
    )
    var r_try_neg = _check_res(try_neg, "m9_w4_try_neg.mojo")
    assert_true(r_try_neg.error_count >= 2)
    assert_true(_has_code(r_try_neg, "E-LINEAR-ABANDONED"))
    assert_true(_has_code(r_try_neg, "E-UNINIT-READ"))

    # 5. `comptime for` backedge (`range(2)` & symbolic vs `range(1)` pass)
    var ctfor_pos = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def ok_ctfor_one():\n"
        "    var x = Lin(1)\n"
        "    comptime for i in range(1):\n"
        "        _ = i\n"
        "        x^.close()\n\n"
        "def ok_ctfor_two_early_ret():\n"
        "    var x = Lin(1)\n"
        "    comptime for i in range(2):\n"
        "        _ = i\n"
        "        x^.close()\n"
        "        return\n"
    )
    assert_equal(_check_res(ctfor_pos, "m9_w4_ctfor_pos.mojo").error_count, 0)

    var ctfor_neg = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
        "def bad_ctfor_two():\n"
        "    var x = Lin(1)\n"
        "    comptime for i in range(2):\n"
        "        _ = i\n"
        "        x^.close()\n\n"
        "def bad_ctfor_sym[N: Int]():\n"
        "    var x = Lin(1)\n"
        "    comptime for i in range(N):\n"
        "        _ = i\n"
        "        x^.close()\n"
    )
    var r_ctfor_neg = _check_res(ctfor_neg, "m9_w4_ctfor_neg.mojo")
    assert_true(r_ctfor_neg.error_count >= 2)
    assert_true(_has_code(r_ctfor_neg, "E-UNINIT-READ"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m5c_lifetimes_linear", filter)
    runner.run(
        "test_m5c_implicit_movable_pinned_and_imp_dest",
        test_m5c_implicit_movable_pinned_and_imp_dest,
    )
    runner.run(
        "test_m5c_conditional_trp_and_rp_validation",
        test_m5c_conditional_trp_and_rp_validation,
    )
    runner.run(
        "test_m5c_explicit_destroy_and_mut_default",
        test_m5c_explicit_destroy_and_mut_default,
    )
    runner.run(
        "test_m5c_deinitable_mojoc_containers_and_generics",
        test_m5c_deinitable_mojoc_containers_and_generics,
    )
    runner.run(
        "test_m5c_linear_abandonment_paths_finally_and_deinit_self",
        test_m5c_linear_abandonment_paths_finally_and_deinit_self,
    )
    runner.run(
        "test_m5c_init_bitvector_state_and_layout_flattening",
        test_m5c_init_bitvector_state_and_layout_flattening,
    )
    runner.run(
        "test_m5c_forward_uninit_out_partial_move_and_intrinsics",
        test_m5c_forward_uninit_out_partial_move_and_intrinsics,
    )
    runner.run(
        "test_m5c_reverse_asap_borrow_extension_and_move_while_borrowed",
        test_m5c_reverse_asap_borrow_extension_and_move_while_borrowed,
    )
    runner.run(
        "test_m5c_pattern_move_out_and_guard_case",
        test_m5c_pattern_move_out_and_guard_case,
    )
    runner.run(
        "test_m5c_raise_context_unify_and_origin_escape",
        test_m5c_raise_context_unify_and_origin_escape,
    )
    runner.run(
        "test_m5c_r2_maybe_uninit_no_spurious_diag_and_symbolic_deinit",
        test_m5c_r2_maybe_uninit_no_spurious_diag_and_symbolic_deinit,
    )
    runner.run(
        "test_m5c_r2_nested_try_finally_and_loop_continue",
        test_m5c_r2_nested_try_finally_and_loop_continue,
    )
    runner.run(
        "test_m5c_r2_mut_param_invariants_and_ptr_deref_overwrite",
        test_m5c_r2_mut_param_invariants_and_ptr_deref_overwrite,
    )
    runner.run(
        "test_m5c_r2_rp_trp_ctors_generic_escape_and_bare_explicit_destroy",
        test_m5c_r2_rp_trp_ctors_generic_escape_and_bare_explicit_destroy,
    )
    runner.run(
        "test_m5c_r3_self_ctor_rp_trp_and_method_where_depth1",
        test_m5c_r3_self_ctor_rp_trp_and_method_where_depth1,
    )
    runner.run(
        "test_m5c_r3_tuple_variant_parametric_and_variadic_pack_linear",
        test_m5c_r3_tuple_variant_parametric_and_variadic_pack_linear,
    )
    runner.run(
        "test_m5c_mojo130_legacy_triviality_ignored_and_gh7759_loop_field_store",
        test_m5c_mojo130_legacy_triviality_ignored_and_gh7759_loop_field_store,
    )
    runner.run(
        "test_m9_w3_typed_except_origin_escape_with_and_gh7767",
        test_m9_w3_typed_except_origin_escape_with_and_gh7767,
    )
    runner.run(
        "test_m9_w4_generic_box_terminator_borrows_destroy_mode_and_cfg",
        test_m9_w4_generic_box_terminator_borrows_destroy_mode_and_cfg,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
