"""Unit tests for M3 Sub-Milestone C3: __accesses contracts, AnyOrigin captures,
generic identity & origin subtyping, origin_of(param) aliasing, and C2 follow-ups.

Uses package-root imports only (`mo_v4.base`, `mo_v4.core_ir`, `mo_v4.engine`, `mo_v4.lifetimes`).
"""

from std.collections import Dict
from std.sys import argv

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import DiagNote, DiagnosticEngine, Severity, TextSpan
from mo_v4.core_ir import OriginMutability, OriginRef, OriginTable
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.lifetimes import (
    AccessKind,
    BodyOriginArena,
    check_access_contract_origin,
    parse_accesses_contract,
    resolve_contract_origins,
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
    res: FileDiagnostics, code: String, needle: String
) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if d.code == code and needle in d.message:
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


def test_resolve_contract_origins_separates_storage_and_origin() raises:
    var base = OriginTable()
    base.freeze_base()
    var arena = BodyOriginArena(base)
    var o_param = arena.intern_binding(OriginMutability.MUT, UInt32(1), UInt32(0))
    var o_ptr = arena.intern_binding(OriginMutability.IMM, UInt32(2), UInt32(0))
    var c_span = TextSpan(String("a.mojo"), UInt32(0), UInt32(10), UInt32(1), UInt32(1))
    var contract = parse_accesses_contract(String("__accesses(imm origin)"), c_span)
    var named = Dict[String, OriginRef]()
    named[String("origin")] = o_param
    resolve_contract_origins(contract, named)
    assert_true(contract.entries[0].is_origin_param)
    assert_false(contract.has_root(String("origin")))
    assert_true(contract.allows_access(String("origin"), AccessKind.MUT))
    # Storage origin of `ptr` is unrelated -> allowed.
    var d_storage = check_access_contract_origin(
        contract, arena.table, o_ptr, String("ptr"), AccessKind.READ, c_span
    )
    assert_false(Bool(d_storage))
    # Pointee origin reports `'origin'`, not `'ptr'`.
    var d_pointee = check_access_contract_origin(
        contract, arena.table, o_param, String("ptr"), AccessKind.MUT, c_span
    )
    assert_true(Bool(d_pointee))
    assert_true("mutating origin 'origin'" in d_pointee.value().message)


def test_accesses_no_return_type_and_discards_and_pointee() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c3_accesses.mojo"),
        String(
            "def mutate_ptr[origin: MutOrigin](ptr: Pointer[Int, origin]):\n"
            "    ptr[] = 0\n"
            "\n"
            "@fieldwise_init\n"
            "struct AccessPair:\n"
            "    var first: Int\n"
            "    var second: Int\n"
            "\n"
            "def bad_discard(mut value: Int) __accesses(none value):\n"
            "    _ = value\n"
            "\n"
            "def bad_assign_lit(mut value: Int) __accesses(imm value):\n"
            "    value = 1\n"
            "\n"
            "def bad_assign_other(mut value: Int, other: Int) __accesses(imm value):\n"
            "    value = other\n"
            "\n"
            "def bad_pair(mut pair: AccessPair) __accesses(imm pair.first, mut pair.second):\n"
            "    _ = pair.first\n"
            "    pair.second = 1\n"
            "    pair.first = 2\n"
            "    _ = pair\n"
            "\n"
            "def bad_ptr_read[origin: MutOrigin](ptr: Pointer[Int, origin]) __accesses(none origin):\n"
            "    _ = ptr\n"
            "    _ = ptr[]\n"
            "\n"
            "def bad_ptr_mut[origin: MutOrigin](ptr: Pointer[Int, origin]) __accesses(imm origin):\n"
            "    ptr[] = 1\n"
            "\n"
            "def bad_ptr_call[origin: MutOrigin](ptr: Pointer[Int, origin]) __accesses(imm origin):\n"
            "    mutate_ptr(ptr)\n"
        ),
    )
    assert_equal(_count_severity(res, Severity.ERROR), 8)
    assert_true(
        _has_diag_substr(
            res,
            String("E_ACCESS_CONTRACT_VIOLATION"),
            String("reading origin 'value'"),
        )
    )
    assert_true(
        _has_diag_substr(
            res,
            String("E_ACCESS_CONTRACT_VIOLATION"),
            String("mutating origin 'value'"),
        )
    )
    assert_true(
        _has_diag_substr(
            res,
            String("E_ACCESS_CONTRACT_VIOLATION"),
            String("mutating origin 'pair.first'"),
        )
    )
    assert_true(
        _has_diag_substr(
            res,
            String("E_ACCESS_CONTRACT_VIOLATION"),
            String("reading origin 'pair'"),
        )
    )
    assert_true(
        _has_diag_substr(
            res,
            String("E_ACCESS_CONTRACT_VIOLATION"),
            String("reading origin 'origin'"),
        )
    )
    assert_true(
        _has_diag_substr(
            res,
            String("E_ACCESS_CONTRACT_VIOLATION"),
            String("mutating origin 'origin'"),
        )
    )


def test_any_origin_capture_warnings_and_opt_out() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c3_ao_caps.mojo"),
        String(
            "def use(f: Some[def() -> Int]) -> Int:\n"
            "    return f()\n"
            "\n"
            "def explicit_cap(p: Pointer[Int, AnyOrigin[mut=False]]) -> Int:\n"
            "    def read() {p} -> Int:\n"
            "        return p[]\n"
            "    return use(read)\n"
            "\n"
            "def implicit_nested(p: Pointer[Int, MutAnyOrigin]) -> Int:\n"
            "    def outer() {var} -> Int:\n"
            "        def inner() {var} -> Int:\n"
            "            return p[]\n"
            "        return inner()\n"
            "    return use(outer)\n"
            "\n"
            "def lambda_cap(p: Pointer[Int, MutAnyOrigin]) -> Int:\n"
            "    return use(lambda () {p} -> Int: p[])\n"
            "\n"
            "@__allow_legacy_any_origin_fields\n"
            "def allowed_enclosing(p: Pointer[Int, MutAnyOrigin]) -> Int:\n"
            "    def read() {p} -> Int:\n"
            "        return p[]\n"
            "    return use(read) + use(lambda () {p} -> Int: p[])\n"
            "\n"
            "def tracked_silent() -> Int:\n"
            "    var n = 1\n"
            "    var p = Pointer(to=n)\n"
            "    def read() {p} -> Int:\n"
            "        return p[]\n"
            "    return use(read)\n"
            "\n"
            "def sibling_warns(p: Pointer[Int, MutAnyOrigin]) -> Int:\n"
            "    def read() {p} -> Int:\n"
            "        return p[]\n"
            "    return use(read)\n"
        ),
    )
    assert_equal(_count_severity(res, Severity.ERROR), 0)
    # 1 (explicit ImmUnsafeAnyOrigin) + 2 (nested outer+inner) + 1 (lambda) + 1 (sibling) = 5.
    assert_equal(_count_severity(res, Severity.WARNING), 5)
    assert_true(
        _has_diag_substr(
            res,
            String("W_ANY_ORIGIN_CAPTURE"),
            String("Pointer[Int, ImmUnsafeAnyOrigin]"),
        )
    )


def test_generic_identity_and_origin_subtyping() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c3_origin_sub.mojo"),
        String(
            "struct View[o: ImmOrigin](ImplicitlyCopyable):\n"
            "    var ptr: Pointer[Int, Self.o]\n"
            "    def __init__(out self, ref[Self.o] x: Int):\n"
            "        self.ptr = Pointer(to=x)\n"
            "\n"
            "struct RegisterView[o: ImmOrigin](TrivialRegisterPassable):\n"
            "    var ptr: Pointer[Int, Self.o]\n"
            "    def __init__(out self, ref[Self.o] x: Int):\n"
            "        self.ptr = Pointer(to=x)\n"
            "\n"
            "def identity[T: ImplicitlyCopyable](t: T) -> T:\n"
            "    return t\n"
            "\n"
            "def bad_init():\n"
            "    var x = 42\n"
            "    var untracked: View[ImmUntrackedOrigin] = identity(View(x))\n"
            "\n"
            "def bad_ret_ref[o: ImmOrigin](ref[o] x: Int) raises -> RegisterView[ImmUntrackedOrigin]:\n"
            "    return identity(RegisterView(x))\n"
            "\n"
            "def bad_narrow[a: ImmOrigin, b: ImmOrigin](view: View[origin_of(a, b)]) -> View[a]:\n"
            "    return identity(view)\n"
            "\n"
            "def ok_widen[a: ImmOrigin, b: ImmOrigin](view: View[a]) -> View[origin_of(a, b)]:\n"
            "    return identity(view)\n"
        ),
    )
    assert_equal(_count_severity(res, Severity.ERROR), 3)
    assert_true(
        _has_diag_substr(
            res,
            String("E_IMPLICIT_CONVERT"),
            String("'View[origin_of(x)]' value to 'View[ImmUntrackedOrigin]'"),
        )
    )
    assert_true(
        _has_diag_substr(
            res,
            String("E_IMPLICIT_CONVERT"),
            String("'RegisterView[o]' value to 'RegisterView[ImmUntrackedOrigin]'"),
        )
    )
    assert_true(
        _has_diag_substr(
            res,
            String("E_IMPLICIT_CONVERT"),
            String("'View[origin_of(a, b)]' value to 'View[a]'"),
        )
    )


def test_origin_param_spellings_alias_and_mismatch() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c3_spellings.mojo"),
        String(
            "trait MyIterable:\n"
            "    comptime IteratorType[\n"
            "        iterable_mut: Bool, //, iterable_origin: Origin[mut=iterable_mut]\n"
            "    ]: AnyType\n"
            "    def iter(ref self) -> Self.IteratorType[origin_of(self)]: ...\n"
            "    def iter_named[o: ImmOrigin](ref[o] self) -> Self.IteratorType[o]: ...\n"
            "\n"
            "def ok_named[origin: ImmOrigin, T: MyIterable](ref[origin] iterable: T) -> T.IteratorType[origin]:\n"
            "    return iterable.iter()\n"
            "\n"
            "def ok_origin_of[origin: ImmOrigin, T: MyIterable](ref[origin] iterable: T) -> T.IteratorType[origin_of(iterable)]:\n"
            "    return iterable.iter_named()\n"
            "\n"
            "def bad_diff[a: ImmOrigin, b: ImmOrigin, T: MyIterable](ref[a] iterable: T) -> T.IteratorType[b]:\n"
            "    return iterable.iter()\n"
        ),
    )
    assert_equal(_count_severity(res, Severity.ERROR), 1)
    assert_true(
        _has_diag_substr(
            res,
            String("E_IMPLICIT_CONVERT"),
            String("cannot implicitly convert 'T.IteratorType[origin_of(a)]' value to 'T.IteratorType[b]'"),
        )
    )


def test_c2_followups() raises:
    var engine = _make_engine()
    # 1. Mixed read/mut self overload: 1-arg read does not invalidate interior ref, 0-arg mut does.
    var ov_res = _check_text(
        engine,
        String("/mem/c3_ov_mut.mojo"),
        String(
            "struct Box:\n"
            "    var data: List[Int]\n"
            "    def touch(mut self):\n"
            "        self.data.append(1)\n"
            "    def touch(read self, idx: Int) -> Int:\n"
            "        return self.data[idx]\n"
            "\n"
            "def ok_read_overload(mut b: Box):\n"
            "    ref r = b.data[0]\n"
            "    _ = b.touch(0)\n"
            "    _ = r\n"
            "\n"
            "def bad_mut_overload(mut b: Box):\n"
            "    ref r = b.data[0]\n"
            "    b.touch()\n"
            "    _ = r\n"
        ),
    )
    assert_equal(_count_severity(ov_res, Severity.ERROR), 1)

    # 2. Method named `foo` with `__accesses` must not overwrite free function `foo`.
    var ns_res = _check_text(
        engine,
        String("/mem/c3_method_contract_iso.mojo"),
        String(
            "struct S:\n"
            "    var x: Int\n"
            "    def foo(mut self) __accesses(imm self):\n"
            "        self.x = 1\n"
            "\n"
            "def foo(mut value: Int):\n"
            "    value = 2\n"
            "\n"
            "def caller(mut v: Int):\n"
            "    foo(v)\n"
        ),
    )
    assert_equal(_count_severity(ns_res, Severity.ERROR), 1)

    # 3. `ref r = lin` borrowing an @explicit_destroy value must not emit a duplicate abandonment error.
    var lin_res = _check_text(
        engine,
        String("/mem/c3_ref_linear.mojo"),
        String(
            "@explicit_destroy('must destroy')\n"
            "struct Token(not Deinitable):\n"
            "    var id: Int\n"
            "    def destroy(deinit self):\n"
            "        pass\n"
            "\n"
            "def borrow_ok():\n"
            "    var t = Token(1)\n"
            "    ref r = t\n"
            "    _ = r.id\n"
            "    t^.destroy()\n"
        ),
    )
    assert_equal(_count_severity(lin_res, Severity.ERROR), 0)

    # 4. `ref[o] self` with `o: MutOrigin` is treated as mutating `self`.
    var ref_self_res = _check_text(
        engine,
        String("/mem/c3_ref_mut_self.mojo"),
        String(
            "struct Holder:\n"
            "    var items: List[Int]\n"
            "    def bump[o: MutOrigin](ref[o] self):\n"
            "        self.items.append(1)\n"
            "\n"
            "def bad_ref_mut_self(mut h: Holder):\n"
            "    ref r = h.items[0]\n"
            "    h.bump()\n"
            "    _ = r\n"
        ),
    )
    assert_equal(_count_severity(ref_self_res, Severity.ERROR), 1)


def test_c3_fix1_diag_dedup_notes() raises:
    var eng = DiagnosticEngine()
    var sp = TextSpan(String("x.mojo"), UInt32(0), UInt32(4), UInt32(163), UInt32(20))
    var n_inner = List[DiagNote]()
    n_inner.append(DiagNote(String("note inner"), TextSpan(String("x.mojo"), UInt32(0), UInt32(4), UInt32(161), UInt32(13))))
    var n_outer = List[DiagNote]()
    n_outer.append(DiagNote(String("note outer"), TextSpan(String("x.mojo"), UInt32(0), UInt32(4), UInt32(159), UInt32(9))))
    # Interleaved: noted (L161), note-less duplicate, noted (L159).
    _ = eng.emit_warning(String("W_ANY_ORIGIN_CAPTURE"), String("dup"), sp, n_inner)
    _ = eng.emit_warning(String("W_ANY_ORIGIN_CAPTURE"), String("dup"), sp)
    _ = eng.emit_warning(String("W_ANY_ORIGIN_CAPTURE"), String("dup"), sp, n_outer)
    var ordered = eng.ordered_deduplicated()
    assert_equal(len(ordered), 2)
    assert_equal(Int(ordered[0].notes[0].span.line), 159)
    assert_equal(Int(ordered[1].notes[0].span.line), 161)


def test_c3_fix1_generic_kwargs_and_self_origin() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c3_fix1_b1.mojo"),
        String(
            "struct View[o: ImmOrigin](ImplicitlyCopyable):\n"
            "    var ptr: Pointer[Int, Self.o]\n"
            "    def __init__(out self, ref[Self.o] x: Int):\n"
            "        self.ptr = Pointer(to=x)\n"
            "\n"
            "def take_two[T: ImplicitlyCopyable, U: ImplicitlyCopyable](a: T, b: U) -> T:\n"
            "    return a\n"
            "\n"
            "def ok_kw_reordered() -> Int:\n"
            "    return take_two(b='hello', a=42)\n"
            "\n"
            "def ok_kw_view[o1: ImmOrigin, o2: ImmOrigin](v1: View[o1], v2: View[o2]) -> View[o1]:\n"
            "    return take_two(b=v2, a=v1)\n"
            "\n"
            "def bad_kw_view[o1: ImmOrigin, o2: ImmOrigin](v1: View[o1], v2: View[o2]) -> View[o2]:\n"
            "    return take_two(b=v2, a=v1)\n"
            "\n"
            "def ok_out_param[T: ImplicitlyCopyable](out res: T, val: T):\n"
            "    res = val\n"
            "\n"
            "def call_out_kw() -> Int:\n"
            "    return ok_out_param(val=42)\n"
            "\n"
            "trait MultiAssoc:\n"
            "    comptime Assoc[m: Bool, //, o: Origin[mut=m]]: AnyType\n"
            "    def take_other[o1: ImmOrigin, o2: ImmOrigin](ref[o2] self, ref[o1] other: Int) -> Self.Assoc[o1]: ...\n"
            "    def get_other[o: ImmOrigin](read self, ref[o] other: Int) -> Self.Assoc[o]: ...\n"
            "\n"
            "# Both valid Mojo matching `other`'s origin (`o2` and `o`); 0 errors via safe bailout (no callee param leak).\n"
            "def ok_non_self_orig[o1: ImmOrigin, o2: ImmOrigin, T: MultiAssoc](ref[o1] s: T, ref[o2] other: Int) -> T.Assoc[o2]:\n"
            "    return s.take_other(other)\n"
            "\n"
            "def ok_read_self_orig[o: ImmOrigin, o2: ImmOrigin, T: MultiAssoc](ref[o2] s: T, ref[o] other: Int) -> T.Assoc[o]:\n"
            "    return s.get_other(other)\n"
            "\n"
            "def bad_pos_mismatch[o1: ImmOrigin, o2: ImmOrigin](v1: View[o1], v2: View[o2]) -> View[o2]:\n"
            "    return take_two(v1, v2)\n"
        ),
    )
    assert_equal(_count_severity(res, Severity.ERROR), 2)
    assert_true(
        _has_diag_substr(
            res,
            String("E_IMPLICIT_CONVERT"),
            String("'View[o1]' value to 'View[o2]'"),
        )
    )


def test_c3_fix1_local_ref_origin_aliases() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c3_fix1_b2.mojo"),
        String(
            "struct View[o: ImmOrigin](ImplicitlyCopyable):\n"
            "    var ptr: Pointer[Int, Self.o]\n"
            "    def __init__(out self, ref[Self.o] x: Int):\n"
            "        self.ptr = Pointer(to=x)\n"
            "\n"
            "struct Holder:\n"
            "    var val: Int\n"
            "\n"
            "def ok_alias():\n"
            "    var x = 1\n"
            "    ref rx = x\n"
            "    var v1: View[origin_of(rx)] = View(x)\n"
            "    var v2: View[origin_of(x)] = View(rx)\n"
            "    _ = v1\n"
            "    _ = v2\n"
            "\n"
            "def ok_alias_param[a: ImmOrigin](ref[a] x: Int) -> View[a]:\n"
            "    ref rx = x\n"
            "    return View(rx)\n"
            "\n"
            "def ok_non_plain_ref(h: Holder):\n"
            "    ref r = h.val\n"
            "    var v: View[origin_of(r)] = View(h.val)\n"
            "    _ = v\n"
            "\n"
            "def bad_distinct_vars():\n"
            "    var x = 1\n"
            "    var y = 2\n"
            "    var v: View[origin_of(x)] = View(y)\n"
            "    _ = v\n"
        ),
    )
    assert_equal(_count_severity(res, Severity.ERROR), 1)
    assert_true(
        _has_diag_substr(
            res,
            String("E_IMPLICIT_CONVERT"),
            String("'View[origin_of(y)]' value to 'View[origin_of(x)]'"),
        )
    )


def test_c3_fix2_no_callee_param_leak() raises:
    var engine = _make_engine()
    # 1. Valid flipped MultiAssoc return origins (a11_worker_test_flipped) -> 0 errors (safe bailout, no callee `o1`/`o` leak).
    var r_flip = _check_text(
        engine,
        String("/mem/c3_fix2_flip.mojo"),
        String(
            "trait MultiAssoc:\n"
            "    comptime Assoc[m: Bool, //, o: Origin[mut=m]]: AnyType\n"
            "    def take_other[o1: ImmOrigin, o2: ImmOrigin](ref[o2] self, ref[o1] other: Int) -> Self.Assoc[o1]: ...\n"
            "    def get_other[o: ImmOrigin](read self, ref[o] other: Int) -> Self.Assoc[o]: ...\n"
            "\n"
            "def actually_valid_non_self[o1: ImmOrigin, o2: ImmOrigin, T: MultiAssoc](ref[o1] s: T, ref[o2] other: Int) -> T.Assoc[o2]:\n"
            "    return s.take_other(other)\n"
            "\n"
            "def actually_valid_read_self[o: ImmOrigin, o2: ImmOrigin, T: MultiAssoc](ref[o] s: T, ref[o2] other: Int) -> T.Assoc[o2]:\n"
            "    return s.get_other(other)\n"
        ),
    )
    assert_equal(_count_severity(r_flip, Severity.ERROR), 0)

    # 2. Colliding ref[x2] self and read self params (a3_self_origin & a9_read_collide).
    var r_src = _check_text(
        engine,
        String("/mem/c3_fix2_src.mojo"),
        String(
            "trait Source:\n"
            "    comptime Cursor[is_mut: Bool, //, src_orig: Origin[mut=is_mut]]: AnyType\n"
            "    def make_cursor[c_orig: ImmOrigin](ref[c_orig] self) -> Self.Cursor[c_orig]: ...\n"
            "    def make_colliding[x1: ImmOrigin, x2: ImmOrigin](ref[x2] self, ref[x1] elem: Int) -> Self.Cursor[x1]: ...\n"
            "    def read_other_cursor[p_other: ImmOrigin](read self, ref[p_other] elem: Int) -> Self.Cursor[p_other]: ...\n"
            "\n"
            "def ok_self_orig[u: ImmOrigin, C: Source](ref[u] container: C) -> C.Cursor[u]:\n"
            "    return container.make_cursor()\n"
            "\n"
            "def bad_self_orig[u: ImmOrigin, v: ImmOrigin, C: Source](ref[u] container: C) -> C.Cursor[v]:\n"
            "    return container.make_cursor()\n"
            "\n"
            "# Invalid Mojo (returns `elem`'s origin `x2`, not `x1`); 0 errors due to safe indeterminate bailout (no callee `x1` leak).\n"
            "def bad_colliding[x1: ImmOrigin, x2: ImmOrigin, C: Source](ref[x1] container: C, ref[x2] elem: Int) -> C.Cursor[x1]:\n"
            "    return container.make_colliding(elem)\n"
            "\n"
            "def ok_colliding_var[x1: ImmOrigin, x2: ImmOrigin, C: Source](ref[x1] container: C, ref[x2] elem: Int) -> C.Cursor[x2]:\n"
            "    return container.make_colliding(elem)\n"
            "\n"
            "def ok_read_colliding[p_other: ImmOrigin, q_self: ImmOrigin, C: Source](ref[p_other] container: C, ref[q_self] elem: Int) -> C.Cursor[q_self]:\n"
            "    return container.read_other_cursor(elem)\n"
            "\n"
            "# Invalid Mojo (returns `elem`'s origin `q_self`, not `p_other`); 0 errors due to safe indeterminate bailout (no callee `p_other` leak).\n"
            "def bad_read_colliding[p_other: ImmOrigin, q_self: ImmOrigin, C: Source](ref[p_other] container: C, ref[q_self] elem: Int) -> C.Cursor[p_other]:\n"
            "    return container.read_other_cursor(elem)\n"
        ),
    )
    # Only `bad_self_orig` (self-origin substitution `u` -> `v`) errors; non-self origin params bail out safely without leaking.
    assert_equal(_count_severity(r_src, Severity.ERROR), 1)
    assert_true(
        _has_diag_substr(
            r_src,
            String("E_IMPLICIT_CONVERT"),
            String("'C.Cursor[u]' value to 'C.Cursor[v]'"),
        )
    )

    # 3. Compound origin_of(p_other), origin_of(other), trait-level param, and Self.o (a7_more_checks).
    var r_nested = _check_text(
        engine,
        String("/mem/c3_fix2_nested.mojo"),
        String(
            "trait NestedTrait[tp: ImmOrigin]:\n"
            "    comptime Assoc[m: Bool, //, o: Origin[mut=m]]: AnyType\n"
            "    def take_nested[p_other: ImmOrigin, p_self: ImmOrigin](ref[p_self] self, ref[p_other] elem: Int) -> Self.Assoc[origin_of(p_other)]: ...\n"
            "    def take_arg_name(read self, ref elem: Int) -> Self.Assoc[origin_of(elem)]: ...\n"
            "    def take_trait_param(read self) -> Self.Assoc[tp]: ...\n"
            "    def take_self_attr(read self) -> Self.Assoc[Self.tp]: ...\n"
            "\n"
            "# Bailout-resilience probes (`origin_of(p_other)` is non-standard; `NestedTrait` leaves `tp` unbound).\n"
            "# Both yield 0 errors via safe indeterminate bailout (no `origin_of(p_other)` callee leak).\n"
            "def nested_caller[p_other: ImmOrigin, p_self: ImmOrigin, T: NestedTrait](ref[p_other] container: T, ref[p_self] elem: Int) -> T.Assoc[p_other]:\n"
            "    return container.take_nested(elem)\n"
            "\n"
            "def nested_caller_ok[p_other: ImmOrigin, p_self: ImmOrigin, T: NestedTrait](ref[p_other] container: T, ref[p_self] elem: Int) -> T.Assoc[p_self]:\n"
            "    return container.take_nested(elem)\n"
            "\n"
            "# Valid return origin `T.Assoc[b]` matching `elem`'s origin `b`; 0 errors via safe bailout (no `origin_of(elem)` leak).\n"
            "def arg_name_ok[a: ImmOrigin, b: ImmOrigin, T: NestedTrait](ref[a] container: T, ref[b] elem: Int) -> T.Assoc[b]:\n"
            "    return container.take_arg_name(elem)\n"
            "\n"
            "# Valid Mojo (`T: NestedTrait[tp]` returns `T.Assoc[tp]`, not `caller_o`); 0 errors via safe bailout (no `tp`/`Self.tp` leak).\n"
            "def trait_param_ok[tp: ImmOrigin, caller_o: ImmOrigin, T: NestedTrait[tp]](ref[caller_o] container: T) -> T.Assoc[tp]:\n"
            "    return container.take_trait_param()\n"
            "\n"
            "def self_attr_ok[tp: ImmOrigin, caller_o: ImmOrigin, T: NestedTrait[tp]](ref[caller_o] container: T) -> T.Assoc[tp]:\n"
            "    return container.take_self_attr()\n"
        ),
    )
    assert_equal(_count_severity(r_nested, Severity.ERROR), 0)


def main() raises:
    var filter = String("")
    var args = argv()
    if len(args) > 1:
        filter = String(args[1])
    var runner = TestRunner("life_c3", filter)
    runner.run(
        "resolve_contract_origins_separates_storage_and_origin",
        test_resolve_contract_origins_separates_storage_and_origin,
    )
    runner.run(
        "accesses_no_return_type_and_discards_and_pointee",
        test_accesses_no_return_type_and_discards_and_pointee,
    )
    runner.run(
        "any_origin_capture_warnings_and_opt_out",
        test_any_origin_capture_warnings_and_opt_out,
    )
    runner.run(
        "generic_identity_and_origin_subtyping",
        test_generic_identity_and_origin_subtyping,
    )
    runner.run(
        "origin_param_spellings_alias_and_mismatch",
        test_origin_param_spellings_alias_and_mismatch,
    )
    runner.run("c2_followups", test_c2_followups)
    runner.run("c3_fix1_diag_dedup_notes", test_c3_fix1_diag_dedup_notes)
    runner.run(
        "c3_fix1_generic_kwargs_and_self_origin",
        test_c3_fix1_generic_kwargs_and_self_origin,
    )
    runner.run(
        "c3_fix1_local_ref_origin_aliases",
        test_c3_fix1_local_ref_origin_aliases,
    )
    runner.run(
        "c3_fix2_no_callee_param_leak",
        test_c3_fix2_no_callee_param_leak,
    )
    runner.finish()
