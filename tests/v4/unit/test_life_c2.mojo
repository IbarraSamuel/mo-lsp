"""Focused unit tests for M3 C2 origins, exclusivity, interior refs, and Fix 1 regressions.

Tests end-to-end through `CheckerEngine` (using package-root imports):
1. `OriginTable` preservation through `BodyOriginArena.from_table` when base-frozen.
2. Subscript `INTERIOR` / `ORIGIN_ELEMENT` invalidation vs valid `len(xs)` and chained subscripts.
3. Storage-vs-embedded exclusivity matrix (`nested_read_only`, `nested_read_none`,
   `ByRefResult` for `Movable where False`, and `*` variadic unpack).
4. `ref` alias sibling move (valid) vs moved-target use (`E_USE_UNINIT`).
5. Reused local variable name non-collision (`var grp` vs later `ref grp`).
6. `self.<field>^.<deinit>()` destroying only the field, not whole `self`.
7. Unresolved local constructor with `Pointer(to=self)` + `UInt32` `READ` arg (`ImmReg`, 0 errors)
   vs `ref Int` arg (still reports conflict).
"""

from std.collections import List
from std.sys import argv

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import FileId, SymId
from mo_v4.core_ir import OriginKind, OriginMutability, OriginRecord, OriginTable
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.lifetimes import BodyOriginArena


def _make_engine() raises -> CheckerEngine:
    var cfg = CheckerConfig()
    return CheckerEngine(cfg^)


def _check_text(
    mut engine: CheckerEngine, path: String, source: String
) -> FileDiagnostics:
    var fid = engine.file_id_for_path(path)
    return engine.check_single_file_text(fid, source, UInt64(1), path)


def _has_diag_code(res: FileDiagnostics, code: String) -> Bool:
    for i in range(len(res.diags.records)):
        if res.diags.records[i].code == code:
            return True
    return False


def _format_diags(res: FileDiagnostics) -> String:
    var out = String("")
    for i in range(len(res.diags.records)):
        if i > 0:
            out += "; "
        out += String(
            res.diags.records[i].span.line,
            ":",
            res.diags.records[i].span.col,
            " [",
            res.diags.records[i].code,
            "] ",
            res.diags.records[i].message,
        )
    return out^


def test_origin_table_preserved_in_arena() raises:
    var tbl = OriginTable()
    tbl.freeze_base()
    var base_rec = OriginRecord()
    base_rec.kind = OriginKind.BINDING
    base_rec.mutability = OriginMutability.MUT
    base_rec.sym_id = UInt32(1)
    base_rec.member_start = UInt32(1)
    var base_o = tbl.intern_local(base_rec)
    var int_rec = OriginRecord()
    int_rec.kind = OriginKind.INTERIOR
    int_rec.mutability = OriginMutability.MUT
    int_rec.sym_id = UInt32(2)
    int_rec.parent = base_o
    var int_o = tbl.intern_local(int_rec)
    assert_true(base_o.is_valid())
    assert_true(int_o.is_valid())
    var arena = BodyOriginArena.from_table(tbl^)
    var rec_opt = arena.get(int_o)
    assert_true(Bool(rec_opt))
    assert_equal(rec_opt.value().kind, OriginKind.INTERIOR)
    assert_equal(rec_opt.value().parent, base_o)


def test_interior_invalidation_vs_valid_len_and_chained_subscript() raises:
    var engine = _make_engine()

    # Valid: read-only `len(xs)` does not invalidate `ref r = xs[0]`.
    var valid_res = _check_text(
        engine,
        String("/mem/c2_int_valid.mojo"),
        String(
            "def main():\n"
            "    var xs: List[Int] = [10, 20]\n"
            "    ref r = xs[0]\n"
            "    var n = len(xs)\n"
            "    _ = r + n\n"
            "    xs.append(30)\n"
        ),
    )
    assert_equal(valid_res.errors, 0, _format_diags(valid_res))

    # Invalid: mutating `xs.append(30)` invalidates `ref r = xs[0]`.
    var bad_res = _check_text(
        engine,
        String("/mem/c2_int_bad.mojo"),
        String(
            "def main():\n"
            "    var xs: List[Int] = [10, 20]\n"
            "    ref r = xs[0]\n"
            "    xs.append(30)\n"
            "    _ = r\n"
        ),
    )
    assert_true(
        _has_diag_code(bad_res, String("E_INTERIOR_INVALIDATED")),
        _format_diags(bad_res),
    )

    # Chained subscript invalidation on outer container mutation.
    var chain_res = _check_text(
        engine,
        String("/mem/c2_chain_bad.mojo"),
        String(
            "def main():\n"
            "    var grid: List[List[Int]] = []\n"
            "    ref cell = grid[0][1]\n"
            "    grid.append([])\n"
            "    _ = cell\n"
        ),
    )
    assert_true(
        _has_diag_code(chain_res, String("E_INTERIOR_INVALIDATED")),
        _format_diags(chain_res),
    )


def test_storage_vs_embedded_exclusivity_matrix() raises:
    var engine = _make_engine()

    # `@__unsafe_nested_origins_read_only`: embedded ptr downgraded to READ so
    # ptr + imm ref is allowed, ptr + mut value STILL conflicts, and top-level
    # mut+imm storage STILL conflicts.
    var ro_ok = _check_text(
        engine,
        String("/mem/c2_nested_ro_ok.mojo"),
        String(
            "@__unsafe_nested_origins_read_only\n"
            "def read_ptr_and_read_val[o: MutOrigin](p: Pointer[Int, o], v: Int):\n"
            "    pass\n"
            "def main():\n"
            "    var x = 1\n"
            "    read_ptr_and_read_val(Pointer(to=x), x)\n"
        ),
    )
    assert_equal(ro_ok.errors, 0, _format_diags(ro_ok))

    var ro_mut_bad = _check_text(
        engine,
        String("/mem/c2_nested_ro_mut_bad.mojo"),
        String(
            "@__unsafe_nested_origins_read_only\n"
            "def read_ptr_and_mut_val[o: MutOrigin](p: Pointer[Int, o], mut v: Int):\n"
            "    pass\n"
            "def main():\n"
            "    var x = 1\n"
            "    read_ptr_and_mut_val(Pointer(to=x), x)\n"
        ),
    )
    assert_true(
        _has_diag_code(ro_mut_bad, String("E_EXCLUSIVITY_CONFLICT")),
        _format_diags(ro_mut_bad),
    )

    var ro_storage_bad = _check_text(
        engine,
        String("/mem/c2_nested_ro_bad.mojo"),
        String(
            "@__unsafe_nested_origins_read_only\n"
            "def take_both(mut a: String, b: String):\n"
            "    pass\n"
            "def main():\n"
            "    var x = String('a')\n"
            "    take_both(x, x)\n"
        ),
    )
    assert_true(
        _has_diag_code(ro_storage_bad, String("E_EXCLUSIVITY_CONFLICT")),
        _format_diags(ro_storage_bad),
    )

    # `@__unsafe_nested_origins_read_none`: suppresses embedded conflict even with mut value.
    var rn_ok = _check_text(
        engine,
        String("/mem/c2_nested_rn_ok.mojo"),
        String(
            "@__unsafe_nested_origins_read_none\n"
            "def read_ptr_and_mut_val[o: MutOrigin](p: Pointer[Int, o], mut v: Int):\n"
            "    pass\n"
            "def main():\n"
            "    var x = 1\n"
            "    read_ptr_and_mut_val(Pointer(to=x), x)\n"
        ),
    )
    assert_equal(rn_ok.errors, 0, _format_diags(rn_ok))

    # `ByRefResult`: `value = Buf(value.view())` on `Movable where False` conflicts.
    var brr_res = _check_text(
        engine,
        String("/mem/c2_brr.mojo"),
        String(
            "struct Buf(Movable where False):\n"
            "    var data: List[Int]\n"
            "    def view(self) -> ref[self.data[0]] Int:\n"
            "        return self.data[0]\n"
            "    def __init__(out self, ref size: Int):\n"
            "        self.data = {}\n"
            "def test_brr():\n"
            "    var value: Buf\n"
            "    value = Buf(value.view())\n"
        ),
    )
    assert_true(
        _has_diag_code(brr_res, String("E_EXCLUSIVITY_CONFLICT")),
        _format_diags(brr_res),
    )
    var saw_result_msg = False
    for i in range(len(brr_res.diags.records)):
        if "constructed as a result" in brr_res.diags.records[i].message:
            saw_result_msg = True
            break
    assert_true(saw_result_msg, _format_diags(brr_res))

    # `*` variadic pack unpack conflict.
    var star_res = _check_text(
        engine,
        String("/mem/c2_star.mojo"),
        String(
            "def take_pack(mut *args: Int):\n"
            "    pass\n"
            "def main():\n"
            "    var x = 1\n"
            "    take_pack(x, x)\n"
        ),
    )
    assert_true(
        _has_diag_code(star_res, String("E_EXCLUSIVITY_CONFLICT")),
        _format_diags(star_res),
    )


def test_ref_alias_sibling_move_vs_moved_target_use() raises:
    var engine = _make_engine()

    var sibling_ok = _check_text(
        engine,
        String("/mem/c2_ref_sibling.mojo"),
        String(
            "struct Pair(Movable):\n"
            "    var p: String\n"
            "    var q: String\n"
            "    def __init__(out self, var p: String, var q: String):\n"
            "        self.p = p^\n"
            "        self.q = q^\n"
            "def consume(var s: String): pass\n"
            "def use(s: String): pass\n"
            "def main():\n"
            "    var o = Pair(String('p'), String('q'))\n"
            "    ref r = o.q\n"
            "    consume(o.p^)\n"
            "    use(r)\n"
            "    o.p = String('p2')\n"
        ),
    )
    assert_equal(sibling_ok.errors, 0, _format_diags(sibling_ok))

    var target_bad = _check_text(
        engine,
        String("/mem/c2_ref_moved.mojo"),
        String(
            "struct Pair(Movable):\n"
            "    var p: String\n"
            "    var q: String\n"
            "    def __init__(out self, var p: String, var q: String):\n"
            "        self.p = p^\n"
            "        self.q = q^\n"
            "def consume(var s: String): pass\n"
            "def use(s: String): pass\n"
            "def main():\n"
            "    var o = Pair(String('p'), String('q'))\n"
            "    ref r = o.q\n"
            "    consume(o.q^)\n"
            "    use(r)\n"
            "    o.q = String('q2')\n"
        ),
    )
    assert_true(
        _has_diag_code(target_bad, String("E_USE_AFTER_MOVE")),
        _format_diags(target_bad),
    )


def test_reused_local_name_no_interior_collision() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c2_reused_name.mojo"),
        String(
            "def build(cond: Bool):\n"
            "    var fn_groups: List[List[Int]] = []\n"
            "    if cond:\n"
            "        var grp = List[Int]()\n"
            "        grp.append(1)\n"
            "        fn_groups.append(grp^)\n"
            "    for gi in range(len(fn_groups)):\n"
            "        ref grp = fn_groups[gi]\n"
            "        _ = len(grp)\n"
        ),
    )
    assert_false(
        _has_diag_code(res, String("E_INTERIOR_INVALIDATED")),
        _format_diags(res),
    )
    assert_equal(res.errors, 0, _format_diags(res))


def test_field_deinit_does_not_destroy_whole_self() raises:
    var engine = _make_engine()
    var res = _check_text(
        engine,
        String("/mem/c2_field_deinit.mojo"),
        String(
            "struct Handle:\n"
            "    var id: Int\n"
            "    def __init__(out self, id: Int):\n"
            "        self.id = id\n"
            "    def close(deinit self):\n"
            "        pass\n"
            "struct Owner:\n"
            "    var _handle: Handle\n"
            "    var _flag: Bool\n"
            "    var _name: String\n"
            "    def __init__(out self, id: Int, flag: Bool, var name: String):\n"
            "        self._handle = Handle(id)\n"
            "        self._flag = flag\n"
            "        self._name = name^\n"
            "    def shutdown(deinit self):\n"
            "        self._handle^.close()\n"
            "        if self._flag:\n"
            "            _ = self._name\n"
        ),
    )
    assert_false(
        _has_diag_code(res, String("E_USE_AFTER_MOVE")),
        _format_diags(res),
    )
    assert_equal(res.errors, 0, _format_diags(res))


def test_local_ctor_pointer_and_trivial_read_arg_no_conflict() raises:
    var engine = _make_engine()

    # Passing `Pointer(to=self)` alongside a `UInt32` field taken by `read` (`ImmReg`)
    # must NOT report an exclusivity conflict.
    var ok_res = _check_text(
        engine,
        String("/mem/c2_ctor_imm_reg_ok.mojo"),
        String(
            "struct Stage[origin: MutOrigin]:\n"
            "    var ptr: Pointer[Pipe, Self.origin]\n"
            "    var idx: UInt32\n"
            "    def __init__(out self, ptr: Pointer[Pipe, Self.origin], idx: UInt32):\n"
            "        self.ptr = ptr\n"
            "        self.idx = idx\n"
            "struct Pipe:\n"
            "    var _stage_idx: UInt32\n"
            "    def __init__(out self):\n"
            "        self._stage_idx = 0\n"
            "    def acquire[o: MutOrigin, //](ref[o] self) -> Stage[o]:\n"
            "        return Stage(Pointer(to=self), self._stage_idx)\n"
        ),
    )
    assert_false(
        _has_diag_code(ok_res, String("E_EXCLUSIVITY_CONFLICT")),
        _format_diags(ok_res),
    )

    # Contrast: if the `UInt32` param IS taken by `ref`, it IS addressable and MUST conflict.
    var bad_res = _check_text(
        engine,
        String("/mem/c2_ctor_ref_bad.mojo"),
        String(
            "struct Stage[origin: MutOrigin]:\n"
            "    var ptr: Pointer[Pipe, Self.origin]\n"
            "    var idx: UInt32\n"
            "    def __init__(out self, ptr: Pointer[Pipe, Self.origin], ref idx: UInt32):\n"
            "        self.ptr = ptr\n"
            "        self.idx = idx\n"
            "struct Pipe:\n"
            "    var _stage_idx: UInt32\n"
            "    def __init__(out self):\n"
            "        self._stage_idx = 0\n"
            "    def acquire[o: MutOrigin, //](ref[o] self) -> Stage[o]:\n"
            "        return Stage(Pointer(to=self), self._stage_idx)\n"
        ),
    )
    assert_true(
        _has_diag_code(bad_res, String("E_EXCLUSIVITY_CONFLICT")),
        _format_diags(bad_res),
    )


def test_accesses_none_custom_origin_and_tuple_ptr() raises:
    var engine = _make_engine()
    var ok_res = _check_text(
        engine,
        String("/mem/c2_b1_tuple_ptr_ok.mojo"),
        String(
            "def f[o: MutOrigin](p: Pointer[Tuple[Int, Int], o], mut x: Tuple[Int, Int]) __accesses(none o):\n"
            "    pass\n"
            "def g[o: MutOrigin](p: Pointer[Int, o], mut x: Int) __accesses(none o):\n"
            "    pass\n"
            "def main():\n"
            "    var t = (1, 2)\n"
            "    f(Pointer(to=t), t)\n"
            "    var x = 1\n"
            "    var p = Pointer(to=x)\n"
            "    g(p, x)\n"
        ),
    )
    assert_equal(ok_res.errors, 0, _format_diags(ok_res))

    var two_ok_res = _check_text(
        engine,
        String("/mem/c2_b1_two_params_ok.mojo"),
        String(
            "def f[o1: MutOrigin, o2: MutOrigin](p1: Pointer[Int, o1], p2: Pointer[Int, o2], mut x: Int) __accesses(none o1):\n"
            "    pass\n"
            "def main():\n"
            "    var x = 1\n"
            "    var y = 2\n"
            "    f(Pointer(to=x), Pointer(to=y), x)\n"
        ),
    )
    assert_equal(two_ok_res.errors, 0, _format_diags(two_ok_res))

    var bad_res = _check_text(
        engine,
        String("/mem/c2_b1_no_accesses_bad.mojo"),
        String(
            "def f[origin: MutOrigin](p: Pointer[String, origin], x: String):\n"
            "    pass\n"
            "def main():\n"
            "    var x = String('a')\n"
            "    f(Pointer(to=x), x)\n"
        ),
    )
    assert_true(
        _has_diag_code(bad_res, String("E_EXCLUSIVITY_CONFLICT")),
        _format_diags(bad_res),
    )


def test_scoped_ref_alias_no_collision() raises:
    var engine = _make_engine()
    # Reused `var r` after conditional `ref r = o.q` (`p54`).
    var p54_res = _check_text(
        engine,
        String("/mem/c2_b2_p54.mojo"),
        String(
            "struct Pair(Movable):\n"
            "    var p: String\n"
            "    var q: String\n"
            "    def __init__(out self, var p: String, var q: String):\n"
            "        self.p = p^\n"
            "        self.q = q^\n"
            "def consume(var s: String): pass\n"
            "def use(s: String): pass\n"
            "def f(c: Bool):\n"
            "    var o = Pair(String('p'), String('q'))\n"
            "    if c:\n"
            "        ref r = o.q\n"
            "        consume(o.q^)\n"
            "        o.q = String('q2')\n"
            "    var r = String('fresh')\n"
            "    consume(o.q^)\n"
            "    use(r)\n"
            "    o.q = String('q3')\n"
        ),
    )
    assert_equal(p54_res.errors, 0, _format_diags(p54_res))

    # Conditional `if/else` `ref r` pointing to different fields (`p53`).
    var p53_res = _check_text(
        engine,
        String("/mem/c2_b2_p53.mojo"),
        String(
            "struct Pair(Movable):\n"
            "    var p: String\n"
            "    var q: String\n"
            "    def __init__(out self, var p: String, var q: String):\n"
            "        self.p = p^\n"
            "        self.q = q^\n"
            "def consume(var s: String): pass\n"
            "def use(s: String): pass\n"
            "def f(c: Bool):\n"
            "    var o = Pair(String('p'), String('q'))\n"
            "    if c:\n"
            "        ref r = o.p\n"
            "        consume(o.q^)\n"
            "        use(r)\n"
            "        o.q = String('q2')\n"
            "    else:\n"
            "        ref r = o.q\n"
            "        use(r)\n"
        ),
    )
    assert_equal(p53_res.errors, 0, _format_diags(p53_res))

    # Outer `var r` shadowed by inner `ref r = o.q` (`p52`).
    var p52_res = _check_text(
        engine,
        String("/mem/c2_b2_p52.mojo"),
        String(
            "struct Pair(Movable):\n"
            "    var p: String\n"
            "    var q: String\n"
            "    def __init__(out self, var p: String, var q: String):\n"
            "        self.p = p^\n"
            "        self.q = q^\n"
            "def consume(var s: String): pass\n"
            "def use(s: String): pass\n"
            "def f(c: Bool):\n"
            "    var o = Pair(String('p'), String('q'))\n"
            "    var r = String('fresh')\n"
            "    if c:\n"
            "        ref r = o.q\n"
            "        consume(o.q^)\n"
            "        o.q = String('q2')\n"
            "    consume(o.q^)\n"
            "    use(r)\n"
            "    o.q = String('q3')\n"
        ),
    )
    assert_equal(p52_res.errors, 0, _format_diags(p52_res))


def test_local_struct_mut_self_invalidates_interior_ref() raises:
    var engine = _make_engine()
    var res_a = _check_text(
        engine,
        String("/mem/c2_b3_p57a.mojo"),
        String(
            "struct Box:\n"
            "    var xs: List[Int]\n"
            "    def __init__(out self):\n"
            "        self.xs = [1, 2]\n"
            "    def reset(mut self):\n"
            "        self.xs.append(3)\n"
            "def main():\n"
            "    var b = Box()\n"
            "    ref r = b.xs[0]\n"
            "    b.reset()\n"
            "    _ = r\n"
        ),
    )
    assert_true(
        _has_diag_code(res_a, String("E_INTERIOR_INVALIDATED")),
        _format_diags(res_a),
    )

    var res_b = _check_text(
        engine,
        String("/mem/c2_b3_p57b.mojo"),
        String(
            "struct Box:\n"
            "    var xs: List[Int]\n"
            "    def __init__(out self):\n"
            "        self.xs = [1, 2]\n"
            "    def reset(out res: Int, mut self):\n"
            "        self.xs.append(3)\n"
            "        res = 0\n"
            "def main():\n"
            "    var b = Box()\n"
            "    ref r = b.xs[0]\n"
            "    var z = b.reset()\n"
            "    _ = r + z\n"
        ),
    )
    assert_true(
        _has_diag_code(res_b, String("E_INTERIOR_INVALIDATED")),
        _format_diags(res_b),
    )


def main() raises:
    var filter = String("")
    var args = argv()
    if len(args) > 1:
        filter = String(args[1])
    var runner = TestRunner("life_c2", filter)
    runner.run("origin_table_preserved_in_arena", test_origin_table_preserved_in_arena)
    runner.run(
        "interior_invalidation_vs_valid_len_and_chained_subscript",
        test_interior_invalidation_vs_valid_len_and_chained_subscript,
    )
    runner.run(
        "storage_vs_embedded_exclusivity_matrix",
        test_storage_vs_embedded_exclusivity_matrix,
    )
    runner.run(
        "ref_alias_sibling_move_vs_moved_target_use",
        test_ref_alias_sibling_move_vs_moved_target_use,
    )
    runner.run(
        "reused_local_name_no_interior_collision",
        test_reused_local_name_no_interior_collision,
    )
    runner.run(
        "field_deinit_does_not_destroy_whole_self",
        test_field_deinit_does_not_destroy_whole_self,
    )
    runner.run(
        "local_ctor_pointer_and_trivial_read_arg_no_conflict",
        test_local_ctor_pointer_and_trivial_read_arg_no_conflict,
    )
    runner.run(
        "accesses_none_custom_origin_and_tuple_ptr",
        test_accesses_none_custom_origin_and_tuple_ptr,
    )
    runner.run(
        "scoped_ref_alias_no_collision",
        test_scoped_ref_alias_no_collision,
    )
    runner.run(
        "local_struct_mut_self_invalidates_interior_ref",
        test_local_struct_mut_self_invalidates_interior_ref,
    )
    runner.finish()
