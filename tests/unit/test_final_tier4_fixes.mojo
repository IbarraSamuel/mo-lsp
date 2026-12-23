"""Permanent unit regression suite for Stage 4 FINAL Step 1.4 Tier 4 Wave T4-A.

Covers:
- B17: `reflect[T].field["name"]` symbolic `aux_expr` preservation & evaluation
       (both valid field lookup and `reflect-missing-field` naming `'nonexistent'`),
       plus parametric member aliases on specialized structs.
- B18: Generic `comptime` value aliases (`F[...]`, `Sync[...]`), `//` infer-only
       function-type parameter inference (`Func: def(In) thin -> Out`, preserving
       `is_async`), and binary operator `|`/`&` `where-violated` vs method call
       `unsatisfied-where`.
- B19a: Lazy target-only body checking (external `SourcePackage` bodies are not
        eagerly checked, while sibling standalone `SourceModule` files ARE
        checked per `T2-F14-10`), plus Phase-2 member-alias/method shadowing of
        struct params and nested `fn_type` parameter scoping.
- B19b: Strict variadic-types (`*Ts: Trait`) vs variadic-vals (`*xs: T`)
        disambiguation and rejection of mismatched kinds.
- B19c/d: Leading `//` `mut: Bool` inference from `Origin[mut=mut]`, 1-field
          `Bool` `struct_val` `where` discharge, keyword-only `value`
          `__setitem__` `where-violated`, and `*pack` star-unpacking into
          variadic aliases.
- B20.5/B19e: `AnyOrigin[mut=True]` / `MutAnyOrigin` -> `OriginMutability.mut()`,
              strict rejection of unproven parametric `Origin` (`ref[_]`) passed
              to `MutOrigin` with `type-mismatch` mentioning `'MutOrigin'`, and
              `MutPointer[Float32, _]` wildcard hole lowering under 2+ explicit
              function params.
- B19f: `tuple.mojo`-style stdlib patterns — parametric `lambda [i: Int]`
        preserving `Self`, trait method `Self` substitution on `Self.Ts[i]`,
        and `Tuple` / `rebind` resolution.
"""

from std.collections import List
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver


def _rm_rf_t4(path: String):
    try:
        if not isdir(path):
            try:
                remove(path)
            except:
                pass
            return
        var ents = listdir(path)
        for i in range(len(ents)):
            _rm_rf_t4(join(path, ents[i]))
        rmdir(path)
    except:
        pass


def _write_text_t4(path: String, text: String) raises:
    with open(path, "w") as f:
        f.write(text)


def _check_src(
    src: String,
    name: String = "t4_fix_test.mojo",
) -> Tuple[Int, Int, List[String], List[String]]:
    """Checks `src` via `CheckerDriver.check_files` and returns
    `(exit_code, error_count, codes, all_messages_and_notes)`."""
    var cfg = CheckerConfig()
    var paths: List[String] = [String("build/", name)]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    var texts = List[String]()
    for i in range(len(res.diag.records)):
        if res.diag.is_discarded[i]:
            continue
        codes.append(res.diag.records[i].code)
        texts.append(res.diag.records[i].message)
        for ni in range(len(res.diag.records[i].notes)):
            texts.append(res.diag.records[i].notes[ni].message)
    return (res.exit_code, res.error_count, codes^, texts^)


def _check_with_config(
    cfg: CheckerConfig,
    path: String,
    src: String,
) -> Tuple[Int, Int, List[String], List[String]]:
    var paths: List[String] = [path.copy()]
    var srcs: List[String] = [src.copy()]
    var res = CheckerDriver.check_files(cfg, paths^, srcs^)
    var codes = List[String]()
    var texts = List[String]()
    for i in range(len(res.diag.records)):
        if res.diag.is_discarded[i]:
            continue
        codes.append(res.diag.records[i].code)
        texts.append(res.diag.records[i].message)
        for ni in range(len(res.diag.records[i].notes)):
            texts.append(res.diag.records[i].notes[ni].message)
    return (res.exit_code, res.error_count, codes^, texts^)


def _has_code(codes: List[String], target: String) -> Bool:
    for i in range(len(codes)):
        if codes[i] == target:
            return True
    return False


def _has_substr(texts: List[String], needle: String) -> Bool:
    for i in range(len(texts)):
        if needle in texts[i]:
            return True
    return False


def test_b17_reflect_field_and_parametric_member_alias() raises:
    # Positive: valid reflect[T].field["x"] + parametric member alias on specialized struct
    var pos_src = String(
        "from std.reflection import reflect\n\n"
        "struct Pair:\n"
        "    var x: Int\n"
        "    var y: Float64\n\n"
        "@fieldwise_init\n"
        "struct Wrap[A: Copyable & Deinitable, B: Copyable & Deinitable]:\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n\n"
        "struct Outer[T: Copyable & Deinitable]:\n"
        "    comptime Rewrap[U: Copyable & Deinitable] = Wrap[Self.T, U]\n\n"
        "def ok() -> Int:\n"
        '    comptime fx = reflect[Pair].field["x"]\n'
        '    comptime fy = reflect[Pair].field["y"]\n'
        "    var vx: fx.T = 42\n"
        "    var vy: fy.T = 3.14\n"
        '    _ = reflect[Pair].field["x"].name()\n'
        "    _ = vy\n"
        "    var w = Outer[Int].Rewrap[String](vx, String('hi'))\n"
        "    return w.a\n"
    )
    var r_pos = _check_src(pos_src, "t4_b17_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: missing field emits `reflect-missing-field` naming `'nonexistent'`
    var neg_src = String(
        "from std.reflection import reflect\n\n"
        "struct Pair:\n"
        "    var x: Int\n\n"
        "def bad():\n"
        '    _ = reflect[Pair].field["nonexistent"].name()\n'
    )
    var r_neg = _check_src(neg_src, "t4_b17_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "reflect-missing-field"))
    assert_true(_has_substr(r_neg[3], "nonexistent"))


def test_b18_generic_value_aliases_fn_param_inf_and_pipe_where() raises:
    # Positive: generic comptime value alias F[...], // fn-param inference from
    # specialized add_k[1], and valid `|` pipe composition
    var pos_src = String(
        "struct Step[In: Copyable, Out: Copyable](ImplicitlyCopyable):\n"
        "    def __init__(out self): pass\n"
        "    def __or__[OtherIn: Copyable, NextOut: Copyable](\n"
        "        self, other: Step[OtherIn, NextOut]\n"
        "    ) -> Step[Self.In, NextOut] where Self.Out == OtherIn:\n"
        "        return Step[Self.In, NextOut]()\n\n"
        "comptime F[\n"
        "    In: Copyable,\n"
        "    Out: Copyable,\n"
        "    //,\n"
        "    Func: def(In) thin -> Out,\n"
        "] = Step[In, Out]()\n\n"
        "def add_k[k: Int](x: Int) -> Int:\n"
        "    return x + k\n\n"
        "def to_f64(x: Int) -> Float64:\n"
        "    return Float64(x)\n\n"
        "def ok():\n"
        "    comptime s1 = F[add_k[1]]\n"
        "    comptime s2 = F[to_f64]\n"
        "    comptime pipe = s1 | s2\n"
        "    var p: Step[Int, Float64] = pipe\n"
        "    _ = p\n"
    )
    var r_pos = _check_src(pos_src, "t4_b18_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: mismatched `|` operator where clause emits `where-violated`,
    # whereas direct method call emits `unsatisfied-where`
    var neg_pipe_src = String(
        "struct Stage[In: Copyable, Out: Copyable]:\n"
        "    def __init__(out self): pass\n"
        "    def __or__[OtherIn: Copyable, NextOut: Copyable](\n"
        "        self, other: Stage[OtherIn, NextOut]\n"
        "    ) -> Stage[Self.In, NextOut] where Self.Out == OtherIn:\n"
        "        return Stage[Self.In, NextOut]()\n\n"
        "def bad():\n"
        "    var a = Stage[Int, Float64]()\n"
        "    var b = Stage[String, Int]()\n"
        "    _ = a | b\n"
    )
    var r_neg_pipe = _check_src(neg_pipe_src, "t4_b18_neg_pipe.mojo")
    assert_true(r_neg_pipe[0] != 0)
    assert_true(_has_code(r_neg_pipe[2], "where-violated"))

    var neg_meth_src = String(
        "struct Stage[In: Copyable, Out: Copyable]:\n"
        "    def __init__(out self): pass\n"
        "    def chain[OtherIn: Copyable, NextOut: Copyable](\n"
        "        self, other: Stage[OtherIn, NextOut]\n"
        "    ) -> Stage[Self.In, NextOut] where Self.Out == OtherIn:\n"
        "        return Stage[Self.In, NextOut]()\n\n"
        "def bad():\n"
        "    var a = Stage[Int, Float64]()\n"
        "    var b = Stage[String, Int]()\n"
        "    _ = a.chain(b)\n"
    )
    var r_neg_meth = _check_src(neg_meth_src, "t4_b18_neg_meth.mojo")
    assert_true(r_neg_meth[0] != 0)
    assert_true(_has_code(r_neg_meth[2], "unsatisfied-where"))


def test_b19a_lazy_package_bodies_sibling_module_and_phase2_scoping() raises:
    # 1. External SourcePackage unused body error is NOT eagerly checked
    var root_pkg = String("build/t4_b19a_pkg_ws")
    _rm_rf_t4(root_pkg)
    var ext_root = join(root_pkg, "ext_inc")
    var ext_pkg = join(ext_root, "mypkg")
    var app_dir = join(root_pkg, "app")
    makedirs(ext_pkg, exist_ok=True)
    makedirs(app_dir, exist_ok=True)
    _write_text_t4(
        join(ext_pkg, "__init__.mojo"), "from .good import good_fn\n"
    )
    _write_text_t4(
        join(ext_pkg, "good.mojo"),
        (
            "def good_fn(x: Int) -> Int:\n"
            "    return x + 1\n\n"
            "def unused_broken() -> Int:\n"
            '    return "not_an_int"\n'
        ),
    )
    var app_file = join(app_dir, "main.mojo")
    var app_src = String(
        "from mypkg import good_fn\n\n"
        "def main_ok() -> Int:\n"
        "    return good_fn(41)\n"
    )
    _write_text_t4(app_file, app_src)
    var cfg_pkg = CheckerConfig()
    cfg_pkg.include_roots.append(ext_root)
    var r_pkg = _check_with_config(cfg_pkg, app_file, app_src)
    _rm_rf_t4(root_pkg)
    assert_equal(r_pkg[0], 0)
    assert_equal(r_pkg[1], 0)

    # 2. Sibling standalone SourceModule in same directory IS checked (T2-F14-10)
    var root_sib = String("build/t4_b19a_sib_ws")
    _rm_rf_t4(root_sib)
    makedirs(root_sib, exist_ok=True)
    _write_text_t4(
        join(root_sib, "sib_helper.mojo"),
        'def helper() -> Int:\n    return "bad_return_type"\n',
    )
    var sib_main = join(root_sib, "sib_main.mojo")
    var sib_src = String(
        "from sib_helper import helper\n\n"
        "def run() -> Int:\n"
        "    return helper()\n"
    )
    _write_text_t4(sib_main, sib_src)
    var cfg_sib = CheckerConfig()
    cfg_sib.include_roots.append(root_sib)
    var r_sib = _check_with_config(cfg_sib, sib_main, sib_src)
    _rm_rf_t4(root_sib)
    assert_true(r_sib[0] != 0)
    assert_true(_has_code(r_sib[2], "type-mismatch"))

    # 3. Phase-2 scoping: member alias/method own param shadowing struct param
    # and nested fn_type param must NOT emit false errors; genuine unqualified
    # struct param MUST still emit `param-unqualified-struct`
    var shadow_pos = String(
        "struct Holder[T: Copyable]:\n"
        "    var v: Self.T\n"
        "    comptime Rebind[T: Copyable] = Holder[T]\n"
        "    def echo[T: Copyable](self, x: T) -> T:\n"
        "        return x\n\n"
        "def accept_nested[N: Int](\n"
        "    f: def[K: Int](x: SIMD[DType.float32, K]) -> Int\n"
        ") -> Int:\n"
        "    return N\n\n"
        "def ok(h: Holder[Int]) -> String:\n"
        "    var h2 = Holder[Int].Rebind[String](String('ok'))\n"
        "    return h.echo(h2.v)\n"
    )
    var r_sh_pos = _check_src(shadow_pos, "t4_b19a_shadow_pos.mojo")
    assert_equal(r_sh_pos[0], 0)
    assert_equal(r_sh_pos[1], 0)

    var unq_neg = String(
        "struct BadStruct[N: Int]:\n"
        "    def bad(self) -> Int:\n"
        "        return N\n"
    )
    var r_unq_neg = _check_src(unq_neg, "t4_b19a_unq_neg.mojo")
    assert_true(r_unq_neg[0] != 0)
    assert_true(_has_code(r_unq_neg[2], "param-unqualified-struct"))


def test_b19b_variadic_types_vs_variadic_vals() raises:
    # Positive: overloaded variadic types vs variadic vals disambiguates cleanly
    var pos_src = String(
        "def pick[*Ts: Copyable](*xs: *Ts) -> Int:\n"
        "    return 1\n\n"
        "def pick[*idxs: Int]() -> Int:\n"
        "    return 2\n\n"
        "def ok() -> Int:\n"
        "    var a = pick[4, 4]()\n"
        "    var b = pick[Int, Float64](1, 2.0)\n"
        "    return a + b\n"
    )
    var r_pos = _check_src(pos_src, "t4_b19b_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: integer values passed to variadic_types rejected
    var neg_val_for_type = String(
        "def only_types[*Ts: Copyable]() -> Int:\n"
        "    return 1\n\n"
        "def bad() -> Int:\n"
        "    return only_types[4, 4]()\n"
    )
    var r_n1 = _check_src(neg_val_for_type, "t4_b19b_neg1.mojo")
    assert_true(r_n1[0] != 0)

    # Negative 2: concrete types passed to variadic_vals rejected
    var neg_type_for_val = String(
        "def only_vals[*idxs: Int]() -> Int:\n"
        "    return 2\n\n"
        "def bad() -> Int:\n"
        "    return only_vals[Int, Float64]()\n"
    )
    var r_n2 = _check_src(neg_type_for_val, "t4_b19b_neg2.mojo")
    assert_true(r_n2[0] != 0)


def test_b19cd_leading_mut_inference_setitem_where_and_star_unpack() raises:
    # Positive: MutView infers mut=True -> __setitem__ passes; ImmView reads cleanly;
    # star-unpacking TypeList / _IntToComptimeInt preserves 2 elements
    var pos_src = String(
        "from std.utils.coord import ComptimeInt, CoordLike,"
        " _IntToComptimeInt\n\nstruct View[\n    mut: Bool,\n    //,\n    T:"
        " Copyable & Deinitable,\n    origin: Origin[mut=mut],\n]:\n    var"
        " ptr: Pointer[Self.T, Self.origin]\n    def __init__(out self, ptr:"
        " Pointer[Self.T, Self.origin]):\n        self.ptr = ptr\n    def"
        " __getitem__(self, i: Int) -> Self.T:\n        return"
        " self.ptr[].copy()\n    def __setitem__(self, i: Int, *, value:"
        " Self.T) where Self.mut:\n        _ = value\n\ncomptime MutView[T:"
        " Copyable & Deinitable, origin: MutOrigin] = View[T, origin]\ncomptime"
        " ImmView[T: Copyable & Deinitable, origin: ImmOrigin] = View[T,"
        " origin]\n\ncomptime CountCoords[*cs: CoordLike] = cs.length\n\ndef"
        " ok(mut x: Int):\n    var vm = MutView[Int,"
        " origin_of(x)](Pointer(to=x))\n    vm[0] = 7\n    var vi ="
        " ImmView[Int, origin_of(x)](Pointer(to=x))\n    _ = vi[0]\n   "
        " comptime I2C = _IntToComptimeInt[4, 4]\n    comptime assert"
        " CountCoords[*I2C] == 2\n"
    )
    var r_pos = _check_src(pos_src, "t4_b19cd_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: writing through ImmView emits exact `where-violated`
    var neg_src = String(
        "struct View[\n    mut: Bool,\n    //,\n    T: Copyable & Deinitable,\n"
        "    origin: Origin[mut=mut],\n]:\n    var ptr: Pointer[Self.T,"
        " Self.origin]\n    def __init__(out self, ptr: Pointer[Self.T,"
        " Self.origin]):\n        self.ptr = ptr\n    def __setitem__(self, i:"
        " Int, *, value: Self.T) where Self.mut:\n        _ = value\n\ncomptime"
        " ImmView[T: Copyable & Deinitable, origin: ImmOrigin] = View[T,"
        " origin]\n\ndef bad(mut x: Int):\n    var vi = ImmView[Int,"
        " origin_of(x)](Pointer(to=x))\n    vi[0] = 9\n"
    )
    var r_neg = _check_src(neg_src, "t4_b19cd_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "where-violated"))


def test_b20_5_b19e_mut_any_origin_parametric_origin_and_mut_ptr_wildcard() raises:
    # Positive: MutAnyOrigin / AnyOrigin[mut=True] satisfies MutOrigin, AND
    # MutPointer[Float32, _] with 2+ explicit fn params lowers cleanly without PIdx leak
    var pos_src = String(
        "def need_mut[o: MutOrigin](p: MutPointer[Int, o]):\n    p[] = 1\n\ndef"
        " h_mut2[a: Int, b: Int](c: MutPointer[Float32, _]):\n    c[] ="
        " Float32(a + b)\n\ndef ok(mut x: Int, mut f: Float32, p_any:"
        " MutPointer[Int, MutAnyOrigin]):\n    need_mut[MutAnyOrigin](p_any)\n "
        "   need_mut[origin_of(x)](Pointer(to=x))\n    var pf = Pointer(to=f)\n"
        "    h_mut2[1, 2](pf)\n"
    )
    var r_pos = _check_src(pos_src, "t4_b20_5_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative (B19e): parametric Origin from `ref[_]` passed to `MutOrigin`
    # MUST be rejected with `type-mismatch` mentioning `'MutOrigin'`
    var neg_src = String(
        "def bad(ref[_] buf: Int):\n"
        "    comptime o_par = origin_of(buf)\n"
        "    var p = MutPointer[Int, o_par](to=buf)\n"
        "    _ = p\n"
    )
    var r_neg = _check_src(neg_src, "t4_b19e_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "type-mismatch"))
    assert_true(_has_substr(r_neg[3], "MutOrigin"))


def test_b19f_tuple_stdlib_patterns_lambda_self_trait_self_and_rebind() raises:
    # Positive: parametric lambda [i: Int] preserves enclosing Self,
    # trait method Self substitution on concrete element, and Tuple + rebind
    var pos_src = String(
        "trait Scorable:\n"
        "    def score(self) -> Int: ...\n\n"
        "struct Item(Copyable, Scorable):\n"
        "    var n: Int\n"
        "    def __init__(out self, n: Int):\n"
        "        self.n = n\n"
        "    def score(self) -> Int:\n"
        "        return self.n\n\n"
        "struct Bag[N: Int]:\n"
        "    var base: Int\n"
        "    def __init__(out self, base: Int):\n"
        "        self.base = base\n"
        "    def check_lambda(self) -> Int:\n"
        "        def f[i: Int]() -> Int:\n"
        "            return i + Self.N\n"
        "        return f[3]() + self.base\n\n"
        "def ok[T: Scorable](x: T) -> Int:\n"
        "    var tup = Tuple[Int, String](10, String('ok'))\n"
        "    var b = Bag[5](tup[0])\n"
        "    return b.check_lambda() + x.score()\n\n"
        "def call_ok() -> Int:\n"
        "    return ok(Item(4))\n"
    )
    var r_pos = _check_src(pos_src, "t4_b19f_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: genuine type mismatch inside parametric lambda using Self
    var neg_src = String(
        "struct Bag[N: Int]:\n"
        "    def bad_lambda(self) -> Int:\n"
        "        def f[i: Int]() -> Int:\n"
        '            return "wrong"\n'
        "        return f[1]()\n"
    )
    var r_neg = _check_src(neg_src, "t4_b19f_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_r2_fix1_stringspan_and_span_wildcard_origin_inference() raises:
    # Positive: StringSpan[_], Span[UInt8, _] -> ImmOrigin; MutSpan[UInt8, _] -> MutOrigin
    var pos_src = String(
        "struct _Holder[origin: ImmOrigin](Movable):\n"
        "    var s: StringSpan[Self.origin]\n"
        "    def __init__(out self, s: StringSpan[Self.origin]):\n"
        "        self.s = s\n\n"
        "struct _SHolder[origin: ImmOrigin](Movable):\n"
        "    var s: Span[UInt8, Self.origin]\n"
        "    def __init__(out self, s: Span[UInt8, Self.origin]):\n"
        "        self.s = s\n\n"
        "struct _SMutHolder[origin: MutOrigin](Movable):\n"
        "    var s: MutSpan[UInt8, Self.origin]\n"
        "    def __init__(out self, s: MutSpan[UInt8, Self.origin]):\n"
        "        self.s = s\n\n"
        "def use_str(s: StringSpan[_]):\n"
        "    var h = _Holder(s)\n"
        "    _ = h\n\n"
        "def use_span(s: Span[UInt8, _]):\n"
        "    var h = _SHolder(s)\n"
        "    _ = h\n\n"
        "def use_mutspan(s: MutSpan[UInt8, _]):\n"
        "    var h = _SMutHolder(s)\n"
        "    _ = h\n\n"
        "def main():\n"
        '    use_str("hi")\n'
        "    var xs = List[UInt8]()\n"
        "    use_span(Span(xs))\n"
    )
    var r_pos = _check_src(pos_src, "t4_r2_fix1_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: Span[UInt8, _] / StringSpan[_] MUST NOT satisfy MutOrigin
    var neg_span_src = String(
        "struct _SMutHolder[origin: MutOrigin](Movable):\n"
        "    var s: Span[UInt8, Self.origin]\n"
        "    def __init__(out self, s: Span[UInt8, Self.origin]):\n"
        "        self.s = s\n\n"
        "def bad_span(s: Span[UInt8, _]):\n"
        "    var h = _SMutHolder(s)\n"
        "    _ = h\n"
    )
    var r_neg1 = _check_src(neg_span_src, "t4_r2_fix1_neg_span.mojo")
    assert_true(r_neg1[0] != 0)
    assert_true(_has_code(r_neg1[2], "type-mismatch"))

    var neg_str_src = String(
        "struct _StrMutHolder[origin: MutOrigin](Movable):\n"
        "    var s: StringSpan[Self.origin]\n"
        "    def __init__(out self, s: StringSpan[Self.origin]):\n"
        "        self.s = s\n\n"
        "def bad_str(s: StringSpan[_]):\n"
        "    var h = _StrMutHolder(s)\n"
        "    _ = h\n"
    )
    var r_neg2 = _check_src(neg_str_src, "t4_r2_fix1_neg_str.mojo")
    assert_true(r_neg2[0] != 0)
    assert_true(_has_code(r_neg2[2], "type-mismatch"))


def test_r2_fix2_fix3_std_gating_shadowed_origin_bool_and_len() raises:
    # Local `struct Bool` and `struct Origin` must not be confused with stdlib
    var shadow_src = String(
        "struct Bool(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
        "struct Origin(ImplicitlyCopyable):\n"
        "    var tag: Int\n"
        "    def __init__(out self, tag: Int):\n"
        "        self.tag = tag\n\n"
        "comptime MyFlag[n: Int]: Bool = Bool(n)\n\n"
        "def ok():\n"
        "    var b: Bool = MyFlag[1]\n"
        "    var o: Origin = Origin(7)\n"
        "    _ = b\n"
        "    _ = o\n"
    )
    var r_sh = _check_src(shadow_src, "t4_r2_fix23_shadow.mojo")
    assert_equal(r_sh[0], 0)
    assert_equal(r_sh[1], 0)

    # Local `def len(...)` shadow in `where` MUST be rejected as `where-inconclusive`
    var len_src = String(
        "def len(x: Int) -> Int:\n"
        "    return x\n\n"
        "struct S[n: Int]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def go(self) -> Int where Self.n == len(1):\n"
        "        return 1\n\n"
        "def main():\n"
        "    var s = S[1]()\n"
        "    _ = s.go()\n"
    )
    var r_len = _check_src(len_src, "t4_r2_fix23_len.mojo")
    assert_true(r_len[0] != 0)
    assert_true(_has_code(r_len[2], "where-inconclusive"))


def test_r2_fix4_ast_where_fallback_soundness() raises:
    # 1. Float Self.x == Self.y -> where-inconclusive
    var float_self = String(
        "struct Box[x: Float64, y: Float64]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def check(self) -> Int where Self.x == Self.y:\n"
        "        return 1\n\n"
        "def main():\n"
        "    var b = Box[1.5, 1.5]()\n"
        "    _ = b.check()\n"
    )
    var r1 = _check_src(float_self, "t4_r2_fix4_float_self.mojo")
    assert_true(r1[0] != 0)
    assert_true(_has_code(r1[2], "where-inconclusive"))

    # 2. Float via alias subscript EqCheck[x, y] -> where-inconclusive
    var float_alias = String(
        "comptime EqCheck[x: Float64, y: Float64] = x == y\n"
        "def check[x: Float64, y: Float64]() -> Int where EqCheck[x, y]:\n"
        "    return 1\n\n"
        "def main():\n"
        "    _ = check[1.5, 1.5]()\n"
    )
    var r2 = _check_src(float_alias, "t4_r2_fix4_float_alias.mojo")
    assert_true(r2[0] != 0)
    assert_true(_has_code(r2[2], "where-inconclusive"))

    # 3. Non-std user fn inside alias subscript PredAlias[n] -> where-inconclusive
    var user_fn_alias = String(
        "def my_pred(n: Int) -> Bool:\n"
        "    return n > 0\n"
        "comptime PredAlias[n: Int] = my_pred(n)\n"
        "def check[n: Int]() -> Int where PredAlias[n]:\n"
        "    return n\n\n"
        "def main():\n"
        "    _ = check[5]()\n"
    )
    var r3 = _check_src(user_fn_alias, "t4_r2_fix4_user_fn.mojo")
    assert_true(r3[0] != 0)
    assert_true(_has_code(r3[2], "where-inconclusive"))

    # 4. User struct Self.a == Self.b -> where-inconclusive
    var struct_self = String(
        "struct Tag(Equatable, ImplicitlyCopyable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self.v == other.v\n\n"
        "struct S[a: Tag, b: Tag]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def go(self) -> Int where Self.a == Self.b:\n"
        "        return 1\n\n"
        "def main():\n"
        "    var s = S[Tag(1), Tag(1)]()\n"
        "    _ = s.go()\n"
    )
    var r4 = _check_src(struct_self, "t4_r2_fix4_struct_self.mojo")
    assert_true(r4[0] != 0)
    assert_true(_has_code(r4[2], "where-inconclusive"))

    # 5. Same[type_of(x), Int]: valid f(1) passes, invalid f(String("hi")) fails
    var type_of_pos = String(
        "comptime Same[A: AnyType, B: AnyType] = A == B\n"
        "def f[T: AnyType](x: T) -> Int where Same[type_of(x), Int]:\n"
        "    return 1\n\n"
        "def main():\n"
        "    _ = f(1)\n"
    )
    var r5_pos = _check_src(type_of_pos, "t4_r2_fix4_typeof_pos.mojo")
    assert_equal(r5_pos[0], 0)
    assert_equal(r5_pos[1], 0)

    var type_of_neg = String(
        "comptime Same[A: AnyType, B: AnyType] = A == B\n"
        "def f[T: AnyType](x: T) -> Int where Same[type_of(x), Int]:\n"
        "    return 1\n\n"
        "def main():\n"
        '    _ = f(String("hi"))\n'
    )
    var r5_neg = _check_src(type_of_neg, "t4_r2_fix4_typeof_neg.mojo")
    assert_true(r5_neg[0] != 0)
    assert_true(_has_code(r5_neg[2], "where-violated"))


def test_r2_fix5_strict_std_bool_struct_val_where_gating() raises:
    # 1. Non-Boolable 1-field struct in `where b:` -> rejected
    var fake_b = String(
        "struct FakeBool(ImplicitlyCopyable):\n"
        "    var flag: Bool\n"
        "    def __init__(out self, flag: Bool):\n"
        "        self.flag = flag\n"
        "def f[b: FakeBool]() -> Int where b:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = f[FakeBool(True)]()\n"
    )
    var r1 = _check_src(fake_b, "t4_r2_fix5_fake_b.mojo")
    assert_true(r1[0] != 0)
    assert_true(_has_code(r1[2], "where-inconclusive"))

    # 2. Non-Boolable 1-field struct in `where Self.b:` -> rejected
    var fake_self = String(
        "struct FakeBool(ImplicitlyCopyable):\n"
        "    var flag: Bool\n"
        "    def __init__(out self, flag: Bool):\n"
        "        self.flag = flag\n"
        "struct Holder[b: FakeBool]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def go(self) -> Int where Self.b:\n"
        "        return 1\n"
        "def main():\n"
        "    var h = Holder[FakeBool(True)]()\n"
        "    _ = h.go()\n"
    )
    var r2 = _check_src(fake_self, "t4_r2_fix5_fake_self.mojo")
    assert_true(r2[0] != 0)
    assert_true(_has_code(r2[2], "where-inconclusive"))

    # 3. Inverted __bool__ struct MUST NOT read raw field 0
    var inv_b = String(
        "struct InvertBool(Boolable, ImplicitlyCopyable):\n"
        "    var flag: Bool\n"
        "    def __init__(out self, flag: Bool):\n"
        "        self.flag = flag\n"
        "    def __bool__(self) -> Bool:\n"
        "        return not self.flag\n"
        "def f[b: InvertBool]() -> Int where b:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = f[InvertBool(True)]()\n"
    )
    var r3 = _check_src(inv_b, "t4_r2_fix5_invert.mojo")
    assert_true(r3[0] != 0)
    assert_true(_has_code(r3[2], "where-inconclusive"))


def test_r2_fix6_comptime_pipe_errors_and_generator_alias_param_checks() raises:
    var hdr = String(
        "struct Stage[I: ImplicitlyCopyable, O:"
        " ImplicitlyCopyable](ImplicitlyCopyable):\n    def __init__(out"
        " self):\n        pass\n    def __or__[OtherI: ImplicitlyCopyable,"
        " OtherO: ImplicitlyCopyable](\n        self, other: Stage[OtherI,"
        " OtherO]\n    ) -> Stage[Self.I, OtherO] where Self.O == OtherI:\n    "
        "    return Stage[Self.I, OtherO]()\n    def __and__[OtherI:"
        " ImplicitlyCopyable, OtherO: ImplicitlyCopyable](\n        self,"
        " other: Stage[OtherI, OtherO]\n    ) -> Stage[Self.I, OtherO] where"
        " Self.I == OtherI:\n        return Stage[Self.I, OtherO]()\n   "
        " comptime run[value: Self.I]: Int = 1\n\n"
    )
    # Positive: matching comptime pipe & matching generator alias arg
    var pos_src = hdr + String(
        "def ok():\n"
        "    comptime p = Stage[Int, Float64]() | Stage[Float64, Bool]()\n"
        "    var s = Stage[Int, Float64]()\n"
        "    comptime v1 = s.run[42]\n"
        "    var v2 = s.run[42]\n"
        "    _ = p\n"
        "    _ = v1\n"
        "    _ = v2\n"
    )
    var r_pos = _check_src(pos_src, "t4_r2_fix6_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: comptime `|` where violation propagated
    var neg_or = hdr + String(
        "def bad():\n"
        "    comptime p = Stage[Int, Float64]() | Stage[Bool, Int]()\n"
        "    _ = p\n"
    )
    var r_or = _check_src(neg_or, "t4_r2_fix6_or.mojo")
    assert_true(r_or[0] != 0)
    assert_true(_has_code(r_or[2], "where-violated"))

    # Negative: comptime `&` where violation propagated
    var neg_and = hdr + String(
        "def bad():\n"
        "    comptime p = Stage[Int, Float64]() & Stage[Bool, Int]()\n"
        "    _ = p\n"
    )
    var r_and = _check_src(neg_and, "t4_r2_fix6_and.mojo")
    assert_true(r_and[0] != 0)
    assert_true(_has_code(r_and[2], "where-violated"))

    # Negative: generator alias subscript param type mismatch in BOTH var and comptime
    var neg_var_sub = hdr + String(
        "def bad():\n"
        "    var s = Stage[Int, Float64]()\n"
        '    var v = s.run["not_an_int"]\n'
        "    _ = v\n"
    )
    var r_vsub = _check_src(neg_var_sub, "t4_r2_fix6_vsub.mojo")
    assert_true(r_vsub[0] != 0)
    assert_true(_has_code(r_vsub[2], "type-mismatch"))

    var neg_ct_sub = hdr + String(
        "def bad():\n"
        "    var s = Stage[Int, Float64]()\n"
        '    comptime v = s.run["not_an_int"]\n'
        "    _ = v\n"
    )
    var r_ctsub = _check_src(neg_ct_sub, "t4_r2_fix6_ctsub.mojo")
    assert_true(r_ctsub[0] != 0)
    assert_true(_has_code(r_ctsub[2], "type-mismatch"))


def test_r2_fix7_reflect_field_non_string_literal_rejected() raises:
    var hdr = String(
        "from std.reflection import reflect\n\n"
        "@fieldwise_init\n"
        "struct Pair(Copyable, Movable):\n"
        "    var a: Int\n"
        "    var b: String\n\n"
    )
    var bad_args: List[String] = ["0", "99", "-1", "True", "Int"]
    for i in range(len(bad_args)):
        var src = (
            hdr
            + "def main():\n    _ = reflect[Pair].field["
            + bad_args[i]
            + "].name()\n"
        )
        var r = _check_src(src, "t4_r2_fix7_" + String(i) + ".mojo")
        assert_true(r[0] != 0)
        assert_true(_has_code(r[2], "type-mismatch"))

    var ct_src = (
        hdr
        + "def main():\n    comptime bad = reflect[Pair].field[99]\n    _ ="
        " bad\n"
    )
    var r_ct = _check_src(ct_src, "t4_r2_fix7_ct.mojo")
    assert_true(r_ct[0] != 0)
    assert_true(_has_code(r_ct[2], "type-mismatch"))


def test_r2_fix8_variadic_value_param_element_type_checking() raises:
    var pos_src = String(
        "def only_vals[*idxs: Int]() -> Int:\n"
        "    return 1\n\n"
        "def main():\n"
        "    _ = only_vals[1, 2]()\n"
    )
    var r_pos = _check_src(pos_src, "t4_r2_fix8_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var neg_multi = String(
        "def only_vals[*idxs: Int]() -> Int:\n"
        "    return 1\n\n"
        "def main():\n"
        '    _ = only_vals["hello", 3.14]()\n'
    )
    var r_m = _check_src(neg_multi, "t4_r2_fix8_multi.mojo")
    assert_true(r_m[0] != 0)
    assert_true(_has_code(r_m[2], "type-mismatch"))

    var neg_single = String(
        "def only_vals[*idxs: Int]() -> Int:\n"
        "    return 1\n\n"
        "def main():\n"
        '    _ = only_vals["hello"]()\n'
    )
    var r_s = _check_src(neg_single, "t4_r2_fix8_single.mojo")
    assert_true(r_s[0] != 0)
    assert_true(_has_code(r_s[2], "type-mismatch"))


def test_r2_fix9_packed_variadic_kgen_struct_validation() raises:
    var pos_src = String(
        "struct MyTup[*Ts: AnyType]:\n"
        "    comptime _mlir_type = __mlir_type[\n"
        "        `!kgen.struct<:`,\n"
        "        type_of(Self.Ts.values),\n"
        "        Self.Ts.values,\n"
        "        `>`,\n"
        "    ]\n"
    )
    var r_pos = _check_src(pos_src, "t4_r2_fix9_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    var bad_cases: List[String] = [
        "comptime Bad = __mlir_type[`!kgen.struct<:`, 42, `>`]\n",
        'comptime Bad = __mlir_type[`!kgen.struct<:`, "bad", `>`]\n',
        "comptime Bad = __mlir_type[`!kgen.struct<:`, Int, `>`]\n",
        "comptime Bad = __mlir_type[`!kgen.struct<:`, Int, Float64, `>`]\n",
    ]
    for i in range(len(bad_cases)):
        var r = _check_src(
            bad_cases[i], "t4_r2_fix9_bad_" + String(i) + ".mojo"
        )
        assert_true(r[0] != 0)
        assert_true(_has_code(r[2], "invalid-mlir-type"))


def test_r3_fix1_self_alias_struct_val_bool_gating() raises:
    # 1. FakeBool via `comptime fb = FakeBool(Self.b)` in `where Self.fb:`
    var fake_alias = String(
        "struct FakeBool(ImplicitlyCopyable):\n"
        "    var flag: Bool\n"
        "    def __init__(out self, flag: Bool):\n"
        "        self.flag = flag\n"
        "struct Holder[b: Bool]:\n"
        "    comptime fb = FakeBool(Self.b)\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def go(self) -> Int where Self.fb:\n"
        "        return 1\n"
        "def main():\n"
        "    var h = Holder[True]()\n"
        "    _ = h.go()\n"
    )
    var r1 = _check_src(fake_alias, "t4_r3_fix1_fake_alias.mojo")
    assert_true(r1[0] != 0)
    assert_true(_has_code(r1[2], "where-inconclusive"))

    # 2. InvertBool via `comptime fb = Self.b` in `where Self.fb:`
    var inv_alias = String(
        "struct InvertBool(Boolable, ImplicitlyCopyable):\n"
        "    var flag: Bool\n"
        "    def __init__(out self, flag: Bool):\n"
        "        self.flag = flag\n"
        "    def __bool__(self) -> Bool:\n"
        "        return not self.flag\n"
        "struct Holder[b: InvertBool]:\n"
        "    comptime fb = Self.b\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def go(self) -> Int where Self.fb:\n"
        "        return 1\n"
        "def main():\n"
        "    var h = Holder[InvertBool(True)]()\n"
        "    _ = h.go()\n"
    )
    var r2 = _check_src(inv_alias, "t4_r3_fix1_inv_alias.mojo")
    assert_true(r2[0] != 0)
    assert_true(_has_code(r2[2], "where-inconclusive"))

    # 3. Compound `where Self.fb and True:`
    var compound_fake = String(
        "struct FakeBool(ImplicitlyCopyable):\n"
        "    var flag: Bool\n"
        "    def __init__(out self, flag: Bool):\n"
        "        self.flag = flag\n"
        "struct Holder[b: Bool]:\n"
        "    comptime fb = FakeBool(Self.b)\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def go(self) -> Int where Self.fb and True:\n"
        "        return 1\n"
        "def main():\n"
        "    var h = Holder[True]()\n"
        "    _ = h.go()\n"
    )
    var r3 = _check_src(compound_fake, "t4_r3_fix1_compound.mojo")
    assert_true(r3[0] != 0)
    assert_true(_has_code(r3[2], "where-inconclusive"))

    # 4. Positive control: real std.Bool via `comptime fb = Self.b`
    var ok_bool = String(
        "struct Holder[b: Bool]:\n"
        "    comptime fb = Self.b\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def go(self) -> Int where Self.fb:\n"
        "        return 1\n"
        "def main():\n"
        "    var h = Holder[True]()\n"
        "    _ = h.go()\n"
    )
    var r4 = _check_src(ok_bool, "t4_r3_fix1_ok_bool.mojo")
    assert_equal(r4[0], 0)
    assert_equal(r4[1], 0)


def test_r3_fix2_where_guard_staticmethod_float_cast_and_generic_eq() raises:
    # 2a. Non-std @staticmethod and parametric @staticmethod inside alias RHS
    var static_pred = String(
        "struct Helper:\n"
        "    @staticmethod\n"
        "    def my_pred(n: Int) -> Bool:\n"
        "        return n > 0\n"
        "comptime PredAlias[n: Int] = Helper.my_pred(n)\n"
        "def check[n: Int]() -> Int where PredAlias[n]:\n"
        "    return n\n"
        "def main():\n"
        "    _ = check[5]()\n"
    )
    var r1 = _check_src(static_pred, "t4_r3_fix2a_static.mojo")
    assert_true(r1[0] != 0)
    assert_true(_has_code(r1[2], "where-inconclusive"))

    var param_static = String(
        "struct Helper:\n"
        "    @staticmethod\n"
        "    def my_pred[n: Int]() -> Bool:\n"
        "        return n > 0\n"
        "comptime PredAlias[n: Int] = Helper.my_pred[n]()\n"
        "def check[n: Int]() -> Int where PredAlias[n]:\n"
        "    return n\n"
        "def main():\n"
        "    _ = check[5]()\n"
    )
    var r2 = _check_src(param_static, "t4_r3_fix2a_pstatic.mojo")
    assert_true(r2[0] != 0)
    assert_true(_has_code(r2[2], "where-inconclusive"))

    # 2b. Float64 / SIMD[DType.float32, 1] / float-alias constructor casts
    var f64_cast = String(
        "comptime EqFloatCast[a: Int, b: Int] = Float64(a) == Float64(b)\n"
        "def check[a: Int, b: Int]() -> Int where EqFloatCast[a, b]:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = check[1, 1]()\n"
    )
    var r3 = _check_src(f64_cast, "t4_r3_fix2b_f64_cast.mojo")
    assert_true(r3[0] != 0)
    assert_true(_has_code(r3[2], "where-inconclusive"))

    var simd_f32_cast = String(
        "comptime EqSimd[a: Int, b: Int] = SIMD[DType.float32, 1](a) =="
        " SIMD[DType.float32, 1](b)\n"
        "def check[a: Int, b: Int]() -> Int where EqSimd[a, b]:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = check[1, 1]()\n"
    )
    var r4 = _check_src(simd_f32_cast, "t4_r3_fix2b_simd_f32.mojo")
    assert_true(r4[0] != 0)
    assert_true(_has_code(r4[2], "where-inconclusive"))

    # Positive controls: Int(a) == Int(b), Same[T, Float64], dt == DType.float32
    var pos_safe = String(
        "comptime EqInt[a: Int, b: Int] = Int(a) == Int(b)\n"
        "comptime Same[A: AnyType, B: AnyType] = A == B\n"
        "comptime IsF32[dt: DType] = dt == DType.float32\n"
        "def c1[a: Int, b: Int]() -> Int where EqInt[a, b]:\n"
        "    return 1\n"
        "def c2[T: AnyType]() -> Int where Same[T, Float64]:\n"
        "    return 1\n"
        "def c3[dt: DType]() -> Int where IsF32[dt]:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = c1[1, 1]()\n"
        "    _ = c2[Float64]()\n"
        "    _ = c3[DType.float32]()\n"
    )
    var r_pos = _check_src(pos_safe, "t4_r3_fix2_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # 2c. Generic T: Equatable `Self.x == Self.y` & alias `EqAny[T, x, y]`
    var boxt_f64 = String(
        "struct BoxT[T: Equatable & ImplicitlyCopyable, x: T, y: T]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def check(self) -> Int where Self.x == Self.y:\n"
        "        return 1\n"
        "def main():\n"
        "    var b = BoxT[Float64, 1.5, 1.5]()\n"
        "    _ = b.check()\n"
    )
    var r5 = _check_src(boxt_f64, "t4_r3_fix2c_boxt_f64.mojo")
    assert_true(r5[0] != 0)
    assert_true(_has_code(r5[2], "where-inconclusive"))

    var eq_tag = String(
        "struct Tag(Equatable, ImplicitlyCopyable):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def __eq__(self, other: Self) -> Bool:\n"
        "        return self.v == other.v\n"
        "comptime Eq[T: Equatable & ImplicitlyCopyable, x: T, y: T] = x == y\n"
        "def check[a: Tag, b: Tag]() -> Int where Eq[Tag, a, b]:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = check[Tag(1), Tag(1)]()\n"
    )
    var r6 = _check_src(eq_tag, "t4_r3_fix2c_eq_tag.mojo")
    assert_true(r6[0] != 0)
    assert_true(_has_code(r6[2], "where-inconclusive"))


def test_r3_fix3_comptime_par_comptime_run_type_mismatch() raises:
    var hdr = String(
        "struct Pipe[I: ImplicitlyCopyable, O:"
        " ImplicitlyCopyable](ImplicitlyCopyable):\n    comptime"
        " comptime_run[val: Self.I] = val\n    def __init__(out self):\n       "
        " pass\n    def __and__[OtherO: ImplicitlyCopyable](\n        self,"
        " other: Pipe[Self.I, OtherO]\n    ) -> Pipe[Self.I, Self.O]:\n       "
        " return Pipe[Self.I, Self.O]()\n    def __or__[OtherO:"
        " ImplicitlyCopyable](\n        self, other: Pipe[Self.O, OtherO]\n   "
        " ) -> Pipe[Self.I, OtherO]:\n        return Pipe[Self.I, OtherO]()\n"
    )
    var bad_par = (
        hdr
        + "def main():\n"
        + "    comptime par = Pipe[Int, Int]() & Pipe[Int, Int]()\n"
        + '    comptime bad = par.comptime_run["not_an_int"]\n'
        + "    _ = bad\n"
    )
    var r_par = _check_src(bad_par, "t4_r3_fix3_par_bad.mojo")
    assert_true(r_par[0] != 0)
    assert_true(_has_code(r_par[2], "type-mismatch"))

    var bad_seq = (
        hdr
        + "def main():\n"
        + "    comptime seq = Pipe[Int, Int]() | Pipe[Int, Float64]()\n"
        + '    comptime bad = seq.comptime_run["not_an_int"]\n'
        + "    _ = bad\n"
    )
    var r_seq = _check_src(bad_seq, "t4_r3_fix3_seq_bad.mojo")
    assert_true(r_seq[0] != 0)
    assert_true(_has_code(r_seq[2], "type-mismatch"))

    var ok_par = (
        hdr
        + "def main():\n"
        + "    comptime par = Pipe[Int, Int]() & Pipe[Int, Int]()\n"
        + "    comptime ok = par.comptime_run[3]\n"
        + "    _ = ok\n"
    )
    var r_ok = _check_src(ok_par, "t4_r3_fix3_par_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r3_fix4_chained_comptime_reflect_field_name_and_type() raises:
    var hdr = String(
        "from std.reflection import reflect\n"
        "struct Pair:\n"
        "    var x: Int\n"
        "    var y: Float64\n"
    )
    var bad_name0 = (
        hdr
        + "def main():\n"
        + "    comptime bad = reflect[Pair].field[0].name()\n"
        + "    _ = bad\n"
    )
    var r1 = _check_src(bad_name0, "t4_r3_fix4_name0.mojo")
    assert_true(r1[0] != 0)
    assert_true(_has_code(r1[2], "type-mismatch"))

    var bad_t0 = (
        hdr
        + "def main():\n"
        + "    comptime bad = reflect[Pair].field[0].T\n"
        + "    _ = bad\n"
    )
    var r2 = _check_src(bad_t0, "t4_r3_fix4_t0.mojo")
    assert_true(r2[0] != 0)
    assert_true(_has_code(r2[2], "type-mismatch"))

    var ok_chained = (
        hdr
        + "def main():\n"
        + '    comptime ok_n = reflect[Pair].field["x"].name()\n'
        + '    comptime ok_t = reflect[Pair].field["x"].T\n'
        + "    var v: ok_t = 1\n"
        + "    _ = ok_n\n"
        + "    _ = v\n"
    )
    var r_ok = _check_src(ok_chained, "t4_r3_fix4_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r3_fix5_variadic_value_pack_implicit_conv_all_elements() raises:
    var hdr = String(
        "struct Wrap(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    @implicit\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "def takes_wrap[*vals: Wrap]() -> Int:\n"
        "    return 1\n"
    )
    var bad_str = hdr + 'def main():\n    _ = takes_wrap[1, "bad"]()\n'
    var r1 = _check_src(bad_str, "t4_r3_fix5_1_bad.mojo")
    assert_true(r1[0] != 0)
    assert_true(_has_code(r1[2], "type-mismatch"))

    var bad_type = hdr + "def main():\n    _ = takes_wrap[1, Int]()\n"
    var r2 = _check_src(bad_type, "t4_r3_fix5_1_int.mojo")
    assert_true(r2[0] != 0)
    assert_true(_has_code(r2[2], "type-mismatch"))

    var bad_third = (
        hdr + 'def main():\n    _ = takes_wrap[1, Wrap(2), "bad"]()\n'
    )
    var r3 = _check_src(bad_third, "t4_r3_fix5_third.mojo")
    assert_true(r3[0] != 0)
    assert_true(_has_code(r3[2], "type-mismatch"))

    var ok_both = (
        hdr
        + "def main():\n"
        + "    _ = takes_wrap[1, 2]()\n"
        + "    _ = takes_wrap[Wrap(1), 2]()\n"
    )
    var r_ok = _check_src(ok_both, "t4_r3_fix5_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_r3_fix6_wildcard_origin_vs_bound_origin() raises:
    var pair_hdr = String(
        "struct _Pair[o: ImmOrigin](Movable):\n"
        "    var a: Span[UInt8, Self.o]\n"
        "    var b: Span[UInt8, Self.o]\n"
        "    def __init__(out self, a: Span[UInt8, Self.o], b: Span[UInt8,"
        " Self.o]):\n"
        "        self.a = a\n"
        "        self.b = b\n"
    )
    # 1. [o1: ImmOrigin](a: Span[UInt8, o1], b: Span[UInt8, _]) -> _Pair(a, b)
    var neg_ab = (
        pair_hdr
        + "def use_it[o1: ImmOrigin](a: Span[UInt8, o1], b: Span[UInt8, _]):\n"
        + "    var p = _Pair(a, b)\n"
        + "    _ = p\n"
    )
    var r_ab = _check_src(neg_ab, "t4_r3_fix6_ab.mojo")
    assert_true(r_ab[0] != 0)
    assert_true(_has_code(r_ab[2], "type-mismatch"))

    # 2. Symmetric order: _Pair(b, a) must ALSO be rejected
    var neg_ba = (
        pair_hdr
        + "def use_it[o1: ImmOrigin](a: Span[UInt8, o1], b: Span[UInt8, _]):\n"
        + "    var p = _Pair(b, a)\n"
        + "    _ = p\n"
    )
    var r_ba = _check_src(neg_ba, "t4_r3_fix6_ba.mojo")
    assert_true(r_ba[0] != 0)
    assert_true(_has_code(r_ba[2], "type-mismatch"))

    # 3. Positive controls: _Pair(a, a), MutSpan[o1] -> Span[o1], _Pair[a.origin](a, a)
    var pos_ok = (
        pair_hdr
        + "def take_imm[o: ImmOrigin](s: Span[UInt8, o]):\n"
        + "    _ = s\n"
        + "def use_same(a: Span[UInt8, _]):\n"
        + "    var p = _Pair(a, a)\n"
        + "    var p2 = _Pair[a.origin](a, a)\n"
        + "    _ = p\n"
        + "    _ = p2\n"
        + "def widen_mut[o1: MutOrigin](m: MutSpan[UInt8, o1]):\n"
        + "    take_imm[o1](m)\n"
    )
    var r_ok = _check_src(pos_ok, "t4_r3_fix6_ok.mojo")
    assert_equal(r_ok[0], 0)
    assert_equal(r_ok[1], 0)


def test_t4b_synthesized_lifecycle_and_assoc_comptime() raises:
    # S1 Positive: synthesized Movable/Copyable/ImplicitlyCopyable on struct with
    # custom __init__, plus associated comptime type with trait bound.
    var pos_src = String(
        "trait MyIter:\n    comptime Elem: AnyType\ntrait MyIterable:\n   "
        " comptime IteratorOwnedType: MyIter\nstruct IterImpl[T:"
        " AnyType](MyIter):\n    comptime Elem = Self.T\n    var n: Int\n   "
        " def __init__(out self, n: Int):\n        self.n = n\nstruct"
        " Box(Movable, Copyable, ImplicitlyCopyable, MyIterable):\n    comptime"
        " IteratorOwnedType: MyIter = IterImpl[Int]\n    var v: Int\n    def"
        " __init__(out self, v: Int):\n        self.v = v\n__union"
        " MaybeBox(Movable):\n    case empty()\n    case full(Box)\ndef"
        " need_movable[T: Movable & Deinitable](var x: T) where conforms_to(T,"
        " Movable):\n    _ = x^\ndef ok():\n    var b = Box(7)\n    var c = b\n"
        "    var u = MaybeBox.full(c^)\n    need_movable(b^)\n    _ = u^\n"
    )
    var r_pos = _check_src(pos_src, "t4b_s1_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # S1 Negative 1: explicit ill-typed `copy:` constructor must STILL fail trait check
    var neg_bad_copy = String(
        "trait MyCopy:\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        ...\n"
        "struct BadCopy(MyCopy):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def __init__(out self, *, copy: Int):\n"
        "        self.v = copy\n"
    )
    var r_bc = _check_src(neg_bad_copy, "t4b_s1_neg_copy.mojo")
    assert_true(r_bc[0] != 0)
    assert_true(_has_code(r_bc[2], "missing-trait-requirement"))

    # S1 Negative 2: 0-arg default __init__ MUST NOT be synthesized when custom __init__ exists
    var neg_def = String(
        "trait MyDefault:\n"
        "    def __init__(out self):\n"
        "        ...\n"
        "struct NoDefault(MyDefault):\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
    )
    var r_nd = _check_src(neg_def, "t4b_s1_neg_def.mojo")
    assert_true(r_nd[0] != 0)
    assert_true(_has_code(r_nd[2], "missing-trait-requirement"))

    # S1 Negative 3: associated comptime type bound given a value must still fail
    var neg_val = String(
        "trait HasAssoc:\n"
        "    comptime Assoc: AnyType\n"
        "struct BadAssoc(HasAssoc):\n"
        "    comptime Assoc = 42\n"
    )
    var r_nv = _check_src(neg_val, "t4b_s1_neg_assoc_val.mojo")
    assert_true(r_nv[0] != 0)
    assert_true(_has_substr(r_nv[3], "must be a type, not a value"))


def test_t4b_partial_alias_scalar_simd_and_mlir_attr() raises:
    # S2 Positive: partial generic alias preserving already-bound params (`Pair[_, second=1]`),
    # Scalar/SIMD/DType canonicalization, and SIMD `and` returning SIMD mask.
    var pos_src = String(
        "struct Pair[T: AnyType, second: Int]:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "comptime OnePair = Pair[_, second=1]\n"
        "comptime IntOnePair = OnePair[Int]\n"
        "def take_one(p: Pair[Int, 1]) -> Int:\n"
        "    return p.v\n"
        "def ok(a: SIMD[DType.bool, 2], b: SIMD[DType.bool, 2]) -> Int:\n"
        "    var p: IntOnePair = Pair[Int, 1](5)\n"
        "    var x: Int = 1\n"
        "    var u: UInt8 = UInt8(4)\n"
        "    var v = SIMD[DType.uint8, 2](UInt8(0), u)\n"
        "    var mask = a and b\n"
        "    var sel = mask.select(v, v)\n"
        "    _ = sel\n"
        "    return take_one(p) + x\n"
    )
    var r_pos = _check_src(pos_src, "t4b_s2_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # S2 Negative 1: Float32 -> Int32 implicit conversion still disallowed
    var neg_f32 = String("def bad(x: Float32) -> Int32:\n    return x\n")
    var r_f32 = _check_src(neg_f32, "t4b_s2_neg_f32.mojo")
    assert_true(r_f32[0] != 0)
    assert_true(_has_code(r_f32[2], "implicit-convert-disallowed"))

    # S2 Negative 2: FloatLiteral -> Int still rejected
    var neg_fl = String("def bad() -> Int:\n    return 3.14\n")
    var r_fl = _check_src(neg_fl, "t4b_s2_neg_fl.mojo")
    assert_true(r_fl[0] != 0)


def test_t4b_inferred_member_in_subscript_and_defaults() raises:
    # S3 Positive: contextual `.member` inside `[...]` type subscripts & param defaults
    var pos_src = String(
        "struct MyEnum(Equatable, ImplicitlyCopyable):\n    var _v: Int\n   "
        " comptime A = MyEnum(0)\n    comptime B = MyEnum(1)\n    def"
        " __init__(out self, v: Int):\n        self._v = v\n    def"
        " __eq__(self, other: Self) -> Bool:\n        return self._v =="
        " other._v\nstruct Holder[a: MyEnum = .A]:\n    var x: Int\n    def"
        " __init__(out self, x: Int):\n        self.x = x\ndef ok(p:"
        " Pointer[Int, MutUntrackedOrigin, address_space=.GLOBAL], x: Int32) ->"
        " Float32:\n    var v: SIMD[.uint8, 2] = SIMD[.uint8, 2](0)\n    var h"
        " = Holder[](1)\n    _ = p\n    _ = v\n    _ = h\n    return"
        " x.cast[.float32]()\n"
    )
    var r_pos = _check_src(pos_src, "t4b_s3_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # S3 Negative 1: root `.Foo` & `.Foo[Int]` in type annotation still rejected
    var neg_root = String("def bad(x: .Foo):\n    _ = x\n")
    var r_nr = _check_src(neg_root, "t4b_s3_neg_root.mojo")
    assert_true(r_nr[0] != 0)
    assert_true(_has_code(r_nr[2], "inferred-member-in-type-annotation"))

    var neg_root_sub = String("def bad(x: .Foo[Int]):\n    _ = x\n")
    var r_nrs = _check_src(neg_root_sub, "t4b_s3_neg_root_sub.mojo")
    assert_true(r_nrs[0] != 0)
    assert_true(_has_code(r_nrs[2], "inferred-member-in-type-annotation"))

    # S3 Negative 2: invalid contextual `.NO_SUCH` in subscript still emits undefined-member
    var neg_space = String(
        "def bad(p: Pointer[Int, MutUntrackedOrigin,"
        " address_space=.NO_SUCH]):\n    _ = p\n"
    )
    var r_ns = _check_src(neg_space, "t4b_s3_neg_space.mojo")
    assert_true(r_ns[0] != 0)
    assert_true(_has_code(r_ns[2], "undefined-member"))


def test_t4b_sizeof_overload_and_bare_generic_empty_init() raises:
    # S4 Positive: `size_of[T]()` disambiguation, bare generic `x: SIMD; res = {}`,
    # and keyword param rejecting variadic `*mask`.
    var pos_src = String(
        "from std.sys import size_of\n"
        "def get_size[T: AnyType]() -> Int:\n"
        "    return size_of[T]()\n"
        "def init_same(x: SIMD, out res: type_of(x)):\n"
        "    res = {}\n"
        "def pick[*mask: Int]() -> Int:\n"
        "    return 1\n"
        "def pick[mask: Int]() -> Int:\n"
        "    return mask\n"
        "def ok() -> Int:\n"
        "    var v = SIMD[DType.float32, 4](1.0)\n"
        "    var z = init_same(v)\n"
        "    _ = z\n"
        "    return get_size[Int]() + pick[mask=3]()\n"
    )
    var r_pos = _check_src(pos_src, "t4b_s4_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # S4 Negative: `size_of[42]()` rejects non-type / non-DType argument
    var neg_sz = String(
        "from std.sys import size_of\n"
        "def bad() -> Int:\n"
        "    return size_of[42]()\n"
    )
    var r_sz = _check_src(neg_sz, "t4b_s4_neg_sizeof.mojo")
    assert_true(r_sz[0] != 0)


def test_t4b_struct_scope_shadowing_and_thin_methods() raises:
    # S5 Positive: struct method/alias does not shadow module-level symbol inside
    # struct body (`SharedState.cpp:726`), non-capturing struct methods are `thin`,
    # and self-named alias `comptime W = W[Self.T]` resolves module-level `W`.
    var pos_src = String(
        "struct ExtFn[T: AnyType]:\n"
        "    comptime type = Self.T\n"
        "comptime MyFn = ExtFn[def(Int) thin -> Int]\n"
        "struct W[T: AnyType]:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "struct Wrap[T: AnyType]:\n"
        "    comptime W = W[Self.T]\n"
        "struct C:\n"
        "    var _f: MyFn.type\n"
        "    def __init__(out self, f: MyFn.type):\n"
        "        self._f = f\n"
        "    def MyFn(self, x: Int) -> Int:\n"
        "        return self._f(x)\n"
        "def invoke_thin[op: def(C, Int) thin -> Int](c: C, x: Int) -> Int:\n"
        "    return op(c, x)\n"
        "def id_fn(x: Int) -> Int:\n"
        "    return x\n"
        "def ok() -> Int:\n"
        "    var c = C(id_fn)\n"
        "    var w = Wrap[Int].W(3)\n"
        "    return invoke_thin[C.MyFn](c, w.x)\n"
    )
    var r_pos = _check_src(pos_src, "t4b_s5_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # S5 Negative 1: capturing closure passed where `thin` fn param required must still fail
    var neg_thin = String(
        "def take_thin[op: def(Int) thin -> Int]() -> Int:\n"
        "    return op(1)\n"
        "def bad(k: Int) -> Int:\n"
        "    def cap(x: Int) {imm k} -> Int:\n"
        "        return x + k\n"
        "    return take_thin[cap]()\n"
    )
    var r_th = _check_src(neg_thin, "t4b_s5_neg_thin.mojo")
    assert_true(r_th[0] != 0)
    assert_true(_has_code(r_th[2], "type-mismatch"))

    # S5 Negative 2: unqualified struct param reference must still emit `param-unqualified-struct`
    var neg_unq = String(
        "struct S[T: AnyType]:\n    def f(self, x: T):\n        pass\n"
    )
    var r_unq = _check_src(neg_unq, "t4b_s5_neg_unq.mojo")
    assert_true(r_unq[0] != 0)
    assert_true(_has_code(r_unq[2], "param-unqualified-struct"))


def test_t4b_some_trait_source_lowering() raises:
    # S6 Positive: `Some[Writer]` member lookup & return type, plus `Some[def(T, T) -> Bool]`
    var pos_src = String(
        "def write_hi(mut w: Some[Writer]):\n    return"
        ' w.write_string("hi")\ndef cmp_wrap[T: AnyType](cmp_fn: Some[def(T, T)'
        " -> Bool], a: T, b: T) -> Bool:\n    return cmp_fn(a, b)\ndef"
        " lt_int(a: Int, b: Int) -> Bool:\n    return a < b\ndef ok() ->"
        " Bool:\n    return cmp_wrap[Int](lt_int, 1, 2)\n"
    )
    var r_pos = _check_src(pos_src, "t4b_s6_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # S6 Negative: nonexistent method on `Some[Writer]` must emit `undefined-member`
    var neg_src = String(
        "def bad(mut w: Some[Writer]):\n    w.no_such_method_xyz()\n"
    )
    var r_neg = _check_src(neg_src, "t4b_s6_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "undefined-member"))


def test_t4b2_match_struct_pat_and_interior_literal_tag() raises:
    # Positive: exhaustive match with irrefutable struct payload pattern emits
    # 0 W-NON-EXHAUSTIVE-MATCH & 0 E-MISSING-RETURN; literal interior tag passes.
    var pos_match = String(
        "struct Info(ImplicitlyCopyable):\n"
        "    var kind: Int\n"
        "    def __init__(out self, kind: Int):\n"
        "        self.kind = kind\n"
        "__union MyErr(ImplicitlyCopyable):\n"
        "    case eof()\n"
        "    case custom(Info)\n"
        "def classify(e: MyErr) -> Int:\n"
        "    match e:\n"
        "        case .eof():\n"
        "            return 0\n"
        "        case .custom({kind = k}):\n"
        "            return k\n"
    )
    var r_pm = _check_src(pos_match, "t4b2_match_pos.mojo")
    assert_equal(r_pm[0], 0)
    assert_equal(r_pm[1], 0)
    assert_false(_has_code(r_pm[2], "W-NON-EXHAUSTIVE-MATCH"))
    assert_false(_has_code(r_pm[2], "E-MISSING-RETURN"))

    # Negative: missing enum case must still emit W-NON-EXHAUSTIVE-MATCH
    var neg_match = String(
        "__enum Color(ImplicitlyCopyable):\n"
        "    case red\n"
        "    case blue\n"
        "def f(c: Color) -> Int:\n"
        "    match c:\n"
        "        case .red:\n"
        "            return 1\n"
        "    return 0\n"
    )
    var r_nm = _check_src(neg_match, "t4b2_match_neg.mojo")
    assert_true(_has_code(r_nm[2], "W-NON-EXHAUSTIVE-MATCH"))


def test_t4b2_comptime_external_call_and_user_where_soundness() raises:
    # Positive: runtime external_call inside `comptime if` is valid
    var pos_ext = String(
        "from std.ffi import external_call\n"
        "def call_rt[flag: Bool]() -> Int:\n"
        "    comptime if flag:\n"
        '        return external_call["my_rt_fn", Int]()\n'
        "    return 0\n"
        "def main():\n"
        "    _ = call_rt[True]()\n"
    )
    var r_pe = _check_src(pos_ext, "t4b2_ext_pos.mojo")
    assert_equal(r_pe[0], 0)
    assert_equal(r_pe[1], 0)

    # Negative 1: genuine comptime external_call still emits comptime-external-call
    var neg_ext = String(
        "from std.ffi import external_call\n"
        'comptime BAD_EXT = external_call["my_ct_fn", Int]()\n'
    )
    var r_ne = _check_src(neg_ext, "t4b2_ext_neg.mojo")
    assert_true(r_ne[0] != 0)
    assert_true(_has_code(r_ne[2], "comptime-external-call"))

    # Negative 2: concrete non-generic `comptime assert False` still emits comptime-assert-failed
    var neg_assert = String(
        'def bad():\n    comptime assert False, "always fails"\n'
    )
    var r_na = _check_src(neg_assert, "t4b2_assert_neg.mojo")
    assert_true(r_na[0] != 0)
    assert_true(_has_code(r_na[2], "comptime-assert-failed"))

    # Negative 3: user-defined function in `where` still emits where-inconclusive
    var neg_where = String(
        "def user_pred(n: Int) -> Bool:\n"
        "    return n > 0\n"
        "def gated[N: Int]() where user_pred(N):\n"
        "    pass\n"
        "def main():\n"
        "    gated[4]()\n"
    )
    var r_nw = _check_src(neg_where, "t4b2_where_neg.mojo")
    assert_true(r_nw[0] != 0)
    assert_true(_has_code(r_nw[2], "where-inconclusive"))


def test_t4b2_callable_trait_and_parameterized_fn_type_calls() raises:
    # Positive: callable-trait `Function: def(var Inner.Element) -> Int`,
    # forwarding callable-trait param to nested generic, and calling a
    # parameterized `fn_type` (`def[dtype, width, //](SIMD[dtype, width])`).
    var pos_src = String(
        "@fieldwise_init\nstruct MyMap[Inner: Iterator, //, Function: def(var"
        " Inner.Element) -> Int]:\n    var inner: Self.Inner\n    var func:"
        " Self.Function\ndef my_map[\n    It: IterableOwned,\n    //,\n   "
        " Function: def(var It.IteratorOwnedType.Element) -> Int,\n](var"
        " iterable: It, var function: Function) -> MyMap[Function]:\n    var it"
        " = iter(iterable^)\n    return MyMap[Function](it^, function^)\ndef"
        " call_inner[F: def(Int) -> Int](f: F, x: Int) -> Int:\n    return"
        " f(x)\ndef call_outer[F: def(Int) -> Int](f: F, x: Int) -> Int:\n   "
        " return call_inner[F](f, x)\ncomptime HookFn = def[dtype: DType,"
        " width: SIMDLength, //](\n    SIMD[dtype, width]\n) thin ->"
        " SIMD[dtype, width]\ndef run_hook[dtype: DType, width: SIMDLength](\n "
        "   x: SIMD[dtype, width], h: Optional[HookFn]\n) -> SIMD[dtype,"
        " width]:\n    return h.value()(x)\ndef run_hook_concrete(\n    x:"
        " SIMD[DType.float32, 4], h: HookFn\n) -> SIMD[DType.float32, 4]:\n   "
        " return h(x)\n"
    )
    var r_pos = _check_src(pos_src, "t4b2_callable_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: non-callable type param or concrete struct passed for fn param
    var neg_src = String(
        "def needs_fn[F: def(Int) -> Int](x: Int) -> Int:\n"
        "    return x\n"
        "def bad[T: Copyable]():\n"
        "    _ = needs_fn[T](1)\n"
        "    _ = needs_fn[Int](1)\n"
    )
    var r_neg = _check_src(neg_src, "t4b2_callable_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_t4b2_dependent_mut_default_and_conditional_type_field() raises:
    # Positive: `mut: Bool = from_mut` dependent `infer_only` default preserves
    # `MutUntrackedOrigin`; conditional type alias field in `RegisterPassable`
    # struct passes without false existential/RP errors.
    var pos_src = String(
        "def cast_ptr[\n    from_mut: Bool,\n    from_type: AnyType,\n   "
        " from_origin: Origin[mut=from_mut],\n    mut: Bool = from_mut,\n   "
        " //,\n    *,\n    Type: AnyType = from_type,\n    origin:"
        " Origin[mut=mut] = from_origin,\n](\n    pointer:"
        " Optional[Pointer[from_type, from_origin]],\n    out result:"
        " Optional[Pointer[Type, origin]],\n):\n    result = None\ndef"
        " test_cast[T: AnyType](\n    p: Optional[Pointer[T,"
        " MutUntrackedOrigin]]\n) -> Optional[Pointer[Int,"
        " MutUntrackedOrigin]]:\n    return cast_ptr[Type=Int](p)\ncomptime"
        " _CondBound = ImplicitlyCopyable & Deinitable &"
        " RegisterPassable\nstruct CondBox[T: _CondBound, *, engaged:"
        " Bool](RegisterPassable):\n    comptime _Val: _CondBound = Self.T if"
        " Self.engaged else NoneType\n    var _value: Self._Val\n"
    )
    var r_pos = _check_src(pos_src, "t4b2_mut_cond_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: immutable pointer cannot implicitly convert to mutable pointer return
    var neg_mut = String(
        "def cast_ptr[\n"
        "    from_mut: Bool,\n"
        "    from_origin: Origin[mut=from_mut],\n"
        "    mut: Bool = from_mut,\n"
        "    //,\n"
        "    *,\n"
        "    origin: Origin[mut=mut] = from_origin,\n"
        "](p: Pointer[Int, from_origin]) -> Pointer[Int, origin]:\n"
        "    return Pointer[Int, origin](unsafe_from_address=Int(p))\n"
        "def bad(\n"
        "    p: Pointer[Int, ImmutUntrackedOrigin]\n"
        ") -> Pointer[Int, MutUntrackedOrigin]:\n"
        "    return cast_ptr(p)\n"
    )
    var r_nm = _check_src(neg_mut, "t4b2_mut_neg.mojo")
    assert_true(r_nm[0] != 0)
    assert_true(_has_code(r_nm[2], "type-mismatch"))

    # Negative 2: bare trait composition struct field must still emit existential-not-supported
    var neg_ex = String(
        "comptime _CondBound = ImplicitlyCopyable & Deinitable &"
        " RegisterPassable\nstruct BadBox:\n    var _value: _CondBound\n"
    )
    var r_ne = _check_src(neg_ex, "t4b2_existential_neg.mojo")
    assert_true(r_ne[0] != 0)
    assert_true(_has_code(r_ne[2], "existential-not-supported"))


def test_t4b2_explicit_comptime_value_type_ann_and_forward_out_self() raises:
    # Positive: parametric value-type annotation on local `comptime` decl &
    # forward-referenced arg origin on `out self`.
    var pos_src = String(
        "def accept_coeffs[\n"
        "    dtype: DType, c: List[Scalar[dtype]]\n"
        "](x: Scalar[dtype]) -> Scalar[dtype]:\n"
        "    return x\n"
        "def eval_poly[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:\n"
        "    comptime coeffs: List[Scalar[dtype]] = [1, 2]\n"
        "    return accept_coeffs[dtype, coeffs](x)\n"
        "struct Box[origin: ImmOrigin]:\n"
        "    var x: Int\n"
        "    def __init__(\n"
        "        out self: Box[origin=origin_of(target)],\n"
        "        target: Int,\n"
        "    ):\n"
        "        self.x = target\n"
    )
    var r_pos = _check_src(pos_src, "t4b2_ct_ann_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: mismatched element type in explicit `comptime` value annotation
    var neg_src = String(
        'def bad():\n    comptime xs: List[Int] = ["not_an_int"]\n    _ = xs\n'
    )
    var r_neg = _check_src(neg_src, "t4b2_ct_ann_neg.mojo")
    assert_true(r_neg[0] != 0)


def test_t4b3_var_shadow_fn_and_generic_self_ctor() raises:
    # Positive: `var len = len(xs)` does not self-recurse on local var decl,
    # generic struct `Self(x)` constructor resolves struct params, and
    # type-qualified `Self.__eq__(self, rhs=other)` resolves cleanly.
    var pos_src = String(
        "def f(xs: List[Int]) -> Int:\n"
        "    var len = len(xs)\n"
        "    return len\n"
        "struct Pair[T: Copyable](Copyable, Equatable):\n"
        "    var a: Self.T\n"
        "    var b: Self.T\n"
        "    def __init__(out self, a: Self.T, b: Self.T):\n"
        "        self.a = a.copy()\n"
        "        self.b = b.copy()\n"
        "    def swapped(self) -> Self:\n"
        "        return Self(self.b, self.a)\n"
        "    def __eq__(self, rhs: Self) -> Bool:\n"
        "        return True\n"
        "    def eq_via_self(self, other: Self) -> Bool:\n"
        "        return Self.__eq__(self, rhs=other)\n"
    )
    var r_pos = _check_src(pos_src, "t4b3_shadow_self_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: genuine recursive comptime alias still emits recursive-decl-cycle
    var neg_cyc = String("comptime X = X + 1\n")
    var r_nc = _check_src(neg_cyc, "t4b3_shadow_cyc_neg.mojo")
    assert_true(r_nc[0] != 0)
    assert_true(_has_code(r_nc[2], "recursive-decl-cycle"))

    # Negative 2: wrong arg type to `Self(x)` still emits type-mismatch
    var neg_self = String(
        "struct Box[T: Copyable]:\n"
        "    var v: Self.T\n"
        "    def __init__(out self, v: Self.T):\n"
        "        self.v = v.copy()\n"
        "    def bad(self) -> Self:\n"
        '        return Self("wrong")\n'
    )
    var r_ns = _check_src(neg_self, "t4b3_self_ctor_neg.mojo")
    assert_true(r_ns[0] != 0)


def test_t4b3_type_member_param_dtype_and_meta_param_disambig() raises:
    # Positive: `UInt16.dtype` resolves member param `.dtype` on metatype,
    # and type-vs-value parameter overloads disambiguate cleanly.
    var pos_src = String(
        "def cast_to_u16(x: Int32) -> UInt16:\n"
        "    return x.cast[UInt16.dtype]()\n"
        "def pick[T: AnyType]() -> Int:\n"
        "    return 1\n"
        "def pick[d: DType]() -> Int:\n"
        "    return 2\n"
        "def main():\n"
        "    var a = cast_to_u16(7)\n"
        "    var b = pick[Int]()\n"
        "    var c = pick[DType.float32]()\n"
        "    _ = a\n"
        "    _ = b\n"
        "    _ = c\n"
    )
    var r_pos = _check_src(pos_src, "t4b3_dtype_meta_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: mismatched cast dtype still emits implicit-convert-disallowed
    var neg_src = String(
        "def bad_cast(x: Int32) -> UInt8:\n    return x.cast[UInt16.dtype]()\n"
    )
    var r_neg = _check_src(neg_src, "t4b3_dtype_meta_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "implicit-convert-disallowed"))


def test_t4b3_lifetimes_per_field_move_and_comptime_assert_deinit() raises:
    # Positive: moving one field while reading sibling field does not trigger
    # E-UNINIT-READ; same-block `comptime assert conforms_to(U, TrivialRegisterPassable)`
    # discharges Deinitable for discarding `var value: U`.
    var pos_src = String(
        "struct PairBuf:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def __init__(out self):\n"
        "        self.a = [1]\n"
        "        self.b = [2]\n"
        "    def take_a(deinit self) -> List[Int]:\n"
        "        var out = self.a^\n"
        "        _ = len(self.b)\n"
        "        return out^\n"
        "def drop_if_trivial[U: Movable](var v: U):\n"
        "    comptime assert conforms_to(U, TrivialRegisterPassable)\n"
        "    _ = v\n"
    )
    var r_pos = _check_src(pos_src, "t4b3_lifetimes_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: reading moved field still emits E-UNINIT-READ
    var neg_uninit = String(
        "struct PairBuf:\n"
        "    var a: List[Int]\n"
        "    var b: List[Int]\n"
        "    def bad(deinit self) -> Int:\n"
        "        var out = self.a^\n"
        "        _ = out^\n"
        "        return len(self.a)\n"
    )
    var r_nu = _check_src(neg_uninit, "t4b3_lifetimes_uninit_neg.mojo")
    assert_true(r_nu[0] != 0)
    assert_true(_has_code(r_nu[2], "E-UNINIT-READ"))

    # Negative 2: abandoning non-Deinitable `U: Movable` without assertion emits E-LINEAR-ABANDONED
    var neg_lin = String("def bad_drop[U: Movable](var v: U):\n    _ = v\n")
    var r_nl = _check_src(neg_lin, "t4b3_lifetimes_linear_neg.mojo")
    assert_true(r_nl[0] != 0)
    assert_true(_has_code(r_nl[2], "E-LINEAR-ABANDONED"))


def test_t4b3_wildcard_generic_assert_and_indirect_param_fn() raises:
    # Positive: wildcard `_` arg makes function uninstantiated generic (defers
    # `comptime assert False`); partial-application indirect call
    # `retry_once = retry_io[n=1, ...]` infers `R` and permits `mut f: F`.
    var pos_src = String(
        "def linux_only(p: Optional[MutPointer[Int, _]]):\n"
        '    comptime assert False, "linux only"\n'
        "def retry_io[\n"
        "    R: Copyable, //, F: def() raises -> R, *, n: Int\n"
        "](mut f: F) raises -> R:\n"
        "    return f()\n"
        "comptime retry_once = retry_io[n=1, ...]\n"
        "def run_retry() raises -> Int:\n"
        "    var k = 0\n"
        "    def attempt() raises {mut k} -> Int:\n"
        "        k += 1\n"
        "        return k\n"
        "    return retry_once(attempt)\n"
    )
    var r_pos = _check_src(pos_src, "t4b3_wild_indirect_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: concrete non-generic `comptime assert False` still fails
    var neg_src = String(
        'def always_fails(x: Int):\n    comptime assert False, "boom"\n'
    )
    var r_neg = _check_src(neg_src, "t4b3_wild_indirect_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "comptime-assert-failed"))


def test_t4b3_where_struct_param_inference_and_origin_cast() raises:
    # Positive: staticmethod `where (Self.T == Scalar[dtype])` infers `Self.T`
    # on `Atomic.store` / `Atomic.load`, and `Pointer.as_unsafe_any_origin`
    # preserves origin mutability.
    var pos_src = String(
        "from std.atomic import Atomic\n"
        "def use_atomic(ptr: MutPointer[UInt32, _], val: UInt32) -> UInt32:\n"
        "    Atomic.store[ordering=.release](ptr, val)\n"
        "    return Atomic.load[ordering=.acquire](ptr)\n"
        "def cast_imm(\n"
        "    p: Pointer[Int, ImmStaticOrigin]\n"
        ") -> Pointer[Int, ImmUnsafeAnyOrigin]:\n"
        "    return p.as_unsafe_any_origin()\n"
    )
    var r_pos = _check_src(pos_src, "t4b3_where_origin_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: immutable pointer cannot convert to mutable pointer without unsafe_mut_cast
    var neg_src = String(
        "def bad_cast(p: Pointer[Int, ImmStaticOrigin]) -> Pointer[Int,"
        " MutUnsafeAnyOrigin]:\n    return p.as_unsafe_any_origin()\n"
    )
    var r_neg = _check_src(neg_src, "t4b3_where_origin_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_t4b4_capturing_lambda_fn_meta_and_mlir_union_sizeof() raises:
    # Positive: capturing closure (`{imm}`) passed to `Some[def(Int) -> Int]`
    # (verifies `FnMetadata` `capture_origins` vs `arg_attrs_span` ordering) and
    # `size_of[__mlir_type[...]]()` on `!pop.union`.
    var pos_src = String(
        "from std.sys import size_of\n"
        "def apply_fn(f: Some[def(Int) -> Int], x: Int) -> Int:\n"
        "    return f(x)\n"
        "def use_cap(base: Int) -> Int:\n"
        "    def add_base(v: Int) {imm} -> Int:\n"
        "        return v + base\n"
        "    return apply_fn(add_base, 5)\n"
        "def union_bytes[T: AnyType]() -> Int:\n"
        "    return size_of[__mlir_type[`!pop.union<`, Int, `, `, T, `>`]]()\n"
    )
    var r_pos = _check_src(pos_src, "t4b4_fn_meta_union_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: capturing closure with mismatched return type is still rejected
    var neg_src = String(
        "def apply_fn(f: Some[def(Int) -> Int], x: Int) -> Int:\n"
        "    return f(x)\n"
        "def bad_cap(s: String) -> Int:\n"
        "    def ret_str(v: Int) {imm} -> String:\n"
        "        return s\n"
        "    return apply_fn(ret_str, 5)\n"
    )
    var r_neg = _check_src(neg_src, "t4b4_fn_meta_union_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "trait-not-implemented"))


def test_t4b4_rebind_litref_deinitable_and_pointer_mlir_value() raises:
    # Positive: `rebind[Pointer[dest, origin_of(src)]._mlir_lit_ref](lit)` preserves
    # raw `!lit.ref` value type (trivially deinitable, no spurious E-LINEAR-ABANDONED)
    # and `__get_litref_as_mvalue` unwraps it cleanly.
    var pos_src = String(
        "def rebind_ref[src_t: AnyType, //, dst_t: AnyType](\n"
        "    ref src: src_t\n"
        ") -> ref[src] dst_t:\n"
        "    var lit = __get_mvalue_as_litref(src)\n"
        "    var rebound = rebind[\n"
        "        Pointer[dst_t, origin_of(src)]._mlir_type\n"
        "    ](lit)\n"
        "    return __get_litref_as_mvalue(rebound)\n"
    )
    var r_pos = _check_src(pos_src, "t4b4_rebind_litref_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: abandoning an owned linear value `var x: T` (`T: AnyType`) still
    # emits `E-LINEAR-ABANDONED`.
    var neg_src = String("def drop_linear[T: AnyType](var x: T):\n    _ = x\n")
    var r_neg = _check_src(neg_src, "t4b4_rebind_litref_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "E-LINEAR-ABANDONED"))


def test_t4b4_interior_braced_return_and_log2_floor_comptime() raises:
    # Positive: braced `{unsafe_ptr = self.unsafe_ptr(), length = 1}` return
    # preserves `self["element"]` interior origin, and `comptime log2_floor(bit_width_of[DType.int64]())`
    # keeps `Int` compatibility with `>>`.
    var pos_src = String(
        "from std.bit import log2_floor\nfrom std.sys import"
        " bit_width_of\ncomptime _W = bit_width_of[DType.int64]()\ncomptime"
        " _W_LOG2 = log2_floor(_W)\ndef word_idx(idx: Int) -> Int:\n    return"
        " idx >> _W_LOG2\nstruct OwnBox[T: AnyType]:\n    comptime"
        ' _InteriorOrigin[o: Origin] = o._get_owned_interior["element"]\n   '
        " var _p: Pointer[Self.T, MutUntrackedOrigin]\n    def __init__(out"
        " self, p: Pointer[Self.T, MutUntrackedOrigin]):\n        self._p = p\n"
        "    @__unsafe_nested_origins_read_only\n    def unsafe_ptr(\n       "
        " ref self\n    ) -> Pointer[Self.T,"
        " Self._InteriorOrigin[origin_of(self)]]:\n        return Pointer(\n   "
        '         to=self._p._get_ref_with_unsafe_interior_origin["element",'
        " origin_of(self)]()\n        )\n   "
        " @__unsafe_nested_origins_read_only\n    def unsafe_span(\n        ref"
        " self\n    ) -> Span[Self.T, Self._InteriorOrigin[origin_of(self)]]:\n"
        "        return {unsafe_ptr = self.unsafe_ptr(), length = 1}\n"
    )
    var r_pos = _check_src(pos_src, "t4b4_interior_log2_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: mutating `OwnBox` invalidates an active interior span borrow
    var neg_src = String(
        "struct OwnBox2:\n    comptime _InteriorOrigin[o: Origin] ="
        ' o._get_owned_interior["element"]\n    var _p: Pointer[Int,'
        " MutUntrackedOrigin]\n    def __init__(out self, p: Pointer[Int,"
        " MutUntrackedOrigin]):\n        self._p = p\n    def mutate(mut"
        " self):\n        pass\n    @__unsafe_nested_origins_read_only\n    def"
        " view(ref self) -> Span[Int, Self._InteriorOrigin[origin_of(self)]]:\n"
        "        return {\n            unsafe_ptr = Pointer(\n               "
        ' to=self._p._get_ref_with_unsafe_interior_origin["element",'
        " origin_of(self)]()\n            ),\n            length = 1,\n       "
        " }\ndef bad_use(mut b: OwnBox2) -> Int:\n    var s = b.view()\n   "
        " b.mutate()\n    return len(s)\n"
    )
    var r_neg = _check_src(neg_src, "t4b4_interior_log2_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "E-INTERIOR-INVALIDATED"))


def test_t4b4_tuple_type_of_and_imm_origin_preserve() raises:
    # Positive: `Tuple[Float64, type_of(x)]` return type resolves `type_of(x)`
    # against runtime parameter `x`, and `ImmOrigin(Self.origin)` preserves `ImmOrigin`.
    var pos_src = String(
        "def with_float[dt: DType](x: Scalar[dt]) -> Tuple[Float64,"
        " type_of(x)]:\n    return (1.0, x)\nstruct ImmView[origin:"
        " ImmOrigin]:\n    comptime Immutable ="
        " StringSpan[ImmOrigin(Self.origin)]\n    var _s:"
        " StringSpan[Self.origin]\n    def make_imm(self) -> Self.Immutable:\n "
        "       var p = self._s.unsafe_ptr()\n        return Self.Immutable(\n "
        "           unsafe_from_utf8=Span(unsafe_ptr=p, length=len(self._s))\n "
        "       )\n"
    )
    var r_pos = _check_src(pos_src, "t4b4_tuple_typeof_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: wrong element type in `Tuple[Float64, type_of(x)]` still errors
    var neg_src = String(
        "def bad_pair(x: Float32) -> Tuple[Float64, type_of(x)]:\n"
        '    return (1.0, "nope")\n'
        "def bad_pair_gen[dt: DType](x: Scalar[dt]) -> Tuple[Float64,"
        ' type_of(x)]:\n    return ("nope", x)\n'
    )
    var r_neg = _check_src(neg_src, "t4b4_tuple_typeof_neg.mojo")
    assert_equal(r_neg[0], 1)
    assert_equal(r_neg[1], 2)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_t4b5_fputils_integral_type_and_select_param_list() raises:
    # Positive: `FPUtils[dtype].integral_type` canonicalization in SIMD ops and
    # subscripting a conditional comptime `List[Scalar[dtype]]` (`[...] if cond else [...]`)
    # inside `comptime for`.
    var pos_src = String(
        "from std.memory import bitcast\n"
        "from std.utils.numerics import FPUtils\n"
        "def fp_bits_and_table[dtype: DType, width: SIMDLength](\n"
        "    x: SIMD[dtype, width]\n"
        ") -> SIMD[dtype, width] where dtype.is_floating_point():\n"
        "    comptime is_f32 = dtype == DType.float32\n"
        "    comptime T = SIMD[dtype, width]\n"
        "    comptime TABLE: List[Scalar[dtype]] = [\n"
        "        1.0,\n"
        "        2.0,\n"
        "    ] if is_f32 else [\n"
        "        3.0,\n"
        "        4.0,\n"
        "    ]\n"
        "    var bits = bitcast[FPUtils[dtype].integral_type](x)\n"
        "    var zero = SIMD[FPUtils[dtype].integral_type, width](0)\n"
        "    var mask = bits.lt(zero)\n"
        "    var acc = x\n"
        "    comptime for j in range(2):\n"
        "        comptime c = TABLE[1 - j]\n"
        "        acc = mask.select(T(c), acc)\n"
        "    return acc\n"
    )
    var r_pos = _check_src(pos_src, "t4b5_fputils_table_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: mismatched Scalar DType conversion is still rejected
    var neg_src = String(
        "def bad_fp(x: Scalar[DType.float32]) -> Scalar[DType.int32]:\n"
        "    return x\n"
    )
    var r_neg = _check_src(neg_src, "t4b5_fputils_table_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "implicit-convert-disallowed"))


def test_t4b5_simd_iota_and_tuple_in_operator() raises:
    # Positive: `iota[.uint8, width]().lt(...)` and `x in (a, b)` tuple membership
    var pos_src = String(
        "from std.math import iota\n"
        "def check_iota[w: SIMDLength]() -> SIMD[DType.bool, w]:\n"
        "    return iota[.uint8, w]().lt(4)\n"
        "def check_in(c: Int) -> Bool:\n"
        "    return c in (1, 2, 3)\n"
    )
    var r_pos = _check_src(pos_src, "t4b5_iota_in_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: incompatible element type inside `in (tuple)` still fails
    var neg_src = String(
        "struct Unrelated:\n"
        "    var x: Int\n"
        "def bad_in(u: Unrelated) -> Bool:\n"
        "    return u in (1, 2)\n"
    )
    var r_neg = _check_src(neg_src, "t4b5_iota_in_neg.mojo")
    assert_true(r_neg[0] != 0)


def test_t4b5_trait_self_init_wildcard_ranking_and_typeof_iter() raises:
    # Positive: `Self(copy=self)` in trait default method, wildcard implicit-conversion
    # ranking (`List.extend(["a", "b"])`, `Path / String`), unambiguous `List[0]`
    # (`IntLiteral` beats `Some[Indexer]`), and `type_of(iter).Element` on `Some[Iterator]`.
    var pos_src = String(
        "from std.pathlib import Path\n"
        "trait MyClone:\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        ...\n"
        "    def clone(self) -> Self:\n"
        "        return Self(copy=self)\n"
        "struct IterHolder[It: Iterator]:\n"
        "    var it: Self.It\n"
        "    def __init__(out self, var it: Self.It):\n"
        "        self.it = it^\n"
        "def wrap_iter(var it: Some[Iterator]) -> IterHolder[type_of(it)]:\n"
        "    return IterHolder(it^)\n"
        "def use_overloads(dir: String, name: String) -> Int:\n"
        "    var xs = List[String]()\n"
        '    xs.extend(["/tmp", "/var/tmp"])\n'
        "    var p = Path(dir) / name\n"
        "    _ = p\n"
        "    var nums = List[Int]()\n"
        "    nums.append(7)\n"
        "    return nums[0]\n"
    )
    var r_pos = _check_src(pos_src, "t4b5_trait_init_wild_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: wrong argument type to `Self(copy=...)` inside trait default method fails
    var neg_src = String(
        "trait BadClone:\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        ...\n"
        "    def bad_clone(self) -> Self:\n"
        "        return Self(copy=42)\n"
    )
    var r_neg = _check_src(neg_src, "t4b5_trait_init_wild_neg.mojo")
    assert_true(r_neg[0] != 0)


def test_t4b5_variadic_pack_len_and_linear_soundness() raises:
    # Positive: `args.__len__()` on variadic pack valid in parameter list;
    # `MaybeUninit[T]` in generic wrapper does not emit spurious E-LINEAR-ABANDONED.
    var pos_src = String(
        "from std.memory import MaybeUninit\n"
        "struct Fixed[n: Int]:\n"
        "    var v: Int\n"
        "    def __init__(out self):\n"
        "        self.v = Self.n\n"
        "def make_fixed[*Ts: Intable](\n"
        "    *args: *Ts, out result: Fixed[args.__len__()]\n"
        "):\n"
        "    result = Fixed[args.__len__()]()\n"
        "def init_maybe[T: Movable](var val: T) -> MaybeUninit[T]:\n"
        "    var slot = MaybeUninit[T]()\n"
        "    slot.write(val^)\n"
        "    return slot\n"
    )
    var r_pos = _check_src(pos_src, "t4b5_vp_maybe_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: runtime `Int` variable still rejected in parameter list
    var neg_rt = String(
        "struct Fixed2[n: Int]:\n"
        "    var v: Int\n"
        "def bad_rt(k: Int) -> Fixed2[k]:\n"
        "    return Fixed2[k](0)\n"
    )
    var r_rt = _check_src(neg_rt, "t4b5_vp_rt_neg.mojo")
    assert_true(r_rt[0] != 0)

    # Negative 2: abandoning linear `T: AnyType` still emits `E-LINEAR-ABANDONED`
    var neg_lin = String("def abandon[T: AnyType](var x: T):\n    pass\n")
    var r_lin = _check_src(neg_lin, "t4b5_vp_lin_neg.mojo")
    assert_true(r_lin[0] != 0)
    assert_true(_has_code(r_lin[2], "E-LINEAR-ABANDONED"))


def test_t4b5_iterator_conformance_and_tuple_for_destructure() raises:
    # Positive: generic Iterator with `comptime Element = Self.T` conforms cleanly
    # and tuple-yielding `for a, b in ...` destructures without error.
    var pos_src = String(
        "struct PairIter(Iterator, Movable):\n"
        "    comptime Element = Tuple[Int, Int]\n"
        "    var left: Int\n"
        "    def __init__(out self, n: Int):\n"
        "        self.left = n\n"
        "    def __iter__(var self) -> Self:\n"
        "        return self^\n"
        "    def __next__(mut self) raises StopIteration -> Self.Element:\n"
        "        if self.left <= 0:\n"
        "            raise StopIteration()\n"
        "        self.left -= 1\n"
        "        return (self.left, self.left + 1)\n"
        "def sum_pairs() -> Int:\n"
        "    var total = 0\n"
        "    for a, b in PairIter(3):\n"
        "        total += a + b\n"
        "    return total\n"
    )
    var r_pos = _check_src(pos_src, "t4b5_iter_tuple_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: struct declaring `MyIter` without `__next__` still fails trait check
    var neg_src = String(
        "trait MyIter:\n"
        "    comptime Element: AnyType\n"
        "    def __next__(mut self) raises StopIteration -> Self.Element:\n"
        "        ...\n"
        "struct BrokenIter(MyIter, Movable):\n"
        "    comptime Element = Int\n"
        "    var left: Int\n"
    )
    var r_neg = _check_src(neg_src, "t4b5_iter_tuple_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "missing-trait-requirement"))


def test_t4b6b_contextual_enum_param_and_param_fn_callee() raises:
    # Positive 1: contextual enum member `.acquire`/`.release` inside `[...]` param args
    var pos_enum = String(
        "from std.atomic import Atomic\n"
        "def load_acq(ptr: MutPointer[Int, _]) -> Int:\n"
        "    return Atomic.load[ordering=.acquire](ptr)\n"
    )
    var r_pe = _check_src(pos_enum, "t4b6b_ctx_enum_pos.mojo")
    assert_equal(r_pe[0], 0)
    assert_equal(r_pe[1], 0)

    # Negative 1: invalid contextual enum member inside `[...]` param arg rejected
    var neg_enum = String(
        "from std.atomic import Atomic\n"
        "def bad_load(ptr: MutPointer[Int, _]) -> Int:\n"
        "    return Atomic.load[ordering=.not_a_real_ordering](ptr)\n"
    )
    var r_ne = _check_src(neg_enum, "t4b6b_ctx_enum_neg.mojo")
    assert_true(r_ne[0] != 0)

    # Positive 2: calling parametric function-type value `hook[count, type]()`
    var pos_fn = String(
        "comptime HookFn = def[count: Int, type: AnyType]() thin ->"
        " Pointer[type, MutUntrackedOrigin]\n"
        "def run_hook[count: Int, type: AnyType](hook: HookFn) ->"
        " Pointer[type, MutUntrackedOrigin]:\n"
        "    return hook[count, type]()\n"
    )
    var r_pf = _check_src(pos_fn, "t4b6b_param_fn_pos.mojo")
    assert_equal(r_pf[0], 0)
    assert_equal(r_pf[1], 0)

    # Negative 2: concrete return type mismatch on parametric function-type call rejected
    var neg_fn = String(
        "comptime HookFn = def[count: Int, type: AnyType]() thin ->"
        " Pointer[type, MutUntrackedOrigin]\n"
        "def bad_hook(hook: HookFn) -> Int:\n"
        "    return hook[4, Int]()\n"
    )
    var r_nf = _check_src(neg_fn, "t4b6b_param_fn_neg.mojo")
    assert_true(r_nf[0] != 0)
    assert_true(_has_code(r_nf[2], "implicit-convert-disallowed"))


def test_t4b6b_reflect_fields_and_sizeof_disambiguation() raises:
    # Positive: deterministic `reflect[T].field_names()` and `size_of` type vs DType overloads
    var pos_src = String(
        "from std.reflection import reflect\n"
        "from std.sys import size_of, bit_width_of\n"
        "struct Pair:\n"
        "    var a: Int\n"
        "    var b: Float64\n"
        "def check_sizes[dt: DType]() -> Int:\n"
        "    comptime s_u16 = size_of[UInt16]()\n"
        "    comptime s_dt = size_of[dt]()\n"
        "    comptime bw_dt = bit_width_of[dt]()\n"
        "    comptime names = reflect[Pair].field_names()\n"
        "    _ = names\n"
        "    return s_u16 + s_dt + bw_dt\n"
    )
    var r_pos = _check_src(pos_src, "t4b6b_reflect_sizeof_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: mismatched static Array length still rejected
    var neg_src = String(
        "from std.collections import Array\n"
        "def bad_arr() -> Array[Int, 3]:\n"
        "    var a = Array[Int, 2](fill=0)\n"
        "    return a^\n"
    )
    var r_neg = _check_src(neg_src, "t4b6b_reflect_sizeof_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_t4b6b_pop_array_member_alias_and_trp_maybe_uninit() raises:
    # Positive 1: `.mojoc` member alias (`_mlir_lit_ref`) inside generic `POPArrayType`
    var pos_var = String(
        "struct _MLIR:\n"
        "    comptime POPArrayType[size: __mlir_type.index, elt_type: AnyType]"
        " = __mlir_type[`!pop.array<`, size, `, `, elt_type, `>`]\n"
        "struct Holder[T: AnyType, origin: Origin]:\n"
        "    comptime _EltPtr = Pointer[Self.T, Self.origin]\n"
        "    def __init__[size: __mlir_type.index, container_origin:"
        " ImmOrigin](\n"
        "        out self,\n"
        "        value: Pointer[_MLIR.POPArrayType[size,"
        " Self._EltPtr._mlir_lit_ref], container_origin]._mlir_lit_ref,\n"
        "    ):\n"
        "        var array_up = Pointer(to=Pointer(_mlir_value=value)[])\n"
        "        var elt_ptr = Pointer[_, ImmUntrackedOrigin](\n"
        "            _mlir_value=__mlir_op.`pop.array.gep`(\n"
        "                array_up._get_kgen_pointer(),\n"
        "                Int(0)._mlir_value,\n"
        "            )\n"
        "        ).unsafe_bitcast[Self._EltPtr]()\n"
        "        _ = elt_ptr\n"
    )
    var r_pv = _check_src(pos_var, "t4b6b_pop_array_pos.mojo")
    assert_equal(r_pv[0], 0)
    assert_equal(r_pv[1], 0)

    # Positive 2: `MaybeUninit[Self._DevT]` with `: TrivialRegisterPassable` is trivially deinitable
    var pos_mu = String(
        "from std.memory import MaybeUninit\n"
        "struct RegBox[T: TrivialRegisterPassable]:\n"
        "    comptime _DevT: TrivialRegisterPassable = Self.T\n"
        "    def use_slot(self):\n"
        "        var slot = MaybeUninit[Self._DevT]()\n"
        "        _ = slot.unsafe_ptr()\n"
    )
    var r_pmu = _check_src(pos_mu, "t4b6b_trp_maybe_pos.mojo")
    assert_equal(r_pmu[0], 0)
    assert_equal(r_pmu[1], 0)

    # Negative: `MaybeUninit[Self._AnyT]` with `: AnyType` still emits `E-LINEAR-ABANDONED`
    var neg_mu = String(
        "from std.memory import MaybeUninit\n"
        "struct AnyBox[T: AnyType]:\n"
        "    comptime _AnyT: AnyType = Self.T\n"
        "    def leak_slot(self):\n"
        "        var slot = MaybeUninit[Self._AnyT]()\n"
        "        _ = slot.unsafe_ptr()\n"
    )
    var r_nmu = _check_src(neg_mu, "t4b6b_trp_maybe_neg.mojo")
    assert_true(r_nmu[0] != 0)
    assert_true(_has_code(r_nmu[2], "E-LINEAR-ABANDONED"))


def test_t4b6b_wildcard_span_origin_and_immut_mutation_guard() raises:
    # Positive: wildcard `Span[UInt8, _]` return type preserves `self.origin`,
    # and `ImmSpan(xs)` converts cleanly to `ImmSpan[Int, _]`
    var pos_src = String(
        "def keep_origin(s: Span[UInt8, _]) -> Span[UInt8, s.origin]:\n"
        "    return s\n"
        "def takes_imm(s: ImmSpan[Int, _]):\n"
        "    _ = s\n"
        "def call_imm():\n"
        "    var xs = List[Int]()\n"
        "    var s1: ImmSpan[Int, _] = ImmSpan(xs)\n"
        "    takes_imm(ImmSpan(xs))\n"
        "    takes_imm(s1)\n"
    )
    var r_pos = _check_src(pos_src, "t4b6b_wild_span_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: mutating through an immutable `ImmPointer` is rejected
    var neg_src = String(
        "def bad_write(p: ImmPointer[Int, _]):\n    p[] = 42\n"
    )
    var r_neg = _check_src(neg_src, "t4b6b_wild_span_neg.mojo")
    assert_true(r_neg[0] != 0)

    # Negative 2: mismatched element type `ImmSpan(List[Int])` -> `ImmSpan[String, _]` rejected
    var neg_imm = String(
        "def takes_str_imm(s: ImmSpan[String, _]):\n"
        "    _ = s\n"
        "def bad_imm():\n"
        "    var xs = List[Int]()\n"
        "    takes_str_imm(ImmSpan(xs))\n"
    )
    var r_nimm = _check_src(neg_imm, "t4b6b_wild_imm_neg.mojo")
    assert_true(r_nimm[0] != 0)
    assert_true(_has_code(r_nimm[2], "type-mismatch"))


def test_t4b7_coordlike_assoc_witness_and_typelist_bounds() raises:
    # Positive: trait with associated `comptime` aliases (`DTYPE: DType`,
    # `ParamListType: TypeList[Trait=MyCoord, _]`) satisfied by generic struct
    # aliases (`Self.dt`, `TypeList[Trait=MyCoord, Self]`), plus witness check.
    var pos_src = String(
        "from std.builtin.variadics import TypeList\n"
        "trait MyCoord(Intable, TrivialRegisterPassable):\n"
        "    comptime DTYPE: DType\n"
        "    comptime ParamListType: TypeList[Trait=MyCoord, _]\n"
        "    def value(self) -> Scalar[Self.DTYPE]:\n"
        "        ...\n"
        "struct MyScalar[dt: DType](MyCoord):\n"
        "    comptime DTYPE = Self.dt\n"
        "    comptime ParamListType = TypeList[Trait=MyCoord, Self]\n"
        "    var v: Scalar[Self.dt]\n"
        "    def __init__(out self, v: Scalar[Self.dt]):\n"
        "        self.v = v\n"
        "    def value(self) -> Scalar[Self.dt]:\n"
        "        return self.v\n"
        "    def __int__(self) -> Int:\n"
        "        return Int(self.v)\n"
        "def accept_coord[C: MyCoord](c: C) -> Int:\n"
        "    return Int(c)\n"
        "def use_coords() -> Int:\n"
        "    var a = MyScalar[DType.int32](7)\n"
        "    return accept_coord(a)\n"
    )
    var r_pos = _check_src(pos_src, "t4b7_coord_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: struct with wrong witness return type fails trait conformance
    var neg_witness = String(
        "from std.builtin.variadics import TypeList\n"
        "trait MyCoord(Intable, TrivialRegisterPassable):\n"
        "    comptime DTYPE: DType\n"
        "    comptime ParamListType: TypeList[Trait=MyCoord, _]\n"
        "    def value(self) -> Scalar[Self.DTYPE]:\n"
        "        ...\n"
        "struct BadScalar[dt: DType](MyCoord):\n"
        "    comptime DTYPE = Self.dt\n"
        "    comptime ParamListType = TypeList[Trait=MyCoord, Self]\n"
        "    def value(self) -> Float64:\n"
        "        return 0.0\n"
        "    def __int__(self) -> Int:\n"
        "        return 0\n"
    )
    var r_nw = _check_src(neg_witness, "t4b7_coord_neg_witness.mojo")
    assert_true(r_nw[0] != 0)
    assert_true(_has_code(r_nw[2], "missing-trait-requirement"))

    # Negative 2: calling raising `__int__` on `IntableRaising` without `raises`
    # still emits `E-UNHANDLED-RAISES`
    var neg_raises = String(
        "def bad_no_raises[T: IntableRaising](x: T) -> Int:\n"
        "    return Int(x)\n"
    )
    var r_nr = _check_src(neg_raises, "t4b7_coord_neg_raises.mojo")
    assert_true(r_nr[0] != 0)
    assert_true(_has_code(r_nr[2], "E-UNHANDLED-RAISES"))


def test_t4b7_pointer_origin_mutability_and_self_alias_param() raises:
    # Positive 1: `ref[self._ptr.origin]` on `MutPointer[..., MutUntrackedOrigin]`
    # preserves mutability for calling `mut self` methods even on immutable `self`
    var pos_mut = String(
        "struct Counter:\n"
        "    var n: Int\n"
        "    def bump(mut self) -> Int:\n"
        "        self.n += 1\n"
        "        return self.n\n"
        "struct BoxHolder:\n"
        "    var _ptr: MutPointer[Counter, MutUntrackedOrigin]\n"
        "    def _counter(self) -> ref[self._ptr.origin] Counter:\n"
        "        return self._ptr[]\n"
        "    def inc(self) -> Int:\n"
        "        return self._counter().bump()\n"
    )
    var r_pm = _check_src(pos_mut, "t4b7_mut_untracked_pos.mojo")
    assert_equal(r_pm[0], 0)
    assert_equal(r_pm[1], 0)

    # Positive 2: `comptime Element = Self.ElementType` inside generic struct
    # matches `Pointer[Self.ElementType, ...]` cleanly without origin_field mismatch
    var pos_alias = String(
        "struct Iter[ElementType: Copyable, orig: Origin]:\n"
        "    comptime Element = Self.ElementType\n"
        "    var ptr: Pointer[Self.ElementType, Self.orig]\n"
        "    def __init__(out self, p: Pointer[Self.Element, Self.orig]):\n"
        "        self.ptr = p\n"
        "def make_iter[T: Copyable, o: Origin](\n"
        "    p: Pointer[T, o]\n"
        ") -> Iter[T, o]:\n"
        "    return Iter[T, o](p)\n"
    )
    var r_pa = _check_src(pos_alias, "t4b7_self_alias_pos.mojo")
    assert_equal(r_pa[0], 0)
    assert_equal(r_pa[1], 0)

    # Negative: `ref[self._ptr.origin]` on `ImmPointer[..., ImmUntrackedOrigin]`
    # MUST reject calling a `mut self` method with `E-MUTATE-IMMUTABLE`
    var neg_imm = String(
        "struct Counter:\n"
        "    var n: Int\n"
        "    def bump(mut self) -> Int:\n"
        "        self.n += 1\n"
        "        return self.n\n"
        "struct ImmHolder:\n"
        "    var _ptr: ImmPointer[Counter, ImmUntrackedOrigin]\n"
        "    def _counter(self) -> ref[self._ptr.origin] Counter:\n"
        "        return self._ptr[]\n"
        "    def bad_inc(self) -> Int:\n"
        "        return self._counter().bump()\n"
    )
    var r_ni = _check_src(neg_imm, "t4b7_imm_untracked_neg.mojo")
    assert_true(r_ni[0] != 0)
    assert_true(_has_code(r_ni[2], "E-MUTATE-IMMUTABLE"))


def test_t4b7_array_sizeof_simd_and_scalar_cast_preservation() raises:
    # Positive 1: `Array` size param arithmetic using `size_of[UInt16/UInt32]()`
    # folds canonically to match concrete `Array[UInt8, 10]`, and `Byte(ord(...))`
    # / `UInt8(ord(...))` preserves `Byte`/`UInt8` scalar type in SIMD/sub ops.
    var pos_src = String(
        "from std.collections import Array\nfrom std.sys import"
        ' size_of\ncomptime NL_BYTE = Byte(ord("\\n"))\ncomptime ZERO_BYTE ='
        ' UInt8(ord("0"))\ndef make_pad() -> Array[UInt8, 16 -'
        " size_of[UInt16]() - size_of[UInt32]()]:\n    var a = Array[UInt8,"
        " 10](fill=0)\n    return a^\ndef check_bytes(v: SIMD[DType.uint8, 16],"
        " b: UInt8) -> UInt8:\n    _ = v.eq(NL_BYTE)\n    return b -"
        " ZERO_BYTE\n"
    )
    var r_pos = _check_src(pos_src, "t4b7_sizeof_cast_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: wrong static `Array` size (`16 - size_of[UInt16]() == 14 != 10`)
    # is still soundly rejected with `type-mismatch`
    var neg_src = String(
        "from std.collections import Array\n"
        "from std.sys import size_of\n"
        "comptime BAD_N = 16 - size_of[UInt16]()\n"
        "def bad_pad() -> Array[UInt8, BAD_N]:\n"
        "    var a = Array[UInt8, 10](fill=0)\n"
        "    return a^\n"
    )
    var r_neg = _check_src(neg_src, "t4b7_sizeof_cast_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_t4b7_trait_assoc_downcast_projection_identity() raises:
    # Positive: trait associated `comptime` alias initialized with `downcast[reflect[Self]..., Trait]`
    # preserves identical `type_projection(Trait, Alias, INVALID)` in both
    # expression position and signature/type position (`MaybeUninit[Self._Field]`)
    var pos_src = String(
        "from std.builtin.rebind import downcast\n"
        "from std.memory import MaybeUninit\n"
        "trait MyNiche:\n"
        "    @staticmethod\n"
        "    def count() -> Int:\n"
        "        ...\n"
        "    @staticmethod\n"
        "    def inspect(mem: ImmPointer[MaybeUninit[Self], _]) -> Int:\n"
        "        ...\n"
        "trait MyFieldNiche(MyNiche):\n"
        "    comptime _FieldName: __mlir_type.`!kgen.string`\n"
        "    comptime _Field: MyNiche = downcast[\n"
        "        reflect[Self].field[StringLiteral[Self._FieldName]()].T,\n"
        "        MyNiche,\n"
        "    ]\n"
        "    @staticmethod\n"
        "    def _field_ptr[o: Origin, //](\n"
        "        mem: Pointer[MaybeUninit[Self], o]\n"
        "    ) -> Pointer[MaybeUninit[Self._Field], o]:\n"
        "        return mem.unsafe_bitcast[MaybeUninit[Self._Field]]()\n"
        "    @staticmethod\n"
        "    def count() -> Int:\n"
        "        return Self._Field.count()\n"
        "    @staticmethod\n"
        "    def inspect(mem: ImmPointer[MaybeUninit[Self], _]) -> Int:\n"
        "        return Self._Field.inspect(Self._field_ptr(mem))\n"
    )
    var r_pos = _check_src(pos_src, "t4b7_downcast_proj_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative: passing `Pointer[MaybeUninit[Int], ...]` to `Self._Field.inspect(...)`
    # is soundly rejected with `type-mismatch`
    var neg_src = String(
        "from std.builtin.rebind import downcast\n"
        "from std.memory import MaybeUninit\n"
        "trait MyNiche:\n"
        "    @staticmethod\n"
        "    def inspect(mem: ImmPointer[MaybeUninit[Self], _]) -> Int:\n"
        "        ...\n"
        "trait MyFieldNiche(MyNiche):\n"
        "    comptime _FieldName: __mlir_type.`!kgen.string`\n"
        "    comptime _Field: MyNiche = downcast[\n"
        "        reflect[Self].field[StringLiteral[Self._FieldName]()].T,\n"
        "        MyNiche,\n"
        "    ]\n"
        "    @staticmethod\n"
        "    def inspect(mem: ImmPointer[MaybeUninit[Self], _]) -> Int:\n"
        "        var wrong = mem.unsafe_bitcast[MaybeUninit[Int]]()\n"
        "        return Self._Field.inspect(wrong)\n"
    )
    var r_neg = _check_src(neg_src, "t4b7_downcast_proj_neg.mojo")
    assert_true(r_neg[0] != 0)
    assert_true(_has_code(r_neg[2], "type-mismatch"))


def test_t4b_r2_gap1_typelist_tuple_trait_bounds() raises:
    # GAP1a: `*Ts: FloatableRaising` passed to `Float64(t[0])` must select
    # raising overload and emit `E-UNHANDLED-RAISES`
    var g1a = String(
        "def bad[*Ts: FloatableRaising](t: Tuple[*Ts]) -> Float64:\n"
        "    return Float64(t[0])\n"
    )
    var r1a = _check_src(g1a, "t4b_r2_gap1a.mojo")
    assert_true(r1a[0] != 0)
    assert_true(_has_code(r1a[2], "E-UNHANDLED-RAISES"))

    # GAP1b: overloaded `[T: Intable]` vs `[T: IntableRaising] raises` with
    # `*Ts: IntableRaising` must reject non-raising and emit `E-UNHANDLED-RAISES`
    var g1b = String(
        "def conv[T: Intable](x: T) -> Int:\n"
        "    return Int(x)\n"
        "def conv[T: IntableRaising](x: T) raises -> Int:\n"
        "    return Int(x)\n"
        "def bad[*Ts: IntableRaising](t: Tuple[*Ts]) -> Int:\n"
        "    return conv(t[0])\n"
    )
    var r1b = _check_src(g1b, "t4b_r2_gap1b.mojo")
    assert_true(r1b[0] != 0)
    assert_true(_has_code(r1b[2], "E-UNHANDLED-RAISES"))

    # GAP1c: unrelated trait bound `TraitB` on `t[0]` (`*Ts: TraitA`) rejected
    var g1c = String(
        "trait TraitA:\n"
        "    pass\n"
        "trait TraitB:\n"
        "    pass\n"
        "def takes_b[U: TraitB](x: U):\n"
        "    pass\n"
        "def bad[*Ts: TraitA](t: Tuple[*Ts]):\n"
        "    takes_b(t[0])\n"
    )
    var r1c = _check_src(g1c, "t4b_r2_gap1c.mojo")
    assert_true(r1c[0] != 0)
    assert_true(_has_code(r1c[2], "trait-not-implemented"))

    # Positive control: `*Ts: Intable` / `*Ts: Floatable` cleanly satisfy
    # non-raising `Int(t[0])` / `Float64(t[0])`
    var pos = String(
        "struct MyFloat(Floatable, Movable):\n"
        "    var v: Float64\n"
        "    def __init__(out self, v: Float64):\n"
        "        self.v = v\n"
        "    def __float__(self) -> Float64:\n"
        "        return self.v\n"
        "def good_i[*Ts: Intable](t: Tuple[*Ts]) -> Int:\n"
        "    return Int(t[0])\n"
        "def good_f[*Ts: Floatable](t: Tuple[*Ts]) -> Float64:\n"
        "    return Float64(t[0])\n"
        "def main():\n"
        "    _ = good_i(Tuple(1, 2))\n"
        "    _ = good_f(Tuple(MyFloat(1.5)))\n"
    )
    var r_pos = _check_src(pos, "t4b_r2_gap1_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t4b_r2_gap2_copyable_synthesized_field_validation() raises:
    var nocopy_hdr = String(
        "struct NoCopy(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
    )
    # GAP2a: `@fieldwise_init struct BadCopy(Copyable)` with non-copyable field
    var g2a = nocopy_hdr + String(
        "@fieldwise_init\nstruct BadCopy(Copyable):\n    var a: NoCopy\n"
    )
    var r2a = _check_src(g2a, "t4b_r2_gap2a.mojo")
    assert_true(r2a[0] != 0)
    assert_true(_has_code(r2a[2], "missing-trait-requirement"))

    # GAP2b: `@fieldwise_init struct BadImpCopy(ImplicitlyCopyable)` w/ NoCopy
    var g2b = nocopy_hdr + String(
        "@fieldwise_init\n"
        "struct BadImpCopy(ImplicitlyCopyable):\n"
        "    var a: NoCopy\n"
    )
    var r2b = _check_src(g2b, "t4b_r2_gap2b.mojo")
    assert_true(r2b[0] != 0)
    assert_true(_has_code(r2b[2], "missing-trait-requirement"))

    # GAP2c: non-`@fieldwise_init` struct with non-copyable field
    var g2c = nocopy_hdr + String(
        "struct BadCopyNoInit(Copyable):\n    var a: NoCopy\n"
    )
    var r2c = _check_src(g2c, "t4b_r2_gap2c.mojo")
    assert_true(r2c[0] != 0)
    assert_true(_has_code(r2c[2], "missing-trait-requirement"))

    # GAP2d: linear (`@explicit_destroy`) field inside `Copyable` struct
    var g2d = String(
        '@explicit_destroy("must destroy")\n'
        "struct Lin(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def destroy(deinit self):\n"
        "        pass\n"
        "struct BadCopyLin(Copyable):\n"
        "    var a: Lin\n"
    )
    var r2d = _check_src(g2d, "t4b_r2_gap2d.mojo")
    assert_true(r2d[0] != 0)
    assert_true(_has_code(r2d[2], "missing-trait-requirement"))

    # GAP2e: `Copyable`-only field inside `ImplicitlyCopyable` struct
    var g2e = String(
        "struct CopyOnly(Copyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "struct BadImpFromCopy(ImplicitlyCopyable):\n"
        "    var a: CopyOnly\n"
    )
    var r2e = _check_src(g2e, "t4b_r2_gap2e.mojo")
    assert_true(r2e[0] != 0)
    assert_true(_has_code(r2e[2], "missing-trait-requirement"))

    # GAP2f: generic struct claiming unconditional `Copyable` with `T: Movable`
    var g2f = String(
        "struct Wrap[T: Movable](Copyable):\n    var inner: Self.T\n"
    )
    var r2f = _check_src(g2f, "t4b_r2_gap2f.mojo")
    assert_true(r2f[0] != 0)
    assert_true(_has_code(r2f[2], "missing-trait-requirement"))

    # Positive controls: valid Copyable, conditional Copyable, and explicit copy ctor
    var pos = nocopy_hdr + String(
        "@fieldwise_init\n"
        "struct GoodCopy(Copyable):\n"
        "    var x: Int\n"
        "    var s: String\n"
        "struct CondWrap[T: Movable](\n"
        "    Copyable where conforms_to(T, Copyable)\n"
        "):\n"
        "    var inner: Self.T\n"
        "struct ExplicitCopy(Copyable):\n"
        "    var a: NoCopy\n"
        "    def __init__(out self, x: Int):\n"
        "        self.a = NoCopy(x)\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        self.a = NoCopy(copy.a.x)\n"
    )
    var r_pos = _check_src(pos, "t4b_r2_gap2_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t4b_r2_gap3_linear_abandonment_assoc_select_maybeuninit() raises:
    var lin_hdr = String(
        'struct Lin(not Deinitable else "must close", Movable):\n'
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def close(deinit self):\n"
        "        pass\n\n"
    )
    # GAP3a: trait associated type without `Deinitable` bound abandoned
    var g3a = String(
        "trait HasElem:\n"
        "    comptime Elem: Movable\n"
        "def bad[T: HasElem](var x: T.Elem):\n"
        "    pass\n"
    )
    var r3a = _check_src(g3a, "t4b_r2_gap3a.mojo")
    assert_true(r3a[0] != 0)
    assert_true(_has_code(r3a[2], "E-LINEAR-ABANDONED"))

    # GAP3b: conditional `select` type alias with linear branch abandoned
    var g3b = lin_hdr + String(
        "comptime Sel[c: Bool] = Int if c else Lin\n"
        "def bad[c: Bool](var x: Sel[c]):\n"
        "    pass\n"
    )
    var r3b = _check_src(g3b, "t4b_r2_gap3b.mojo")
    assert_true(r3b[0] != 0)
    assert_true(_has_code(r3b[2], "E-LINEAR-ABANDONED"))

    # GAP3c: `MaybeUninit[Lin]` abandoned without explicit destruction
    var g3c = (
        String("from std.memory import MaybeUninit\n")
        + lin_hdr
        + String("def bad():\n    var m = MaybeUninit[Lin]()\n")
    )
    var r3c = _check_src(g3c, "t4b_r2_gap3c.mojo")
    assert_true(r3c[0] != 0)
    assert_true(_has_code(r3c[2], "E-LINEAR-ABANDONED"))

    # Positive controls: `MaybeUninit[Int]`, `Deinitable` assoc type,
    # `where conforms_to(T.Elem, Deinitable)`, and entry `comptime assert`
    var pos = String(
        "from std.memory import MaybeUninit\n"
        "trait DeinitElem:\n"
        "    comptime Elem: Deinitable & Movable\n"
        "trait PlainElem:\n"
        "    comptime Elem: Movable\n"
        "struct WrapElem[I: PlainElem]:\n"
        "    comptime Element = Self.I.Elem\n"
        "    def discard_it(self, flag: Bool, var x: Self.I.Elem):\n"
        "        comptime assert conforms_to(Self.Element, Deinitable)\n"
        "        if flag:\n"
        "            _ = x^\n"
        "        else:\n"
        "            _ = x^\n"
        "def ok_mu():\n"
        "    var m = MaybeUninit[Int]()\n"
        "    _ = m\n"
        "def ok_deinit[T: DeinitElem](var x: T.Elem):\n"
        "    pass\n"
        "def ok_where[T: PlainElem](var x: T.Elem) where conforms_to(\n"
        "    T.Elem, Deinitable\n"
        "):\n"
        "    pass\n"
    )
    var r_pos = _check_src(pos, "t4b_r2_gap3_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t4b_r2_gap4_gap5_std_package_gating() raises:
    # GAP4a: user-defined `struct Optional` must not match `.None`
    var g4a = String(
        "struct Optional[T: Movable](ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "def f() -> Int:\n"
        "    comptime o = Optional[Int](1)\n"
        "    comptime if case .None = o:\n"
        "        return 0\n"
        "    return 1\n"
    )
    var r4a = _check_src(g4a, "t4b_r2_gap4a.mojo")
    assert_true(r4a[0] != 0)

    # GAP4b: user-defined `struct NoneType` must not match `.None`
    var g4b = String(
        "struct NoneType(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "def f() -> Int:\n"
        "    comptime o = NoneType(1)\n"
        "    comptime if case .None = o:\n"
        "        return 0\n"
        "    return 1\n"
    )
    var r4b = _check_src(g4b, "t4b_r2_gap4b.mojo")
    assert_true(r4b[0] != 0)

    # REV1: user-defined `struct Optional` must not match `.Some(v)`
    var rev1 = String(
        "struct Optional(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "comptime BAD = Optional(7)\n"
        "def main():\n"
        "    comptime if case .Some(v) = BAD:\n"
        "        _ = v\n"
    )
    var r_rev1 = _check_src(rev1, "t4b_r2_rev1.mojo")
    assert_true(r_rev1[0] != 0)

    # GAP5: user-defined `struct DType` must not fold to std `DType`
    var g5 = String(
        "struct DType(ImplicitlyCopyable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "comptime D: Int = DType(1)\n"
    )
    var r5 = _check_src(g5, "t4b_r2_gap5.mojo")
    assert_true(r5[0] != 0)

    # REV2: user-defined `def DType(d: StdDType) -> String` must not fold to StdDType
    var rev2 = String(
        "from std.builtin.dtype import DType as StdDType\n"
        "def DType(d: StdDType) -> String:\n"
        '    return "hijacked"\n'
        "def takes_dt[dt: StdDType]() -> Int:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = takes_dt[DType(StdDType.int32)]()\n"
    )
    var r_rev2 = _check_src(rev2, "t4b_r2_rev2.mojo")
    assert_true(r_rev2[0] != 0)

    # User-shadowed `trait AnyType` must not be treated as unbounded std AnyType
    var user_any = String(
        "trait AnyType:\n"
        "    def tag(self) -> Int:\n"
        "        ...\n"
        "trait NeedB:\n"
        "    pass\n"
        "def takes_b[U: NeedB](x: U):\n"
        "    pass\n"
        "def bad[T: AnyType](x: T):\n"
        "    takes_b(x)\n"
    )
    var r_any = _check_src(user_any, "t4b_r2_user_anytype.mojo")
    assert_true(r_any[0] != 0)

    # User-shadowed `struct FloatLiteral` must not inherit std FloatLiteral unary ops
    var user_fl = String(
        "struct FloatLiteral:\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "def bad(f: FloatLiteral):\n"
        "    _ = -f\n"
    )
    var r_fl = _check_src(user_fl, "t4b_r2_user_floatlit.mojo")
    assert_true(r_fl[0] != 0)

    # Positive control: real std Optional & DType continue to work cleanly
    var pos = String(
        "def ok_opt() -> Int:\n"
        "    comptime o = Optional[Int](42)\n"
        "    comptime if case .Some(v) = o:\n"
        "        return v\n"
        "    return 0\n"
        "def takes_dt[dt: DType]() -> Int:\n"
        "    return 1\n"
        "def main():\n"
        "    _ = ok_opt()\n"
        "    _ = takes_dt[DType.int32]()\n"
    )
    var r_pos = _check_src(pos, "t4b_r2_gap4_gap5_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t4b_r2_gap6_parametric_fn_param_checking() raises:
    # G6a: wrong concrete arg/return types on instantiated parametric fn
    var g6a = String(
        "def takes_fn[F: def(Int) -> Int](f: F) -> Int:\n"
        "    return f(1)\n"
        "def wrong[T: Intable](s: String) -> Bool:\n"
        "    return True\n"
        "def main():\n"
        "    _ = takes_fn(wrong[Int])\n"
    )
    var r6a = _check_src(g6a, "t4b_r2_gap6a.mojo")
    assert_true(r6a[0] != 0)

    # G6b: raising fn must not satisfy non-raising fn bound
    var g6b = String(
        "def takes_fn[F: def(Int) -> Int](f: F) -> Int:\n"
        "    return f(1)\n"
        "def r_fn[T: Intable](x: Int) raises -> Int:\n"
        "    return x\n"
        "def main():\n"
        "    _ = takes_fn(r_fn[Int])\n"
    )
    var r6b = _check_src(g6b, "t4b_r2_gap6b.mojo")
    assert_true(r6b[0] != 0)

    # G6c: parametric fn bound `def[T: AnyType](Int) -> Int` rejects wrong concrete arg/ret
    var g6c = String(
        "def takes_fn[F: def[T: AnyType](Int) -> Int]() -> Int:\n"
        "    return 0\n"
        "def bad_f[T: AnyType](s: String) -> Bool:\n"
        "    return True\n"
        "def main():\n"
        "    _ = takes_fn[bad_f]()\n"
    )
    var r6c = _check_src(g6c, "t4b_r2_gap6c.mojo")
    assert_true(r6c[0] != 0)

    # G6d: parametric fn bound rejects raising fn
    var g6d = String(
        "def takes_fn[F: def[T: AnyType](Int) -> Int]() -> Int:\n"
        "    return 0\n"
        "def bad_f[T: AnyType](x: Int) raises -> Int:\n"
        "    return x\n"
        "def main():\n"
        "    _ = takes_fn[bad_f]()\n"
    )
    var r6d = _check_src(g6d, "t4b_r2_gap6d.mojo")
    assert_true(r6d[0] != 0)

    # Positive controls: matching parametric & non-parametric fns
    var pos = String(
        "def takes_p[F: def[T: AnyType](Int) -> Int]() -> Int:\n"
        "    return 0\n"
        "def good_p[T: AnyType](x: Int) -> Int:\n"
        "    return x\n"
        "def takes_np[F: def(Int) -> Int]() -> Int:\n"
        "    return 0\n"
        "def good_np(x: Int) -> Int:\n"
        "    return x\n"
        "def main():\n"
        "    _ = takes_p[good_p]()\n"
        "    _ = takes_np[good_np]()\n"
    )
    var r_pos = _check_src(pos, "t4b_r2_gap6_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t4b_r3_gap1_anytype_pack_and_typelist_indexing() raises:
    # 1A-i: `*Ts: AnyType` tuple element passed to `TraitB`-bounded callee
    var g1a_i = String(
        "trait TraitB:\n"
        "    def bar(self) -> Int:\n"
        "        ...\n"
        "def takes_b[U: TraitB](x: U) -> Int:\n"
        "    return x.bar()\n"
        "def caller[*Ts: AnyType](t: Tuple[*Ts]) -> Int:\n"
        "    return takes_b(t[0])\n"
    )
    var r1a_i = _check_src(g1a_i, "t4b_r3_gap1a_i.mojo")
    assert_true(r1a_i[0] != 0)
    assert_true(_has_code(r1a_i[2], "trait-not-implemented"))

    # 1A-ii: `*Ts: AnyType` passed to `Float64(t[0])`, overloaded `conv(t[0])`,
    # and direct pack element `x: Ts[0]`
    var g1a_f64 = String(
        "def caller[*Ts: AnyType](t: Tuple[*Ts]) -> Float64:\n"
        "    return Float64(t[0])\n"
    )
    var r1a_f64 = _check_src(g1a_f64, "t4b_r3_gap1a_f64.mojo")
    assert_true(r1a_f64[0] != 0)

    var g1a_ov = String(
        "def conv[T: Intable](x: T) -> Int:\n"
        "    return Int(x)\n"
        "def conv[T: IntableRaising](x: T) raises -> Int:\n"
        "    return Int(x)\n"
        "def caller[*Ts: AnyType](t: Tuple[*Ts]) -> Int:\n"
        "    return conv(t[0])\n"
    )
    var r1a_ov = _check_src(g1a_ov, "t4b_r3_gap1a_ov.mojo")
    assert_true(r1a_ov[0] != 0)
    assert_true(_has_code(r1a_ov[2], "trait-not-implemented"))

    var g1a_ts0 = String(
        "trait TraitB:\n"
        "    def bar(self) -> Int:\n"
        "        ...\n"
        "def takes_b[U: TraitB](x: U) -> Int:\n"
        "    return x.bar()\n"
        "def bad[*Ts: AnyType](x: Ts[0]) -> Int:\n"
        "    return takes_b(x)\n"
    )
    var r1a_ts0 = _check_src(g1a_ts0, "t4b_r3_gap1a_ts0.mojo")
    assert_true(r1a_ts0[0] != 0)
    assert_true(_has_code(r1a_ts0[2], "trait-not-implemented"))

    # 1B-i: `TypeList[Trait=TraitA, _]` and `TypeList[Trait=TraitA & Copyable, _]`
    # element indexing `x: Ts[0]` rejected for `TraitB`
    var g1b_i = String(
        "from std.builtin.variadics import TypeList\ntrait TraitA:\n   "
        " pass\ntrait TraitB:\n    def bar(self) -> Int:\n        ...\ndef"
        " takes_b[U: TraitB](x: U) -> Int:\n    return x.bar()\ndef bad[Ts:"
        " TypeList[Trait=TraitA, _]](x: Ts[0]) -> Int:\n    return"
        " takes_b(x)\ndef bad_inter[Ts: TypeList[Trait=TraitA & Copyable,"
        " _]](x: Ts[0]) -> Int:\n    return takes_b(x)\n"
    )
    var r1b_i = _check_src(g1b_i, "t4b_r3_gap1b_i.mojo")
    assert_equal(r1b_i[0], 1)
    assert_equal(r1b_i[1], 2)
    assert_true(_has_code(r1b_i[2], "trait-not-implemented"))

    # 1B-ii: `TypeList[Trait=IntableRaising, _]` `x: Ts[0]` selects raising
    # overload and emits `E-UNHANDLED-RAISES`
    var g1b_ii = String(
        "from std.builtin.variadics import TypeList\n"
        "def conv[T: Intable](x: T) -> Int:\n"
        "    return Int(x)\n"
        "def conv[T: IntableRaising](x: T) raises -> Int:\n"
        "    return Int(x)\n"
        "def bad[Ts: TypeList[Trait=IntableRaising, _]](x: Ts[0]) -> Int:\n"
        "    return conv(x)\n"
    )
    var r1b_ii = _check_src(g1b_ii, "t4b_r3_gap1b_ii.mojo")
    assert_true(r1b_ii[0] != 0)
    assert_true(_has_code(r1b_ii[2], "E-UNHANDLED-RAISES"))

    # Positive controls: `*Ts: AnyType` -> `takes_any(t[0])`,
    # `TypeList[Trait=Intable, _]` -> `conv(x)`, and intersection `TraitA & TraitB`
    var pos = String(
        "from std.builtin.variadics import TypeList\ntrait TraitA:\n   "
        " pass\ntrait TraitB:\n    def bar(self) -> Int:\n        ...\ndef"
        " takes_any[U: AnyType](x: U) -> Int:\n    return 1\ndef takes_b[U:"
        " TraitB](x: U) -> Int:\n    return x.bar()\ndef conv[T: Intable](x: T)"
        " -> Int:\n    return Int(x)\ndef conv[T: IntableRaising](x: T) raises"
        " -> Int:\n    return Int(x)\ndef ok_any[*Ts: AnyType](t: Tuple[*Ts])"
        " -> Int:\n    return takes_any(t[0])\ndef ok_tl[Ts:"
        " TypeList[Trait=Intable, _]](x: Ts[0]) -> Int:\n    return"
        " conv(x)\ndef ok_inter[Ts: TypeList[Trait=TraitA & TraitB, _]](x:"
        " Ts[0]) -> Int:\n    return takes_b(x)\n"
    )
    var r_pos = _check_src(pos, "t4b_r3_gap1_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t4b_r3_gap2_cond_copyable_fields_and_explicit_copy_ctor() raises:
    var nc_hdr = String(
        "struct NoCopy(Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n\n"
    )
    # 2A-i: unconstrained `U` field under `Copyable where conforms_to(T, Copyable)`
    # and `ImplicitlyCopyable where conforms_to(T, ImplicitlyCopyable)`
    var g2a_copy = nc_hdr + String(
        "struct BadCond[T: Movable & Deinitable, U: Movable & Deinitable](\n"
        "    Copyable where conforms_to(T, Copyable)\n"
        "):\n"
        "    var a: Self.T\n"
        "    var b: Self.U\n"
        "    def __init__(out self, var a: Self.T, var b: Self.U):\n"
        "        self.a = a^\n"
        "        self.b = b^\n"
    )
    var r2a_copy = _check_src(g2a_copy, "t4b_r3_gap2a_copy.mojo")
    assert_true(r2a_copy[0] != 0)
    assert_true(_has_code(r2a_copy[2], "missing-trait-requirement"))

    var g2a_imp = String(
        "struct BadCondImp[T: Movable & Deinitable, U: Movable & Deinitable](\n"
        "    ImplicitlyCopyable where conforms_to(T, ImplicitlyCopyable)\n"
        "):\n"
        "    var a: Self.T\n"
        "    var b: Self.U\n"
        "    def __init__(out self, var a: Self.T, var b: Self.U):\n"
        "        self.a = a^\n"
        "        self.b = b^\n"
    )
    var r2a_imp = _check_src(g2a_imp, "t4b_r3_gap2a_imp.mojo")
    assert_true(r2a_imp[0] != 0)
    assert_true(_has_code(r2a_imp[2], "missing-trait-requirement"))

    # 2A-ii: `Copyable where True`, `where n > 0`, non-copyable `NoCopyWrap[Self.T]`,
    # `Tuple[Self.T, Self.U]`, and `Optional[Self.U]`
    var g2a_misc = String(
        "struct NoCopyWrap[T: Movable & Deinitable](Movable):\n"
        "    var v: Self.T\n"
        "    def __init__(out self, var v: Self.T):\n"
        "        self.v = v^\n"
        "struct BadTrue[T: Movable & Deinitable](Copyable where True):\n"
        "    var a: Self.T\n"
        "    def __init__(out self, var a: Self.T):\n"
        "        self.a = a^\n"
        "struct BadN[T: Movable & Deinitable, n: Int](Copyable where n > 0):\n"
        "    var a: Self.T\n"
        "    def __init__(out self, var a: Self.T):\n"
        "        self.a = a^\n"
        "struct BadWrap[T: Movable & Deinitable](\n"
        "    Copyable where conforms_to(T, Copyable)\n"
        "):\n"
        "    var w: NoCopyWrap[Self.T]\n"
        "    def __init__(out self, var w: NoCopyWrap[Self.T]):\n"
        "        self.w = w^\n"
        "struct BadOpt[T: Movable & Deinitable, U: Movable & Deinitable](\n"
        "    Copyable where conforms_to(T, Copyable)\n"
        "):\n"
        "    var o: Optional[Self.U]\n"
        "    def __init__(out self, var o: Optional[Self.U]):\n"
        "        self.o = o^\n"
        "struct BadTup[T: Movable & Deinitable, U: Movable & Deinitable](\n"
        "    Copyable where conforms_to(T, Copyable)\n"
        "):\n"
        "    var p: Tuple[Self.T, Self.U]\n"
        "    def __init__(out self, var p: Tuple[Self.T, Self.U]):\n"
        "        self.p = p^\n"
    )
    var r2a_misc = _check_src(g2a_misc, "t4b_r3_gap2a_misc.mojo")
    assert_equal(r2a_misc[0], 1)
    assert_equal(r2a_misc[1], 5)
    assert_true(_has_code(r2a_misc[2], "missing-trait-requirement"))

    # 2B-i: bogus `*, copy: Int` constructor must NOT satisfy Copyable
    var g2b_i = nc_hdr + String(
        "struct BogusCopy(Copyable):\n"
        "    var inner: NoCopy\n"
        "    def __init__(out self, *, copy: Int):\n"
        "        self.inner = NoCopy(copy)\n"
        "struct BogusCopyInt(Copyable):\n"
        "    var inner: Int\n"
        "    def __init__(out self, *, copy: Int):\n"
        "        self.inner = copy\n"
    )
    var r2b_i = _check_src(g2b_i, "t4b_r3_gap2b_i.mojo")
    assert_equal(r2b_i[0], 1)
    assert_equal(r2b_i[1], 2)
    assert_true(_has_code(r2b_i[2], "missing-trait-requirement"))

    # 2B-ii: `*, copy: Self, extra: Int` extra required param must NOT count as explicit copy ctor
    var g2b_ii = nc_hdr + String(
        "struct BadExplicitCopy(Copyable):\n"
        "    var inner: NoCopy\n"
        "    def __init__(out self, var inner: NoCopy):\n"
        "        self.inner = inner^\n"
        "    def __init__(out self, *, copy: Self, extra: Int):\n"
        "        self.inner = NoCopy(extra)\n"
    )
    var r2b_ii = _check_src(g2b_ii, "t4b_r3_gap2b_ii.mojo")
    assert_true(r2b_ii[0] != 0)
    assert_true(_has_code(r2b_ii[2], "missing-trait-requirement"))

    # Positive controls: valid conditional conformances & valid explicit copy ctor
    var pos = nc_hdr + String(
        "struct GoodCond[T: Movable & Deinitable](\n"
        "    Copyable where conforms_to(T, Copyable)\n"
        "):\n"
        "    var a: Self.T\n"
        "    var o: Optional[Self.T]\n"
        "    def __init__(out self, var a: Self.T, var o: Optional[Self.T]):\n"
        "        self.a = a^\n"
        "        self.o = o^\n"
        "struct GoodOuter[T: Movable & Deinitable](\n"
        "    Copyable where conforms_to(T, Copyable)\n"
        "):\n"
        "    var inner: GoodCond[Self.T]\n"
        "    def __init__(out self, var inner: GoodCond[Self.T]):\n"
        "        self.inner = inner^\n"
        "struct GoodExplicitCopy(Copyable):\n"
        "    var inner: NoCopy\n"
        "    def __init__(out self, var inner: NoCopy):\n"
        "        self.inner = inner^\n"
        "    def __init__(out self, *, copy: Self):\n"
        "        self.inner = NoCopy(copy.inner.x)\n"
    )
    var r_pos = _check_src(pos, "t4b_r3_gap2_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_t4b_r3_gap3_param_fn_defaults_and_arg_conventions() raises:
    # 3A-i..iv: default arguments must NOT bypass parameter type checks
    var g3a_i = String(
        "def apply[F: def[T: AnyType](Int) thin -> Int]() -> Int:\n"
        "    return F[Int](1)\n"
        'def bad_def[T: AnyType](x: String = "hi") -> Int:\n'
        "    return 1\n"
        "def caller() -> Int:\n"
        "    return apply[bad_def]()\n"
    )
    var r3a_i = _check_src(g3a_i, "t4b_r3_gap3a_i.mojo")
    assert_true(r3a_i[0] != 0)

    var g3a_ii = String(
        "def apply[F: def[T: AnyType](Int) thin -> Int]() -> Int:\n"
        "    return F[Int](1)\n"
        "def bad_def2[T: AnyType](x: String, y: Int = 0) -> Int:\n"
        "    return 1\n"
        "def caller() -> Int:\n"
        "    return apply[bad_def2]()\n"
    )
    var r3a_ii = _check_src(g3a_ii, "t4b_r3_gap3a_ii.mojo")
    assert_true(r3a_ii[0] != 0)

    var g3a_iii = String(
        "def apply[F: def(Int) thin -> Int]() -> Int:\n"
        "    return F(1)\n"
        'def bad_def[T: AnyType = Int](x: String = "hi") -> Int:\n'
        "    return 1\n"
        "def caller() -> Int:\n"
        "    return apply[bad_def]()\n"
    )
    var r3a_iii = _check_src(g3a_iii, "t4b_r3_gap3a_iii.mojo")
    assert_true(r3a_iii[0] != 0)

    var g3a_iv = String(
        "def apply[F: def[T: AnyType](Int) -> Int](f: F) -> Int:\n"
        "    return f[Int](1)\n"
        'def bad_d[T: AnyType](x: String = "a") -> Int:\n'
        "    return 1\n"
        "def caller() -> Int:\n"
        "    return apply(bad_d)\n"
    )
    var r3a_iv = _check_src(g3a_iv, "t4b_r3_gap3a_iv.mojo")
    assert_true(r3a_iv[0] != 0)

    # 3B: `mut` and `var` runtime argument convention mismatches rejected
    var g3b_mut = String(
        "def apply[F: def[T: AnyType](Int) thin -> Int]() -> Int:\n"
        "    return F[Int](1)\n"
        "def mut_fn[T: AnyType](mut x: Int) -> Int:\n"
        "    x += 1\n"
        "    return x\n"
        "def caller() -> Int:\n"
        "    return apply[mut_fn]()\n"
    )
    var r3b_mut = _check_src(g3b_mut, "t4b_r3_gap3b_mut.mojo")
    assert_true(r3b_mut[0] != 0)

    var g3b_var = String(
        "def apply[F: def[T: AnyType](Int) thin -> Int]() -> Int:\n"
        "    return F[Int](1)\n"
        "def var_fn[T: AnyType](var x: Int) -> Int:\n"
        "    return x\n"
        "def caller() -> Int:\n"
        "    return apply[var_fn]()\n"
    )
    var r3b_var = _check_src(g3b_var, "t4b_r3_gap3b_var.mojo")
    assert_true(r3b_var[0] != 0)

    # Positive controls: matching default-arg param fn & valid imm->mut widening
    var pos = String(
        "def apply_imm[F: def[T: AnyType](Int) thin -> Int]() -> Int:\n"
        "    return F[Int](1)\n"
        "def apply_mut[F: def[T: AnyType](mut Int) thin -> Int]() -> Int:\n"
        "    var x = 1\n"
        "    return F[Int](x)\n"
        "def ok_def[T: AnyType](x: Int = 0) -> Int:\n"
        "    return x\n"
        "def ok_imm[T: AnyType](x: Int) -> Int:\n"
        "    return x\n"
        "def caller() -> Int:\n"
        "    return apply_imm[ok_def]() + apply_mut[ok_imm]()\n"
    )
    var r_pos = _check_src(pos, "t4b_r3_gap3_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)


def test_m8_w2b_b1_b2_inferred_attr_subscript_and_init_list() raises:
    # Wave B1: infer-only `//` param skipped when pushing slot TypeId into `.member`
    # Wave B2: `{field = .member}` init-list contextual enum resolution
    var pos = String(
        "__enum Color(Equatable, ImplicitlyCopyable):\n"
        "    case green\n"
        "    case red\n"
        "__enum Status(Equatable, ImplicitlyCopyable):\n"
        "    case ok\n"
        "    case fail\n"
        "struct Badge[mut: Bool = False, //, color: Color]:\n"
        "    var label: String\n"
        "    def __init__(out self, label: String):\n"
        "        self.label = label\n"
        "struct Outcome:\n"
        "    var status: Status\n"
        "    var code: Int\n"
        "    def __init__(out self, status: Status, code: Int):\n"
        "        self.status = status\n"
        "        self.code = code\n"
        "def make() -> Outcome:\n"
        '    var b = Badge[.green]("pass")\n'
        "    _ = b\n"
        "    var out_v: Outcome = {status = .ok, code = 0}\n"
        "    return out_v^\n"
    )
    var rp = _check_src(pos, "m8_w2b_b1_b2_pos.mojo")
    assert_equal(rp[0], 0)
    assert_equal(rp[1], 0)

    var neg_b1 = String(
        "__enum Color(Equatable, ImplicitlyCopyable):\n"
        "    case green\n"
        "struct Badge[mut: Bool = False, //, color: Color]:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "def bad():\n"
        "    var b = Badge[.missing]()\n"
        "    _ = b\n"
    )
    var rn1 = _check_src(neg_b1, "m8_w2b_b1_neg.mojo")
    assert_true(rn1[0] != 0)

    var neg_b2 = String(
        "__enum Status(Equatable, ImplicitlyCopyable):\n"
        "    case ok\n"
        "struct Outcome:\n"
        "    var status: Status\n"
        "    def __init__(out self, status: Status):\n"
        "        self.status = status\n"
        "def bad() -> Outcome:\n"
        "    var out_v: Outcome = {status = .missing}\n"
        "    return out_v^\n"
    )
    var rn2 = _check_src(neg_b2, "m8_w2b_b2_neg.mojo")
    assert_true(rn2[0] != 0)


def test_m8_w2b_c1_c2_c4_c6_callable_lambda_origin_method_sub() raises:
    # Waves C1 (callable-trait def(E)->Bool), C2 (untyped lambda from Some[def]),
    # C4 (Pointer[_, ImmStaticOrigin]), C6 (method subscript x.cast[.float32]())
    var src = String(
        "from std.memory import Pointer\ndef check_pred[E: Copyable, P: def(E)"
        " -> Bool](x: E, p: P) -> Bool:\n    return p(x)\ndef take_some(f:"
        " Some[def(Int) -> Bool]) -> Bool:\n    return f(0)\ndef test_all(x:"
        " SIMD[DType.float64, 4]) -> Tuple[Bool, SIMD[DType.float32, 4]]:\n   "
        " var ok1 = check_pred(1, lambda v: v == 1)\n    var ok2 ="
        " take_some(lambda v: v == 0)\n    var y = x.cast[.float32]()\n   "
        " return (ok1 and ok2, y)\ndef test_ptr(p: Pointer[_, ImmStaticOrigin])"
        " -> Int:\n    _ = p\n    return 0\n"
    )
    var r = _check_src(src, "m8_w2b_c1_c2_c4_c6.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)


def test_m8_w2b_c5_c7_c8_c9_type_of_span_str_and_defaultable() raises:
    # Waves C5 (method param default Self.length + type_of in Tuple),
    # C7 (comptime List -> Span param conv), C8 (StaticString + literal),
    # C9 (synthesized Defaultable.__init__(out self))
    var src = String(
        "from std.collections import List\nstruct Pair(Defaultable, Movable):\n"
        "    var a: Int\n    var b: Int\n    def __init__(out self):\n       "
        " self.a = 0\n        self.b = 0\ncomptime PREFIX ="
        ' StaticString("foo_")\ncomptime FULL_NAME = PREFIX + "bar"\ndef'
        " use_span[dtype: DType, s: Span[Scalar[dtype], ImmStaticOrigin]]() ->"
        " Int:\n    return len(s)\ndef run[dtype: DType](x: SIMD[dtype, 4]) ->"
        " Int:\n    var r = x._refine[dtype]()\n    var t: Tuple[type_of(r),"
        " Int] = (r, 1)\n    var d = Pair()\n    comptime vals:"
        " List[Scalar[dtype]] = [Scalar[dtype](1), Scalar[dtype](2)]\n    _ ="
        " FULL_NAME\n    _ = t\n    return use_span[dtype, vals]() + d.a\n"
    )
    var r = _check_src(src, "m8_w2b_c5_c7_c8_c9.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)


def test_m8_w2b_variadic_pack_map_and_iterables_ts() raises:
    # Wave C3 & std/iter/__init__.mojo patterns:
    # - `where Ts.all_conforms_to[Movable]()` on `Tuple[*Ts]`
    # - nested `def init_elt[idx: Int](var elt: iterables.Ts[idx])`
    # - `TypeList[Trait=IterableOwned, Ts.values]().Map[_Map]()` unpacked into struct
    var src = String(
        "from std.iter import IterableOwned, Iterator\nfrom std.memory import"
        " Pointer\ncomptime _MapIt[T: IterableOwned] ="
        " T.IteratorOwnedType\ncomptime _it_owned[*Ts: IterableOwned] ="
        " TypeList[\n    Trait=IterableOwned,"
        " Ts.values\n]().Map[_MapIt]()\nstruct MyZip[origin: Origin, *Ts:"
        " Iterator]:\n    comptime _Vals = Tuple[*Self.Ts]\n    var _values:"
        " Self._Vals\ndef my_zip[*Ts: IterableOwned](\n    var *iterables:"
        " *Ts,\n    out res: MyZip[MutUntrackedOrigin, *_it_owned[*Ts]],\n):\n "
        "   __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(res))\n"
        "    def init_elt[idx: Int](var elt: iterables.Ts[idx]) {mut res}:\n   "
        "     Pointer(to=res._values[idx]).unsafe_write(\n           "
        " rebind_var[type_of(res._values[idx])](iter(elt^))\n        )\n   "
        " iterables^.consume_elements(init_elt)\n"
    )
    var r = _check_src(src, "m8_w2b_variadic_iterables.mojo")
    assert_equal(r[0], 0)
    assert_equal(r[1], 0)


def test_m8_w2b_finish_bare_enum_fn_ineq_partial_alias_and_attr_type() raises:
    # Positive: contextual bare `enum` decl, fn_type vs generator_type inequality,
    # partial struct alias `_`, and runtime-var nested member alias type (`c.ElementType`)
    var pos_src = String(
        "enum Color:\n"
        "    case red\n"
        "    case blue\n\n"
        "@fieldwise_init\n"
        "struct Pair[A: Copyable, B: Copyable](Copyable):\n"
        "    var a: Self.A\n"
        "    var b: Self.B\n\n"
        "comptime WithInt = Pair[Int, _]\n\n"
        "struct Box[T: Copyable, N: Int = 1](Copyable):\n"
        "    comptime ElementType = Self.T\n"
        "    var v: Self.T\n"
        "    def __init__(out self, v: Self.T):\n"
        "        self.v = v.copy()\n\n"
        "comptime FnPlain = def() -> Int\n"
        "comptime FnGeneric = def[k: Int]() -> Int\n\n"
        "def ok() -> Int:\n"
        "    comptime assert FnPlain != FnGeneric\n"
        "    var p = WithInt[String](42, String('ok'))\n"
        "    var b = Box[Int](7)\n"
        "    var v: b.ElementType = p.a\n"
        "    return v\n"
    )
    var r_pos = _check_src(pos_src, "m8_w2b_finish_a_pos.mojo")
    assert_equal(r_pos[0], 0)
    assert_equal(r_pos[1], 0)

    # Negative 1: wrong value assigned to `b.ElementType` (`Int`) emits type-mismatch
    var neg_attr = String(
        "struct Box[T: Copyable, N: Int = 1](Copyable):\n"
        "    comptime ElementType = Self.T\n"
        "    var v: Self.T\n"
        "    def __init__(out self, v: Self.T):\n"
        "        self.v = v.copy()\n\n"
        "def bad():\n"
        "    var b = Box[Int](7)\n"
        '    var v: b.ElementType = String("wrong")\n'
        "    _ = v\n"
    )
    var r_na = _check_src(neg_attr, "m8_w2b_finish_a_neg_attr.mojo")
    assert_true(r_na[0] != 0)
    assert_true(_has_code(r_na[2], "type-mismatch"))

    # Negative 2: `FnPlain == FnGeneric` is rejected (`where-violated`)
    var neg_fn_eq = String(
        "comptime FnPlain = def() -> Int\n"
        "comptime FnGeneric = def[k: Int]() -> Int\n\n"
        "def bad_fn_eq[A: AnyType, B: AnyType]() -> Int where A == B:\n"
        "    return 1\n\n"
        "def call_bad() -> Int:\n"
        "    return bad_fn_eq[FnPlain, FnGeneric]()\n"
    )
    var r_nf = _check_src(neg_fn_eq, "m8_w2b_finish_a_neg_fn.mojo")
    assert_true(r_nf[0] != 0)
    assert_true(_has_code(r_nf[2], "where-violated"))


def test_m8_w2b_finish_variadic_coord_strata_and_length_where_guard() raises:
    # Positive 1: variadic struct param projection (`WrapCoord[Self].Ts`) + `comptime assert`
    # must NOT alias `Self` to `TypeList` or break trait conformances (std/simd.mojo pattern)
    var simd_src = String(
        "trait Markable:\n"
        "    def mark(self) -> Int: ...\n\n"
        "struct WrapCoord[*Ts: AnyType]:\n"
        "    pass\n\n"
        "struct Vec[N: Int](Markable, Copyable):\n"
        "    comptime ParamListType = WrapCoord[Self].Ts\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "    def mark(self) -> Int:\n"
        "        comptime assert Self.N > 0\n"
        "        return self.x\n\n"
        "def take_m[T: Markable](v: T) -> Int:\n"
        "    return v.mark()\n\n"
        "def ok() -> Int:\n"
        "    var v = Vec[4](9)\n"
        "    return take_m(v)\n"
    )
    var r_simd = _check_src(simd_src, "m8_w2b_finish_b_simd.mojo")
    assert_equal(r_simd[0], 0)
    assert_equal(r_simd[1], 0)

    # Positive 2: Strata symbolic variadic `Self.fns[0].I` + `where Self.I == Other.I`
    var strata_src = String(
        "trait StageT:\n"
        "    comptime I: Copyable\n\n"
        "struct S1(StageT):\n"
        "    comptime I = Int\n\n"
        "struct S2(StageT):\n"
        "    comptime I = Int\n\n"
        "struct S3(StageT):\n"
        "    comptime I = String\n\n"
        "def check_same[A: StageT, B: StageT]() where A.I == B.I:\n"
        "    pass\n\n"
        "struct Seq[*fns: StageT](StageT):\n"
        "    comptime I = Self.fns[0].I\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def combine[Other: StageT](self) where Self.I == Other.I:\n"
        "        check_same[Self, Other]()\n\n"
        "def ok():\n"
        "    var s = Seq[S1, S2]()\n"
        "    s.combine[S2]()\n"
    )
    var r_st = _check_src(strata_src, "m8_w2b_finish_b_strata_pos.mojo")
    assert_equal(r_st[0], 0)
    assert_equal(r_st[1], 0)

    # Negative 1: Strata mismatched `Other.I` rejected
    var strata_neg = strata_src + String(
        "\ndef bad():\n    var s = Seq[S1, S2]()\n    s.combine[S3]()\n"
    )
    var r_st_neg = _check_src(strata_neg, "m8_w2b_finish_b_strata_neg.mojo")
    assert_true(r_st_neg[0] != 0)
    assert_true(
        _has_code(r_st_neg[2], "unsatisfied-where")
        or _has_code(r_st_neg[2], "where-violated")
    )

    # Positive 3 + Negative 2: variadic `.length == Self.rank` in `where` clause
    var len_pos = String(
        "struct Grid[R: Int]:\n    comptime flat_rank = Self.R\n    def"
        " __init__(out self):\n        pass\n    def pick[*idxs: Int](self) ->"
        " Int where idxs.length == Self.flat_rank:\n        return"
        " Self.R\n\ndef ok() -> Int:\n    var g = Grid[2]()\n    return"
        " g.pick[0, 1]()\n"
    )
    var r_lp = _check_src(len_pos, "m8_w2b_finish_b_len_pos.mojo")
    assert_equal(r_lp[0], 0)
    assert_equal(r_lp[1], 0)

    var len_neg = String(
        "struct Grid[R: Int]:\n    comptime flat_rank = Self.R\n    def"
        " __init__(out self):\n        pass\n    def pick[*idxs: Int](self) ->"
        " Int where idxs.length == Self.flat_rank:\n        return"
        " Self.R\n\ndef bad() -> Int:\n    var g = Grid[2]()\n    return"
        " g.pick[0]()\n"
    )
    var r_ln = _check_src(len_neg, "m8_w2b_finish_b_len_neg.mojo")
    assert_true(r_ln[0] != 0)
    assert_true(_has_code(r_ln[2], "unsatisfied-where"))

    # Negative 3 (soundness): user struct method in `where` stays inconclusive
    var fake_len_neg = String(
        "struct FakeLen(ImplicitlyCopyable):\n"
        "    var n: Int\n"
        "    def __init__(out self, n: Int):\n"
        "        self.n = n\n"
        "    def get_length(self) -> Int:\n"
        "        return self.n\n\n"
        "struct Grid[R: Int]:\n"
        "    comptime flat_rank = Self.R\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def pick[f: FakeLen](self) -> Int where f.get_length() =="
        " Self.flat_rank:\n"
        "        return Self.R\n\n"
        "def bad() -> Int:\n"
        "    var g = Grid[2]()\n"
        "    return g.pick[FakeLen(2)]()\n"
    )
    var r_fl = _check_src(fake_len_neg, "m8_w2b_finish_b_fake_len.mojo")
    assert_true(r_fl[0] != 0)
    assert_true(_has_code(r_fl[2], "where-inconclusive"))


def test_mojo130_comptime_shift_neg_pow_and_simd_list_lit() raises:
    """Mojo 1.3.0 eval & SIMD parity: `#6545` shift-out-of-bitwidth error,
    `IntLiteral ** -k` negative exponent float literal promotion, and
    `#6856`/`#7508` `SIMD` wrong-length list literal error.
    """
    # 1. `#6545`: Constant shift amount out of bitwidth fails on fixed-width scalars
    var shift_negs: List[String] = [
        "def f() -> UInt8:\n    comptime x = UInt8(1) >> 9\n    return x\n",
        "def f() -> UInt8:\n    var x = UInt8(1) >> 9\n    return x\n",
        "def f() -> Int32:\n    var x = Int32(1) << 32\n    return x\n",
        "def f() -> UInt8:\n    var x = UInt8(1) << -1\n    return x\n",
    ]
    for i in range(len(shift_negs)):
        var r_sn = _check_src(
            shift_negs[i], "mojo130_shift_neg_" + String(i) + ".mojo"
        )
        assert_equal(r_sn[0], 1)
        assert_true(_has_code(r_sn[2], "comptime-shift-out-of-range"))

    # Positive: in-range fixed-width shifts and arbitrary-precision IntLiteral shifts pass
    var shift_pos = String(
        "comptime BIG = 1 << 100\n"
        "def f() -> UInt8:\n"
        "    var a = UInt8(1) >> 7\n"
        "    var b = Int32(1) << 31\n"
        "    _ = b\n"
        "    return a\n"
    )
    var r_sp = _check_src(shift_pos, "mojo130_shift_pos.mojo")
    assert_equal(r_sp[0], 0)
    assert_equal(r_sp[1], 0)

    # 2. `IntLiteral ** -k` negative exponent promotes to FloatLiteral
    var pow_pos = String(
        "comptime A = 2 ** -1\n"
        "comptime B = 0 ** -1\n"
        "def main():\n"
        "    comptime assert A == 0.5\n"
        "    var f: Float64 = 2 ** -1\n"
        "    _ = f\n"
    )
    var r_pp = _check_src(pow_pos, "mojo130_neg_pow_pos.mojo")
    assert_equal(r_pp[0], 0)
    assert_equal(r_pp[1], 0)

    var pow_neg = String(
        "comptime A = 2 ** -1\ndef main():\n    comptime assert A == 1.0\n"
    )
    var r_pn = _check_src(pow_neg, "mojo130_neg_pow_neg.mojo")
    assert_equal(r_pn[0], 1)
    assert_true(_has_code(r_pn[2], "comptime-assert-failed"))

    # 3. `#6856`/`#7508`: SIMD/Scalar/Int list literal length validation
    var simd_pos = String(
        "def main():\n"
        "    var v: SIMD[DType.float32, 4] = [1.0, 2.0, 3.0, 4.0]\n"
        "    var x: Int = [42]\n"
        "    _ = v\n"
        "    _ = x\n"
    )
    var r_simp = _check_src(simd_pos, "mojo130_simd_lit_pos.mojo")
    assert_equal(r_simp[0], 0)
    assert_equal(r_simp[1], 0)

    var simd_neg1 = String(
        "def main():\n"
        "    var v: SIMD[DType.float32, 4] = [1.0, 2.0, 3.0]\n"
        "    _ = v\n"
    )
    var r_simn1 = _check_src(simd_neg1, "mojo130_simd_lit_neg1.mojo")
    assert_equal(r_simn1[0], 1)
    assert_true(
        _has_substr(r_simn1[3], "expected 4 elements in the SIMD list literal")
    )

    var simd_neg2 = String(
        "def main():\n    var x: Int = [1, 2, 3, 4]\n    _ = x\n"
    )
    var r_simn2 = _check_src(simd_neg2, "mojo130_simd_lit_neg2.mojo")
    assert_equal(r_simn2[0], 1)
    assert_true(
        _has_substr(r_simn2[3], "expected 1 elements in the SIMD list literal")
    )


def test_mojo130_deprecated_unavailable_alias_and_trait_witness() raises:
    """Mojo 1.3.0 stability markers: `@deprecated(use=...)` on `alias_decl` and
    `def`, `@unavailable` call/method/ctor errors, `@deprecated` trait witness
    zero-warning at conformance list, and `@unavailable` trait witness rejection.
    """
    # 1. `@deprecated(use=...)` on module & struct `comptime` aliases and `def`
    var dep_src = String(
        "comptime NEW_VAL = 10\n"
        "@deprecated(use=NEW_VAL)\n"
        "comptime OLD_VAL = 10\n"
        "struct S:\n"
        "    comptime NEW_M = 1\n"
        "    @deprecated(use=NEW_M)\n"
        "    comptime OLD_M = 1\n"
        "def good() -> Int:\n"
        "    return 2\n"
        "@deprecated(use=good)\n"
        "def old_fn() -> Int:\n"
        "    return 1\n"
        "def main():\n"
        "    var a = OLD_VAL\n"
        "    var b = S.OLD_M\n"
        "    var c = old_fn()\n"
        "    _ = a + b + c\n"
    )
    var r_dep = _check_src(dep_src, "mojo130_dep_alias_fn.mojo")
    assert_equal(r_dep[0], 0)
    assert_equal(r_dep[1], 0)
    assert_true(_has_code(r_dep[2], "deprecated"))
    assert_true(_has_substr(r_dep[3], "use 'NEW_VAL' instead"))
    assert_true(_has_substr(r_dep[3], "use 'NEW_M' instead"))
    assert_true(_has_substr(r_dep[3], "use 'good' instead"))

    # 2. `@unavailable` on free `def`, method, and `__init__` emits error on call
    var unavail_srcs: List[String] = [
        (
            '@unavailable("do not call")\ndef bad(): pass\ndef main():\n   '
            " bad()\n"
        ),
        (
            "struct S:\n    def __init__(out self): pass\n   "
            ' @unavailable("gone")\n    def m(self): pass\ndef main():\n    var'
            " s = S()\n    s.m()\n"
        ),
        (
            'struct S:\n    @unavailable("no ctor")\n    def __init__(out self,'
            " x: Int): pass\ndef main():\n    _ = S(1)\n"
        ),
    ]
    for i in range(len(unavail_srcs)):
        var r_u = _check_src(
            unavail_srcs[i], "mojo130_unavail_" + String(i) + ".mojo"
        )
        assert_equal(r_u[0], 1)
        assert_true(_has_code(r_u[2], "unavailable"))

    # 3. `@deprecated` trait witness emits 0 warnings at conformance list
    var dep_witness_src = String(
        "trait Tr:\n"
        "    def run(self) -> Int:\n"
        "        ...\n"
        "struct Impl(Tr):\n"
        "    def __init__(out self): pass\n"
        '    @deprecated("legacy witness")\n'
        "    def run(self) -> Int:\n"
        "        return 1\n"
    )
    var cfg_dw = CheckerConfig()
    var paths_dw: List[String] = ["build/mojo130_dep_witness.mojo"]
    var srcs_dw: List[String] = [dep_witness_src]
    var res_dw = CheckerDriver.check_files(cfg_dw, paths_dw^, srcs_dw^)
    assert_equal(res_dw.exit_code, 0)
    assert_equal(res_dw.error_count, 0)
    assert_equal(res_dw.warning_count, 0)

    # 4. `@unavailable` method cannot satisfy a trait requirement
    var unavail_witness_src = String(
        "trait Tr:\n"
        "    def run(self) -> Int:\n"
        "        ...\n"
        "struct BadImpl(Tr):\n"
        "    def __init__(out self): pass\n"
        '    @unavailable("disabled")\n'
        "    def run(self) -> Int:\n"
        "        return 1\n"
    )
    var r_uw = _check_src(unavail_witness_src, "mojo130_unavail_witness.mojo")
    assert_equal(r_uw[0], 1)
    assert_true(_has_code(r_uw[2], "missing-trait-requirement"))
    assert_true(_has_substr(r_uw[3], "@unavailable"))


def test_mojo130_match_patterns_diag_polish_and_gh7322_gh7471() raises:
    """Mojo 1.3.0 patterns (`{0, 5}` rejection, nested list-in-tuple `383ded9151`),
    diagnostics polish (`global_constant`, `__setitem__`/`__getitem_param__` hints),
    `#7322` user trait variadic with `Ts.length`, and `#7471` `def(T.E)` closure arg.
    """
    # 1. Positional struct init-list & call patterns rejected; named & nested list patterns accepted
    var pat_pos = String(
        "struct SR:\n    var start: Int\n    var end: Int\ndef ok_pats(r: SR,"
        " pair: Tuple[List[Int], Int], rs: List[SR]) -> Int:\n    var acc = 0\n"
        "    match r:\n        case {start=s, end=e}:\n            acc += s +"
        " e\n    match pair:\n        case ([a, b], c):\n            acc += a +"
        " b + c\n        case _:\n            pass\n    match rs:\n        case"
        " [{start=s0, end=e0}, *rest]:\n            _ = rest\n            acc"
        " += s0 + e0\n        case _:\n            pass\n    return acc\n"
    )
    var r_patp = _check_src(pat_pos, "mojo130_pat_pos.mojo")
    assert_equal(r_patp[0], 0)
    assert_equal(r_patp[1], 0)

    var pat_neg_init = String(
        "struct SR:\n"
        "    var start: Int\n"
        "    var end: Int\n"
        "def bad(r: SR):\n"
        "    match r:\n"
        "        case {0, 5}:\n"
        "            pass\n"
    )
    var r_pni = _check_src(pat_neg_init, "mojo130_pat_pos_init_neg.mojo")
    assert_equal(r_pni[0], 1)
    assert_true(_has_substr(r_pni[3], "named field syntax"))

    var pat_neg_call = String(
        "struct SR:\n"
        "    var start: Int\n"
        "    var end: Int\n"
        "def bad(r: SR):\n"
        "    match r:\n"
        "        case SR(0, 5):\n"
        "            pass\n"
    )
    var r_pnc = _check_src(pat_neg_call, "mojo130_pat_pos_call_neg.mojo")
    assert_equal(r_pnc[0], 1)
    assert_true(_has_substr(r_pnc[3], "do not support positional"))

    # 2. Diagnostics polish: `global_constant()` note for trivially copyable+deinitable
    # non-ImplicitlyCopyable struct, and NOT for `List[Int]`
    var gc_triv = String(
        "struct TrivNonIC(Copyable, Movable):\n"
        "    var x: Int\n"
        "    def __init__(out self, x: Int):\n"
        "        self.x = x\n"
        "comptime C = TrivNonIC(7)\n"
        "def main():\n"
        "    var v = C\n"
        "    _ = v\n"
    )
    var r_gct = _check_src(gc_triv, "mojo130_gc_triv.mojo")
    assert_equal(r_gct[0], 1)
    assert_true(_has_substr(r_gct[3], "global_constant"))

    var gc_list = String(
        "comptime L = List[Int](1, 2, 3)\n"
        "def main():\n    var v = L\n    _ = v\n"
    )
    var r_gcl = _check_src(gc_list, "mojo130_gc_list.mojo")
    assert_equal(r_gcl[0], 1)
    assert_false(_has_substr(r_gcl[3], "global_constant"))

    # 3. Missing `__getitem__` when `__setitem__` or `__getitem_param__` exists
    var only_set = String(
        "struct OnlySet:\n"
        "    def __init__(out self): pass\n"
        "    def __setitem__(mut self, i: Int, v: Int): pass\n"
        "def f(x: OnlySet) -> Int:\n"
        "    return x[0]\n"
    )
    var r_os = _check_src(only_set, "mojo130_only_setitem.mojo")
    assert_equal(r_os[0], 1)
    assert_true(
        _has_substr(r_os[3], "has '__setitem__' but no '__getitem__' method")
    )

    var only_gp_dyn = String(
        "struct OnlyParam:\n"
        "    def __init__(out self): pass\n"
        "    def __getitem_param__[i: Int](self) -> Int:\n"
        "        return i\n"
        "def f(x: OnlyParam, i: Int) -> Int:\n"
        "    return x[i]\n"
    )
    var r_gpd = _check_src(only_gp_dyn, "mojo130_only_gp_dyn.mojo")
    assert_equal(r_gpd[0], 1)
    assert_true(
        _has_substr(
            r_gpd[3], "has '__getitem_param__' but no '__getitem__' method"
        )
    )

    var only_gp_ok = String(
        "struct OnlyParam:\n"
        "    def __init__(out self): pass\n"
        "    def __getitem_param__[i: Int](self) -> Int:\n"
        "        return i\n"
        "def f[k: Int](x: OnlyParam) -> Int:\n"
        "    return x[0] + x[k]\n"
    )
    var r_gpo = _check_src(only_gp_ok, "mojo130_only_gp_ok.mojo")
    assert_equal(r_gpo[0], 0)
    assert_equal(r_gpo[1], 0)

    # 4. `#7322` user-defined trait variadic with canonical `Ts.length`
    var gh7322_ok = String(
        "trait MyTrait:\n"
        "    def val(self) -> Int:\n"
        "        ...\n"
        "struct A(MyTrait):\n"
        "    def __init__(out self): pass\n"
        "    def val(self) -> Int:\n"
        "        return 1\n"
        "struct B(MyTrait):\n"
        "    def __init__(out self): pass\n"
        "    def val(self) -> Int:\n"
        "        return 2\n"
        "def sum_all[*Ts: MyTrait](*args: *Ts) -> Int:\n"
        "    var total = 0\n"
        "    comptime for i in range(Ts.length):\n"
        "        total += args[i].val()\n"
        "    return total\n"
        "def main():\n"
        "    _ = sum_all(A(), B())\n"
    )
    var r_7322_ok = _check_src(gh7322_ok, "mojo130_gh7322_ok.mojo")
    assert_equal(r_7322_ok[0], 0)
    assert_equal(r_7322_ok[1], 0)

    var gh7322_neg = String(
        "trait MyTrait:\n"
        "    def val(self) -> Int:\n"
        "        ...\n"
        "struct NotT:\n"
        "    def __init__(out self): pass\n"
        "def sum_all[*Ts: MyTrait](*args: *Ts) -> Int:\n"
        "    return 0\n"
        "def main():\n"
        "    _ = sum_all(NotT())\n"
    )
    var r_7322_neg = _check_src(gh7322_neg, "mojo130_gh7322_neg.mojo")
    assert_equal(r_7322_neg[0], 1)
    assert_true(_has_code(r_7322_neg[2], "trait-not-implemented"))

    # 5. `#7471` `def(T.E)` closure arg with associated type
    var gh7471_ok = String(
        "trait HasElem:\n"
        "    comptime E: Copyable\n"
        "    def get(self) -> Self.E:\n"
        "        ...\n"
        "struct IntBox(HasElem):\n"
        "    comptime E = Int\n"
        "    var v: Int\n"
        "    def get(self) -> Int:\n"
        "        return self.v\n"
        "def apply_elem[T: HasElem, F: def(T.E) -> Int](x: T, f: F) -> Int:\n"
        "    return f(x.get())\n"
        "def inc(n: Int) -> Int:\n"
        "    return n + 1\n"
        "def main():\n"
        "    _ = apply_elem(IntBox(5), inc)\n"
    )
    var r_7471_ok = _check_src(gh7471_ok, "mojo130_gh7471_ok.mojo")
    assert_equal(r_7471_ok[0], 0)
    assert_equal(r_7471_ok[1], 0)

    var gh7471_neg = String(
        "trait HasElem:\n"
        "    comptime E: Copyable\n"
        "    def get(self) -> Self.E:\n"
        "        ...\n"
        "struct IntBox(HasElem):\n"
        "    comptime E = Int\n"
        "    var v: Int\n"
        "    def get(self) -> Int:\n"
        "        return self.v\n"
        "def apply_elem[T: HasElem, F: def(T.E) -> Int](x: T, f: F) -> Int:\n"
        "    return f(x.get())\n"
        "def bad_fn(s: String) -> Int:\n"
        "    return len(s)\n"
        "def main():\n"
        "    _ = apply_elem(IntBox(5), bad_fn)\n"
    )
    var r_7471_neg = _check_src(gh7471_neg, "mojo130_gh7471_neg.mojo")
    assert_equal(r_7471_neg[0], 1)
    assert_true(_has_code(r_7471_neg[2], "type-mismatch"))


def test_m9_gh7918_wider_origin_init_assign_return_and_covariant_widening() raises:
    """M9 Wave 1 (`#7918` / `call_result_slot_origin_diags.mojo`):
    rejects initializing/assigning/returning a narrower-origin destination from
    a wider-origin call result or value, while accepting sound covariant origin
    widening via `covers_readonly` and preserving invariance on `mut` / `List`.
    """
    var view_hdr = String(
        "struct View[o: ImmOrigin](ImplicitlyCopyable):\n"
        "    var ptr: Pointer[Int, Self.o]\n"
        "    def __init__(out self, ref[Self.o] x: Int):\n"
        "        self.ptr = Pointer(to=x)\n"
        "struct RegisterView[o: ImmOrigin](TrivialRegisterPassable):\n"
        "    var ptr: Pointer[Int, Self.o]\n"
        "    def __init__(out self, ref[Self.o] x: Int):\n"
        "        self.ptr = Pointer(to=x)\n"
        "def identity[T: ImplicitlyCopyable](t: T) -> T:\n"
        "    return t\n"
    )

    # 1. Exact `#7918` negative cases (5/5 must emit `type-mismatch`)
    var r_init = _check_src(
        view_hdr
        + "def init_from_generic_result():\n"
        + "    var x = 42\n"
        + "    var untracked: View[ImmUntrackedOrigin] = identity(View(x))\n"
        + "    _ = untracked\n",
        "m9_7918_init.mojo",
    )
    assert_true(r_init[0] != 0)
    assert_true(_has_code(r_init[2], "type-mismatch"))

    var r_assign = _check_src(
        view_hdr
        + "def assign_from_generic_result(mut untracked:"
        " View[ImmUntrackedOrigin]):\n"
        + "    var x = 42\n"
        + "    untracked = identity(View(x))\n",
        "m9_7918_assign.mojo",
    )
    assert_true(r_assign[0] != 0)
    assert_true(_has_code(r_assign[2], "type-mismatch"))

    var r_ret = _check_src(
        view_hdr
        + "def return_generic_result() -> View[ImmUntrackedOrigin]:\n"
        + "    var x = 42\n"
        + "    return identity(View(x))\n",
        "m9_7918_ret.mojo",
    )
    assert_true(r_ret[0] != 0)
    assert_true(_has_code(r_ret[2], "type-mismatch"))

    var r_reg = _check_src(
        view_hdr
        + "def return_reg[o: ImmOrigin](ref[o] x: Int) raises ->"
        " RegisterView[ImmUntrackedOrigin]:\n"
        + "    return identity(RegisterView(x))\n",
        "m9_7918_reg.mojo",
    )
    assert_true(r_reg[0] != 0)
    assert_true(_has_code(r_reg[2], "type-mismatch"))

    var r_narrow = _check_src(
        view_hdr
        + "def narrow_origin_set[a: ImmOrigin, b: ImmOrigin](view:"
        " View[origin_of(a, b)]) -> View[a]:\n"
        + "    return identity(view)\n",
        "m9_7918_narrow.mojo",
    )
    assert_true(r_narrow[0] != 0)
    assert_true(_has_code(r_narrow[2], "type-mismatch"))

    # 2. Sound covariant origin widening positive cases (0 errors)
    var r_widen = _check_src(
        view_hdr
        + "def widen_origin_set[a: ImmOrigin, b: ImmOrigin](view: View[a]) ->"
        " View[origin_of(a, b)]:\n"
        + "    return identity(view)\n"
        + "def widen_untracked[a: ImmOrigin](view: View[ImmUntrackedOrigin])"
        " -> View[a]:\n"
        + "    return view\n"
        + "def widen_elem_to_tup():\n"
        + "    var tup = (1, 2)\n"
        + "    var v: View[origin_of(tup)] = View(tup[0])\n"
        + "    _ = v\n"
        + "def take_view[o: ImmOrigin](v: View[o]):\n"
        + "    pass\n"
        + "def widen_imm_arg[a: ImmOrigin, b: ImmOrigin](v: View[a]):\n"
        + "    take_view[origin_of(a, b)](v)\n"
        + "def widen_span[a: ImmOrigin, b: ImmOrigin](s: Span[Int, a]) ->"
        " Span[Int, origin_of(a, b)]:\n"
        + "    return s\n"
        + "def narrow_mut_span[a: MutOrigin](s: MutSpan[Int, a]) ->"
        " Span[Int, a]:\n"
        + "    return s\n",
        "m9_7918_widen_ok.mojo",
    )
    assert_equal(r_widen[0], 0)
    assert_equal(r_widen[1], 0)

    # 3. Span/Pointer narrowing, cross-union, mut-to-imm-union, and invariance FAIL
    var r_span_narrow = _check_src(
        (
            "def bad[a: ImmOrigin, b: ImmOrigin](s: Span[Int, origin_of(a, b)])"
            " -> Span[Int, a]:\n    return s\n"
        ),
        "m9_7918_span_narrow.mojo",
    )
    assert_true(r_span_narrow[0] != 0)
    assert_true(_has_code(r_span_narrow[2], "type-mismatch"))

    var r_span_cross = _check_src(
        (
            "def bad[a: ImmOrigin, b: ImmOrigin, c: ImmOrigin](s: Span[Int,"
            " origin_of(a, b)]) -> Span[Int, origin_of(a, c)]:\n"
            "    return s\n"
        ),
        "m9_7918_span_cross.mojo",
    )
    assert_true(r_span_cross[0] != 0)
    assert_true(_has_code(r_span_cross[2], "type-mismatch"))

    var r_span_mut_union = _check_src(
        (
            "def bad[a: MutOrigin, b: ImmOrigin](s: MutSpan[Int, a]) ->"
            " Span[Int, origin_of(a, b)]:\n"
            "    return s\n"
        ),
        "m9_7918_span_mut_union.mojo",
    )
    assert_true(r_span_mut_union[0] != 0)
    assert_true(_has_code(r_span_mut_union[2], "type-mismatch"))

    var r_ptr_narrow = _check_src(
        (
            "def bad[a: ImmOrigin, b: ImmOrigin](p: Pointer[Int, origin_of(a,"
            " b)]) -> Pointer[Int, a]:\n    return p\n"
        ),
        "m9_7918_ptr_narrow.mojo",
    )
    assert_true(r_ptr_narrow[0] != 0)
    assert_true(_has_code(r_ptr_narrow[2], "type-mismatch"))

    var r_tup_narrow = _check_src(
        view_hdr
        + "def bad():\n"
        + "    var tup = (1, 2)\n"
        + "    var v: View[origin_of(tup[0])] = View[origin_of(tup)](tup[0])\n"
        + "    _ = v\n",
        "m9_7918_tup_narrow.mojo",
    )
    assert_true(r_tup_narrow[0] != 0)
    assert_true(_has_code(r_tup_narrow[2], "type-mismatch"))

    var r_mut_inv = _check_src(
        view_hdr
        + "def take_mut[o: ImmOrigin](mut v: View[o]):\n"
        + "    pass\n"
        + "def bad[a: ImmOrigin, b: ImmOrigin](mut v: View[a]):\n"
        + "    take_mut[origin_of(a, b)](v)\n",
        "m9_7918_mut_inv.mojo",
    )
    assert_true(r_mut_inv[0] != 0)
    assert_true(_has_code(r_mut_inv[2], "type-mismatch"))

    var r_list_inv = _check_src(
        view_hdr
        + "def bad[a: ImmOrigin, b: ImmOrigin](var xs: List[View[a]]) ->"
        " List[View[origin_of(a, b)]]:\n"
        + "    return xs^\n",
        "m9_7918_list_inv.mojo",
    )
    assert_true(r_list_inv[0] != 0)
    assert_true(_has_code(r_list_inv[2], "type-mismatch"))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_final_tier4_fixes", filter)
    runner.run(
        "test_b17_reflect_field_and_parametric_member_alias",
        test_b17_reflect_field_and_parametric_member_alias,
    )
    runner.run(
        "test_b18_generic_value_aliases_fn_param_inf_and_pipe_where",
        test_b18_generic_value_aliases_fn_param_inf_and_pipe_where,
    )
    runner.run(
        "test_b19a_lazy_package_bodies_sibling_module_and_phase2_scoping",
        test_b19a_lazy_package_bodies_sibling_module_and_phase2_scoping,
    )
    runner.run(
        "test_b19b_variadic_types_vs_variadic_vals",
        test_b19b_variadic_types_vs_variadic_vals,
    )
    runner.run(
        "test_b19cd_leading_mut_inference_setitem_where_and_star_unpack",
        test_b19cd_leading_mut_inference_setitem_where_and_star_unpack,
    )
    runner.run(
        "test_b20_5_b19e_mut_any_origin_parametric_origin_and_mut_ptr_wildcard",
        test_b20_5_b19e_mut_any_origin_parametric_origin_and_mut_ptr_wildcard,
    )
    runner.run(
        "test_b19f_tuple_stdlib_patterns_lambda_self_trait_self_and_rebind",
        test_b19f_tuple_stdlib_patterns_lambda_self_trait_self_and_rebind,
    )
    runner.run(
        "test_r2_fix1_stringspan_and_span_wildcard_origin_inference",
        test_r2_fix1_stringspan_and_span_wildcard_origin_inference,
    )
    runner.run(
        "test_r2_fix2_fix3_std_gating_shadowed_origin_bool_and_len",
        test_r2_fix2_fix3_std_gating_shadowed_origin_bool_and_len,
    )
    runner.run(
        "test_r2_fix4_ast_where_fallback_soundness",
        test_r2_fix4_ast_where_fallback_soundness,
    )
    runner.run(
        "test_r2_fix5_strict_std_bool_struct_val_where_gating",
        test_r2_fix5_strict_std_bool_struct_val_where_gating,
    )
    runner.run(
        "test_r2_fix6_comptime_pipe_errors_and_generator_alias_param_checks",
        test_r2_fix6_comptime_pipe_errors_and_generator_alias_param_checks,
    )
    runner.run(
        "test_r2_fix7_reflect_field_non_string_literal_rejected",
        test_r2_fix7_reflect_field_non_string_literal_rejected,
    )
    runner.run(
        "test_r2_fix8_variadic_value_param_element_type_checking",
        test_r2_fix8_variadic_value_param_element_type_checking,
    )
    runner.run(
        "test_r2_fix9_packed_variadic_kgen_struct_validation",
        test_r2_fix9_packed_variadic_kgen_struct_validation,
    )
    runner.run(
        "test_r3_fix1_self_alias_struct_val_bool_gating",
        test_r3_fix1_self_alias_struct_val_bool_gating,
    )
    runner.run(
        "test_r3_fix2_where_guard_staticmethod_float_cast_and_generic_eq",
        test_r3_fix2_where_guard_staticmethod_float_cast_and_generic_eq,
    )
    runner.run(
        "test_r3_fix3_comptime_par_comptime_run_type_mismatch",
        test_r3_fix3_comptime_par_comptime_run_type_mismatch,
    )
    runner.run(
        "test_r3_fix4_chained_comptime_reflect_field_name_and_type",
        test_r3_fix4_chained_comptime_reflect_field_name_and_type,
    )
    runner.run(
        "test_r3_fix5_variadic_value_pack_implicit_conv_all_elements",
        test_r3_fix5_variadic_value_pack_implicit_conv_all_elements,
    )
    runner.run(
        "test_r3_fix6_wildcard_origin_vs_bound_origin",
        test_r3_fix6_wildcard_origin_vs_bound_origin,
    )
    runner.run(
        "test_t4b_synthesized_lifecycle_and_assoc_comptime",
        test_t4b_synthesized_lifecycle_and_assoc_comptime,
    )
    runner.run(
        "test_t4b_partial_alias_scalar_simd_and_mlir_attr",
        test_t4b_partial_alias_scalar_simd_and_mlir_attr,
    )
    runner.run(
        "test_t4b_inferred_member_in_subscript_and_defaults",
        test_t4b_inferred_member_in_subscript_and_defaults,
    )
    runner.run(
        "test_t4b_sizeof_overload_and_bare_generic_empty_init",
        test_t4b_sizeof_overload_and_bare_generic_empty_init,
    )
    runner.run(
        "test_t4b_struct_scope_shadowing_and_thin_methods",
        test_t4b_struct_scope_shadowing_and_thin_methods,
    )
    runner.run(
        "test_t4b_some_trait_source_lowering",
        test_t4b_some_trait_source_lowering,
    )
    runner.run(
        "test_t4b2_match_struct_pat_and_interior_literal_tag",
        test_t4b2_match_struct_pat_and_interior_literal_tag,
    )
    runner.run(
        "test_t4b2_comptime_external_call_and_user_where_soundness",
        test_t4b2_comptime_external_call_and_user_where_soundness,
    )
    runner.run(
        "test_t4b2_callable_trait_and_parameterized_fn_type_calls",
        test_t4b2_callable_trait_and_parameterized_fn_type_calls,
    )
    runner.run(
        "test_t4b2_dependent_mut_default_and_conditional_type_field",
        test_t4b2_dependent_mut_default_and_conditional_type_field,
    )
    runner.run(
        "test_t4b2_explicit_comptime_value_type_ann_and_forward_out_self",
        test_t4b2_explicit_comptime_value_type_ann_and_forward_out_self,
    )
    runner.run(
        "test_t4b3_var_shadow_fn_and_generic_self_ctor",
        test_t4b3_var_shadow_fn_and_generic_self_ctor,
    )
    runner.run(
        "test_t4b3_type_member_param_dtype_and_meta_param_disambig",
        test_t4b3_type_member_param_dtype_and_meta_param_disambig,
    )
    runner.run(
        "test_t4b3_lifetimes_per_field_move_and_comptime_assert_deinit",
        test_t4b3_lifetimes_per_field_move_and_comptime_assert_deinit,
    )
    runner.run(
        "test_t4b3_wildcard_generic_assert_and_indirect_param_fn",
        test_t4b3_wildcard_generic_assert_and_indirect_param_fn,
    )
    runner.run(
        "test_t4b3_where_struct_param_inference_and_origin_cast",
        test_t4b3_where_struct_param_inference_and_origin_cast,
    )
    runner.run(
        "test_t4b4_capturing_lambda_fn_meta_and_mlir_union_sizeof",
        test_t4b4_capturing_lambda_fn_meta_and_mlir_union_sizeof,
    )
    runner.run(
        "test_t4b4_rebind_litref_deinitable_and_pointer_mlir_value",
        test_t4b4_rebind_litref_deinitable_and_pointer_mlir_value,
    )
    runner.run(
        "test_t4b4_interior_braced_return_and_log2_floor_comptime",
        test_t4b4_interior_braced_return_and_log2_floor_comptime,
    )
    runner.run(
        "test_t4b4_tuple_type_of_and_imm_origin_preserve",
        test_t4b4_tuple_type_of_and_imm_origin_preserve,
    )
    runner.run(
        "test_t4b5_fputils_integral_type_and_select_param_list",
        test_t4b5_fputils_integral_type_and_select_param_list,
    )
    runner.run(
        "test_t4b5_simd_iota_and_tuple_in_operator",
        test_t4b5_simd_iota_and_tuple_in_operator,
    )
    runner.run(
        "test_t4b5_trait_self_init_wildcard_ranking_and_typeof_iter",
        test_t4b5_trait_self_init_wildcard_ranking_and_typeof_iter,
    )
    runner.run(
        "test_t4b5_variadic_pack_len_and_linear_soundness",
        test_t4b5_variadic_pack_len_and_linear_soundness,
    )
    runner.run(
        "test_t4b5_iterator_conformance_and_tuple_for_destructure",
        test_t4b5_iterator_conformance_and_tuple_for_destructure,
    )
    runner.run(
        "test_t4b6b_contextual_enum_param_and_param_fn_callee",
        test_t4b6b_contextual_enum_param_and_param_fn_callee,
    )
    runner.run(
        "test_t4b6b_reflect_fields_and_sizeof_disambiguation",
        test_t4b6b_reflect_fields_and_sizeof_disambiguation,
    )
    runner.run(
        "test_t4b6b_pop_array_member_alias_and_trp_maybe_uninit",
        test_t4b6b_pop_array_member_alias_and_trp_maybe_uninit,
    )
    runner.run(
        "test_t4b6b_wildcard_span_origin_and_immut_mutation_guard",
        test_t4b6b_wildcard_span_origin_and_immut_mutation_guard,
    )
    runner.run(
        "test_t4b7_coordlike_assoc_witness_and_typelist_bounds",
        test_t4b7_coordlike_assoc_witness_and_typelist_bounds,
    )
    runner.run(
        "test_t4b7_pointer_origin_mutability_and_self_alias_param",
        test_t4b7_pointer_origin_mutability_and_self_alias_param,
    )
    runner.run(
        "test_t4b7_array_sizeof_simd_and_scalar_cast_preservation",
        test_t4b7_array_sizeof_simd_and_scalar_cast_preservation,
    )
    runner.run(
        "test_t4b7_trait_assoc_downcast_projection_identity",
        test_t4b7_trait_assoc_downcast_projection_identity,
    )
    runner.run(
        "test_t4b_r2_gap1_typelist_tuple_trait_bounds",
        test_t4b_r2_gap1_typelist_tuple_trait_bounds,
    )
    runner.run(
        "test_t4b_r2_gap2_copyable_synthesized_field_validation",
        test_t4b_r2_gap2_copyable_synthesized_field_validation,
    )
    runner.run(
        "test_t4b_r2_gap3_linear_abandonment_assoc_select_maybeuninit",
        test_t4b_r2_gap3_linear_abandonment_assoc_select_maybeuninit,
    )
    runner.run(
        "test_t4b_r2_gap4_gap5_std_package_gating",
        test_t4b_r2_gap4_gap5_std_package_gating,
    )
    runner.run(
        "test_t4b_r2_gap6_parametric_fn_param_checking",
        test_t4b_r2_gap6_parametric_fn_param_checking,
    )
    runner.run(
        "test_t4b_r3_gap1_anytype_pack_and_typelist_indexing",
        test_t4b_r3_gap1_anytype_pack_and_typelist_indexing,
    )
    runner.run(
        "test_t4b_r3_gap2_cond_copyable_fields_and_explicit_copy_ctor",
        test_t4b_r3_gap2_cond_copyable_fields_and_explicit_copy_ctor,
    )
    runner.run(
        "test_t4b_r3_gap3_param_fn_defaults_and_arg_conventions",
        test_t4b_r3_gap3_param_fn_defaults_and_arg_conventions,
    )
    runner.run(
        "test_m8_w2b_b1_b2_inferred_attr_subscript_and_init_list",
        test_m8_w2b_b1_b2_inferred_attr_subscript_and_init_list,
    )
    runner.run(
        "test_m8_w2b_c1_c2_c4_c6_callable_lambda_origin_method_sub",
        test_m8_w2b_c1_c2_c4_c6_callable_lambda_origin_method_sub,
    )
    runner.run(
        "test_m8_w2b_c5_c7_c8_c9_type_of_span_str_and_defaultable",
        test_m8_w2b_c5_c7_c8_c9_type_of_span_str_and_defaultable,
    )
    runner.run(
        "test_m8_w2b_variadic_pack_map_and_iterables_ts",
        test_m8_w2b_variadic_pack_map_and_iterables_ts,
    )
    runner.run(
        "test_m8_w2b_finish_bare_enum_fn_ineq_partial_alias_and_attr_type",
        test_m8_w2b_finish_bare_enum_fn_ineq_partial_alias_and_attr_type,
    )
    runner.run(
        "test_m8_w2b_finish_variadic_coord_strata_and_length_where_guard",
        test_m8_w2b_finish_variadic_coord_strata_and_length_where_guard,
    )
    runner.run(
        "test_mojo130_comptime_shift_neg_pow_and_simd_list_lit",
        test_mojo130_comptime_shift_neg_pow_and_simd_list_lit,
    )
    runner.run(
        "test_mojo130_deprecated_unavailable_alias_and_trait_witness",
        test_mojo130_deprecated_unavailable_alias_and_trait_witness,
    )
    runner.run(
        "test_mojo130_match_patterns_diag_polish_and_gh7322_gh7471",
        test_mojo130_match_patterns_diag_polish_and_gh7322_gh7471,
    )
    runner.run(
        "test_m9_gh7918_wider_origin_init_assign_return_and_covariant_widening",
        test_m9_gh7918_wider_origin_init_assign_return_and_covariant_widening,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
