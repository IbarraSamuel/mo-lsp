"""Permanent unit regression suite for Milestone M12a (`modular/max` corpus).

Covers principled fixes landed while burning `T4-CORPUS-MODULAR-MAX` (146 files)
to 0 errors / 0 warnings at < 250 MiB peak RSS:
- P0 SIGTRAP in `_eval_cand_eval_single_shift` on multi-shift overload matching
- Non-`std` subtrait `Deinitable` synthesis (positive + negative linear abandonment)
- Statically-`False` `comptime if` / `comptime guard` branch pruning (Phase 3 & 5)
- `EvalContext` frame balance + `sig_finalize` per-declaration budget reset
- `Struct.Optional` member lookup vs prelude wildcard shadowing
- `ImmOpaquePointer[origin_of(x)]` leading `//` inference inside `Array[...]`
- `BitSet[Int(Self.MAX_THREAD_COUNT)]` trait alias cast normalization
- Comptime struct value field access (`comptime h = s; comptime v = h.x`) +
  negative rejection when passing an actual type to a value parameter
- Callable-bounded parameter `F.__call__` & parametric indirect function calls
- Method `Self` substitution into `F: def(Self) raises -> None` param bounds &
  `//` infer-only `fn_type` param bounds (positive + negative raising mismatch)
- `TypeList.length` (`param_list_size`) & `FloatLiteral` -> `Float64` inference
"""

from std.collections import List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver


def _check_m12(
    src: String, name: String = "m12_scale_test.mojo"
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


def test_m12a_non_std_subtrait_deinitable_and_linear_rejection() raises:
    """Non-std trait refining `Copyable & Deinitable` synthesizes `Deinitable`
    and `Copyable` triviality aliases for conforming structs; truly linear
    (`@explicit_destroy`) types still emit `E-LINEAR-ABANDONED`."""
    var pos_src = """
trait MyResource(Copyable, Deinitable):
    def id(self) -> Int: ...

struct MyImpl(MyResource):
    var v: Int
    def __init__(out self, v: Int):
        self.v = v
    def id(self) -> Int:
        return self.v

def use_resource[T: MyResource](var r: T) -> Int:
    var n = r.id()
    return n

def run() -> Int:
    return use_resource(MyImpl(7))
"""
    var pos = _check_m12(pos_src, "m12a_subtrait_deinit_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
trait LinearRes(Movable):
    def id(self) -> Int: ...

def drop_res[T: LinearRes](var r: T) -> Int:
    var n = r.id()
    return n
"""
    var neg = _check_m12(neg_src, "m12a_subtrait_deinit_neg.mojo")
    assert_true(neg[1] > 0)
    assert_true(_has_code(neg[2], "E-LINEAR-ABANDONED"))


def test_m12a_statically_false_comptime_guard_pruning() raises:
    """Dead `comptime if False:` branches are pruned cleanly in Phase 3 & 5,
    while live `comptime if True:` branches still diagnose real type errors."""
    var pos_src = """
def guarded[flag: Bool]() -> Int:
    comptime if False:
        return non_existent_symbol_that_would_error()
    return 42

def caller() -> Int:
    return guarded[True]()
"""
    var pos = _check_m12(pos_src, "m12a_comptime_guard_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
def live_bad() -> Int:
    comptime if True:
        return "not_an_int"
    return 0
"""
    var neg = _check_m12(neg_src, "m12a_comptime_guard_neg.mojo")
    assert_true(neg[1] > 0)
    assert_true(_has_code(neg[2], "type-mismatch"))


def test_m12a_multi_shift_overload_no_sigtrap() raises:
    """Multi-shift overload evaluation (`_eval_cand_eval_single_shift`) must
    never crash with SIGTRAP when matching defaulted/trailing-param overloads.
    """
    var src = """
struct Box[T: Copyable & Movable, N: Int = 1](Copyable, Movable):
    var v: Int
    def __init__(out self, v: Int):
        self.v = v

def pick[T: Copyable & Movable](x: Box[T, 1], a: Int = 0, b: Int = 1) -> Int:
    return x.v + a + b

def pick[T: Copyable & Movable, N: Int](x: Box[T, N], a: Int, b: Int, c: Int = 2) -> Int:
    return x.v + a + b + c

def run() -> Int:
    var b1 = Box[Int, 1](10)
    var b2 = Box[Int, 4](20)
    return pick(b1, 1) + pick(b2, 1, 2)
"""
    var res = _check_m12(src, "m12a_multi_shift_overload.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12a_member_optional_alias_vs_prelude_shadowing() raises:
    """Member alias `MyCtx.Optional` resolves to the struct's own member alias
    instead of being shadowed by stdlib prelude `Optional`."""
    var src = """
struct MyOpt(Copyable, Movable):
    var tag: Int
    def __init__(out self, tag: Int):
        self.tag = tag

struct MyCtx(Copyable, Movable):
    comptime Optional = MyOpt
    comptime NoneValue = MyOpt(0)

def take_opt(o: MyCtx.Optional = MyCtx.NoneValue) -> Int:
    return o.tag

def caller() -> Int:
    return take_opt() + take_opt(MyOpt(7))
"""
    var res = _check_m12(src, "m12a_member_optional.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12a_comptime_struct_field_value_vs_type_param() raises:
    """Accessing a field on a comptime struct value (`comptime h = s; comptime
    v = h.x`) produces a value (not `Meta(Int)`), while passing an actual type
    (`Int`) to a value parameter is still rejected."""
    var pos_src = """
struct Info:
    var sm_count: Int
    var warp_size: Int
    def __init__(out self, sm_count: Int, warp_size: Int):
        self.sm_count = sm_count
        self.warp_size = warp_size

def takes_int[n: Int]() -> Int:
    return n

def f[info: Info]() -> Int:
    comptime hw = info
    comptime sm = hw.sm_count
    comptime ws: Int = hw.warp_size
    return takes_int[sm]() + takes_int[ws]()
"""
    var pos = _check_m12(pos_src, "m12a_ct_struct_field_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
def takes_int[n: Int]() -> Int:
    return n

def bad() -> Int:
    return takes_int[Int]()
"""
    var neg = _check_m12(neg_src, "m12a_ct_struct_field_neg.mojo")
    assert_true(neg[1] > 0)
    assert_true(_has_substr(neg[3], "received a type instead of a value"))


def test_m12a_imm_opaque_pointer_origin_in_array_and_float64_lit() raises:
    """`ImmOpaquePointer[origin_of(x)]` resolves its leading `//` `mut: Bool`
    param inside `Array[..., 1]` (not `<type>`), and `var t = 0.0` infers
    `Float64` cleanly."""
    var src = """
from std.collections.array import Array
from std.memory import ImmOpaquePointer

def f() -> Float64:
    var x: Int = 123
    var arr = Array[ImmOpaquePointer[origin_of(x)], 1](uninitialized=True)
    var p = arr.unsafe_ptr()
    p[] = Pointer(to=x).unsafe_bitcast[NoneType]()
    var max_time = 0.0
    max_time = Float64(1.5)
    return max_time
"""
    var res = _check_m12(src, "m12a_imm_opaque_ptr_arr.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12a_bitset_int_cast_on_trait_alias() raises:
    """`BitSet[Int(Self.MAX_THREADS)]` matches overloaded `BitSet[Int(size)]`
    methods cleanly inside defaulted trait method bodies."""
    var src = """
from std.collections import BitSet

trait ExecCfg:
    comptime MAX_THREADS: UInt
    def set_mask(mut self, var m: BitSet[Int(Self.MAX_THREADS)]): ...
    def set_mask[
        mask_size: Int, //
    ](mut self, var m: BitSet[Int(mask_size)]):
        pass
    def enable_all(mut self):
        var m = BitSet[Int(Self.MAX_THREADS)]()
        self.set_mask(m^)

struct MyCfg(ExecCfg):
    comptime MAX_THREADS: UInt = 16
    def set_mask(mut self, var m: BitSet[Int(Self.MAX_THREADS)]):
        pass
"""
    var res = _check_m12(src, "m12a_bitset_trait_alias.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12a_method_self_fn_param_bound_and_infer_only_fn_bound() raises:
    """Method `Self` is substituted into `F: def(Self) raises -> None` param
    bounds, and `fn_type` bounds with `//` infer-only params accept matching
    raising/thin callables while rejecting non-thin/incompatible ones."""
    var pos_src = """
struct Runner(Copyable, Movable):
    var n: Int
    def __init__(out self, n: Int):
        self.n = n

    def run_cb[F: def(Self) raises -> None](self, f: F) raises:
        f(self)

    def run_self(self) raises:
        def body(r: Self) raises:
            var _k = r.n
        self.run_cb(body)

def call_generic_fn[
    Func: def[T: Copyable & Movable, //](x: T) thin -> None
](f: Func):
    f(42)

def ok_thin[T: Copyable & Movable](x: T):
    pass

def test_caller(r: Runner) raises:
    r.run_self()
    call_generic_fn(ok_thin)
"""
    var pos = _check_m12(pos_src, "m12a_self_fn_bound_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
def call_non_raising[
    Func: def[T: Copyable & Movable, //](x: T) thin -> None
](f: Func):
    f(42)

def bad_raising[T: Copyable & Movable](x: T) raises:
    pass

def test_bad():
    call_non_raising(bad_raising)
"""
    var neg = _check_m12(neg_src, "m12a_self_fn_bound_neg.mojo")
    assert_true(neg[1] > 0)


def test_m12a_typelist_length_and_parametric_fn_param_call() raises:
    """`TypeList.length` lowers to `param_list_size` for `Array[Int, Ts.length]`
    unification, and calling a parametric `def[w: Int](Int) -> Int` parameter
    resolves cleanly."""
    var src = """
from std.collections.array import Array

def reduce_step[
    reduce_fn: def[width: Int](Int) -> Int
](x: Int) -> Int:
    return reduce_fn[4](x)

def double_w[width: Int](x: Int) -> Int:
    return x * width

def count_arr[*Ts: Copyable & Movable](
    arr: Array[Int, TypeList.of[Trait=Copyable & Movable, *Ts]().length]
) -> Int:
    return len(arr)

def caller() -> Int:
    var r = reduce_step[double_w](5)
    var a = Array[Int, 2](fill=0)
    return r + count_arr[Int, Int](a)
"""
    var res = _check_m12(src, "m12a_typelist_and_param_fn.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12b_dotted_call_decorators_pos_and_neg() raises:
    """Dotted call decorators (`@pkg.attr(...)`, `@a.b.c(1)`) parse cleanly
    matching Mojo 1.3.0, while bare `@a.b` and `@a[Int]` remain rejected."""
    var pos_src = """
@extensibility.register("mo.custom_op")
struct CustomOp:
    pass

@a.b.c(1, "x")
def helper() -> Int:
    return 1
"""
    var pos = _check_m12(pos_src, "m12b_dotted_dec_pos.mojo")
    assert_false(_has_code(pos[2], "E-PARSE-INVALID-DECORATOR"))

    var neg_bare = """
@pkg.attr
def bad_bare():
    pass
"""
    var neg1 = _check_m12(neg_bare, "m12b_dotted_dec_neg_bare.mojo")
    assert_true(neg1[1] > 0)
    assert_true(_has_code(neg1[2], "E-PARSE-INVALID-DECORATOR"))

    var neg_sub = """
@a[Int]
def bad_sub():
    pass
"""
    var neg2 = _check_m12(neg_sub, "m12b_dotted_dec_neg_sub.mojo")
    assert_true(neg2[1] > 0)
    assert_true(_has_code(neg2[2], "E-PARSE-INVALID-DECORATOR"))


def test_m12b_some_conforms_to_deferral_and_refinement() raises:
    """`comptime assert conforms_to(type_of(x), Extra)` defers for `Some[Base]`
    and refines `x` so `Extra` methods resolve, while concrete non-conformance
    and `not conforms_to(Some[Base], Base)` still fail."""
    var pos_src = """
trait Base:
    def base_id(self) -> Int: ...

trait Extra:
    def extra_val(self) -> Int: ...

def use_refined(x: Some[Base]) -> Int:
    comptime assert conforms_to(type_of(x), Extra)
    return x.base_id() + x.extra_val()
"""
    var pos = _check_m12(pos_src, "m12b_some_conforms_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_conc = """
trait Extra:
    def extra_val(self) -> Int: ...

struct Plain:
    var n: Int

def bad_concrete():
    comptime assert conforms_to(Plain, Extra)
"""
    var nc = _check_m12(neg_conc, "m12b_some_conforms_neg_conc.mojo")
    assert_true(nc[1] > 0)
    assert_true(_has_code(nc[2], "comptime-assert-failed"))

    var neg_contra = """
trait Base:
    def base_id(self) -> Int: ...

def bad_contra(x: Some[Base]):
    comptime assert not conforms_to(type_of(x), Base)
"""
    var nct = _check_m12(neg_contra, "m12b_some_conforms_neg_contra.mojo")
    assert_true(nct[1] > 0)
    assert_true(_has_code(nct[2], "comptime-assert-failed"))

    var neg_unref = """
trait Base:
    def base_id(self) -> Int: ...

trait Extra:
    def extra_val(self) -> Int: ...

def bad_unref(x: Some[Base]) -> Int:
    return x.extra_val()
"""
    var nu = _check_m12(neg_unref, "m12b_some_conforms_neg_unref.mojo")
    assert_true(nu[1] > 0)


def test_m12b_param_type_vs_value_and_variadic_arity() raises:
    """Overload discrimination distinguishes value-typed param args from type
    args and rejects variadic packs whose concrete length disagrees with call
    arity."""
    var src = """
def make_layout[*dims: Int]() -> Int:
    return 1

def make_layout[*Ts: Copyable & Movable](*args: *Ts) -> Int:
    return 2

def caller[N: Int]() -> Int:
    var a = make_layout[N]()
    var b = make_layout[Int, Int](1, 2)
    return a + b
"""
    var res = _check_m12(src, "m12b_val_vs_type_var_arity.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12b_coord_non_variadic_and_swizzle_scalar_ranking() raises:
    """Non-variadic `__init__(out self)` beats variadic `__init__(out self, var
    *args)` on zero-arg calls even inside a variadic struct, and `(Int)` beats
    auto-parameterized `(Scalar)`."""
    var src = """
struct Pack[*Ts: Copyable & Movable](Copyable, Movable):
    def __init__(out self):
        pass
    def __init__(out self, var *args: *Self.Ts):
        pass

struct Swiz:
    def __call__(self, offset: Int) -> Int:
        return offset
    def __call__(self, offset: Scalar) -> type_of(offset):
        return offset

def caller(s: Swiz) -> Int:
    var _p = Pack[Int, Int]()
    return s(16)
"""
    var res = _check_m12(src, "m12b_coord_and_swiz_ranking.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12b_int_some_intable_non_raising() raises:
    """`Int(x)` for `x: Some[Intable]` selects the non-raising `Intable`
    overload instead of `IntableRaising`."""
    var src = """
def to_int(x: Some[Intable]) -> Int:
    return Int(x)
"""
    var res = _check_m12(src, "m12b_int_some_intable.mojo")
    assert_equal(res[0], 0)
    assert_equal(res[1], 0)


def test_m12b_empty_brace_ceildiv_and_coord_not_dict() raises:
    """Empty `{}` in `ceildiv(IntLiteral, IntLiteral)` and typed `coord[0]`
    does not materialize as a non-`ImplicitlyCopyable` `Dict`, while real
    comptime `Dict` materialization still fails."""
    var pos_src = """
from std.math import ceildiv

struct ZstBox[N: Int](ImplicitlyCopyable, Movable):
    def __init__(out self):
        pass

comptime zst_box[*vals: Int]: ZstBox[0] = {}

def take_box(b: ZstBox[0]):
    pass

def ok() -> Int:
    comptime n = ceildiv(17, 4)
    take_box(zst_box[0])
    return n
"""
    var pos = _check_m12(pos_src, "m12b_empty_brace_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
from std.collections import Dict

def bad() -> Int:
    comptime d = Dict[Int, Int]()
    var rt = d
    return len(rt)
"""
    var neg = _check_m12(neg_src, "m12b_empty_brace_neg.mojo")
    assert_true(neg[1] > 0)
    assert_true(_has_code(neg[2], "comptime-non-implicitly-copyable"))


def test_m12b_comptime_in_comptime_for_shadowing() raises:
    """`comptime g = ...` inside `comptime for` shadows sibling `for g` /
    `var g` slots without false `E-UNINIT-READ`, while reading a genuinely
    uninitialized `var` still emits `E-UNINIT-READ`."""
    var pos_src = """
def sum_loop[flag: Bool]() -> Int:
    var total = 0
    comptime if flag:
        for g in range(4):
            total += g
    else:
        comptime for i in range(4):
            comptime g = i
            total += g
    return total
"""
    var pos = _check_m12(pos_src, "m12b_comptime_for_shadow_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
def bad_uninit() -> Int:
    var x: Int
    return x
"""
    var neg = _check_m12(neg_src, "m12b_comptime_for_shadow_neg.mojo")
    assert_true(neg[1] > 0)
    assert_true(_has_code(neg[2], "E-UNINIT-READ"))


def test_m12b_origin_self_placeholder_vs_imm_escalation() raises:
    """Self-placeholder `origin: Origin[mut=mut]` when `mut=True` infers from
    the pointer argument cleanly, while passing `ImmOrigin` to `MutOrigin` is
    still rejected."""
    var pos_src = """
struct View[mut: Bool, origin: Origin[mut=mut]]:
    var ptr: Pointer[Int, Self.origin]
    def __init__(out self, ptr: Pointer[Int, Self.origin]):
        self.ptr = ptr

def make_mut_view(p: MutPointer[Int, MutAnyOrigin]) -> View[mut=True, MutAnyOrigin]:
    return View[mut=True](p)
"""
    var pos = _check_m12(pos_src, "m12b_origin_placeholder_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
def need_mut[o: MutOrigin](p: Pointer[Int, o]):
    pass

def bad_imm(x: Int):
    var p = Pointer(to=x)
    need_mut[origin_of(x)](p)
"""
    var neg = _check_m12(neg_src, "m12b_origin_placeholder_neg.mojo")
    assert_true(neg[1] > 0)


def test_m12b_pass2_extension_self_and_param_scoping() raises:
    """`__extension` methods may access target struct parameters (both via
    `Self.P` and unqualified `P`), and parameterized member `comptime` aliases
    shadowing struct parameters resolve in their own param scope, while normal
    struct methods still reject unqualified struct parameters."""
    var pos_src = """
struct Cfg:
    var bm: Int
    def __init__(out self, bm: Int):
        self.bm = bm

struct Kernel[cfg: Cfg, linear_idx_type: DType = DType.int64]:
    comptime _Sub[linear_idx_type: DType] = Scalar[linear_idx_type]

    def use_sub(self):
        comptime X = Self._Sub[DType.int32]
        var v: X = 0
        _ = v

__extension Kernel:
    @staticmethod
    def run():
        comptime a = Self.cfg.bm
        comptime b = cfg.bm
        comptime assert a == b
        var y: Int = b
        _ = y
"""
    var pos = _check_m12(pos_src, "m12b_p2_ext_scoping_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
struct Bad[N: Int]:
    def m(self) -> Int:
        return N
"""
    var neg = _check_m12(neg_src, "m12b_p2_ext_scoping_neg.mojo")
    assert_true(neg[1] > 0)
    assert_true(_has_code(neg[2], "param-unqualified-struct"))


def test_m12b_pass2_parametric_call_and_array_fill_unrolled() raises:
    """Parametric `__call__` subscript dispatch (`obj[k=v](x)`) and
    `Array[_, N](fill_with_unrolled=fn)` element-type inference work cleanly,
    while wrong argument types still fail."""
    var pos_src = """
struct CallableObj:
    def __init__(out self):
        pass

    def __call__[scale: Int = 1](self, x: Int) -> Int:
        return x * scale

def test_ok[N: Int]() -> Int:
    var obj = CallableObj()
    var r = obj[scale=4](3)
    def mk[i: Int]() -> Int:
        return i
    var arr = Array[_, N](fill_with_unrolled=mk)
    _ = arr
    return r
"""
    var pos = _check_m12(pos_src, "m12b_p2_call_array_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
struct CallableObj:
    def __init__(out self):
        pass

    def __call__[scale: Int = 1](self, x: Int) -> Int:
        return x * scale

def test_bad() -> Int:
    var obj = CallableObj()
    return obj[scale=4]("bad")
"""
    var neg = _check_m12(neg_src, "m12b_p2_call_array_neg.mojo")
    assert_true(neg[1] > 0)


def test_m12b_pass2_some_existential_identity_and_struct_param_method() raises:
    """Distinct `Some[Trait]` parameters keep distinct associated comptime
    identities, struct-typed comptime params resolve instance methods to value
    types (not `<type>`), and comptime struct subscripts stay values."""
    var pos_src = """
trait HasRank:
    comptime rank: Int

def take_two(a: Some[HasRank], b: Some[HasRank]):
    comptime assert type_of(a).rank == type_of(a).rank
    comptime if type_of(a).rank == type_of(b).rank:
        pass

struct Cfg:
    var m: Int
    def __init__(out self, m: Int):
        self.m = m
    def block_m(self) -> Int:
        return self.m

def make_arr[N: Int]() -> Array[Int, 3]:
    return Array[Int, 3](fill=N)

struct UseVal[V: Int]:
    pass

struct Kernel[cfg: Cfg, BM: Int]:
    comptime M = Self.cfg.block_m()
    comptime dims = make_arr[Self.BM]()
    comptime d0 = Self.dims[0]
    comptime U1 = UseVal[Self.M]
    comptime U2 = UseVal[Self.d0]
"""
    var pos = _check_m12(pos_src, "m12b_p2_some_cfg_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
struct UseVal[V: Int]:
    pass

comptime BadU = UseVal[Int]
"""
    var neg = _check_m12(neg_src, "m12b_p2_some_cfg_neg.mojo")
    assert_true(neg[1] > 0)
    assert_true(_has_code(neg[2], "invalid-param-args"))


def test_m12b_pass2_shared_addr_space_propagation() raises:
    """`@__address_space(AddressSpace.shared)` local vars and `ref` bindings
    from shared pointer dereferences propagate `.shared` into
    `Array.unsafe_ptr()`, while `.generic` pointers are still rejected."""
    var pos_src = """
def take_shared[o: MutOrigin](p: MutPointer[Int, o, address_space=AddressSpace.shared]):
    _ = p

struct Smem:
    var kv: Array[Int, 4]

def use_shared(raw: MutPointer[Smem, MutExternalOrigin, address_space=AddressSpace.shared]):
    ref smem = raw[]
    take_shared(smem.kv.unsafe_ptr())
    @__address_space(AddressSpace.shared)
    var buf = Array[Int, 4](uninitialized=True)
    take_shared(buf.unsafe_ptr())
"""
    var pos = _check_m12(pos_src, "m12b_p2_shared_as_pos.mojo")
    assert_equal(pos[0], 0)
    assert_equal(pos[1], 0)

    var neg_src = """
def take_shared[o: MutOrigin](p: MutPointer[Int, o, address_space=AddressSpace.shared]):
    _ = p

def bad_generic():
    var buf = Array[Int, 4](uninitialized=True)
    take_shared(buf.unsafe_ptr())
"""
    var neg = _check_m12(neg_src, "m12b_p2_shared_as_neg.mojo")
    assert_true(neg[1] > 0)


def test_m12b_pass3_ctor_wildcard_out_self_and_default_struct_rematch() raises:
    """Pass 3: wildcarded ctor `out self` (e.g. `Engine=T.Engine`), speculative
    default struct slot materialization + deferred runtime arg re-matching, and
    parametric `origin_of(self).mut`."""
    var pos_src = """
trait Eng:
    comptime Storage[dt: DType, mut: Bool, orig: Origin[mut=mut]]: Copyable

struct DefEng[w: Int = 1](Eng):
    comptime Storage[dt: DType, mut: Bool, orig: Origin[mut=mut]] = Pointer[
        SIMD[dt, Self.w], orig
    ]

struct Box[
    mut: Bool, //,
    dt: DType,
    orig: Origin[mut=mut],
    E: Eng = DefEng[1],
](Copyable):
    var s: Self.E.Storage[Self.dt, Self.mut, Self.orig]

    def __init__(
        out self,
        var s: Self.E.Storage[Self.dt, Self.mut, Self.orig],
    ):
        self.s = s^

    def __init__[T: Eng](
        out self: Box[Self.dt, Self.orig, E=T],
        var s: T.Storage[Self.dt, Self.mut, Self.orig],
        tag: Int,
    ):
        self.s = s^

def use_box[dt: DType, o: MutOrigin](p: Pointer[SIMD[dt, 1], o]):
    var b = Box(p)
    var b2 = Box[dt, o, E=DefEng[1]](p, 1)
    _ = (b, b2)

struct Holder(Copyable):
    var x: Int
    def mut_flag(self) -> Bool:
        return origin_of(self).mut
"""
    var pos = _check_m12(pos_src, "m12b_p3_ctor_default_pos.mojo")
    assert_equal(pos[1], 0)

    var neg_src = """
struct TypedBox[dt: DType]:
    def __init__(out self: TypedBox[DType.float32]):
        pass

def bad_dtype[D: DType]():
    var _b = TypedBox[D]()
"""
    var neg = _check_m12(neg_src, "m12b_p3_ctor_default_neg.mojo")
    assert_true(neg[1] > 0)


def test_m12b_pass3_assumed_trait_proj_and_typelist_size_of() raises:
    """Pass 3: `conforms_to` assumed trait member projections (`type_of(v).dtype`),
    `TypeList[Trait=...]` element member value disambiguation for `size_of`/`align_of`,
    and `Tuple -> Optional[Tuple]` implicit conversion in comptime parameters.
    """
    var pos_src = """
from std.sys import size_of, align_of

trait HasDType:
    comptime dtype: DType

def check_size[*Ins: HasDType]():
    comptime dt = Ins[0].dtype
    var _s = size_of[dt]()
    var _a = align_of[dt]()

def take_opt_tup[grid_shape: Optional[Tuple[Int, Int]] = None]():
    pass

def use_opt_tup():
    take_opt_tup[grid_shape=(132, 1)]()
"""
    var pos = _check_m12(pos_src, "m12b_p3_trait_sizeof_pos.mojo")
    assert_equal(pos[1], 0)

    var neg_src = """
def take_int[n: Int]():
    pass

def bad_tup():
    take_int[n=(1, 2)]()
"""
    var neg = _check_m12(neg_src, "m12b_p3_trait_sizeof_neg.mojo")
    assert_true(neg[1] > 0)


def test_m12b_pass3_omitted_tuple_pack_fn_alias_and_var_param() raises:
    """Pass 3: omitted `Tuple[*HostArgs] = ()` default pack inference,
    `comptime kern = fn_decl` (`generator_val` typing), local `var c2 = c`
    struct-param propagation in comptime expressions, and bare-generic `SIMD`
    functions matching parametric `def[dt: DType, w: SIMDLength]` bounds."""
    var pos_src = """
def launch[
    HostArgs: TypeList[Trait=RegisterPassable, ...],
    //,
    func: def(Int32) thin -> None,
](x: Int32, host_args: Tuple[*HostArgs] = ()):
    _ = (x, host_args)

def my_kernel(x: Int32):
    _ = x

struct Ctx[N: Int](ImplicitlyCopyable):
    pass

comptime ReduceFn = def[dt: DType, w: SIMDLength](
    SIMD[dt, w], SIMD[dt, w]
) thin -> SIMD[dt, w]

def my_sum(x: SIMD, y: type_of(x)) -> type_of(x):
    return x + y

def apply_reduce[combine_fn: ReduceFn]():
    pass

def use_all(ctx: Ctx[8]):
    comptime kern = my_kernel
    launch[kern](Int32(1))
    var local_ctx = ctx
    comptime n = local_ctx.N
    comptime assert n == 8
    apply_reduce[my_sum]()
"""
    var pos = _check_m12(pos_src, "m12b_p3_pack_fn_var_pos.mojo")
    assert_equal(pos[1], 0)

    var neg_src = """
comptime ReduceFn = def[dt: DType, w: SIMDLength](
    SIMD[dt, w], SIMD[dt, w]
) thin -> SIMD[dt, w]

def bad_unary(x: SIMD) -> type_of(x):
    return x

def apply_reduce[combine_fn: ReduceFn]():
    pass

def bad_call(x: Int):
    comptime y = x + 1
    apply_reduce[bad_unary]()
"""
    var neg = _check_m12(neg_src, "m12b_p3_pack_fn_var_neg.mojo")
    assert_true(neg[1] >= 2)


def run_suite(filter_str: String) raises:
    var runner = TestRunner(filter_str)
    runner.run(
        "test_m12a_non_std_subtrait_deinitable_and_linear_rejection",
        test_m12a_non_std_subtrait_deinitable_and_linear_rejection,
    )
    runner.run(
        "test_m12a_statically_false_comptime_guard_pruning",
        test_m12a_statically_false_comptime_guard_pruning,
    )
    runner.run(
        "test_m12a_multi_shift_overload_no_sigtrap",
        test_m12a_multi_shift_overload_no_sigtrap,
    )
    runner.run(
        "test_m12a_member_optional_alias_vs_prelude_shadowing",
        test_m12a_member_optional_alias_vs_prelude_shadowing,
    )
    runner.run(
        "test_m12a_comptime_struct_field_value_vs_type_param",
        test_m12a_comptime_struct_field_value_vs_type_param,
    )
    runner.run(
        "test_m12a_imm_opaque_pointer_origin_in_array_and_float64_lit",
        test_m12a_imm_opaque_pointer_origin_in_array_and_float64_lit,
    )
    runner.run(
        "test_m12a_bitset_int_cast_on_trait_alias",
        test_m12a_bitset_int_cast_on_trait_alias,
    )
    runner.run(
        "test_m12a_method_self_fn_param_bound_and_infer_only_fn_bound",
        test_m12a_method_self_fn_param_bound_and_infer_only_fn_bound,
    )
    runner.run(
        "test_m12a_typelist_length_and_parametric_fn_param_call",
        test_m12a_typelist_length_and_parametric_fn_param_call,
    )
    runner.run(
        "test_m12b_dotted_call_decorators_pos_and_neg",
        test_m12b_dotted_call_decorators_pos_and_neg,
    )
    runner.run(
        "test_m12b_some_conforms_to_deferral_and_refinement",
        test_m12b_some_conforms_to_deferral_and_refinement,
    )
    runner.run(
        "test_m12b_param_type_vs_value_and_variadic_arity",
        test_m12b_param_type_vs_value_and_variadic_arity,
    )
    runner.run(
        "test_m12b_coord_non_variadic_and_swizzle_scalar_ranking",
        test_m12b_coord_non_variadic_and_swizzle_scalar_ranking,
    )
    runner.run(
        "test_m12b_int_some_intable_non_raising",
        test_m12b_int_some_intable_non_raising,
    )
    runner.run(
        "test_m12b_empty_brace_ceildiv_and_coord_not_dict",
        test_m12b_empty_brace_ceildiv_and_coord_not_dict,
    )
    runner.run(
        "test_m12b_comptime_in_comptime_for_shadowing",
        test_m12b_comptime_in_comptime_for_shadowing,
    )
    runner.run(
        "test_m12b_origin_self_placeholder_vs_imm_escalation",
        test_m12b_origin_self_placeholder_vs_imm_escalation,
    )
    runner.run(
        "test_m12b_pass2_extension_self_and_param_scoping",
        test_m12b_pass2_extension_self_and_param_scoping,
    )
    runner.run(
        "test_m12b_pass2_parametric_call_and_array_fill_unrolled",
        test_m12b_pass2_parametric_call_and_array_fill_unrolled,
    )
    runner.run(
        "test_m12b_pass2_some_existential_identity_and_struct_param_method",
        test_m12b_pass2_some_existential_identity_and_struct_param_method,
    )
    runner.run(
        "test_m12b_pass2_shared_addr_space_propagation",
        test_m12b_pass2_shared_addr_space_propagation,
    )
    runner.run(
        "test_m12b_pass3_ctor_wildcard_out_self_and_default_struct_rematch",
        test_m12b_pass3_ctor_wildcard_out_self_and_default_struct_rematch,
    )
    runner.run(
        "test_m12b_pass3_assumed_trait_proj_and_typelist_size_of",
        test_m12b_pass3_assumed_trait_proj_and_typelist_size_of,
    )
    runner.run(
        "test_m12b_pass3_omitted_tuple_pack_fn_alias_and_var_param",
        test_m12b_pass3_omitted_tuple_pack_fn_alias_and_var_param,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
