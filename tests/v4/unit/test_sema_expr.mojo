"""Unit and real-stdlib integration tests for `mo_v4.sema_expr`."""

from std.collections import List, Optional
from std.time import perf_counter_ns

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import CancelToken, Diagnostic, FileLineIndex, Severity
from mo_v4.core_ir import CoreOpKind, ERROR_TYPE_ID
from mo_v4.mojoc_base import (
    BaseImageBuilder,
    FrozenBaseImage,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
)
from mo_v4.resolve import ResolverContext
from mo_v4.sema_expr import (
    CheckBodyOptions,
    ConversionKind,
    ExprContext,
    ExprDest,
    FileSemaTables,
    LintConfig,
    can_implicitly_convert_names,
    check_file_bodies,
    check_file_bodies_from_tree,
    check_file_bodies_with_tables,
    format_implicit_convert_error,
    format_no_attribute_error,
    prepare_file_sema_tables,
)
from mo_v4.sig import SigMemoCache
from mo_v4.syntax import PARSE_FULL, SyntaxKind, parse_source
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _load_std_base_image() raises -> FrozenBaseImage:
    var img_path = String("/tmp/mo_v4_test_sema_expr_std_v5.moimg")
    try:
        return FrozenBaseImage.open(img_path)
    except:
        pass
    var std_path_opt = find_default_std_mojoc_path()
    assert_true(std_path_opt.__bool__(), "default std.mojoc not found")
    var core_mod = lower_mojoc_to_core_ir(std_path_opt.value())
    _ = BaseImageBuilder.write_atomic(
        core_mod,
        img_path,
        source_checksum=UInt64(0xCAFE_BABE_1234_5678),
    )
    return FrozenBaseImage.open(img_path)


def _count_errors(diags: List[Diagnostic]) -> Int:
    var n = 0
    for i in range(len(diags)):
        if (
            diags[i].severity == Severity.ERROR
            and not diags[i].depends_on_indeterminate
        ):
            n += 1
    return n


def _count_warnings(diags: List[Diagnostic]) -> Int:
    var n = 0
    for i in range(len(diags)):
        if diags[i].severity == Severity.WARNING:
            n += 1
    return n


def _has_diag_substr(diags: List[Diagnostic], needle: String) -> Bool:
    for i in range(len(diags)):
        if needle in diags[i].message:
            return True
    return False


def _dump_diags(diags: List[Diagnostic]) -> String:
    var out = String("")
    for i in range(len(diags)):
        if i > 0:
            out += " | "
        out += String(t"{diags[i].severity}[{diags[i].code}]: {diags[i].message}")
    return out^


def test_var_bad_init_keeps_declared_type_and_emits_both_errors() raises:
    var src = String(
        'def main():\n    var x: Int = "hi"\n    print(x.nope)\n'
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/repro.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/repro.mojo", src)
    var res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/repro.mojo"),
    )
    var bodies = res[0].copy()
    var diags = res[1].copy()

    var dumped = _dump_diags(diags)
    assert_equal(
        _count_errors(diags),
        2,
        String(t"expected exactly 2 errors, got: {dumped}"),
    )
    assert_true(
        _has_diag_substr(
            diags,
            format_implicit_convert_error(
                String('StringLiteral["hi"]'), String("Int")
            ),
        ),
        String(t"missing implicit conversion error in: {dumped}"),
    )
    assert_true(
        _has_diag_substr(
            diags,
            format_no_attribute_error(String("Int"), String("nope")),
        ),
        String(t"missing no-attribute error in: {dumped}"),
    )
    for i in range(len(diags)):
        assert_false(
            "SIMD" in diags[i].message,
            String(t"SIMD leaked into diagnostic: {diags[i].message}"),
        )

    # Confirm binding `x` kept declared type `Int` (not ERROR_TYPE_ID).
    var found_x = False
    for bi in range(len(bodies)):
        for li in range(len(bodies[bi].bindings)):
            ref lb = bodies[bi].bindings[li]
            if lb.name_str == "x":
                found_x = True
                assert_equal(lb.type_name, String("Int"), "x must keep declared type Int")
                assert_true(lb.type_id != ERROR_TYPE_ID, "x must not become ERROR_TYPE_ID")
    assert_true(found_x, "expected binding x in TypedBody")

    # Also test single-line semicolon form: `var x: Int = "hi"; print(x.nope)`
    var src2 = String('def main():\n    var x: Int = "hi"; print(x.nope)\n')
    var fid2 = ctx.open_overlay("/ws/repro2.mojo", src2)
    var res2 = check_file_bodies(
        ctx,
        fid2,
        src2,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/repro2.mojo"),
    )
    var diags2 = res2[1].copy()
    var dumped2 = _dump_diags(diags2)
    assert_equal(
        _count_errors(diags2),
        2,
        String(t"semicolon form expected 2 errors, got: {dumped2}"),
    )
    assert_true(
        _has_diag_substr(diags2, "'StringLiteral[\"hi\"]' value to 'Int'"),
        String(t"semicolon form missing convert error: {dumped2}"),
    )
    assert_true(
        _has_diag_substr(diags2, "'Int' value has no attribute 'nope'"),
        String(t"semicolon form missing attr error: {dumped2}"),
    )


def test_valid_mojo_1_3_constructs_zero_false_positives() raises:
    var src = String(
        "from std.collections import List\n"
        "\n"
        "@fieldwise_init\n"
        "struct Point(Copyable, Movable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "\n"
        "    def sum(self) -> Int:\n"
        "        return self.x + self.y\n"
        "\n"
        "enum Color:\n"
        "    case Red\n"
        "    case Green\n"
        "    case Blue\n"
        "\n"
        "union Value:\n"
        "    case Empty()\n"
        "    case Num(Int)\n"
        "\n"
        "comptime Answer = 42\n"
        "comptime assert Answer == 42\n"
        "\n"
        "def identity[T: Copyable](x: T) -> T:\n"
        "    return x.copy()\n"
        "\n"
        "def may_fail(flag: Bool) raises -> Int:\n"
        "    if flag:\n"
        '        raise Error("boom")\n'
        "    return 7\n"
        "\n"
        "def caller() -> Int:\n"
        "    return helper(3, 4)\n"
        "\n"
        "def helper(a: Int, b: Int) -> Int:\n"
        "    return a + b\n"
        "\n"
        "def loops_and_match(n: Int, c: Color) -> Int:\n"
        "    var total: Int = 0\n"
        "    for i in range(n):\n"
        "        if i == 2:\n"
        "            continue\n"
        "        if i > 10:\n"
        "            break\n"
        "        total += i\n"
        "    var j: Int = 0\n"
        "    while j < 2:\n"
        "        j += 1\n"
        "    match c:\n"
        "        case Red:\n"
        "            return total\n"
        "        case _:\n"
        "            return total + 1\n"
        "\n"
        "def use_all():\n"
        "    var p = Point(1, 2)\n"
        "    var s = p.sum()\n"
        "    var c: Color = .Red\n"
        "    var a, b = (1, 2)\n"
        "    var f = lambda x: x + 1\n"
        "    comptime if True:\n"
        '        print("ok", s, Answer, a, b, f(1))\n'
        "    try:\n"
        "        _ = may_fail(False)\n"
        "    except e:\n"
        "        print(e)\n"
        "    var v = loops_and_match(5, c)\n"
        "    print(v)\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/valid.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/valid.mojo", src)
    var res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/valid.mojo"),
    )
    var diags = res[1].copy()
    assert_equal(
        _count_errors(diags),
        0,
        String(t"expected 0 FP on valid Mojo 1.3.0 code, got: {_dump_diags(diags)}"),
    )


def test_core_ir_and_body_relative_span_stability() raises:
    var src1 = String(
        "def compute(a: Int, b: Int) -> Int:\n"
        "    var s: Int = a + b\n"
        "    return s\n"
    )
    var src2 = String(
        "# header line 1\n"
        "# header line 2\n"
        "# header line 3\n"
        "# header line 4\n"
        "# header line 5\n"
        "def compute(a: Int, b: Int) -> Int:\n"
        "    var s: Int = a + b\n"
        "    return s\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/s1.mojo", src1)
    mem.write_file("/ws/s2.mojo", src2)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var f1 = ctx.open_overlay("/ws/s1.mojo", src1)
    var f2 = ctx.open_overlay("/ws/s2.mojo", src2)
    var r1 = check_file_bodies(ctx, f1, src1, CancelToken.none())
    var r2 = check_file_bodies(ctx, f2, src2, CancelToken.none())
    assert_equal(_count_errors(r1[1]), 0)
    assert_equal(_count_errors(r2[1]), 0)

    # First body is `compute` in both files.
    ref b1 = r1[0][0]
    ref b2 = r2[0][0]
    assert_true(b1.op_count() >= 4, "expected CoreIR ops emitted for compute")
    assert_true(b2.anchor_offset > b1.anchor_offset, "s2 anchor should shift down")
    assert_equal(len(b1.exprs), len(b2.exprs), "relative expr counts must match")
    for i in range(len(b1.exprs)):
        assert_equal(
            b1.exprs[i].node_offset,
            b2.exprs[i].node_offset,
            "body-relative expr offset drifted after adding comments above fn",
        )
        assert_equal(b1.exprs[i].node_len, b2.exprs[i].node_len)
    assert_equal(b1.op_count(), b2.op_count(), "CoreIR op counts must match")
    var saw_add = False
    var saw_ret = False
    for oi in range(b1.op_count()):
        assert_equal(b1.ir.ops[oi].kind, b2.ir.ops[oi].kind)
        assert_equal(
            b1.ir.ops[oi].span_start,
            b2.ir.ops[oi].span_start,
            "CoreIR op relative span_start drifted",
        )
        assert_equal(b1.ir.ops[oi].span_end, b2.ir.ops[oi].span_end)
        if b1.ir.ops[oi].kind == CoreOpKind.POP_ADD:
            saw_add = True
        if b1.ir.ops[oi].kind == CoreOpKind.LIT_RETURN:
            saw_ret = True
    assert_true(saw_add, "expected POP_ADD op in compute CoreIR")
    assert_true(saw_ret, "expected LIT_RETURN op in compute CoreIR")


def test_undefined_ident_and_call_errors() raises:
    var src = String(
        "def add(a: Int, b: Int) -> Int:\n"
        "    return a + b\n"
        "\n"
        "def test_errs():\n"
        "    _ = ghost_var\n"
        "    _ = add(1)\n"
        '    _ = add("hi", 2)\n'
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/calls.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/calls.mojo", src)
    var res = check_file_bodies(ctx, fid, src, CancelToken.none())
    var diags = res[1].copy()
    var dumped = _dump_diags(diags)
    assert_true(
        _has_diag_substr(diags, "use of unknown declaration 'ghost_var'"),
        String(t"missing unknown decl error: {dumped}"),
    )
    assert_true(
        _count_errors(diags) >= 3,
        String(t"expected >= 3 errors (undef, arity, arg type), got: {dumped}"),
    )


def test_invalid_return_type_and_missing_return() raises:
    var src = String(
        "def bad_ret() -> Int:\n"
        '    return "nope"\n'
        "\n"
        "def missing_ret() -> Int:\n"
        "    return\n"
        "\n"
        "return 1\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/ret.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/ret.mojo", src)
    var res = check_file_bodies(ctx, fid, src, CancelToken.none())
    var diags = res[1].copy()
    var dumped = _dump_diags(diags)
    assert_true(
        _has_diag_substr(
            diags,
            "cannot implicitly convert 'StringLiteral[\"nope\"]' value to 'Int'",
        ),
        String(t"missing invalid return conversion error: {dumped}"),
    )
    assert_true(
        _has_diag_substr(diags, "missing return value in function returning 'Int'"),
        String(t"missing return value error: {dumped}"),
    )
    assert_true(
        _has_diag_substr(diags, "'return' must be inside a function"),
        String(t"missing top-level return error: {dumped}"),
    )


def test_unhandled_raises_and_raise_rules() raises:
    var src = String(
        "def boom() raises -> Int:\n"
        '    raise Error("kaboom")\n'
        "\n"
        "def bad_caller():\n"
        "    _ = boom()\n"
        "\n"
        "def bad_raise():\n"
        '    raise Error("unhandled")\n'
        "\n"
        "def bad_bare() raises:\n"
        "    raise\n"
        "\n"
        "def good_caller() raises:\n"
        "    try:\n"
        "        _ = boom()\n"
        "    except:\n"
        "        raise\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/raises.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/raises.mojo", src)
    var res = check_file_bodies(ctx, fid, src, CancelToken.none())
    var diags = res[1].copy()
    var dumped = _dump_diags(diags)
    assert_true(
        _has_diag_substr(
            diags,
            "cannot call function that may raise in a context that cannot raise",
        ),
        String(t"missing unhandled call raise error: {dumped}"),
    )
    assert_true(
        _has_diag_substr(
            diags,
            "'raise' requires a surrounding 'try' block or the enclosing function to declare 'raises'",
        ),
        String(t"missing raise-outside error: {dumped}"),
    )
    assert_true(
        _has_diag_substr(
            diags,
            "a bare 'raise' can only re-raise an error in an 'except' block",
        ),
        String(t"missing bare-raise error: {dumped}"),
    )
    assert_equal(
        _count_errors(diags),
        3,
        String(t"expected exactly 3 raise errors, got: {dumped}"),
    )


def test_break_continue_outside_loop_and_empty_match() raises:
    var src = String(
        "def bad_cf(x: Int):\n"
        "    break\n"
        "    continue\n"
        "    match x:\n"
        "        pass\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/cf.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/cf.mojo", src)
    var res = check_file_bodies(ctx, fid, src, CancelToken.none())
    var diags = res[1].copy()
    var dumped = _dump_diags(diags)
    assert_true(
        _has_diag_substr(diags, "'break' is not inside a loop"),
        String(t"missing break error: {dumped}"),
    )
    assert_true(
        _has_diag_substr(diags, "'continue' is not inside a loop"),
        String(t"missing continue error: {dumped}"),
    )
    assert_true(
        _has_diag_substr(diags, "'match' statement must have at least one case"),
        String(t"missing empty match error: {dumped}"),
    )


def test_opt_in_deprecated_and_docstring_lints() raises:
    var src = String(
        '@deprecated("use new_fn instead")\n'
        "def old_fn() -> Int:\n"
        '    "bad lowercase summary"\n'
        "    return 1\n"
        "\n"
        "def caller() -> Int:\n"
        "    return old_fn()\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/lint.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/lint.mojo", src)

    # Default: lints OFF -> 0 warnings, 0 errors.
    var off_res = check_file_bodies(ctx, fid, src, CancelToken.none())
    assert_equal(_count_errors(off_res[1]), 0)
    assert_equal(_count_warnings(off_res[1]), 0)

    # Opt-in: deprecated + docstring lints ON.
    var lcfg = LintConfig(
        enable_lints=True,
        check_deprecated=True,
        check_docstrings=True,
    )
    var on_res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(enable_lints=True, lint_config=lcfg),
    )
    var diags = on_res[1].copy()
    var dumped = _dump_diags(diags)
    assert_equal(_count_errors(diags), 0, dumped)
    assert_true(
        _has_diag_substr(diags, "use new_fn instead"),
        String(t"missing @deprecated warning: {dumped}"),
    )
    assert_true(
        _has_diag_substr(diags, "doc string summary should begin with a capital"),
        String(t"missing docstring summary start warning: {dumped}"),
    )
    assert_true(
        _has_diag_substr(diags, "doc string summary should end with a period"),
        String(t"missing docstring summary end warning: {dumped}"),
    )


def test_completion_prefix_mode() raises:
    var src = String(
        "def f():\n"
        "    var count: Int = 10\n"
        "    count.\n"
        "    var after_cursor: Int = 99\n"
    )
    var marker_pos = src.find("count.")
    assert_true(Bool(marker_pos))
    var cursor = UInt32(marker_pos.value() + 6)
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/comp.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/comp.mojo", src)
    var res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(completion_cursor_offset=Optional(cursor)),
    )
    ref b0 = res[0][0]
    assert_true(b0.reached_completion_cursor, "expected completion cursor hit")
    assert_equal(b0.completion_receiver_type_name, String("Int"))
    var saw_count = False
    var saw_after = False
    for i in range(len(b0.completion_locals)):
        if b0.completion_locals[i].name_str == "count":
            saw_count = True
        if b0.completion_locals[i].name_str == "after_cursor":
            saw_after = True
    assert_true(saw_count, "expected count in completion_locals")
    assert_false(saw_after, "prefix check must stop before after_cursor")


def test_implicit_conversion_rules_unit() raises:
    var c1 = can_implicitly_convert_names(String('StringLiteral["hi"]'), String("Int"))
    assert_true(c1.is_rejected())

    var c2 = can_implicitly_convert_names(String('StringLiteral["hi"]'), String("String"))
    assert_true(c2.is_convertible())

    var c3 = can_implicitly_convert_names(String("IntLiteral"), String("Int"))
    assert_true(c3.is_convertible())

    var c4 = can_implicitly_convert_names(String("IntLiteral"), String("Float64"))
    assert_true(c4.is_convertible())

    var c5 = can_implicitly_convert_names(String("None"), String("Optional[Int]"))
    assert_true(c5.is_convertible())

    var c6 = can_implicitly_convert_names(String("Bool"), String("Int"))
    assert_true(c6.is_rejected())

    var c7 = can_implicitly_convert_names(
        String("<error>"), String("Int"), src_is_error=True
    )
    assert_true(c7.is_convertible())
    assert_equal(c7.kind, ConversionKind.ERROR_POISON)

    var dest = ExprDest.for_var_init(ERROR_TYPE_ID, String("Int"))
    assert_equal(dest.context, ExprContext.VAR_INIT)
    assert_true(dest.has_expected_name())


def test_wave5_scoping_postfix_and_header_regressions() raises:
    var src = String(
        "comptime FnT = def[a: MutOrigin](ref [a] arg: Int) thin abi(.c) -> Int\n"
        "\n"
        "struct PlainAliasWrapper:\n"
        "    var ptr: FnT\n"
        "    def __call__(self, mut x: Int) -> Int:\n"
        "        return self.ptr(x)\n"
        "\n"
        "def s21_dependent_default(x: Int) -> Int:\n"
        "    def f[a: Int, b: Int = a]() {imm} -> Int:\n"
        "        return x + a + b\n"
        "    return f[1]()\n"
        "\n"
        "def where_refines[FuncType: def() -> Int](\n"
        "    func: FuncType,\n"
        ") -> Int where conforms_to(FuncType, AnyType):\n"
        "    return 7\n"
        "\n"
        "def use_where_refines() -> Int:\n"
        "    def plain() -> Int:\n"
        "        return 7\n"
        "    return where_refines(plain)\n"
        "\n"
        "def use_lambda_and_partial():\n"
        "    def takes[T: Movable, U: AnyType](f: Some[def(Int) -> T]):\n"
        "        pass\n"
        "    comptime bound = takes[_, Int]\n"
        "    bound(lambda (i: Int) -> Int: i)\n"
        "\n"
        "def multiline_comment_hdr[\n"
        "    T: AnyType,\n"
        "](\n"
        "    # comment with apostrophe's edge case\n"
        "    x: Int,\n"
        "):\n"
        "    if x == 0:\n"
        "        return\n"
        "\n"
        "struct Buf[dtype: DType]:\n"
        "    comptime _Ptr = Pointer[Scalar[Self.dtype], MutAnyOrigin]\n"
        "    comptime _SelfRef = Self._Ptr\n"
        "    var raw: _ForwardLater\n"
        "    def check(self, mut w: Some[Writer]):\n"
        "        var _p = Self._SelfRef\n"
        "        w.write('ok')\n"
        "\n"
        "struct _ForwardLater:\n"
        "    var n: Int\n"
        "\n"
        "comptime _Pick[idx: Int] = idx\n"
        "\n"
        "def ref_and_patterns(opt: Optional[Int]):\n"
        "    var vals = (1, 2)\n"
        "    ref r = vals\n"
        "    _ = r\n"
        "    if case .some(v) = opt:\n"
        "        _ = v\n"
        "    guard case .some(g) = opt else:\n"
        "        return\n"
        "    _ = g\n"
        "    var cm = 1\n"
        "    with cm as (a, b):\n"
        "        _ = a + b\n"
        "\n"
        "def mlir_intrinsic_ok(a: __mlir_type.`vector<4xf32>`):\n"
        "    __mlir_op[`some.unregistered.op %{a}`, _type=__mlir_deferred_type]\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/w5.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/w5.mojo", src)
    var res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w5.mojo"),
    )
    assert_equal(
        _count_errors(res[1]),
        0,
        String(t"expected 0 errors on Wave 5 regression fixtures, got: {_dump_diags(res[1])}"),
    )

    # Verify nesting limit guard stops recursion cleanly without crashing.
    var deep = String("def too_deep(x: Int) -> Int:\n    return ")
    for _ in range(1010):
        deep += "("
    deep += "x"
    for _ in range(1010):
        deep += ")"
    deep += "\n"
    var fid_deep = ctx.open_overlay("/ws/deep.mojo", deep)
    var res_deep = check_file_bodies(
        ctx,
        fid_deep,
        deep,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/deep.mojo", max_expr_nesting_depth=1000),
    )
    assert_true(_count_errors(res_deep[1]) >= 1)

    # Verify genuine undefined variable STILL emits E_UNKNOWN_DECL.
    var bad_undef = String("def bad() -> Int:\n    return definitely_missing_xyz\n")
    var fid_bad = ctx.open_overlay("/ws/bad_undef.mojo", bad_undef)
    var res_bad = check_file_bodies(
        ctx,
        fid_bad,
        bad_undef,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/bad_undef.mojo"),
    )
    assert_true(_count_errors(res_bad[1]) >= 1)
    assert_true(
        "use of unknown declaration 'definitely_missing_xyz'" in _dump_diags(res_bad[1])
    )


def test_wave5_subwave2_aliases_patterns_and_tuples() raises:
    var src = String(
        "from std.ffi import c_int\n"
        "from std.memory import ArcPointer\n"
        "from std.sys import Ordering\n"
        "\n"
        "comptime _, (unpacked_b, unpacked_c) = 1, (2, 3.0)\n"
        "\n"
        "def scalar_and_alias_members[dtype: DType](\n"
        "    u: UInt32,\n"
        "    s: Scalar[dtype],\n"
        "    sp: ImmSpan[Byte, _],\n"
        "    p: MutPointer[Byte, _],\n"
        "    op: MutOpaquePointer[_],\n"
        "    ss: StaticString,\n"
        "    m: SIMD[DType.bool, 4],\n"
        "    a: SIMD[DType.int32, 4],\n"
        ") -> UInt64:\n"
        "    var _n = ss.byte_length()\n"
        "    var _ptr = sp.unsafe_ptr().unsafe_offset(1)\n"
        "    var _q = p.unsafe_offset(1)\n"
        "    var _bp = op.unsafe_bitcast[Byte]()\n"
        "    var _sel = (m and m).select(a, a)\n"
        "    var _c = s.cast[.uint64]()\n"
        "    var _mx = Int.max\n"
        "    return u.cast[.uint64]()\n"
        "\n"
        "def tuple_ret_and_c_alias(x: Int) -> Tuple[Int, Int]:\n"
        "    comptime neg: c_int = -1\n"
        "    _ = neg\n"
        "    var n = 0\n"
        "    n = x\n"
        "    return 10, n\n"
        "\n"
        "def ordering_and_patterns(\n"
        "    opt: Optional[Int],\n"
        "    enabled: Bool,\n"
        "    xs: List[Int],\n"
        "):\n"
        "    comptime ord_val: Ordering = Ordering.sequential\n"
        "    _ = ord_val\n"
        "    while case .some(nn) = opt:\n"
        "        _ = nn\n"
        "    if enabled;\n"
        "        case .some(val) = opt;\n"
        "        val > 0:\n"
        "        _ = val\n"
        "    var _comp = [i for i in range(4)]\n"
        "    var _d = {length = 3}\n"
        "    var _init = {init_with = lambda (): 1}\n"
        "    var _lam = lambda [i](): i\n"
        "    var _lam2 = lambda a, b, -> Int: a + b\n"
        "    [(var first), second] = xs\n"
        "    _ = first\n"
        "    _ = second\n"
        "    _ = unpacked_b\n"
        "    _ = unpacked_c\n"
        "\n"
        "def ord_lit_non_raising() -> UInt8:\n"
        "    comptime ord_tab = UInt8(ord('\\t'))\n"
        "    return ord_tab\n"
        "\n"
        "struct _Box:\n"
        "    var val: Int\n"
        "\n"
        "def arc_deref(b: ArcPointer[_Box]) -> Int:\n"
        "    return b[].val\n"
        "\n"
        "def deferred_mlir_ok():\n"
        "    _ = __mlir_deferred_type[`!llvm.struct<()>`]\n"
        "    _ = __mlir_deferred_attr[`#index.cmp_predicate<eq>`]\n"
        "\n"
        "struct _Addr:\n"
        "    var v: Int\n"
        "    def __init__[addr_space: AddressSpace](out[addr_space] self):\n"
        "        self.v = 0\n"
        "\n"
        "def local_free_fn(a: Int, b: Int, c: Int) -> Int:\n"
        "    return a + b + c\n"
        "\n"
        "def method_not_hijacked(acc: Float64, z: Float64) -> Float64:\n"
        "    return acc.fma(z, z)\n"
        "\n"
        "comptime _pred[T: AnyType]: Bool = True\n"
        "comptime _use_pred = _pred[Int]\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/w5_2.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/w5_2.mojo", src)
    var res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w5_2.mojo"),
    )
    assert_equal(
        _count_errors(res[1]),
        0,
        String(t"expected 0 errors on Wave 5 Sub-Wave 2 fixtures, got: {_dump_diags(res[1])}"),
    )

    # Negative check: genuine missing attribute on Int and Bool subscript still error.
    var bad = String(
        "def bad(x: Int, flag: Bool) -> Int:\n"
        "    var _a = flag[0]\n"
        "    return x.definitely_missing_attr\n"
    )
    var fid_bad = ctx.open_overlay("/ws/w5_2_bad.mojo", bad)
    var res_bad = check_file_bodies(
        ctx,
        fid_bad,
        bad,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w5_2_bad.mojo"),
    )
    var dumped_bad = _dump_diags(res_bad[1])
    assert_true(
        "'Bool' is not subscriptable" in dumped_bad,
        String(t"missing E_NOT_SUBSCRIPTABLE: {dumped_bad}"),
    )
    assert_true(
        "'Int' value has no attribute 'definitely_missing_attr'" in dumped_bad,
        String(t"missing E_NO_ATTRIBUTE: {dumped_bad}"),
    )


def test_wave6_tail_regressions() raises:
    var traits_src = String(
        "trait Base:\n"
        "    def foo(self) -> Int: ...\n"
        "trait Sub(Base):\n"
        "    pass\n"
    )
    var att_src = String(
        "struct Attention[\n"
        "    a: Int,\n"
        "    # comment between params\n"
        "    b: Bool = False,\n"
        "]:\n"
        "    pass\n"
    )
    var dc_src = String(
        "struct DC[t: Int = 0]:\n"
        "    comptime Optional[\n"
        "        t: Int = 0\n"
        "    ] = Optional[DC[t]]\n"
        "    comptime NoneValue = Optional[DC[0]](None)\n"
    )
    var main_src = String(
        "from traits import Sub\n"
        "from att import Attention\n"
        "from dc import DC\n"
        "\n"
        "comptime Gen = __generator_type[label: Int] Int\n"
        "\n"
        "struct MyId:\n"
        "    var raw: UInt32\n"
        "\n"
        "comptime BAD_ID: MyId = MyId(0)\n"
        "\n"
        "struct Holder:\n"
        "    var op: MyId  # @0\n"
        "    def consume(self) -> Tuple[Self, Bool]:\n"
        "        return (Self(self.op), True)\n"
        "    @staticmethod\n"
        "    def deref_self(p: Pointer[Self, MutAnyOrigin]) -> Holder:\n"
        "        return p[]\n"
        "\n"
        "def take_id(x: MyId) -> MyId:\n"
        "    var y = BAD_ID\n"
        "    return y\n"
        "\n"
        "def bool_check(a: Bool, b: Bool, c: UInt8) -> Tuple[Bool, Bool, Bool, UInt8]:\n"
        "    var x = a and not b and c == UInt8(58)\n"
        "    return (x, a, b, c)\n"
        "\n"
        "def call_some(x: Some[Sub]) -> Int:\n"
        "    return x.foo()\n"
        "\n"
        "__extension Attention:\n"
        "    def check_b(self):\n"
        "        comptime assert not Self.b\n"
        "\n"
        "def take_opt_dc(ctx: DC.Optional = DC.NoneValue):\n"
        "    pass\n"
        "\n"
        "def call_opt_dc(ctx: DC):\n"
        "    take_opt_dc(ctx)\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/traits.mojo", traits_src)
    mem.write_file("/ws/att.mojo", att_src)
    mem.write_file("/ws/dc.mojo", dc_src)
    mem.write_file("/ws/w6_tail.mojo", main_src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/w6_tail.mojo", main_src)
    var res = check_file_bodies(
        ctx,
        fid,
        main_src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w6_tail.mojo"),
    )
    var dumped = _dump_diags(res[1])
    assert_equal(_count_errors(res[1]), 0, dumped)


def test_wave7_fp_regressions() raises:
    var pos_src = String(
        "from std.os import abort\n"
        "\n"
        "struct Text:\n"
        "    comptime V = Int\n"
        "\n"
        "trait Alg:\n"
        "    comptime V: Copyable\n"
        "\n"
        "struct Holder[A: Alg]:\n"
        "    var v: Self.A.V\n"
        "\n"
        "struct CM:\n"
        "    def __enter__(mut self) -> Int:\n"
        "        return 1\n"
        "    def __exit__(mut self):\n"
        "        pass\n"
        "\n"
        "def take_int(x: Int):\n"
        "    pass\n"
        "\n"
        "def test_with_init_and_ret() -> Int:\n"
        "    var y: Int\n"
        "    with CM() as val:\n"
        "        y = val + 1\n"
        "        return y\n"
        "\n"
        "def test_match_guard_and_opt(o: Optional[Int]) -> Int:\n"
        "    var res: Int\n"
        "    match o:\n"
        "        case .none:\n"
        "            res = 0\n"
        "        case .some(v) if v > 0:\n"
        "            res = v\n"
        "        case .some(v):\n"
        "            res = -v\n"
        "    return res\n"
        "\n"
        "def test_cmatch[N: Int]() -> Int:\n"
        "    var y: Int\n"
        "    comptime match N:\n"
        "        case 1:\n"
        "            y = 10\n"
        "        case 2:\n"
        "            y = 20\n"
        "        case _:\n"
        "            y = 30\n"
        "    return y\n"
        "\n"
        "def test_xor_and_opt(a: Int, b: Int, opt: Optional[Int]) -> Int:\n"
        "    var x = a ^ b\n"
        "    var y = opt.or_else(0) + opt.or_else(1)\n"
        "    return x + y + a\n"
        "\n"
        "def test_abort_stub() -> Int:\n"
        "    abort('boom')\n"
        "\n"
        "def test_never_fn() -> Never:\n"
        "    abort('never')\n"
        "\n"
        "def test_comptime_shadow[C: Bool](n: Int) -> Int:\n"
        "    comptime if C:\n"
        "        comptime lim = 4\n"
        "        return lim\n"
        "    else:\n"
        "        var lim = n + 1\n"
        "        return lim\n"
        "\n"
        "def test_assoc(h: Holder[Text]):\n"
        "    take_int(h.v)\n"
        "\n"
        "def test_accesses_ret(x: Int) -> Int __accesses(imm x):\n"
        "    return x\n"
        "\n"
        "def test_call_accesses(x: Int) -> Int:\n"
        "    return test_accesses_ret(x)\n"
    )
    var neg_src = String(
        "enum BadE:\n"
        "    case A(Int)\n"
        "union BadU:\n"
        "    case Empty\n"
        "@explicit_destroy('x')\n"
        "trait BadT(Deinitable):\n"
        "    def consume(deinit self): ...\n"
        "union Tok:\n"
        "    case eof()\n"
        "    case word(String)\n"
        "def match_typo(t: Tok):\n"
        "    match t:\n"
        "        case .Word(w):\n"
        "            pass\n"
        "        case Tok.EOF():\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
        "def missing_ret() -> Int:\n"
        "    var _i = 10\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/w7_pos.mojo", pos_src)
    mem.write_file("/ws/w7_neg.mojo", neg_src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid_p = ctx.open_overlay("/ws/w7_pos.mojo", pos_src)
    var res_p = check_file_bodies(
        ctx,
        fid_p,
        pos_src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w7_pos.mojo"),
    )
    assert_equal(_count_errors(res_p[1]), 0, _dump_diags(res_p[1]))

    var fid_n = ctx.open_overlay("/ws/w7_neg.mojo", neg_src)
    var res_n = check_file_bodies(
        ctx,
        fid_n,
        neg_src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w7_neg.mojo"),
    )
    var dumped_n = _dump_diags(res_n[1])
    assert_true(
        "enum case 'A' must not have a payload; declare" in dumped_n,
        String(t"missing enum payload diag: {dumped_n}"),
    )
    assert_true(
        "union case 'Empty' must have parentheses" in dumped_n,
        String(t"missing union parens diag: {dumped_n}"),
    )
    assert_true(
        "@explicit_destroy cannot be used on a trait that conforms to Deinitable" in dumped_n,
        String(t"missing explicit_destroy trait diag: {dumped_n}"),
    )
    assert_true(
        "'Word' is not a case of 'Tok'; did you mean 'word'?" in dumped_n,
        String(t"missing Word typo diag: {dumped_n}"),
    )
    assert_true(
        "'EOF' is not a case of 'Tok'; did you mean 'eof'?" in dumped_n,
        String(t"missing EOF typo diag: {dumped_n}"),
    )
    assert_true(
        "return expected at end of function with results" in dumped_n,
        String(t"missing E_MISSING_RETURN diag: {dumped_n}"),
    )


def test_wave7_subwave2_regressions() raises:
    var pos_src = String(
        "from std.collections import Optional\n"
        "struct Elem(Copyable, Movable):\n"
        "    var x: Int\n"
        "struct MethodTypeIso:\n"
        "    @staticmethod\n"
        "    def make_opt() -> Bool:\n"
        "        var o = Optional(Elem(1))\n"
        "        _ = o\n"
        "        return True\n"
        "struct MovePair(Movable):\n"
        "    var a: String\n"
        "    var b: String\n"
        "    def __init__(out self, *, deinit move: Self):\n"
        "        self.a = move.a^\n"
        "        self.b = move.b^\n"
        "struct CondCopy[T: Movable](Copyable where conforms_to(T, Copyable)):\n"
        "    def dup(self) -> Self:\n"
        "        return self.copy()\n"
        "struct DynAttr:\n"
        "    def __getattr__(self, var name: String) raises -> Int:\n"
        "        return 0\n"
        "    def call_dyn(self) raises -> Int:\n"
        "        return self.missing_but_dynamic()\n"
        "struct LegacyPtr:\n"
        "    @__allow_legacy_any_origin_fields\n"
        "    var p: Pointer[Int, MutAnyOrigin]\n"
        "def inf_and_fin() raises -> Int:\n"
        "    var x: Int\n"
        "    while True:\n"
        "        x = 1\n"
        "        break\n"
        "    try:\n"
        "        pass\n"
        "    finally:\n"
        "        raise Error('boom')\n"
        "    return x\n"
        "def ptr_sub_acc(rhs: Int) -> Int __accesses(none rhs.origin):\n"
        "    return rhs\n"
        "def has_acc(mut v: Int) __accesses(none v):\n"
        "    pass\n"
    )
    var neg_src = String(
        "struct BadAny:\n"
        "    var p: Pointer[Int, MutAnyOrigin]\n"
        "def need_mut[o: MutOrigin]():\n"
        "    pass\n"
        "def call_bad_orig():\n"
        "    need_mut[ImmStaticOrigin]()\n"
        "def eq_bad[o1: ImmOrigin, o2: ImmOrigin]() -> Bool:\n"
        "    comptime if o1.equals[o2]:\n"
        "        return True\n"
        "    return False\n"
        "def bad_ret[T: Movable](a: T) -> Pointer[T, origin_of(a)]:\n"
        "    return Pointer(to=a)\n"
        "def use(x: Int):\n"
        "    pass\n"
        "def typos():\n"
        "    var count = 1\n"
        "    var fooa = 2\n"
        "    var foob = 3\n"
        "    use(coun)\n"
        "    use(foox)\n"
        "    _ = typeof\n"
        "    use(count)\n"
        "    use(fooa)\n"
        "    use(foob)\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/w7s2_pos.mojo", pos_src)
    mem.write_file("/ws/w7s2_neg.mojo", neg_src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid_p = ctx.open_overlay("/ws/w7s2_pos.mojo", pos_src)
    var res_p = check_file_bodies(
        ctx,
        fid_p,
        pos_src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w7s2_pos.mojo"),
    )
    assert_equal(_count_errors(res_p[1]), 0, _dump_diags(res_p[1]))

    var saw_inf_flag = False
    var saw_fin_flag = False
    var saw_any_origin_clause = False
    var saw_acc_kept = False
    for bi in range(len(res_p[0])):
        ref b = res_p[0][bi]
        if ".origin" in b.access_contract_text:
            saw_any_origin_clause = True
        if b.access_contract_text == "__accesses(none v)":
            saw_acc_kept = True
        for oi in range(len(b.ir.ops)):
            ref op = b.ir.ops[oi]
            if (
                op.kind == CoreOpKind.HLCF_RUNTIME_WHILE
                and (op.flags & UInt8(1 << 5)) != UInt8(0)
            ):
                saw_inf_flag = True
            if (
                op.kind == CoreOpKind.HLCF_TRY
                and (op.flags & UInt8(1 << 6)) != UInt8(0)
            ):
                saw_fin_flag = True
    assert_true(saw_inf_flag, "missing LIFE_FLAG_INFINITE_LOOP on while True")
    assert_true(saw_fin_flag, "missing LIFE_FLAG_TRY_HAS_FINALLY on try/finally")
    assert_true(not saw_any_origin_clause, "expected .origin clause filtered on ptr_sub_acc")
    assert_true(saw_acc_kept, "expected __accesses(none v) preserved on has_acc")

    var fid_n = ctx.open_overlay("/ws/w7s2_neg.mojo", neg_src)
    var res_n = check_file_bodies(
        ctx,
        fid_n,
        neg_src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/w7s2_neg.mojo"),
    )
    var dn = _dump_diags(res_n[1])
    assert_true("struct fields cannot expose AnyOrigin" in dn, dn)
    assert_true("cannot be converted from 'ImmOrigin' to 'MutOrigin'" in dn, dn)
    assert_true("origin equality may only be tested in 'where' clauses" in dn, dn)
    assert_true("might expand to a RegisterPassable type" in dn, dn)
    assert_true("use of unknown declaration 'coun'; did you mean 'count'?" in dn, dn)
    assert_true("use of unknown declaration 'typeof'; did you mean 'type_of'?" in dn, dn)
    assert_true("did you mean 'foo" not in dn, dn)


def test_non_ascii_string_literal_regression() raises:
    var src = String(
        "def ret_eacute() -> String:\n"
        '    return "é"\n'
        "def var_eacute():\n"
        '    var s: String = "é"\n'
        "    _ = s\n"
        "def ret_mixed_utf8() -> String:\n"
        '    return "héllo 🚀 world"\n'
        "def var_mixed_utf8():\n"
        '    var s: String = "héllo 🚀 world"\n'
        "    _ = s\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/utf8_repro.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/utf8_repro.mojo", src)
    var res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(file_path="/ws/utf8_repro.mojo"),
    )
    assert_equal(_count_errors(res[1]), 0, _dump_diags(res[1]))


def _diags_equal(a: List[Diagnostic], b: List[Diagnostic]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if (
            a[i].code != b[i].code
            or a[i].message != b[i].message
            or a[i].span.start_byte != b[i].span.start_byte
            or a[i].span.end_byte != b[i].span.end_byte
            or a[i].severity != b[i].severity
        ):
            return False
    return True


def test_file_sema_tables_and_filtered_checking() raises:
    var src = String(
        "def ok_fwd() -> Int:\n"
        "    comptime LocalOnly = Int\n"
        "    var v: LocalOnly = helper()\n"
        "    return v\n"
        "\n"
        "def helper() -> Int:\n"
        "    return 42\n"
        "\n"
        "def bad_fn() -> Int:\n"
        '    var x: Int = "oops"\n'
        "    return x\n"
        "\n"
        "struct Pair:\n"
        "    var a: Int\n"
        "    def bad_method(self):\n"
        "        print(self.no_such_field)\n"
        "\n"
        "def after_local_alias():\n"
        "    var z: LocalOnly = 1\n"
        "    _ = z\n"
    )
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/tables_test.mojo", src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )
    var fid = ctx.open_overlay("/ws/tables_test.mojo", src)
    var tree = parse_source(src, PARSE_FULL)
    var line_idx = FileLineIndex(src)
    var opts = CheckBodyOptions(file_path="/ws/tables_test.mojo")

    # 1. Full check via legacy `check_file_bodies_from_tree`.
    var full_res = check_file_bodies_from_tree(
        ctx, fid, tree, line_idx, CancelToken.none(), opts
    )
    assert_true(_count_errors(full_res[1]) >= 2, _dump_diags(full_res[1]))

    # 2. Full check via `prepare_file_sema_tables` + `check_file_bodies_with_tables`.
    var sig_cache = SigMemoCache()
    var tables = prepare_file_sema_tables(
        ctx, fid, tree, line_idx, CancelToken.none(), opts, sig_cache
    )
    var tabled_res = check_file_bodies_with_tables(
        ctx, tables, sig_cache, tree, line_idx, CancelToken.none(), opts
    )
    assert_true(
        _diags_equal(full_res[1], tabled_res[1]),
        String(t"mismatch full vs tabled: full={_dump_diags(full_res[1])} tabled={_dump_diags(tabled_res[1])}"),
    )

    # Locate child indices and byte spans for `bad_fn` and `Pair`.
    var root = tree.root
    var bad_fn_idx = -1
    var bad_fn_start = UInt32(0)
    var bad_fn_end = UInt32(0)
    var pair_idx = -1
    var pair_start = UInt32(0)
    var pair_end = UInt32(0)
    var off = UInt32(0)
    var n_kids = tree.arena[].node_child_count(root)
    for i in range(n_kids):
        var ch = tree.arena[].node_child_at(root, i)
        var tlen = tree.arena[].child_text_len(ch)
        var ck = tree.arena[].child_kind(ch)
        if ck == SyntaxKind.DECL_FUNC and bad_fn_idx < 0:
            # Third top-level DECL_FUNC is `bad_fn` (after `ok_fwd` and `helper`).
            var chunk = String(src[byte=Int(off) : Int(off + tlen)])
            if "def bad_fn" in chunk:
                bad_fn_idx = i
                bad_fn_start = off
                bad_fn_end = off + tlen
        elif ck == SyntaxKind.DECL_STRUCT:
            pair_idx = i
            pair_start = off
            pair_end = off + tlen
        off += tlen
    assert_true(bad_fn_idx >= 0, "did not find bad_fn child index")
    assert_true(pair_idx >= 0, "did not find Pair struct child index")

    # 3. `only_child_indices` filtering to `bad_fn` matches only `bad_fn` diagnostics.
    var alias_count_before = len(tables.local_alias_targets)
    var only_bad_fn = List[Int]()
    only_bad_fn.append(bad_fn_idx)
    var bad_fn_res = check_file_bodies_with_tables(
        ctx,
        tables,
        sig_cache,
        tree,
        line_idx,
        CancelToken.none(),
        opts,
        only_child_indices=Optional(only_bad_fn^),
    )
    assert_equal(len(tables.local_alias_targets), alias_count_before)
    assert_true(_count_errors(bad_fn_res[1]) >= 1, _dump_diags(bad_fn_res[1]))
    for i in range(len(bad_fn_res[1])):
        var sb = bad_fn_res[1][i].span.start_byte
        assert_true(
            sb >= bad_fn_start and sb < bad_fn_end,
            String(t"unexpected diag outside bad_fn: {_dump_diags(bad_fn_res[1])}"),
        )

    # 4. `min_byte..max_byte` filtering to `Pair` matches only `Pair` diagnostics.
    var pair_res = check_file_bodies_with_tables(
        ctx,
        tables,
        sig_cache,
        tree,
        line_idx,
        CancelToken.none(),
        opts,
        min_byte=pair_start,
        max_byte=pair_end - UInt32(1),
    )
    assert_true(_count_errors(pair_res[1]) >= 1, _dump_diags(pair_res[1]))
    for i in range(len(pair_res[1])):
        var sb = pair_res[1][i].span.start_byte
        assert_true(
            sb >= pair_start and sb < pair_end,
            String(t"unexpected diag outside Pair: {_dump_diags(pair_res[1])}"),
        )

    # 5. Re-running `only_child_indices` on both items together matches full diagnostics.
    var both_idxs = List[Int]()
    for i in range(n_kids):
        both_idxs.append(i)
    var both_res = check_file_bodies_with_tables(
        ctx,
        tables,
        sig_cache,
        tree,
        line_idx,
        CancelToken.none(),
        opts,
        only_child_indices=Optional(both_idxs^),
    )
    assert_true(
        _diags_equal(full_res[1], both_res[1]),
        String(t"mismatch full vs all-index-filtered: {_dump_diags(both_res[1])}"),
    )
    # 6. `ok_fwd`'s local `comptime LocalOnly` must NOT leak into `after_local_alias`.
    assert_false("LocalOnly" in tables.local_alias_targets, "local alias leaked into tables")


def test_zero_copy_imports_and_owner_type_cache() raises:
    var mem = InMemoryFileSystem(working_dir="/ws", fallback_to_os=False)
    var dep_src = String(
        "struct Leaf:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "struct Holder:\n"
        "    var leaf: Leaf\n"
        "    def __init__(out self, leaf: Leaf):\n"
        "        self.leaf = leaf\n"
        "def _internal_val() -> Int:\n"
        "    return 7\n"
        "def pub_val() -> Int:\n"
        "    return 11\n"
    )
    var user_src = String(
        "import dep\n"
        "from dep import Holder as H, _internal_val\n"
        "from dep import *\n"
        "def use_all(h: H) -> Int:\n"
        "    from dep import pub_val as pv\n"
        "    _ = h.leaf.v\n"
        "    _ = h.leaf.no_such_field\n"
        "    _ = dep.pub_val()\n"
        "    _ = _internal_val() + pv() + pub_val()\n"
        "    return h.leaf.v\n"
    )
    mem.write_file("/ws/dep.mojo", dep_src)
    mem.write_file("/ws/user.mojo", user_src)
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots^,
    )
    var fid = ctx.open_overlay("/ws/user.mojo", user_src)
    var tree = parse_source(user_src, PARSE_FULL)
    var lidx = FileLineIndex(user_src)
    var opts = CheckBodyOptions(file_path="/ws/user.mojo", module_name="user")
    var sig_cache = SigMemoCache()
    var tables = prepare_file_sema_tables(
        ctx, fid, tree, lidx, CancelToken.none(), opts, sig_cache
    )
    var res = check_file_bodies_with_tables(
        ctx, tables, sig_cache, tree, lidx, CancelToken.none(), opts
    )
    assert_true(
        _has_diag_substr(res[1], "no_such_field"),
        String(t"expected missing field diag on h.leaf.no_such_field: {_dump_diags(res[1])}"),
    )
    assert_equal(
        _count_errors(res[1]),
        1,
        String(t"unexpected extra errors: {_dump_diags(res[1])}"),
    )
    assert_true(
        len(tables.owner_type_decl_cache) > 0,
        "expected owner_type_decl_cache to populate on cross-module field access",
    )
    # Revision bump must clear `owner_type_decl_cache`.
    tables.sync_revision(ctx.db.revision.value + UInt64(1))
    assert_equal(len(tables.owner_type_decl_cache), 0)

    # `debug_reverify=True` must match normal run and bypass cache writes.
    ctx.db.debug_reverify = True
    var rev_res = check_file_bodies_with_tables(
        ctx, tables, sig_cache, tree, lidx, CancelToken.none(), opts
    )
    ctx.db.debug_reverify = False
    assert_equal(
        _count_errors(rev_res[1]),
        _count_errors(res[1]),
        String(t"debug_reverify mismatch: {_dump_diags(rev_res[1])}"),
    )
    assert_equal(len(tables.owner_type_decl_cache), 0)


def _count_diag_code(diags: List[Diagnostic], code: String) -> Int:
    var n = 0
    for i in range(len(diags)):
        if diags[i].severity == Severity.ERROR and diags[i].code == code:
            n += 1
    return n


def _assert_single_expr_too_deep_note(
    diags: List[Diagnostic], limit: Int, label: String
) raises:
    var too_deep_count = _count_diag_code(diags, String("E_EXPR_TOO_DEEP"))
    assert_equal(
        too_deep_count,
        1,
        String(
            t"{label}: expected exactly 1 E_EXPR_TOO_DEEP, got {too_deep_count} ({_dump_diags(diags)})"
        ),
    )
    var expected_note = String(
        "the nesting limit is ",
        limit,
        "; raise it with --max-expr-nesting-depth",
    )
    var found_note = False
    for i in range(len(diags)):
        if (
            diags[i].severity == Severity.ERROR
            and diags[i].code == "E_EXPR_TOO_DEEP"
        ):
            assert_equal(
                diags[i].message,
                String(
                    "expression is nested too deeply; split it into smaller expressions"
                ),
                String(t"{label}: unexpected E_EXPR_TOO_DEEP message"),
            )
            for ni in range(len(diags[i].notes)):
                if diags[i].notes[ni].message == expected_note:
                    found_note = True
                    break
    assert_true(
        found_note,
        String(
            t"{label}: expected note '{expected_note}', got: {_dump_diags(diags)}"
        ),
    )


def _check_depth_snippet(
    mut ctx: ResolverContext,
    path: String,
    src: String,
    max_depth: Int = 1000,
) raises -> List[Diagnostic]:
    var fid = ctx.open_overlay(path, src)
    var res = check_file_bodies(
        ctx,
        fid,
        src,
        CancelToken.none(),
        CheckBodyOptions(file_path=path, max_expr_nesting_depth=max_depth),
    )
    return res[1].copy()


def _repeat_str(s: String, count: Int) -> String:
    var out = String("")
    for _ in range(count):
        out += s
    return out^


def test_expr_nesting_gap_closure() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. Right-nested binary ops (depths 200 and 400, default limit 1000) surface E_UNKNOWN_DECL.
    var rn_200 = (
        String("def rn200(x: Int) -> Int:\n    return ")
        + _repeat_str("x + (", 200)
        + "no_such_var"
        + _repeat_str(")", 200)
        + "\n"
    )
    var d_rn200 = _check_depth_snippet(ctx, "/ws/rn200.mojo", rn_200, 1000)
    assert_true(
        _count_diag_code(d_rn200, String("E_UNKNOWN_DECL")) >= 1,
        String(t"rn_200 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_rn200)}"),
    )
    assert_equal(_count_diag_code(d_rn200, String("E_EXPR_TOO_DEEP")), 0)

    var rn_400 = (
        String("def rn400(x: Int) -> Int:\n    return ")
        + _repeat_str("x + (", 400)
        + "no_such_var"
        + _repeat_str(")", 400)
        + "\n"
    )
    var d_rn400 = _check_depth_snippet(ctx, "/ws/rn400.mojo", rn_400, 1000)
    assert_true(
        _count_diag_code(d_rn400, String("E_UNKNOWN_DECL")) >= 1,
        String(t"rn_400 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_rn400)}"),
    )
    assert_equal(_count_diag_code(d_rn400, String("E_EXPR_TOO_DEEP")), 0)

    # 2. Nested calls (depth 900, default limit 1000) surface E_UNKNOWN_DECL.
    var call_900 = (
        String(
            "def g(x: Int) -> Int:\n    return x\n"
            "def c900() -> Int:\n    return "
        )
        + _repeat_str("g(", 900)
        + "no_such_var"
        + _repeat_str(")", 900)
        + "\n"
    )
    var d_c900 = _check_depth_snippet(ctx, "/ws/c900.mojo", call_900, 1000)
    assert_true(
        _count_diag_code(d_c900, String("E_UNKNOWN_DECL")) >= 1,
        String(t"call_900 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_c900)}"),
    )
    assert_equal(_count_diag_code(d_c900, String("E_EXPR_TOO_DEEP")), 0)

    # 3. Nested list / dict / subscript (depth 500, default limit 1000) surface E_UNKNOWN_DECL.
    var list_500 = (
        String("def l500():\n    _ = ")
        + _repeat_str("[", 500)
        + "no_such_var"
        + _repeat_str("]", 500)
        + "\n"
    )
    var d_l500 = _check_depth_snippet(ctx, "/ws/l500.mojo", list_500, 1000)
    assert_true(
        _count_diag_code(d_l500, String("E_UNKNOWN_DECL")) >= 1,
        String(t"list_500 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_l500)}"),
    )

    var dict_500 = (
        String("def d500():\n    _ = ")
        + _repeat_str("{0: ", 500)
        + "no_such_var"
        + _repeat_str("}", 500)
        + "\n"
    )
    var d_d500 = _check_depth_snippet(ctx, "/ws/d500.mojo", dict_500, 1000)
    assert_true(
        _count_diag_code(d_d500, String("E_UNKNOWN_DECL")) >= 1,
        String(t"dict_500 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_d500)}"),
    )

    var sub_500 = (
        String("def s500(a: List[Int]):\n    _ = ")
        + _repeat_str("a[", 500)
        + "no_such_var"
        + _repeat_str("]", 500)
        + "\n"
    )
    var d_s500 = _check_depth_snippet(ctx, "/ws/s500.mojo", sub_500, 1000)
    assert_true(
        _count_diag_code(d_s500, String("E_UNKNOWN_DECL")) >= 1,
        String(t"sub_500 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_s500)}"),
    )

    # 4. Inline conditional chains: depth 500 surfaces E_UNKNOWN_DECL; depth 1005 emits 1 E_EXPR_TOO_DEEP + note.
    var if_500 = (
        String("def if500(x: Int, c: Bool) -> Int:\n    return ")
        + _repeat_str("x if c else ", 500)
        + "no_such_var\n"
    )
    var d_if500 = _check_depth_snippet(ctx, "/ws/if500.mojo", if_500, 1000)
    assert_true(
        _count_diag_code(d_if500, String("E_UNKNOWN_DECL")) >= 1,
        String(t"if_500 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_if500)}"),
    )
    assert_equal(_count_diag_code(d_if500, String("E_EXPR_TOO_DEEP")), 0)

    var if_1005 = (
        String("def if1005(x: Int, c: Bool) -> Int:\n    return ")
        + _repeat_str("x if c else ", 1005)
        + "x\n"
    )
    var d_if1005 = _check_depth_snippet(ctx, "/ws/if1005.mojo", if_1005, 1000)
    _assert_single_expr_too_deep_note(d_if1005, 1000, String("if_1005"))

    # 5. Right-associative `**`: 1000 operands (999 `**`) valid; 25 operands at limit 20 emits E_EXPR_TOO_DEEP + note.
    var pow_1000 = (
        String("def p1000(x: Int) -> Int:\n    return ")
        + _repeat_str("x ** ", 999)
        + "x\n"
    )
    var d_p1000 = _check_depth_snippet(ctx, "/ws/p1000.mojo", pow_1000, 1000)
    assert_equal(
        _count_errors(d_p1000),
        0,
        String(t"pow_1000 expected 0 errors, got: {_dump_diags(d_p1000)}"),
    )

    var pow_25 = (
        String("def p25(x: Int) -> Int:\n    return ")
        + _repeat_str("x ** ", 24)
        + "x\n"
    )
    var d_p25 = _check_depth_snippet(ctx, "/ws/p25.mojo", pow_25, 20)
    _assert_single_expr_too_deep_note(d_p25, 20, String("pow_25@20"))

    # 6. Deep unary prefix chain (2000 `-`): no crash, surfaces E_UNKNOWN_DECL.
    var unary_2000 = (
        String("def u2000() -> Int:\n    return ")
        + _repeat_str("-", 2000)
        + "no_such_var\n"
    )
    var d_u2000 = _check_depth_snippet(ctx, "/ws/u2000.mojo", unary_2000, 1000)
    assert_true(
        _count_diag_code(d_u2000, String("E_UNKNOWN_DECL")) >= 1,
        String(t"unary_2000 must emit E_UNKNOWN_DECL, got: {_dump_diags(d_u2000)}"),
    )
    assert_equal(_count_diag_code(d_u2000, String("E_EXPR_TOO_DEEP")), 0)

    # 7. Nested parens boundary: 1000 valid, 1001 emits exactly 1 E_EXPR_TOO_DEEP + note.
    var parens_1000 = (
        String("def par1000(x: Int) -> Int:\n    return ")
        + _repeat_str("(", 1000)
        + "x"
        + _repeat_str(")", 1000)
        + "\n"
    )
    var d_par1000 = _check_depth_snippet(
        ctx, "/ws/par1000.mojo", parens_1000, 1000
    )
    assert_equal(
        _count_errors(d_par1000),
        0,
        String(t"parens_1000 expected 0 errors, got: {_dump_diags(d_par1000)}"),
    )

    var parens_1001 = (
        String("def par1001(x: Int) -> Int:\n    return ")
        + _repeat_str("(", 1001)
        + "x"
        + _repeat_str(")", 1001)
        + "\n"
    )
    var d_par1001 = _check_depth_snippet(
        ctx, "/ws/par1001.mojo", parens_1001, 1000
    )
    _assert_single_expr_too_deep_note(d_par1001, 1000, String("parens_1001"))

    # 8. Custom max_expr_nesting_depth=20 on if_25 and call_25.
    var if_25 = (
        String("def if25(x: Int, c: Bool) -> Int:\n    return ")
        + _repeat_str("x if c else ", 25)
        + "x\n"
    )
    var d_if25 = _check_depth_snippet(ctx, "/ws/if25.mojo", if_25, 20)
    _assert_single_expr_too_deep_note(d_if25, 20, String("if_25@20"))

    var call_25 = (
        String(
            "def g(x: Int) -> Int:\n    return x\n"
            "def c25(x: Int) -> Int:\n    return "
        )
        + _repeat_str("g(", 25)
        + "x"
        + _repeat_str(")", 25)
        + "\n"
    )
    var d_c25 = _check_depth_snippet(ctx, "/ws/c25.mojo", call_25, 20)
    _assert_single_expr_too_deep_note(d_c25, 20, String("call_25@20"))


def test_paren_call_res_pos_advances() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. Valid-syntax binop, nested-paren, unary, and tuple-call forms:
    # must terminate cleanly with 0 bogus E_NO_MATCHING_CALL diagnostics.
    var valid_src = String(
        "def f1(foo: Int) -> Int:\n"
        "    return 1 + (2 + 3 + foo)(1, 2, 3)\n"
        "\n"
        "def f2(foo: Int) -> Int:\n"
        "    return ((2 + 3 + foo)(1, 2, 3))\n"
        "\n"
        "def f3(foo: Int) -> Int:\n"
        "    return -(2 + 3 + foo)(1, 2, 3)\n"
        "\n"
        "def f4(a: Int, b: Int, c: Int) -> Int:\n"
        "    return 1 + (a, b)(c)\n"
        "\n"
        "def f5(a: Int, b: Int, c: Int, x: Int) -> Int:\n"
        "    return (a, b)(c) + x\n"
    )
    var d_valid = _check_depth_snippet(ctx, "/ws/paren_call_ok.mojo", valid_src)
    assert_equal(
        _count_diag_code(d_valid, String("E_NO_MATCHING_CALL")),
        0,
        String(t"unexpected E_NO_MATCHING_CALL: {_dump_diags(d_valid)}"),
    )
    assert_equal(
        _count_errors(d_valid),
        0,
        String(t"expected 0 errors on paren-call forms, got: {_dump_diags(d_valid)}"),
    )

    # 2. Undefined inner/arg names must surface exactly 1 E_UNKNOWN_DECL each
    # and 0 bogus E_NO_MATCHING_CALL diagnostics (also exercises `:9263` else branch
    # via `1 + (a, b)(missing_qux)`).
    var undef_src = String(
        "def u1() -> Int:\n"
        "    return 1 + (2 + 3 + missing_foo)(1, 2, 3)\n"
        "\n"
        "def u2() -> Int:\n"
        "    return ((2 + 3 + missing_bar)(1, 2, 3))\n"
        "\n"
        "def u3() -> Int:\n"
        "    return -(2 + 3 + missing_baz)(1, 2, 3)\n"
        "\n"
        "def u4(a: Int, b: Int) -> Int:\n"
        "    return 1 + (a, b)(missing_qux)\n"
    )
    var d_undef = _check_depth_snippet(ctx, "/ws/paren_call_undef.mojo", undef_src)
    assert_equal(
        _count_diag_code(d_undef, String("E_NO_MATCHING_CALL")),
        0,
        String(t"unexpected E_NO_MATCHING_CALL on undef: {_dump_diags(d_undef)}"),
    )
    assert_equal(
        _count_diag_code(d_undef, String("E_UNKNOWN_DECL")),
        4,
        String(t"expected exactly 4 E_UNKNOWN_DECL, got: {_dump_diags(d_undef)}"),
    )
    assert_true(_has_diag_substr(d_undef, "missing_foo"))
    assert_true(_has_diag_substr(d_undef, "missing_bar"))
    assert_true(_has_diag_substr(d_undef, "missing_baz"))
    assert_true(_has_diag_substr(d_undef, "missing_qux"))


def test_m2_1_valid_and_negative_regressions() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pkg/__init__.mojo", "")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. CStringSpan / Optional parametric & origin precision (positive + negative guards).
    var cstr_src = String(
        "from std.ffi import CStringSpan\n"
        "from std.python._cpython import PyMethodDef\n"
        "struct Foo[T: AnyType](Copyable, Movable):\n"
        "    var x: Int\n"
        "def ok_cstr(name: StaticString, mut m: PyMethodDef):\n"
        "    m.method_name = name.as_c_string_span()\n"
        "    var o: Optional[CStringSpan[ImmStaticOrigin]] = name.as_c_string_span()\n"
        "    _ = o\n"
        "def bad_cstr_and_opt(s: String, name: StaticString, mut m: PyMethodDef):\n"
        "    m.method_name = s.as_c_string_span()\n"
        "    var o1: Optional[CStringSpan[ImmStaticOrigin]] = s.as_c_string_span()\n"
        "    var o2: CStringSpan[MutOrigin] = name.as_c_string_span()\n"
        "    var o3: Optional[CStringSpan[MutOrigin]] = name.as_c_string_span()\n"
        "    var a: Optional[List[String]] = List[Int]()\n"
        "    var b: Optional[Foo[String]] = Foo[Int](1)\n"
        "    var c: Optional[Span[Int, MutOrigin]] = Span[Int, ImmOrigin]()\n"
        "    _ = (o1, o2, o3, a, b, c)\n"
    )
    var d_cstr = _check_depth_snippet(ctx, "/ws/m21_cstr.mojo", cstr_src)
    assert_equal(
        _count_diag_code(d_cstr, String("E_IMPLICIT_CONVERT")),
        7,
        String(t"expected 7 negative-guard E_IMPLICIT_CONVERT, got: {_dump_diags(d_cstr)}"),
    )

    # 2. 1-tuple trailing comma, outer_close fixes, TString, multiline return, comptime assert.
    var pos_src = String(
        "from std.format.tstring import TString\n"
        "def take_ts(arg1: TString, arg2: String):\n"
        "    pass\n"
        "def is_prime_like(x: Int) -> Bool:\n"
        "    return x > 1\n"
        "def ov_prime[N: Int](x: Int) -> Int where is_prime_like(N):\n"
        "    return x + N\n"
        "def ov_prime[N: Int](x: Int) -> Int where not is_prime_like(N):\n"
        "    return x - N\n"
        "def test_ok[N: Int](name: String, x: Int) -> Int:\n"
        "    take_ts(t\"Arg: {name}!\", \"test\")\n"
        "    t\"not a docstring\"\n"
        "    var t1: Tuple[Int] = (Int(4),)\n"
        "    var t2: Tuple[Int] = ((Int(4),))\n"
        "    _ = (t1, t2)\n"
        "    comptime assert is_prime_like(N)\n"
        "    return ov_prime[N](x)\n"
        "def ret_one_tup() -> Tuple[Int]:\n"
        "    return Int(4),\n"
        "def ret_multiline() -> Int:\n"
        "    return\n"
        "        17\n"
    )
    var d_pos = _check_depth_snippet(ctx, "/ws/m21_pos.mojo", pos_src)
    assert_equal(
        _count_errors(d_pos),
        0,
        String(t"expected 0 errors on M2.1 positives, got: {_dump_diags(d_pos)}"),
    )
    assert_equal(
        _count_diag_code(d_pos, String("W_DOCSTRING_SUMMARY")),
        0,
        String(t"t-string must not trigger docstring lint: {_dump_diags(d_pos)}"),
    )

    # Without `comptime assert`, `ov_prime[N](x)` must remain ambiguous.
    var amb_src = String(
        "def is_prime_like(x: Int) -> Bool:\n"
        "    return x > 1\n"
        "def ov_prime[N: Int](x: Int) -> Int where is_prime_like(N):\n"
        "    return x + N\n"
        "def ov_prime[N: Int](x: Int) -> Int where not is_prime_like(N):\n"
        "    return x - N\n"
        "def test_amb[N: Int](x: Int) -> Int:\n"
        "    return ov_prime[N](x)\n"
    )
    var d_amb = _check_depth_snippet(ctx, "/ws/m21_amb.mojo", amb_src)
    assert_equal(
        _count_diag_code(d_amb, String("E_OVERLOAD_INDETERMINATE")),
        1,
        String(t"expected E_OVERLOAD_INDETERMINATE without comptime assert, got: {_dump_diags(d_amb)}"),
    )
    assert_true(
        _has_diag_substr(d_amb, "ambiguous call to 'ov_prime': lacking evidence to select candidate"),
        String(t"expected Mojo 1.3.0 ambiguous call message: {_dump_diags(d_amb)}"),
    )

    # 3. `outer_close` fixes: `tup_next_pos` and `hit_paren_limit`.
    var tup_next_src = "def f() -> Int:\n    return ((1, 2)) + missing_after_tup\n"
    var d_tn = _check_depth_snippet(ctx, "/ws/m21_tn.mojo", tup_next_src)
    assert_true(
        _has_diag_substr(d_tn, "missing_after_tup"),
        String(t"expected missing_after_tup via outer_close: {_dump_diags(d_tn)}"),
    )
    var lim_src = "def f() -> Int:\n    return (((1))) + missing_after_lim\n"
    var d_lim = _check_depth_snippet(ctx, "/ws/m21_lim.mojo", lim_src, 2)
    assert_true(
        _count_diag_code(d_lim, String("E_EXPR_TOO_DEEP")) >= 1,
        String(t"expected E_EXPR_TOO_DEEP: {_dump_diags(d_lim)}"),
    )
    assert_true(
        _has_diag_substr(d_lim, "missing_after_lim"),
        String(t"expected missing_after_lim via outer_close: {_dump_diags(d_lim)}"),
    )

    # 4. No-`-I` package-dir comptime annotation & per-element indeterminate tuple propagation.
    var mem_no_i = InMemoryFileSystem(working_dir="/ws/pkg")
    mem_no_i.write_file("/ws/pkg/__init__.mojo", "")
    var ctx_no_i = ResolverContext(
        VfsStore.in_memory(mem_no_i^),
        base_image=Optional(img),
        include_roots=List[String](),
        working_dir="/ws/pkg",
    )
    var pkg_src = String(
        "from ._missing import UNRES_CONST\n"
        "comptime BUF_DTYPE: Int32 = 0\n"
        "comptime BAD_STR: String = \"hi\"\n"
        "comptime RE_ALIAS = UNRES_CONST\n"
        "def ok_typed() -> Tuple[Int32, Bool]:\n"
        "    return (BUF_DTYPE, True)\n"
        "def bad_typed() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_STR, True)\n"
        "def ok_unres() -> Tuple[Int32, Optional[Int]]:\n"
        "    return (RE_ALIAS, None)\n"
        "def bad_sibling() -> Tuple[Int32, Bool]:\n"
        "    return (RE_ALIAS, \"not_bool\")\n"
    )
    var d_pkg = _check_depth_snippet(ctx_no_i, "/ws/pkg/mod.mojo", pkg_src)
    assert_equal(
        _count_diag_code(d_pkg, String("E_IMPLICIT_CONVERT")),
        2,
        String(t"expected 2 E_IMPLICIT_CONVERT (BAD_STR + bad_sibling), got: {_dump_diags(d_pkg)}"),
    )
    assert_true(
        _has_diag_substr(d_pkg, "Tuple[String, Bool]"),
        String(t"expected 'Tuple[String, Bool]' in diag: {_dump_diags(d_pkg)}"),
    )
    assert_true(
        _has_diag_substr(d_pkg, "StringLiteral"),
        String(t"expected sibling mismatch StringLiteral in diag: {_dump_diags(d_pkg)}"),
    )


def test_m2_1_iter2_regressions() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. comptime assert inside try / else / finally must not leak out.
    var try_src = String(
        "def is_prime_like(x: Int) -> Bool:\n"
        "    return x > 1\n"
        "def ov[N: Int](x: Int) -> Int where is_prime_like(N):\n"
        "    return x + N\n"
        "def ov[N: Int](x: Int) -> String where not is_prime_like(N):\n"
        "    return \"no\"\n"
        "def leak_try[N: Int](x: Int) -> String:\n"
        "    try:\n"
        "        comptime assert is_prime_like(N)\n"
        "    except:\n"
        "        pass\n"
        "    return ov[N](x)\n"
        "def leak_else[N: Int](x: Int) -> String:\n"
        "    try:\n"
        "        pass\n"
        "    except:\n"
        "        pass\n"
        "    else:\n"
        "        comptime assert is_prime_like(N)\n"
        "    return ov[N](x)\n"
        "def leak_finally[N: Int](x: Int) -> String:\n"
        "    try:\n"
        "        pass\n"
        "    finally:\n"
        "        comptime assert is_prime_like(N)\n"
        "    return ov[N](x)\n"
    )
    var d_try = _check_depth_snippet(ctx, "/ws/it2_try.mojo", try_src)
    assert_equal(
        _count_diag_code(d_try, String("E_OVERLOAD_INDETERMINATE")),
        3,
        String(t"expected 3 E_OVERLOAD_INDETERMINATE (try/else/finally), got: {_dump_diags(d_try)}"),
    )
    assert_true(
        _has_diag_substr(d_try, "ambiguous call to 'ov': lacking evidence to select candidate"),
        String(t"expected Mojo 1.3.0 ambiguous call message: {_dump_diags(d_try)}"),
    )

    # 2. Single-line `def ... where P: return ...` + whitespace normalization.
    var sl_ws_src = String(
        "def is_prime_like(x: Int) -> Bool: return x > 1\n"
        "def p(x: Int) -> Bool: return x > 0\n"
        "def p2(a: Int, b: Int) -> Bool: return a > b\n"
        "def ov_sl[N: Int](x: Int) -> Int where is_prime_like(N): return x + N\n"
        "def ov_sl[N: Int](x: Int) -> String where not is_prime_like(N): return \"no\"\n"
        "def ov_add[N: Int](x: Int) -> Int where p(N+1): return x\n"
        "def ov_add[N: Int](x: Int) -> String where not p(N + 1): return \"no\"\n"
        "def ov_two[A: Int, B: Int](x: Int) -> Int where p2(A,B): return x\n"
        "def ov_two[A: Int, B: Int](x: Int) -> String where not p2(A, B): return \"no\"\n"
        "def ov_eq[N: Int](x: Int) -> Int where N==2: return x\n"
        "def ov_eq[N: Int](x: Int) -> String where not N == 2: return \"no\"\n"
        "def t_sl[N: Int](x: Int) -> Int:\n"
        "    comptime assert is_prime_like(N)\n"
        "    var s: String = ov_sl[N](x)\n"
        "    return 0\n"
        "def t_add[N: Int](x: Int) -> Int:\n"
        "    comptime assert p(N + 1)\n"
        "    var s: String = ov_add[N](x)\n"
        "    return 0\n"
        "def t_two[A: Int, B: Int](x: Int) -> Int:\n"
        "    comptime assert p2(A,B)\n"
        "    var s: String = ov_two[A, B](x)\n"
        "    return 0\n"
        "def t_eq[N: Int](x: Int) -> Int:\n"
        "    comptime assert N == 2\n"
        "    var s: String = ov_eq[N](x)\n"
        "    return 0\n"
    )
    var d_sl = _check_depth_snippet(ctx, "/ws/it2_sl_ws.mojo", sl_ws_src)
    assert_equal(
        _count_diag_code(d_sl, String("E_IMPLICIT_CONVERT")),
        4,
        String(t"expected 4 E_IMPLICIT_CONVERT (sl/add/two/eq), got: {_dump_diags(d_sl)}"),
    )

    # 3. Unrelated non-"True" comptime assert preserves E_AMBIGUOUS_CALL.
    var unrel_src = String(
        "def is_prime_like(x: Int) -> Bool: return x > 1\n"
        "def other(x: Int) -> Bool: return x == 0\n"
        "def ov[N: Int](x: Int) -> Int where is_prime_like(N): return x + N\n"
        "def ov[N: Int](x: Int) -> String where not is_prime_like(N): return \"no\"\n"
        "def u1[N: Int](x: Int) -> Float64:\n"
        "    comptime assert 1 == 1\n"
        "    return ov[N](x)\n"
        "def u2[N: Int](x: Int) -> Float64:\n"
        "    comptime assert other(N)\n"
        "    return ov[N](x)\n"
        "def u3[N: Int, M: Int](x: Int) -> Float64:\n"
        "    comptime assert is_prime_like(M)\n"
        "    return ov[N](x)\n"
    )
    var d_unrel = _check_depth_snippet(ctx, "/ws/it2_unrel.mojo", unrel_src)
    assert_equal(
        _count_diag_code(d_unrel, String("E_OVERLOAD_INDETERMINATE")),
        3,
        String(t"expected 3 E_OVERLOAD_INDETERMINATE on unrelated asserts, got: {_dump_diags(d_unrel)}"),
    )
    assert_true(
        _has_diag_substr(d_unrel, "ambiguous call to 'ov': lacking evidence to select candidate"),
        String(t"expected Mojo 1.3.0 ambiguous call message: {_dump_diags(d_unrel)}"),
    )

    # 4. `_base_alias_declared_type` line-1 non-contamination (FP & FN).
    var mem_b = InMemoryFileSystem(working_dir="/proj")
    mem_b.write_file("/proj/cpack/__init__.mojo", "")
    mem_b.write_file(
        "/proj/cpack/consts.mojo",
        "comptime BAD_STR: String = \"hi\"\ncomptime GOOD_INT = 0\ncomptime BAD_UNANN = \"hello\"\n",
    )
    mem_b.write_file(
        "/proj/cpack/consts2.mojo",
        "comptime A: Int = 1\ncomptime B = \"hello\"\n",
    )
    var roots_b = List[String]()
    roots_b.append("/proj")
    var ctx_b = ResolverContext(
        VfsStore.in_memory(mem_b^),
        base_image=Optional(img),
        include_roots=roots_b^,
        working_dir="/proj",
    )
    var nc_src = String(
        "from cpack.consts import BAD_STR, GOOD_INT, BAD_UNANN\n"
        "from cpack.consts2 import B\n"
        "def ok_good() -> Tuple[Int32, Bool]:\n"
        "    return (GOOD_INT, True)\n"
        "def bad_str() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_STR, True)\n"
        "def bad_unann() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_UNANN, True)\n"
        "def bad_b() -> Tuple[Int32, Bool]:\n"
        "    return (B, True)\n"
    )
    var d_nc = _check_depth_snippet(ctx_b, "/proj/nc.mojo", nc_src)
    assert_equal(
        _count_diag_code(d_nc, String("E_IMPLICIT_CONVERT")),
        3,
        String(t"expected 3 E_IMPLICIT_CONVERT (BAD_STR, BAD_UNANN, B; not GOOD_INT), got: {_dump_diags(d_nc)}"),
    )

    # 5. Same-file unannotated comptime literal & local tuple_elem_indet persistence.
    var sf_src = String(
        "from nonexistent_pkg import RE_ALIAS\n"
        "comptime TOP_STR = \"hi\"\n"
        "comptime TOP_INT = 0\n"
        "def bad_sf_tup() -> Tuple[Int32, Bool]:\n"
        "    return (TOP_STR, True)\n"
        "def bad_sf_scalar() -> Int32:\n"
        "    return TOP_STR\n"
        "def ok_sf_int() -> Tuple[Int32, Bool]:\n"
        "    return (TOP_INT, True)\n"
        "def ok_var_t() -> Tuple[Int32, Bool]:\n"
        "    var t = (RE_ALIAS, True)\n"
        "    return t\n"
        "def ok_var_t1() -> Tuple[Int32]:\n"
        "    var t = (RE_ALIAS,)\n"
        "    return t\n"
        "def bad_var_t() -> Tuple[Int32, Bool]:\n"
        "    var t = (RE_ALIAS, \"bad\")\n"
        "    return t\n"
        "def bad_var_t_shadow() -> Tuple[Int32, Bool]:\n"
        "    var t = (RE_ALIAS, True)\n"
        "    if True:\n"
        "        var t = (1, \"bad\")\n"
        "        return t\n"
        "    return t\n"
    )
    var d_sf = _check_depth_snippet(ctx, "/ws/it2_sf.mojo", sf_src)
    assert_equal(
        _count_diag_code(d_sf, String("E_IMPLICIT_CONVERT")),
        4,
        String(t"expected 4 E_IMPLICIT_CONVERT (TOP_STR tup/scalar, bad_var_t, bad_var_t_shadow), got: {_dump_diags(d_sf)}"),
    )

    # 6. Calling extension methods across mutual wildcard cycle must emit 0 E_QUERY_CYCLE.
    var mem_c = InMemoryFileSystem(working_dir="/cyc")
    mem_c.write_file("/cyc/wc_cyc/__init__.mojo", "from .a import *\nstruct Hub:\n    pass\n")
    mem_c.write_file("/cyc/wc_cyc/a.mojo", "from .b import *\n__extension String:\n    def cyc_a(self) -> Int:\n        return 5\n")
    mem_c.write_file("/cyc/wc_cyc/b.mojo", "from .a import *\n__extension String:\n    def cyc_b(self) -> Int:\n        return 6\n")
    var roots_c = List[String]()
    roots_c.append("/cyc")
    var ctx_c = ResolverContext(
        VfsStore.in_memory(mem_c^),
        base_image=Optional(img),
        include_roots=roots_c^,
        working_dir="/cyc",
    )
    var cyc_src = String(
        "from wc_cyc import Hub\n"
        "def call_cyc(s: String) -> Int:\n"
        "    return s.cyc_a() + s.cyc_b()\n"
    )
    var d_cyc = _check_depth_snippet(ctx_c, "/cyc/main.mojo", cyc_src)
    assert_equal(
        _count_diag_code(d_cyc, String("E_QUERY_CYCLE")),
        0,
        String(t"expected 0 E_QUERY_CYCLE on wildcard cycle call, got: {_dump_diags(d_cyc)}"),
    )
    assert_equal(
        _count_errors(d_cyc),
        0,
        String(t"expected 0 errors calling s.cyc_a() + s.cyc_b(), got: {_dump_diags(d_cyc)}"),
    )

    # 7. Synthetic DeclId collision regression: StaticString() 0-arg call must not
    # carry a global DeclId into body.ir (`lifetimes` E_USE_UNINIT is verified end-to-end
    # in test_cli_v4.mojo::test_stdlib_unicode_cpython_no_declid_collision).
    var declid_src = String(
        "from std.os import abort\n"
        "def test_after_zero_arg(flag: Bool) -> Int:\n"
        "    var s = StaticString()\n"
        "    var uninit: Int\n"
        "    if flag:\n"
        "        abort(\"boom\")\n"
        "    _ = s\n"
        "    return uninit\n"
    )
    var did_fid = ctx.open_overlay(String("/ws/it2_declid.mojo"), declid_src)
    var did_res = check_file_bodies(
        ctx,
        did_fid,
        declid_src,
        CancelToken.none(),
        CheckBodyOptions(file_path=String("/ws/it2_declid.mojo")),
    )
    var saw_static_str_call = False
    var saw_abort_call = False
    for bi in range(len(did_res[0])):
        ref b = did_res[0][bi]
        for oi in range(len(b.ir.ops)):
            ref op = b.ir.ops[oi]
            if (
                op.kind == CoreOpKind.LIT_REF
                or op.kind == CoreOpKind.LIT_DECL_REF
                or op.kind == CoreOpKind.LIT_GETATTR
            ):
                assert_false(
                    op.callee_decl.is_valid(),
                    "non-call expr op must not store global DeclId in callee_decl",
                )
            elif op.kind == CoreOpKind.LIT_CALL:
                if op.callee_decl.is_valid():
                    assert_true(
                        Int(op.callee_decl.raw) < len(b.ir.decls),
                        "LIT_CALL callee_decl must be body-local (< len(body.ir.decls))",
                    )
                var nm = (
                    b.ir.resolve_str(op.name_sym)
                    if op.name_sym.is_valid()
                    else String("")
                )
                var ty_nm = (
                    b.ir.types.format_type(op.type_id, b.ir.strings)
                    if op.type_id.is_valid()
                    else String("")
                )
                if nm == "StaticString" or ty_nm == "StaticString":
                    saw_static_str_call = True
                    assert_false(
                        op.callee_decl.is_valid(),
                        "0-arg StaticString() LIT_CALL must leave callee_decl INVALID",
                    )
                elif nm == "abort":
                    saw_abort_call = True
    assert_true(saw_static_str_call, "expected StaticString LIT_CALL")
    assert_true(saw_abort_call, "expected abort LIT_CALL")


def test_m2_1_iter3_regressions() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pkg/__init__.mojo", "")
    mem.write_file(
        "/ws/pkg/consts.mojo",
        "comptime BASE: Int32 = 1\n"
        "comptime DERIVED = BASE + 1\n"
        "comptime ALIAS_DERIVED = DERIVED\n"
        "comptime FLAG = True\n"
        "comptime NOT_FLAG = not FLAG\n"
        "comptime BIT_OR = Int32(1) | Int32(2)\n"
        "comptime BAD_STR = \"hi\"\n"
        "comptime BAD_STR_ANN: String = \"hi\"\n",
    )
    mem.write_file("/ws/pkg/sub.mojo", "comptime A: Int32 = 0\n")
    mem.write_file("/ws/pkg/mid.mojo", "from .sub import A\ncomptime B = A\n")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. `-> fn(Int) raises -> Int` must NOT mark outer fn as raising; outer `raises` and `@inline(.always) ... raises` MUST.
    var fn_raises_src = String(
        "def returns_plain() -> fn(Int) -> Int:\n"
        "    pass\n"
        "def returns_raising() -> fn(Int) raises -> Int:\n"
        "    pass\n"
        "def returns_raising_outer() -> fn(Int) raises -> Int raises:\n"
        "    pass\n"
        "@inline(.always)\n"
        "def dec_raises() raises -> Int:\n"
        "    raise Error(\"boom\")\n"
        "@inline(.always)\n"
        "def dec_returns_raising() -> fn(Int) raises -> Int:\n"
        "    pass\n"
        "def caller_ok():\n"
        "    _ = returns_plain()\n"
        "    _ = returns_raising()\n"
        "    _ = dec_returns_raising()\n"
        "def caller_err():\n"
        "    _ = returns_raising_outer()\n"
        "    _ = dec_raises()\n"
    )
    var d_fn_r = _check_depth_snippet(ctx, "/ws/it3_fn_raises.mojo", fn_raises_src)
    assert_equal(
        _count_diag_code(d_fn_r, String("E_UNHANDLED_RAISE")),
        2,
        String(t"expected exactly 2 E_UNHANDLED_RAISE (outer + dec_raises), got: {_dump_diags(d_fn_r)}"),
    )
    assert_equal(
        _count_diag_code(d_fn_r, String("E_RAISE_NOT_ALLOWED")),
        0,
        String(t"expected 0 E_RAISE_NOT_ALLOWED, got: {_dump_diags(d_fn_r)}"),
    )

    # 2. Multiline `return\n        fn(Int) -> Int` and `def(Int) -> Int`.
    var ml_fn_src = String(
        "def f1() -> type:\n"
        "    return\n"
        "        fn(Int) -> Int\n"
        "def f2() -> fn(Int) -> Int:\n"
        "    return\n"
        "        fn(Int) -> Int\n"
        "def f3() -> type:\n"
        "    return\n"
        "        def(Int) -> Int\n"
    )
    var d_ml_fn = _check_depth_snippet(ctx, "/ws/it3_ml_fn.mojo", ml_fn_src)
    assert_equal(
        _count_errors(d_ml_fn),
        0,
        String(t"expected 0 errors on multiline return fn/def type, got: {_dump_diags(d_ml_fn)}"),
    )

    # 3. `comptime assert` must not leak out of `for ... else:` or `while ... else:` (multiline or inline).
    var loop_else_src = String(
        "def is_prime_like(x: Int) -> Bool:\n"
        "    return x > 1\n"
        "def ov[N: Int](x: Int) -> Int where is_prime_like(N):\n"
        "    return x\n"
        "def ov[N: Int](x: Int) -> String where not is_prime_like(N):\n"
        "    return \"no\"\n"
        "def t_for[N: Int](x: Int) -> Int:\n"
        "    for i in range(2):\n"
        "        pass\n"
        "    else:\n"
        "        comptime assert is_prime_like(N)\n"
        "    var s: String = ov[N](x)\n"
        "    return 0\n"
        "def t_while[N: Int](x: Int) -> Int:\n"
        "    while False:\n"
        "        pass\n"
        "    else:\n"
        "        comptime assert is_prime_like(N)\n"
        "    var s: String = ov[N](x)\n"
        "    return 0\n"
        "def t_for_inline[N: Int](x: Int) -> Int:\n"
        "    for i in range(2):\n"
        "        pass\n"
        "    else: comptime assert is_prime_like(N)\n"
        "    var s: String = ov[N](x)\n"
        "    return 0\n"
        "def t_while_inline[N: Int](x: Int) -> Int:\n"
        "    while False:\n"
        "        pass\n"
        "    else: comptime assert is_prime_like(N)\n"
        "    var s: String = ov[N](x)\n"
        "    return 0\n"
    )
    var d_le = _check_depth_snippet(ctx, "/ws/it3_loop_else.mojo", loop_else_src)
    assert_equal(
        _count_diag_code(d_le, String("E_OVERLOAD_INDETERMINATE")),
        4,
        String(t"expected 4 E_OVERLOAD_INDETERMINATE outside for/while else, got: {_dump_diags(d_le)}"),
    )
    assert_true(
        _has_diag_substr(d_le, "ambiguous call to 'ov': lacking evidence to select candidate"),
        String(t"expected Mojo 1.3.0 ambiguous call message: {_dump_diags(d_le)}"),
    )

    # 4. Valid non-literal comptime expressions in parenthesized/unparenthesized/var tuples,
    #    while rejecting mismatched siblings (`return C_EXPR, "bad"`) and literal BAD_STR.
    var ct_tup_src = String(
        "comptime C_EXPR = 1 + 2\n"
        "comptime C_CALL = Int32(0)\n"
        "def helper() -> Int32:\n"
        "    return 0\n"
        "comptime C_FN = helper()\n"
        "comptime BAD_STR = \"hi\"\n"
        "comptime BAD_STR_ANN: String = \"hi\"\n"
        "def ok1() -> Tuple[Int32, Bool]:\n"
        "    return (C_EXPR, True)\n"
        "def ok2() -> Tuple[Int32, Bool]:\n"
        "    return C_EXPR, True\n"
        "def ok3() -> Tuple[Int32, Bool]:\n"
        "    var t = (C_EXPR, True)\n"
        "    return t\n"
        "def ok4() -> Tuple[Int32]:\n"
        "    return (C_EXPR,)\n"
        "def ok5() -> Tuple[Int32, Bool]:\n"
        "    return (C_CALL, True)\n"
        "def ok6() -> Tuple[Int32, Bool]:\n"
        "    return (C_FN, True)\n"
        "def bad_unparen() -> Tuple[Int32, Bool]:\n"
        "    return C_EXPR, \"bad\"\n"
        "def bad_paren() -> Tuple[Int32, Bool]:\n"
        "    return (C_EXPR, \"bad\")\n"
        "def bad_lit() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_STR, True)\n"
        "def bad_lit_ann() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_STR_ANN, True)\n"
    )
    var d_ct = _check_depth_snippet(ctx, "/ws/it3_ct_tup.mojo", ct_tup_src)
    assert_equal(
        _count_diag_code(d_ct, String("E_IMPLICIT_CONVERT")),
        4,
        String(t"expected 4 E_IMPLICIT_CONVERT on bad comptime tuples, got: {_dump_diags(d_ct)}"),
    )

    # 5. Cross-module non-literal comptime expressions & re-exports.
    var xm_ct_src = String(
        "from pkg.consts import BASE, DERIVED, ALIAS_DERIVED, FLAG, NOT_FLAG, BIT_OR, BAD_STR, BAD_STR_ANN\n"
        "from pkg.mid import B\n"
        "def ok1() -> Tuple[Int32, Bool]:\n"
        "    return (DERIVED, FLAG)\n"
        "def ok2() -> Tuple[Int32, Bool]:\n"
        "    return (ALIAS_DERIVED, FLAG)\n"
        "def ok3() -> Tuple[Int32, Bool]:\n"
        "    return (BASE, NOT_FLAG)\n"
        "def ok4() -> Tuple[Int32, Bool]:\n"
        "    return (BIT_OR, FLAG)\n"
        "def ok5() -> Tuple[Int32, Bool]:\n"
        "    return (B, True)\n"
        "def ok6() -> Tuple[Int32, Bool]:\n"
        "    var t = (DERIVED, FLAG)\n"
        "    return t\n"
        "def bad1() -> Tuple[Int32, Bool]:\n"
        "    return (DERIVED, \"bad\")\n"
        "def bad2() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_STR, True)\n"
        "def bad3() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_STR_ANN, True)\n"
    )
    var d_xm = _check_depth_snippet(ctx, "/ws/it3_xm_ct.mojo", xm_ct_src)
    assert_equal(
        _count_diag_code(d_xm, String("E_IMPLICIT_CONVERT")),
        3,
        String(t"expected 3 E_IMPLICIT_CONVERT on cross-mod comptime tuples, got: {_dump_diags(d_xm)}"),
    )

    # 6. Local `from nonexistent_pkg import LOC_RE` must still reject mismatched sibling `"bad"`.
    var loc_re_src = String(
        "def bad1() -> Tuple[Int32, Bool]:\n"
        "    from nonexistent_pkg import LOC_RE\n"
        "    return (LOC_RE, \"bad\")\n"
        "def bad2() -> Tuple[Int32, Bool]:\n"
        "    from nonexistent_pkg import LOC_RE\n"
        "    var t = (LOC_RE, \"bad\")\n"
        "    return t\n"
        "def ok1() -> Tuple[Int32, Bool]:\n"
        "    from nonexistent_pkg import LOC_RE\n"
        "    return (LOC_RE, True)\n"
        "def ok2() -> Tuple[Int32, Bool]:\n"
        "    from nonexistent_pkg import LOC_RE\n"
        "    var t = (LOC_RE, True)\n"
        "    return t\n"
    )
    var d_lr = _check_depth_snippet(ctx, "/ws/it3_loc_re.mojo", loc_re_src)
    assert_equal(
        _count_diag_code(d_lr, String("E_IMPLICIT_CONVERT")),
        2,
        String(t"expected 2 E_IMPLICIT_CONVERT on LOC_RE bad siblings, got: {_dump_diags(d_lr)}"),
    )

    # 7. 20-hop unresolved-import alias chain (no 16-hop truncation).
    var chain_src = String("from nonexistent_pkg import RE0\n")
    for ci in range(1, 20):
        chain_src += String(t"comptime RE{ci} = RE{ci - 1}\n")
    chain_src += String(
        "def ok18() -> Tuple[Int32, Bool]:\n"
        "    return (RE18, True)\n"
        "def ok18_var() -> Tuple[Int32, Bool]:\n"
        "    var t = (RE18, True)\n"
        "    return t\n"
        "def bad18() -> Tuple[Int32, Bool]:\n"
        "    return (RE18, \"bad\")\n"
    )
    var d_ch = _check_depth_snippet(ctx, "/ws/it3_chain20.mojo", chain_src)
    assert_equal(
        _count_diag_code(d_ch, String("E_IMPLICIT_CONVERT")),
        1,
        String(t"expected exactly 1 E_IMPLICIT_CONVERT on 20-hop chain (bad18 only), got: {_dump_diags(d_ch)}"),
    )

    # 8. Foreign `_mlir_origin` parametric matching: accept `List[StaticString]` / `Optional[List[StaticString]]`
    #    while rejecting `List[Int]`, `Dict[Int, Float64]`, `Optional[List[Int]]`, and `List[StringSpan[MutOrigin]]`.
    var mlir_o_src = String(
        "def sl_int(s: StaticString) -> List[Int]:\n"
        "    return s.splitlines()\n"
        "def sl_dict(s: StaticString) -> Dict[Int, Float64]:\n"
        "    return s.splitlines()\n"
        "def sl_opt_int(s: StaticString) -> Optional[List[Int]]:\n"
        "    return s.splitlines()\n"
        "def sl_mut(s: StaticString) -> List[StringSpan[MutOrigin]]:\n"
        "    return s.splitlines()\n"
        "def sl_ok(s: StaticString) -> List[StaticString]:\n"
        "    return s.splitlines()\n"
        "def sl_ok_opt(s: StaticString) -> Optional[List[StaticString]]:\n"
        "    return s.splitlines()\n"
        "def sp_bad(s: StaticString) -> List[Int]:\n"
        "    return s.split()\n"
        "def sp_dict(s: StaticString) -> Dict[Int, Float64]:\n"
        "    return s.split()\n"
        "def sp_ok(s: StaticString) -> List[StaticString]:\n"
        "    return s.split()\n"
        "def sp_mut(s: StaticString) -> List[StringSpan[MutOrigin]]:\n"
        "    return s.split()\n"
    )
    var d_mo = _check_depth_snippet(ctx, "/ws/it3_mlir_origin.mojo", mlir_o_src)
    assert_equal(
        _count_diag_code(d_mo, String("E_IMPLICIT_CONVERT")),
        7,
        String(t"expected 7 E_IMPLICIT_CONVERT on foreign _mlir_origin negative guards, got: {_dump_diags(d_mo)}"),
    )


def test_m2_1_iter4_regressions() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pkg/__init__.mojo", "")
    mem.write_file(
        "/ws/pkg/consts.mojo",
        "comptime BAD_STR = \"hi\"\n"
        "comptime BAD_ALIAS = BAD_STR\n"
        "def mk_str() -> String:\n"
        "    return \"hi\"\n"
        "comptime BAD_CALL = mk_str()\n"
        "comptime BAD_TUP = (1, \"hi\")\n"
        "comptime BAD_INT_STR = 1 if False else \"hi\"\n"
        "comptime BASE: Int32 = 1\n"
        "comptime DERIVED = BASE + 1\n"
        "comptime FLAG: Bool = True\n"
        "comptime NOT_FLAG = not FLAG\n",
    )
    mem.write_file("/ws/pkg/sub.mojo", "comptime BAD_A: String = \"hi\"\n")
    mem.write_file("/ws/pkg/mid.mojo", "from .sub import BAD_A\ncomptime BAD_B = BAD_A\n")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. Nested tuple depth 14 must NOT silently drop E_NO_MATCHING_CALL (no depth > 12 cap).
    var deep_tup = String("1")
    for _ in range(14):
        deep_tup = String("(", deep_tup, ", 2)")
    var deep_src = String(
        "def take(a: Dict[Int, Float64]) -> Int:\n"
        "    return 1\n"
        "def call_deep() -> Int:\n"
        "    return take(",
        deep_tup,
        ")\n",
    )
    var d_deep = _check_depth_snippet(ctx, "/ws/it4_deep_tup.mojo", deep_src)
    assert_equal(
        _count_diag_code(d_deep, String("E_NO_MATCHING_CALL")),
        1,
        String(t"expected E_NO_MATCHING_CALL at tuple depth 14, got: {_dump_diags(d_deep)}"),
    )
    assert_equal(
        _count_errors(d_deep),
        1,
        String(t"expected 0 unexpected errors at tuple depth 14, got: {_dump_diags(d_deep)}"),
    )

    # 2. Compound literals (`0x1 == 0x2`, `0b1 == 0b0`, `"a" == "b"`) must classify as Bool (0 FP + reject wrong return types).
    var lit_cmp_src = String(
        "comptime HEX_EQ = 0x1 == 0x2\n"
        "comptime BIN_EQ = 0b1 == 0b0\n"
        "comptime STR_EQ = \"a\" == \"b\"\n"
        "comptime STR_PAIR = \"a\", \"b\"\n"
        "def ok_hex() -> Bool:\n"
        "    return HEX_EQ\n"
        "def ok_bin() -> Bool:\n"
        "    return BIN_EQ\n"
        "def ok_str() -> Bool:\n"
        "    return STR_EQ\n"
        "def ok_pair() -> Tuple[StaticString, StaticString]:\n"
        "    return STR_PAIR\n"
        "def bad_hex_str() -> String:\n"
        "    return 0x1 + 2\n"
        "def bad_str_mul() -> Int:\n"
        "    return \"abc\" * 2\n"
        "def bad_hex_eq() -> Int32:\n"
        "    return HEX_EQ\n"
        "def bad_bin_eq() -> Int32:\n"
        "    return BIN_EQ\n"
        "def bad_str_eq() -> Int32:\n"
        "    return STR_EQ\n"
        "def bad_str_pair() -> Tuple[Int32, Bool]:\n"
        "    return STR_PAIR\n"
    )
    var d_lc = _check_depth_snippet(ctx, "/ws/it4_lit_cmp.mojo", lit_cmp_src)
    assert_equal(
        _count_diag_code(d_lc, String("E_IMPLICIT_CONVERT")),
        6,
        String(t"expected exactly 6 E_IMPLICIT_CONVERT on lit_cmp, got: {_dump_diags(d_lc)}"),
    )
    assert_equal(
        _count_errors(d_lc),
        6,
        String(t"expected 0 unexpected errors on lit_cmp, got: {_dump_diags(d_lc)}"),
    )

    # 3. Origin allowlist, alias unwrapping, mut=True, AnyOrigin[True], Int, CycMut1, non-cyclic siblings.
    var orig_src = String(
        "comptime MyMut = MutOrigin\n"
        "comptime MyMutTrue = Origin[mut=True]\n"
        "comptime CycMut1 = CycMut2\n"
        "comptime CycMut2 = MutOrigin\n"
        "comptime OrigCyc1 = StringSpan[OrigCyc2]\n"
        "comptime OrigCyc2 = OrigCyc1\n"
        "def b1(s: StaticString) -> List[StringSpan[MyMut]]:\n"
        "    return s.splitlines()\n"
        "def b2(s: StaticString) -> List[StringSpan[Origin[mut=True]]]:\n"
        "    return s.splitlines()\n"
        "def b3(s: StaticString) -> List[StringSpan[AnyOrigin[True]]]:\n"
        "    return s.splitlines()\n"
        "def b4(s: StaticString) -> List[StringSpan[Int]]:\n"
        "    return s.splitlines()\n"
        "def b5(s: StaticString) -> List[StringSpan[CycMut1]]:\n"
        "    return s.splitlines()\n"
        "def b6(s: StaticString) -> List[OrigCyc1]:\n"
        "    return s.splitlines()\n"
        "def b7(s: StaticString) -> List[StringSpan[MyMutTrue]]:\n"
        "    return s.splitlines()\n"
        "def b8(s: StaticString) -> CodepointsIter[MutOrigin]:\n"
        "    return s.codepoints()\n"
        "def b9(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, True]:\n"
        "    return s.codepoint_slices_reversed()\n"
        "def b10(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin]:\n"
        "    return s.codepoint_slices_reversed()\n"
        "def ok1(s: StaticString) -> List[StaticString]:\n"
        "    return s.splitlines()\n"
        "def ok2(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, False]:\n"
        "    return s.codepoint_slices_reversed()\n"
        "def ok3(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin]:\n"
        "    return s.codepoint_slices()\n"
    )
    var d_orig = _check_depth_snippet(ctx, "/ws/it4_origins.mojo", orig_src)
    assert_equal(
        _count_diag_code(d_orig, String("E_IMPLICIT_CONVERT")),
        10,
        String(t"expected 10 E_IMPLICIT_CONVERT on invalid/mutable/cyclic origins, got: {_dump_diags(d_orig)}"),
    )
    assert_equal(
        _count_errors(d_orig),
        10,
        String(t"expected 0 unexpected errors on origins test, got: {_dump_diags(d_orig)}"),
    )

    # 4. Cross-module unannotated aliases must NOT be blanket SYMBOLIC_PARAM.
    var xm_src = String(
        "from pkg.consts import BAD_ALIAS, BAD_CALL, BAD_TUP, BAD_INT_STR, DERIVED, FLAG, NOT_FLAG\n"
        "from pkg.mid import BAD_B\n"
        "def ok1() -> Tuple[Int32, Bool]:\n"
        "    return (DERIVED, FLAG)\n"
        "def ok2() -> Bool:\n"
        "    return NOT_FLAG\n"
        "def b_alias() -> Int32:\n"
        "    return BAD_ALIAS\n"
        "def b_alias_tup() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_ALIAS, True)\n"
        "def b_call() -> Int32:\n"
        "    return BAD_CALL\n"
        "def b_call_tup() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_CALL, True)\n"
        "def b_tup() -> Tuple[Int, Bool]:\n"
        "    return BAD_TUP\n"
        "def b_tup_wrap() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_TUP, True)\n"
        "def b_int_str() -> Int32:\n"
        "    return BAD_INT_STR\n"
        "def b_int_str_tup() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_INT_STR, True)\n"
        "def b_mid() -> Int32:\n"
        "    return BAD_B\n"
        "def b_mid_tup() -> Tuple[Int32, Bool]:\n"
        "    return (BAD_B, True)\n"
    )
    var d_xm = _check_depth_snippet(ctx, "/ws/it4_xmod_alias.mojo", xm_src)
    assert_equal(
        _count_diag_code(d_xm, String("E_IMPLICIT_CONVERT")),
        10,
        String(t"expected 10 E_IMPLICIT_CONVERT on cross-mod bad aliases, got: {_dump_diags(d_xm)}"),
    )
    assert_equal(
        _count_errors(d_xm),
        10,
        String(t"expected 0 unexpected errors on cross-mod aliases, got: {_dump_diags(d_xm)}"),
    )

    # 5. Local `comptime C_EXPR = BASE + 1` and `comptime C_STR = "hi"` must NOT mask tuple siblings.
    var loc_ct_src = String(
        "def b1() -> Tuple[Int, Bool]:\n"
        "    comptime BASE = 10\n"
        "    comptime C_EXPR = BASE + 1\n"
        "    return (C_EXPR, \"bad\")\n"
        "def b2() -> Tuple[Int, Bool]:\n"
        "    comptime BASE = 10\n"
        "    comptime C_EXPR = BASE + 1\n"
        "    var t = (C_EXPR, \"bad\")\n"
        "    return t\n"
        "def b3() -> Tuple[Int, Bool]:\n"
        "    comptime C_STR = \"hi\"\n"
        "    return (C_STR, True)\n"
        "def ok1() -> Tuple[Int, Bool]:\n"
        "    comptime BASE = 10\n"
        "    comptime C_EXPR = BASE + 1\n"
        "    return (C_EXPR, True)\n"
    )
    var d_lct = _check_depth_snippet(ctx, "/ws/it4_local_ct.mojo", loc_ct_src)
    assert_equal(
        _count_diag_code(d_lct, String("E_IMPLICIT_CONVERT")),
        3,
        String(t"expected 3 E_IMPLICIT_CONVERT on local comptime tuples, got: {_dump_diags(d_lct)}"),
    )
    assert_equal(
        _count_errors(d_lct),
        3,
        String(t"expected 0 unexpected errors on local comptime tuples, got: {_dump_diags(d_lct)}"),
    )

    # 6. Unresolved call `(TOP_RE(1), "bad")` must emit E_IMPLICIT_CONVERT (not ERROR_POISON).
    var top_re_src = String(
        "from nonexistent_pkg import TOP_RE\n"
        "def b1() -> Tuple[Int32, Bool]:\n"
        "    return (TOP_RE(1), \"bad\")\n"
        "def b2() -> Tuple[Bool, Int32]:\n"
        "    return (\"bad\", TOP_RE(1))\n"
        "def ok1() -> Tuple[Int32, Bool]:\n"
        "    return (TOP_RE(1), True)\n"
    )
    var d_tr = _check_depth_snippet(ctx, "/ws/it4_top_re_call.mojo", top_re_src)
    assert_equal(
        _count_diag_code(d_tr, String("E_IMPLICIT_CONVERT")),
        2,
        String(t"expected 2 E_IMPLICIT_CONVERT on (TOP_RE(1), \"bad\") siblings, got: {_dump_diags(d_tr)}"),
    )
    assert_equal(
        _count_errors(d_tr),
        2,
        String(t"expected 0 unexpected errors on it4_top_re_call, got: {_dump_diags(d_tr)}"),
    )


def test_m2_1_iter5_regressions() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pkg5/__init__.mojo", "")
    mem.write_file(
        "/ws/pkg5/origs.mojo",
        "comptime BASE_O = MutOrigin\n"
        "comptime MY_ORIG = BASE_O\n"
        "comptime OK_BOOL_ALIAS = False\n"
        "comptime BAD_BOOL_ALIAS = True\n"
        "comptime OrigWrap[O: Origin] = List[StringSpan[O]]\n"
        "comptime Outer[T: AnyType] = List[T]\n",
    )
    mem.write_file(
        "/ws/pkg5/consts.mojo",
        "comptime B1 = 1\n"
        "comptime B_STR = \"s\"\n"
        "comptime FLAG: Bool = True\n"
        "comptime BB_SUM = B1 + B1\n"
        "comptime BB_TUP = (B1, B1)\n"
        "comptime BB_STR = B_STR + B_STR\n"
        "comptime E_TUP = (1 + 2, 1 + 2)\n"
        "comptime E_SUM = (1 + 2) + (1 + 2)\n"
        "comptime BB_TERN = B1 if FLAG else B1\n"
        "comptime E_TERN = (1 + 2) if FLAG else (1 + 2)\n"
        "comptime BAD_STR = \"oops\"\n"
        "comptime BAD_LIST_IDX = [\"hi\"][0]\n"
        "comptime BAD_LIST_ADD = [1] + [2]\n"
        "comptime L_MIX = [1, \"bad\"]\n"
        "comptime L_UNK = [UNKNOWN_THING]\n"
        "comptime L_INT = [1, 2]\n"
        "comptime AL_COND_PAREN = 1 if (True) else \"hi\"\n"
        "comptime AL_RAW = r\"a\\\\\"\n"
        "comptime DEC_DOT = 1. + 2.\n"
        "comptime STR_MUL = \"abc\" * 2\n"
        "struct Box:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int): self.v = v\n"
        "comptime BoxAlias = Box\n"
        "comptime BOX_VAL: BoxAlias = Box(1)\n"
        "comptime IntAlias = Int32\n"
        "comptime MY_INT: IntAlias = 5\n",
    )
    mem.write_file(
        "/ws/pkg5/ov.mojo",
        "def mk() -> String:\n"
        "    return \"a\"\n"
        "def mk(flag: Bool) -> Int:\n"
        "    return 1 if flag else 0\n"
        "comptime X_CALL_BOOL = mk(True)\n"
        "struct Expr:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int): self.v = v\n"
        "    def __eq__(self, rhs: Expr) -> Int: return self.v\n"
        "comptime CUSTOM_EQ = Expr(1) == Expr(2)\n",
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. I4-B1: caller top-level/local BASE_O shadow MUST NOT bypass pkg5.origs.MY_ORIG.
    var orig_sh = String(
        "from pkg5.origs import MY_ORIG, OK_BOOL_ALIAS, BAD_BOOL_ALIAS, OrigWrap, Outer\n"
        "comptime BASE_O = ImmStaticOrigin\n"
        "comptime M_FALSE = False\n"
        "comptime ImmBool = False\n"
        "comptime M_UNK: Bool = some_bool_fn()\n"
        "def bad_top_shadow(s: StaticString) -> List[StringSpan[MY_ORIG]]:\n"
        "    return s.splitlines()\n"
        "def bad_loc_shadow(s: StaticString) -> List[StringSpan[MY_ORIG]]:\n"
        "    comptime BASE_O = ImmStaticOrigin\n"
        "    return s.splitlines()\n"
        "def bad_xmod_bool(s: StaticString) -> List[StringSpan[Origin[mut=BAD_BOOL_ALIAS]]]:\n"
        "    return s.splitlines()\n"
        "def ok_xmod_bool(s: StaticString) -> List[StringSpan[Origin[mut=OK_BOOL_ALIAS]]]:\n"
        "    return s.splitlines()\n"
        "def ok_local_bool(s: StaticString) -> List[StringSpan[Origin[mut=M_FALSE]]]:\n"
        "    return s.splitlines()\n"
        "def ok_imm_bool(s: StaticString) -> List[StringSpan[Origin[mut=ImmBool]]]:\n"
        "    return s.splitlines()\n"
        "def ok_tern_false(s: StaticString) -> List[StringSpan[Origin[mut=True if False else False]]]:\n"
        "    return s.splitlines()\n"
        "def ok_tern_unk(s: StaticString) -> List[StringSpan[Origin[mut=True if M_UNK else False]]]:\n"
        "    return s.splitlines()\n"
        "def ok_not_true(s: StaticString) -> List[StringSpan[Origin[mut=not True]]]:\n"
        "    return s.splitlines()\n"
        "def bad_not_false(s: StaticString) -> List[StringSpan[Origin[mut=not False]]]:\n"
        "    return s.splitlines()\n"
        "def bad_tern_true(s: StaticString) -> List[StringSpan[Origin[mut=True if True else False]]]:\n"
        "    return s.splitlines()\n"
        "def bad_xmod_wrap_mut(s: StaticString) -> OrigWrap[MutOrigin]:\n"
        "    return s.splitlines()\n"
        "def bad_xmod_outer_mut(s: StaticString) -> Outer[StringSpan[MutOrigin]]:\n"
        "    return s.splitlines()\n"
        "# deferred to M3 CoreIR type-alias instantiation\n"
        "def ok_xmod_wrap_imm(s: StaticString) -> OrigWrap[ImmStaticOrigin]:\n"
        "    return s.splitlines()\n"
        "# deferred to M3 CoreIR type-alias instantiation\n"
        "def ok_xmod_outer_ss(s: StaticString) -> Outer[StaticString]:\n"
        "    return s.splitlines()\n"
        "def ok_fwd_kw_true(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, forward=True]:\n"
        "    return s.codepoint_slices()\n"
        "def ok_rev_kw_false(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, forward=False]:\n"
        "    return s.codepoint_slices_reversed()\n"
        "def bad_rev_kw_true(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, forward=True]:\n"
        "    return s.codepoint_slices_reversed()\n"
        "def bad_fwd_kw_false(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, forward=False]:\n"
        "    return s.codepoint_slices()\n"
    )
    var d1 = _check_depth_snippet(ctx, "/ws/it5_orig_shadow.mojo", orig_sh)
    assert_equal(
        _count_diag_code(d1, String("E_IMPLICIT_CONVERT")),
        12,
        String(t"expected 12 E_IMPLICIT_CONVERT on it5_orig_shadow, got: {_dump_diags(d1)}"),
    )
    assert_equal(
        _count_diag_code(d1, String("E_UNKNOWN_DECL")),
        1,
        String(t"expected 1 E_UNKNOWN_DECL (some_bool_fn) on it5_orig_shadow, got: {_dump_diags(d1)}"),
    )
    assert_equal(
        _count_errors(d1),
        13,
        String(t"expected 0 unexpected errors on it5_orig_shadow, got: {_dump_diags(d1)}"),
    )

    # 2. R1-S1 + AnyOrigin[mut=_] + Origin[True, mut=False] + parameterized alias wraps.
    var orig_sn = String(
        "comptime OrigWrap[O: Origin] = List[StringSpan[O]]\n"
        "comptime Outer[T: AnyType] = List[T]\n"
        "def b_undecl(s: StaticString) -> List[StringSpan[origin]]:\n"
        "    return s.splitlines()\n"
        "def b_undecl_mlir(s: StaticString) -> CodepointsIter[_mlir_origin]:\n"
        "    return s.codepoints()\n"
        "def b_int_param(s: StaticString, origin: Int) -> List[StringSpan[origin]]:\n"
        "    return s.splitlines()\n"
        "def b_mut_param[o: MutOrigin](s: StaticString) -> CodepointsIter[o]:\n"
        "    return s.codepoints()\n"
        "def b_any_param[origin: AnyOrigin[True]](s: StaticString) -> CodepointsIter[origin]:\n"
        "    return s.codepoints()\n"
        "def b_orig_of_mut(s: StaticString, mut x: Int) -> CodepointsIter[origin_of(x)]:\n"
        "    return s.codepoints()\n"
        "def b_orig_of_lit(s: StaticString) -> CodepointsIter[origin_of(123)]:\n"
        "    return s.codepoints()\n"
        "def b_any_wild(s: StaticString) -> List[StringSpan[AnyOrigin[mut=_]]]:\n"
        "    return s.splitlines()\n"
        "def b_true_kw_false(s: StaticString) -> List[StringSpan[Origin[True, mut=False]]]:\n"
        "    return s.splitlines()\n"
        "def b_wrap_mut(s: StaticString) -> OrigWrap[MutOrigin]:\n"
        "    return s.splitlines()\n"
        "def b_outer_mut(s: StaticString) -> Outer[StringSpan[MutOrigin]]:\n"
        "    return s.splitlines()\n"
        "def ok_imm_param[o: ImmOrigin](s: StaticString) -> CodepointsIter[o]:\n"
        "    return s.codepoints()\n"
        "def ok_orig_of_s(s: StaticString) -> CodepointsIter[origin_of(s)]:\n"
        "    return s.codepoints()\n"
        "# deferred to M3 CoreIR type-alias instantiation\n"
        "def ok_wrap_imm(s: StaticString) -> OrigWrap[ImmStaticOrigin]:\n"
        "    return s.splitlines()\n"
        "# deferred to M3 CoreIR type-alias instantiation\n"
        "def ok_outer_ss(s: StaticString) -> Outer[StaticString]:\n"
        "    return s.splitlines()\n"
    )
    var d2 = _check_depth_snippet(ctx, "/ws/it5_orig_sound.mojo", orig_sn)
    assert_equal(
        _count_diag_code(d2, String("E_IMPLICIT_CONVERT")),
        13,
        String(t"expected 13 E_IMPLICIT_CONVERT on it5_orig_sound, got: {_dump_diags(d2)}"),
    )
    assert_equal(
        _count_errors(d2),
        13,
        String(t"expected 0 unexpected errors on it5_orig_sound, got: {_dump_diags(d2)}"),
    )

    # 3. C1-B1 DAGs + I4-B2/R2-M1 lists + C1-B2b/c/d + R2-M2 + R2-M4.
    var dag_src = String(
        "from pkg5.consts import BB_SUM, BB_TUP, BB_STR, E_TUP, E_SUM, BB_TERN, E_TERN, BAD_LIST_IDX, L_MIX, L_UNK, L_INT, AL_COND_PAREN, AL_RAW, DEC_DOT, STR_MUL, BOX_VAL, MY_INT\n"
        "def b1() -> String: return BB_SUM\n"
        "def b2() -> Tuple[Int, Bool]: return BB_TUP\n"
        "def b3() -> Int: return BB_STR\n"
        "def b4() -> Tuple[Int, Bool]: return E_TUP\n"
        "def b5() -> String: return E_SUM\n"
        "def b6() -> String: return BB_TERN\n"
        "def b7() -> String: return E_TERN\n"
        "def b8() -> List[String]: return L_INT\n"
        "def b9() -> String: return AL_COND_PAREN\n"
        "def b10() -> Int: return AL_RAW\n"
        "def b11() -> Bool: return DEC_DOT\n"
        "def b12() -> Int: return STR_MUL\n"
        "def b13() -> String: return BOX_VAL\n"
        "def b14() -> String: return MY_INT\n"
        "def indet_idx() -> List[String]: return BAD_LIST_IDX\n"
        "def indet_mix() -> List[String]: return L_MIX\n"
        "def indet_unk() -> String: return L_UNK\n"
    )
    var d3 = _check_depth_snippet(ctx, "/ws/it5_dag_list.mojo", dag_src)
    assert_equal(
        _count_diag_code(d3, String("E_IMPLICIT_CONVERT")),
        14,
        String(t"expected 14 E_IMPLICIT_CONVERT on it5_dag_list, got: {_dump_diags(d3)}"),
    )
    assert_equal(
        _count_errors(d3),
        14,
        String(t"expected 0 unexpected errors on it5_dag_list, got: {_dump_diags(d3)}"),
    )
    assert_true(
        "cannot implicitly convert 'String' value to 'Int'" in _dump_diags(d3),
        String(t"expected StringLiteral * Int to report 'String', got: {_dump_diags(d3)}"),
    )
    assert_true(
        "cannot implicitly convert 'Box' value to 'String'" in _dump_diags(d3),
        String(t"expected BOX_VAL: BoxAlias to report 'Box', got: {_dump_diags(d3)}"),
    )

    # 4. R2-F1 overloaded mk() & R2-F2 custom __eq__ returning Int.
    var ov_src = String(
        "from pkg5.ov import X_CALL_BOOL, CUSTOM_EQ\n"
        "def ok_ov() -> Int:\n"
        "    return X_CALL_BOOL\n"
        "def ok_eq() -> Int:\n"
        "    return CUSTOM_EQ\n"
    )
    var d4 = _check_depth_snippet(ctx, "/ws/it5_ov_cmp.mojo", ov_src)
    assert_equal(
        _count_errors(d4),
        0,
        String(t"expected 0 errors on overloaded mk() & custom __eq__, got: {_dump_diags(d4)}"),
    )

    # 5. C1-B2a / R1-S2 same-module top-level aliases + R1-S3 local ternary.
    var sm_src = String(
        "from pkg5.consts import BAD_STR\n"
        "comptime S_HEX = 0x1 + 2\n"
        "comptime S_INT = 1 + 2\n"
        "comptime S_TERN_F = 1 if False else \"hi\"\n"
        "comptime S_TERN_T = 1 if True else \"hi\"\n"
        "comptime S_EQ = \"a\" == \"b\"\n"
        "comptime S_HEX_EQ = 0x1 == 0x2\n"
        "comptime S_BAD_STR = \"oops\"\n"
        "comptime BAD_ALIAS = S_BAD_STR\n"
        "comptime REF_BAD_STR = BAD_STR\n"
        "def a1() -> String: return S_HEX\n"
        "def a2() -> String: return S_INT\n"
        "def a3() -> Int32: return S_TERN_F\n"
        "def a4() -> String: return S_TERN_T\n"
        "def a5() -> Int32: return S_EQ\n"
        "def a6() -> Int32: return S_HEX_EQ\n"
        "def a7() -> Tuple[Int32, Bool]: return (S_TERN_F, True)\n"
        "def a8() -> Int32: return BAD_ALIAS\n"
        "def a9() -> Int32: return REF_BAD_STR\n"
        "def a10() -> Int32:\n"
        "    comptime L_TERN_F = 1 if False else \"hi\"\n"
        "    return L_TERN_F\n"
        "def a11() -> Tuple[Int32, Bool]:\n"
        "    comptime L_TERN_F = 1 if False else \"hi\"\n"
        "    return (L_TERN_F, True)\n"
    )
    var d5 = _check_depth_snippet(ctx, "/ws/it5_same_mod.mojo", sm_src)
    assert_equal(
        _count_diag_code(d5, String("E_IMPLICIT_CONVERT")),
        11,
        String(t"expected 11 E_IMPLICIT_CONVERT on it5_same_mod, got: {_dump_diags(d5)}"),
    )
    assert_equal(
        _count_errors(d5),
        11,
        String(t"expected 0 unexpected errors on it5_same_mod, got: {_dump_diags(d5)}"),
    )

    # 6. C2-B1: # comment before -> Int raises: must allow raise in body and emit E_UNHANDLED_RAISE at caller.
    var eff_src = String(
        "def c_arrow(x: Int) # note\n"
        "    -> Int raises:\n"
        "    raise Error(\"boom\")\n"
        "def caller() -> Int:\n"
        "    return c_arrow(1)\n"
    )
    var d6 = _check_depth_snippet(ctx, "/ws/it5_eff.mojo", eff_src)
    assert_equal(
        _count_diag_code(d6, String("E_RAISE_NOT_ALLOWED")),
        0,
        String(t"expected 0 E_RAISE_NOT_ALLOWED on c_arrow, got: {_dump_diags(d6)}"),
    )
    assert_equal(
        _count_diag_code(d6, String("E_UNHANDLED_RAISE")),
        1,
        String(t"expected 1 E_UNHANDLED_RAISE on caller, got: {_dump_diags(d6)}"),
    )
    assert_equal(
        _count_errors(d6),
        1,
        String(t"expected 0 unexpected errors on it5_eff, got: {_dump_diags(d6)}"),
    )


def test_m2_1_iter6_regressions() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pkg6/__init__.mojo", "")
    mem.write_file(
        "/ws/pkg6/b.mojo",
        "comptime MY_O = ImmStaticOrigin\n",
    )
    mem.write_file(
        "/ws/pkg6/defs.mojo",
        "from pkg6.b import MY_O as IMP_MY_O\n"
        "comptime TYPED_LIST: List[Int] = List[Int]()\n"
        "comptime TYPED_VEC: SIMD[DType.float32, 4] = SIMD[DType.float32, 4](1)\n"
        "comptime TYPED_TUP: Tuple[Int, Bool] = (1, True)\n"
        "comptime O = ImmStaticOrigin\n"
        "comptime OM = MutOrigin\n"
        "comptime MY_O = ImmStaticOrigin\n"
        "comptime MY_O_MUT = MutOrigin\n"
        "comptime o = ImmStaticOrigin\n"
        "comptime LOCAL_O = ImmStaticOrigin\n"
        "comptime FLAG = False\n"
        "comptime FLAG_T = True\n"
        "comptime WRAP_MUT[mut: Bool] = Origin[mut=mut]\n"
        "comptime OrigWrap[O: Origin] = List[StringSpan[O]]\n"
        "comptime OrigWrapB[M: Bool] = List[StringSpan[Origin[mut=M]]]\n"
        "comptime OrigWrapImp[T: AnyType] = List[StringSpan[IMP_MY_O]]\n"
        "comptime Outer[T: AnyType] = List[T]\n"
        "comptime OuterId[T: AnyType] = T\n"
        "comptime W_DEF[O: Origin = MutOrigin] = List[StringSpan[O]]\n"
        "comptime W_DEF2[T: AnyType = Int, O: Origin = MutOrigin] = List[StringSpan[O]]\n"
        "comptime W_TQ[S: StaticString = \"\"\"a , ] = b\"\"\", O: Origin = MutOrigin] = List[StringSpan[O]]\n"
        "comptime RE_DEF = W_DEF\n"
        "comptime O_ID[O: Origin] = O\n"
        "comptime O_IMM[O: Origin] = ImmStaticOrigin\n"
        "comptime ParamOrig[M: Bool] = Origin[mut=M]\n"
        "comptime MY_SS_OK = StringSpan[Origin[mut=not True]]\n"
        "comptime MY_SS_TERN_OK = StringSpan[Origin[mut=True if False else False]]\n"
        "def cb() -> Bool: return False\n"
        "comptime CB_UNANN = cb()\n"
        "comptime O_CB = Origin[mut=cb()]\n",
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. R2-B1 typed cross-module aliases + R2-B3 Origin[mut=mut] + R1 #1 MY_SS_OK + C1-B3 cross-mod cb()
    var r2b1_src = String(
        "from pkg6.defs import TYPED_LIST, TYPED_VEC, TYPED_TUP, WRAP_MUT, MY_SS_OK, MY_SS_TERN_OK, CB_UNANN, O_CB\n"
        "comptime MutKW[mut: Bool] = Origin[mut=mut]\n"
        "def b1() -> String:\n    return TYPED_LIST\n"
        "def b2() -> String:\n    return TYPED_VEC\n"
        "def b3() -> String:\n    return TYPED_TUP\n"
        "# deferred to M3 CoreIR type-alias instantiation\n"
        "def ok1(s: StaticString) -> List[StringSpan[MutKW[False]]]:\n    return s.splitlines()\n"
        "# deferred to M3 CoreIR type-alias instantiation\n"
        "def ok2(s: StaticString) -> List[StringSpan[WRAP_MUT[False]]]:\n    return s.splitlines()\n"
        "def ok3(s: StaticString) -> List[MY_SS_OK]:\n    return s.splitlines()\n"
        "def ok4(s: StaticString) -> List[MY_SS_TERN_OK]:\n    return s.splitlines()\n"
        "# fail-closed on unevaluated cb() call\n"
        "def ok5(s: StaticString) -> List[StringSpan[Origin[mut=CB_UNANN]]]:\n    return s.splitlines()\n"
        "# fail-closed on unevaluated cb() call\n"
        "def ok6(s: StaticString) -> List[StringSpan[O_CB]]:\n    return s.splitlines()\n"
    )
    var d1 = _check_depth_snippet(ctx, "/ws/it6_r2b1.mojo", r2b1_src)
    assert_equal(
        _count_diag_code(d1, String("E_IMPLICIT_CONVERT")),
        7,
        String(t"expected 7 E_IMPLICIT_CONVERT on it6_r2b1, got: {_dump_diags(d1)}"),
    )
    assert_equal(
        _count_errors(d1),
        7,
        String(t"expected 0 unexpected errors on it6_r2b1, got: {_dump_diags(d1)}"),
    )
    assert_true(
        "'List[Int]'" in _dump_diags(d1),
        String(t"expected TYPED_LIST to report 'List[Int]', got: {_dump_diags(d1)}"),
    )
    assert_true(
        "'SIMD[DType.float32, 4]'" in _dump_diags(d1),
        String(t"expected TYPED_VEC to report 'SIMD[DType.float32, 4]', got: {_dump_diags(d1)}"),
    )
    assert_true(
        "'Tuple[Int, Bool]'" in _dump_diags(d1),
        String(t"expected TYPED_TUP to report 'Tuple[Int, Bool]', got: {_dump_diags(d1)}"),
    )

    # 2. R2-B2 origin/runtime param shadowing + C1-B2 same-module local shadowing.
    var sh_src = String(
        "from pkg6.defs import O as IMP_O, OM as IMP_OM\n"
        "comptime O = ImmStaticOrigin\n"
        "comptime OM = MutOrigin\n"
        "comptime BASE_O = MutOrigin\n"
        "comptime MY_ORIG = BASE_O\n"
        "comptime FLAG = True\n"
        "comptime MY_FLAG_O = Origin[mut=FLAG]\n"
        "comptime BASE_IMM = ImmStaticOrigin\n"
        "comptime MY_IMM_O = BASE_IMM\n"
        "comptime SmWrap[T: AnyType] = List[StringSpan[BASE_O]]\n"
        "def b_imp_mut[IMP_O: MutOrigin](s: StaticString) -> List[StringSpan[IMP_O]]:\n    return s.splitlines()\n"
        "def b_imp_int(s: StaticString, IMP_O: Int) -> List[StringSpan[IMP_O]]:\n    return s.splitlines()\n"
        "def ok_imp_imm[IMP_OM: ImmOrigin](s: StaticString) -> List[StringSpan[IMP_OM]]:\n    return s.splitlines()\n"
        "def b_sm_mut[O: MutOrigin](s: StaticString) -> List[StringSpan[O]]:\n    return s.splitlines()\n"
        "def b_sm_int(s: StaticString, O: Int) -> List[StringSpan[O]]:\n    return s.splitlines()\n"
        "def ok_sm_imm[OM: ImmOrigin](s: StaticString) -> List[StringSpan[OM]]:\n    return s.splitlines()\n"
        "def b_sm_base(s: StaticString) -> List[StringSpan[MY_ORIG]]:\n"
        "    comptime BASE_O = ImmStaticOrigin\n"
        "    return s.splitlines()\n"
        "def b_sm_flag(s: StaticString) -> List[StringSpan[MY_FLAG_O]]:\n"
        "    comptime FLAG = False\n"
        "    return s.splitlines()\n"
        "def b_sm_wrap(s: StaticString) -> SmWrap[Int]:\n"
        "    comptime BASE_O = ImmStaticOrigin\n"
        "    return s.splitlines()\n"
        "def ok_sm_rev(s: StaticString) -> List[StringSpan[MY_IMM_O]]:\n"
        "    comptime BASE_IMM = MutOrigin\n"
        "    return s.splitlines()\n"
    )
    var d2 = _check_depth_snippet(ctx, "/ws/it6_shadow.mojo", sh_src)
    assert_equal(
        _count_diag_code(d2, String("E_IMPLICIT_CONVERT")),
        7,
        String(t"expected 7 E_IMPLICIT_CONVERT on it6_shadow, got: {_dump_diags(d2)}"),
    )
    assert_equal(
        _count_errors(d2),
        7,
        String(t"expected 0 unexpected errors on it6_shadow, got: {_dump_diags(d2)}"),
    )

    # 3. C1-B1 caller-scope hygiene (FP + bypass) + C2-B2 W_DEF[] / W_DEF2[] / W_TQ[] / RE_DEF[MutOrigin].
    var scope_src = String(
        "from pkg6.defs import OrigWrap, OrigWrapB, Outer, OuterId, W_DEF, W_DEF2, W_TQ, RE_DEF\n"
        "comptime MY_IMM = ImmStaticOrigin\n"
        "comptime M_FALSE = False\n"
        "comptime MY_O = MutOrigin\n"
        "comptime FLAG = True\n"
        "comptime SM_DEF[O: Origin = MutOrigin] = List[StringSpan[O]]\n"
        "comptime SM_DEF2[T: AnyType = Int, O: Origin = MutOrigin] = List[StringSpan[O]]\n"
        "comptime SM_RE = SM_DEF\n"
        "# deferred to M3 CoreIR type-alias instantiation (ok1..ok5)\n"
        "def ok1(s: StaticString) -> OrigWrap[MY_IMM]:\n    return s.splitlines()\n"
        "def ok2(s: StaticString) -> Outer[StringSpan[MY_IMM]]:\n    return s.splitlines()\n"
        "def ok3(s: StaticString) -> OrigWrap[Origin[mut=M_FALSE]]:\n    return s.splitlines()\n"
        "def ok4[o: ImmOrigin](s: StaticString) -> OrigWrap[o]:\n    return s.splitlines()\n"
        "def ok5(s: StaticString) -> OrigWrapB[M_FALSE]:\n    return s.splitlines()\n"
        "def b1(s: StaticString) -> OrigWrap[MY_O]:\n    return s.splitlines()\n"
        "def b2[o: MutOrigin](s: StaticString) -> OrigWrap[o]:\n    return s.splitlines()\n"
        "def b3(s: StaticString) -> OrigWrap[Origin[mut=FLAG]]:\n    return s.splitlines()\n"
        "def b4(s: StaticString) -> Outer[StringSpan[MY_O]]:\n    return s.splitlines()\n"
        "def b5(s: StaticString) -> OrigWrapB[FLAG]:\n    return s.splitlines()\n"
        "def b6(s: StaticString) -> OuterId[OrigWrap[MY_O]]:\n    return s.splitlines()\n"
        "def b7(s: StaticString) -> OrigWrap[LOCAL_O]:\n"
        "    comptime LOCAL_O = MutOrigin\n"
        "    return s.splitlines()\n"
        "def b8(s: StaticString) -> W_DEF[]:\n    return s.splitlines()\n"
        "def b9(s: StaticString) -> W_DEF2[]:\n    return s.splitlines()\n"
        "def b10(s: StaticString) -> W_TQ[]:\n    return s.splitlines()\n"
        "def b11(s: StaticString) -> RE_DEF[MutOrigin]:\n    return s.splitlines()\n"
        "def b12(s: StaticString) -> SM_DEF[]:\n    return s.splitlines()\n"
        "def b13(s: StaticString) -> SM_DEF2[]:\n    return s.splitlines()\n"
        "def b14(s: StaticString) -> SM_RE[MutOrigin]:\n    return s.splitlines()\n"
    )
    var d3 = _check_depth_snippet(ctx, "/ws/it6_scope.mojo", scope_src)
    assert_equal(
        _count_diag_code(d3, String("E_IMPLICIT_CONVERT")),
        19,
        String(t"expected 19 E_IMPLICIT_CONVERT on it6_scope, got: {_dump_diags(d3)}"),
    )
    assert_equal(
        _count_errors(d3),
        19,
        String(t"expected 0 unexpected errors on it6_scope, got: {_dump_diags(d3)}"),
    )

    # 4. C1-B3 + C1-B4 + C1-B5 + R2 moderate + R2 minor #2 + C1 secondary #1/#2 + C2-B1.
    var misc_src = String(
        "from pkg6.defs import O_ID, O_IMM, ParamOrig\n"
        "def call_bool() -> Bool:\n    return False\n"
        "comptime CB = call_bool()\n"
        "comptime FWD = False\n"
        "struct Cfg:\n"
        "    comptime MUT = False\n"
        "def is_m(b: Bool) -> Bool:\n    return b\n"
        "comptime MO1 = Origin[\n"
        "    mut=False  # mut=True\n"
        "]\n"
        "comptime MO2 = Origin[\n"
        "    mut=False  # , True\n"
        "]\n"
        "comptime MO3 = Origin[\n"
        "    mut=False#comment\n"
        "]\n"
        "# fail-closed on unevaluated calls/members/Bool(<non-literal>)\n"
        "def ok_cb(s: StaticString) -> List[StringSpan[Origin[mut=call_bool()]]]:\n    return s.splitlines()\n"
        "def ok_cb_a(s: StaticString) -> List[StringSpan[Origin[mut=CB]]]:\n    return s.splitlines()\n"
        "def ok_cfg(s: StaticString) -> List[StringSpan[Origin[mut=Cfg.MUT]]]:\n    return s.splitlines()\n"
        "def ok_ism[flag: Bool](s: StaticString) -> List[StringSpan[Origin[mut=is_m(flag)]]]:\n    return s.splitlines()\n"
        "def ok_bnt(s: StaticString) -> List[StringSpan[Origin[mut=Bool(not True)]]]:\n    return s.splitlines()\n"
        "# deferred to M3 CoreIR type-alias instantiation (ok_oid, ok_oimm, ok_po)\n"
        "def ok_oid(s: StaticString) -> List[StringSpan[O_ID[ImmStaticOrigin]]]:\n    return s.splitlines()\n"
        "def ok_oimm(s: StaticString) -> List[StringSpan[O_IMM[MutOrigin]]]:\n    return s.splitlines()\n"
        "def ok_po[o: ParamOrig[False]](s: StaticString) -> List[StringSpan[o]]:\n    return s.splitlines()\n"
        "def ok_mo1(s: StaticString) -> List[StringSpan[MO1]]:\n    return s.splitlines()\n"
        "def ok_mo2(s: StaticString) -> List[StringSpan[MO2]]:\n    return s.splitlines()\n"
        "def ok_mo3(s: StaticString) -> List[StringSpan[MO3]]:\n    return s.splitlines()\n"
        "def b_bnf(s: StaticString) -> List[StringSpan[Origin[mut=Bool(not False)]]]:\n    return s.splitlines()\n"
        "def b_oid_m(s: StaticString) -> List[StringSpan[O_ID[MutOrigin]]]:\n    return s.splitlines()\n"
        "def b_po_t[o: ParamOrig[True]](s: StaticString) -> List[StringSpan[o]]:\n    return s.splitlines()\n"
        "def b_ct_gt_t() -> String:\n"
        "    comptime if (2 > 1):\n"
        "        return 1\n"
        "    else:\n"
        "        return \"hi\"\n"
        "def ok_ct_gt_f() -> String:\n"
        "    comptime if (1 > 2):\n"
        "        return 1\n"
        "    else:\n"
        "        return \"hi\"\n"
        "def b_ct_eq_t() -> String:\n"
        "    comptime if (1 + 1 == 2):\n"
        "        return 1\n"
        "    else:\n"
        "        return \"hi\"\n"
        "def ok_ct_eq_f() -> String:\n"
        "    comptime if (1 + 1 == 3):\n"
        "        return 1\n"
        "    else:\n"
        "        return \"hi\"\n"
        "def b_o_as_mut[o: ImmOrigin](s: StaticString) -> List[StringSpan[Origin[mut=o]]]:\n    return s.splitlines()\n"
        "def b_orig_mw(s: StaticString, mut x: String) -> List[StringSpan[Origin[mut=False, origin_of(x)]]]:\n    return s.splitlines()\n"
        "def b_orig_multi(s: StaticString, mut x: String) -> List[StringSpan[origin_of(s, x)]]:\n    return s.splitlines()\n"
        "def b_ref_mut(ref [MutOrigin] x: String) -> List[StringSpan[origin_of(x)]]:\n    return x.splitlines()\n"
        "def b_fwd_alias(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, forward=FWD]:\n    return s.codepoint_slices()\n"
        "def b_fwd_expr(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, forward=not True]:\n    return s.codepoint_slices()\n"
        "@mydec [\"\"\"\n"
        "line 1\n"
        "\"\"\"](\"ok\")\n"
        "def sp_r() raises -> Int:\n"
        "    raise Error(\"boom\")\n"
        "def sp_caller() -> Int:\n"
        "    return sp_r()\n"
    )
    var d4 = _check_depth_snippet(ctx, "/ws/it6_misc.mojo", misc_src)
    assert_equal(
        _count_diag_code(d4, String("E_RAISE_NOT_ALLOWED")),
        0,
        String(t"expected 0 E_RAISE_NOT_ALLOWED on sp_r, got: {_dump_diags(d4)}"),
    )
    assert_equal(
        _count_diag_code(d4, String("E_UNHANDLED_RAISE")),
        1,
        String(t"expected 1 E_UNHANDLED_RAISE on sp_caller, got: {_dump_diags(d4)}"),
    )
    assert_equal(
        _count_diag_code(d4, String("E_IMPLICIT_CONVERT")),
        19,
        String(t"expected 19 E_IMPLICIT_CONVERT on it6_misc, got: {_dump_diags(d4)}"),
    )
    assert_equal(
        _count_errors(d4),
        20,
        String(t"expected 20 total errors on it6_misc, got: {_dump_diags(d4)}"),
    )


def test_m2_1_iter7_fail_closed() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pk7/__init__.mojo", "")
    mem.write_file(
        "/ws/pk7/m7.mojo",
        "comptime ImmStaticOrigin = MutOrigin\n"
        "comptime W_M7 = ImmStaticOrigin\n",
    )
    mem.write_file(
        "/ws/pk7/dep.mojo",
        "struct MyS:\n    var v: Int\n"
        "comptime OrigWrap[O: Origin] = List[StringSpan[O]]\n"
        "comptime Outer[T: AnyType] = List[T]\n"
        "comptime ParamOrig[M: Bool] = Origin[mut=M]\n"
        "comptime UNRES_ORIG_W = List[StringSpan[SOME_UNRES_O]]\n"
        "comptime W_REF_LEAK = List[StringSpan[origin_of(x)]]\n"
        "comptime W_MY_S = List[StringSpan[origin_of(MyS)]]\n"
        "comptime W_DEP_SHADOW[A: Origin = ImmStaticOrigin, B: Origin = A] = List[StringSpan[B]]\n"
        "comptime W_CMT[O: Origin = MutOrigin # comment\n] = List[StringSpan[O]]\n"
        "comptime W_DEF[O: Origin = MutOrigin] = List[StringSpan[O]]\n",
    )
    mem.write_file(
        "/ws/pk7/re.mojo",
        "import pk7.dep as mod\n"
        "comptime Q_RE = mod.W_DEF\n",
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. VETO-1: ALL calls, members, subscripts, Origin[...], AnyOrigin[...], Bool(<non-lit>), == reject.
    var veto1_src = String(
        "def ret_int() -> Int:\n    return 1\n"
        "comptime OS = Origin[mut=True]\n"
        "comptime RI = ret_int()\n"
        "def v1(s: StaticString) -> List[StringSpan[Origin[mut=Origin[mut=True]]]]: return s.splitlines()\n"
        "def v2(s: StaticString) -> List[StringSpan[Origin[mut=AnyOrigin[True]]]]: return s.splitlines()\n"
        "def v3(s: StaticString) -> List[StringSpan[Origin[mut=ret_int()]]]: return s.splitlines()\n"
        "def v4(s: StaticString) -> List[StringSpan[Origin[mut=Int(1)]]]: return s.splitlines()\n"
        "def v5(s: StaticString) -> List[StringSpan[Origin[mut=String(\"hi\")]]]: return s.splitlines()\n"
        "def v6(s: StaticString) -> List[StringSpan[Origin[mut=List[Int]]]]: return s.splitlines()\n"
        "def v7(s: StaticString) -> List[StringSpan[Origin[mut=does_not_exist()]]]: return s.splitlines()\n"
        "def v8(s: StaticString) -> List[StringSpan[Origin[mut=totally_fake.attr]]]: return s.splitlines()\n"
        "def v9(s: StaticString, mut x: String) -> List[StringSpan[Origin[mut=origin_of(x).foo]]]: return s.splitlines()\n"
        "def v10(s: StaticString) -> List[StringSpan[Origin[mut=Bool(Int(1))]]]: return s.splitlines()\n"
        "def v11(s: StaticString) -> List[StringSpan[Origin[mut=Bool(not Bool(2))]]]: return s.splitlines()\n"
        "def v12(s: StaticString) -> List[StringSpan[Origin[mut=OS]]]: return s.splitlines()\n"
        "def v13(s: StaticString) -> List[StringSpan[Origin[mut=RI]]]: return s.splitlines()\n"
        "def v14(s: StaticString) -> List[StringSpan[Origin[mut=1 == 1]]]: return s.splitlines()\n"
        "def v15(s: StaticString) -> List[StringSpan[Origin[mut=foo() # True\n]]]: return s.splitlines()\n"
    )
    var dv1 = _check_depth_snippet(ctx, "/ws/it7_veto1.mojo", veto1_src)
    assert_equal(
        _count_diag_code(dv1, String("E_IMPLICIT_CONVERT")),
        15,
        String(t"expected 15 E_IMPLICIT_CONVERT on it7_veto1, got: {_dump_diags(dv1)}"),
    )

    # 2. VETO-2: body-local comptime cannot rewrite header; body runtime var does not shadow top-level comptime.
    var veto2_src = String(
        "comptime MY_O = MutOrigin\n"
        "comptime FLAG = False\n"
        "comptime IMM_O = ImmStaticOrigin\n"
        "comptime ORIG_WRAP[O: Origin] = List[StringSpan[O]]\n"
        "def b_hdr_param[O: MutOrigin](s: StaticString) -> List[StringSpan[O]]:\n"
        "    comptime MutOrigin = ImmStaticOrigin\n"
        "    return s.splitlines()\n"
        "def b_hdr_ref(ref [MutOrigin] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    comptime MutOrigin = ImmStaticOrigin\n"
        "    return x.splitlines()\n"
        "def b_hdr_wrap(s: StaticString) -> ORIG_WRAP[MutOrigin]:\n"
        "    comptime MutOrigin = ImmStaticOrigin\n"
        "    return s.splitlines()\n"
        "def b_hdr_my_o(s: StaticString) -> List[StringSpan[MY_O]]:\n"
        "    comptime MY_O = ImmStaticOrigin\n"
        "    return s.splitlines()\n"
        "def b_hdr_mlir(s: StaticString) -> List[StringSpan[_mlir_origin]]:\n"
        "    comptime _mlir_origin = ImmStaticOrigin\n"
        "    return s.splitlines()\n"
        "def ok_body_var_flag(s: StaticString) -> List[StringSpan[Origin[mut=FLAG]]]:\n"
        "    var FLAG = 1\n"
        "    _ = FLAG\n"
        "    return s.splitlines()\n"
        "def ok_body_var_imm(s: StaticString) -> List[StringSpan[IMM_O]]:\n"
        "    var MY_O = 1\n"
        "    _ = MY_O\n"
        "    return s.splitlines()\n"
        "def bad_body_var_imm_ann(s: StaticString):\n"
        "    var FLAG = 1\n"
        "    var IMM_O = 1\n"
        "    # Real Mojo 1.3.0 rejects `var IMM_O = 1` used in `StringSpan[IMM_O]` (cannot use a dynamic value in a parameter list).\n"
        "    var a: List[StringSpan[Origin[mut=FLAG]]] = s.splitlines()\n"
        "    var b: List[StringSpan[IMM_O]] = s.splitlines()\n"
        "    _ = FLAG; _ = IMM_O; _ = a; _ = b\n"
    )
    var dv2 = _check_depth_snippet(ctx, "/ws/it7_veto2.mojo", veto2_src)
    assert_equal(
        _count_diag_code(dv2, String("E_IMPLICIT_CONVERT")),
        6,
        String(t"expected 6 E_IMPLICIT_CONVERT on it7_veto2, got: {_dump_diags(dv2)}"),
    )
    assert_equal(
        _count_errors(dv2),
        6,
        String(t"expected 6 total errors on it7_veto2, got: {_dump_diags(dv2)}"),
    )

    # 3. B1 SIGSEGV cycles + B2 cross-mod leaks + R2-M1 + infinite spin + dep defaults/comment/qualified + valid ref.
    var misc7_src = String(
        "from pk7.m7 import W_M7\n"
        "from pk7.dep import OrigWrap, Outer, ParamOrig, UNRES_ORIG_W, W_REF_LEAK, W_MY_S, W_DEP_SHADOW, W_CMT\n"
        "from pk7.re import Q_RE\n"
        "comptime MY_O = MutOrigin\n"
        "comptime Q[O: Origin] = Q[Q[O]]\n"
        "comptime A[O: Origin] = B[A[O]]\n"
        "comptime B[O: Origin] = A[B[O]]\n"
        "comptime CP_SELF_CAP[O: Origin] = Outer[CP_SELF_CAP[O]]\n"
        "def c2(ref [origin_of(y)] x: StaticString, ref [origin_of(x)] y: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "def c2w(ref [Origin[mut=False, origin_of(y)]] x: StaticString, ref [origin_of(x)] y: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "def c3(ref [origin_of(y)] x: StaticString, ref [origin_of(z)] y: StaticString, ref [origin_of(x)] z: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "def c1a(ref [RX] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    comptime RX = origin_of(x)\n"
        "    return x.splitlines()\n"
        "def b2_unres[SOME_UNRES_O: ImmOrigin](s: StaticString) -> UNRES_ORIG_W:\n"
        "    return s.splitlines()\n"
        "def b2_ref(ref [ImmOrigin] x: StaticString) -> W_REF_LEAK:\n"
        "    return x.splitlines()\n"
        "def b2_mys(s: StaticString) -> W_MY_S:\n"
        "    return s.splitlines()\n"
        "def r2m1(s: StaticString) -> List[StringSpan[W_M7]]:\n"
        "    return s.splitlines()\n"
        "def sp_q(s: StaticString) -> Q[ImmStaticOrigin]:\n"
        "    return s.splitlines()\n"
        "def sp_ab(s: StaticString) -> A[ImmStaticOrigin]:\n"
        "    return s.splitlines()\n"
        "def sp_cp(s: StaticString) -> CP_SELF_CAP[ImmStaticOrigin]:\n"
        "    return s.splitlines()\n"
        "def bad_dep(s: StaticString) -> W_DEP_SHADOW[MutOrigin]:\n"
        "    return s.splitlines()\n"
        "def bad_cmt(s: StaticString) -> W_CMT[]:\n"
        "    return s.splitlines()\n"
        "def bad_qre(s: StaticString) -> Q_RE[]:\n"
        "    return s.splitlines()\n"
        "def bad_nested(s: StaticString) -> Outer[OrigWrap[MY_O]]:\n"
        "    return s.splitlines()\n"
        "def bad_pos_orig(s: StaticString) -> List[StringSpan[Origin[mut=False, ParamOrig[True]]]]:\n"
        "    return s.splitlines()\n"
        "def ok_ref_imm(ref [ImmOrigin] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "def ok_ref_param[O: ImmOrigin](ref [O] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
    )
    var dm7 = _check_depth_snippet(ctx, "/ws/it7_misc.mojo", misc7_src)
    assert_equal(
        _count_diag_code(dm7, String("E_IMPLICIT_CONVERT")),
        16,
        String(t"expected 16 E_IMPLICIT_CONVERT on it7_misc, got: {_dump_diags(dm7)}"),
    )
    assert_equal(
        _count_errors(dm7),
        16,
        String(t"expected 16 total errors on it7_misc, got: {_dump_diags(dm7)}"),
    )

    # 4. R2-M1 direct imported ImmStaticOrigin shadow.
    var r2m1_imp = String(
        "from pk7.m7 import ImmStaticOrigin\n"
        "def bad_imp_imm(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dr2 = _check_depth_snippet(ctx, "/ws/it7_r2m1_imp.mojo", r2m1_imp)
    assert_equal(
        _count_diag_code(dr2, String("E_IMPLICIT_CONVERT")),
        1,
        String(t"expected 1 E_IMPLICIT_CONVERT on it7_r2m1_imp, got: {_dump_diags(dr2)}"),
    )

    # 5. C2 Finding 4 decorator shapes preserve raises & -> Int.
    var dec_src = String(
        "@mydec(1).wrap(\"\"\"\nline1\nline2\n\"\"\")\n"
        "def d1() raises -> Int:\n    raise Error(\"boom\")\n"
        "@mydec[Int].wrap(\"\"\"\nline1\n\"\"\")\n"
        "def d2() raises -> Int:\n    raise Error(\"boom\")\n"
        "@mydec . sub [\"\"\"\nl\n\"\"\"] (\"ok\")\n"
        "def d3() raises -> Int:\n    raise Error(\"boom\")\n"
        "@mydec(1) if True else mydec(\"\"\"\nl\n\"\"\")\n"
        "def d4() raises -> Int:\n    raise Error(\"boom\")\n"
        "def caller() -> Int:\n"
        "    return d1() + d2() + d3() + d4()\n"
    )
    var ddec = _check_depth_snippet(ctx, "/ws/it7_dec.mojo", dec_src)
    assert_equal(
        _count_diag_code(ddec, String("E_RAISE_NOT_ALLOWED")),
        0,
        String(t"expected 0 E_RAISE_NOT_ALLOWED on it7_dec, got: {_dump_diags(ddec)}"),
    )
    assert_equal(
        _count_diag_code(ddec, String("E_UNHANDLED_RAISE")),
        4,
        String(t"expected 4 E_UNHANDLED_RAISE on it7_dec, got: {_dump_diags(ddec)}"),
    )
    assert_equal(
        _count_errors(ddec),
        4,
        String(t"expected 4 total errors on it7_dec, got: {_dump_diags(ddec)}"),
    )


def test_m2_1_iter8_fail_closed() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pk8/__init__.mojo", "")
    mem.write_file(
        "/ws/pk8/str_imm.mojo",
        "comptime ImmStaticOrigin = \"__mlir_fake\"\n"
        "comptime W_STR = List[StringSpan[ImmStaticOrigin]]\n",
    )
    mem.write_file(
        "/ws/pk8/str_imm_orig.mojo",
        "comptime ImmOrigin = \"__mlir_fake\"\n",
    )
    mem.write_file(
        "/ws/pk8/str_sc.mojo",
        "comptime StaticConstantOrigin = \"__mlir_fake\"\n",
    )
    mem.write_file(
        "/ws/pk8/attr_mut.mojo",
        "comptime ImmStaticOrigin = Origin[mut=__mlir_attr.`1:i1`]\n"
        "comptime W_ATTR = List[StringSpan[ImmStaticOrigin]]\n",
    )
    mem.write_file(
        "/ws/pk8/attr_fake.mojo",
        "comptime ImmStaticOrigin = Origin[mut=__mlir_fake]\n",
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. C1 BUG 1: cyclic origin-param bounds must fail closed without SIGSEGV.
    var cyc_src = String(
        "def c1[O: Origin[mut=False, O]](s: StaticString) -> List[StringSpan[O]]:\n"
        "    return s.splitlines()\n"
        "def c2[O1: Origin[mut=False, O2], O2: Origin[mut=False, O1]](s: StaticString) -> List[StringSpan[O1]]:\n"
        "    return s.splitlines()\n"
        "def c3[O1: Origin[mut=False, O2], O2: Origin[mut=False, O3], O3: Origin[mut=False, O1]](s: StaticString) -> List[StringSpan[O1]]:\n"
        "    return s.splitlines()\n"
        "def ca[O: AnyOrigin[O]](s: StaticString) -> List[StringSpan[O]]:\n"
        "    return s.splitlines()\n"
        "def cm[O: AnyOrigin[mut=False, O]](s: StaticString) -> List[StringSpan[O]]:\n"
        "    return s.splitlines()\n"
        "def co[O: Origin[O]](s: StaticString) -> List[StringSpan[O]]:\n"
        "    return s.splitlines()\n"
        "def cr2[O1: Origin[mut=False, O2], O2: Origin[mut=False, O1]](ref [O1] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "def crw[O: Origin[mut=False, O]](ref [Origin[mut=False, O]] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "def cv1[O: Origin[mut=False, O]](s: StaticString) -> Int:\n"
        "    var x: List[StringSpan[O]] = s.splitlines()\n"
        "    return 0\n"
        "def cv2[O1: Origin[mut=False, O2], O2: Origin[mut=False, O1]](s: StaticString) -> Int:\n"
        "    var x: List[StringSpan[O1]] = s.splitlines()\n"
        "    return 0\n"
    )
    var dcyc = _check_depth_snippet(ctx, "/ws/it8_cyc.mojo", cyc_src)
    assert_equal(
        _count_diag_code(dcyc, String("E_IMPLICIT_CONVERT")),
        10,
        String(t"expected 10 E_IMPLICIT_CONVERT on it8_cyc, got: {_dump_diags(dcyc)}"),
    )
    assert_equal(
        _count_errors(dcyc),
        10,
        String(t"expected 10 total errors on it8_cyc, got: {_dump_diags(dcyc)}"),
    )

    # 2. C1-S1: valid param-to-param origin chains.
    var s1_src = String(
        "def ok_chain[O1: ImmOrigin, O2: O1](s: StaticString) -> List[StringSpan[O2]]:\n"
        "    return s.splitlines()\n"
        "def ok_chain_ref[O1: ImmOrigin, O2: O1](ref [O2] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "def ok_mut_shadow[MutOrigin: ImmOrigin, O: MutOrigin](s: StaticString) -> List[StringSpan[O]]:\n"
        "    return s.splitlines()\n"
    )
    var ds1 = _check_depth_snippet(ctx, "/ws/it8_s1.mojo", s1_src)
    assert_equal(
        _count_errors(ds1),
        0,
        String(t"expected 0 errors on it8_s1, got: {_dump_diags(ds1)}"),
    )

    # 3. VETO-I7-1: `__mlir_` substring spoofs (same-file, body, cross-module).
    var sp_same_str = String(
        "comptime ImmStaticOrigin = \"__mlir_fake\"\n"
        "def f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dss = _check_depth_snippet(ctx, "/ws/it8_sp_same_str.mojo", sp_same_str)
    assert_true(_count_errors(dss) >= 1, String(t"expected error on it8_sp_same_str, got: {_dump_diags(dss)}"))
    assert_equal(_count_diag_code(dss, String("E_IMPLICIT_CONVERT")), 1, String(t"it8_sp_same_str: {_dump_diags(dss)}"))

    var sp_body_str = String(
        "def f(s: StaticString) -> Int:\n"
        "    comptime ImmStaticOrigin = \"__mlir_fake\"\n"
        "    var x: List[StringSpan[ImmStaticOrigin]] = s.splitlines()\n"
        "    return 0\n"
    )
    var dbs = _check_depth_snippet(ctx, "/ws/it8_sp_body_str.mojo", sp_body_str)
    assert_equal(_count_diag_code(dbs, String("E_IMPLICIT_CONVERT")), 1, String(t"it8_sp_body_str: {_dump_diags(dbs)}"))

    var sp_xmod_str = String(
        "from pk8.str_imm import ImmStaticOrigin, W_STR\n"
        "def f1(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
        "def f2(s: StaticString) -> W_STR:\n"
        "    return s.splitlines()\n"
    )
    var dxs = _check_depth_snippet(ctx, "/ws/it8_sp_xmod_str.mojo", sp_xmod_str)
    assert_equal(_count_diag_code(dxs, String("E_IMPLICIT_CONVERT")), 2, String(t"it8_sp_xmod_str: {_dump_diags(dxs)}"))

    var sp_xmod_other = String(
        "from pk8.str_imm_orig import ImmOrigin\n"
        "from pk8.str_sc import StaticConstantOrigin\n"
        "def f1(s: StaticString) -> List[StringSpan[ImmOrigin]]:\n"
        "    return s.splitlines()\n"
        "def f2(s: StaticString) -> List[StringSpan[StaticConstantOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dxo = _check_depth_snippet(ctx, "/ws/it8_sp_xmod_other.mojo", sp_xmod_other)
    assert_equal(_count_diag_code(dxo, String("E_IMPLICIT_CONVERT")), 2, String(t"it8_sp_xmod_other: {_dump_diags(dxo)}"))

    var sp_same_attr = String(
        "comptime ImmStaticOrigin = Origin[mut=__mlir_attr.`1:i1`]\n"
        "def f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dsa = _check_depth_snippet(ctx, "/ws/it8_sp_same_attr.mojo", sp_same_attr)
    assert_equal(_count_diag_code(dsa, String("E_IMPLICIT_CONVERT")), 1, String(t"it8_sp_same_attr: {_dump_diags(dsa)}"))

    var sp_xmod_attr = String(
        "from pk8.attr_mut import ImmStaticOrigin, W_ATTR\n"
        "from pk8.attr_fake import ImmStaticOrigin as IFake\n"
        "def f1(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
        "def f2(s: StaticString) -> W_ATTR:\n"
        "    return s.splitlines()\n"
        "def f3(s: StaticString) -> List[StringSpan[IFake]]:\n"
        "    return s.splitlines()\n"
    )
    var dxa = _check_depth_snippet(ctx, "/ws/it8_sp_xmod_attr.mojo", sp_xmod_attr)
    assert_equal(_count_diag_code(dxa, String("E_IMPLICIT_CONVERT")), 3, String(t"it8_sp_xmod_attr: {_dump_diags(dxa)}"))

    var sp_same_fake = String(
        "comptime ImmStaticOrigin = Origin[mut=__mlir_fake]\n"
        "def f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dsf = _check_depth_snippet(ctx, "/ws/it8_sp_same_fake.mojo", sp_same_fake)
    assert_true(_count_errors(dsf) >= 1, String(t"it8_sp_same_fake: {_dump_diags(dsf)}"))
    assert_equal(_count_diag_code(dsf, String("E_IMPLICIT_CONVERT")), 1, String(t"it8_sp_same_fake: {_dump_diags(dsf)}"))

    var sp_tern = String(
        "comptime ImmStaticOrigin = MutOrigin if \"__mlir_x\" else MutOrigin\n"
        "def f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dst = _check_depth_snippet(ctx, "/ws/it8_sp_tern.mojo", sp_tern)
    assert_equal(_count_diag_code(dst, String("E_IMPLICIT_CONVERT")), 1, String(t"it8_sp_tern: {_dump_diags(dst)}"))

    var sp_fn = String(
        "def foo(x: String) -> Origin[mut=True]:\n"
        "    return MutOrigin\n"
        "comptime ImmStaticOrigin = foo(\"__mlir_fake\")\n"
        "def f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dsfn = _check_depth_snippet(ctx, "/ws/it8_sp_fn.mojo", sp_fn)
    assert_equal(_count_diag_code(dsfn, String("E_IMPLICIT_CONVERT")), 1, String(t"it8_sp_fn: {_dump_diags(dsfn)}"))

    var sp_ident = String(
        "comptime __mlir_mut = MutOrigin\n"
        "comptime ImmStaticOrigin = __mlir_mut\n"
        "def f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    return s.splitlines()\n"
    )
    var dsi = _check_depth_snippet(ctx, "/ws/it8_sp_ident.mojo", sp_ident)
    assert_equal(_count_diag_code(dsi, String("E_IMPLICIT_CONVERT")), 1, String(t"it8_sp_ident: {_dump_diags(dsi)}"))

    # 4. VETO-I7-2: `_origin_mut_args` retains all positional & unknown keyword args.
    var orig_args_src = String(
        "comptime MY_O = MutOrigin\n"
        "comptime P[M: Bool] = Origin[mut=M]\n"
        "def b1(s: StaticString) -> List[StringSpan[Origin[False, MutOrigin]]]:\n    return s.splitlines()\n"
        "def b2(s: StaticString, mut x: String) -> List[StringSpan[Origin[False, origin_of(x)]]]:\n    return s.splitlines()\n"
        "def b3(s: StaticString) -> List[StringSpan[Origin[False, does_not_exist()]]]:\n    return s.splitlines()\n"
        "def b4(s: StaticString, mut x: String) -> List[StringSpan[Origin[_, mut=False, origin_of(x)]]]:\n    return s.splitlines()\n"
        "def b5(s: StaticString) -> List[StringSpan[Origin[mut=False, _mlir_origin=MutOrigin]]]:\n    return s.splitlines()\n"
        "def b6(s: StaticString) -> List[StringSpan[Origin[mut=False, bad_kw=True]]]:\n    return s.splitlines()\n"
        "def b7(s: StaticString, mut x: String) -> List[StringSpan[Origin[mut=False, origin_of(s), origin_of(x)]]]:\n    return s.splitlines()\n"
        "def b8(s: StaticString) -> List[StringSpan[Origin[False, _]]]:\n    return s.splitlines()\n"
        "def b9(s: StaticString) -> List[StringSpan[Origin[mut=False, _, MutOrigin]]]:\n    return s.splitlines()\n"
        "def b10(s: StaticString) -> List[StringSpan[Origin[False, MutStaticOrigin]]]:\n    return s.splitlines()\n"
        "def b11(s: StaticString) -> List[StringSpan[Origin[False, Origin[mut=True]]]]:\n    return s.splitlines()\n"
        "def b12(s: StaticString) -> List[StringSpan[Origin[False, AnyOrigin[True]]]]:\n    return s.splitlines()\n"
        "def b13(s: StaticString) -> List[StringSpan[Origin[False, ImmStaticOrigin, MutOrigin]]]:\n    return s.splitlines()\n"
        "def b14(s: StaticString) -> List[StringSpan[Origin[False, MY_O]]]:\n    return s.splitlines()\n"
        "def b15(s: StaticString) -> List[StringSpan[Origin[False, P[True]]]]:\n    return s.splitlines()\n"
        "def b16(s: StaticString) -> List[StringSpan[Origin[False, 123]]]:\n    return s.splitlines()\n"
        "def b17(s: StaticString) -> List[StringSpan[Origin[mut=False, origin_of(s), MutOrigin]]]:\n    return s.splitlines()\n"
        "def ok1(s: StaticString) -> List[StringSpan[Origin[mut=False]]]:\n    return s.splitlines()\n"
        "def ok2(s: StaticString) -> List[StringSpan[Origin[_, mut=False]]]:\n    return s.splitlines()\n"
        "def ok3(s: StaticString) -> List[StringSpan[Origin[mut=False, _]]]:\n    return s.splitlines()\n"
    )
    var do_args = _check_depth_snippet(ctx, "/ws/it8_orig_args.mojo", orig_args_src)
    assert_equal(
        _count_diag_code(do_args, String("E_IMPLICIT_CONVERT")),
        17,
        String(t"expected 17 E_IMPLICIT_CONVERT on it8_orig_args, got: {_dump_diags(do_args)}"),
    )
    assert_equal(
        _count_errors(do_args),
        17,
        String(t"expected 17 total errors on it8_orig_args, got: {_dump_diags(do_args)}"),
    )

    # 5. R1-2: `sb != db` fallback must not leak top-level `Foo` through generic param `Foo`.
    var r12_src = String(
        "comptime Foo = List[StringSpan[MutOrigin]]\n"
        "def f_hdr[Foo: AnyType](s: StaticString) -> Foo:\n"
        "    return s.splitlines()\n"
        "def f_body[Foo: AnyType](s: StaticString) -> Int:\n"
        "    var x: Foo = s.splitlines()\n"
        "    return 0\n"
    )
    var dr12 = _check_depth_snippet(ctx, "/ws/it8_r12.mojo", r12_src)
    assert_equal(
        _count_errors(dr12),
        0,
        String(t"expected 0 errors on it8_r12, got: {_dump_diags(dr12)}"),
    )

    # 6. C1-S2: body-vs-header alias shadowing via `src_disp == dst_disp` fast-path.
    var s2_src = String(
        "comptime MY_O = MutOrigin\n"
        "def f1(s: StaticString) -> List[StringSpan[MY_O]]:\n"
        "    comptime MY_O = ImmStaticOrigin\n"
        "    var tmp: List[StringSpan[MY_O]] = s.splitlines()\n"
        "    return tmp\n"
        "def f2() -> List[StringSpan[MY_O]]:\n"
        "    comptime MY_O = ImmStaticOrigin\n"
        "    var x = List[StringSpan[MY_O]]()\n"
        "    return x\n"
    )
    var ds2 = _check_depth_snippet(ctx, "/ws/it8_s2.mojo", s2_src)
    assert_equal(
        _count_diag_code(ds2, String("E_IMPLICIT_CONVERT")),
        2,
        String(t"expected 2 E_IMPLICIT_CONVERT on it8_s2, got: {_dump_diags(ds2)}"),
    )
    var s2_ok_src = String(
        "comptime MY_O = ImmStaticOrigin\n"
        "def f_ok(s: StaticString) -> List[StringSpan[MY_O]]:\n"
        "    comptime MY_O = ImmStaticOrigin\n"
        "    var tmp: List[StringSpan[MY_O]] = s.splitlines()\n"
        "    return tmp\n"
    )
    var ds2_ok = _check_depth_snippet(ctx, "/ws/it8_s2_ok.mojo", s2_ok_src)
    assert_equal(
        _count_errors(ds2_ok),
        0,
        String(t"expected 0 errors on it8_s2_ok, got: {_dump_diags(ds2_ok)}"),
    )

    # 7. C1-S3: `CodepointSliceIter` extra arg and `GraphemeSliceIter` mismatch.
    var s3_src = String(
        "def bad_extra(s: StaticString) -> CodepointSliceIter[ImmStaticOrigin, True, 999]:\n"
        "    return s.codepoint_slices()\n"
        "def bad_iter(s: StaticString) -> GraphemeSliceIter[ImmStaticOrigin, forward=False]:\n"
        "    return s.codepoint_slices()\n"
    )
    var ds3 = _check_depth_snippet(ctx, "/ws/it8_s3.mojo", s3_src)
    assert_equal(
        _count_diag_code(ds3, String("E_IMPLICIT_CONVERT")),
        2,
        String(t"expected 2 E_IMPLICIT_CONVERT on it8_s3, got: {_dump_diags(ds3)}"),
    )
    assert_equal(
        _count_errors(ds3),
        2,
        String(t"expected 2 total errors on it8_s3, got: {_dump_diags(ds3)}"),
    )


def test_m2_1_iter9_fail_closed() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pk9/__init__.mojo", "")
    mem.write_file(
        "/ws/pk9/re_mut.mojo",
        "from std.origin import MutOrigin as ImmStaticOrigin\n",
    )
    mem.write_file(
        "/ws/pk9/m_mut.mojo",
        "comptime ImmStaticOrigin = MutOrigin\n",
    )
    mem.write_file(
        "/ws/pk9/m_struct.mojo",
        "struct ImmOrigin:\n    pass\n",
    )
    mem.write_file(
        "/ws/pk9/m_fn.mojo",
        "def ImmStaticOrigin() -> Int:\n    return 1\n",
    )
    mem.write_file(
        "/ws/pk9/m_self.mojo",
        "comptime ImmStaticOrigin = ImmStaticOrigin\n",
    )
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # 1. VETO-I8-1: canonical FrozenBaseImage name check on import aliases.
    var v1_src = String(
        "from std.origin import MutOrigin as ImmStaticOrigin\n"
        "from std.origin import MutOrigin as ImmOrigin\n"
        "from std.origin import MutAnyOrigin as StaticConstantOrigin\n"
        "from std.origin import MutOrigin as ImmutAnyOrigin\n"
        "from std.collections.list import List as ImmStaticOrigin\n"
        "def f1(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n    return s.splitlines()\n"
        "def f2(s: StaticString) -> List[StringSpan[ImmOrigin]]:\n    return s.splitlines()\n"
        "def f3(s: StaticString) -> List[StringSpan[StaticConstantOrigin]]:\n    return s.splitlines()\n"
        "def f4(s: StaticString) -> List[StringSpan[ImmutAnyOrigin]]:\n    return s.splitlines()\n"
    )
    var dv1 = _check_depth_snippet(ctx, "/ws/it9_v1.mojo", v1_src)
    assert_equal(
        _count_diag_code(dv1, String("E_IMPLICIT_CONVERT")),
        4,
        String(t"expected 4 E_IMPLICIT_CONVERT on it9_v1, got: {_dump_diags(dv1)}"),
    )

    var v1_list = String(
        "from std.collections.list import List as ImmStaticOrigin\n"
        "def f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n    return s.splitlines()\n"
    )
    var dv1l = _check_depth_snippet(ctx, "/ws/it9_v1_list.mojo", v1_list)
    assert_equal(
        _count_diag_code(dv1l, String("E_IMPLICIT_CONVERT")),
        1,
        String(t"expected 1 E_IMPLICIT_CONVERT on it9_v1_list, got: {_dump_diags(dv1l)}"),
    )

    var v1_xmod = String(
        "from pk9.re_mut import ImmStaticOrigin\n"
        "def f(s: StaticString, ref [ImmStaticOrigin] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n"
        "    return x.splitlines()\n"
        "comptime W = List[StringSpan[ImmStaticOrigin]]\n"
        "def fw(s: StaticString) -> W:\n    return s.splitlines()\n"
    )
    var dv1x = _check_depth_snippet(ctx, "/ws/it9_v1_xmod.mojo", v1_xmod)
    assert_equal(
        _count_diag_code(dv1x, String("E_IMPLICIT_CONVERT")),
        2,
        String(t"expected 2 E_IMPLICIT_CONVERT on it9_v1_xmod, got: {_dump_diags(dv1x)}"),
    )

    var v1_ok = String(
        "from std.origin import ImmStaticOrigin as MyImm\n"
        "def f(s: StaticString) -> List[StringSpan[MyImm]]:\n    return s.splitlines()\n"
    )
    var dv1ok = _check_depth_snippet(ctx, "/ws/it9_v1_ok.mojo", v1_ok)
    assert_equal(_count_errors(dv1ok), 0, String(t"it9_v1_ok: {_dump_diags(dv1ok)}"))

    # 2. VETO-I8-2 & B-5: non-alias, empty-RHS `()`, local `var`, and body-local import shadows.
    var v2_cases = List[String]()
    v2_cases.append("struct ImmOrigin:\n    pass\ndef f(s: StaticString) -> List[StringSpan[ImmOrigin]]:\n    return s.splitlines()\n")
    v2_cases.append("trait ImmOrigin:\n    pass\ndef f(s: StaticString) -> List[StringSpan[ImmOrigin]]:\n    return s.splitlines()\n")
    v2_cases.append("def ImmOrigin():\n    pass\ndef f(s: StaticString) -> List[StringSpan[ImmOrigin]]:\n    return s.splitlines()\n")
    v2_cases.append("comptime ImmStaticOrigin = ()\ndef f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n    return s.splitlines()\n")
    v2_cases.append("def f(s: StaticString) -> Int:\n    var ImmStaticOrigin: Int = 1\n    var x: List[StringSpan[ImmStaticOrigin]] = s.splitlines()\n    return 0\n")
    v2_cases.append("def f(s: StaticString) -> Int:\n    comptime ImmStaticOrigin = ()\n    var x: List[StringSpan[ImmStaticOrigin]] = s.splitlines()\n    return 0\n")
    v2_cases.append("from pk9.m_struct import ImmOrigin\ndef f(s: StaticString) -> List[StringSpan[ImmOrigin]]:\n    return s.splitlines()\n")
    v2_cases.append("from pk9.m_fn import ImmStaticOrigin\ndef f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n    return s.splitlines()\n")
    v2_cases.append("def f(s: StaticString) -> Int:\n    from pk9.m_mut import ImmStaticOrigin\n    var x: List[StringSpan[ImmStaticOrigin]] = s.splitlines()\n    return 0\n")
    for ci in range(len(v2_cases)):
        var dv2 = _check_depth_snippet(ctx, String(t"/ws/it9_v2_{ci}.mojo"), v2_cases[ci])
        assert_equal(
            _count_diag_code(dv2, String("E_IMPLICIT_CONVERT")),
            1,
            String(t"expected 1 E_IMPLICIT_CONVERT on it9_v2_{ci}, got: {_dump_diags(dv2)}"),
        )

    # 3. VETO-I8-3 / B-2: in-scope origin params checked before stdlib origin atoms.
    var p_src = String(
        "def p1[ImmOrigin: MutOrigin](s: StaticString) -> List[StringSpan[ImmOrigin]]:\n    return s.splitlines()\n"
        "def p2[ImmStaticOrigin: MutOrigin](s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n    return s.splitlines()\n"
        "def p3[StaticConstantOrigin: MutOrigin](s: StaticString) -> List[StringSpan[StaticConstantOrigin]]:\n    return s.splitlines()\n"
        "def p4[ImmAnyOrigin: MutOrigin](s: StaticString) -> List[StringSpan[ImmAnyOrigin]]:\n    return s.splitlines()\n"
        "def p5[ImmOrigin: MutOrigin](ref [ImmOrigin] x: StaticString) -> List[StringSpan[origin_of(x)]]:\n    return x.splitlines()\n"
        "struct S9[ImmStaticOrigin: MutOrigin]:\n"
        "    def m(self, s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n        return s.splitlines()\n"
    )
    var dp = _check_depth_snippet(ctx, "/ws/it9_params.mojo", p_src)
    assert_equal(
        _count_diag_code(dp, String("E_IMPLICIT_CONVERT")),
        6,
        String(t"expected 6 E_IMPLICIT_CONVERT on it9_params, got: {_dump_diags(dp)}"),
    )

    var p_ok = String(
        "def ok[MutOrigin: ImmOrigin](s: StaticString) -> List[StringSpan[MutOrigin]]:\n    return s.splitlines()\n"
    )
    var dpok = _check_depth_snippet(ctx, "/ws/it9_params_ok.mojo", p_ok)
    assert_equal(_count_errors(dpok), 0, String(t"it9_params_ok: {_dump_diags(dpok)}"))

    # 4. B-1: cycle-safe DAG memoization (AnyOrigin DAG passes cleanly and fast).
    var dag_params = String("")
    for di in range(24):
        if di > 0:
            dag_params += ", "
        dag_params += String(t"O{di}: AnyOrigin[O{di + 1}, O{di + 1}]")
    dag_params += ", O24: ImmOrigin"
    var dag_src = String(
        t"def dag24[{dag_params}](s: StaticString) -> List[StringSpan[O0]]:\n    return s.splitlines()\n"
    )
    var ddag = _check_depth_snippet(ctx, "/ws/it9_dag24.mojo", dag_src)
    assert_equal(_count_errors(ddag), 0, String(t"it9_dag24: {_dump_diags(ddag)}"))

    # 5. B-3: self-referential origin atom cycles (file, body, cross-module).
    var b3_cases = List[String]()
    b3_cases.append("comptime ImmStaticOrigin = ImmStaticOrigin\ndef f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n    return s.splitlines()\n")
    b3_cases.append("def f(s: StaticString) -> Int:\n    comptime ImmStaticOrigin = ImmStaticOrigin\n    var x: List[StringSpan[ImmStaticOrigin]] = s.splitlines()\n    return 0\n")
    b3_cases.append("from pk9.m_self import ImmStaticOrigin\ndef f(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n    return s.splitlines()\n")
    for ci in range(len(b3_cases)):
        var db3 = _check_depth_snippet(ctx, String(t"/ws/it9_b3_{ci}.mojo"), b3_cases[ci])
        assert_equal(
            _count_diag_code(db3, String("E_IMPLICIT_CONVERT")),
            1,
            String(t"expected 1 E_IMPLICIT_CONVERT on it9_b3_{ci}, got: {_dump_diags(db3)}"),
        )

    # 6. B-4b / B-4d & R1 arity: `Origin[mut=FLAG]` shadowing, body-shadowed stdlib atom, multi-arg `Origin`.
    var b4_src = String(
        "comptime FLAG = True\n"
        "def b4b_1(s: StaticString) -> List[StringSpan[Origin[mut=FLAG]]]:\n"
        "    comptime FLAG = False\n"
        "    var tmp: List[StringSpan[Origin[mut=FLAG]]] = s.splitlines()\n"
        "    return tmp\n"
        "def b4b_2(s: StaticString) -> List[StringSpan[Origin[mut=FLAG and True]]]:\n"
        "    comptime FLAG = False\n"
        "    var tmp: List[StringSpan[Origin[mut=FLAG and True]]] = s.splitlines()\n"
        "    return tmp\n"
        "def b4d_1(s: StaticString) -> List[StringSpan[ImmStaticOrigin]]:\n"
        "    comptime ImmStaticOrigin = MutOrigin\n"
        "    var tmp = List[StringSpan[ImmStaticOrigin]]()\n"
        "    return tmp\n"
        "def b4d_2(s: StaticString) -> List[StringSpan[MutOrigin]]:\n"
        "    comptime MutOrigin = ImmStaticOrigin\n"
        "    var tmp: List[StringSpan[MutOrigin]] = s.splitlines()\n"
        "    return tmp\n"
    )
    var db4 = _check_depth_snippet(ctx, "/ws/it9_b4.mojo", b4_src)
    assert_equal(
        _count_diag_code(db4, String("E_IMPLICIT_CONVERT")),
        4,
        String(t"expected 4 E_IMPLICIT_CONVERT on it9_b4, got: {_dump_diags(db4)}"),
    )

    var arity_src = String(
        "def a1(s: StaticString) -> List[StringSpan[Origin[False, False]]]:\n    return s.splitlines()\n"
        "def a2(s: StaticString) -> List[StringSpan[Origin[mut=False, False]]]:\n    return s.splitlines()\n"
        "def a3(s: StaticString) -> List[StringSpan[Origin[mut=False, mut=False]]]:\n    return s.splitlines()\n"
        "def a4(s: StaticString) -> List[StringSpan[Origin[False, mut=False]]]:\n    return s.splitlines()\n"
        "def ok1(s: StaticString) -> List[StringSpan[Origin[mut=False, _]]]:\n    return s.splitlines()\n"
        "def ok2(s: StaticString) -> List[StringSpan[Origin[_, mut=False]]]:\n    return s.splitlines()\n"
    )
    var dar = _check_depth_snippet(ctx, "/ws/it9_arity.mojo", arity_src)
    assert_equal(
        _count_diag_code(dar, String("E_IMPLICIT_CONVERT")),
        4,
        String(t"expected 4 E_IMPLICIT_CONVERT on it9_arity, got: {_dump_diags(dar)}"),
    )
    assert_equal(_count_errors(dar), 4, String(t"it9_arity: {_dump_diags(dar)}"))


def test_m2_2_group_b_and_list_destructure() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/placeholder.mojo", "")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots^,
        working_dir="/ws",
        base_image=Optional(img),
    )

    # 1. IntLiteral -> Foo (comptime, var, call) + negative non-@implicit & 2-step A->B->C rejected.
    var lit_src = String(
        "struct Foo(Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, value: Int):\n"
        "        pass\n"
        "struct NonImp(Movable where False):\n"
        "    def __init__(out self, value: Int):\n"
        "        pass\n"
        "struct A(Movable where False):\n"
        "    def __init__(out self):\n        pass\n"
        "struct B(Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, a: A):\n        pass\n"
        "struct C(Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, b: B):\n        pass\n"
        "def take_foo(x: Foo):\n    pass\n"
        "def ok():\n"
        "    comptime cf: Foo = 10\n"
        "    var vf: Foo = 10\n"
        "    take_foo(10)\n"
        "    _ = cf\n"
        "    _ = vf\n"
        "def bad_nonimp():\n"
        "    var x: NonImp = 10\n"
        "    _ = x\n"
        "def bad_chain(a: A):\n"
        "    var c: C = a\n"
        "    _ = c\n"
    )
    var d_lit = _check_depth_snippet(ctx, "/ws/m22_lit.mojo", lit_src)
    assert_equal(_count_diag_code(d_lit, String("E_IMPLICIT_CONVERT")), 2, _dump_diags(d_lit))
    assert_equal(_count_errors(d_lit), 2, _dump_diags(d_lit))

    # 2. @fieldwise_init("implicit") struct IntBox + negative plain @fieldwise_init rejected.
    var fw_src = String(
        "@fieldwise_init(\"implicit\")\n"
        "struct IntBox(Movable where False):\n"
        "    var x: Int\n"
        "@fieldwise_init\n"
        "struct PlainBox(Movable where False):\n"
        "    var x: Int\n"
        "def take_box(b: IntBox):\n    pass\n"
        "def ok(x: Int) -> IntBox:\n"
        "    var b: IntBox = x\n"
        "    take_box(x)\n"
        "    _ = b\n"
        "    return x\n"
        "def bad(x: Int) -> PlainBox:\n"
        "    return x\n"
    )
    var d_fw = _check_depth_snippet(ctx, "/ws/m22_fw.mojo", fw_src)
    assert_equal(_count_diag_code(d_fw, String("E_IMPLICIT_CONVERT")), 1, _dump_diags(d_fw))
    assert_equal(_count_errors(d_fw), 1, _dump_diags(d_fw))

    # 3. PartiallyBoundParam (4 valid forms) + mismatched bound rejected.
    var pb_src = String(
        "struct PBP[T: AnyType](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self: PBP[Self.T], x: Self.T):\n"
        "        pass\n"
        "def ok():\n"
        "    var v1: PBP = 1\n"
        "    var v2: PBP = Int(1)\n"
        "    var v3: PBP[Int] = 1\n"
        "    var v4: PBP[Int] = Int(1)\n"
        "    _ = v1; _ = v2; _ = v3; _ = v4\n"
        "def bad():\n"
        "    var v5: PBP[Bool] = 1\n"
        "    var v6: PBP[Int] = \"hi\"\n"
        "    _ = v5; _ = v6\n"
    )
    var d_pb = _check_depth_snippet(ctx, "/ws/m22_pb.mojo", pb_src)
    assert_equal(_count_diag_code(d_pb, String("E_IMPLICIT_CONVERT")), 2, _dump_diags(d_pb))
    assert_equal(_count_errors(d_pb), 2, _dump_diags(d_pb))

    # 4. Tuple[*Self.element_types] -> Coord + fixed-arity Tuple mismatch rejected.
    var tup_src = String(
        "trait CoordLike(ImplicitlyCopyable, Movable):\n    pass\n"
        "struct Coord[*element_types: CoordLike]():\n"
        "    @implicit\n"
        "    def __init__(out self, var tuple: Tuple[*Self.element_types]):\n        pass\n"
        "struct FixedPair(Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, t: Tuple[Int, String]):\n        pass\n"
        "def callee(shape: Coord):\n    pass\n"
        "def caller[MType: CoordLike, NType: CoordLike](m: MType, n: NType):\n"
        "    callee((m, n))\n"
        "def ok_fixed():\n"
        "    var p: FixedPair = (1, \"a\")\n"
        "    _ = p\n"
        "def bad_fixed():\n"
        "    var p1: FixedPair = (1, 2)\n"
        "    var p2: FixedPair = (1,)\n"
        "    _ = p1; _ = p2\n"
    )
    var d_tup = _check_depth_snippet(ctx, "/ws/m22_tup.mojo", tup_src)
    assert_equal(_count_diag_code(d_tup, String("E_IMPLICIT_CONVERT")), 2, _dump_diags(d_tup))
    assert_equal(_count_errors(d_tup), 2, _dump_diags(d_tup))

    # 4b. stdlib `std.utils.coord.Coord[Int, Int]` uses lowered `Tuple[*Ts.values]`.
    var coord_std_src = String(
        "from std.utils.coord import Coord\n"
        "def ok_c(x: Int, y: Int) -> Coord[Int, Int]:\n"
        "    return (x, y)\n"
        "def ok_lit() -> Coord[Int, Int]:\n"
        "    return (1, 2)\n"
        "def ok_mix(x: Int) -> Coord[Int, Int]:\n"
        "    return (x, 2)\n"
        "def bad_c() -> Coord[Int, Int]:\n"
        "    return (\"a\", 2)\n"
    )
    var d_cs = _check_depth_snippet(ctx, "/ws/m22_coord_std.mojo", coord_std_src)
    assert_equal(_count_diag_code(d_cs, String("E_IMPLICIT_CONVERT")), 1, _dump_diags(d_cs))
    assert_equal(_count_errors(d_cs), 1, _dump_diags(d_cs))

    # 5. Call-arg user-defined @implicit __init__ (Struct1->Struct2, Heavy->ViewOfHeavy).
    var ce_src = String(
        "struct Struct1(Movable where False):\n"
        "    def __init__(out self):\n        pass\n"
        "    def __init__(out self, *, deinit move: Self):\n        pass\n"
        "struct Struct2(Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, var foo: Struct1):\n        pass\n"
        "def take_struct2(bar: Struct2):\n    pass\n"
        "@fieldwise_init\n"
        "struct Heavy(ImplicitlyCopyable):\n    pass\n"
        "struct ViewOfHeavy(Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, h: Heavy):\n        pass\n"
        "def take_view(var v: ViewOfHeavy):\n    pass\n"
        "def ok(heavy: Heavy):\n"
        "    var foo = Struct1()\n"
        "    take_struct2(foo^)\n"
        "    take_view(heavy)\n"
    )
    var d_ce = _check_depth_snippet(ctx, "/ws/m22_ce.mojo", ce_src)
    assert_equal(_count_errors(d_ce), 0, _dump_diags(d_ce))

    # 6. ref[O] mutability disambiguation (useToType(fMut) -> ToTypeImm, imm->mut rejects).
    var ref_src = String(
        "struct FromType(Movable where False):\n"
        "    var n: Int\n"
        "    def __init__(out self, n: Int):\n        self.n = n\n"
        "struct ToTypeImm(Movable where False):\n"
        "    var n: Int\n"
        "    @implicit\n"
        "    def __init__[O: Origin[]](out self, ref[O] f: FromType):\n        self.n = f.n\n"
        "struct ToTypeMut(Movable where False):\n"
        "    var n: Int\n"
        "    @implicit\n"
        "    def __init__[O: Origin[mut=True]](out self, ref[O] f: FromType):\n        self.n = f.n\n"
        "def useToType(s: ToTypeImm):\n    pass\n"
        "def useToType(s: ToTypeMut):\n    pass\n"
        "def onlyMut(s: ToTypeMut):\n    pass\n"
        "def test_ok[O: Origin[mut=True], O2: Origin[]](ref[O] fImm: FromType, ref[O2] fMut: FromType):\n"
        "    useToType(ToTypeMut(fImm))\n"
        "    useToType(fMut)\n"
        "def test_bad[O2: Origin[]](ref[O2] fMut: FromType):\n"
        "    onlyMut(fMut)\n"
        "    var m: ToTypeMut = fMut\n"
        "    _ = m\n"
    )
    var d_ref = _check_depth_snippet(ctx, "/ws/m22_ref.mojo", ref_src)
    assert_equal(_count_diag_code(d_ref, String("E_NO_MATCHING_CALL")), 1, _dump_diags(d_ref))
    assert_equal(_count_diag_code(d_ref, String("E_IMPLICIT_CONVERT")), 1, _dump_diags(d_ref))
    assert_equal(_count_errors(d_ref), 2, _dump_diags(d_ref))

    # 7. raises Never direct & parametric (nested & top-level); Error/Int/GenTy still E_UNHANDLED_RAISE.
    var rz_src = String(
        "def param_r[ErrorType: AnyType](fp: def () thin raises ErrorType) raises ErrorType:\n"
        "    fp()\n"
        "def raise_never_top() raises Never:\n    pass\n"
        "def raise_err_top() raises Error:\n    pass\n"
        "def test_r[GenTy: AnyType](func_ptr: def () thin raises GenTy):\n"
        "    raise_never_top()\n"
        "    def raise_never() raises Never:\n        pass\n"
        "    param_r(raise_never)\n"
        "    def doesnt_raise():\n        pass\n"
        "    param_r(doesnt_raise)\n"
        "    param_r(func_ptr)\n"
        "    raise_err_top()\n"
    )
    var d_rz = _check_depth_snippet(ctx, "/ws/m22_rz.mojo", rz_src)
    assert_equal(_count_diag_code(d_rz, String("E_UNHANDLED_RAISE")), 2, _dump_diags(d_rz))
    assert_equal(_count_errors(d_rz), 2, _dump_diags(d_rz))

    # 8. int_abs[1]() / int_abs[-1]() disambiguation + symbolic int_abs[N]() still ambiguous.
    var wa_src = String(
        "def int_abs[x: Int]() -> Int\n"
        "    where x > -1:\n"
        "    return x\n"
        "def int_abs[x: Int]() -> Int\n"
        "    where x < 0:\n"
        "    return 0 - x\n"
        "def test_w[N: Int]():\n"
        "    _ = int_abs[1]()\n"
        "    _ = int_abs[-1]()\n"
        "    _ = int_abs[N]()\n"
    )
    var d_wa = _check_depth_snippet(ctx, "/ws/m22_wa.mojo", wa_src)
    assert_equal(_count_diag_code(d_wa, String("E_OVERLOAD_INDETERMINATE")), 1, _dump_diags(d_wa))
    assert_true(
        _has_diag_substr(d_wa, "ambiguous call to 'int_abs': lacking evidence to select candidate"),
        _dump_diags(d_wa),
    )
    assert_equal(_count_errors(d_wa), 1, _dump_diags(d_wa))

    # 9. [(var a), b] = x emits LIT_STORE for both `a` and `b`.
    var ld_src = String(
        "def f(x: List[Int]):\n"
        "    var b: Int\n"
        "    [(var a), b] = x\n"
        "    _ = a\n"
        "    _ = b\n"
    )
    var ld_fid = ctx.open_overlay(String("/ws/m22_ld.mojo"), ld_src)
    var ld_res = check_file_bodies(
        ctx,
        ld_fid,
        ld_src,
        CancelToken.none(),
        CheckBodyOptions(file_path=String("/ws/m22_ld.mojo")),
    )
    assert_equal(_count_errors(ld_res[1]), 0, _dump_diags(ld_res[1]))
    var saw_store_a = False
    var saw_store_b = False
    for bi in range(len(ld_res[0])):
        ref ir = ld_res[0][bi].ir
        for oi in range(len(ir.ops)):
            if ir.ops[oi].kind == CoreOpKind.LIT_STORE and ir.ops[oi].name_sym.is_valid():
                var sn = ir.resolve_str(ir.ops[oi].name_sym)
                if sn == "a":
                    saw_store_a = True
                elif sn == "b":
                    saw_store_b = True
    assert_true(saw_store_a, "expected LIT_STORE for destructured 'a'")
    assert_true(saw_store_b, "expected LIT_STORE for destructured 'b'")


def test_m2_2_fix1_soundness() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # VETO-M2.2-1: multi-callback parametric `raises E` requires ALL bound callbacks non-raising.
    var raises_multi_src = String(
        "def raises_err() raises Error:\n    pass\n"
        "def raises_never() raises Never:\n    pass\n"
        "def doesnt_raise():\n    pass\n"
        "def two_cbs[E: AnyType](f1: def () thin raises E, f2: def () thin raises E) raises E:\n"
        "    f1()\n"
        "    f2()\n"
        "def two_default[E: AnyType](f1: def () thin raises E, f2: def () thin raises E = raises_err) raises E:\n"
        "    f1()\n"
        "    f2()\n"
        "def bad1():\n"
        "    two_cbs(raises_never, raises_err)\n"
        "def bad2():\n"
        "    two_cbs(raises_err, raises_never)\n"
        "def bad3():\n"
        "    two_cbs(f2=raises_never, f1=raises_err)\n"
        "def bad4():\n"
        "    two_default(raises_never)\n"
        "def ok():\n"
        "    two_cbs(raises_never, doesnt_raise)\n"
        "    two_cbs(f2=doesnt_raise, f1=raises_never)\n"
    )
    var d_rm = _check_depth_snippet(ctx, "/ws/m22_f1_raises.mojo", raises_multi_src)
    assert_equal(
        _count_diag_code(d_rm, String("E_UNHANDLED_RAISE")),
        4,
        String(t"expected 4 E_UNHANDLED_RAISE on mixed/default multi-callback raises E, got: {_dump_diags(d_rm)}"),
    )
    assert_equal(_count_errors(d_rm), 4, _dump_diags(d_rm))

    # VETO-M2.2-2: PartiallyBoundParam must reject ALL non-trait value-parameter bounds
    # (Int8, UInt8, Int32, user struct MyVal, alias to Int8) while accepting trait bounds.
    var pbp_val_src = String(
        "struct MyVal:\n    pass\n"
        "comptime MyInt8 = Int8\n"
        "trait MyTrait:\n    pass\n"
        "struct ImplT(MyTrait):\n    pass\n"
        "struct NoImplT:\n    pass\n"
        "struct W[N: Int8](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, x: Self.N):\n        pass\n"
        "struct Box[N: UInt8](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, x: Self.N):\n        pass\n"
        "struct WrapVal[N: Int32](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, x: Self.N):\n        pass\n"
        "struct WrapMyVal[N: MyVal](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, x: Self.N):\n        pass\n"
        "struct WrapAliasInt[N: MyInt8](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self, x: Self.N):\n        pass\n"
        "struct PBP[T: AnyType](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self: PBP[Self.T], x: Self.T):\n        pass\n"
        "struct WrapTrait[T: MyTrait](Movable where False):\n"
        "    @implicit\n"
        "    def __init__(out self: WrapTrait[Self.T], x: Self.T):\n        pass\n"
        "def bad(x8: Int8, u8: UInt8, x32: Int32, m: MyVal, n: NoImplT):\n"
        "    var w: W = x8\n"
        "    var b: Box = u8\n"
        "    var wv: WrapVal = x32\n"
        "    var wm: WrapMyVal = m\n"
        "    var wa: WrapAliasInt = x8\n"
        "    var wt_bad: WrapTrait = n\n"
        "    _ = w; _ = b; _ = wv; _ = wm; _ = wa; _ = wt_bad\n"
        "def ok(t: ImplT):\n"
        "    var v1: PBP = 1\n"
        "    var v2: PBP = Int(1)\n"
        "    var v3: PBP[Int] = 1\n"
        "    var v4: PBP[Int] = Int(1)\n"
        "    var wt: WrapTrait = t\n"
        "    _ = v1; _ = v2; _ = v3; _ = v4; _ = wt\n"
    )
    var d_pbp = _check_depth_snippet(ctx, "/ws/m22_f1_pbp.mojo", pbp_val_src)
    assert_equal(
        _count_diag_code(d_pbp, String("E_IMPLICIT_CONVERT")),
        6,
        String(t"expected 6 E_IMPLICIT_CONVERT on non-trait PBP bounds + non-conforming trait, got: {_dump_diags(d_pbp)}"),
    )
    assert_equal(_count_errors(d_pbp), 6, _dump_diags(d_pbp))


def test_ws3c_lit_fixes() raises:
    var img = _load_std_base_image()
    var mem = InMemoryFileSystem(working_dir="/ws")
    var roots = List[String]()
    roots.append("/ws")
    var ctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=Optional(img),
        include_roots=roots^,
        working_dir="/ws",
    )

    # Tier 2 #7: explicit `[...]` instantiation substitutes params in fn-type values.
    var fn_inst_src = String(
        "def raises_func[T: AnyType](x: T) raises:\n    pass\n"
        "def ok_inst():\n"
        "    comptime f5: def(Int) thin raises -> None = raises_func[Int]\n"
        "    _ = f5\n"
        "def bad_inst():\n"
        "    comptime f6: def(Int) thin raises -> None = raises_func[String]\n"
        "    _ = f6\n"
    )
    var d_fi = _check_depth_snippet(ctx, "/ws/ws3c_fn_inst.mojo", fn_inst_src)
    assert_equal(
        _count_errors(d_fi),
        1,
        String(t"expected 1 error for raises_func[String] only, got: {_dump_diags(d_fi)}"),
    )
    assert_equal(
        _count_diag_code(d_fi, String("E_IMPLICIT_CONVERT")),
        1,
        String(t"expected 1 E_IMPLICIT_CONVERT for raises_func[String], got: {_dump_diags(d_fi)}"),
    )
    assert_true(
        _has_diag_substr(d_fi, "def raises_func(x: String) raises thin -> None"),
        String(t"expected substituted 'x: String' in diagnostic, got: {_dump_diags(d_fi)}"),
    )

    # Tier 2 #8: local comptime alias (`comptime rank = 4`) folded in fn-type param checking.
    var alias_fold_src = String(
        "comptime SIMDSize = Int\n"
        "struct IndexList[r: Int](Movable where False):\n    pass\n"
        "def target[\n"
        "    rank: Int,\n"
        "    dtype: DType,\n"
        "    ComputeFnType: def[simd_width: SIMDSize](\n"
        "        point: IndexList[rank],\n"
        "        val: SIMD[dtype, simd_width],\n"
        "    ) -> SIMD[dtype, simd_width],\n"
        "](compute_func: ComputeFnType) raises:\n    pass\n"
        "def ok_fold[dtype: DType]() raises:\n"
        "    comptime rank = 4\n"
        "    def compute_gpu[simd_width: SIMDSize](\n"
        "        point: IndexList[rank],\n"
        "        val: SIMD[dtype, simd_width],\n"
        "    ) -> SIMD[dtype, simd_width]:\n"
        "        _ = point\n"
        "        return val\n"
        "    target[rank, dtype, type_of(compute_gpu)](compute_gpu)\n"
        "def bad_fold[dtype: DType]() raises:\n"
        "    comptime rank = 5\n"
        "    def compute_4[simd_width: SIMDSize](\n"
        "        point: IndexList[4],\n"
        "        val: SIMD[dtype, simd_width],\n"
        "    ) -> SIMD[dtype, simd_width]:\n"
        "        _ = point\n"
        "        return val\n"
        "    target[rank, dtype, type_of(compute_4)](compute_4)\n"
    )
    var d_af = _check_depth_snippet(ctx, "/ws/ws3c_alias_fold.mojo", alias_fold_src)
    assert_equal(
        _count_diag_code(d_af, String("E_FN_TYPE_MISMATCH")),
        1,
        String(t"expected only bad_fold E_FN_TYPE_MISMATCH, got: {_dump_diags(d_af)}"),
    )

    # Tier 2 #9A & #9B: enclosing struct where assumptions for @staticmethod and Self.<alias> deferral.
    var struct_where_src = String(
        "def need_positive_int[x: Int]() where x > 0:\n    pass\n"
        "struct ConstraintStruct[a: Int](Movable where False) where a > 0:\n"
        "    @staticmethod\n"
        "    def static_use_known_assumption():\n"
        "        need_positive_int[Self.a]()\n"
        "def bin_pred(x: Int, y: Int) -> Bool:\n    return x > y\n"
        "@fieldwise_init\n"
        "struct BinStruct[x: Int, y: Int](Movable where False) where bin_pred(x, y):\n"
        "    comptime xx = Self.x\n"
        "    def get_with_z[z: Int](self) -> BinStruct[Self.xx, z] where bin_pred(Self.x, z):\n"
        "        return {}\n"
    )
    var d_sw = _check_depth_snippet(ctx, "/ws/ws3c_struct_where.mojo", struct_where_src)
    assert_equal(_count_errors(d_sw), 0, _dump_diags(d_sw))

    # Tier 2 #10: implicit variable declaration emits E_IMPLICIT_VAR_DECL and binds recovery name.
    var imp_bad_src = String(
        "def use(x: Int):\n    pass\n"
        "def bad_simple():\n"
        "    x = 1\n"
        "    x = 2\n"
        "    use(x)\n"
        "def bad_branch(c: Bool):\n"
        "    if c:\n"
        "        y = 1\n"
        "    else:\n"
        "        y = 2\n"
        "    use(y)\n"
        "struct StructWithField(ImplicitlyCopyable):\n"
        "    var f: Int\n"
        "    def set_it(mut self):\n"
        "        f = 1\n"
    )
    var d_ib = _check_depth_snippet(ctx, "/ws/ws3c_imp_bad.mojo", imp_bad_src)
    assert_equal(
        _count_diag_code(d_ib, String("E_IMPLICIT_VAR_DECL")),
        3,
        String(t"expected 3 E_IMPLICIT_VAR_DECL, got: {_dump_diags(d_ib)}"),
    )
    assert_true(
        not _has_diag_substr(d_ib, "use of unknown declaration"),
        String(t"recovery binding must prevent unknown-decl cascade, got: {_dump_diags(d_ib)}"),
    )
    assert_true(
        _has_diag_substr(d_ib, "implicit declaration of 'x' is not allowed; add 'var' to declare a new name"),
        _dump_diags(d_ib),
    )

    var imp_ok_src = String(
        "def use(x: Int):\n    pass\n"
        "def ok_forms(items: List[Int]) raises:\n"
        "    var x = 1\n"
        "    x = 2\n"
        "    use(x)\n"
        "    _ = x\n"
        "    for i in items:\n"
        "        use(i)\n"
        "    try:\n"
        "        pass\n"
        "    except err:\n"
        "        _ = err\n"
    )
    var d_io = _check_depth_snippet(ctx, "/ws/ws3c_imp_ok.mojo", imp_ok_src)
    assert_equal(
        _count_diag_code(d_io, String("E_IMPLICIT_VAR_DECL")),
        0,
        _dump_diags(d_io),
    )


def main() raises:
    var t0 = perf_counter_ns()
    var runner = TestRunner("sema_expr")
    runner.run(
        "var_bad_init_keeps_declared_type_and_emits_both_errors",
        test_var_bad_init_keeps_declared_type_and_emits_both_errors,
    )
    runner.run(
        "valid_mojo_1_3_constructs_zero_false_positives",
        test_valid_mojo_1_3_constructs_zero_false_positives,
    )
    runner.run(
        "core_ir_and_body_relative_span_stability",
        test_core_ir_and_body_relative_span_stability,
    )
    runner.run(
        "undefined_ident_and_call_errors",
        test_undefined_ident_and_call_errors,
    )
    runner.run(
        "invalid_return_type_and_missing_return",
        test_invalid_return_type_and_missing_return,
    )
    runner.run(
        "unhandled_raises_and_raise_rules",
        test_unhandled_raises_and_raise_rules,
    )
    runner.run(
        "break_continue_outside_loop_and_empty_match",
        test_break_continue_outside_loop_and_empty_match,
    )
    runner.run(
        "opt_in_deprecated_and_docstring_lints",
        test_opt_in_deprecated_and_docstring_lints,
    )
    runner.run(
        "completion_prefix_mode",
        test_completion_prefix_mode,
    )
    runner.run(
        "implicit_conversion_rules_unit",
        test_implicit_conversion_rules_unit,
    )
    runner.run(
        "wave5_scoping_postfix_and_header_regressions",
        test_wave5_scoping_postfix_and_header_regressions,
    )
    runner.run(
        "wave5_subwave2_aliases_patterns_and_tuples",
        test_wave5_subwave2_aliases_patterns_and_tuples,
    )
    runner.run(
        "wave6_tail_regressions",
        test_wave6_tail_regressions,
    )
    runner.run(
        "wave7_fp_regressions",
        test_wave7_fp_regressions,
    )
    runner.run(
        "wave7_subwave2_regressions",
        test_wave7_subwave2_regressions,
    )
    runner.run(
        "non_ascii_string_literal_regression",
        test_non_ascii_string_literal_regression,
    )
    runner.run(
        "file_sema_tables_and_filtered_checking",
        test_file_sema_tables_and_filtered_checking,
    )
    runner.run(
        "zero_copy_imports_and_owner_type_cache",
        test_zero_copy_imports_and_owner_type_cache,
    )
    runner.run(
        "expr_nesting_gap_closure",
        test_expr_nesting_gap_closure,
    )
    runner.run(
        "paren_call_res_pos_advances",
        test_paren_call_res_pos_advances,
    )
    runner.run(
        "m2_1_valid_and_negative_regressions",
        test_m2_1_valid_and_negative_regressions,
    )
    runner.run(
        "m2_1_iter2_regressions",
        test_m2_1_iter2_regressions,
    )
    runner.run(
        "m2_1_iter3_regressions",
        test_m2_1_iter3_regressions,
    )
    runner.run(
        "m2_1_iter4_regressions",
        test_m2_1_iter4_regressions,
    )
    runner.run(
        "m2_1_iter5_regressions",
        test_m2_1_iter5_regressions,
    )
    runner.run(
        "m2_1_iter6_regressions",
        test_m2_1_iter6_regressions,
    )
    runner.run(
        "m2_1_iter7_fail_closed",
        test_m2_1_iter7_fail_closed,
    )
    runner.run(
        "m2_1_iter8_fail_closed",
        test_m2_1_iter8_fail_closed,
    )
    runner.run(
        "m2_1_iter9_fail_closed",
        test_m2_1_iter9_fail_closed,
    )
    runner.run(
        "m2_2_group_b_and_list_destructure",
        test_m2_2_group_b_and_list_destructure,
    )
    runner.run(
        "m2_2_fix1_soundness",
        test_m2_2_fix1_soundness,
    )
    runner.run(
        "ws3c_lit_fixes",
        test_ws3c_lit_fixes,
    )
    var dt_ms = (perf_counter_ns() - t0) // 1_000_000
    print(t"sema_expr suite elapsed_ms={dt_ms}")
    runner.finish()
