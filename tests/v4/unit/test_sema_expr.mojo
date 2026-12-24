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
    var img_path = String("/tmp/mo_v4_test_sema_expr_std.moimg")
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
        '@deprecated("use new_fn instead", use="new_fn")\n'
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
        "enum case 'A' cannot have a payload" in dumped_n,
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
    var dt_ms = (perf_counter_ns() - t0) // 1_000_000
    print(t"sema_expr suite elapsed_ms={dt_ms}")
    runner.finish()
