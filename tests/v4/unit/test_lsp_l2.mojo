"""Unit & latency benchmark tests for L2 semantic LSP (`completion` & `semantic_features`)."""

from std.atomic import Atomic, Ordering
from std.collections import Dict, List, Optional
from std.ffi import c_int, external_call
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os import mkdir, remove, rmdir
from std.sys import inlined_assembly
from std.time import perf_counter_ns

from mo_v4.base import (
    FileId,
    FileLineIndex,
    INVALID_RAW_ID,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
)
from mo_v4.engine import load_or_build_base_image
from mo_v4.lsp.code_lens import (
    _cl_make_lens_data,
    _cl_make_run_args,
    resolve_code_lens,
)
from mo_v4.lsp.completion import (
    CompletionCache,
    CompletionContextKind,
    CompletionHooks,
    _make_base_data_json,
    _make_base_field_data_json,
    _make_cst_data_json,
    _make_mod_data_json,
    analyze_completion_cursor,
    compute_completions,
    compute_completions_fast_block,
    extract_enclosing_block_slice,
    reparse_completion_block,
    resolve_completion_item,
    resolve_completion_item_base_only,
    scan_block_locals,
)
from mo_v4.lsp.hierarchy import _hi_make_data_json, _hi_parse_data_json
from mo_v4.lsp.protocol import (
    LSP_HIGHLIGHT_READ,
    LSP_HIGHLIGHT_WRITE,
    LSP_INLAY_PARAMETER,
    LSP_INLAY_TYPE,
    LspCodeAction,
    LspCompletionItem,
    LspCompletionKind,
    LspDiagnostic,
    LspFnSigSummary,
    LspMemberSummary,
    LspSemanticSnapshot,
    LspWorkspaceEdit,
    encode_initialize_result,
)
from mo_v4.lsp.json import (
    JsonDocument,
    JsonError,
    Mode,
    Result,
    json_get_array,
    json_get_i64,
    json_get_object,
    json_get_str,
    parse_lsp_json_eager,
    serialize_json_view,
)


def _unwrap_ok_eager(
    var res: Result[JsonDocument[Mode.eager, ImmUntrackedOrigin], JsonError],
    msg: String = "",
) raises -> JsonDocument[Mode.eager, ImmUntrackedOrigin]:
    if res.is_ok():
        return res^.unsafe_take_value()
    var err = res^.unsafe_take_error()
    raise Error(String(msg, ": ", String(err)) if msg.byte_length() > 0 else String(err))
from mo_v4.lsp.semantic_features import (
    WorkspaceFileDoc,
    build_mention_index_snapshot,
    compute_code_actions,
    compute_document_highlight,
    compute_implementation,
    compute_implementation_with_ctx,
    compute_inlay_hints,
    compute_rename,
    compute_signature_help,
    compute_type_definition,
    compute_workspace_references,
    prepare_rename,
)
from mo_v4.base import CancelToken
from mo_v4.lsp.scheduler import CANCEL_REQUESTED
from mo_v4.lsp.formatting import compute_on_type_formatting
from mo_v4.lsp.protocol import (
    LSP_DIAG_TAG_DEPRECATED,
    LspCallHierarchyItem,
    LspCodeLens,
    LspFormattingOptions,
    LspInlayHint,
    LspLocation,
    LspTypeHierarchyItem,
    fs_path_to_uri,
)
from mo_v4.lsp.semantic_features import (
    _make_param_hint_data_json,
    _make_type_hint_data_json,
    classify_diag_tags,
    resolve_inlay_hint,
)
from mo_v4.lsp.server import (
    LOG_LEVEL_DEBUG,
    LOG_LEVEL_WARN,
    WORK_PROGRESS_THRESHOLD_NS,
    LspServerV4,
    LspV4CliConfig,
    _AsyncDiagWorker,
    _LazyWorkProgress,
    _LspDispatchWorker,
    _rewrite_completion_data_uri,
    lsp_v4_usage_text,
    parse_lsp_v4_cli_args,
)
from mo_v4.lsp.workspace_config import run_doctor
from mo_v4.lsp.syntax_features import (
    compute_document_symbols,
    compute_hover_local,
    extract_declared_traits_from_cst_header,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.resolve import ResolverContext, list_module_files_impl
from mo_v4.syntax import PARSE_FULL, extract_item_tree_from_tree, parse_source
from mo_v4.vfs import InMemoryFileSystem, OsFileSystem, VfsStore
from perno.sys.thread import Thread

from _harness import TestRunner, assert_equal, assert_false, assert_true


def _load_cached_base_image() -> Optional[FrozenBaseImage]:
    """Load the keyed cached `FrozenBaseImage` via `mo_v4.engine`."""
    return load_or_build_base_image().image


def _has_label(items: List[LspCompletionItem], target: String) -> Bool:
    for i in range(len(items)):
        if items[i].label == target:
            return True
    return False


def _find_item(
    items: List[LspCompletionItem], target: String
) -> Optional[LspCompletionItem]:
    for i in range(len(items)):
        if items[i].label == target:
            return Optional(items[i].copy())
    return None


def _has_action_title_substr(
    actions: List[LspCodeAction], needle: String
) -> Bool:
    for i in range(len(actions)):
        if needle in actions[i].title:
            return True
    return False


def _sort_f64(mut vals: List[Float64]):
    var n = len(vals)
    for i in range(1, n):
        var key = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > key:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = key


def test_completion_mode1_member_access() raises:
    var bimg = _load_cached_base_image()
    var src = String(
        "trait Printable:\n"
        "    def show(self) -> String:\n"
        '        return ""\n'
        "\n"
        "@fieldwise_init\n"
        "struct Point(Printable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "    def norm(self) -> Int:\n"
        "        return self.x + self.y\n"
        "\n"
        "struct Segment:\n"
        "    var start: Point\n"
        "\n"
        "def demo(p: Point, seg: Segment, s: String, n: Int):\n"
        "    var a = p.\n"
        "    var b = seg.start.\n"
        "    var c = s.\n"
        "    var d = n.\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(1)), tree, interner)
    var cache = CompletionCache()

    # Local struct fields + method + inherited trait method.
    var r_p = compute_completions(
        String("/demo.mojo"),
        src,
        li,
        LspPosition(UInt32(15), UInt32(14)),
        tree,
        itree,
        interner,
        cache,
        bimg,
        None,
    )
    assert_true(_has_label(r_p.items, String("x")), "expected Point.x")
    assert_true(_has_label(r_p.items, String("y")), "expected Point.y")
    assert_true(_has_label(r_p.items, String("norm")), "expected Point.norm")
    assert_true(
        _has_label(r_p.items, String("show")),
        "expected inherited Printable.show",
    )

    # Chained member access `seg.start.`.
    var r_chain = compute_completions(
        String("/demo.mojo"),
        src,
        li,
        LspPosition(UInt32(16), UInt32(22)),
        tree,
        itree,
        interner,
        cache,
        bimg,
        None,
    )
    assert_true(
        _has_label(r_chain.items, String("norm")), "expected Segment.start.norm"
    )

    # BaseImage `String.` and alias-unwrapped `Int.` (if cached base image available).
    if bimg:
        var r_s = compute_completions(
            String("/demo.mojo"),
            src,
            li,
            LspPosition(UInt32(17), UInt32(14)),
            tree,
            itree,
            interner,
            cache,
            bimg,
            None,
            CompletionHooks(),
            500,
        )
        assert_true(
            len(r_s.items) > 0, "expected String members from BaseImage"
        )
        assert_true(
            _has_label(r_s.items, String("byte_length"))
            or _has_label(r_s.items, String("startswith")),
            "expected String method",
        )

        var r_n = compute_completions(
            String("/demo.mojo"),
            src,
            li,
            LspPosition(UInt32(18), UInt32(14)),
            tree,
            itree,
            interner,
            cache,
            bimg,
            None,
        )
        assert_true(
            len(r_n.items) > 0, "expected Int members from alias-unwrapped SIMD"
        )


def test_completion_mode2_contextual_dot() raises:
    var src = String(
        "enum Color:\n"
        "    case Red\n"
        "    case Green\n"
        "    case Blue\n"
        "\n"
        "def paint(c: Color) -> Color:\n"
        "    var chosen: Color = .\n"
        "    match c:\n"
        "        case .\n"
        "            pass\n"
        "    return .\n"
        "\n"
        "def call_site():\n"
        "    _ = paint(.\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(2)), tree, interner)
    var cache = CompletionCache()

    # `var chosen: Color = .`
    var r_assign = compute_completions(
        String("/color.mojo"),
        src,
        li,
        LspPosition(UInt32(6), UInt32(25)),
        tree,
        itree,
        interner,
        cache,
        None,
        None,
    )
    assert_true(_has_label(r_assign.items, String("Red")), "expected .Red")
    assert_true(_has_label(r_assign.items, String("Green")), "expected .Green")
    assert_true(_has_label(r_assign.items, String("Blue")), "expected .Blue")

    # `case .` inside `match c:`
    var r_case = compute_completions(
        String("/color.mojo"),
        src,
        li,
        LspPosition(UInt32(8), UInt32(14)),
        tree,
        itree,
        interner,
        cache,
        None,
        None,
    )
    assert_true(
        _has_label(r_case.items, String("Red")), "expected .Red in case"
    )

    # `return .`
    var r_ret = compute_completions(
        String("/color.mojo"),
        src,
        li,
        LspPosition(UInt32(10), UInt32(12)),
        tree,
        itree,
        interner,
        cache,
        None,
        None,
    )
    assert_true(
        _has_label(r_ret.items, String("Blue")), "expected .Blue in return"
    )

    # `paint(.`
    var r_arg = compute_completions(
        String("/color.mojo"),
        src,
        li,
        LspPosition(UInt32(13), UInt32(15)),
        tree,
        itree,
        interner,
        cache,
        None,
        None,
    )
    assert_true(
        _has_label(r_arg.items, String("Green")), "expected .Green in call arg"
    )


def test_completion_mode3_imports() raises:
    var bimg = _load_cached_base_image()
    var mem = InMemoryFileSystem()
    mem.mkdir(String("/ws"))
    mem.mkdir(String("/ws/mypkg"))
    mem.write_file(String("/ws/mypkg/__init__.mojo"), String(""))
    mem.write_file(
        String("/ws/mypkg/helpers.mojo"), String("def help():\n    pass\n")
    )
    var vfs_opt = Optional(VfsStore(mem^))

    var src = String(
        "from std.col\n"
        "from std.collections import Li\n"
        "from mypkg import he\n"
        "from std.collections import (\n"
        "    Di\n"
        ")\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(3)), tree, interner)
    var cache = CompletionCache()
    var hooks = CompletionHooks()
    hooks.include_roots.append(String("/ws"))

    var r_vfs = compute_completions(
        String("/ws/main.mojo"),
        src,
        li,
        LspPosition(UInt32(2), UInt32(20)),
        tree,
        itree,
        interner,
        cache,
        bimg,
        vfs_opt,
        hooks,
    )
    assert_true(
        _has_label(r_vfs.items, String("helpers")),
        "expected VFS module helpers",
    )

    if bimg:
        var r_mod = compute_completions(
            String("/ws/main.mojo"),
            src,
            li,
            LspPosition(UInt32(0), UInt32(12)),
            tree,
            itree,
            interner,
            cache,
            bimg,
            vfs_opt,
            hooks,
        )
        assert_true(
            _has_label(r_mod.items, String("collections")),
            "expected std.collections",
        )

        var r_sym = compute_completions(
            String("/ws/main.mojo"),
            src,
            li,
            LspPosition(UInt32(1), UInt32(30)),
            tree,
            itree,
            interner,
            cache,
            bimg,
            vfs_opt,
            hooks,
        )
        assert_true(
            _has_label(r_sym.items, String("List")),
            "expected List from std.collections",
        )

        var r_multi = compute_completions(
            String("/ws/main.mojo"),
            src,
            li,
            LspPosition(UInt32(4), UInt32(6)),
            tree,
            itree,
            interner,
            cache,
            bimg,
            vfs_opt,
            hooks,
        )
        assert_true(
            _has_label(r_multi.items, String("Dict")),
            "expected Dict in multiline import",
        )


def test_completion_mode4_kwargs() raises:
    var src = String(
        'def draw(x: Int, y: Int, color: String = "black", width: Int = 1):\n'
        "    pass\n"
        "\n"
        "@fieldwise_init\n"
        "struct Box:\n"
        "    var w: Int\n"
        "    var h: Int\n"
        "    def resize(mut self, dw: Int, dh: Int):\n"
        "        pass\n"
        "\n"
        "def caller(mut b: Box):\n"
        '    draw(1, color="red", )\n'
        "    b.resize(d\n"
        "    var _ = Box(w\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(4)), tree, interner)
    var cache = CompletionCache()

    # `draw(1, color="red", ` -> skips `x` (pos) and `color` (used kw), suggests `y=` & `width=`!
    var r_draw = compute_completions(
        String("/kw.mojo"),
        src,
        li,
        LspPosition(UInt32(11), UInt32(25)),
        tree,
        itree,
        interner,
        cache,
        None,
        None,
    )
    assert_false(
        _has_label(r_draw.items, String("x=")),
        "x already supplied positionally",
    )
    assert_false(
        _has_label(r_draw.items, String("color=")),
        "color already supplied as kwarg",
    )
    assert_true(_has_label(r_draw.items, String("y=")), "expected y=")
    assert_true(_has_label(r_draw.items, String("width=")), "expected width=")

    # `b.resize(d` -> skips `self`, suggests `dw=` & `dh=`
    var r_meth = compute_completions(
        String("/kw.mojo"),
        src,
        li,
        LspPosition(UInt32(12), UInt32(14)),
        tree,
        itree,
        interner,
        cache,
        None,
        None,
    )
    assert_false(
        _has_label(r_meth.items, String("self=")), "self must be skipped"
    )
    assert_true(_has_label(r_meth.items, String("dw=")), "expected dw=")
    assert_true(_has_label(r_meth.items, String("dh=")), "expected dh=")

    # `@fieldwise_init` struct constructor `Box(w`
    var r_ctor = compute_completions(
        String("/kw.mojo"),
        src,
        li,
        LspPosition(UInt32(13), UInt32(17)),
        tree,
        itree,
        interner,
        cache,
        None,
        None,
    )
    assert_true(
        _has_label(r_ctor.items, String("w=")), "expected Box constructor w="
    )


def test_completion_mode5_lexical_and_resolve() raises:
    var bimg = _load_cached_base_image()
    var src = String(
        "# Adds two integers together.\n"
        "def my_adder(alpha: Int, beta: Int) -> Int:\n"
        "    var local_acc = alpha + beta\n"
        "    # loc\n"
        '    var s = "loc"\n'
        "    return loc\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(5)), tree, interner)
    var cache = CompletionCache()

    # Inside comment -> empty list.
    var r_cmt = compute_completions(
        String("/lex.mojo"),
        src,
        li,
        LspPosition(UInt32(3), UInt32(9)),
        tree,
        itree,
        interner,
        cache,
        bimg,
        None,
    )
    assert_equal(len(r_cmt.items), 0, "no completion in comment")

    # Inside string literal -> empty list.
    var r_str = compute_completions(
        String("/lex.mojo"),
        src,
        li,
        LspPosition(UInt32(4), UInt32(16)),
        tree,
        itree,
        interner,
        cache,
        bimg,
        None,
    )
    assert_equal(len(r_str.items), 0, "no completion in string")

    # Lexical prefix `loc` -> local `local_acc`
    var r_loc = compute_completions(
        String("/lex.mojo"),
        src,
        li,
        LspPosition(UInt32(5), UInt32(14)),
        tree,
        itree,
        interner,
        cache,
        bimg,
        None,
    )
    assert_true(
        _has_label(r_loc.items, String("local_acc")), "expected local_acc"
    )

    # Module decl + lazy `completionItem/resolve`
    var r_mod = compute_completions(
        String("/lex.mojo"),
        src,
        li,
        LspPosition(UInt32(5), UInt32(11)),
        tree,
        itree,
        interner,
        cache,
        bimg,
        None,
        CompletionHooks(),
        500,
    )
    var add_item_opt = _find_item(r_mod.items, String("my_adder"))
    assert_true(Bool(add_item_opt), "expected module decl my_adder")
    var resolved = resolve_completion_item(
        add_item_opt.value(), src, tree, itree, interner, bimg
    )
    assert_true(
        "def my_adder" in resolved.detail,
        String("got detail: ", resolved.detail),
    )
    assert_true(
        Bool(resolved.docstring), "expected docstring on resolved CST item"
    )
    assert_true("Adds two integers" in resolved.docstring.value())

    # Prelude + BaseImage lazy resolve
    if bimg:
        var str_opt = _find_item(r_mod.items, String("String"))
        assert_true(Bool(str_opt), "expected prelude String")
        var str_res = resolve_completion_item(
            str_opt.value(), src, tree, itree, interner, bimg
        )
        assert_true("String" in str_res.detail, str_res.detail)
        assert_true(Bool(str_res.docstring))
        assert_true("mojoc://" in str_res.docstring.value())

    # Keywords present when empty prefix
    assert_true(
        _has_label(r_mod.items, String("return")), "expected keyword return"
    )
    assert_true(
        _has_label(r_mod.items, String("comptime")), "expected keyword comptime"
    )

    # Verify incremental block slice helper returns only enclosing function
    var blk = reparse_completion_block(
        None,
        src,
        Int(li.byte_offset_from_utf16(src, LspPosition(UInt32(5), UInt32(14)))),
        prefix_only=True,
    )
    assert_true(
        Int(blk.text_len()) < src.byte_length(),
        "prefix block slice smaller than file",
    )


def test_completion_latency_p99() raises:
    """Benchmark fast completion path over a 1000-line file; verify p99 <= 10.0 ms.
    """
    var bimg = _load_cached_base_image()
    var src = String(
        "enum Mode:\n"
        "    case Fast\n"
        "    case Safe\n"
        "    case Debug\n"
        "\n"
        "struct Metric:\n"
        "    var count: Int\n"
        "    var label: String\n"
        "    def bump(mut self, delta: Int) -> Int:\n"
        "        return self.count + delta\n"
        "\n"
    )
    for i in range(250):
        src.write("def helper_")
        src.write(i)
        src.write(
            "(a: Int, b: Int) -> Int:\n    var tmp = a + b\n    return tmp\n\n"
        )
    src.write(
        "def target_fn(mut m: Metric, mode: Mode):\n"
        "    var local_val = m.count\n"
        "    var _ = m.\n"
        "    var next_m: Mode = .\n"
        "    _ = m.bump(\n"
        "    _ = loc\n"
    )
    var li = FileLineIndex(src)
    var total_lines = li.line_count()
    var p_member = LspPosition(UInt32(total_lines - 5), UInt32(14))
    var p_dot = LspPosition(UInt32(total_lines - 4), UInt32(22))
    var p_kw = LspPosition(UInt32(total_lines - 3), UInt32(15))
    var p_lex = LspPosition(UInt32(total_lines - 2), UInt32(11))

    var cache = CompletionCache()
    if bimg:
        cache.ensure_base_modules(bimg.value())

    # Warm-up pass
    _ = compute_completions_fast_block(
        String("/bench.mojo"), src, li, p_member, cache, bimg, None
    )
    _ = compute_completions_fast_block(
        String("/bench.mojo"), src, li, p_dot, cache, bimg, None
    )
    _ = compute_completions_fast_block(
        String("/bench.mojo"), src, li, p_kw, cache, bimg, None
    )
    _ = compute_completions_fast_block(
        String("/bench.mojo"), src, li, p_lex, cache, bimg, None
    )

    var samples = List[Float64](capacity=160)
    for _ in range(40):
        var t0 = perf_counter_ns()
        var r0 = compute_completions_fast_block(
            String("/bench.mojo"), src, li, p_member, cache, bimg, None
        )
        var t1 = perf_counter_ns()
        assert_true(len(r0.items) >= 0)
        samples.append(Float64(t1 - t0) / 1_000_000.0)

        var t2 = perf_counter_ns()
        var r1 = compute_completions_fast_block(
            String("/bench.mojo"), src, li, p_dot, cache, bimg, None
        )
        var t3 = perf_counter_ns()
        assert_true(len(r1.items) >= 0)
        samples.append(Float64(t3 - t2) / 1_000_000.0)

        var t4 = perf_counter_ns()
        var r2 = compute_completions_fast_block(
            String("/bench.mojo"), src, li, p_kw, cache, bimg, None
        )
        var t5 = perf_counter_ns()
        assert_true(len(r2.items) >= 0)
        samples.append(Float64(t5 - t4) / 1_000_000.0)

        var t6 = perf_counter_ns()
        var r3 = compute_completions_fast_block(
            String("/bench.mojo"), src, li, p_lex, cache, bimg, None
        )
        var t7 = perf_counter_ns()
        assert_true(len(r3.items) > 0)
        samples.append(Float64(t7 - t6) / 1_000_000.0)

    _sort_f64(samples)
    var n = len(samples)
    var p50 = samples[(n * 50) // 100]
    var p95 = samples[(n * 95) // 100]
    var p99 = samples[(n * 99) // 100]
    print(
        "  [completion bench] n=",
        n,
        "lines=",
        total_lines,
        "p50=",
        p50,
        "ms p95=",
        p95,
        "ms p99=",
        p99,
        "ms",
    )
    assert_true(p99 <= 10.0, String("completion p99 exceeded 10 ms: ", p99))


def test_signature_help() raises:
    var src = String(
        "def combine(a: Int) -> Int:\n"
        "    return a\n"
        "\n"
        "def combine(a: Int, b: Int, scale: Int = 1) -> Int:\n"
        "    return (a + b) * scale\n"
        "\n"
        "struct Acc:\n"
        "    var total: Int\n"
        "    def add(mut self, value: Int, weight: Int = 1):\n"
        "        pass\n"
        "\n"
        "def use_all(mut acc: Acc):\n"
        "    _ = combine(1, 2)\n"
        "    acc.add(10, )\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(6)), tree, interner)

    # `combine(1, 2)` cursor at `2` -> picks 3-param overload, active_parameter == 1
    var sh = compute_signature_help(
        src, li, LspPosition(UInt32(12), UInt32(18)), tree, itree, interner
    )
    assert_true(Bool(sh), "expected signatureHelp for combine")
    assert_equal(len(sh.value().signatures), 2, "expected 2 overloads")
    assert_equal(
        sh.value().active_signature, 1, "expected 3-arg overload selected"
    )
    assert_equal(sh.value().active_parameter, 1, "expected activeParameter=1")

    # `acc.add(10, )` cursor after comma -> strips self, active_parameter == 1 (`weight`)
    var sh_m = compute_signature_help(
        src, li, LspPosition(UInt32(13), UInt32(16)), tree, itree, interner
    )
    assert_true(Bool(sh_m), "expected signatureHelp for acc.add")
    assert_equal(
        len(sh_m.value().signatures[0].parameters), 2, "self must be stripped"
    )
    assert_equal(sh_m.value().active_parameter, 1)


def test_inlay_hints() raises:
    var src = String(
        "@fieldwise_init\n"
        "struct Pair:\n"
        "    var first: Int\n"
        "    var second: Int\n"
        "\n"
        "def add_xy(width: Int, height: Int) -> Int:\n"
        "    return width + height\n"
        "\n"
        "def main():\n"
        "    var count = 42\n"
        '    var title = "ok"\n'
        "    var explicit: Int = 7\n"
        "    var p = Pair(1, 2)\n"
        "    _ = add_xy(10, height=20)\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(7)), tree, interner)
    var full = LspRange(
        LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(20), UInt32(0))
    )
    var hints = compute_inlay_hints(src, li, full, tree, itree, interner)

    var saw_int = False
    var saw_str = False
    var saw_pair = False
    var saw_width_param = False
    var saw_height_param = False
    var saw_explicit_line = False

    for i in range(len(hints)):
        ref h = hints[i]
        if h.kind == LSP_INLAY_TYPE:
            if h.position.line == UInt32(9) and h.label == ": Int":
                saw_int = True
            if h.position.line == UInt32(10) and h.label == ": String":
                saw_str = True
            if h.position.line == UInt32(11):
                saw_explicit_line = True
            if h.position.line == UInt32(12) and h.label == ": Pair":
                saw_pair = True
        elif h.kind == LSP_INLAY_PARAMETER:
            if h.label == "width: ":
                saw_width_param = True
            if h.label == "height: ":
                saw_height_param = True

    assert_true(saw_int, "expected ': Int' inlay hint")
    assert_true(saw_str, "expected ': String' inlay hint")
    assert_false(saw_explicit_line, "must not hint explicitly typed var")
    assert_true(saw_pair, "expected ': Pair' inlay hint")
    assert_true(saw_width_param, "expected 'width: ' parameter hint")
    assert_false(saw_height_param, "must not hint explicit kwarg height=")


def test_references_rename_and_highlight() raises:
    var bimg = _load_cached_base_image()
    var src_a = String(
        "def compute_total(val: Int) -> Int:\n"
        "    var acc = val\n"
        "    acc += 1\n"
        "    var ok = acc == 2\n"
        "    if ok:\n"
        "        return acc\n"
        "    return val\n"
        "\n"
        "def unrelated():\n"
        "    var acc = 99\n"
        "    _ = acc\n"
    )
    var src_b = String(
        "from mod_a import compute_total\n"
        "\n"
        "def run() -> Int:\n"
        "    return compute_total(41)\n"
    )
    var files = List[WorkspaceFileDoc]()
    files.append(
        WorkspaceFileDoc(
            String("file:///mod_a.mojo"), String("/mod_a.mojo"), src_a, True
        )
    )
    files.append(
        WorkspaceFileDoc(
            String("file:///mod_b.mojo"), String("/mod_b.mojo"), src_b, False
        )
    )
    var mentions = build_mention_index_snapshot(files)
    var li_a = FileLineIndex(src_a)
    var tree_a = parse_source(src_a, PARSE_FULL)
    var int_a = StringInterner()
    var itree_a = extract_item_tree_from_tree(FileId(UInt32(8)), tree_a, int_a)

    # Document highlight on local `acc` (line 1, col 8): 2 writes, 2 reads (NOT unrelated()!)
    var hls = compute_document_highlight(
        src_a, li_a, LspPosition(UInt32(1), UInt32(8)), tree_a, itree_a, int_a
    )
    assert_equal(
        len(hls), 4, "expected 4 highlights for local acc inside compute_total"
    )
    var writes = 0
    var reads = 0
    for i in range(len(hls)):
        if hls[i].kind == LSP_HIGHLIGHT_WRITE:
            writes += 1
        elif hls[i].kind == LSP_HIGHLIGHT_READ:
            reads += 1
    assert_equal(writes, 2, "var acc + acc += 1 are writes")
    assert_equal(reads, 2, "acc == 2 + return acc are reads")

    # Workspace references on `compute_total` across open + unopened files
    var refs_all = compute_workspace_references(
        String("file:///mod_a.mojo"),
        src_a,
        li_a,
        LspPosition(UInt32(0), UInt32(6)),
        files,
        True,
        Optional(mentions.copy()),
    )
    assert_equal(len(refs_all), 3, "decl in mod_a + import & call in mod_b")
    var refs_no_decl = compute_workspace_references(
        String("file:///mod_a.mojo"),
        src_a,
        li_a,
        LspPosition(UInt32(0), UInt32(6)),
        files,
        False,
        Optional(mentions.copy()),
    )
    assert_equal(len(refs_no_decl), 2, "import & call without decl")

    # Prepare rename guards
    assert_false(
        Bool(
            prepare_rename(
                src_a,
                li_a,
                LspPosition(UInt32(0), UInt32(1)),
                tree_a,
                itree_a,
                int_a,
                bimg,
            )
        ),
        "must reject renaming keyword def",
    )
    var prep_ok = prepare_rename(
        src_a,
        li_a,
        LspPosition(UInt32(0), UInt32(6)),
        tree_a,
        itree_a,
        int_a,
        bimg,
    )
    assert_true(Bool(prep_ok))
    assert_equal(prep_ok.value().placeholder, String("compute_total"))

    # Rename collision & keyword guards
    var r_kw = compute_rename(
        String("file:///mod_a.mojo"),
        src_a,
        li_a,
        LspPosition(UInt32(0), UInt32(6)),
        String("return"),
        files,
        bimg,
        Optional(mentions.copy()),
    )
    assert_false(Bool(r_kw[0]), "cannot rename to keyword")

    var r_coll = compute_rename(
        String("file:///mod_a.mojo"),
        src_a,
        li_a,
        LspPosition(UInt32(0), UInt32(6)),
        String("unrelated"),
        files,
        bimg,
        Optional(mentions.copy()),
    )
    assert_false(
        Bool(r_coll[0]), "must guard collision with existing top-level decl"
    )

    # Valid workspace-wide rename
    var r_ok = compute_rename(
        String("file:///mod_a.mojo"),
        src_a,
        li_a,
        LspPosition(UInt32(0), UInt32(6)),
        String("sum_total"),
        files,
        bimg,
        Optional(mentions.copy()),
    )
    assert_true(Bool(r_ok[0]), r_ok[1])
    var wedit = r_ok[0].value().copy()
    assert_equal(len(wedit.uris), 2, "expected edits across both files")


def test_type_definition_and_implementation() raises:
    var bimg = _load_cached_base_image()
    var src_types = String(
        "trait Drawable:\n"
        "    def draw(self):\n"
        "        pass\n"
        "\n"
        "struct Circle(Drawable):\n"
        "    var radius: Int\n"
        "    def draw(self):\n"
        "        pass\n"
        "\n"
        "struct Square(Copyable & Drawable):\n"
        "    var side: Int\n"
        "    def draw(self):\n"
        "        pass\n"
        "\n"
        "__extension Circle:\n"
        "    def area(self) -> Int:\n"
        "        return self.radius * self.radius\n"
        "\n"
        "def render(c: Circle, s: String):\n"
        "    _ = c\n"
        "    _ = s\n"
    )
    var files = List[WorkspaceFileDoc]()
    files.append(
        WorkspaceFileDoc(
            String("file:///shapes.mojo"),
            String("/shapes.mojo"),
            src_types,
            True,
        )
    )
    var li = FileLineIndex(src_types)
    var tree = parse_source(src_types, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(9)), tree, interner)

    # `typeDefinition` on local `c` -> `struct Circle` at line 4
    var td_c = compute_type_definition(
        src_types,
        li,
        LspPosition(UInt32(19), UInt32(8)),
        tree,
        itree,
        interner,
        files,
        bimg,
    )
    assert_true(Bool(td_c), "expected typeDefinition for c")
    assert_false(td_c.value().is_mojoc)
    assert_equal(td_c.value().location.value().range.start.line, UInt32(4))

    # `typeDefinition` on `s: String` -> virtual `mojoc://` URI
    if bimg:
        var td_s = compute_type_definition(
            src_types,
            li,
            LspPosition(UInt32(20), UInt32(8)),
            tree,
            itree,
            interner,
            files,
            bimg,
        )
        assert_true(Bool(td_s), "expected typeDefinition for String param")
        assert_true(td_s.value().is_mojoc)
        assert_true(td_s.value().virtual_uri.value().startswith("mojoc://"))

    # `implementation` on `trait Drawable` -> Circle + Square
    var impls = compute_implementation(
        src_types, li, LspPosition(UInt32(0), UInt32(8)), files, bimg
    )
    assert_true(
        len(impls) >= 2, "expected Circle and Square implementing Drawable"
    )

    # `implementation` on `struct Circle` -> `__extension Circle`
    var exts = compute_implementation(
        src_types, li, LspPosition(UInt32(4), UInt32(8)), files, bimg
    )
    assert_equal(len(exts), 1, "expected 1 __extension for Circle")
    assert_equal(exts[0].location.value().range.start.line, UInt32(14))


def test_code_actions_and_match_quickfix() raises:
    var src = String(
        "enum Color:\n"
        "    case Red\n"
        "    case Green\n"
        "    case Blue\n"
        "\n"
        "alias OldInt = Int\n"
        "fn legacy(borrowed x: Int, owned y: Int, inout z: Int):\n"
        "    var colr: Color = .Red\n"
        "    var color: Color = .Green\n"
        "    var temp = 123\n"
        "    match color:\n"
        "        case .Red:\n"
        "            pass\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(10)), tree, interner)

    var diags = List[LspDiagnostic]()
    diags.append(
        LspDiagnostic(
            String("file:///fix.mojo"),
            LspRange(
                LspPosition(UInt32(7), UInt32(8)),
                LspPosition(UInt32(7), UInt32(12)),
            ),
            Severity.ERROR,
            String("E_UNKNOWN"),
            String("use of unknown declaration 'colr'"),
        )
    )
    diags.append(
        LspDiagnostic(
            String("file:///fix.mojo"),
            LspRange(
                LspPosition(UInt32(9), UInt32(8)),
                LspPosition(UInt32(9), UInt32(12)),
            ),
            Severity.WARNING,
            String("W_UNUSED"),
            String("unused variable 'temp'"),
        )
    )
    diags.append(
        LspDiagnostic(
            String("file:///fix.mojo"),
            LspRange(
                LspPosition(UInt32(9), UInt32(15)),
                LspPosition(UInt32(9), UInt32(18)),
            ),
            Severity.ERROR,
            String("E_COPY"),
            String("value cannot be implicitly copied"),
        )
    )

    var req = LspRange(
        LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(13), UInt32(0))
    )
    var actions = compute_code_actions(
        String("file:///fix.mojo"), src, li, req, diags, tree, itree, interner
    )

    # Check missing `match` cases refactor action inserts Green & Blue (kind == "refactor")!
    var saw_match_fix = False
    for i in range(len(actions)):
        if actions[i].title == "Add missing cases":
            saw_match_fix = True
            assert_equal(actions[i].kind, String("refactor"))
            var edit = actions[i].edit.value().copy()
            assert_true(len(edit.edits) == 1 and len(edit.edits[0]) == 1)
            var txt = edit.edits[0][0].new_text
            assert_true("case .Green:" in txt, "missing .Green in scaffold")
            assert_true("case .Blue:" in txt, "missing .Blue in scaffold")
            assert_false("case .Red:" in txt, "must not duplicate .Red")
            assert_false(
                txt.endswith("\n"), "upstream scaffold omits trailing newline"
            )
    assert_true(saw_match_fix, "expected missing match cases refactor action")
    assert_true(_has_action_title_substr(actions, String("alias")))
    assert_true(_has_action_title_substr(actions, String("fn")))
    assert_true(_has_action_title_substr(actions, String("borrowed")))
    assert_true(_has_action_title_substr(actions, String("owned")))
    assert_true(_has_action_title_substr(actions, String("inout")))
    assert_true(
        _has_action_title_substr(actions, String("Did you mean 'color'"))
    )
    assert_true(
        _has_action_title_substr(actions, String("Prefix unused 'temp'"))
    )
    assert_true(_has_action_title_substr(actions, String(".copy()")))
    assert_true(_has_action_title_substr(actions, String("^")))

    # `only_kinds: ["refactor"]` is an LSP prefix filter: returns the match refactor
    # and M3's `refactor.rewrite` explicit type annotation for `var temp = 123` (excludes all quickfixes).
    var only_ref = List[String]()
    only_ref.append(String("refactor"))
    var ref_actions = compute_code_actions(
        String("file:///fix.mojo"),
        src,
        li,
        req,
        diags,
        tree,
        itree,
        interner,
        only_ref,
    )
    assert_equal(
        len(ref_actions),
        2,
        (
            "refactor prefix filter must return match refactor and type"
            " annotation rewrite"
        ),
    )
    var saw_ref_match = False
    var saw_ref_rewrite = False
    for ri in range(len(ref_actions)):
        assert_false(
            ref_actions[ri].kind.startswith("quickfix"),
            "refactor filter must exclude quickfix actions",
        )
        if (
            ref_actions[ri].title == "Add missing cases"
            and ref_actions[ri].kind == "refactor"
        ):
            saw_ref_match = True
        elif (
            ref_actions[ri].title == "Add explicit type annotation ': Int'"
            and ref_actions[ri].kind == "refactor.rewrite"
        ):
            saw_ref_rewrite = True
    assert_true(saw_ref_match, "missing match refactor action")
    assert_true(saw_ref_rewrite, "missing refactor.rewrite type annotation")


def test_upstream_initialize_and_diagnostics() raises:
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)

    var init_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":0,"method":"initialize",'
            '"params":{"processId":123,"rootUri":"test:///workspace","capabilities":{},"trace":"off"}}'
        )
    )
    assert_equal(len(init_out), 1)
    assert_true(
        init_out[0].startswith('{"id":0,"jsonrpc":"2.0","result":'), init_out[0]
    )
    assert_true('"notebookDocumentSync"' in init_out[0], init_out[0])
    assert_true('"notebookType":"jupyter-notebook"' in init_out[0], init_out[0])
    assert_true('"scheme":"file"' in init_out[0], init_out[0])
    assert_true('"language":"mojo"' in init_out[0], init_out[0])
    assert_true(
        '"textDocumentSync":{"change":2,"openClose":true,"save":true}'
        in init_out[0],
        init_out[0],
    )
    assert_true('"name":"mojo-lsp-server"' in init_out[0], init_out[0])
    assert_false('"typeDefinitionProvider"' in init_out[0], init_out[0])
    assert_false('"workspaceSymbolProvider"' in init_out[0], init_out[0])
    var ext_init = encode_initialize_result(include_extended_caps=True)
    assert_true('"typeDefinitionProvider":true' in ext_init, ext_init)
    assert_true('"workspaceSymbolProvider":true' in ext_init, ext_init)

    # publishDiagnostics emits "diagnostics" before "uri" and "version".
    var open_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///empty.mojo","languageId":"mojo","version":1,"text":"def'
            ' foo(flag: Bool):\\n    match flag:\\n    print(flag)\\n"}}}'
        )
    )
    assert_equal(len(open_out), 1)
    assert_true('"params":{"diagnostics":[{' in open_out[0], open_out[0])
    assert_true('"category":"Parse Error"' in open_out[0], open_out[0])
    assert_true(
        "'match' statement must have at least one 'case' block" in open_out[0],
        open_out[0],
    )
    assert_true('"source":"mojo"' in open_out[0], open_out[0])
    assert_true(
        '"uri":"test:///empty.mojo","version":1' in open_out[0], open_out[0]
    )
    assert_false('"code":' in open_out[0], open_out[0])

    # Missing return diagnostic matches upstream diagnostics.test verbatim.
    var open_mr = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///foo.mojo","languageId":"mojo","version":1,"text":"def'
            ' foo() -> Int:\\n  var _i = 10"}}}'
        )
    )
    assert_equal(len(open_mr), 1)
    assert_true('"category":"Parse Error"' in open_mr[0], open_mr[0])
    assert_false('"code":' in open_mr[0], open_mr[0])
    assert_true(
        '"message":"return expected at end of function with results"'
        in open_mr[0],
        open_mr[0],
    )
    assert_true(
        '"range":{"end":{"character":7,"line":0},"start":{"character":4,"line":0}}'
        in open_mr[0],
        open_mr[0],
    )
    assert_true('"severity":1,"source":"mojo"' in open_mr[0], open_mr[0])
    assert_true(
        '"uri":"test:///foo.mojo","version":1' in open_mr[0], open_mr[0]
    )

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":3,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_equal(srv.exit_code, 0)


def test_upstream_unused_value_quickfix_and_uri_match() raises:
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"capabilities":{}}}'
        )
    )
    # Opens test:///foo.mojo, requests codeAction with file:///foo.mojo!
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///foo.mojo","languageId":"mojo","version":1,"text":"from'
            ' std.simd import Int\\ndef foo():\\n Int()\\n"}}}'
        )
    )
    var ca = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"file:///foo.mojo"},'
            '"range":{"start":{"line":0,"character":8},"end":{"line":0,"character":10}},'
            '"context":{"diagnostics":[{"range":{"start":{"line":2,"character":1},"end":{"line":2,"character":6}},'
            "\"message\":\"'Int' value is unused; assign to '_' to discard the"
            ' result",'
            '"severity":2,"source":"mojo"}],"only":["quickfix"],"triggerKind":1}}}'
        )
    )
    assert_equal(len(ca), 1)
    assert_true('"test:///foo.mojo"' in ca[0], ca[0])
    assert_true('"newText":"_ = "' in ca[0], ca[0])
    assert_true('"isPreferred":true' in ca[0], ca[0])
    assert_true('"kind":"quickfix"' in ca[0], ca[0])
    assert_true(
        "\"title\":\"'Int' value is unused; assign to '_' to discard the"
        ' result"'
        in ca[0],
        ca[0],
    )
    assert_false('"category"' in ca[0], ca[0])
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_upstream_match_exhaustiveness_and_styles() raises:
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"capabilities":{}}}'
        )
    )

    # 1. Optional[Int]: warning on line 1 col 4..9, refactor .none (no parens), no body hit.
    var d_opt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///foo.mojo","languageId":"mojo","version":1,"text":"def'
            " foo(x: Optional[Int]):\\n    match x:\\n    case .some(_):\\n    "
            '    pass\\n"}}}'
        )
    )
    assert_true(
        "'match' is not exhaustive; missing case for 'none'" in d_opt[0],
        d_opt[0],
    )
    var ca_opt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"test:///foo.mojo"},"range":{"start":{"line":1,"character":4},"end":{"line":1,"character":9}},"context":{"diagnostics":[{"range":{"start":{"line":1,"character":4},"end":{"line":1,"character":9}},"message":"\'match\''
            " is not exhaustive; missing case for"
            ' \'none\'","severity":2,"source":"mojo"}],"triggerKind":1}}}'
        )
    )
    assert_true(
        '"newText":"\\n    case .none:\\n        pass"' in ca_opt[0], ca_opt[0]
    )
    assert_true('"kind":"refactor"' in ca_opt[0], ca_opt[0])
    assert_false('"quickfix"' in ca_opt[0], ca_opt[0])

    # Cursor inside case body -> []
    var ca_body = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///foo.mojo"},'
            '"range":{"start":{"line":3,"character":8},"end":{"line":3,"character":8}},'
            '"context":{"diagnostics":[],"triggerKind":1}}}'
        )
    )
    assert_true('"result":[]' in ca_body[0], ca_body[0])

    # 2. Union payload arities (.eof(), .word(_), .span(_, _))
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///union.mojo","languageId":"mojo","version":1,"text":"union'
            " Tok:\\n    case eof()\\n    case word(String)\\n    case"
            " span(Int, Int)\\n\\ndef foo(t: Tok):\\n    match t:\\n   "
            ' print(1)\\n"}}}'
        )
    )
    var ca_u = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///union.mojo"},'
            '"range":{"start":{"line":6,"character":4},"end":{"line":6,"character":9}},'
            '"context":{"diagnostics":[],"only":["refactor"],"triggerKind":1}}}'
        )
    )
    assert_true(
        "\\n    case .eof():\\n        pass\\n    case .word(_):\\n       "
        " pass\\n    case .span(_, _):\\n        pass"
        in ca_u[0],
        ca_u[0],
    )

    # 3. Incomplete comptime match
    var d_ct = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///comptime.mojo","languageId":"mojo","version":1,"text":"def'
            ' foo[flag: Bool]():\\n    comptime match flag:\\n"}}}'
        )
    )
    assert_true(
        "'match' statement must have at least one 'case' block" in d_ct[0],
        d_ct[0],
    )
    var ca_ct = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///comptime.mojo"},'
            '"range":{"start":{"line":1,"character":16},"end":{"line":1,"character":16}},'
            '"context":{"diagnostics":[],"triggerKind":1}}}'
        )
    )
    assert_true(
        '"newText":"\\n    case False:\\n        pass\\n    case True:\\n      '
        '  pass"'
        in ca_ct[0],
        ca_ct[0],
    )
    assert_true('"character":24,"line":1' in ca_ct[0], ca_ct[0])

    # 4. Large Tuple[Bool, Bool, Bool, Bool] capped at 8 cases
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///large.mojo","languageId":"mojo","version":1,"text":"def'
            " foo(flags: Tuple[Bool, Bool, Bool, Bool]):\\n    match flags:\\n "
            '   print(flags)\\n"}}}'
        )
    )
    var ca_lg = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///large.mojo"},'
            '"range":{"start":{"line":1,"character":4},"end":{"line":1,"character":11}},'
            '"context":{"diagnostics":[],"only":["refactor"],"triggerKind":1}}}'
        )
    )
    assert_true("case False, False, False, False:" in ca_lg[0], ca_lg[0])
    assert_true("case False, True, True, True:" in ca_lg[0], ca_lg[0])
    assert_false("case True, False, False, False:" in ca_lg[0], ca_lg[0])

    # 5. Styles: same-line body, bare tuple, struct keyword patterns
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///styles.mojo","languageId":"mojo","version":1,"text":"@fieldwise_init\\nstruct'
            " Flags:\\n    var a: Bool\\n    var b: Bool\\n\\ndef foo(flag:"
            " Bool, f: Flags):\\n    match flag:\\n        case True:"
            " pass\\n\\n    match flag, flag:\\n    case True, _: pass\\n\\n   "
            ' match f:\\n    case Flags(a=True, b=True): pass\\n"}}}'
        )
    )
    var ca_s1 = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///styles.mojo"},'
            '"range":{"start":{"line":6,"character":10},"end":{"line":6,"character":10}},'
            '"context":{"diagnostics":[],"triggerKind":1}}}'
        )
    )
    assert_true(
        '"newText":"\\n        case False:\\n            pass"' in ca_s1[0],
        ca_s1[0],
    )
    var ca_s2 = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///styles.mojo"},'
            '"range":{"start":{"line":9,"character":10},"end":{"line":9,"character":10}},'
            '"context":{"diagnostics":[],"triggerKind":1}}}'
        )
    )
    assert_true(
        '"newText":"\\n    case False, False:\\n        pass\\n    case False,'
        ' True:\\n        pass"'
        in ca_s2[0],
        ca_s2[0],
    )
    var ca_s3 = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///styles.mojo"},'
            '"range":{"start":{"line":12,"character":10},"end":{"line":12,"character":10}},'
            '"context":{"diagnostics":[],"triggerKind":1}}}'
        )
    )
    assert_true(
        '"newText":"\\n    case Flags(a=False, b=False):\\n        pass\\n   '
        " case Flags(a=False, b=True):\\n        pass\\n    case Flags(a=True,"
        ' b=False):\\n        pass"'
        in ca_s3[0],
        ca_s3[0],
    )
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":9,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_server_l2_dispatch() raises:
    var bimg = _load_cached_base_image()
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var src = String(
        "trait Drawable:\\n"
        "    def draw(self):\\n"
        "        pass\\n"
        "\\n"
        "@fieldwise_init\\n"
        "struct Circle(Drawable):\\n"
        "    var radius: Int\\n"
        "    def draw(self):\\n"
        "        pass\\n"
        "\\n"
        "def make_circle(r: Int) -> Circle:\\n"
        "    var c = Circle(r)\\n"
        "    var n = 42\\n"
        "    return c\\n"
    )
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"file:///srv.mojo","languageId":"mojo","version":1,"text":"'
            ),
            src,
            '"}}}',
        )
    )

    # completion
    var comp = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/completion",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":13,"character":11}}}'
        )
    )
    assert_equal(len(comp), 1)
    assert_true('"label":"make_circle"' in comp[0], comp[0])

    # completionItem/resolve
    var cdoc = _unwrap_ok_eager(parse_lsp_json_eager(comp[0]), comp[0])
    var cres = cdoc.root().get("result").value()
    var citems = json_get_array(cres, "items").value().as_array().value()
    var mc_json = String("")
    for node in citems:
        if json_get_str(node, "label").or_else(String("")) == "make_circle":
            mc_json = serialize_json_view(node)
            break
    assert_true(mc_json.byte_length() > 0, "expected make_circle item JSON")
    var res_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"completionItem/resolve","params":',
            mc_json,
            "}",
        )
    )
    assert_equal(len(res_out), 1)
    assert_true("def make_circle" in res_out[0], res_out[0])

    # signatureHelp on Circle(r)
    var sh = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"textDocument/signatureHelp",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":11,"character":19}}}'
        )
    )
    assert_equal(len(sh), 1)
    assert_true('"signatures":[' in sh[0], sh[0])

    # inlayHint
    var ih = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"textDocument/inlayHint",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"range":{"start":{"line":0,"character":0},"end":{"line":15,"character":0}}}}'
        )
    )
    assert_equal(len(ih), 1)
    assert_true(": Int" in ih[0], ih[0])

    # references
    var refs = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"textDocument/references",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":5,"character":8},"context":{"includeDeclaration":true}}}'
        )
    )
    assert_equal(len(refs), 1)
    assert_true('"uri":"file:///srv.mojo"' in refs[0], refs[0])

    # documentHighlight
    var hl = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"textDocument/documentHighlight",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":11,"character":8}}}'
        )
    )
    assert_equal(len(hl), 1)
    assert_true('"kind":3' in hl[0], hl[0])

    # prepareRename + rename
    var pr = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"textDocument/prepareRename",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":10,"character":5}}}'
        )
    )
    assert_equal(len(pr), 1)
    assert_true('"placeholder":"make_circle"' in pr[0], pr[0])
    var rn = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":9,"method":"textDocument/rename",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":10,"character":5},"newName":"create_circle"}}'
        )
    )
    assert_equal(len(rn), 1)
    assert_true('"newText":"create_circle"' in rn[0], rn[0])

    # typeDefinition + implementation
    var td = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":10,"method":"textDocument/typeDefinition",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":13,"character":11}}}'
        )
    )
    assert_equal(len(td), 1)
    assert_true('"line":5' in td[0], td[0])

    var impl = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":11,"method":"textDocument/implementation",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"position":{"line":0,"character":8}}}'
        )
    )
    assert_equal(len(impl), 1)
    assert_true('"line":5' in impl[0], impl[0])

    # codeAction (with client-sent unused diagnostic)
    var ca = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":12,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"file:///srv.mojo"},"range":{"start":{"line":12,"character":8},"end":{"line":12,"character":9}},"context":{"diagnostics":[{"range":{"start":{"line":12,"character":8},"end":{"line":12,"character":9}},"severity":2,"code":"W_UNUSED","message":"unused'
            " variable 'n'\"}]}}}"
        )
    )
    assert_equal(len(ca), 1)
    assert_true("Prefix unused" in ca[0], ca[0])

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":13,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_equal(srv.exit_code, 0)


def test_prebuilt_packages_enabled_by_default() raises:
    var bimg = _load_cached_base_image()
    var cfg = LspV4CliConfig()
    assert_false(
        cfg.disable_prebuilt_packages,
        "default CLI config must enable prebuilt packages",
    )
    var srv = LspServerV4(cfg^, bimg)
    assert_false(
        srv.disable_prebuilt_packages,
        "LspServerV4 must keep prebuilt packages enabled",
    )
    if not bimg:
        return

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var open_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///stdlib_check.mojo","languageId":"mojo","version":1,"text":"from'
            " std.collections import Dict, List\\ndef make_list() ->"
            ' List[Int]:\\n    var xs = List[Int]()\\n    return xs\\n"}}}'
        )
    )
    assert_equal(len(open_out), 1)
    assert_false(
        "unable to resolve module 'std.collections'" in open_out[0],
        String("unexpected std.collections error: ", open_out[0]),
    )
    assert_false(
        "cannot resolve module 'std.collections'" in open_out[0],
        String("unexpected std.collections error: ", open_out[0]),
    )
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_isolated_per_file_diagnostics_and_edits() raises:
    var bimg = _load_cached_base_image()
    var cfg = LspV4CliConfig()
    if not bimg:
        cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )

    # 1. File A has an unresolved import; File B must NOT inherit it.
    var out_a = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///dir_a/a.mojo","languageId":"mojo","version":1,"text":"from'
            " nonexistent_pkg_a import foo\\ndef a() -> Int:\\n    return"
            ' 1\\n"}}}'
        )
    )
    assert_equal(len(out_a), 1)
    assert_true("nonexistent_pkg_a" in out_a[0], out_a[0])

    var out_b = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///dir_b/b.mojo","languageId":"mojo","version":1,"text":"def'
            ' ok() -> Int:\\n    return 1\\n"}}}'
        )
    )
    assert_equal(len(out_b), 1)
    assert_false(
        "nonexistent_pkg_a" in out_b[0],
        String("leaked diag from a.mojo: ", out_b[0]),
    )
    assert_true(
        '"diagnostics":[]' in out_b[0],
        String("expected clean b.mojo: ", out_b[0]),
    )

    # 2. Repeated body edits (trivia, stmt, syntax error, fix) must not accumulate diagnostics.
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///dir_c/c.mojo","languageId":"mojo","version":1,"text":"def'
            " keep(x: Int) -> Int:\\n    return x\\n\\ndef edit_me() -> Int:\\n"
            '    # start\\n    return 1\\n"}}}'
        )
    )
    var err_len_first = -1
    var ver = 2
    for i in range(5):
        var err_out = srv.handle_message(
            String(
                (
                    '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                    '{"textDocument":{"uri":"test:///dir_c/c.mojo","version":'
                ),
                ver,
                (
                    '},"contentChanges":[{"range":{"start":{"line":4,"character":0},"end":{"line":4,"character":60}},"text":"'
                    '    var _bad = ("}]}}'
                ),
            )
        )
        ver += 1
        assert_equal(len(err_out), 1)
        assert_false(
            '"diagnostics":[]' in err_out[0],
            String("expected syntax error: ", err_out[0]),
        )
        var cur_diag_len = err_out[0].find(',"uri":').or_else(-1)
        assert_true(cur_diag_len > 0, err_out[0])
        if err_len_first < 0:
            err_len_first = cur_diag_len
        else:
            assert_equal(
                cur_diag_len,
                err_len_first,
                "diagnostic payload grew across edits",
            )

        var fix_out = srv.handle_message(
            String(
                (
                    '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                    '{"textDocument":{"uri":"test:///dir_c/c.mojo","version":'
                ),
                ver,
                (
                    '},"contentChanges":[{"range":{"start":{"line":4,"character":0},"end":{"line":4,"character":60}},"text":"'
                    "    # clean "
                ),
                i,
                '"}]}}',
            )
        )
        ver += 1
        assert_equal(len(fix_out), 1)
        assert_true(
            '"diagnostics":[]' in fix_out[0],
            String("expected clean fix: ", fix_out[0]),
        )

    # Trivia-only edit keeps clean diagnostics.
    var ws_out = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"test:///dir_c/c.mojo","version":'
            ),
            ver,
            (
                '},"contentChanges":[{"range":{"start":{"line":4,"character":0},"end":{"line":4,"character":60}},"text":"'
                '    "}]}}'
            ),
        )
    )
    assert_true(
        len(ws_out) == 0 or '"diagnostics":[]' in ws_out[0],
        "trivia edit must stay clean",
    )

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def _assert_diags_match_fresh(
    srv: LspServerV4,
    uri: String,
    text: String,
    bimg: Optional[FrozenBaseImage],
) raises:
    var cfg_f = LspV4CliConfig()
    if not bimg:
        cfg_f.disable_prebuilt_packages = True
    var fresh = LspServerV4(cfg_f^, bimg)
    _ = fresh.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var escaped = (
        text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    )
    _ = fresh.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            uri,
            '","languageId":"mojo","version":1,"text":"',
            escaped,
            '"}}}',
        )
    )
    var inc_doc = srv.docs[uri].copy()
    var fr_doc = fresh.docs[uri].copy()
    var inc_diags = inc_doc.last_diag_result.diagnostics.copy()
    var fr_diags = fr_doc.last_diag_result.diagnostics.copy()
    assert_equal(
        len(inc_diags),
        len(fr_diags),
        String("diag count mismatch for text:\n", text),
    )
    for i in range(len(fr_diags)):
        assert_equal(
            inc_diags[i].range.start.line,
            fr_diags[i].range.start.line,
            String("line mismatch at diag ", i, ": ", inc_diags[i].message),
        )
        assert_equal(
            inc_diags[i].range.start.col,
            fr_diags[i].range.start.col,
            String("col mismatch at diag ", i, ": ", inc_diags[i].message),
        )
        assert_equal(
            inc_diags[i].code,
            fr_diags[i].code,
            String("code mismatch at diag ", i),
        )
        assert_equal(
            inc_diags[i].message,
            fr_diags[i].message,
            String("message mismatch at diag ", i),
        )
    _ = fresh.handle_message(
        String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}')
    )
    _ = fresh.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_incremental_sema_tables_parity() raises:
    var bimg = _load_cached_base_image()
    var cfg = LspV4CliConfig()
    if not bimg:
        cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var uri = String("test:///inc_tables/parity.mojo")
    var initial = String(
        "def lead(x: Int) -> Int:\n"
        "    return x\n"
        "\n"
        "struct Box:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def get(self) -> Int:\n"
        '        var bad: Int = "oops"\n'
        "        return self.v\n"
        "\n"
        "def edit_me(a: Int) -> Int:\n"
        "    # clean start\n"
        "    return a\n"
        "\n"
        "def tail(z: Int) -> Int:\n"
        '    var t: Int = "tail_err"\n'
        "    return z\n"
    )
    var esc = (
        initial.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    )
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            uri,
            '","languageId":"mojo","version":1,"text":"',
            esc,
            '"}}}',
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text_arc.get(), bimg)

    # 1. Transient unbalanced delimiter inside edit_me (line 12).
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"'
            ),
            uri,
            (
                '","version":2},"contentChanges":[{"range":{"start":{"line":12,"character":0},"end":{"line":12,"character":17}},"text":"'
                '    var _broken_0 = ("}]}}'
            ),
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text_arc.get(), bimg)

    # 2. Recover to multi-line clean body (shifts tail() downward by +2 lines).
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"'
            ),
            uri,
            (
                '","version":3},"contentChanges":[{"range":{"start":{"line":12,"character":0},"end":{"line":12,"character":21}},"text":"'
                '    # clean line 1\\n    var ok_v = 1\\n    _ = ok_v"}]}}'
            ),
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text_arc.get(), bimg)

    # 3. Edit tail() AFTER edit_me shifted tail's abs_off (tests offset-shift guard).
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"'
            ),
            uri,
            (
                '","version":4},"contentChanges":[{"range":{"start":{"line":18,"character":0},"end":{"line":18,"character":28}},"text":"'
                '    var t: Int = z"}]}}'
            ),
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text_arc.get(), bimg)

    # 4. Edit struct method Box.get() body (tests container root_child_idx & item_tree patch).
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"'
            ),
            uri,
            (
                '","version":5},"contentChanges":[{"range":{"start":{"line":8,"character":0},"end":{"line":8,"character":30}},"text":"'
                '        var bad: Int = self.v"}]}}'
            ),
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text_arc.get(), bimg)

    # Verify documentSymbol remains accurate after in-place ItemTree handle patching.
    var dsym = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":2,"method":"textDocument/documentSymbol",'
                '"params":{"textDocument":{"uri":"'
            ),
            uri,
            '"}}}',
        )
    )
    assert_equal(len(dsym), 1)
    assert_true('"name":"Box"' in dsym[0], dsym[0])
    assert_true('"name":"get"' in dsym[0], dsym[0])
    assert_true('"name":"edit_me"' in dsym[0], dsym[0])
    assert_true('"name":"tail"' in dsym[0], dsym[0])

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":3,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_semantic_snapshot_and_isolated_refs_rename() raises:
    var bimg = _load_cached_base_image()
    var src = String(
        "struct Alpha:\n"
        "    var v: Int\n"
        "    def run(self) -> Int:\n"
        "        return self.v\n"
        "\n"
        "struct Beta:\n"
        "    var v: Int\n"
        "    def run(self) -> Int:\n"
        "        return self.v\n"
        "\n"
        "def pick(x: Int) -> Int:\n"
        "    return x\n"
        "\n"
        "def pick(x: String) -> String:\n"
        "    return x\n"
        "\n"
        "def driver(a: Alpha, b: Beta) -> Int:\n"
        "    var ra = a.run()\n"
        "    var rb = b.run()\n"
        '    _ = pick("str")\n'
        "    var outer = 1\n"
        "    if ra > 0:\n"
        "        var outer = 2\n"
        "        ra += outer\n"
        "    return ra + rb + outer\n"
    )
    var files = List[WorkspaceFileDoc]()
    var uri = String("file:///iso.mojo")
    files.append(WorkspaceFileDoc(uri, String("/iso.mojo"), src, True))
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(20)), tree, interner)

    # 1. Alpha.run refs must include a.run() (line 17) and EXCLUDE b.run() (line 18) and Beta.run (line 7).
    var refs_a = compute_workspace_references(
        uri, src, li, LspPosition(UInt32(2), UInt32(8)), files, True
    )
    var saw_a_call = False
    var saw_b_call = False
    var saw_b_decl = False
    for i in range(len(refs_a)):
        var ln = refs_a[i].range.start.line
        if ln == UInt32(17):
            saw_a_call = True
        if ln == UInt32(18):
            saw_b_call = True
        if ln == UInt32(7):
            saw_b_decl = True
    assert_true(saw_a_call, "expected a.run() in Alpha.run references")
    assert_false(
        saw_b_call, "Beta call b.run() must NOT leak into Alpha.run references"
    )
    assert_false(
        saw_b_decl, "Beta.run decl must NOT leak into Alpha.run references"
    )

    # 2. Rename Alpha.run must NOT rename b.run() or Beta.run.
    var ren_a = compute_rename(
        uri,
        src,
        li,
        LspPosition(UInt32(2), UInt32(8)),
        String("alpha_run"),
        files,
        bimg,
    )
    assert_true(Bool(ren_a[0]), ren_a[1])
    var a_edit = ren_a[0].value().copy()
    assert_equal(len(a_edit.uris), 1)
    assert_equal(len(a_edit.edits[0]), 2, "only Alpha.run decl + a.run() call")

    # 3. Shadowed local `outer` (decl at line 20, inner shadow at line 22).
    var ren_outer = compute_rename(
        uri,
        src,
        li,
        LspPosition(UInt32(20), UInt32(8)),
        String("outer_v"),
        files,
        bimg,
    )
    assert_true(Bool(ren_outer[0]), ren_outer[1])
    var o_edits = ren_outer[0].value().edits[0].copy()
    assert_equal(
        len(o_edits), 2, "outer decl (line 20) + return (line 24) only"
    )
    for ei in range(len(o_edits)):
        assert_true(
            o_edits[ei].range.start.line != UInt32(22),
            "inner shadowed outer must stay untouched",
        )
        assert_true(
            o_edits[ei].range.start.line != UInt32(23),
            "inner shadowed use must stay untouched",
        )

    # 4. signatureHelp selects String overload at `pick(|"str")` via sema_overload.
    var sh = compute_signature_help(
        src,
        li,
        LspPosition(UInt32(19), UInt32(13)),
        tree,
        itree,
        interner,
        bimg,
    )
    assert_true(Bool(sh), "expected signatureHelp for pick")
    var sh_v = sh.value().copy()
    assert_equal(len(sh_v.signatures), 2)
    assert_true(
        "String" in sh_v.signatures[sh_v.active_signature].label,
        sh_v.signatures[sh_v.active_signature].label,
    )

    # 5. Stale-while-revalidate snapshot survives partial syntax edit inside LspServerV4.
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = not Bool(bimg)
    var srv = LspServerV4(cfg^, base_image_override=bimg)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":'
                '{"textDocument":{"uri":"'
            ),
            uri,
            (
                '","languageId":"mojo","version":1,"text":"struct SnapBox:\\n  '
                '  var val: Int\\n"}}}'
            ),
        )
    )
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":2,"method":"$/sync","params":{}}')
    )
    assert_true(
        srv.docs[uri].sem_snapshot.valid,
        "expected valid LspSemanticSnapshot after full check",
    )
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"'
            ),
            uri,
            (
                '","version":2},"contentChanges":[{"range":{"start":{"line":1,"character":16},"end":{"line":1,"character":16}},"text":"\\n'
                '    def broken("}]}}'
            ),
        )
    )
    assert_true(
        srv.docs[uri].sem_snapshot.valid,
        "stale-while-revalidate must preserve last good sem_snapshot",
    )

    # 6. Snapshot alias & member completion + inlayHint return type lookup.
    var snap = LspSemanticSnapshot()
    snap.valid = True
    snap.local_alias_targets[String("MyAlpha")] = String("Alpha")
    var mdict = Dict[String, LspMemberSummary]()
    mdict[String("ext_method")] = LspMemberSummary(
        String("() -> Int"), True, False, String(""), List[String]()
    )
    snap.local_struct_members[String("Alpha")] = mdict^
    var fn_src = String("def use_alias(x: MyAlpha):\n    _ = x.\n")
    var fli = FileLineIndex(fn_src)
    var ftree = parse_source(fn_src, PARSE_FULL)
    var fint = StringInterner()
    var fit = extract_item_tree_from_tree(FileId(UInt32(21)), ftree, fint)
    var ccache = CompletionCache()
    var clist = compute_completions(
        String("/alias.mojo"),
        fn_src,
        fli,
        LspPosition(UInt32(1), UInt32(10)),
        ftree,
        fit,
        fint,
        ccache,
        bimg,
        None,
        CompletionHooks(),
        100,
        Optional(snap.copy()),
    )
    assert_true(
        _has_label(clist.items, String("ext_method")),
        "expected snapshot extension method after alias unwrap",
    )

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":3,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_b1_b2_b3_scoping_and_dedup_ranges() raises:
    var bimg = _load_cached_base_image()

    # B1: identical member subtrees across Alpha & Beta must resolve to distinct lines.
    var dup_src = String(
        "struct Alpha:\n"
        "    var val: Int\n"
        "\n"
        "struct Beta:\n"
        "    var val: Int\n"
        "    def double(self) -> Int:\n"
        "        return self.val * 2\n"
    )
    var dup_uri = String("file:///dup_b1.mojo")
    var dup_files = List[WorkspaceFileDoc]()
    dup_files.append(
        WorkspaceFileDoc(dup_uri, String("/dup_b1.mojo"), dup_src, True)
    )
    var dup_li = FileLineIndex(dup_src)
    var dup_tree = parse_source(dup_src, PARSE_FULL)
    var dup_int = StringInterner()
    var dup_itree = extract_item_tree_from_tree(
        FileId(UInt32(30)), dup_tree, dup_int
    )
    var dsyms = compute_document_symbols(
        dup_tree, dup_itree, dup_int, dup_src, dup_li
    )
    var beta_val_line: UInt32 = 999
    for ri in range(len(dsyms.roots)):
        var r_idx = dsyms.roots[ri]
        var pname = dsyms.nodes[r_idx].name
        for ci in range(len(dsyms.nodes[r_idx].children)):
            var c_idx = dsyms.nodes[r_idx].children[ci]
            if dsyms.nodes[c_idx].name == "val":
                if pname == "Beta":
                    beta_val_line = dsyms.nodes[
                        c_idx
                    ].selection_range.start.line
                elif pname == "Alpha":
                    assert_equal(
                        dsyms.nodes[c_idx].selection_range.start.line, UInt32(1)
                    )
    assert_equal(
        beta_val_line,
        UInt32(4),
        "Beta.val documentSymbol must point to line 4, not Alpha.val",
    )

    var ren_bv = compute_rename(
        dup_uri,
        dup_src,
        dup_li,
        LspPosition(UInt32(4), UInt32(8)),
        String("beta_val"),
        dup_files,
        bimg,
    )
    assert_true(Bool(ren_bv[0]), ren_bv[1])
    var bv_edits = ren_bv[0].value().edits[0].copy()
    assert_equal(
        len(bv_edits), 2, "only Beta.val decl (line 4) and self.val (line 6)"
    )
    for ei in range(len(bv_edits)):
        var ln = bv_edits[ei].range.start.line
        assert_true(
            ln == UInt32(4) or ln == UInt32(6), "Alpha.val must NOT be renamed"
        )

    # B2 & B3: top-level param, nested def param, and local shadowing top-level `def value()`.
    var sc_src = String(
        "def value() -> Int:\n"
        "    return 0\n"
        "\n"
        "def other(x: Int) -> Int:\n"
        "    return x\n"
        "\n"
        "def test_scopes(x: Int) -> Int:\n"
        "    var value = 1\n"
        "    def inner(x: Int) -> Int:\n"
        "        return x + 5\n"
        "    return x + value + inner(x)\n"
    )
    var sc_uri = String("file:///scope_b2b3.mojo")
    var sc_files = List[WorkspaceFileDoc]()
    sc_files.append(
        WorkspaceFileDoc(sc_uri, String("/scope_b2b3.mojo"), sc_src, True)
    )
    var sc_li = FileLineIndex(sc_src)

    var ren_outer_x = compute_rename(
        sc_uri,
        sc_src,
        sc_li,
        LspPosition(UInt32(6), UInt32(16)),
        String("outer_x"),
        sc_files,
        bimg,
    )
    assert_true(Bool(ren_outer_x[0]), ren_outer_x[1])
    var ox_edits = ren_outer_x[0].value().edits[0].copy()
    assert_equal(
        len(ox_edits),
        3,
        "test_scopes param (line 6) + 2 usages on line 10 only",
    )
    for ei in range(len(ox_edits)):
        var ln = ox_edits[ei].range.start.line
        assert_true(
            ln == UInt32(6) or ln == UInt32(10),
            "other/inner x must NOT be renamed",
        )

    var ren_inner_x = compute_rename(
        sc_uri,
        sc_src,
        sc_li,
        LspPosition(UInt32(8), UInt32(14)),
        String("inner_x"),
        sc_files,
        bimg,
    )
    assert_true(Bool(ren_inner_x[0]), ren_inner_x[1])
    var ix_edits = ren_inner_x[0].value().edits[0].copy()
    assert_equal(
        len(ix_edits), 2, "inner param (line 8) + inner body (line 9) only"
    )
    for ei in range(len(ix_edits)):
        var ln = ix_edits[ei].range.start.line
        assert_true(
            ln == UInt32(8) or ln == UInt32(9), "outer x must NOT be renamed"
        )

    var ren_local_val = compute_rename(
        sc_uri,
        sc_src,
        sc_li,
        LspPosition(UInt32(7), UInt32(8)),
        String("local_v"),
        sc_files,
        bimg,
    )
    assert_true(Bool(ren_local_val[0]), ren_local_val[1])
    var lv_edits = ren_local_val[0].value().edits[0].copy()
    assert_equal(
        len(lv_edits), 2, "local var value (line 7) + usage (line 10) only"
    )
    for ei in range(len(lv_edits)):
        var ln = lv_edits[ei].range.start.line
        assert_true(
            ln == UInt32(7) or ln == UInt32(10),
            "top-level def value() must NOT be renamed",
        )

    # R1 / W2-B1 & NB-1: multi-line top-level defs (incl. comment in param list and
    # trailing-`)` parameter line), multi-line struct methods, multi-line local
    # shadowing top-level `def top_c()`, and top-level `def value()` vs `struct S: var value`.
    var ml_src = String(
        "def top_c() -> Int:\n"
        "    return 99\n"
        "\n"
        "def value() -> Int:\n"
        "    return 0\n"
        "\n"
        "struct S:\n"
        "    var value: Int\n"
        "\n"
        "def ml_a(\n"
        "    x: Int,\n"
        "    y: Int, # (fake: a,\n"
        ") -> Int:\n"
        "    var tmp = x + 1\n"
        "    var top_c = y\n"
        "    return tmp + top_c\n"
        "\n"
        "def ml_b(\n"
        "    x: Int,\n"
        "    elem_e: Int, default_mode: Int) -> Int:\n"
        "    var tmp = x + elem_e\n"
        "    return tmp\n"
        "\n"
        "struct BoxML:\n"
        "    var base: Int\n"
        "    def m1(\n"
        "        self,\n"
        "        x: Int,\n"
        "    ) -> Int:\n"
        "        var tmp = self.base + x\n"
        "        return tmp\n"
        "\n"
        "    def m2(\n"
        "        self,\n"
        "        x: Int,\n"
        "    ) -> Int:\n"
        "        var tmp = self.base - x\n"
        "        return tmp\n"
    )
    var ml_uri = String("file:///multiline_r1.mojo")
    var ml_files = List[WorkspaceFileDoc]()
    ml_files.append(
        WorkspaceFileDoc(ml_uri, String("/multiline_r1.mojo"), ml_src, True)
    )
    var ml_li = FileLineIndex(ml_src)

    # Multi-line top-level `ml_a`: param `x` from body usage (line 13 -> param line 10).
    var refs_mla_x = compute_workspace_references(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(13), UInt32(14)), ml_files
    )
    assert_equal(
        len(refs_mla_x), 2, "ml_a param x refs from body must be lines 10 & 13"
    )
    for ri in range(len(refs_mla_x)):
        var ln = refs_mla_x[ri].range.start.line
        assert_true(
            ln == UInt32(10) or ln == UInt32(13),
            "ml_a param x leaked outside ml_a",
        )
    var ren_mla_x = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(13), UInt32(14)),
        String("x_a"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_mla_x[0]), ren_mla_x[1])
    var mla_x_edits = ren_mla_x[0].value().edits[0].copy()
    assert_equal(
        len(mla_x_edits),
        2,
        "ml_a param x rename from body must hit lines 10 & 13 only",
    )
    for ei in range(len(mla_x_edits)):
        var ln = mla_x_edits[ei].range.start.line
        assert_true(
            ln == UInt32(10) or ln == UInt32(13), "ml_a param x rename leaked"
        )

    # Multi-line top-level `ml_a`: local `var tmp` (isolated from ml_b, m1, m2).
    var refs_mla_tmp = compute_workspace_references(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(13), UInt32(8)), ml_files
    )
    assert_equal(
        len(refs_mla_tmp), 2, "ml_a local tmp refs must be lines 13 & 15 only"
    )
    var ren_mla_tmp = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(13), UInt32(8)),
        String("tmp_a"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_mla_tmp[0]), ren_mla_tmp[1])
    var mla_tmp_edits = ren_mla_tmp[0].value().edits[0].copy()
    assert_equal(
        len(mla_tmp_edits),
        2,
        "ml_a local tmp rename must hit lines 13 & 15 only",
    )
    for ei in range(len(mla_tmp_edits)):
        var ln = mla_tmp_edits[ei].range.start.line
        assert_true(
            ln == UInt32(13) or ln == UInt32(15), "ml_a tmp leaked outside ml_a"
        )

    # Multi-line `ml_b` with trailing `)` on last param line: `elem_e` from body (20 -> 19) and decl (19 -> 20).
    var ren_mlb_elem = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(20), UInt32(18)),
        String("el"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_mlb_elem[0]), ren_mlb_elem[1])
    var mlb_el_edits = ren_mlb_elem[0].value().edits[0].copy()
    assert_equal(
        len(mlb_el_edits),
        2,
        "ml_b elem_e rename from body must hit lines 19 & 20",
    )
    for ei in range(len(mlb_el_edits)):
        var ln = mlb_el_edits[ei].range.start.line
        assert_true(
            ln == UInt32(19) or ln == UInt32(20),
            "ml_b elem_e rename wrong lines",
        )
    var ren_mlb_elem_decl = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(19), UInt32(4)),
        String("el2"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_mlb_elem_decl[0]), ren_mlb_elem_decl[1])
    var mlb_eld_edits = ren_mlb_elem_decl[0].value().edits[0].copy()
    assert_equal(
        len(mlb_eld_edits),
        2,
        "ml_b elem_e rename from trailing-`)` line must hit 19 & 20",
    )

    # Multi-line `struct BoxML` method `m1`: param `x` (29 -> 27) and local `var tmp` (29, 30).
    var refs_m1_x = compute_workspace_references(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(29), UInt32(30)), ml_files
    )
    assert_equal(
        len(refs_m1_x), 2, "BoxML.m1 param x refs must be lines 27 & 29 only"
    )
    var ren_m1_x = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(29), UInt32(30)),
        String("xm1"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_m1_x[0]), ren_m1_x[1])
    var m1_x_edits = ren_m1_x[0].value().edits[0].copy()
    assert_equal(
        len(m1_x_edits),
        2,
        "BoxML.m1 param x rename must hit lines 27 & 29 only",
    )
    for ei in range(len(m1_x_edits)):
        var ln = m1_x_edits[ei].range.start.line
        assert_true(
            ln == UInt32(27) or ln == UInt32(29), "BoxML.m1 param x leaked"
        )

    var ren_m1_tmp = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(29), UInt32(12)),
        String("tm1"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_m1_tmp[0]), ren_m1_tmp[1])
    var m1_tmp_edits = ren_m1_tmp[0].value().edits[0].copy()
    assert_equal(
        len(m1_tmp_edits),
        2,
        "BoxML.m1 local tmp rename must hit lines 29 & 30 only",
    )
    for ei in range(len(m1_tmp_edits)):
        var ln = m1_tmp_edits[ei].range.start.line
        assert_true(ln == UInt32(29) or ln == UInt32(30), "BoxML.m1 tmp leaked")

    # Multi-line `def` local `var top_c` shadowing top-level `def top_c()`.
    var ren_ml_topc = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(14), UInt32(8)),
        String("local_tc"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_ml_topc[0]), ren_ml_topc[1])
    var ml_tc_edits = ren_ml_topc[0].value().edits[0].copy()
    assert_equal(
        len(ml_tc_edits),
        2,
        "multi-line local top_c must hit lines 14 & 15 only",
    )
    for ei in range(len(ml_tc_edits)):
        var ln = ml_tc_edits[ei].range.start.line
        assert_true(
            ln == UInt32(14) or ln == UInt32(15),
            "top-level def top_c() must NOT be renamed",
        )

    # NB-1: renaming top-level `def value()` must NOT touch `struct S: var value: Int`.
    var ren_top_val = compute_rename(
        ml_uri,
        ml_src,
        ml_li,
        LspPosition(UInt32(3), UInt32(4)),
        String("top_value"),
        ml_files,
        bimg,
    )
    assert_true(Bool(ren_top_val[0]), ren_top_val[1])
    var tv_edits = ren_top_val[0].value().edits[0].copy()
    assert_equal(
        len(tv_edits), 1, "top-level def value() must NOT rename struct S.value"
    )
    assert_equal(tv_edits[0].range.start.line, UInt32(3))

    # W3-B1: multi-line `) -> Tuple[\n...\n]:` return type must not terminate upward
    # header scan at col-0 `) -> Tuple[` or leak local `var toks` to another file.
    var ml_tup_src = String(
        "def ml_tup(\n"
        "    p_ml: Int,\n"
        ") -> Tuple[\n"
        "    Int,\n"
        "    Int,\n"
        "]:\n"
        "    var toks = p_ml + 1\n"
        "    return (toks, p_ml)\n"
    )
    var ml_tup_other = String(
        "def other_toks() -> Int:\n    var toks = 7\n    return toks\n"
    )
    var ml_tup_uri = String("file:///ml_tup.mojo")
    var ml_tup_other_uri = String("file:///ml_tup_other.mojo")
    var ml_tup_files = List[WorkspaceFileDoc]()
    ml_tup_files.append(
        WorkspaceFileDoc(ml_tup_uri, String("/ml_tup.mojo"), ml_tup_src, True)
    )
    ml_tup_files.append(
        WorkspaceFileDoc(
            ml_tup_other_uri, String("/ml_tup_other.mojo"), ml_tup_other, True
        )
    )
    var ml_tup_li = FileLineIndex(ml_tup_src)

    var ren_tup_toks = compute_rename(
        ml_tup_uri,
        ml_tup_src,
        ml_tup_li,
        LspPosition(UInt32(6), UInt32(8)),
        String("toks_local"),
        ml_tup_files,
        bimg,
    )
    assert_true(Bool(ren_tup_toks[0]), ren_tup_toks[1])
    assert_equal(
        len(ren_tup_toks[0].value().uris),
        1,
        "ml_tup local toks must not leak into ml_tup_other.mojo",
    )
    assert_equal(ren_tup_toks[0].value().uris[0], ml_tup_uri)
    var tup_toks_edits = ren_tup_toks[0].value().edits[0].copy()
    assert_equal(
        len(tup_toks_edits), 2, "ml_tup local toks must hit lines 6 & 7 only"
    )
    var saw_t6 = False
    var saw_t7 = False
    for ei in range(len(tup_toks_edits)):
        var ln = tup_toks_edits[ei].range.start.line
        if ln == UInt32(6):
            saw_t6 = True
        elif ln == UInt32(7):
            saw_t7 = True
        else:
            assert_true(False, "ml_tup toks wrong lines")
    assert_true(
        saw_t6 and saw_t7, "ml_tup toks must cover distinct lines 6 and 7"
    )

    var ren_tup_p = compute_rename(
        ml_tup_uri,
        ml_tup_src,
        ml_tup_li,
        LspPosition(UInt32(7), UInt32(18)),
        String("p_renamed"),
        ml_tup_files,
        bimg,
    )
    assert_true(Bool(ren_tup_p[0]), ren_tup_p[1])
    assert_equal(len(ren_tup_p[0].value().uris), 1)
    var tup_p_edits = ren_tup_p[0].value().edits[0].copy()
    assert_equal(
        len(tup_p_edits), 3, "ml_tup param p_ml must hit lines 1, 6 & 7"
    )
    var saw_p1 = False
    var saw_p6 = False
    var saw_p7 = False
    for ei in range(len(tup_p_edits)):
        var ln = tup_p_edits[ei].range.start.line
        if ln == UInt32(1):
            saw_p1 = True
        elif ln == UInt32(6):
            saw_p6 = True
        elif ln == UInt32(7):
            saw_p7 = True
        else:
            assert_true(False, "ml_tup p_ml wrong lines")
    assert_true(
        saw_p1 and saw_p6 and saw_p7,
        "ml_tup p_ml must cover distinct lines 1, 6, and 7",
    )

    # F2: col-0 `](` closing a multi-line generic parameter list before `) -> Tuple[...]:`
    # must stay scoped to `f_param` and must not leak local `var toks` to another file.
    var f_param_src = String(
        "def f_param[\n"
        "    T: Copyable,\n"
        "](\n"
        "    x: Int,\n"
        ") -> Tuple[\n"
        "    Int,\n"
        "    Int,\n"
        "]:\n"
        "    var toks = x + 1\n"
        "    return (toks, x)\n"
    )
    var f_param_uri = String("file:///f_param.mojo")
    var f_param_files = List[WorkspaceFileDoc]()
    f_param_files.append(
        WorkspaceFileDoc(
            f_param_uri, String("/f_param.mojo"), f_param_src, True
        )
    )
    f_param_files.append(
        WorkspaceFileDoc(
            ml_tup_other_uri, String("/ml_tup_other.mojo"), ml_tup_other, True
        )
    )
    var f_param_li = FileLineIndex(f_param_src)
    var ren_fp_toks = compute_rename(
        f_param_uri,
        f_param_src,
        f_param_li,
        LspPosition(UInt32(8), UInt32(8)),
        String("fp_toks"),
        f_param_files,
        bimg,
    )
    assert_true(Bool(ren_fp_toks[0]), ren_fp_toks[1])
    assert_equal(
        len(ren_fp_toks[0].value().uris),
        1,
        "f_param local toks must not leak into ml_tup_other.mojo",
    )
    assert_equal(ren_fp_toks[0].value().uris[0], f_param_uri)
    var fp_toks_edits = ren_fp_toks[0].value().edits[0].copy()
    assert_equal(
        len(fp_toks_edits), 2, "f_param local toks must hit lines 8 & 9 only"
    )
    var saw_fp8 = False
    var saw_fp9 = False
    for ei in range(len(fp_toks_edits)):
        var ln = fp_toks_edits[ei].range.start.line
        if ln == UInt32(8):
            saw_fp8 = True
        elif ln == UInt32(9):
            saw_fp9 = True
        else:
            assert_true(False, "f_param toks wrong lines")
    assert_true(
        saw_fp8 and saw_fp9, "f_param toks must cover distinct lines 8 and 9"
    )

    var ren_fp_x = compute_rename(
        f_param_uri,
        f_param_src,
        f_param_li,
        LspPosition(UInt32(9), UInt32(18)),
        String("x_renamed"),
        f_param_files,
        bimg,
    )
    assert_true(Bool(ren_fp_x[0]), ren_fp_x[1])
    assert_equal(len(ren_fp_x[0].value().uris), 1)
    assert_equal(ren_fp_x[0].value().uris[0], f_param_uri)
    var fp_x_edits = ren_fp_x[0].value().edits[0].copy()
    assert_equal(len(fp_x_edits), 3, "f_param param x must hit lines 3, 8 & 9")
    var saw_x3 = False
    var saw_x8 = False
    var saw_x9 = False
    for ei in range(len(fp_x_edits)):
        var ln = fp_x_edits[ei].range.start.line
        if ln == UInt32(3):
            saw_x3 = True
        elif ln == UInt32(8):
            saw_x8 = True
        elif ln == UInt32(9):
            saw_x9 = True
        else:
            assert_true(False, "f_param x wrong lines")
    assert_true(
        saw_x3 and saw_x8 and saw_x9,
        "f_param x must cover distinct lines 3, 8, and 9",
    )

    var ren_fp_x_hdr = compute_rename(
        f_param_uri,
        f_param_src,
        f_param_li,
        LspPosition(UInt32(3), UInt32(4)),
        String("x_hdr_renamed"),
        f_param_files,
        bimg,
    )
    assert_true(Bool(ren_fp_x_hdr[0]), ren_fp_x_hdr[1])
    assert_equal(len(ren_fp_x_hdr[0].value().uris), 1)
    assert_equal(ren_fp_x_hdr[0].value().uris[0], f_param_uri)
    var fp_xh_edits = ren_fp_x_hdr[0].value().edits[0].copy()
    assert_equal(
        len(fp_xh_edits), 3, "f_param header param x must hit lines 3, 8 & 9"
    )
    var saw_xh3 = False
    var saw_xh8 = False
    var saw_xh9 = False
    for ei in range(len(fp_xh_edits)):
        var ln = fp_xh_edits[ei].range.start.line
        if ln == UInt32(3):
            saw_xh3 = True
        elif ln == UInt32(8):
            saw_xh8 = True
        elif ln == UInt32(9):
            saw_xh9 = True
        else:
            assert_true(False, "f_param header x wrong lines")
    assert_true(
        saw_xh3 and saw_xh8 and saw_xh9,
        "f_param header x must cover distinct lines 3, 8, and 9",
    )


def test_ws3a_lsp_protocol_lifecycle_and_resolve() raises:
    var bimg = _load_cached_base_image()

    # 1. --extended-capabilities CLI flag advertises typeDefinitionProvider and workspaceSymbolProvider.
    var cli_args = List[String]()
    cli_args.append(String("--extended-capabilities"))
    var parsed_cli = parse_lsp_v4_cli_args(cli_args)
    assert_true(parsed_cli.ok, parsed_cli.error_message)
    assert_true(parsed_cli.config.extended_capabilities)
    var ext_cfg = parsed_cli.config.copy()
    ext_cfg.disable_prebuilt_packages = True
    var srv_ext = LspServerV4(ext_cfg^, bimg)
    var ext_init = srv_ext.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    assert_equal(len(ext_init), 1)
    assert_true('"typeDefinitionProvider":true' in ext_init[0], ext_init[0])
    assert_true('"workspaceSymbolProvider":true' in ext_init[0], ext_init[0])
    _ = srv_ext.handle_message(
        String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}')
    )
    _ = srv_ext.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))

    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )

    # 2. notebookDocument/* notifications produce zero error responses.
    assert_equal(
        len(
            srv.handle_message(
                String(
                    '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{}}'
                )
            )
        ),
        0,
    )
    assert_equal(
        len(
            srv.handle_message(
                String(
                    '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{}}'
                )
            )
        ),
        0,
    )
    assert_equal(
        len(
            srv.handle_message(
                String(
                    '{"jsonrpc":"2.0","method":"notebookDocument/didSave","params":{}}'
                )
            )
        ),
        0,
    )
    assert_equal(
        len(
            srv.handle_message(
                String(
                    '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{}}'
                )
            )
        ),
        0,
    )

    # 3. Percent-encoded URI resolution across hover, didSave, completion, and didClose.
    var enc_uri = String("file:///my%20dir/a%20b.mojo")
    var dec_uri = String("file:///my dir/a b.mojo")
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            enc_uri,
            (
                '","languageId":"mojo","version":5,'
                '"text":"def greet_user() -> Int:\\n    return 42\\n"}}}'
            ),
        )
    )
    var hov = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{'
                '"textDocument":{"uri":"'
            ),
            dec_uri,
            '"},"position":{"line":0,"character":5}}}',
        )
    )
    assert_equal(len(hov), 1)
    assert_true("greet_user" in hov[0], hov[0])

    # 4. didSave preserves snapshot version and does not wipe comp_cache when text is None.
    srv.comp_cache._imported_order.append(String("sentinel_entry"))
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didSave","params":{'
                '"textDocument":{"uri":"'
            ),
            dec_uri,
            '"}}}',
        )
    )
    var snap_no_text = srv.scheduler.latest_snapshot(enc_uri)
    assert_true(
        Bool(snap_no_text), "expected snapshot after didSave without text"
    )
    assert_equal(snap_no_text.value().get().version, Int64(5))
    assert_equal(
        len(srv.comp_cache._imported_order),
        1,
        "didSave without text must not wipe comp_cache",
    )

    # didSave with text still preserves version 5 and invalidates imported cache.
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didSave","params":{'
                '"textDocument":{"uri":"'
            ),
            dec_uri,
            '"},"text":"def greet_user() -> Int:\\n    return 7\\n"}}',
        )
    )
    var snap_with_text = srv.scheduler.latest_snapshot(enc_uri)
    assert_true(
        Bool(snap_with_text), "expected snapshot after didSave with text"
    )
    assert_equal(snap_with_text.value().get().version, Int64(5))
    assert_equal(
        len(srv.comp_cache._imported_order),
        0,
        "didSave with text should clear imported cache",
    )

    # 5. didClose clears last_completion_uri for matching URI (including decoded variant).
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{'
                '"textDocument":{"uri":"'
            ),
            dec_uri,
            '"},"position":{"line":1,"character":11}}}',
        )
    )
    assert_equal(srv.last_completion_uri, enc_uri)
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{'
                '"textDocument":{"uri":"'
            ),
            dec_uri,
            '"}}}',
        )
    )
    assert_equal(srv.last_completion_uri, String(""))
    assert_false(enc_uri in srv.docs)

    # 6. Cross-file completionItem/resolve resolves file A item even after completing in file B.
    var uri_a = String("file:///file_a.mojo")
    var uri_b = String("file:///file_b.mojo")
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            uri_a,
            (
                '","languageId":"mojo","version":1,"text":"def alpha_fn() ->'
                ' Int:\\n    \\"\\"\\"Doc from file A.\\"\\"\\"\\n    return'
                " 1\\ndef call_a() -> Int:\\n    var v = alpha_fn()\\n   "
                ' return v\\n"}}}'
            ),
        )
    )
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            uri_b,
            (
                '","languageId":"mojo","version":1,"text":"def beta_fn() ->'
                ' String:\\n    \\"\\"\\"Doc from file B.\\"\\"\\"\\n    return'
                ' \\"b\\"\\ndef call_b() -> String:\\n    var w = beta_fn()\\n '
                '   return w\\n"}}}'
            ),
        )
    )
    var comp_a = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{'
                '"textDocument":{"uri":"'
            ),
            uri_a,
            '"},"position":{"line":4,"character":17}}}',
        )
    )
    assert_equal(len(comp_a), 1)
    var doc_a = _unwrap_ok_eager(parse_lsp_json_eager(comp_a[0]))
    var res_node_a = doc_a.root().get("result").value()
    var items_a = json_get_array(res_node_a, "items").value().as_array().value()
    var alpha_json = String("")
    for node in items_a:
        if json_get_str(node, "label").or_else(String("")) == "alpha_fn":
            alpha_json = serialize_json_view(node)
            break
    assert_true(alpha_json.byte_length() > 0, "expected alpha_fn item JSON")
    assert_true('"uri":"file:///file_a.mojo"' in alpha_json, alpha_json)
    assert_true('"ver":1' in alpha_json, alpha_json)

    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":5,"method":"textDocument/completion","params":{'
                '"textDocument":{"uri":"'
            ),
            uri_b,
            '"},"position":{"line":4,"character":16}}}',
        )
    )
    assert_equal(srv.last_completion_uri, uri_b)

    var res_a = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"completionItem/resolve","params":',
            alpha_json,
            "}",
        )
    )
    assert_equal(len(res_a), 1)
    assert_true("def alpha_fn" in res_a[0], res_a[0])
    assert_true("Doc from file A" in res_a[0], res_a[0])
    assert_false("Doc from file B" in res_a[0], res_a[0])

    # Stale version mismatch must not resolve against edited document.
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":{'
                '"textDocument":{"uri":"'
            ),
            uri_a,
            (
                '","version":2},"contentChanges":[{"text":"def alpha_fn() ->'
                ' Int:\\n    \\"\\"\\"Doc from file A v2.\\"\\"\\"\\n    return'
                ' 2\\n"}]}}'
            ),
        )
    )
    var res_stale = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"completionItem/resolve","params":',
            alpha_json,
            "}",
        )
    )
    assert_equal(len(res_stale), 1)
    assert_false("def alpha_fn" in res_stale[0], res_stale[0])
    assert_false("Doc from file A" in res_stale[0], res_stale[0])

    # Closed source file must not fall back to last_completion_uri (file B).
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{'
                '"textDocument":{"uri":"'
            ),
            uri_a,
            '"}}}',
        )
    )
    var res_closed = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"completionItem/resolve","params":',
            alpha_json,
            "}",
        )
    )
    assert_equal(len(res_closed), 1)
    assert_false("Doc from file B" in res_closed[0], res_closed[0])
    assert_false("def alpha_fn" in res_closed[0], res_closed[0])

    # 7. Sync-mode didChange updates overlay before running diagnostics.
    var sync_uri = String("file:///sync_edit.mojo")
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            sync_uri,
            (
                '","languageId":"mojo","version":1,'
                '"text":"def ok_fn() -> Int:\\n    return 1\\n"}}}'
            ),
        )
    )
    var sync_chg = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":{'
                '"textDocument":{"uri":"'
            ),
            sync_uri,
            (
                '","version":2},"contentChanges":[{"text":"def ok_fn() ->'
                ' Int:\\n    if True\\n        return 1\\n"}]}}'
            ),
        )
    )
    assert_true(len(sync_chg) >= 1, "expected diagnostics after sync didChange")
    assert_true('"diagnostics":[{' in sync_chg[0], sync_chg[0])
    var sync_fid = srv.docs[sync_uri].file_id
    var sync_ft = srv.rctx.state.vfs.read(sync_fid)
    assert_true(Bool(sync_ft))
    assert_true("if True" in sync_ft.value().get().text())

    # 8. prepareRename rejects stdlib member access even with same-named top-level symbol.
    var pr_src = String(
        "def byte_length() -> Int:\n"
        "    return 0\n"
        "\n"
        "struct Point:\n"
        "    var x: Int\n"
        "\n"
        "def x() -> Int:\n"
        "    return 0\n"
        "\n"
        "def use_vals(s: String, p: Point) -> Int:\n"
        "    _ = p.x\n"
        "    return s.byte_length()\n"
    )
    var pr_li = FileLineIndex(pr_src)
    var pr_tree = parse_source(pr_src, PARSE_FULL)
    var pr_int = StringInterner()
    var pr_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), pr_tree, pr_int
    )
    var pr_top = prepare_rename(
        pr_src,
        pr_li,
        LspPosition(UInt32(0), UInt32(6)),
        pr_tree,
        pr_itree,
        pr_int,
        bimg,
    )
    assert_true(Bool(pr_top), "top-level byte_length decl should be renameable")
    var pr_local_mem = prepare_rename(
        pr_src,
        pr_li,
        LspPosition(UInt32(10), UInt32(10)),
        pr_tree,
        pr_itree,
        pr_int,
        bimg,
    )
    assert_true(
        Bool(pr_local_mem), "local struct member p.x should be renameable"
    )
    if bimg:
        var pr_stdlib_mem = prepare_rename(
            pr_src,
            pr_li,
            LspPosition(UInt32(11), UInt32(15)),
            pr_tree,
            pr_itree,
            pr_int,
            bimg,
        )
        assert_false(
            Bool(pr_stdlib_mem),
            (
                "stdlib member s.byte_length must not be renameable despite"
                " top-level def byte_length"
            ),
        )

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":9,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_equal(srv.exit_code, 0)


def test_ws3_b1_member_rename_and_uri_edge_cases() raises:
    var bimg = _load_cached_base_image()
    var cfg = LspV4CliConfig()
    if not bimg:
        cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )

    # 1. B1: non-identifier receiver dot-member accesses must NEVER fall through
    # to bare top-level/local symbols in prepareRename or rename.
    var b1_src = String(
        "def copy() -> Int:\n"
        "    return 1\n"
        "def byte_length() -> Int:\n"
        "    return 2\n"
        "def get_str() -> String:\n"
        "    return 'hi'\n"
        "struct MyType:\n"
        "    var foo: Int\n"
        "    def copy(self) -> Int:\n"
        "        return self.foo\n"
        "def test_all(mt: MyType, arr: List[String], x: String) -> Int:\n"
        "    var a = String('hi').copy()\n"
        "    var b = String('hi').byte_length()\n"
        "    var c = get_str().copy()\n"
        "    var d = arr[0].copy()\n"
        "    var e = (x).copy()\n"
        "    var f = mt.copy()\n"
        "    var g = mt.foo\n"
        "    var m = (\n"
        "        get_str().\n"
        "        copy()\n"
        "    )\n"
        "    # comment ending with dot.\n"
        "    var h = copy()\n"
        "    var i = byte_length()\n"
        "    return a + b + c + d + e + f + g + m + h + i\n"
    )
    var b1_li = FileLineIndex(b1_src)
    var b1_tree = parse_source(b1_src, PARSE_FULL)
    var b1_int = StringInterner()
    var b1_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), b1_tree, b1_int
    )
    var b1_uri = String("file:///b1_member_rename.mojo")
    var b1_files = List[WorkspaceFileDoc]()
    b1_files.append(
        WorkspaceFileDoc(b1_uri, String("/b1_member_rename.mojo"), b1_src, True)
    )

    var rejected_positions = List[LspPosition]()
    rejected_positions.append(
        LspPosition(UInt32(11), UInt32(27))
    )  # String('hi').copy()
    rejected_positions.append(
        LspPosition(UInt32(12), UInt32(28))
    )  # String('hi').byte_length()
    rejected_positions.append(
        LspPosition(UInt32(13), UInt32(24))
    )  # get_str().copy()
    rejected_positions.append(
        LspPosition(UInt32(14), UInt32(21))
    )  # arr[0].copy()
    rejected_positions.append(LspPosition(UInt32(15), UInt32(18)))  # (x).copy()
    rejected_positions.append(
        LspPosition(UInt32(20), UInt32(10))
    )  # get_str().\n copy()
    for pi in range(len(rejected_positions)):
        var pos = rejected_positions[pi]
        var pr_with_img = prepare_rename(
            b1_src, b1_li, pos, b1_tree, b1_itree, b1_int, bimg
        )
        assert_false(
            Bool(pr_with_img),
            String(
                "prepare_rename (bimg) must reject non-ident receiver at idx ",
                pi,
            ),
        )
        var pr_no_img = prepare_rename(
            b1_src, b1_li, pos, b1_tree, b1_itree, b1_int, None
        )
        assert_false(
            Bool(pr_no_img),
            String(
                (
                    "prepare_rename (no bimg) must reject non-ident receiver at"
                    " idx "
                ),
                pi,
            ),
        )
        var rn_with_img = compute_rename(
            b1_uri, b1_src, b1_li, pos, String("my_renamed"), b1_files, bimg
        )
        assert_false(
            Bool(rn_with_img[0]),
            String(
                "compute_rename (bimg) must reject non-ident receiver at idx ",
                pi,
            ),
        )
        var rn_no_img = compute_rename(
            b1_uri, b1_src, b1_li, pos, String("my_renamed"), b1_files, None
        )
        assert_false(
            Bool(rn_no_img[0]),
            String(
                (
                    "compute_rename (no bimg) must reject non-ident receiver at"
                    " idx "
                ),
                pi,
            ),
        )

    # Ident-receiver member accesses and bare calls after comment-ending-with-dot still work.
    assert_true(
        Bool(
            prepare_rename(
                b1_src,
                b1_li,
                LspPosition(UInt32(9), UInt32(21)),
                b1_tree,
                b1_itree,
                b1_int,
                bimg,
            )
        ),
        "self.foo must remain renameable",
    )
    assert_true(
        Bool(
            prepare_rename(
                b1_src,
                b1_li,
                LspPosition(UInt32(16), UInt32(17)),
                b1_tree,
                b1_itree,
                b1_int,
                bimg,
            )
        ),
        "local_var mt.copy() must remain renameable",
    )
    assert_true(
        Bool(
            prepare_rename(
                b1_src,
                b1_li,
                LspPosition(UInt32(17), UInt32(16)),
                b1_tree,
                b1_itree,
                b1_int,
                bimg,
            )
        ),
        "local_var mt.foo must remain renameable",
    )
    assert_true(
        Bool(
            prepare_rename(
                b1_src,
                b1_li,
                LspPosition(UInt32(23), UInt32(14)),
                b1_tree,
                b1_itree,
                b1_int,
                bimg,
            )
        ),
        "bare copy() after comment ending with dot must remain renameable",
    )

    # Also verify via LSP server dispatch.
    var b1_esc = b1_src.replace("\n", "\\n")
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            b1_uri,
            '","languageId":"mojo","version":1,"text":"',
            b1_esc,
            '"}}}',
        )
    )
    var srv_pr = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":2,"method":"textDocument/prepareRename","params":{'
                '"textDocument":{"uri":"'
            ),
            b1_uri,
            '"},"position":{"line":11,"character":27}}}',
        )
    )
    assert_equal(len(srv_pr), 1)
    assert_true('"result":null' in srv_pr[0], srv_pr[0])
    var srv_rn = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":3,"method":"textDocument/rename","params":{'
                '"textDocument":{"uri":"'
            ),
            b1_uri,
            '"},"position":{"line":11,"character":27},"newName":"my_copy"}}',
        )
    )
    assert_equal(len(srv_rn), 1)
    assert_true('"error":' in srv_rn[0], srv_rn[0])
    assert_false("my_copy" in srv_rn[0], srv_rn[0])

    # 2. Non-blocking #1: completionItem/resolve with explicit empty or non-string "uri"
    # must NOT fall back to last_completion_uri (file B).
    var uri_b = String("file:///nb1_file_b.mojo")
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            uri_b,
            (
                '","languageId":"mojo","version":1,"text":"def shared_sym() ->'
                ' Int:\\n    \\"\\"\\"BETA DOC.\\"\\"\\"\\n    return 1\\ndef'
                ' use_b() -> Int:\\n    return shared_sym()\\n"}}}'
            ),
        )
    )
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{'
                '"textDocument":{"uri":"'
            ),
            uri_b,
            '"},"position":{"line":4,"character":15}}}',
        )
    )
    assert_equal(srv.last_completion_uri, uri_b)
    var res_empty_uri = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"completionItem/resolve","params":{'
            '"label":"shared_sym","data":{"src":"cst","item":0,"name":"shared_sym","uri":""}}}'
        )
    )
    assert_equal(len(res_empty_uri), 1)
    assert_false("BETA DOC" in res_empty_uri[0], res_empty_uri[0])
    assert_false("def shared_sym" in res_empty_uri[0], res_empty_uri[0])

    var res_int_uri = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"completionItem/resolve","params":{'
            '"label":"shared_sym","data":{"src":"cst","item":0,"name":"shared_sym","uri":123}}}'
        )
    )
    assert_equal(len(res_int_uri), 1)
    assert_false("BETA DOC" in res_int_uri[0], res_int_uri[0])
    assert_false("def shared_sym" in res_int_uri[0], res_int_uri[0])

    var res_null_uri = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"completionItem/resolve","params":{'
            '"label":"shared_sym","data":{"src":"cst","item":0,"name":"shared_sym","uri":null}}}'
        )
    )
    assert_equal(len(res_null_uri), 1)
    assert_false("BETA DOC" in res_null_uri[0], res_null_uri[0])
    assert_false("def shared_sym" in res_null_uri[0], res_null_uri[0])

    # Legacy item with "uri" key completely absent still falls back to last_completion_uri.
    var res_no_uri = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"completionItem/resolve","params":{'
            '"label":"shared_sym","data":{"src":"cst","item":0,"name":"shared_sym"}}}'
        )
    )
    assert_equal(len(res_no_uri), 1)
    assert_true("BETA DOC" in res_no_uri[0], res_no_uri[0])

    # 3. Non-blocking #2: workspace/diagnostic previousResultIds matches %2D vs %2d.
    var pct_upper = String("file:///my%20dir/hello%2Dworld.mojo")
    var pct_lower = String("file:///my%20dir/hello%2dworld.mojo")
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
                '{"uri":"'
            ),
            pct_upper,
            (
                '","languageId":"mojo","version":1,'
                '"text":"def ok_pct() -> Int:\\n    return 1\\n"}}}'
            ),
        )
    )
    var wd_first = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":9,"method":"workspace/diagnostic",'
            '"params":{"previousResultIds":[]}}'
        )
    )
    assert_equal(len(wd_first), 1)
    var wd_doc = _unwrap_ok_eager(parse_lsp_json_eager(wd_first[0]), wd_first[0])
    var wd_res = wd_doc.root().get("result").value()
    var wd_items = json_get_array(wd_res, "items").value().as_array().value()
    var pct_rid = String("")
    for witem in wd_items:
        if json_get_str(witem, "uri").or_else(String("")) == pct_upper:
            pct_rid = json_get_str(witem, "resultId").or_else(String(""))
            break
    assert_true(pct_rid.byte_length() > 0, wd_first[0])

    var wd_second = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":10,"method":"workspace/diagnostic","params":{'
                '"previousResultIds":[{"uri":"'
            ),
            pct_lower,
            '","value":"',
            pct_rid,
            '"}]}}',
        )
    )
    assert_equal(len(wd_second), 1)
    var wd2_doc = _unwrap_ok_eager(parse_lsp_json_eager(wd_second[0]), wd_second[0])
    var wd2_res = wd2_doc.root().get("result").value()
    var wd2_items = json_get_array(wd2_res, "items").value().as_array().value()
    var pct_kind = String("")
    for witem in wd2_items:
        if json_get_str(witem, "uri").or_else(String("")) == pct_upper:
            pct_kind = json_get_str(witem, "kind").or_else(String(""))
            break
    assert_equal(pct_kind, String("unchanged"), wd_second[0])

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":11,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_equal(srv.exit_code, 0)


def test_ws3_b1_lexer_dot_regressions() raises:
    var bimg = _load_cached_base_image()

    # B1-R1 + B1-R2 + triple-quote + NB-R3 fixture.
    var lex_src = String(
        "def copy() -> Int:\n"  # 0
        "    return 1\n"  # 1
        "def get_str() -> String:\n"  # 2
        "    return 'hi'\n"  # 3
        "struct MyType:\n"  # 4
        "    def copy(self) -> Int:\n"  # 5
        "        return 1\n"  # 6
        "def check(mt: MyType, a1: String, arr: List[String]):\n"  # 7
        "    _ = get_str().  copy()\n"  # 8
        "    _ = get_str().\n"  # 9
        "        copy()\n"  # 10
        "    _ = mt.  copy()\n"  # 11
        "    _ = mt.\n"  # 12
        "        copy()\n"  # 13
        "    _ = get_str().\\\n"  # 14
        "        copy()\n"  # 15
        "    _ = (get_str().  # comment\n"  # 16
        "        copy())\n"  # 17
        "    _ = (get_str().\n"  # 18
        "        # comment\n"  # 19
        "        copy())\n"  # 20
        '    _ = ("""a\n'  # 21
        'b""".\n'  # 22
        "        copy())\n"  # 23
        "    _ = ('''a\n"  # 24
        "b'''.\n"  # 25
        "        copy())\n"  # 26
        '    _ = ("""a\n'  # 27
        'line # x""" + "y".\n'  # 28
        "        copy())\n"  # 29
        "    _ = a1.\n"  # 30
        "        copy()\n"  # 31
        "    _ = arr[0].\n"  # 32
        "        copy()\n"  # 33
        "    _ = String('hi').copy()\n"  # 34
        "    _ = copy()\n"  # 35
    )
    var li = FileLineIndex(lex_src)
    var tree = parse_source(lex_src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var uri = String("file:///ws3_lex_dot.mojo")
    var files = List[WorkspaceFileDoc]()
    files.append(
        WorkspaceFileDoc(uri, String("/ws3_lex_dot.mojo"), lex_src, True)
    )

    # B1-R1: renaming bare `def copy()` must ONLY edit lines 0 and 35.
    var rn_bare = compute_rename(
        uri,
        lex_src,
        li,
        LspPosition(UInt32(0), UInt32(5)),
        String("my_copy"),
        files,
        bimg,
    )
    assert_true(Bool(rn_bare[0]), rn_bare[1])
    var bare_wedit = rn_bare[0].value().copy()
    assert_equal(len(bare_wedit.uris), 1)
    assert_equal(
        len(bare_wedit.edits[0]),
        2,
        (
            "B1-R1: renaming bare def copy() must only touch def copy() (L0)"
            " and bare copy() (L35)"
        ),
    )
    var saw_l0 = False
    var saw_l35 = False
    for ei in range(len(bare_wedit.edits[0])):
        var ln = bare_wedit.edits[0][ei].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(35),
            String("B1-R1: unexpected edit on member access line ", ln),
        )
        if ln == UInt32(0):
            saw_l0 = True
        if ln == UInt32(35):
            saw_l35 = True
    assert_true(saw_l0 and saw_l35, "expected edits on L0 and L35")

    # B1-R1 (CRLF): renaming bare `def copy()` must not touch `s.\r\n        copy()`.
    var crlf_src = String(
        "def copy() -> Int:\r\n"
        "    return 1\r\n"
        "def f(s: String):\r\n"
        "    _ = s.\r\n"
        "        copy()\r\n"
        "    _ = copy()\r\n"
    )
    var crlf_li = FileLineIndex(crlf_src)
    var crlf_uri = String("file:///ws3_lex_crlf.mojo")
    var crlf_files = List[WorkspaceFileDoc]()
    crlf_files.append(
        WorkspaceFileDoc(crlf_uri, String("/ws3_lex_crlf.mojo"), crlf_src, True)
    )
    var rn_crlf = compute_rename(
        crlf_uri,
        crlf_src,
        crlf_li,
        LspPosition(UInt32(0), UInt32(5)),
        String("my_copy"),
        crlf_files,
        bimg,
    )
    assert_true(Bool(rn_crlf[0]), rn_crlf[1])
    var crlf_edits = rn_crlf[0].value().edits[0].copy()
    assert_equal(
        len(crlf_edits), 2, "B1-R1 CRLF: only L0 and L5 may be renamed"
    )
    for ei in range(len(crlf_edits)):
        assert_true(
            crlf_edits[ei].range.start.line == UInt32(0)
            or crlf_edits[ei].range.start.line == UInt32(5),
            String(
                "B1-R1 CRLF: unexpected line ", crlf_edits[ei].range.start.line
            ),
        )

    # B1-R2 + triple-quote + a1./arr[0].: prepareRename and rename must all reject.
    var bad_member_positions = List[LspPosition]()
    bad_member_positions.append(
        LspPosition(UInt32(8), UInt32(21))
    )  # get_str().  copy()
    bad_member_positions.append(
        LspPosition(UInt32(10), UInt32(9))
    )  # get_str().\n copy()
    bad_member_positions.append(
        LspPosition(UInt32(11), UInt32(14))
    )  # mt.  copy()
    bad_member_positions.append(
        LspPosition(UInt32(13), UInt32(9))
    )  # mt.\n copy()
    bad_member_positions.append(
        LspPosition(UInt32(15), UInt32(9))
    )  # get_str().\\\n copy()
    bad_member_positions.append(
        LspPosition(UInt32(17), UInt32(9))
    )  # (get_str(). # comment\n copy())
    bad_member_positions.append(
        LspPosition(UInt32(20), UInt32(9))
    )  # (get_str().\n # comment\n copy())
    bad_member_positions.append(
        LspPosition(UInt32(23), UInt32(9))
    )  # ("""a\nb""".\n copy())
    bad_member_positions.append(
        LspPosition(UInt32(26), UInt32(9))
    )  # ('''a\nb'''.\n copy())
    bad_member_positions.append(
        LspPosition(UInt32(29), UInt32(9))
    )  # ("""a\nline # x""" + "y".\n copy())
    bad_member_positions.append(
        LspPosition(UInt32(31), UInt32(9))
    )  # a1.\n copy()
    bad_member_positions.append(
        LspPosition(UInt32(33), UInt32(9))
    )  # arr[0].\n copy()
    for pi in range(len(bad_member_positions)):
        var pos = bad_member_positions[pi]
        assert_false(
            Bool(prepare_rename(lex_src, li, pos, tree, itree, interner, bimg)),
            String("B1-R2: prepare_rename (bimg) must reject idx ", pi),
        )
        assert_false(
            Bool(prepare_rename(lex_src, li, pos, tree, itree, interner, None)),
            String("B1-R2: prepare_rename (no bimg) must reject idx ", pi),
        )
        var rn_b = compute_rename(
            uri, lex_src, li, pos, String("my_copy"), files, bimg
        )
        assert_false(
            Bool(rn_b[0]),
            String("B1-R2: compute_rename (bimg) must reject idx ", pi),
        )
        var rn_n = compute_rename(
            uri, lex_src, li, pos, String("my_copy"), files, None
        )
        assert_false(
            Bool(rn_n[0]),
            String("B1-R2: compute_rename (no bimg) must reject idx ", pi),
        )

    # NB-R3: references on String('hi').copy() and get_str().  copy() must NOT return bare def copy() or bare copy().
    var refs_str = compute_workspace_references(
        uri, lex_src, li, LspPosition(UInt32(34), UInt32(22)), files, True
    )
    assert_true(
        len(refs_str) > 0, "expected member references for String('hi').copy()"
    )
    for ri in range(len(refs_str)):
        var ln = refs_str[ri].range.start.line
        assert_true(
            ln != UInt32(0),
            (
                "NB-R3: bare def copy() (L0) must NOT appear in"
                " String('hi').copy() refs"
            ),
        )
        assert_true(
            ln != UInt32(35),
            (
                "NB-R3: bare copy() (L35) must NOT appear in"
                " String('hi').copy() refs"
            ),
        )

    var refs_spaced = compute_workspace_references(
        uri, lex_src, li, LspPosition(UInt32(8), UInt32(21)), files, True
    )
    assert_true(
        len(refs_spaced) > 0,
        "expected member references for get_str().  copy()",
    )
    for ri in range(len(refs_spaced)):
        var ln = refs_spaced[ri].range.start.line
        assert_true(
            ln != UInt32(0),
            (
                "NB-R3: bare def copy() (L0) must NOT appear in get_str(). "
                " copy() refs"
            ),
        )
        assert_true(
            ln != UInt32(35),
            (
                "NB-R3: bare copy() (L35) must NOT appear in get_str().  copy()"
                " refs"
            ),
        )

    # documentHighlight on String('hi').copy() must exclude bare def copy() (L0) and bare copy() (L35).
    var hls_member = compute_document_highlight(
        lex_src, li, LspPosition(UInt32(34), UInt32(22)), tree, itree, interner
    )
    assert_true(
        len(hls_member) > 0,
        "expected member highlights for String('hi').copy()",
    )
    for hi in range(len(hls_member)):
        var ln = hls_member[hi].range.start.line
        assert_true(
            ln != UInt32(0),
            "documentHighlight member must exclude bare def copy() (L0)",
        )
        assert_true(
            ln != UInt32(35),
            "documentHighlight member must exclude bare copy() (L35)",
        )

    # B2: trailing-dot float literals (`0.`, `1.`, `1_000.`) must NOT suppress rename/prepareRename on next line.
    var b2_src = String(
        "def copy() -> Int:\n"  # 0
        "    return 1\n"  # 1
        "def b2_total():\n"  # 2
        "    var total = 0.\n"  # 3
        "    total += 1.0\n"  # 4
        "def b2_calls():\n"  # 5
        "    var x = 1.\n"  # 6
        "    copy()\n"  # 7
        "    var y = 1_000.\n"  # 8
        "    copy()\n"  # 9
        "    var z = 1.   \n"  # 10
        "    copy()\n"  # 11
        "    var s = 'hi.'\n"  # 12
        "    copy()\n"  # 13
        "    # comment.\n"  # 14
        "    copy()\n"  # 15
        "def b2_local():\n"  # 16
        "    var copy = 10\n"  # 17
        "    1.\n"  # 18
        "    _ = copy\n"  # 19
    )
    var b2_li = FileLineIndex(b2_src)
    var b2_tree = parse_source(b2_src, PARSE_FULL)
    var b2_int = StringInterner()
    var b2_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), b2_tree, b2_int
    )
    var b2_uri = String("file:///ws3_b2_float.mojo")
    var b2_files = List[WorkspaceFileDoc]()
    b2_files.append(
        WorkspaceFileDoc(b2_uri, String("/ws3_b2_float.mojo"), b2_src, True)
    )

    assert_true(
        Bool(
            prepare_rename(
                b2_src,
                b2_li,
                LspPosition(UInt32(4), UInt32(5)),
                b2_tree,
                b2_itree,
                b2_int,
                bimg,
            )
        ),
        "B2: total after `0.` must allow prepare_rename",
    )
    var rn_total = compute_rename(
        b2_uri,
        b2_src,
        b2_li,
        LspPosition(UInt32(4), UInt32(5)),
        String("sum_val"),
        b2_files,
        bimg,
    )
    assert_true(Bool(rn_total[0]), rn_total[1])
    assert_equal(
        len(rn_total[0].value().edits[0]), 2, "B2: total rename edits L3 and L4"
    )

    var b2_call_lines = List[UInt32]()
    b2_call_lines.append(UInt32(7))  # after 1.
    b2_call_lines.append(UInt32(9))  # after 1_000.
    b2_call_lines.append(UInt32(11))  # after 1.
    b2_call_lines.append(UInt32(13))  # after 'hi.'
    b2_call_lines.append(UInt32(15))  # after # comment.
    for bi in range(len(b2_call_lines)):
        var pos = LspPosition(b2_call_lines[bi], UInt32(5))
        assert_true(
            Bool(
                prepare_rename(
                    b2_src, b2_li, pos, b2_tree, b2_itree, b2_int, bimg
                )
            ),
            String(
                "B2: prepare_rename must allow bare copy() on line ",
                b2_call_lines[bi],
            ),
        )
        var rn_c = compute_rename(
            b2_uri, b2_src, b2_li, pos, String("my_copy"), b2_files, bimg
        )
        assert_true(
            Bool(rn_c[0]),
            String(
                "B2: compute_rename must allow bare copy() on line ",
                b2_call_lines[bi],
            ),
        )

    # Local `var copy = 10` followed by `1.\n    _ = copy`.
    assert_true(
        Bool(
            prepare_rename(
                b2_src,
                b2_li,
                LspPosition(UInt32(19), UInt32(9)),
                b2_tree,
                b2_itree,
                b2_int,
                bimg,
            )
        ),
        "B2: local copy ref after `1.` must allow prepare_rename",
    )
    var rn_local = compute_rename(
        b2_uri,
        b2_src,
        b2_li,
        LspPosition(UInt32(19), UInt32(9)),
        String("local_copy"),
        b2_files,
        bimg,
    )
    assert_true(Bool(rn_local[0]), rn_local[1])
    var loc_edits = rn_local[0].value().edits[0].copy()
    assert_equal(
        len(loc_edits), 2, "B2: local copy rename must only edit L17 and L19"
    )
    for ei in range(len(loc_edits)):
        var ln = loc_edits[ei].range.start.line
        assert_true(
            ln == UInt32(17) or ln == UInt32(19),
            String("B2: unexpected local edit line ", ln),
        )

    # B2 CRLF: `var x = 1.\r\n    copy()`.
    var b2_crlf = String(
        "def copy() -> Int:\r\n"
        "    return 1\r\n"
        "def f():\r\n"
        "    var x = 1.\r\n"
        "    copy()\r\n"
    )
    var b2_crlf_li = FileLineIndex(b2_crlf)
    var b2_crlf_tree = parse_source(b2_crlf, PARSE_FULL)
    var b2_crlf_int = StringInterner()
    var b2_crlf_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), b2_crlf_tree, b2_crlf_int
    )
    var b2_crlf_uri = String("file:///ws3_b2_crlf.mojo")
    var b2_crlf_files = List[WorkspaceFileDoc]()
    b2_crlf_files.append(
        WorkspaceFileDoc(
            b2_crlf_uri, String("/ws3_b2_crlf.mojo"), b2_crlf, True
        )
    )
    assert_true(
        Bool(
            prepare_rename(
                b2_crlf,
                b2_crlf_li,
                LspPosition(UInt32(4), UInt32(5)),
                b2_crlf_tree,
                b2_crlf_itree,
                b2_crlf_int,
                bimg,
            )
        ),
        "B2 CRLF: copy() after `1.` must allow prepare_rename",
    )
    var rn_b2_crlf = compute_rename(
        b2_crlf_uri,
        b2_crlf,
        b2_crlf_li,
        LspPosition(UInt32(4), UInt32(5)),
        String("my_copy"),
        b2_crlf_files,
        bimg,
    )
    assert_true(Bool(rn_b2_crlf[0]), rn_b2_crlf[1])

    # Backtick member access (`a.` + `` `copy`() ``, multiline, `s.`, `String('hi').`):
    # prepareRename/rename must reject them, and bare `def copy()` rename/refs/documentHighlight must exclude them.
    var bt_src = String(
        "def copy() -> Int:\n"  # 0
        "    return 1\n"  # 1
        "struct S:\n"  # 2
        "    def copy(self) -> Int:\n"  # 3
        "        return 1\n"  # 4
        "def bt_check(a: String, s: S):\n"  # 5
        "    _ = a.`copy`()\n"  # 6
        "    _ = a.\n"  # 7
        "        `copy`()\n"  # 8
        "    _ = s.`copy`()\n"  # 9
        "    _ = String('hi').`copy`()\n"  # 10
        "    _ = copy()\n"  # 11
    )
    var bt_li = FileLineIndex(bt_src)
    var bt_tree = parse_source(bt_src, PARSE_FULL)
    var bt_int = StringInterner()
    var bt_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), bt_tree, bt_int
    )
    var bt_uri = String("file:///ws3_bt_member.mojo")
    var bt_files = List[WorkspaceFileDoc]()
    bt_files.append(
        WorkspaceFileDoc(bt_uri, String("/ws3_bt_member.mojo"), bt_src, True)
    )

    var bt_positions = List[LspPosition]()
    bt_positions.append(LspPosition(UInt32(6), UInt32(12)))  # a.`copy`()
    bt_positions.append(
        LspPosition(UInt32(8), UInt32(10))
    )  # a.\n        `copy`()
    bt_positions.append(LspPosition(UInt32(9), UInt32(12)))  # s.`copy`()
    bt_positions.append(
        LspPosition(UInt32(10), UInt32(23))
    )  # String('hi').`copy`()
    for bi in range(len(bt_positions)):
        var pos = bt_positions[bi]
        assert_false(
            Bool(
                prepare_rename(
                    bt_src, bt_li, pos, bt_tree, bt_itree, bt_int, bimg
                )
            ),
            String(
                "backtick member: prepare_rename (bimg) must reject idx ", bi
            ),
        )
        assert_false(
            Bool(
                prepare_rename(
                    bt_src, bt_li, pos, bt_tree, bt_itree, bt_int, None
                )
            ),
            String(
                "backtick member: prepare_rename (no bimg) must reject idx ", bi
            ),
        )
        var rn_bt_b = compute_rename(
            bt_uri, bt_src, bt_li, pos, String("my_copy"), bt_files, bimg
        )
        assert_false(
            Bool(rn_bt_b[0]),
            String(
                "backtick member: compute_rename (bimg) must reject idx ", bi
            ),
        )
        var rn_bt_n = compute_rename(
            bt_uri, bt_src, bt_li, pos, String("my_copy"), bt_files, None
        )
        assert_false(
            Bool(rn_bt_n[0]),
            String(
                "backtick member: compute_rename (no bimg) must reject idx ", bi
            ),
        )

    var rn_bt_bare = compute_rename(
        bt_uri,
        bt_src,
        bt_li,
        LspPosition(UInt32(0), UInt32(5)),
        String("my_copy"),
        bt_files,
        bimg,
    )
    assert_true(Bool(rn_bt_bare[0]), rn_bt_bare[1])
    var bt_edits = rn_bt_bare[0].value().edits[0].copy()
    assert_equal(
        len(bt_edits),
        2,
        "backtick member: bare def copy() rename must only edit L0 and L11",
    )
    for ei in range(len(bt_edits)):
        var ln = bt_edits[ei].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(11),
            String("backtick member: unexpected edit line ", ln),
        )

    var refs_bt_bare = compute_workspace_references(
        bt_uri, bt_src, bt_li, LspPosition(UInt32(0), UInt32(5)), bt_files, True
    )
    assert_equal(
        len(refs_bt_bare),
        2,
        "backtick member: bare def copy() refs must only include L0 and L11",
    )
    for ri in range(len(refs_bt_bare)):
        var ln = refs_bt_bare[ri].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(11),
            String("backtick member: unexpected ref line ", ln),
        )

    var hls_bt_bare = compute_document_highlight(
        bt_src,
        bt_li,
        LspPosition(UInt32(0), UInt32(5)),
        bt_tree,
        bt_itree,
        bt_int,
    )
    assert_equal(
        len(hls_bt_bare),
        2,
        (
            "backtick member: documentHighlight on bare def copy() must only"
            " match L0 and L11"
        ),
    )
    var saw_bt0 = False
    var saw_bt11 = False
    for hi in range(len(hls_bt_bare)):
        var ln = hls_bt_bare[hi].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(11),
            String(
                (
                    "backtick member: documentHighlight on bare def copy()"
                    " unexpected line "
                ),
                ln,
            ),
        )
        if ln == UInt32(0):
            saw_bt0 = True
        if ln == UInt32(11):
            saw_bt11 = True
    assert_true(
        saw_bt0 and saw_bt11,
        (
            "backtick member: documentHighlight on bare def copy() must include"
            " L0 and L11"
        ),
    )

    # Single-line string CRLF continuation (`"a\\\r\n    copy()\\\r\n    "`):
    # rename, references, and documentHighlight on bare `def copy()` must not match inside string literals.
    var str_crlf_src = String(
        "def copy() -> Int:\r\n"  # 0
        "    return 1\r\n"  # 1
        "def f():\r\n"  # 2
        '    var s1 = "a\\\r\n'  # 3
        "    copy()\\\r\n"  # 4
        '    "\r\n'  # 5
        "    var s2 = 'a\\\r\n"  # 6
        "    copy()\\\r\n"  # 7
        "    '\r\n"  # 8
        '    var s3 = r"a\\\r\n'  # 9
        "    copy()\\\r\n"  # 10
        '    "\r\n'  # 11
        "    _ = copy()\r\n"  # 12
    )
    var sc_li = FileLineIndex(str_crlf_src)
    var sc_tree = parse_source(str_crlf_src, PARSE_FULL)
    var sc_int = StringInterner()
    var sc_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), sc_tree, sc_int
    )
    var sc_uri = String("file:///ws3_str_crlf.mojo")
    var sc_files = List[WorkspaceFileDoc]()
    sc_files.append(
        WorkspaceFileDoc(
            sc_uri, String("/ws3_str_crlf.mojo"), str_crlf_src, True
        )
    )

    var rn_sc = compute_rename(
        sc_uri,
        str_crlf_src,
        sc_li,
        LspPosition(UInt32(0), UInt32(5)),
        String("my_copy"),
        sc_files,
        bimg,
    )
    assert_true(Bool(rn_sc[0]), rn_sc[1])
    var sc_edits = rn_sc[0].value().edits[0].copy()
    assert_equal(
        len(sc_edits), 2, "CRLF string cont: rename must only edit L0 and L12"
    )
    for ei in range(len(sc_edits)):
        var ln = sc_edits[ei].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(12),
            String("CRLF string cont: unexpected edit line ", ln),
        )

    var refs_sc = compute_workspace_references(
        sc_uri,
        str_crlf_src,
        sc_li,
        LspPosition(UInt32(0), UInt32(5)),
        sc_files,
        True,
    )
    assert_equal(
        len(refs_sc), 2, "CRLF string cont: refs must only include L0 and L12"
    )
    for ri in range(len(refs_sc)):
        var ln = refs_sc[ri].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(12),
            String("CRLF string cont: unexpected ref line ", ln),
        )

    var hls_sc = compute_document_highlight(
        str_crlf_src,
        sc_li,
        LspPosition(UInt32(0), UInt32(5)),
        sc_tree,
        sc_itree,
        sc_int,
    )
    assert_equal(
        len(hls_sc),
        2,
        "CRLF string cont: documentHighlight must only include L0 and L12",
    )
    for hi in range(len(hls_sc)):
        var ln = hls_sc[hi].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(12),
            String("CRLF string cont: unexpected highlight line ", ln),
        )

    # documentHighlight on bare `def copy()` and bare `copy()` must exclude ALL member calls
    # (regular, spaced, multiline, backslash-cont, commented, triple-quote, and backtick).
    var dh_src = String(
        "def copy() -> Int:\n"  # 0
        "    return 1\n"  # 1
        "def get_str() -> String:\n"  # 2
        "    return 'hi'\n"  # 3
        "def dh_check(a: String):\n"  # 4
        "    _ = copy()\n"  # 5
        "    _ = String('hi').copy()\n"  # 6
        "    _ = get_str().  copy()\n"  # 7
        "    _ = get_str().\n"  # 8
        "        copy()\n"  # 9
        "    _ = get_str().\\\n"  # 10
        "        copy()\n"  # 11
        "    _ = (get_str().  # comment\n"  # 12
        "        copy())\n"  # 13
        '    _ = ("""a\n'  # 14
        'b""".\n'  # 15
        "        copy())\n"  # 16
        "    _ = a.`copy`()\n"  # 17
    )
    var dh_li = FileLineIndex(dh_src)
    var dh_tree = parse_source(dh_src, PARSE_FULL)
    var dh_int = StringInterner()
    var dh_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), dh_tree, dh_int
    )

    var hls_def = compute_document_highlight(
        dh_src,
        dh_li,
        LspPosition(UInt32(0), UInt32(5)),
        dh_tree,
        dh_itree,
        dh_int,
    )
    assert_equal(
        len(hls_def),
        2,
        "documentHighlight on bare def copy() must only match L0 and L5",
    )
    for hi in range(len(hls_def)):
        var ln = hls_def[hi].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(5),
            String("documentHighlight bare def leaked line ", ln),
        )

    var hls_call = compute_document_highlight(
        dh_src,
        dh_li,
        LspPosition(UInt32(5), UInt32(9)),
        dh_tree,
        dh_itree,
        dh_int,
    )
    assert_equal(
        len(hls_call),
        2,
        "documentHighlight on bare copy() must only match L0 and L5",
    )
    for hi in range(len(hls_call)):
        var ln = hls_call[hi].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(5),
            String("documentHighlight bare call leaked line ", ln),
        )

    var bl_src = String(
        "def byte_length() -> Int:\n"  # 0
        "    return 1\n"  # 1
        "def get_str() -> String:\n"  # 2
        "    return 'hi'\n"  # 3
        "def bl_check():\n"  # 4
        "    _ = byte_length()\n"  # 5
        "    _ = String('hi').byte_length()\n"  # 6
        "    _ = get_str().\n"  # 7
        "        byte_length()\n"  # 8
    )
    var bl_li = FileLineIndex(bl_src)
    var bl_tree = parse_source(bl_src, PARSE_FULL)
    var bl_int = StringInterner()
    var bl_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), bl_tree, bl_int
    )
    var hls_bl = compute_document_highlight(
        bl_src,
        bl_li,
        LspPosition(UInt32(0), UInt32(5)),
        bl_tree,
        bl_itree,
        bl_int,
    )
    assert_equal(
        len(hls_bl),
        2,
        "documentHighlight on bare def byte_length() must only match L0 and L5",
    )
    for hi in range(len(hls_bl)):
        var ln = hls_bl[hi].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(5),
            String("documentHighlight bare byte_length leaked line ", ln),
        )

    var helper_src = String(
        "def helper() -> Int:\n"  # 0
        "    return 1\n"  # 1
        "struct Box:\n"  # 2
        "    var helper: Int\n"  # 3
        "def h_check(b: Box):\n"  # 4
        "    _ = helper()\n"  # 5
        "    _ = b.helper\n"  # 6
    )
    var h_li = FileLineIndex(helper_src)
    var h_tree = parse_source(helper_src, PARSE_FULL)
    var h_int = StringInterner()
    var h_itree = extract_item_tree_from_tree(FileId(UInt32(0)), h_tree, h_int)
    var hls_h = compute_document_highlight(
        helper_src,
        h_li,
        LspPosition(UInt32(0), UInt32(5)),
        h_tree,
        h_itree,
        h_int,
    )
    assert_equal(
        len(hls_h),
        2,
        "documentHighlight on bare def helper() must only match L0 and L5",
    )
    var saw_h0 = False
    var saw_h5 = False
    for hi in range(len(hls_h)):
        var ln = hls_h[hi].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(5),
            String(
                "documentHighlight on bare def helper() unexpected line ", ln
            ),
        )
        if ln == UInt32(0):
            saw_h0 = True
        if ln == UInt32(5):
            saw_h5 = True
    assert_true(
        saw_h0 and saw_h5,
        "documentHighlight on bare def helper() must include L0 and L5",
    )

    var hls_box_h = compute_document_highlight(
        helper_src,
        h_li,
        LspPosition(UInt32(3), UInt32(9)),
        h_tree,
        h_itree,
        h_int,
    )
    assert_equal(
        len(hls_box_h),
        2,
        "documentHighlight on Box.helper decl must only match L3 and L6",
    )
    var saw_bh3 = False
    var saw_bh6 = False
    for hi in range(len(hls_box_h)):
        var ln = hls_box_h[hi].range.start.line
        assert_true(
            ln == UInt32(3) or ln == UInt32(6),
            String("documentHighlight on Box.helper decl unexpected line ", ln),
        )
        if ln == UInt32(3):
            saw_bh3 = True
        if ln == UInt32(6):
            saw_bh6 = True
    assert_true(
        saw_bh3 and saw_bh6,
        "documentHighlight on Box.helper decl must include L3 and L6",
    )

    # Struct field & method declarations must highlight dot-preceded usages (including backticks).
    var counter_src = String(
        "struct Counter:\n"  # 0
        "    var count: Int\n"  # 1
        "    def inc(mut self):\n"  # 2
        "        self.count += 1\n"  # 3
        "def use_c(mut c: Counter):\n"  # 4
        "    c.inc()\n"  # 5
        "    _ = c.count\n"  # 6
        "    _ = c.`count`\n"  # 7
        "    c.`inc`()\n"  # 8
    )
    var c_li = FileLineIndex(counter_src)
    var c_tree = parse_source(counter_src, PARSE_FULL)
    var c_int = StringInterner()
    var c_itree = extract_item_tree_from_tree(FileId(UInt32(0)), c_tree, c_int)

    var hls_cnt = compute_document_highlight(
        counter_src,
        c_li,
        LspPosition(UInt32(1), UInt32(9)),
        c_tree,
        c_itree,
        c_int,
    )
    assert_equal(
        len(hls_cnt), 4, "Counter.count decl must highlight L1, L3, L6, L7"
    )
    var saw_c1 = False
    var saw_c3 = False
    var saw_c6 = False
    var saw_c7 = False
    for hi in range(len(hls_cnt)):
        var ln = hls_cnt[hi].range.start.line
        assert_true(
            ln == UInt32(1)
            or ln == UInt32(3)
            or ln == UInt32(6)
            or ln == UInt32(7),
            String("Counter.count decl unexpected highlight line ", ln),
        )
        if ln == UInt32(1):
            saw_c1 = True
            assert_equal(
                hls_cnt[hi].kind,
                LSP_HIGHLIGHT_WRITE,
                "Counter.count decl must be WRITE",
            )
        elif ln == UInt32(3):
            saw_c3 = True
        elif ln == UInt32(6):
            saw_c6 = True
        elif ln == UInt32(7):
            saw_c7 = True
    assert_true(
        saw_c1 and saw_c3 and saw_c6 and saw_c7,
        "Counter.count decl missing expected highlight line",
    )

    var hls_inc = compute_document_highlight(
        counter_src,
        c_li,
        LspPosition(UInt32(2), UInt32(9)),
        c_tree,
        c_itree,
        c_int,
    )
    assert_equal(len(hls_inc), 3, "Counter.inc decl must highlight L2, L5, L8")
    var saw_i2 = False
    var saw_i5 = False
    var saw_i8 = False
    for hi in range(len(hls_inc)):
        var ln = hls_inc[hi].range.start.line
        assert_true(
            ln == UInt32(2) or ln == UInt32(5) or ln == UInt32(8),
            String("Counter.inc decl unexpected highlight line ", ln),
        )
        if ln == UInt32(2):
            saw_i2 = True
            assert_equal(
                hls_inc[hi].kind,
                LSP_HIGHLIGHT_WRITE,
                "Counter.inc decl must be WRITE",
            )
        elif ln == UInt32(5):
            saw_i5 = True
        elif ln == UInt32(8):
            saw_i8 = True
    assert_true(
        saw_i2 and saw_i5 and saw_i8,
        "Counter.inc decl missing expected highlight line",
    )

    # Struct method `S.copy` vs bare `def copy()` must remain strictly isolated in both directions.
    var scopy_src = String(
        "def copy() -> Int:\n"  # 0
        "    return 1\n"  # 1
        "struct S:\n"  # 2
        "    def copy(self) -> Int:\n"  # 3
        "        return 1\n"  # 4
        "    def dup(self) -> Int:\n"  # 5
        "        return self.copy()\n"  # 6
        "def f(s: S):\n"  # 7
        "    _ = copy()\n"  # 8
        "    _ = s.copy()\n"  # 9
        "    _ = s.`copy`()\n"  # 10
    )
    var scopy_li = FileLineIndex(scopy_src)
    var scopy_tree = parse_source(scopy_src, PARSE_FULL)
    var scopy_int = StringInterner()
    var scopy_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), scopy_tree, scopy_int
    )

    var hls_scopy_decl = compute_document_highlight(
        scopy_src,
        scopy_li,
        LspPosition(UInt32(3), UInt32(9)),
        scopy_tree,
        scopy_itree,
        scopy_int,
    )
    assert_equal(
        len(hls_scopy_decl),
        4,
        "S.copy decl must highlight L3, L6, L9, L10 only",
    )
    var saw_sc3 = False
    var saw_sc6 = False
    var saw_sc9 = False
    var saw_sc10 = False
    for hi in range(len(hls_scopy_decl)):
        var ln = hls_scopy_decl[hi].range.start.line
        assert_true(
            ln == UInt32(3)
            or ln == UInt32(6)
            or ln == UInt32(9)
            or ln == UInt32(10),
            String("S.copy decl leaked unexpected line ", ln),
        )
        if ln == UInt32(3):
            saw_sc3 = True
        elif ln == UInt32(6):
            saw_sc6 = True
        elif ln == UInt32(9):
            saw_sc9 = True
        elif ln == UInt32(10):
            saw_sc10 = True
    assert_true(
        saw_sc3 and saw_sc6 and saw_sc9 and saw_sc10,
        "S.copy decl missing expected highlight line",
    )

    var hls_scopy_bare = compute_document_highlight(
        scopy_src,
        scopy_li,
        LspPosition(UInt32(0), UInt32(5)),
        scopy_tree,
        scopy_itree,
        scopy_int,
    )
    assert_equal(
        len(hls_scopy_bare), 2, "bare def copy() must highlight L0 and L8 only"
    )
    var saw_sb0 = False
    var saw_sb8 = False
    for hi in range(len(hls_scopy_bare)):
        var ln = hls_scopy_bare[hi].range.start.line
        assert_true(
            ln == UInt32(0) or ln == UInt32(8),
            String("bare def copy() leaked unexpected line ", ln),
        )
        if ln == UInt32(0):
            saw_sb0 = True
        elif ln == UInt32(8):
            saw_sb8 = True
    assert_true(
        saw_sb0 and saw_sb8, "bare def copy() missing expected highlight line"
    )

    # Nested function inside `def` must not be misclassified as a struct/trait member declaration.
    var nested_src = String(
        "def outer() -> Int:\n"  # 0
        "    def inner() -> Int:\n"  # 1
        "        return 1\n"  # 2
        "    return inner()\n"  # 3
    )
    var n_li = FileLineIndex(nested_src)
    var n_tree = parse_source(nested_src, PARSE_FULL)
    var n_int = StringInterner()
    var n_itree = extract_item_tree_from_tree(FileId(UInt32(0)), n_tree, n_int)

    var hls_inner_decl = compute_document_highlight(
        nested_src,
        n_li,
        LspPosition(UInt32(1), UInt32(9)),
        n_tree,
        n_itree,
        n_int,
    )
    assert_equal(
        len(hls_inner_decl), 2, "nested def inner() must highlight L1 and L3"
    )
    var saw_in1 = False
    var saw_in3 = False
    for hi in range(len(hls_inner_decl)):
        var ln = hls_inner_decl[hi].range.start.line
        assert_true(
            ln == UInt32(1) or ln == UInt32(3),
            String("nested def inner() unexpected highlight line ", ln),
        )
        if ln == UInt32(1):
            saw_in1 = True
        elif ln == UInt32(3):
            saw_in3 = True
    assert_true(
        saw_in1 and saw_in3,
        "nested def inner() missing expected highlight line",
    )


def test_wave4_lsp_regressions_and_notebooks() raises:
    # 1. B-IT5-1: backticked decl write-kind classification
    var bt_src = String(
        "def `copy`() -> Int:\n"
        "    return 1\n"
        "def caller() -> Int:\n"
        "    return `copy`()\n"
    )
    var bt_li = FileLineIndex(bt_src)
    var bt_tree = parse_source(bt_src, PARSE_FULL)
    var bt_int = StringInterner()
    var bt_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), bt_tree, bt_int
    )
    var bt_hls = compute_document_highlight(
        bt_src,
        bt_li,
        LspPosition(UInt32(0), UInt32(6)),
        bt_tree,
        bt_itree,
        bt_int,
    )
    assert_equal(len(bt_hls), 2)
    var saw_bt_write = False
    var saw_bt_read = False
    for hi in range(len(bt_hls)):
        if bt_hls[hi].range.start.line == UInt32(0):
            assert_equal(bt_hls[hi].kind, LSP_HIGHLIGHT_WRITE)
            saw_bt_write = True
        elif bt_hls[hi].range.start.line == UInt32(3):
            assert_equal(bt_hls[hi].kind, LSP_HIGHLIGHT_READ)
            saw_bt_read = True
    assert_true(saw_bt_write and saw_bt_read)

    # 2. B-IT5-2: nested fn inside struct method & completion local function visibility
    var nf_src = String(
        "struct S:\n"
        "    def run(self) -> Int:\n"
        "        def helper(secret_p: Int) -> Int:\n"
        "            return secret_p + 1\n"
        "        var y = \n"
        "        return helper(y)\n"
    )
    var nf_li = FileLineIndex(nf_src)
    var nf_tree = parse_source(nf_src, PARSE_FULL)
    var nf_int = StringInterner()
    var nf_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), nf_tree, nf_int
    )
    var nf_hls = compute_document_highlight(
        nf_src,
        nf_li,
        LspPosition(UInt32(2), UInt32(13)),
        nf_tree,
        nf_itree,
        nf_int,
    )
    assert_equal(len(nf_hls), 2)
    var ccache = CompletionCache()
    var cl = compute_completions(
        String("/tmp/nf.mojo"),
        nf_src,
        nf_li,
        LspPosition(UInt32(4), UInt32(16)),
        nf_tree,
        nf_itree,
        nf_int,
        ccache,
    )
    var saw_helper_fn = False
    var saw_secret_p = False
    for ci in range(len(cl.items)):
        if cl.items[ci].label == "helper":
            saw_helper_fn = cl.items[ci].kind == LspCompletionKind.function
        if cl.items[ci].label == "secret_p":
            saw_secret_p = True
    assert_true(
        saw_helper_fn, "outer method must see nested fn helper as function"
    )
    assert_false(
        saw_secret_p, "nested fn param secret_p must NOT leak into outer method"
    )

    # 3. Col-0 triple-quoted string inside function does not terminate enclosing block
    var tq_src = String(
        "def outer(arg_x: Int) -> Int:\n"
        '    var doc = """\n'
        "def fake():\n"
        "    pass\n"
        '"""\n'
        "    return arg_x\n"
    )
    var tq_li = FileLineIndex(tq_src)
    var tq_tree = parse_source(tq_src, PARSE_FULL)
    var tq_int = StringInterner()
    var tq_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), tq_tree, tq_int
    )
    var tq_cl = compute_completions(
        String("/tmp/tq.mojo"),
        tq_src,
        tq_li,
        LspPosition(UInt32(5), UInt32(11)),
        tq_tree,
        tq_itree,
        tq_int,
        ccache,
    )
    var saw_arg_x = False
    for ci in range(len(tq_cl.items)):
        if tq_cl.items[ci].label == "arg_x":
            saw_arg_x = True
    assert_true(
        saw_arg_x, "arg_x must remain visible after col-0 triple-quoted string"
    )

    # 4. Numeric & string-prefix literal skipping in MentionIndexSnapshot & highlights
    var lit_src = String(
        "var x = 1e5 + 1.e2 + 1.j + .5j + 0x1f\n"
        'var s = r"foo" + b"bar" + f"baz"\n'
        "var rng = 1..10\n"
        "var e5 = 1\n"
        "var r = 2\n"
        "var b = 3\n"
    )
    var lit_files = List[WorkspaceFileDoc]()
    lit_files.append(
        WorkspaceFileDoc(
            String("file:///tmp/lit.mojo"),
            String("/tmp/lit.mojo"),
            lit_src,
            True,
        )
    )
    var midx = build_mention_index_snapshot(lit_files)
    assert_equal(len(midx.candidate_uris(String("j"))), 0)
    assert_equal(len(midx.candidate_uris(String("x1f"))), 0)
    var lit_li = FileLineIndex(lit_src)
    var lit_tree = parse_source(lit_src, PARSE_FULL)
    var lit_int = StringInterner()
    var lit_itree = extract_item_tree_from_tree(
        FileId(UInt32(0)), lit_tree, lit_int
    )
    var r_hls = compute_document_highlight(
        lit_src,
        lit_li,
        LspPosition(UInt32(4), UInt32(4)),
        lit_tree,
        lit_itree,
        lit_int,
    )
    assert_equal(len(r_hls), 1, 'r prefix in r"foo" must not match var r')
    var e5_hls = compute_document_highlight(
        lit_src,
        lit_li,
        LspPosition(UInt32(3), UInt32(5)),
        lit_tree,
        lit_itree,
        lit_int,
    )
    assert_equal(len(e5_hls), 1, "e5 in 1e5 must not match var e5")

    # 5. CLI --max-workspace-files parsing
    var cli_args = List[String]()
    cli_args.append(String("--max-workspace-files"))
    cli_args.append(String("512"))
    var parsed_cli = parse_lsp_v4_cli_args(cli_args)
    assert_true(parsed_cli.ok)
    assert_equal(parsed_cli.config.max_workspace_files, 512)
    var bad_args = List[String]()
    bad_args.append(String("--max-workspace-files=0"))
    assert_false(parse_lsp_v4_cli_args(bad_args).ok)

    # 6. Full notebook lifecycle + cross-cell hover/def/diagnostics + leak-free didClose
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var nb_open_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"file:///tmp/w4_nb.ipynb","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":2,"document":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c0"},{"kind":2,"document":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c1"}]},"cellTextDocuments":[{"uri":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c0","languageId":"mojo","version":1,"text":"def'
            " add_nb(a: Int, b: Int) -> Int:\\n    return a +"
            ' b"},{"uri":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c1","languageId":"mojo","version":1,"text":"var'
            ' res: Int = add_nb(1, 2)"}]}}'
        )
    )
    assert_equal(len(srv.notebooks), 1)
    assert_equal(len(srv.cell_to_notebook), 2)
    assert_equal(len(srv.virtual_to_notebook), 2)
    assert_true(len(nb_open_out) >= 2)
    # Cross-cell hover from c1 onto add_nb defined in c0
    var nb_hov = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{'
            '"textDocument":{"uri":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c1"},'
            '"position":{"line":0,"character":16}}}'
        )
    )
    assert_true(len(nb_hov) == 1 and "add_nb" in nb_hov[0])
    # Cross-cell definition from c1 jumps to c0 line 0
    var nb_def = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"textDocument/definition","params":{'
            '"textDocument":{"uri":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c1"},'
            '"position":{"line":0,"character":16}}}'
        )
    )
    assert_true(
        len(nb_def) == 1
        and "vscode-notebook-cell:/tmp/w4_nb.ipynb#c0" in nb_def[0]
    )
    # Leak-free notebookDocument/didClose empties all tracking tables
    var nb_close_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{'
            '"notebookDocument":{"uri":"file:///tmp/w4_nb.ipynb"},'
            '"cellTextDocuments":['
            '{"uri":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c0"},'
            '{"uri":"vscode-notebook-cell:/tmp/w4_nb.ipynb#c1"}'
            "]}}"
        )
    )
    assert_true(len(nb_close_out) == 2)
    assert_equal(len(srv.notebooks), 0)
    assert_equal(len(srv.cell_to_notebook), 0)
    assert_equal(len(srv.virtual_to_notebook), 0)
    assert_equal(len(srv.docs), 0)

    # Re-opening same notebook without didClose must clean up stale cell_to_notebook entries
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"file:///tmp/w4_reopen.ipynb","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":2,"document":"vscode-notebook-cell:/tmp/w4_reopen.ipynb#old"}]},"cellTextDocuments":[{"uri":"vscode-notebook-cell:/tmp/w4_reopen.ipynb#old","languageId":"mojo","version":1,"text":"var'
            ' a = 1"}]}}'
        )
    )
    assert_equal(len(srv.cell_to_notebook), 1)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"file:///tmp/w4_reopen.ipynb","notebookType":"jupyter-notebook","version":2,"cells":[{"kind":2,"document":"vscode-notebook-cell:/tmp/w4_reopen.ipynb#new"}]},"cellTextDocuments":[{"uri":"vscode-notebook-cell:/tmp/w4_reopen.ipynb#new","languageId":"mojo","version":1,"text":"var'
            ' b = 2"}]}}'
        )
    )
    assert_equal(len(srv.cell_to_notebook), 1)
    assert_false(
        "vscode-notebook-cell:/tmp/w4_reopen.ipynb#old" in srv.cell_to_notebook
    )
    assert_true(
        "vscode-notebook-cell:/tmp/w4_reopen.ipynb#new" in srv.cell_to_notebook
    )
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{'
            '"notebookDocument":{"uri":"file:///tmp/w4_reopen.ipynb"},'
            '"cellTextDocuments":[{"uri":"vscode-notebook-cell:/tmp/w4_reopen.ipynb#new"}]}}'
        )
    )
    assert_equal(len(srv.cell_to_notebook), 0)
    assert_equal(len(srv.virtual_to_notebook), 0)


def _lsp_l2_getpid() -> Int:
    return Int(external_call["getpid", c_int]())


def _extract_completion_item_ver(
    resp_json: String, target_label: String
) -> Optional[Int64]:
    var res = parse_lsp_json_eager(resp_json)
    if res.is_err():
        var e = res^.unsafe_take_error()
        _ = String(e)
        return None
    var doc = res^.unsafe_take_value()
    var res_opt = json_get_object(doc.root(), "result")
    if not res_opt:
        return None
    var items_opt = json_get_array(res_opt.value(), "items")
    if not items_opt:
        return None
    if case .some(arr) = items_opt.value().as_array():
        for it in arr:
            if json_get_str(it, "label").or_else(String("")) == target_label:
                if case .some(d_obj) = json_get_object(it, "data"):
                    return json_get_i64(d_obj, "ver")
    return None


def test_imported_member_dynamic_ver() raises:
    var pid = _lsp_l2_getpid()
    var dir = String(t"/tmp/mo_v4_test_lsp_impver_{pid}")
    var pa = String(t"{dir}/mod_a.mojo")
    var pb = String(t"{dir}/mod_b.mojo")
    try:
        try:
            rmdir(dir)
        except err:
            _ = err
        mkdir(dir)
        var src_a = String(
            "struct Widget:\n    def ping(self) -> Int:\n        return 1\n"
        )
        var src_b = String(
            "from mod_a import Widget\n"
            "def use_w(w: Widget) -> Int:\n"
            "    return w.ping()\n"
        )
        with open(pa, "w") as fa:
            fa.write(src_a)
        with open(pb, "w") as fb:
            fb.write(src_b)

        var cfg = LspV4CliConfig()
        cfg.disable_prebuilt_packages = True
        cfg.include_roots.append(dir.copy())
        var srv = LspServerV4(cfg^)
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"rootUri":"file://',
                dir,
                '"}}',
            )
        )
        # Open mod_a at v7 and mod_b at v1
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file://',
                pa,
                (
                    '","languageId":"mojo","version":7,"text":"struct'
                    " Widget:\\n    def ping(self) -> Int:\\n        return"
                    ' 1\\n"}}}'
                ),
            )
        )
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file://',
                pb,
                (
                    '","languageId":"mojo","version":1,"text":"from mod_a'
                    " import Widget\\ndef use_w(w: Widget) -> Int:\\n    return"
                    ' w.ping()\\n"}}}'
                ),
            )
        )
        var req_cmp = String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/completion","params":{"textDocument":{"uri":"file://',
            pb,
            '"},"position":{"line":2,"character":13}}}',
        )
        # MISS -> ver == 7
        var r1 = srv.handle_message(req_cmp)
        assert_equal(len(r1), 1)
        var v1 = _extract_completion_item_ver(r1[0], String("ping"))
        assert_true(
            Bool(v1) and v1.value() == Int64(7),
            String("expected MISS ver=7, got ", r1[0]),
        )
        # HIT -> ver == 7
        var r2 = srv.handle_message(req_cmp)
        assert_equal(len(r2), 1)
        var v2 = _extract_completion_item_ver(r2[0], String("ping"))
        assert_true(
            Bool(v2) and v2.value() == Int64(7),
            String("expected HIT ver=7, got ", r2[0]),
        )

        # Body-only edit to caller mod_b v9 -> target data.ver stays 7
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file://',
                pb,
                (
                    '","version":9},"contentChanges":[{"text":"from mod_a'
                    " import Widget\\ndef use_w(w: Widget) -> Int:\\n    var"
                    ' tmp = 1\\n    return w.ping()\\n"}]}}'
                ),
            )
        )
        var r3 = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{"textDocument":{"uri":"file://',
                pb,
                '"},"position":{"line":3,"character":13}}}',
            )
        )
        var v3 = _extract_completion_item_ver(r3[0], String("ping"))
        assert_true(
            Bool(v3) and v3.value() == Int64(7),
            String("expected caller edit ver=7, got ", r3[0]),
        )

        # Bump imported target mod_a to v11 -> data.ver updates to 11 on MISS and HIT
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file://',
                pa,
                (
                    '","version":11},"contentChanges":[{"text":"struct'
                    " Widget:\\n    def ping(self) -> Int:\\n        return"
                    ' 2\\n"}]}}'
                ),
            )
        )
        var r4 = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{"textDocument":{"uri":"file://',
                pb,
                '"},"position":{"line":3,"character":13}}}',
            )
        )
        var v4 = _extract_completion_item_ver(r4[0], String("ping"))
        assert_true(
            Bool(v4) and v4.value() == Int64(11),
            String("expected MISS ver=11, got ", r4[0]),
        )
        var r5 = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":5,"method":"textDocument/completion","params":{"textDocument":{"uri":"file://',
                pb,
                '"},"position":{"line":3,"character":13}}}',
            )
        )
        var v5 = _extract_completion_item_ver(r5[0], String("ping"))
        assert_true(
            Bool(v5) and v5.value() == Int64(11),
            String("expected HIT ver=11, got ", r5[0]),
        )

        # didClose mod_a -> ver absent (None)
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file://',
                pa,
                '"}}}',
            )
        )
        var r6 = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":6,"method":"textDocument/completion","params":{"textDocument":{"uri":"file://',
                pb,
                '"},"position":{"line":3,"character":13}}}',
            )
        )
        var v6 = _extract_completion_item_ver(r6[0], String("ping"))
        assert_false(
            Bool(v6),
            String("expected ver absent after didClose mod_a, got ", r6[0]),
        )
    finally:
        try:
            remove(pa)
        except err:
            _ = err
        try:
            remove(pb)
        except err:
            _ = err
        try:
            rmdir(dir)
        except err:
            _ = err


struct _MidCancelCtx(Deinitable, not Movable):
    var srv_ptr: MutPointer[LspServerV4, MutUnsafeUntrackedOrigin]
    var go_flag: Atomic[UInt64]
    var cancelled_inflight: Atomic[UInt64]

    def __init__(
        out self,
        srv_ptr: MutPointer[LspServerV4, MutUnsafeUntrackedOrigin],
    ):
        self.srv_ptr = srv_ptr
        self.go_flag = Atomic[UInt64](UInt64(0))
        self.cancelled_inflight = Atomic[UInt64](UInt64(0))


def _mid_cancel_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    var ctx = arg.unsafe_bitcast[_MidCancelCtx]()
    ctx[].go_flag.store[ordering=Ordering.release](UInt64(1))
    var spins = 0
    while spins < 20000000:
        if ctx[].srv_ptr[].scheduler.requests.active_count() > 0:
            var hit = ctx[].srv_ptr[].scheduler.submit_cancel(String("i:77"))
            if hit:
                ctx[].cancelled_inflight.store[ordering=Ordering.release](
                    UInt64(1)
                )
            return None
        spins += 1
    return None


def test_cancel_midflight_normal_return_emits_32800() raises:
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var big = String("")
    for i in range(4000):
        big.write(t"def fn_{i}(x: Int) -> Int:\\n    return x + {i}\\n")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///tmp/mid_cancel.mojo","languageId":"mojo","version":1,"text":"',
            big,
            '"}}}',
        )
    )
    var sp = MutPointer[LspServerV4, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=srv))
    )
    var ctx = _MidCancelCtx(sp)
    var cp = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=ctx))
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](sp.unsafe_bitcast[NoneType]())
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](cp)
    var th = Thread.spawn_opt(_mid_cancel_entry, cp)
    while ctx.go_flag.load[ordering=Ordering.acquire]() == UInt64(0):
        pass
    # textDocument/foldingRange does not abort early on cancel token; it returns normally
    # so handle_message's post-dispatch cancel check MUST convert it to -32800.
    var out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":77,"method":"textDocument/foldingRange","params":{"textDocument":{"uri":"file:///tmp/mid_cancel.mojo"}}}'
        )
    )
    _ = th.join()
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](sp.unsafe_bitcast[NoneType]())
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](cp)
    assert_equal(
        ctx.cancelled_inflight.load[ordering=Ordering.acquire](),
        UInt64(1),
        "expected cancel to hit active in-flight request 77",
    )
    assert_equal(len(out), 1)
    var pdoc = _unwrap_ok_eager(parse_lsp_json_eager(out[0]), out[0])
    var err_opt = json_get_object(pdoc.root(), "error")
    assert_true(Bool(err_opt), String("expected -32800 error, got ", out[0]))
    assert_equal(
        json_get_i64(err_opt.value(), "code").value(), Int64(-32800)
    )


def test_wave4_r2_regressions() raises:
    var ccache = CompletionCache()

    # 1. Non-triple LF and CRLF backslash line-continuation strings (challenger_w4_1 #1)
    var cont_lf = String(
        "def f(param_x: Int) -> Int:\n"
        '    var s = "cont \\\n'
        'loc"\n'
        "    return param_x\n"
        "def g():\n"
        "    var param_x = 9\n"
    )
    var cont_crlf = String(
        "def f(param_x: Int) -> Int:\r\n"
        '    var s = "cont \\\r\n'
        'loc"\r\n'
        "    return param_x\r\n"
        "def g():\r\n"
        "    var param_x = 9\r\n"
    )
    for variant in range(2):
        var src = cont_lf if variant == 0 else cont_crlf
        var li = FileLineIndex(src)
        var tree = parse_source(src, PARSE_FULL)
        var interner = StringInterner()
        var itree = extract_item_tree_from_tree(
            FileId(UInt32(0)), tree, interner
        )
        var cl = compute_completions(
            String("/tmp/cont.mojo"),
            src,
            li,
            LspPosition(UInt32(3), UInt32(11)),
            tree,
            itree,
            interner,
            ccache,
        )
        assert_true(
            _has_label(cl.items, String("param_x")),
            "continuation string dropped param_x in completion",
        )
        var hls_hdr = compute_document_highlight(
            src, li, LspPosition(UInt32(0), UInt32(8)), tree, itree, interner
        )
        assert_equal(
            len(hls_hdr),
            2,
            "header highlight must reach past continuation string",
        )
        var hls_body = compute_document_highlight(
            src, li, LspPosition(UInt32(3), UInt32(13)), tree, itree, interner
        )
        assert_equal(
            len(hls_body),
            2,
            "body highlight must stay inside f and not leak to g",
        )
        var saw_l0 = False
        var saw_l3 = False
        for hi in range(len(hls_body)):
            var ln = hls_body[hi].range.start.line
            assert_true(
                ln == UInt32(0) or ln == UInt32(3),
                String("leaked highlight line ", ln),
            )
            if ln == UInt32(0):
                saw_l0 = True
            elif ln == UInt32(3):
                saw_l3 = True
        assert_true(saw_l0 and saw_l3)
        var ren_files = List[WorkspaceFileDoc]()
        ren_files.append(
            WorkspaceFileDoc(
                String("file:///tmp/cont.mojo"),
                String("/tmp/cont.mojo"),
                src,
                True,
            )
        )
        var ren = compute_rename(
            String("file:///tmp/cont.mojo"),
            src,
            li,
            LspPosition(UInt32(3), UInt32(13)),
            String("px"),
            ren_files,
        )
        assert_true(Bool(ren[0]), ren[1])
        var wedit = ren[0].value().copy()
        assert_equal(len(wedit.uris), 1)
        assert_equal(wedit.uris[0], String("file:///tmp/cont.mojo"))
        var re = wedit.edits[0].copy()
        assert_equal(
            len(re),
            2,
            "rename must include line 0 decl and line 3 use, not line 5",
        )
        assert_equal(re[0].range.start.line, UInt32(0))
        assert_equal(re[1].range.start.line, UInt32(3))

    # 2. Nested backtick-quoted function name (challenger_w4_1 #2)
    var nbt_src = String(
        "def outer():\n"
        "    def `copy`():\n"
        "        pass\n"
        "    `copy`()\n"
        "def other():\n"
        "    var copy = 1\n"
    )
    var nbt_li = FileLineIndex(nbt_src)
    var nbt_tree = parse_source(nbt_src, PARSE_FULL)
    var nbt_int = StringInterner()
    var nbt_it = extract_item_tree_from_tree(
        FileId(UInt32(0)), nbt_tree, nbt_int
    )
    var nbt_cl = compute_completions(
        String("/tmp/nbt.mojo"),
        nbt_src,
        nbt_li,
        LspPosition(UInt32(3), UInt32(4)),
        nbt_tree,
        nbt_it,
        nbt_int,
        ccache,
    )
    var saw_bt_fn = False
    for ci in range(len(nbt_cl.items)):
        if (
            nbt_cl.items[ci].label == "copy"
            and nbt_cl.items[ci].kind == LspCompletionKind.function
        ):
            saw_bt_fn = True
    assert_true(
        saw_bt_fn,
        "nested backtick-quoted def `copy`() must appear in completion",
    )
    var nbt_hls = compute_document_highlight(
        nbt_src,
        nbt_li,
        LspPosition(UInt32(1), UInt32(10)),
        nbt_tree,
        nbt_it,
        nbt_int,
    )
    assert_equal(
        len(nbt_hls),
        2,
        "nested def `copy`() highlight must isolate to lines 1 and 3",
    )
    assert_equal(nbt_hls[0].range.start.line, UInt32(1))
    assert_equal(nbt_hls[1].range.start.line, UInt32(3))

    # 3. B-IT5-1: backtick member decl / `x` = 1 WRITE vs READ
    var bm_src = String(
        "def f():\n    var `x`: Int = 0\n    `x` = 1\n    var y = `x` + 2\n"
    )
    var bm_li = FileLineIndex(bm_src)
    var bm_tree = parse_source(bm_src, PARSE_FULL)
    var bm_int = StringInterner()
    var bm_it = extract_item_tree_from_tree(FileId(UInt32(0)), bm_tree, bm_int)
    var bm_hls = compute_document_highlight(
        bm_src, bm_li, LspPosition(UInt32(2), UInt32(5)), bm_tree, bm_it, bm_int
    )
    assert_equal(len(bm_hls), 3)
    assert_equal(bm_hls[0].kind, LSP_HIGHLIGHT_WRITE)
    assert_equal(bm_hls[1].kind, LSP_HIGHLIGHT_WRITE)
    assert_equal(bm_hls[2].kind, LSP_HIGHLIGHT_READ)

    # 4. B-IT5-2: top-level nested def inner() + shadowing isolation
    var sh_src = String(
        "def outer() -> Int:\n"
        "    var val = 10\n"
        "    def inner(val: Int) -> Int:\n"
        "        var inner_only = val + 1\n"
        "        return inner_only\n"
        "    var z = \n"
        "    return inner(val)\n"
    )
    var sh_li = FileLineIndex(sh_src)
    var sh_tree = parse_source(sh_src, PARSE_FULL)
    var sh_int = StringInterner()
    var sh_it = extract_item_tree_from_tree(FileId(UInt32(0)), sh_tree, sh_int)
    var sh_cl = compute_completions(
        String("/tmp/sh.mojo"),
        sh_src,
        sh_li,
        LspPosition(UInt32(5), UInt32(12)),
        sh_tree,
        sh_it,
        sh_int,
        ccache,
    )
    assert_true(_has_label(sh_cl.items, String("inner")))
    assert_false(_has_label(sh_cl.items, String("inner_only")))
    var sh_files = List[WorkspaceFileDoc]()
    sh_files.append(
        WorkspaceFileDoc(
            String("file:///tmp/sh.mojo"), String("/tmp/sh.mojo"), sh_src, True
        )
    )
    var outer_refs = compute_workspace_references(
        String("file:///tmp/sh.mojo"),
        sh_src,
        sh_li,
        LspPosition(UInt32(1), UInt32(9)),
        sh_files,
        True,
    )
    assert_equal(
        len(outer_refs), 2, "outer val refs must isolate to lines 1 and 6"
    )
    assert_equal(outer_refs[0].range.start.line, UInt32(1))
    assert_equal(outer_refs[1].range.start.line, UInt32(6))

    # 5. B-IT5-3: 0 / 1 / 2-newline EOF matrix
    var eof_0 = String("var abc = 1\nvar z = abc")
    var eof_1 = String("var abc = 1\nvar z = abc\n")
    var eof_2 = String("var abc = 1\nvar z = abc\n\n")
    var li0 = FileLineIndex(eof_0)
    var t0 = parse_source(eof_0, PARSE_FULL)
    var i0 = StringInterner()
    var it0 = extract_item_tree_from_tree(FileId(UInt32(0)), t0, i0)
    var hl0 = compute_document_highlight(
        eof_0, li0, LspPosition(UInt32(1), UInt32(11)), t0, it0, i0
    )
    assert_equal(len(hl0), 2, "0-newline EOF step-back must find abc")
    var li1 = FileLineIndex(eof_1)
    var t1 = parse_source(eof_1, PARSE_FULL)
    var i1 = StringInterner()
    var it1 = extract_item_tree_from_tree(FileId(UInt32(0)), t1, i1)
    assert_false(
        Bool(
            compute_hover_local(
                String("file:///tmp/e1.mojo"),
                t1,
                it1,
                i1,
                eof_1,
                li1,
                LspPosition(UInt32(2), UInt32(0)),
            )
        )
    )
    assert_equal(
        len(
            compute_document_highlight(
                eof_1, li1, LspPosition(UInt32(2), UInt32(0)), t1, it1, i1
            )
        ),
        0,
    )
    var li2 = FileLineIndex(eof_2)
    var t2 = parse_source(eof_2, PARSE_FULL)
    var i2 = StringInterner()
    var it2 = extract_item_tree_from_tree(FileId(UInt32(0)), t2, i2)
    assert_false(
        Bool(
            compute_hover_local(
                String("file:///tmp/e2.mojo"),
                t2,
                it2,
                i2,
                eof_2,
                li2,
                LspPosition(UInt32(3), UInt32(0)),
            )
        )
    )
    assert_equal(
        len(
            compute_document_highlight(
                eof_2, li2, LspPosition(UInt32(3), UInt32(0)), t2, it2, i2
            )
        ),
        0,
    )

    # 6. B-IT5-4: signatureHelp exclude_open_start=True (pick(1, |"hi")) and # loc| comment EOL
    var sig_src = String(
        "def pick(a: Int, b: String):\n"
        "    pass\n"
        "def caller():\n"
        '    pick(1, "hi")\n'
    )
    var sig_li = FileLineIndex(sig_src)
    var sig_tree = parse_source(sig_src, PARSE_FULL)
    var sig_int = StringInterner()
    var sig_it = extract_item_tree_from_tree(
        FileId(UInt32(0)), sig_tree, sig_int
    )
    var sh_q = compute_signature_help(
        sig_src,
        sig_li,
        LspPosition(UInt32(3), UInt32(12)),
        sig_tree,
        sig_it,
        sig_int,
    )
    assert_true(
        Bool(sh_q), "signatureHelp must succeed right before opening quote"
    )
    assert_equal(sh_q.value().active_parameter, 1)

    var cmt_src = String("def f():\n    var loc = 1\n    # loc\n")
    var cmt_li = FileLineIndex(cmt_src)
    var cmt_tree = parse_source(cmt_src, PARSE_FULL)
    var cmt_int = StringInterner()
    var cmt_it = extract_item_tree_from_tree(
        FileId(UInt32(0)), cmt_tree, cmt_int
    )
    var cmt_cl = compute_completions(
        String("/tmp/cmt.mojo"),
        cmt_src,
        cmt_li,
        LspPosition(UInt32(2), UInt32(9)),
        cmt_tree,
        cmt_it,
        cmt_int,
        ccache,
    )
    assert_equal(
        len(cmt_cl.items), 0, "completion at # loc| comment EOL must be empty"
    )

    # 7. Numeric/prefix literals: explicit assertions for 1..10, 1..e, f"...", and b"..."
    var np_src = String(
        "var rng = 1..10\n"
        'var s1 = b"hello"\n'
        'var s2 = f"world"\n'
        "var b = 1\n"
        "var f = 2\n"
        "var e = 3\n"
        "var r2 = 1..e\n"
    )
    var np_li = FileLineIndex(np_src)
    var np_tree = parse_source(np_src, PARSE_FULL)
    var np_int = StringInterner()
    var np_it = extract_item_tree_from_tree(FileId(UInt32(0)), np_tree, np_int)
    var b_hls = compute_document_highlight(
        np_src, np_li, LspPosition(UInt32(3), UInt32(4)), np_tree, np_it, np_int
    )
    assert_equal(len(b_hls), 1, 'b prefix in b"hello" must not match var b')
    var f_hls = compute_document_highlight(
        np_src, np_li, LspPosition(UInt32(4), UInt32(4)), np_tree, np_it, np_int
    )
    assert_equal(len(f_hls), 1, 'f prefix in f"world" must not match var f')
    var e_hls = compute_document_highlight(
        np_src, np_li, LspPosition(UInt32(5), UInt32(4)), np_tree, np_it, np_int
    )
    assert_equal(
        len(e_hls), 2, "1..e must stop before .. and highlight both var e and e"
    )
    assert_equal(e_hls[0].range.start.line, UInt32(5))
    assert_equal(e_hls[1].range.start.line, UInt32(6))
    var np_files = List[WorkspaceFileDoc]()
    np_files.append(
        WorkspaceFileDoc(
            String("file:///tmp/np.mojo"), String("/tmp/np.mojo"), np_src, True
        )
    )
    var np_idx = build_mention_index_snapshot(np_files)
    assert_equal(len(np_idx.candidate_uris(String("rng"))), 1)
    assert_equal(len(np_idx.candidate_uris(String("e"))), 1)
    assert_equal(len(np_idx.candidate_uris(String("hello"))), 0)
    assert_equal(len(np_idx.candidate_uris(String("world"))), 0)


def _nb_pub_has_diag_state(
    msgs: List[String], target_uri: String, expect_empty: Bool
) raises -> Bool:
    for i in range(len(msgs)):
        var res = parse_lsp_json_eager(msgs[i])
        if res.is_err():
            var e = res^.unsafe_take_error()
            _ = String(e)
            continue
        var doc = res^.unsafe_take_value()
        var root = doc.root()
        if (
            json_get_str(root, "method").or_else(String(""))
            != "textDocument/publishDiagnostics"
        ):
            continue
        var p_opt = json_get_object(root, "params")
        if not p_opt:
            continue
        var uri = json_get_str(p_opt.value(), "uri").or_else(String(""))
        if uri != target_uri:
            continue
        var d_opt = json_get_array(p_opt.value(), "diagnostics")
        if not d_opt:
            continue
        var n_diags = len(d_opt.value())
        if expect_empty and n_diags == 0:
            return True
        if not expect_empty and n_diags > 0:
            return True
    return False


def test_wave4_r3_regressions() raises:
    # 1. _promote_nested_fn_block must skip col-0 LF/CRLF continued strings and
    #    col-0 triple-quoted strings (for plain & backtick nested fns and struct methods).
    var sibling_src = String(
        "def outer():\n"
        "    def myfn():\n"
        "        pass\n"
        "    def `copy`():\n"
        "        pass\n"
    )
    var sibling_uri = String("file:///tmp/w4r3_other.mojo")
    var case_names = List[String]()
    var case_srcs = List[String]()
    var case_lines = List[UInt32]()
    var case_cols = List[UInt32]()
    var case_calls = List[UInt32]()
    var case_placeholders = List[String]()

    # (a) col-0 LF continued string + plain myfn / backtick `copy`
    case_names.append(String("lf_cont_myfn"))
    case_srcs.append(
        String(
            "def outer():\n"
            '    var s = "a\\\n'
            'loc"\n'
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_lines.append(UInt32(3))
    case_cols.append(UInt32(9))
    case_calls.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("lf_cont_copy"))
    case_srcs.append(
        String(
            "def outer():\n"
            '    var s = "a\\\n'
            'loc"\n'
            "    def `copy`():\n"
            "        pass\n"
            "    `copy`()\n"
            "def other():\n"
            "    var copy = 1\n"
        )
    )
    case_lines.append(UInt32(3))
    case_cols.append(UInt32(10))
    case_calls.append(UInt32(5))
    case_placeholders.append(String("copy"))

    # (b) col-0 CRLF continued string + plain myfn / backtick `copy`
    case_names.append(String("crlf_cont_myfn"))
    case_srcs.append(
        String(
            "def outer():\r\n"
            '    var s = "a\\\r\n'
            'loc"\r\n'
            "    def myfn():\r\n"
            "        pass\r\n"
            "    myfn()\r\n"
            "def other():\r\n"
            "    var myfn = 1\r\n"
        )
    )
    case_lines.append(UInt32(3))
    case_cols.append(UInt32(9))
    case_calls.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("crlf_cont_copy"))
    case_srcs.append(
        String(
            "def outer():\r\n"
            '    var s = "a\\\r\n'
            'loc"\r\n'
            "    def `copy`():\r\n"
            "        pass\r\n"
            "    `copy`()\r\n"
            "def other():\r\n"
            "    var copy = 1\r\n"
        )
    )
    case_lines.append(UInt32(3))
    case_cols.append(UInt32(10))
    case_calls.append(UInt32(5))
    case_placeholders.append(String("copy"))

    # (c) col-0 triple-quoted string + plain myfn / backtick `copy`
    case_names.append(String("triple_myfn"))
    case_srcs.append(
        String(
            "def outer():\n"
            '    var s = """a\n'
            'loc"""\n'
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_lines.append(UInt32(3))
    case_cols.append(UInt32(9))
    case_calls.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("triple_copy"))
    case_srcs.append(
        String(
            "def outer():\n"
            '    var s = """a\n'
            'loc"""\n'
            "    def `copy`():\n"
            "        pass\n"
            "    `copy`()\n"
            "def other():\n"
            "    var copy = 1\n"
        )
    )
    case_lines.append(UInt32(3))
    case_cols.append(UInt32(10))
    case_calls.append(UInt32(5))
    case_placeholders.append(String("copy"))

    # (d) inside a struct method after a continued string
    case_names.append(String("struct_cont_myfn"))
    case_srcs.append(
        String(
            "struct S:\n"
            "    def m(self):\n"
            '        var s = "a\\\n'
            'loc"\n'
            "        def myfn():\n"
            "            pass\n"
            "        myfn()\n"
            "    def other(self):\n"
            "        var myfn = 1\n"
        )
    )
    case_lines.append(UInt32(4))
    case_cols.append(UInt32(13))
    case_calls.append(UInt32(6))
    case_placeholders.append(String("myfn"))

    case_names.append(String("struct_cont_copy"))
    case_srcs.append(
        String(
            "struct S:\n"
            "    def m(self):\n"
            '        var s = "a\\\n'
            'loc"\n'
            "        def `copy`():\n"
            "            pass\n"
            "        `copy`()\n"
            "    def other(self):\n"
            "        var copy = 1\n"
        )
    )
    case_lines.append(UInt32(4))
    case_cols.append(UInt32(14))
    case_calls.append(UInt32(6))
    case_placeholders.append(String("copy"))

    for ci in range(len(case_names)):
        var cname = case_names[ci]
        var csrc = case_srcs[ci]
        var decl_pos = LspPosition(case_lines[ci], case_cols[ci])
        var call_ln = case_calls[ci]
        var cur_uri = String("file:///tmp/w4r3_", cname, ".mojo")
        var cur_path = String("/tmp/w4r3_", cname, ".mojo")
        var li = FileLineIndex(csrc)
        var tree = parse_source(csrc, PARSE_FULL)
        var interner = StringInterner()
        var itree = extract_item_tree_from_tree(
            FileId(UInt32(0)), tree, interner
        )

        var pr = prepare_rename(csrc, li, decl_pos, tree, itree, interner)
        assert_true(Bool(pr), String(cname, ": prepareRename must succeed"))
        assert_equal(pr.value().placeholder, case_placeholders[ci], cname)

        var hls = compute_document_highlight(
            csrc, li, decl_pos, tree, itree, interner
        )
        assert_equal(
            len(hls), 2, String(cname, ": highlight must isolate to decl+call")
        )
        assert_equal(hls[0].range.start.line, case_lines[ci], cname)
        assert_equal(hls[1].range.start.line, call_ln, cname)

        var files = List[WorkspaceFileDoc]()
        files.append(WorkspaceFileDoc(cur_uri, cur_path, csrc, True))
        files.append(
            WorkspaceFileDoc(
                sibling_uri, String("/tmp/w4r3_other.mojo"), sibling_src, True
            )
        )
        var refs = compute_workspace_references(
            cur_uri, csrc, li, decl_pos, files, True
        )
        assert_equal(len(refs), 2, String(cname, ": refs must stay isolated"))
        assert_equal(refs[0].file_path, cur_uri, cname)
        assert_equal(refs[1].file_path, cur_uri, cname)
        assert_equal(refs[0].range.start.line, case_lines[ci], cname)
        assert_equal(refs[1].range.start.line, call_ln, cname)

        var ren = compute_rename(
            cur_uri, csrc, li, decl_pos, String("zzz"), files
        )
        assert_true(Bool(ren[0]), String(cname, ": rename failed: ", ren[1]))
        var wedit = ren[0].value().copy()
        assert_equal(
            len(wedit.uris),
            1,
            String(cname, ": rename must not leak cross-file"),
        )
        assert_equal(wedit.uris[0], cur_uri, cname)
        assert_equal(
            len(wedit.edits[0]),
            2,
            String(cname, ": rename must include decl+call only"),
        )
        assert_equal(wedit.edits[0][0].range.start.line, case_lines[ci], cname)
        assert_equal(wedit.edits[0][1].range.start.line, call_ln, cname)

    # 2. Notebook cell Mojo -> non-Mojo transition emits empty publishDiagnostics
    #    while keeping cell URI in cell_to_notebook (both via didOpen and kind 2 -> 1).
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var flip_nb = String("file:///tmp/w4r3_flip.ipynb")
    var f0 = String("vscode-notebook-cell:/tmp/w4r3_flip.ipynb#f0")
    var f1 = String("vscode-notebook-cell:/tmp/w4r3_flip.ipynb#f1")
    var f2 = String("vscode-notebook-cell:/tmp/w4r3_flip.ipynb#f2")
    var flip_open = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{'
                '"notebookDocument":{"uri":"'
            ),
            flip_nb,
            (
                '","notebookType":"jupyter-notebook","version":1,'
                '"cells":['
                '{"kind":2,"document":"'
            ),
            f0,
            '"},{"kind":2,"document":"',
            f1,
            '"},{"kind":2,"document":"',
            f2,
            '"}]},"cellTextDocuments":[{"uri":"',
            f0,
            (
                '","languageId":"mojo","version":1,"text":"var x0: Int ='
                ' \\"err0\\""},{"uri":"'
            ),
            f1,
            (
                '","languageId":"mojo","version":1,"text":"var x1: Int ='
                ' \\"err1\\""},{"uri":"'
            ),
            f2,
            '","languageId":"mojo","version":1,"text":"var ok2 = 1"}]}}',
        )
    )
    assert_true(
        _nb_pub_has_diag_state(flip_open, f0, False), "f0 initial error diag"
    )
    assert_true(
        _nb_pub_has_diag_state(flip_open, f1, False), "f1 initial error diag"
    )

    # (a) Mojo -> Python via cells.structure.array + didOpen
    var flip_py_out = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{'
                '"notebookDocument":{"uri":"'
            ),
            flip_nb,
            (
                '","version":2},'
                '"change":{"cells":{"structure":{'
                '"array":{"start":0,"deleteCount":1,"cells":[{"kind":2,"document":"'
            ),
            f0,
            '"}]},"didOpen":[{"uri":"',
            f0,
            '","languageId":"python","version":2,"text":"x0 = 1"}]}}}}}',
        )
    )
    assert_true(
        _nb_pub_has_diag_state(flip_py_out, f0, True),
        "flipping Mojo cell to Python must emit empty publishDiagnostics",
    )
    assert_true(
        f0 in srv.cell_to_notebook,
        "flipped Python cell stays in cell_to_notebook",
    )
    assert_true(
        _nb_pub_has_diag_state(flip_py_out, f1, False),
        "f1 keeps its error diag",
    )

    # (b) kind: 2 -> kind: 1 (markdown) without didOpen
    var flip_md_out = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{'
                '"notebookDocument":{"uri":"'
            ),
            flip_nb,
            (
                '","version":3},'
                '"change":{"cells":{"structure":{'
                '"array":{"start":1,"deleteCount":1,"cells":[{"kind":1,"document":"'
            ),
            f1,
            '"}]}}}}}}',
        )
    )
    assert_true(
        _nb_pub_has_diag_state(flip_md_out, f1, True),
        "flipping Mojo cell kind 2 -> 1 must emit empty publishDiagnostics",
    )
    assert_true(
        f1 in srv.cell_to_notebook, "markdown cell stays in cell_to_notebook"
    )

    # Flipping kind: 1 -> kind: 2 restores text & diagnostics
    var flip_back_out = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{'
                '"notebookDocument":{"uri":"'
            ),
            flip_nb,
            (
                '","version":4},'
                '"change":{"cells":{"structure":{'
                '"array":{"start":1,"deleteCount":1,"cells":[{"kind":2,"document":"'
            ),
            f1,
            '"}]}}}}}}',
        )
    )
    assert_true(
        _nb_pub_has_diag_state(flip_back_out, f1, False),
        "flipping cell back kind 1 -> 2 must restore diagnostics",
    )
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{'
                '"notebookDocument":{"uri":"'
            ),
            flip_nb,
            '"},"cellTextDocuments":[{"uri":"',
            f0,
            '"},{"uri":"',
            f1,
            '"},{"uri":"',
            f2,
            '"}]}}',
        )
    )

    # 3. Unclosed notebook re-open [c0, c1] -> [c2] emits empty publishDiagnostics
    #    for dropped c0 and c1.
    var ro_nb = String("file:///tmp/w4r3_reopen.ipynb")
    var rc0 = String("vscode-notebook-cell:/tmp/w4r3_reopen.ipynb#c0")
    var rc1 = String("vscode-notebook-cell:/tmp/w4r3_reopen.ipynb#c1")
    var rc2 = String("vscode-notebook-cell:/tmp/w4r3_reopen.ipynb#c2")
    var ro_open1 = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{'
                '"notebookDocument":{"uri":"'
            ),
            ro_nb,
            (
                '","notebookType":"jupyter-notebook","version":1,'
                '"cells":[{"kind":2,"document":"'
            ),
            rc0,
            '"},{"kind":2,"document":"',
            rc1,
            '"}]},"cellTextDocuments":[{"uri":"',
            rc0,
            (
                '","languageId":"mojo","version":1,"text":"var a: Int ='
                ' \\"e0\\""},{"uri":"'
            ),
            rc1,
            (
                '","languageId":"mojo","version":1,"text":"var b: Int ='
                ' \\"e1\\""}]}}'
            ),
        )
    )
    assert_true(_nb_pub_has_diag_state(ro_open1, rc0, False))
    assert_true(_nb_pub_has_diag_state(ro_open1, rc1, False))
    var ro_open2 = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{'
                '"notebookDocument":{"uri":"'
            ),
            ro_nb,
            (
                '","notebookType":"jupyter-notebook","version":2,'
                '"cells":[{"kind":2,"document":"'
            ),
            rc2,
            '"}]},"cellTextDocuments":[{"uri":"',
            rc2,
            '","languageId":"mojo","version":1,"text":"var ok = 2"}]}}',
        )
    )
    assert_true(
        _nb_pub_has_diag_state(ro_open2, rc0, True),
        "unclosed re-open must clear dropped cell c0 diagnostics",
    )
    assert_true(
        _nb_pub_has_diag_state(ro_open2, rc1, True),
        "unclosed re-open must clear dropped cell c1 diagnostics",
    )
    assert_false(rc0 in srv.cell_to_notebook)
    assert_false(rc1 in srv.cell_to_notebook)
    assert_true(rc2 in srv.cell_to_notebook)
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{'
                '"notebookDocument":{"uri":"'
            ),
            ro_nb,
            '"},"cellTextDocuments":[{"uri":"',
            rc2,
            '"}]}}',
        )
    )

    # Overlapping unclosed re-open [oc0, oc1] -> [oc0] clears only dropped oc1
    var ov_nb = String("file:///tmp/w4r3_ov.ipynb")
    var oc0 = String("vscode-notebook-cell:/tmp/w4r3_ov.ipynb#oc0")
    var oc1 = String("vscode-notebook-cell:/tmp/w4r3_ov.ipynb#oc1")
    var ov_open1 = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{'
                '"notebookDocument":{"uri":"'
            ),
            ov_nb,
            (
                '","notebookType":"jupyter-notebook","version":1,'
                '"cells":[{"kind":2,"document":"'
            ),
            oc0,
            '"},{"kind":2,"document":"',
            oc1,
            '"}]},"cellTextDocuments":[{"uri":"',
            oc0,
            (
                '","languageId":"mojo","version":1,"text":"var a: Int ='
                ' \\"oe0\\""},{"uri":"'
            ),
            oc1,
            (
                '","languageId":"mojo","version":1,"text":"var b: Int ='
                ' \\"oe1\\""}]}}'
            ),
        )
    )
    assert_true(_nb_pub_has_diag_state(ov_open1, oc0, False))
    assert_true(_nb_pub_has_diag_state(ov_open1, oc1, False))
    var ov_open2 = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{'
                '"notebookDocument":{"uri":"'
            ),
            ov_nb,
            (
                '","notebookType":"jupyter-notebook","version":2,'
                '"cells":[{"kind":2,"document":"'
            ),
            oc0,
            '"}]},"cellTextDocuments":[{"uri":"',
            oc0,
            '","languageId":"mojo","version":2,"text":"var ok0 = 0"}]}}',
        )
    )
    assert_true(
        _nb_pub_has_diag_state(ov_open2, oc1, True),
        "overlapping unclosed re-open must clear dropped oc1 diagnostics",
    )
    assert_false(oc1 in srv.cell_to_notebook)
    assert_true(oc0 in srv.cell_to_notebook)
    _ = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{'
                '"notebookDocument":{"uri":"'
            ),
            ov_nb,
            '"},"cellTextDocuments":[{"uri":"',
            oc0,
            '"}]}}',
        )
    )


def test_wave4_r4_regressions() raises:
    var sibling_src = String(
        "def outer():\n"
        "    def myfn():\n"
        "        pass\n"
        "    def `copy`():\n"
        "        pass\n"
        "    def mid():\n"
        "        pass\n"
        "    var myvar = 1\n"
    )
    var sibling_uri = String("file:///tmp/w4r4_other.mojo")
    var case_names = List[String]()
    var case_srcs = List[String]()
    var case_dlines = List[UInt32]()
    var case_dcols = List[UInt32]()
    var case_clines = List[UInt32]()
    var case_ccols = List[UInt32]()
    var case_placeholders = List[String]()

    # 1. Outer fn with col-0 multiline header closing line (`) -> None:`, `):`, `async def`, backtick)
    case_names.append(String("ml_hdr_cont_myfn"))
    case_srcs.append(
        String(
            "def outer(\n"
            "    a: Int,\n"
            ") -> None:\n"
            '    var s = "a\\\n'
            'loc"\n'
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(5))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(7))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("ml_hdr_no_ret_myfn"))
    case_srcs.append(
        String(
            "def outer(\n"
            "    a: Int,\n"
            "):\n"
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(3))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(5))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("ml_hdr_async_myfn"))
    case_srcs.append(
        String(
            "async def outer(\n"
            "    a: Int,\n"
            ") -> None:\n"
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(3))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(5))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("ml_hdr_bt_copy"))
    case_srcs.append(
        String(
            "def outer(\n"
            "    a: Int,\n"
            ") -> None:\n"
            '    var s = "a\\\n'
            'loc"\n'
            "    def `copy`():\n"
            "        pass\n"
            "    `copy`()\n"
            "def other():\n"
            "    var copy = 1\n"
        )
    )
    case_dlines.append(UInt32(5))
    case_dcols.append(UInt32(10))
    case_clines.append(UInt32(7))
    case_ccols.append(UInt32(6))
    case_placeholders.append(String("copy"))

    case_names.append(String("ml_hdr_cont_in_hdr_and_body"))
    case_srcs.append(
        String(
            "def outer(\n"
            '    a: String = "x\\\n'
            '    y",\n'
            ") -> None:\n"
            '    var s = "a\\\n'
            'loc"\n'
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(6))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(8))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("ml_hdr_col0_param_cont"))
    case_srcs.append(
        String(
            "def outer(\n"
            '    a: String = "x\\\n'
            'y",\n'
            ") -> None:\n"
            '    var s = "a\\\n'
            'loc"\n'
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(6))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(8))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    # Control: outer header line starting with `def` and containing continued string must NOT be skipped
    case_names.append(String("ml_hdr_col0_str_default_ctrl"))
    case_srcs.append(
        String(
            'def outer(a: String = "x\\\n'
            'y"):\n'
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(2))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(4))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    # 2. Col-0 continued / triple-quoted strings between nested-fn decl and call (1-level & 2-level)
    case_names.append(String("cont_between_myfn"))
    case_srcs.append(
        String(
            "def outer():\n"
            "    def myfn():\n"
            "        pass\n"
            '    var s = "a\\\n'
            'loc"\n'
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(1))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(5))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("trip_between_myfn"))
    case_srcs.append(
        String(
            "def outer():\n"
            "    def myfn():\n"
            "        pass\n"
            '    var s = """a\n'
            'loc"""\n'
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(1))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(5))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("mid_2level_cont_between"))
    case_srcs.append(
        String(
            "def outer():\n"
            "    def mid():\n"
            '        var s = "a\\\n'
            'loc"\n'
            "        def inner():\n"
            "            pass\n"
            "        inner()\n"
            "    mid()\n"
            "def other():\n"
            "    var mid = 1\n"
        )
    )
    case_dlines.append(UInt32(1))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(7))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("mid"))

    case_names.append(String("mid_2level_trip_between"))
    case_srcs.append(
        String(
            "def outer():\n"
            "    def mid():\n"
            '        var s = """a\n'
            'loc"""\n'
            "        def inner():\n"
            "            pass\n"
            "        inner()\n"
            "    mid()\n"
            "def other():\n"
            "    var mid = 1\n"
        )
    )
    case_dlines.append(UInt32(1))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(7))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("mid"))

    # 3. Unindented col-0 opening quote inside parens
    case_names.append(String("paren_col0_cont"))
    case_srcs.append(
        String(
            "def outer():\n"
            "    var s = (\n"
            '"a\\\n'
            'loc"\n'
            "    )\n"
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(5))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(7))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    case_names.append(String("paren_col0_trip"))
    case_srcs.append(
        String(
            "def outer():\n"
            "    var s = (\n"
            '"""a\n'
            'loc"""\n'
            "    )\n"
            "    def myfn():\n"
            "        pass\n"
            "    myfn()\n"
            "def other():\n"
            "    var myfn = 1\n"
        )
    )
    case_dlines.append(UInt32(5))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(7))
    case_ccols.append(UInt32(5))
    case_placeholders.append(String("myfn"))

    # 4. Col-0 continued string between `var` decl and use (`p_var_between`)
    case_names.append(String("var_between_cont"))
    case_srcs.append(
        String(
            "def outer():\n"
            "    var myvar = 1\n"
            '    var t = "b\\\n'
            'loc2"\n'
            "    var y = myvar\n"
            "def other():\n"
            "    var myvar = 2\n"
        )
    )
    case_dlines.append(UInt32(1))
    case_dcols.append(UInt32(9))
    case_clines.append(UInt32(4))
    case_ccols.append(UInt32(13))
    case_placeholders.append(String("myvar"))

    for ci in range(len(case_names)):
        var cname = case_names[ci]
        var csrc = case_srcs[ci]
        var cur_uri = String("file:///tmp/w4r4_", cname, ".mojo")
        var cur_path = String("/tmp/w4r4_", cname, ".mojo")
        var li = FileLineIndex(csrc)
        var tree = parse_source(csrc, PARSE_FULL)
        var interner = StringInterner()
        var itree = extract_item_tree_from_tree(
            FileId(UInt32(0)), tree, interner
        )
        var files = List[WorkspaceFileDoc]()
        files.append(WorkspaceFileDoc(cur_uri, cur_path, csrc, True))
        files.append(
            WorkspaceFileDoc(
                sibling_uri, String("/tmp/w4r4_other.mojo"), sibling_src, True
            )
        )

        for side in range(2):
            var pos = LspPosition(
                case_dlines[ci] if side == 0 else case_clines[ci],
                case_dcols[ci] if side == 0 else case_ccols[ci],
            )
            var label = String(cname, " (decl)" if side == 0 else " (call)")
            var pr = prepare_rename(csrc, li, pos, tree, itree, interner)
            assert_true(Bool(pr), String(label, ": prepareRename must succeed"))
            assert_equal(pr.value().placeholder, case_placeholders[ci], label)

            var hls = compute_document_highlight(
                csrc, li, pos, tree, itree, interner
            )
            assert_equal(len(hls), 2, String(label, ": highlight must isolate"))
            assert_equal(hls[0].range.start.line, case_dlines[ci], label)
            assert_equal(hls[1].range.start.line, case_clines[ci], label)

            var refs = compute_workspace_references(
                cur_uri, csrc, li, pos, files, True
            )
            assert_equal(len(refs), 2, String(label, ": refs must isolate"))
            assert_equal(refs[0].file_path, cur_uri, label)
            assert_equal(refs[1].file_path, cur_uri, label)
            assert_equal(refs[0].range.start.line, case_dlines[ci], label)
            assert_equal(refs[1].range.start.line, case_clines[ci], label)

            var ren = compute_rename(
                cur_uri, csrc, li, pos, String("zzz"), files
            )
            assert_true(
                Bool(ren[0]), String(label, ": rename failed: ", ren[1])
            )
            var wedit = ren[0].value().copy()
            assert_equal(
                len(wedit.uris), 1, String(label, ": rename must not leak")
            )
            assert_equal(wedit.uris[0], cur_uri, label)
            assert_equal(
                len(wedit.edits[0]),
                2,
                String(label, ": rename must include decl+call only"),
            )
            assert_equal(
                wedit.edits[0][0].range.start.line, case_dlines[ci], label
            )
            assert_equal(
                wedit.edits[0][1].range.start.line, case_clines[ci], label
            )


def test_wave4_r5_regressions() raises:
    # Wave 4 R5: `scan_block_locals` nested-fn body skip must advance
    # multiline/continued string state before checking indent so col-0 and
    # same-indent strings inside a nested `def` cannot leak nested bindings or
    # member types into the enclosing function/method scope.
    var names = List[String]()
    var srcs = List[String]()
    var cursor_needles = List[String]()
    var forbidden_labels = List[List[String]]()
    var required_labels = List[List[String]]()
    var dot_leak_cases = List[Bool]()

    # 1. Col-0 triple-quoted string inside parens
    names.append(String("col0_paren_trip"))
    srcs.append(
        String(
            "def outer():\n"
            "    def helper():\n"
            "        var s = (\n"
            '"""a\n'
            'b"""\n'
            "        )\n"
            "        def leaked_fn():\n"
            "            pass\n"
            "        var leaked_xyz = 1\n"
            "        _ = s\n"
            "        leaked_fn()\n"
            "        _ = leaked_xyz\n"
            "    helper()\n"
            "    var outer_after = 1\n"
            "    _ = lea\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn"), String("leaked_xyz")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 2. Col-0 backslash-continued string inside parens
    names.append(String("col0_paren_cont"))
    srcs.append(
        String(
            "def outer():\n"
            "    def helper():\n"
            "        var s = (\n"
            '"a\\\n'
            'b"\n'
            "        )\n"
            "        def leaked_fn():\n"
            "            pass\n"
            "        var leaked_xyz = 1\n"
            "        _ = s\n"
            "        leaked_fn()\n"
            "        _ = leaked_xyz\n"
            "    helper()\n"
            "    var outer_after = 1\n"
            "    _ = lea\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn"), String("leaked_xyz")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 3. Same-indent col-4 triple-quoted string inside parens
    names.append(String("col4_same_indent_trip"))
    srcs.append(
        String(
            "def outer():\n"
            "    def helper():\n"
            "        var s = (\n"
            '    """a\n'
            '    b"""\n'
            "        )\n"
            "        def leaked_fn():\n"
            "            pass\n"
            "        var leaked_xyz = 1\n"
            "        _ = s\n"
            "        leaked_fn()\n"
            "        _ = leaked_xyz\n"
            "    helper()\n"
            "    var outer_after = 1\n"
            "    _ = lea\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn"), String("leaked_xyz")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 4. Same-indent col-4 backslash-continued string inside parens
    names.append(String("col4_same_indent_cont"))
    srcs.append(
        String(
            "def outer():\n"
            "    def helper():\n"
            "        var s = (\n"
            '    "a\\\n'
            '    b"\n'
            "        )\n"
            "        def leaked_fn():\n"
            "            pass\n"
            "        var leaked_xyz = 1\n"
            "        _ = s\n"
            "        leaked_fn()\n"
            "        _ = leaked_xyz\n"
            "    helper()\n"
            "    var outer_after = 1\n"
            "    _ = lea\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn"), String("leaked_xyz")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 5. Raw triple-quoted string with backslash and CRLF line endings
    names.append(String("col0_raw_trip_crlf"))
    srcs.append(
        String(
            "def outer():\r\n"
            "    def helper():\r\n"
            "        var s = (\r\n"
            'r"""a\\\r\n'
            'b"""\r\n'
            "        )\r\n"
            "        def leaked_fn():\r\n"
            "            pass\r\n"
            "        _ = s\r\n"
            "        leaked_fn()\r\n"
            "    helper()\r\n"
            "    var outer_after = 1\r\n"
            "    _ = lea\r\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 6. Single-quoted raw continued string with CRLF line endings
    names.append(String("col0_raw_single_cont_crlf"))
    srcs.append(
        String(
            "def outer():\r\n"
            "    def helper():\r\n"
            "        var s = (\r\n"
            "r'a\\\r\n"
            "b'\r\n"
            "        )\r\n"
            "        def leaked_fn():\r\n"
            "            pass\r\n"
            "        _ = s\r\n"
            "        leaked_fn()\r\n"
            "    helper()\r\n"
            "    var outer_after = 1\r\n"
            "    _ = lea\r\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 7. Closed string followed by open continued string on same line
    names.append(String("col0_closed_plus_open_cont"))
    srcs.append(
        String(
            "def outer():\n"
            "    def helper():\n"
            "        var s = (\n"
            '"a" "b\\\n'
            'c"\n'
            "        )\n"
            "        def leaked_fn():\n"
            "            pass\n"
            "        _ = s\n"
            "        leaked_fn()\n"
            "    helper()\n"
            "    var outer_after = 1\n"
            "    _ = lea\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 8. Backtick-quoted nested function `def `copy`():`
    names.append(String("col0_trip_backtick_copy"))
    srcs.append(
        String(
            "def outer():\n"
            "    def helper():\n"
            "        var s = (\n"
            '"""a\n'
            'b"""\n'
            "        )\n"
            "        def `copy`():\n"
            "            pass\n"
            "        _ = s\n"
            "        `copy`()\n"
            "    helper()\n"
            "    var outer_after = 1\n"
            "    _ = cop\n"
        )
    )
    cursor_needles.append(String("_ = cop"))
    forbidden_labels.append([String("copy")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 9. Struct method with nested fn containing col-0 triple-quoted string
    names.append(String("struct_method_col0_trip"))
    srcs.append(
        String(
            "struct Outer:\n"
            "    def method(self):\n"
            "        def helper():\n"
            "            var s = (\n"
            '"""a\n'
            'b"""\n'
            "            )\n"
            "            def leaked_fn():\n"
            "                pass\n"
            "            var leaked_xyz = 1\n"
            "            _ = s\n"
            "            leaked_fn()\n"
            "            _ = leaked_xyz\n"
            "        helper()\n"
            "        var outer_after = 1\n"
            "        _ = lea\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn"), String("leaked_xyz")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(False)

    # 10. Member-access leak (`leaked_box.` must not expose `secret_field`)
    names.append(String("col0_trip_member_leak"))
    srcs.append(
        String(
            "struct SecretBox:\n"
            "    var secret_field: Int\n"
            "    def __init__(out self):\n"
            "        self.secret_field = 1\n"
            "def outer():\n"
            "    def helper():\n"
            "        var s = (\n"
            '"""a\n'
            'b"""\n'
            "        )\n"
            "        var leaked_box = SecretBox()\n"
            "        _ = s\n"
            "        _ = leaked_box\n"
            "    helper()\n"
            "    var outer_after = 1\n"
            "    leaked_box.\n"
        )
    )
    cursor_needles.append(String("leaked_box."))
    forbidden_labels.append([String("leaked_box")])
    required_labels.append([String("helper"), String("outer_after")])
    dot_leak_cases.append(True)

    # 11. Control: outer-scope `var outer_s = """...` immediately after nested fn must NOT be swallowed
    names.append(String("outer_var_opens_ml_after_nested"))
    srcs.append(
        String(
            "def outer():\n"
            "    def helper():\n"
            "        def leaked_fn():\n"
            "            pass\n"
            "        leaked_fn()\n"
            '    var outer_s = """hello\n'
            'world"""\n'
            "    var outer_after = 1\n"
            "    _ = lea\n"
        )
    )
    cursor_needles.append(String("_ = lea"))
    forbidden_labels.append([String("leaked_fn")])
    required_labels.append(
        [String("helper"), String("outer_s"), String("outer_after")]
    )
    dot_leak_cases.append(False)

    var bimg = _load_cached_base_image()
    for ci in range(len(names)):
        var cname = names[ci]
        var csrc = srcs[ci]
        var needle = cursor_needles[ci]
        var n_pos = csrc.rfind(needle)
        assert_true(Bool(n_pos), String(cname, ": needle not found"))
        var cursor = n_pos.value() + needle.byte_length()
        var binfo = extract_enclosing_block_slice(csrc, cursor)
        var locals = scan_block_locals(csrc, binfo[0], cursor, binfo[3])
        for fi in range(len(forbidden_labels[ci])):
            var bad = forbidden_labels[ci][fi]
            var found_bad = False
            for li_idx in range(len(locals)):
                if locals[li_idx].name == bad:
                    found_bad = True
                    break
            assert_false(
                found_bad,
                String(cname, ": leaked local binding '", bad, "'"),
            )
        for ri in range(len(required_labels[ci])):
            var req = required_labels[ci][ri]
            var found_req = False
            for li_idx in range(len(locals)):
                if locals[li_idx].name == req:
                    found_req = True
                    break
            assert_true(
                found_req,
                String(cname, ": missing expected outer binding '", req, "'"),
            )

        var li = FileLineIndex(csrc)
        var pos = li.utf16_pos(csrc, UInt32(cursor))
        var tree = parse_source(csrc, PARSE_FULL)
        var interner = StringInterner()
        var itree = extract_item_tree_from_tree(
            FileId(UInt32(0)), tree, interner
        )
        var cache = CompletionCache()
        var hooks = CompletionHooks()
        var clist = compute_completions(
            String("/tmp/w4r5_", cname, ".mojo"),
            csrc,
            li,
            pos,
            tree,
            itree,
            interner,
            cache,
            bimg,
            hooks=hooks,
        )
        ref items = clist.items
        if dot_leak_cases[ci]:
            assert_false(
                _has_label(items, String("secret_field")),
                String(cname, ": leaked member 'secret_field'"),
            )
        else:
            for fi in range(len(forbidden_labels[ci])):
                var bad = forbidden_labels[ci][fi]
                assert_false(
                    _has_label(items, bad),
                    String(cname, ": leaked completion item '", bad, "'"),
                )


def _m4_write_file(path: String, content: String) raises:
    with open(path, "w") as f:
        f.write(content)


def _m4_rm_file(path: String):
    try:
        remove(path)
    except err:
        _ = String(err)


def _m4_rm_dir(path: String):
    try:
        rmdir(path)
    except err:
        _ = String(err)


def _m4_count_cap_keys(resp_json: String) raises -> Int:
    var doc = _unwrap_ok_eager(parse_lsp_json_eager(resp_json), String("invalid JSON response: ", resp_json))
    var res_opt = json_get_object(doc.root(), "result")
    assert_true(Bool(res_opt), String("missing result: ", resp_json))
    var caps_opt = json_get_object(res_opt.value(), "capabilities")
    assert_true(Bool(caps_opt), String("missing capabilities: ", resp_json))
    return len(caps_opt.value())


def _m4_has_method(frames: List[String], method: String) -> Bool:
    var needle = String('"method":"', method, '"')
    for i in range(len(frames)):
        if needle in frames[i]:
            return True
    return False


def _m4_extract_result_json(resp_json: String) raises -> String:
    var doc = _unwrap_ok_eager(parse_lsp_json_eager(resp_json), String("invalid JSON: ", resp_json))
    assert_false(
        Bool(doc.root().get("error")),
        String("unexpected RPC error: ", resp_json),
    )
    var r_opt = doc.root().get("result")
    assert_true(Bool(r_opt), String("missing result: ", resp_json))
    return serialize_json_view(r_opt.value())


def test_sota_cli_flags_and_doctor() raises:
    var usage = lsp_v4_usage_text()
    var saw_aligned_disable = False
    for line in usage.splitlines():
        if line.startswith("  --disable-prebuilt-packages"):
            saw_aligned_disable = True
            break
    assert_true(saw_aligned_disable, usage)
    assert_true("--stdio" in usage, usage)
    assert_true("--compat-upstream" in usage, usage)
    assert_true("--log-level" in usage, usage)
    assert_true("--doctor" in usage, usage)
    assert_true("--json" in usage, usage)

    var args_ok = List[String]()
    args_ok.append(String("--stdio"))
    args_ok.append(String("--compat-upstream"))
    args_ok.append(String("--log-level"))
    args_ok.append(String("debug"))
    args_ok.append(String("--max-workspace-files"))
    args_ok.append(String("42"))
    args_ok.append(String("--doctor"))
    args_ok.append(String("/tmp/m4_doc_ws"))
    args_ok.append(String("--json"))
    var parsed = parse_lsp_v4_cli_args(args_ok)
    assert_true(parsed.ok, parsed.error_message)
    assert_true(parsed.config.compat_upstream)
    assert_equal(parsed.config.log_level, LOG_LEVEL_DEBUG)
    assert_equal(parsed.config.max_workspace_files, 42)
    assert_true(parsed.config.has_max_workspace_files)
    assert_true(parsed.config.doctor_mode)
    assert_equal(parsed.config.doctor_dir, String("/tmp/m4_doc_ws"))
    assert_true(parsed.config.doctor_json)

    var args_eq = List[String]()
    args_eq.append(String("--log-level=warn"))
    args_eq.append(String("--doctor=/tmp/m4_eq"))
    var peq = parse_lsp_v4_cli_args(args_eq)
    assert_true(peq.ok, peq.error_message)
    assert_equal(peq.config.log_level, LOG_LEVEL_WARN)
    assert_equal(peq.config.doctor_dir, String("/tmp/m4_eq"))
    assert_false(peq.config.has_max_workspace_files)

    var args_bad = List[String]()
    args_bad.append(String("--log-level"))
    args_bad.append(String("bogus"))
    var pbad = parse_lsp_v4_cli_args(args_bad)
    assert_false(pbad.ok)
    assert_equal(pbad.exit_code, 2)

    var args_miss = List[String]()
    args_miss.append(String("--log-level"))
    var pmiss = parse_lsp_v4_cli_args(args_miss)
    assert_false(pmiss.ok)
    assert_equal(pmiss.exit_code, 2)

    var ws = String("/tmp/mo_lsp_m4_doctor_", perf_counter_ns())
    mkdir(ws)
    var dj = run_doctor(workspace_dir=ws, json_output=True)
    var dt = run_doctor(workspace_dir=ws, json_output=False)
    assert_true("mo-lsp doctor" in dt[1], dt[1])
    var dp_doc = _unwrap_ok_eager(parse_lsp_json_eager(dj[1]), dj[1])
    var req_keys = List[String]()
    req_keys.append(String("capabilityProfile"))
    req_keys.append(String("configFile"))
    req_keys.append(String("healthy"))
    req_keys.append(String("includeRoots"))
    req_keys.append(String("moimgCachePath"))
    req_keys.append(String("moimgCacheState"))
    req_keys.append(String("moimgMmapUs"))
    req_keys.append(String("mojoPath"))
    req_keys.append(String("stdMojoc"))
    req_keys.append(String("version"))
    req_keys.append(String("workspace"))
    for i in range(len(req_keys)):
        assert_true(
            Bool(dp_doc.root().get(req_keys[i])),
            String("missing doctor key: ", req_keys[i], " in ", dj[1]),
        )
    var dmiss = run_doctor(
        workspace_dir=String(ws, "_missing_dir"), json_output=True
    )
    assert_equal(dmiss[0], 1)
    _m4_rm_dir(ws)


def test_sota_capability_negotiation() raises:
    var bimg = _load_cached_base_image()

    # Bare init -> 18 legacy keys.
    var cfg1 = LspV4CliConfig()
    cfg1.disable_prebuilt_packages = True
    var s1 = LspServerV4(cfg1^, bimg)
    var o1 = s1.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    assert_equal(_m4_count_cap_keys(o1[0]), 18)
    assert_false('"callHierarchyProvider"' in o1[0], o1[0])
    assert_false('"typeDefinitionProvider"' in o1[0], o1[0])

    # Empty capabilities -> 18 legacy keys.
    var cfg2 = LspV4CliConfig()
    cfg2.disable_prebuilt_packages = True
    var s2 = LspServerV4(cfg2^, bimg)
    var o2 = s2.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}'
        )
    )
    assert_equal(_m4_count_cap_keys(o2[0]), 18)

    # All-false modern bool caps -> 18 legacy keys.
    var cfg3 = LspV4CliConfig()
    cfg3.disable_prebuilt_packages = True
    var s3 = LspServerV4(cfg3^, bimg)
    var o3 = s3.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{"window":{"workDoneProgress":false},"workspace":{"workspaceFolders":false}}}}'
        )
    )
    assert_equal(_m4_count_cap_keys(o3[0]), 18)

    # clientInfo present -> 29 modern keys.
    var cfg4 = LspV4CliConfig()
    cfg4.disable_prebuilt_packages = True
    var s4 = LspServerV4(cfg4^, bimg)
    var o4 = s4.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"neovim"}}}'
        )
    )
    assert_equal(_m4_count_cap_keys(o4[0]), 29)
    assert_true('"callHierarchyProvider":true' in o4[0], o4[0])
    assert_true('"codeActionKinds"' in o4[0], o4[0])
    assert_true('"retriggerCharacters":[",",")"]' in o4[0], o4[0])
    assert_true('"workspaceFolders"' in o4[0], o4[0])

    # Single modern cap without clientInfo -> 29 modern keys.
    var cfg5 = LspV4CliConfig()
    cfg5.disable_prebuilt_packages = True
    var s5 = LspServerV4(cfg5^, bimg)
    var o5 = s5.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{"textDocument":{"callHierarchy":{}}}}}'
        )
    )
    assert_equal(_m4_count_cap_keys(o5[0]), 29)

    # --compat-upstream overrides clientInfo AND --extended-capabilities -> 18 legacy keys & no "code".
    var cfg6 = LspV4CliConfig()
    cfg6.disable_prebuilt_packages = True
    cfg6.extended_capabilities = True
    cfg6.compat_upstream = True
    var s6 = LspServerV4(cfg6^, bimg)
    var o6 = s6.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"vscode"},"capabilities":{"window":{"workDoneProgress":true}}}}'
        )
    )
    assert_equal(_m4_count_cap_keys(o6[0]), 18)
    var d6 = s6.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"test:///c6.mojo","languageId":"mojo","version":1,"text":"def'
            ' f() -> Int:\\n    var x = 1\\n"}}}'
        )
    )
    assert_equal(len(d6), 1)
    assert_false('"code":' in d6[0], d6[0])


def test_sota_deferred_roots_config_and_folders() raises:
    var bimg = _load_cached_base_image()
    var base = String("/tmp/mo_lsp_m4_roots_", perf_counter_ns())
    var ws1 = String(base, "_ws1")
    var ws1_src = String(ws1, "/src")
    var ws1_pkgs = String(ws1, "/packages")
    var ws2 = String(base, "_ws2")
    var ws2_src = String(ws2, "/src")
    var cfg_path = String(ws1, "/mo-lsp.json")
    mkdir(ws1)
    mkdir(ws1_src)
    mkdir(ws1_pkgs)
    mkdir(ws2)
    mkdir(ws2_src)
    _m4_write_file(
        cfg_path,
        String(
            '{"codeLens":{"enabled":false},"inlayHints":{"ownershipHints":false},"diagnostics":{"unusedWarnings":false},"maxWorkspaceFiles":50}'
        ),
    )

    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    var init_msg = String(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"test"},"rootUri":"',
        fs_path_to_uri(ws1),
        '","initializationOptions":{"codeLens":{"enabled":true}}}}',
    )
    _ = srv.handle_message(init_msg)
    assert_true(srv.runtime_settings.code_lens.enabled)
    assert_false(srv.runtime_settings.inlay_hints.ownership_hints)
    assert_false(srv.runtime_settings.diagnostics.unused_warnings)
    assert_equal(srv.max_workspace_files, 50)
    var saw_ws1 = False
    var saw_src = False
    var saw_pkgs = False
    for i in range(len(srv.include_roots)):
        if srv.include_roots[i] == ws1:
            saw_ws1 = True
        elif srv.include_roots[i] == ws1_src:
            saw_src = True
        elif srv.include_roots[i] == ws1_pkgs:
            saw_pkgs = True
    assert_true(saw_ws1 and saw_src and saw_pkgs)

    # Open doc must survive workspace folder removal / rctx rebuild.
    var doc_uri = fs_path_to_uri(String(ws1_src, "/keep.mojo"))
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            doc_uri,
            (
                '","languageId":"mojo","version":1,"text":"def'
                ' keep_fn() -> Int:\\n    return 7\\n"}}}'
            ),
        )
    )

    # Add ws2 then remove ws2.
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWorkspaceFolders","params":{"event":{"added":[{"uri":"',
            fs_path_to_uri(ws2),
            '","name":"ws2"}],"removed":[]}}}',
        )
    )
    assert_equal(len(srv.workspace_folders), 2)
    var saw_ws2_src = False
    for i in range(len(srv.include_roots)):
        if srv.include_roots[i] == ws2_src:
            saw_ws2_src = True
    assert_true(saw_ws2_src)

    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWorkspaceFolders","params":{"event":{"added":[],"removed":[{"uri":"',
            fs_path_to_uri(ws2),
            '","name":"ws2"}]}}}',
        )
    )
    assert_equal(len(srv.workspace_folders), 1)
    assert_true(doc_uri in srv.docs)
    var saw_ws2_after = False
    for i in range(len(srv.include_roots)):
        if srv.include_roots[i] == ws2_src:
            saw_ws2_after = True
    assert_false(saw_ws2_after)

    # Explicit CLI --max-workspace-files beats config file.
    var cargs = List[String]()
    cargs.append(String("--disable-prebuilt-packages"))
    cargs.append(String("--max-workspace-files"))
    cargs.append(String("7"))
    var pc = parse_lsp_v4_cli_args(cargs)
    assert_true(pc.ok)
    var srv_cli = LspServerV4(pc.config.copy(), bimg)
    _ = srv_cli.handle_message(init_msg)
    assert_equal(srv_cli.max_workspace_files, 7)

    _m4_rm_file(cfg_path)
    _m4_rm_dir(ws1_src)
    _m4_rm_dir(ws1_pkgs)
    _m4_rm_dir(ws1)
    _m4_rm_dir(ws2_src)
    _m4_rm_dir(ws2)


def test_sota_progress_watchers_and_live_config() raises:
    var bimg = _load_cached_base_image()
    var ws = String("/tmp/mo_lsp_m4_wsb_", perf_counter_ns())
    var cfg_path = String(ws, "/mo-lsp.json")
    mkdir(ws)
    _m4_write_file(cfg_path, String('{"codeLens":{"enabled":false}}'))

    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"test"},"rootUri":"',
            fs_path_to_uri(ws),
            '","capabilities":{"window":{"workDoneProgress":true},"workspace":{"didChangeWatchedFiles":{"dynamicRegistration":true},"inlayHint":{"refreshSupport":true},"codeLens":{"refreshSupport":true},"diagnostics":{"refreshSupport":true},"semanticTokens":{"refreshSupport":true}}}}}',
        )
    )
    assert_false(srv.runtime_settings.code_lens.enabled)
    var initd = srv.handle_message(
        String('{"jsonrpc":"2.0","method":"initialized","params":{}}')
    )
    assert_true(_m4_has_method(initd, String("client/registerCapability")))
    assert_true("**/*.mojo" in initd[0], initd[0])
    assert_true("**/*.🔥" in initd[0], initd[0])
    assert_true("**/mo-lsp.json" in initd[0], initd[0])
    assert_true("**/.mo-lsp.json" in initd[0], initd[0])
    assert_true("**/pixi.toml" in initd[0], initd[0])
    assert_true("**/mojoproject.toml" in initd[0], initd[0])

    var cfg_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeConfiguration","params":{"settings":{"inlayHints":{"ownershipHints":false},"diagnostics":{"unusedWarnings":false}}}}'
        )
    )
    assert_false(srv.runtime_settings.inlay_hints.ownership_hints)
    assert_false(srv.runtime_settings.diagnostics.unused_warnings)
    assert_true(_m4_has_method(cfg_out, String("workspace/inlayHint/refresh")))
    assert_true(_m4_has_method(cfg_out, String("workspace/codeLens/refresh")))
    assert_true(_m4_has_method(cfg_out, String("workspace/diagnostic/refresh")))
    assert_true(
        _m4_has_method(cfg_out, String("workspace/semanticTokens/refresh"))
    )

    # Modify then delete mo-lsp.json via watched files.
    _m4_write_file(cfg_path, String('{"codeLens":{"enabled":true}}'))
    var w_mod = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWatchedFiles","params":{"changes":[{"uri":"',
            fs_path_to_uri(cfg_path),
            '","type":2}]}}',
        )
    )
    assert_true(srv.runtime_settings.code_lens.enabled)
    assert_true(_m4_has_method(w_mod, String("workspace/codeLens/refresh")))
    _m4_rm_file(cfg_path)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWatchedFiles","params":{"changes":[{"uri":"',
            fs_path_to_uri(cfg_path),
            '","type":3}]}}',
        )
    )
    assert_true(srv.runtime_settings.code_lens.enabled)

    # Negative capability gating: zero registration/refresh frames.
    var cfg_neg = LspV4CliConfig()
    cfg_neg.disable_prebuilt_packages = True
    var srv_neg = LspServerV4(cfg_neg^, bimg)
    _ = srv_neg.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"minimal"},"capabilities":{"window":{"workDoneProgress":false},"workspace":{"didChangeWatchedFiles":{"dynamicRegistration":false},"inlayHint":{"refreshSupport":false},"codeLens":{"refreshSupport":false},"diagnostics":{"refreshSupport":false},"semanticTokens":{"refreshSupport":false}}}}}'
        )
    )
    var neg_initd = srv_neg.handle_message(
        String('{"jsonrpc":"2.0","method":"initialized","params":{}}')
    )
    assert_equal(len(neg_initd), 0)
    var neg_cfg = srv_neg.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeConfiguration","params":{"settings":{"inlayHints":{"ownershipHints":false}}}}'
        )
    )
    assert_equal(len(neg_cfg), 0)
    _m4_rm_dir(ws)


def test_sota_exit_cancel_and_notebook_hygiene() raises:
    var bimg = _load_cached_base_image()
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"test"}}}'
        )
    )
    var reg = srv.scheduler.begin_request(
        String("i:99"), String("file:///x.mojo"), String("workspace/symbol")
    )
    var tok = reg[0].copy()
    assert_false(tok.is_cancelled())
    var cancelled = srv.scheduler.cancel_all(CANCEL_REQUESTED)
    assert_true(cancelled >= 1)
    assert_true(tok.is_cancelled())
    _ = srv.scheduler.finish_request(String("i:99"))

    # Directly exercise `_LspDispatchWorker.enqueue_exit` (urgent drop vs graceful FIFO).
    var diag_w = _AsyncDiagWorker(List[String](), True, bimg)
    var srv_p = Pointer(to=srv).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var diag_p = Pointer(to=diag_w).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var dw_urgent = _LspDispatchWorker(srv_p, diag_p)
    dw_urgent.enqueue(
        String(
            '{"jsonrpc":"2.0","id":50,"method":"workspace/symbol","params":{"query":"a"}}'
        )
    )
    assert_equal(len(dw_urgent._queue), 1)
    var was_graceful_1 = dw_urgent.enqueue_exit(
        String('{"jsonrpc":"2.0","method":"exit","params":null}')
    )
    assert_false(was_graceful_1)
    assert_equal(len(dw_urgent._queue), 1)
    assert_true('"exit"' in dw_urgent._queue[0])

    var dw_grace = _LspDispatchWorker(srv_p, diag_p)
    dw_grace.enqueue(
        String('{"jsonrpc":"2.0","id":51,"method":"shutdown","params":null}')
    )
    assert_equal(len(dw_grace._queue), 1)
    var was_graceful_2 = dw_grace.enqueue_exit(
        String('{"jsonrpc":"2.0","method":"exit","params":null}')
    )
    assert_true(was_graceful_2)
    assert_equal(len(dw_grace._queue), 2)
    assert_true('"shutdown"' in dw_grace._queue[0])
    assert_true('"exit"' in dw_grace._queue[1])

    # 0-Mojo-cell notebook emits zero mo-notebook:// publishDiagnostics.
    var nb_uri = String("file:///tmp/m4_empty.ipynb")
    var md_uri = String("vscode-notebook-cell://m4/md0")
    var o_empty = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"',
            nb_uri,
            '","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":1,"document":"',
            md_uri,
            '"}]},"cellTextDocuments":[{"uri":"',
            md_uri,
            '","languageId":"markdown","version":1,"text":"# hello"}]}}',
        )
    )
    for i in range(len(o_empty)):
        assert_false("mo-notebook://" in o_empty[i], o_empty[i])

    # Open 1-Mojo-cell notebook, remove cell, ensure cell cleared and zero mo-notebook://.
    var nb2_uri = String("file:///tmp/m4_one.ipynb")
    var c0_uri = String("vscode-notebook-cell://m4/c0")
    var o_one = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"',
            nb2_uri,
            '","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":2,"document":"',
            c0_uri,
            '"}]},"cellTextDocuments":[{"uri":"',
            c0_uri,
            (
                '","languageId":"mojo","version":1,"text":"def'
                ' f() -> Int:\\n    return 1\\n"}]}}'
            ),
        )
    )
    for i in range(len(o_one)):
        assert_false("mo-notebook://" in o_one[i], o_one[i])

    var ch_rm = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{"notebookDocument":{"uri":"',
            nb2_uri,
            '","version":2},"change":{"cells":{"structure":{"array":{"start":0,"deleteCount":1,"cells":[]}}}}}}',
        )
    )
    var saw_c0_clear = False
    for i in range(len(ch_rm)):
        assert_false("mo-notebook://" in ch_rm[i], ch_rm[i])
        if c0_uri in ch_rm[i] and '"diagnostics":[]' in ch_rm[i]:
            saw_c0_clear = True
    assert_true(saw_c0_clear)

    # Re-open and close notebook: zero mo-notebook://, cell cleared.
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"',
            nb2_uri,
            '","notebookType":"jupyter-notebook","version":3,"cells":[{"kind":2,"document":"',
            c0_uri,
            '"}]},"cellTextDocuments":[{"uri":"',
            c0_uri,
            (
                '","languageId":"mojo","version":1,"text":"def'
                ' f() -> Int:\\n    return 1\\n"}]}}'
            ),
        )
    )
    var closed = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{"notebookDocument":{"uri":"',
            nb2_uri,
            '","cells":[{"document":"',
            c0_uri,
            '"}]},"cellTextDocuments":[{"uri":"',
            c0_uri,
            '"}]}}',
        )
    )
    var saw_close_clear = False
    for i in range(len(closed)):
        assert_false("mo-notebook://" in closed[i], closed[i])
        if c0_uri in closed[i] and '"diagnostics":[]' in closed[i]:
            saw_close_clear = True
    assert_true(saw_close_clear)


def test_sota_ws_c_dispatch_and_notebooks() raises:
    var bimg = _load_cached_base_image()
    var ws = String("/tmp/mo_lsp_m4_wsc_", perf_counter_ns())
    mkdir(ws)
    var mod_path = String(ws, "/mod.mojo")
    var mod_uri = fs_path_to_uri(mod_path)
    var mod_src = String(
        "trait Animal:\n"
        "    def speak(self) -> Int: ...\n\n"
        "struct Dog(Animal):\n"
        "    var age: Int\n"
        "    def speak(self) -> Int:\n"
        "        return self.age\n\n"
        "def helper(x: Int) -> Int:\n"
        "    return x + 1\n\n"
        "def caller() -> Int:\n"
        "    var val = 10\n"
        "    return helper(val)\n\n"
        "def main():\n"
        "    _ = caller()\n\n"
        "def test_dog():\n"
        "    _ = helper(1)\n"
    )
    _m4_write_file(mod_path, mod_src)

    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"test"},"rootUri":"',
            fs_path_to_uri(ws),
            '"}}',
        )
    )
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            mod_uri,
            '","languageId":"mojo","version":1,"text":"',
            mod_src.replace("\n", "\\n"),
            '"}}}',
        )
    )

    # Call hierarchy prepare -> incoming -> outgoing.
    var pch = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/prepareCallHierarchy","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"position":{"line":8,"character":5}}}',
        )
    )
    var pch_res = _m4_extract_result_json(pch[0])
    assert_true('"helper"' in pch_res, pch_res)
    var pch_doc = _unwrap_ok_eager(parse_lsp_json_eager(pch_res), pch_res)
    var helper_item = serialize_json_view(
        pch_doc.root().as_array().value()[0]
    )
    var inc = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"callHierarchy/incomingCalls","params":{"item":',
            helper_item,
            "}}",
        )
    )
    var inc_res = _m4_extract_result_json(inc[0])
    assert_true('"caller"' in inc_res, inc_res)

    var pch_c = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"textDocument/prepareCallHierarchy","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"position":{"line":11,"character":5}}}',
        )
    )
    var caller_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(_m4_extract_result_json(pch_c[0])), pch_c[0]
    )
    var caller_item = serialize_json_view(
        caller_doc.root().as_array().value()[0]
    )
    var outc = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"callHierarchy/outgoingCalls","params":{"item":',
            caller_item,
            "}}",
        )
    )
    var outc_res = _m4_extract_result_json(outc[0])
    assert_true('"helper"' in outc_res, outc_res)

    # Type hierarchy prepare -> supertypes & subtypes.
    var pth = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"textDocument/prepareTypeHierarchy","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"position":{"line":3,"character":8}}}',
        )
    )
    var pth_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(_m4_extract_result_json(pth[0])), pth[0]
    )
    var dog_item = serialize_json_view(
        pth_doc.root().as_array().value()[0]
    )
    var sup = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"typeHierarchy/supertypes","params":{"item":',
            dog_item,
            "}}",
        )
    )
    var sup_res = _m4_extract_result_json(sup[0])
    assert_true('"Animal"' in sup_res, sup_res)
    var sup_doc = _unwrap_ok_eager(parse_lsp_json_eager(sup_res), sup_res)
    var animal_item = serialize_json_view(
        sup_doc.root().as_array().value()[0]
    )
    var sub = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"typeHierarchy/subtypes","params":{"item":',
            animal_item,
            "}}",
        )
    )
    assert_true('"Dog"' in _m4_extract_result_json(sub[0]), sub[0])

    # Code Lens + resolve + Document Links.
    var cl = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":9,"method":"textDocument/codeLens","params":{"textDocument":{"uri":"',
            mod_uri,
            '"}}}',
        )
    )
    var cl_res = _m4_extract_result_json(cl[0])
    assert_true('"mo-lsp.run"' in cl_res, cl_res)
    assert_true('"mo-lsp.test"' in cl_res, cl_res)
    var cl_doc = _unwrap_ok_eager(parse_lsp_json_eager(cl_res), cl_res)
    var unresolved_lens = String("")
    for elem in cl_doc.root().as_array().value():
        if not elem.get("command"):
            unresolved_lens = serialize_json_view(elem)
            break
    assert_true(unresolved_lens.byte_length() > 0)
    var clr = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":10,"method":"codeLens/resolve","params":',
            unresolved_lens,
            "}",
        )
    )
    assert_true('"command"' in _m4_extract_result_json(clr[0]), clr[0])

    var dl = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":11,"method":"textDocument/documentLink","params":{"textDocument":{"uri":"',
            mod_uri,
            '"}}}',
        )
    )
    _ = _m4_extract_result_json(dl[0])

    # Formatting, rangeFormatting, onTypeFormatting, linkedEditingRange.
    var fmt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":12,"method":"textDocument/formatting","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    _ = _m4_extract_result_json(fmt[0])
    var rfmt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":13,"method":"textDocument/rangeFormatting","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"range":{"start":{"line":0,"character":0},"end":{"line":3,"character":0}},"options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    _ = _m4_extract_result_json(rfmt[0])
    var otf = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":14,"method":"textDocument/onTypeFormatting","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"position":{"line":1,"character":0},"ch":"\\n","options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    var otf_res = _m4_extract_result_json(otf[0])
    assert_equal(otf_res, String("[]"))
    var otf_uri = fs_path_to_uri(String(ws, "/otf.mojo"))
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            otf_uri,
            (
                '","languageId":"mojo","version":1,"text":"def'
                ' block_hdr():\\n\\n"}}}'
            ),
        )
    )
    var otf_indent = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":27,"method":"textDocument/onTypeFormatting","params":{"textDocument":{"uri":"',
            otf_uri,
            '"},"position":{"line":1,"character":0},"ch":"\\n","options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    var otf_indent_res = _m4_extract_result_json(otf_indent[0])
    assert_true('"newText":"    "' in otf_indent_res, otf_indent_res)
    var ler = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":15,"method":"textDocument/linkedEditingRange","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"position":{"line":12,"character":9}}}',
        )
    )
    var ler_res = _m4_extract_result_json(ler[0])
    assert_true('"ranges"' in ler_res, ler_res)

    # Boundary safety: negative / EOF positions must never emit -32603.
    var neg = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":16,"method":"textDocument/prepareCallHierarchy","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"position":{"line":-1,"character":-1}}}',
        )
    )
    assert_false("-32603" in neg[0], neg[0])
    var eof = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":17,"method":"textDocument/linkedEditingRange","params":{"textDocument":{"uri":"',
            mod_uri,
            '"},"position":{"line":999,"character":999}}}',
        )
    )
    assert_false("-32603" in eof[0], eof[0])

    # mojoc:// read-only safety.
    var mfmt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":18,"method":"textDocument/formatting","params":{"textDocument":{"uri":"mojoc://std/builtin.mojo"},"options":{"tabSize":4,"insertSpaces":true}}}'
        )
    )
    assert_equal(_m4_extract_result_json(mfmt[0]), String("[]"))
    var mler = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":19,"method":"textDocument/linkedEditingRange","params":{"textDocument":{"uri":"mojoc://std/builtin.mojo"},"position":{"line":0,"character":0}}}'
        )
    )
    assert_equal(_m4_extract_result_json(mler[0]), String("null"))
    var mcl = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":20,"method":"textDocument/codeLens","params":{"textDocument":{"uri":"mojoc://std/builtin.mojo"}}}'
        )
    )
    assert_equal(_m4_extract_result_json(mcl[0]), String("[]"))

    # Notebook WS C: cell-relative lines and ZERO mo-notebook:// leakage.
    var nb_uri = fs_path_to_uri(String(ws, "/demo.ipynb"))
    var c0 = String("vscode-notebook-cell://m4c/c0")
    var c1 = String("vscode-notebook-cell://m4c/c1")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"',
            nb_uri,
            '","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":2,"document":"',
            c0,
            '"},{"kind":2,"document":"',
            c1,
            '"}]},"cellTextDocuments":[{"uri":"',
            c0,
            (
                '","languageId":"mojo","version":1,"text":"def'
                ' nb_base() -> Int:\\n    return 1\\n"},{"uri":"'
            ),
            c1,
            (
                '","languageId":"mojo","version":1,"text":"def nb_call() ->'
                ' Int:\\n    var v = nb_base()\\n    return v\\n"}]}}'
            ),
        )
    )
    var nb_pch = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":21,"method":"textDocument/prepareCallHierarchy","params":{"textDocument":{"uri":"',
            c1,
            '"},"position":{"line":0,"character":5}}}',
        )
    )
    assert_false("mo-notebook://" in nb_pch[0], nb_pch[0])
    assert_true(c1 in nb_pch[0], nb_pch[0])
    var nb_pch_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(_m4_extract_result_json(nb_pch[0])), nb_pch[0]
    )
    var nb_item = serialize_json_view(
        nb_pch_doc.root().as_array().value()[0]
    )
    var nb_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":22,"method":"callHierarchy/outgoingCalls","params":{"item":',
            nb_item,
            "}}",
        )
    )
    var nb_out_res = _m4_extract_result_json(nb_out[0])
    assert_false("mo-notebook://" in nb_out_res, nb_out_res)
    assert_true(c0 in nb_out_res, nb_out_res)
    var nb_cl = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":23,"method":"textDocument/codeLens","params":{"textDocument":{"uri":"',
            c1,
            '"}}}',
        )
    )
    var nb_cl_res = _m4_extract_result_json(nb_cl[0])
    assert_false("mo-notebook://" in nb_cl_res, nb_cl_res)
    var nb_cl_doc = _unwrap_ok_eager(parse_lsp_json_eager(nb_cl_res), nb_cl_res)
    var nb_lens = serialize_json_view(
        nb_cl_doc.root().as_array().value()[0]
    )
    var nb_clr = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":24,"method":"codeLens/resolve","params":',
            nb_lens,
            "}",
        )
    )
    var nb_clr_res = _m4_extract_result_json(nb_clr[0])
    assert_false("mo-notebook://" in nb_clr_res, nb_clr_res)
    var nb_fmt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":25,"method":"textDocument/formatting","params":{"textDocument":{"uri":"',
            c1,
            '"},"options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    var nb_fmt_res = _m4_extract_result_json(nb_fmt[0])
    assert_false("mo-notebook://" in nb_fmt_res, nb_fmt_res)
    var nb_ler = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":26,"method":"textDocument/linkedEditingRange","params":{"textDocument":{"uri":"',
            c1,
            '"},"position":{"line":1,"character":8}}}',
        )
    )
    var nb_ler_res = _m4_extract_result_json(nb_ler[0])
    assert_false("mo-notebook://" in nb_ler_res, nb_ler_res)

    _m4_rm_file(mod_path)
    _m4_rm_dir(ws)


def test_sota_ws_d_dispatch_and_notebooks() raises:
    var bimg = _load_cached_base_image()
    var ws = String("/tmp/mo_lsp_m4_wsd_", perf_counter_ns())
    mkdir(ws)
    var auto_path = String(ws, "/auto_src.mojo")
    var magic_path = String(ws, "/magic_lib.mojo")
    var app_path = String(ws, "/app.mojo")
    _m4_write_file(
        auto_path, String("def UniqueClosedFn() -> Int:\n    return 1\n")
    )
    _m4_write_file(
        magic_path, String("def MagicExportedSym() -> Int:\n    return 2\n")
    )
    var app_src = String(
        "def helper(alpha: Int, beta: Int) -> Int:\n"
        "    return alpha + beta\n\n"
        "def main():\n"
        "    var unused_local = 42\n"
        "    var res = helper(1, 2)\n"
        "    _ = res\n"
    )
    _m4_write_file(app_path, app_src)
    var app_uri = fs_path_to_uri(app_path)

    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"vscode"},"rootUri":"',
            fs_path_to_uri(ws),
            '","capabilities":{"textDocument":{"completion":{"completionItem":{"snippetSupport":true,"labelDetailsSupport":true,"commitCharactersSupport":true,"tagSupport":{"valueSet":[1]}}},"signatureHelp":{"signatureInformation":{"parameterInformation":{"labelOffsetSupport":true}}},"inlayHint":{"resolveSupport":{"properties":["tooltip","location"]}},"publishDiagnostics":{"tagSupport":{"valueSet":[1,2]}}}}}}',
        )
    )
    var open_app = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            app_uri,
            '","languageId":"mojo","version":1,"text":"',
            app_src.replace("\n", "\\n"),
            '"}}}',
        )
    )
    assert_true(len(open_app) >= 1)
    assert_true('"tags":[1]' in open_app[0], open_app[0])
    assert_true('"code":' in open_app[0], open_app[0])

    # Closed-file auto-import completion + snippetSupport.
    var comp_uri = fs_path_to_uri(String(ws, "/comp.mojo"))
    var comp_src = String("def use_it():\n    Un\n")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            comp_uri,
            '","languageId":"mojo","version":1,"text":"',
            comp_src.replace("\n", "\\n"),
            '"}}}',
        )
    )
    var comp = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/completion","params":{"textDocument":{"uri":"',
            comp_uri,
            '"},"position":{"line":1,"character":6}}}',
        )
    )
    var comp_res = _m4_extract_result_json(comp[0])
    assert_true('"UniqueClosedFn"' in comp_res, comp_res)
    assert_true('"additionalTextEdits"' in comp_res, comp_res)
    assert_true('"labelDetails"' in comp_res, comp_res)

    var snip_uri = fs_path_to_uri(String(ws, "/snip.mojo"))
    var snip_src = String(
        "def local_snip(alpha: Int, beta: Int) -> Int:\n"
        "    return alpha + beta\n"
        "def call_snip():\n"
        "    _ = local_sn\n"
    )
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            snip_uri,
            '","languageId":"mojo","version":1,"text":"',
            snip_src.replace("\n", "\\n"),
            '"}}}',
        )
    )
    var snip_comp = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":11,"method":"textDocument/completion","params":{"textDocument":{"uri":"',
            snip_uri,
            '"},"position":{"line":3,"character":16}}}',
        )
    )
    var snip_res = _m4_extract_result_json(snip_comp[0])
    assert_true('"local_snip"' in snip_res, snip_res)
    assert_true('"insertTextFormat":2' in snip_res, snip_res)
    assert_true("${1:alpha}" in snip_res, snip_res)
    assert_true("$0" in snip_res, snip_res)

    # SignatureHelp labelOffsetSupport=true emits [start, end] array offsets.
    var sig_uri = fs_path_to_uri(String(ws, "/sig.mojo"))
    var sig_src = String(
        "def add_xy(alpha: Int, beta: Int) -> Int:\n"
        "    return alpha + beta\n"
        "def use_sig():\n"
        "    _ = add_xy(1, )\n"
    )
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            sig_uri,
            '","languageId":"mojo","version":1,"text":"',
            sig_src.replace("\n", "\\n"),
            '"}}}',
        )
    )
    var sh = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"textDocument/signatureHelp","params":{"textDocument":{"uri":"',
            sig_uri,
            '"},"position":{"line":3,"character":18}}}',
        )
    )
    assert_true('"label":[' in sh[0], sh[0])

    # InlayHint + inlayHint/resolve.
    var ih = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"textDocument/inlayHint","params":{"textDocument":{"uri":"',
            app_uri,
            '"},"range":{"start":{"line":0,"character":0},"end":{"line":7,"character":0}}}}',
        )
    )
    var ih_res = _m4_extract_result_json(ih[0])
    var ih_doc = _unwrap_ok_eager(parse_lsp_json_eager(ih_res), ih_res)
    assert_true(len(ih_doc.root()) > 0, ih_res)
    var first_hint = serialize_json_view(
        ih_doc.root().as_array().value()[0]
    )
    var ihr = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"inlayHint/resolve","params":',
            first_hint,
            "}",
        )
    )
    var ihr_res = _m4_extract_result_json(ihr[0])
    assert_true(('"tooltip"' in ihr_res) or ('"location"' in ihr_res), ihr_res)

    # CodeAction quickfix for closed-file MagicExportedSym + only filtering.
    var ca_uri = fs_path_to_uri(String(ws, "/ca.mojo"))
    var ca_src = String("def use_magic():\n    _ = MagicExportedSym()\n")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            ca_uri,
            '","languageId":"mojo","version":1,"text":"',
            ca_src.replace("\n", "\\n"),
            '"}}}',
        )
    )
    var ca = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"',
            ca_uri,
            (
                '"},"range":{"start":{"line":1,"character":8},"end":{"line":1,"character":24}},"context":{"diagnostics":[{"range":{"start":{"line":1,"character":8},"end":{"line":1,"character":24}},"severity":1,"message":"use'
                " of undefined value 'MagicExportedSym'\"}]}}}"
            ),
        )
    )
    assert_true("MagicExportedSym" in ca[0], ca[0])
    var ca_only = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"',
            ca_uri,
            (
                '"},"range":{"start":{"line":1,"character":8},"end":{"line":1,"character":24}},"context":{"only":["refactor.rewrite"],"diagnostics":[{"range":{"start":{"line":1,"character":8},"end":{"line":1,"character":24}},"severity":1,"message":"use'
                " of undefined value 'MagicExportedSym'\"}]}}}"
            ),
        )
    )
    assert_false("Import 'MagicExportedSym'" in ca_only[0], ca_only[0])

    # Toggling diagnostics.unusedWarnings=false suppresses unused tag [1] warnings.
    var off_u = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeConfiguration","params":{"settings":{"diagnostics":{"unusedWarnings":false}}}}'
        )
    )
    var saw_app_repub = False
    for i in range(len(off_u)):
        if app_uri in off_u[i] and "publishDiagnostics" in off_u[i]:
            saw_app_repub = True
            assert_false('"tags":[1]' in off_u[i], off_u[i])
    assert_true(saw_app_repub)

    # Notebook WS D: zero mo-notebook:// leak in inlayHint/completion/codeAction.
    var nb_uri = fs_path_to_uri(String(ws, "/d.ipynb"))
    var c0 = String("vscode-notebook-cell://m4d/c0")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"',
            nb_uri,
            '","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":2,"document":"',
            c0,
            '"}]},"cellTextDocuments":[{"uri":"',
            c0,
            (
                '","languageId":"mojo","version":1,"text":"def f_nb(x: Int) ->'
                " Int:\\n    return x\\ndef g_nb():\\n    var z = f_nb(1)\\n   "
                ' Un\\n"}]}}'
            ),
        )
    )
    var nb_ih = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"textDocument/inlayHint","params":{"textDocument":{"uri":"',
            c0,
            '"},"range":{"start":{"line":0,"character":0},"end":{"line":4,"character":0}}}}',
        )
    )
    var nb_ih_res = _m4_extract_result_json(nb_ih[0])
    assert_false("mo-notebook://" in nb_ih_res, nb_ih_res)
    var nb_ih_doc = _unwrap_ok_eager(parse_lsp_json_eager(nb_ih_res), nb_ih_res)
    assert_true(len(nb_ih_doc.root()) > 0, nb_ih_res)
    var nb_h0 = serialize_json_view(
        nb_ih_doc.root().as_array().value()[0]
    )
    var nb_ihr = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":9,"method":"inlayHint/resolve","params":',
            nb_h0,
            "}",
        )
    )
    var nb_ihr_res = _m4_extract_result_json(nb_ihr[0])
    assert_false("mo-notebook://" in nb_ihr_res, nb_ihr_res)
    var nb_cmp = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":10,"method":"textDocument/completion","params":{"textDocument":{"uri":"',
            c0,
            '"},"position":{"line":4,"character":6}}}',
        )
    )
    var nb_cmp_res = _m4_extract_result_json(nb_cmp[0])
    assert_false("mo-notebook://" in nb_cmp_res, nb_cmp_res)

    # D5 list_module_files_impl max_files and cancel checks.
    var vfs = VfsStore(OsFileSystem())
    var limited = list_module_files_impl(
        vfs, ws, max_files=1, skip_third_party=False
    )
    assert_equal(len(limited), 1)
    var pre_cancel = CancelToken.new()
    pre_cancel.cancel()
    var cancelled_list = list_module_files_impl(
        vfs, ws, max_files=10, skip_third_party=False, cancel=pre_cancel
    )
    assert_equal(len(cancelled_list), 0)

    _m4_rm_file(auto_path)
    _m4_rm_file(magic_path)
    _m4_rm_file(app_path)
    _m4_rm_dir(ws)


def test_sota_wave3_regressions() raises:
    # 1. CLI `--doctor --json <dir>` order works.
    var cli_args = List[String]()
    cli_args.append(String("--doctor"))
    cli_args.append(String("--json"))
    cli_args.append(String("/tmp/m4_cli_ws"))
    var parsed_cli = parse_lsp_v4_cli_args(cli_args)
    assert_true(parsed_cli.ok, parsed_cli.error_message)
    assert_true(parsed_cli.config.doctor_mode)
    assert_true(parsed_cli.config.doctor_json)
    assert_equal(parsed_cli.config.doctor_dir, String("/tmp/m4_cli_ws"))

    # 2. `extract_declared_traits_from_cst_header` skips leading `@stable(...)`.
    var dec_src = String(
        '@stable(since="2.1")\n'
        "struct WithConf(Copyable):\n"
        "    var a: Int\n\n"
        '@stable(since="2.1")\n'
        "struct NoConf:\n"
        "    var b: Int\n"
    )
    var dec_tree = parse_source(dec_src, PARSE_FULL)
    var dec_intern = StringInterner()
    var dec_it = extract_item_tree_from_tree(
        FileId(UInt32(0)), dec_tree, dec_intern
    )
    var saw_with = False
    var saw_no = False
    for i in range(len(dec_it.items)):
        var nm = dec_intern.resolve(dec_it.items[i].name)
        if nm == "WithConf":
            var trs = extract_declared_traits_from_cst_header(
                dec_tree.arena[], dec_it.items[i].node_handle
            )
            assert_equal(len(trs), 1)
            assert_equal(trs[0], String("Copyable"))
            saw_with = True
        elif nm == "NoConf":
            var trs = extract_declared_traits_from_cst_header(
                dec_tree.arena[], dec_it.items[i].node_handle
            )
            assert_equal(len(trs), 0)
            saw_no = True
    assert_true(saw_with and saw_no)

    # 3. `classify_diag_tags` excludes `E_*` parse errors from deprecated tag [2].
    var err_tags = classify_diag_tags(
        String("E_DECORATOR"),
        String("@deprecated accepts either a reason message or use=..."),
    )
    assert_equal(len(err_tags), 0)
    var warn_tags = classify_diag_tags(
        String("W_DEPRECATED"), String("old_fn is deprecated")
    )
    assert_equal(len(warn_tags), 1)
    assert_equal(warn_tags[0], LSP_DIAG_TAG_DEPRECATED)

    # 4. `onTypeFormatting` does not extra-indent inside an unclosed triple-quoted string.
    var ot_src = String('def f():\n    var s = """if True:\n')
    var ot_edits = compute_on_type_formatting(
        ot_src,
        FileLineIndex(ot_src),
        LspPosition(UInt32(2), UInt32(0)),
        String("\n"),
        LspFormattingOptions(4, True),
    )
    assert_equal(len(ot_edits), 0)

    # 5. Chained `-> Self` builder method return type inlay hints.
    var chain_src = String(
        "struct Chain:\n"
        "    var v: Int\n"
        "    def __init__(out self, v: Int):\n"
        "        self.v = v\n"
        "    def step(self) -> Self:\n"
        "        return self\n"
        "    def value(self) -> Int:\n"
        "        return self.v\n"
        "def run_chain():\n"
        "    var c = Chain(1)\n"
        "    var x = c.step().value()\n"
        "    var y = c.step().step().value()\n"
        "    _ = x + y\n"
    )
    var chain_tree = parse_source(chain_src, PARSE_FULL)
    var chain_intern = StringInterner()
    var chain_it = extract_item_tree_from_tree(
        FileId(UInt32(0)), chain_tree, chain_intern
    )
    var ch_hints = compute_inlay_hints(
        chain_src,
        FileLineIndex(chain_src),
        LspRange(
            LspPosition(UInt32(8), UInt32(0)),
            LspPosition(UInt32(13), UInt32(0)),
        ),
        chain_tree,
        chain_it,
        chain_intern,
        None,
        chained_types=True,
    )
    var saw_x = False
    var saw_y = False
    for hi in range(len(ch_hints)):
        if (
            ch_hints[hi].position.line == UInt32(10)
            and "Int" in ch_hints[hi].label
        ):
            saw_x = True
        elif (
            ch_hints[hi].position.line == UInt32(11)
            and "Int" in ch_hints[hi].label
        ):
            saw_y = True
    assert_true(saw_x, String("missing -> Self chained hint on x"))
    assert_true(saw_y, String("missing -> Self chained hint on y"))

    # 6. `F1` `_AsyncDiagWorker` coalescing preserves `add_include_root` after `set_include_roots`.
    var bimg = _load_cached_base_image()
    var dw = _AsyncDiagWorker(List[String](), True, bimg)
    var rr = List[String]()
    rr.append(String("/tmp/r_a"))
    rr.append(String("/tmp/r_b"))
    dw.set_include_roots(rr)
    dw.add_include_root(String("/tmp/r_c"))
    dw.start()
    dw.wait_all_idle()
    dw.stop_and_join()
    assert_equal(len(dw._sessions.include_roots), 3)
    assert_equal(dw._sessions.include_roots[2], String("/tmp/r_c"))

    # 7. Server-level Wave 3 checks: notebook hover/completion zero leaks,
    #    Markdown cell formatting guard, F3 unmappable drop, valid @deprecated,
    #    debounceMs sync, formatting.enabled=false onType guard, codeLens upper
    #    bound, post-shutdown -32600.
    var ws = String("/tmp/mo_lsp_m4_w3_", perf_counter_ns())
    mkdir(ws)
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^, bimg)
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"vscode"},"rootUri":"',
            fs_path_to_uri(ws),
            '","capabilities":{"textDocument":{"completion":{"completionItem":{"snippetSupport":true}},"publishDiagnostics":{"tagSupport":{"valueSet":[1,2]}}}}}}',
        )
    )
    var nb_uri = fs_path_to_uri(String(ws, "/w3.ipynb"))
    var c0 = String("vscode-notebook-cell://m4w3/c0")
    var c1 = String("vscode-notebook-cell://m4w3/c1")
    var md0 = String("vscode-notebook-cell://m4w3/md0")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"',
            nb_uri,
            '","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":1,"document":"',
            md0,
            '"},{"kind":2,"document":"',
            c0,
            '"},{"kind":2,"document":"',
            c1,
            '"}]},"cellTextDocuments":[{"uri":"',
            md0,
            (
                '","languageId":"markdown","version":1,"text":"def'
                ' bad(x:Int)->Int:\\n  return x\\n"},{"uri":"'
            ),
            c0,
            (
                '","languageId":"mojo","version":1,"text":"struct NbBox:\\n   '
                " var val: Int\\n\\ndef nb_leak_fn(b: NbBox) -> Int:\\n   "
                ' return b.val\\n"},{"uri":"'
            ),
            c1,
            (
                '","languageId":"mojo","version":1,"text":"def use_nb(b: NbBox)'
                ' -> Int:\\n    return nb_leak_fn(b)\\n"}]}}'
            ),
        )
    )
    # Notebook hover zero mo-notebook:// leak.
    var nb_hov = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{"textDocument":{"uri":"',
            c0,
            '"},"position":{"line":3,"character":6}}}',
        )
    )
    var nb_hov_res = _m4_extract_result_json(nb_hov[0])
    assert_false("mo-notebook://" in nb_hov_res, nb_hov_res)
    assert_true("nb_leak_fn" in nb_hov_res, nb_hov_res)

    # Notebook completion + resolve zero mo-notebook:// leak and data.uri == cell_uri.
    var nb_cmp = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{"textDocument":{"uri":"',
            c1,
            '"},"position":{"line":1,"character":15}}}',
        )
    )
    var nb_cmp_res = _m4_extract_result_json(nb_cmp[0])
    assert_false("mo-notebook://" in nb_cmp_res, nb_cmp_res)
    var nb_cmp_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(nb_cmp_res), nb_cmp_res
    )
    var items_arr = (
        json_get_array(nb_cmp_doc.root(), "items").value().as_array().value()
    )
    var picked_item = String("")
    for it_n in items_arr:
        if json_get_str(it_n, "label").or_else(String("")) == "nb_leak_fn":
            picked_item = serialize_json_view(it_n)
            break
    assert_true(picked_item.byte_length() > 0, nb_cmp_res)
    assert_true(c1 in picked_item, picked_item)
    var nb_resv = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"completionItem/resolve","params":',
            picked_item,
            "}",
        )
    )
    var nb_resv_res = _m4_extract_result_json(nb_resv[0])
    assert_false("mo-notebook://" in nb_resv_res, nb_resv_res)
    assert_true(c1 in nb_resv_res, nb_resv_res)

    # Markdown cell formatting returns [].
    var md_fmt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"textDocument/formatting","params":{"textDocument":{"uri":"',
            md0,
            '"},"options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    assert_equal(_m4_extract_result_json(md_fmt[0]), String("[]"))
    var md_rfmt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"textDocument/rangeFormatting","params":{"textDocument":{"uri":"',
            md0,
            '"},"range":{"start":{"line":0,"character":0},"end":{"line":1,"character":5}},"options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    assert_equal(_m4_extract_result_json(md_rfmt[0]), String("[]"))
    var md_otf = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"textDocument/onTypeFormatting","params":{"textDocument":{"uri":"',
            md0,
            '"},"position":{"line":1,"character":0},"ch":"\\n","options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    assert_equal(_m4_extract_result_json(md_otf[0]), String("[]"))

    # F3 unmappable virtual notebook range returns None (never mo-notebook://).
    var nb_vuri = srv.notebooks[nb_uri].virtual_uri.copy()
    var oob_rng = LspRange(
        LspPosition(UInt32(999), UInt32(0)),
        LspPosition(UInt32(999), UInt32(5)),
    )
    assert_false(
        Bool(srv._translate_out_location(LspLocation(nb_vuri, oob_rng)))
    )
    assert_false(
        Bool(
            srv._translate_out_call_item(
                LspCallHierarchyItem(
                    name=String("bad"),
                    kind=12,
                    uri=nb_vuri,
                    range=oob_rng,
                    selection_range=oob_rng,
                )
            )
        )
    )
    assert_false(
        Bool(
            srv._translate_out_type_item(
                LspTypeHierarchyItem(
                    name=String("Bad"),
                    kind=23,
                    uri=nb_vuri,
                    range=oob_rng,
                    selection_range=oob_rng,
                )
            )
        )
    )

    # Valid @deprecated emits W_DEPRECATED with tags:[2], E_DECORATOR does NOT get tags:[2].
    var dep_uri = fs_path_to_uri(String(ws, "/dep.mojo"))
    var dep_src = String(
        "def new_fn() -> Int:\n"
        "    return 1\n"
        '@deprecated("bad", use=new_fn)\n'
        "def bad_dep() -> Int:\n"
        "    return 2\n"
        "@deprecated(use=new_fn)\n"
        "def old_fn_diag() -> Int:\n"
        "    return 3\n"
        "def caller() -> Int:\n"
        "    return old_fn_diag()\n"
    )
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            dep_uri,
            '","languageId":"mojo","version":1,"text":"',
            dep_src.replace("\n", "\\n").replace('"', '\\"'),
            '"}}}',
        )
    )
    var dep_pull = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"textDocument/diagnostic","params":{"textDocument":{"uri":"',
            dep_uri,
            '"}}}',
        )
    )
    var dep_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(_m4_extract_result_json(dep_pull[0])), dep_pull[0]
    )
    var dep_items = (
        json_get_array(dep_doc.root(), "items").value().as_array().value()
    )
    var saw_w_dep_tag = False
    for dn in dep_items:
        var dcode = json_get_str(dn, "code").or_else(String(""))
        var dstr = serialize_json_view(dn)
        if dcode == "E_DECORATOR":
            assert_false('"tags":[2]' in dstr, dstr)
        elif dcode == "W_DEPRECATED" and '"tags":[2]' in dstr:
            saw_w_dep_tag = True
    assert_true(saw_w_dep_tag, dep_pull[0])

    # debounceMs sync + formatting.enabled=false suppresses onTypeFormatting.
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeConfiguration","params":{"settings":{"diagnostics":{"debounceMs":120},"formatting":{"enabled":false,"onType":true}}}}'
        )
    )
    assert_equal(srv.scheduler.debouncer.min_ms, 120)
    assert_equal(srv.scheduler.debouncer.current_ms, 120)
    var ot_off = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":9,"method":"textDocument/onTypeFormatting","params":{"textDocument":{"uri":"',
            dep_uri,
            '"},"position":{"line":1,"character":0},"ch":"\\n","options":{"tabSize":4,"insertSpaces":true}}}',
        )
    )
    assert_equal(_m4_extract_result_json(ot_off[0]), String("[]"))

    # codeLens/resolve upper bound rejects line > UInt32.MAX cleanly.
    var cl_big = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":10,"method":"codeLens/resolve","params":{"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},"data":{"kind":"refs","uri":"',
            dep_uri,
            '","line":4294967296,"char":0,"name":"new_fn","version":1}}}',
        )
    )
    var cl_big_res = _m4_extract_result_json(cl_big[0])
    assert_false("-32603" in cl_big_res, cl_big_res)
    assert_false('"command"' in cl_big_res, cl_big_res)

    # Full rebuild clears stale sem_snapshot/cached_extra_locals.
    var other_ws = String("/tmp/mo_lsp_m4_w3b_", perf_counter_ns())
    mkdir(other_ws)
    srv.docs[dep_uri].sem_snapshot.valid = True
    var repl_roots = List[String]()
    repl_roots.append(other_ws)
    assert_true(srv._apply_include_roots(repl_roots))
    assert_false(srv.docs[dep_uri].sem_snapshot.valid)
    _m4_rm_dir(other_ws)

    # Post-shutdown requests return -32600 (InvalidRequest), including double shutdown.
    var sd1 = srv.handle_message(
        String('{"jsonrpc":"2.0","id":11,"method":"shutdown","params":null}')
    )
    assert_equal(_m4_extract_result_json(sd1[0]), String("null"))
    var post_sym = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":12,"method":"workspace/symbol","params":{"query":"x"}}'
        )
    )
    assert_true(
        '"-32600"' in post_sym[0] or "-32600" in post_sym[0], post_sym[0]
    )
    var sd2 = srv.handle_message(
        String('{"jsonrpc":"2.0","id":13,"method":"shutdown","params":null}')
    )
    assert_true("-32600" in sd2[0], sd2[0])

    _m4_rm_dir(ws)


def _assert_valid_progress_frames(frames: List[String]) raises:
    var created = Dict[String, Bool]()
    var state = Dict[String, Int]()
    var req_ids = Dict[Int64, Bool]()
    var create_count = 0
    var begin_count = 0
    var end_count = 0
    for fi in range(len(frames)):
        var d = _unwrap_ok_eager(parse_lsp_json_eager(frames[fi]), frames[fi])
        var root = d.root()
        var method = json_get_str(root, "method").or_else(String(""))
        if method == "window/workDoneProgress/create":
            create_count += 1
            var rid_opt = json_get_i64(root, "id")
            assert_true(Bool(rid_opt), frames[fi])
            var rid = rid_opt.value()
            assert_true(rid > Int64(0), frames[fi])
            assert_false(rid in req_ids, frames[fi])
            req_ids[rid] = True
            var pnode = json_get_object(root, "params").value()
            var tok = json_get_str(pnode, "token").or_else(String(""))
            assert_true(tok.byte_length() > 0, frames[fi])
            assert_false(tok in created, frames[fi])
            created[tok] = True
        elif method == "$/progress":
            var pnode = json_get_object(root, "params").value()
            var tok = json_get_str(pnode, "token").or_else(String(""))
            assert_true(tok.byte_length() > 0, frames[fi])
            assert_true(tok in created, frames[fi])
            var vnode = json_get_object(pnode, "value").value()
            var kind = json_get_str(vnode, "kind").or_else(String(""))
            if case .some(pct_node) = vnode.get("percentage"):
                var raw_pct = serialize_json_view(pct_node)
                assert_false("." in raw_pct, raw_pct)
                assert_false("e" in raw_pct, raw_pct)
                assert_false("E" in raw_pct, raw_pct)
                var pct_opt = pct_node.as_int64()
                assert_true(Bool(pct_opt), raw_pct)
                var pct = pct_opt.value()
                assert_true(pct >= Int64(0) and pct <= Int64(100), raw_pct)
            if kind == "begin":
                begin_count += 1
                var title = json_get_str(vnode, "title").or_else(String(""))
                assert_true(title.byte_length() > 0, frames[fi])
                assert_false(tok in state, frames[fi])
                state[tok] = 1
            elif kind == "report":
                assert_true(tok in state and state[tok] == 1, frames[fi])
            elif kind == "end":
                end_count += 1
                assert_true(tok in state and state[tok] == 1, frames[fi])
                state[tok] = 2
            else:
                assert_true(False, frames[fi])
    assert_true(create_count > 0)
    assert_equal(begin_count, create_count)
    assert_equal(end_count, create_count)


def test_sota_slow_pass_progress_gating() raises:
    var bimg = _load_cached_base_image()
    var ws = String("/tmp/mo_lsp_m4_prog_", perf_counter_ns())
    mkdir(ws)
    var big_path = String(ws, "/big.mojo")
    var big_uri = fs_path_to_uri(big_path)
    var big_buf = String("")
    for i in range(2050):
        big_buf.write("comptime C_")
        big_buf.write(i)
        big_buf.write(": Int = ")
        big_buf.write(i)
        big_buf.write("\n")
    _m4_write_file(big_path, big_buf)
    var big_esc = big_buf.replace("\n", "\\n")

    var small_path = String(ws, "/small.mojo")
    var small_uri = fs_path_to_uri(small_path)
    var small_src = String("def hello() -> Int:\n    return 1\n")
    _m4_write_file(small_path, small_src)

    # (a) workDoneProgress=true on >2000-line file emits valid create + begin + end.
    var cfg_on = LspV4CliConfig()
    cfg_on.disable_prebuilt_packages = True
    var srv_on = LspServerV4(cfg_on^, bimg)
    _ = srv_on.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"vscode"},"rootUri":"',
            fs_path_to_uri(ws),
            '","capabilities":{"window":{"workDoneProgress":true}}}}',
        )
    )
    var big_out = srv_on.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            big_uri,
            '","languageId":"mojo","version":1,"text":"',
            big_esc,
            '"}}}',
        )
    )
    _assert_valid_progress_frames(big_out)
    assert_true(
        _m4_has_method(big_out, String("textDocument/publishDiagnostics"))
    )

    # (b) Fast small file (< 50ms) emits zero progress frames on didOpen and workspace/symbol.
    var small_out = srv_on.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            small_uri,
            '","languageId":"mojo","version":1,"text":"',
            small_src.replace("\n", "\\n"),
            '"}}}',
        )
    )
    assert_false(
        _m4_has_method(small_out, String("window/workDoneProgress/create"))
    )
    assert_false(_m4_has_method(small_out, String("$/progress")))
    var sym_out = srv_on.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"workspace/symbol","params":{"query":"hello"}}'
        )
    )
    assert_false(
        _m4_has_method(sym_out, String("window/workDoneProgress/create"))
    )
    assert_false(_m4_has_method(sym_out, String("$/progress")))

    # (b2) _LazyWorkProgress suppresses < 50ms and emits valid create/begin/report/end >= 50ms.
    var fast_prog = _LazyWorkProgress(True, String("Fast op"))
    var fast_frames = List[String]()
    srv_on._ws_progress_tick(fast_prog, 1, 2, String("half"), fast_frames)
    srv_on._ws_progress_end(fast_prog, String("Done"), fast_frames)
    assert_equal(len(fast_frames), 0)

    var slow_prog = _LazyWorkProgress(True, String("Slow workspace scan"))
    slow_prog.start_ns = (
        slow_prog.start_ns - WORK_PROGRESS_THRESHOLD_NS - UInt64(1_000_000)
    )
    var slow_frames = List[String]()
    srv_on._ws_progress_tick(
        slow_prog, 1, 3, String("file_1.mojo"), slow_frames
    )
    slow_prog.last_report_ns = (
        slow_prog.last_report_ns
        - WORK_PROGRESS_THRESHOLD_NS
        - UInt64(1_000_000)
    )
    srv_on._ws_progress_tick(
        slow_prog, 3, 3, String("file_3.mojo"), slow_frames
    )
    srv_on._ws_progress_end(slow_prog, String("Done"), slow_frames)
    srv_on._ws_progress_end(slow_prog, String("Duplicate"), slow_frames)
    _assert_valid_progress_frames(slow_frames)

    # (c1) workDoneProgress=false emits zero progress frames even on >2000-line file.
    var cfg_off = LspV4CliConfig()
    cfg_off.disable_prebuilt_packages = True
    var srv_off = LspServerV4(cfg_off^, bimg)
    _ = srv_off.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"vscode"},"rootUri":"',
            fs_path_to_uri(ws),
            '","capabilities":{"window":{"workDoneProgress":false}}}}',
        )
    )
    var off_out = srv_off.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            big_uri,
            '","languageId":"mojo","version":1,"text":"',
            big_esc,
            '"}}}',
        )
    )
    assert_false(
        _m4_has_method(off_out, String("window/workDoneProgress/create"))
    )
    assert_false(_m4_has_method(off_out, String("$/progress")))

    # (c2) --compat-upstream emits zero progress frames even if client declares workDoneProgress=true.
    var cfg_cu = LspV4CliConfig()
    cfg_cu.disable_prebuilt_packages = True
    cfg_cu.compat_upstream = True
    var srv_cu = LspServerV4(cfg_cu^, bimg)
    _ = srv_cu.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"vscode"},"rootUri":"',
            fs_path_to_uri(ws),
            '","capabilities":{"window":{"workDoneProgress":true}}}}',
        )
    )
    var cu_out = srv_cu.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"',
            big_uri,
            '","languageId":"mojo","version":1,"text":"',
            big_esc,
            '"}}}',
        )
    )
    assert_false(
        _m4_has_method(cu_out, String("window/workDoneProgress/create"))
    )
    assert_false(_m4_has_method(cu_out, String("$/progress")))

    _m4_rm_dir(ws)


def test_m4_data_json_serde_and_u32_guards() raises:
    # 1. code_lens schema, run_args, missing version default, and UInt32 guard.
    assert_equal(
        _cl_make_lens_data(
            "refs",
            String("file:///ws/s.mojo"),
            LspPosition(UInt32(2), UInt32(4)),
            String("target"),
            Int64(3),
        ),
        String(
            '{"char":4,"kind":"refs","line":2,"name":"target",'
            '"uri":"file:///ws/s.mojo","version":3}'
        ),
    )
    assert_equal(
        _cl_make_run_args(String("file:///ws/s.mojo"), String("main")),
        String('["file:///ws/s.mojo","main"]'),
    )
    var cl_src = String("def target() -> Int:\n    return target()\n")
    var cl_uri = String("file:///ws/s.mojo")
    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(WorkspaceFileDoc(cl_uri, String("/ws/s.mojo"), cl_src))
    var empty_vfs = VfsStore(InMemoryFileSystem())
    var rctx = ResolverContext(
        empty_vfs^, None, List[String](), String("/ws"), True
    )
    var base_rng = LspRange(
        LspPosition(UInt32(0), UInt32(4)), LspPosition(UInt32(0), UInt32(10))
    )
    var wrap_lens = LspCodeLens(
        base_rng,
        None,
        String(
            '{"kind":"refs","uri":"file:///ws/s.mojo","name":"target",'
            '"line":4294967296,"char":4}'
        ),
    )
    var wrap_res = resolve_code_lens(
        wrap_lens, ws_files, None, rctx, List[String]()
    )
    assert_false(Bool(wrap_res.command))
    var wrap_char_lens = LspCodeLens(
        base_rng,
        None,
        String(
            '{"kind":"refs","uri":"file:///ws/s.mojo","name":"target",'
            '"line":0,"char":4294967296}'
        ),
    )
    assert_false(
        Bool(
            resolve_code_lens(
                wrap_char_lens, ws_files, None, rctx, List[String]()
            ).command
        )
    )
    var neg_lens = LspCodeLens(
        base_rng,
        None,
        String(
            '{"kind":"refs","uri":"file:///ws/s.mojo","name":"target",'
            '"line":-1,"char":4}'
        ),
    )
    assert_false(
        Bool(
            resolve_code_lens(
                neg_lens, ws_files, None, rctx, List[String]()
            ).command
        )
    )
    var no_ver_lens = LspCodeLens(
        base_rng,
        None,
        String(
            '{"kind":"refs","uri":"file:///ws/s.mojo","name":"target",'
            '"line":0,"char":4}'
        ),
    )
    var no_ver_res = resolve_code_lens(
        no_ver_lens, ws_files, None, rctx, List[String]()
    )
    assert_true(Bool(no_ver_res.command))
    var bad_json_lens = LspCodeLens(base_rng, None, String("{bad"))
    assert_false(
        Bool(
            resolve_code_lens(
                bad_json_lens, ws_files, None, rctx, List[String]()
            ).command
        )
    )

    # 2. hierarchy optional-field omission and declId UInt32/negative guards.
    assert_equal(
        _hi_make_data_json(String(""), String(""), True, UInt32(7), 2),
        String('{"declId":7,"isMojoc":true,"itemIdx":2}'),
    )
    assert_equal(
        _hi_make_data_json(String("pkg.m"), String("S"), False, UInt32(7), 3),
        String(
            '{"declId":7,"isMojoc":false,"itemIdx":3,'
            '"modName":"pkg.m","owner":"S"}'
        ),
    )
    var h_wrap = _hi_parse_data_json(String('{"declId":4294967296}'))
    assert_equal(h_wrap[3], INVALID_RAW_ID)
    var h_neg = _hi_parse_data_json(String('{"declId":-5}'))
    assert_equal(h_neg[3], INVALID_RAW_ID)
    var h_ovf = _hi_parse_data_json(String('{"declId":99999999999999999999999999}'))
    assert_equal(h_ovf[3], INVALID_RAW_ID)
    var h_min = _hi_parse_data_json(String('{"declId":7,"itemIdx":2}'))
    assert_equal(h_min[0], String(""))
    assert_equal(h_min[1], String(""))
    assert_false(h_min[2])
    assert_equal(h_min[3], UInt32(7))
    assert_equal(h_min[4], 2)

    # 3. completion all 4 schemas, optional omission, and UInt32 id guard.
    assert_equal(
        _make_base_data_json(UInt32(12)), String('{"src":"base","id":12}')
    )
    assert_equal(
        _make_base_field_data_json(UInt32(12), String("x"), String("Int")),
        String('{"src":"field","id":12,"name":"x","type":"Int"}'),
    )
    assert_equal(
        _make_cst_data_json(1, String("foo")),
        String('{"src":"cst","item":1,"name":"foo"}'),
    )
    assert_equal(
        _make_cst_data_json(1, String("foo"), String(""), Optional(Int64(9))),
        String('{"src":"cst","item":1,"name":"foo"}'),
    )
    assert_equal(
        _make_cst_data_json(
            1, String("foo"), String("file:///a.mojo"), Optional(Int64(9))
        ),
        String(
            '{"src":"cst","item":1,"name":"foo",'
            '"uri":"file:///a.mojo","ver":9}'
        ),
    )
    assert_equal(
        _make_mod_data_json(String("pkg.fire_mod")),
        String('{"src":"mod","mod":"pkg.fire_mod"}'),
    )
    var bimg = _load_cached_base_image()
    var wrap_base_item = LspCompletionItem(
        label=String("x"),
        kind=LspCompletionKind.function,
        data_json=String('{"src":"base","id":4294967296}'),
    )
    var wrap_base_out = resolve_completion_item_base_only(wrap_base_item, bimg)
    assert_equal(wrap_base_out.detail, String(""))
    assert_false(Bool(wrap_base_out.docstring))
    var wrap_field_item = LspCompletionItem(
        label=String("x"),
        kind=LspCompletionKind.field,
        data_json=String('{"src":"field","id":4294967296,"name":"x"}'),
    )
    var wrap_field_out = resolve_completion_item_base_only(wrap_field_item, bimg)
    assert_equal(wrap_field_out.detail, String(""))
    var mod_item = LspCompletionItem(
        label=String("fire_mod"),
        kind=LspCompletionKind.module,
        data_json=_make_mod_data_json(String("pkg.fire_mod")),
    )
    var mod_out = resolve_completion_item_base_only(mod_item, bimg)
    assert_equal(mod_out.detail, String("module pkg.fire_mod"))

    # Duplicate "uri" in _rewrite_completion_data_uri uses last-wins semantics.
    var vmap = Dict[String, String]()
    var dup_uri_rewritten = _rewrite_completion_data_uri(
        String(
            '{"src":"cst","item":0,"name":"f",'
            '"uri":"file:///virtual.mojo","uri":"file:///other.mojo"}'
        ),
        String("file:///virtual.mojo"),
        String("vscode-notebook-cell://nb/c0"),
        vmap,
    )
    assert_false("vscode-notebook-cell://nb/c0" in dup_uri_rewritten)
    var dup_uri_match = _rewrite_completion_data_uri(
        String(
            '{"src":"cst","item":0,"name":"f",'
            '"uri":"file:///other.mojo","uri":"file:///virtual.mojo"}'
        ),
        String("file:///virtual.mojo"),
        String("vscode-notebook-cell://nb/c0"),
        vmap,
    )
    assert_true(
        '"uri":"vscode-notebook-cell://nb/c0"' in dup_uri_match, dup_uri_match
    )

    # 4. semantic_features inlay hint schemas, recv omission, and resolve.
    assert_equal(
        _make_type_hint_data_json(String("file:///a.mojo"), String("List[Int]")),
        String('{"kind":"type","uri":"file:///a.mojo","name":"List"}'),
    )
    assert_equal(
        _make_param_hint_data_json(
            String("file:///a.mojo"), String("f"), String(""), String("x")
        ),
        String('{"kind":"param","uri":"file:///a.mojo","callee":"f","param":"x"}'),
    )
    assert_equal(
        _make_param_hint_data_json(
            String("file:///a.mojo"), String("f"), String("self"), String("x")
        ),
        String(
            '{"kind":"param","uri":"file:///a.mojo","callee":"f",'
            '"recv":"self","param":"x"}'
        ),
    )
    var ih_src = String("struct MyType:\n    pass\n")
    var ih_tree = parse_source(ih_src, PARSE_FULL)
    var ih_int = StringInterner()
    var ih_it = extract_item_tree_from_tree(FileId(UInt32(99)), ih_tree, ih_int)
    var ih_bad = resolve_inlay_hint(
        LspInlayHint(
            LspPosition(UInt32(0), UInt32(0)),
            String(": MyType"),
            LSP_INLAY_TYPE,
            data_json=String("{bad"),
        ),
        ih_src,
        FileLineIndex(ih_src),
        ih_tree,
        ih_it,
        ih_int,
        String("file:///a.mojo"),
    )
    assert_false(Bool(ih_bad.tooltip))
    var ih_good = resolve_inlay_hint(
        LspInlayHint(
            LspPosition(UInt32(0), UInt32(0)),
            String(": MyType"),
            LSP_INLAY_TYPE,
            data_json=_make_type_hint_data_json(
                String("file:///a.mojo"), String("MyType[Int]")
            ),
        ),
        ih_src,
        FileLineIndex(ih_src),
        ih_tree,
        ih_it,
        ih_int,
        String("file:///a.mojo"),
    )
    assert_equal(ih_good.tooltip.or_else(String("")), String("Type `MyType`"))


def main() raises:
    var r = TestRunner("mo_v4.lsp.l2")
    r.run("completion_mode1_member_access", test_completion_mode1_member_access)
    r.run(
        "completion_mode2_contextual_dot", test_completion_mode2_contextual_dot
    )
    r.run("completion_mode3_imports", test_completion_mode3_imports)
    r.run("completion_mode4_kwargs", test_completion_mode4_kwargs)
    r.run(
        "completion_mode5_lexical_and_resolve",
        test_completion_mode5_lexical_and_resolve,
    )
    r.run("completion_latency_p99", test_completion_latency_p99)
    r.run("signature_help", test_signature_help)
    r.run("inlay_hints", test_inlay_hints)
    r.run(
        "references_rename_and_highlight", test_references_rename_and_highlight
    )
    r.run(
        "type_definition_and_implementation",
        test_type_definition_and_implementation,
    )
    r.run(
        "code_actions_and_match_quickfix", test_code_actions_and_match_quickfix
    )
    r.run(
        "upstream_initialize_and_diagnostics",
        test_upstream_initialize_and_diagnostics,
    )
    r.run(
        "upstream_unused_value_quickfix_and_uri_match",
        test_upstream_unused_value_quickfix_and_uri_match,
    )
    r.run(
        "upstream_match_exhaustiveness_and_styles",
        test_upstream_match_exhaustiveness_and_styles,
    )
    r.run("server_l2_dispatch", test_server_l2_dispatch)
    r.run(
        "prebuilt_packages_enabled_by_default",
        test_prebuilt_packages_enabled_by_default,
    )
    r.run(
        "isolated_per_file_diagnostics_and_edits",
        test_isolated_per_file_diagnostics_and_edits,
    )
    r.run("incremental_sema_tables_parity", test_incremental_sema_tables_parity)
    r.run(
        "semantic_snapshot_and_isolated_refs_rename",
        test_semantic_snapshot_and_isolated_refs_rename,
    )
    r.run(
        "b1_b2_b3_scoping_and_dedup_ranges",
        test_b1_b2_b3_scoping_and_dedup_ranges,
    )
    r.run(
        "ws3a_lsp_protocol_lifecycle_and_resolve",
        test_ws3a_lsp_protocol_lifecycle_and_resolve,
    )
    r.run(
        "ws3_b1_member_rename_and_uri_edge_cases",
        test_ws3_b1_member_rename_and_uri_edge_cases,
    )
    r.run("ws3_b1_lexer_dot_regressions", test_ws3_b1_lexer_dot_regressions)
    r.run(
        "wave4_lsp_regressions_and_notebooks",
        test_wave4_lsp_regressions_and_notebooks,
    )
    r.run("imported_member_dynamic_ver", test_imported_member_dynamic_ver)
    r.run(
        "cancel_midflight_normal_return_emits_32800",
        test_cancel_midflight_normal_return_emits_32800,
    )
    r.run("wave4_r2_regressions", test_wave4_r2_regressions)
    r.run("wave4_r3_regressions", test_wave4_r3_regressions)
    r.run("wave4_r4_regressions", test_wave4_r4_regressions)
    r.run("wave4_r5_regressions", test_wave4_r5_regressions)
    r.run("sota_cli_flags_and_doctor", test_sota_cli_flags_and_doctor)
    r.run("sota_capability_negotiation", test_sota_capability_negotiation)
    r.run(
        "sota_deferred_roots_config_and_folders",
        test_sota_deferred_roots_config_and_folders,
    )
    r.run(
        "sota_progress_watchers_and_live_config",
        test_sota_progress_watchers_and_live_config,
    )
    r.run(
        "sota_exit_cancel_and_notebook_hygiene",
        test_sota_exit_cancel_and_notebook_hygiene,
    )
    r.run(
        "sota_ws_c_dispatch_and_notebooks",
        test_sota_ws_c_dispatch_and_notebooks,
    )
    r.run(
        "sota_ws_d_dispatch_and_notebooks",
        test_sota_ws_d_dispatch_and_notebooks,
    )
    r.run("sota_wave3_regressions", test_sota_wave3_regressions)
    r.run("sota_slow_pass_progress_gating", test_sota_slow_pass_progress_gating)
    r.run(
        "m4_data_json_serde_and_u32_guards",
        test_m4_data_json_serde_and_u32_guards,
    )
    r.finish()
