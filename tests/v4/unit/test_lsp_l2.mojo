"""Unit & latency benchmark tests for L2 semantic LSP (`completion` & `semantic_features`)."""

from std.collections import Dict, List, Optional
from std.os.path import join
from std.time import perf_counter_ns

from mo_v4.base import (
    FileId,
    FileLineIndex,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
)
from mo_v4.lsp.completion import (
    CompletionCache,
    CompletionContextKind,
    CompletionHooks,
    analyze_completion_cursor,
    compute_completions,
    compute_completions_fast_block,
    reparse_completion_block,
    resolve_completion_item,
)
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
)
from mo_v4.lsp.json import JsonDoc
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
from mo_v4.lsp.server import LspServerV4, LspV4CliConfig
from mo_v4.lsp.syntax_features import compute_document_symbols
from mo_v4.mojoc_base import (
    BASE_IMAGE_SECTION_COUNT,
    FrozenBaseImage,
    default_cache_dir,
)
from mo_v4.syntax import PARSE_FULL, extract_item_tree_from_tree, parse_source
from mo_v4.vfs import InMemoryFileSystem, OsFileSystem, VfsStore

from _harness import TestRunner, assert_equal, assert_false, assert_true


def _load_cached_base_image() -> Optional[FrozenBaseImage]:
    """Open the prebuilt `base_1.3.0_*.moimg` from cache without depending on `mo_v4.engine`."""
    var dir = default_cache_dir()
    var fs = OsFileSystem()
    if not fs.is_dir(dir):
        return None
    try:
        var entries = fs.list_dir(dir)
        for i in range(len(entries)):
            var nm = entries[i]
            if nm.startswith("base_") and nm.endswith(".moimg"):
                var full = join(dir, nm)
                var img = FrozenBaseImage.open(full)
                if img.header().section_count < UInt32(BASE_IMAGE_SECTION_COUNT):
                    continue
                return Optional(img)
    except:
        pass
    return None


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
        "        return \"\"\n"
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
        String("/demo.mojo"), src, li, LspPosition(UInt32(15), UInt32(14)),
        tree, itree, interner, cache, bimg, None,
    )
    assert_true(_has_label(r_p.items, String("x")), "expected Point.x")
    assert_true(_has_label(r_p.items, String("y")), "expected Point.y")
    assert_true(_has_label(r_p.items, String("norm")), "expected Point.norm")
    assert_true(_has_label(r_p.items, String("show")), "expected inherited Printable.show")

    # Chained member access `seg.start.`.
    var r_chain = compute_completions(
        String("/demo.mojo"), src, li, LspPosition(UInt32(16), UInt32(22)),
        tree, itree, interner, cache, bimg, None,
    )
    assert_true(_has_label(r_chain.items, String("norm")), "expected Segment.start.norm")

    # BaseImage `String.` and alias-unwrapped `Int.` (if cached base image available).
    if bimg:
        var r_s = compute_completions(
            String("/demo.mojo"), src, li, LspPosition(UInt32(17), UInt32(14)),
            tree, itree, interner, cache, bimg, None, CompletionHooks(), 500,
        )
        assert_true(len(r_s.items) > 0, "expected String members from BaseImage")
        assert_true(_has_label(r_s.items, String("byte_length")) or _has_label(r_s.items, String("startswith")), "expected String method")

        var r_n = compute_completions(
            String("/demo.mojo"), src, li, LspPosition(UInt32(18), UInt32(14)),
            tree, itree, interner, cache, bimg, None,
        )
        assert_true(len(r_n.items) > 0, "expected Int members from alias-unwrapped SIMD")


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
        String("/color.mojo"), src, li, LspPosition(UInt32(6), UInt32(25)),
        tree, itree, interner, cache, None, None,
    )
    assert_true(_has_label(r_assign.items, String("Red")), "expected .Red")
    assert_true(_has_label(r_assign.items, String("Green")), "expected .Green")
    assert_true(_has_label(r_assign.items, String("Blue")), "expected .Blue")

    # `case .` inside `match c:`
    var r_case = compute_completions(
        String("/color.mojo"), src, li, LspPosition(UInt32(8), UInt32(14)),
        tree, itree, interner, cache, None, None,
    )
    assert_true(_has_label(r_case.items, String("Red")), "expected .Red in case")

    # `return .`
    var r_ret = compute_completions(
        String("/color.mojo"), src, li, LspPosition(UInt32(10), UInt32(12)),
        tree, itree, interner, cache, None, None,
    )
    assert_true(_has_label(r_ret.items, String("Blue")), "expected .Blue in return")

    # `paint(.`
    var r_arg = compute_completions(
        String("/color.mojo"), src, li, LspPosition(UInt32(13), UInt32(15)),
        tree, itree, interner, cache, None, None,
    )
    assert_true(_has_label(r_arg.items, String("Green")), "expected .Green in call arg")


def test_completion_mode3_imports() raises:
    var bimg = _load_cached_base_image()
    var mem = InMemoryFileSystem()
    mem.mkdir(String("/ws"))
    mem.mkdir(String("/ws/mypkg"))
    mem.write_file(String("/ws/mypkg/__init__.mojo"), String(""))
    mem.write_file(String("/ws/mypkg/helpers.mojo"), String("def help():\n    pass\n"))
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
        String("/ws/main.mojo"), src, li, LspPosition(UInt32(2), UInt32(20)),
        tree, itree, interner, cache, bimg, vfs_opt, hooks,
    )
    assert_true(_has_label(r_vfs.items, String("helpers")), "expected VFS module helpers")

    if bimg:
        var r_mod = compute_completions(
            String("/ws/main.mojo"), src, li, LspPosition(UInt32(0), UInt32(12)),
            tree, itree, interner, cache, bimg, vfs_opt, hooks,
        )
        assert_true(_has_label(r_mod.items, String("collections")), "expected std.collections")

        var r_sym = compute_completions(
            String("/ws/main.mojo"), src, li, LspPosition(UInt32(1), UInt32(30)),
            tree, itree, interner, cache, bimg, vfs_opt, hooks,
        )
        assert_true(_has_label(r_sym.items, String("List")), "expected List from std.collections")

        var r_multi = compute_completions(
            String("/ws/main.mojo"), src, li, LspPosition(UInt32(4), UInt32(6)),
            tree, itree, interner, cache, bimg, vfs_opt, hooks,
        )
        assert_true(_has_label(r_multi.items, String("Dict")), "expected Dict in multiline import")


def test_completion_mode4_kwargs() raises:
    var src = String(
        "def draw(x: Int, y: Int, color: String = \"black\", width: Int = 1):\n"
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
        "    draw(1, color=\"red\", )\n"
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
        String("/kw.mojo"), src, li, LspPosition(UInt32(11), UInt32(25)),
        tree, itree, interner, cache, None, None,
    )
    assert_false(_has_label(r_draw.items, String("x=")), "x already supplied positionally")
    assert_false(_has_label(r_draw.items, String("color=")), "color already supplied as kwarg")
    assert_true(_has_label(r_draw.items, String("y=")), "expected y=")
    assert_true(_has_label(r_draw.items, String("width=")), "expected width=")

    # `b.resize(d` -> skips `self`, suggests `dw=` & `dh=`
    var r_meth = compute_completions(
        String("/kw.mojo"), src, li, LspPosition(UInt32(12), UInt32(14)),
        tree, itree, interner, cache, None, None,
    )
    assert_false(_has_label(r_meth.items, String("self=")), "self must be skipped")
    assert_true(_has_label(r_meth.items, String("dw=")), "expected dw=")
    assert_true(_has_label(r_meth.items, String("dh=")), "expected dh=")

    # `@fieldwise_init` struct constructor `Box(w`
    var r_ctor = compute_completions(
        String("/kw.mojo"), src, li, LspPosition(UInt32(13), UInt32(17)),
        tree, itree, interner, cache, None, None,
    )
    assert_true(_has_label(r_ctor.items, String("w=")), "expected Box constructor w=")


def test_completion_mode5_lexical_and_resolve() raises:
    var bimg = _load_cached_base_image()
    var src = String(
        "# Adds two integers together.\n"
        "def my_adder(alpha: Int, beta: Int) -> Int:\n"
        "    var local_acc = alpha + beta\n"
        "    # loc\n"
        "    var s = \"loc\"\n"
        "    return loc\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(5)), tree, interner)
    var cache = CompletionCache()

    # Inside comment -> empty list.
    var r_cmt = compute_completions(
        String("/lex.mojo"), src, li, LspPosition(UInt32(3), UInt32(9)),
        tree, itree, interner, cache, bimg, None,
    )
    assert_equal(len(r_cmt.items), 0, "no completion in comment")

    # Inside string literal -> empty list.
    var r_str = compute_completions(
        String("/lex.mojo"), src, li, LspPosition(UInt32(4), UInt32(16)),
        tree, itree, interner, cache, bimg, None,
    )
    assert_equal(len(r_str.items), 0, "no completion in string")

    # Lexical prefix `loc` -> local `local_acc`
    var r_loc = compute_completions(
        String("/lex.mojo"), src, li, LspPosition(UInt32(5), UInt32(14)),
        tree, itree, interner, cache, bimg, None,
    )
    assert_true(_has_label(r_loc.items, String("local_acc")), "expected local_acc")

    # Module decl + lazy `completionItem/resolve`
    var r_mod = compute_completions(
        String("/lex.mojo"), src, li, LspPosition(UInt32(5), UInt32(11)),
        tree, itree, interner, cache, bimg, None, CompletionHooks(), 500,
    )
    var add_item_opt = _find_item(r_mod.items, String("my_adder"))
    assert_true(Bool(add_item_opt), "expected module decl my_adder")
    var resolved = resolve_completion_item(
        add_item_opt.value(), src, tree, itree, interner, bimg
    )
    assert_true("def my_adder" in resolved.detail, String("got detail: ", resolved.detail))
    assert_true(Bool(resolved.docstring), "expected docstring on resolved CST item")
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
    assert_true(_has_label(r_mod.items, String("return")), "expected keyword return")
    assert_true(_has_label(r_mod.items, String("comptime")), "expected keyword comptime")

    # Verify incremental block slice helper returns only enclosing function
    var blk = reparse_completion_block(None, src, Int(li.byte_offset_from_utf16(src, LspPosition(UInt32(5), UInt32(14)))), prefix_only=True)
    assert_true(Int(blk.text_len()) < src.byte_length(), "prefix block slice smaller than file")


def test_completion_latency_p99() raises:
    """Benchmark fast completion path over a 1000-line file; verify p99 <= 10.0 ms."""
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
        src.write("(a: Int, b: Int) -> Int:\n    var tmp = a + b\n    return tmp\n\n")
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
    _ = compute_completions_fast_block(String("/bench.mojo"), src, li, p_member, cache, bimg, None)
    _ = compute_completions_fast_block(String("/bench.mojo"), src, li, p_dot, cache, bimg, None)
    _ = compute_completions_fast_block(String("/bench.mojo"), src, li, p_kw, cache, bimg, None)
    _ = compute_completions_fast_block(String("/bench.mojo"), src, li, p_lex, cache, bimg, None)

    var samples = List[Float64](capacity=160)
    for _ in range(40):
        var t0 = perf_counter_ns()
        var r0 = compute_completions_fast_block(String("/bench.mojo"), src, li, p_member, cache, bimg, None)
        var t1 = perf_counter_ns()
        assert_true(len(r0.items) >= 0)
        samples.append(Float64(t1 - t0) / 1_000_000.0)

        var t2 = perf_counter_ns()
        var r1 = compute_completions_fast_block(String("/bench.mojo"), src, li, p_dot, cache, bimg, None)
        var t3 = perf_counter_ns()
        assert_true(len(r1.items) >= 0)
        samples.append(Float64(t3 - t2) / 1_000_000.0)

        var t4 = perf_counter_ns()
        var r2 = compute_completions_fast_block(String("/bench.mojo"), src, li, p_kw, cache, bimg, None)
        var t5 = perf_counter_ns()
        assert_true(len(r2.items) >= 0)
        samples.append(Float64(t5 - t4) / 1_000_000.0)

        var t6 = perf_counter_ns()
        var r3 = compute_completions_fast_block(String("/bench.mojo"), src, li, p_lex, cache, bimg, None)
        var t7 = perf_counter_ns()
        assert_true(len(r3.items) > 0)
        samples.append(Float64(t7 - t6) / 1_000_000.0)

    _sort_f64(samples)
    var n = len(samples)
    var p50 = samples[(n * 50) // 100]
    var p95 = samples[(n * 95) // 100]
    var p99 = samples[(n * 99) // 100]
    print("  [completion bench] n=", n, "lines=", total_lines, "p50=", p50, "ms p95=", p95, "ms p99=", p99, "ms")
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
    assert_equal(sh.value().active_signature, 1, "expected 3-arg overload selected")
    assert_equal(sh.value().active_parameter, 1, "expected activeParameter=1")

    # `acc.add(10, )` cursor after comma -> strips self, active_parameter == 1 (`weight`)
    var sh_m = compute_signature_help(
        src, li, LspPosition(UInt32(13), UInt32(16)), tree, itree, interner
    )
    assert_true(Bool(sh_m), "expected signatureHelp for acc.add")
    assert_equal(len(sh_m.value().signatures[0].parameters), 2, "self must be stripped")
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
        "    var title = \"ok\"\n"
        "    var explicit: Int = 7\n"
        "    var p = Pair(1, 2)\n"
        "    _ = add_xy(10, height=20)\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(7)), tree, interner)
    var full = LspRange(LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(20), UInt32(0)))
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
    files.append(WorkspaceFileDoc(String("file:///mod_a.mojo"), String("/mod_a.mojo"), src_a, True))
    files.append(WorkspaceFileDoc(String("file:///mod_b.mojo"), String("/mod_b.mojo"), src_b, False))
    var mentions = build_mention_index_snapshot(files)
    var li_a = FileLineIndex(src_a)
    var tree_a = parse_source(src_a, PARSE_FULL)
    var int_a = StringInterner()
    var itree_a = extract_item_tree_from_tree(FileId(UInt32(8)), tree_a, int_a)

    # Document highlight on local `acc` (line 1, col 8): 2 writes, 2 reads (NOT unrelated()!)
    var hls = compute_document_highlight(
        src_a, li_a, LspPosition(UInt32(1), UInt32(8)), tree_a, itree_a, int_a
    )
    assert_equal(len(hls), 4, "expected 4 highlights for local acc inside compute_total")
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
        String("file:///mod_a.mojo"), src_a, li_a,
        LspPosition(UInt32(0), UInt32(6)), files, True, Optional(mentions.copy())
    )
    assert_equal(len(refs_all), 3, "decl in mod_a + import & call in mod_b")
    var refs_no_decl = compute_workspace_references(
        String("file:///mod_a.mojo"), src_a, li_a,
        LspPosition(UInt32(0), UInt32(6)), files, False, Optional(mentions.copy())
    )
    assert_equal(len(refs_no_decl), 2, "import & call without decl")

    # Prepare rename guards
    assert_false(
        Bool(prepare_rename(src_a, li_a, LspPosition(UInt32(0), UInt32(1)), tree_a, itree_a, int_a, bimg)),
        "must reject renaming keyword def",
    )
    var prep_ok = prepare_rename(
        src_a, li_a, LspPosition(UInt32(0), UInt32(6)), tree_a, itree_a, int_a, bimg
    )
    assert_true(Bool(prep_ok))
    assert_equal(prep_ok.value().placeholder, String("compute_total"))

    # Rename collision & keyword guards
    var r_kw = compute_rename(
        String("file:///mod_a.mojo"), src_a, li_a, LspPosition(UInt32(0), UInt32(6)),
        String("return"), files, bimg, Optional(mentions.copy())
    )
    assert_false(Bool(r_kw[0]), "cannot rename to keyword")

    var r_coll = compute_rename(
        String("file:///mod_a.mojo"), src_a, li_a, LspPosition(UInt32(0), UInt32(6)),
        String("unrelated"), files, bimg, Optional(mentions.copy())
    )
    assert_false(Bool(r_coll[0]), "must guard collision with existing top-level decl")

    # Valid workspace-wide rename
    var r_ok = compute_rename(
        String("file:///mod_a.mojo"), src_a, li_a, LspPosition(UInt32(0), UInt32(6)),
        String("sum_total"), files, bimg, Optional(mentions.copy())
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
    files.append(WorkspaceFileDoc(String("file:///shapes.mojo"), String("/shapes.mojo"), src_types, True))
    var li = FileLineIndex(src_types)
    var tree = parse_source(src_types, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(9)), tree, interner)

    # `typeDefinition` on local `c` -> `struct Circle` at line 4
    var td_c = compute_type_definition(
        src_types, li, LspPosition(UInt32(19), UInt32(8)), tree, itree, interner, files, bimg
    )
    assert_true(Bool(td_c), "expected typeDefinition for c")
    assert_false(td_c.value().is_mojoc)
    assert_equal(td_c.value().location.value().range.start.line, UInt32(4))

    # `typeDefinition` on `s: String` -> virtual `mojoc://` URI
    if bimg:
        var td_s = compute_type_definition(
            src_types, li, LspPosition(UInt32(20), UInt32(8)), tree, itree, interner, files, bimg
        )
        assert_true(Bool(td_s), "expected typeDefinition for String param")
        assert_true(td_s.value().is_mojoc)
        assert_true(td_s.value().virtual_uri.value().startswith("mojoc://"))

    # `implementation` on `trait Drawable` -> Circle + Square
    var impls = compute_implementation(
        src_types, li, LspPosition(UInt32(0), UInt32(8)), files, bimg
    )
    assert_true(len(impls) >= 2, "expected Circle and Square implementing Drawable")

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
            LspRange(LspPosition(UInt32(7), UInt32(8)), LspPosition(UInt32(7), UInt32(12))),
            Severity.ERROR,
            String("E_UNKNOWN"),
            String("use of unknown declaration 'colr'"),
        )
    )
    diags.append(
        LspDiagnostic(
            String("file:///fix.mojo"),
            LspRange(LspPosition(UInt32(9), UInt32(8)), LspPosition(UInt32(9), UInt32(12))),
            Severity.WARNING,
            String("W_UNUSED"),
            String("unused variable 'temp'"),
        )
    )
    diags.append(
        LspDiagnostic(
            String("file:///fix.mojo"),
            LspRange(LspPosition(UInt32(9), UInt32(15)), LspPosition(UInt32(9), UInt32(18))),
            Severity.ERROR,
            String("E_COPY"),
            String("value cannot be implicitly copied"),
        )
    )

    var req = LspRange(LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(13), UInt32(0)))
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
            assert_false(txt.endswith("\n"), "upstream scaffold omits trailing newline")
    assert_true(saw_match_fix, "expected missing match cases refactor action")
    assert_true(_has_action_title_substr(actions, String("alias")))
    assert_true(_has_action_title_substr(actions, String("fn")))
    assert_true(_has_action_title_substr(actions, String("borrowed")))
    assert_true(_has_action_title_substr(actions, String("owned")))
    assert_true(_has_action_title_substr(actions, String("inout")))
    assert_true(_has_action_title_substr(actions, String("Did you mean 'color'")))
    assert_true(_has_action_title_substr(actions, String("Prefix unused 'temp'")))
    assert_true(_has_action_title_substr(actions, String(".copy()")))
    assert_true(_has_action_title_substr(actions, String("^")))

    # `only_kinds: ["refactor"]` returns only the match refactor (excludes all quickfixes).
    var only_ref = List[String]()
    only_ref.append(String("refactor"))
    var ref_actions = compute_code_actions(
        String("file:///fix.mojo"), src, li, req, diags, tree, itree, interner, only_ref
    )
    assert_equal(len(ref_actions), 1, "refactor filter must return only match refactor")
    assert_equal(ref_actions[0].title, String("Add missing cases"))
    assert_equal(ref_actions[0].kind, String("refactor"))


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
    assert_true(init_out[0].startswith('{"id":0,"jsonrpc":"2.0","result":'), init_out[0])
    assert_true('"notebookDocumentSync"' in init_out[0], init_out[0])
    assert_true('"notebookType":"jupyter-notebook"' in init_out[0], init_out[0])
    assert_true('"scheme":"file"' in init_out[0], init_out[0])
    assert_true('"language":"mojo"' in init_out[0], init_out[0])
    assert_true('"textDocumentSync":{"change":2,"openClose":true,"save":true}' in init_out[0], init_out[0])
    assert_true('"name":"mojo-lsp-server"' in init_out[0], init_out[0])
    assert_false('"typeDefinitionProvider"' in init_out[0], init_out[0])
    assert_false('"workspaceSymbolProvider"' in init_out[0], init_out[0])

    # publishDiagnostics emits "diagnostics" before "uri" and "version".
    var open_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///empty.mojo","languageId":"mojo","version":1,'
            '"text":"def foo(flag: Bool):\\n    match flag:\\n    print(flag)\\n"}}}'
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
    assert_true('"uri":"test:///empty.mojo","version":1' in open_out[0], open_out[0])
    assert_false('"code":' in open_out[0], open_out[0])

    # Missing return diagnostic matches upstream diagnostics.test verbatim.
    var open_mr = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///foo.mojo","languageId":"mojo","version":1,'
            '"text":"def foo() -> Int:\\n  var _i = 10"}}}'
        )
    )
    assert_equal(len(open_mr), 1)
    assert_true('"category":"Parse Error"' in open_mr[0], open_mr[0])
    assert_false('"code":' in open_mr[0], open_mr[0])
    assert_true(
        '"message":"return expected at end of function with results"' in open_mr[0],
        open_mr[0],
    )
    assert_true(
        '"range":{"end":{"character":7,"line":0},"start":{"character":4,"line":0}}'
        in open_mr[0],
        open_mr[0],
    )
    assert_true('"severity":1,"source":"mojo"' in open_mr[0], open_mr[0])
    assert_true('"uri":"test:///foo.mojo","version":1' in open_mr[0], open_mr[0])

    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":3,"method":"shutdown"}'))
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_equal(srv.exit_code, 0)


def test_upstream_unused_value_quickfix_and_uri_match() raises:
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"capabilities":{}}}')
    )
    # Opens test:///foo.mojo, requests codeAction with file:///foo.mojo!
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///foo.mojo","languageId":"mojo","version":1,'
            '"text":"from std.simd import Int\\ndef foo():\\n Int()\\n"}}}'
        )
    )
    var ca = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"file:///foo.mojo"},'
            '"range":{"start":{"line":0,"character":8},"end":{"line":0,"character":10}},'
            '"context":{"diagnostics":[{"range":{"start":{"line":2,"character":1},"end":{"line":2,"character":6}},'
            '"message":"\'Int\' value is unused; assign to \'_\' to discard the result",'
            '"severity":2,"source":"mojo"}],"only":["quickfix"],"triggerKind":1}}}'
        )
    )
    assert_equal(len(ca), 1)
    assert_true('"test:///foo.mojo"' in ca[0], ca[0])
    assert_true('"newText":"_ = "' in ca[0], ca[0])
    assert_true('"isPreferred":true' in ca[0], ca[0])
    assert_true('"kind":"quickfix"' in ca[0], ca[0])
    assert_true(
        '"title":"\'Int\' value is unused; assign to \'_\' to discard the result"' in ca[0],
        ca[0],
    )
    assert_false('"category"' in ca[0], ca[0])
    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}'))
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_upstream_match_exhaustiveness_and_styles() raises:
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"capabilities":{}}}')
    )

    # 1. Optional[Int]: warning on line 1 col 4..9, refactor .none (no parens), no body hit.
    var d_opt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///foo.mojo","languageId":"mojo","version":1,'
            '"text":"def foo(x: Optional[Int]):\\n    match x:\\n    case .some(_):\\n        pass\\n"}}}'
        )
    )
    assert_true(
        "'match' is not exhaustive; missing case for 'none'" in d_opt[0], d_opt[0]
    )
    var ca_opt = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///foo.mojo"},'
            '"range":{"start":{"line":1,"character":4},"end":{"line":1,"character":9}},'
            '"context":{"diagnostics":[{"range":{"start":{"line":1,"character":4},"end":{"line":1,"character":9}},'
            '"message":"\'match\' is not exhaustive; missing case for \'none\'","severity":2,"source":"mojo"}],"triggerKind":1}}}'
        )
    )
    assert_true('"newText":"\\n    case .none:\\n        pass"' in ca_opt[0], ca_opt[0])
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
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///union.mojo","languageId":"mojo","version":1,'
            '"text":"union Tok:\\n    case eof()\\n    case word(String)\\n    case span(Int, Int)\\n\\ndef foo(t: Tok):\\n    match t:\\n    print(1)\\n"}}}'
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
        '\\n    case .eof():\\n        pass\\n    case .word(_):\\n        pass\\n    case .span(_, _):\\n        pass'
        in ca_u[0],
        ca_u[0],
    )

    # 3. Incomplete comptime match
    var d_ct = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///comptime.mojo","languageId":"mojo","version":1,'
            '"text":"def foo[flag: Bool]():\\n    comptime match flag:\\n"}}}'
        )
    )
    assert_true(
        "'match' statement must have at least one 'case' block" in d_ct[0], d_ct[0]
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
        '"newText":"\\n    case False:\\n        pass\\n    case True:\\n        pass"'
        in ca_ct[0],
        ca_ct[0],
    )
    assert_true('"character":24,"line":1' in ca_ct[0], ca_ct[0])

    # 4. Large Tuple[Bool, Bool, Bool, Bool] capped at 8 cases
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///large.mojo","languageId":"mojo","version":1,'
            '"text":"def foo(flags: Tuple[Bool, Bool, Bool, Bool]):\\n    match flags:\\n    print(flags)\\n"}}}'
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
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///styles.mojo","languageId":"mojo","version":1,'
            '"text":"@fieldwise_init\\nstruct Flags:\\n    var a: Bool\\n    var b: Bool\\n\\ndef foo(flag: Bool, f: Flags):\\n    match flag:\\n        case True: pass\\n\\n    match flag, flag:\\n    case True, _: pass\\n\\n    match f:\\n    case Flags(a=True, b=True): pass\\n"}}}'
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
    assert_true('"newText":"\\n        case False:\\n            pass"' in ca_s1[0], ca_s1[0])
    var ca_s2 = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"textDocument/codeAction","params":{'
            '"textDocument":{"uri":"test:///styles.mojo"},'
            '"range":{"start":{"line":9,"character":10},"end":{"line":9,"character":10}},'
            '"context":{"diagnostics":[],"triggerKind":1}}}'
        )
    )
    assert_true(
        '"newText":"\\n    case False, False:\\n        pass\\n    case False, True:\\n        pass"'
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
        '"newText":"\\n    case Flags(a=False, b=False):\\n        pass\\n    case Flags(a=False, b=True):\\n        pass\\n    case Flags(a=True, b=False):\\n        pass"'
        in ca_s3[0],
        ca_s3[0],
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":9,"method":"shutdown"}'))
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
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"file:///srv.mojo","languageId":"mojo","version":1,"text":"',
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
    var cdoc = JsonDoc.parse(comp[0]).doc.copy()
    var cres = cdoc.obj_get(cdoc.root, "result").value()
    var citems = cdoc.obj_get_array(cres, "items").value()
    var mc_json = String("")
    for i in range(cdoc.arr_len(citems)):
        var node = cdoc.arr_get(citems, i)
        if cdoc.obj_get_string(node, "label").or_else(String("")) == "make_circle":
            mc_json = cdoc.serialize_node(node)
            break
    assert_true(mc_json.byte_length() > 0, "expected make_circle item JSON")
    var res_out = srv.handle_message(
        String('{"jsonrpc":"2.0","id":3,"method":"completionItem/resolve","params":', mc_json, '}')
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
            '{"jsonrpc":"2.0","id":12,"method":"textDocument/codeAction",'
            '"params":{"textDocument":{"uri":"file:///srv.mojo"},'
            '"range":{"start":{"line":12,"character":8},"end":{"line":12,"character":9}},'
            '"context":{"diagnostics":[{"range":{"start":{"line":12,"character":8},"end":{"line":12,"character":9}},'
            '"severity":2,"code":"W_UNUSED","message":"unused variable \'n\'"}]}}}'
        )
    )
    assert_equal(len(ca), 1)
    assert_true("Prefix unused" in ca[0], ca[0])

    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":13,"method":"shutdown"}'))
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_equal(srv.exit_code, 0)


def test_prebuilt_packages_enabled_by_default() raises:
    var bimg = _load_cached_base_image()
    var cfg = LspV4CliConfig()
    assert_false(cfg.disable_prebuilt_packages, "default CLI config must enable prebuilt packages")
    var srv = LspServerV4(cfg^, bimg)
    assert_false(srv.disable_prebuilt_packages, "LspServerV4 must keep prebuilt packages enabled")
    if not bimg:
        return

    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var open_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///stdlib_check.mojo","languageId":"mojo","version":1,'
            '"text":"from std.collections import Dict, List\\n'
            'def make_list() -> List[Int]:\\n    var xs = List[Int]()\\n    return xs\\n"}}}'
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
    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}'))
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
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///dir_a/a.mojo","languageId":"mojo","version":1,'
            '"text":"from nonexistent_pkg_a import foo\\ndef a() -> Int:\\n    return 1\\n"}}}'
        )
    )
    assert_equal(len(out_a), 1)
    assert_true("nonexistent_pkg_a" in out_a[0], out_a[0])

    var out_b = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///dir_b/b.mojo","languageId":"mojo","version":1,'
            '"text":"def ok() -> Int:\\n    return 1\\n"}}}'
        )
    )
    assert_equal(len(out_b), 1)
    assert_false("nonexistent_pkg_a" in out_b[0], String("leaked diag from a.mojo: ", out_b[0]))
    assert_true('"diagnostics":[]' in out_b[0], String("expected clean b.mojo: ", out_b[0]))

    # 2. Repeated body edits (trivia, stmt, syntax error, fix) must not accumulate diagnostics.
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"test:///dir_c/c.mojo","languageId":"mojo","version":1,'
            '"text":"def keep(x: Int) -> Int:\\n    return x\\n\\n'
            'def edit_me() -> Int:\\n    # start\\n    return 1\\n"}}}'
        )
    )
    var err_len_first = -1
    var ver = 2
    for i in range(5):
        var err_out = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"test:///dir_c/c.mojo","version":',
                ver,
                '},"contentChanges":[{"range":{"start":{"line":4,"character":0},'
                '"end":{"line":4,"character":60}},"text":"    var _bad = ("}]}}'
            )
        )
        ver += 1
        assert_equal(len(err_out), 1)
        assert_false('"diagnostics":[]' in err_out[0], String("expected syntax error: ", err_out[0]))
        var cur_diag_len = err_out[0].find(',"uri":').or_else(-1)
        assert_true(cur_diag_len > 0, err_out[0])
        if err_len_first < 0:
            err_len_first = cur_diag_len
        else:
            assert_equal(cur_diag_len, err_len_first, "diagnostic payload grew across edits")

        var fix_out = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
                '{"textDocument":{"uri":"test:///dir_c/c.mojo","version":',
                ver,
                '},"contentChanges":[{"range":{"start":{"line":4,"character":0},'
                '"end":{"line":4,"character":60}},"text":"    # clean ',
                i,
                '"}]}}'
            )
        )
        ver += 1
        assert_equal(len(fix_out), 1)
        assert_true('"diagnostics":[]' in fix_out[0], String("expected clean fix: ", fix_out[0]))

    # Trivia-only edit keeps clean diagnostics.
    var ws_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
            '{"textDocument":{"uri":"test:///dir_c/c.mojo","version":',
            ver,
            '},"contentChanges":[{"range":{"start":{"line":4,"character":0},'
            '"end":{"line":4,"character":60}},"text":"    "}]}}'
        )
    )
    assert_true(len(ws_out) == 0 or '"diagnostics":[]' in ws_out[0], "trivia edit must stay clean")

    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}'))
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
    var escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    _ = fresh.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"',
            uri,
            '","languageId":"mojo","version":1,"text":"',
            escaped,
            '"}}}'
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
    _ = fresh.handle_message(String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}'))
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
        "        var bad: Int = \"oops\"\n"
        "        return self.v\n"
        "\n"
        "def edit_me(a: Int) -> Int:\n"
        "    # clean start\n"
        "    return a\n"
        "\n"
        "def tail(z: Int) -> Int:\n"
        "    var t: Int = \"tail_err\"\n"
        "    return z\n"
    )
    var esc = initial.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"',
            uri,
            '","languageId":"mojo","version":1,"text":"',
            esc,
            '"}}}'
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text, bimg)

    # 1. Transient unbalanced delimiter inside edit_me (line 12).
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
            '{"textDocument":{"uri":"',
            uri,
            '","version":2},"contentChanges":[{"range":{"start":{"line":12,"character":0},'
            '"end":{"line":12,"character":17}},"text":"    var _broken_0 = ("}]}}'
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text, bimg)

    # 2. Recover to multi-line clean body (shifts tail() downward by +2 lines).
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
            '{"textDocument":{"uri":"',
            uri,
            '","version":3},"contentChanges":[{"range":{"start":{"line":12,"character":0},'
            '"end":{"line":12,"character":21}},"text":"    # clean line 1\\n    var ok_v = 1\\n    _ = ok_v"}]}}'
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text, bimg)

    # 3. Edit tail() AFTER edit_me shifted tail's abs_off (tests offset-shift guard).
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
            '{"textDocument":{"uri":"',
            uri,
            '","version":4},"contentChanges":[{"range":{"start":{"line":18,"character":0},'
            '"end":{"line":18,"character":28}},"text":"    var t: Int = z"}]}}'
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text, bimg)

    # 4. Edit struct method Box.get() body (tests container root_child_idx & item_tree patch).
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
            '{"textDocument":{"uri":"',
            uri,
            '","version":5},"contentChanges":[{"range":{"start":{"line":8,"character":0},'
            '"end":{"line":8,"character":30}},"text":"        var bad: Int = self.v"}]}}'
        )
    )
    _assert_diags_match_fresh(srv, uri, srv.docs[uri].text, bimg)

    # Verify documentSymbol remains accurate after in-place ItemTree handle patching.
    var dsym = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/documentSymbol",'
            '"params":{"textDocument":{"uri":"',
            uri,
            '"}}}'
        )
    )
    assert_equal(len(dsym), 1)
    assert_true('"name":"Box"' in dsym[0], dsym[0])
    assert_true('"name":"get"' in dsym[0], dsym[0])
    assert_true('"name":"edit_me"' in dsym[0], dsym[0])
    assert_true('"name":"tail"' in dsym[0], dsym[0])

    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":3,"method":"shutdown"}'))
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
        "    _ = pick(\"str\")\n"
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
    assert_false(saw_b_call, "Beta call b.run() must NOT leak into Alpha.run references")
    assert_false(saw_b_decl, "Beta.run decl must NOT leak into Alpha.run references")

    # 2. Rename Alpha.run must NOT rename b.run() or Beta.run.
    var ren_a = compute_rename(
        uri, src, li, LspPosition(UInt32(2), UInt32(8)), String("alpha_run"), files, bimg
    )
    assert_true(Bool(ren_a[0]), ren_a[1])
    var a_edit = ren_a[0].value().copy()
    assert_equal(len(a_edit.uris), 1)
    assert_equal(len(a_edit.edits[0]), 2, "only Alpha.run decl + a.run() call")

    # 3. Shadowed local `outer` (decl at line 20, inner shadow at line 22).
    var ren_outer = compute_rename(
        uri, src, li, LspPosition(UInt32(20), UInt32(8)), String("outer_v"), files, bimg
    )
    assert_true(Bool(ren_outer[0]), ren_outer[1])
    var o_edits = ren_outer[0].value().edits[0].copy()
    assert_equal(len(o_edits), 2, "outer decl (line 20) + return (line 24) only")
    for ei in range(len(o_edits)):
        assert_true(o_edits[ei].range.start.line != UInt32(22), "inner shadowed outer must stay untouched")
        assert_true(o_edits[ei].range.start.line != UInt32(23), "inner shadowed use must stay untouched")

    # 4. signatureHelp selects String overload at `pick(|"str")` via sema_overload.
    var sh = compute_signature_help(
        src, li, LspPosition(UInt32(19), UInt32(13)), tree, itree, interner, bimg
    )
    assert_true(Bool(sh), "expected signatureHelp for pick")
    var sh_v = sh.value().copy()
    assert_equal(len(sh_v.signatures), 2)
    assert_true("String" in sh_v.signatures[sh_v.active_signature].label, sh_v.signatures[sh_v.active_signature].label)

    # 5. Stale-while-revalidate snapshot survives partial syntax edit inside LspServerV4.
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = not Bool(bimg)
    var srv = LspServerV4(cfg^, base_image_override=bimg)
    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'))
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":'
            '{"textDocument":{"uri":"',
            uri,
            '","languageId":"mojo","version":1,"text":"struct SnapBox:\\n    var val: Int\\n"}}}'
        )
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":2,"method":"$/sync","params":{}}'))
    assert_true(srv.docs[uri].sem_snapshot.valid, "expected valid LspSemanticSnapshot after full check")
    _ = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":'
            '{"textDocument":{"uri":"',
            uri,
            '","version":2},"contentChanges":[{"range":{"start":{"line":1,"character":16},'
            '"end":{"line":1,"character":16}},"text":"\\n    def broken("}]}}'
        )
    )
    assert_true(srv.docs[uri].sem_snapshot.valid, "stale-while-revalidate must preserve last good sem_snapshot")

    # 6. Snapshot alias & member completion + inlayHint return type lookup.
    var snap = LspSemanticSnapshot()
    snap.valid = True
    snap.local_alias_targets[String("MyAlpha")] = String("Alpha")
    var mdict = Dict[String, LspMemberSummary]()
    mdict[String("ext_method")] = LspMemberSummary(String("() -> Int"), True, False, String(""), List[String]())
    snap.local_struct_members[String("Alpha")] = mdict^
    var fn_src = String("def use_alias(x: MyAlpha):\n    _ = x.\n")
    var fli = FileLineIndex(fn_src)
    var ftree = parse_source(fn_src, PARSE_FULL)
    var fint = StringInterner()
    var fit = extract_item_tree_from_tree(FileId(UInt32(21)), ftree, fint)
    var ccache = CompletionCache()
    var clist = compute_completions(
        String("/alias.mojo"), fn_src, fli, LspPosition(UInt32(1), UInt32(10)),
        ftree, fit, fint, ccache, bimg, None, CompletionHooks(), 100, Optional(snap.copy())
    )
    assert_true(_has_label(clist.items, String("ext_method")), "expected snapshot extension method after alias unwrap")

    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":3,"method":"shutdown"}'))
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
    dup_files.append(WorkspaceFileDoc(dup_uri, String("/dup_b1.mojo"), dup_src, True))
    var dup_li = FileLineIndex(dup_src)
    var dup_tree = parse_source(dup_src, PARSE_FULL)
    var dup_int = StringInterner()
    var dup_itree = extract_item_tree_from_tree(FileId(UInt32(30)), dup_tree, dup_int)
    var dsyms = compute_document_symbols(dup_tree, dup_itree, dup_int, dup_src, dup_li)
    var beta_val_line: UInt32 = 999
    for ri in range(len(dsyms.roots)):
        var r_idx = dsyms.roots[ri]
        var pname = dsyms.nodes[r_idx].name
        for ci in range(len(dsyms.nodes[r_idx].children)):
            var c_idx = dsyms.nodes[r_idx].children[ci]
            if dsyms.nodes[c_idx].name == "val":
                if pname == "Beta":
                    beta_val_line = dsyms.nodes[c_idx].selection_range.start.line
                elif pname == "Alpha":
                    assert_equal(dsyms.nodes[c_idx].selection_range.start.line, UInt32(1))
    assert_equal(beta_val_line, UInt32(4), "Beta.val documentSymbol must point to line 4, not Alpha.val")

    var ren_bv = compute_rename(
        dup_uri, dup_src, dup_li, LspPosition(UInt32(4), UInt32(8)), String("beta_val"), dup_files, bimg
    )
    assert_true(Bool(ren_bv[0]), ren_bv[1])
    var bv_edits = ren_bv[0].value().edits[0].copy()
    assert_equal(len(bv_edits), 2, "only Beta.val decl (line 4) and self.val (line 6)")
    for ei in range(len(bv_edits)):
        var ln = bv_edits[ei].range.start.line
        assert_true(ln == UInt32(4) or ln == UInt32(6), "Alpha.val must NOT be renamed")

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
    sc_files.append(WorkspaceFileDoc(sc_uri, String("/scope_b2b3.mojo"), sc_src, True))
    var sc_li = FileLineIndex(sc_src)

    var ren_outer_x = compute_rename(
        sc_uri, sc_src, sc_li, LspPosition(UInt32(6), UInt32(16)), String("outer_x"), sc_files, bimg
    )
    assert_true(Bool(ren_outer_x[0]), ren_outer_x[1])
    var ox_edits = ren_outer_x[0].value().edits[0].copy()
    assert_equal(len(ox_edits), 3, "test_scopes param (line 6) + 2 usages on line 10 only")
    for ei in range(len(ox_edits)):
        var ln = ox_edits[ei].range.start.line
        assert_true(ln == UInt32(6) or ln == UInt32(10), "other/inner x must NOT be renamed")

    var ren_inner_x = compute_rename(
        sc_uri, sc_src, sc_li, LspPosition(UInt32(8), UInt32(14)), String("inner_x"), sc_files, bimg
    )
    assert_true(Bool(ren_inner_x[0]), ren_inner_x[1])
    var ix_edits = ren_inner_x[0].value().edits[0].copy()
    assert_equal(len(ix_edits), 2, "inner param (line 8) + inner body (line 9) only")
    for ei in range(len(ix_edits)):
        var ln = ix_edits[ei].range.start.line
        assert_true(ln == UInt32(8) or ln == UInt32(9), "outer x must NOT be renamed")

    var ren_local_val = compute_rename(
        sc_uri, sc_src, sc_li, LspPosition(UInt32(7), UInt32(8)), String("local_v"), sc_files, bimg
    )
    assert_true(Bool(ren_local_val[0]), ren_local_val[1])
    var lv_edits = ren_local_val[0].value().edits[0].copy()
    assert_equal(len(lv_edits), 2, "local var value (line 7) + usage (line 10) only")
    for ei in range(len(lv_edits)):
        var ln = lv_edits[ei].range.start.line
        assert_true(ln == UInt32(7) or ln == UInt32(10), "top-level def value() must NOT be renamed")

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
    ml_files.append(WorkspaceFileDoc(ml_uri, String("/multiline_r1.mojo"), ml_src, True))
    var ml_li = FileLineIndex(ml_src)

    # Multi-line top-level `ml_a`: param `x` from body usage (line 13 -> param line 10).
    var refs_mla_x = compute_workspace_references(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(13), UInt32(14)), ml_files
    )
    assert_equal(len(refs_mla_x), 2, "ml_a param x refs from body must be lines 10 & 13")
    for ri in range(len(refs_mla_x)):
        var ln = refs_mla_x[ri].range.start.line
        assert_true(ln == UInt32(10) or ln == UInt32(13), "ml_a param x leaked outside ml_a")
    var ren_mla_x = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(13), UInt32(14)), String("x_a"), ml_files, bimg
    )
    assert_true(Bool(ren_mla_x[0]), ren_mla_x[1])
    var mla_x_edits = ren_mla_x[0].value().edits[0].copy()
    assert_equal(len(mla_x_edits), 2, "ml_a param x rename from body must hit lines 10 & 13 only")
    for ei in range(len(mla_x_edits)):
        var ln = mla_x_edits[ei].range.start.line
        assert_true(ln == UInt32(10) or ln == UInt32(13), "ml_a param x rename leaked")

    # Multi-line top-level `ml_a`: local `var tmp` (isolated from ml_b, m1, m2).
    var refs_mla_tmp = compute_workspace_references(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(13), UInt32(8)), ml_files
    )
    assert_equal(len(refs_mla_tmp), 2, "ml_a local tmp refs must be lines 13 & 15 only")
    var ren_mla_tmp = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(13), UInt32(8)), String("tmp_a"), ml_files, bimg
    )
    assert_true(Bool(ren_mla_tmp[0]), ren_mla_tmp[1])
    var mla_tmp_edits = ren_mla_tmp[0].value().edits[0].copy()
    assert_equal(len(mla_tmp_edits), 2, "ml_a local tmp rename must hit lines 13 & 15 only")
    for ei in range(len(mla_tmp_edits)):
        var ln = mla_tmp_edits[ei].range.start.line
        assert_true(ln == UInt32(13) or ln == UInt32(15), "ml_a tmp leaked outside ml_a")

    # Multi-line `ml_b` with trailing `)` on last param line: `elem_e` from body (20 -> 19) and decl (19 -> 20).
    var ren_mlb_elem = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(20), UInt32(18)), String("el"), ml_files, bimg
    )
    assert_true(Bool(ren_mlb_elem[0]), ren_mlb_elem[1])
    var mlb_el_edits = ren_mlb_elem[0].value().edits[0].copy()
    assert_equal(len(mlb_el_edits), 2, "ml_b elem_e rename from body must hit lines 19 & 20")
    for ei in range(len(mlb_el_edits)):
        var ln = mlb_el_edits[ei].range.start.line
        assert_true(ln == UInt32(19) or ln == UInt32(20), "ml_b elem_e rename wrong lines")
    var ren_mlb_elem_decl = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(19), UInt32(4)), String("el2"), ml_files, bimg
    )
    assert_true(Bool(ren_mlb_elem_decl[0]), ren_mlb_elem_decl[1])
    var mlb_eld_edits = ren_mlb_elem_decl[0].value().edits[0].copy()
    assert_equal(len(mlb_eld_edits), 2, "ml_b elem_e rename from trailing-`)` line must hit 19 & 20")

    # Multi-line `struct BoxML` method `m1`: param `x` (29 -> 27) and local `var tmp` (29, 30).
    var refs_m1_x = compute_workspace_references(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(29), UInt32(30)), ml_files
    )
    assert_equal(len(refs_m1_x), 2, "BoxML.m1 param x refs must be lines 27 & 29 only")
    var ren_m1_x = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(29), UInt32(30)), String("xm1"), ml_files, bimg
    )
    assert_true(Bool(ren_m1_x[0]), ren_m1_x[1])
    var m1_x_edits = ren_m1_x[0].value().edits[0].copy()
    assert_equal(len(m1_x_edits), 2, "BoxML.m1 param x rename must hit lines 27 & 29 only")
    for ei in range(len(m1_x_edits)):
        var ln = m1_x_edits[ei].range.start.line
        assert_true(ln == UInt32(27) or ln == UInt32(29), "BoxML.m1 param x leaked")

    var ren_m1_tmp = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(29), UInt32(12)), String("tm1"), ml_files, bimg
    )
    assert_true(Bool(ren_m1_tmp[0]), ren_m1_tmp[1])
    var m1_tmp_edits = ren_m1_tmp[0].value().edits[0].copy()
    assert_equal(len(m1_tmp_edits), 2, "BoxML.m1 local tmp rename must hit lines 29 & 30 only")
    for ei in range(len(m1_tmp_edits)):
        var ln = m1_tmp_edits[ei].range.start.line
        assert_true(ln == UInt32(29) or ln == UInt32(30), "BoxML.m1 tmp leaked")

    # Multi-line `def` local `var top_c` shadowing top-level `def top_c()`.
    var ren_ml_topc = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(14), UInt32(8)), String("local_tc"), ml_files, bimg
    )
    assert_true(Bool(ren_ml_topc[0]), ren_ml_topc[1])
    var ml_tc_edits = ren_ml_topc[0].value().edits[0].copy()
    assert_equal(len(ml_tc_edits), 2, "multi-line local top_c must hit lines 14 & 15 only")
    for ei in range(len(ml_tc_edits)):
        var ln = ml_tc_edits[ei].range.start.line
        assert_true(ln == UInt32(14) or ln == UInt32(15), "top-level def top_c() must NOT be renamed")

    # NB-1: renaming top-level `def value()` must NOT touch `struct S: var value: Int`.
    var ren_top_val = compute_rename(
        ml_uri, ml_src, ml_li, LspPosition(UInt32(3), UInt32(4)), String("top_value"), ml_files, bimg
    )
    assert_true(Bool(ren_top_val[0]), ren_top_val[1])
    var tv_edits = ren_top_val[0].value().edits[0].copy()
    assert_equal(len(tv_edits), 1, "top-level def value() must NOT rename struct S.value")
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
        "def other_toks() -> Int:\n"
        "    var toks = 7\n"
        "    return toks\n"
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
    assert_equal(len(tup_toks_edits), 2, "ml_tup local toks must hit lines 6 & 7 only")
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
    assert_true(saw_t6 and saw_t7, "ml_tup toks must cover distinct lines 6 and 7")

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
    assert_equal(len(tup_p_edits), 3, "ml_tup param p_ml must hit lines 1, 6 & 7")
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
        WorkspaceFileDoc(f_param_uri, String("/f_param.mojo"), f_param_src, True)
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
    assert_equal(len(fp_toks_edits), 2, "f_param local toks must hit lines 8 & 9 only")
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
    assert_true(saw_fp8 and saw_fp9, "f_param toks must cover distinct lines 8 and 9")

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
    assert_equal(len(fp_xh_edits), 3, "f_param header param x must hit lines 3, 8 & 9")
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

def main() raises:
    var r = TestRunner("mo_v4.lsp.l2")
    r.run("completion_mode1_member_access", test_completion_mode1_member_access)
    r.run("completion_mode2_contextual_dot", test_completion_mode2_contextual_dot)
    r.run("completion_mode3_imports", test_completion_mode3_imports)
    r.run("completion_mode4_kwargs", test_completion_mode4_kwargs)
    r.run("completion_mode5_lexical_and_resolve", test_completion_mode5_lexical_and_resolve)
    r.run("completion_latency_p99", test_completion_latency_p99)
    r.run("signature_help", test_signature_help)
    r.run("inlay_hints", test_inlay_hints)
    r.run("references_rename_and_highlight", test_references_rename_and_highlight)
    r.run("type_definition_and_implementation", test_type_definition_and_implementation)
    r.run("code_actions_and_match_quickfix", test_code_actions_and_match_quickfix)
    r.run("upstream_initialize_and_diagnostics", test_upstream_initialize_and_diagnostics)
    r.run("upstream_unused_value_quickfix_and_uri_match", test_upstream_unused_value_quickfix_and_uri_match)
    r.run("upstream_match_exhaustiveness_and_styles", test_upstream_match_exhaustiveness_and_styles)
    r.run("server_l2_dispatch", test_server_l2_dispatch)
    r.run("prebuilt_packages_enabled_by_default", test_prebuilt_packages_enabled_by_default)
    r.run("isolated_per_file_diagnostics_and_edits", test_isolated_per_file_diagnostics_and_edits)
    r.run("incremental_sema_tables_parity", test_incremental_sema_tables_parity)
    r.run("semantic_snapshot_and_isolated_refs_rename", test_semantic_snapshot_and_isolated_refs_rename)
    r.run("b1_b2_b3_scoping_and_dedup_ranges", test_b1_b2_b3_scoping_and_dedup_ranges)
    r.finish()
