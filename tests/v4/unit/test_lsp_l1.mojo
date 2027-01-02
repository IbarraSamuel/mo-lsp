"""Unit & DST tests for `mo_v4.lsp` scheduler, L1 syntax features, and server lifecycle."""

from std.atomic import Atomic, Ordering
from std.collections import List, Optional
from std.ffi import c_int, external_call
from std.memory import ArcPointer, MutOpaquePointer, MutPointer, Pointer
from std.os import mkdir, remove, rmdir
from std.sys import inlined_assembly, stderr

from mo_v4.base import (
    FileId,
    FileLineIndex,
    FrozenArc,
    LspPosition,
    LspRange,
    StringInterner,
)
from mo_v4.engine import load_or_build_base_image
from mo_v4.lsp.json import (
    JsonDocument,
    JsonError,
    Mode,
    Result,
    json_get_str,
    parse_lsp_json_eager,
)


def _unwrap_ok_eager(
    var res: Result[JsonDocument[Mode.eager, ImmUntrackedOrigin], JsonError],
    msg: String = "",
) raises -> JsonDocument[Mode.eager, ImmUntrackedOrigin]:
    if res.is_ok():
        return res^.unsafe_take_value()
    var err = res^.unsafe_take_error()
    raise Error(String(msg, ": ", String(err)) if msg.byte_length() > 0 else String(err))
from mo_v4.lsp.protocol import ERR_CONTENT_MODIFIED, ERR_REQUEST_CANCELLED
from mo_v4.lsp.scheduler import (
    ActiveRequestTable,
    AdaptiveDebouncer,
    CANCEL_CONTENT_MODIFIED,
    CANCEL_REQUESTED,
    CancelRaceResult,
    CancelledIdSet,
    DEFAULT_DEBOUNCE_MAX_MS,
    DEFAULT_DEBOUNCE_MIN_MS,
    DebounceRunStats,
    PRIO_CANCEL,
    PRIO_INTERACTIVE,
    PRIO_LATENCY,
    PRIO_OPEN_DIAG,
    PRIO_SEMANTIC,
    PRIO_WORKSPACE,
    PriorityQueue,
    WheelDebouncer,
    sim_run_cancel_race,
    sim_run_debounce_burst,
    sim_run_priority_dispatch,
)
from mo_v4.lsp.semantic_features import compute_lsp_module_name
from mo_v4.lsp.server import LspServerV4, LspV4CliConfig, OpenDocV4
from mo_v4.lsp.syntax_features import (
    MlSpansIndex,
    SemanticTokensCache,
    _is_byte_in_string_or_comment,
    build_ml_spans_index,
    collect_file_workspace_symbols,
    compute_definition_l1,
    compute_definition_local,
    compute_document_symbols,
    compute_folding_ranges,
    compute_hover_l1,
    compute_hover_local,
    compute_selection_ranges,
    compute_workspace_symbols,
    extract_cst_decorator_meta,
    extract_declared_traits_from_cst_header,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.resolve import ResolverContext
from mo_v4.syntax import PARSE_FULL, extract_item_tree_from_tree, parse_source
from mo_v4.vfs import InMemoryFileSystem, VfsStore
from perno import Duration, FiberIo, sim_run
from perno.spi import SimProactor, WorkerHandle
from perno.sys.thread import Thread

from _harness import TestRunner, assert_equal, assert_false, assert_true


def _run_bimg_test(
    mut runner: TestRunner,
    name: String,
    bimg: Optional[FrozenBaseImage],
    test_fn: def(Optional[FrozenBaseImage]) thin raises -> None,
):
    if runner.filter.byte_length() > 0:
        if runner.filter not in name and runner.filter not in runner.suite_name:
            runner.total_skipped += 1
            return
    runner.total_run += 1
    try:
        test_fn(bimg)
        runner.total_passed += 1
    except e:
        runner.total_failed += 1
        print(
            "FAIL ",
            runner.suite_name,
            "::",
            name,
            ": ",
            e,
            sep="",
            file=stderr,
        )


def _contains(hay: String, needle: String) -> Bool:
    return needle in hay


def test_sim_debounce_coalescing() raises:
    """5 rapid edits (0,10,20,30,40ms) with 75ms debounce -> EXACTLY 1 diag run for v5.
    """

    def _burst(mut io: FiberIo[SimProactor]) raises -> DebounceRunStats:
        var gaps = List[Int]()
        gaps.append(0)
        gaps.append(10)
        gaps.append(10)
        gaps.append(10)
        gaps.append(10)
        return sim_run_debounce_burst(io, gaps, debounce_ms=75)

    var res = sim_run(_burst, seed=UInt64(0x10B1), strict_fds=True)
    assert_equal(res.value.diag_runs, 1, "expected 1 coalesced diag run")
    assert_equal(res.value.last_diag_version, 5, "expected version 5")
    assert_equal(res.value.cancelled_edits, 4, "expected 4 cancelled edits")
    assert_true(res.zero_leaks, "sim_run reported memory leak")
    assert_equal(res.open_fds, 0, "sim_run leaked fd")
    assert_true(
        res.virtual_now_ns >= Duration.ms(110).as_ns(),
        "expected debounce to wait until ~115ms",
    )


def test_wheel_debounce_and_adaptive_bounds() raises:
    var deb = AdaptiveDebouncer()
    assert_equal(deb.min_ms, DEFAULT_DEBOUNCE_MIN_MS)
    assert_equal(deb.max_ms, DEFAULT_DEBOUNCE_MAX_MS)
    var t: UInt64 = 0
    for _ in range(10):
        var d = deb.next_delay_ms(t, is_edit=True)
        assert_true(d >= 75 and d <= 150, "debounce escaped [75, 150] ms")
        t += Duration.ms(10).as_ns()
    assert_equal(deb.current_ms, 150)
    deb.record_diag_duration_ms(5)
    assert_true(deb.current_ms < 150 and deb.current_ms >= 75)

    var wheel = WheelDebouncer(UInt64(0))
    var wh = WorkerHandle.standalone()
    var now_ns: UInt64 = 0
    var uri = String("file:///burst.mojo")
    for i in range(5):
        wheel.schedule(uri, Int64(i + 1), 75, now_ns)
        now_ns += Duration.ms(10).as_ns()
        var early = wheel.advance(now_ns, wh)
        assert_equal(len(early), 0, "wheel fired early during burst")
    assert_equal(wheel.total_coalesced, 4)
    now_ns += Duration.ms(90).as_ns()
    var ready = wheel.advance(now_ns, wh)
    assert_equal(len(ready), 1)
    assert_equal(ready[0][0], uri)
    assert_equal(ready[0][1], Int64(5))
    assert_equal(wheel.active_count(), 0)


def test_sim_priority_latency_preemption() raises:
    """Verify priority 0 (cancel) > 1 (completion) > 2 (hover) > 3 (semtok) > 4 (diag) > 5 (ws).
    """

    def _dispatch(mut io: FiberIo[SimProactor]) raises -> List[String]:
        var pq = PriorityQueue()
        _ = pq.enqueue(
            PRIO_WORKSPACE, String("ws-1"), String("workspace/symbol")
        )
        _ = pq.enqueue(
            PRIO_OPEN_DIAG,
            String("diag-1"),
            String("textDocument/diagnostic"),
            String("file:///a.mojo"),
        )
        _ = pq.enqueue(
            PRIO_SEMANTIC,
            String("sem-1"),
            String("textDocument/semanticTokens/range"),
        )
        _ = pq.enqueue(
            PRIO_INTERACTIVE, String("hov-1"), String("textDocument/hover")
        )
        _ = pq.enqueue(
            PRIO_LATENCY, String("cmp-1"), String("textDocument/completion")
        )
        _ = pq.enqueue(PRIO_CANCEL, String("diag-1"), String("$/cancelRequest"))
        return sim_run_priority_dispatch(io, pq)

    var res = sim_run(_dispatch, seed=UInt64(0x10B2), strict_fds=True)
    assert_true(res.zero_leaks)
    assert_equal(res.open_fds, 0)
    var order = res.value.copy()
    assert_equal(len(order), 6)
    assert_equal(order[0], String("CANCEL:diag-1"))
    assert_equal(order[1], String("cmp-1"))
    assert_equal(order[2], String("hov-1"))
    assert_equal(order[3], String("sem-1"))
    assert_equal(order[4], String("SKIP:diag-1"))
    assert_equal(order[5], String("ws-1"))


def test_sim_cancel_race_and_bounded_ids() raises:
    def _race_cancel(mut io: FiberIo[SimProactor]) raises -> CancelRaceResult:
        return sim_run_cancel_race(
            io, cancel_delay_ms=5, work_duration_ms=50, content_modified=False
        )

    var r1 = sim_run(_race_cancel, seed=UInt64(0x10B3), strict_fds=True)
    assert_true(r1.value.cancelled)
    assert_false(r1.value.completed)
    assert_equal(r1.value.error_code, ERR_REQUEST_CANCELLED)
    assert_true(r1.zero_leaks)
    assert_equal(r1.open_fds, 0)

    def _race_mod(mut io: FiberIo[SimProactor]) raises -> CancelRaceResult:
        return sim_run_cancel_race(
            io, cancel_delay_ms=5, work_duration_ms=50, content_modified=True
        )

    var r2 = sim_run(_race_mod, seed=UInt64(0x10B4), strict_fds=True)
    assert_true(r2.value.cancelled)
    assert_equal(r2.value.error_code, ERR_CONTENT_MODIFIED)
    assert_true(r2.zero_leaks)
    assert_equal(r2.open_fds, 0)

    # Bounded `CancelledIdSet` eviction + clear on finish.
    var cset = CancelledIdSet(capacity=3)
    cset.mark(String("1"), CANCEL_REQUESTED)
    cset.mark(String("2"), CANCEL_CONTENT_MODIFIED)
    cset.mark(String("3"), CANCEL_REQUESTED)
    cset.mark(String("4"), CANCEL_REQUESTED)
    assert_equal(cset.count(), 3)
    assert_equal(Int(cset.get_kind(String("1"))), 0)
    assert_equal(Int(cset.get_kind(String("2"))), Int(CANCEL_CONTENT_MODIFIED))
    cset.clear(String("2"))
    assert_equal(Int(cset.get_kind(String("2"))), 0)
    assert_equal(cset.count(), 2)


def test_hover_and_def_with_base_image(bimg: Optional[FrozenBaseImage]) raises:
    assert_true(Bool(bimg), "expected std.mojoc FrozenBaseImage")

    var src = String(
        "struct Pair:\n"
        "    var x: Int\n"
        "\n"
        "def use_pair(p: Pair) -> Int:\n"
        "    return p.x\n"
    )
    var uri = String("file:///tmp/demo.mojo")
    var fid = FileId(UInt32(1))
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(fid, tree, interner)
    var li = FileLineIndex(src)

    # Hover on `Int` (line 1, col 11) -> resolved BaseImage signature mentioning `Int`.
    var hov_int = compute_hover_local(
        uri,
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(1), UInt32(11)),
        bimg,
    )
    assert_true(Bool(hov_int), "expected hover for Int")
    assert_true(_contains(hov_int.value().contents, String("Int")))
    assert_true(_contains(hov_int.value().contents, String("mojoc://")))

    # Goto-definition on `Pair` (line 3, col 16) -> local `.mojo` span at line 0.
    var def_pair = compute_definition_local(
        uri,
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(3), UInt32(16)),
        bimg,
    )
    assert_true(Bool(def_pair), "expected goto_def for Pair")
    assert_false(def_pair.value().is_mojoc)
    assert_equal(def_pair.value().location.value().range.start.line, UInt32(0))

    # Goto-definition on `Int` -> virtual `mojoc://` URI + synthesized stub.
    var def_int = compute_definition_local(
        uri,
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(1), UInt32(11)),
        bimg,
    )
    assert_true(Bool(def_int), "expected goto_def for Int")
    assert_true(def_int.value().is_mojoc)
    var vuri = def_int.value().virtual_uri.value()
    assert_true(vuri.startswith("mojoc://"), vuri)
    assert_true(def_int.value().synthesized_stub.value().byte_length() > 0)


def test_document_and_workspace_symbols(bimg: Optional[FrozenBaseImage]) raises:
    var src = String(
        "struct Greeter:\n"
        "    var name: String\n"
        "    def greet(self) -> String:\n"
        "        return self.name\n"
        "\n"
        "def helper_fn() -> Int:\n"
        "    return 1\n"
    )
    var uri = String("file:///tmp/greeter.mojo")
    var fid = FileId(UInt32(2))
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(fid, tree, interner)
    var li = FileLineIndex(src)

    var dsyms = compute_document_symbols(tree, itree, interner, src, li)
    assert_equal(len(dsyms.roots), 2, "expected Greeter + helper_fn")
    assert_equal(dsyms.nodes[dsyms.roots[0]].name, String("Greeter"))
    assert_true(
        len(dsyms.nodes[dsyms.roots[0]].children) >= 2,
        "expected member symbols",
    )

    var ws_entries = collect_file_workspace_symbols(
        uri, tree, itree, interner, src, li
    )
    var ws_local = compute_workspace_symbols(String("greet"), ws_entries, bimg)
    assert_true(
        len(ws_local) >= 2, "expected case-insensitive Greeter/greet match"
    )
    var ws_base = compute_workspace_symbols(
        String("String"), ws_entries, bimg, limit=20
    )
    assert_true(len(ws_base) > 0, "expected BaseImage String match")


def test_semantic_tokens_full_delta_range() raises:
    var src1 = String("def foo(x: Int) -> Int:\n    return x + 1\n")
    var src2 = String("def foo(x: Int) -> Int:\n    return x + 22\n")
    var uri = String("file:///tmp/toks.mojo")
    var t1 = parse_source(src1, PARSE_FULL)
    var li1 = FileLineIndex(src1)
    var t2 = parse_source(src2, PARSE_FULL)
    var li2 = FileLineIndex(src2)

    var cache = SemanticTokensCache(max_uris=4, max_revs=4)
    var full1 = cache.compute_full(uri, t1, src1, li1)
    assert_true(Bool(full1.result_id))
    assert_true(len(full1.data) > 0)
    assert_equal(len(full1.data) % 5, 0)

    var rid1 = full1.result_id.value()
    # Unchanged delta -> empty edits.
    var d_same = cache.compute_delta(uri, rid1, t1, src1, li1)
    assert_true(d_same[0], "expected delta response for cached resultId")
    assert_equal(len(d_same[1].edits), 0)

    # Changed delta -> non-empty minimal edit.
    var d_chg = cache.compute_delta(uri, rid1, t2, src2, li2)
    assert_true(d_chg[0])
    assert_true(len(d_chg[1].edits) > 0)

    # Range query on line 0 only -> strictly fewer ints than full.
    var rng = LspRange(
        LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(0), UInt32(23))
    )
    var rtoks = cache.compute_range(t1, src1, li1, rng)
    assert_true(len(rtoks.data) > 0 and len(rtoks.data) < len(full1.data))


def test_folding_and_selection_ranges() raises:
    var src = String(
        "import os\n"
        "import sys\n"
        "\n"
        "# comment line 1\n"
        "# comment line 2\n"
        "\n"
        "def f():\n"
        '    var s = """line1\n'
        'line2"""\n'
        "    var y = 42\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var li = FileLineIndex(src)

    var folds = compute_folding_ranges(tree, src, li)
    var saw_imports = False
    var saw_comment = False
    var saw_region = False
    for i in range(len(folds)):
        if folds[i].kind == "imports":
            saw_imports = True
        elif folds[i].kind == "comment":
            saw_comment = True
        elif folds[i].kind == "region":
            saw_region = True
    assert_true(saw_imports, "expected imports folding range")
    assert_true(saw_comment, "expected comment folding range")
    assert_true(saw_region, "expected block/string region folding range")

    var positions = List[LspPosition]()
    positions.append(LspPosition(UInt32(9), UInt32(12)))  # on `42`
    var sels = compute_selection_ranges(tree, src, li, positions)
    assert_equal(len(sels), 1)
    assert_true(len(sels[0]) >= 2, "expected nested parent CST chain")


def test_pull_diagnostics_and_server_lifecycle() raises:
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)

    # Pre-initialize request -> -32002.
    var pre = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"textDocument/hover","params":{}}'
        )
    )
    assert_equal(len(pre), 1)
    assert_true(_contains(pre[0], String("-32002")))

    # Initialize.
    var init_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"capabilities":{}}}'
        )
    )
    assert_equal(len(init_out), 1)
    assert_true(_contains(init_out[0], String("diagnosticProvider")))
    assert_true(_contains(init_out[0], String("semanticTokensProvider")))

    # Open broken document -> push diagnostics emitted.
    var open_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///tmp/pull.mojo","languageId":"mojo","version":1,"text":"def'
            ' broken(\\n    return 1\\n"}}}'
        )
    )
    assert_equal(len(open_out), 1)
    assert_true(_contains(open_out[0], String("publishDiagnostics")))

    # First pull diagnostic -> full + resultId.
    var pull1 = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"textDocument/diagnostic",'
            '"params":{"textDocument":{"uri":"file:///tmp/pull.mojo"}}}'
        )
    )
    assert_equal(len(pull1), 1)
    assert_true(_contains(pull1[0], String('"kind":"full"')))
    var pdoc = _unwrap_ok_eager(parse_lsp_json_eager(pull1[0]))
    var res_node = pdoc.root().get("result").value()
    var rid = json_get_str(res_node, "resultId").value()
    assert_true(rid.byte_length() > 0)

    # Second pull with same resultId -> unchanged!
    var pull2 = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":4,"method":"textDocument/diagnostic",'
                '"params":{"textDocument":{"uri":"file:///tmp/pull.mojo"},'
                '"previousResultId":"'
            ),
            rid,
            '"}}',
        )
    )
    assert_equal(len(pull2), 1)
    assert_true(_contains(pull2[0], String('"kind":"unchanged"')))

    # Workspace pull with matching previousResultId -> unchanged item.
    var wp = srv.handle_message(
        String(
            (
                '{"jsonrpc":"2.0","id":5,"method":"workspace/diagnostic",'
                '"params":{"previousResultIds":[{"uri":"file:///tmp/pull.mojo","value":"'
            ),
            rid,
            '"}]}}',
        )
    )
    assert_equal(len(wp), 1)
    assert_true(_contains(wp[0], String('"kind":"unchanged"')))

    # Malformed JSON -> -32700 parse error; unknown method -> -32601.
    var bad = srv.handle_message(String("{bad json"))
    assert_equal(len(bad), 1)
    assert_true(_contains(bad[0], String("-32700")))
    var unk = srv.handle_message(
        String('{"jsonrpc":"2.0","id":6,"method":"no/suchMethod","params":{}}')
    )
    assert_equal(len(unk), 1)
    assert_true(_contains(unk[0], String("-32601")))

    # Exit WITHOUT shutdown -> exit_code == 1 (per LSP spec / exit-without-shutdown.test).
    var cfg_noshut = LspV4CliConfig()
    cfg_noshut.disable_prebuilt_packages = True
    var srv_ns = LspServerV4(cfg_noshut^)
    _ = srv_ns.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    _ = srv_ns.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_true(srv_ns.exit_requested)
    assert_equal(srv_ns.exit_code, 1)

    # Shutdown + Exit -> exit_code == 0.
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":7,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_true(srv.exit_requested)
    assert_equal(srv.exit_code, 0)


def test_sync_returns_null_and_module_name() raises:
    var roots = List[String]()
    roots.append(String("/ws"))
    roots.append(String("/ws/src"))
    assert_equal(
        compute_lsp_module_name(String("/ws/src/pkg/sub.mojo"), roots),
        String("pkg.sub"),
    )
    assert_equal(
        compute_lsp_module_name(String("/ws/src/pkg/__init__.mojo"), roots),
        String("pkg"),
    )
    assert_equal(
        compute_lsp_module_name(String("/ws/src/fire.🔥"), roots),
        String("fire"),
    )

    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = True
    var srv = LspServerV4(cfg^)
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var sync_resp = srv.handle_message(
        String('{"jsonrpc":"2.0","id":99,"method":"$/sync","params":{}}')
    )
    assert_equal(len(sync_resp), 1, "expected 1 response for $/sync")
    assert_true(_contains(sync_resp[0], String('"result":null')), sync_resp[0])
    assert_false(_contains(sync_resp[0], String("-32601")), sync_resp[0])
    _ = srv.handle_message(
        String('{"jsonrpc":"2.0","id":100,"method":"shutdown"}')
    )
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_hover_def_qualifier_and_overload(
    bimg: Optional[FrozenBaseImage],
) raises:
    var src = String(
        "struct Widget:\n"
        "    def compute(self) -> String:\n"
        '        return "widget"\n'
        "\n"
        "def compute() -> Int:\n"
        "    return 99\n"
        "\n"
        "def pick(x: Int) -> Int:\n"
        "    return x\n"
        "\n"
        "def pick(x: String) -> String:\n"
        "    return x\n"
        "\n"
        "def caller(w: Widget):\n"
        "    _ = w.compute()\n"
        '    _ = pick("hi")\n'
        "    _ = compute()\n"
    )
    var cfg = LspV4CliConfig()
    cfg.disable_prebuilt_packages = not Bool(bimg)
    var srv = LspServerV4(cfg^, base_image_override=bimg)
    var uri = String("file:///tmp/qual_ov.mojo")
    var fid = srv.rctx.open_overlay(String("/tmp/qual_ov.mojo"), src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(fid, tree, interner)
    var li = FileLineIndex(src)

    # `w.compute()` (line 14, col 10) must NOT be shadowed by top-level `def compute() -> Int`.
    var hov_w = compute_hover_l1(
        uri,
        String("/tmp/qual_ov.mojo"),
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(14), UInt32(10)),
        bimg,
        srv.rctx,
        String("qual_ov"),
    )
    assert_true(Bool(hov_w), "expected hover for w.compute")
    assert_true(
        _contains(hov_w.value().contents, String("String")),
        hov_w.value().contents,
    )
    assert_false(
        _contains(hov_w.value().contents, String("-> Int")),
        hov_w.value().contents,
    )

    var def_w = compute_definition_l1(
        uri,
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(14), UInt32(10)),
        bimg,
        srv.rctx,
        String("qual_ov"),
    )
    assert_true(Bool(def_w), "expected definition for w.compute")
    assert_equal(def_w.value().location.value().range.start.line, UInt32(1))

    # Bare `compute()` (line 16, col 8) resolves to top-level `def compute()` at line 4.
    var def_top = compute_definition_l1(
        uri,
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(16), UInt32(8)),
        bimg,
        srv.rctx,
        String("qual_ov"),
    )
    assert_true(Bool(def_top), "expected definition for top-level compute")
    assert_equal(def_top.value().location.value().range.start.line, UInt32(4))

    # `pick("hi")` (line 15, col 8) must select the `String` overload at line 10!
    var hov_p = compute_hover_l1(
        uri,
        String("/tmp/qual_ov.mojo"),
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(15), UInt32(8)),
        bimg,
        srv.rctx,
        String("qual_ov"),
    )
    assert_true(Bool(hov_p), "expected hover for pick('hi')")
    assert_true(
        _contains(hov_p.value().contents, String("String")),
        hov_p.value().contents,
    )

    var def_p = compute_definition_l1(
        uri,
        tree,
        itree,
        interner,
        src,
        li,
        LspPosition(UInt32(15), UInt32(8)),
        bimg,
        srv.rctx,
        String("qual_ov"),
    )
    assert_true(Bool(def_p), "expected definition for pick('hi')")
    assert_equal(def_p.value().location.value().range.start.line, UInt32(10))


def test_bit5_strings_eof_and_hover_meta() raises:
    # B-IT5-4: multiline, raw, escaped, CRLF, backtick strings
    var s = String(
        'var a = r"foo\\bar"\r\n'
        'var b = "esc\\"quote"\r\n'
        'var c = """\n'
        "    hidden_sym\n"
        '"""\n'
        "def `copy`() -> Int:\n"
        "    return 1\n"
    )
    var bs = s.as_bytes()
    assert_true(_is_byte_in_string_or_comment(bs, 11))  # inside r"foo\bar"
    assert_true(_is_byte_in_string_or_comment(bs, 31))  # inside "esc\"quote"
    var h_idx = s.find("hidden_sym").value()
    assert_true(_is_byte_in_string_or_comment(bs, h_idx))
    var c_idx = s.find("copy").value()
    assert_false(
        _is_byte_in_string_or_comment(bs, c_idx)
    )  # backtick ident is NOT string

    var li = FileLineIndex(s)
    var tree = parse_source(s, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var uri = String("file:///tmp/bit5.mojo")

    # Hover inside multiline string must return None
    var h_pos = li.utf16_pos(s, UInt32(h_idx))
    assert_false(
        Bool(compute_hover_local(uri, tree, itree, interner, s, li, h_pos))
    )
    assert_false(
        Bool(compute_definition_local(uri, tree, itree, interner, s, li, h_pos))
    )

    # B-IT5-3: EOF after trailing newline and out-of-range UTF-16 pos return None
    assert_false(
        Bool(
            compute_hover_local(
                uri,
                tree,
                itree,
                interner,
                s,
                li,
                LspPosition(UInt32(7), UInt32(0)),
            )
        )
    )
    assert_false(
        Bool(
            compute_hover_local(
                uri,
                tree,
                itree,
                interner,
                s,
                li,
                LspPosition(UInt32(0), UInt32(999)),
            )
        )
    )
    assert_false(
        Bool(
            compute_definition_local(
                uri,
                tree,
                itree,
                interner,
                s,
                li,
                LspPosition(UInt32(99), UInt32(0)),
            )
        )
    )

    # Backticked identifier hover works
    var c_pos = li.utf16_pos(s, UInt32(c_idx))
    var hov_copy = compute_hover_local(uri, tree, itree, interner, s, li, c_pos)
    assert_true(Bool(hov_copy))
    assert_true("copy" in hov_copy.value().signature)

    # Hover metadata parity: deprecated message + ordering after Declared in line + splitlines()[1]
    var meta_src = String(
        '@deprecated("use new_fn instead")\n'
        "def old_fn() -> Int:\n"
        "    return 1\n"
    )
    var m_li = FileLineIndex(meta_src)
    var m_tree = parse_source(meta_src, PARSE_FULL)
    var m_int = StringInterner()
    var m_itree = extract_item_tree_from_tree(FileId(UInt32(0)), m_tree, m_int)
    var m_hov = compute_hover_local(
        String("file:///tmp/meta.mojo"),
        m_tree,
        m_itree,
        m_int,
        meta_src,
        m_li,
        LspPosition(UInt32(1), UInt32(5)),
    )
    assert_true(Bool(m_hov))
    var md = m_hov.value().contents
    assert_true("Declared in" in md)
    assert_true("**Deprecated**" in md)
    assert_true("use new_fn instead" in md)
    assert_true(
        md.find("**Deprecated**").value() > md.find("Declared in").value()
    )
    var md_lines = md.splitlines()
    assert_true(len(md_lines) >= 2 and "old_fn" in String(md_lines[1]))


def test_hover_multiarg_decorators_and_enriched_md() raises:
    var src = String(
        "trait Shape:\n"
        "    def area(self) -> Int: ...\n\n"
        "struct Circle(Shape):\n"
        '    """Circle geometry docs."""\n'
        "    var radius: Int\n"
        "    def area(self) -> Int:\n"
        "        return self.radius * self.radius\n\n"
        '@deprecated("old msg", use=new_fn)\n'
        "def old_fn() -> Int:\n"
        '    """Legacy helper doc."""\n'
        "    return 1\n\n"
        "@deprecated(use=new_fn)\n"
        "def only_use_fn() -> Int:\n"
        "    return 2\n\n"
        "@deprecated(\n"
        '    "escaped \\"quote\\", msg",\n'
        "    use=pkg.alt_fn,\n"
        ")\n"
        "def multiline_dep() -> Int:\n"
        "    return 3\n\n"
        '@unavailable("not here", use=new_fn)\n'
        "def gone_fn() -> Int:\n"
        "    return 4\n\n"
        '@stable(since="2.1")\n'
        "def new_fn() -> Int:\n"
        "    return 5\n\n"
        "# Leading hash doc\n"
        "def hash_doc_fn() -> Int:\n"
        "    return 6\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var uri = String("file:///tmp/diag_hover.mojo")

    # Struct hover: docstring + conformances + fields + module breadcrumb.
    var h_circ = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(3), UInt32(8))
    )
    assert_true(Bool(h_circ))
    var md_circ = h_circ.value().contents
    assert_true("diag_hover" in md_circ)
    assert_true("Circle geometry docs." in md_circ)
    assert_true("Conformances:" in md_circ and "Shape" in md_circ)
    assert_true("Fields:" in md_circ and "radius" in md_circ)

    # 2-arg @deprecated("old msg", use=new_fn) emits `(use `new_fn`)` once + docstring.
    var h_old = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(10), UInt32(5))
    )
    assert_true(Bool(h_old))
    var md_old = h_old.value().contents
    assert_true("old msg" in md_old)
    assert_true("(use `new_fn`)" in md_old)
    assert_true("Legacy helper doc." in md_old)
    assert_true("diag_hover" in md_old)

    # 1-arg @deprecated(use=new_fn) does NOT duplicate `(use `new_fn`)`.
    var h_only = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(15), UInt32(5))
    )
    assert_true(Bool(h_only))
    var md_only = h_only.value().contents
    assert_true("**Deprecated**" in md_only and "new_fn" in md_only)
    assert_true(not ("(use `new_fn`)" in md_only))

    # Multiline @deprecated with escaped quotes & dotted `use=pkg.alt_fn`.
    var ml_def_off = src.find("def multiline_dep").value()
    var ml_meta = extract_cst_decorator_meta(src, ml_def_off)
    assert_true(ml_meta.is_deprecated)
    assert_true('escaped "quote", msg' in ml_meta.deprecated_message)
    assert_true(ml_meta.deprecated_replacement == "pkg.alt_fn")

    # 2-arg @unavailable("not here", use=new_fn).
    var h_un = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(26), UInt32(5))
    )
    assert_true(Bool(h_un))
    var md_un = h_un.value().contents
    assert_true("**Unavailable**" in md_un and "not here" in md_un)
    assert_true("(use `new_fn`)" in md_un)

    # @stable(since="2.1").
    var h_st = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(30), UInt32(5))
    )
    assert_true(Bool(h_st))
    assert_true("Since: 2.1" in h_st.value().contents)

    # Leading `#` comment fallback docstring.
    var h_hd = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(34), UInt32(5))
    )
    assert_true(Bool(h_hd))
    assert_true("Leading hash doc" in h_hd.value().contents)


def test_wave1_decorator_traits_and_crossfile_hover() raises:
    # 1. Multiline @deprecated with inline `# comment)` before `use=new_api`.
    var dec_src = String(
        "@deprecated(\n"
        '    "don\'t use \\"old\\"",  # inline comment)\n'
        "    use=new_api,\n"
        ")\n"
        "def old_api() -> Int:\n"
        "    return 1\n\n"
        '@deprecated("""keep = literal""")\n'
        "def triple_dep() -> Int:\n"
        "    return 2\n"
    )
    var old_off = dec_src.find("def old_api").value()
    var old_meta = extract_cst_decorator_meta(dec_src, old_off)
    assert_true(old_meta.is_deprecated)
    assert_true(old_meta.deprecated_replacement == "new_api")
    assert_true('don\'t use "old"' in old_meta.deprecated_message)
    var t_off = dec_src.find("def triple_dep").value()
    var t_meta = extract_cst_decorator_meta(dec_src, t_off)
    assert_true(t_meta.is_deprecated)
    assert_true("keep = literal" in t_meta.deprecated_message)

    # 2. Bracket-depth trait extraction on multi-param generic trait.
    var tr_src = String("trait Sub(MapTrait[K, V], Other):\n    pass\n")
    var tr_tree = parse_source(tr_src, PARSE_FULL)
    var tr_int = StringInterner()
    var tr_it = extract_item_tree_from_tree(FileId(UInt32(0)), tr_tree, tr_int)
    assert_true(len(tr_it.items) >= 1)
    var bases = extract_declared_traits_from_cst_header(
        tr_tree.arena[], tr_it.items[0].node_handle
    )
    assert_equal(len(bases), 2)
    assert_equal(bases[0], String("MapTrait"))
    assert_equal(bases[1], String("Other"))

    # 3. Cross-file enum hover via ResolverContext with non-zero SymIds.
    var types_src = String(
        "def _pad_zero() -> Int:\n"
        "    return 0\n"
        "def _pad_one() -> Int:\n"
        "    return 1\n"
        "enum Color:\n"
        "    case Red\n"
        "    case Green\n"
    )
    var caller_src = String(
        "from types_mod import Color\n"
        "def pick() -> Int:\n"
        "    var c = Color.Red\n"
        "    _ = c\n"
        "    return 0\n"
    )
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/types_mod.mojo", types_src)
    mem.write_file("/ws/caller_mod.mojo", caller_src)
    var roots = List[String]()
    roots.append(String("/ws"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var c_tree = parse_source(caller_src, PARSE_FULL)
    var c_int = StringInterner()
    var c_it = extract_item_tree_from_tree(FileId(UInt32(1)), c_tree, c_int)
    var c_li = FileLineIndex(caller_src)
    var col_off = caller_src.find("Color.Red").value()
    var col_pos = c_li.utf16_pos(caller_src, UInt32(col_off + 1))
    var hov = compute_hover_l1(
        String("file:///ws/caller_mod.mojo"),
        String("/ws/caller_mod.mojo"),
        c_tree,
        c_it,
        c_int,
        caller_src,
        c_li,
        col_pos,
        None,
        rctx,
        String("caller_mod"),
    )
    assert_true(Bool(hov), "expected cross-file hover for Color")
    var hmd = hov.value().contents
    assert_true(
        "Variants:" in hmd and "`Red`" in hmd and "`Green`" in hmd,
        String("expected actual variant names in hover, got: ", hmd),
    )
    assert_false("`Color`" in hmd and "Variants: `Color`" in hmd)


def test_hover_deprecated_and_since_version(
    bimg: Optional[FrozenBaseImage],
) raises:
    var src = String(
        '@deprecated("use new_fn instead")\n'
        "def old_fn() -> Int:\n"
        "    return 1\n\n"
        '@unavailable("not supported here")\n'
        "def dead_fn() -> Int:\n"
        "    return 2\n\n"
        '@stable(since="2.1")\n'
        "def stable_fn() -> Int:\n"
        "    return 3\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var uri = String("file:///tmp/meta_all.mojo")

    var h_dep = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(1), UInt32(5))
    )
    assert_true(Bool(h_dep))
    var md_dep = h_dep.value().contents
    assert_true("Declared in" in md_dep)
    assert_true("**Deprecated**" in md_dep and "use new_fn instead" in md_dep)
    assert_true(
        md_dep.find("**Deprecated**").value()
        > md_dep.find("Declared in").value()
    )
    var dep_lines = md_dep.splitlines()
    assert_true(len(dep_lines) >= 2 and "old_fn" in String(dep_lines[1]))

    var h_un = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(5), UInt32(5))
    )
    assert_true(Bool(h_un))
    var md_un = h_un.value().contents
    assert_true("Declared in" in md_un)
    assert_true("**Unavailable**" in md_un and "not supported here" in md_un)
    assert_true(
        md_un.find("**Unavailable**").value()
        > md_un.find("Declared in").value()
    )
    var un_lines = md_un.splitlines()
    assert_true(len(un_lines) >= 2 and "dead_fn" in String(un_lines[1]))

    var h_st = compute_hover_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(9), UInt32(5))
    )
    assert_true(Bool(h_st))
    var md_st = h_st.value().contents
    assert_true("Declared in" in md_st)
    assert_true("Since: 2.1" in md_st)
    assert_true(
        md_st.find("Since: 2.1").value() > md_st.find("Declared in").value()
    )
    var st_lines = md_st.splitlines()
    assert_true(len(st_lines) >= 2 and "stable_fn" in String(st_lines[1]))

    if Bool(bimg):
        var cfg = LspV4CliConfig()
        cfg.disable_prebuilt_packages = True
        var srv = LspServerV4(cfg^)
        var std_src = String(
            "from std.simd import SIMD\nvar v: SIMD[DType.int32, 1] = 1\n"
        )
        var std_li = FileLineIndex(std_src)
        var std_tree = parse_source(std_src, PARSE_FULL)
        var std_int = StringInterner()
        var std_it = extract_item_tree_from_tree(
            FileId(UInt32(0)), std_tree, std_int
        )
        var h_std = compute_hover_l1(
            String("file:///tmp/std_meta.mojo"),
            String("/tmp/std_meta.mojo"),
            std_tree,
            std_it,
            std_int,
            std_src,
            std_li,
            LspPosition(UInt32(1), UInt32(8)),
            bimg,
            srv.rctx,
            String("std_meta"),
        )
        assert_true(Bool(h_std), "expected hover for std.simd.SIMD")
        var md_std = h_std.value().contents
        var mod_pos = md_std.find("Module:")
        assert_true(
            Bool(mod_pos), String("expected Module: in SIMD hover: ", md_std)
        )
        var since_pos = md_std.find("Since:")
        assert_true(
            Bool(since_pos), String("expected Since: in SIMD hover: ", md_std)
        )
        assert_true(since_pos.value() > mod_pos.value())
        var std_lines = md_std.splitlines()
        assert_true(len(std_lines) >= 2 and "SIMD" in String(std_lines[1]))


struct _ArtStressCtx(Deinitable, not Movable):
    var table_ptr: MutPointer[ActiveRequestTable, MutUnsafeUntrackedOrigin]
    var ws_rev: ArcPointer[Atomic[UInt64]]
    var worker_id: Int
    var iterations: Int
    var finished_ok: Atomic[UInt64]

    def __init__(
        out self,
        table_ptr: MutPointer[ActiveRequestTable, MutUnsafeUntrackedOrigin],
        ws_rev: ArcPointer[Atomic[UInt64]],
        worker_id: Int,
        iterations: Int,
    ):
        self.table_ptr = table_ptr
        self.ws_rev = ws_rev
        self.worker_id = worker_id
        self.iterations = iterations
        self.finished_ok = Atomic[UInt64](UInt64(0))


def _art_worker_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    var ctx = arg.unsafe_bitcast[_ArtStressCtx]()
    var wh = WorkerHandle.standalone()
    var uri_even = String("file:///tmp/art_a.mojo")
    var uri_odd = String("file:///tmp/art_b.mojo")
    for i in range(ctx[].iterations):
        var rid = String(t"r{i % 16}")
        var uri = uri_even if (i % 2 == 0) else uri_odd
        var mode = (ctx[].worker_id + i) % 4
        if mode == 0:
            _ = (
                ctx[]
                .table_ptr[]
                .begin_request(
                    rid, uri, PRIO_INTERACTIVE, ctx[].ws_rev, UInt64(1)
                )
            )
            _ = ctx[].table_ptr[].pending_cancel_kind(rid)
            _ = ctx[].table_ptr[].finish_request(rid)
        elif mode == 1:
            _ = ctx[].table_ptr[].cancel_request(rid, wh, CANCEL_REQUESTED)
        elif mode == 2:
            _ = (
                ctx[]
                .table_ptr[]
                .cancel_for_uri(
                    uri, wh, PRIO_INTERACTIVE, CANCEL_CONTENT_MODIFIED
                )
            )
        else:
            _ = ctx[].table_ptr[].finish_request(rid)
    ctx[].finished_ok.store[ordering=Ordering.release](UInt64(1))
    return None


def test_active_request_table_concurrent_cancel_finish() raises:
    var table = ActiveRequestTable(max_cancelled_ids=64)
    var ws_rev = ArcPointer(Atomic[UInt64](UInt64(1)))
    var tptr = Pointer(to=table).unsafe_mut_cast[True]()
    var tptr_u = MutPointer[ActiveRequestTable, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(tptr)
    )
    var c0 = _ArtStressCtx(tptr_u, ws_rev, 0, 1200)
    var c1 = _ArtStressCtx(tptr_u, ws_rev, 1, 1200)
    var c2 = _ArtStressCtx(tptr_u, ws_rev, 2, 1200)
    var c3 = _ArtStressCtx(tptr_u, ws_rev, 3, 1200)
    var p0 = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=c0))
    )
    var p1 = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=c1))
    )
    var p2 = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=c2))
    )
    var p3 = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=c3))
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p0)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p1)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p2)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p3)
    var th0 = Thread.spawn_opt(_art_worker_entry, p0)
    var th1 = Thread.spawn_opt(_art_worker_entry, p1)
    var th2 = Thread.spawn_opt(_art_worker_entry, p2)
    var th3 = Thread.spawn_opt(_art_worker_entry, p3)
    var wh = WorkerHandle.standalone()
    for i in range(600):
        var rid = String(t"r{i % 16}")
        var reg = table.begin_request(
            rid,
            String("file:///tmp/art_a.mojo"),
            PRIO_INTERACTIVE,
            ws_rev,
            UInt64(1),
        )
        _ = table.cancel_request(rid, wh, CANCEL_REQUESTED)
        _ = reg[0].is_request_cancelled()
        _ = table.finish_request(rid)
    _ = th0.join()
    _ = th1.join()
    _ = th2.join()
    _ = th3.join()
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p0)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p1)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p2)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p3)
    assert_equal(c0.finished_ok.load[ordering=Ordering.acquire](), UInt64(1))
    assert_equal(c1.finished_ok.load[ordering=Ordering.acquire](), UInt64(1))
    assert_equal(c2.finished_ok.load[ordering=Ordering.acquire](), UInt64(1))
    assert_equal(c3.finished_ok.load[ordering=Ordering.acquire](), UInt64(1))
    # Drain any remaining active request IDs left by concurrent register/finish interleaving
    for k in range(16):
        _ = table.finish_request(String(t"r{k}"))
    assert_equal(table.active_count(), 0)


def _lsp_l1_getpid() -> Int:
    return Int(external_call["getpid", c_int]())


def _write_text_file(path: String, content: String) raises:
    with open(path, "w") as fh:
        fh.write(content)


def _pad3(n: Int) -> String:
    if n < 10:
        return String(t"00{n}")
    if n < 100:
        return String(t"0{n}")
    return String(n)


def test_workspace_symbol_closed_files_and_invalidation() raises:
    var pid = _lsp_l1_getpid()
    var dir1 = String(t"/tmp/mo_v4_test_lsp_ws_{pid}_a")
    var dir2 = String(t"/tmp/mo_v4_test_lsp_ws_{pid}_b")
    var files1 = List[String]()
    var files2 = List[String]()
    try:
        try:
            rmdir(dir1)
        except err:
            _ = err
        try:
            rmdir(dir2)
        except err:
            _ = err
        mkdir(dir1)
        mkdir(dir2)
        for i in range(300):
            var tag = _pad3(i)
            var fp = String(t"{dir1}/mod_{tag}.mojo")
            _write_text_file(
                fp, String(t"def ClosedSym_{tag}() -> Int:\n    return {i}\n")
            )
            files1.append(fp^)
        var nb_fp = String(t"{dir1}/.mo_nb_deadbeef.mojo")
        _write_text_file(
            nb_fp, String("def IgnoredNbSym() -> Int:\n    return 0\n")
        )
        files1.append(nb_fp^)

        var extra_fp = String(t"{dir2}/extra.mojo")
        _write_text_file(
            extra_fp, String("def ExtraRootSym() -> Int:\n    return 7\n")
        )
        files2.append(extra_fp^)

        # 1. Default cap (2048 > 256): finds file #299 closed and ignores .mo_nb_*
        var cfg = LspV4CliConfig()
        cfg.disable_prebuilt_packages = True
        var srv = LspServerV4(cfg^)
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"rootUri":"file://',
                dir1,
                '"}}',
            )
        )
        var r299 = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":2,"method":"workspace/symbol","params":{"query":"ClosedSym_299"}}'
            )
        )
        assert_true(
            len(r299) == 1 and "ClosedSym_299" in r299[0],
            String("expected ClosedSym_299, got ", r299[0]),
        )
        var r_nb = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":3,"method":"workspace/symbol","params":{"query":"IgnoredNbSym"}}'
            )
        )
        assert_true(
            len(r_nb) == 1 and "IgnoredNbSym" not in r_nb[0],
            String("unexpected IgnoredNbSym: ", r_nb[0]),
        )

        # 2. Capped at 50 files: file #000 found, file #299 excluded
        var cfg_cap = LspV4CliConfig()
        cfg_cap.disable_prebuilt_packages = True
        cfg_cap.max_workspace_files = 50
        var srv_cap = LspServerV4(cfg_cap^)
        _ = srv_cap.handle_message(
            String(
                '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"rootUri":"file://',
                dir1,
                '"}}',
            )
        )
        var c000 = srv_cap.handle_message(
            String(
                '{"jsonrpc":"2.0","id":2,"method":"workspace/symbol","params":{"query":"ClosedSym_000"}}'
            )
        )
        assert_true(
            len(c000) == 1 and "ClosedSym_000" in c000[0],
            String("expected ClosedSym_000, got ", c000[0]),
        )
        var c299 = srv_cap.handle_message(
            String(
                '{"jsonrpc":"2.0","id":3,"method":"workspace/symbol","params":{"query":"ClosedSym_299"}}'
            )
        )
        assert_true(
            len(c299) == 1 and "ClosedSym_299" not in c299[0],
            String("expected ClosedSym_299 capped out, got ", c299[0]),
        )

        # 3. Invalidation on didSave (open doc per LSP 3.17, overwrite on disk, didSave evicts cache, didClose reloads disk)
        var f299 = String(t"{dir1}/mod_299.mojo")
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file://',
                f299,
                (
                    '","languageId":"mojo","version":1,"text":"def'
                    ' ClosedSym_299() -> Int:\\n    return 299\\n"}}}'
                ),
            )
        )
        _write_text_file(
            f299, String("def SavedSym_299() -> Int:\n    return 299\n")
        )
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didSave","params":{"textDocument":{"uri":"file://',
                f299,
                '"}}}',
            )
        )
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file://',
                f299,
                '"}}}',
            )
        )
        var r_sav = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":4,"method":"workspace/symbol","params":{"query":"SavedSym_299"}}'
            )
        )
        assert_true(
            len(r_sav) == 1 and "SavedSym_299" in r_sav[0],
            String("expected SavedSym_299 after didSave, got ", r_sav[0]),
        )
        var r_old = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":5,"method":"workspace/symbol","params":{"query":"ClosedSym_299"}}'
            )
        )
        assert_true(
            len(r_old) == 1 and "ClosedSym_299" not in r_old[0],
            String("stale ClosedSym_299 after didSave: ", r_old[0]),
        )

        # 4. Invalidation on didClose (open unsaved wins, close reverts to disk)
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file://',
                f299,
                (
                    '","languageId":"mojo","version":1,"text":"def'
                    ' UnsavedSym_299() -> Int:\\n    return 1\\n"}}}'
                ),
            )
        )
        var r_op = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":6,"method":"workspace/symbol","params":{"query":"UnsavedSym_299"}}'
            )
        )
        assert_true(
            len(r_op) == 1 and "UnsavedSym_299" in r_op[0],
            String("expected UnsavedSym_299, got ", r_op[0]),
        )
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file://',
                f299,
                '"}}}',
            )
        )
        var r_cl = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":7,"method":"workspace/symbol","params":{"query":"UnsavedSym_299"}}'
            )
        )
        assert_true(
            len(r_cl) == 1 and "UnsavedSym_299" not in r_cl[0],
            String("stale UnsavedSym_299: ", r_cl[0]),
        )
        var r_rev = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":8,"method":"workspace/symbol","params":{"query":"SavedSym_299"}}'
            )
        )
        assert_true(
            len(r_rev) == 1 and "SavedSym_299" in r_rev[0],
            String("expected SavedSym_299 after didClose, got ", r_rev[0]),
        )

        # 5. Invalidation on didChangeWatchedFiles
        _write_text_file(
            f299, String("def WatchedSym_299() -> Int:\n    return 299\n")
        )
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"workspace/didChangeWatchedFiles","params":{"changes":[{"uri":"file://',
                f299,
                '","type":2}]}}',
            )
        )
        var r_wat = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":9,"method":"workspace/symbol","params":{"query":"WatchedSym_299"}}'
            )
        )
        assert_true(
            len(r_wat) == 1 and "WatchedSym_299" in r_wat[0],
            String("expected WatchedSym_299, got ", r_wat[0]),
        )

        # 6. Invalidation on initialize root change
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":10,"method":"initialize","params":{"rootUri":"file://',
                dir2,
                '"}}',
            )
        )
        var r_ext = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":11,"method":"workspace/symbol","params":{"query":"ExtraRootSym"}}'
            )
        )
        assert_true(
            len(r_ext) == 1 and "ExtraRootSym" in r_ext[0],
            String("expected ExtraRootSym, got ", r_ext[0]),
        )
    finally:
        for i in range(len(files1)):
            try:
                remove(files1[i])
            except err:
                _ = err
        for i in range(len(files2)):
            try:
                remove(files2[i])
            except err:
                _ = err
        try:
            rmdir(dir1)
        except err:
            _ = err
        try:
            rmdir(dir2)
        except err:
            _ = err


def test_ml_spans_cache_parity_and_invalidation() raises:
    var tricky = String(
        'var a = R"raw\\path"\r\n'
        'var b = rf"fmt{1}" + FR"up"\r\n'
        'var c = foo_r"not_pref" + xbr"no"\r\n'
        "def `copy`():\n"
        '    var q = `r`"after_bt"\n'
        '    # """ comment quote\n'
        '    var m = """line1\r\n'
        'line2""" + "same_line"\n'
        '    var m2 = """a\nb"""r"adj"\n'
        '    var m3 = """x\ry"""\r'
        '    var cont = "p\\\nq\n'
        "    var after = 42\n"
        '    var tail = """unclosed\n'
        "eof_inside"
    )
    var bs = tricky.as_bytes()
    var ml = FrozenArc[MlSpansIndex](build_ml_spans_index(bs, len(bs)))
    var ml_opt = Optional(ml)
    for i in range(len(bs) + 1):
        var u0 = _is_byte_in_string_or_comment(bs, i, exclude_open_start=False)
        var c0 = _is_byte_in_string_or_comment(
            bs, i, exclude_open_start=False, ml_spans_opt=ml_opt
        )
        assert_equal(c0, u0, String("parity excl=False byte=") + String(i))
        var u1 = _is_byte_in_string_or_comment(bs, i, exclude_open_start=True)
        var c1 = _is_byte_in_string_or_comment(
            bs, i, exclude_open_start=True, ml_spans_opt=ml_opt
        )
        assert_equal(c1, u1, String("parity excl=True byte=") + String(i))

    # Specific check: triple-quoted string closing on target's own line + adjacent string.
    var sl_idx = tricky.find("same_line").value()
    assert_true(_is_byte_in_string_or_comment(bs, sl_idx, ml_spans_opt=ml_opt))
    var plus_idx = tricky.find('+ "same_line"').value()
    assert_false(
        _is_byte_in_string_or_comment(bs, plus_idx, ml_spans_opt=ml_opt)
    )
    var adj_idx = tricky.find("adj").value()
    assert_true(_is_byte_in_string_or_comment(bs, adj_idx, ml_spans_opt=ml_opt))
    var after_idx = tricky.find("after = 42").value()
    assert_false(
        _is_byte_in_string_or_comment(bs, after_idx, ml_spans_opt=ml_opt)
    )
    assert_true(_is_byte_in_string_or_comment(bs, len(bs), ml_spans_opt=ml_opt))

    # OpenDocV4 lazy caching and invalidation on refresh_text / refresh_text_tracked_arc.
    var doc = OpenDocV4(
        String("file:///tmp/ml_cache.mojo"),
        String("/tmp/ml_cache.mojo"),
        FileId(UInt32(1)),
        String("var x = 1\n"),
        Optional(Int64(1)),
    )
    assert_false(Bool(doc.ml_spans_cache))
    var s1 = doc.get_or_build_ml_spans()
    assert_true(Bool(doc.ml_spans_cache))
    assert_equal(len(s1.get().spans), 0)
    var s2 = doc.get_or_build_ml_spans()
    assert_true(s1 is s2)

    doc.refresh_text(
        String('var x = """a\nb"""\nvar y = 2\n'), Optional(Int64(2))
    )
    assert_false(Bool(doc.ml_spans_cache))
    var s3 = doc.get_or_build_ml_spans()
    assert_false(s1 is s3)
    assert_equal(len(s3.get().spans), 1)
    assert_true(
        _is_byte_in_string_or_comment(
            doc.text_arc.get().as_bytes(),
            12,
            ml_spans_opt=Optional(s3),
        )
    )

    _ = doc.refresh_text_tracked_arc(
        FrozenArc[String](String("var x = 1\nvar y = 2\n")),
        Optional(Int64(3)),
        False,
        0,
        0,
        String(""),
    )
    assert_false(Bool(doc.ml_spans_cache))
    var s4 = doc.get_or_build_ml_spans()
    assert_equal(len(s4.get().spans), 0)


def main() raises:
    var shared_bimg = load_or_build_base_image().image
    var runner = TestRunner("mo_v4.lsp.l1")
    runner.run("sim_debounce_coalescing", test_sim_debounce_coalescing)
    runner.run(
        "wheel_debounce_and_adaptive_bounds",
        test_wheel_debounce_and_adaptive_bounds,
    )
    runner.run(
        "sim_priority_latency_preemption", test_sim_priority_latency_preemption
    )
    runner.run(
        "sim_cancel_race_and_bounded_ids", test_sim_cancel_race_and_bounded_ids
    )
    _run_bimg_test(
        runner,
        "hover_and_def_with_base_image",
        shared_bimg,
        test_hover_and_def_with_base_image,
    )
    _run_bimg_test(
        runner,
        "document_and_workspace_symbols",
        shared_bimg,
        test_document_and_workspace_symbols,
    )
    runner.run(
        "semantic_tokens_full_delta_range",
        test_semantic_tokens_full_delta_range,
    )
    runner.run(
        "folding_and_selection_ranges", test_folding_and_selection_ranges
    )
    runner.run(
        "pull_diagnostics_and_server_lifecycle",
        test_pull_diagnostics_and_server_lifecycle,
    )
    runner.run(
        "sync_returns_null_and_module_name",
        test_sync_returns_null_and_module_name,
    )
    _run_bimg_test(
        runner,
        "hover_def_qualifier_and_overload",
        shared_bimg,
        test_hover_def_qualifier_and_overload,
    )
    runner.run(
        "bit5_strings_eof_and_hover_meta", test_bit5_strings_eof_and_hover_meta
    )
    _run_bimg_test(
        runner,
        "hover_deprecated_and_since_version",
        shared_bimg,
        test_hover_deprecated_and_since_version,
    )
    runner.run(
        "active_request_table_concurrent_cancel_finish",
        test_active_request_table_concurrent_cancel_finish,
    )
    runner.run(
        "workspace_symbol_closed_files_and_invalidation",
        test_workspace_symbol_closed_files_and_invalidation,
    )
    runner.run(
        "hover_multiarg_decorators_and_enriched_md",
        test_hover_multiarg_decorators_and_enriched_md,
    )
    runner.run(
        "wave1_decorator_traits_and_crossfile_hover",
        test_wave1_decorator_traits_and_crossfile_hover,
    )
    runner.run(
        "ml_spans_cache_parity_and_invalidation",
        test_ml_spans_cache_parity_and_invalidation,
    )
    _run_bimg_test(
        runner,
        "enum_case_hover_and_local_var_inference",
        shared_bimg,
        test_enum_case_hover_and_local_var_inference,
    )
    runner.run(
        "multi_root_did_change_workspace_folders_unions_include_paths",
        test_multi_root_did_change_workspace_folders_unions_include_paths,
    )
    runner.finish()


def test_multi_root_did_change_workspace_folders_unions_include_paths() raises:
    var pid = external_call["getpid", c_int]()
    var base = String("/tmp/mo_lsp_multiroot_", pid)
    var ws_a = String(base, "/ws_a")
    var ws_b = String(base, "/ws_b")
    var vend_a = String(ws_a, "/vendor_a")
    var vend_b = String(ws_b, "/vendor_b")
    var cfg_a = String(ws_a, "/mo-lsp.json")
    var cfg_b = String(ws_b, "/mo-lsp.json")
    try:
        try:
            mkdir(base)
        except err:
            _ = err
        try:
            mkdir(ws_a)
        except err:
            _ = err
        try:
            mkdir(ws_b)
        except err:
            _ = err
        try:
            mkdir(vend_a)
        except err:
            _ = err
        try:
            mkdir(vend_b)
        except err:
            _ = err
        with open(cfg_a, "w") as fa:
            fa.write('{"includePaths":["vendor_a"]}')
        with open(cfg_b, "w") as fb:
            fb.write('{"includePaths":["vendor_b"]}')

        var cli_cfg = LspV4CliConfig()
        cli_cfg.disable_prebuilt_packages = True
        var srv = LspServerV4(cli_cfg^)
        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","id":1,"method":"initialize","params":'
                '{"capabilities":{},"workspaceFolders":'
                '[{"uri":"file://',
                ws_a,
                '","name":"a"}]}}'
            )
        )
        assert_true(vend_a in srv.include_roots, "expected vendor_a after init")

        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"workspace/didChangeWorkspaceFolders",'
                '"params":{"event":{"added":[{"uri":"file://',
                ws_b,
                '","name":"b"}],"removed":[]}}}'
            )
        )
        assert_true(
            vend_a in srv.include_roots,
            "adding ws_b must not evict ws_a/vendor_a",
        )
        assert_true(
            vend_b in srv.include_roots,
            "adding ws_b must include ws_b/vendor_b",
        )

        _ = srv.handle_message(
            String(
                '{"jsonrpc":"2.0","method":"workspace/didChangeWorkspaceFolders",'
                '"params":{"event":{"added":[],"removed":[{"uri":"file://',
                ws_b,
                '","name":"b"}]}}}'
            )
        )
        assert_true(
            vend_a in srv.include_roots,
            "removing ws_b must keep ws_a/vendor_a",
        )
        assert_false(
            vend_b in srv.include_roots,
            "removing ws_b must drop ws_b/vendor_b",
        )
    finally:
        try:
            remove(cfg_a)
        except err:
            _ = err
        try:
            remove(cfg_b)
        except err:
            _ = err
        try:
            rmdir(vend_a)
        except err:
            _ = err
        try:
            rmdir(vend_b)
        except err:
            _ = err
        try:
            rmdir(ws_a)
        except err:
            _ = err
        try:
            rmdir(ws_b)
        except err:
            _ = err
        try:
            rmdir(base)
        except err:
            _ = err


def test_enum_case_hover_and_local_var_inference(
    bimg: Optional[FrozenBaseImage],
) raises:
    # 1. Local enum case hover and inferred variable type.
    var loc_src = String(
        "enum Color:\n"
        "    case Red\n"
        "def f():\n"
        "    var c = Color.Red\n"
        "    _ = c\n"
    )
    var loc_mem = InMemoryFileSystem(working_dir="/ws")
    loc_mem.write_file("/ws/loc_enum.mojo", loc_src)
    var roots = List[String]()
    roots.append(String("/ws"))
    var rctx_loc = ResolverContext(
        VfsStore.in_memory(loc_mem^),
        base_image=bimg,
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var loc_tree = parse_source(loc_src, PARSE_FULL)
    var loc_int = StringInterner()
    var loc_it = extract_item_tree_from_tree(FileId(UInt32(0)), loc_tree, loc_int)
    var loc_li = FileLineIndex(loc_src)
    var red_off = loc_src.find("Color.Red").value() + 6
    var c_var_off = loc_src.find("var c").value() + 4
    var h_red = compute_hover_l1(
        String("file:///ws/loc_enum.mojo"),
        String("/ws/loc_enum.mojo"),
        loc_tree,
        loc_it,
        loc_int,
        loc_src,
        loc_li,
        loc_li.utf16_pos(loc_src, UInt32(red_off + 1)),
        bimg,
        rctx_loc,
        String("loc_enum"),
    )
    assert_true(Bool(h_red), "expected hover for Color.Red")
    assert_true("case Red: Color" in h_red.value().contents, h_red.value().contents)
    var h_c = compute_hover_l1(
        String("file:///ws/loc_enum.mojo"),
        String("/ws/loc_enum.mojo"),
        loc_tree,
        loc_it,
        loc_int,
        loc_src,
        loc_li,
        loc_li.utf16_pos(loc_src, UInt32(c_var_off)),
        bimg,
        rctx_loc,
        String("loc_enum"),
    )
    assert_true(Bool(h_c), "expected hover for local var c")
    assert_true("(variable) c: Color" in h_c.value().contents, h_c.value().contents)

    # 2. Cross-file enum variant hover and inferred variable type.
    var types_src = String("enum Shade:\n    case Dark\n")
    var caller_src = String(
        "from types_mod import Shade\n"
        "def pick():\n"
        "    var s = Shade.Dark\n"
        "    _ = s\n"
    )
    var xmem = InMemoryFileSystem(working_dir="/ws")
    xmem.write_file("/ws/types_mod.mojo", types_src)
    xmem.write_file("/ws/caller_mod.mojo", caller_src)
    var rctx_x = ResolverContext(
        VfsStore.in_memory(xmem^),
        base_image=bimg,
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var x_tree = parse_source(caller_src, PARSE_FULL)
    var x_int = StringInterner()
    var x_it = extract_item_tree_from_tree(FileId(UInt32(1)), x_tree, x_int)
    var x_li = FileLineIndex(caller_src)
    var s_var_off = caller_src.find("var s").value() + 4
    var h_s = compute_hover_l1(
        String("file:///ws/caller_mod.mojo"),
        String("/ws/caller_mod.mojo"),
        x_tree,
        x_it,
        x_int,
        caller_src,
        x_li,
        x_li.utf16_pos(caller_src, UInt32(s_var_off)),
        bimg,
        rctx_x,
        String("caller_mod"),
    )
    assert_true(Bool(h_s), "expected hover for cross-file var s")
    assert_true("(variable) s: Shade" in h_s.value().contents, h_s.value().contents)

    # 3. `.mojoc` perno enum variant hover and inferred variable type.
    if bimg:
        var p_src = String(
            "from perno import TaskPriority\n"
            "def f():\n"
            "    var p = TaskPriority.LATENCY\n"
            "    _ = p\n"
        )
        var pmem = InMemoryFileSystem(working_dir="/ws")
        pmem.write_file("/ws/perno_enum.mojo", p_src)
        var rctx_p = ResolverContext(
            VfsStore.in_memory(pmem^),
            base_image=bimg,
            include_roots=roots.copy(),
            working_dir="/ws",
        )
        var p_tree = parse_source(p_src, PARSE_FULL)
        var p_int = StringInterner()
        var p_it = extract_item_tree_from_tree(FileId(UInt32(2)), p_tree, p_int)
        var p_li = FileLineIndex(p_src)
        var lat_off = p_src.find("LATENCY").value()
        var p_var_off = p_src.find("var p").value() + 4
        var h_lat = compute_hover_l1(
            String("file:///ws/perno_enum.mojo"),
            String("/ws/perno_enum.mojo"),
            p_tree,
            p_it,
            p_int,
            p_src,
            p_li,
            p_li.utf16_pos(p_src, UInt32(lat_off + 1)),
            bimg,
            rctx_p,
            String("perno_enum"),
        )
        assert_true(Bool(h_lat), "expected hover for TaskPriority.LATENCY")
        assert_true(
            "case LATENCY: TaskPriority" in h_lat.value().contents,
            h_lat.value().contents,
        )
        var h_p = compute_hover_l1(
            String("file:///ws/perno_enum.mojo"),
            String("/ws/perno_enum.mojo"),
            p_tree,
            p_it,
            p_int,
            p_src,
            p_li,
            p_li.utf16_pos(p_src, UInt32(p_var_off)),
            bimg,
            rctx_p,
            String("perno_enum"),
        )
        assert_true(Bool(h_p), "expected hover for var p")
        assert_true(
            "(variable) p: TaskPriority" in h_p.value().contents,
            h_p.value().contents,
        )
