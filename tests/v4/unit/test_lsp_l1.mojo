"""Unit & DST tests for `mo_v4.lsp` scheduler, L1 syntax features, and server lifecycle."""

from std.collections import List, Optional
from std.sys import stderr

from mo_v4.base import (
    FileId,
    FileLineIndex,
    LspPosition,
    LspRange,
    StringInterner,
)
from mo_v4.engine import load_or_build_base_image
from mo_v4.lsp.json import JsonDoc
from mo_v4.lsp.protocol import ERR_CONTENT_MODIFIED, ERR_REQUEST_CANCELLED
from mo_v4.lsp.scheduler import (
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
from mo_v4.lsp.server import LspServerV4, LspV4CliConfig
from mo_v4.lsp.syntax_features import (
    SemanticTokensCache,
    _is_byte_in_string_or_comment,
    collect_file_workspace_symbols,
    compute_definition_l1,
    compute_definition_local,
    compute_document_symbols,
    compute_folding_ranges,
    compute_hover_l1,
    compute_hover_local,
    compute_selection_ranges,
    compute_workspace_symbols,
)
from mo_v4.mojoc_base import FrozenBaseImage
from mo_v4.syntax import PARSE_FULL, extract_item_tree_from_tree, parse_source
from perno import Duration, FiberIo, sim_run
from perno.spi import SimProactor, WorkerHandle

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
    """5 rapid edits (0,10,20,30,40ms) with 75ms debounce -> EXACTLY 1 diag run for v5."""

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
    """Verify priority 0 (cancel) > 1 (completion) > 2 (hover) > 3 (semtok) > 4 (diag) > 5 (ws)."""

    def _dispatch(mut io: FiberIo[SimProactor]) raises -> List[String]:
        var pq = PriorityQueue()
        _ = pq.enqueue(PRIO_WORKSPACE, String("ws-1"), String("workspace/symbol"))
        _ = pq.enqueue(PRIO_OPEN_DIAG, String("diag-1"), String("textDocument/diagnostic"), String("file:///a.mojo"))
        _ = pq.enqueue(PRIO_SEMANTIC, String("sem-1"), String("textDocument/semanticTokens/range"))
        _ = pq.enqueue(PRIO_INTERACTIVE, String("hov-1"), String("textDocument/hover"))
        _ = pq.enqueue(PRIO_LATENCY, String("cmp-1"), String("textDocument/completion"))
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
        return sim_run_cancel_race(io, cancel_delay_ms=5, work_duration_ms=50, content_modified=False)

    var r1 = sim_run(_race_cancel, seed=UInt64(0x10B3), strict_fds=True)
    assert_true(r1.value.cancelled)
    assert_false(r1.value.completed)
    assert_equal(r1.value.error_code, ERR_REQUEST_CANCELLED)
    assert_true(r1.zero_leaks)
    assert_equal(r1.open_fds, 0)

    def _race_mod(mut io: FiberIo[SimProactor]) raises -> CancelRaceResult:
        return sim_run_cancel_race(io, cancel_delay_ms=5, work_duration_ms=50, content_modified=True)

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
        uri, tree, itree, interner, src, li, LspPosition(UInt32(1), UInt32(11)), bimg
    )
    assert_true(Bool(hov_int), "expected hover for Int")
    assert_true(_contains(hov_int.value().contents, String("Int")))
    assert_true(_contains(hov_int.value().contents, String("mojoc://")))

    # Goto-definition on `Pair` (line 3, col 16) -> local `.mojo` span at line 0.
    var def_pair = compute_definition_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(3), UInt32(16)), bimg
    )
    assert_true(Bool(def_pair), "expected goto_def for Pair")
    assert_false(def_pair.value().is_mojoc)
    assert_equal(def_pair.value().location.value().range.start.line, UInt32(0))

    # Goto-definition on `Int` -> virtual `mojoc://` URI + synthesized stub.
    var def_int = compute_definition_local(
        uri, tree, itree, interner, src, li, LspPosition(UInt32(1), UInt32(11)), bimg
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
    assert_true(len(dsyms.nodes[dsyms.roots[0]].children) >= 2, "expected member symbols")

    var ws_entries = collect_file_workspace_symbols(uri, tree, itree, interner, src, li)
    var ws_local = compute_workspace_symbols(String("greet"), ws_entries, bimg)
    assert_true(len(ws_local) >= 2, "expected case-insensitive Greeter/greet match")
    var ws_base = compute_workspace_symbols(String("String"), ws_entries, bimg, limit=20)
    assert_true(len(ws_base) > 0, "expected BaseImage String match")


def test_semantic_tokens_full_delta_range() raises:
    var src1 = String(
        "def foo(x: Int) -> Int:\n"
        "    return x + 1\n"
    )
    var src2 = String(
        "def foo(x: Int) -> Int:\n"
        "    return x + 22\n"
    )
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
    var rng = LspRange(LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(0), UInt32(23)))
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
        "    var s = \"\"\"line1\n"
        "line2\"\"\"\n"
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
        String('{"jsonrpc":"2.0","id":1,"method":"textDocument/hover","params":{}}')
    )
    assert_equal(len(pre), 1)
    assert_true(_contains(pre[0], String("-32002")))

    # Initialize.
    var init_out = srv.handle_message(
        String('{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"capabilities":{}}}')
    )
    assert_equal(len(init_out), 1)
    assert_true(_contains(init_out[0], String("diagnosticProvider")))
    assert_true(_contains(init_out[0], String("semanticTokensProvider")))

    # Open broken document -> push diagnostics emitted.
    var open_out = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":'
            '{"uri":"file:///tmp/pull.mojo","languageId":"mojo","version":1,'
            '"text":"def broken(\\n    return 1\\n"}}}'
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
    var pdoc = JsonDoc.parse(pull1[0]).doc.copy()
    var res_node = pdoc.obj_get(pdoc.root, "result").value()
    var rid = pdoc.obj_get_string(res_node, "resultId").value()
    assert_true(rid.byte_length() > 0)

    # Second pull with same resultId -> unchanged!
    var pull2 = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"textDocument/diagnostic",'
            '"params":{"textDocument":{"uri":"file:///tmp/pull.mojo"},'
            '"previousResultId":"',
            rid,
            '"}}',
        )
    )
    assert_equal(len(pull2), 1)
    assert_true(_contains(pull2[0], String('"kind":"unchanged"')))

    # Workspace pull with matching previousResultId -> unchanged item.
    var wp = srv.handle_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"workspace/diagnostic",'
            '"params":{"previousResultIds":[{"uri":"file:///tmp/pull.mojo","value":"',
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
    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":7,"method":"shutdown"}'))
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
    _ = srv.handle_message(String('{"jsonrpc":"2.0","id":100,"method":"shutdown"}'))
    _ = srv.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))


def test_hover_def_qualifier_and_overload(bimg: Optional[FrozenBaseImage]) raises:
    var src = String(
        "struct Widget:\n"
        "    def compute(self) -> String:\n"
        "        return \"widget\"\n"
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
        "    _ = pick(\"hi\")\n"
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
        uri, String("/tmp/qual_ov.mojo"), tree, itree, interner, src, li,
        LspPosition(UInt32(14), UInt32(10)), bimg, srv.rctx, String("qual_ov")
    )
    assert_true(Bool(hov_w), "expected hover for w.compute")
    assert_true(_contains(hov_w.value().contents, String("String")), hov_w.value().contents)
    assert_false(_contains(hov_w.value().contents, String("-> Int")), hov_w.value().contents)

    var def_w = compute_definition_l1(
        uri, tree, itree, interner, src, li,
        LspPosition(UInt32(14), UInt32(10)), bimg, srv.rctx, String("qual_ov")
    )
    assert_true(Bool(def_w), "expected definition for w.compute")
    assert_equal(def_w.value().location.value().range.start.line, UInt32(1))

    # Bare `compute()` (line 16, col 8) resolves to top-level `def compute()` at line 4.
    var def_top = compute_definition_l1(
        uri, tree, itree, interner, src, li,
        LspPosition(UInt32(16), UInt32(8)), bimg, srv.rctx, String("qual_ov")
    )
    assert_true(Bool(def_top), "expected definition for top-level compute")
    assert_equal(def_top.value().location.value().range.start.line, UInt32(4))

    # `pick("hi")` (line 15, col 8) must select the `String` overload at line 10!
    var hov_p = compute_hover_l1(
        uri, String("/tmp/qual_ov.mojo"), tree, itree, interner, src, li,
        LspPosition(UInt32(15), UInt32(8)), bimg, srv.rctx, String("qual_ov")
    )
    assert_true(Bool(hov_p), "expected hover for pick('hi')")
    assert_true(_contains(hov_p.value().contents, String("String")), hov_p.value().contents)

    var def_p = compute_definition_l1(
        uri, tree, itree, interner, src, li,
        LspPosition(UInt32(15), UInt32(8)), bimg, srv.rctx, String("qual_ov")
    )
    assert_true(Bool(def_p), "expected definition for pick('hi')")
    assert_equal(def_p.value().location.value().range.start.line, UInt32(10))


def test_bit5_strings_eof_and_hover_meta() raises:
    # B-IT5-4: multiline, raw, escaped, CRLF, backtick strings
    var s = String(
        "var a = r\"foo\\bar\"\r\n"
        "var b = \"esc\\\"quote\"\r\n"
        "var c = \"\"\"\n"
        "    hidden_sym\n"
        "\"\"\"\n"
        "def `copy`() -> Int:\n"
        "    return 1\n"
    )
    var bs = s.as_bytes()
    assert_true(_is_byte_in_string_or_comment(bs, 11))  # inside r"foo\bar"
    assert_true(_is_byte_in_string_or_comment(bs, 31))  # inside "esc\"quote"
    var h_idx = s.find("hidden_sym").value()
    assert_true(_is_byte_in_string_or_comment(bs, h_idx))
    var c_idx = s.find("copy").value()
    assert_false(_is_byte_in_string_or_comment(bs, c_idx))  # backtick ident is NOT string

    var li = FileLineIndex(s)
    var tree = parse_source(s, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var uri = String("file:///tmp/bit5.mojo")

    # Hover inside multiline string must return None
    var h_pos = li.utf16_pos(s, UInt32(h_idx))
    assert_false(Bool(compute_hover_local(uri, tree, itree, interner, s, li, h_pos)))
    assert_false(Bool(compute_definition_local(uri, tree, itree, interner, s, li, h_pos)))

    # B-IT5-3: EOF after trailing newline and out-of-range UTF-16 pos return None
    assert_false(
        Bool(compute_hover_local(uri, tree, itree, interner, s, li, LspPosition(UInt32(7), UInt32(0))))
    )
    assert_false(
        Bool(compute_hover_local(uri, tree, itree, interner, s, li, LspPosition(UInt32(0), UInt32(999))))
    )
    assert_false(
        Bool(compute_definition_local(uri, tree, itree, interner, s, li, LspPosition(UInt32(99), UInt32(0))))
    )

    # Backticked identifier hover works
    var c_pos = li.utf16_pos(s, UInt32(c_idx))
    var hov_copy = compute_hover_local(uri, tree, itree, interner, s, li, c_pos)
    assert_true(Bool(hov_copy))
    assert_true("copy" in hov_copy.value().signature)

    # Hover metadata parity: deprecated + since_version after Declared in line
    var meta_src = String(
        "@deprecated(\"use new_fn instead\")\n"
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


def main() raises:
    var shared_bimg = load_or_build_base_image().image
    var runner = TestRunner("mo_v4.lsp.l1")
    runner.run("sim_debounce_coalescing", test_sim_debounce_coalescing)
    runner.run("wheel_debounce_and_adaptive_bounds", test_wheel_debounce_and_adaptive_bounds)
    runner.run("sim_priority_latency_preemption", test_sim_priority_latency_preemption)
    runner.run("sim_cancel_race_and_bounded_ids", test_sim_cancel_race_and_bounded_ids)
    _run_bimg_test(runner, "hover_and_def_with_base_image", shared_bimg, test_hover_and_def_with_base_image)
    _run_bimg_test(runner, "document_and_workspace_symbols", shared_bimg, test_document_and_workspace_symbols)
    runner.run("semantic_tokens_full_delta_range", test_semantic_tokens_full_delta_range)
    runner.run("folding_and_selection_ranges", test_folding_and_selection_ranges)
    runner.run("pull_diagnostics_and_server_lifecycle", test_pull_diagnostics_and_server_lifecycle)
    runner.run("sync_returns_null_and_module_name", test_sync_returns_null_and_module_name)
    _run_bimg_test(runner, "hover_def_qualifier_and_overload", shared_bimg, test_hover_def_qualifier_and_overload)
    runner.run("bit5_strings_eof_and_hover_meta", test_bit5_strings_eof_and_hover_meta)
    runner.finish()
