"""Unit tests for M12c: L10 `mo_check.lsp` JSON codec, transport framing, URI encoding, UTF-16 patching, and `LspServer` dispatch."""

from std.collections import List, Optional
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig
from mo_check.eval.comptime_ffi import (
    ComptimeFFIPolicy,
    FFIArgKind,
    FFIArgValue,
    FFIInvokeStatus,
    invoke_ffi_from_libs,
)
from mo_check.ir.line_index import LspPosition, LspRange
from mo_check.lsp.json import JsonDoc, JsonKind, JsonWriter
from mo_check.lsp.protocol import (
    ERR_INVALID_REQUEST,
    ERR_REQUEST_CANCELLED,
    ERR_SERVER_NOT_INITIALIZED,
    TextDocumentContentChange,
    apply_content_changes,
    fs_path_to_uri,
    is_mojoc_uri,
    percent_decode,
    percent_encode_path,
    uri_to_fs_path,
)
from mo_check.lsp.server import LspServer, parse_lsp_cli_args
from mo_check.lsp.transport import (
    MemoryTransport,
    TransportStatus,
    encode_lsp_frame,
)
from mo_check.vfs.fs import InMemoryFileSystem
from mo_check.vfs.store import VfsStore


def _make_lsp_server(
    root_dir: String, files: List[Tuple[String, String]]
) -> LspServer:
    var mem = InMemoryFileSystem(working_dir=root_dir, fallback_to_os=False)
    for i in range(len(files)):
        mem.write_text(files[i][0], files[i][1])
    var vfs = VfsStore.in_memory(mem^)
    var cfg = CheckerConfig()
    cfg.include_roots.append(root_dir.copy())
    cfg.disable_prebuilt_packages = False
    # Deliberately try to enable FFI; LspServer MUST force disabled_lsp!
    cfg.allow_comptime_ffi = True
    cfg.ffi_policy = ComptimeFFIPolicy.cli_opt_in_typed
    return LspServer(cfg^, vfs^)


def _json_str(s: String) -> String:
    var w = JsonWriter()
    w.write_str(s)
    return w^.take()


@inline(.never)
def test_json_roundtrip_escapes_and_malformed_recovery() raises:
    """Verify RFC 8259 parsing/serialization (incl. escapes & UTF-16 surrogates)
    and strictly total zero-abort recovery on malformed JSON payloads."""
    var raw = String(
        '{"null":null,"t":true,"f":false,"neg":-42,"big":9007199254740991,'
        '"flt":1.25e-3,"esc":"a\\nb\\tc\\"d\\\\e\\/f\\bg\\fh",'
        '"bmp":"\\u00e9","emoji":"\\uD83D\\uDE00","arr":[1,[2,3],{}]}'
    )
    var p = JsonDoc.parse(raw)
    assert_true(p.ok, p.error_message)
    ref doc = p.doc
    assert_true(doc.is_null(doc.obj_get(doc.root, "null").or_else(-1)))
    assert_equal(doc.obj_get_bool(doc.root, "t").or_else(False), True)
    assert_equal(doc.obj_get_bool(doc.root, "f").or_else(True), False)
    assert_equal(doc.obj_get_int(doc.root, "neg").or_else(0), Int64(-42))
    assert_equal(
        doc.obj_get_int(doc.root, "big").or_else(0), Int64(9007199254740991)
    )
    assert_equal(
        doc.as_number_raw(doc.obj_get(doc.root, "flt").or_else(-1)).or_else(""),
        String("1.25e-3"),
    )
    assert_equal(doc.obj_get_string(doc.root, "bmp").or_else(""), String("é"))
    assert_equal(doc.obj_get_string(doc.root, "emoji").or_else(""), String("😀"))
    var esc = doc.obj_get_string(doc.root, "esc").or_else("")
    assert_true("\n" in esc and "\t" in esc and '"' in esc and "\\" in esc)

    # Round-trip re-parse must preserve every value identically
    var serialized = doc.to_json()
    var p2 = JsonDoc.parse(serialized)
    assert_true(p2.ok, p2.error_message)
    assert_equal(
        p2.doc.obj_get_string(p2.doc.root, "emoji").or_else(""), String("😀")
    )
    assert_equal(p2.doc.obj_get_int(p2.doc.root, "neg").or_else(0), Int64(-42))

    # Malformed inputs MUST return ok=False without aborting
    var bad_inputs: List[String] = [
        String(""),
        String("   "),
        String("{"),
        String('{"a":1,}'),
        String("[1, 2,]"),
        String('{"a" 1}'),
        String('"unterminated'),
        String('"bad\\xescape"'),
        String('"bad\\u12ZZ"'),
        String("01"),
        String("1."),
        String("1e"),
        String("tru"),
        String("{} trailing"),
    ]
    for i in range(len(bad_inputs)):
        var br = JsonDoc.parse(bad_inputs[i])
        assert_false(br.ok, String("expected parse error for: ", bad_inputs[i]))

    # Deep nesting > MAX_JSON_DEPTH must fail cleanly without stack overflow
    var deep = String("")
    for _ in range(150):
        deep += "["
    for _ in range(150):
        deep += "]"
    var deep_res = JsonDoc.parse(deep)
    assert_false(deep_res.ok, "expected depth limit error")


@inline(.never)
def test_transport_framing_and_uri_percent_encoding() raises:
    """Verify `Content-Length` framing (incl. multi-byte UTF-8, multiple frames,
    error recovery, EOF) and `file://` URI percent-encoding/decoding."""
    var m1 = String('{"jsonrpc":"2.0","method":"ping","emoji":"😀"}')
    var m2 = String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}')
    var tr = MemoryTransport()
    tr.feed_str(encode_lsp_frame(m1))
    # Case-insensitive header + extra Content-Type header
    tr.feed_str(
        String(
            "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n",
            "content-length: ",
            m2.byte_length(),
            "\r\n\r\n",
            m2,
        )
    )

    var r1 = tr.read_message()
    assert_equal(r1.status, TransportStatus.ok)
    assert_equal(r1.payload, m1)
    var r2 = tr.read_message()
    assert_equal(r2.status, TransportStatus.ok)
    assert_equal(r2.payload, m2)
    var r3 = tr.read_message()
    assert_equal(r3.status, TransportStatus.eof)

    # Error cases: missing Content-Length, truncated body
    var bad_tr = MemoryTransport()
    bad_tr.feed_str(String("X-Other: 1\r\n\r\n{}"))
    assert_equal(bad_tr.read_message().status, TransportStatus.error)

    var trunc_tr = MemoryTransport()
    trunc_tr.feed_str(String('Content-Length: 50\r\n\r\n{"short":1}'))
    assert_equal(trunc_tr.read_message().status, TransportStatus.error)

    # URI percent-encoding / decoding round-trip
    var weird_path = String("/tmp/my folder/file#1%test café.mojo")
    var uri = fs_path_to_uri(weird_path)
    assert_true(uri.startswith("file:///tmp/my%20folder/"), uri)
    assert_true("%23" in uri and "%25" in uri, uri)
    var back = uri_to_fs_path(uri)
    assert_true(Bool(back))
    assert_equal(back.take(), weird_path)

    var localhost_uri = String("file://localhost/tmp/a%20b.mojo")
    assert_equal(
        uri_to_fs_path(localhost_uri).or_else(""), String("/tmp/a b.mojo")
    )
    assert_false(Bool(uri_to_fs_path(String("mojoc://std/list/List.mojo"))))
    assert_true(is_mojoc_uri(String("mojoc://std/list/List.mojo")))
    assert_equal(percent_decode(String("100%25%20ok")), String("100% ok"))
    assert_true(percent_encode_path(String("/a b")).endswith("/a%20b"))


@inline(.never)
def test_incremental_didchange_utf16_multiline_and_emoji() raises:
    """Verify UTF-16 range patching across multi-line edits, emoji surrogate pairs,
    chained incremental edits, and full-document replacement."""
    # Line 0: `var s = "😀" + "x"` -> `var s = "` is 9 UTF-16 units, `😀` is 2 (9..11), `"` is 11
    var src = String('var s = "😀" + "x"\ndef f() -> Int:\n    return 1\n')
    var changes1 = List[TextDocumentContentChange]()
    # Replace `😀` (UTF-16 cols 9..11) with `ok`
    changes1.append(
        TextDocumentContentChange(
            LspRange(LspPosition(0, 9), LspPosition(0, 11)), String("ok")
        )
    )
    var after1 = apply_content_changes(src, changes1)
    assert_equal(
        after1, String('var s = "ok" + "x"\ndef f() -> Int:\n    return 1\n')
    )

    # Replace char AFTER emoji `"x"` (`x` is at UTF-16 cols 16..17 on original line 0)
    var changes2 = List[TextDocumentContentChange]()
    changes2.append(
        TextDocumentContentChange(
            LspRange(LspPosition(0, 16), LspPosition(0, 17)), String("yz")
        )
    )
    var after2 = apply_content_changes(src, changes2)
    assert_true('"😀" + "yz"' in after2, after2)

    # Multi-line splice across lines 1..2
    var changes3 = List[TextDocumentContentChange]()
    changes3.append(
        TextDocumentContentChange(
            LspRange(LspPosition(1, 4), LspPosition(2, 12)),
            String("g() -> Int:\n    return 42"),
        )
    )
    var after3 = apply_content_changes(after1, changes3)
    assert_equal(
        after3, String('var s = "ok" + "x"\ndef g() -> Int:\n    return 42\n')
    )

    # Full-document replacement (range = None)
    var changes4 = List[TextDocumentContentChange]()
    changes4.append(
        TextDocumentContentChange(None, String("def replaced():\n    pass\n"))
    )
    assert_equal(
        apply_content_changes(after3, changes4),
        String("def replaced():\n    pass\n"),
    )


@inline(.never)
def test_lsp_server_full_session_queries_digest_cancel_and_ffi_policy() raises:
    """End-to-end in-memory `LspServer` dispatch covering lifecycle, queries,
    incremental `didChange` + `diag_digest` dedup, signature invalidation,
    `workspace/didChangeWatchedFiles`, `$/cancelRequest`, `mojoc://` virtualDocument,
    and `ComptimeFFIPolicy.disabled_lsp` enforcement."""
    var root = String("/mem_m12_lsp")
    var helper_path = String("/mem_m12_lsp/helper.mojo")
    var main_path = String("/mem_m12_lsp/main.mojo")
    var helper_uri = fs_path_to_uri(helper_path)
    var main_uri = fs_path_to_uri(main_path)

    var helper_src = String(
        "def add_one(x: Int) -> Int:\n"
        '    """Increment x by one."""\n'
        "    return x + 1\n"
    )
    var main_src = String(
        "from helper import add_one\n"
        "\n"
        "def run(v: Int) -> Int:\n"
        "    var xs: List[Int] = [v]\n"
        "    xs.append(add_one(v))\n"
        "    return len(xs)\n"
    )
    var files: List[Tuple[String, String]] = [
        (helper_path.copy(), helper_src.copy()),
        (main_path.copy(), main_src.copy()),
    ]
    var server = _make_lsp_server(root, files)

    # 1. Verify ComptimeFFIPolicy.disabled_lsp is FORCED ON!
    assert_equal(server.db.config.ffi_policy, ComptimeFFIPolicy.disabled_lsp)
    assert_false(server.db.config.allow_comptime_ffi)
    var ffi_check = invoke_ffi_from_libs(
        String("puts"),
        List[FFIArgValue](),
        FFIArgKind.i32,
        List[String](),
        policy=server.db.config.ffi_policy,
    )
    assert_equal(ffi_check.status, FFIInvokeStatus.policy_disabled)

    # 2. Request before initialize -> -32002 ServerNotInitialized
    var pre_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"textDocument/hover","params":{}}'
        )
    )
    assert_equal(len(pre_out), 1)
    var pre_doc = JsonDoc.parse(pre_out[0]).doc.copy()
    var pre_err = pre_doc.obj_get(pre_doc.root, "error").or_else(-1)
    assert_equal(
        pre_doc.obj_get_int(pre_err, "code").or_else(0),
        ERR_SERVER_NOT_INITIALIZED,
    )

    # 3. initialize -> capabilities
    var init_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"rootUri":',
            _json_str(fs_path_to_uri(root)),
            "}}",
        )
    )
    assert_equal(len(init_out), 1)
    var init_doc = JsonDoc.parse(init_out[0]).doc.copy()
    var caps = init_doc.obj_get(
        init_doc.obj_get(init_doc.root, "result").or_else(-1), "capabilities"
    ).or_else(-1)
    assert_equal(
        init_doc.obj_get_bool(caps, "hoverProvider").or_else(False), True
    )
    assert_equal(
        init_doc.obj_get_bool(caps, "definitionProvider").or_else(False), True
    )
    assert_equal(
        init_doc.obj_get_bool(caps, "referencesProvider").or_else(False), True
    )
    assert_true(Bool(init_doc.obj_get(caps, "completionProvider")))
    assert_true(Bool(init_doc.obj_get(caps, "signatureHelpProvider")))

    _ = server.handle_message(
        String('{"jsonrpc":"2.0","method":"initialized","params":{}}')
    )

    # 4. didOpen helper.mojo and main.mojo -> publishDiagnostics with 0 errors
    var open_h = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":',
            '{"textDocument":{"uri":',
            _json_str(helper_uri),
            ',"languageId":"mojo","version":1,"text":',
            _json_str(helper_src),
            "}}}",
        )
    )
    assert_equal(len(open_h), 1)
    assert_true("publishDiagnostics" in open_h[0])

    var open_m = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            ',"languageId":"mojo","version":1,"text":',
            _json_str(main_src),
            "}}}",
        )
    )
    assert_equal(len(open_m), 1)
    var open_m_doc = JsonDoc.parse(open_m[0]).doc.copy()
    var open_m_diags = open_m_doc.obj_get(
        open_m_doc.obj_get(open_m_doc.root, "params").or_else(-1), "diagnostics"
    ).or_else(-1)
    assert_equal(open_m_doc.arr_len(open_m_diags), 0)

    # 5. hover on `add_one` (line 4, col 15)
    var hov_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":10,"method":"textDocument/hover","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            '},"position":{"line":4,"character":16}}}',
        )
    )
    assert_equal(len(hov_out), 1)
    assert_true("def add_one(" in hov_out[0], hov_out[0])

    # 6. definition on `.mojo` `add_one` -> helper.mojo
    var def_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":11,"method":"textDocument/definition","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            '},"position":{"line":4,"character":16}}}',
        )
    )
    assert_equal(len(def_out), 1)
    assert_true(helper_uri in def_out[0], def_out[0])

    # 7. definition on `.mojoc` `List` (line 3, col 13) -> `mojoc://` URI + virtualDocument
    var def_list = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":12,"method":"textDocument/definition","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            '},"position":{"line":3,"character":13}}}',
        )
    )
    assert_equal(len(def_list), 1)
    var def_list_doc = JsonDoc.parse(def_list[0]).doc.copy()
    var vuri = def_list_doc.obj_get_string(
        def_list_doc.obj_get(def_list_doc.root, "result").or_else(-1), "uri"
    ).or_else("")
    assert_true(is_mojoc_uri(vuri), vuri)

    var vdoc_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":13,"method":"mo-lsp/virtualDocument","params":{"uri":',
            _json_str(vuri),
            "}}",
        )
    )
    assert_equal(len(vdoc_out), 1)
    assert_true("struct List" in vdoc_out[0], vdoc_out[0])

    # 8. references on `add_one` -> both helper.mojo and main.mojo
    var ref_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":14,"method":"textDocument/references","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            '},"position":{"line":4,"character":16},"context":{"includeDeclaration":true}}}',
        )
    )
    assert_equal(len(ref_out), 1)
    assert_true(helper_uri in ref_out[0] and main_uri in ref_out[0], ref_out[0])

    # 9. signatureHelp inside `add_one(v)` (line 4, col 22)
    var sig_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":15,"method":"textDocument/signatureHelp","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            '},"position":{"line":4,"character":22}}}',
        )
    )
    assert_equal(len(sig_out), 1)
    assert_true("add_one" in sig_out[0], sig_out[0])

    # 10. completion on `xs` lexical scope (line 5, col 15)
    var comp_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":16,"method":"textDocument/completion","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            '},"position":{"line":5,"character":15}}}',
        )
    )
    assert_equal(len(comp_out), 1)
    assert_true('"label":"xs"' in comp_out[0], comp_out[0])

    # 11. Body-only incremental `didChange` keeping 0 errors -> diag_digest DEDUP skips publish!
    var sig_rev_before = server.db.sig_revision
    var body_clean = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            ',"version":2},"contentChanges":[{"range":{"start":{"line":5,"character":11},',
            '"end":{"line":5,"character":18}},"text":"len(xs) + 0"}]}}',
        )
    )
    assert_equal(server.db.sig_revision, sig_rev_before)
    assert_equal(
        len(body_clean),
        0,
        "unchanged diag_digest must skip redundant publishDiagnostics",
    )

    # 12. Body-only incremental `didChange` introducing type error -> publishes 1 error!
    var body_err = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            ',"version":3},"contentChanges":[{"range":{"start":{"line":5,"character":11},',
            '"end":{"line":5,"character":22}},"text":"\\"bad\\""}]}}',
        )
    )
    assert_equal(len(body_err), 1)
    var err_doc = JsonDoc.parse(body_err[0]).doc.copy()
    var err_diags = err_doc.obj_get(
        err_doc.obj_get(err_doc.root, "params").or_else(-1), "diagnostics"
    ).or_else(-1)
    assert_true(err_doc.arr_len(err_diags) >= 1)

    # Restore clean body
    var body_fix = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            ',"version":4},"contentChanges":[{"text":',
            _json_str(main_src),
            "}]}}",
        )
    )
    assert_equal(len(body_fix), 1)

    # 13. Signature edit on helper.mojo (`add_one(x: Int, y: Int)`) -> invalidates & republishes main.mojo!
    var helper_sig_edit = String(
        "def add_one(x: Int, y: Int) -> Int:\n    return x + y\n"
    )
    var sig_edit_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":',
            '{"textDocument":{"uri":',
            _json_str(helper_uri),
            ',"version":2},"contentChanges":[{"text":',
            _json_str(helper_sig_edit),
            "}]}}",
        )
    )
    assert_true(server.db.sig_revision > sig_rev_before)
    var saw_main_repub = False
    for i in range(len(sig_edit_out)):
        if (
            main_uri in sig_edit_out[i]
            and "publishDiagnostics" in sig_edit_out[i]
        ):
            saw_main_repub = True
    assert_true(
        saw_main_repub,
        (
            "signature edit in helper.mojo must re-publish diagnostics for open"
            " main.mojo"
        ),
    )

    # 14. $/cancelRequest -> -32800 RequestCancelled
    _ = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"$/cancelRequest","params":{"id":99}}'
        )
    )
    var cancel_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":99,"method":"textDocument/hover","params":',
            '{"textDocument":{"uri":',
            _json_str(main_uri),
            '},"position":{"line":4,"character":16}}}',
        )
    )
    assert_equal(len(cancel_out), 1)
    var cancel_doc = JsonDoc.parse(cancel_out[0]).doc.copy()
    var cancel_err = cancel_doc.obj_get(cancel_doc.root, "error").or_else(-1)
    assert_equal(
        cancel_doc.obj_get_int(cancel_err, "code").or_else(0),
        ERR_REQUEST_CANCELLED,
    )

    # 15. workspace/didChangeWatchedFiles after closing helper.mojo
    # Closing helper.mojo reverts its overlay to disk (1-arg add_one), emitting:
    # (1) empty publishDiagnostics for helper.mojo, and (2) updated clean diagnostics for open main.mojo!
    var close_h = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":',
            _json_str(helper_uri),
            "}}}",
        )
    )
    assert_equal(len(close_h), 2)
    assert_true(
        helper_uri in close_h[0] and '"diagnostics":[]' in close_h[0],
        close_h[0],
    )
    assert_true(
        main_uri in close_h[1] and '"diagnostics":[]' in close_h[1], close_h[1]
    )
    # Revert helper.mojo in backing FS (which still has original 1-arg add_one) and fire watched event
    var watch_out = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWatchedFiles","params":',
            '{"changes":[{"uri":',
            _json_str(helper_uri),
            ',"type":2}]}}',
        )
    )
    # Main should recover back to 0 errors (either already published on didClose or on watch)
    _ = watch_out
    var diag_after = server.db.check_file(main_path)
    assert_equal(diag_after.get().diag.committed_error_count(), 0)

    # 16. didClose main.mojo -> clears diagnostics
    var close_m = server.handle_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":',
            _json_str(main_uri),
            "}}}",
        )
    )
    assert_equal(len(close_m), 1)
    assert_true('"diagnostics":[]' in close_m[0])

    # 17. shutdown -> post-shutdown request rejected (-32600) -> exit code 0
    var sd_out = server.handle_message(
        String('{"jsonrpc":"2.0","id":200,"method":"shutdown","params":null}')
    )
    assert_equal(len(sd_out), 1)
    assert_true('"result":null' in sd_out[0])

    var after_sd = server.handle_message(
        String(
            '{"jsonrpc":"2.0","id":201,"method":"textDocument/hover","params":{}}'
        )
    )
    assert_equal(len(after_sd), 1)
    var asd_doc = JsonDoc.parse(after_sd[0]).doc.copy()
    assert_equal(
        asd_doc.obj_get_int(
            asd_doc.obj_get(asd_doc.root, "error").or_else(-1), "code"
        ).or_else(0),
        ERR_INVALID_REQUEST,
    )

    _ = server.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_true(server.exit_requested)
    assert_equal(server.exit_code, 0)

    # 18. exit WITHOUT shutdown -> exit_code == 1
    var s2 = _make_lsp_server(root, files)
    _ = s2.handle_message(String('{"jsonrpc":"2.0","method":"exit"}'))
    assert_true(s2.exit_requested)
    assert_equal(s2.exit_code, 1)


@inline(.never)
def test_lsp_cli_arg_parsing() raises:
    """Verify `parse_lsp_cli_args` supports `-I`, `--target`,
    `--disable-prebuilt-packages`, `--version`, `--help`, and rejects bad flags.
    """
    var args1: List[String] = [
        String("-I"),
        String("src"),
        String("-Iextra"),
        String("--target"),
        String("x86_64-unknown-linux-gnu"),
        String("--disable-prebuilt-packages"),
    ]
    var r1 = parse_lsp_cli_args(args1)
    assert_true(r1.ok, r1.error_message)
    assert_equal(len(r1.config.include_roots), 2)
    assert_equal(r1.config.include_roots[0], String("src"))
    assert_equal(r1.config.include_roots[1], String("extra"))
    assert_equal(r1.config.target_triple, String("x86_64-unknown-linux-gnu"))
    assert_true(r1.config.disable_prebuilt_packages)

    var args_help: List[String] = [String("--help")]
    var rh = parse_lsp_cli_args(args_help)
    assert_true(rh.ok and rh.config.show_help)

    var args_ver: List[String] = [String("--version")]
    var rv = parse_lsp_cli_args(args_ver)
    assert_true(rv.ok and rv.config.show_version)

    var args_bad: List[String] = [String("--bogus-flag")]
    var rb = parse_lsp_cli_args(args_bad)
    assert_false(rb.ok)
    assert_equal(rb.exit_code, 2)


def run_suite(test_filter: String = "") raises:
    var runner = TestRunner("test_m12_lsp_transport", test_filter)
    runner.run(
        "test_json_roundtrip_escapes_and_malformed_recovery",
        test_json_roundtrip_escapes_and_malformed_recovery,
    )
    runner.run(
        "test_transport_framing_and_uri_percent_encoding",
        test_transport_framing_and_uri_percent_encoding,
    )
    runner.run(
        "test_incremental_didchange_utf16_multiline_and_emoji",
        test_incremental_didchange_utf16_multiline_and_emoji,
    )
    runner.run(
        "test_lsp_server_full_session_queries_digest_cancel_and_ffi_policy",
        test_lsp_server_full_session_queries_digest_cancel_and_ffi_policy,
    )
    runner.run("test_lsp_cli_arg_parsing", test_lsp_cli_arg_parsing)
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
