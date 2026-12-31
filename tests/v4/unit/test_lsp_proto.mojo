"""Unit tests for `mo_v4.lsp.{json,transport,protocol}`."""

from std.collections import ImmSpan, List, Optional
from std.memory import ImmPointer, MutPointer, Pointer
from std.sys import argv, inlined_assembly

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base.diag import Severity
from mo_v4.base.ids import DeclId
from mo_v4.base.line_index import LspPosition, LspRange
from mo_v4.lsp.json import (
    JsonDoc,
    JsonKind,
    JsonWriter,
    bytes_to_lossy_utf8,
)
from mo_v4.lsp.notebook import OpenNotebook, partition_diagnostics_by_cell
from mo_v4.lsp.protocol import (
    CODE_ACTION_FIX_ALL,
    CODE_ACTION_ORGANIZE_IMPORTS,
    CODE_ACTION_QUICKFIX,
    CODE_ACTION_REFACTOR,
    CODE_ACTION_REFACTOR_EXTRACT,
    CODE_ACTION_REFACTOR_REWRITE,
    CONTENT_MODIFIED,
    DocumentSymbolTree,
    ERR_CONTENT_MODIFIED,
    ERR_REQUEST_CANCELLED,
    ERR_SERVER_CANCELLED,
    JsonRpcId,
    LSP_DIAG_TAG_DEPRECATED,
    LSP_DIAG_TAG_UNNECESSARY,
    LSP_HIGHLIGHT_READ,
    LSP_HIGHLIGHT_WRITE,
    LSP_INLAY_PARAMETER,
    LSP_INLAY_TYPE,
    LSP_INSERT_TEXT_PLAIN,
    LSP_INSERT_TEXT_SNIPPET,
    LSP_SYM_FUNCTION,
    LSP_SYM_METHOD,
    LSP_SYM_STRUCT,
    LSP_WATCH_CHANGED,
    LspCallHierarchyIncomingCall,
    LspCallHierarchyItem,
    LspCallHierarchyOutgoingCall,
    LspCodeAction,
    LspCodeLens,
    LspCommand,
    LspCompletionItem,
    LspCompletionKind,
    LspCompletionList,
    LspDefinitionTarget,
    LspDiagnostic,
    LspDiagnosticNote,
    LspDiagnosticsResult,
    LspDocumentHighlight,
    LspDocumentLink,
    LspFoldingRange,
    LspHover,
    LspInlayHint,
    LspInlayHintLabelPart,
    LspLinkedEditingRanges,
    LspLocation,
    LspParamInfo,
    LspPrepareRenameResult,
    LspSignatureHelp,
    LspSignatureInfo,
    LspTextEdit,
    LspTypeHierarchyItem,
    LspWorkspaceEdit,
    LspWorkspaceSymbol,
    REQUEST_CANCELLED,
    RpcMessageKind,
    SEM_MOD_DECLARATION,
    SEM_TOK_FUNCTION,
    SEM_TOK_KEYWORD,
    SemanticTokens,
    TextDocumentContentChange,
    WorkspaceDocumentDiagnosticReport,
    apply_content_changes,
    compute_semantic_tokens_delta,
    decode_call_hierarchy_item,
    decode_cancel_id,
    decode_code_action_params,
    decode_code_lens_resolve,
    decode_completion_item_resolve,
    decode_completion_params,
    decode_did_change_configuration,
    decode_did_change_params,
    decode_did_change_workspace_folders,
    decode_did_close_uri,
    decode_did_open_params,
    decode_did_save_params,
    decode_document_diagnostic_params,
    decode_document_formatting_params,
    decode_document_on_type_formatting_params,
    decode_document_range_formatting_params,
    decode_formatting_options,
    decode_inlay_hint_params,
    decode_inlay_hint_resolve,
    decode_initialize_client_caps,
    decode_initialize_roots,
    decode_jsonrpc_message,
    decode_notebook_did_change,
    decode_notebook_did_close,
    decode_notebook_did_open,
    decode_notebook_did_save,
    decode_reference_params,
    decode_rename_params,
    decode_selection_range_params,
    decode_semantic_tokens_delta_params,
    decode_semantic_tokens_range_params,
    decode_type_hierarchy_item,
    decode_watched_file_events,
    decode_workspace_diagnostic_params,
    decode_workspace_symbol_query,
    default_semantic_tokens_legend,
    encode_call_hierarchy_incoming_calls,
    encode_call_hierarchy_items,
    encode_call_hierarchy_outgoing_calls,
    encode_code_actions,
    encode_code_lens,
    encode_code_lens_refresh_request,
    encode_code_lenses,
    encode_completion_item,
    encode_completion_items,
    encode_completion_list,
    encode_definition,
    encode_diagnostic_refresh_request,
    encode_diagnostic_server_cancellation,
    encode_document_diagnostic_full,
    encode_document_diagnostic_unchanged,
    encode_document_highlights,
    encode_document_links,
    encode_document_symbols,
    encode_folding_ranges,
    encode_hover,
    encode_initialize_result,
    encode_inlay_hint,
    encode_inlay_hint_refresh_request,
    encode_inlay_hints,
    encode_linked_editing_ranges,
    encode_prepare_rename,
    encode_progress_begin,
    encode_progress_end,
    encode_progress_report,
    encode_publish_diagnostics,
    encode_references,
    encode_register_watched_files_multi_request,
    encode_register_watched_files_request,
    encode_response_error,
    encode_response_result,
    encode_selection_ranges,
    encode_semantic_tokens,
    encode_semantic_tokens_delta,
    encode_semantic_tokens_refresh_request,
    encode_signature_help,
    encode_text_edits,
    encode_type_hierarchy_items,
    encode_unregister_capability_request,
    encode_virtual_document,
    encode_work_done_progress_create,
    encode_workspace_diagnostic_report,
    encode_workspace_edit,
    encode_workspace_symbols,
    fs_path_to_uri,
    is_file_uri,
    is_mojoc_uri,
    make_mojoc_uri,
    parse_mojoc_uri,
    percent_decode,
    percent_encode_path,
    uri_to_fs_path,
)
from mo_v4.lsp.transport import (
    AsyncFrameReader,
    AsyncFrameWriter,
    LspFrameDecoder,
    LspMessageChannel,
    MemoryTransport,
    TransportReadResult,
    TransportStatus,
    encode_lsp_frame,
    find_header_end_simd,
    parse_header_block,
)
from perno import (
    AsyncPipe,
    FiberIo,
    IoError,
    IoGroup,
    run as perno_run,
    sim_run,
)
from perno.bytes import find_crlf_crlf
from perno.io import MemStream
from perno.proactor import DefaultProactor, SimProactor


def _rng(sl: Int, sc: Int, el: Int, ec: Int) -> LspRange:
    return LspRange(
        LspPosition(UInt32(sl), UInt32(sc)),
        LspPosition(UInt32(el), UInt32(ec)),
    )


def test_json_round_trip_and_unicode() raises:
    var src = String(
        '{"n":null,"t":true,"f":false,'
        '"imin":-9223372036854775808,"imax":9223372036854775807,'
        '"big":99999999999999999999999999,"flt":-12.5e+2,'
        '"s":"hi\\n\\t\\"\\\\/\\b\\f\\r\\u0041\\uD83D\\uDE00",'
        '"lone_hi":"\\uD83D","lone_lo":"\\uDE00",'
        '"arr":[1,2,{"nested":"ok"}]}'
    )
    var parsed = JsonDoc.parse(src)
    assert_true(parsed.ok, parsed.error_message)
    ref doc = parsed.doc
    var r = doc.root
    assert_true(doc.is_null(doc.obj_get(r, "n").value()))
    assert_equal(doc.obj_get_bool(r, "t").value(), True)
    assert_equal(doc.obj_get_bool(r, "f").value(), False)
    var imin: Int64 = Int64(-9223372036854775807) - Int64(1)
    assert_equal(doc.obj_get_int(r, "imin").value(), imin)
    assert_equal(doc.obj_get_int(r, "imax").value(), Int64(9223372036854775807))
    assert_equal(
        doc.as_number_raw(doc.obj_get(r, "big").value()).value(),
        String("99999999999999999999999999"),
    )
    assert_equal(
        doc.as_number_raw(doc.obj_get(r, "flt").value()).value(),
        String("-12.5e+2"),
    )
    assert_equal(
        doc.obj_get_string(r, "s").value(),
        String('hi\n\t"\\/\x08\x0c\rA😀'),
    )
    var fffd_bytes = List[UInt8]()
    fffd_bytes.append(UInt8(0xEF))
    fffd_bytes.append(UInt8(0xBF))
    fffd_bytes.append(UInt8(0xBD))
    var fffd = String(StringSpan(unsafe_from_utf8=ImmSpan(fffd_bytes)))
    assert_equal(doc.obj_get_string(r, "lone_hi").value(), fffd)
    assert_equal(doc.obj_get_string(r, "lone_lo").value(), fffd)

    var out = doc.to_json()
    var reparsed = JsonDoc.parse(out)
    assert_true(reparsed.ok, reparsed.error_message)
    assert_equal(
        reparsed.doc.obj_get_int(reparsed.doc.root, "imin").value(), imin
    )
    assert_equal(
        reparsed.doc.obj_get_string(reparsed.doc.root, "s").value(),
        doc.obj_get_string(r, "s").value(),
    )

    # Lossy UTF-8 conversion without any try/except: pass.
    var bad = List[UInt8]()
    bad.append(UInt8(0x61))
    bad.append(UInt8(0xFF))
    bad.append(UInt8(0xC0))
    bad.append(UInt8(0x80))
    bad.append(UInt8(0x62))
    var cleaned = bytes_to_lossy_utf8(ImmSpan(bad))
    assert_equal(cleaned, String("a", fffd, fffd, fffd, "b"))


def test_json_malformed_inputs() raises:
    var cases = List[String]()
    cases.append(String(""))
    cases.append(String("   \t\n "))
    cases.append(String("[1,2,]"))
    cases.append(String('{"a":1,}'))
    cases.append(String("01"))
    cases.append(String("-01"))
    cases.append(String("+1"))
    cases.append(String("1."))
    cases.append(String("1e"))
    cases.append(String("1e+"))
    cases.append(String("true false"))
    cases.append(String('"\x01"'))
    cases.append(String('"\\x"'))
    cases.append(String('"\\u12"'))
    cases.append(String('"\\u123g"'))
    cases.append(String('"unterminated'))
    cases.append(String("[1, 2"))
    cases.append(String('{"k":'))
    cases.append(String("tru"))
    cases.append(String("fals"))
    cases.append(String("nul"))

    for i in range(len(cases)):
        var res = JsonDoc.parse(cases[i])
        assert_false(res.ok, String("expected parse failure for: ", cases[i]))

    # Nesting depth limit (MAX_JSON_DEPTH = 128).
    var deep = List[UInt8](capacity=300)
    for _ in range(140):
        deep.append(UInt8(ord("[")))
    for _ in range(140):
        deep.append(UInt8(ord("]")))
    var deep_res = JsonDoc.parse_bytes(ImmSpan(deep))
    assert_false(deep_res.ok, "depth > 128 must fail cleanly")


def test_json_large_payload_and_writer() raises:
    var w = JsonWriter(capacity=4096)
    w.write_raw_lit('{"text":')
    var big = List[UInt8](capacity=200000)
    var line = StaticString("def foo(x: Int) -> Int: return x + 1\n").as_bytes()
    for _ in range(4000):
        big.extend(line)
    var big_str = bytes_to_lossy_utf8(ImmSpan(big))
    w.write_str(big_str)
    w.write_key("tokens")
    w.write_raw_lit("[")
    for i in range(5000):
        if i > 0:
            w.write_raw_lit(",")
        w.write_uint(UInt32(i))
    w.write_raw_lit("]")
    w.write_key("min_i64")
    var min_i64: Int64 = Int64(-9223372036854775807) - Int64(1)
    w.write_int(min_i64)
    w.write_key("ok")
    w.write_bool(True)
    w.write_key("empty")
    w.write_null()
    w.write_raw_lit("}")
    var payload = w^.take()
    assert_true(payload.byte_length() > 160000)

    var parsed = JsonDoc.parse(payload)
    assert_true(parsed.ok, parsed.error_message)
    var tok_arr = parsed.doc.obj_get_array(parsed.doc.root, "tokens").value()
    assert_equal(parsed.doc.arr_len(tok_arr), 5000)
    assert_equal(
        parsed.doc.as_int(parsed.doc.arr_get(tok_arr, 4999)).value(),
        Int64(4999),
    )
    assert_equal(
        parsed.doc.obj_get_int(parsed.doc.root, "min_i64").value(), min_i64
    )
    assert_equal(
        parsed.doc.obj_get_string(parsed.doc.root, "text")
        .value()
        .byte_length(),
        big_str.byte_length(),
    )

    var round = parsed.doc.to_bytes()
    assert_true(len(round) > 160000)


def test_simd_framing_splits_bursts_errors_and_eof() raises:
    var p1 = String('{"jsonrpc":"2.0","id":1,"method":"ping"}')
    var p2 = String('{"jsonrpc":"2.0","id":2,"method":"echo","params":"😀"}')
    var f1 = encode_lsp_frame(p1)
    var f2 = encode_lsp_frame(p2)

    # Confirm SIMD find_crlf_crlf agrees with find_header_end_simd.
    var raw_f1 = f1.as_bytes()
    var cpos = find_crlf_crlf(raw_f1)
    assert_true(cpos > 0)
    var hpos = find_header_end_simd(raw_f1)
    assert_equal(hpos[0], cpos)
    assert_equal(hpos[1], cpos + 4)

    # 1-byte drip split across header, \r\n\r\n, UTF-8 emoji, and multi-message burst.
    var combined = String(f1, f2)
    var cbs = combined.as_bytes()
    var dec = LspFrameDecoder()
    var got = List[String]()
    for i in range(len(cbs)):
        dec.push_bytes(cbs[i : i + 1])
        while case .some(msg) = dec.try_pop_frame():
            assert_equal(msg.status, TransportStatus.ok, msg.error_message)
            got.append(msg.payload.copy())
    assert_equal(len(got), 2)
    assert_equal(got[0], p1)
    assert_equal(got[1], p2)
    dec.mark_eof()
    var eof_opt = dec.try_pop_frame()
    var eof_res = eof_opt.take()
    assert_equal(eof_res.status, TransportStatus.eof)

    # Extra Content-Type header + case-insensitive Content-Length + LF-only separator.
    var body = String('{"ok":true}')
    var hdr_msg = String(
        (
            "Content-Type: application/vscode-jsonrpc; charset=utf-8\n"
            "content-length: \t"
        ),
        body.byte_length(),
        " \n\n",
        body,
    )
    var mt = MemoryTransport()
    mt.feed_str(hdr_msg)
    var mr = mt.read_message()
    assert_equal(mr.status, TransportStatus.ok, mr.error_message)
    assert_equal(mr.payload, body)

    # Malformed header checks.
    assert_true(parse_header_block(String("NoColonLine").as_bytes())[0] < 0)
    assert_true(parse_header_block(String("Content-Type: x").as_bytes())[0] < 0)
    assert_true(
        parse_header_block(String("Content-Length: abc").as_bytes())[0] < 0
    )
    assert_true(
        parse_header_block(String("Content-Length: -5").as_bytes())[0] < 0
    )
    assert_true(
        parse_header_block(
            String("Content-Length: 5\r\nContent-Length: 6").as_bytes()
        )[0]
        < 0
    )
    assert_true(
        parse_header_block(String("Content-Length: 999").as_bytes(), 100)[0] < 0
    )

    # Truncated header & body before EOF.
    var d_hdr = LspFrameDecoder()
    d_hdr.push_str("Content-Length: 10\r\n")
    d_hdr.mark_eof()
    assert_equal(d_hdr.try_pop_frame().value().status, TransportStatus.error)

    var d_body = LspFrameDecoder()
    d_body.push_str("Content-Length: 10\r\n\r\n{}")
    d_body.mark_eof()
    assert_equal(d_body.try_pop_frame().value().status, TransportStatus.error)


def _sim_framing_and_channel_entry(mut io: FiberIo[SimProactor]) raises -> Int:
    var p1 = String('{"jsonrpc":"2.0","id":1,"method":"initialize"}')
    var p2 = String('{"jsonrpc":"2.0","id":2,"method":"shutdown"}')
    var burst = String(encode_lsp_frame(p1), encode_lsp_frame(p2))

    # Forced short reads (3 bytes) and short writes (5 bytes) over MemStream.
    var rstream = MemStream(burst, max_read=3)
    var reader = AsyncFrameReader(rstream^)
    var wstream = MemStream(String(""), max_write=5)
    var writer = AsyncFrameWriter(wstream^)

    var ch = LspMessageChannel(capacity=2)
    var ch_ptr = Pointer(to=ch).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var r_ptr = Pointer(to=reader).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var w_ptr = Pointer(to=writer).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _producer(
        mut fio: FiberIo[SimProactor],
        var args: Tuple[
            MutPointer[AsyncFrameReader[MemStream], MutUnsafeUntrackedOrigin],
            MutPointer[LspMessageChannel, MutUnsafeUntrackedOrigin],
        ],
    ) raises:
        args[0][].pump_to_channel(fio, args[1][])

    def _consumer(
        mut fio: FiberIo[SimProactor],
        var args: Tuple[
            MutPointer[AsyncFrameWriter[MemStream], MutUnsafeUntrackedOrigin],
            MutPointer[LspMessageChannel, MutUnsafeUntrackedOrigin],
        ],
    ) raises:
        args[0][].drain_from_channel(fio, args[1][])

    var grp = IoGroup[FiberIo[SimProactor]]()
    grp.spawn(io, (r_ptr, ch_ptr), _producer)
    grp.spawn(io, (w_ptr, ch_ptr), _consumer)
    grp^.wait_all(io)

    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ch_ptr)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](r_ptr)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](w_ptr)

    var out_s = writer^.into_inner()
    var got_bytes = out_s.output_span()
    var verify_dec = LspFrameDecoder()
    verify_dec.push_bytes(got_bytes)
    verify_dec.mark_eof()
    var m1_opt = verify_dec.try_pop_frame()
    var m1 = m1_opt.take()
    var m2_opt = verify_dec.try_pop_frame()
    var m2 = m2_opt.take()
    var m3_opt = verify_dec.try_pop_frame()
    var m3 = m3_opt.take()
    assert_equal(m1.status, TransportStatus.ok)
    assert_equal(m1.payload, p1)
    assert_equal(m2.status, TransportStatus.ok)
    assert_equal(m2.payload, p2)
    assert_equal(m3.status, TransportStatus.eof)
    _ = reader^
    _ = ch
    return 2


def test_sim_proactor_framing_and_channel() raises:
    var res = sim_run(_sim_framing_and_channel_entry, seed=UInt64(0x12345678))
    assert_true(res.zero_leaks, "SimProactor reported leaks")
    assert_equal(res.open_fds, 0, "SimProactor left open FDs")
    assert_equal(res.value, 2)


def _real_pipe_iouring_entry(mut io: FiberIo[DefaultProactor]) raises -> Int:
    var r_pipe: AsyncPipe
    var w_pipe: AsyncPipe
    (r_pipe, w_pipe) = AsyncPipe.pair(io)
    var reader = AsyncFrameReader(r_pipe^)
    var writer = AsyncFrameWriter(w_pipe^)

    var small = String('{"jsonrpc":"2.0","id":1,"method":"ping"}')
    var big_body = List[UInt8](capacity=132000)
    big_body.extend(StaticString('{"big":"').as_bytes())
    for _ in range(131072):
        big_body.append(UInt8(ord("x")))
    big_body.extend(StaticString('"}').as_bytes())
    var big = bytes_to_lossy_utf8(ImmSpan(big_body))

    var w_ptr = Pointer(to=writer).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var r_ptr = Pointer(to=reader).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var s_ptr = (
        Pointer(to=small)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )
    var b_ptr = (
        Pointer(to=big)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )

    var got_count = 0
    var gc_ptr = Pointer(to=got_count).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _pipe_writer(
        mut fio: FiberIo[DefaultProactor],
        var args: Tuple[
            MutPointer[AsyncFrameWriter[AsyncPipe], MutUnsafeUntrackedOrigin],
            ImmPointer[String, ImmUnsafeUntrackedOrigin],
            ImmPointer[String, ImmUnsafeUntrackedOrigin],
        ],
    ) raises:
        args[0][].write_message(fio, args[1][])
        args[0][].write_message(fio, args[2][])
        args[0][].stream.close(fio)

    def _pipe_reader(
        mut fio: FiberIo[DefaultProactor],
        var args: Tuple[
            MutPointer[AsyncFrameReader[AsyncPipe], MutUnsafeUntrackedOrigin],
            ImmPointer[String, ImmUnsafeUntrackedOrigin],
            ImmPointer[String, ImmUnsafeUntrackedOrigin],
            MutPointer[Int, MutUnsafeUntrackedOrigin],
        ],
    ) raises:
        var m1 = args[0][].read_message(fio)
        assert_equal(m1.status, TransportStatus.ok, m1.error_message)
        assert_equal(m1.payload, args[1][])
        args[3][] += 1
        var m2 = args[0][].read_message(fio)
        assert_equal(m2.status, TransportStatus.ok, m2.error_message)
        assert_equal(m2.payload.byte_length(), args[2][].byte_length())
        assert_equal(m2.payload, args[2][])
        args[3][] += 1
        var m3 = args[0][].read_message(fio)
        assert_equal(m3.status, TransportStatus.eof, m3.error_message)
        args[0][].stream.close(fio)

    var grp = IoGroup[FiberIo[DefaultProactor]]()
    grp.spawn(io, (w_ptr, s_ptr, b_ptr), _pipe_writer)
    grp.spawn(io, (r_ptr, s_ptr, b_ptr, gc_ptr), _pipe_reader)
    grp^.wait_all(io)

    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](w_ptr)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](r_ptr)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](s_ptr)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](b_ptr)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](gc_ptr)
    _ = reader^
    _ = writer^
    _ = small
    _ = big
    return got_count


def test_linux_iouring_async_pipe() raises:
    var count = perno_run(_real_pipe_iouring_entry)
    assert_equal(count, 2)


def test_utf16_incremental_edits() raises:
    # Emoji 😀 is 4 UTF-8 bytes and 2 UTF-16 code units; é is 2 bytes and 1 unit.
    var src = String("a😀b\r\ncafé world\n")
    var edits = List[TextDocumentContentChange]()
    # Replace "b" at line 0, UTF-16 col 3..4 (a=0, 😀=1..3, b=3..4).
    edits.append(TextDocumentContentChange(_rng(0, 3, 0, 4), String("B!")))
    # Replace "é" at line 1, UTF-16 col 3..4 with "e".
    edits.append(TextDocumentContentChange(_rng(1, 3, 1, 4), String("e")))
    # Out-of-bounds append clamps safely to EOF.
    edits.append(TextDocumentContentChange(_rng(99, 99, 100, 100), String("Z")))
    var updated = apply_content_changes(src, edits)
    assert_equal(updated, String("a😀B!\r\ncafe world\nZ"))

    # Full-doc replacement overrides prior text.
    var full = List[TextDocumentContentChange]()
    full.append(TextDocumentContentChange(None, String("fn main(): pass\n")))
    assert_equal(
        apply_content_changes(updated, full), String("fn main(): pass\n")
    )


def test_rfc3986_uris() raises:
    var p = String("/tmp/hello world/a#b?c%d/café.mojo")
    var uri = fs_path_to_uri(p)
    assert_true(is_file_uri(uri))
    assert_false(is_mojoc_uri(uri))
    assert_equal(
        uri,
        String("file:///tmp/hello%20world/a%23b%3Fc%25d/caf%C3%A9.mojo"),
    )
    assert_equal(uri_to_fs_path(uri).value(), p)
    assert_equal(
        uri_to_fs_path(String("file://localhost/tmp/x%20y.mojo")).value(),
        String("/tmp/x y.mojo"),
    )
    # Invalid percent escapes survive safely.
    assert_equal(percent_decode(String("a%ZZb%2")), String("a%ZZb%2"))
    # Unreserved RFC 3986 chars stay unencoded.
    assert_equal(
        percent_encode_path(String("/a-b_c.d~e:f")), String("/a-b_c.d~e:f")
    )

    # mojoc:// round-trip.
    var muri = make_mojoc_uri(
        String("stdlib.mojoc"), String("collections/list"), String("List")
    )
    assert_true(is_mojoc_uri(muri))
    assert_false(is_file_uri(muri))
    assert_false(Bool(uri_to_fs_path(muri)))
    var mp = parse_mojoc_uri(muri).value()
    assert_equal(mp[0], String("stdlib.mojoc"))
    assert_equal(mp[1], String("collections/list"))
    assert_equal(mp[2], String("List"))


def test_lsp317_protocol_codecs() raises:
    assert_equal(REQUEST_CANCELLED, Int64(-32800))
    assert_equal(ERR_REQUEST_CANCELLED, Int64(-32800))
    assert_equal(CONTENT_MODIFIED, Int64(-32801))
    assert_equal(ERR_CONTENT_MODIFIED, Int64(-32801))
    assert_equal(ERR_SERVER_CANCELLED, Int64(-32802))

    # Initialize result advertises LSP 3.17 capabilities.
    var init_json = encode_initialize_result(
        String("mo-lsp"), String("0.4.0"), default_semantic_tokens_legend()
    )
    var init_doc = JsonDoc.parse(init_json)
    assert_true(init_doc.ok, init_doc.error_message)
    var caps = init_doc.doc.obj_get_object(
        init_doc.doc.root, "capabilities"
    ).value()
    assert_equal(
        init_doc.doc.obj_get_string(caps, "positionEncoding").value(),
        String("utf-16"),
    )
    assert_true(Bool(init_doc.doc.obj_get_object(caps, "diagnosticProvider")))
    var stp = init_doc.doc.obj_get_object(
        caps, "semanticTokensProvider"
    ).value()
    assert_true(init_doc.doc.obj_get_bool(stp, "range").value())
    var full_cap = init_doc.doc.obj_get_object(stp, "full").value()
    assert_true(init_doc.doc.obj_get_bool(full_cap, "delta").value())

    # Decode initialize caps + roots.
    var req_init = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":"req-1","method":"initialize","params":{'
            '"rootUri":"file:///ws%20dir",'
            '"capabilities":{"textDocument":{"diagnostic":{},"semanticTokens":{"requests":{"full":{"delta":true}}}},'
            '"window":{"workDoneProgress":true},"workspace":{"didChangeWatchedFiles":{"dynamicRegistration":true}}}}}'
        )
    )
    assert_equal(req_init.kind, RpcMessageKind.request)
    assert_equal(req_init.id.to_key(), String("s:req-1"))
    var cc = decode_initialize_client_caps(req_init.doc, req_init.params_node)
    assert_true(cc.pull_diagnostics)
    assert_true(cc.work_done_progress)
    assert_true(cc.dynamic_watched_files)
    assert_true(cc.semantic_tokens_delta)
    var roots = decode_initialize_roots(req_init.doc, req_init.params_node)
    assert_equal(len(roots), 1)
    assert_equal(roots[0], String("/ws dir"))

    # Pull diagnostics: full + unchanged + workspace/diagnostic + server cancel.
    var notes = List[LspDiagnosticNote]()
    notes.append(
        LspDiagnosticNote(
            String("/tmp/a.mojo"), _rng(0, 0, 0, 3), String("here")
        )
    )
    var diags = List[LspDiagnostic]()
    diags.append(
        LspDiagnostic(
            String("/tmp/a.mojo"),
            _rng(1, 0, 1, 5),
            Severity.ERROR,
            String("E001"),
            String("bad token"),
            notes,
        )
    )
    var d_res = LspDiagnosticsResult(String("/tmp/a.mojo"), diags, UInt64(42))
    var full_diag_json = encode_document_diagnostic_full(
        d_res.result_id, d_res.diagnostics
    )
    var fd_parsed = JsonDoc.parse(full_diag_json)
    assert_true(fd_parsed.ok)
    assert_equal(
        fd_parsed.doc.obj_get_string(fd_parsed.doc.root, "kind").value(),
        String("full"),
    )
    assert_equal(
        fd_parsed.doc.obj_get_string(fd_parsed.doc.root, "resultId").value(),
        String("42"),
    )
    var unch_json = encode_document_diagnostic_unchanged(String("42"))
    var ud_parsed = JsonDoc.parse(unch_json)
    assert_true(ud_parsed.ok)
    assert_equal(
        ud_parsed.doc.obj_get_string(ud_parsed.doc.root, "kind").value(),
        String("unchanged"),
    )

    var ws_reports = List[WorkspaceDocumentDiagnosticReport]()
    ws_reports.append(
        WorkspaceDocumentDiagnosticReport(
            String("file:///a.mojo"),
            Optional(Int64(1)),
            String("42"),
            False,
            diags.copy(),
        )
    )
    ws_reports.append(
        WorkspaceDocumentDiagnosticReport(
            String("file:///b.mojo"),
            Optional(Int64(3)),
            String("99"),
            True,
            List[LspDiagnostic](),
        )
    )
    var ws_json = encode_workspace_diagnostic_report(ws_reports)
    assert_true(JsonDoc.parse(ws_json).ok)

    var err_cancel = encode_response_error(
        JsonRpcId.from_int(7), REQUEST_CANCELLED, String("cancelled")
    )
    var ec_doc = JsonDoc.parse(err_cancel)
    assert_true(ec_doc.ok)
    var ec_obj = ec_doc.doc.obj_get_object(ec_doc.doc.root, "error").value()
    assert_equal(ec_doc.doc.obj_get_int(ec_obj, "code").value(), Int64(-32800))

    var err_mod = encode_response_error(
        JsonRpcId.from_int(8), CONTENT_MODIFIED, String("modified")
    )
    var em_doc = JsonDoc.parse(err_mod)
    assert_true(em_doc.ok)
    var em_obj = em_doc.doc.obj_get_object(em_doc.doc.root, "error").value()
    assert_equal(em_doc.doc.obj_get_int(em_obj, "code").value(), Int64(-32801))

    assert_true(
        JsonDoc.parse(
            encode_diagnostic_server_cancellation(JsonRpcId.from_int(9))
        ).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_diagnostic_refresh_request(JsonRpcId.from_int(10))
        ).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_publish_diagnostics(
                String("file:///a.mojo"), diags, Optional(Int64(2))
            )
        ).ok
    )

    # Semantic tokens full + delta round-trip check.
    var prev_tok = List[UInt32]()
    prev_tok.append(UInt32(0))
    prev_tok.append(UInt32(0))
    prev_tok.append(UInt32(3))
    prev_tok.append(SEM_TOK_KEYWORD)
    prev_tok.append(UInt32(0))
    prev_tok.append(UInt32(0))
    prev_tok.append(UInt32(4))
    prev_tok.append(UInt32(4))
    prev_tok.append(SEM_TOK_FUNCTION)
    prev_tok.append(SEM_MOD_DECLARATION)

    var curr_tok = prev_tok.copy()
    curr_tok[7] = UInt32(5)
    curr_tok.append(UInt32(1))
    curr_tok.append(UInt32(0))
    curr_tok.append(UInt32(2))
    curr_tok.append(SEM_TOK_KEYWORD)
    curr_tok.append(UInt32(0))

    var delta = compute_semantic_tokens_delta(prev_tok, curr_tok, String("v2"))
    var djson = encode_semantic_tokens_delta(delta)
    var dp = JsonDoc.parse(djson)
    assert_true(dp.ok, dp.error_message)
    assert_equal(
        dp.doc.obj_get_string(dp.doc.root, "resultId").value(), String("v2")
    )
    var edits_arr = dp.doc.obj_get_array(dp.doc.root, "edits").value()
    assert_equal(dp.doc.arr_len(edits_arr), 1)
    assert_equal(delta.edits[0].start, UInt32(7))
    assert_equal(delta.edits[0].delete_count, UInt32(3))
    assert_equal(len(delta.edits[0].data), 8)
    assert_true(
        JsonDoc.parse(
            encode_semantic_tokens(
                SemanticTokens(Optional(String("v1")), prev_tok.copy())
            )
        ).ok
    )

    # Document symbols (hierarchical) + workspace symbols.
    var tree = DocumentSymbolTree()
    var sidx = tree.add_symbol(
        String("Foo"), LSP_SYM_STRUCT, _rng(0, 0, 5, 0), _rng(0, 7, 0, 10)
    )
    _ = tree.add_symbol(
        String("bar"),
        LSP_SYM_METHOD,
        _rng(1, 4, 2, 0),
        _rng(1, 8, 1, 11),
        String("fn bar()"),
        False,
        sidx,
    )
    var sym_json = encode_document_symbols(tree)
    var sym_doc = JsonDoc.parse(sym_json)
    assert_true(sym_doc.ok)
    var s0 = sym_doc.doc.arr_get(sym_doc.doc.root, 0)
    assert_equal(
        sym_doc.doc.arr_len(sym_doc.doc.obj_get_array(s0, "children").value()),
        1,
    )

    var wsyms = List[LspWorkspaceSymbol]()
    wsyms.append(
        LspWorkspaceSymbol(
            String("foo"),
            LSP_SYM_FUNCTION,
            LspLocation(String("/tmp/a.mojo"), _rng(0, 0, 0, 3)),
            String("mod"),
        )
    )
    assert_true(JsonDoc.parse(encode_workspace_symbols(wsyms)).ok)

    # Remaining LSP 3.17 encoders smoke-checked through strict JSON parser.
    var hints = List[LspInlayHint]()
    hints.append(
        LspInlayHint(
            LspPosition(UInt32(0), UInt32(5)),
            String(": Int"),
            LSP_INLAY_TYPE,
            False,
            False,
            Optional(String("inferred")),
        )
    )
    hints.append(
        LspInlayHint(
            LspPosition(UInt32(1), UInt32(4)),
            String("x:"),
            LSP_INLAY_PARAMETER,
            False,
            True,
            None,
        )
    )
    assert_true(JsonDoc.parse(encode_inlay_hints(hints)).ok)

    var hls = List[LspDocumentHighlight]()
    hls.append(LspDocumentHighlight(_rng(0, 0, 0, 3), LSP_HIGHLIGHT_WRITE))
    hls.append(LspDocumentHighlight(_rng(2, 4, 2, 7), LSP_HIGHLIGHT_READ))
    assert_true(JsonDoc.parse(encode_document_highlights(hls)).ok)

    var folds = List[LspFoldingRange]()
    folds.append(
        LspFoldingRange(UInt32(0), UInt32(3), None, None, String("imports"))
    )
    assert_true(JsonDoc.parse(encode_folding_ranges(folds)).ok)

    var sel_chains = List[List[LspRange]]()
    var chain = List[LspRange]()
    chain.append(_rng(1, 4, 1, 7))
    chain.append(_rng(1, 0, 1, 12))
    chain.append(_rng(0, 0, 5, 0))
    sel_chains.append(chain^)
    var sel_json = encode_selection_ranges(sel_chains)
    assert_true(JsonDoc.parse(sel_json).ok)

    var wedit = LspWorkspaceEdit()
    wedit.add_edit(
        String("file:///a.mojo"), LspTextEdit(_rng(0, 0, 0, 3), String("baz"))
    )
    assert_true(JsonDoc.parse(encode_workspace_edit(wedit)).ok)
    assert_true(
        JsonDoc.parse(
            encode_prepare_rename(
                LspPrepareRenameResult(_rng(0, 0, 0, 3), String("foo"))
            )
        ).ok
    )
    var actions = List[LspCodeAction]()
    actions.append(
        LspCodeAction(
            String("Rename"), String("quickfix"), True, Optional(wedit^)
        )
    )
    assert_true(JsonDoc.parse(encode_code_actions(actions)).ok)

    var citem = LspCompletionItem(
        label=String("Int"),
        kind=LspCompletionKind.struct_type,
        detail=String("struct Int"),
        insert_text=String("Int"),
        docstring=Optional(String("Signed integer")),
        sort_priority=UInt8(1),
        filter_text=String("Int"),
        data_json=String('{"id":42}'),
    )
    var citems = List[LspCompletionItem]()
    citems.append(citem.copy())
    assert_true(JsonDoc.parse(encode_completion_item(citem)).ok)
    assert_true(JsonDoc.parse(encode_completion_items(citems)).ok)
    assert_true(
        JsonDoc.parse(
            encode_completion_list(LspCompletionList(False, citems^))
        ).ok
    )

    var sigs = List[LspSignatureInfo]()
    var params = List[LspParamInfo]()
    params.append(LspParamInfo(String("x: Int"), String("Int"), False))
    sigs.append(
        LspSignatureInfo(String("fn f(x: Int)"), None, params^, DeclId.INVALID)
    )
    assert_true(
        JsonDoc.parse(encode_signature_help(LspSignatureHelp(sigs^, 0, 0))).ok
    )

    var hov = LspHover(
        String("fn f()"),
        None,
        None,
        String("```mojo\nfn f()\n```"),
        Optional(_rng(0, 0, 0, 1)),
        DeclId.INVALID,
    )
    assert_true(JsonDoc.parse(encode_hover(hov)).ok)
    assert_true(
        JsonDoc.parse(
            encode_definition(
                LspDefinitionTarget(
                    None,
                    Optional(String("mojoc://stdlib/core/int/Int.mojo")),
                    None,
                    True,
                    DeclId.INVALID,
                )
            )
        ).ok
    )
    var refs = List[LspLocation]()
    refs.append(LspLocation(String("/tmp/a.mojo"), _rng(0, 0, 0, 3)))
    assert_true(JsonDoc.parse(encode_references(refs)).ok)

    # Lifecycle / dynamic registration / progress / response helpers.
    assert_true(
        JsonDoc.parse(
            encode_register_watched_files_request(JsonRpcId.from_int(11))
        ).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_unregister_capability_request(
                JsonRpcId.from_int(12),
                String("mo-lsp-watch-mojo"),
                String("workspace/didChangeWatchedFiles"),
            )
        ).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_work_done_progress_create(
                JsonRpcId.from_int(13), String("tok-1")
            )
        ).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_progress_begin(
                String("tok-1"),
                String("Indexing"),
                True,
                String("start"),
                Optional(UInt32(0)),
            )
        ).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_progress_report(
                String("tok-1"),
                String("half"),
                Optional(True),
                Optional(UInt32(50)),
            )
        ).ok
    )
    assert_true(
        JsonDoc.parse(encode_progress_end(String("tok-1"), String("done"))).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_virtual_document(
                String("mojoc://stdlib/Int.mojo"), String("struct Int:")
            )
        ).ok
    )
    assert_true(
        JsonDoc.parse(
            encode_response_result(JsonRpcId.from_int(14), String("null"))
        ).ok
    )

    # Decoder checks for all new LSP 3.17 methods.
    var m_open = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///a.mojo","languageId":"mojo","version":1,"text":"x"}}}'
        )
    )
    assert_equal(
        decode_did_open_params(m_open.doc, m_open.params_node).value().uri,
        String("file:///a.mojo"),
    )

    var m_chg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///a.mojo","version":2},"contentChanges":[{"text":"y"}]}}'
        )
    )
    assert_equal(
        len(
            decode_did_change_params(m_chg.doc, m_chg.params_node)
            .value()
            .changes
        ),
        1,
    )

    var m_save = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didSave","params":{"textDocument":{"uri":"file:///a.mojo"},"text":"z"}}'
        )
    )
    assert_equal(
        decode_did_save_params(m_save.doc, m_save.params_node)
        .value()
        .text.value(),
        String("z"),
    )

    var m_close = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file:///a.mojo"}}}'
        )
    )
    assert_equal(
        decode_did_close_uri(m_close.doc, m_close.params_node).value(),
        String("file:///a.mojo"),
    )

    var m_cfg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeConfiguration","params":{"settings":{"maxErrors":10}}}'
        )
    )
    assert_true(
        decode_did_change_configuration(m_cfg.doc, m_cfg.params_node) >= 0
    )

    var m_watch = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWatchedFiles","params":{"changes":[{"uri":"file:///a.mojo","type":2}]}}'
        )
    )
    var wevs = decode_watched_file_events(m_watch.doc, m_watch.params_node)
    assert_equal(len(wevs), 1)
    assert_equal(wevs[0].change_type, LSP_WATCH_CHANGED)

    var m_cancel = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"$/cancelRequest","params":{"id":42}}'
        )
    )
    assert_equal(
        decode_cancel_id(m_cancel.doc, m_cancel.params_node).int_val, Int64(42)
    )

    var m_dd = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"textDocument/diagnostic","params":{"textDocument":{"uri":"file:///a.mojo"},"identifier":"mo-lsp","previousResultId":"42"}}'
        )
    )
    assert_equal(
        decode_document_diagnostic_params(m_dd.doc, m_dd.params_node)
        .value()
        .previous_result_id.value(),
        String("42"),
    )

    var m_wd = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"workspace/diagnostic","params":{"previousResultIds":[{"uri":"file:///a.mojo","value":"42"}],"workDoneToken":"w1"}}'
        )
    )
    var wdp = decode_workspace_diagnostic_params(m_wd.doc, m_wd.params_node)
    assert_equal(len(wdp.previous_result_ids), 1)
    assert_equal(wdp.work_done_token.value(), String("w1"))

    var m_std = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"textDocument/semanticTokens/full/delta","params":{"textDocument":{"uri":"file:///a.mojo"},"previousResultId":"v1"}}'
        )
    )
    assert_equal(
        decode_semantic_tokens_delta_params(m_std.doc, m_std.params_node)
        .value()
        .previous_result_id,
        String("v1"),
    )

    var m_str = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"textDocument/semanticTokens/range","params":{"textDocument":{"uri":"file:///a.mojo"},"range":{"start":{"line":0,"character":0},"end":{"line":1,"character":0}}}}'
        )
    )
    assert_true(
        Bool(decode_semantic_tokens_range_params(m_str.doc, m_str.params_node))
    )

    var m_ih = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":5,"method":"textDocument/inlayHint","params":{"textDocument":{"uri":"file:///a.mojo"},"range":{"start":{"line":0,"character":0},"end":{"line":1,"character":0}}}}'
        )
    )
    assert_true(Bool(decode_inlay_hint_params(m_ih.doc, m_ih.params_node)))

    var m_ren = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":6,"method":"textDocument/rename","params":{"textDocument":{"uri":"file:///a.mojo"},"position":{"line":0,"character":1},"newName":"bar"}}'
        )
    )
    assert_equal(
        decode_rename_params(m_ren.doc, m_ren.params_node).value().new_name,
        String("bar"),
    )

    var m_ws = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":7,"method":"workspace/symbol","params":{"query":"Foo"}}'
        )
    )
    assert_equal(
        decode_workspace_symbol_query(m_ws.doc, m_ws.params_node), String("Foo")
    )

    var m_ca = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":8,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"file:///a.mojo"},"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},"context":{"only":["quickfix"],"triggerKind":1}}}'
        )
    )
    assert_equal(
        len(
            decode_code_action_params(m_ca.doc, m_ca.params_node)
            .value()
            .only_kinds
        ),
        1,
    )

    var m_sr = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":9,"method":"textDocument/selectionRange","params":{"textDocument":{"uri":"file:///a.mojo"},"positions":[{"line":0,"character":1}]}}'
        )
    )
    assert_equal(
        len(
            decode_selection_range_params(m_sr.doc, m_sr.params_node).value()[1]
        ),
        1,
    )

    var m_ref = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":10,"method":"textDocument/references","params":{"textDocument":{"uri":"file:///a.mojo"},"position":{"line":0,"character":1},"context":{"includeDeclaration":false}}}'
        )
    )
    assert_false(
        decode_reference_params(m_ref.doc, m_ref.params_node)
        .value()
        .include_declaration
    )

    var m_cmp = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":11,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///a.mojo"},"position":{"line":0,"character":1},"context":{"triggerKind":2,"triggerCharacter":"."}}}'
        )
    )
    assert_equal(
        decode_completion_params(m_cmp.doc, m_cmp.params_node)
        .value()
        .trigger_character,
        String("."),
    )

    var m_res = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":12,"method":"completionItem/resolve","params":{"label":"Int","kind":22,"data":{"id":42}}}'
        )
    )
    var ritem_opt = decode_completion_item_resolve(m_res.doc, m_res.params_node)
    var ritem = ritem_opt.take()
    assert_equal(ritem.label, String("Int"))
    assert_equal(ritem.data_json, String('{"id":42}'))


def test_initialize_default_byte_order_unchanged() raises:
    var init_json = encode_initialize_result()
    var expected = String(
        '{"capabilities":{'
        '"codeActionProvider":true,'
        '"completionProvider":{"resolveProvider":true,"triggerCharacters":[".","("]},'
        '"definitionProvider":true,'
        '"diagnosticProvider":{"identifier":"mo-lsp","interFileDependencies":true,"workspaceDiagnostics":true},'
        '"documentHighlightProvider":true,'
        '"documentSymbolProvider":true,'
        '"foldingRangeProvider":true,'
        '"hoverProvider":true,'
        '"implementationProvider":true,'
        '"inlayHintProvider":true,'
        '"notebookDocumentSync":{"notebookSelector":[{"cells":[{"language":"mojo"}],"notebook":{"notebookType":"jupyter-notebook","scheme":"file"}}]},'
        '"positionEncoding":"utf-16",'
        '"referencesProvider":true,'
        '"renameProvider":{"prepareProvider":true},'
        '"selectionRangeProvider":true,'
        '"semanticTokensProvider":{"full":{"delta":true},"legend":{"tokenModifiers":["declaration","definition","readonly","static","deprecated","abstract","async","modification","documentation","defaultLibrary"],"tokenTypes":["namespace","type","class","enum","interface","struct","typeParameter","parameter","variable","property","enumMember","event","function","method","macro","keyword","modifier","comment","string","number","regexp","operator","decorator"]},"range":true},'
        '"signatureHelpProvider":{"triggerCharacters":["(",","]},'
        '"textDocumentSync":{"change":2,"openClose":true,"save":true}'
        '},"serverInfo":{"name":"mojo-lsp-server","version":"0.4.0"}}'
    )
    assert_equal(init_json, expected)
    # Exact key order between notebookDocumentSync and textDocumentSync (initialize-params.test)
    var nb_pos = init_json.find('"notebookDocumentSync":').value()
    var td_pos = init_json.find(
        '"textDocumentSync":{"change":2,"openClose":true,"save":true}'
    ).value()
    assert_true(nb_pos < td_pos)
    assert_false('"typeDefinitionProvider"' in init_json)
    assert_false('"workspaceSymbolProvider"' in init_json)


def test_notebook_codecs_and_translation() raises:
    # URI passthrough for notebook & virtual schemes
    var cell_uri = String(
        "vscode-notebook-cell:/tmp/demo.ipynb#W0sZmlsZQ%3D%3D"
    )
    assert_equal(fs_path_to_uri(cell_uri), cell_uri)
    assert_equal(
        fs_path_to_uri(String("test:///a.mojo")), String("test:///a.mojo")
    )
    assert_equal(fs_path_to_uri(String("untitled:nb1")), String("untitled:nb1"))
    assert_equal(
        fs_path_to_uri(String("mo-notebook://abc/demo.mojo")),
        String("mo-notebook://abc/demo.mojo"),
    )

    # Total decoders return None on empty {}
    var empty_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{}}'
        )
    )
    assert_false(
        Bool(decode_notebook_did_open(empty_msg.doc, empty_msg.params_node))
    )
    assert_false(
        Bool(decode_notebook_did_change(empty_msg.doc, empty_msg.params_node))
    )
    assert_false(
        Bool(decode_notebook_did_save(empty_msg.doc, empty_msg.params_node))
    )
    assert_false(
        Bool(decode_notebook_did_close(empty_msg.doc, empty_msg.params_node))
    )

    # Full didOpen + markdown cell + 2 Mojo cells + bijective translation
    var open_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"file:///tmp/demo.ipynb","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":1,"document":"vscode-notebook-cell:/tmp/demo.ipynb#md"},{"kind":2,"document":"vscode-notebook-cell:/tmp/demo.ipynb#c0"},{"kind":2,"document":"vscode-notebook-cell:/tmp/demo.ipynb#c1"}]},"cellTextDocuments":[{"uri":"vscode-notebook-cell:/tmp/demo.ipynb#md","languageId":"markdown","version":1,"text":"#'
            ' title"},{"uri":"vscode-notebook-cell:/tmp/demo.ipynb#c0","languageId":"mojo","version":1,"text":"def'
            " foo() -> Int:\\n    return"
            ' 1"},{"uri":"vscode-notebook-cell:/tmp/demo.ipynb#c1","languageId":"mojo","version":2,"text":"var'
            ' x = foo()"}]}}'
        )
    )
    var open_p = decode_notebook_did_open(open_msg.doc, open_msg.params_node)
    assert_true(Bool(open_p))
    var nb = OpenNotebook(open_p.value())
    assert_true(nb.virtual_uri.startswith("mo-notebook://"))
    assert_true("/.mo_nb_" in nb.virtual_fs_path)
    var vp_c0 = nb.cell_to_virtual_pos(
        String("vscode-notebook-cell:/tmp/demo.ipynb#c0"),
        LspPosition(UInt32(1), UInt32(4)),
    )
    assert_true(Bool(vp_c0))
    assert_equal(vp_c0.value().line, UInt32(1))
    assert_equal(vp_c0.value().col, UInt32(4))
    var vp_c1 = nb.cell_to_virtual_pos(
        String("vscode-notebook-cell:/tmp/demo.ipynb#c1"),
        LspPosition(UInt32(0), UInt32(8)),
    )
    assert_true(Bool(vp_c1))
    assert_equal(vp_c1.value().line, UInt32(2))
    assert_equal(vp_c1.value().col, UInt32(8))
    assert_false(
        Bool(
            nb.cell_to_virtual_pos(
                String("vscode-notebook-cell:/tmp/demo.ipynb#md"),
                LspPosition(UInt32(0), UInt32(0)),
            )
        )
    )
    var back_c1 = nb.virtual_pos_to_cell(vp_c1.value())
    assert_true(Bool(back_c1))
    assert_equal(
        back_c1.value()[0], String("vscode-notebook-cell:/tmp/demo.ipynb#c1")
    )
    assert_equal(back_c1.value()[1].line, UInt32(0))
    assert_equal(back_c1.value()[1].col, UInt32(8))

    var d_c1 = LspDiagnostic(
        nb.virtual_fs_path,
        LspRange(
            LspPosition(UInt32(2), UInt32(8)),
            LspPosition(UInt32(2), UInt32(11)),
        ),
        Severity.ERROR,
        String("E_TEST"),
        String("boom"),
    )
    var dlist = List[LspDiagnostic]()
    dlist.append(d_c1^)
    var parts = partition_diagnostics_by_cell(nb.cell_diag_slices(), dlist)
    assert_equal(len(parts), 2)
    assert_equal(len(parts[0][2]), 0)
    assert_equal(len(parts[1][2]), 1)
    assert_equal(parts[1][2][0].range.start.line, UInt32(0))
    assert_equal(parts[1][2][0].range.start.col, UInt32(8))

    # didChange (textContent + structure delete cell 0)
    var ch_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{"notebookDocument":{"uri":"file:///tmp/demo.ipynb","version":2},"change":{"cells":{"structure":{"array":{"start":1,"deleteCount":1,"cells":[]},"didClose":[{"uri":"vscode-notebook-cell:/tmp/demo.ipynb#c0"}]},"textContent":[{"document":{"uri":"vscode-notebook-cell:/tmp/demo.ipynb#c1","version":3},"changes":[{"text":"var'
            ' x = 42"}]}]}}}}'
        )
    )
    var ch_p = decode_notebook_did_change(ch_msg.doc, ch_msg.params_node)
    assert_true(Bool(ch_p))
    var removed = nb.apply_change(ch_p.value())
    assert_equal(len(removed), 1)
    assert_equal(removed[0], String("vscode-notebook-cell:/tmp/demo.ipynb#c0"))
    var vp_c1_after = nb.cell_to_virtual_pos(
        String("vscode-notebook-cell:/tmp/demo.ipynb#c1"),
        LspPosition(UInt32(0), UInt32(0)),
    )
    assert_equal(vp_c1_after.value().line, UInt32(0))

    var save_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didSave","params":{"notebookDocument":{"uri":"file:///tmp/demo.ipynb"}}}'
        )
    )
    assert_equal(
        decode_notebook_did_save(save_msg.doc, save_msg.params_node)
        .value()
        .notebook_uri,
        String("file:///tmp/demo.ipynb"),
    )
    var close_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didClose","params":{"notebookDocument":{"uri":"file:///tmp/demo.ipynb"},"cellTextDocuments":[{"uri":"vscode-notebook-cell:/tmp/demo.ipynb#c1"}]}}'
        )
    )
    var cl_p = decode_notebook_did_close(close_msg.doc, close_msg.params_node)
    assert_true(Bool(cl_p))
    assert_equal(len(cl_p.value().cell_uris), 1)

    # Mixed Python + Mojo notebookDocument/didOpen preserves languageId and excludes Python cell
    var mix_open_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didOpen","params":{"notebookDocument":{"uri":"file:///tmp/mix.ipynb","notebookType":"jupyter-notebook","version":1,"cells":[{"kind":2,"document":"vscode-notebook-cell:/tmp/mix.ipynb#py"},{"kind":2,"document":"vscode-notebook-cell:/tmp/mix.ipynb#c0"},{"kind":2,"document":"vscode-notebook-cell:/tmp/mix.ipynb#c1"}]},"cellTextDocuments":[{"uri":"vscode-notebook-cell:/tmp/mix.ipynb#py","languageId":"python","version":5,"text":"import'
            ' os\\nprint(1)"},{"uri":"vscode-notebook-cell:/tmp/mix.ipynb#c0","languageId":"mojo","version":3,"text":"var'
            ' s = \\"\\"\\"abc"},{"uri":"vscode-notebook-cell:/tmp/mix.ipynb#c1","languageId":"mojo","version":4,"text":"var'
            ' y = 1"}]}}'
        )
    )
    var mix_p = decode_notebook_did_open(
        mix_open_msg.doc, mix_open_msg.params_node
    )
    assert_true(Bool(mix_p))
    assert_equal(mix_p.value().cells[0].language_id, String("python"))
    assert_equal(mix_p.value().cells[1].language_id, String("mojo"))
    var mix_nb = OpenNotebook(mix_p.value())
    assert_false(mix_nb.cells[0].is_mojo_code)
    assert_equal(mix_nb.cells[0].language_id, String("python"))
    assert_true(mix_nb.cells[1].is_mojo_code)
    assert_true(mix_nb.cells[2].is_mojo_code)
    assert_false("import os" in mix_nb.virtual_source)
    assert_true("var y = 1" in mix_nb.virtual_source)

    # Cross-cell span starting on cell #c0's last line with start.col > 0 must NOT invert (end >= start)
    var xcell_rng = LspRange(
        LspPosition(UInt32(0), UInt32(8)),
        LspPosition(UInt32(1), UInt32(5)),
    )
    var vr_mapped = mix_nb.virtual_range_to_cell(xcell_rng)
    assert_true(Bool(vr_mapped))
    assert_equal(
        vr_mapped.value()[0], String("vscode-notebook-cell:/tmp/mix.ipynb#c0")
    )
    var mr = vr_mapped.value()[1]
    assert_true(
        mr.end.line > mr.start.line
        or (mr.end.line == mr.start.line and mr.end.col >= mr.start.col)
    )
    assert_equal(mr.end.col, UInt32(14))

    var xd_list = List[LspDiagnostic]()
    xd_list.append(
        LspDiagnostic(
            mix_nb.virtual_fs_path,
            xcell_rng,
            Severity.ERROR,
            String("E_TEST"),
            String("unterminated string literal"),
        )
    )
    var xparts = partition_diagnostics_by_cell(
        mix_nb.cell_diag_slices(), xd_list
    )
    assert_equal(len(xparts), 2)
    assert_equal(len(xparts[0][2]), 1)
    var pr = xparts[0][2][0].range
    assert_true(
        pr.end.line > pr.start.line
        or (pr.end.line == pr.start.line and pr.end.col >= pr.start.col)
    )
    assert_equal(pr.start.col, UInt32(8))
    assert_equal(pr.end.col, UInt32(14))

    # Cell reorder via cells.structure.array (no didOpen/didClose) preserves text, version, languageId & removed == []
    var reorder_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{'
            '"notebookDocument":{"uri":"file:///tmp/mix.ipynb","version":2},'
            '"change":{"cells":{"structure":{"array":{"start":0,"deleteCount":3,"cells":['
            '{"kind":2,"document":"vscode-notebook-cell:/tmp/mix.ipynb#c1"},'
            '{"kind":2,"document":"vscode-notebook-cell:/tmp/mix.ipynb#py"},'
            '{"kind":2,"document":"vscode-notebook-cell:/tmp/mix.ipynb#c0"}'
            "]}}}}}}"
        )
    )
    var reorder_p = decode_notebook_did_change(
        reorder_msg.doc, reorder_msg.params_node
    )
    assert_true(Bool(reorder_p))
    var reorder_removed = mix_nb.apply_change(reorder_p.value())
    assert_equal(len(reorder_removed), 0)
    assert_equal(
        mix_nb.cells[0].uri, String("vscode-notebook-cell:/tmp/mix.ipynb#c1")
    )
    assert_equal(mix_nb.cells[0].text, String("var y = 1"))
    assert_equal(mix_nb.cells[0].version, Int64(4))
    assert_true(mix_nb.cells[0].is_mojo_code)
    assert_equal(
        mix_nb.cells[1].uri, String("vscode-notebook-cell:/tmp/mix.ipynb#py")
    )
    assert_equal(mix_nb.cells[1].language_id, String("python"))
    assert_equal(mix_nb.cells[1].text, String("import os\nprint(1)"))
    assert_equal(mix_nb.cells[1].version, Int64(5))
    assert_false(mix_nb.cells[1].is_mojo_code)
    assert_equal(
        mix_nb.cells[2].uri, String("vscode-notebook-cell:/tmp/mix.ipynb#c0")
    )
    assert_equal(mix_nb.cells[2].text, String('var s = """abc'))
    assert_equal(mix_nb.cells[2].version, Int64(3))

    # Explicit didOpen in cells.structure overrides retained cell text even when empty ""
    var ov_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"notebookDocument/didChange","params":{'
            '"notebookDocument":{"uri":"file:///tmp/mix.ipynb","version":3},'
            '"change":{"cells":{"structure":{'
            '"array":{"start":0,"deleteCount":1,"cells":[{"kind":2,"document":"vscode-notebook-cell:/tmp/mix.ipynb#c1"}]},'
            '"didOpen":[{"uri":"vscode-notebook-cell:/tmp/mix.ipynb#c1","languageId":"mojo","version":9,"text":""}]'
            "}}}}}"
        )
    )
    var ov_p = decode_notebook_did_change(ov_msg.doc, ov_msg.params_node)
    assert_true(Bool(ov_p))
    var ov_removed = mix_nb.apply_change(ov_p.value())
    assert_equal(len(ov_removed), 0)
    assert_equal(mix_nb.cells[0].text, String(""))
    assert_equal(mix_nb.cells[0].version, Int64(9))


def test_client_caps_and_modern_initialize() raises:
    assert_equal(
        String(CODE_ACTION_REFACTOR_REWRITE), String("refactor.rewrite")
    )
    assert_equal(
        String(CODE_ACTION_REFACTOR_EXTRACT), String("refactor.extract")
    )
    assert_equal(String(CODE_ACTION_FIX_ALL), String("source.fixAll"))
    assert_equal(LSP_INSERT_TEXT_PLAIN, 1)
    assert_equal(LSP_INSERT_TEXT_SNIPPET, 2)

    # Bare / minimal legacy init params must NOT trigger modern caps.
    var bare = decode_jsonrpc_message(
        String('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}')
    )
    var bare_cc = decode_initialize_client_caps(bare.doc, bare.params_node)
    assert_false(bare_cc.has_client_info)
    assert_false(bare_cc.has_any_modern_cap)
    assert_equal(bare_cc.init_options_node, -1)

    var min_caps = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"capabilities":{"textDocument":{}}}}'
        )
    )
    var min_cc = decode_initialize_client_caps(
        min_caps.doc, min_caps.params_node
    )
    assert_false(min_cc.has_client_info)
    assert_false(min_cc.has_any_modern_cap)

    # clientInfo alone sets has_client_info without claiming caps.
    var ci_only = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"initialize","params":{"clientInfo":{"name":"nvim","version":"0.11"}}}'
        )
    )
    var ci_cc = decode_initialize_client_caps(ci_only.doc, ci_only.params_node)
    assert_true(ci_cc.has_client_info)
    assert_false(ci_cc.has_any_modern_cap)

    # Full modern capabilities parse cleanly.
    var full_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"initialize","params":{'
            '"clientInfo":{"name":"vscode","version":"1.99"},'
            '"initializationOptions":{"inlayHints":{"enabled":false}},'
            '"capabilities":{'
            '"window":{"workDoneProgress":true},'
            '"textDocument":{'
            '"diagnostic":{},'
            '"typeDefinition":{},'
            '"callHierarchy":{},'
            '"typeHierarchy":{},'
            '"codeLens":{},'
            '"documentLink":{},'
            '"linkedEditingRange":{},'
            '"formatting":{},'
            '"rangeFormatting":{},'
            '"onTypeFormatting":{},'
            '"inlayHint":{"resolveSupport":{"properties":["tooltip"]}},'
            '"codeAction":{"resolveSupport":{"properties":["edit"]}},'
            '"completion":{"completionItem":{"snippetSupport":true,"labelDetailsSupport":true,"tagSupport":{"valueSet":[1]},"commitCharactersSupport":true}},'
            '"signatureHelp":{"signatureInformation":{"parameterInformation":{"labelOffsetSupport":true}}},'
            '"publishDiagnostics":{"tagSupport":{"valueSet":[1,2]}},'
            '"semanticTokens":{"requests":{"full":{"delta":true}}}'
            "},"
            '"workspace":{'
            '"symbol":{},'
            '"workspaceFolders":true,'
            '"configuration":true,'
            '"didChangeWatchedFiles":{"dynamicRegistration":true},'
            '"inlayHint":{"refreshSupport":true},'
            '"codeLens":{"refreshSupport":true},'
            '"semanticTokens":{"refreshSupport":true},'
            '"diagnostics":{"refreshSupport":true}'
            "}}}}"
        )
    )
    var fc = decode_initialize_client_caps(full_msg.doc, full_msg.params_node)
    assert_true(fc.has_client_info)
    assert_true(fc.has_any_modern_cap)
    assert_true(fc.init_options_node >= 0)
    assert_true(fc.pull_diagnostics)
    assert_true(fc.work_done_progress)
    assert_true(fc.dynamic_watched_files)
    assert_true(fc.semantic_tokens_delta)
    assert_true(fc.td_type_definition)
    assert_true(fc.td_call_hierarchy)
    assert_true(fc.td_type_hierarchy)
    assert_true(fc.td_code_lens)
    assert_true(fc.td_document_link)
    assert_true(fc.td_linked_editing_range)
    assert_true(fc.td_formatting)
    assert_true(fc.td_range_formatting)
    assert_true(fc.td_on_type_formatting)
    assert_true(fc.inlay_hint_resolve_support)
    assert_true(fc.code_action_resolve_support)
    assert_true(fc.completion_snippet_support)
    assert_true(fc.completion_label_details_support)
    assert_true(fc.completion_tag_support)
    assert_true(fc.completion_commit_chars_support)
    assert_true(fc.sig_help_label_offset_support)
    assert_true(fc.diag_tag_support)
    assert_true(fc.ws_symbol)
    assert_true(fc.ws_folders)
    assert_true(fc.ws_configuration)
    assert_true(fc.ws_inlay_hint_refresh)
    assert_true(fc.ws_code_lens_refresh)
    assert_true(fc.ws_semantic_tokens_refresh)
    assert_true(fc.ws_diagnostics_refresh)

    # Extended legacy mode keeps exactly 20 keys (no callHierarchyProvider / workspace).
    var ext_raw = encode_initialize_result(include_extended_caps=True)
    var ext_p = JsonDoc.parse(ext_raw)
    assert_true(ext_p.ok)
    var ext_caps = ext_p.doc.obj_get_object(
        ext_p.doc.root, "capabilities"
    ).value()
    assert_equal(len(ext_p.doc.nodes[ext_caps].obj_keys), 20)
    assert_false(Bool(ext_p.doc.obj_get(ext_caps, "callHierarchyProvider")))
    assert_false(Bool(ext_p.doc.obj_get(ext_caps, "workspace")))

    # Modern mode emits all 29 alphabetically sorted keys and sorted inner keys.
    var mod_raw = encode_initialize_result(
        modern_caps=True, client_caps=Optional(fc^)
    )
    var mod_p = JsonDoc.parse(mod_raw)
    assert_true(mod_p.ok, mod_p.error_message)
    var mod_caps = mod_p.doc.obj_get_object(
        mod_p.doc.root, "capabilities"
    ).value()
    ref keys = mod_p.doc.nodes[mod_caps].obj_keys
    assert_equal(len(keys), 29)
    for i in range(1, len(keys)):
        assert_true(keys[i - 1] < keys[i], String("unsorted key: ", keys[i]))
    var ca_id = mod_p.doc.obj_get_object(mod_caps, "codeActionProvider").value()
    var kinds_arr = mod_p.doc.obj_get_array(ca_id, "codeActionKinds").value()
    assert_equal(mod_p.doc.arr_len(kinds_arr), 6)
    assert_equal(
        mod_p.doc.as_string(mod_p.doc.arr_get(kinds_arr, 0)).value(),
        String(CODE_ACTION_QUICKFIX),
    )
    assert_equal(
        mod_p.doc.as_string(mod_p.doc.arr_get(kinds_arr, 5)).value(),
        String(CODE_ACTION_ORGANIZE_IMPORTS),
    )
    var otf_id = mod_p.doc.obj_get_object(
        mod_caps, "documentOnTypeFormattingProvider"
    ).value()
    assert_equal(
        mod_p.doc.obj_get_string(otf_id, "firstTriggerCharacter").value(),
        String("\n"),
    )
    var mtc_id = mod_p.doc.obj_get_array(otf_id, "moreTriggerCharacter").value()
    assert_equal(
        mod_p.doc.as_string(mod_p.doc.arr_get(mtc_id, 0)).value(), String(":")
    )
    var sh_id = mod_p.doc.obj_get_object(
        mod_caps, "signatureHelpProvider"
    ).value()
    var rtc_id = mod_p.doc.obj_get_array(sh_id, "retriggerCharacters").value()
    assert_equal(mod_p.doc.arr_len(rtc_id), 2)
    var ih_id = mod_p.doc.obj_get_object(mod_caps, "inlayHintProvider").value()
    assert_true(mod_p.doc.obj_get_bool(ih_id, "resolveProvider").value())
    var cl_id = mod_p.doc.obj_get_object(mod_caps, "codeLensProvider").value()
    assert_true(mod_p.doc.obj_get_bool(cl_id, "resolveProvider").value())
    var ws_id = mod_p.doc.obj_get_object(mod_caps, "workspace").value()
    var wf_id = mod_p.doc.obj_get_object(ws_id, "workspaceFolders").value()
    assert_true(mod_p.doc.obj_get_bool(wf_id, "supported").value())
    assert_true(mod_p.doc.obj_get_bool(wf_id, "changeNotifications").value())


def test_completion_317_inlay_parts_and_sighelp_offsets() raises:
    # Default completion item omits new optional LSP 3.17 fields.
    var plain_it = LspCompletionItem(String("foo"), LspCompletionKind.function)
    var plain_json = encode_completion_item(plain_it)
    assert_false("insertTextFormat" in plain_json)
    assert_false("labelDetails" in plain_json)
    assert_false("additionalTextEdits" in plain_json)
    assert_false("commitCharacters" in plain_json)
    assert_false('"tags"' in plain_json)

    # Full LSP 3.17 completion item round-trips cleanly.
    var add_edits = List[LspTextEdit]()
    add_edits.append(
        LspTextEdit(_rng(0, 0, 0, 0), String("from m import sym\n"))
    )
    var cchars = List[String]()
    cchars.append(String("("))
    cchars.append(String("."))
    var rich_it = LspCompletionItem(
        label=String("sym"),
        kind=LspCompletionKind.function,
        detail=String("def sym(x: Int) -> Int"),
        insert_text=String("sym($1)$0"),
        docstring=Optional(String("doc")),
        sort_priority=UInt8(2),
        filter_text=String("sym"),
        data_json=String('{"k":1}'),
        insert_text_format=LSP_INSERT_TEXT_SNIPPET,
        label_detail=String("(x: Int)"),
        label_description=String("from m"),
        additional_text_edits=add_edits,
        deprecated=True,
        commit_characters=cchars,
    )
    var rich_json = encode_completion_item(rich_it)
    var rich_p = JsonDoc.parse(rich_json)
    assert_true(rich_p.ok, rich_p.error_message)
    var dec_it_opt = decode_completion_item_resolve(rich_p.doc, rich_p.doc.root)
    assert_true(Bool(dec_it_opt))
    var dec_it = dec_it_opt.take()
    assert_equal(dec_it.insert_text_format, LSP_INSERT_TEXT_SNIPPET)
    assert_equal(dec_it.label_detail, String("(x: Int)"))
    assert_equal(dec_it.label_description, String("from m"))
    assert_true(dec_it.deprecated)
    assert_equal(len(dec_it.commit_characters), 2)
    assert_equal(len(dec_it.additional_text_edits), 1)
    assert_equal(
        dec_it.additional_text_edits[0].new_text, String("from m import sym\n")
    )
    assert_equal(dec_it.data_json, String('{"k":1}'))
    assert_true(dec_it != plain_it)

    # InlayHint label parts + data_json round-trip.
    var parts = List[LspInlayHintLabelPart]()
    parts.append(LspInlayHintLabelPart(String(": ")))
    parts.append(
        LspInlayHintLabelPart(
            String("Int"),
            Optional(String("64-bit signed integer")),
            Optional(LspLocation(String("/std/int.mojo"), _rng(10, 0, 10, 10))),
        )
    )
    var ih = LspInlayHint(
        LspPosition(UInt32(2), UInt32(5)),
        String(": Int"),
        LSP_INLAY_TYPE,
        padding_left=False,
        padding_right=True,
        tooltip=Optional(String("inferred type")),
        label_parts=parts,
        data_json=String('{"sym":"Int"}'),
    )
    var ih_json = encode_inlay_hint(ih)
    var ih_p = JsonDoc.parse(ih_json)
    assert_true(ih_p.ok, ih_p.error_message)
    var dec_ih = decode_inlay_hint_resolve(ih_p.doc, ih_p.doc.root)
    assert_true(Bool(dec_ih))
    var ih2 = dec_ih.take()
    assert_equal(ih2.label, String(": Int"))
    assert_equal(len(ih2.label_parts), 2)
    assert_equal(ih2.label_parts[1].value, String("Int"))
    assert_true(Bool(ih2.label_parts[1].location))
    assert_equal(
        ih2.label_parts[1].location.value().file_path,
        String("file:///std/int.mojo"),
    )
    assert_equal(ih2.data_json, String('{"sym":"Int"}'))

    # SignatureHelp UTF-16 label offsets (including non-BMP surrogate pair 🔥).
    var params = List[LspParamInfo]()
    params.append(LspParamInfo(String("a: Int"), String("Int"), False))
    params.append(LspParamInfo(String("b: String"), String("String"), False))
    var sigs = List[LspSignatureInfo]()
    sigs.append(
        LspSignatureInfo(
            String("def 🔥(a: Int, b: String) -> Bool"),
            None,
            params^,
            DeclId(1),
        )
    )
    var sh = LspSignatureHelp(sigs^, 0, 1)
    # Default keeps string labels.
    var sh_str = encode_signature_help(sh)
    assert_true('"label":"a: Int"' in sh_str)
    # With label_offset_support=True: "def " (4) + "🔥" (2 UTF-16 units!) + "(" (1) = 7
    var sh_off = encode_signature_help(sh, label_offset_support=True)
    assert_true('"label":[7,13]' in sh_off, sh_off)
    assert_true('"label":[15,24]' in sh_off, sh_off)

    # Ambiguous / missing param falls back cleanly to string label.
    var bad_params = List[LspParamInfo]()
    bad_params.append(LspParamInfo(String("Int"), String("Int"), False))
    var bad_sigs = List[LspSignatureInfo]()
    bad_sigs.append(
        LspSignatureInfo(
            String("def f(x: Int, y: Int)"), None, bad_params^, DeclId(2)
        )
    )
    var bad_off = encode_signature_help(
        LspSignatureHelp(bad_sigs^, 0, 0), label_offset_support=True
    )
    assert_true('"label":"Int"' in bad_off, bad_off)


def test_ws_c_and_b_protocol_codecs() raises:
    # Call Hierarchy round-trip.
    var tags = List[Int]()
    tags.append(1)
    var ch = LspCallHierarchyItem(
        String("caller"),
        LSP_SYM_FUNCTION,
        String("file:///a.mojo"),
        _rng(1, 0, 5, 0),
        _rng(1, 4, 1, 10),
        detail=String("mod_a"),
        tags=tags,
        data_json=String('{"id":7}'),
    )
    var ch_list = List[LspCallHierarchyItem]()
    ch_list.append(ch.copy())
    var ch_json = encode_call_hierarchy_items(ch_list)
    var ch_p = JsonDoc.parse(ch_json)
    assert_true(ch_p.ok, ch_p.error_message)
    var ch_dec = decode_call_hierarchy_item(
        ch_p.doc, ch_p.doc.arr_get(ch_p.doc.root, 0)
    )
    assert_true(Bool(ch_dec))
    assert_true(ch_dec.value() == ch)

    var wrapped_ch = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"callHierarchy/incomingCalls","params":{"item":'
        )
        + encode_call_hierarchy_items(ch_list)[
            byte = 1 : ch_json.byte_length() - 1
        ]
        + String("}}")
    )
    assert_true(
        Bool(decode_call_hierarchy_item(wrapped_ch.doc, wrapped_ch.params_node))
    )

    var frs = List[LspRange]()
    frs.append(_rng(3, 4, 3, 10))
    var inc = List[LspCallHierarchyIncomingCall]()
    inc.append(LspCallHierarchyIncomingCall(ch.copy(), frs.copy()))
    assert_true(JsonDoc.parse(encode_call_hierarchy_incoming_calls(inc)).ok)
    var outc = List[LspCallHierarchyOutgoingCall]()
    outc.append(LspCallHierarchyOutgoingCall(ch.copy(), frs^))
    assert_true(JsonDoc.parse(encode_call_hierarchy_outgoing_calls(outc)).ok)

    # Type Hierarchy round-trip.
    var th = LspTypeHierarchyItem(
        String("MyStruct"),
        LSP_SYM_STRUCT,
        String("file:///b.mojo"),
        _rng(0, 0, 10, 0),
        _rng(0, 7, 0, 15),
    )
    var th_list = List[LspTypeHierarchyItem]()
    th_list.append(th.copy())
    var th_p = JsonDoc.parse(encode_type_hierarchy_items(th_list))
    assert_true(th_p.ok)
    var th_dec = decode_type_hierarchy_item(
        th_p.doc, th_p.doc.arr_get(th_p.doc.root, 0)
    )
    assert_true(Bool(th_dec))
    assert_true(th_dec.value() == th)

    # Code Lens encode + resolve decode.
    var lens = LspCodeLens(
        _rng(0, 0, 0, 10),
        Optional(
            LspCommand(
                String("2 references"),
                String("editor.action.showReferences"),
                String('["file:///a.mojo"]'),
            )
        ),
        data_json=String('{"sym":"foo"}'),
    )
    var lenses = List[LspCodeLens]()
    lenses.append(lens.copy())
    var cl_json = encode_code_lenses(lenses)
    assert_true(JsonDoc.parse(cl_json).ok)
    var cl_single = JsonDoc.parse(encode_code_lens(lens))
    assert_true(cl_single.ok)
    var cl_dec = decode_code_lens_resolve(cl_single.doc, cl_single.doc.root)
    assert_true(Bool(cl_dec))
    assert_true(cl_dec.value() == lens)

    # Document Links.
    var links = List[LspDocumentLink]()
    links.append(
        LspDocumentLink(
            _rng(0, 7, 0, 10),
            String("file:///src/foo.mojo"),
            String("Open foo"),
        )
    )
    var dl_p = JsonDoc.parse(encode_document_links(links))
    assert_true(dl_p.ok)
    assert_equal(dl_p.doc.arr_len(dl_p.doc.root), 1)

    # Formatting decoders + text edits encoder.
    var fmt_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":2,"method":"textDocument/formatting","params":{"textDocument":{"uri":"file:///a.mojo"},"options":{"tabSize":2,"insertSpaces":false,"trimTrailingWhitespace":true,"insertFinalNewline":true,"trimFinalNewlines":true}}}'
        )
    )
    var fmt_p = decode_document_formatting_params(
        fmt_msg.doc, fmt_msg.params_node
    )
    assert_true(Bool(fmt_p))
    assert_equal(fmt_p.value().options.tab_size, 2)
    assert_false(fmt_p.value().options.insert_spaces)
    assert_true(fmt_p.value().options.trim_trailing_whitespace)
    assert_true(fmt_p.value().options.insert_final_newline)
    assert_true(fmt_p.value().options.trim_final_newlines)

    var rfmt_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":3,"method":"textDocument/rangeFormatting","params":{"textDocument":{"uri":"file:///a.mojo"},"range":{"start":{"line":1,"character":0},"end":{"line":3,"character":0}},"options":{"tabSize":4,"insertSpaces":true}}}'
        )
    )
    assert_true(
        Bool(
            decode_document_range_formatting_params(
                rfmt_msg.doc, rfmt_msg.params_node
            )
        )
    )
    var otf_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":4,"method":"textDocument/onTypeFormatting","params":{"textDocument":{"uri":"file:///a.mojo"},"position":{"line":1,"character":0},"ch":"\\n","options":{"tabSize":4,"insertSpaces":true}}}'
        )
    )
    var otf_p = decode_document_on_type_formatting_params(
        otf_msg.doc, otf_msg.params_node
    )
    assert_true(Bool(otf_p))
    assert_equal(otf_p.value().ch, String("\n"))

    var edits = List[LspTextEdit]()
    edits.append(LspTextEdit(_rng(0, 0, 0, 1), String("    ")))
    assert_true(JsonDoc.parse(encode_text_edits(edits)).ok)

    # LinkedEditingRanges.
    assert_equal(encode_linked_editing_ranges(None), String("null"))
    assert_equal(
        encode_linked_editing_ranges(
            Optional(LspLinkedEditingRanges(List[LspRange]()))
        ),
        String("null"),
    )
    var lr = List[LspRange]()
    lr.append(_rng(1, 4, 1, 5))
    lr.append(_rng(2, 11, 2, 12))
    var ler_json = encode_linked_editing_ranges(
        Optional(LspLinkedEditingRanges(lr, String("[A-Za-z_][A-Za-z0-9_]*")))
    )
    var ler_p = JsonDoc.parse(ler_json)
    assert_true(ler_p.ok)
    assert_equal(
        ler_p.doc.arr_len(
            ler_p.doc.obj_get_array(ler_p.doc.root, "ranges").value()
        ),
        2,
    )

    # WorkspaceFolders change event.
    var wf_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWorkspaceFolders","params":{"event":{"added":[{"uri":"file:///ws2","name":"ws2"}],"removed":[{"uri":"file:///ws1","name":"ws1"}]}}}'
        )
    )
    var wf_ev = decode_did_change_workspace_folders(
        wf_msg.doc, wf_msg.params_node
    )
    assert_true(Bool(wf_ev))
    assert_equal(len(wf_ev.value().added), 1)
    assert_equal(wf_ev.value().added[0].name, String("ws2"))
    assert_equal(len(wf_ev.value().removed), 1)
    assert_equal(wf_ev.value().removed[0].uri, String("file:///ws1"))

    # Multi-glob watcher + refresh requests.
    var globs = List[String]()
    globs.append(String("**/*.mojo"))
    globs.append(String("**/mo-lsp.json"))
    var reg_msg = encode_register_watched_files_multi_request(
        JsonRpcId.from_int(10), String("mo-lsp-watch"), globs
    )
    assert_true(JsonDoc.parse(reg_msg).ok)
    assert_true("**/*.mojo" in reg_msg)
    assert_true("**/mo-lsp.json" in reg_msg)
    assert_true(
        "workspace/inlayHint/refresh"
        in encode_inlay_hint_refresh_request(JsonRpcId.from_int(11))
    )
    assert_true(
        "workspace/codeLens/refresh"
        in encode_code_lens_refresh_request(JsonRpcId.from_int(12))
    )
    assert_true(
        "workspace/semanticTokens/refresh"
        in encode_semantic_tokens_refresh_request(JsonRpcId.from_int(13))
    )

    # publishDiagnostics default omits "code", include_code=True emits it.
    var dtags = List[Int]()
    dtags.append(LSP_DIAG_TAG_UNNECESSARY)
    dtags.append(LSP_DIAG_TAG_DEPRECATED)
    var diags = List[LspDiagnostic]()
    diags.append(
        LspDiagnostic(
            String("/a.mojo"),
            _rng(0, 0, 0, 3),
            Severity.WARNING,
            String("W001"),
            String("unused"),
            tags=dtags,
        )
    )
    var pub_compat = encode_publish_diagnostics(String("file:///a.mojo"), diags)
    assert_false('"code":"W001"' in pub_compat)
    var pub_modern = encode_publish_diagnostics(
        String("file:///a.mojo"), diags, include_code=True
    )
    assert_true('"code":"W001"' in pub_modern)
    assert_true('"tags":[1,2]' in pub_modern)


def test_m1_2_protocol_regressions() raises:
    # P1: Signature help must NOT match parameter labels inside `: Type` or `= default`.
    def _sh_json(sig_label: String, param_labels: List[String]) -> String:
        var ps = List[LspParamInfo]()
        for i in range(len(param_labels)):
            ps.append(LspParamInfo(param_labels[i].copy(), String(""), False))
        var ss = List[LspSignatureInfo]()
        ss.append(LspSignatureInfo(sig_label.copy(), None, ps^, DeclId(1)))
        return encode_signature_help(
            LspSignatureHelp(ss^, 0, 0), label_offset_support=True
        )

    var p_ab = List[String]()
    p_ab.append(String("a"))
    p_ab.append(String("b"))
    var r_type = _sh_json(String("def f(a: Int, b: a)"), p_ab)
    assert_true('"label":[6,7]' in r_type, r_type)
    assert_true('"label":[14,15]' in r_type, r_type)

    var r_def = _sh_json(String("def f(a: Int, b: Int = a)"), p_ab)
    assert_true('"label":[6,7]' in r_def, r_def)
    assert_true('"label":[14,15]' in r_def, r_def)

    var p_a = List[String]()
    p_a.append(String("a"))
    var r_def_sp = _sh_json(String("def f(a: Int, b: Int = a )"), p_a)
    assert_true('"label":[6,7]' in r_def_sp, r_def_sp)

    var p_int = List[String]()
    p_int.append(String("Int"))
    var r_tname = _sh_json(String("def f(x: Int, y: Float64)"), p_int)
    assert_true('"label":"Int"' in r_tname, r_tname)

    var p_zero = List[String]()
    p_zero.append(String("0"))
    var r_dval = _sh_json(String("def f(x: Int = 0, y: String)"), p_zero)
    assert_true('"label":"0"' in r_dval, r_dval)

    # Ownership keywords, ref[origin], *args/**kwargs, and duplicate fallback.
    var p_own = List[String]()
    p_own.append(String("x"))
    p_own.append(String("y"))
    p_own.append(String("z"))
    p_own.append(String("args"))
    p_own.append(String("kwargs"))
    var sig_own = String(
        "def f(read x: Int, mut y: Int, ref[o] z: Int, *args: Int, **kwargs:"
        " Int)"
    )
    var r_own = _sh_json(sig_own, p_own)
    assert_true('"label":[11,12]' in r_own, r_own)
    assert_true('"label":[23,24]' in r_own, r_own)
    assert_true('"label":[38,39]' in r_own, r_own)
    assert_true('"label":[47,51]' in r_own, r_own)
    assert_true('"label":[60,66]' in r_own, r_own)

    var p_read = List[String]()
    p_read.append(String("read"))
    var r_kw = _sh_json(String("def f(read x: Int)"), p_read)
    assert_true('"label":"read"' in r_kw, r_kw)

    var p_mut_name = List[String]()
    p_mut_name.append(String("mut"))
    var r_mut_name = _sh_json(String("def f(mut: Int)"), p_mut_name)
    assert_true('"label":[6,9]' in r_mut_name, r_mut_name)

    var p_dup = List[String]()
    p_dup.append(String("a"))
    p_dup.append(String("a"))
    var r_dup = _sh_json(String("def f(a: Int, mut a: Int)"), p_dup)
    assert_true('"label":"a"' in r_dup, r_dup)
    assert_false('"label":[6,7]' in r_dup, r_dup)

    var p_xv = List[String]()
    p_xv.append(String("x"))
    p_xv.append(String("x_val"))
    var r_xv = _sh_json(String("def f(x: Int, x_val: Int)"), p_xv)
    assert_true('"label":[6,7]' in r_xv, r_xv)
    assert_true('"label":[14,19]' in r_xv, r_xv)

    var p_abc = List[String]()
    p_abc.append(String("a"))
    p_abc.append(String("b"))
    p_abc.append(String("c"))
    var r_nested = _sh_json(
        String('def f(a: String = "),y", b: Int = foo(1, 2), c: Int)'), p_abc
    )
    assert_true('"label":[6,7]' in r_nested, r_nested)
    assert_true('"label":[25,26]' in r_nested, r_nested)
    assert_true('"label":[45,46]' in r_nested, r_nested)

    var r_param = _sh_json(
        String('def f[T: Intable, s: String = "("](a: T, b: Int)'), p_ab
    )
    assert_true('"label":[35,36]' in r_param, r_param)
    assert_true('"label":[41,42]' in r_param, r_param)

    # P2: Strict clientInfo & capability array checks.
    var ci_empty = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{}}}'
        )
    )
    assert_false(
        decode_initialize_client_caps(
            ci_empty.doc, ci_empty.params_node
        ).has_client_info
    )
    var ci_blank = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":""}}}'
        )
    )
    assert_false(
        decode_initialize_client_caps(
            ci_blank.doc, ci_blank.params_node
        ).has_client_info
    )
    var empty_caps_msg = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{"textDocument":{'
            '"inlayHint":{"resolveSupport":{"properties":[]}},'
            '"codeAction":{"resolveSupport":{"properties":[]}},'
            '"completion":{"completionItem":{"tagSupport":{"valueSet":[2]}}},'
            '"publishDiagnostics":{"tagSupport":{"valueSet":[]}}'
            "}}}}"
        )
    )
    var ec = decode_initialize_client_caps(
        empty_caps_msg.doc, empty_caps_msg.params_node
    )
    assert_false(ec.inlay_hint_resolve_support)
    assert_false(ec.code_action_resolve_support)
    assert_false(ec.completion_tag_support)
    assert_false(ec.diag_tag_support)
    assert_false(ec.has_any_modern_cap)

    var tag_empty = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{"textDocument":{'
            '"completion":{"completionItem":{"tagSupport":{"valueSet":[]}}}'
            "}}}}"
        )
    )
    assert_false(
        decode_initialize_client_caps(
            tag_empty.doc, tag_empty.params_node
        ).completion_tag_support
    )
    var tag_ok = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{"textDocument":{'
            '"completion":{"completionItem":{"tagSupport":{"valueSet":[2,1]}}},'
            '"publishDiagnostics":{"tagSupport":{"valueSet":[1]}}'
            "}}}}"
        )
    )
    var tc = decode_initialize_client_caps(tag_ok.doc, tag_ok.params_node)
    assert_true(tc.completion_tag_support)
    assert_true(tc.diag_tag_support)
    assert_true(tc.has_any_modern_cap)

    # P3: Non-object `"item"` must NOT fall back to outer params.
    var bad_hi = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"callHierarchy/incomingCalls","params":{'
            '"item":"bad","name":"outer","uri":"file:///a.mojo",'
            '"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},'
            '"selectionRange":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}}'
            "}}"
        )
    )
    assert_false(
        Bool(decode_call_hierarchy_item(bad_hi.doc, bad_hi.params_node))
    )
    assert_false(
        Bool(decode_type_hierarchy_item(bad_hi.doc, bad_hi.params_node))
    )
    var null_hi = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","id":1,"method":"typeHierarchy/supertypes","params":{'
            '"item":null,"name":"outer","uri":"file:///a.mojo",'
            '"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},'
            '"selectionRange":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}}'
            "}}"
        )
    )
    assert_false(
        Bool(decode_call_hierarchy_item(null_hi.doc, null_hi.params_node))
    )
    assert_false(
        Bool(decode_type_hierarchy_item(null_hi.doc, null_hi.params_node))
    )

    # P4: null inlay data, tabSize clamp, legacy deprecated bool, empty folder uri.
    var ih_null = JsonDoc.parse(
        String('{"position":{"line":0,"character":1},"label":"x","data":null}')
    )
    assert_true(ih_null.ok)
    var ihn = decode_inlay_hint_resolve(ih_null.doc, ih_null.doc.root)
    assert_true(Bool(ihn))
    assert_equal(ihn.value().data_json, String(""))

    var fmt_huge = JsonDoc.parse(String('{"tabSize":999999999999}'))
    assert_true(fmt_huge.ok)
    assert_equal(
        decode_formatting_options(fmt_huge.doc, fmt_huge.doc.root).tab_size, 64
    )
    var fmt_zero = JsonDoc.parse(String('{"tabSize":0}'))
    assert_true(fmt_zero.ok)
    assert_equal(
        decode_formatting_options(fmt_zero.doc, fmt_zero.doc.root).tab_size, 4
    )

    var leg_dep = JsonDoc.parse(String('{"label":"old_fn","deprecated":true}'))
    assert_true(leg_dep.ok)
    assert_true(
        decode_completion_item_resolve(leg_dep.doc, leg_dep.doc.root)
        .value()
        .deprecated
    )
    var leg_ndep = JsonDoc.parse(
        String('{"label":"new_fn","deprecated":false}')
    )
    assert_true(leg_ndep.ok)
    assert_false(
        decode_completion_item_resolve(leg_ndep.doc, leg_ndep.doc.root)
        .value()
        .deprecated
    )

    var wf_empty = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWorkspaceFolders","params":'
            '{"event":{"added":[{"uri":"file:///ok","name":"ok"},{"uri":"","name":"bad"}]}}}'
        )
    )
    var wfe = decode_did_change_workspace_folders(
        wf_empty.doc, wf_empty.params_node
    )
    assert_true(Bool(wfe))
    assert_equal(len(wfe.value().added), 1)
    assert_equal(wfe.value().added[0].uri, String("file:///ok"))


def test_m1_3_protocol_regressions() raises:
    # F1: Whitespace-only clientInfo.name & invalid resolveSupport/tagSupport arrays.
    for ws_name in [String("   "), String("\\t\\n")]:
        var ci_ws = decode_jsonrpc_message(
            String(
                (
                    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":'
                    '{"clientInfo":{"name":"'
                ),
                ws_name,
                '"}}}',
            )
        )
        assert_false(
            decode_initialize_client_caps(
                ci_ws.doc, ci_ws.params_node
            ).has_client_info,
            ws_name,
        )

    var bad_props_and_tags = List[String]()
    bad_props_and_tags.append(
        String(
            '{"inlayHint":{"resolveSupport":{"properties":[123]}},'
            '"codeAction":{"resolveSupport":{"properties":[""]}},'
            '"publishDiagnostics":{"tagSupport":{"valueSet":["1"]}}}'
        )
    )
    bad_props_and_tags.append(
        String(
            '{"inlayHint":{"resolveSupport":{"properties":[null]}},'
            '"codeAction":{"resolveSupport":{"properties":["  "]}},'
            '"publishDiagnostics":{"tagSupport":{"valueSet":[99]}}}'
        )
    )
    bad_props_and_tags.append(
        String(
            '{"inlayHint":{"resolveSupport":{"properties":[""]}},'
            '"codeAction":{"resolveSupport":{"properties":[123]}},'
            '"publishDiagnostics":{"tagSupport":{"valueSet":[null]}}}'
        )
    )
    bad_props_and_tags.append(
        String(
            '{"inlayHint":{"resolveSupport":{"properties":["  "]}},'
            '"codeAction":{"resolveSupport":{"properties":[null]}},'
            '"publishDiagnostics":{"tagSupport":{"valueSet":[]}}}'
        )
    )
    for i in range(len(bad_props_and_tags)):
        var msg = decode_jsonrpc_message(
            String(
                (
                    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":'
                    '{"capabilities":{"textDocument":'
                ),
                bad_props_and_tags[i],
                "}}}",
            )
        )
        var cc = decode_initialize_client_caps(msg.doc, msg.params_node)
        assert_false(cc.inlay_hint_resolve_support, bad_props_and_tags[i])
        assert_false(cc.code_action_resolve_support, bad_props_and_tags[i])
        assert_false(cc.diag_tag_support, bad_props_and_tags[i])
        assert_false(cc.has_any_modern_cap, bad_props_and_tags[i])

    for valid_vs in [String("[1]"), String("[2]"), String("[1,2]")]:
        var msg_ok = decode_jsonrpc_message(
            String(
                (
                    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":'
                    '{"capabilities":{"textDocument":'
                    '{"publishDiagnostics":{"tagSupport":{"valueSet":'
                ),
                valid_vs,
                "}}}}}}",
            )
        )
        var cc_ok = decode_initialize_client_caps(
            msg_ok.doc, msg_ok.params_node
        )
        assert_true(cc_ok.diag_tag_support, valid_vs)
        assert_true(cc_ok.has_any_modern_cap, valid_vs)

    # F2: Triple-quoted strings, `#` line comments, and unmatched delimiters in sigHelp.
    def _sh_json_m13(sig_label: String, param_labels: List[String]) -> String:
        var ps = List[LspParamInfo]()
        for i in range(len(param_labels)):
            ps.append(LspParamInfo(param_labels[i].copy(), String(""), False))
        var ss = List[LspSignatureInfo]()
        ss.append(LspSignatureInfo(sig_label.copy(), None, ps^, DeclId(1)))
        return encode_signature_help(
            LspSignatureHelp(ss^, 0, 0), label_offset_support=True
        )

    var p_xcy = List[String]()
    p_xcy.append(String("x"))
    p_xcy.append(String("c"))
    p_xcy.append(String("y"))
    var r_tq_dq = _sh_json_m13(
        String('def f(x: String = """a"b, c: Int"d""", y: Int)'), p_xcy
    )
    assert_true('"label":[6,7]' in r_tq_dq, r_tq_dq)
    assert_true('"label":"c"' in r_tq_dq, r_tq_dq)
    assert_true('"label":[39,40]' in r_tq_dq, r_tq_dq)

    var r_tq_sq = _sh_json_m13(
        String("def f(x: String = '''a'b, c: Int'd''', y: Int)"), p_xcy
    )
    assert_true('"label":[6,7]' in r_tq_sq, r_tq_sq)
    assert_true('"label":"c"' in r_tq_sq, r_tq_sq)
    assert_true('"label":[39,40]' in r_tq_sq, r_tq_sq)

    var p_abc = List[String]()
    p_abc.append(String("a"))
    p_abc.append(String("b"))
    p_abc.append(String("c"))
    var r_cmt = _sh_json_m13(
        String("def f(a: Int # , b: Int\n, c: Int)"), p_abc
    )
    assert_true('"label":[6,7]' in r_cmt, r_cmt)
    assert_true('"label":"b"' in r_cmt, r_cmt)
    assert_true('"label":[26,27]' in r_cmt, r_cmt)

    var p_xy = List[String]()
    p_xy.append(String("x"))
    p_xy.append(String("y"))
    var r_tq_paren = _sh_json_m13(
        String('def f(x: String = """a"b)c""", y: Int)'), p_xy
    )
    assert_true('"label":[6,7]' in r_tq_paren, r_tq_paren)
    assert_true('"label":[31,32]' in r_tq_paren, r_tq_paren)

    # Unclosed triple-quoted string fails closed to string labels.
    var r_tq_open = _sh_json_m13(
        String('def f(x: String = """a, y: Int)'), p_xy
    )
    assert_true('"label":"x"' in r_tq_open, r_tq_open)
    assert_true('"label":"y"' in r_tq_open, r_tq_open)

    # Mojo 1.3.0 treats `\` as an escape inside `'''...'''`: unclosed literal fails closed.
    var r_tq_sq_unclosed = _sh_json_m13(
        String("def f(x: String = '''a\\''', y: Int)"), p_xy
    )
    assert_true('"label":"x"' in r_tq_sq_unclosed, r_tq_sq_unclosed)
    assert_true('"label":"y"' in r_tq_sq_unclosed, r_tq_sq_unclosed)

    var r_tq_sq_2esc = _sh_json_m13(
        String("def f(x: String = '''a\\'''b, c: Int\\'''d''', y: Int = 0)"),
        p_xcy,
    )
    assert_true('"label":[6,7]' in r_tq_sq_2esc, r_tq_sq_2esc)
    assert_true('"label":"c"' in r_tq_sq_2esc, r_tq_sq_2esc)
    assert_true('"label":[45,46]' in r_tq_sq_2esc, r_tq_sq_2esc)

    var r_tq_sq_concat = _sh_json_m13(
        String(
            "def f(x: String = '''a\\''', c: Int = ''' + '''b\\'''c''', y: Int"
            " = 0)"
        ),
        p_xcy,
    )
    assert_true('"label":[6,7]' in r_tq_sq_concat, r_tq_sq_concat)
    assert_true('"label":"c"' in r_tq_sq_concat, r_tq_sq_concat)
    assert_true('"label":[57,58]' in r_tq_sq_concat, r_tq_sq_concat)

    var r_tq_sq_even_bs = _sh_json_m13(
        String("def f(x: String = '''a\\\\''', y: Int)"), p_xy
    )
    assert_true('"label":[6,7]' in r_tq_sq_even_bs, r_tq_sq_even_bs)
    assert_true('"label":[29,30]' in r_tq_sq_even_bs, r_tq_sq_even_bs)

    # Adjacent triple-quoted strings close strictly after 3 quotes (`"""` + `"""`), not 4-5.
    var p_xdy = List[String]()
    p_xdy.append(String("x"))
    p_xdy.append(String("d"))
    p_xdy.append(String("y"))
    var r_tq_dq_6q = _sh_json_m13(
        String('def f(x: String = """a""""""b"c, d: Int"e""", y: Int)'), p_xdy
    )
    assert_true('"label":[6,7]' in r_tq_dq_6q, r_tq_dq_6q)
    assert_true('"label":"d"' in r_tq_dq_6q, r_tq_dq_6q)
    assert_true('"label":[46,47]' in r_tq_dq_6q, r_tq_dq_6q)

    var r_tq_sq_6q = _sh_json_m13(
        String("def f(x: String = '''a''''''x'y, c: Int'z''', y: Int = 0)"),
        p_xcy,
    )
    assert_true('"label":[6,7]' in r_tq_sq_6q, r_tq_sq_6q)
    assert_true('"label":"c"' in r_tq_sq_6q, r_tq_sq_6q)
    assert_true('"label":[46,47]' in r_tq_sq_6q, r_tq_sq_6q)

    # 4-quote close leaves an unclosed single `"` (invalid Mojo) -> fails closed.
    var r_tq_dq_4q = _sh_json_m13(
        String('def f(x: String = """a"""" , y: Int)'), p_xy
    )
    assert_true('"label":"x"' in r_tq_dq_4q, r_tq_dq_4q)
    assert_true('"label":"y"' in r_tq_dq_4q, r_tq_dq_4q)

    # 5-quote close is valid Mojo (`"""a"""` + `""`).
    var r_tq_dq_5q = _sh_json_m13(
        String('def f(x: String = """a""""", y: Int)'), p_xy
    )
    assert_true('"label":[6,7]' in r_tq_dq_5q, r_tq_dq_5q)
    assert_true('"label":[29,30]' in r_tq_dq_5q, r_tq_dq_5q)

    var r_tq_sq_5q = _sh_json_m13(
        String("def f(x: String = '''a''''', y: Int)"), p_xy
    )
    assert_true('"label":[6,7]' in r_tq_sq_5q, r_tq_sq_5q)
    assert_true('"label":[29,30]' in r_tq_sq_5q, r_tq_sq_5q)

    # Unmatched closing delimiter inside signature slot fails closed.
    var p_a_b = List[String]()
    p_a_b.append(String("a"))
    p_a_b.append(String("b"))
    var r_unmatched = _sh_json_m13(String("def f(a: Int], b: Int)"), p_a_b)
    assert_true('"label":"a"' in r_unmatched, r_unmatched)
    assert_true('"label":"b"' in r_unmatched, r_unmatched)

    # F3: Skip null `"data"`, skip whitespace-only workspace folder URI, reject empty hierarchy name/uri.
    var cmp_null = JsonDoc.parse(String('{"label":"foo","data":null}'))
    assert_true(cmp_null.ok)
    assert_equal(
        decode_completion_item_resolve(cmp_null.doc, cmp_null.doc.root)
        .value()
        .data_json,
        String(""),
    )
    var cl_null = JsonDoc.parse(
        String(
            '{"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},"data":null}'
        )
    )
    assert_true(cl_null.ok)
    assert_equal(
        decode_code_lens_resolve(cl_null.doc, cl_null.doc.root)
        .value()
        .data_json,
        String(""),
    )
    var hi_null = JsonDoc.parse(
        String(
            '{"item":{"name":"f","uri":"file:///a.mojo","data":null,'
            '"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},'
            '"selectionRange":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}}}}'
        )
    )
    assert_true(hi_null.ok)
    assert_equal(
        decode_call_hierarchy_item(hi_null.doc, hi_null.doc.root)
        .value()
        .data_json,
        String(""),
    )
    var hi_empty = JsonDoc.parse(
        String(
            '{"item":{"name":"  ","uri":"file:///a.mojo",'
            '"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},'
            '"selectionRange":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}}}}'
        )
    )
    assert_true(hi_empty.ok)
    assert_false(
        Bool(decode_call_hierarchy_item(hi_empty.doc, hi_empty.doc.root))
    )
    var hi_empty_uri = JsonDoc.parse(
        String(
            '{"item":{"name":"f","uri":"\\t ",'
            '"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}},'
            '"selectionRange":{"start":{"line":0,"character":0},"end":{"line":0,"character":1}}}}'
        )
    )
    assert_true(hi_empty_uri.ok)
    assert_false(
        Bool(
            decode_type_hierarchy_item(hi_empty_uri.doc, hi_empty_uri.doc.root)
        )
    )
    var wf_ws = decode_jsonrpc_message(
        String(
            '{"jsonrpc":"2.0","method":"workspace/didChangeWorkspaceFolders","params":{"event":{"added":[{"uri":"'
            '   ","name":"ws"},{"uri":"file:///ok","name":"ok"}]}}}'
        )
    )
    var wf_res = decode_did_change_workspace_folders(
        wf_ws.doc, wf_ws.params_node
    )
    assert_true(Bool(wf_res))
    assert_equal(len(wf_res.value().added), 1)
    assert_equal(wf_res.value().added[0].uri, String("file:///ok"))


def main() raises:
    var args = argv()
    var filt = String("")
    if len(args) > 1:
        filt = String(args[1])
    var runner = TestRunner("lsp_proto", filt)
    runner.run("json_round_trip_and_unicode", test_json_round_trip_and_unicode)
    runner.run("json_malformed_inputs", test_json_malformed_inputs)
    runner.run(
        "json_large_payload_and_writer", test_json_large_payload_and_writer
    )
    runner.run(
        "simd_framing_splits_bursts_errors_and_eof",
        test_simd_framing_splits_bursts_errors_and_eof,
    )
    runner.run(
        "sim_proactor_framing_and_channel",
        test_sim_proactor_framing_and_channel,
    )
    runner.run("linux_iouring_async_pipe", test_linux_iouring_async_pipe)
    runner.run("utf16_incremental_edits", test_utf16_incremental_edits)
    runner.run("rfc3986_uris", test_rfc3986_uris)
    runner.run("lsp317_protocol_codecs", test_lsp317_protocol_codecs)
    runner.run(
        "initialize_default_byte_order_unchanged",
        test_initialize_default_byte_order_unchanged,
    )
    runner.run(
        "notebook_codecs_and_translation", test_notebook_codecs_and_translation
    )
    runner.run(
        "client_caps_and_modern_initialize",
        test_client_caps_and_modern_initialize,
    )
    runner.run(
        "completion_317_inlay_parts_and_sighelp_offsets",
        test_completion_317_inlay_parts_and_sighelp_offsets,
    )
    runner.run("ws_c_and_b_protocol_codecs", test_ws_c_and_b_protocol_codecs)
    runner.run("m1_2_protocol_regressions", test_m1_2_protocol_regressions)
    runner.run("m1_3_protocol_regressions", test_m1_3_protocol_regressions)
    runner.finish()
