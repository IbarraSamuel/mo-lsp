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
    CONTENT_MODIFIED,
    DocumentSymbolTree,
    ERR_CONTENT_MODIFIED,
    ERR_REQUEST_CANCELLED,
    ERR_SERVER_CANCELLED,
    JsonRpcId,
    LSP_HIGHLIGHT_READ,
    LSP_HIGHLIGHT_WRITE,
    LSP_INLAY_PARAMETER,
    LSP_INLAY_TYPE,
    LSP_SYM_FUNCTION,
    LSP_SYM_METHOD,
    LSP_SYM_STRUCT,
    LSP_WATCH_CHANGED,
    LspCodeAction,
    LspCompletionItem,
    LspCompletionKind,
    LspCompletionList,
    LspDefinitionTarget,
    LspDiagnostic,
    LspDiagnosticNote,
    LspDiagnosticsResult,
    LspDocumentHighlight,
    LspFoldingRange,
    LspHover,
    LspInlayHint,
    LspLocation,
    LspParamInfo,
    LspPrepareRenameResult,
    LspSignatureHelp,
    LspSignatureInfo,
    LspTextEdit,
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
    decode_cancel_id,
    decode_code_action_params,
    decode_completion_item_resolve,
    decode_completion_params,
    decode_did_change_configuration,
    decode_did_change_params,
    decode_did_close_uri,
    decode_did_open_params,
    decode_did_save_params,
    decode_document_diagnostic_params,
    decode_inlay_hint_params,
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
    decode_watched_file_events,
    decode_workspace_diagnostic_params,
    decode_workspace_symbol_query,
    default_semantic_tokens_legend,
    encode_code_actions,
    encode_completion_item,
    encode_completion_items,
    encode_completion_list,
    encode_definition,
    encode_diagnostic_refresh_request,
    encode_diagnostic_server_cancellation,
    encode_document_diagnostic_full,
    encode_document_diagnostic_unchanged,
    encode_document_highlights,
    encode_document_symbols,
    encode_folding_ranges,
    encode_hover,
    encode_initialize_result,
    encode_inlay_hints,
    encode_prepare_rename,
    encode_progress_begin,
    encode_progress_end,
    encode_progress_report,
    encode_publish_diagnostics,
    encode_references,
    encode_register_watched_files_request,
    encode_response_error,
    encode_response_result,
    encode_selection_ranges,
    encode_semantic_tokens,
    encode_semantic_tokens_delta,
    encode_signature_help,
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
    runner.finish()
