"""JSON-RPC 2.0 & LSP protocol codecs, `file://` URI percent-encoding, and UTF-16 incremental patching."""

from std.collections import ImmSpan, List, Optional
from mo_check.diag.engine import DiagnosticSeverity
from mo_check.ir.line_index import FileLineIndex, LspPosition, LspRange
from mo_check.query.types import (
    LspCompletionItem,
    LspCompletionKind,
    LspDefinitionTarget,
    LspDiagnostic,
    LspHover,
    LspLocation,
    LspSignatureHelp,
)
from .json import JsonDoc, JsonKind, JsonWriter, bytes_to_lossy_utf8

comptime ERR_PARSE_ERROR: Int64 = -32700
comptime ERR_INVALID_REQUEST: Int64 = -32600
comptime ERR_METHOD_NOT_FOUND: Int64 = -32601
comptime ERR_INVALID_PARAMS: Int64 = -32602
comptime ERR_INTERNAL_ERROR: Int64 = -32603
comptime ERR_SERVER_NOT_INITIALIZED: Int64 = -32002
comptime ERR_REQUEST_CANCELLED: Int64 = -32800
comptime ERR_CONTENT_MODIFIED: Int64 = -32801


enum JsonRpcIdKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Discriminant for JSON-RPC 2.0 request IDs."""

    case absent
    case int_id
    case str_id


@fieldwise_init
struct JsonRpcId(Copyable, Equatable, Movable, Writable):
    """JSON-RPC 2.0 `id` (absent/null, integer, or string)."""

    var kind: JsonRpcIdKind
    var int_val: Int64
    var str_val: String

    @staticmethod
    def none() -> Self:
        return Self(JsonRpcIdKind.absent, 0, String(""))

    @staticmethod
    def from_int(v: Int64) -> Self:
        return Self(JsonRpcIdKind.int_id, v, String(""))

    @staticmethod
    def from_str(v: String) -> Self:
        return Self(JsonRpcIdKind.str_id, 0, v.copy())

    def is_present(self) -> Bool:
        return self.kind != JsonRpcIdKind.absent

    def to_key(self) -> String:
        match self.kind:
            case .absent:
                return String("")
            case .int_id:
                return String("i:", self.int_val)
            case .str_id:
                return String("s:", self.str_val)

    def write_json(self, mut w: JsonWriter):
        match self.kind:
            case .absent:
                w.write_null()
            case .int_id:
                w.write_int(self.int_val)
            case .str_id:
                w.write_str(self.str_val)


enum RpcMessageKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Classification of an incoming JSON-RPC 2.0 message."""

    case parse_error
    case invalid_request
    case request
    case notification
    case response


@fieldwise_init
struct DecodedRpcMessage(Copyable, Movable):
    """Parsed JSON-RPC 2.0 envelope with retained `JsonDoc`."""

    var kind: RpcMessageKind
    var id: JsonRpcId
    var method: String
    var params_node: Int
    var doc: JsonDoc
    var error_message: String


@fieldwise_init
struct TextDocumentContentChange(Copyable, Movable):
    """Single LSP `TextDocumentContentChangeEvent` (incremental range or full text).
    """

    var range: Optional[LspRange]
    var text: String


@fieldwise_init
struct DidOpenParams(Copyable, Movable):
    """Decoded `textDocument/didOpen` parameters."""

    var uri: String
    var language_id: String
    var version: Optional[Int64]
    var text: String


@fieldwise_init
struct DidChangeParams(Copyable, Movable):
    """Decoded `textDocument/didChange` parameters."""

    var uri: String
    var version: Optional[Int64]
    var changes: List[TextDocumentContentChange]


@fieldwise_init
struct WatchedFileEvent(Copyable, Movable):
    """Single `workspace/didChangeWatchedFiles` event (`1`=Created, `2`=Changed, `3`=Deleted).
    """

    var uri: String
    var change_type: Int


def _hex_val(b: UInt8) -> Int:
    if b >= UInt8(48) and b <= UInt8(57):
        return Int(b - UInt8(48))
    if b >= UInt8(65) and b <= UInt8(70):
        return Int(b - UInt8(65)) + 10
    if b >= UInt8(97) and b <= UInt8(102):
        return Int(b - UInt8(97)) + 10
    return -1


def _hex_upper_char(n: UInt8) -> UInt8:
    if n < UInt8(10):
        return UInt8(48) + n
    return UInt8(65) + (n - UInt8(10))


def _is_uri_path_unreserved(b: UInt8) -> Bool:
    if b >= UInt8(65) and b <= UInt8(90):  # A-Z
        return True
    if b >= UInt8(97) and b <= UInt8(122):  # a-z
        return True
    if b >= UInt8(48) and b <= UInt8(57):  # 0-9
        return True
    return (
        b == UInt8(0x2F)  # '/'
        or b == UInt8(0x2D)  # '-'
        or b == UInt8(0x2E)  # '.'
        or b == UInt8(0x5F)  # '_'
        or b == UInt8(0x7E)  # '~'
        or b == UInt8(0x3A)  # ':'
    )


def percent_decode(text: String) -> String:
    """Percent-decode `%XX` sequences into a valid UTF-8 `String` (zero aborts).
    """
    var bs = text.as_bytes()
    var n = len(bs)
    var out = List[UInt8](capacity=n)
    var i = 0
    while i < n:
        if bs[i] == UInt8(0x25) and i + 2 < n:  # '%'
            var hi = _hex_val(bs[i + 1])
            var lo = _hex_val(bs[i + 2])
            if hi >= 0 and lo >= 0:
                out.append(UInt8((hi << 4) | lo))
                i += 3
                continue
        out.append(bs[i])
        i += 1
    return bytes_to_lossy_utf8(ImmSpan(out))


def percent_encode_path(path: String) -> String:
    """Percent-encode a POSIX path for inclusion in a `file://` URI."""
    var bs = path.as_bytes()
    var n = len(bs)
    var out = List[UInt8](capacity=n + 16)
    for i in range(n):
        var b = bs[i]
        if _is_uri_path_unreserved(b):
            out.append(b)
        else:
            out.append(UInt8(0x25))  # '%'
            out.append(_hex_upper_char((b >> 4) & UInt8(0x0F)))
            out.append(_hex_upper_char(b & UInt8(0x0F)))
    return bytes_to_lossy_utf8(ImmSpan(out))


def is_mojoc_uri(uri: String) -> Bool:
    return uri.startswith("mojoc://")


def uri_to_fs_path(uri: String) -> Optional[String]:
    """Convert a `file://` URI (with percent-decoding) to a local filesystem path.

    Returns `None` for non-`file://` URIs (e.g. `mojoc://...`).
    """
    if uri.startswith("file://localhost/"):
        var rest = String(uri[byte=16:])
        return percent_decode(rest)
    if uri.startswith("file:///"):
        var rest = String(uri[byte=7:])
        return percent_decode(rest)
    if uri.startswith("file://"):
        var rest = String(uri[byte=7:])
        if rest.byte_length() > 0 and rest.as_bytes()[0] == UInt8(0x2F):
            return percent_decode(rest)
    return None


def fs_path_to_uri(path: String) -> String:
    """Convert a local filesystem path to a percent-encoded `file://` URI."""
    if path.startswith("file://") or path.startswith("mojoc://"):
        return path.copy()
    var encoded = percent_encode_path(path)
    if encoded.byte_length() > 0 and encoded.as_bytes()[0] == UInt8(0x2F):
        return String("file://", encoded)
    return String("file:///", encoded)


@inline(.never)
def apply_content_changes(
    source: String, changes: List[TextDocumentContentChange]
) -> String:
    """Apply LSP `contentChanges` (both full-document and UTF-16 incremental range edits).
    """
    var cur = source.copy()
    for i in range(len(changes)):
        ref ch = changes[i]
        if case .some(rng) = ch.range:
            var li = FileLineIndex(cur)
            var cur_len = cur.byte_length()
            var start_b = Int(li.byte_offset_from_utf16(cur, rng.start))
            var end_b = Int(li.byte_offset_from_utf16(cur, rng.end))
            if start_b < 0:
                start_b = 0
            if start_b > cur_len:
                start_b = cur_len
            if end_b < start_b:
                end_b = start_b
            if end_b > cur_len:
                end_b = cur_len
            var next_src = String("")
            if start_b > 0:
                next_src += cur[byte=0:start_b]
            next_src += ch.text
            if end_b < cur_len:
                next_src += cur[byte=end_b:cur_len]
            cur = next_src^
        else:
            cur = ch.text.copy()
    return cur^


def _decode_rpc_id(doc: JsonDoc, node_id: Int) -> Tuple[Bool, JsonRpcId]:
    var k = doc.kind_of(node_id)
    if k == JsonKind.integer:
        return (True, JsonRpcId.from_int(doc.as_int(node_id).or_else(0)))
    if k == JsonKind.string:
        return (
            True,
            JsonRpcId.from_str(doc.as_string(node_id).or_else(String(""))),
        )
    if k == JsonKind.null:
        return (True, JsonRpcId.none())
    return (False, JsonRpcId.none())


@inline(.never)
def decode_jsonrpc_message(text: String) -> DecodedRpcMessage:
    """Decode raw JSON text into a `DecodedRpcMessage` without ever raising or aborting.
    """
    var parsed = JsonDoc.parse(text)
    if not parsed.ok:
        return DecodedRpcMessage(
            kind=RpcMessageKind.parse_error,
            id=JsonRpcId.none(),
            method=String(""),
            params_node=-1,
            doc=JsonDoc(),
            error_message=parsed.error_message.copy(),
        )
    var doc = parsed.doc.copy()
    var root = doc.root
    if doc.kind_of(root) != JsonKind.object:
        return DecodedRpcMessage(
            kind=RpcMessageKind.invalid_request,
            id=JsonRpcId.none(),
            method=String(""),
            params_node=-1,
            doc=doc^,
            error_message=String("JSON-RPC message must be a JSON object"),
        )

    var rpc_id = JsonRpcId.none()
    var has_id = False
    if case .some(id_node) = doc.obj_get(root, "id"):
        var dec = _decode_rpc_id(doc, id_node)
        if not dec[0]:
            return DecodedRpcMessage(
                kind=RpcMessageKind.invalid_request,
                id=JsonRpcId.none(),
                method=String(""),
                params_node=-1,
                doc=doc^,
                error_message=String(
                    "JSON-RPC 'id' must be number, string, or null"
                ),
            )
        rpc_id = dec[1].copy()
        has_id = True

    var params_node = doc.obj_get(root, "params").or_else(-1)
    if case .some(m_node) = doc.obj_get(root, "method"):
        if case .some(method) = doc.as_string(m_node):
            var kind = (
                RpcMessageKind.request if has_id else RpcMessageKind.notification
            )
            return DecodedRpcMessage(
                kind=kind,
                id=rpc_id^,
                method=method.copy(),
                params_node=params_node,
                doc=doc^,
                error_message=String(""),
            )
        return DecodedRpcMessage(
            kind=RpcMessageKind.invalid_request,
            id=rpc_id^,
            method=String(""),
            params_node=-1,
            doc=doc^,
            error_message=String("JSON-RPC 'method' must be a string"),
        )

    if has_id and (
        Bool(doc.obj_get(root, "result")) or Bool(doc.obj_get(root, "error"))
    ):
        return DecodedRpcMessage(
            kind=RpcMessageKind.response,
            id=rpc_id^,
            method=String(""),
            params_node=-1,
            doc=doc^,
            error_message=String(""),
        )

    return DecodedRpcMessage(
        kind=RpcMessageKind.invalid_request,
        id=rpc_id^,
        method=String(""),
        params_node=-1,
        doc=doc^,
        error_message=String("JSON-RPC message missing 'method'"),
    )


def decode_position(doc: JsonDoc, node_id: Int) -> Optional[LspPosition]:
    if doc.kind_of(node_id) != JsonKind.object:
        return None
    var line_opt = doc.obj_get_int(node_id, "line")
    var char_opt = doc.obj_get_int(node_id, "character")
    if not line_opt or not char_opt:
        return None
    var lv = line_opt.value()
    var cv = char_opt.value()
    if lv < 0:
        lv = 0
    if cv < 0:
        cv = 0
    return LspPosition(UInt32(lv), UInt32(cv))


def decode_range(doc: JsonDoc, node_id: Int) -> Optional[LspRange]:
    if doc.kind_of(node_id) != JsonKind.object:
        return None
    var s_node = doc.obj_get(node_id, "start")
    var e_node = doc.obj_get(node_id, "end")
    if not s_node or not e_node:
        return None
    var sp = decode_position(doc, s_node.value())
    var ep = decode_position(doc, e_node.value())
    if not sp or not ep:
        return None
    return LspRange(sp.value(), ep.value())


def decode_text_doc_position(
    doc: JsonDoc, params_id: Int
) -> Optional[Tuple[String, LspPosition]]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var td_opt = doc.obj_get(params_id, "textDocument")
    var pos_opt = doc.obj_get(params_id, "position")
    if not td_opt or not pos_opt:
        return None
    var uri_opt = doc.obj_get_string(td_opt.value(), "uri")
    var pos = decode_position(doc, pos_opt.value())
    if not uri_opt or not pos:
        return None
    return (uri_opt.take(), pos.value())


def decode_did_open_params(
    doc: JsonDoc, params_id: Int
) -> Optional[DidOpenParams]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var td_opt = doc.obj_get(params_id, "textDocument")
    if not td_opt:
        return None
    var td = td_opt.value()
    var uri_opt = doc.obj_get_string(td, "uri")
    var text_opt = doc.obj_get_string(td, "text")
    if not uri_opt or not text_opt:
        return None
    var lang = doc.obj_get_string(td, "languageId").or_else(String("mojo"))
    var ver = doc.obj_get_int(td, "version")
    return DidOpenParams(uri_opt.take(), lang^, ver, text_opt.take())


def decode_did_change_params(
    doc: JsonDoc, params_id: Int
) -> Optional[DidChangeParams]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var td_opt = doc.obj_get(params_id, "textDocument")
    var cc_opt = doc.obj_get(params_id, "contentChanges")
    if not td_opt or not cc_opt:
        return None
    var uri_opt = doc.obj_get_string(td_opt.value(), "uri")
    if not uri_opt:
        return None
    var ver = doc.obj_get_int(td_opt.value(), "version")
    var cc_id = cc_opt.value()
    if doc.kind_of(cc_id) != JsonKind.array:
        return None
    var n = doc.arr_len(cc_id)
    var changes = List[TextDocumentContentChange](capacity=n)
    for i in range(n):
        var item = doc.arr_get(cc_id, i)
        if doc.kind_of(item) != JsonKind.object:
            continue
        var txt_opt = doc.obj_get_string(item, "text")
        if not txt_opt:
            continue
        var rng_opt: Optional[LspRange] = None
        if case .some(rn) = doc.obj_get(item, "range"):
            rng_opt = decode_range(doc, rn)
        changes.append(TextDocumentContentChange(rng_opt, txt_opt.take()))
    return DidChangeParams(uri_opt.take(), ver, changes^)


def decode_did_close_uri(doc: JsonDoc, params_id: Int) -> Optional[String]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    if case .some(td) = doc.obj_get(params_id, "textDocument"):
        return doc.obj_get_string(td, "uri")
    return None


def decode_watched_file_events(
    doc: JsonDoc, params_id: Int
) -> List[WatchedFileEvent]:
    var out = List[WatchedFileEvent]()
    if doc.kind_of(params_id) != JsonKind.object:
        return out^
    var ch_opt = doc.obj_get(params_id, "changes")
    if not ch_opt:
        return out^
    var ch_id = ch_opt.value()
    if doc.kind_of(ch_id) != JsonKind.array:
        return out^
    var n = doc.arr_len(ch_id)
    for i in range(n):
        var ev = doc.arr_get(ch_id, i)
        if doc.kind_of(ev) != JsonKind.object:
            continue
        if case .some(uri) = doc.obj_get_string(ev, "uri"):
            var ctype = Int(doc.obj_get_int(ev, "type").or_else(2))
            out.append(WatchedFileEvent(uri.copy(), ctype))
    return out^


def decode_cancel_id(doc: JsonDoc, params_id: Int) -> JsonRpcId:
    if doc.kind_of(params_id) != JsonKind.object:
        return JsonRpcId.none()
    if case .some(id_node) = doc.obj_get(params_id, "id"):
        var dec = _decode_rpc_id(doc, id_node)
        if dec[0]:
            return dec[1].copy()
    return JsonRpcId.none()


def decode_initialize_roots(doc: JsonDoc, params_id: Int) -> List[String]:
    """Extract filesystem workspace root directories from LSP `initialize` params.
    """
    var roots = List[String]()
    if doc.kind_of(params_id) != JsonKind.object:
        return roots^
    if case .some(wf_id) = doc.obj_get(params_id, "workspaceFolders"):
        if doc.kind_of(wf_id) == JsonKind.array:
            for i in range(doc.arr_len(wf_id)):
                var item = doc.arr_get(wf_id, i)
                if case .some(u) = doc.obj_get_string(item, "uri"):
                    if case .some(p) = uri_to_fs_path(u):
                        roots.append(p.copy())
    if case .some(ru) = doc.obj_get_string(params_id, "rootUri"):
        if case .some(p) = uri_to_fs_path(ru):
            roots.append(p.copy())
    if case .some(rp) = doc.obj_get_string(params_id, "rootPath"):
        if rp.byte_length() > 0:
            roots.append(rp.copy())
    return roots^


def encode_response_result(id: JsonRpcId, result_json: String) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"jsonrpc":"2.0","id":')
    id.write_json(w)
    w.write_raw_lit(',"result":')
    w.write_raw(result_json)
    w.write_raw_lit("}")
    return w^.take()


def encode_response_error(
    id: JsonRpcId, code: Int64, message: String
) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"jsonrpc":"2.0","id":')
    id.write_json(w)
    w.write_raw_lit(',"error":{"code":')
    w.write_int(code)
    w.write_raw_lit(',"message":')
    w.write_str(message)
    w.write_raw_lit("}}")
    return w^.take()


def encode_notification(method: StaticString, params_json: String) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"jsonrpc":"2.0","method":"')
    w.write_raw_lit(method)
    w.write_raw_lit('","params":')
    w.write_raw(params_json)
    w.write_raw_lit("}")
    return w^.take()


def encode_initialize_result(
    server_name: String = "mo-lsp", server_version: String = "0.1.0"
) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"capabilities":{"positionEncoding":"utf-16",')
    w.write_raw_lit(
        '"textDocumentSync":{"openClose":true,"change":2,"save":{"includeText":false}},'
    )
    w.write_raw_lit('"hoverProvider":true,')
    w.write_raw_lit('"definitionProvider":true,')
    w.write_raw_lit('"referencesProvider":true,')
    w.write_raw_lit(
        '"completionProvider":{"triggerCharacters":[".","("],"resolveProvider":false},'
    )
    w.write_raw_lit('"signatureHelpProvider":{"triggerCharacters":["(",","]}')
    w.write_raw_lit('},"serverInfo":{"name":')
    w.write_str(server_name)
    w.write_raw_lit(',"version":')
    w.write_str(server_version)
    w.write_raw_lit("}}")
    return w^.take()


def _write_position(mut w: JsonWriter, pos: LspPosition):
    w.write_raw_lit('{"line":')
    w.write_uint(pos.line)
    w.write_raw_lit(',"character":')
    w.write_uint(pos.col)
    w.write_raw_lit("}")


def _write_range(mut w: JsonWriter, rng: LspRange):
    w.write_raw_lit('{"start":')
    _write_position(w, rng.start)
    w.write_raw_lit(',"end":')
    _write_position(w, rng.end)
    w.write_raw_lit("}")


def _write_location(mut w: JsonWriter, loc: LspLocation):
    w.write_raw_lit('{"uri":')
    w.write_str(fs_path_to_uri(loc.file_path))
    w.write_raw_lit(',"range":')
    _write_range(w, loc.range)
    w.write_raw_lit("}")


def encode_hover(hov: LspHover) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"contents":{"kind":"markdown","value":')
    w.write_str(hov.contents)
    w.write_raw_lit("}")
    if case .some(rng) = hov.range:
        w.write_raw_lit(',"range":')
        _write_range(w, rng)
    w.write_raw_lit("}")
    return w^.take()


def encode_definition(target: LspDefinitionTarget) -> String:
    if not target.is_mojoc:
        if case .some(loc) = target.location:
            var w = JsonWriter()
            _write_location(w, loc)
            return w^.take()
        return String("null")
    if case .some(vuri) = target.virtual_uri:
        var w = JsonWriter()
        w.write_raw_lit('{"uri":')
        w.write_str(vuri)
        w.write_raw_lit(
            ',"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":0}}}'
        )
        return w^.take()
    return String("null")


def encode_references(locs: List[LspLocation]) -> String:
    var w = JsonWriter()
    w.write_raw_lit("[")
    for i in range(len(locs)):
        if i > 0:
            w.write_raw_lit(",")
        _write_location(w, locs[i])
    w.write_raw_lit("]")
    return w^.take()


def _lsp_completion_kind_code(kind: LspCompletionKind) -> Int64:
    match kind:
        case .function:
            return 3
        case .method:
            return 2
        case .struct_type:
            return 22
        case .trait_type:
            return 8
        case .enum_type:
            return 13
        case .enum_member:
            return 20
        case .field:
            return 5
        case .variable:
            return 6
        case .parameter:
            return 6
        case .constant:
            return 21
        case .module:
            return 9
        case .keyword:
            return 14


def _format_sort_text(priority: UInt8, label: String) -> String:
    var p = Int(priority)
    var prefix = String("0", p) if p < 10 else String(p)
    return String(prefix, "_", label)


def encode_completion_items(items: List[LspCompletionItem]) -> String:
    var w = JsonWriter()
    w.write_raw_lit("[")
    for i in range(len(items)):
        if i > 0:
            w.write_raw_lit(",")
        ref it = items[i]
        w.write_raw_lit('{"label":')
        w.write_str(it.label)
        w.write_raw_lit(',"kind":')
        w.write_int(_lsp_completion_kind_code(it.kind))
        if it.detail.byte_length() > 0:
            w.write_raw_lit(',"detail":')
            w.write_str(it.detail)
        if it.insert_text.byte_length() > 0:
            w.write_raw_lit(',"insertText":')
            w.write_str(it.insert_text)
        w.write_raw_lit(',"sortText":')
        w.write_str(_format_sort_text(it.sort_priority, it.label))
        if case .some(doc) = it.docstring:
            if doc.byte_length() > 0:
                w.write_raw_lit(',"documentation":{"kind":"markdown","value":')
                w.write_str(doc)
                w.write_raw_lit("}")
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def encode_signature_help(sh: LspSignatureHelp) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"signatures":[')
    for i in range(len(sh.signatures)):
        if i > 0:
            w.write_raw_lit(",")
        ref sig = sh.signatures[i]
        w.write_raw_lit('{"label":')
        w.write_str(sig.label)
        if case .some(doc) = sig.docstring:
            if doc.byte_length() > 0:
                w.write_raw_lit(',"documentation":{"kind":"markdown","value":')
                w.write_str(doc)
                w.write_raw_lit("}")
        w.write_raw_lit(',"parameters":[')
        for pi in range(len(sig.parameters)):
            if pi > 0:
                w.write_raw_lit(",")
            w.write_raw_lit('{"label":')
            w.write_str(sig.parameters[pi].label)
            w.write_raw_lit("}")
        w.write_raw_lit("]}")
    w.write_raw_lit('],"activeSignature":')
    w.write_int(Int64(sh.active_signature))
    w.write_raw_lit(',"activeParameter":')
    w.write_int(Int64(sh.active_parameter))
    w.write_raw_lit("}")
    return w^.take()


def _lsp_severity_code(sev: DiagnosticSeverity) -> Int64:
    match sev:
        case .error:
            return 1
        case .warning:
            return 2
        case .note:
            return 3


def encode_publish_diagnostics(
    uri: String,
    diags: List[LspDiagnostic],
    version: Optional[Int64] = None,
) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"uri":')
    w.write_str(uri)
    if case .some(ver) = version:
        w.write_raw_lit(',"version":')
        w.write_int(ver)
    w.write_raw_lit(',"diagnostics":[')
    for i in range(len(diags)):
        if i > 0:
            w.write_raw_lit(",")
        ref d = diags[i]
        w.write_raw_lit('{"range":')
        _write_range(w, d.range)
        w.write_raw_lit(',"severity":')
        w.write_int(_lsp_severity_code(d.severity))
        if d.code.byte_length() > 0:
            w.write_raw_lit(',"code":')
            w.write_str(d.code)
        w.write_raw_lit(',"source":"mo-lsp","message":')
        w.write_str(d.message)
        if len(d.notes) > 0:
            w.write_raw_lit(',"relatedInformation":[')
            for ni in range(len(d.notes)):
                if ni > 0:
                    w.write_raw_lit(",")
                ref note = d.notes[ni]
                w.write_raw_lit('{"location":{"uri":')
                w.write_str(fs_path_to_uri(note.file_path))
                w.write_raw_lit(',"range":')
                _write_range(w, note.range)
                w.write_raw_lit('},"message":')
                w.write_str(note.message)
                w.write_raw_lit("}")
            w.write_raw_lit("]")
        w.write_raw_lit("}")
    w.write_raw_lit("]}")
    return encode_notification("textDocument/publishDiagnostics", w^.take())


def encode_virtual_document(uri: String, content: String) -> String:
    var w = JsonWriter()
    w.write_raw_lit('{"uri":')
    w.write_str(uri)
    w.write_raw_lit(',"languageId":"mojo","content":')
    w.write_str(content)
    w.write_raw_lit("}")
    return w^.take()
