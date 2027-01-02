"""Concurrent JSON-RPC 2.0 `LspServer` loop using `transport.mojo`, `scheduler.mojo`, and `syntax_features.mojo`.

Guarantees:
- Non-blocking `perno` `AsyncPipe` stdio transport via `open_async_stdio()`.
- Hybrid `perno` `Runtime` priority scheduling (`LspScheduler`) with
  `StopSource`/`StopToken` cancellation, bounded `cancelled_ids`, and
  adaptive `75–150 ms` `TimingWheel` debounce.
- Per-request raise boundary converting failures into JSON-RPC error responses
  plus structured stderr logs — ZERO `except: pass` anywhere in `mo_v4.lsp`.
- Deterministic `--record-transcript <path>` and `--replay <path>` crash-replay.
- Exit semantics: `0` on `shutdown`+`exit` (or EOF after `shutdown`), `1` on
  `exit` without `shutdown` (per LSP spec / `exit-without-shutdown.test`) or EOF
  without `shutdown`.
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, Dict, ImmSpan, List, Optional, Set
from std.ffi import c_int, c_size_t, c_uint, external_call
from std.memory import (
    Allocation,
    ArcPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.os.path import basename, dirname, isdir, isfile, join, realpath
from std.sys import CompilationTarget, argv, inlined_assembly, stderr
from std.time import perf_counter_ns

from mo_v4.base import (
    CancelToken,
    Diagnostic,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    FileLineIndex,
    FrozenArc,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
    fnv1a_64,
    fnv1a_64_extend,
    fnv1a_64_str,
)
from mo_v4.core_ir import CoreDeclKind
from mo_v4.engine import CheckerConfig, CheckerEngine
from mo_v4.lsp.code_lens import (
    _CodeLensData,
    compute_code_lenses,
    compute_document_links,
    resolve_code_lens,
)
from mo_v4.lsp.completion import (
    AutoImportCandidate,
    CompletionCache,
    CompletionHooks,
    CompletionLocalBinding,
    compute_completions_with_ctx_snap,
    resolve_completion_item,
    resolve_completion_item_base_only,
)
from mo_v4.lsp.formatting import (
    compute_document_formatting,
    compute_linked_editing_ranges,
    compute_on_type_formatting,
    compute_range_formatting,
    discover_mojo_formatter,
)
from mo_v4.lsp.hierarchy import (
    compute_incoming_calls,
    compute_outgoing_calls_with_stubs,
    compute_type_subtypes_with_stubs,
    compute_type_supertypes_with_stubs,
    prepare_call_hierarchy_with_stubs,
    prepare_type_hierarchy_with_stubs,
)
from mo_v4.lsp.json import (
    Json,
    JsonWriter,
    KindTag,
    LSP_JSON_LIMITS,
    bytes_to_lossy_utf8,
    json_get_array,
    json_get_bool,
    json_get_i64,
    json_get_object,
    json_get_str,
    parse_lsp_json_strict,
    serialize_json_view,
    to_json,
    try_from_json,
)
from mo_v4.lsp.notebook import (
    NotebookCellDiagSlice,
    OpenNotebook,
    partition_diagnostics_by_cell,
)
from mo_v4.lsp.protocol import (
    CodeActionParams,
    CompletionParams,
    DecodedRpcMessage,
    DidChangeParams,
    DidOpenParams,
    DidSaveParams,
    DocumentDiagnosticParams,
    DocumentFormattingParams,
    DocumentOnTypeFormattingParams,
    DocumentRangeFormattingParams,
    DocumentSymbolTree,
    NotebookDidChangeParams,
    NotebookDidCloseParams,
    NotebookDidOpenParams,
    NotebookDidSaveParams,
    ReferenceParams,
    RenameParams,
    SemanticTokensDeltaParams,
    SemanticTokensRangeParams,
    WatchedFileEvent,
    ERR_INTERNAL_ERROR,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    ERR_REQUEST_CANCELLED,
    ERR_SERVER_NOT_INITIALIZED,
    InitializeClientCaps,
    JsonRpcId,
    LSP_DIAG_TAG_DEPRECATED,
    LSP_DIAG_TAG_UNNECESSARY,
    LSP_SYM_CONSTANT,
    LSP_SYM_ENUM,
    LSP_SYM_FUNCTION,
    LSP_SYM_INTERFACE,
    LSP_SYM_STRUCT,
    LSP_SYM_TYPE_PARAMETER,
    LSP_SYM_VARIABLE,
    LSP_WATCH_CREATED,
    LSP_WATCH_DELETED,
    LspCallHierarchyIncomingCall,
    LspCallHierarchyItem,
    LspCallHierarchyOutgoingCall,
    LspCodeLens,
    LspCompletionItem,
    LspDiagnostic,
    LspDiagnosticsResult,
    LspDocumentHighlight,
    LspDocumentLink,
    LspDocumentSymbolNode,
    LspFnSigSummary,
    LspFoldingRange,
    LspFormattingOptions,
    LspHover,
    LspInlayHint,
    LspInlayHintLabelPart,
    LspLinkedEditingRanges,
    LspLocation,
    LspMemberSummary,
    LspPrepareRenameResult,
    LspSemanticSnapshot,
    LspSymbolSummary,
    LspTextEdit,
    LspTypeHierarchyItem,
    LspWorkspaceEdit,
    LspWorkspaceFolder,
    LspWorkspaceSymbol,
    RpcMessageKind,
    SemanticTokens,
    TextDocumentContentChange,
    WorkspaceDocumentDiagnosticReport,
    WorkspaceFoldersChangeEvent,
    apply_content_changes,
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
    decode_initialize_client_caps,
    decode_initialize_roots,
    decode_inlay_hint_params,
    decode_inlay_hint_resolve,
    decode_jsonrpc_message,
    decode_notebook_did_change,
    decode_notebook_did_close,
    decode_notebook_did_open,
    decode_notebook_did_save,
    decode_range,
    decode_reference_params,
    decode_rename_params,
    decode_semantic_tokens_delta_params,
    decode_semantic_tokens_range_params,
    decode_selection_range_params,
    decode_text_doc_position,
    decode_text_doc_uri,
    decode_type_hierarchy_item,
    decode_watched_file_events,
    decode_workspace_diagnostic_params,
    decode_workspace_symbol_query,
    encode_call_hierarchy_incoming_calls,
    encode_call_hierarchy_items,
    encode_call_hierarchy_outgoing_calls,
    encode_code_actions,
    encode_code_lens,
    encode_code_lens_refresh_request,
    encode_code_lenses,
    encode_completion_item,
    encode_completion_list,
    encode_definition,
    encode_diagnostic_refresh_request,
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
    encode_response_error,
    encode_response_result,
    encode_selection_ranges,
    encode_semantic_tokens,
    encode_semantic_tokens_delta,
    encode_semantic_tokens_refresh_request,
    encode_signature_help,
    encode_text_edits,
    encode_type_hierarchy_items,
    encode_virtual_document,
    encode_work_done_progress_create,
    encode_workspace_diagnostic_report,
    encode_workspace_edit,
    encode_workspace_symbols,
    fs_path_to_uri,
    is_mojoc_uri,
    uri_to_fs_path,
)
from mo_v4.lsp.scheduler import (
    CANCEL_NONE,
    CANCEL_REQUESTED,
    LspScheduler,
    cancel_error_code,
    classify_method_priority,
)
from mo_v4.lsp.semantic_features import (
    WorkspaceFileDoc,
    _InlayHintData,
    build_mention_index_snapshot,
    classify_diag_tags,
    collect_match_diagnostics,
    collect_unused_symbol_diagnostics,
    compute_code_actions,
    compute_document_highlight,
    compute_implementation_with_ctx,
    compute_inlay_hints,
    compute_lsp_module_name,
    compute_rename_with_ctx,
    compute_signature_help_with_ctx_snap,
    compute_type_definition_with_ctx,
    compute_workspace_references_with_ctx,
    prepare_rename_with_ctx,
    resolve_inlay_hint,
)
from mo_v4.lsp.syntax_features import (
    MlSpansIndex,
    SemanticTokensCache,
    build_diagnostics_result,
    build_ml_spans_index,
    build_workspace_diag_entry,
    collect_file_workspace_symbols,
    collect_syntax_diagnostics,
    compute_definition_l1_snap,
    compute_document_symbols,
    compute_folding_ranges,
    compute_hover_l1_snap,
    compute_selection_ranges,
    compute_workspace_symbols,
)
from mo_v4.lsp.transport import (
    LspFrameDecoder,
    TransportStatus,
    encode_lsp_frame_bytes,
    open_async_stdio,
)
from mo_v4.lsp.workspace_config import (
    BaseImageLoadResult,
    LspRuntimeSettings,
    _compute_moimg_cache_info,
    _is_excluded_path,
    discover_include_roots_o1,
    discover_mojo_cli_path,
    discover_std_mojoc_path,
    load_or_build_base_image_at_path,
    load_workspace_config_file_with_error,
    merge_settings_precedence,
    run_doctor,
)
from mo_v4.mojoc_base import (
    FrozenBaseImage,
    posix_getenv,
)
from mo_v4.mojoc_base.mmap import (
    O_CLOEXEC,
    O_CREAT,
    O_RDONLY,
    O_TRUNC,
    O_WRONLY,
    SEEK_END,
    posix_close,
    posix_lseek,
    posix_open,
    posix_read,
    posix_write,
)
from mo_v4.mojoc_base.mpkg import safe_normpath
from mo_v4.resolve import (
    ResolverContext,
    list_module_files_impl,
    module_scope,
    resolve_path,
)
from mo_v4.sema_expr import FileSemaTables
from mo_v4.sig import (
    DeclSignature,
    VariadicKind,
    decl_signature,
    print_decl_signature,
)
from mo_v4.syntax import (
    FLAG_HAS_ERROR,
    FLAG_HAS_LEX_ERROR,
    FLAG_UNCLOSED_STR,
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemKind,
    ItemTree,
    PARSE_FULL,
    PARSE_LAZY_DECL,
    PARSE_STRUCTURED,
    SyntaxDiagnostic,
    SyntaxKind,
    compute_header_hash,
    count_newlines,
    extract_item_tree_from_tree,
    parse_source,
    reparse_edit,
    tokenize_range,
)
from mo_v4.vfs import OsFileSystem, VfsStore
from perno import FiberIo, RuntimeConfig, run as perno_run
from perno.proactor import DefaultProactor
from perno.spi import ProactorConfig
from perno.sys.posix import errno_val
from perno.sys.thread import Thread

comptime MO_LSP_V4_VERSION: StaticString = "0.4.0"
comptime LOG_LEVEL_ERROR: Int = 0
comptime LOG_LEVEL_WARN: Int = 1
comptime LOG_LEVEL_INFO: Int = 2
comptime LOG_LEVEL_DEBUG: Int = 3


def parse_log_level(raw: String) -> Optional[Int]:
    """Parse `--log-level` value (`error`, `warn`, `info`, `debug`)."""
    if raw == "error":
        return LOG_LEVEL_ERROR
    if raw == "warn":
        return LOG_LEVEL_WARN
    if raw == "info":
        return LOG_LEVEL_INFO
    if raw == "debug":
        return LOG_LEVEL_DEBUG
    return None


def _log_level_rank(level: StaticString) -> Int:
    if level == "fatal" or level == "error":
        return LOG_LEVEL_ERROR
    if level == "warn":
        return LOG_LEVEL_WARN
    if level == "info":
        return LOG_LEVEL_INFO
    if level == "debug":
        return LOG_LEVEL_DEBUG
    return LOG_LEVEL_WARN


# ---------------------------------------------------------------------------
# Structured stderr logger & transcript POSIX helpers
# ---------------------------------------------------------------------------


def _log_stderr(
    level: StaticString,
    method: String,
    req_id: String,
    detail: String,
    min_level: Int = LOG_LEVEL_WARN,
):
    if _log_level_rank(level) > min_level:
        return
    print(
        "[mo-lsp] level=",
        level,
        " method=",
        method,
        " id=",
        req_id,
        " detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


def _is_config_filename(name: String) -> Bool:
    return (
        name == "mo-lsp.json"
        or name == ".mo-lsp.json"
        or name == "pixi.toml"
        or name == "mojoproject.toml"
        or name == "pyproject.toml"
    )


def _sym_kind_to_core_decl_kind(sym_kind: Int) -> Optional[UInt8]:
    if sym_kind == LSP_SYM_FUNCTION:
        return CoreDeclKind.FN.code
    if sym_kind == LSP_SYM_STRUCT:
        return CoreDeclKind.STRUCT.code
    if sym_kind == LSP_SYM_INTERFACE:
        return CoreDeclKind.TRAIT.code
    if sym_kind == LSP_SYM_ENUM:
        return CoreDeclKind.ENUM.code
    if sym_kind == LSP_SYM_CONSTANT:
        return CoreDeclKind.GLOBAL.code
    if sym_kind == LSP_SYM_TYPE_PARAMETER:
        return CoreDeclKind.ALIAS.code
    if sym_kind == LSP_SYM_VARIABLE:
        return CoreDeclKind.GLOBAL.code
    return None


def _rewrite_lens_data(
    kind: String,
    uri: String,
    pos: LspPosition,
    name: String,
    version: Int64,
) -> String:
    return to_json(
        _CodeLensData(
            Int64(pos.col),
            kind.copy(),
            Int64(pos.line),
            name.copy(),
            uri.copy(),
            Optional(version),
        )
    )


def _rewrite_inlay_data_uri(data_json: String, new_uri: String) -> String:
    var res = parse_lsp_json_strict(data_json)
    if res.is_err():
        var err = res^.unsafe_take_error()
        _ = String(err)
        return data_json.copy()
    var doc = res^.unsafe_take_value()
    var root = doc.root()
    if root.kind() != KindTag.object:
        return data_json.copy()
    var w = JsonWriter(
        capacity=data_json.byte_length() + new_uri.byte_length() + 24
    )
    w.write_raw_lit("{")
    var saw_uri = False
    var count = 0
    if case .some(obj) = root.as_object():
        for raw_k, val in obj.items():
            var k = String(raw_k)
            if count > 0:
                w.write_raw_lit(",")
            w.write_str(k)
            w.write_raw_lit(":")
            if k == "uri":
                w.write_str(new_uri)
                saw_uri = True
            else:
                w.write_raw(serialize_json_view(val))
            count += 1
    if not saw_uri:
        if count > 0:
            w.write_raw_lit(",")
        w.write_raw_lit('"uri":')
        w.write_str(new_uri)
    w.write_raw_lit("}")
    return w^.take()


def _rewrite_completion_data_uri(
    data_json: String,
    doc_uri: String,
    cell_uri: String,
    virtual_to_notebook: Dict[String, String],
) -> String:
    """Rewrite `"uri"` in completion item `data` to `cell_uri` only if already present and matching a virtual notebook URI.
    """
    if data_json.byte_length() == 0 or not ('"uri"' in data_json):
        return data_json.copy()
    var res = parse_lsp_json_strict(data_json)
    if res.is_err():
        var err = res^.unsafe_take_error()
        _ = String(err)
        return data_json.copy()
    var doc = res^.unsafe_take_value()
    var root = doc.root()
    if root.kind() != KindTag.object:
        return data_json.copy()
    var uri_idx = -1
    var uri_matches = False
    if case .some(obj) = root.as_object():
        var i = 0
        for raw_k, val in obj.items():
            if String(raw_k) == "uri":
                var uv = val.as_string().or_else(String(""))
                uri_idx = i
                uri_matches = uv == doc_uri or uv in virtual_to_notebook
            i += 1
    if uri_idx < 0 or not uri_matches:
        return data_json.copy()
    var w = JsonWriter(
        capacity=data_json.byte_length() + cell_uri.byte_length() + 16
    )
    w.write_raw_lit("{")
    if case .some(obj) = root.as_object():
        var i = 0
        for raw_k, val in obj.items():
            if i > 0:
                w.write_raw_lit(",")
            w.write_str(String(raw_k))
            w.write_raw_lit(":")
            if i == uri_idx:
                w.write_str(cell_uri)
            else:
                w.write_raw(serialize_json_view(val))
            i += 1
    w.write_raw_lit("}")
    return w^.take()


def _ascii_subseq_match_ci(needle_lower: String, hay: String) -> Bool:
    var nb = needle_lower.as_bytes()
    var hb = hay.as_bytes()
    var nl = len(nb)
    var hl = len(hb)
    if nl == 0:
        return True
    if nl > hl:
        return False
    var ni = 0
    for hi in range(hl):
        var c = hb[hi]
        if c >= UInt8(ord("A")) and c <= UInt8(ord("Z")):
            c += UInt8(32)
        if c == nb[ni]:
            ni += 1
            if ni == nl:
                return True
    return False


def _ascii_lower_simple(s: String) -> String:
    var bs = s.as_bytes()
    var out = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        var c = bs[i]
        if c >= UInt8(ord("A")) and c <= UInt8(ord("Z")):
            out.append(c + UInt8(32))
        else:
            out.append(c)
    return String(unsafe_from_utf8=Span(out))


def _auto_import_cursor_prefix(
    src: String, line_index: FileLineIndex, pos: LspPosition
) -> String:
    """Return cursor identifier prefix (>= 2 bytes) in a non-dot, non-import context, else empty.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return String("")
    var off = Int(off_opt.value())
    var bs = src.as_bytes()
    var n = len(bs)
    if off <= 0 or off > n:
        return String("")
    var i = off
    var ident_len = 0
    while i > 0:
        var b = bs[i - 1]
        var is_id = (
            (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
            or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
            or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
            or b == UInt8(ord("_"))
        )
        if not is_id:
            break
        i -= 1
        ident_len += 1
    if ident_len < 2:
        return String("")
    var j = i
    while j > 0 and (
        bs[j - 1] == UInt8(ord(" ")) or bs[j - 1] == UInt8(ord("\t"))
    ):
        j -= 1
    if j > 0 and bs[j - 1] == UInt8(ord(".")):
        return String("")
    var line_start = i
    while line_start > 0 and bs[line_start - 1] != UInt8(ord("\n")):
        line_start -= 1
    var k = line_start
    while k < off and (bs[k] == UInt8(ord(" ")) or bs[k] == UInt8(ord("\t"))):
        k += 1
    if k + 7 <= off and String(src[byte = k : k + 7]) == "import ":
        return String("")
    if k + 5 <= off and String(src[byte = k : k + 5]) == "from ":
        return String("")
    return String(src[byte=i:off])


def _looks_like_auto_import_context(
    src: String, line_index: FileLineIndex, pos: LspPosition
) -> Bool:
    """Fast O(prefix) check: True when cursor is on a non-dot, non-import identifier >= 2 bytes.
    """
    var off_opt = line_index.try_byte_offset_from_utf16(src, pos)
    if not off_opt:
        return False
    var off = Int(off_opt.value())
    var bs = src.as_bytes()
    var n = len(bs)
    if off <= 0 or off > n:
        return False
    var i = off
    var ident_len = 0
    while i > 0:
        var b = bs[i - 1]
        var is_id = (
            (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
            or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
            or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
            or b == UInt8(ord("_"))
        )
        if not is_id:
            break
        i -= 1
        ident_len += 1
    if ident_len < 2:
        return False
    var j = i
    while j > 0 and (
        bs[j - 1] == UInt8(ord(" ")) or bs[j - 1] == UInt8(ord("\t"))
    ):
        j -= 1
    if j > 0 and bs[j - 1] == UInt8(ord(".")):
        return False
    # Skip import lines (`import ...` / `from ... import ...`).
    var line_start = i
    while line_start > 0 and bs[line_start - 1] != UInt8(ord("\n")):
        line_start -= 1
    var k = line_start
    while k < off and (bs[k] == UInt8(ord(" ")) or bs[k] == UInt8(ord("\t"))):
        k += 1
    if k + 7 <= off and String(src[byte = k : k + 7]) == "import ":
        return False
    if k + 5 <= off and String(src[byte = k : k + 5]) == "from ":
        return False
    return True


def _ca_wants_quickfix_or_fixall(only_kinds: List[String]) -> Bool:
    if len(only_kinds) == 0:
        return True
    for i in range(len(only_kinds)):
        var k = only_kinds[i]
        if (
            k == "quickfix"
            or k.startswith("quickfix.")
            or k == "source.fixAll"
            or k.startswith("source.fixAll.")
        ):
            return True
    return False


struct _TranscriptRecorder(Deinitable, not Movable):
    """Records inbound LSP framed messages verbatim for deterministic `--replay`.
    """

    var fd: c_int
    var path: String

    def __init__(out self):
        self.fd = c_int(-1)
        self.path = String("")

    def __init__(out self, path: String) raises:
        self.fd = c_int(-1)
        self.path = path
        if path.byte_length() == 0:
            return
        var fd = posix_open(
            path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, c_int(0o644)
        )
        if fd < 0:
            raise Error(
                String("failed to open transcript file for write: ", path)
            )
        self.fd = fd

    def close(mut self):
        if self.fd >= 0:
            _ = posix_close(self.fd)
            self.fd = c_int(-1)

    def __deinit__(deinit self):
        if self.fd >= 0:
            _ = posix_close(self.fd)

    def record_payload(mut self, payload: String):
        if self.fd < 0:
            return
        var frame = encode_lsp_frame_bytes(payload.as_bytes())
        var total = len(frame)
        var off = 0
        while off < total:
            var addr = Int(frame.unsafe_ptr()) + off
            var n = posix_write(
                self.fd,
                MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=addr
                ),
                total - off,
            )
            if n <= 0:
                _log_stderr(
                    "error",
                    String("transcript"),
                    String("-"),
                    String("short write to transcript ", self.path),
                )
                break
            off += n


def _read_file_bytes(path: String) raises -> List[UInt8]:
    var fd = posix_open(path, O_RDONLY | O_CLOEXEC, c_int(0))
    if fd < 0:
        raise Error(String("failed to open file: ", path))
    var out = List[UInt8]()
    var chunk = List[UInt8](length=16384, fill=UInt8(0))
    while True:
        var addr = Int(chunk.unsafe_ptr())
        var n = posix_read(
            fd,
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=addr
            ),
            len(chunk),
        )
        if n < 0:
            _ = posix_close(fd)
            raise Error(String("failed to read file: ", path))
        if n == 0:
            break
        for i in range(n):
            out.append(chunk[i])
    _ = len(chunk)
    _ = posix_close(fd)
    return out^


# ---------------------------------------------------------------------------
# POSIX sync primitives & thread-safe framed stdout writer
# ---------------------------------------------------------------------------


@fieldwise_init
struct _PollFd(Copyable, Movable, TrivialRegisterPassable):
    var fd: c_int
    var events: Int16
    var revents: Int16


comptime _POLLOUT: Int16 = Int16(4)
comptime _EINTR: Int32 = Int32(4)
comptime _EAGAIN: Int32 = Int32(35) if CompilationTarget.is_macos() else Int32(
    11
)
comptime _MAX_FILE_ENGINES: Int = 8
comptime MAX_VIRTUAL_DOCS: Int = 256


@inline(.always)
def _pt_mutex_init(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
    return external_call["pthread_mutex_init", c_int](m, null_attr)


@inline(.always)
def _pt_mutex_destroy(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    return external_call["pthread_mutex_destroy", c_int](m)


@inline(.always)
def _pt_mutex_lock(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    return external_call["pthread_mutex_lock", c_int](m)


@inline(.always)
def _pt_mutex_unlock(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    return external_call["pthread_mutex_unlock", c_int](m)


@inline(.always)
def _pt_cond_init(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
    return external_call["pthread_cond_init", c_int](c, null_attr)


@inline(.always)
def _pt_cond_destroy(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    return external_call["pthread_cond_destroy", c_int](c)


@inline(.always)
def _pt_cond_wait(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_cond_wait", c_int](c, m)


@inline(.always)
def _pt_cond_broadcast(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    return external_call["pthread_cond_broadcast", c_int](c)


@inline(.always)
def _pt_cond_signal(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    return external_call["pthread_cond_signal", c_int](c)


@inline(.always)
def _posix_poll(
    fds: MutPointer[_PollFd, MutUnsafeUntrackedOrigin],
    nfds: UInt64,
    timeout_ms: c_int,
) -> c_int:
    var ptr = fds.unsafe_bitcast[NoneType]()
    comptime if CompilationTarget.is_macos():
        return external_call["poll", c_int](ptr, c_uint(nfds), timeout_ms)
    else:
        return external_call["poll", c_int](ptr, c_size_t(nfds), timeout_ms)


struct _PtMutex(Defaultable, Deinitable, not Movable):
    var _buf: Array[UInt64, 8]
    var _init: Bool

    def __init__(out self):
        self._buf = Array[UInt64, 8](fill=UInt64(0))
        self._init = False

    def init(mut self):
        if not self._init:
            var rc = _pt_mutex_init(self.raw_ptr())
            if rc != 0:
                _log_stderr(
                    "error",
                    String("pthread_mutex_init"),
                    String("-"),
                    String("rc=", rc),
                )
            else:
                self._init = True

    def raw_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._buf.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def lock(mut self):
        _ = _pt_mutex_lock(self.raw_ptr())

    def unlock(mut self):
        _ = _pt_mutex_unlock(self.raw_ptr())

    def __deinit__(deinit self):
        if self._init:
            _ = _pt_mutex_destroy(
                self._buf.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )


struct _PtCond(Defaultable, Deinitable, not Movable):
    var _buf: Array[UInt64, 8]
    var _init: Bool

    def __init__(out self):
        self._buf = Array[UInt64, 8](fill=UInt64(0))
        self._init = False

    def init(mut self):
        if not self._init:
            var rc = _pt_cond_init(self.raw_ptr())
            if rc != 0:
                _log_stderr(
                    "error",
                    String("pthread_cond_init"),
                    String("-"),
                    String("rc=", rc),
                )
            else:
                self._init = True

    def raw_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._buf.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def wait(mut self, mut mu: _PtMutex):
        _ = _pt_cond_wait(self.raw_ptr(), mu.raw_ptr())

    def signal(mut self):
        _ = _pt_cond_signal(self.raw_ptr())

    def broadcast(mut self):
        _ = _pt_cond_broadcast(self.raw_ptr())

    def __deinit__(deinit self):
        if self._init:
            _ = _pt_cond_destroy(
                self._buf.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )


def _write_all_fd1(payload: String) -> Bool:
    """Write one framed LSP payload to stdout (FD 1), handling `EAGAIN`/`EINTR`.
    """
    var frame = encode_lsp_frame_bytes(payload.as_bytes())
    var total = len(frame)
    var off = 0
    while off < total:
        var addr = Int(frame.unsafe_ptr()) + off
        var n = posix_write(
            c_int(1),
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=addr
            ),
            total - off,
        )
        if n > 0:
            off += n
            continue
        if n < 0:
            var e = errno_val()
            if e == _EINTR:
                continue
            if e == _EAGAIN:
                var pfd_raw = List[Int32](length=2, fill=Int32(0))
                pfd_raw[0] = c_int(1)
                pfd_raw[1] = Int32(_POLLOUT)
                var pfd_ptr = (
                    pfd_raw.unsafe_ptr()
                    .unsafe_bitcast[_PollFd]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _ = _posix_poll(pfd_ptr, UInt64(1), c_int(50))
                _ = len(pfd_raw)
                continue
            _log_stderr(
                "error",
                String("stdout"),
                String("-"),
                String("write failed errno=", e),
            )
            return False
        _log_stderr(
            "error",
            String("stdout"),
            String("-"),
            String("write returned 0 bytes"),
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Fast tracked incremental content changes & working_dir helper
# ---------------------------------------------------------------------------


def _resolve_file_working_dir_lsp(vfs: VfsStore, file_path: String) -> String:
    """Return canonical parent directory of `file_path`, matching `driver.mojo`.
    """
    if file_path.byte_length() == 0 or file_path.startswith("<"):
        return String("")
    var fdir = dirname(file_path)
    if fdir.byte_length() == 0:
        fdir = dirname(vfs.normalize_path(file_path))
    if fdir.byte_length() == 0:
        return String("")
    return vfs.normalize_path(fdir)


def _apply_content_changes_tracked(
    source: String,
    line_index: FileLineIndex,
    changes: List[TextDocumentContentChange],
) -> Tuple[String, Bool, Int, Int, String]:
    """Apply LSP edits, preserving byte range when there is a single ranged edit.
    """
    if len(changes) == 1:
        ref ch = changes[0]
        if case .some(rng) = ch.range:
            var cur_bs = source.as_bytes()
            var cur_len = len(cur_bs)
            var start_b = Int(
                line_index.byte_offset_from_utf16(source, rng.start)
            )
            var end_b = Int(line_index.byte_offset_from_utf16(source, rng.end))
            if start_b < 0:
                start_b = 0
            if start_b > cur_len:
                start_b = cur_len
            if end_b < start_b:
                end_b = start_b
            if end_b > cur_len:
                end_b = cur_len
            var ins_bs = ch.text.as_bytes()
            var out = List[UInt8](
                capacity=start_b + len(ins_bs) + (cur_len - end_b)
            )
            if start_b > 0:
                out.extend(cur_bs[0:start_b])
            if len(ins_bs) > 0:
                out.extend(ins_bs)
            if end_b < cur_len:
                out.extend(cur_bs[end_b:cur_len])
            var start_on_boundary = start_b == cur_len or (
                cur_bs[start_b] & UInt8(0xC0)
            ) != UInt8(0x80)
            var end_on_boundary = end_b == cur_len or (
                cur_bs[end_b] & UInt8(0xC0)
            ) != UInt8(0x80)
            var updated = String(unsafe_from_utf8=out) if (
                start_on_boundary and end_on_boundary
            ) else bytes_to_lossy_utf8(ImmSpan(out))
            return (
                updated^,
                True,
                start_b,
                end_b,
                ch.text.copy(),
            )
    return (apply_content_changes(source, changes), False, 0, 0, String(""))


# ---------------------------------------------------------------------------
# Incremental top-level / method body checking via cached `FileSemaTables`
# ---------------------------------------------------------------------------


@fieldwise_init
struct _StubSlot(Copyable, Movable):
    var root_child_idx: Int
    var container_idx: Int
    var direct_method_idx: Int
    var item_start_byte: UInt32
    var item_end_byte: UInt32
    var blk_start_byte: UInt32
    var blk_end_byte: UInt32
    var start_line: UInt32
    var end_line: UInt32
    var body_indent: Int
    var header_hash: UInt64
    var body_hash: UInt64
    var hdr_handle: GreenHandle
    var blk_handle: GreenHandle
    var can_stub: Bool
    var blk_has_err_flag: Bool
    var blk_ends_with_nl: Bool


struct _StubSnapshot(Copyable, Movable):
    var slots: List[_StubSlot]
    var root_handles: List[GreenHandle]
    var root_line_ranges: List[Tuple[UInt32, UInt32]]
    var container_offsets: Dict[Int, UInt32]
    var container_ranges: Dict[Int, Tuple[UInt32, UInt32]]
    var skeleton_hash: UInt64
    var valid: Bool
    var lineage_skel_ok: Bool

    def __init__(out self):
        self.slots = List[_StubSlot]()
        self.root_handles = List[GreenHandle]()
        self.root_line_ranges = List[Tuple[UInt32, UInt32]]()
        self.container_offsets = Dict[Int, UInt32]()
        self.container_ranges = Dict[Int, Tuple[UInt32, UInt32]]()
        self.skeleton_hash = FNV1A_64_OFFSET_BASIS
        self.valid = False
        self.lineage_skel_ok = False

    def __init__(out self, *, copy: Self):
        self.slots = copy.slots.copy()
        self.root_handles = copy.root_handles.copy()
        self.root_line_ranges = copy.root_line_ranges.copy()
        self.container_offsets = copy.container_offsets.copy()
        self.container_ranges = copy.container_ranges.copy()
        self.skeleton_hash = copy.skeleton_hash
        self.valid = copy.valid
        self.lineage_skel_ok = copy.lineage_skel_ok


def _hash_u64_mix(mut h: UInt64, v: UInt64):
    var tmp = List[UInt8](capacity=8)
    for i in range(8):
        tmp.append(UInt8((v >> UInt64(i * 8)) & UInt64(0xFF)))
    h = fnv1a_64_extend(h, ImmSpan(tmp))


def _hash_u32_mix(mut h: UInt64, v: UInt32):
    var tmp = List[UInt8](capacity=4)
    for i in range(4):
        tmp.append(UInt8((v >> UInt32(i * 8)) & UInt32(0xFF)))
    h = fnv1a_64_extend(h, ImmSpan(tmp))


def _node_ends_with_newline(
    arena: GreenArena, bs: ImmSpan[UInt8, _], start: Int, end: Int
) -> Bool:
    _ = arena
    return end > start and (
        bs[end - 1] == UInt8(ord("\n")) or bs[end - 1] == UInt8(ord("\r"))
    )


def _header_name_is_dunder(arena: GreenArena, hdr: GreenHandle) -> Bool:
    var seen_kw = False
    for i in range(arena.node_child_count(hdr)):
        var ch = arena.node_child_at(hdr, i)
        if not ch.is_token():
            continue
        var k = arena.child_kind(ch)
        if k.is_trivia():
            continue
        if not seen_kw and (k == SyntaxKind.KW_DEF or k == SyntaxKind.KW_ASYNC):
            if k == SyntaxKind.KW_DEF:
                seen_kw = True
            continue
        if k.is_ident_like():
            var txt = arena.token_text(ch)
            return (
                txt.byte_length() >= 4
                and txt.startswith("__")
                and txt.endswith("__")
            )
        return False
    return False


def _inspect_fn_node(
    arena: GreenArena,
    fn_node: GreenHandle,
    node_start: UInt32,
    node_end: UInt32,
    root_child_idx: Int,
    container_idx: Int,
    bs: ImmSpan[UInt8, _],
    line_index: FileLineIndex,
    mut slots: List[_StubSlot],
    mut skel_hash: UInt64,
    hash_skel: Bool = True,
    direct_method_idx: Int = -1,
):
    var hdr = GreenHandle.INVALID
    var blk = GreenHandle.INVALID
    var hdr_start = node_start
    var hdr_end = node_start
    var blk_start = node_start
    var blk_end = node_start
    var cur = node_start
    var hdr_count = 0
    var blk_count = 0
    var body_indent = 0
    for i in range(arena.node_child_count(fn_node)):
        var ch = arena.node_child_at(fn_node, i)
        var tlen = arena.child_text_len(ch)
        var ck = arena.child_kind(ch)
        if ch.is_node() and ck == SyntaxKind.HEADER:
            hdr = ch
            hdr_start = cur
            hdr_end = cur + tlen
            hdr_count += 1
        elif ch.is_node() and ck == SyntaxKind.BLOCK:
            blk = ch
            blk_start = cur
            blk_end = cur + tlen
            body_indent = Int(arena.node_indent_cols(ch))
            blk_count += 1
        elif hash_skel:
            skel_hash = fnv1a_64_extend(
                skel_hash, bs[Int(cur) : Int(cur + tlen)]
            )
        cur += tlen

    var hdr_ok = (
        hdr_count == 1
        and blk_count == 1
        and hdr.is_valid()
        and blk.is_valid()
        and (arena.child_flags(hdr) & FLAG_HAS_ERROR) == 0
        and _node_ends_with_newline(arena, bs, Int(hdr_start), Int(hdr_end))
    )
    var hhash = compute_header_hash(arena, hdr) if hdr.is_valid() else UInt64(0)
    var is_dunder = (
        container_idx >= 0
        and hdr.is_valid()
        and _header_name_is_dunder(arena, hdr)
    )
    var can_stub = hdr_ok and not is_dunder and blk_end > blk_start
    var b_flags = arena.child_flags(blk) if blk.is_valid() else UInt16(0)
    var b_err = (b_flags & (FLAG_HAS_LEX_ERROR | FLAG_UNCLOSED_STR)) != 0
    var bhash = fnv1a_64(
        bs[Int(blk_start) : Int(blk_end)]
    ) if blk.is_valid() else UInt64(0)
    var blk_nl = _node_ends_with_newline(
        arena, bs, Int(blk_start), Int(blk_end)
    )
    if hash_skel:
        if hdr.is_valid():
            skel_hash = fnv1a_64_extend(
                skel_hash, bs[Int(hdr_start) : Int(hdr_end)]
            )
        _hash_u64_mix(skel_hash, hhash)
        _hash_u32_mix(skel_hash, UInt32(1 if can_stub else 0))
        _hash_u32_mix(skel_hash, UInt32(container_idx + 1))

    var s_line = line_index.line_col_0based(node_start)[0]
    var e_byte = node_end - UInt32(1) if node_end > node_start else node_start
    var e_line = line_index.line_col_0based(e_byte)[0]
    slots.append(
        _StubSlot(
            root_child_idx=root_child_idx,
            container_idx=container_idx,
            direct_method_idx=direct_method_idx,
            item_start_byte=node_start,
            item_end_byte=node_end,
            blk_start_byte=blk_start,
            blk_end_byte=blk_end,
            start_line=s_line,
            end_line=e_line,
            body_indent=body_indent if body_indent
            > 0 else (4 if container_idx < 0 else 8),
            header_hash=hhash,
            body_hash=bhash,
            hdr_handle=hdr,
            blk_handle=blk,
            can_stub=can_stub,
            blk_has_err_flag=b_err,
            blk_ends_with_nl=blk_nl,
        )
    )


def _is_blank_span(bs: ImmSpan[UInt8, _], start: Int, end: Int) -> Bool:
    for i in range(start, end):
        var b = bs[i]
        if (
            b != UInt8(ord(" "))
            and b != UInt8(ord("\t"))
            and b != UInt8(ord("\r"))
            and b != UInt8(ord("\n"))
        ):
            return False
    return True


def _non_block_children_match(
    arena: GreenArena, old_fn: GreenHandle, new_fn: GreenHandle
) -> Bool:
    var on = arena.node_child_count(old_fn)
    var nn = arena.node_child_count(new_fn)
    if on != nn:
        return False
    var blk_count = 0
    for i in range(on):
        var oc = arena.node_child_at(old_fn, i)
        var nc = arena.node_child_at(new_fn, i)
        var ok = arena.child_kind(oc)
        var nk = arena.child_kind(nc)
        if ok != nk:
            return False
        if oc.is_node() and ok == SyntaxKind.BLOCK:
            blk_count += 1
            continue
        if oc != nc:
            return False
    return blk_count == 1


def _collect_stub_snapshot(
    tree: GreenTree, text: String, line_index: FileLineIndex
) -> _StubSnapshot:
    var snap = _StubSnapshot()
    if not tree.root.is_node():
        return snap^
    ref arena = tree.arena[]
    var bs = text.as_bytes()
    if Int(arena.child_text_len(tree.root)) != len(bs):
        return snap^

    var skel = FNV1A_64_OFFSET_BASIS
    var off = UInt32(0)
    var logical_idx = 0
    var n = arena.node_child_count(tree.root)
    for i in range(n):
        var ch = arena.node_child_at(tree.root, i)
        var tlen = arena.child_text_len(ch)
        var end_off = off + tlen
        if ch.is_node():
            var ck = arena.child_kind(ch)
            # `TRIVIA_GROUP` is a semantic no-op in `sema_expr`, and skipping it lets
            # transient unbalanced-delim recovery absorb/release col-0 comment trivia
            # without invalidating `FileSemaTables`.
            if ck == SyntaxKind.TRIVIA_GROUP:
                off = end_off
                continue
            if ck == SyntaxKind.STMT_LINE and _is_blank_span(
                bs, Int(off), Int(end_off)
            ):
                off = end_off
                continue
            snap.root_handles.append(ch)
            var r_sline = line_index.line_col_0based(off)[0]
            var r_ebyte = end_off - UInt32(1) if end_off > off else off
            var r_eline = line_index.line_col_0based(r_ebyte)[0]
            snap.root_line_ranges.append((r_sline, r_eline))
            _hash_u32_mix(skel, UInt32(ck.value))
            if ck == SyntaxKind.DECL_FUNC:
                _inspect_fn_node(
                    arena,
                    ch,
                    off,
                    end_off,
                    i,
                    -1,
                    bs,
                    line_index,
                    snap.slots,
                    skel,
                )
            elif (
                ck == SyntaxKind.DECL_STRUCT
                or ck == SyntaxKind.DECL_EXTENSION
                or ck == SyntaxKind.DECL_TRAIT
            ):
                var c_sline = line_index.line_col_0based(off)[0]
                var c_ebyte = end_off - UInt32(1) if end_off > off else off
                var c_eline = line_index.line_col_0based(c_ebyte)[0]
                snap.container_offsets[logical_idx] = off
                snap.container_ranges[logical_idx] = (c_sline, c_eline)
                var coff = off
                var cn = arena.node_child_count(ch)
                for j in range(cn):
                    var cch = arena.node_child_at(ch, j)
                    var ctlen = arena.child_text_len(cch)
                    if (
                        cch.is_node()
                        and arena.child_kind(cch) == SyntaxKind.BLOCK
                    ):
                        var boff = coff
                        var direct_m_idx = 0
                        var bn = arena.node_child_count(cch)
                        for k in range(bn):
                            var mch = arena.node_child_at(cch, k)
                            var mtlen = arena.child_text_len(mch)
                            if (
                                mch.is_node()
                                and (
                                    arena.child_kind(mch)
                                    == SyntaxKind.TRIVIA_GROUP
                                    or arena.child_kind(mch)
                                    == SyntaxKind.STMT_LINE
                                )
                                and _is_blank_span(
                                    bs, Int(boff), Int(boff + mtlen)
                                )
                            ):
                                boff += mtlen
                                continue
                            if (
                                mch.is_node()
                                and arena.child_kind(mch)
                                == SyntaxKind.DECL_FUNC
                            ):
                                _inspect_fn_node(
                                    arena,
                                    mch,
                                    boff,
                                    boff + mtlen,
                                    i,
                                    logical_idx,
                                    bs,
                                    line_index,
                                    snap.slots,
                                    skel,
                                    direct_method_idx=direct_m_idx,
                                )
                                direct_m_idx += 1
                            else:
                                skel = fnv1a_64_extend(
                                    skel, bs[Int(boff) : Int(boff + mtlen)]
                                )
                            boff += mtlen
                    else:
                        skel = fnv1a_64_extend(
                            skel, bs[Int(coff) : Int(coff + ctlen)]
                        )
                    coff += ctlen
            else:
                skel = fnv1a_64_extend(skel, bs[Int(off) : Int(end_off)])
            logical_idx += 1
        elif not _is_blank_span(bs, Int(off), Int(end_off)):
            snap.root_handles.append(ch)
            var r_sline = line_index.line_col_0based(off)[0]
            var r_ebyte = end_off - UInt32(1) if end_off > off else off
            var r_eline = line_index.line_col_0based(r_ebyte)[0]
            snap.root_line_ranges.append((r_sline, r_eline))
            skel = fnv1a_64_extend(skel, bs[Int(off) : Int(end_off)])
            logical_idx += 1
        off = end_off

    snap.skeleton_hash = skel
    snap.valid = True
    return snap^


def _collect_stub_snapshot_same_lineage(
    tree: GreenTree,
    text: String,
    line_index: FileLineIndex,
    prev: _StubSnapshot,
) -> Tuple[Bool, _StubSnapshot, List[Int]]:
    """Fast O(#items) diff when `tree` shares an arena lineage with `prev`.

    Skips byte hashing and `compute_header_hash` for every unchanged `GreenHandle`.
    Returns `(ok, new_snap, changed_slot_indices)`.
    """
    var snap = _StubSnapshot()
    var changed = List[Int]()
    if not prev.valid or not tree.root.is_node():
        return (False, snap^, changed^)
    ref arena = tree.arena[]
    var bs = text.as_bytes()
    if Int(arena.child_text_len(tree.root)) != len(bs):
        return (False, snap^, changed^)

    # Build quick lookup from `logical_idx` -> method slot count in `prev.slots`.
    var prev_cnt_by_root = Dict[Int, Int]()
    for si in range(len(prev.slots)):
        var li_key = prev.slots[si].container_idx
        if li_key >= 0:
            prev_cnt_by_root[li_key] = (
                prev_cnt_by_root.get(li_key).or_else(0) + 1
            )

    var prev_slot_cursor = 0
    var off = UInt32(0)
    var logical_idx = 0
    var n = arena.node_child_count(tree.root)
    for i in range(n):
        var ch = arena.node_child_at(tree.root, i)
        var tlen = arena.child_text_len(ch)
        var end_off = off + tlen
        if ch.is_node():
            var ck = arena.child_kind(ch)
            if ck == SyntaxKind.TRIVIA_GROUP:
                off = end_off
                continue
            if ck == SyntaxKind.STMT_LINE and _is_blank_span(
                bs, Int(off), Int(end_off)
            ):
                off = end_off
                continue
            if logical_idx >= len(prev.root_handles):
                return (False, snap^, changed^)
            var old_ch = prev.root_handles[logical_idx]
            snap.root_handles.append(ch)
            var r_sline = line_index.line_col_0based(off)[0]
            var r_ebyte = end_off - UInt32(1) if end_off > off else off
            var r_eline = line_index.line_col_0based(r_ebyte)[0]
            snap.root_line_ranges.append((r_sline, r_eline))
            if ch == old_ch:
                # Identical immutable subtree handle: copy slot metadata with shifted offsets/lines.
                if ck == SyntaxKind.DECL_FUNC:
                    if prev_slot_cursor >= len(prev.slots):
                        return (False, snap^, changed^)
                    var sl = prev.slots[prev_slot_cursor].copy()
                    var bdelta = Int64(off) - Int64(sl.item_start_byte)
                    sl.root_child_idx = i
                    sl.item_start_byte = off
                    sl.item_end_byte = end_off
                    sl.blk_start_byte = UInt32(
                        Int64(sl.blk_start_byte) + bdelta
                    )
                    sl.blk_end_byte = UInt32(Int64(sl.blk_end_byte) + bdelta)
                    sl.start_line = line_index.line_col_0based(off)[0]
                    var e_b = end_off - UInt32(1) if end_off > off else off
                    sl.end_line = line_index.line_col_0based(e_b)[0]
                    snap.slots.append(sl^)
                    prev_slot_cursor += 1
                elif (
                    ck == SyntaxKind.DECL_STRUCT
                    or ck == SyntaxKind.DECL_EXTENSION
                    or ck == SyntaxKind.DECL_TRAIT
                ):
                    var c_sline = line_index.line_col_0based(off)[0]
                    var c_eb = end_off - UInt32(1) if end_off > off else off
                    var c_eline = line_index.line_col_0based(c_eb)[0]
                    var old_coff = prev.container_offsets.get(
                        logical_idx
                    ).or_else(off)
                    var bdelta = Int64(off) - Int64(old_coff)
                    snap.container_offsets[logical_idx] = off
                    snap.container_ranges[logical_idx] = (c_sline, c_eline)
                    var mcnt = prev_cnt_by_root.get(logical_idx).or_else(0)
                    for _ in range(mcnt):
                        if prev_slot_cursor >= len(prev.slots):
                            return (False, snap^, changed^)
                        var sl = prev.slots[prev_slot_cursor].copy()
                        sl.root_child_idx = i
                        sl.item_start_byte = UInt32(
                            Int64(sl.item_start_byte) + bdelta
                        )
                        sl.item_end_byte = UInt32(
                            Int64(sl.item_end_byte) + bdelta
                        )
                        sl.blk_start_byte = UInt32(
                            Int64(sl.blk_start_byte) + bdelta
                        )
                        sl.blk_end_byte = UInt32(
                            Int64(sl.blk_end_byte) + bdelta
                        )
                        sl.start_line = line_index.line_col_0based(
                            sl.item_start_byte
                        )[0]
                        var me_b = (
                            sl.item_end_byte - UInt32(1) if sl.item_end_byte
                            > sl.item_start_byte else sl.item_start_byte
                        )
                        sl.end_line = line_index.line_col_0based(me_b)[0]
                        snap.slots.append(sl^)
                        prev_slot_cursor += 1
            else:
                # Only changed handle(s) are inspected!
                if not old_ch.is_node() or arena.child_kind(old_ch) != ck:
                    return (False, snap^, changed^)
                if ck == SyntaxKind.DECL_FUNC:
                    if prev_slot_cursor >= len(prev.slots):
                        return (False, snap^, changed^)
                    if not _non_block_children_match(arena, old_ch, ch):
                        return (False, snap^, changed^)
                    var dummy_skel = UInt64(0)
                    var new_si = len(snap.slots)
                    _inspect_fn_node(
                        arena,
                        ch,
                        off,
                        end_off,
                        i,
                        -1,
                        bs,
                        line_index,
                        snap.slots,
                        dummy_skel,
                        hash_skel=False,
                    )
                    ref old_s = prev.slots[prev_slot_cursor]
                    ref new_s = snap.slots[new_si]
                    if (
                        old_s.header_hash != new_s.header_hash
                        or old_s.can_stub != new_s.can_stub
                        or not new_s.can_stub
                    ):
                        return (False, snap^, changed^)
                    if old_s.blk_handle != new_s.blk_handle:
                        changed.append(new_si)
                    prev_slot_cursor += 1
                elif (
                    ck == SyntaxKind.DECL_STRUCT
                    or ck == SyntaxKind.DECL_EXTENSION
                    or ck == SyntaxKind.DECL_TRAIT
                ):
                    if not _non_block_children_match(arena, old_ch, ch):
                        return (False, snap^, changed^)
                    var c_sline = line_index.line_col_0based(off)[0]
                    var c_eb = end_off - UInt32(1) if end_off > off else off
                    var c_eline = line_index.line_col_0based(c_eb)[0]
                    snap.container_offsets[logical_idx] = off
                    snap.container_ranges[logical_idx] = (c_sline, c_eline)
                    # Find BLOCK in old_ch and new_ch and compare children in lockstep.
                    var old_blk = GreenHandle.INVALID
                    var new_blk = GreenHandle.INVALID
                    var new_blk_off = off
                    var coff = off
                    for j in range(arena.node_child_count(ch)):
                        var och = arena.node_child_at(old_ch, j)
                        var cch = arena.node_child_at(ch, j)
                        var ctlen = arena.child_text_len(cch)
                        if (
                            cch.is_node()
                            and arena.child_kind(cch) == SyntaxKind.BLOCK
                        ):
                            old_blk = och
                            new_blk = cch
                            new_blk_off = coff
                        coff += ctlen
                    if not old_blk.is_node() or not new_blk.is_node():
                        return (False, snap^, changed^)
                    var obn = arena.node_child_count(old_blk)
                    var nbn = arena.node_child_count(new_blk)
                    var old_m_handles = List[GreenHandle]()
                    for oi in range(obn):
                        var om = arena.node_child_at(old_blk, oi)
                        if (
                            om.is_node()
                            and arena.child_kind(om) == SyntaxKind.TRIVIA_GROUP
                        ):
                            continue
                        if (
                            om.is_node()
                            and arena.child_kind(om) == SyntaxKind.STMT_LINE
                        ):
                            # Conservative: fall back if STMT_LINE layout could differ.
                            return (False, snap^, changed^)
                        old_m_handles.append(om)
                    var m_idx = 0
                    var direct_m_idx = 0
                    var boff = new_blk_off
                    for ki in range(nbn):
                        var mch = arena.node_child_at(new_blk, ki)
                        var mtlen = arena.child_text_len(mch)
                        if (
                            mch.is_node()
                            and arena.child_kind(mch) == SyntaxKind.TRIVIA_GROUP
                        ):
                            boff += mtlen
                            continue
                        if (
                            mch.is_node()
                            and arena.child_kind(mch) == SyntaxKind.STMT_LINE
                        ):
                            return (False, snap^, changed^)
                        if m_idx >= len(old_m_handles):
                            return (False, snap^, changed^)
                        var omch = old_m_handles[m_idx]
                        m_idx += 1
                        if (
                            mch.is_node()
                            and arena.child_kind(mch) == SyntaxKind.DECL_FUNC
                        ):
                            if prev_slot_cursor >= len(prev.slots):
                                return (False, snap^, changed^)
                            if mch == omch:
                                var sl = prev.slots[prev_slot_cursor].copy()
                                var bdelta = Int64(boff) - Int64(
                                    sl.item_start_byte
                                )
                                sl.root_child_idx = i
                                sl.direct_method_idx = direct_m_idx
                                sl.item_start_byte = boff
                                sl.item_end_byte = boff + mtlen
                                sl.blk_start_byte = UInt32(
                                    Int64(sl.blk_start_byte) + bdelta
                                )
                                sl.blk_end_byte = UInt32(
                                    Int64(sl.blk_end_byte) + bdelta
                                )
                                sl.start_line = line_index.line_col_0based(
                                    boff
                                )[0]
                                var me_b = (
                                    boff + mtlen - UInt32(1) if mtlen
                                    > UInt32(0) else boff
                                )
                                sl.end_line = line_index.line_col_0based(me_b)[
                                    0
                                ]
                                snap.slots.append(sl^)
                            else:
                                if (
                                    not omch.is_node()
                                    or arena.child_kind(omch)
                                    != SyntaxKind.DECL_FUNC
                                ):
                                    return (False, snap^, changed^)
                                if not _non_block_children_match(
                                    arena, omch, mch
                                ):
                                    return (False, snap^, changed^)
                                var dummy_skel = UInt64(0)
                                var new_si = len(snap.slots)
                                _inspect_fn_node(
                                    arena,
                                    mch,
                                    boff,
                                    boff + mtlen,
                                    i,
                                    logical_idx,
                                    bs,
                                    line_index,
                                    snap.slots,
                                    dummy_skel,
                                    hash_skel=False,
                                    direct_method_idx=direct_m_idx,
                                )
                                ref old_s = prev.slots[prev_slot_cursor]
                                ref new_s = snap.slots[new_si]
                                if (
                                    old_s.header_hash != new_s.header_hash
                                    or old_s.can_stub != new_s.can_stub
                                    or not new_s.can_stub
                                ):
                                    return (False, snap^, changed^)
                                if old_s.blk_handle != new_s.blk_handle:
                                    changed.append(new_si)
                            direct_m_idx += 1
                            prev_slot_cursor += 1
                        elif mch != omch:
                            return (False, snap^, changed^)
                        boff += mtlen
                    if m_idx != len(old_m_handles):
                        return (False, snap^, changed^)
                else:
                    return (False, snap^, changed^)
            logical_idx += 1
        elif not _is_blank_span(bs, Int(off), Int(end_off)):
            if logical_idx >= len(prev.root_handles):
                return (False, snap^, changed^)
            if ch != prev.root_handles[logical_idx]:
                return (False, snap^, changed^)
            snap.root_handles.append(ch)
            var r_sline = line_index.line_col_0based(off)[0]
            var r_ebyte = end_off - UInt32(1) if end_off > off else off
            var r_eline = line_index.line_col_0based(r_ebyte)[0]
            snap.root_line_ranges.append((r_sline, r_eline))
            logical_idx += 1
        off = end_off

    if logical_idx != len(prev.root_handles) or prev_slot_cursor != len(
        prev.slots
    ):
        return (False, snap^, changed^)
    snap.skeleton_hash = prev.skeleton_hash
    snap.valid = True
    snap.lineage_skel_ok = True
    return (True, snap^, changed^)


def _advance_line_col(text: String, mut cur_line: Int, mut cur_col: Int):
    var bs = text.as_bytes()
    var n = len(bs)
    var i = 0
    while i < n:
        var b = bs[i]
        if b == UInt8(13):  # '\r'
            if i + 1 < n and bs[i + 1] == UInt8(10):
                i += 1
            cur_line += 1
            cur_col = 0
        elif b == UInt8(10):  # '\n'
            cur_line += 1
            cur_col = 0
        else:
            cur_col += 1
        i += 1


def _lex_nontrivia_sig(
    bs: ImmSpan[UInt8, _], start: Int, end: Int
) -> Tuple[Bool, List[UInt16], List[String], List[Int], List[Int], List[Int]]:
    """Return `(ok, token_kinds, token_texts, line_indents, token_lines, token_cols)` for a function BLOCK.
    """
    var arena = GreenArena()
    var out = List[GreenHandle]()
    var diags = List[SyntaxDiagnostic]()
    tokenize_range(arena, bs, start, end, out, diags, 0, False)
    if len(diags) > 0:
        return (
            False,
            List[UInt16](),
            List[String](),
            List[Int](),
            List[Int](),
            List[Int](),
        )
    var kinds = List[UInt16]()
    var texts = List[String]()
    var indents = List[Int]()
    var lines = List[Int]()
    var cols = List[Int]()
    var cur_indent = 0
    var cur_line = 0
    var cur_col = 0
    var at_line_start = True
    for i in range(len(out)):
        var h = out[i]
        var td = arena.token_data(h)
        var k = SyntaxKind(td.kind)
        if k == SyntaxKind.ERROR or k == SyntaxKind.MISSING:
            return (
                False,
                List[UInt16](),
                List[String](),
                List[Int](),
                List[Int](),
                List[Int](),
            )
        if k == SyntaxKind.TOK_NEWLINE:
            cur_indent = 0
            cur_line += 1
            cur_col = 0
            at_line_start = True
            continue
        if k == SyntaxKind.TOK_WS:
            if at_line_start:
                cur_indent += Int(td.text_len)
            cur_col += Int(td.text_len)
            continue
        if k == SyntaxKind.TOK_COMMENT:
            at_line_start = False
            cur_col += Int(td.text_len)
            continue
        if at_line_start:
            indents.append(cur_indent)
            at_line_start = False
        var tok_text = arena.token_text(h)
        kinds.append(td.kind)
        lines.append(cur_line)
        cols.append(cur_col)
        _advance_line_col(tok_text, cur_line, cur_col)
        texts.append(tok_text^)
    return (True, kinds^, texts^, indents^, lines^, cols^)


def _slice_has_triple_or_odd_quote(
    bs: ImmSpan[UInt8, _], start: Int, end: Int
) -> Bool:
    var dq = 0
    var sq = 0
    var i = start
    while i < end:
        var b = bs[i]
        if b == UInt8(ord("#")):
            while i < end and bs[i] != UInt8(ord("\n")):
                i += 1
            continue
        if b == UInt8(ord('"')):
            if (
                i + 2 < end
                and bs[i + 1] == UInt8(ord('"'))
                and bs[i + 2] == UInt8(ord('"'))
            ):
                return True
            dq += 1
        elif b == UInt8(ord("'")):
            if (
                i + 2 < end
                and bs[i + 1] == UInt8(ord("'"))
                and bs[i + 2] == UInt8(ord("'"))
            ):
                return True
            sq += 1
        i += 1
    return (dq & 1) != 0 or (sq & 1) != 0


def _is_trivia_only_slot_change(
    old_text: String,
    old_slot: _StubSlot,
    new_text: String,
    new_slot: _StubSlot,
) -> Bool:
    if old_slot.blk_has_err_flag or new_slot.blk_has_err_flag:
        return False
    if (old_slot.end_line - old_slot.start_line) != (
        new_slot.end_line - new_slot.start_line
    ):
        return False
    var old_bs = old_text.as_bytes()
    var new_bs = new_text.as_bytes()
    var o_start = Int(old_slot.blk_start_byte)
    var o_end = Int(old_slot.blk_end_byte)
    var n_start = Int(new_slot.blk_start_byte)
    var n_end = Int(new_slot.blk_end_byte)
    var o_len = o_end - o_start
    var n_len = n_end - n_start
    if count_newlines(old_bs[o_start:o_end]) != count_newlines(
        new_bs[n_start:n_end]
    ):
        return False

    # Narrow to the edited line range when possible (avoid lexing huge bodies).
    var pref = 0
    var min_len = min(o_len, n_len)
    while pref < min_len and old_bs[o_start + pref] == new_bs[n_start + pref]:
        pref += 1
    if pref == o_len and pref == n_len:
        return True
    var suf = 0
    var max_suf = min_len - pref
    while suf < max_suf and old_bs[o_end - 1 - suf] == new_bs[n_end - 1 - suf]:
        suf += 1
    var lo_o = o_start + pref
    var lo_n = n_start + pref
    while lo_o > o_start and old_bs[lo_o - 1] != UInt8(ord("\n")):
        lo_o -= 1
    while lo_n > n_start and new_bs[lo_n - 1] != UInt8(ord("\n")):
        lo_n -= 1
    var hi_o = o_end - suf
    var hi_n = n_end - suf
    while hi_o < o_end and old_bs[hi_o] != UInt8(ord("\n")):
        hi_o += 1
    if hi_o < o_end:
        hi_o += 1
    while hi_n < n_end and new_bs[hi_n] != UInt8(ord("\n")):
        hi_n += 1
    if hi_n < n_end:
        hi_n += 1

    # Fall back to full slot lex if quotes/triple-quotes could span lines.
    var lex_o_s = lo_o
    var lex_o_e = hi_o
    var lex_n_s = lo_n
    var lex_n_e = hi_n
    if _slice_has_triple_or_odd_quote(
        old_bs, lo_o, hi_o
    ) or _slice_has_triple_or_odd_quote(new_bs, lo_n, hi_n):
        lex_o_s = o_start
        lex_o_e = o_end
        lex_n_s = n_start
        lex_n_e = n_end

    var o_sig = _lex_nontrivia_sig(old_bs, lex_o_s, lex_o_e)
    if not o_sig[0]:
        return False
    var n_sig = _lex_nontrivia_sig(new_bs, lex_n_s, lex_n_e)
    if not n_sig[0]:
        return False
    if len(o_sig[1]) != len(n_sig[1]) or len(o_sig[3]) != len(n_sig[3]):
        return False
    for i in range(len(o_sig[1])):
        if (
            o_sig[1][i] != n_sig[1][i]
            or o_sig[2][i] != n_sig[2][i]
            or o_sig[4][i] != n_sig[4][i]
            or o_sig[5][i] != n_sig[5][i]
        ):
            return False
    for i in range(len(o_sig[3])):
        if o_sig[3][i] != n_sig[3][i]:
            return False
    return True


def _diag_lt(a: LspDiagnostic, b: LspDiagnostic) -> Bool:
    if a.range.start.line != b.range.start.line:
        return a.range.start.line < b.range.start.line
    if a.range.start.col != b.range.start.col:
        return a.range.start.col < b.range.start.col
    if a.severity.code != b.severity.code:
        return a.severity.code < b.severity.code
    return a.message < b.message


def _sort_and_dedup_diags(mut diags: List[LspDiagnostic]):
    var n = len(diags)
    for i in range(1, n):
        var key = diags[i].copy()
        var j = i - 1
        while j >= 0 and _diag_lt(key, diags[j]):
            diags[j + 1] = diags[j].copy()
            j -= 1
        diags[j + 1] = key^
    var out = List[LspDiagnostic](capacity=n)
    for i in range(n):
        ref d = diags[i]
        var dup = False
        if len(out) > 0:
            ref prev = out[len(out) - 1]
            if (
                prev.range.start.line == d.range.start.line
                and prev.range.start.col == d.range.start.col
                and prev.severity.code == d.severity.code
                and prev.message == d.message
            ):
                dup = True
        if not dup:
            out.append(d.copy())
    diags = out^


def _shift_diag_lines(mut d: LspDiagnostic, delta: Int64):
    var s = Int64(d.range.start.line) + delta
    var e = Int64(d.range.end.line) + delta
    if s < 0:
        s = 0
    if e < s:
        e = s
    d.range.start.line = UInt32(s)
    d.range.end.line = UInt32(e)


def _alloc_checker_engine(
    include_roots: List[String],
    disable_prebuilt_packages: Bool,
    base_image: Optional[FrozenBaseImage],
    check_deprecated: Bool = False,
) -> MutPointer[CheckerEngine, MutUnsafeUntrackedOrigin]:
    var p = alloc(Layout[CheckerEngine](length=1)).unsafe_leak()
    var roots = include_roots.copy()
    var dis = disable_prebuilt_packages
    var img = base_image
    var cdep = check_deprecated

    def _mk() {imm roots, imm dis, imm img, imm cdep} -> CheckerEngine:
        var ecfg = CheckerConfig()
        ecfg.include_roots = roots.copy()
        ecfg.disable_prebuilt_packages = dis
        ecfg.check_deprecated = cdep
        return CheckerEngine(ecfg^, VfsStore(OsFileSystem()), img)

    p.unsafe_write(init_with=_mk)
    return p


def _free_checker_engine(
    p: MutPointer[CheckerEngine, MutUnsafeUntrackedOrigin]
):
    p.unsafe_deinit_pointee()
    dealloc(
        Allocation(unsafe_owned_ptr=p, layout=Layout[CheckerEngine](length=1))
    )


def _alloc_prepared_sema_tables(
    ep: MutPointer[CheckerEngine, MutUnsafeUntrackedOrigin],
    efid: FileId,
    file_path: String,
    source_text: String,
    tree: GreenTree,
    line_index: FileLineIndex,
    cancel: CancelToken,
) -> MutPointer[FileSemaTables, MutUnsafeUntrackedOrigin]:
    var p = alloc(Layout[FileSemaTables](length=1)).unsafe_leak()
    var fp = file_path
    var src = source_text
    var tr = tree.copy()
    var li = line_index.copy()
    var tok = cancel.copy()

    def _mk() {
        imm ep, imm efid, imm fp, imm src, imm tr, imm li, imm tok
    } -> FileSemaTables:
        return ep[].prepare_file_tables(efid, fp, src, tr, li, tok)

    p.unsafe_write(init_with=_mk)
    return p


def _free_sema_tables(p: MutPointer[FileSemaTables, MutUnsafeUntrackedOrigin]):
    p.unsafe_deinit_pointee()
    dealloc(
        Allocation(unsafe_owned_ptr=p, layout=Layout[FileSemaTables](length=1))
    )


def _collect_syntax_lsp_diags(
    file_path: String,
    tree: GreenTree,
    text: String,
    line_index: FileLineIndex,
) -> List[LspDiagnostic]:
    var out = List[LspDiagnostic]()
    var sdiags = collect_syntax_diagnostics(file_path, tree, text, line_index)
    for i in range(len(sdiags)):
        ref sd = sdiags[i]
        # Aligned `case` arms can trigger a stale syntax E_EMPTY_MATCH; let
        # `collect_match_diagnostics` (mo_v4.lifetimes) report true empty matches.
        if sd.code == "E_EMPTY_MATCH":
            continue
        out.append(
            LspDiagnostic(
                sd.file_path,
                sd.range,
                sd.severity,
                sd.code,
                sd.message,
                source=String("mojo"),
                category=String("Parse Error"),
            )
        )
    return out^


def _exclude_syntax_diags(
    sem_diags: List[LspDiagnostic], syn_diags: List[LspDiagnostic]
) -> List[LspDiagnostic]:
    """Drop syntax diagnostics already produced by `_collect_syntax_lsp_diags`.

    Keeping syntax diagnostics out of cached slot/`other` buckets prevents
    stale unshifted syntax entries from duplicating fresh syntax diagnostics
    after trivia line shifts.
    """
    if len(syn_diags) == 0:
        return sem_diags.copy()
    var out = List[LspDiagnostic](capacity=len(sem_diags))
    for i in range(len(sem_diags)):
        ref d = sem_diags[i]
        var is_syn = False
        for j in range(len(syn_diags)):
            ref s = syn_diags[j]
            if (
                d.range.start.line == s.range.start.line
                and d.severity.code == s.severity.code
                and d.code == s.code
                and d.message == s.message
            ):
                is_syn = True
                break
        if not is_syn:
            out.append(d.copy())
    return out^


def _try_shift_other_diag_delta(
    old_snap: _StubSnapshot,
    new_snap: _StubSnapshot,
    dline: UInt32,
) -> Tuple[Bool, Int64]:
    """Return `(ok, line_delta)` for a cached `other` diagnostic on `dline`."""
    if len(old_snap.root_line_ranges) != len(new_snap.root_line_ranges) or len(
        old_snap.root_line_ranges
    ) != len(old_snap.root_handles):
        return (False, Int64(0))
    for li in range(len(old_snap.root_line_ranges)):
        var orng = old_snap.root_line_ranges[li]
        if dline >= orng[0] and dline <= orng[1]:
            var nrng = new_snap.root_line_ranges[li]
            if (orng[1] - orng[0]) != (nrng[1] - nrng[0]):
                return (False, Int64(0))
            return (True, Int64(nrng[0]) - Int64(orng[0]))
    return (False, Int64(0))


def _append_diag_if_not_dup_line_msg(
    mut dst: List[LspDiagnostic], d: LspDiagnostic
):
    for i in range(len(dst)):
        if (
            dst[i].range.start.line == d.range.start.line
            and dst[i].message == d.message
        ):
            return
    dst.append(d.copy())


def _collect_match_diags_slice(
    file_path: String,
    text: String,
    line_index: FileLineIndex,
    tree: GreenTree,
    item_tree: ItemTree,
    interner: StringInterner,
    start_byte: UInt32,
    end_byte: UInt32,
    start_line: UInt32,
) -> List[LspDiagnostic]:
    var tlen = UInt32(text.byte_length())
    var sb = start_byte
    var eb = end_byte if end_byte <= tlen else tlen
    if sb >= eb:
        return List[LspDiagnostic]()
    var sl_src = String(text[byte = Int(sb) : Int(eb)])
    var sl_li = FileLineIndex(sl_src)
    var mdiags = collect_match_diagnostics(
        file_path, sl_src, sl_li, tree, item_tree, interner
    )
    if start_line != UInt32(0):
        var delta = Int64(start_line)
        for i in range(len(mdiags)):
            _shift_diag_lines(mdiags[i], delta)
    return mdiags^


def _compute_visible_phase_a_boundary(
    tree: GreenTree,
    text: String,
    line_index: FileLineIndex,
    visible_lines: Int = 120,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Return `(visible_end_byte, phase_a_end_byte, phase_a_end_line)` snapped to a top-level item boundary.
    """
    var n_lines = len(line_index.line_starts)
    var tlen = UInt32(text.byte_length())
    var vis_end = (
        line_index.line_starts[visible_lines] if visible_lines
        < n_lines else tlen
    )
    if not tree.root.is_node():
        return (vis_end, vis_end, UInt32(visible_lines))
    ref arena = tree.arena[]
    var off = UInt32(0)
    var n = arena.node_child_count(tree.root)
    for i in range(n):
        var ch = arena.node_child_at(tree.root, i)
        var clen = arena.child_text_len(ch)
        if off > vis_end:
            break
        off += clen
    if off > tlen:
        off = tlen
    # Ensure boundary sits at column 0 (snapping forward to next '\n' + 1 if needed).
    if off < tlen:
        var bs = text.as_bytes()
        while (
            off < tlen
            and off > UInt32(0)
            and bs[Int(off) - 1] != UInt8(ord("\n"))
        ):
            off += UInt32(1)
    var end_line = line_index.line_col_0based(off)[0] if off < tlen else UInt32(
        n_lines
    )
    return (vis_end, off, end_line)


@always_inline
def _pa_bytes_startswith(
    bs: Span[UInt8, _], start: Int, end: Int, lit: StaticString
) -> Bool:
    var lbs = lit.as_bytes()
    var ln = len(lbs)
    if start + ln > end:
        return False
    for i in range(ln):
        if bs[start + i] != lbs[i]:
            return False
    return True


def _pa_advance_triple(
    bs: Span[UInt8, _],
    ls: Int,
    le: Int,
    mut tq: UInt8,
    mut t_raw: Bool,
):
    var i = ls
    while i < le:
        var b = bs[i]
        if tq != 0:
            if b == UInt8(ord("\\")):
                if t_raw:
                    if i + 1 < le and (
                        bs[i + 1] == tq or bs[i + 1] == UInt8(ord("\\"))
                    ):
                        i += 2
                    else:
                        i += 1
                else:
                    i += 2 if i + 1 < le else 1
                continue
            if (
                i + 2 < le
                and bs[i] == tq
                and bs[i + 1] == tq
                and bs[i + 2] == tq
            ):
                tq = UInt8(0)
                t_raw = False
                i += 3
                continue
            i += 1
            continue
        if b == UInt8(ord("#")):
            return
        if b == UInt8(ord('"')) or b == UInt8(ord("'")):
            var is_r = i > ls and (
                bs[i - 1] == UInt8(ord("r")) or bs[i - 1] == UInt8(ord("R"))
            )
            if i + 2 < le and bs[i + 1] == b and bs[i + 2] == b:
                tq = b
                t_raw = is_r
                i += 3
                continue
            var q = b
            i += 1
            while i < le:
                if bs[i] == UInt8(ord("\\")):
                    i += 2 if i + 1 < le else 1
                    continue
                if bs[i] == q:
                    i += 1
                    break
                i += 1
            continue
        i += 1


def _slice_visible_phase_a_text(
    text: String,
    target_lines: Int = 200,
    max_lines: Int = 500,
    large_threshold: Int = 2000,
) -> Tuple[Bool, String]:
    """Return `(True, prefix_slice)` snapped to a col-0 top-level boundary for >2000-line files.
    """
    var bs = text.as_bytes()
    var n = len(bs)
    var nl_count = 0
    for i in range(n):
        if bs[i] == UInt8(ord("\n")):
            nl_count += 1
            if nl_count > large_threshold:
                break
    if nl_count <= large_threshold:
        return (False, String(""))
    var tq: UInt8 = 0
    var t_raw = False
    var p = 0
    var line_no = 0
    var prev_no_cut = False
    while p < n and line_no < max_lines:
        var nl = p
        while nl < n and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if line_no >= target_lines and tq == 0 and p < nl and not prev_no_cut:
            var b0 = bs[p]
            var at_decl = (
                (
                    b0 == UInt8(ord("d"))
                    and _pa_bytes_startswith(bs, p, nl, "def ")
                )
                or (
                    b0 == UInt8(ord("f"))
                    and (
                        _pa_bytes_startswith(bs, p, nl, "fn ")
                        or _pa_bytes_startswith(bs, p, nl, "from ")
                    )
                )
                or (
                    b0 == UInt8(ord("a"))
                    and (
                        _pa_bytes_startswith(bs, p, nl, "async def ")
                        or _pa_bytes_startswith(bs, p, nl, "async fn ")
                        or _pa_bytes_startswith(bs, p, nl, "alias ")
                    )
                )
                or (
                    b0 == UInt8(ord("s"))
                    and _pa_bytes_startswith(bs, p, nl, "struct ")
                )
                or (
                    b0 == UInt8(ord("t"))
                    and _pa_bytes_startswith(bs, p, nl, "trait ")
                )
                or (
                    b0 == UInt8(ord("e"))
                    and _pa_bytes_startswith(bs, p, nl, "enum ")
                )
                or (
                    b0 == UInt8(ord("u"))
                    and _pa_bytes_startswith(bs, p, nl, "union ")
                )
                or (
                    b0 == UInt8(ord("c"))
                    and _pa_bytes_startswith(bs, p, nl, "comptime ")
                )
                or (
                    b0 == UInt8(ord("i"))
                    and _pa_bytes_startswith(bs, p, nl, "import ")
                )
                or (
                    b0 == UInt8(ord("_"))
                    and _pa_bytes_startswith(bs, p, nl, "__extension ")
                )
                or b0 == UInt8(ord("@"))
            )
            if at_decl:
                return (True, String(text[byte=0:p]))
        var was_tq = tq
        _pa_advance_triple(bs, p, nl, tq, t_raw)
        var lp = p
        while lp < nl and (
            bs[lp] == UInt8(ord(" ")) or bs[lp] == UInt8(ord("\t"))
        ):
            lp += 1
        var rp = nl
        if rp > lp and bs[rp - 1] == UInt8(ord("\r")):
            rp -= 1
        while rp > lp and (
            bs[rp - 1] == UInt8(ord(" ")) or bs[rp - 1] == UInt8(ord("\t"))
        ):
            rp -= 1
        if was_tq == 0:
            if rp > lp and bs[lp] != UInt8(ord("#")):
                prev_no_cut = bs[lp] == UInt8(ord("@")) or bs[rp - 1] == UInt8(
                    ord("\\")
                )
        elif tq == 0 and rp > lp and bs[rp - 1] == UInt8(ord("\\")):
            prev_no_cut = True
        p = nl + 1 if nl < n else n
        line_no += 1
    return (False, String(""))


def _summarize_decl_sig(sig: DeclSignature) -> LspFnSigSummary:
    var anames = List[String](capacity=len(sig.args))
    var atypes = List[String](capacity=len(sig.args))
    var adefs = List[Bool](capacity=len(sig.args))
    var is_var = False
    for i in range(len(sig.args)):
        ref a = sig.args[i]
        if a.is_synthetic:
            continue
        anames.append(a.name.copy())
        atypes.append(a.type_name.copy())
        adefs.append(a.default_expr.byte_length() > 0)
        if a.is_variadic or a.variadic_kind != VariadicKind.NONE:
            is_var = True
    return LspFnSigSummary(
        name=sig.name,
        owner_name=sig.owner_name,
        signature_text=print_decl_signature(sig),
        arg_names=anames,
        arg_types=atypes,
        arg_has_default=adefs,
        return_type=sig.return_type,
        is_init=sig.is_init,
        is_static=sig.is_static,
        is_variadic_args=is_var,
    )


def _extract_lsp_semantic_snapshot(
    tables: FileSemaTables, rev: UInt64
) -> LspSemanticSnapshot:
    """Copy a compact, pointer-free semantic snapshot while owning `tables` exclusively.
    """
    var snap = LspSemanticSnapshot()
    snap.valid = True
    snap.mod_name = tables.mod_name.copy()
    snap.revision = rev
    for kv in tables.local_alias_targets.items():
        snap.local_alias_targets[kv.key] = kv.value.copy()
    for kv in tables.file_alias_rhs_names.items():
        if kv.key not in snap.local_alias_targets:
            snap.local_alias_targets[kv.key] = kv.value.copy()
    for kv in tables.local_struct_traits.items():
        snap.local_struct_traits[kv.key] = kv.value.copy()
    for skv in tables.local_struct_members.items():
        var mdict = Dict[String, LspMemberSummary]()
        for mkv in skv.value.items():
            ref mi = mkv.value
            mdict[mkv.key] = LspMemberSummary(
                type_name=mi.type_name,
                is_method=mi.is_method,
                is_static=mi.is_static_method,
                alias_target=mi.alias_target,
                arg_names=mi.method_arg_names,
            )
        snap.local_struct_members[skv.key] = mdict^
    for kv in tables.local_fn_sigs.items():
        var slist = List[LspFnSigSummary](capacity=len(kv.value))
        for si in range(len(kv.value)):
            slist.append(_summarize_decl_sig(kv.value[si]))
        snap.local_fn_sigs[kv.key] = slist^
    for kv in tables.local_init_sigs.items():
        var slist = List[LspFnSigSummary](capacity=len(kv.value))
        for si in range(len(kv.value)):
            slist.append(_summarize_decl_sig(kv.value[si]))
        snap.local_init_sigs[kv.key] = slist^
    for kv in tables.file_scope_symbols.items():
        ref b = kv.value
        snap.file_scope_symbols[kv.key] = LspSymbolSummary(
            name=b.name_str,
            type_name=b.type_name,
            is_comptime=b.is_comptime,
            is_type_value=b.is_type_value,
            decl_offset=b.decl_offset,
            decl_len=b.decl_len,
        )
    return snap^


def _snapshot_extra_locals(
    snap: LspSemanticSnapshot,
) -> List[CompletionLocalBinding]:
    var out = List[CompletionLocalBinding]()
    if not snap.valid:
        return out^
    for kv in snap.file_scope_symbols.items():
        ref sym = kv.value
        if sym.type_name.byte_length() > 0:
            out.append(
                CompletionLocalBinding(
                    sym.name,
                    sym.type_name,
                    False,
                    sym.is_comptime,
                    sym.decl_offset,
                )
            )
    return out^


struct _FileDiagSession(Deinitable, not Movable):
    """Per-URI isolated `CheckerEngine` and cached `FileSemaTables` diagnostic state.
    """

    var uri: String
    var file_path: String
    var working_dir: String
    var include_roots: List[String]
    var disable_prebuilt_packages: Bool
    var base_image: Optional[FrozenBaseImage]
    var unused_warnings: Bool
    var deprecated_warnings: Bool
    var modern_caps: Bool
    var diag_tag_support: Bool
    var engine_ptr: MutPointer[CheckerEngine, MutUnsafeUntrackedOrigin]
    var _tables_ptr: Optional[
        MutPointer[FileSemaTables, MutUnsafeUntrackedOrigin]
    ]
    var tables_slot_offsets: List[UInt32]
    var tables_container_offsets: Dict[Int, UInt32]
    var last_arena_lineage_id: UInt64
    var efid: FileId
    var imports_warm: Bool
    var last_text: String
    var last_snapshot: _StubSnapshot
    var last_slot_diags: List[List[LspDiagnostic]]
    var last_slot_match_diags: List[List[LspDiagnostic]]
    var last_other_diags: List[LspDiagnostic]
    var last_all_diags: List[LspDiagnostic]
    var has_cross_file_diags: Bool
    var last_sem_snapshot: LspSemanticSnapshot
    var sem_snapshot_gen: UInt64
    var edit_count: Int
    # Retained last clean engine & `FileSemaTables` across transient syntax-error edits.
    var _has_retained_clean: Bool
    var _retained_engine_ptr: Optional[
        MutPointer[CheckerEngine, MutUnsafeUntrackedOrigin]
    ]
    var _retained_tables_ptr: Optional[
        MutPointer[FileSemaTables, MutUnsafeUntrackedOrigin]
    ]
    var _retained_efid: FileId
    var _retained_slot_offsets: List[UInt32]
    var _retained_container_offsets: Dict[Int, UInt32]
    var _retained_lineage_id: UInt64
    var _retained_text: String
    var _retained_snapshot: _StubSnapshot
    var _retained_slot_diags: List[List[LspDiagnostic]]
    var _retained_slot_match_diags: List[List[LspDiagnostic]]
    var _retained_other_diags: List[LspDiagnostic]
    var _retained_has_cross_file_diags: Bool
    var _retained_sem_snapshot: LspSemanticSnapshot
    var _retained_sem_snapshot_gen: UInt64

    def __init__(
        out self,
        uri: String,
        file_path: String,
        include_roots: List[String],
        disable_prebuilt_packages: Bool,
        base_image: Optional[FrozenBaseImage],
        unused_warnings: Bool = True,
        deprecated_warnings: Bool = True,
        modern_caps: Bool = False,
        diag_tag_support: Bool = False,
    ):
        self.uri = uri
        self.file_path = file_path
        self.include_roots = include_roots.copy()
        self.disable_prebuilt_packages = disable_prebuilt_packages
        self.base_image = base_image
        self.unused_warnings = unused_warnings
        self.deprecated_warnings = deprecated_warnings
        self.modern_caps = modern_caps
        self.diag_tag_support = diag_tag_support
        var ep = _alloc_checker_engine(
            include_roots,
            disable_prebuilt_packages,
            base_image,
            check_deprecated=(modern_caps and deprecated_warnings),
        )
        var wd = _resolve_file_working_dir_lsp(
            ep[].resolver.state.vfs, file_path
        )
        if wd.byte_length() > 0:
            ep[].resolver.set_working_dir(wd)
        var efid = ep[].file_id_for_path(file_path)
        self.working_dir = wd^
        self.efid = efid
        self.engine_ptr = ep
        self._tables_ptr = None
        self.tables_slot_offsets = List[UInt32]()
        self.tables_container_offsets = Dict[Int, UInt32]()
        self.last_arena_lineage_id = UInt64(0)
        self.imports_warm = False
        self.last_text = String("")
        self.last_snapshot = _StubSnapshot()
        self.last_slot_diags = List[List[LspDiagnostic]]()
        self.last_slot_match_diags = List[List[LspDiagnostic]]()
        self.last_other_diags = List[LspDiagnostic]()
        self.last_all_diags = List[LspDiagnostic]()
        self.has_cross_file_diags = False
        self.last_sem_snapshot = LspSemanticSnapshot()
        self.sem_snapshot_gen = UInt64(0)
        self.edit_count = 0
        self._has_retained_clean = False
        self._retained_engine_ptr = None
        self._retained_tables_ptr = None
        self._retained_efid = FileId.INVALID
        self._retained_slot_offsets = List[UInt32]()
        self._retained_container_offsets = Dict[Int, UInt32]()
        self._retained_lineage_id = UInt64(0)
        self._retained_text = String("")
        self._retained_snapshot = _StubSnapshot()
        self._retained_slot_diags = List[List[LspDiagnostic]]()
        self._retained_slot_match_diags = List[List[LspDiagnostic]]()
        self._retained_other_diags = List[LspDiagnostic]()
        self._retained_has_cross_file_diags = False
        self._retained_sem_snapshot = LspSemanticSnapshot()
        self._retained_sem_snapshot_gen = UInt64(0)

    def _clear_sema_tables(mut self):
        if case .some(tp) = self._tables_ptr:
            _free_sema_tables(tp)
        self._tables_ptr = None
        self.tables_slot_offsets.clear()
        self.tables_container_offsets.clear()
        self.last_arena_lineage_id = UInt64(0)

    def _clear_retained_clean(mut self):
        if case .some(rtp) = self._retained_tables_ptr:
            _free_sema_tables(rtp)
        self._retained_tables_ptr = None
        if case .some(rep) = self._retained_engine_ptr:
            _free_checker_engine(rep)
        self._retained_engine_ptr = None
        self._has_retained_clean = False
        self._retained_efid = FileId.INVALID
        self._retained_slot_offsets.clear()
        self._retained_container_offsets.clear()
        self._retained_lineage_id = UInt64(0)
        self._retained_text = String("")
        self._retained_snapshot = _StubSnapshot()
        self._retained_slot_diags.clear()
        self._retained_slot_match_diags.clear()
        self._retained_other_diags.clear()
        self._retained_has_cross_file_diags = False
        self._retained_sem_snapshot = LspSemanticSnapshot()
        self._retained_sem_snapshot_gen = UInt64(0)

    def __deinit__(deinit self):
        if case .some(rtp) = self._retained_tables_ptr:
            _free_sema_tables(rtp)
        if case .some(rep) = self._retained_engine_ptr:
            _free_checker_engine(rep)
        if case .some(tp) = self._tables_ptr:
            _free_sema_tables(tp)
        _free_checker_engine(self.engine_ptr)

    def _reset_engine(mut self, clear_retained: Bool = True):
        if clear_retained:
            self._clear_retained_clean()
        # Free `FileSemaTables` BEFORE destroying the `ResolverContext` owning its `DeclId`s.
        self._clear_sema_tables()
        _free_checker_engine(self.engine_ptr)
        var ep = _alloc_checker_engine(
            self.include_roots,
            self.disable_prebuilt_packages,
            self.base_image,
            check_deprecated=(self.modern_caps and self.deprecated_warnings),
        )
        if self.working_dir.byte_length() > 0:
            ep[].resolver.set_working_dir(self.working_dir)
        self.efid = ep[].file_id_for_path(self.file_path)
        self.engine_ptr = ep
        self.imports_warm = False
        self.edit_count = 0

    def _clear_engine_diags(mut self):
        self.engine_ptr[].resolver.db.diagnostics.records.clear()
        self.engine_ptr[].resolver.db.diagnostics._next_id = UInt32(0)
        self.engine_ptr[].resolver.db.diagnostics.suppressed_count = 0
        self.engine_ptr[].diags.records.clear()
        self.engine_ptr[].diags._next_id = UInt32(0)
        self.engine_ptr[].diags.suppressed_count = 0

    def _convert_records(
        self,
        fres_diags: List[Diagnostic],
        order: List[Int],
        text: String,
        line_index: FileLineIndex,
    ) -> List[LspDiagnostic]:
        var out = List[LspDiagnostic]()
        for oi in range(len(order)):
            ref rec = fres_diags[order[oi]]
            if rec.severity == Severity.NOTE or rec.code == "E_EMPTY_MATCH":
                continue
            var same_file = (
                rec.span.file_path.byte_length() == 0
                or rec.span.file_path == self.file_path
            )
            var rng: LspRange
            if same_file and rec.span.end_byte > rec.span.start_byte:
                rng = line_index.utf16_range(
                    text, rec.span.start_byte, rec.span.end_byte
                )
            elif (
                same_file
                and rec.span.line <= UInt32(1)
                and rec.span.col <= UInt32(1)
                and rec.span.start_byte > UInt32(0)
            ):
                var pos = line_index.utf16_pos(text, rec.span.start_byte)
                rng = LspRange(pos, pos)
            else:
                var ln = rec.span.line - UInt32(1) if rec.span.line > UInt32(
                    0
                ) else UInt32(0)
                var cl = rec.span.col - UInt32(1) if rec.span.col > UInt32(
                    0
                ) else UInt32(0)
                rng = LspRange(LspPosition(ln, cl), LspPosition(ln, cl))
            var cat = String(
                "Parse Error"
            ) if rec.severity == Severity.ERROR else String("Warning")
            var tags = List[Int]()
            if self.modern_caps:
                tags = classify_diag_tags(rec.code, rec.message)
                var skip_diag = False
                for ti in range(len(tags)):
                    if (
                        not self.unused_warnings
                        and tags[ti] == LSP_DIAG_TAG_UNNECESSARY
                    ) or (
                        not self.deprecated_warnings
                        and tags[ti] == LSP_DIAG_TAG_DEPRECATED
                    ):
                        skip_diag = True
                        break
                if skip_diag:
                    continue
            out.append(
                LspDiagnostic(
                    self.file_path,
                    rng,
                    rec.severity,
                    rec.code,
                    rec.message,
                    source=String("mojo"),
                    tags=tags,
                    category=cat,
                )
            )
        return out^

    def _append_unused_if_enabled(
        self,
        mut combined: List[LspDiagnostic],
        text: String,
        line_index: FileLineIndex,
        tree: GreenTree,
        item_tree: ItemTree,
        interner: StringInterner,
        cancel: CancelToken,
        ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    ):
        if (
            not self.modern_caps
            or not self.unused_warnings
            or not self.diag_tag_support
        ):
            return
        var udiags = collect_unused_symbol_diagnostics(
            self.uri,
            text,
            line_index,
            tree,
            item_tree,
            interner,
            cancel,
            ml_spans_opt=ml_spans_opt,
        )
        if len(udiags) == 0:
            return
        for ui in range(len(udiags)):
            _append_diag_if_not_dup_line_msg(combined, udiags[ui])
        _sort_and_dedup_diags(combined)

    def _records_have_cross_file_diag(
        self, fres_diags: List[Diagnostic], order: List[Int]
    ) -> Bool:
        for oi in range(len(order)):
            ref rec = fres_diags[order[oi]]
            if rec.severity == Severity.NOTE or rec.code == "E_EMPTY_MATCH":
                continue
            if (
                rec.span.file_path.byte_length() > 0
                and rec.span.file_path != self.file_path
            ):
                return True
        return False

    def _try_shift_cached_diags(mut self, new_snap: _StubSnapshot) -> Bool:
        """Shift cached slot, match, and `other` diagnostics to match `new_snap`.

        Returns `False` if any diagnostic cannot be shifted unambiguously so
        the caller falls through to a full check instead of serving stale lines.
        """
        if self.has_cross_file_diags:
            return False
        if (
            len(self.last_snapshot.slots) != len(new_snap.slots)
            or len(self.last_slot_diags) != len(new_snap.slots)
            or len(self.last_slot_match_diags) != len(new_snap.slots)
        ):
            return False
        var slot_deltas = List[Int64](capacity=len(new_snap.slots))
        for si in range(len(new_snap.slots)):
            ref old_s = self.last_snapshot.slots[si]
            ref new_s = new_snap.slots[si]
            var has_diags = (
                len(self.last_slot_diags[si]) > 0
                or len(self.last_slot_match_diags[si]) > 0
            )
            if has_diags:
                if (old_s.end_line - old_s.start_line) != (
                    new_s.end_line - new_s.start_line
                ):
                    return False
                for di in range(len(self.last_slot_diags[si])):
                    var ln = self.last_slot_diags[si][di].range.start.line
                    if ln < old_s.start_line or ln > old_s.end_line:
                        return False
                for mi in range(len(self.last_slot_match_diags[si])):
                    var ln = self.last_slot_match_diags[si][mi].range.start.line
                    if ln < old_s.start_line or ln > old_s.end_line:
                        return False
            slot_deltas.append(
                Int64(new_s.start_line) - Int64(old_s.start_line)
            )
        var new_other = List[LspDiagnostic](capacity=len(self.last_other_diags))
        for oi in range(len(self.last_other_diags)):
            var d = self.last_other_diags[oi].copy()
            var sr = _try_shift_other_diag_delta(
                self.last_snapshot, new_snap, d.range.start.line
            )
            if not sr[0]:
                return False
            if sr[1] != 0:
                _shift_diag_lines(d, sr[1])
            new_other.append(d^)
        for si in range(len(new_snap.slots)):
            var delta = slot_deltas[si]
            if delta != 0:
                for di in range(len(self.last_slot_diags[si])):
                    _shift_diag_lines(self.last_slot_diags[si][di], delta)
                for mi in range(len(self.last_slot_match_diags[si])):
                    _shift_diag_lines(self.last_slot_match_diags[si][mi], delta)
        self.last_other_diags = new_other^
        return True

    def _capture_tables_metadata(
        mut self, snap: _StubSnapshot, arena_lineage_id: UInt64
    ):
        self.tables_slot_offsets = List[UInt32](capacity=len(snap.slots))
        for si in range(len(snap.slots)):
            self.tables_slot_offsets.append(snap.slots[si].item_start_byte)
        self.tables_container_offsets = snap.container_offsets.copy()
        self.last_arena_lineage_id = arena_lineage_id

    def _partition_diags(
        mut self,
        snap: _StubSnapshot,
        sem_diags: List[LspDiagnostic],
        match_diags: List[LspDiagnostic],
    ):
        var slot_buckets = List[List[LspDiagnostic]](capacity=len(snap.slots))
        var match_buckets = List[List[LspDiagnostic]](capacity=len(snap.slots))
        for _ in range(len(snap.slots)):
            slot_buckets.append(List[LspDiagnostic]())
            match_buckets.append(List[LspDiagnostic]())
        var other = List[LspDiagnostic]()
        for di in range(len(sem_diags)):
            ref d = sem_diags[di]
            var ln = d.range.start.line
            var placed = False
            for si in range(len(snap.slots)):
                ref sl = snap.slots[si]
                if sl.can_stub and ln >= sl.start_line and ln <= sl.end_line:
                    slot_buckets[si].append(d.copy())
                    placed = True
                    break
            if not placed:
                other.append(d.copy())
        for mi in range(len(match_diags)):
            ref md = match_diags[mi]
            var ln = md.range.start.line
            var placed = False
            for si in range(len(snap.slots)):
                ref sl = snap.slots[si]
                if sl.can_stub and ln >= sl.start_line and ln <= sl.end_line:
                    match_buckets[si].append(md.copy())
                    placed = True
                    break
            if not placed:
                other.append(md.copy())
        self.last_slot_diags = slot_buckets^
        self.last_slot_match_diags = match_buckets^
        self.last_other_diags = other^

    def _merge_cached_with_syntax_diags(
        self,
        tree: GreenTree,
        text: String,
        line_index: FileLineIndex,
    ) -> List[LspDiagnostic]:
        var combined = _collect_syntax_lsp_diags(
            self.file_path, tree, text, line_index
        )
        for oi in range(len(self.last_other_diags)):
            _append_diag_if_not_dup_line_msg(
                combined, self.last_other_diags[oi]
            )
        for si in range(len(self.last_slot_diags)):
            for di in range(len(self.last_slot_diags[si])):
                _append_diag_if_not_dup_line_msg(
                    combined, self.last_slot_diags[si][di]
                )
        for si in range(len(self.last_slot_match_diags)):
            for mi in range(len(self.last_slot_match_diags[si])):
                _append_diag_if_not_dup_line_msg(
                    combined, self.last_slot_match_diags[si][mi]
                )
        _sort_and_dedup_diags(combined)
        return combined^

    def compute_diagnostics_phase_a(
        mut self,
        tree: GreenTree,
        item_tree: ItemTree,
        interner: StringInterner,
        text: String,
        line_index: FileLineIndex,
        rev: UInt64,
        cancel: CancelToken,
    ) -> Tuple[Bool, LspDiagnosticsResult, UInt32, UInt32, List[LspDiagnostic]]:
        """Phase A for large `didOpen`: fast visible-range publish decoupled from Pass 1 & cold imports.
        """
        _ = rev
        if cancel.is_cancelled():
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
                UInt32(0),
                UInt32(0),
                List[LspDiagnostic](),
            )
        var bounds = _compute_visible_phase_a_boundary(
            tree, text, line_index, visible_lines=120
        )
        var phase_a_end_byte = bounds[1]
        var phase_a_end_line = bounds[2]

        var combined = _collect_syntax_lsp_diags(
            self.file_path, tree, text, line_index
        )
        var vis_mdiags = _collect_match_diags_slice(
            self.file_path,
            text,
            line_index,
            tree,
            item_tree,
            interner,
            UInt32(0),
            phase_a_end_byte,
            UInt32(0),
        )
        for mi in range(len(vis_mdiags)):
            _append_diag_if_not_dup_line_msg(combined, vis_mdiags[mi])
        _sort_and_dedup_diags(combined)
        return (
            True,
            build_diagnostics_result(self.file_path, text, combined),
            phase_a_end_byte,
            phase_a_end_line,
            vis_mdiags^,
        )

    def compute_diagnostics_phase_b(
        mut self,
        tree: GreenTree,
        item_tree: ItemTree,
        interner: StringInterner,
        text: String,
        line_index: FileLineIndex,
        rev: UInt64,
        arena_lineage_id: UInt64,
        phase_a_end_byte: UInt32,
        phase_a_end_line: UInt32,
        phase_a_match_diags: List[LspDiagnostic],
        cancel: CancelToken,
        ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    ) -> Tuple[Bool, LspDiagnosticsResult]:
        """Phase B for large `didOpen`: Pass 1 + full check after fast Phase-A publish.
        """
        if cancel.is_cancelled():
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )
        if self.imports_warm or self.edit_count > 0:
            self._reset_engine()
        else:
            self._clear_retained_clean()
            self._clear_sema_tables()
        self._clear_engine_diags()
        if self.working_dir.byte_length() > 0:
            self.engine_ptr[].resolver.set_working_dir(self.working_dir)
        var new_tp = _alloc_prepared_sema_tables(
            self.engine_ptr,
            self.efid,
            self.file_path,
            text,
            tree,
            line_index,
            cancel,
        )
        self._tables_ptr = Optional(new_tp)
        if cancel.is_cancelled():
            self._clear_sema_tables()
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )
        var tp = self._tables_ptr.value()
        self._clear_engine_diags()
        if self.working_dir.byte_length() > 0:
            self.engine_ptr[].resolver.set_working_dir(self.working_dir)
        var fres = self.engine_ptr[].check_file_with_tables(
            self.efid,
            self.file_path,
            text,
            tree,
            line_index,
            item_tree,
            interner,
            tp[],
            rev,
            cancel,
        )
        if fres.cancelled or cancel.is_cancelled():
            self._clear_sema_tables()
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )
        var order = fres.diags.ordered_deduplicated_indices()
        var sem_diags = self._convert_records(
            fres.diags.records, order, text, line_index
        )
        var syn_diags = _collect_syntax_lsp_diags(
            self.file_path, tree, text, line_index
        )
        var non_syn_sem_diags = _exclude_syntax_diags(sem_diags, syn_diags)
        var match_diags = phase_a_match_diags.copy()
        var tail_mdiags = _collect_match_diags_slice(
            self.file_path,
            text,
            line_index,
            tree,
            item_tree,
            interner,
            phase_a_end_byte,
            UInt32(text.byte_length()),
            phase_a_end_line,
        )
        for mi in range(len(tail_mdiags)):
            match_diags.append(tail_mdiags[mi].copy())
        var full_snap = _collect_stub_snapshot(tree, text, line_index)
        self._partition_diags(full_snap, non_syn_sem_diags, match_diags)
        self.has_cross_file_diags = self._records_have_cross_file_diag(
            fres.diags.records, order
        )
        self._capture_tables_metadata(full_snap, arena_lineage_id)
        self.last_sem_snapshot = _extract_lsp_semantic_snapshot(tp[], rev)
        self.sem_snapshot_gen += UInt64(1)
        var combined = self._merge_cached_with_syntax_diags(
            tree, text, line_index
        )
        self._append_unused_if_enabled(
            combined,
            text,
            line_index,
            tree,
            item_tree,
            interner,
            cancel,
            ml_spans_opt=ml_spans_opt,
        )
        self.last_all_diags = combined.copy()
        self.last_text = text
        self.last_snapshot = full_snap^
        self.imports_warm = True
        self.edit_count += 1
        return (True, build_diagnostics_result(self.file_path, text, combined))

    def compute_diagnostics(
        mut self,
        tree: GreenTree,
        item_tree: ItemTree,
        interner: StringInterner,
        text: String,
        line_index: FileLineIndex,
        rev: UInt64,
        tree_has_full_diags: Bool,
        force_full: Bool,
        cancel: CancelToken,
        arena_lineage_id: UInt64 = UInt64(0),
        ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
    ) -> Tuple[Bool, LspDiagnosticsResult]:
        """Compute exact diagnostics using cached `FileSemaTables` + filtered item checking.
        """
        if cancel.is_cancelled():
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )

        var new_snap = _StubSnapshot()
        var changed = List[Int]()
        var used_lineage_fast = False
        var has_syn_err = (
            tree.arena[].child_flags(tree.root) & FLAG_HAS_ERROR
        ) != 0 or len(tree.diagnostics[]) > 0
        # If a previous edit introduced a transient syntax error and parked clean
        # tables/snapshot, restore them when the syntax error is fixed so we avoid
        # `_reset_engine()` and full Pass-1 rebuild.
        var restored_from_retained = False
        if (
            not force_full
            and not has_syn_err
            and self._has_retained_clean
            and Bool(self._retained_tables_ptr)
            and Bool(self._retained_engine_ptr)
            and self._retained_snapshot.valid
        ):
            var ret_snap_try = _collect_stub_snapshot(tree, text, line_index)
            if (
                ret_snap_try.valid
                and len(ret_snap_try.slots)
                == len(self._retained_snapshot.slots)
                and ret_snap_try.skeleton_hash
                == self._retained_snapshot.skeleton_hash
            ):
                self._clear_sema_tables()
                _free_checker_engine(self.engine_ptr)
                self.engine_ptr = self._retained_engine_ptr.value()
                self._tables_ptr = self._retained_tables_ptr
                self._retained_engine_ptr = None
                self._retained_tables_ptr = None
                self.efid = self._retained_efid
                self.tables_slot_offsets = self._retained_slot_offsets.copy()
                self.tables_container_offsets = (
                    self._retained_container_offsets.copy()
                )
                self.last_arena_lineage_id = self._retained_lineage_id
                self.last_text = self._retained_text.copy()
                self.last_snapshot = self._retained_snapshot.copy()
                self.last_slot_diags = self._retained_slot_diags.copy()
                self.last_slot_match_diags = (
                    self._retained_slot_match_diags.copy()
                )
                self.last_other_diags = self._retained_other_diags.copy()
                self.has_cross_file_diags = self._retained_has_cross_file_diags
                self.last_sem_snapshot = self._retained_sem_snapshot.copy()
                self.sem_snapshot_gen = self._retained_sem_snapshot_gen
                self.imports_warm = True
                self._has_retained_clean = False
                self._retained_slot_offsets.clear()
                self._retained_container_offsets.clear()
                self._retained_text = String("")
                self._retained_snapshot = _StubSnapshot()
                self._retained_slot_diags.clear()
                self._retained_slot_match_diags.clear()
                self._retained_other_diags.clear()
                self._retained_has_cross_file_diags = False
                self._retained_sem_snapshot = LspSemanticSnapshot()
                self._retained_sem_snapshot_gen = UInt64(0)
                new_snap = ret_snap_try^
                restored_from_retained = True

        if not restored_from_retained:
            if (
                not force_full
                and self.imports_warm
                and self.last_snapshot.valid
                and arena_lineage_id != UInt64(0)
                and arena_lineage_id == self.last_arena_lineage_id
            ):
                var lres = _collect_stub_snapshot_same_lineage(
                    tree, text, line_index, self.last_snapshot
                )
                if lres[0]:
                    new_snap = lres[1].copy()
                    changed = lres[2].copy()
                    used_lineage_fast = True

            if not used_lineage_fast:
                new_snap = _collect_stub_snapshot(tree, text, line_index)

        var can_incremental = (
            not force_full
            and self.imports_warm
            and self.last_snapshot.valid
            and new_snap.valid
            and len(self.last_snapshot.slots) == len(new_snap.slots)
            and (
                new_snap.lineage_skel_ok
                or self.last_snapshot.skeleton_hash == new_snap.skeleton_hash
            )
        )

        if can_incremental and not used_lineage_fast:
            for si in range(len(new_snap.slots)):
                ref old_s = self.last_snapshot.slots[si]
                ref new_s = new_snap.slots[si]
                if (
                    old_s.header_hash != new_s.header_hash
                    or old_s.can_stub != new_s.can_stub
                ):
                    can_incremental = False
                    break
                if old_s.body_hash != new_s.body_hash:
                    if not new_s.can_stub:
                        can_incremental = False
                        break
                    changed.append(si)

        if can_incremental and len(changed) == 0:
            if self._try_shift_cached_diags(new_snap):
                var merged = self._merge_cached_with_syntax_diags(
                    tree, text, line_index
                )
                self._append_unused_if_enabled(
                    merged,
                    text,
                    line_index,
                    tree,
                    item_tree,
                    interner,
                    cancel,
                    ml_spans_opt=ml_spans_opt,
                )
                self.last_all_diags = merged.copy()
                self.last_text = text
                self.last_snapshot = new_snap^
                return (
                    True,
                    build_diagnostics_result(self.file_path, text, merged),
                )

        if can_incremental and len(changed) == 1:
            var ci = changed[0]
            if _is_trivia_only_slot_change(
                self.last_text,
                self.last_snapshot.slots[ci],
                text,
                new_snap.slots[ci],
            ):
                if self._try_shift_cached_diags(new_snap):
                    var merged = self._merge_cached_with_syntax_diags(
                        tree, text, line_index
                    )
                    self._append_unused_if_enabled(
                        merged,
                        text,
                        line_index,
                        tree,
                        item_tree,
                        interner,
                        cancel,
                        ml_spans_opt=ml_spans_opt,
                    )
                    self.last_all_diags = merged.copy()
                    self.last_text = text
                    self.last_snapshot = new_snap^
                    return (
                        True,
                        build_diagnostics_result(self.file_path, text, merged),
                    )
                can_incremental = False

        if (
            can_incremental
            and Bool(self._tables_ptr)
            and len(changed) >= 1
            and len(changed) <= 3
            and len(changed) * 2 <= len(new_snap.slots)
        ):
            # Deduplicate top-level `tree.root` child indices for changed slots.
            var changed_root_indices = List[Int]()
            var is_ch_slot = List[Bool](length=len(new_snap.slots), fill=False)
            var refreshed_containers = List[Int]()
            for i in range(len(changed)):
                var si = changed[i]
                is_ch_slot[si] = True
                var rci = new_snap.slots[si].root_child_idx
                var seen_rci = False
                for j in range(len(changed_root_indices)):
                    if changed_root_indices[j] == rci:
                        seen_rci = True
                        break
                if not seen_rci:
                    changed_root_indices.append(rci)
                var cid = new_snap.slots[si].container_idx
                if cid >= 0:
                    var seen_cid = False
                    for j in range(len(refreshed_containers)):
                        if refreshed_containers[j] == cid:
                            seen_cid = True
                            break
                    if not seen_cid:
                        refreshed_containers.append(cid)

            # Wave 3 keyed `top_level_fn_sigs` / `top_level_type_infos` /
            # `deferred_d4b_diags` by stable `_cur_root_child_idx`, so shifted
            # sibling offsets no longer invalidate `FileSemaTables`.
            var method_filtered_rcis = Set[Int]()
            var only_method_map = Dict[Int, Set[Int]]()
            for ci in range(len(refreshed_containers)):
                var cid = refreshed_containers[ci]
                var c_rci = -1
                var all_direct = True
                var mset = Set[Int]()
                for i in range(len(changed)):
                    var si = changed[i]
                    ref sl = new_snap.slots[si]
                    if sl.container_idx == cid:
                        c_rci = sl.root_child_idx
                        if sl.direct_method_idx < 0:
                            all_direct = False
                            break
                        mset.add(sl.direct_method_idx)
                if all_direct and c_rci >= 0 and len(mset) > 0:
                    method_filtered_rcis.add(c_rci)
                    only_method_map[c_rci] = mset^

            var is_refresh_slot = List[Bool](
                length=len(new_snap.slots), fill=False
            )
            var refresh_slots = List[Int]()
            for si in range(len(new_snap.slots)):
                var rci = new_snap.slots[si].root_child_idx
                if is_ch_slot[si]:
                    is_refresh_slot[si] = True
                    refresh_slots.append(si)
                elif rci not in method_filtered_rcis:
                    for j in range(len(changed_root_indices)):
                        if changed_root_indices[j] == rci:
                            is_refresh_slot[si] = True
                            refresh_slots.append(si)
                            break

            if not self.has_cross_file_diags:
                var tp = self._tables_ptr.value()
                self._clear_engine_diags()
                if self.working_dir.byte_length() > 0:
                    self.engine_ptr[].resolver.set_working_dir(self.working_dir)
                var opt_methods: Optional[Dict[Int, Set[Int]]] = None
                if len(only_method_map) > 0:
                    opt_methods = Optional(only_method_map^)
                var fres = self.engine_ptr[].check_file_with_tables(
                    self.efid,
                    self.file_path,
                    text,
                    tree,
                    line_index,
                    item_tree,
                    interner,
                    tp[],
                    rev,
                    cancel,
                    only_child_indices=Optional(changed_root_indices^),
                    only_method_indices=opt_methods,
                )
                if fres.cancelled or cancel.is_cancelled():
                    return (
                        False,
                        build_diagnostics_result(
                            self.file_path, text, List[LspDiagnostic]()
                        ),
                    )

                var fresh_slot_diags = List[List[LspDiagnostic]](
                    capacity=len(new_snap.slots)
                )
                for _ in range(len(new_snap.slots)):
                    fresh_slot_diags.append(List[LspDiagnostic]())
                var fresh_container_other = List[LspDiagnostic]()

                var order = fres.diags.ordered_deduplicated_indices()
                var sem_diags = self._convert_records(
                    fres.diags.records, order, text, line_index
                )
                for di in range(len(sem_diags)):
                    ref d = sem_diags[di]
                    var ln = d.range.start.line
                    var placed = False
                    for ri in range(len(refresh_slots)):
                        var si = refresh_slots[ri]
                        ref sl = new_snap.slots[si]
                        if (
                            sl.can_stub
                            and ln >= sl.start_line
                            and ln <= sl.end_line
                        ):
                            fresh_slot_diags[si].append(d.copy())
                            placed = True
                            break
                    if not placed:
                        if len(refreshed_containers) > 0:
                            fresh_container_other.append(d.copy())
                        elif len(changed) == 1:
                            fresh_slot_diags[changed[0]].append(d.copy())
                        else:
                            fresh_container_other.append(d.copy())

                var kept_other = List[LspDiagnostic]()
                var other_shift_ok = True
                for oi in range(len(self.last_other_diags)):
                    var d = self.last_other_diags[oi].copy()
                    var dline = d.range.start.line
                    var in_refreshed_container = False
                    for ci in range(len(refreshed_containers)):
                        var cid = refreshed_containers[ci]
                        var c_is_method_filtered = False
                        for si in range(len(new_snap.slots)):
                            if (
                                new_snap.slots[si].container_idx == cid
                                and new_snap.slots[si].root_child_idx
                                in method_filtered_rcis
                            ):
                                c_is_method_filtered = True
                                break
                        if c_is_method_filtered:
                            continue
                        if case .some(
                            old_rng
                        ) = self.last_snapshot.container_ranges.find(cid):
                            if dline >= old_rng[0] and dline <= old_rng[1]:
                                in_refreshed_container = True
                                break
                    if in_refreshed_container:
                        continue
                    var sr = _try_shift_other_diag_delta(
                        self.last_snapshot, new_snap, dline
                    )
                    if not sr[0]:
                        other_shift_ok = False
                        break
                    if sr[1] != 0:
                        _shift_diag_lines(d, sr[1])
                    kept_other.append(d^)

                if other_shift_ok:
                    for fi in range(len(fresh_container_other)):
                        kept_other.append(fresh_container_other[fi].copy())

                    # Run `collect_match_diagnostics` ONLY on the changed slot slice(s).
                    for i in range(len(changed)):
                        var si = changed[i]
                        ref sl = new_snap.slots[si]
                        var sl_start_b = (
                            line_index.line_starts[Int(sl.start_line)] if Int(
                                sl.start_line
                            )
                            < len(
                                line_index.line_starts
                            ) else sl.item_start_byte
                        )
                        if sl_start_b > sl.item_start_byte:
                            sl_start_b = sl.item_start_byte
                        var sl_mdiags = _collect_match_diags_slice(
                            self.file_path,
                            text,
                            line_index,
                            tree,
                            item_tree,
                            interner,
                            sl_start_b,
                            sl.item_end_byte,
                            sl.start_line,
                        )
                        self.last_slot_match_diags[si] = sl_mdiags^

                    # Replace refreshed semantic slots and shift unaffected cached diags.
                    for si in range(len(new_snap.slots)):
                        if is_refresh_slot[si]:
                            self.last_slot_diags[si] = fresh_slot_diags[
                                si
                            ].copy()
                        else:
                            var delta = Int64(
                                new_snap.slots[si].start_line
                            ) - Int64(self.last_snapshot.slots[si].start_line)
                            if delta != 0:
                                for di in range(len(self.last_slot_diags[si])):
                                    _shift_diag_lines(
                                        self.last_slot_diags[si][di], delta
                                    )
                                for mi in range(
                                    len(self.last_slot_match_diags[si])
                                ):
                                    _shift_diag_lines(
                                        self.last_slot_match_diags[si][mi],
                                        delta,
                                    )
                        if not is_ch_slot[si] and is_refresh_slot[si]:
                            # Unchanged sibling method inside a refreshed container:
                            # keep its cached match diags shifted to its new line.
                            var delta = Int64(
                                new_snap.slots[si].start_line
                            ) - Int64(self.last_snapshot.slots[si].start_line)
                            if delta != 0:
                                for mi in range(
                                    len(self.last_slot_match_diags[si])
                                ):
                                    _shift_diag_lines(
                                        self.last_slot_match_diags[si][mi],
                                        delta,
                                    )

                    self.last_other_diags = kept_other^

                    var merged = self._merge_cached_with_syntax_diags(
                        tree, text, line_index
                    )
                    self._append_unused_if_enabled(
                        merged,
                        text,
                        line_index,
                        tree,
                        item_tree,
                        interner,
                        cancel,
                        ml_spans_opt=ml_spans_opt,
                    )
                    self.last_all_diags = merged.copy()
                    self.last_text = text
                    self.last_snapshot = new_snap^
                    self.edit_count += 1
                    return (
                        True,
                        build_diagnostics_result(self.file_path, text, merged),
                    )

        # Full isolated check: if this is a transient syntax-error edit while warm,
        # park the last clean engine & `FileSemaTables` so fixing the error avoids
        # rebuilding them from scratch.
        var parked_clean = False
        if (
            has_syn_err
            and not force_full
            and self.imports_warm
            and Bool(self._tables_ptr)
            and self.last_snapshot.valid
            and not self._has_retained_clean
        ):
            self._has_retained_clean = True
            self._retained_engine_ptr = Optional(self.engine_ptr)
            self._retained_tables_ptr = self._tables_ptr
            self._retained_efid = self.efid
            self._retained_slot_offsets = self.tables_slot_offsets.copy()
            self._retained_container_offsets = (
                self.tables_container_offsets.copy()
            )
            self._retained_lineage_id = self.last_arena_lineage_id
            self._retained_text = self.last_text.copy()
            self._retained_snapshot = self.last_snapshot.copy()
            self._retained_slot_diags = self.last_slot_diags.copy()
            self._retained_slot_match_diags = self.last_slot_match_diags.copy()
            self._retained_other_diags = self.last_other_diags.copy()
            self._retained_has_cross_file_diags = self.has_cross_file_diags
            self._retained_sem_snapshot = self.last_sem_snapshot.copy()
            self._retained_sem_snapshot_gen = self.sem_snapshot_gen
            var scratch_ep = _alloc_checker_engine(
                self.include_roots,
                self.disable_prebuilt_packages,
                self.base_image,
                check_deprecated=(
                    self.modern_caps and self.deprecated_warnings
                ),
            )
            if self.working_dir.byte_length() > 0:
                scratch_ep[].resolver.set_working_dir(self.working_dir)
            self.efid = scratch_ep[].file_id_for_path(self.file_path)
            self.engine_ptr = scratch_ep
            self._tables_ptr = None
            self.tables_slot_offsets.clear()
            self.tables_container_offsets.clear()
            self.last_arena_lineage_id = UInt64(0)
            self.imports_warm = False
            self.edit_count = 0
            parked_clean = True
        elif self.imports_warm or self.edit_count > 0:
            self._reset_engine(clear_retained=not has_syn_err)
        else:
            if not has_syn_err:
                self._clear_retained_clean()
            self._clear_sema_tables()
        _ = parked_clean
        var full_tree = tree.copy()
        var full_items = item_tree.copy()
        var full_int = interner.copy()
        if not tree_has_full_diags:
            full_tree = parse_source(text, PARSE_FULL)
            var tmp_int = StringInterner()
            full_items = extract_item_tree_from_tree(
                self.efid, full_tree, tmp_int
            )
            full_int = tmp_int^
        self._clear_engine_diags()
        if self.working_dir.byte_length() > 0:
            self.engine_ptr[].resolver.set_working_dir(self.working_dir)
        var tp = _alloc_prepared_sema_tables(
            self.engine_ptr,
            self.efid,
            self.file_path,
            text,
            full_tree,
            line_index,
            cancel,
        )
        self._tables_ptr = Optional(tp)
        if cancel.is_cancelled():
            self._clear_sema_tables()
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )
        var fres = self.engine_ptr[].check_file_with_tables(
            self.efid,
            self.file_path,
            text,
            full_tree,
            line_index,
            full_items,
            full_int,
            tp[],
            rev,
            cancel,
        )
        if fres.cancelled or cancel.is_cancelled():
            self._clear_sema_tables()
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )
        var order = fres.diags.ordered_deduplicated_indices()
        var sem_diags = self._convert_records(
            fres.diags.records, order, text, line_index
        )
        var syn_diags = _collect_syntax_lsp_diags(
            self.file_path, full_tree, text, line_index
        )
        var non_syn_sem_diags = _exclude_syntax_diags(sem_diags, syn_diags)
        var match_diags = collect_match_diagnostics(
            self.file_path, text, line_index, full_tree, full_items, full_int
        )
        var full_snap = _collect_stub_snapshot(full_tree, text, line_index)
        self._partition_diags(full_snap, non_syn_sem_diags, match_diags)
        self.has_cross_file_diags = self._records_have_cross_file_diag(
            fres.diags.records, order
        )
        self._capture_tables_metadata(full_snap, arena_lineage_id)
        self.last_sem_snapshot = _extract_lsp_semantic_snapshot(tp[], rev)
        self.sem_snapshot_gen += UInt64(1)
        var combined = self._merge_cached_with_syntax_diags(
            full_tree, text, line_index
        )
        self._append_unused_if_enabled(
            combined,
            text,
            line_index,
            full_tree,
            full_items,
            full_int,
            cancel,
            ml_spans_opt=ml_spans_opt,
        )
        self.last_all_diags = combined.copy()
        self.last_text = text
        self.last_snapshot = full_snap^
        self.imports_warm = True
        self.edit_count += 1
        return (True, build_diagnostics_result(self.file_path, text, combined))


struct _FileDiagSessionCache(Deinitable, not Movable):
    """Bounded LRU cache of per-file isolated `_FileDiagSession` pointers."""

    var _sessions: Dict[
        String, MutPointer[_FileDiagSession, MutUnsafeUntrackedOrigin]
    ]
    var _order: List[String]
    var _max_sessions: Int
    var include_roots: List[String]
    var disable_prebuilt_packages: Bool
    var base_image: Optional[FrozenBaseImage]
    var unused_warnings: Bool
    var deprecated_warnings: Bool
    var modern_caps: Bool
    var diag_tag_support: Bool
    var log_level: Int

    def __init__(
        out self,
        include_roots: List[String],
        disable_prebuilt_packages: Bool,
        base_image: Optional[FrozenBaseImage],
        max_sessions: Int = _MAX_FILE_ENGINES,
        unused_warnings: Bool = True,
        deprecated_warnings: Bool = True,
        modern_caps: Bool = False,
        diag_tag_support: Bool = False,
        log_level: Int = LOG_LEVEL_WARN,
    ):
        self._sessions = Dict[
            String, MutPointer[_FileDiagSession, MutUnsafeUntrackedOrigin]
        ]()
        self._order = List[String]()
        self._max_sessions = max_sessions if max_sessions > 0 else 1
        self.include_roots = include_roots.copy()
        self.disable_prebuilt_packages = disable_prebuilt_packages
        self.base_image = base_image
        self.unused_warnings = unused_warnings
        self.deprecated_warnings = deprecated_warnings
        self.modern_caps = modern_caps
        self.diag_tag_support = diag_tag_support
        self.log_level = log_level

    def _free_session(
        self, p: MutPointer[_FileDiagSession, MutUnsafeUntrackedOrigin]
    ):
        p.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=p,
                layout=Layout[_FileDiagSession](length=1),
            )
        )

    def __deinit__(deinit self):
        for kv in self._sessions.items():
            var p = kv.value
            p.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=p,
                    layout=Layout[_FileDiagSession](length=1),
                )
            )

    def add_include_root(mut self, root: String):
        if root not in self.include_roots:
            self.include_roots.append(root)
        self.clear_all()

    def set_include_roots(mut self, roots: List[String]):
        self.include_roots = roots.copy()
        self.clear_all()

    def set_base_image(mut self, image: FrozenBaseImage):
        self.base_image = Optional(image)
        self.clear_all()

    def set_diag_settings(
        mut self,
        unused_warnings: Bool,
        deprecated_warnings: Bool,
        modern_caps: Bool,
        diag_tag_support: Bool = False,
    ):
        if (
            self.unused_warnings == unused_warnings
            and self.deprecated_warnings == deprecated_warnings
            and self.modern_caps == modern_caps
            and self.diag_tag_support == diag_tag_support
        ):
            return
        self.unused_warnings = unused_warnings
        self.deprecated_warnings = deprecated_warnings
        self.modern_caps = modern_caps
        self.diag_tag_support = diag_tag_support
        self.clear_all()

    def clear_all(mut self):
        for kv in self._sessions.items():
            self._free_session(kv.value)
        self._sessions.clear()
        self._order.clear()

    def evict_uri(mut self, uri: String):
        if uri in self._sessions:
            try:
                var p = self._sessions.pop(uri)
                self._free_session(p)
            except err:
                _log_stderr(
                    "warn",
                    String("diag_cache.evict_uri"),
                    String("-"),
                    String(err),
                    min_level=self.log_level,
                )
        var kept = List[String](capacity=len(self._order))
        for i in range(len(self._order)):
            if self._order[i] != uri:
                kept.append(self._order[i])
        self._order = kept^

    def _touch(mut self, uri: String):
        var kept = List[String](capacity=len(self._order) + 1)
        for i in range(len(self._order)):
            if self._order[i] != uri:
                kept.append(self._order[i])
        kept.append(uri)
        self._order = kept^

    def get_or_create(
        mut self, uri: String, file_path: String
    ) -> MutPointer[_FileDiagSession, MutUnsafeUntrackedOrigin]:
        if case .some(existing) = self._sessions.find(uri):
            self._touch(uri)
            return existing
        while len(self._order) >= self._max_sessions and len(self._order) > 0:
            var oldest = self._order[0]
            self.evict_uri(oldest)
        var p = alloc(Layout[_FileDiagSession](length=1)).unsafe_leak()
        var u = uri
        var fp = file_path
        var roots = self.include_roots.copy()
        var dis = self.disable_prebuilt_packages
        var img = self.base_image
        var uw = self.unused_warnings
        var dw = self.deprecated_warnings
        var mc = self.modern_caps
        var dt = self.diag_tag_support

        def _mk() {
            imm u,
            imm fp,
            imm roots,
            imm dis,
            imm img,
            imm uw,
            imm dw,
            imm mc,
            imm dt,
        } -> _FileDiagSession:
            return _FileDiagSession(u, fp, roots, dis, img, uw, dw, mc, dt)

        p.unsafe_write(init_with=_mk)
        self._sessions[uri] = p
        self._order.append(uri)
        return p


# ---------------------------------------------------------------------------
# Asynchronous Background Diagnostic Worker (eliminates HOL blocking)
# ---------------------------------------------------------------------------


struct _DiagJob(Copyable, Movable):
    var uri: String
    var file_path: String
    var text_arc: FrozenArc[String]
    var version: Optional[Int64]
    var generation: UInt64
    var tree: GreenTree
    var item_tree: ItemTree
    var interner: StringInterner
    var line_index: FileLineIndex
    var tree_has_full_diags: Bool
    var force_full: Bool
    var arena_lineage_id: UInt64
    var notebook_cells: List[NotebookCellDiagSlice]
    var is_notebook_virtual: Bool
    var ml_spans_opt: Optional[FrozenArc[MlSpansIndex]]
    var phase_a_already_sent: Bool
    var pre_pub_digest: Optional[UInt64]

    def __init__(
        out self,
        uri: String,
        file_path: String,
        text_arc: FrozenArc[String],
        version: Optional[Int64],
        generation: UInt64,
        tree: GreenTree,
        item_tree: ItemTree,
        interner: StringInterner,
        line_index: FileLineIndex,
        tree_has_full_diags: Bool,
        force_full: Bool,
        arena_lineage_id: UInt64 = UInt64(0),
        notebook_cells: List[NotebookCellDiagSlice] = List[
            NotebookCellDiagSlice
        ](),
        is_notebook_virtual: Bool = False,
        ml_spans_opt: Optional[FrozenArc[MlSpansIndex]] = None,
        phase_a_already_sent: Bool = False,
        pre_pub_digest: Optional[UInt64] = None,
    ):
        self.uri = uri
        self.file_path = file_path
        self.text_arc = text_arc
        self.version = version
        self.generation = generation
        self.tree = tree.copy()
        self.item_tree = item_tree.copy()
        self.interner = interner.copy()
        self.line_index = line_index.copy()
        self.tree_has_full_diags = tree_has_full_diags
        self.force_full = force_full
        self.arena_lineage_id = arena_lineage_id
        self.notebook_cells = notebook_cells.copy()
        self.is_notebook_virtual = is_notebook_virtual
        self.ml_spans_opt = ml_spans_opt
        self.phase_a_already_sent = phase_a_already_sent
        self.pre_pub_digest = pre_pub_digest

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.file_path = copy.file_path
        self.text_arc = copy.text_arc
        self.version = copy.version
        self.generation = copy.generation
        self.tree = copy.tree.copy()
        self.item_tree = copy.item_tree.copy()
        self.interner = copy.interner.copy()
        self.line_index = copy.line_index.copy()
        self.tree_has_full_diags = copy.tree_has_full_diags
        self.force_full = copy.force_full
        self.arena_lineage_id = copy.arena_lineage_id
        self.notebook_cells = copy.notebook_cells.copy()
        self.is_notebook_virtual = copy.is_notebook_virtual
        self.ml_spans_opt = copy.ml_spans_opt
        self.phase_a_already_sent = copy.phase_a_already_sent
        self.pre_pub_digest = copy.pre_pub_digest


struct _DiagReadyResult(Copyable, Movable):
    var uri: String
    var generation: UInt64
    var diag_result: LspDiagnosticsResult
    var sem_snapshot: Optional[LspSemanticSnapshot]

    def __init__(
        out self,
        uri: String,
        generation: UInt64,
        diag_result: LspDiagnosticsResult,
        sem_snapshot: Optional[LspSemanticSnapshot] = None,
    ):
        self.uri = uri
        self.generation = generation
        self.diag_result = diag_result.copy()
        self.sem_snapshot = sem_snapshot.copy()

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.generation = copy.generation
        self.diag_result = copy.diag_result.copy()
        self.sem_snapshot = copy.sem_snapshot.copy()


def _diag_worker_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    var wp = arg.unsafe_bitcast[_AsyncDiagWorker]()
    wp[].run_loop()
    return None


comptime WORK_PROGRESS_THRESHOLD_NS: UInt64 = UInt64(50_000_000)
comptime WORK_PROGRESS_REPORT_INTERVAL_NS: UInt64 = UInt64(50_000_000)


struct _LazyWorkProgress(Copyable, Movable):
    """Lazily emits `window/workDoneProgress/create` + `$/progress` only after >= 50ms.
    """

    var enabled: Bool
    var title: String
    var start_ns: UInt64
    var last_report_ns: UInt64
    var last_pct: UInt32
    var token: String
    var started: Bool
    var ended: Bool

    def __init__(out self, enabled: Bool, title: String):
        self.enabled = enabled
        self.title = title
        self.start_ns = UInt64(perf_counter_ns())
        self.last_report_ns = self.start_ns
        self.last_pct = UInt32(0)
        self.token = String("")
        self.started = False
        self.ended = False


struct _AsyncDiagWorker(Deinitable, not Movable):
    """Single background OS thread executing coalesced per-URI diagnostics."""

    var _mu: _PtMutex
    var _cv_work: _PtCond
    var _cv_done: _PtCond
    var _stdout_mu: _PtMutex
    var _queue: List[_DiagJob]
    var _closed_uris: List[String]
    var _invalidate_pending: Bool
    var _pending_roots: List[String]
    var _pending_replace_roots: Optional[List[String]]
    var _pending_base_image: Optional[FrozenBaseImage]
    var _unused_warnings: Bool
    var _deprecated_warnings: Bool
    var _modern_caps: Bool
    var _diag_tag_support: Bool
    var _diag_settings_dirty: Bool
    var _work_done_progress: Bool
    var _next_server_req_id_val: Int64
    var _next_progress_seq: Int64
    var log_level: Int
    var _uri_gens: Dict[String, UInt64]
    var _uri_done_gen: Dict[String, UInt64]
    var _last_push_digest: Dict[String, UInt64]
    var _ready_results: Dict[String, _DiagReadyResult]
    var _active_uri: String
    var _active_cancel: CancelToken
    var _busy: Bool
    var _applying_maint: Bool
    var _stopping: Bool
    var _started: Bool
    var _thread: Thread
    var _sessions: _FileDiagSessionCache

    def __init__(
        out self,
        include_roots: List[String],
        disable_prebuilt_packages: Bool,
        base_image: Optional[FrozenBaseImage],
        unused_warnings: Bool = True,
        deprecated_warnings: Bool = True,
        modern_caps: Bool = False,
        diag_tag_support: Bool = False,
        log_level: Int = LOG_LEVEL_WARN,
        work_done_progress: Bool = False,
        initial_server_req_id: Int64 = Int64(1),
    ):
        self._mu = _PtMutex()
        self._cv_work = _PtCond()
        self._cv_done = _PtCond()
        self._stdout_mu = _PtMutex()
        self._mu.init()
        self._cv_work.init()
        self._cv_done.init()
        self._stdout_mu.init()
        self._queue = List[_DiagJob]()
        self._closed_uris = List[String]()
        self._invalidate_pending = False
        self._pending_roots = List[String]()
        self._pending_replace_roots = None
        self._pending_base_image = None
        self._unused_warnings = unused_warnings
        self._deprecated_warnings = deprecated_warnings
        self._modern_caps = modern_caps
        self._diag_tag_support = diag_tag_support
        self._diag_settings_dirty = False
        self._work_done_progress = work_done_progress
        self._next_server_req_id_val = (
            initial_server_req_id if initial_server_req_id
            > Int64(0) else Int64(1)
        )
        self._next_progress_seq = Int64(1)
        self.log_level = log_level
        self._uri_gens = Dict[String, UInt64]()
        self._uri_done_gen = Dict[String, UInt64]()
        self._last_push_digest = Dict[String, UInt64]()
        self._ready_results = Dict[String, _DiagReadyResult]()
        self._active_uri = String("")
        self._active_cancel = CancelToken.new()
        self._busy = False
        self._applying_maint = False
        self._stopping = False
        self._started = False
        self._thread = Thread()
        self._sessions = _FileDiagSessionCache(
            include_roots,
            disable_prebuilt_packages,
            base_image,
            unused_warnings=unused_warnings,
            deprecated_warnings=deprecated_warnings,
            modern_caps=modern_caps,
            diag_tag_support=diag_tag_support,
            log_level=log_level,
        )

    def start(mut self) raises:
        if self._started:
            return
        var self_ptr = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self._thread = Thread.spawn_opt(_diag_worker_entry, self_ptr)
        self._started = True

    def stop_and_join(mut self):
        if not self._started:
            return
        self._mu.lock()
        self._stopping = True
        self._active_cancel.cancel()
        self._cv_work.broadcast()
        self._cv_done.broadcast()
        self._mu.unlock()
        _ = self._thread.join()
        self._started = False

    def __deinit__(deinit self):
        if self._started:
            var sp = Pointer(to=self).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            sp[].stop_and_join()

    def write_frame_stdout(mut self, payload: String):
        self._stdout_mu.lock()
        _ = _write_all_fd1(payload)
        self._stdout_mu.unlock()

    def publish_phase_a_frame(
        mut self,
        uri: String,
        generation: UInt64,
        digest: UInt64,
        payload: String,
    ):
        # Lock order: _stdout_mu -> _mu (matches close_uri and worker publish)
        # so an in-flight older job cannot overwrite Phase A with stale diags.
        self._stdout_mu.lock()
        self._mu.lock()
        self._uri_gens[uri] = generation
        self._last_push_digest[uri] = digest
        if self._busy and self._active_uri == uri:
            self._active_cancel.cancel()
        self._mu.unlock()
        _ = _write_all_fd1(payload)
        self._stdout_mu.unlock()

    def add_include_root(mut self, root: String):
        self._mu.lock()
        self._pending_roots.append(root)
        self._invalidate_pending = True
        self._cv_work.signal()
        self._mu.unlock()

    def set_include_roots(mut self, roots: List[String]):
        self._mu.lock()
        self._pending_replace_roots = Optional(roots.copy())
        self._pending_roots.clear()
        self._invalidate_pending = True
        self._cv_work.signal()
        self._mu.unlock()

    def set_base_image(mut self, image: FrozenBaseImage):
        self._mu.lock()
        self._pending_base_image = Optional(image)
        self._invalidate_pending = True
        self._cv_work.signal()
        self._mu.unlock()

    def set_diag_settings(
        mut self,
        unused_warnings: Bool,
        deprecated_warnings: Bool,
        modern_caps: Bool,
        diag_tag_support: Bool = False,
    ):
        self._mu.lock()
        if (
            self._unused_warnings != unused_warnings
            or self._deprecated_warnings != deprecated_warnings
            or self._modern_caps != modern_caps
            or self._diag_tag_support != diag_tag_support
        ):
            self._unused_warnings = unused_warnings
            self._deprecated_warnings = deprecated_warnings
            self._modern_caps = modern_caps
            self._diag_tag_support = diag_tag_support
            self._diag_settings_dirty = True
            self._invalidate_pending = True
            self._cv_work.signal()
        self._mu.unlock()

    def set_progress_enabled(mut self, enabled: Bool):
        self._mu.lock()
        self._work_done_progress = enabled
        self._mu.unlock()

    def next_server_req_id(mut self) -> JsonRpcId:
        self._mu.lock()
        var id = JsonRpcId.from_int(self._next_server_req_id_val)
        self._next_server_req_id_val += Int64(1)
        self._mu.unlock()
        return id^

    def current_next_server_req_id(mut self) -> Int64:
        self._mu.lock()
        var val = self._next_server_req_id_val
        self._mu.unlock()
        return val

    def _emit_diag_progress_begin(
        mut self,
        title: String,
        message: String,
        pct: UInt32,
        cancel: CancelToken,
    ) -> String:
        if cancel.is_cancelled():
            return String("")
        var ptok = String("")
        var f_create = String("")
        var f_begin = String("")
        var clamped = pct if pct <= UInt32(100) else UInt32(100)
        # Lock order: _stdout_mu -> _mu.
        self._stdout_mu.lock()
        self._mu.lock()
        if (
            self._work_done_progress
            and not self._stopping
            and not cancel.is_cancelled()
        ):
            var rid = JsonRpcId.from_int(self._next_server_req_id_val)
            self._next_server_req_id_val += Int64(1)
            ptok = String("mo-lsp-diag-", self._next_progress_seq)
            self._next_progress_seq += Int64(1)
            f_create = encode_work_done_progress_create(rid, ptok)
            f_begin = encode_progress_begin(
                ptok,
                title,
                cancellable=False,
                message=message,
                percentage=clamped,
            )
        self._mu.unlock()
        if ptok.byte_length() > 0:
            _ = _write_all_fd1(f_create)
            _ = _write_all_fd1(f_begin)
        self._stdout_mu.unlock()
        return ptok^

    def _emit_diag_progress_report(
        mut self, token: String, message: String, pct: UInt32
    ):
        if token.byte_length() == 0:
            return
        var clamped = pct if pct <= UInt32(100) else UInt32(100)
        var frame = encode_progress_report(
            token, message=message, percentage=clamped
        )
        self._stdout_mu.lock()
        _ = _write_all_fd1(frame)
        self._stdout_mu.unlock()

    def _emit_diag_progress_end(mut self, token: String, message: String):
        if token.byte_length() == 0:
            return
        var frame = encode_progress_end(token, message=message)
        self._stdout_mu.lock()
        _ = _write_all_fd1(frame)
        self._stdout_mu.unlock()

    def cancel_active(mut self):
        self._mu.lock()
        self._active_cancel.cancel()
        self._queue.clear()
        self._cv_done.broadcast()
        self._mu.unlock()

    def invalidate_all(mut self):
        self._mu.lock()
        self._invalidate_pending = True
        self._cv_work.signal()
        self._mu.unlock()

    def enqueue(mut self, var job: _DiagJob, reset_push_digest: Bool = False):
        self._mu.lock()
        self._uri_gens[job.uri] = job.generation
        if reset_push_digest and job.uri in self._last_push_digest:
            try:
                _ = self._last_push_digest.pop(job.uri)
            except err:
                _log_stderr(
                    "warn",
                    String("diag_worker.enqueue.reset_digest"),
                    job.uri,
                    String(err),
                    min_level=self.log_level,
                )
        if case .some(ppd) = job.pre_pub_digest:
            self._last_push_digest[job.uri] = ppd
        if self._busy and self._active_uri == job.uri:
            self._active_cancel.cancel()
        var match_idx = -1
        for i in range(len(self._queue)):
            if self._queue[i].uri == job.uri:
                match_idx = i
                break
        if match_idx >= 0:
            self._queue[match_idx] = job^
        else:
            self._queue.append(job^)
        self._cv_work.signal()
        self._mu.unlock()

    def close_uri(mut self, uri: String, empty_pub_msg: String):
        # Lock order: _stdout_mu -> _mu so empty publishDiagnostics strictly follows
        # or cancels any in-flight notification for this URI.
        self._stdout_mu.lock()
        self._mu.lock()
        var next_gen = UInt64(1)
        if case .some(g) = self._uri_gens.find(uri):
            next_gen = g + UInt64(1)
        self._uri_gens[uri] = next_gen
        self._uri_done_gen[uri] = next_gen
        if self._busy and self._active_uri == uri:
            self._active_cancel.cancel()
        var kept = List[_DiagJob](capacity=len(self._queue))
        for i in range(len(self._queue)):
            if self._queue[i].uri != uri:
                kept.append(self._queue[i].copy())
        self._queue = kept^
        if uri in self._ready_results:
            try:
                _ = self._ready_results.pop(uri)
            except err:
                _log_stderr(
                    "warn",
                    String("diag_worker.close_uri"),
                    String("-"),
                    String(err),
                    min_level=self.log_level,
                )
        if uri in self._last_push_digest:
            try:
                _ = self._last_push_digest.pop(uri)
            except err:
                _log_stderr(
                    "warn",
                    String("diag_worker.close_uri"),
                    String("-"),
                    String(err),
                    min_level=self.log_level,
                )
        self._closed_uris.append(uri)
        self._cv_work.signal()
        self._cv_done.broadcast()
        self._mu.unlock()
        if empty_pub_msg.byte_length() > 0:
            _ = _write_all_fd1(empty_pub_msg)
        self._stdout_mu.unlock()

    def drain_ready(mut self) -> List[_DiagReadyResult]:
        var out = List[_DiagReadyResult]()
        self._mu.lock()
        for kv in self._ready_results.items():
            out.append(kv.value.copy())
        self._ready_results.clear()
        self._mu.unlock()
        return out^

    def wake_waiters(mut self):
        """Wake blocked `wait_uri_gen` / `wait_all_idle` callers after cancel atomic mutation.
        """
        self._mu.lock()
        self._cv_done.broadcast()
        self._mu.unlock()

    def wait_uri_gen(
        mut self,
        uri: String,
        target_gen: UInt64,
        cancel: CancelToken = CancelToken.none(),
    ):
        if target_gen == UInt64(0):
            return
        self._mu.lock()
        while not self._stopping:
            if cancel.is_cancelled():
                break
            var done = UInt64(0)
            if case .some(dg) = self._uri_done_gen.find(uri):
                done = dg
            if done >= target_gen:
                break
            var latest = UInt64(0)
            if case .some(lg) = self._uri_gens.find(uri):
                latest = lg
            if latest < target_gen:
                break
            self._cv_done.wait(self._mu)
        self._mu.unlock()

    def wait_all_idle(mut self, cancel: CancelToken = CancelToken.none()):
        self._mu.lock()
        while not self._stopping:
            if cancel.is_cancelled():
                break
            if (
                len(self._queue) == 0
                and not self._busy
                and not self._applying_maint
                and not self._invalidate_pending
                and len(self._closed_uris) == 0
            ):
                break
            self._cv_done.wait(self._mu)
        self._mu.unlock()

    def run_loop(mut self):
        while True:
            var job_opt: Optional[_DiagJob] = None
            var cancel = CancelToken.new()
            var closes = List[String]()
            var roots = List[String]()
            var replace_roots: Optional[List[String]] = None
            var new_bimg: Optional[FrozenBaseImage] = None
            var apply_diag_settings = False
            var dw_unused = True
            var dw_dep = True
            var dw_modern = False
            var dw_tag = False
            var do_inv = False

            self._mu.lock()
            while (
                not self._stopping
                and len(self._queue) == 0
                and len(self._closed_uris) == 0
                and not self._invalidate_pending
            ):
                self._cv_work.wait(self._mu)

            if (
                self._stopping
                and len(self._closed_uris) == 0
                and not self._invalidate_pending
            ):
                self._mu.unlock()
                break

            if len(self._closed_uris) > 0:
                closes = self._closed_uris.copy()
                self._closed_uris.clear()
            if self._invalidate_pending:
                do_inv = True
                self._invalidate_pending = False
                roots = self._pending_roots.copy()
                self._pending_roots.clear()
                if case .some(ref rr) = self._pending_replace_roots:
                    replace_roots = Optional(rr.copy())
                self._pending_replace_roots = None
                if case .some(bi) = self._pending_base_image:
                    new_bimg = Optional(bi)
                self._pending_base_image = None
                if self._diag_settings_dirty:
                    apply_diag_settings = True
                    dw_unused = self._unused_warnings
                    dw_dep = self._deprecated_warnings
                    dw_modern = self._modern_caps
                    dw_tag = self._diag_tag_support
                    self._diag_settings_dirty = False
            var did_maint = len(closes) > 0 or do_inv
            if did_maint:
                self._applying_maint = True
            if not self._stopping and len(self._queue) > 0:
                var first = self._queue[0].copy()
                var qn = len(self._queue)
                for i in range(1, qn):
                    self._queue[i - 1] = self._queue[i].copy()
                _ = self._queue.pop()
                self._busy = True
                self._active_uri = first.uri
                cancel = CancelToken.new(first.generation)
                self._active_cancel = cancel.copy()
                job_opt = Optional(first^)
            self._mu.unlock()

            for i in range(len(closes)):
                self._sessions.evict_uri(closes[i])
            if do_inv:
                if case .some(ref rr) = replace_roots:
                    self._sessions.set_include_roots(rr)
                for i in range(len(roots)):
                    self._sessions.add_include_root(roots[i])
                if case .some(bi) = new_bimg:
                    self._sessions.set_base_image(bi)
                if apply_diag_settings:
                    self._sessions.set_diag_settings(
                        dw_unused, dw_dep, dw_modern, dw_tag
                    )
                self._sessions.clear_all()

            if case .some(job) = job_opt:
                var sess_p = self._sessions.get_or_create(
                    job.uri, job.file_path
                )
                var prev_snap_gen = sess_p[].sem_snapshot_gen
                var rev = UInt64(job.version.or_else(Int64(0)))
                var use_two_phase = (
                    not job.phase_a_already_sent
                    and job.force_full
                    and job.tree_has_full_diags
                    and len(job.line_index.line_starts) > 2000
                )
                var ran_ok = False
                var diag_res = LspDiagnosticsResult(
                    job.file_path,
                    List[LspDiagnostic](),
                    UInt64(0),
                    String("0"),
                    False,
                )

                var diag_ptok = String("")
                if job.phase_a_already_sent:
                    if not cancel.is_cancelled():
                        if len(job.line_index.line_starts) > 2000:
                            var bname = basename(job.file_path)
                            diag_ptok = self._emit_diag_progress_begin(
                                String("Checking ", bname),
                                String("Analyzing full file"),
                                UInt32(0),
                                cancel,
                            )
                        var pb = sess_p[].compute_diagnostics_phase_b(
                            job.tree,
                            job.item_tree,
                            job.interner,
                            job.text_arc.get(),
                            job.line_index,
                            rev,
                            job.arena_lineage_id,
                            UInt32(0),
                            UInt32(0),
                            List[LspDiagnostic](),
                            cancel,
                            ml_spans_opt=job.ml_spans_opt,
                        )
                        ran_ok = pb[0]
                        diag_res = pb[1].copy()
                        if diag_ptok.byte_length() > 0 and ran_ok:
                            self._emit_diag_progress_report(
                                diag_ptok,
                                String("Finalizing diagnostics"),
                                UInt32(100),
                            )
                elif use_two_phase:
                    var pa = sess_p[].compute_diagnostics_phase_a(
                        job.tree,
                        job.item_tree,
                        job.interner,
                        job.text_arc.get(),
                        job.line_index,
                        rev,
                        cancel,
                    )
                    if pa[0]:
                        var vis_res = pa[1].copy()
                        var vis_payloads = List[String]()
                        self._stdout_mu.lock()
                        self._mu.lock()
                        var cur_gen_a = UInt64(0)
                        if case .some(g) = self._uri_gens.find(job.uri):
                            cur_gen_a = g
                        var still_live = (
                            not self._stopping and cur_gen_a == job.generation
                        )
                        var cur_modern_a = self._modern_caps
                        if still_live:
                            # Publish Phase-A visible-range diagnostics immediately,
                            # keeping `_uri_done_gen < job.generation` until Phase B completes.
                            self._last_push_digest[
                                job.uri
                            ] = vis_res.diag_digest
                            if len(job.notebook_cells) > 0:
                                var parts = partition_diagnostics_by_cell(
                                    job.notebook_cells, vis_res.diagnostics
                                )
                                for pi in range(len(parts)):
                                    vis_payloads.append(
                                        encode_publish_diagnostics(
                                            parts[pi][0],
                                            parts[pi][2],
                                            Optional(parts[pi][1]),
                                            include_code=cur_modern_a,
                                        )
                                    )
                            elif not job.is_notebook_virtual:
                                vis_payloads.append(
                                    encode_publish_diagnostics(
                                        job.uri,
                                        vis_res.diagnostics,
                                        job.version,
                                        include_code=cur_modern_a,
                                    )
                                )
                        self._mu.unlock()
                        for pi in range(len(vis_payloads)):
                            _ = _write_all_fd1(vis_payloads[pi])
                        self._stdout_mu.unlock()

                        if still_live and not cancel.is_cancelled():
                            var bname = basename(job.file_path)
                            diag_ptok = self._emit_diag_progress_begin(
                                String("Checking ", bname),
                                String("Analyzing full file"),
                                UInt32(0),
                                cancel,
                            )
                            var pb = sess_p[].compute_diagnostics_phase_b(
                                job.tree,
                                job.item_tree,
                                job.interner,
                                job.text_arc.get(),
                                job.line_index,
                                rev,
                                job.arena_lineage_id,
                                pa[2],
                                pa[3],
                                pa[4],
                                cancel,
                                ml_spans_opt=job.ml_spans_opt,
                            )
                            ran_ok = pb[0]
                            diag_res = pb[1].copy()
                            if diag_ptok.byte_length() > 0 and ran_ok:
                                self._emit_diag_progress_report(
                                    diag_ptok,
                                    String("Finalizing diagnostics"),
                                    UInt32(100),
                                )
                else:
                    if (
                        job.force_full
                        and len(job.line_index.line_starts) > 2000
                        and not cancel.is_cancelled()
                    ):
                        var bname = basename(job.file_path)
                        diag_ptok = self._emit_diag_progress_begin(
                            String("Checking ", bname),
                            String("Analyzing full file"),
                            UInt32(0),
                            cancel,
                        )
                    var computed = sess_p[].compute_diagnostics(
                        job.tree,
                        job.item_tree,
                        job.interner,
                        job.text_arc.get(),
                        job.line_index,
                        rev,
                        job.tree_has_full_diags,
                        job.force_full,
                        cancel,
                        arena_lineage_id=job.arena_lineage_id,
                        ml_spans_opt=job.ml_spans_opt,
                    )
                    ran_ok = computed[0]
                    diag_res = computed[1].copy()
                    if diag_ptok.byte_length() > 0 and ran_ok:
                        self._emit_diag_progress_report(
                            diag_ptok,
                            String("Finalizing diagnostics"),
                            UInt32(100),
                        )

                if ran_ok:
                    var pub_payloads = List[String]()
                    self._stdout_mu.lock()
                    self._mu.lock()
                    var cur_gen = UInt64(0)
                    if case .some(g) = self._uri_gens.find(job.uri):
                        cur_gen = g
                    if not self._stopping and cur_gen == job.generation:
                        var ready_snap: Optional[LspSemanticSnapshot] = None
                        if (
                            sess_p[].sem_snapshot_gen != prev_snap_gen
                            and sess_p[].last_sem_snapshot.valid
                        ):
                            ready_snap = Optional(
                                sess_p[].last_sem_snapshot.copy()
                            )
                        self._ready_results[job.uri] = _DiagReadyResult(
                            job.uri, job.generation, diag_res, ready_snap
                        )
                        var prev_d = UInt64(0)
                        var had_prev = False
                        if case .some(pd) = self._last_push_digest.find(
                            job.uri
                        ):
                            prev_d = pd
                            had_prev = True
                        var cur_modern_b = self._modern_caps
                        if not had_prev or prev_d != diag_res.diag_digest:
                            self._last_push_digest[
                                job.uri
                            ] = diag_res.diag_digest
                            if len(job.notebook_cells) > 0:
                                var parts = partition_diagnostics_by_cell(
                                    job.notebook_cells, diag_res.diagnostics
                                )
                                for pi in range(len(parts)):
                                    pub_payloads.append(
                                        encode_publish_diagnostics(
                                            parts[pi][0],
                                            parts[pi][2],
                                            Optional(parts[pi][1]),
                                            include_code=cur_modern_b,
                                        )
                                    )
                            elif not job.is_notebook_virtual:
                                pub_payloads.append(
                                    encode_publish_diagnostics(
                                        job.uri,
                                        diag_res.diagnostics,
                                        job.version,
                                        include_code=cur_modern_b,
                                    )
                                )
                        self._uri_done_gen[job.uri] = job.generation
                    self._busy = False
                    self._applying_maint = False
                    self._active_uri = String("")
                    self._mu.unlock()
                    for pi in range(len(pub_payloads)):
                        _ = _write_all_fd1(pub_payloads[pi])
                    self._stdout_mu.unlock()
                    self._mu.lock()
                    self._cv_done.broadcast()
                    self._mu.unlock()
                else:
                    self._mu.lock()
                    self._busy = False
                    self._applying_maint = False
                    self._active_uri = String("")
                    self._cv_done.broadcast()
                    self._mu.unlock()
                if diag_ptok.byte_length() > 0:
                    self._emit_diag_progress_end(
                        diag_ptok,
                        String("Diagnostics ready") if ran_ok else String(
                            "Cancelled"
                        ),
                    )
            elif did_maint:
                self._mu.lock()
                self._applying_maint = False
                self._cv_done.broadcast()
                self._mu.unlock()


def _dispatch_worker_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    var dp = arg.unsafe_bitcast[_LspDispatchWorker]()
    dp[].run_loop()
    return None


struct _LspDispatchWorker(Deinitable, not Movable):
    """Persistent OS dispatch thread keeping `run_stdio` reader free for `$/cancelRequest`.

    Lock order: `_LspDispatchWorker._mu` is a strict leaf lock (never held during
    `handle_message` or stdout writes). Uses `perno.sys.thread.Thread.spawn_opt`
    (which passes `attr = NULL`, relying on the OS default thread stack).
    """

    var _mu: _PtMutex
    var _cv_work: _PtCond
    var _cv_done: _PtCond
    var _queue: List[String]
    var _eof_stop: Bool
    var _stopping: Bool
    var _shutdown_seen: Bool
    var _busy: Bool
    var _started: Bool
    var _thread: Thread
    var _srv_ptr: MutPointer[LspServerV4, MutUnsafeUntrackedOrigin]
    var _diag_ptr: MutPointer[_AsyncDiagWorker, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        srv_ptr: MutPointer[LspServerV4, MutUnsafeUntrackedOrigin],
        diag_ptr: MutPointer[_AsyncDiagWorker, MutUnsafeUntrackedOrigin],
    ):
        self._mu = _PtMutex()
        self._cv_work = _PtCond()
        self._cv_done = _PtCond()
        self._mu.init()
        self._cv_work.init()
        self._cv_done.init()
        self._queue = List[String]()
        self._eof_stop = False
        self._stopping = False
        self._shutdown_seen = False
        self._busy = False
        self._started = False
        self._thread = Thread()
        self._srv_ptr = srv_ptr
        self._diag_ptr = diag_ptr

    def start(mut self) raises:
        if self._started:
            return
        var self_ptr = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self._thread = Thread.spawn_opt(_dispatch_worker_entry, self_ptr)
        self._started = True

    def enqueue(mut self, var payload: String):
        var is_shutdown = False
        if '"shutdown"' in payload:
            var smsg = decode_jsonrpc_message(payload)
            if (
                smsg.kind == RpcMessageKind.request
                and smsg.method == "shutdown"
            ):
                is_shutdown = True
        self._mu.lock()
        if is_shutdown:
            self._shutdown_seen = True
        self._queue.append(payload^)
        self._cv_work.signal()
        self._mu.unlock()

    def enqueue_exit(mut self, var exit_payload: String) -> Bool:
        """Schedule `exit`; preserves FIFO queue on graceful shutdown, else drops queued work.

        Returns `True` when a prior `shutdown` request was seen (graceful exit).
        """
        self._mu.lock()
        var graceful = self._shutdown_seen
        if not graceful:
            self._queue.clear()
        self._queue.append(exit_payload^)
        self._eof_stop = True
        self._cv_work.broadcast()
        self._mu.unlock()
        return graceful

    def drain_and_join(mut self):
        if not self._started:
            return
        self._mu.lock()
        self._eof_stop = True
        self._cv_work.broadcast()
        self._mu.unlock()
        _ = self._thread.join()
        self._started = False

    def stop_and_join(mut self):
        if not self._started:
            return
        self._mu.lock()
        self._stopping = True
        self._cv_work.broadcast()
        self._cv_done.broadcast()
        self._mu.unlock()
        _ = self._thread.join()
        self._started = False

    def __deinit__(deinit self):
        if self._started:
            var sp = Pointer(to=self).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            sp[].stop_and_join()

    def run_loop(mut self):
        while True:
            var payload = String("")
            var has_item = False
            self._mu.lock()
            while (
                not self._stopping
                and not self._eof_stop
                and len(self._queue) == 0
            ):
                self._cv_work.wait(self._mu)
            if self._stopping:
                self._mu.unlock()
                break
            if len(self._queue) > 0:
                payload = self._queue[0].copy()
                var qn = len(self._queue)
                for i in range(1, qn):
                    self._queue[i - 1] = self._queue[i].copy()
                _ = self._queue.pop()
                self._busy = True
                has_item = True
            elif self._eof_stop:
                self._mu.unlock()
                break
            self._mu.unlock()

            if has_item:
                var outgoing = self._srv_ptr[].handle_message(payload)
                for i in range(len(outgoing)):
                    self._diag_ptr[].write_frame_stdout(outgoing[i])
                var should_exit = self._srv_ptr[].exit_requested
                self._mu.lock()
                self._busy = False
                if should_exit:
                    self._stopping = True
                self._cv_done.broadcast()
                self._mu.unlock()
                if should_exit:
                    break


# ---------------------------------------------------------------------------
# CLI Config
# ---------------------------------------------------------------------------


struct LspV4CliConfig(Copyable, Movable):
    var include_roots: List[String]
    var cache_dir: String
    var record_transcript_path: String
    var replay_path: String
    var disable_prebuilt_packages: Bool
    var extended_capabilities: Bool
    var compat_upstream: Bool
    var log_level: Int
    var doctor_mode: Bool
    var doctor_dir: String
    var doctor_json: Bool
    var max_workspace_files: Int
    var has_max_workspace_files: Bool
    var show_help: Bool
    var show_version: Bool

    def __init__(out self):
        self.include_roots = List[String]()
        self.cache_dir = String("")
        self.record_transcript_path = String("")
        self.replay_path = String("")
        self.disable_prebuilt_packages = False
        self.extended_capabilities = False
        self.compat_upstream = False
        self.log_level = LOG_LEVEL_WARN
        self.doctor_mode = False
        self.doctor_dir = String("")
        self.doctor_json = False
        self.max_workspace_files = 2048
        self.has_max_workspace_files = False
        self.show_help = False
        self.show_version = False

    def __init__(out self, *, copy: Self):
        self.include_roots = copy.include_roots.copy()
        self.cache_dir = copy.cache_dir
        self.record_transcript_path = copy.record_transcript_path
        self.replay_path = copy.replay_path
        self.disable_prebuilt_packages = copy.disable_prebuilt_packages
        self.extended_capabilities = copy.extended_capabilities
        self.compat_upstream = copy.compat_upstream
        self.log_level = copy.log_level
        self.doctor_mode = copy.doctor_mode
        self.doctor_dir = copy.doctor_dir
        self.doctor_json = copy.doctor_json
        self.max_workspace_files = copy.max_workspace_files
        self.has_max_workspace_files = copy.has_max_workspace_files
        self.show_help = copy.show_help
        self.show_version = copy.show_version


struct LspV4CliParseResult(Copyable, Movable):
    var ok: Bool
    var exit_code: Int
    var error_message: String
    var config: LspV4CliConfig

    def __init__(
        out self,
        ok: Bool,
        exit_code: Int,
        error_message: String,
        var config: LspV4CliConfig,
    ):
        self.ok = ok
        self.exit_code = exit_code
        self.error_message = error_message
        self.config = config^


def lsp_v4_usage_text() -> String:
    return (
        "Usage: mo-lsp [options]\n\nOptions:\n  --stdio                        "
        "    Use stdio transport (default no-op)\n  -I <dir>                   "
        "        Add module search root (repeatable)\n  --cache-dir <dir>      "
        "            Override BaseImage mmap cache directory\n "
        " --record-transcript <path>         Record framed stdio requests for"
        " replay\n  --replay <path>                    Replay recorded"
        " transcript deterministically\n  --max-workspace-files <N>         "
        " Maximum closed workspace files scanned (default: 2048)\n "
        " --disable-prebuilt-packages        Disable precompiled .mojoc/.moimg"
        " loading\n  --extended-capabilities            Advertise modern LSP"
        " 3.17 capabilities even for bare init\n  --compat-upstream            "
        "      Force legacy 18-key initialize response and omit diag codes\n "
        " --log-level <error|warn|info|debug>  Filter structured stderr logging"
        " (default: warn)\n  --doctor [workspace_dir]           Diagnose"
        " workspace, stdlib, cache, and config\n  --json                       "
        "      Emit --doctor output as JSON\n  -V, --version                   "
        "   Print version and exit\n  -h, --help                         Show"
        " this help message and exit\n"
    )


def parse_lsp_v4_cli_args(args: List[String]) -> LspV4CliParseResult:
    var cfg = LspV4CliConfig()
    var i = 0
    var n = len(args)
    while i < n:
        var arg = args[i]
        if arg == "-h" or arg == "--help":
            cfg.show_help = True
            i += 1
        elif arg == "-V" or arg == "--version":
            cfg.show_version = True
            i += 1
        elif arg == "--stdio":
            i += 1
        elif arg == "--disable-prebuilt-packages":
            cfg.disable_prebuilt_packages = True
            i += 1
        elif arg == "--extended-capabilities":
            cfg.extended_capabilities = True
            i += 1
        elif arg == "--compat-upstream":
            cfg.compat_upstream = True
            i += 1
        elif arg == "--json":
            cfg.doctor_json = True
            i += 1
        elif arg == "--doctor" or arg.startswith("--doctor="):
            cfg.doctor_mode = True
            if arg.startswith("--doctor="):
                cfg.doctor_dir = String(arg[byte=9:])
                i += 1
            elif i + 1 < n and not args[i + 1].startswith("-"):
                cfg.doctor_dir = args[i + 1]
                i += 2
            else:
                i += 1
        elif arg == "--log-level" or arg.startswith("--log-level="):
            var val: String
            if arg.startswith("--log-level="):
                val = String(arg[byte=12:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for --log-level"),
                    LspV4CliConfig(),
                )
            var lvl_opt = parse_log_level(val)
            if not lvl_opt:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp: invalid value for --log-level: ", val),
                    LspV4CliConfig(),
                )
            cfg.log_level = lvl_opt.value()
        elif arg == "--max-workspace-files" or arg.startswith(
            "--max-workspace-files="
        ):
            var val: String
            if arg.startswith("--max-workspace-files="):
                val = String(arg[byte=22:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for --max-workspace-files"),
                    LspV4CliConfig(),
                )
            try:
                var parsed_n = Int(val)
                if parsed_n <= 0:
                    raise Error("must be positive")
                cfg.max_workspace_files = parsed_n
                cfg.has_max_workspace_files = True
            except err:
                return LspV4CliParseResult(
                    False,
                    2,
                    String(
                        "mo-lsp: invalid value for --max-workspace-files: ",
                        val,
                        " (",
                        err,
                        ")",
                    ),
                    LspV4CliConfig(),
                )
        elif arg == "-I" or arg.startswith("-I"):
            var val: String
            if arg.byte_length() > 2:
                val = String(arg[byte=2:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for option -I"),
                    LspV4CliConfig(),
                )
            cfg.include_roots.append(val^)
        elif arg == "--cache-dir" or arg.startswith("--cache-dir="):
            var val: String
            if arg.startswith("--cache-dir="):
                val = String(arg[byte=12:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for --cache-dir"),
                    LspV4CliConfig(),
                )
            cfg.cache_dir = val^
        elif arg == "--record-transcript" or arg.startswith(
            "--record-transcript="
        ):
            var val: String
            if arg.startswith("--record-transcript="):
                val = String(arg[byte=20:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for --record-transcript"),
                    LspV4CliConfig(),
                )
            cfg.record_transcript_path = val^
        elif arg == "--replay" or arg.startswith("--replay="):
            var val: String
            if arg.startswith("--replay="):
                val = String(arg[byte=9:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for --replay"),
                    LspV4CliConfig(),
                )
            cfg.replay_path = val^
        elif (
            cfg.doctor_mode
            and cfg.doctor_dir.byte_length() == 0
            and not arg.startswith("-")
        ):
            cfg.doctor_dir = arg.copy()
            i += 1
        else:
            return LspV4CliParseResult(
                False,
                2,
                String("mo-lsp: unknown option: ", arg),
                LspV4CliConfig(),
            )
    return LspV4CliParseResult(True, 0, String(""), cfg^)


# ---------------------------------------------------------------------------
# Open Document State
# ---------------------------------------------------------------------------


def _try_update_line_index_single_line(
    mut li: FileLineIndex,
    old_text: String,
    new_text: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
) -> Bool:
    var old_bs = old_text.as_bytes()
    var rep_bs = replacement.as_bytes()
    var new_len = new_text.byte_length()
    var old_len = len(old_bs)
    if (
        edit_start < 0
        or edit_end < edit_start
        or edit_end > old_len
        or old_len != Int(li.source_len)
    ):
        return False
    var delta = len(rep_bs) - (edit_end - edit_start)
    if new_len != old_len + delta:
        return False
    for i in range(edit_start, edit_end):
        if old_bs[i] == UInt8(0x0A):
            return False
    var rep_non_ascii = False
    for i in range(len(rep_bs)):
        var b = rep_bs[i]
        if b == UInt8(0x0A):
            return False
        if b >= UInt8(0x80):
            rep_non_ascii = True
    var n_lines = len(li.line_starts)
    if n_lines == 0 or len(li.line_is_ascii) != n_lines:
        return False
    # Binary search line containing edit_start.
    var lo = 0
    var hi = n_lines - 1
    while lo < hi:
        var mid = (lo + hi + 1) // 2
        if Int(li.line_starts[mid]) <= edit_start:
            lo = mid
        else:
            hi = mid - 1
    var ln = lo
    if delta != 0:
        for k in range(ln + 1, n_lines):
            li.line_starts[k] = UInt32(Int64(li.line_starts[k]) + Int64(delta))
    li.source_len = UInt32(new_len)
    if rep_non_ascii:
        li.line_is_ascii[ln] = False
    elif not li.line_is_ascii[ln]:
        var lstart = Int(li.line_starts[ln])
        var lend = Int(li.line_starts[ln + 1]) if ln + 1 < n_lines else new_len
        var new_bs = new_text.as_bytes()
        var is_ascii = True
        for i in range(lstart, lend):
            if new_bs[i] >= UInt8(0x80):
                is_ascii = False
                break
        li.line_is_ascii[ln] = is_ascii
    return True


def _try_patch_item_tree_for_body_edit(
    mut item_tree: ItemTree,
    old_tree: GreenTree,
    new_tree: GreenTree,
) -> Bool:
    """Patch `ItemEntry.node_handle` in place for pure body-only `reparse_edit` updates.
    """
    if not old_tree.root.is_node() or not new_tree.root.is_node():
        return False
    ref arena = new_tree.arena[]
    var old_n = arena.node_child_count(old_tree.root)
    var new_n = arena.node_child_count(new_tree.root)
    var old_kids = List[GreenHandle](capacity=old_n)
    for i in range(old_n):
        var ch = arena.node_child_at(old_tree.root, i)
        if ch.is_node() and arena.child_kind(ch) == SyntaxKind.TRIVIA_GROUP:
            continue
        old_kids.append(ch)
    var new_kids = List[GreenHandle](capacity=new_n)
    for i in range(new_n):
        var ch = arena.node_child_at(new_tree.root, i)
        if ch.is_node() and arena.child_kind(ch) == SyntaxKind.TRIVIA_GROUP:
            continue
        new_kids.append(ch)
    if len(old_kids) != len(new_kids):
        return False

    var patches = List[Tuple[GreenHandle, GreenHandle]]()
    for i in range(len(old_kids)):
        var oc = old_kids[i]
        var nc = new_kids[i]
        if oc == nc:
            continue
        if not oc.is_node() or not nc.is_node():
            return False
        var ck = arena.child_kind(oc)
        if arena.child_kind(nc) != ck:
            return False
        if ck == SyntaxKind.DECL_FUNC:
            if not _non_block_children_match(arena, oc, nc):
                return False
            patches.append((oc, nc))
        elif (
            ck == SyntaxKind.DECL_STRUCT
            or ck == SyntaxKind.DECL_EXTENSION
            or ck == SyntaxKind.DECL_TRAIT
        ):
            if not _non_block_children_match(arena, oc, nc):
                return False
            var old_blk = GreenHandle.INVALID
            var new_blk = GreenHandle.INVALID
            for j in range(arena.node_child_count(oc)):
                var oj = arena.node_child_at(oc, j)
                var nj = arena.node_child_at(nc, j)
                if oj.is_node() and arena.child_kind(oj) == SyntaxKind.BLOCK:
                    old_blk = oj
                    new_blk = nj
                    break
            if not old_blk.is_node() or not new_blk.is_node():
                return False
            var om = List[GreenHandle]()
            for j in range(arena.node_child_count(old_blk)):
                var m = arena.node_child_at(old_blk, j)
                if (
                    m.is_node()
                    and arena.child_kind(m) == SyntaxKind.TRIVIA_GROUP
                ):
                    continue
                if m.is_node() and arena.child_kind(m) == SyntaxKind.STMT_LINE:
                    return False
                om.append(m)
            var nm = List[GreenHandle]()
            for j in range(arena.node_child_count(new_blk)):
                var m = arena.node_child_at(new_blk, j)
                if (
                    m.is_node()
                    and arena.child_kind(m) == SyntaxKind.TRIVIA_GROUP
                ):
                    continue
                if m.is_node() and arena.child_kind(m) == SyntaxKind.STMT_LINE:
                    return False
                nm.append(m)
            if len(om) != len(nm):
                return False
            for j in range(len(om)):
                if om[j] == nm[j]:
                    continue
                if (
                    not om[j].is_node()
                    or not nm[j].is_node()
                    or arena.child_kind(om[j]) != SyntaxKind.DECL_FUNC
                    or arena.child_kind(nm[j]) != SyntaxKind.DECL_FUNC
                ):
                    return False
                if not _non_block_children_match(arena, om[j], nm[j]):
                    return False
                patches.append((om[j], nm[j]))
            patches.append((oc, nc))
        else:
            return False

    if len(patches) == 0:
        return True
    if len(patches) > 8:
        return False

    var item_updates = List[Tuple[Int, GreenHandle]](capacity=len(patches))
    for pi in range(len(patches)):
        var old_h = patches[pi][0]
        var new_h = patches[pi][1]
        var found = False
        for k in range(len(item_tree.items)):
            if item_tree.items[k].node_handle == old_h:
                item_updates.append((k, new_h))
                found = True
                break
        if not found:
            return False
    for ui in range(len(item_updates)):
        item_tree.items[item_updates[ui][0]].node_handle = item_updates[ui][1]
    return True


comptime DEFAULT_MAX_WORKSPACE_BYTES: Int = 64 * 1024 * 1024
comptime DEFAULT_MAX_WS_SYM_FILE_BYTES: Int = 2 * 1024 * 1024
comptime DEFAULT_MAX_WS_SYM_FILES: Int = 2048


def _posix_file_size(path: String) -> Int64:
    var fd = posix_open(path, O_RDONLY | O_CLOEXEC)
    if fd < 0:
        return Int64(-1)
    var sz = posix_lseek(fd, Int64(0), SEEK_END)
    _ = posix_close(fd)
    return sz


def _is_virtual_notebook_filename(path: String) -> Bool:
    return String(basename(path)).startswith(".mo_nb_")


struct _CompactWsSymbol(Copyable, Movable):
    var name: String
    var kind: Int
    var container_name: String
    var uri: String
    var range: LspRange

    def __init__(
        out self,
        name: String,
        kind: Int,
        container_name: String,
        uri: String,
        range: LspRange,
    ):
        self.name = name.copy()
        self.kind = kind
        self.container_name = container_name.copy()
        self.uri = uri.copy()
        self.range = range

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.kind = copy.kind
        self.container_name = copy.container_name.copy()
        self.uri = copy.uri.copy()
        self.range = copy.range


struct _CachedFileSymbols(Copyable, Movable):
    var file_size: Int64
    var symbols: List[_CompactWsSymbol]

    def __init__(
        out self, file_size: Int64, var symbols: List[_CompactWsSymbol]
    ):
        self.file_size = file_size
        self.symbols = symbols^

    def __init__(out self, *, copy: Self):
        self.file_size = copy.file_size
        self.symbols = copy.symbols.copy()


struct _WorkspaceSymbolCache(Copyable, Movable):
    """Lazy compact cache of closed-file symbols parsed with `PARSE_LAZY_DECL`.
    """

    var max_files: Int
    var max_file_bytes: Int
    var entries: Dict[String, _CachedFileSymbols]
    var order: List[String]

    def __init__(
        out self,
        max_files: Int = DEFAULT_MAX_WS_SYM_FILES,
        max_file_bytes: Int = DEFAULT_MAX_WS_SYM_FILE_BYTES,
    ):
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.entries = Dict[String, _CachedFileSymbols]()
        self.order = List[String]()

    def __init__(out self, *, copy: Self):
        self.max_files = copy.max_files
        self.max_file_bytes = copy.max_file_bytes
        self.entries = copy.entries.copy()
        self.order = copy.order.copy()

    def clear(mut self):
        self.entries.clear()
        self.order.clear()

    def evict_path(mut self, path: String):
        if path in self.entries:
            try:
                _ = self.entries.pop(path)
            except err:
                _log_stderr(
                    "warn",
                    String("ws_sym_cache.evict_path"),
                    path,
                    String(err),
                )
        var kept = List[String](capacity=len(self.order))
        for i in range(len(self.order)):
            if self.order[i] != path:
                kept.append(self.order[i])
        self.order = kept^

    def get_or_load(
        mut self, path: String, uri: String, mut total_bytes_read: Int
    ) -> List[LspWorkspaceSymbol]:
        var out = List[LspWorkspaceSymbol]()
        if case .some(ref cached) = self.entries.find(path):
            for i in range(len(cached.symbols)):
                ref cs = cached.symbols[i]
                out.append(
                    LspWorkspaceSymbol(
                        cs.name,
                        cs.kind,
                        LspLocation(cs.uri, cs.range),
                        cs.container_name,
                    )
                )
            return out^

        var fsz = _posix_file_size(path)
        if fsz < Int64(0) or Int(fsz) > self.max_file_bytes:
            return out^
        if total_bytes_read + Int(fsz) > DEFAULT_MAX_WORKSPACE_BYTES:
            return out^
        var fs = OsFileSystem()
        var src: String
        try:
            src = fs.read_file(path)
        except err:
            _log_stderr(
                "warn",
                String("ws_sym_cache.read_file"),
                path,
                String(err),
            )
            return out^
        total_bytes_read += src.byte_length()
        if src.byte_length() > self.max_file_bytes:
            return out^

        var tree = parse_source(src, PARSE_LAZY_DECL)
        var interner = StringInterner()
        var itree = extract_item_tree_from_tree(
            FileId(UInt32(0)), tree, interner
        )
        var li = FileLineIndex(src)
        var syms = collect_file_workspace_symbols(
            uri, tree, itree, interner, src, li
        )
        var compact = List[_CompactWsSymbol](capacity=len(syms))
        for i in range(len(syms)):
            ref s = syms[i]
            compact.append(
                _CompactWsSymbol(
                    s.name,
                    s.kind,
                    s.container_name,
                    s.location.file_path,
                    s.location.range,
                )
            )
            out.append(s.copy())
        if len(self.entries) >= self.max_files and len(self.order) > 0:
            var oldest = self.order[0]
            self.evict_path(oldest)
        self.entries[path] = _CachedFileSymbols(fsz, compact^)
        self.order.append(path.copy())
        return out^


@always_inline
def _ml_byte_unsafe_for_shift(b: UInt8) -> Bool:
    return (
        b == UInt8(ord('"'))
        or b == UInt8(ord("'"))
        or b == UInt8(ord("\\"))
        or b == UInt8(ord("#"))
        or b == UInt8(ord("`"))
        or b == UInt8(ord("\n"))
        or b == UInt8(ord("\r"))
    )


def _try_shift_ml_spans_single_line(
    cached_ml: FrozenArc[MlSpansIndex],
    old_text: String,
    edit_start: Int,
    edit_end: Int,
    replacement: String,
) -> Optional[FrozenArc[MlSpansIndex]]:
    """Shift cached multiline string spans strictly after `edit_end` on safe single-line edits.
    """
    var old_bs = old_text.as_bytes()
    var rep_bs = replacement.as_bytes()
    var old_len = len(old_bs)
    if edit_start < 0 or edit_end < edit_start or edit_end > old_len:
        return None
    if edit_start > 0 and old_bs[edit_start - 1] == UInt8(ord("\\")):
        return None
    if edit_end < old_len and (
        old_bs[edit_end] == UInt8(ord('"'))
        or old_bs[edit_end] == UInt8(ord("'"))
    ):
        return None
    for i in range(edit_start, edit_end):
        if _ml_byte_unsafe_for_shift(old_bs[i]):
            return None
    for i in range(len(rep_bs)):
        if _ml_byte_unsafe_for_shift(rep_bs[i]):
            return None
    ref idx = cached_ml.get()
    var n_spans = len(idx.spans)
    for i in range(n_spans):
        if i < len(idx.closed) and not idx.closed[i]:
            return None
        var sp = idx.spans[i]
        if edit_start <= sp[1] and edit_end >= sp[0]:
            return None
    var delta = len(rep_bs) - (edit_end - edit_start)
    if delta == 0:
        return Optional(cached_ml)
    var shifted = MlSpansIndex()
    shifted.spans = List[Tuple[Int, Int]](capacity=n_spans)
    shifted.closed = idx.closed.copy()
    for i in range(n_spans):
        var sp = idx.spans[i]
        if sp[0] > edit_end:
            shifted.spans.append((sp[0] + delta, sp[1] + delta))
        else:
            shifted.spans.append(sp)
    return Optional(FrozenArc[MlSpansIndex](shifted^))


struct OpenDocV4(Copyable, Movable):
    var uri: String
    var file_path: String
    var module_name: String
    var file_id: FileId
    var text_arc: FrozenArc[String]
    var version: Optional[Int64]
    var tree: GreenTree
    var item_tree: ItemTree
    var interner: StringInterner
    var line_index: FileLineIndex
    var last_diag_result: LspDiagnosticsResult
    var last_push_digest: UInt64
    var has_published: Bool
    var base_arena_nodes: Int
    var diag_gen: UInt64
    var tree_has_full_diags: Bool
    var arena_lineage_id: UInt64
    var sem_snapshot: LspSemanticSnapshot
    var cached_extra_locals: List[CompletionLocalBinding]
    var is_notebook_virtual: Bool
    var ml_spans_cache: Optional[FrozenArc[MlSpansIndex]]
    var structured_tree_cache: Optional[GreenTree]
    var cached_exports_ready: Bool
    var cached_exports: List[AutoImportCandidate]

    def __init__(
        out self,
        uri: String,
        file_path: String,
        file_id: FileId,
        text: String,
        version: Optional[Int64],
        skip_init_match_diags: Bool = False,
        module_name: String = "",
        is_notebook_virtual: Bool = False,
        text_arc_override: Optional[FrozenArc[String]] = None,
    ):
        self.uri = uri
        self.file_path = file_path
        self.module_name = module_name.copy()
        self.file_id = file_id
        if case .some(t_arc) = text_arc_override:
            self.text_arc = t_arc
        else:
            self.text_arc = FrozenArc[String](text.copy())
        self.version = version
        self.tree = parse_source(self.text_arc.get(), PARSE_FULL)
        var interner = StringInterner()
        self.item_tree = extract_item_tree_from_tree(
            file_id, self.tree, interner
        )
        self.interner = interner^
        self.line_index = FileLineIndex(self.text_arc.get())
        if skip_init_match_diags:
            self.last_diag_result = LspDiagnosticsResult(
                file_path, List[LspDiagnostic](), UInt64(0), String("0"), False
            )
        else:
            var init_diags = _collect_syntax_lsp_diags(
                file_path, self.tree, self.text_arc.get(), self.line_index
            )
            var mdiags = collect_match_diagnostics(
                file_path,
                self.text_arc.get(),
                self.line_index,
                self.tree,
                self.item_tree,
                self.interner,
            )
            for mi in range(len(mdiags)):
                init_diags.append(mdiags[mi].copy())
            _sort_and_dedup_diags(init_diags)
            self.last_diag_result = build_diagnostics_result(
                file_path, self.text_arc.get(), init_diags
            )
        self.last_push_digest = UInt64(0)
        self.has_published = False
        self.base_arena_nodes = self.tree.arena[].node_count()
        self.diag_gen = UInt64(0)
        self.tree_has_full_diags = True
        self.arena_lineage_id = UInt64(1)
        self.sem_snapshot = LspSemanticSnapshot()
        self.cached_extra_locals = List[CompletionLocalBinding]()
        self.is_notebook_virtual = is_notebook_virtual
        self.ml_spans_cache = None
        self.structured_tree_cache = None
        self.cached_exports_ready = False
        self.cached_exports = List[AutoImportCandidate]()

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.file_path = copy.file_path
        self.module_name = copy.module_name.copy()
        self.file_id = copy.file_id
        self.text_arc = copy.text_arc
        self.version = copy.version
        self.tree = copy.tree.copy()
        self.item_tree = copy.item_tree.copy()
        self.interner = copy.interner.copy()
        self.line_index = copy.line_index.copy()
        self.last_diag_result = copy.last_diag_result.copy()
        self.last_push_digest = copy.last_push_digest
        self.has_published = copy.has_published
        self.base_arena_nodes = copy.base_arena_nodes
        self.diag_gen = copy.diag_gen
        self.tree_has_full_diags = copy.tree_has_full_diags
        self.arena_lineage_id = copy.arena_lineage_id
        self.sem_snapshot = copy.sem_snapshot.copy()
        self.cached_extra_locals = copy.cached_extra_locals.copy()
        self.is_notebook_virtual = copy.is_notebook_virtual
        self.ml_spans_cache = copy.ml_spans_cache
        if case .some(ref st) = copy.structured_tree_cache:
            self.structured_tree_cache = Optional(st.copy())
        else:
            self.structured_tree_cache = None
        self.cached_exports_ready = copy.cached_exports_ready
        self.cached_exports = copy.cached_exports.copy()

    def get_or_build_ml_spans(mut self) -> FrozenArc[MlSpansIndex]:
        if case .some(cached) = self.ml_spans_cache:
            return cached
        ref txt = self.text_arc.get()
        var bs = txt.as_bytes()
        var built = FrozenArc[MlSpansIndex](build_ml_spans_index(bs, len(bs)))
        self.ml_spans_cache = Optional(built)
        return built

    def get_or_build_structured_tree(mut self) -> GreenTree:
        if case .some(ref cached) = self.structured_tree_cache:
            return cached.copy()
        var built = parse_source(self.text_arc.get(), PARSE_STRUCTURED)
        self.structured_tree_cache = Optional(built.copy())
        return built^

    def refresh_text(mut self, new_text: String, version: Optional[Int64]):
        self.text_arc = FrozenArc[String](new_text.copy())
        self.ml_spans_cache = None
        self.structured_tree_cache = None
        self.cached_exports_ready = False
        self.cached_exports.clear()
        self.version = version
        self.tree = parse_source(self.text_arc.get(), PARSE_FULL)
        var interner = StringInterner()
        self.item_tree = extract_item_tree_from_tree(
            self.file_id, self.tree, interner
        )
        self.interner = interner^
        self.line_index = FileLineIndex(self.text_arc.get())
        self.base_arena_nodes = self.tree.arena[].node_count()
        self.tree_has_full_diags = True
        self.arena_lineage_id += UInt64(1)
        var sdiags = collect_syntax_diagnostics(
            self.file_path, self.tree, self.text_arc.get(), self.line_index
        )
        self.last_diag_result = build_diagnostics_result(
            self.file_path, self.text_arc.get(), sdiags
        )

    def refresh_text_tracked_arc(
        mut self,
        new_text_arc: FrozenArc[String],
        version: Optional[Int64],
        single_ranged: Bool,
        edit_start: Int,
        edit_end: Int,
        replacement: String,
    ) -> Bool:
        var old_arc = self.text_arc
        var old_tree = self.tree.copy()
        var arena_cap = self.base_arena_nodes * 2 + 4096
        var used_incremental = False
        var did_fb = True
        if single_ranged and self.tree.arena[].node_count() <= arena_cap:
            # Keep `reparse_edit` rather than `reparse_edit_in_place` because:
            # 1. `GreenTree.copy()` shares `ArcPointer[GreenArena]` with `_AsyncDiagWorker`.
            # 2. `InPlaceIncrementalResult` discards spliced `SyntaxDiagnostic`s.
            var inc = reparse_edit(
                self.tree, old_arc.get(), edit_start, edit_end, replacement
            )
            did_fb = inc.did_fallback
            self.tree = inc.tree.copy()
            # `reparse_edit` splices all `SyntaxDiagnostic`s to match `parse_source`.
            self.tree_has_full_diags = True
            if did_fb:
                self.base_arena_nodes = self.tree.arena[].node_count()
                self.arena_lineage_id += UInt64(1)
            used_incremental = True
        if not used_incremental:
            self.tree = parse_source(new_text_arc.get(), PARSE_FULL)
            self.base_arena_nodes = self.tree.arena[].node_count()
            self.tree_has_full_diags = True
            self.arena_lineage_id += UInt64(1)
        self.text_arc = new_text_arc
        self.structured_tree_cache = None
        if single_ranged:
            if case .some(cached_ml) = self.ml_spans_cache:
                self.ml_spans_cache = _try_shift_ml_spans_single_line(
                    cached_ml, old_arc.get(), edit_start, edit_end, replacement
                )
            else:
                self.ml_spans_cache = None
        else:
            self.ml_spans_cache = None
        self.version = version
        var patched_items = False
        if used_incremental and not did_fb:
            patched_items = _try_patch_item_tree_for_body_edit(
                self.item_tree, old_tree, self.tree
            )
        if not patched_items:
            var interner = StringInterner()
            self.item_tree = extract_item_tree_from_tree(
                self.file_id, self.tree, interner
            )
            self.interner = interner^
            self.cached_exports_ready = False
            self.cached_exports.clear()
        if not (
            single_ranged
            and _try_update_line_index_single_line(
                self.line_index,
                old_arc.get(),
                new_text_arc.get(),
                edit_start,
                edit_end,
                replacement,
            )
        ):
            self.line_index = FileLineIndex(new_text_arc.get())
        return patched_items

    def refresh_text_tracked(
        mut self,
        new_text: String,
        version: Optional[Int64],
        single_ranged: Bool,
        edit_start: Int,
        edit_end: Int,
        replacement: String,
    ) -> Bool:
        return self.refresh_text_tracked_arc(
            FrozenArc[String](new_text.copy()),
            version,
            single_ranged,
            edit_start,
            edit_end,
            replacement,
        )


# ---------------------------------------------------------------------------
# `LspServerV4`
# ---------------------------------------------------------------------------


def _check_std_mojoc_at_prefix(prefix: String) -> Optional[String]:
    if prefix.byte_length() == 0:
        return None
    var candidate = join(prefix, "lib", "mojo", "std.mojoc")
    if isfile(candidate):
        return Optional(candidate.copy())
    return None


def _resolve_lsp_std_mojoc_fallback(
    log_level: Int = LOG_LEVEL_WARN,
) -> Optional[String]:
    """Locate `std.mojoc` via `MODULAR_HOME` or executable-relative prefixes without mutating env.
    """
    var mod_home = posix_getenv("MODULAR_HOME")
    if mod_home.byte_length() > 0:
        if case .some(p) = _check_std_mojoc_at_prefix(mod_home):
            return Optional(p.copy())
        var mod_parent = dirname(mod_home)
        if case .some(p) = _check_std_mojoc_at_prefix(mod_parent):
            return Optional(p.copy())

    var exe_candidates = List[String]()
    try:
        exe_candidates.append(realpath(String("/proc/self/exe")))
    except err:
        _log_stderr(
            "warn",
            String("startup"),
            String("/proc/self/exe"),
            String("realpath failed: ", err),
            min_level=log_level,
        )
    var raw_args = argv()
    if len(raw_args) > 0:
        var a0 = String(raw_args[0])
        if a0.byte_length() > 0:
            try:
                exe_candidates.append(realpath(a0))
            except err:
                _log_stderr(
                    "warn",
                    String("startup"),
                    a0,
                    String("realpath failed: ", err),
                    min_level=log_level,
                )

    for i in range(len(exe_candidates)):
        var exe_dir = dirname(exe_candidates[i])
        if exe_dir.byte_length() == 0:
            continue
        var parent1 = dirname(exe_dir)
        if case .some(p) = _check_std_mojoc_at_prefix(
            join(parent1, ".pixi", "envs", "default")
        ):
            return Optional(p.copy())
        if case .some(p) = _check_std_mojoc_at_prefix(parent1):
            return Optional(p.copy())
        var parent2 = dirname(parent1)
        if parent2.byte_length() > 0 and parent2 != parent1:
            if case .some(p) = _check_std_mojoc_at_prefix(
                join(parent2, ".pixi", "envs", "default")
            ):
                return Optional(p.copy())
    return None


struct LspServerV4(Deinitable, not Movable):
    """Stateful concurrent LSP 3.17 server powered by `perno` + `mo_v4`."""

    var scheduler: LspScheduler
    var rctx: ResolverContext
    var disable_prebuilt_packages: Bool
    var extended_capabilities: Bool
    var compat_upstream: Bool
    var log_level: Int
    var cache_dir: String
    var client_caps: InitializeClientCaps
    var modern_caps: Bool
    var max_workspace_files: Int
    var base_image: Optional[FrozenBaseImage]
    var _pending_std_mojoc_path: String
    var _loaded_std_mojoc_path: String
    var _loaded_base_cache_path: String
    var workspace_folders: List[String]
    var _cli_overrides: LspRuntimeSettings
    var _config_file_settings: LspRuntimeSettings
    var _init_options_settings: LspRuntimeSettings
    var _did_change_config_settings: LspRuntimeSettings
    var runtime_settings: LspRuntimeSettings
    var _formatter_path: String
    var _formatter_kind: String
    var _formatter_ready: Bool
    var _next_server_req_id_val: Int64
    var _next_progress_seq: Int64
    var _watchers_registered: Bool
    var _exit_signal: ArcPointer[Atomic[UInt64]]
    var _ws_closed_auto_import: List[AutoImportCandidate]
    var _ws_closed_auto_import_paths: List[String]
    var _ws_auto_import_warm: Bool
    var _sync_sessions: _FileDiagSessionCache
    var _diag_worker_ptr: Optional[
        MutPointer[_AsyncDiagWorker, MutUnsafeUntrackedOrigin]
    ]
    var _next_diag_gen: UInt64
    var sem_cache: SemanticTokensCache
    var comp_cache: CompletionCache
    var include_roots: List[String]
    var explicit_include_roots: List[String]
    var last_completion_uri: String
    var docs: Dict[String, OpenDocV4]
    var doc_order: List[String]
    var _open_doc_versions: Dict[FileId, Int64]
    var notebooks: Dict[String, OpenNotebook]
    var cell_to_notebook: Dict[String, String]
    var virtual_to_notebook: Dict[String, String]
    var _ws_sym_cache: _WorkspaceSymbolCache
    var virtual_docs: Dict[String, String]
    var virtual_doc_order: List[String]
    var initialized: Bool
    var shutdown_requested: Bool
    var exit_requested: Bool
    var exit_code: Int
    var _pending_payload: String

    def __init__(
        out self,
        var config: LspV4CliConfig = LspV4CliConfig(),
        base_image_override: Optional[FrozenBaseImage] = None,
    ):
        self.scheduler = LspScheduler()
        var vfs = VfsStore(OsFileSystem())
        var dedup_roots = List[String]()
        var seen_roots = Set[String]()
        for ri in range(len(config.include_roots)):
            var nr = safe_normpath(vfs.normalize_path(config.include_roots[ri]))
            if nr.byte_length() > 0 and nr not in seen_roots:
                seen_roots.add(nr.copy())
                dedup_roots.append(nr^)

        var bimg = base_image_override
        var pending_std = String("")
        var loaded_std = String("")
        var loaded_cache_path = String("")
        if not bimg and not config.disable_prebuilt_packages:
            var std_opt = discover_std_mojoc_path(
                dedup_roots, String(""), String("")
            )
            if not std_opt:
                std_opt = _resolve_lsp_std_mojoc_fallback(config.log_level)
            if case .some(std_path) = std_opt:
                var info = _compute_moimg_cache_info(
                    std_path, config.cache_dir, dedup_roots
                )
                if info[0] and isfile(info[3]):
                    try:
                        var img = FrozenBaseImage.open(
                            info[3], verify_checksum=False, advise_random=False
                        )
                        bimg = Optional(img)
                        loaded_std = std_path.copy()
                        loaded_cache_path = info[3].copy()
                    except err:
                        _log_stderr(
                            "warn",
                            String("startup"),
                            info[3],
                            String(
                                (
                                    "corrupt cached base image, deferring"
                                    " rebuild: "
                                ),
                                err,
                            ),
                            min_level=config.log_level,
                        )
                        pending_std = std_path.copy()
                else:
                    # Defer cold `.moimg` build to `initialize` so `$/progress` can stream live.
                    pending_std = std_path.copy()
            else:
                _log_stderr(
                    "warn",
                    String("startup"),
                    String("-"),
                    String(
                        "stdlib base image deferred: std.mojoc not found yet"
                    ),
                    min_level=config.log_level,
                )

        var auto_defaults = LspRuntimeSettings()
        auto_defaults.max_workspace_files = 2048
        var cli_ov = LspRuntimeSettings()
        if (
            config.has_max_workspace_files
            or (
                config.max_workspace_files > 0
                and config.max_workspace_files != 2048
            )
        ) and config.max_workspace_files > 0:
            cli_ov.max_workspace_files = config.max_workspace_files
            cli_ov.mask.has_max_workspace_files = True
        var eff_settings = merge_settings_precedence(
            auto_defaults,
            LspRuntimeSettings(),
            LspRuntimeSettings(),
            LspRuntimeSettings(),
            cli_ov,
        )

        self.disable_prebuilt_packages = config.disable_prebuilt_packages
        self.extended_capabilities = config.extended_capabilities
        self.compat_upstream = config.compat_upstream
        self.log_level = config.log_level
        self.cache_dir = config.cache_dir.copy()
        self.client_caps = InitializeClientCaps()
        self.modern_caps = False
        self.max_workspace_files = (
            eff_settings.max_workspace_files if eff_settings.max_workspace_files
            > 0 else 2048
        )
        self.base_image = bimg
        self._pending_std_mojoc_path = pending_std^
        self._loaded_std_mojoc_path = loaded_std^
        self._loaded_base_cache_path = loaded_cache_path^
        self.workspace_folders = List[String]()
        self._cli_overrides = cli_ov^
        self._config_file_settings = LspRuntimeSettings()
        self._init_options_settings = LspRuntimeSettings()
        self._did_change_config_settings = LspRuntimeSettings()
        self.runtime_settings = eff_settings^
        self._formatter_path = String("")
        self._formatter_kind = String("none")
        self._formatter_ready = False
        self._next_server_req_id_val = Int64(1)
        self._next_progress_seq = Int64(1)
        self._watchers_registered = False
        self._exit_signal = ArcPointer(Atomic[UInt64](UInt64(0)))
        self._ws_closed_auto_import = List[AutoImportCandidate]()
        self._ws_closed_auto_import_paths = List[String]()
        self._ws_auto_import_warm = False
        self.include_roots = dedup_roots.copy()
        self.explicit_include_roots = dedup_roots.copy()
        self.rctx = ResolverContext(
            vfs^,
            bimg,
            dedup_roots.copy(),
            String(""),
            config.disable_prebuilt_packages,
        )
        self._sync_sessions = _FileDiagSessionCache(
            dedup_roots.copy(),
            config.disable_prebuilt_packages,
            bimg,
            unused_warnings=self.runtime_settings.diagnostics.unused_warnings,
            deprecated_warnings=self.runtime_settings.diagnostics.deprecated_warnings,
            modern_caps=False,
            log_level=config.log_level,
        )
        self._diag_worker_ptr = None
        self._next_diag_gen = UInt64(0)
        self.sem_cache = SemanticTokensCache()
        self.comp_cache = CompletionCache()
        self.last_completion_uri = String("")
        self.docs = Dict[String, OpenDocV4]()
        self.doc_order = List[String]()
        self._open_doc_versions = Dict[FileId, Int64]()
        self.notebooks = Dict[String, OpenNotebook]()
        self.cell_to_notebook = Dict[String, String]()
        self.virtual_to_notebook = Dict[String, String]()
        self._ws_sym_cache = _WorkspaceSymbolCache(
            max_files=self.max_workspace_files
        )
        self.virtual_docs = Dict[String, String]()
        self.virtual_doc_order = List[String]()
        self.initialized = False
        self.shutdown_requested = False
        self.exit_requested = False
        self.exit_code = 1
        self._pending_payload = String("")

    def _log(
        self,
        level: StaticString,
        method: String,
        req_id: String,
        detail: String,
    ):
        _log_stderr(level, method, req_id, detail, min_level=self.log_level)

    def _next_server_req_id(mut self) -> JsonRpcId:
        if case .some(wp) = self._diag_worker_ptr:
            return wp[].next_server_req_id()
        var id = JsonRpcId.from_int(self._next_server_req_id_val)
        self._next_server_req_id_val += Int64(1)
        return id^

    def _alloc_ws_progress_token(
        mut self, prefix: StaticString = "mo-lsp-ws-"
    ) -> String:
        var ptok = String(prefix, self._next_progress_seq)
        self._next_progress_seq += Int64(1)
        return ptok^

    def _ws_progress_enabled(self) -> Bool:
        return not self.compat_upstream and self.client_caps.work_done_progress

    def _ws_progress_tick(
        mut self,
        mut prog: _LazyWorkProgress,
        done: Int,
        total: Int,
        message: String,
        mut outgoing: List[String],
    ):
        if not prog.enabled or prog.ended:
            return
        var now = UInt64(perf_counter_ns())
        if (
            now < prog.start_ns
            or (now - prog.start_ns) < WORK_PROGRESS_THRESHOLD_NS
        ):
            return
        var pct = UInt32(0)
        if total > 0:
            var raw_pct = (done * 100) // total
            if raw_pct < 0:
                raw_pct = 0
            elif raw_pct > 100:
                raw_pct = 100
            pct = UInt32(raw_pct)
        if pct < prog.last_pct:
            pct = prog.last_pct
        if not prog.started:
            prog.started = True
            prog.token = self._alloc_ws_progress_token()
            prog.last_report_ns = now
            prog.last_pct = pct
            self._emit_live_frame(
                encode_work_done_progress_create(
                    self._next_server_req_id(), prog.token
                ),
                outgoing,
            )
            self._emit_live_frame(
                encode_progress_begin(
                    prog.token,
                    prog.title,
                    cancellable=True,
                    message=message,
                    percentage=pct,
                ),
                outgoing,
            )
            return
        if (
            now >= prog.last_report_ns
            and (now - prog.last_report_ns) >= WORK_PROGRESS_REPORT_INTERVAL_NS
        ) or (pct != prog.last_pct and pct == UInt32(100)):
            prog.last_report_ns = now
            prog.last_pct = pct
            self._emit_live_frame(
                encode_progress_report(
                    prog.token, message=message, percentage=pct
                ),
                outgoing,
            )

    def _ws_progress_end(
        mut self,
        mut prog: _LazyWorkProgress,
        message: String,
        mut outgoing: List[String],
    ):
        if not prog.started or prog.ended:
            return
        prog.ended = True
        self._emit_live_frame(
            encode_progress_end(prog.token, message=message), outgoing
        )

    def _emit_live_frame(mut self, frame: String, mut outgoing: List[String]):
        if case .some(wp) = self._diag_worker_ptr:
            wp[].write_frame_stdout(frame)
        else:
            outgoing.append(frame)

    def _emit_refresh_requests(mut self, mut outgoing: List[String]):
        if self.compat_upstream:
            return
        if self.client_caps.ws_inlay_hint_refresh:
            outgoing.append(
                encode_inlay_hint_refresh_request(self._next_server_req_id())
            )
        if self.client_caps.ws_code_lens_refresh:
            outgoing.append(
                encode_code_lens_refresh_request(self._next_server_req_id())
            )
        if self.client_caps.ws_diagnostics_refresh:
            outgoing.append(
                encode_diagnostic_refresh_request(self._next_server_req_id())
            )
        if self.client_caps.ws_semantic_tokens_refresh:
            outgoing.append(
                encode_semantic_tokens_refresh_request(
                    self._next_server_req_id()
                )
            )

    def _invalidate_auto_import_cache(mut self):
        self._ws_auto_import_warm = False
        self._ws_closed_auto_import.clear()
        self._ws_closed_auto_import_paths.clear()

    def _is_path_excluded(self, fp: String) -> Bool:
        if len(self.runtime_settings.exclude_paths) == 0:
            return False
        if len(self.workspace_folders) == 0:
            return _is_excluded_path(
                fp,
                String(""),
                self.runtime_settings.exclude_paths,
                allow_leaf_match=True,
            )
        for i in range(len(self.workspace_folders)):
            if _is_excluded_path(
                fp,
                self.workspace_folders[i],
                self.runtime_settings.exclude_paths,
                allow_leaf_match=True,
            ):
                return True
        return False

    def _canon_root_key(self, raw_path: String) -> String:
        var norm = safe_normpath(raw_path)
        if isdir(norm) or isfile(norm):
            try:
                return safe_normpath(realpath(norm))
            except err:
                self._log(
                    "warn",
                    String("roots"),
                    norm,
                    String("realpath failed: ", err),
                )
        return norm^

    def _reload_all_workspace_configs(mut self):
        var merged = LspRuntimeSettings()
        for i in range(len(self.workspace_folders)):
            var folder = self.workspace_folders[i]
            var res = load_workspace_config_file_with_error(folder)
            if case .some(loaded) = res[0]:
                if self.log_level >= LOG_LEVEL_DEBUG:
                    self._log(
                        "debug",
                        String("config"),
                        loaded[0],
                        String("loaded workspace config"),
                    )
                merged.merge_workspace_folder_config(loaded[1], folder)
            elif res[2].byte_length() > 0:
                self._log("warn", String("config"), res[1], res[2])
        self._config_file_settings = merged^

    def _compute_effective_include_roots(self) -> List[String]:
        var out = List[String]()
        var seen = Set[String]()
        for i in range(len(self.explicit_include_roots)):
            var norm = safe_normpath(self.explicit_include_roots[i])
            if norm.byte_length() == 0:
                continue
            var key = self._canon_root_key(norm)
            if key not in seen:
                seen.add(key^)
                out.append(norm^)
        var auto_roots = discover_include_roots_o1(
            self.workspace_folders, self.runtime_settings.exclude_paths
        )
        for i in range(len(auto_roots)):
            var norm = safe_normpath(auto_roots[i])
            if norm.byte_length() == 0:
                continue
            var key = self._canon_root_key(norm)
            if key not in seen:
                seen.add(key^)
                out.append(norm^)
        if len(self.runtime_settings.include_paths) > 0:
            for pi in range(len(self.runtime_settings.include_paths)):
                var raw_inc = self.runtime_settings.include_paths[pi]
                if raw_inc.byte_length() == 0:
                    continue
                if raw_inc.startswith("/") or len(self.workspace_folders) == 0:
                    var norm = safe_normpath(raw_inc)
                    if isdir(norm) and not self._is_path_excluded(norm):
                        var key = self._canon_root_key(norm)
                        if key not in seen:
                            seen.add(key^)
                            out.append(norm^)
                else:
                    for fi in range(len(self.workspace_folders)):
                        var cand = safe_normpath(
                            join(self.workspace_folders[fi], raw_inc)
                        )
                        if isdir(cand) and not self._is_path_excluded(cand):
                            var key = self._canon_root_key(cand)
                            if key not in seen:
                                seen.add(key^)
                                out.append(cand^)
        return out^

    def _apply_include_roots(mut self, new_roots: List[String]) raises -> Bool:
        if len(new_roots) == len(self.include_roots):
            var same = True
            for i in range(len(new_roots)):
                if new_roots[i] != self.include_roots[i]:
                    same = False
                    break
            if same:
                return False

        var is_append = len(new_roots) >= len(self.include_roots)
        if is_append:
            for i in range(len(self.include_roots)):
                if new_roots[i] != self.include_roots[i]:
                    is_append = False
                    break

        if is_append:
            for i in range(len(self.include_roots), len(new_roots)):
                var r = new_roots[i]
                self.rctx.add_include_root(r)
                self._sync_sessions.add_include_root(r)
                if case .some(wp) = self._diag_worker_ptr:
                    wp[].add_include_root(r)
        else:
            var bimg = self.base_image
            var roots_copy = new_roots.copy()
            var dis = self.disable_prebuilt_packages
            var rp = Pointer(to=self.rctx)
            rp.unsafe_deinit_pointee()

            def _mk_rctx() {
                imm bimg, imm roots_copy, imm dis
            } -> ResolverContext:
                return ResolverContext(
                    VfsStore(OsFileSystem()),
                    bimg,
                    roots_copy.copy(),
                    String(""),
                    dis,
                )

            rp.unsafe_write(init_with=_mk_rctx)
            self._open_doc_versions.clear()
            for di in range(len(self.doc_order)):
                var u = self.doc_order[di]
                if u in self.docs:
                    var fpath = self.docs[u].file_path.copy()
                    var text_arc = self.docs[u].text_arc
                    var ver = self.docs[u].version
                    var new_fid = self.rctx.open_overlay(fpath, text_arc.get())
                    self.docs[u].file_id = new_fid
                    self.docs[u].item_tree.file_id = new_fid
                    self.docs[u].sem_snapshot = LspSemanticSnapshot()
                    self.docs[u].cached_extra_locals.clear()
                    self.sem_cache.remove_uri(u)
                    if case .some(v) = ver:
                        self._open_doc_versions[new_fid] = v
                    _ = self.scheduler.publish_snapshot_arc(
                        u, new_fid, ver.or_else(Int64(0)), text_arc
                    )
            self._sync_sessions.set_include_roots(new_roots)
            if case .some(wp) = self._diag_worker_ptr:
                wp[].set_include_roots(new_roots)

        self.include_roots = new_roots.copy()
        self._ws_sym_cache.clear()
        self.comp_cache.clear_imported_members()
        self._invalidate_auto_import_cache()
        for di in range(len(self.doc_order)):
            var u = self.doc_order[di]
            if u in self.docs:
                self.docs[u].module_name = compute_lsp_module_name(
                    self.docs[u].file_path, self.include_roots
                )
        return True

    def _ensure_base_image_for_roots(
        mut self, tok: CancelToken, mut outgoing: List[String]
    ) raises:
        if self.disable_prebuilt_packages:
            return
        var std_opt = discover_std_mojoc_path(
            self.workspace_folders,
            self.runtime_settings.mojo_path,
            self.runtime_settings.std_mojoc_path,
        )
        var std_path = String("")
        if case .some(sp) = std_opt:
            std_path = sp.copy()
        elif self._pending_std_mojoc_path.byte_length() > 0:
            std_path = self._pending_std_mojoc_path.copy()
        if std_path.byte_length() == 0:
            return
        var info = _compute_moimg_cache_info(
            std_path, self.cache_dir, self.include_roots
        )
        if (
            self.base_image
            and std_path == self._loaded_std_mojoc_path
            and info[0]
            and info[3] == self._loaded_base_cache_path
        ):
            return

        var is_cold_miss = not info[0] or not isfile(info[3])
        var emit_prog = (
            is_cold_miss
            and not self.compat_upstream
            and self.client_caps.work_done_progress
        )
        var ptok = String("")
        if emit_prog:
            ptok = String("mo-lsp-moimg-", self._next_progress_seq)
            self._next_progress_seq += Int64(1)
            self._emit_live_frame(
                encode_work_done_progress_create(
                    self._next_server_req_id(), ptok
                ),
                outgoing,
            )
            self._emit_live_frame(
                encode_progress_begin(
                    ptok,
                    String("Building Mojo stdlib index"),
                    cancellable=False,
                    message=String("Lowering std.mojoc"),
                    percentage=UInt32(0),
                ),
                outgoing,
            )

        var loaded = load_or_build_base_image_at_path(
            std_path,
            cache_dir=self.cache_dir,
            disable_prebuilt=False,
            cancel=tok,
            include_roots=self.include_roots,
        )
        if emit_prog:
            self._emit_live_frame(
                encode_progress_report(
                    ptok,
                    message=String("Finalizing base image"),
                    percentage=UInt32(100),
                ),
                outgoing,
            )
            self._emit_live_frame(
                encode_progress_end(
                    ptok,
                    message=String(
                        "Mojo stdlib ready"
                    ) if loaded.image else String("Mojo stdlib unavailable"),
                ),
                outgoing,
            )

        if case .some(img) = loaded.image:
            self.base_image = Optional(img)
            self._loaded_std_mojoc_path = std_path.copy()
            self._loaded_base_cache_path = loaded.cache_path.copy()
            self._pending_std_mojoc_path = String("")
            self.rctx.set_base_image(img)
            self._sync_sessions.set_base_image(img)
            if case .some(wp) = self._diag_worker_ptr:
                wp[].set_base_image(img)
            self.comp_cache.clear_imported_members()
            self._ws_sym_cache.clear()
            self._invalidate_auto_import_cache()
            for di in range(len(self.doc_order)):
                var u = self.doc_order[di]
                if u in self.docs:
                    self.docs[u].sem_snapshot = LspSemanticSnapshot()
                    self.docs[u].cached_extra_locals.clear()
                    self.sem_cache.remove_uri(u)
            if self.log_level >= LOG_LEVEL_DEBUG:
                self._log(
                    "debug",
                    String("stdlib"),
                    std_path,
                    String("base image ready"),
                )
        elif loaded.error_message.byte_length() > 0:
            self._log("warn", String("stdlib"), std_path, loaded.error_message)

    def _ensure_formatter_discovered(mut self):
        if self._formatter_ready:
            return
        var cli_opt = discover_mojo_cli_path(
            self.workspace_folders, self.runtime_settings.mojo_path
        )
        var discovered = discover_mojo_formatter(
            self.runtime_settings.mojo_path, cli_opt.or_else(String(""))
        )
        self._formatter_path = discovered[0].copy()
        self._formatter_kind = discovered[1].copy()
        self._formatter_ready = True

    def _apply_formatting_option_defaults(
        self, params: Json[_, _], mut opts: LspFormattingOptions
    ):
        var has_tab = False
        var has_spaces = False
        if case .some(onode) = json_get_object(params, "options"):
            if onode.get("tabSize"):
                has_tab = True
            if onode.get("insertSpaces"):
                has_spaces = True
        if not has_tab and self.runtime_settings.formatting.tab_size > 0:
            opts.tab_size = self.runtime_settings.formatting.tab_size
        if not has_spaces:
            opts.insert_spaces = self.runtime_settings.formatting.insert_spaces

    def _apply_runtime_settings(
        mut self,
        tok: CancelToken,
        mut outgoing: List[String],
        emit_refresh: Bool,
        rerun_diags_on_change: Bool,
    ) raises:
        var auto_defaults = LspRuntimeSettings()
        auto_defaults.max_workspace_files = 2048
        var prev = self.runtime_settings.copy()
        self.runtime_settings = merge_settings_precedence(
            auto_defaults,
            self._config_file_settings,
            self._init_options_settings,
            self._did_change_config_settings,
            self._cli_overrides,
        )
        self.max_workspace_files = (
            self.runtime_settings.max_workspace_files if self.runtime_settings.max_workspace_files
            > 0 else 2048
        )
        self._ws_sym_cache.max_files = self.max_workspace_files

        var exclude_changed = (
            prev.exclude_paths != self.runtime_settings.exclude_paths
        )
        if exclude_changed:
            self._invalidate_auto_import_cache()
        var roots_changed = self._apply_include_roots(
            self._compute_effective_include_roots()
        )
        var db_ms = self.runtime_settings.diagnostics.debounce_ms
        if db_ms < 0:
            db_ms = 0
        self.scheduler.debouncer.min_ms = db_ms
        self.scheduler.debouncer.max_ms = db_ms if db_ms > 150 else 150
        self.scheduler.debouncer.current_ms = db_ms
        var diag_changed = (
            prev.diagnostics.unused_warnings
            != self.runtime_settings.diagnostics.unused_warnings
            or prev.diagnostics.deprecated_warnings
            != self.runtime_settings.diagnostics.deprecated_warnings
        )
        var stdlib_cfg_changed = (
            prev.mojo_path != self.runtime_settings.mojo_path
            or prev.std_mojoc_path != self.runtime_settings.std_mojoc_path
        )
        if prev.mojo_path != self.runtime_settings.mojo_path:
            self._formatter_ready = False
        if stdlib_cfg_changed or roots_changed or not self.base_image:
            self._ensure_base_image_for_roots(tok, outgoing)
        self._sync_sessions.set_diag_settings(
            self.runtime_settings.diagnostics.unused_warnings,
            self.runtime_settings.diagnostics.deprecated_warnings,
            self.modern_caps,
            self.client_caps.diag_tag_support,
        )
        if case .some(wp) = self._diag_worker_ptr:
            wp[].set_diag_settings(
                self.runtime_settings.diagnostics.unused_warnings,
                self.runtime_settings.diagnostics.deprecated_warnings,
                self.modern_caps,
                self.client_caps.diag_tag_support,
            )
        if emit_refresh:
            self._emit_refresh_requests(outgoing)
        if rerun_diags_on_change and (
            roots_changed
            or diag_changed
            or stdlib_cfg_changed
            or exclude_changed
        ):
            for di in range(len(self.doc_order)):
                var u = self.doc_order[di]
                if u in self.docs:
                    self._enqueue_or_run_diagnostics(
                        u,
                        force_full=True,
                        outgoing=outgoing,
                        reset_push_digest=True,
                    )

    def _warm_ws_auto_import_cache(mut self, tok: CancelToken):
        if self._ws_auto_import_warm or tok.is_cancelled():
            return
        self._ws_closed_auto_import.clear()
        self._ws_closed_auto_import_paths.clear()
        var open_paths = Set[String]()
        for i in range(len(self.doc_order)):
            var u = self.doc_order[i]
            if case .some(doc) = self.docs.find(u):
                open_paths.add(doc.file_path.copy())
        var seen_closed = Set[String]()
        var scanned_files = len(open_paths)
        var total_bytes_read = 0
        var max_cands = self.max_workspace_files * 8
        if max_cands < 128:
            max_cands = 128
        if max_cands > 4096:
            max_cands = 4096
        for ri in range(len(self.include_roots)):
            if (
                tok.is_cancelled()
                or scanned_files >= self.max_workspace_files
                or total_bytes_read >= DEFAULT_MAX_WORKSPACE_BYTES
                or len(self._ws_closed_auto_import) >= max_cands
            ):
                break
            var remaining = self.max_workspace_files - scanned_files
            if remaining <= 0:
                break
            var discovered = list_module_files_impl(
                self.rctx.state.vfs,
                self.include_roots[ri],
                max_files=remaining + len(open_paths) + len(seen_closed),
                skip_third_party=False,
                cancel=tok,
            )
            for fi in range(len(discovered)):
                if (
                    tok.is_cancelled()
                    or scanned_files >= self.max_workspace_files
                    or total_bytes_read >= DEFAULT_MAX_WORKSPACE_BYTES
                    or len(self._ws_closed_auto_import) >= max_cands
                ):
                    break
                var fp = discovered[fi]
                if (
                    fp in open_paths
                    or fp in seen_closed
                    or _is_virtual_notebook_filename(fp)
                    or self._is_path_excluded(fp)
                ):
                    continue
                seen_closed.add(fp.copy())
                scanned_files += 1
                var mod_name = compute_lsp_module_name(fp, self.include_roots)
                if mod_name.byte_length() == 0:
                    continue
                var csyms = self._ws_sym_cache.get_or_load(
                    fp, fs_path_to_uri(fp), total_bytes_read
                )
                for j in range(len(csyms)):
                    if len(self._ws_closed_auto_import) >= max_cands:
                        break
                    ref cs = csyms[j]
                    if (
                        cs.container_name.byte_length() > 0
                        or cs.name.byte_length() == 0
                        or cs.name.startswith("_")
                    ):
                        continue
                    if case .some(dk) = _sym_kind_to_core_decl_kind(cs.kind):
                        self._ws_closed_auto_import.append(
                            AutoImportCandidate(cs.name, mod_name, dk)
                        )
                        self._ws_closed_auto_import_paths.append(fp.copy())
        if not tok.is_cancelled():
            self._ws_auto_import_warm = True

    def _get_auto_import_candidates(
        mut self,
        exclude_uri: String,
        tok: CancelToken = CancelToken.none(),
        prefix: String = "",
    ) -> List[AutoImportCandidate]:
        var out = List[AutoImportCandidate]()
        if tok.is_cancelled():
            return out^
        var open_paths = Set[String]()
        for i in range(len(self.doc_order)):
            var u = self.doc_order[i]
            if case .some(ref doc) = self.docs.find(u):
                open_paths.add(doc.file_path.copy())
        var p_lo = _ascii_lower_simple(prefix)
        var has_prefix = p_lo.byte_length() > 0
        var closed_n = len(self._ws_closed_auto_import)
        for ci in range(closed_n):
            if (ci & 63) == 0 and tok.is_cancelled():
                return out^
            if (
                ci < len(self._ws_closed_auto_import_paths)
                and self._ws_closed_auto_import_paths[ci] in open_paths
            ):
                continue
            ref cand = self._ws_closed_auto_import[ci]
            if has_prefix and not _ascii_subseq_match_ci(p_lo, cand.name):
                continue
            out.append(cand.copy())
        var max_cands = len(out) + 512
        for i in range(len(self.doc_order)):
            if tok.is_cancelled() or len(out) >= max_cands:
                break
            var u = self.doc_order[i]
            if u == exclude_uri or u not in self.docs:
                continue
            try:
                if (
                    self.docs[u].is_notebook_virtual
                    or self.docs[u].module_name.byte_length() == 0
                ):
                    continue
                if not self.docs[u].cached_exports_ready:
                    var syms = collect_file_workspace_symbols(
                        u,
                        self.docs[u].tree,
                        self.docs[u].item_tree,
                        self.docs[u].interner,
                        self.docs[u].text_arc.get(),
                        self.docs[u].line_index,
                    )
                    var exps = List[AutoImportCandidate]()
                    for j in range(len(syms)):
                        ref s = syms[j]
                        if (
                            s.container_name.byte_length() > 0
                            or s.name.byte_length() == 0
                            or s.name.startswith("_")
                        ):
                            continue
                        if case .some(dk) = _sym_kind_to_core_decl_kind(s.kind):
                            exps.append(
                                AutoImportCandidate(s.name, String(""), dk)
                            )
                    self.docs[u].cached_exports = exps^
                    self.docs[u].cached_exports_ready = True
                var mod_nm = self.docs[u].module_name
                ref exps = self.docs[u].cached_exports
                for j in range(len(exps)):
                    if len(out) >= max_cands:
                        break
                    if has_prefix and not _ascii_subseq_match_ci(
                        p_lo, exps[j].name
                    ):
                        continue
                    out.append(
                        AutoImportCandidate(exps[j].name, mod_nm, exps[j].kind)
                    )
            except err:
                _log_stderr(
                    "warn",
                    String("auto_import.open_doc"),
                    u,
                    String(err),
                    min_level=self.log_level,
                )
        return out^

    def _translate_in_call_item(
        self, item: LspCallHierarchyItem
    ) -> LspCallHierarchyItem:
        if case .some(tr) = self._translate_req_range(item.uri, item.range):
            var sel = item.selection_range
            if case .some(ts) = self._translate_req_range(
                item.uri, item.selection_range
            ):
                sel = ts[1]
            return LspCallHierarchyItem(
                name=item.name,
                kind=item.kind,
                uri=tr[0],
                range=tr[1],
                selection_range=sel,
                detail=item.detail,
                tags=item.tags,
                data_json=item.data_json,
            )
        return item.copy()

    def _translate_out_call_item(
        self, item: LspCallHierarchyItem
    ) -> Optional[LspCallHierarchyItem]:
        if case .some(nb_uri) = self.virtual_to_notebook.find(item.uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                if case .some(mr) = nb.virtual_range_to_cell(item.range):
                    var sel = mr[1]
                    if case .some(ms) = nb.virtual_range_to_cell(
                        item.selection_range
                    ):
                        if ms[0] == mr[0]:
                            sel = ms[1]
                    return Optional(
                        LspCallHierarchyItem(
                            name=item.name,
                            kind=item.kind,
                            uri=mr[0],
                            range=mr[1],
                            selection_range=sel,
                            detail=item.detail,
                            tags=item.tags,
                            data_json=item.data_json,
                        )
                    )
                if case .some(ms) = nb.virtual_range_to_cell(
                    item.selection_range
                ):
                    return Optional(
                        LspCallHierarchyItem(
                            name=item.name,
                            kind=item.kind,
                            uri=ms[0],
                            range=ms[1],
                            selection_range=ms[1],
                            detail=item.detail,
                            tags=item.tags,
                            data_json=item.data_json,
                        )
                    )
            return None
        return Optional(item.copy())

    def _translate_in_type_item(
        self, item: LspTypeHierarchyItem
    ) -> LspTypeHierarchyItem:
        if case .some(tr) = self._translate_req_range(item.uri, item.range):
            var sel = item.selection_range
            if case .some(ts) = self._translate_req_range(
                item.uri, item.selection_range
            ):
                sel = ts[1]
            return LspTypeHierarchyItem(
                name=item.name,
                kind=item.kind,
                uri=tr[0],
                range=tr[1],
                selection_range=sel,
                detail=item.detail,
                tags=item.tags,
                data_json=item.data_json,
            )
        return item.copy()

    def _translate_out_type_item(
        self, item: LspTypeHierarchyItem
    ) -> Optional[LspTypeHierarchyItem]:
        if case .some(nb_uri) = self.virtual_to_notebook.find(item.uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                if case .some(mr) = nb.virtual_range_to_cell(item.range):
                    var sel = mr[1]
                    if case .some(ms) = nb.virtual_range_to_cell(
                        item.selection_range
                    ):
                        if ms[0] == mr[0]:
                            sel = ms[1]
                    return Optional(
                        LspTypeHierarchyItem(
                            name=item.name,
                            kind=item.kind,
                            uri=mr[0],
                            range=mr[1],
                            selection_range=sel,
                            detail=item.detail,
                            tags=item.tags,
                            data_json=item.data_json,
                        )
                    )
                if case .some(ms) = nb.virtual_range_to_cell(
                    item.selection_range
                ):
                    return Optional(
                        LspTypeHierarchyItem(
                            name=item.name,
                            kind=item.kind,
                            uri=ms[0],
                            range=ms[1],
                            selection_range=ms[1],
                            detail=item.detail,
                            tags=item.tags,
                            data_json=item.data_json,
                        )
                    )
            return None
        return Optional(item.copy())

    def _translate_out_from_ranges(
        self, source_vuri: String, ranges: List[LspRange]
    ) -> List[LspRange]:
        if case .some(nb_uri) = self.virtual_to_notebook.find(source_vuri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                var out = List[LspRange](capacity=len(ranges))
                for i in range(len(ranges)):
                    if case .some(mr) = nb.virtual_range_to_cell(ranges[i]):
                        out.append(mr[1])
                return out^
        return ranges.copy()

    def _uri_to_path(self, uri: String) -> String:
        if case .some(p) = uri_to_fs_path(uri):
            return p
        # upstream: Mojo/tools/mojo-lsp-server/MojoServer.cpp:2569 (accept `test://` URIs)
        if uri.startswith("test:///"):
            return String(uri[byte=7:])
        if uri.startswith("test://"):
            return String(uri[byte=7:])
        return uri

    def _resolve_doc_uri(self, req_uri: String) -> Optional[String]:
        if req_uri in self.docs:
            return Optional(req_uri.copy())
        # upstream: Mojo/tools/mojo-lsp-server/MojoServer.cpp:2541,3079 — match by URI path.
        var req_path = self._uri_to_path(req_uri)
        for i in range(len(self.doc_order)):
            var u = self.doc_order[i]
            if case .some(doc) = self.docs.find(u):
                if doc.file_path == req_path:
                    return Optional(u.copy())
        return None

    def _store_virtual_doc(mut self, vuri: String, content: String):
        if vuri in self.virtual_docs:
            self.virtual_docs[vuri] = content
            var kept = List[String](capacity=len(self.virtual_doc_order))
            for i in range(len(self.virtual_doc_order)):
                if self.virtual_doc_order[i] != vuri:
                    kept.append(self.virtual_doc_order[i])
            kept.append(vuri)
            self.virtual_doc_order = kept^
            return
        while len(self.virtual_doc_order) >= MAX_VIRTUAL_DOCS:
            var oldest = self.virtual_doc_order[0]
            var shifted = List[String](capacity=len(self.virtual_doc_order) - 1)
            for i in range(1, len(self.virtual_doc_order)):
                shifted.append(self.virtual_doc_order[i])
            self.virtual_doc_order = shifted^
            if oldest in self.virtual_docs:
                try:
                    _ = self.virtual_docs.pop(oldest)
                except err:
                    _log_stderr(
                        "warn",
                        String("virtual_docs.evict"),
                        oldest,
                        String(err),
                        min_level=self.log_level,
                    )
        self.virtual_docs[vuri] = content
        self.virtual_doc_order.append(vuri)

    def _drain_async_diag_results(mut self):
        if case .some(wp) = self._diag_worker_ptr:
            var ready = wp[].drain_ready()
            for i in range(len(ready)):
                ref rr = ready[i]
                if rr.uri in self.docs:
                    try:
                        if rr.generation >= self.docs[rr.uri].diag_gen:
                            self.docs[
                                rr.uri
                            ].last_diag_result = rr.diag_result.copy()
                            self.docs[
                                rr.uri
                            ].last_push_digest = rr.diag_result.diag_digest
                            self.docs[rr.uri].has_published = True
                        if case .some(ref snap) = rr.sem_snapshot:
                            if snap.valid:
                                self.docs[rr.uri].sem_snapshot = snap.copy()
                                var ex = _snapshot_extra_locals(snap)
                                self.docs[rr.uri].cached_extra_locals = ex^
                    except err:
                        _log_stderr(
                            "warn",
                            String("drain_async_diag_results"),
                            rr.uri,
                            String(err),
                            min_level=self.log_level,
                        )

    def _alloc_diag_gen(mut self) -> UInt64:
        self._next_diag_gen += UInt64(1)
        return self._next_diag_gen

    def _translate_req_doc_uri(self, req_uri: String) -> Tuple[String, String]:
        """Return `(effective_uri, cell_uri_if_notebook_else_empty)`."""
        if case .some(nb_uri) = self.cell_to_notebook.find(req_uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                return (nb.virtual_uri.copy(), req_uri.copy())
        return (req_uri.copy(), String(""))

    def _translate_req_pos(
        self, req_uri: String, pos: LspPosition
    ) -> Optional[Tuple[String, LspPosition, String]]:
        if case .some(nb_uri) = self.cell_to_notebook.find(req_uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                if case .some(vpos) = nb.cell_to_virtual_pos(req_uri, pos):
                    return Optional(
                        (nb.virtual_uri.copy(), vpos, req_uri.copy())
                    )
            return None
        return Optional((req_uri.copy(), pos, String("")))

    def _translate_req_range(
        self, req_uri: String, rng: LspRange
    ) -> Optional[Tuple[String, LspRange, String]]:
        if case .some(nb_uri) = self.cell_to_notebook.find(req_uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                if case .some(vrng) = nb.cell_to_virtual_range(req_uri, rng):
                    return Optional(
                        (nb.virtual_uri.copy(), vrng, req_uri.copy())
                    )
            return None
        return Optional((req_uri.copy(), rng, String("")))

    def _translate_out_range(
        self, cell_uri: String, rng: LspRange
    ) -> Optional[LspRange]:
        if cell_uri.byte_length() == 0:
            return Optional(rng)
        if case .some(nb_uri) = self.cell_to_notebook.find(cell_uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                if case .some(mapped) = nb.virtual_range_to_cell(rng):
                    if mapped[0] == cell_uri:
                        return Optional(mapped[1])
        return None

    def _translate_out_location(
        self, loc: LspLocation
    ) -> Optional[LspLocation]:
        if case .some(nb_uri) = self.virtual_to_notebook.find(loc.file_path):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                if case .some(mapped) = nb.virtual_range_to_cell(loc.range):
                    return Optional(LspLocation(mapped[0], mapped[1]))
            return None
        return Optional(loc.copy())

    def _translate_workspace_edit(
        self, edit: LspWorkspaceEdit
    ) -> LspWorkspaceEdit:
        var out = LspWorkspaceEdit()
        for ui in range(len(edit.uris)):
            var u = edit.uris[ui]
            if case .some(nb_uri) = self.virtual_to_notebook.find(u):
                if case .some(ref nb) = self.notebooks.find(nb_uri):
                    for ei in range(len(edit.edits[ui])):
                        ref te = edit.edits[ui][ei]
                        if case .some(mapped) = nb.virtual_range_to_cell(
                            te.range
                        ):
                            out.add_edit(
                                mapped[0], LspTextEdit(mapped[1], te.new_text)
                            )
                    continue
            for ei in range(len(edit.edits[ui])):
                out.add_edit(u, edit.edits[ui][ei].copy())
        return out^

    def _notebook_cells_for_uri(
        self, uri: String
    ) -> List[NotebookCellDiagSlice]:
        if case .some(nb_uri) = self.virtual_to_notebook.find(uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                return nb.cell_diag_slices()
        return List[NotebookCellDiagSlice]()

    def _filter_shift_doc_symbols(
        self, cell_uri: String, syms: DocumentSymbolTree
    ) -> DocumentSymbolTree:
        if cell_uri.byte_length() == 0:
            return syms.copy()
        var out = DocumentSymbolTree()
        for ri in range(len(syms.roots)):
            var root_idx = syms.roots[ri]
            ref rn = syms.nodes[root_idx]
            if case .some(_) = self._translate_out_range(
                cell_uri, rn.selection_range
            ):
                var stack = List[Tuple[Int, Int]]()
                stack.append((root_idx, -1))
                while len(stack) > 0:
                    var top = stack.pop()
                    var src_i = top[0]
                    var dst_parent = top[1]
                    ref sn = syms.nodes[src_i]
                    var r_mapped = self._translate_out_range(cell_uri, sn.range)
                    var sr_mapped = self._translate_out_range(
                        cell_uri, sn.selection_range
                    )
                    if not sr_mapped:
                        continue
                    var use_r = (
                        r_mapped.value() if r_mapped else sr_mapped.value()
                    )
                    var new_i = out.add_symbol(
                        sn.name,
                        sn.kind,
                        use_r,
                        sr_mapped.value(),
                        sn.detail,
                        sn.deprecated,
                        dst_parent,
                    )
                    var ci = len(sn.children) - 1
                    while ci >= 0:
                        stack.append((sn.children[ci], new_i))
                        ci -= 1
        return out^

    def _filter_shift_folding_ranges(
        self, cell_uri: String, folds: List[LspFoldingRange]
    ) -> List[LspFoldingRange]:
        if cell_uri.byte_length() == 0:
            return folds.copy()
        if case .some(nb_uri) = self.cell_to_notebook.find(cell_uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                var cidx = nb.find_cell_index(cell_uri)
                if cidx < 0:
                    return List[LspFoldingRange]()
                ref c = nb.cells[cidx]
                var out = List[LspFoldingRange]()
                for fi in range(len(folds)):
                    ref f = folds[fi]
                    if (
                        f.start_line >= c.v_start_line
                        and f.end_line < c.v_end_line
                    ):
                        out.append(
                            LspFoldingRange(
                                f.start_line - c.v_start_line,
                                f.end_line - c.v_start_line,
                                f.start_character,
                                f.end_character,
                                f.kind,
                            )
                        )
                return out^
        return List[LspFoldingRange]()

    def _slice_shift_sem_tokens(
        mut self,
        uri: String,
        cell_uri: String,
        opt_range: Optional[LspRange],
    ) raises -> SemanticTokens:
        ref doc = self.docs[uri]
        if cell_uri.byte_length() == 0:
            if case .some(rng) = opt_range:
                return self.sem_cache.compute_range(
                    doc.tree, doc.text_arc.get(), doc.line_index, rng
                )
            return self.sem_cache.compute_full(
                uri, doc.tree, doc.text_arc.get(), doc.line_index
            )
        if case .some(nb_uri) = self.cell_to_notebook.find(cell_uri):
            if case .some(ref nb) = self.notebooks.find(nb_uri):
                var cidx = nb.find_cell_index(cell_uri)
                if cidx < 0 or nb.cells[cidx].line_count == UInt32(0):
                    return SemanticTokens(None, List[UInt32]())
                ref c = nb.cells[cidx]
                var q_rng = opt_range.value() if opt_range else LspRange(
                    LspPosition(c.v_start_line, UInt32(0)),
                    LspPosition(c.v_end_line - UInt32(1), UInt32(0x7FFFFFFF)),
                )
                var raw = self.sem_cache.compute_range(
                    doc.tree, doc.text_arc.get(), doc.line_index, q_rng
                )
                var shifted = List[UInt32](capacity=len(raw.data))
                var abs_line: UInt32 = 0
                var abs_col: UInt32 = 0
                var prev_out_line: UInt32 = 0
                var prev_out_col: UInt32 = 0
                var first = True
                var ti = 0
                while ti + 4 < len(raw.data):
                    var dl = raw.data[ti]
                    var dc = raw.data[ti + 1]
                    var ln = raw.data[ti + 2]
                    var tt = raw.data[ti + 3]
                    var tm = raw.data[ti + 4]
                    abs_line += dl
                    abs_col = dc if dl > UInt32(0) else abs_col + dc
                    if abs_line >= c.v_start_line and abs_line < c.v_end_line:
                        var out_line = abs_line - c.v_start_line
                        var od_line = (
                            out_line if first else out_line - prev_out_line
                        )
                        var od_col = (
                            abs_col if (
                                first or od_line > UInt32(0)
                            ) else abs_col
                            - prev_out_col
                        )
                        shifted.append(od_line)
                        shifted.append(od_col)
                        shifted.append(ln)
                        shifted.append(tt)
                        shifted.append(tm)
                        prev_out_line = out_line
                        prev_out_col = abs_col
                        first = False
                    ti += 5
                return SemanticTokens(None, shifted^)
        return SemanticTokens(None, List[UInt32]())

    def _enqueue_or_run_diagnostics(
        mut self,
        uri: String,
        force_full: Bool,
        mut outgoing: List[String],
        reset_push_digest: Bool = False,
        phase_a_already_sent: Bool = False,
        pre_pub_digest: Optional[UInt64] = None,
    ) raises:
        if uri not in self.docs:
            return
        if (
            self.modern_caps
            and self.runtime_settings.diagnostics.unused_warnings
            and self.client_caps.diag_tag_support
        ):
            _ = self.docs[uri].get_or_build_ml_spans()
        if case .some(wp) = self._diag_worker_ptr:
            var wp_val = wp
            var gen = self._alloc_diag_gen()
            self.docs[uri].diag_gen = gen
            var nb_cells = self._notebook_cells_for_uri(uri)
            ref doc = self.docs[uri]
            var job = _DiagJob(
                uri=uri,
                file_path=doc.file_path,
                text_arc=doc.text_arc,
                version=doc.version,
                generation=gen,
                tree=doc.tree,
                item_tree=doc.item_tree,
                interner=doc.interner,
                line_index=doc.line_index,
                tree_has_full_diags=doc.tree_has_full_diags,
                force_full=force_full,
                arena_lineage_id=doc.arena_lineage_id,
                notebook_cells=nb_cells,
                is_notebook_virtual=doc.is_notebook_virtual,
                ml_spans_opt=doc.ml_spans_cache,
                phase_a_already_sent=phase_a_already_sent,
                pre_pub_digest=pre_pub_digest,
            )
            wp_val[].enqueue(job^, reset_push_digest=reset_push_digest)
            return
        if reset_push_digest:
            self.docs[uri].has_published = False
        var emit_sync_prog = (
            force_full
            and len(self.docs[uri].line_index.line_starts) > 2000
            and self._ws_progress_enabled()
        )
        var sync_ptok = String("")
        if emit_sync_prog:
            var bname = basename(self.docs[uri].file_path)
            sync_ptok = self._alloc_ws_progress_token("mo-lsp-diag-")
            outgoing.append(
                encode_work_done_progress_create(
                    self._next_server_req_id(), sync_ptok
                )
            )
            outgoing.append(
                encode_progress_begin(
                    sync_ptok,
                    String("Checking ", bname),
                    cancellable=False,
                    message=String("Analyzing full file"),
                    percentage=UInt32(0),
                )
            )
        try:
            self._refresh_doc_diagnostics(uri, force_full=force_full)
        except err:
            if emit_sync_prog:
                outgoing.append(
                    encode_progress_end(sync_ptok, message=String("Failed"))
                )
            raise err
        self._maybe_push_diagnostics(uri, outgoing)
        if emit_sync_prog:
            outgoing.append(
                encode_progress_report(
                    sync_ptok,
                    message=String("Finalizing diagnostics"),
                    percentage=UInt32(100),
                )
            )
            outgoing.append(
                encode_progress_end(
                    sync_ptok, message=String("Diagnostics ready")
                )
            )

    def _refresh_doc_diagnostics(
        mut self, uri: String, force_full: Bool = False
    ) raises:
        if uri not in self.docs:
            return
        var fpath = self.docs[uri].file_path
        var sess_p = self._sync_sessions.get_or_create(uri, fpath)
        ref doc = self.docs[uri]
        var rev = UInt64(doc.version.or_else(Int64(0)))
        var res_pair = sess_p[].compute_diagnostics(
            doc.tree,
            doc.item_tree,
            doc.interner,
            doc.text_arc.get(),
            doc.line_index,
            rev,
            doc.tree_has_full_diags,
            force_full,
            CancelToken.none(),
            arena_lineage_id=doc.arena_lineage_id,
            ml_spans_opt=doc.ml_spans_cache,
        )
        if res_pair[0]:
            self.docs[uri].last_diag_result = res_pair[1].copy()
            if sess_p[].last_sem_snapshot.valid:
                self.docs[uri].sem_snapshot = sess_p[].last_sem_snapshot.copy()
                var ex = _snapshot_extra_locals(sess_p[].last_sem_snapshot)
                self.docs[uri].cached_extra_locals = ex^

    def _collect_workspace_file_docs(
        mut self, cancel: CancelToken = CancelToken.none()
    ) -> List[WorkspaceFileDoc]:
        var disabled_prog = _LazyWorkProgress(False, String(""))
        var unused_out = List[String]()
        return self._collect_workspace_file_docs_with_progress(
            cancel, disabled_prog, unused_out
        )

    def _collect_workspace_file_docs_with_progress(
        mut self,
        cancel: CancelToken,
        mut prog: _LazyWorkProgress,
        mut outgoing: List[String],
    ) -> List[WorkspaceFileDoc]:
        var out = List[WorkspaceFileDoc]()
        var seen_paths = Dict[String, Bool]()
        var total_bytes = 0
        var open_n = len(self.doc_order)
        for i in range(open_n):
            var u = self.doc_order[i]
            if case .some(doc) = self.docs.find(u):
                out.append(
                    WorkspaceFileDoc(u, doc.file_path, doc.text_arc.get(), True)
                )
                seen_paths[doc.file_path] = True
                total_bytes += doc.text_arc.get().byte_length()
            self._ws_progress_tick(
                prog,
                i + 1,
                open_n if open_n > 0 else 1,
                String("Scanning open files"),
                outgoing,
            )
        var limit = self.max_workspace_files
        var fs = OsFileSystem()
        var total_est = open_n
        var total_est_set = False
        for ri in range(len(self.include_roots)):
            if cancel.is_cancelled() or len(out) >= limit:
                break
            if total_bytes >= DEFAULT_MAX_WORKSPACE_BYTES:
                break
            var remaining = limit - len(out)
            if remaining <= 0:
                break
            var discovered = list_module_files_impl(
                self.rctx.state.vfs,
                self.include_roots[ri],
                max_files=remaining + len(seen_paths),
                skip_third_party=False,
                cancel=cancel,
            )
            if not total_est_set:
                total_est = open_n + len(discovered)
                total_est_set = True
            elif len(out) + len(discovered) > total_est:
                total_est = len(out) + len(discovered)
            if total_est > limit:
                total_est = limit
            for fi in range(len(discovered)):
                if cancel.is_cancelled() or len(out) >= limit:
                    break
                if total_bytes >= DEFAULT_MAX_WORKSPACE_BYTES:
                    break
                var fp = discovered[fi]
                if (
                    fp in seen_paths
                    or _is_virtual_notebook_filename(fp)
                    or self._is_path_excluded(fp)
                ):
                    continue
                seen_paths[fp] = True
                var fsz = _posix_file_size(fp)
                if (
                    fsz < Int64(0)
                    or total_bytes + Int(fsz) > DEFAULT_MAX_WORKSPACE_BYTES
                ):
                    continue
                try:
                    var txt = fs.read_file(fp)
                    total_bytes += txt.byte_length()
                    out.append(
                        WorkspaceFileDoc(fs_path_to_uri(fp), fp, txt, False)
                    )
                except err:
                    self._log(
                        "warn",
                        String("collect_workspace_file_docs"),
                        fp,
                        String(err),
                    )
                self._ws_progress_tick(
                    prog,
                    len(out),
                    total_est if total_est >= len(out) else len(out),
                    basename(fp),
                    outgoing,
                )
        return out^

    def _completion_hooks(
        self,
        doc: OpenDocV4,
        ws_auto_import_cands: List[AutoImportCandidate] = List[
            AutoImportCandidate
        ](),
    ) -> CompletionHooks:
        var cs = self.runtime_settings.completion.copy()
        var hooks = CompletionHooks(
            snippet_support=(
                self.modern_caps
                and self.client_caps.completion_snippet_support
                and cs.snippets
            ),
            auto_import=cs.auto_import,
            postfix=cs.postfix,
            fuzzy=cs.fuzzy,
            max_auto_import_items=cs.max_auto_import_items,
            label_details_support=(
                self.modern_caps
                and self.client_caps.completion_label_details_support
            ),
            commit_chars_support=(
                self.modern_caps
                and self.client_caps.completion_commit_chars_support
            ),
            tag_support=(
                self.modern_caps and self.client_caps.completion_tag_support
            ),
            ws_auto_import_candidates=ws_auto_import_cands,
        )
        for i in range(len(self.include_roots)):
            hooks.include_roots.append(self.include_roots[i].copy())
        if doc.sem_snapshot.valid:
            hooks.local_types = doc.cached_extra_locals.copy()
        return hooks^

    def _decode_client_diagnostics(
        self, params: Json[_, _], fallback_path: String
    ) -> List[LspDiagnostic]:
        var out = List[LspDiagnostic]()
        var ctx_opt = json_get_object(params, "context")
        if not ctx_opt:
            return out^
        var arr_opt = json_get_array(ctx_opt.value(), "diagnostics")
        if not arr_opt:
            return out^
        if case .some(arr) = arr_opt.value().as_array():
            for item in arr:
                if item.kind() != KindTag.object:
                    continue
                var rnode = item.get("range")
                var msg_opt = json_get_str(item, "message")
                if not rnode or not msg_opt:
                    continue
                var rng_opt = decode_range(rnode.value())
                if not rng_opt:
                    continue
                var sev_i = json_get_i64(item, "severity").or_else(Int64(1))
                var sev = Severity.ERROR if sev_i == 1 else (
                    Severity.WARNING if sev_i == 2 else Severity.NOTE
                )
                var code = json_get_str(item, "code").or_else(String(""))
                var source = json_get_str(item, "source").or_else(
                    String("mojo")
                )
                var category = json_get_str(item, "category").or_else(
                    String("")
                )
                out.append(
                    LspDiagnostic(
                        fallback_path,
                        rng_opt.value(),
                        sev,
                        code,
                        msg_opt.value(),
                        source=source,
                        category=category,
                    )
                )
        return out^

    def _maybe_push_diagnostics(
        mut self, uri: String, mut outgoing: List[String]
    ):
        if uri not in self.docs:
            return
        try:
            var dhash = self.docs[uri].last_diag_result.diag_digest
            if (
                self.docs[uri].has_published
                and self.docs[uri].last_push_digest == dhash
            ):
                return
            self.docs[uri].has_published = True
            self.docs[uri].last_push_digest = dhash
            var nb_cells = self._notebook_cells_for_uri(uri)
            if len(nb_cells) > 0:
                var parts = partition_diagnostics_by_cell(
                    nb_cells, self.docs[uri].last_diag_result.diagnostics
                )
                for pi in range(len(parts)):
                    outgoing.append(
                        encode_publish_diagnostics(
                            parts[pi][0],
                            parts[pi][2],
                            Optional(parts[pi][1]),
                            include_code=self.modern_caps,
                        )
                    )
                return
            if self.docs[uri].is_notebook_virtual:
                return
            outgoing.append(
                encode_publish_diagnostics(
                    uri,
                    self.docs[uri].last_diag_result.diagnostics,
                    self.docs[uri].version,
                    include_code=self.modern_caps,
                )
            )
        except err:
            self._log(
                "error", String("publishDiagnostics"), String("-"), String(err)
            )

    def _handle_did_open(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt: Optional[DidOpenParams] = None
        if case .some(p) = msg.params():
            params_opt = decode_did_open_params(p)
        if not params_opt:
            _log_stderr(
                "warn",
                msg.method,
                String("-"),
                String("invalid didOpen params"),
                min_level=self.log_level,
            )
            return
        var p = params_opt.take()
        var open_uri = p.uri.copy()
        var open_ver = p.version
        var open_text = String("")
        swap(open_text, p.text)
        if open_uri in self.cell_to_notebook:
            return
        var path = self._uri_to_path(open_uri)
        var phase_a_emitted = False
        var phase_a_digest: Optional[UInt64] = None
        var wp_opt = self._diag_worker_ptr
        if case .some(wp) = wp_opt:
            var pa_slice = _slice_visible_phase_a_text(open_text)
            if pa_slice[0]:
                var vis_src = pa_slice[1].copy()
                var vis_tree = parse_source(vis_src, PARSE_FULL)
                var vis_int = StringInterner()
                var vis_itree = extract_item_tree_from_tree(
                    FileId(UInt32(0)), vis_tree, vis_int
                )
                var vis_li = FileLineIndex(vis_src)
                var vis_diags = _collect_syntax_lsp_diags(
                    path, vis_tree, vis_src, vis_li
                )
                var vis_mdiags = collect_match_diagnostics(
                    path, vis_src, vis_li, vis_tree, vis_itree, vis_int
                )
                for mi in range(len(vis_mdiags)):
                    _append_diag_if_not_dup_line_msg(vis_diags, vis_mdiags[mi])
                _sort_and_dedup_diags(vis_diags)
                var vis_res = build_diagnostics_result(path, vis_src, vis_diags)
                var pa_gen = self._alloc_diag_gen()
                var pa_frame = encode_publish_diagnostics(
                    open_uri,
                    vis_res.diagnostics,
                    open_ver,
                    include_code=self.modern_caps,
                )
                var wp_val = wp
                wp_val[].publish_phase_a_frame(
                    open_uri, pa_gen, vis_res.diag_digest, pa_frame
                )
                phase_a_emitted = True
                phase_a_digest = Optional(vis_res.diag_digest)
        var text_arc = FrozenArc[String](open_text^)
        var fid = self.rctx.open_overlay(path, text_arc.get())
        var mod_name = compute_lsp_module_name(path, self.include_roots)
        var doc = OpenDocV4(
            open_uri,
            path,
            fid,
            String(""),
            open_ver,
            skip_init_match_diags=Bool(self._diag_worker_ptr),
            module_name=mod_name,
            is_notebook_virtual=False,
            text_arc_override=Optional(text_arc),
        )
        if open_uri not in self.docs:
            self.doc_order.append(open_uri)
        self.docs[open_uri] = doc^
        if case .some(ver) = open_ver:
            self._open_doc_versions[fid] = ver
        elif fid in self._open_doc_versions:
            try:
                _ = self._open_doc_versions.pop(fid)
            except err:
                _log_stderr(
                    "warn",
                    String("didOpen.ver_pop"),
                    open_uri,
                    String(err),
                    min_level=self.log_level,
                )
        self.comp_cache.clear_imported_members()
        _ = self.scheduler.publish_snapshot_arc(
            open_uri, fid, open_ver.or_else(Int64(0)), text_arc
        )
        self._enqueue_or_run_diagnostics(
            open_uri,
            force_full=True,
            outgoing=outgoing,
            phase_a_already_sent=phase_a_emitted,
            pre_pub_digest=phase_a_digest,
        )

    def _handle_did_change(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt: Optional[DidChangeParams] = None
        if case .some(p) = msg.params():
            params_opt = decode_did_change_params(p)
        if not params_opt:
            _log_stderr(
                "warn",
                msg.method,
                String("-"),
                String("invalid didChange params"),
                min_level=self.log_level,
            )
            return
        var p = params_opt.value().copy()
        if p.uri in self.cell_to_notebook:
            return
        var resolved_opt = self._resolve_doc_uri(p.uri)
        if not resolved_opt:
            return
        var doc_uri = resolved_opt.value()
        var is_noop = False
        var tracked = _apply_content_changes_tracked(
            self.docs[doc_uri].text_arc.get(),
            self.docs[doc_uri].line_index,
            p.changes,
        )
        var (new_text, single_ranged, edit_start, edit_end, replacement) = (
            tracked^
        )
        if single_ranged:
            var rep_bs = replacement.as_bytes()
            if edit_end - edit_start == len(rep_bs):
                var old_bs = self.docs[doc_uri].text_arc.get().as_bytes()
                is_noop = True
                for i in range(len(rep_bs)):
                    if old_bs[edit_start + i] != rep_bs[i]:
                        is_noop = False
                        break
        else:
            ref old_txt = self.docs[doc_uri].text_arc.get()
            if new_text.byte_length() == old_txt.byte_length():
                is_noop = new_text == old_txt
        if is_noop:
            self.docs[doc_uri].version = p.version
            var fid_noop = self.docs[doc_uri].file_id
            if case .some(ver) = p.version:
                self._open_doc_versions[fid_noop] = ver
            elif fid_noop in self._open_doc_versions:
                try:
                    _ = self._open_doc_versions.pop(fid_noop)
                except err:
                    _log_stderr(
                        "warn",
                        String("didChange.ver_pop"),
                        doc_uri,
                        String(err),
                        min_level=self.log_level,
                    )
            return
        var new_arc = FrozenArc[String](new_text^)
        var ver_i64 = p.version.or_else(Int64(0))
        var body_only = self.docs[doc_uri].refresh_text_tracked_arc(
            new_arc, p.version, single_ranged, edit_start, edit_end, replacement
        )
        var fid = self.docs[doc_uri].file_id
        _ = self.rctx.update_overlay(fid, new_arc.get())
        if case .some(ver) = p.version:
            self._open_doc_versions[fid] = ver
        elif fid in self._open_doc_versions:
            try:
                _ = self._open_doc_versions.pop(fid)
            except err:
                _log_stderr(
                    "warn",
                    String("didChange.ver_pop"),
                    doc_uri,
                    String(err),
                    min_level=self.log_level,
                )
        if body_only:
            self.comp_cache.invalidate_imported_for_file(fid)
        else:
            self.comp_cache.clear_imported_members()
        _ = self.scheduler.publish_snapshot_arc(doc_uri, fid, ver_i64, new_arc)
        self._enqueue_or_run_diagnostics(
            doc_uri, force_full=False, outgoing=outgoing
        )
        if self._diag_worker_ptr:
            _ = self.scheduler.schedule_diag_debounce(doc_uri, ver_i64)

    def _handle_did_save(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt: Optional[DidSaveParams] = None
        if case .some(p) = msg.params():
            params_opt = decode_did_save_params(p)
        if not params_opt:
            return
        var p = params_opt.value().copy()
        if p.uri in self.cell_to_notebook:
            return
        var resolved_opt = self._resolve_doc_uri(p.uri)
        if not resolved_opt:
            return
        var doc_uri = resolved_opt.value()
        self._ws_sym_cache.evict_path(self.docs[doc_uri].file_path)
        var has_text = False
        if case .some(txt) = p.text:
            has_text = True
            var ver = self.docs[doc_uri].version
            var new_arc = FrozenArc[String](txt.copy())
            _ = self.docs[doc_uri].refresh_text_tracked_arc(
                new_arc, ver, False, 0, 0, String("")
            )
            var fid = self.docs[doc_uri].file_id
            _ = self.rctx.update_overlay(fid, new_arc.get())
            _ = self.scheduler.publish_snapshot_arc(
                doc_uri, fid, ver.or_else(Int64(0)), new_arc
            )
            self.comp_cache.clear_imported_members()
        self._invalidate_auto_import_cache()
        self._enqueue_or_run_diagnostics(
            doc_uri, force_full=has_text, outgoing=outgoing
        )

    def _handle_did_close(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var uri_opt: Optional[String] = None
        if case .some(p) = msg.params():
            uri_opt = decode_did_close_uri(p)
        if not uri_opt:
            return
        var raw_uri = uri_opt.value()
        if raw_uri in self.cell_to_notebook:
            return
        var uri = raw_uri
        if case .some(resolved) = self._resolve_doc_uri(raw_uri):
            uri = resolved
        var closed_fid = Optional[FileId](None)
        if uri in self.docs:
            var cfid = self.docs[uri].file_id
            var cpath = self.docs[uri].file_path.copy()
            closed_fid = Optional(cfid)
            self._ws_sym_cache.evict_path(cpath)
            _ = self.docs.pop(uri)
            self.rctx.state.vfs.close_overlay(cfid)
            if cfid in self._open_doc_versions:
                try:
                    _ = self._open_doc_versions.pop(cfid)
                except err:
                    _log_stderr(
                        "warn",
                        String("didClose.ver_pop"),
                        uri,
                        String(err),
                        min_level=self.log_level,
                    )
        var kept = List[String](capacity=len(self.doc_order))
        for i in range(len(self.doc_order)):
            if self.doc_order[i] != uri:
                kept.append(self.doc_order[i])
        self.doc_order = kept^
        if (
            self.last_completion_uri == uri
            or self.last_completion_uri == raw_uri
        ):
            self.last_completion_uri = String("")
        self.sem_cache.remove_uri(uri)
        if case .some(cfid) = closed_fid:
            self.comp_cache.invalidate_imported_for_file(
                cfid, include_owner=True
            )
        self._invalidate_auto_import_cache()
        self.scheduler.remove_snapshot(uri)
        self.rctx.db.diagnostics.records.clear()
        var empty_pub = encode_publish_diagnostics(
            uri, List[LspDiagnostic](), None
        )
        if case .some(wp) = self._diag_worker_ptr:
            wp[].close_uri(uri, empty_pub)
        else:
            self._sync_sessions.evict_uri(uri)
            outgoing.append(empty_pub)

    def _handle_notebook_did_open(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt: Optional[NotebookDidOpenParams] = None
        if case .some(p) = msg.params():
            params_opt = decode_notebook_did_open(p)
        if not params_opt:
            _log_stderr(
                "warn",
                msg.method,
                String("-"),
                String("invalid notebookDocument/didOpen params"),
                min_level=self.log_level,
            )
            return
        var p = params_opt.value().copy()
        var nb = OpenNotebook(p)
        var stale_clear_uris = List[String]()
        var seen_stale_clear = Set[String]()
        if p.notebook_uri in self.notebooks:
            var prev_nb = self.notebooks[p.notebook_uri].copy()
            var new_cell_uris = Set[String]()
            var new_mojo_uris = Set[String]()
            for nci in range(len(nb.cells)):
                new_cell_uris.add(nb.cells[nci].uri.copy())
                if nb.cells[nci].is_mojo_code:
                    new_mojo_uris.add(nb.cells[nci].uri.copy())
            for oci in range(len(prev_nb.cells)):
                var old_cu = prev_nb.cells[oci].uri
                if old_cu in self.cell_to_notebook:
                    try:
                        _ = self.cell_to_notebook.pop(old_cu)
                    except err:
                        _log_stderr(
                            "warn",
                            String("notebook.didOpen.stale_cell_pop"),
                            old_cu,
                            String(err),
                            min_level=self.log_level,
                        )
                var was_dropped = old_cu not in new_cell_uris
                var flipped_non_mojo = (
                    prev_nb.cells[oci].is_mojo_code
                    and old_cu not in new_mojo_uris
                )
                if (
                    was_dropped or flipped_non_mojo
                ) and old_cu not in seen_stale_clear:
                    seen_stale_clear.add(old_cu.copy())
                    stale_clear_uris.append(old_cu.copy())
            if prev_nb.virtual_uri in self.virtual_to_notebook:
                try:
                    _ = self.virtual_to_notebook.pop(prev_nb.virtual_uri)
                except err:
                    _log_stderr(
                        "warn",
                        String("notebook.didOpen.stale_vuri_pop"),
                        prev_nb.virtual_uri,
                        String(err),
                        min_level=self.log_level,
                    )
            if prev_nb.virtual_fs_path in self.virtual_to_notebook:
                try:
                    _ = self.virtual_to_notebook.pop(prev_nb.virtual_fs_path)
                except err:
                    _log_stderr(
                        "warn",
                        String("notebook.didOpen.stale_vpath_pop"),
                        prev_nb.virtual_fs_path,
                        String(err),
                        min_level=self.log_level,
                    )
        var vuri = nb.virtual_uri.copy()
        var vpath = nb.virtual_fs_path.copy()
        var v_arc = FrozenArc[String](nb.virtual_source.copy())
        var vver = Optional(nb.virtual_version)
        for ci in range(len(nb.cells)):
            self.cell_to_notebook[nb.cells[ci].uri] = p.notebook_uri.copy()
        self.virtual_to_notebook[vuri] = p.notebook_uri.copy()
        self.virtual_to_notebook[vpath] = p.notebook_uri.copy()
        self.notebooks[p.notebook_uri] = nb^

        var fid = self.rctx.open_overlay(vpath, v_arc.get())
        var mod_name = compute_lsp_module_name(vpath, self.include_roots)
        var doc = OpenDocV4(
            vuri,
            vpath,
            fid,
            String(""),
            vver,
            skip_init_match_diags=Bool(self._diag_worker_ptr),
            module_name=mod_name,
            is_notebook_virtual=True,
            text_arc_override=Optional(v_arc),
        )
        if vuri not in self.docs:
            self.doc_order.append(vuri)
        self.docs[vuri] = doc^
        self._open_doc_versions[fid] = vver.value()
        self.comp_cache.clear_imported_members()
        _ = self.scheduler.publish_snapshot_arc(vuri, fid, vver.value(), v_arc)
        self._enqueue_or_run_diagnostics(
            vuri,
            force_full=True,
            outgoing=outgoing,
            reset_push_digest=(len(stale_clear_uris) > 0),
        )
        for sci in range(len(stale_clear_uris)):
            var clr_msg = encode_publish_diagnostics(
                stale_clear_uris[sci], List[LspDiagnostic](), None
            )
            if case .some(wp) = self._diag_worker_ptr:
                wp[].write_frame_stdout(clr_msg)
            else:
                outgoing.append(clr_msg)

    def _handle_notebook_did_change(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt: Optional[NotebookDidChangeParams] = None
        if case .some(p) = msg.params():
            params_opt = decode_notebook_did_change(p)
        if not params_opt:
            _log_stderr(
                "warn",
                msg.method,
                String("-"),
                String("invalid notebookDocument/didChange params"),
                min_level=self.log_level,
            )
            return
        var p = params_opt.value().copy()
        if p.notebook_uri not in self.notebooks:
            return
        var deactivated_cells = List[String]()
        var removed_cells = self.notebooks[p.notebook_uri].apply_change_tracked(
            p, deactivated_cells
        )
        var vuri = self.notebooks[p.notebook_uri].virtual_uri.copy()
        var v_arc = FrozenArc[String](
            self.notebooks[p.notebook_uri].virtual_source.copy()
        )
        var vver = self.notebooks[p.notebook_uri].virtual_version
        for ri in range(len(removed_cells)):
            var ru = removed_cells[ri]
            if ru in self.cell_to_notebook:
                try:
                    _ = self.cell_to_notebook.pop(ru)
                except err:
                    _log_stderr(
                        "warn",
                        String("notebook.didChange.remove_cell"),
                        ru,
                        String(err),
                        min_level=self.log_level,
                    )
        for ci in range(len(self.notebooks[p.notebook_uri].cells)):
            self.cell_to_notebook[
                self.notebooks[p.notebook_uri].cells[ci].uri
            ] = p.notebook_uri.copy()
        if vuri in self.docs:
            _ = self.docs[vuri].refresh_text_tracked_arc(
                v_arc, Optional(vver), False, 0, 0, String("")
            )
            var fid = self.docs[vuri].file_id
            _ = self.rctx.update_overlay(fid, v_arc.get())
            self._open_doc_versions[fid] = vver
            self.comp_cache.clear_imported_members()
            _ = self.scheduler.publish_snapshot_arc(vuri, fid, vver, v_arc)
            self._enqueue_or_run_diagnostics(
                vuri,
                force_full=False,
                outgoing=outgoing,
                reset_push_digest=(
                    len(removed_cells) > 0 or len(deactivated_cells) > 0
                ),
            )
        for ri in range(len(removed_cells)):
            var clr_msg = encode_publish_diagnostics(
                removed_cells[ri], List[LspDiagnostic](), None
            )
            if case .some(wp) = self._diag_worker_ptr:
                wp[].write_frame_stdout(clr_msg)
            else:
                outgoing.append(clr_msg)
        for di in range(len(deactivated_cells)):
            var clr_msg = encode_publish_diagnostics(
                deactivated_cells[di], List[LspDiagnostic](), None
            )
            if case .some(wp) = self._diag_worker_ptr:
                wp[].write_frame_stdout(clr_msg)
            else:
                outgoing.append(clr_msg)

    def _handle_notebook_did_save(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt: Optional[NotebookDidSaveParams] = None
        if case .some(p) = msg.params():
            params_opt = decode_notebook_did_save(p)
        if not params_opt:
            return
        var nb_uri = params_opt.value().notebook_uri
        if nb_uri not in self.notebooks:
            return
        var vuri = self.notebooks[nb_uri].virtual_uri.copy()
        self._enqueue_or_run_diagnostics(
            vuri, force_full=True, outgoing=outgoing
        )

    def _handle_notebook_did_close(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt: Optional[NotebookDidCloseParams] = None
        if case .some(p) = msg.params():
            params_opt = decode_notebook_did_close(p)
        if not params_opt:
            return
        var p = params_opt.value().copy()
        var clear_uris = List[String]()
        var seen_clr = Set[String]()
        for ci in range(len(p.cell_uris)):
            var cu = p.cell_uris[ci]
            if cu not in seen_clr:
                seen_clr.add(cu.copy())
                clear_uris.append(cu.copy())
        var vuri = String("")
        var vpath = String("")
        if p.notebook_uri in self.notebooks:
            try:
                var nb = self.notebooks.pop(p.notebook_uri)
                vuri = nb.virtual_uri.copy()
                vpath = nb.virtual_fs_path.copy()
                for ci in range(len(nb.cells)):
                    var cu = nb.cells[ci].uri
                    if cu not in seen_clr:
                        seen_clr.add(cu.copy())
                        clear_uris.append(cu.copy())
            except err:
                _log_stderr(
                    "warn",
                    String("notebook.didClose.pop"),
                    p.notebook_uri,
                    String(err),
                    min_level=self.log_level,
                )
        for ci in range(len(clear_uris)):
            var cu = clear_uris[ci]
            if cu in self.cell_to_notebook:
                try:
                    _ = self.cell_to_notebook.pop(cu)
                except err:
                    _log_stderr(
                        "warn",
                        String("notebook.didClose.cell_pop"),
                        cu,
                        String(err),
                        min_level=self.log_level,
                    )
            var empty_cell = encode_publish_diagnostics(
                cu, List[LspDiagnostic](), None
            )
            if case .some(wp) = self._diag_worker_ptr:
                wp[].write_frame_stdout(empty_cell)
            else:
                outgoing.append(empty_cell)

        if vuri.byte_length() > 0:
            if vuri in self.virtual_to_notebook:
                try:
                    _ = self.virtual_to_notebook.pop(vuri)
                except err:
                    _log_stderr(
                        "warn",
                        String("notebook.didClose.vmap_pop"),
                        vuri,
                        String(err),
                        min_level=self.log_level,
                    )
            if vpath.byte_length() > 0 and vpath in self.virtual_to_notebook:
                try:
                    _ = self.virtual_to_notebook.pop(vpath)
                except err:
                    _log_stderr(
                        "warn",
                        String("notebook.didClose.vpath_pop"),
                        vpath,
                        String(err),
                        min_level=self.log_level,
                    )
            var closed_fid = Optional[FileId](None)
            if vuri in self.docs:
                var cfid = self.docs[vuri].file_id
                var cpath = self.docs[vuri].file_path.copy()
                closed_fid = Optional(cfid)
                self._ws_sym_cache.evict_path(cpath)
                try:
                    _ = self.docs.pop(vuri)
                except err:
                    _log_stderr(
                        "warn",
                        String("notebook.didClose.doc_pop"),
                        vuri,
                        String(err),
                        min_level=self.log_level,
                    )
                self.rctx.state.vfs.close_overlay(cfid)
                if cfid in self._open_doc_versions:
                    try:
                        _ = self._open_doc_versions.pop(cfid)
                    except err:
                        _log_stderr(
                            "warn",
                            String("notebook.didClose.ver_pop"),
                            vuri,
                            String(err),
                            min_level=self.log_level,
                        )
            var kept = List[String](capacity=len(self.doc_order))
            for i in range(len(self.doc_order)):
                if self.doc_order[i] != vuri:
                    kept.append(self.doc_order[i])
            self.doc_order = kept^
            if self.last_completion_uri == vuri:
                self.last_completion_uri = String("")
            self.sem_cache.remove_uri(vuri)
            if case .some(cfid) = closed_fid:
                self.comp_cache.invalidate_imported_for_file(
                    cfid, include_owner=True
                )
            self.scheduler.remove_snapshot(vuri)
            self.rctx.db.diagnostics.records.clear()
            if case .some(wp) = self._diag_worker_ptr:
                wp[].close_uri(vuri, String(""))
            else:
                self._sync_sessions.evict_uri(vuri)

    def _handle_watched_files(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var events = List[WatchedFileEvent]()
        if case .some(p) = msg.params():
            events = decode_watched_file_events(p)
        if len(events) == 0:
            return
        var any_structural = False
        var any_config_changed = False
        for i in range(len(events)):
            if (
                events[i].change_type == LSP_WATCH_CREATED
                or events[i].change_type == LSP_WATCH_DELETED
            ):
                any_structural = True
            var ev_base = String(basename(self._uri_to_path(events[i].uri)))
            if _is_config_filename(ev_base):
                any_config_changed = True
        if any_structural:
            self.comp_cache.clear_imported_members()
            self._ws_sym_cache.clear()
        self._invalidate_auto_import_cache()
        self._sync_sessions.clear_all()
        if case .some(wp) = self._diag_worker_ptr:
            wp[].invalidate_all()
        for i in range(len(events)):
            var ev = events[i].copy()
            var wpath_ev = self._uri_to_path(ev.uri)
            if not any_structural:
                self._ws_sym_cache.evict_path(wpath_ev)
            var resolved_opt = self._resolve_doc_uri(ev.uri)
            if ev.change_type == LSP_WATCH_DELETED:
                if case .some(doc_uri) = resolved_opt:
                    var wfid = self.docs[doc_uri].file_id
                    if not any_structural:
                        self.comp_cache.invalidate_imported_for_file(
                            wfid, include_owner=True
                        )
                    self._enqueue_or_run_diagnostics(
                        doc_uri, force_full=True, outgoing=outgoing
                    )
                else:
                    if case .some(wfid) = self.rctx.state.vfs.lookup_file_id(
                        wpath_ev
                    ):
                        if not any_structural:
                            self.comp_cache.invalidate_imported_for_file(
                                wfid, include_owner=True
                            )
                        self.rctx.state.vfs.invalidate(wfid)
                        _ = self.rctx.state.vfs.reload_from_disk(wfid)
            else:
                if case .some(doc_uri) = resolved_opt:
                    var wfid = self.docs[doc_uri].file_id
                    if not any_structural:
                        self.comp_cache.invalidate_imported_for_file(wfid)
                    self._enqueue_or_run_diagnostics(
                        doc_uri, force_full=True, outgoing=outgoing
                    )
                else:
                    if case .some(wfid) = self.rctx.state.vfs.lookup_file_id(
                        wpath_ev
                    ):
                        if not any_structural:
                            self.comp_cache.invalidate_imported_for_file(wfid)
                        _ = self.rctx.state.vfs.reload_from_disk(wfid)
        if any_config_changed:
            if self.log_level >= LOG_LEVEL_DEBUG:
                self._log(
                    "debug",
                    msg.method,
                    String("-"),
                    String("reloading workspace configs after file change"),
                )
            self._reload_all_workspace_configs()
            self._apply_runtime_settings(
                CancelToken.none(),
                outgoing,
                emit_refresh=True,
                rerun_diags_on_change=True,
            )

    def _handle_cancel(mut self, msg: DecodedRpcMessage):
        var cid = JsonRpcId.none()
        if case .some(p) = msg.params():
            cid = decode_cancel_id(p)
        var key = cid.to_key()
        if key.byte_length() > 0:
            _ = self.scheduler.submit_cancel(key, CANCEL_REQUESTED)
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wake_waiters()

    def _dispatch_notification(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        if msg.method == "initialized":
            self.initialized = True
            if self.log_level >= LOG_LEVEL_DEBUG:
                self._log(
                    "debug",
                    msg.method,
                    String("-"),
                    String(
                        "modern_caps=",
                        self.modern_caps,
                        " dynamic_watched_files=",
                        self.client_caps.dynamic_watched_files,
                    ),
                )
            if (
                not self.compat_upstream
                and self.client_caps.dynamic_watched_files
                and not self._watchers_registered
            ):
                var globs = List[String]()
                globs.append(String("**/*.mojo"))
                globs.append(String("**/*.🔥"))
                globs.append(String("**/mo-lsp.json"))
                globs.append(String("**/.mo-lsp.json"))
                globs.append(String("**/pixi.toml"))
                globs.append(String("**/mojoproject.toml"))
                outgoing.append(
                    encode_register_watched_files_multi_request(
                        self._next_server_req_id(),
                        String("mo-lsp-watch-files"),
                        globs,
                    )
                )
                self._watchers_registered = True
        elif msg.method == "exit":
            if self.log_level >= LOG_LEVEL_DEBUG:
                self._log(
                    "debug",
                    msg.method,
                    String("-"),
                    String("shutdown_requested=", self.shutdown_requested),
                )
            self.exit_requested = True
            self.exit_code = 0 if self.shutdown_requested else 1
        elif msg.method == "$/cancelRequest":
            self._handle_cancel(msg)
        elif msg.method == "textDocument/didOpen":
            self._handle_did_open(msg, outgoing)
        elif msg.method == "textDocument/didChange":
            self._handle_did_change(msg, outgoing)
        elif msg.method == "textDocument/didSave":
            self._handle_did_save(msg, outgoing)
        elif msg.method == "textDocument/didClose":
            self._handle_did_close(msg, outgoing)
        elif msg.method == "notebookDocument/didOpen":
            self._handle_notebook_did_open(msg, outgoing)
        elif msg.method == "notebookDocument/didChange":
            self._handle_notebook_did_change(msg, outgoing)
        elif msg.method == "notebookDocument/didSave":
            self._handle_notebook_did_save(msg, outgoing)
        elif msg.method == "notebookDocument/didClose":
            self._handle_notebook_did_close(msg, outgoing)
        elif msg.method == "workspace/didChangeWatchedFiles":
            self._handle_watched_files(msg, outgoing)
        elif msg.method == "workspace/didChangeConfiguration":
            if case .some(p) = msg.params():
                if case .some(settings_val) = decode_did_change_configuration(p):
                    self._did_change_config_settings.apply_from_json(settings_val)
            if self.log_level >= LOG_LEVEL_DEBUG:
                self._log(
                    "debug",
                    msg.method,
                    String("-"),
                    String("applying live runtime settings"),
                )
            self._apply_runtime_settings(
                CancelToken.none(),
                outgoing,
                emit_refresh=True,
                rerun_diags_on_change=True,
            )
        elif msg.method == "workspace/didChangeWorkspaceFolders":
            var ev_opt: Optional[WorkspaceFoldersChangeEvent] = None
            if case .some(p) = msg.params():
                ev_opt = decode_did_change_workspace_folders(p)
            if case .some(ev) = ev_opt:
                var removed_keys = Set[String]()
                for ri in range(len(ev.removed)):
                    var rp = safe_normpath(
                        self._uri_to_path(ev.removed[ri].uri)
                    )
                    if rp.byte_length() > 0:
                        removed_keys.add(self._canon_root_key(rp))
                if len(removed_keys) > 0:
                    var kept = List[String]()
                    for fi in range(len(self.workspace_folders)):
                        var f = self.workspace_folders[fi]
                        if self._canon_root_key(f) not in removed_keys:
                            kept.append(f^)
                    self.workspace_folders = kept^
                var existing_keys = Set[String]()
                for fi in range(len(self.workspace_folders)):
                    existing_keys.add(
                        self._canon_root_key(self.workspace_folders[fi])
                    )
                for ai in range(len(ev.added)):
                    var ap = safe_normpath(self._uri_to_path(ev.added[ai].uri))
                    if ap.byte_length() > 0 and isdir(ap):
                        var akey = self._canon_root_key(ap)
                        if akey not in existing_keys:
                            existing_keys.add(akey^)
                            self.workspace_folders.append(ap^)
                self._formatter_ready = False
                self._invalidate_auto_import_cache()
                self._ws_sym_cache.clear()
                self.comp_cache.clear_imported_members()
                if self.log_level >= LOG_LEVEL_DEBUG:
                    self._log(
                        "debug",
                        msg.method,
                        String("-"),
                        String(
                            "folders=",
                            len(self.workspace_folders),
                            " added=",
                            len(ev.added),
                            " removed=",
                            len(ev.removed),
                        ),
                    )
                self._reload_all_workspace_configs()
                self._apply_runtime_settings(
                    CancelToken.none(),
                    outgoing,
                    emit_refresh=True,
                    rerun_diags_on_change=True,
                )

    def _dispatch_request_inner(
        mut self,
        msg: DecodedRpcMessage,
        tok: CancelToken,
        mut outgoing: List[String],
    ) raises:
        if self.shutdown_requested:
            outgoing.append(
                encode_response_error(
                    msg.id,
                    ERR_INVALID_REQUEST,
                    String("server is shutting down"),
                )
            )
            return
        if msg.method == "initialize":
            var init_opts = LspRuntimeSettings()
            var roots = List[String]()
            if case .some(p) = msg.params():
                self.client_caps = decode_initialize_client_caps(p)
                if self.client_caps.has_init_options:
                    if case .some(init_val) = p.get("initializationOptions"):
                        init_opts.apply_from_json(init_val)
                roots = decode_initialize_roots(p)
            else:
                self.client_caps = InitializeClientCaps()
            self.modern_caps = (not self.compat_upstream) and (
                self.extended_capabilities
                or self.client_caps.has_client_info
                or self.client_caps.has_any_modern_cap
            )
            if case .some(wp) = self._diag_worker_ptr:
                wp[].set_progress_enabled(self._ws_progress_enabled())
            self._init_options_settings = init_opts^
            var folders = List[String]()
            var seen_folders = Set[String]()
            for i in range(len(roots)):
                var norm_r = safe_normpath(roots[i])
                if norm_r.byte_length() > 0 and isdir(norm_r):
                    var key = self._canon_root_key(norm_r)
                    if key not in seen_folders:
                        seen_folders.add(key^)
                        folders.append(norm_r^)
            self.workspace_folders = folders^
            self._formatter_ready = False
            self._reload_all_workspace_configs()
            self._apply_runtime_settings(
                tok,
                outgoing,
                emit_refresh=False,
                rerun_diags_on_change=False,
            )
            self.initialized = True
            if self.log_level >= LOG_LEVEL_DEBUG:
                self._log(
                    "debug",
                    msg.method,
                    msg.id.to_key(),
                    String(
                        "modern_caps=",
                        self.modern_caps,
                        " has_client_info=",
                        self.client_caps.has_client_info,
                        " folders=",
                        len(self.workspace_folders),
                        " roots=",
                        len(self.include_roots),
                        " base_image=",
                        Bool(self.base_image),
                    ),
                )
            outgoing.append(
                encode_response_result(
                    msg.id,
                    encode_initialize_result(
                        "mojo-lsp-server",
                        String(MO_LSP_V4_VERSION),
                        include_extended_caps=(
                            not self.compat_upstream
                            and self.extended_capabilities
                        ),
                        modern_caps=self.modern_caps,
                        client_caps=Optional(self.client_caps.copy()),
                    ),
                )
            )
            return

        if msg.method == "shutdown":
            if self.log_level >= LOG_LEVEL_DEBUG:
                self._log(
                    "debug",
                    msg.method,
                    msg.id.to_key(),
                    String("draining background workers"),
                )
            if case .some(wp) = self._diag_worker_ptr:
                wp[].cancel_active()
                wp[].wait_all_idle(tok)
                self._drain_async_diag_results()
            self.shutdown_requested = True
            outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if not self.initialized:
            outgoing.append(
                encode_response_error(
                    msg.id,
                    ERR_SERVER_NOT_INITIALIZED,
                    String("server not initialized"),
                )
            )
            return

        if tok.is_cancelled():
            outgoing.append(
                encode_response_error(
                    msg.id, ERR_REQUEST_CANCELLED, String("request cancelled")
                )
            )
            return

        self._drain_async_diag_results()
        self.rctx.db.diagnostics.records.clear()
        self.rctx.set_cancel_token(tok)

        if msg.method == "textDocument/hover":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid hover params"),
                    )
                )
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp = tp_opt.value().copy()
            var huri_opt = self._resolve_doc_uri(tp[0])
            var hpos = tp[1]
            var cell_uri = tp[2]
            if not huri_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var huri = huri_opt.value()
            var ml_spans = self.docs[huri].get_or_build_ml_spans()
            ref doc = self.docs[huri]
            var display_uri = cell_uri if cell_uri.byte_length() > 0 else huri
            var hov = compute_hover_l1_snap(
                display_uri,
                doc.file_path,
                doc.tree,
                doc.item_tree,
                doc.interner,
                doc.text_arc.get(),
                doc.line_index,
                hpos,
                self.base_image,
                self.rctx,
                doc.sem_snapshot,
                doc.module_name,
                ml_spans_opt=Optional(ml_spans),
            )
            if case .some(h) = hov:
                var hout = h.copy()
                if cell_uri.byte_length() > 0:
                    if case .some(hr) = hout.range:
                        hout.range = self._translate_out_range(cell_uri, hr)
                outgoing.append(
                    encode_response_result(msg.id, encode_hover(hout))
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/definition":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid definition params"),
                    )
                )
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp = tp_opt.value().copy()
            var duri_opt = self._resolve_doc_uri(tp[0])
            var dpos = tp[1]
            if not duri_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var duri = duri_opt.value()
            ref doc = self.docs[duri]
            var def_opt = compute_definition_l1_snap(
                duri,
                doc.tree,
                doc.item_tree,
                doc.interner,
                doc.text_arc.get(),
                doc.line_index,
                dpos,
                self.base_image,
                self.rctx,
                doc.sem_snapshot,
                doc.module_name,
            )
            if case .some(dt) = def_opt:
                var dout = dt.copy()
                if dout.is_mojoc:
                    if case .some(vuri) = dout.virtual_uri:
                        if case .some(stub) = dout.synthesized_stub:
                            self._store_virtual_doc(vuri, stub)
                elif case .some(loc) = dout.location:
                    var mloc_opt = self._translate_out_location(loc)
                    if not mloc_opt:
                        outgoing.append(
                            encode_response_result(msg.id, String("null"))
                        )
                        return
                    dout.location = mloc_opt^
                outgoing.append(
                    encode_response_result(msg.id, encode_definition(dout))
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/typeDefinition":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid typeDefinition params"),
                    )
                )
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp = tp_opt.value().copy()
            var duri_opt = self._resolve_doc_uri(tp[0])
            var dpos = tp[1]
            if not duri_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var duri = duri_opt.value()
            var ws_files = self._collect_workspace_file_docs(tok)
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            ref doc = self.docs[duri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var extra_locals = doc.cached_extra_locals.copy()
            var def_opt = compute_type_definition_with_ctx(
                doc.text_arc.get(),
                doc.line_index,
                dpos,
                doc.tree,
                doc.item_tree,
                doc.interner,
                ws_files,
                self.rctx,
                doc.module_name,
                self.base_image,
                extra_locals,
                snap_opt,
            )
            if case .some(dt) = def_opt:
                var dout = dt.copy()
                if dout.is_mojoc:
                    if case .some(vuri) = dout.virtual_uri:
                        if case .some(stub) = dout.synthesized_stub:
                            self._store_virtual_doc(vuri, stub)
                elif case .some(loc) = dout.location:
                    var mloc_opt = self._translate_out_location(loc)
                    if not mloc_opt:
                        outgoing.append(
                            encode_response_result(msg.id, String("null"))
                        )
                        return
                    dout.location = mloc_opt^
                outgoing.append(
                    encode_response_result(msg.id, encode_definition(dout))
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/implementation":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid implementation params"),
                    )
                )
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tp = tp_opt.value().copy()
            var duri_opt = self._resolve_doc_uri(tp[0])
            var dpos = tp[1]
            if not duri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var duri = duri_opt.value()
            var ws_files = self._collect_workspace_file_docs(tok)
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            ref doc = self.docs[duri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var impls = compute_implementation_with_ctx(
                doc.text_arc.get(),
                doc.line_index,
                dpos,
                ws_files,
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                snap_opt,
                cancel=tok,
            )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var w = JsonWriter(capacity=len(impls) * 160 + 8)
            w.write_raw_lit("[")
            var emitted = 0
            for ii in range(len(impls)):
                var iout = impls[ii].copy()
                if iout.is_mojoc:
                    if case .some(vuri) = iout.virtual_uri:
                        if case .some(stub) = iout.synthesized_stub:
                            self._store_virtual_doc(vuri, stub)
                elif case .some(loc) = iout.location:
                    var mloc_opt = self._translate_out_location(loc)
                    if not mloc_opt:
                        continue
                    iout.location = mloc_opt^
                if emitted > 0:
                    w.write_raw_lit(",")
                w.write_raw(encode_definition(iout))
                emitted += 1
            w.write_raw_lit("]")
            outgoing.append(encode_response_result(msg.id, w^.take()))
            return

        if msg.method == "mo-lsp/virtualDocument":
            var uri_opt: Optional[String] = None
            if case .some(p) = msg.params():
                uri_opt = decode_text_doc_uri(p)
                if not uri_opt:
                    uri_opt = json_get_str(p, "uri")
            if case .some(vuri) = uri_opt:
                var content = String("")
                if case .some(c) = self.virtual_docs.find(vuri):
                    content = c
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_virtual_document(vuri, content)
                    )
                )
            else:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid virtualDocument params"),
                    )
                )
            return

        if msg.method == "textDocument/documentSymbol":
            var uri_opt: Optional[String] = None
            if case .some(p) = msg.params():
                uri_opt = decode_text_doc_uri(p)
            if not uri_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid documentSymbol params"),
                    )
                )
                return
            var tu = self._translate_req_doc_uri(uri_opt.value())
            var resolved_opt = self._resolve_doc_uri(tu[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var uri = resolved_opt.value()
            var cell_uri = tu[1]
            ref doc = self.docs[uri]
            var syms = compute_document_symbols(
                doc.tree,
                doc.item_tree,
                doc.interner,
                doc.text_arc.get(),
                doc.line_index,
            )
            var out_syms = self._filter_shift_doc_symbols(cell_uri, syms)
            outgoing.append(
                encode_response_result(
                    msg.id, encode_document_symbols(out_syms)
                )
            )
            return

        if msg.method == "workspace/symbol":
            var query = String("")
            if case .some(p) = msg.params():
                query = decode_workspace_symbol_query(p)
            var ws_prog = _LazyWorkProgress(
                self._ws_progress_enabled(),
                String("Searching workspace symbols"),
            )
            var entries = List[LspWorkspaceSymbol]()
            var open_paths = Set[String]()
            var open_n = len(self.doc_order)
            for i in range(open_n):
                if tok.is_cancelled():
                    self._ws_progress_end(
                        ws_prog, String("Cancelled"), outgoing
                    )
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("request cancelled"),
                        )
                    )
                    return
                var u = self.doc_order[i]
                if u in self.docs:
                    ref d = self.docs[u]
                    open_paths.add(d.file_path.copy())
                    var fs = collect_file_workspace_symbols(
                        u,
                        d.tree,
                        d.item_tree,
                        d.interner,
                        d.text_arc.get(),
                        d.line_index,
                    )
                    for j in range(len(fs)):
                        var sym_out = fs[j].copy()
                        if case .some(mloc) = self._translate_out_location(
                            sym_out.location
                        ):
                            sym_out.location = mloc.copy()
                            entries.append(sym_out^)
                self._ws_progress_tick(
                    ws_prog,
                    i + 1,
                    open_n if open_n > 0 else 1,
                    String("Scanning open files"),
                    outgoing,
                )
            # Lazy closed-file scan via compact `PARSE_LAZY_DECL` cache (cap 2048 / 64 MiB).
            var seen_closed = Set[String]()
            var scanned_files = len(open_paths)
            var total_bytes_read = 0
            var total_est = scanned_files
            var total_est_set = False
            for ri in range(len(self.include_roots)):
                if (
                    tok.is_cancelled()
                    or scanned_files >= self.max_workspace_files
                    or total_bytes_read >= DEFAULT_MAX_WORKSPACE_BYTES
                ):
                    break
                var remaining = self.max_workspace_files - scanned_files
                if remaining <= 0:
                    break
                var discovered = list_module_files_impl(
                    self.rctx.state.vfs,
                    self.include_roots[ri],
                    max_files=remaining + len(open_paths) + len(seen_closed),
                    skip_third_party=False,
                    cancel=tok,
                )
                if not total_est_set:
                    total_est = len(open_paths) + len(discovered)
                    total_est_set = True
                elif scanned_files + len(discovered) > total_est:
                    total_est = scanned_files + len(discovered)
                if total_est > self.max_workspace_files:
                    total_est = self.max_workspace_files
                for fi in range(len(discovered)):
                    if (
                        tok.is_cancelled()
                        or scanned_files >= self.max_workspace_files
                        or total_bytes_read >= DEFAULT_MAX_WORKSPACE_BYTES
                    ):
                        break
                    var fp = discovered[fi]
                    if (
                        fp in open_paths
                        or fp in seen_closed
                        or _is_virtual_notebook_filename(fp)
                        or self._is_path_excluded(fp)
                    ):
                        continue
                    seen_closed.add(fp.copy())
                    scanned_files += 1
                    var csyms = self._ws_sym_cache.get_or_load(
                        fp, fs_path_to_uri(fp), total_bytes_read
                    )
                    for j in range(len(csyms)):
                        entries.append(csyms[j].copy())
                    self._ws_progress_tick(
                        ws_prog,
                        scanned_files,
                        total_est if total_est
                        >= scanned_files else scanned_files,
                        basename(fp),
                        outgoing,
                    )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var matched = compute_workspace_symbols(
                query, entries, self.base_image
            )
            self._ws_progress_end(ws_prog, String("Done"), outgoing)
            outgoing.append(
                encode_response_result(
                    msg.id, encode_workspace_symbols(matched)
                )
            )
            return

        if msg.method == "textDocument/foldingRange":
            var uri_opt: Optional[String] = None
            if case .some(p) = msg.params():
                uri_opt = decode_text_doc_uri(p)
            if not uri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tu = self._translate_req_doc_uri(uri_opt.value())
            var resolved_opt = self._resolve_doc_uri(tu[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var uri = resolved_opt.value()
            var cell_uri = tu[1]
            ref doc = self.docs[uri]
            var folds = compute_folding_ranges(
                doc.tree, doc.text_arc.get(), doc.line_index
            )
            var out_folds = self._filter_shift_folding_ranges(cell_uri, folds)
            outgoing.append(
                encode_response_result(msg.id, encode_folding_ranges(out_folds))
            )
            return

        if msg.method == "textDocument/selectionRange":
            var sp_opt: Optional[Tuple[String, List[LspPosition]]] = None
            if case .some(p) = msg.params():
                sp_opt = decode_selection_range_params(p)
            if not sp_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var sp = sp_opt.value().copy()
            var tu = self._translate_req_doc_uri(sp[0])
            var suri_opt = self._resolve_doc_uri(tu[0])
            if not suri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var suri = suri_opt.value()
            var cell_uri = tu[1]
            var q_positions = List[LspPosition](capacity=len(sp[1]))
            if cell_uri.byte_length() > 0:
                for pi in range(len(sp[1])):
                    if case .some(tp) = self._translate_req_pos(
                        cell_uri, sp[1][pi]
                    ):
                        q_positions.append(tp[1])
                    else:
                        outgoing.append(
                            encode_response_result(msg.id, String("[]"))
                        )
                        return
            else:
                q_positions = sp[1].copy()
            ref doc = self.docs[suri]
            var chains = compute_selection_ranges(
                doc.tree, doc.text_arc.get(), doc.line_index, q_positions
            )
            if cell_uri.byte_length() > 0:
                var mapped_chains = List[List[LspRange]](capacity=len(chains))
                for ci in range(len(chains)):
                    var mc = List[LspRange]()
                    for ri in range(len(chains[ci])):
                        if case .some(mr) = self._translate_out_range(
                            cell_uri, chains[ci][ri]
                        ):
                            mc.append(mr)
                    mapped_chains.append(mc^)
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_selection_ranges(mapped_chains)
                    )
                )
            else:
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_selection_ranges(chains)
                    )
                )
            return

        if msg.method == "textDocument/semanticTokens/full":
            var uri_opt: Optional[String] = None
            if case .some(p) = msg.params():
                uri_opt = decode_text_doc_uri(p)
            if not uri_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var tu = self._translate_req_doc_uri(uri_opt.value())
            var resolved_opt = self._resolve_doc_uri(tu[0])
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var uri = resolved_opt.value()
            var st = self._slice_shift_sem_tokens(uri, tu[1], None)
            outgoing.append(
                encode_response_result(msg.id, encode_semantic_tokens(st))
            )
            return

        if msg.method == "textDocument/semanticTokens/full/delta":
            var dp_opt: Optional[SemanticTokensDeltaParams] = None
            if case .some(p) = msg.params():
                dp_opt = decode_semantic_tokens_delta_params(p)
            if not dp_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var dp = dp_opt.value().copy()
            var tu = self._translate_req_doc_uri(dp.uri)
            var resolved_opt = self._resolve_doc_uri(tu[0])
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tu[1]
            if cell_uri.byte_length() > 0:
                var st = self._slice_shift_sem_tokens(doc_uri, cell_uri, None)
                outgoing.append(
                    encode_response_result(msg.id, encode_semantic_tokens(st))
                )
                return
            ref doc = self.docs[doc_uri]
            var dres = self.sem_cache.compute_delta(
                doc_uri,
                dp.previous_result_id,
                doc.tree,
                doc.text_arc.get(),
                doc.line_index,
            )
            if dres[0]:
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_semantic_tokens_delta(dres[1])
                    )
                )
            else:
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_semantic_tokens(dres[2])
                    )
                )
            return

        if msg.method == "textDocument/semanticTokens/range":
            var rp_opt: Optional[SemanticTokensRangeParams] = None
            if case .some(p) = msg.params():
                rp_opt = decode_semantic_tokens_range_params(p)
            if not rp_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var rp = rp_opt.value().copy()
            var tr_opt = self._translate_req_range(rp.uri, rp.range)
            if not tr_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var tr = tr_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tr[0])
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var doc_uri = resolved_opt.value()
            var st = self._slice_shift_sem_tokens(
                doc_uri, tr[2], Optional(tr[1])
            )
            outgoing.append(
                encode_response_result(msg.id, encode_semantic_tokens(st))
            )
            return

        if msg.method == "textDocument/diagnostic":
            var dp_opt: Optional[DocumentDiagnosticParams] = None
            if case .some(p) = msg.params():
                dp_opt = decode_document_diagnostic_params(p)
            if not dp_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid diagnostic params"),
                    )
                )
                return
            var dp = dp_opt.value().copy()
            var tu = self._translate_req_doc_uri(dp.uri)
            var resolved_opt = self._resolve_doc_uri(tu[0])
            var cell_uri = tu[1]
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(
                        msg.id,
                        encode_document_diagnostic_full(
                            String("empty"), List[LspDiagnostic]()
                        ),
                    )
                )
                return
            var doc_uri = resolved_opt.value()
            var wait_gen = self.docs[doc_uri].diag_gen
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wait_uri_gen(doc_uri, wait_gen, tok)
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("request cancelled"),
                        )
                    )
                    return
                self._drain_async_diag_results()
            if doc_uri not in self.docs:
                outgoing.append(
                    encode_response_result(
                        msg.id,
                        encode_document_diagnostic_full(
                            String("empty"), List[LspDiagnostic]()
                        ),
                    )
                )
                return
            if cell_uri.byte_length() > 0:
                var nb_cells = self._notebook_cells_for_uri(doc_uri)
                ref doc = self.docs[doc_uri]
                var parts = partition_diagnostics_by_cell(
                    nb_cells, doc.last_diag_result.diagnostics
                )
                for pi in range(len(parts)):
                    if parts[pi][0] == cell_uri:
                        var cell_res = build_diagnostics_result(
                            cell_uri, String(""), parts[pi][2]
                        )
                        if (
                            dp.previous_result_id
                            and dp.previous_result_id.value()
                            == cell_res.result_id
                        ):
                            outgoing.append(
                                encode_response_result(
                                    msg.id,
                                    encode_document_diagnostic_unchanged(
                                        cell_res.result_id
                                    ),
                                )
                            )
                        else:
                            outgoing.append(
                                encode_response_result(
                                    msg.id,
                                    encode_document_diagnostic_full(
                                        cell_res.result_id,
                                        cell_res.diagnostics,
                                    ),
                                )
                            )
                        return
                outgoing.append(
                    encode_response_result(
                        msg.id,
                        encode_document_diagnostic_full(
                            String("empty"), List[LspDiagnostic]()
                        ),
                    )
                )
                return
            ref doc = self.docs[doc_uri]
            var rid = doc.last_diag_result.result_id
            if dp.previous_result_id and dp.previous_result_id.value() == rid:
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_document_diagnostic_unchanged(rid)
                    )
                )
            else:
                outgoing.append(
                    encode_response_result(
                        msg.id,
                        encode_document_diagnostic_full(
                            rid, doc.last_diag_result.diagnostics
                        ),
                    )
                )
            return

        if msg.method == "workspace/diagnostic":
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wait_all_idle(tok)
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("request cancelled"),
                        )
                    )
                    return
                self._drain_async_diag_results()
            var prev_map = Dict[String, String]()
            if case .some(p) = msg.params():
                var wp = decode_workspace_diagnostic_params(p)
                for i in range(len(wp.previous_result_ids)):
                    var prev_uri = wp.previous_result_ids[i].uri
                    if case .some(ru) = self._resolve_doc_uri(prev_uri):
                        prev_uri = ru
                    prev_map[prev_uri] = wp.previous_result_ids[i].value
            var reports = List[WorkspaceDocumentDiagnosticReport]()
            for i in range(len(self.doc_order)):
                var u = self.doc_order[i]
                if u in self.docs:
                    ref doc = self.docs[u]
                    var nb_cells = self._notebook_cells_for_uri(u)
                    if len(nb_cells) > 0:
                        var parts = partition_diagnostics_by_cell(
                            nb_cells, doc.last_diag_result.diagnostics
                        )
                        for pi in range(len(parts)):
                            var cu = parts[pi][0]
                            var prev_id = String("")
                            if case .some(pv) = prev_map.find(cu):
                                prev_id = pv
                            var cell_res = build_diagnostics_result(
                                cu, String(""), parts[pi][2]
                            )
                            reports.append(
                                build_workspace_diag_entry(
                                    cu,
                                    Optional(parts[pi][1]),
                                    cell_res,
                                    prev_id,
                                )
                            )
                        continue
                    var prev_id = String("")
                    if case .some(pv) = prev_map.find(u):
                        prev_id = pv
                    reports.append(
                        build_workspace_diag_entry(
                            u, doc.version, doc.last_diag_result, prev_id
                        )
                    )
            outgoing.append(
                encode_response_result(
                    msg.id, encode_workspace_diagnostic_report(reports)
                )
            )
            return

        if msg.method == "textDocument/completion":
            var cp_opt: Optional[CompletionParams] = None
            if case .some(p) = msg.params():
                cp_opt = decode_completion_params(p)
            if not cp_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid completion params"),
                    )
                )
                return
            var cp = cp_opt.value().copy()
            var tp_opt = self._translate_req_pos(cp.uri, cp.position)
            if not tp_opt:
                outgoing.append(
                    encode_response_result(
                        msg.id, String('{"isIncomplete":false,"items":[]}')
                    )
                )
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(
                        msg.id, String('{"isIncomplete":false,"items":[]}')
                    )
                )
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tp[2]
            self.last_completion_uri = doc_uri.copy()
            var auto_prefix = String("")
            if self.runtime_settings.completion.auto_import:
                auto_prefix = _auto_import_cursor_prefix(
                    self.docs[doc_uri].text_arc.get(),
                    self.docs[doc_uri].line_index,
                    tp[1],
                )
            var need_auto_warm = auto_prefix.byte_length() >= 2
            if need_auto_warm and not self._ws_auto_import_warm:
                self._warm_ws_auto_import_cache(tok)
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("request cancelled"),
                        )
                    )
                    return
            var ws_cands = self._get_auto_import_candidates(
                doc_uri, tok, auto_prefix
            ) if need_auto_warm else List[AutoImportCandidate]()
            var ml_spans = self.docs[doc_uri].get_or_build_ml_spans()
            ref doc = self.docs[doc_uri]
            var hooks = self._completion_hooks(doc, ws_cands)
            # Keep `vfs=None`: `VfsStore` is non-`Copyable` (`MutPointer[_VfsState]`);
            # `_complete_vfs_modules` uses `OsFileSystem` fallback when `vfs` is `None`.
            var clist = compute_completions_with_ctx_snap(
                doc.file_path,
                doc.text_arc.get(),
                doc.line_index,
                tp[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.comp_cache,
                self.rctx,
                doc.sem_snapshot,
                doc.module_name,
                self.base_image,
                None,
                hooks,
                doc_uri=doc_uri,
                doc_version=doc.version,
                open_doc_versions=self._open_doc_versions,
                ml_spans_opt=Optional(ml_spans),
            )
            if cell_uri.byte_length() > 0:
                for ii in range(len(clist.items)):
                    if clist.items[ii].data_json.byte_length() > 0:
                        clist.items[
                            ii
                        ].data_json = _rewrite_completion_data_uri(
                            clist.items[ii].data_json,
                            doc_uri,
                            cell_uri,
                            self.virtual_to_notebook,
                        )
                    if len(clist.items[ii].additional_text_edits) > 0:
                        var mapped_edits = List[LspTextEdit]()
                        for ei in range(
                            len(clist.items[ii].additional_text_edits)
                        ):
                            ref te = clist.items[ii].additional_text_edits[ei]
                            if case .some(mr) = self._translate_out_range(
                                cell_uri, te.range
                            ):
                                mapped_edits.append(
                                    LspTextEdit(mr, te.new_text)
                                )
                        clist.items[ii].additional_text_edits = mapped_edits^
            outgoing.append(
                encode_response_result(msg.id, encode_completion_list(clist))
            )
            return

        if msg.method == "completionItem/resolve":
            var item_opt: Optional[LspCompletionItem] = None
            if case .some(p) = msg.params():
                item_opt = decode_completion_item_resolve(p)
            if not item_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid completionItem/resolve params"),
                    )
                )
                return
            var item = item_opt.value().copy()
            var data_src = String("")
            var has_data_uri = False
            var data_uri = String("")
            var data_ver = Optional[Int64](None)
            if item.data_json.byte_length() > 0:
                var dres = parse_lsp_json_strict(item.data_json)
                if dres.is_ok():
                    var ddoc = dres^.unsafe_take_value()
                    var droot = ddoc.root()
                    data_src = json_get_str(droot, "src").or_else(String(""))
                    if case .some(uri_node) = droot.get("uri"):
                        has_data_uri = True
                        data_uri = uri_node.as_string().or_else(String(""))
                    data_ver = json_get_i64(droot, "ver")
                else:
                    var derr = dres^.unsafe_take_error()
                    _ = String(derr)
            var target_uri = String("")
            if has_data_uri:
                if data_uri.byte_length() > 0:
                    var tu = self._translate_req_doc_uri(data_uri)
                    var r_opt = self._resolve_doc_uri(tu[0])
                    if case .some(ru) = r_opt:
                        target_uri = ru
            elif self.last_completion_uri.byte_length() > 0:
                var r_opt = self._resolve_doc_uri(self.last_completion_uri)
                if case .some(ru) = r_opt:
                    target_uri = ru
            if target_uri.byte_length() > 0:
                ref doc = self.docs[target_uri]
                if case .some(exp_ver) = data_ver:
                    if not doc.version or doc.version.value() != exp_ver:
                        outgoing.append(
                            encode_response_result(
                                msg.id, encode_completion_item(item)
                            )
                        )
                        return
                var resolved = resolve_completion_item(
                    item,
                    doc.text_arc.get(),
                    doc.tree,
                    doc.item_tree,
                    doc.interner,
                    self.base_image,
                )
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_completion_item(resolved)
                    )
                )
            elif data_src == "base" or data_src == "field" or data_src == "mod":
                var resolved = resolve_completion_item_base_only(
                    item, self.base_image
                )
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_completion_item(resolved)
                    )
                )
            else:
                outgoing.append(
                    encode_response_result(msg.id, encode_completion_item(item))
                )
            return

        if msg.method == "textDocument/signatureHelp":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid signatureHelp params"),
                    )
                )
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc_uri = resolved_opt.value()
            var ml_spans = self.docs[doc_uri].get_or_build_ml_spans()
            ref doc = self.docs[doc_uri]
            var extra_locals = doc.cached_extra_locals.copy()
            var sh_opt = compute_signature_help_with_ctx_snap(
                doc.text_arc.get(),
                doc.line_index,
                tp[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.rctx,
                doc.sem_snapshot,
                doc.module_name,
                self.base_image,
                extra_locals,
                String(""),
                ml_spans_opt=Optional(ml_spans),
            )
            if case .some(sh) = sh_opt:
                outgoing.append(
                    encode_response_result(
                        msg.id,
                        encode_signature_help(
                            sh,
                            label_offset_support=(
                                self.modern_caps
                                and self.client_caps.sig_help_label_offset_support
                            ),
                        ),
                    )
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/inlayHint":
            if not self.runtime_settings.inlay_hints.enabled:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var ih_opt: Optional[Tuple[String, LspRange]] = None
            if case .some(p) = msg.params():
                ih_opt = decode_inlay_hint_params(p)
            if not ih_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var p = ih_opt.value().copy()
            if is_mojoc_uri(p[0]):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tr_opt = self._translate_req_range(p[0], p[1])
            if not tr_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tr = tr_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tr[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tr[2]
            var ih_cfg = self.runtime_settings.inlay_hints.copy()
            var use_doc_uri = (
                cell_uri if cell_uri.byte_length() > 0 else doc_uri
            )
            var extra_fn_rets = Dict[String, String]()
            if ih_cfg.inferred_types and doc_uri in self.docs:
                var ih_cands = List[String]()
                var ih_seen = Set[String]()
                var ih_mod = self.docs[doc_uri].module_name.copy()
                if ih_mod.byte_length() > 0:
                    var local_fns_ready = False
                    var local_fns = Set[String]()
                    var ih_src = self.docs[doc_uri].text_arc.get()
                    var ih_bs = ih_src.as_bytes()
                    var ih_n = len(ih_bs)
                    var n_ls = len(self.docs[doc_uri].line_index.line_starts)
                    var sl = Int(tr[1].start.line)
                    var el = Int(tr[1].end.line)
                    if sl < 0:
                        sl = 0
                    if el >= n_ls:
                        el = n_ls - 1
                    var li_no = sl
                    while li_no <= el and len(ih_cands) < 16:
                        var ls = Int(
                            self.docs[doc_uri].line_index.line_starts[li_no]
                        )
                        var le = (
                            Int(
                                self.docs[doc_uri].line_index.line_starts[
                                    li_no + 1
                                ]
                            ) if li_no
                            + 1
                            < n_ls else ih_n
                        )
                        if le > ls and ih_bs[le - 1] == UInt8(ord("\n")):
                            le -= 1
                        var wp = ls
                        while wp < le and (
                            ih_bs[wp] == UInt8(ord(" "))
                            or ih_bs[wp] == UInt8(ord("\t"))
                        ):
                            wp += 1
                        if _pa_bytes_startswith(ih_bs, wp, le, "var "):
                            var eq_p = -1
                            var qp = wp + 4
                            var sq: UInt8 = 0
                            while qp < le:
                                var cb = ih_bs[qp]
                                if sq != 0:
                                    if cb == UInt8(ord("\\")) and qp + 1 < le:
                                        qp += 2
                                        continue
                                    if cb == sq:
                                        sq = 0
                                    qp += 1
                                    continue
                                if cb == UInt8(ord('"')) or cb == UInt8(
                                    ord("'")
                                ):
                                    sq = cb
                                    qp += 1
                                    continue
                                if cb == UInt8(ord("#")):
                                    break
                                if cb == UInt8(ord("=")):
                                    if qp + 1 < le and ih_bs[qp + 1] == UInt8(
                                        ord("=")
                                    ):
                                        break
                                    if qp > wp and (
                                        ih_bs[qp - 1] == UInt8(ord("!"))
                                        or ih_bs[qp - 1] == UInt8(ord("<"))
                                        or ih_bs[qp - 1] == UInt8(ord(">"))
                                    ):
                                        break
                                    eq_p = qp
                                    break
                                qp += 1
                            if eq_p >= 0:
                                var rp = eq_p + 1
                                sq = 0
                                while rp < le and len(ih_cands) < 16:
                                    var cb = ih_bs[rp]
                                    if sq != 0:
                                        if (
                                            cb == UInt8(ord("\\"))
                                            and rp + 1 < le
                                        ):
                                            rp += 2
                                            continue
                                        if cb == sq:
                                            sq = 0
                                        rp += 1
                                        continue
                                    if cb == UInt8(ord('"')) or cb == UInt8(
                                        ord("'")
                                    ):
                                        sq = cb
                                        rp += 1
                                        continue
                                    if cb == UInt8(ord("#")):
                                        break
                                    if (
                                        cb >= UInt8(ord("a"))
                                        and cb <= UInt8(ord("z"))
                                    ) or cb == UInt8(ord("_")):
                                        var id_s = rp
                                        rp += 1
                                        while rp < le and (
                                            (
                                                ih_bs[rp] >= UInt8(ord("a"))
                                                and ih_bs[rp] <= UInt8(ord("z"))
                                            )
                                            or (
                                                ih_bs[rp] >= UInt8(ord("A"))
                                                and ih_bs[rp] <= UInt8(ord("Z"))
                                            )
                                            or (
                                                ih_bs[rp] >= UInt8(ord("0"))
                                                and ih_bs[rp] <= UInt8(ord("9"))
                                            )
                                            or ih_bs[rp] == UInt8(ord("_"))
                                        ):
                                            rp += 1
                                        var prev_is_dot = (
                                            id_s > eq_p + 1
                                            and ih_bs[id_s - 1]
                                            == UInt8(ord("."))
                                        )
                                        var after_p = rp
                                        while after_p < le and (
                                            ih_bs[after_p] == UInt8(ord(" "))
                                            or ih_bs[after_p]
                                            == UInt8(ord("\t"))
                                        ):
                                            after_p += 1
                                        var is_call = (
                                            not prev_is_dot
                                            and after_p < le
                                            and (
                                                ih_bs[after_p]
                                                == UInt8(ord("("))
                                                or ih_bs[after_p]
                                                == UInt8(ord("["))
                                            )
                                        )
                                        if is_call:
                                            var cname = String(
                                                ih_src[byte=id_s:rp]
                                            )
                                            if not local_fns_ready:
                                                ref itree_ih = self.docs[
                                                    doc_uri
                                                ].item_tree
                                                ref iint_ih = self.docs[
                                                    doc_uri
                                                ].interner
                                                for ii in range(
                                                    len(itree_ih.items)
                                                ):
                                                    if (
                                                        itree_ih.items[
                                                            ii
                                                        ].parent_idx
                                                        < 0
                                                        and itree_ih.items[
                                                            ii
                                                        ].kind
                                                        == ItemKind.FUNC
                                                    ):
                                                        local_fns.add(
                                                            iint_ih.resolve(
                                                                itree_ih.items[
                                                                    ii
                                                                ].name
                                                            )
                                                        )
                                                local_fns_ready = True
                                            if (
                                                cname not in local_fns
                                                and cname not in ih_seen
                                            ):
                                                ih_seen.add(cname.copy())
                                                ih_cands.append(cname^)
                                        continue
                                    rp += 1
                        li_no += 1
                    if len(ih_cands) > 0:
                        var sres_ih = module_scope(self.rctx, ih_mod)
                        if sres_ih.is_known():
                            var scope_ih = sres_ih.value.value().copy()
                            for ci in range(len(ih_cands)):
                                if tok.is_cancelled():
                                    break
                                var fn_nm = ih_cands[ci]
                                var rres_ih = resolve_path(
                                    self.rctx, scope_ih, fn_nm
                                )
                                if not rres_ih.is_known():
                                    continue
                                var syms_ih = rres_ih.value.value().copy()
                                for si in range(len(syms_ih)):
                                    if not syms_ih[si].decl_id.is_valid():
                                        continue
                                    var dsig_ih = decl_signature(
                                        self.rctx, syms_ih[si].decl_id
                                    )
                                    if (
                                        dsig_ih.is_known()
                                        and dsig_ih.value.value().return_type.byte_length()
                                        > 0
                                    ):
                                        extra_fn_rets[
                                            fn_nm.copy()
                                        ] = (
                                            dsig_ih.value.value().return_type.copy()
                                        )
                                        break
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var extra_locals = doc.cached_extra_locals.copy()
            var hints = compute_inlay_hints(
                doc.text_arc.get(),
                doc.line_index,
                tr[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.base_image,
                extra_locals,
                snap_opt,
                type_hints=ih_cfg.inferred_types,
                param_hints=ih_cfg.parameter_names,
                ownership_hints=ih_cfg.ownership_hints,
                chained_types=ih_cfg.chained_types,
                multiline_calls=ih_cfg.multiline_calls,
                use_label_parts=(
                    self.client_caps.inlay_hint_resolve_support
                    or self.modern_caps
                ),
                doc_uri=use_doc_uri,
                extra_fn_rets=extra_fn_rets,
            )
            if cell_uri.byte_length() > 0:
                var mapped_hints = List[LspInlayHint]()
                for hi in range(len(hints)):
                    ref h = hints[hi]
                    if case .some(mr) = self._translate_out_range(
                        cell_uri, LspRange(h.position, h.position)
                    ):
                        var hc = h.copy()
                        hc.position = mr.start
                        for pi in range(len(hc.label_parts)):
                            if case .some(ref loc) = hc.label_parts[
                                pi
                            ].location:
                                var mapped_loc = self._translate_out_location(
                                    loc
                                )
                                hc.label_parts[pi].location = mapped_loc^
                        mapped_hints.append(hc^)
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_inlay_hints(mapped_hints)
                    )
                )
            else:
                outgoing.append(
                    encode_response_result(msg.id, encode_inlay_hints(hints))
                )
            return

        if msg.method == "textDocument/references":
            var rp_opt: Optional[ReferenceParams] = None
            if case .some(p) = msg.params():
                rp_opt = decode_reference_params(p)
            if not rp_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid references params"),
                    )
                )
                return
            var rp = rp_opt.value().copy()
            var tp_opt = self._translate_req_pos(rp.uri, rp.position)
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var ws_prog = _LazyWorkProgress(
                self._ws_progress_enabled(), String("Finding references")
            )
            var ws_files = self._collect_workspace_file_docs_with_progress(
                tok, ws_prog, outgoing
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var mentions = build_mention_index_snapshot(ws_files)
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var locs = compute_workspace_references_with_ctx(
                doc_uri,
                doc.text_arc.get(),
                doc.line_index,
                tp[1],
                ws_files,
                self.rctx,
                self.include_roots,
                doc.module_name,
                rp.include_declaration,
                Optional(mentions^),
                snap_opt,
                cancel=tok,
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            self._ws_progress_end(ws_prog, String("Done"), outgoing)
            var out_locs = List[LspLocation](capacity=len(locs))
            for li in range(len(locs)):
                if case .some(mloc) = self._translate_out_location(locs[li]):
                    out_locs.append(mloc.copy())
            outgoing.append(
                encode_response_result(msg.id, encode_references(out_locs))
            )
            return

        if msg.method == "textDocument/documentHighlight":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tp[2]
            ref doc = self.docs[doc_uri]
            var hls = compute_document_highlight(
                doc.text_arc.get(),
                doc.line_index,
                tp[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
            )
            if cell_uri.byte_length() > 0:
                var mapped_hls = List[LspDocumentHighlight]()
                for hi in range(len(hls)):
                    if case .some(mr) = self._translate_out_range(
                        cell_uri, hls[hi].range
                    ):
                        mapped_hls.append(
                            LspDocumentHighlight(mr, hls[hi].kind)
                        )
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_document_highlights(mapped_hls)
                    )
                )
            else:
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_document_highlights(hls)
                    )
                )
            return

        if msg.method == "textDocument/prepareRename":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tp[2]
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var pr_opt = prepare_rename_with_ctx(
                doc.text_arc.get(),
                doc.line_index,
                tp[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.rctx,
                doc.module_name,
                self.base_image,
                snap_opt,
            )
            if case .some(pr) = pr_opt:
                if cell_uri.byte_length() > 0:
                    if case .some(mr) = self._translate_out_range(
                        cell_uri, pr.range
                    ):
                        outgoing.append(
                            encode_response_result(
                                msg.id,
                                encode_prepare_rename(
                                    LspPrepareRenameResult(mr, pr.placeholder)
                                ),
                            )
                        )
                    else:
                        outgoing.append(
                            encode_response_result(msg.id, String("null"))
                        )
                else:
                    outgoing.append(
                        encode_response_result(
                            msg.id, encode_prepare_rename(pr)
                        )
                    )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/rename":
            var rn_opt: Optional[RenameParams] = None
            if case .some(p) = msg.params():
                rn_opt = decode_rename_params(p)
            if not rn_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid rename params"),
                    )
                )
                return
            var rn = rn_opt.value().copy()
            var tp_opt = self._translate_req_pos(rn.uri, rn.position)
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc_uri = resolved_opt.value()
            var ws_files = self._collect_workspace_file_docs(tok)
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var mentions = build_mention_index_snapshot(ws_files)
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var rres = compute_rename_with_ctx(
                doc_uri,
                doc.text_arc.get(),
                doc.line_index,
                tp[1],
                rn.new_name,
                ws_files,
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                Optional(mentions^),
                snap_opt,
                cancel=tok,
            )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            if case .some(ref edit) = rres[0]:
                var mapped_edit = self._translate_workspace_edit(edit)
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_workspace_edit(mapped_edit)
                    )
                )
            else:
                outgoing.append(
                    encode_response_error(msg.id, ERR_INVALID_PARAMS, rres[1])
                )
            return

        if msg.method == "textDocument/codeAction":
            var ca_opt: Optional[CodeActionParams] = None
            if case .some(p) = msg.params():
                ca_opt = decode_code_action_params(p)
            if not ca_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var ca = ca_opt.value().copy()
            if is_mojoc_uri(ca.uri):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tr_opt = self._translate_req_range(ca.uri, ca.range)
            if not tr_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tr = tr_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tr[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tr[2]
            var client_diags = List[LspDiagnostic]()
            if case .some(p) = msg.params():
                client_diags = self._decode_client_diagnostics(
                    p, self.docs[doc_uri].file_path
                )
            if cell_uri.byte_length() > 0:
                for cdi in range(len(client_diags)):
                    if case .some(vr) = self._translate_req_range(
                        cell_uri, client_diags[cdi].range
                    ):
                        client_diags[cdi].range = vr[1]
            var wants_qf = _ca_wants_quickfix_or_fixall(ca.only_kinds)
            if wants_qf and not self._ws_auto_import_warm:
                self._warm_ws_auto_import_cache(tok)
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("request cancelled"),
                        )
                    )
                    return
            var ws_cands = self._get_auto_import_candidates(
                doc_uri, tok
            ) if wants_qf else List[AutoImportCandidate]()
            var rctx_ptr = Pointer(to=self.rctx).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var actions = compute_code_actions(
                doc_uri,
                doc.text_arc.get(),
                doc.line_index,
                tr[1],
                client_diags,
                doc.tree,
                doc.item_tree,
                doc.interner,
                ca.only_kinds,
                match_client_diags_any_range=True,
                base_image=self.base_image,
                rctx_opt=Optional(rctx_ptr),
                module_name=doc.module_name,
                sem_snapshot=snap_opt,
                ws_symbol_candidates=ws_cands,
                include_roots=self.include_roots,
            ) if len(client_diags) > 0 else compute_code_actions(
                doc_uri,
                doc.text_arc.get(),
                doc.line_index,
                tr[1],
                doc.last_diag_result.diagnostics,
                doc.tree,
                doc.item_tree,
                doc.interner,
                ca.only_kinds,
                match_client_diags_any_range=False,
                base_image=self.base_image,
                rctx_opt=Optional(rctx_ptr),
                module_name=doc.module_name,
                sem_snapshot=snap_opt,
                ws_symbol_candidates=ws_cands,
                include_roots=self.include_roots,
            )
            if cell_uri.byte_length() > 0:
                for ai in range(len(actions)):
                    if case .some(ref edit) = actions[ai].edit:
                        actions[ai].edit = Optional(
                            self._translate_workspace_edit(edit)
                        )
            outgoing.append(
                encode_response_result(msg.id, encode_code_actions(actions))
            )
            return

        if msg.method == "inlayHint/resolve":
            var hint_opt: Optional[LspInlayHint] = None
            if case .some(p) = msg.params():
                hint_opt = decode_inlay_hint_resolve(p)
            if not hint_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid inlayHint/resolve params"),
                    )
                )
                return
            var hint = hint_opt.value().copy()
            var orig_pos = hint.position
            var orig_data = hint.data_json.copy()
            var data_uri = String("")
            if hint.data_json.byte_length() > 0:
                var dres = try_from_json[_InlayHintData](
                    hint.data_json, limits=LSP_JSON_LIMITS
                )
                if dres.is_ok():
                    var data = dres^.unsafe_take_value()
                    data_uri = data.uri.copy()
                else:
                    var derr = dres^.unsafe_take_error()
                    _ = String(derr)
            if data_uri.byte_length() == 0:
                outgoing.append(
                    encode_response_result(msg.id, encode_inlay_hint(hint))
                )
                return
            var is_nb = data_uri in self.cell_to_notebook
            var work_uri = data_uri.copy()
            var work_hint = hint.copy()
            if is_nb:
                if case .some(tp) = self._translate_req_pos(
                    data_uri, hint.position
                ):
                    work_uri = tp[0].copy()
                    work_hint.position = tp[1]
                    work_hint.data_json = _rewrite_inlay_data_uri(
                        hint.data_json, work_uri
                    )
                else:
                    outgoing.append(
                        encode_response_result(msg.id, encode_inlay_hint(hint))
                    )
                    return
            var resolved_opt = self._resolve_doc_uri(work_uri)
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, encode_inlay_hint(hint))
                )
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var res = resolve_inlay_hint(
                work_hint,
                doc.text_arc.get(),
                doc.line_index,
                doc.tree,
                doc.item_tree,
                doc.interner,
                uri=doc_uri,
                base_image=self.base_image,
                sem_snapshot=snap_opt,
            )
            res.position = orig_pos
            res.data_json = orig_data^
            if is_nb:
                for pi in range(len(res.label_parts)):
                    if case .some(ref loc) = res.label_parts[pi].location:
                        var mapped_loc = self._translate_out_location(loc)
                        res.label_parts[pi].location = mapped_loc^
            outgoing.append(
                encode_response_result(msg.id, encode_inlay_hint(res))
            )
            return

        if msg.method == "textDocument/prepareCallHierarchy":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid prepareCallHierarchy params"),
                    )
                )
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var ml_spans = self.docs[doc_uri].get_or_build_ml_spans()
            ref doc = self.docs[doc_uri]
            var res_pair = prepare_call_hierarchy_with_stubs(
                doc_uri,
                doc.text_arc.get(),
                doc.line_index,
                doc.tree,
                doc.item_tree,
                doc.interner,
                tp[1],
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                ml_spans_opt=Optional(ml_spans),
                cancel=tok,
            )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            for si in range(len(res_pair[1])):
                self._store_virtual_doc(res_pair[1][si][0], res_pair[1][si][1])
            var out_items = List[LspCallHierarchyItem](
                capacity=len(res_pair[0])
            )
            for ii in range(len(res_pair[0])):
                if case .some(mi) = self._translate_out_call_item(
                    res_pair[0][ii]
                ):
                    out_items.append(mi.copy())
            outgoing.append(
                encode_response_result(
                    msg.id, encode_call_hierarchy_items(out_items)
                )
            )
            return

        if msg.method == "callHierarchy/incomingCalls":
            var item_opt: Optional[LspCallHierarchyItem] = None
            if case .some(p) = msg.params():
                item_opt = decode_call_hierarchy_item(p)
            if not item_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid incomingCalls params"),
                    )
                )
                return
            var in_item = self._translate_in_call_item(item_opt.value())
            var ws_prog = _LazyWorkProgress(
                self._ws_progress_enabled(), String("Finding incoming calls")
            )
            var ws_files = self._collect_workspace_file_docs_with_progress(
                tok, ws_prog, outgoing
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var mentions = build_mention_index_snapshot(ws_files)
            var calls = compute_incoming_calls(
                in_item,
                ws_files,
                Optional(mentions^),
                self.rctx,
                self.include_roots,
                self.base_image,
                cancel=tok,
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            self._ws_progress_end(ws_prog, String("Done"), outgoing)
            var out_calls = List[LspCallHierarchyIncomingCall](
                capacity=len(calls)
            )
            for ci in range(len(calls)):
                ref c = calls[ci]
                var raw_from_vuri = c.from_item.uri
                if case .some(mapped_from) = self._translate_out_call_item(
                    c.from_item
                ):
                    var mapped_ranges = self._translate_out_from_ranges(
                        raw_from_vuri, c.from_ranges
                    )
                    out_calls.append(
                        LspCallHierarchyIncomingCall(
                            mapped_from.copy(), mapped_ranges^
                        )
                    )
            outgoing.append(
                encode_response_result(
                    msg.id, encode_call_hierarchy_incoming_calls(out_calls)
                )
            )
            return

        if msg.method == "callHierarchy/outgoingCalls":
            var item_opt: Optional[LspCallHierarchyItem] = None
            if case .some(p) = msg.params():
                item_opt = decode_call_hierarchy_item(p)
            if not item_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid outgoingCalls params"),
                    )
                )
                return
            var raw_item = item_opt.value().copy()
            if is_mojoc_uri(raw_item.uri):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var in_item = self._translate_in_call_item(raw_item)
            var resolved_opt = self._resolve_doc_uri(in_item.uri)
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var res_pair = compute_outgoing_calls_with_stubs(
                in_item,
                doc.text_arc.get(),
                doc.line_index,
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                cancel=tok,
            )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            for si in range(len(res_pair[1])):
                self._store_virtual_doc(res_pair[1][si][0], res_pair[1][si][1])
            var out_calls = List[LspCallHierarchyOutgoingCall](
                capacity=len(res_pair[0])
            )
            for ci in range(len(res_pair[0])):
                ref c = res_pair[0][ci]
                if case .some(mapped_to) = self._translate_out_call_item(
                    c.to_item
                ):
                    var mapped_ranges = self._translate_out_from_ranges(
                        doc_uri, c.from_ranges
                    )
                    out_calls.append(
                        LspCallHierarchyOutgoingCall(
                            mapped_to.copy(), mapped_ranges^
                        )
                    )
            outgoing.append(
                encode_response_result(
                    msg.id, encode_call_hierarchy_outgoing_calls(out_calls)
                )
            )
            return

        if msg.method == "textDocument/prepareTypeHierarchy":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid prepareTypeHierarchy params"),
                    )
                )
                return
            var p = td.value().copy()
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var ml_spans = self.docs[doc_uri].get_or_build_ml_spans()
            ref doc = self.docs[doc_uri]
            var res_pair = prepare_type_hierarchy_with_stubs(
                doc_uri,
                doc.text_arc.get(),
                doc.line_index,
                doc.tree,
                doc.item_tree,
                doc.interner,
                tp[1],
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                ml_spans_opt=Optional(ml_spans),
                cancel=tok,
            )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            for si in range(len(res_pair[1])):
                self._store_virtual_doc(res_pair[1][si][0], res_pair[1][si][1])
            var out_items = List[LspTypeHierarchyItem](
                capacity=len(res_pair[0])
            )
            for ii in range(len(res_pair[0])):
                if case .some(mi) = self._translate_out_type_item(
                    res_pair[0][ii]
                ):
                    out_items.append(mi.copy())
            outgoing.append(
                encode_response_result(
                    msg.id, encode_type_hierarchy_items(out_items)
                )
            )
            return

        if msg.method == "typeHierarchy/supertypes":
            var item_opt: Optional[LspTypeHierarchyItem] = None
            if case .some(p) = msg.params():
                item_opt = decode_type_hierarchy_item(p)
            if not item_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid supertypes params"),
                    )
                )
                return
            var in_item = self._translate_in_type_item(item_opt.value())
            var ws_files = self._collect_workspace_file_docs(tok)
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var mentions = build_mention_index_snapshot(ws_files)
            var res_pair = compute_type_supertypes_with_stubs(
                in_item,
                ws_files,
                Optional(mentions^),
                self.rctx,
                self.include_roots,
                self.base_image,
                cancel=tok,
            )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            for si in range(len(res_pair[1])):
                self._store_virtual_doc(res_pair[1][si][0], res_pair[1][si][1])
            var out_items = List[LspTypeHierarchyItem](
                capacity=len(res_pair[0])
            )
            for ii in range(len(res_pair[0])):
                if case .some(mi) = self._translate_out_type_item(
                    res_pair[0][ii]
                ):
                    out_items.append(mi.copy())
            outgoing.append(
                encode_response_result(
                    msg.id, encode_type_hierarchy_items(out_items)
                )
            )
            return

        if msg.method == "typeHierarchy/subtypes":
            var item_opt: Optional[LspTypeHierarchyItem] = None
            if case .some(p) = msg.params():
                item_opt = decode_type_hierarchy_item(p)
            if not item_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid subtypes params"),
                    )
                )
                return
            var in_item = self._translate_in_type_item(item_opt.value())
            var ws_prog = _LazyWorkProgress(
                self._ws_progress_enabled(), String("Finding subtypes")
            )
            var ws_files = self._collect_workspace_file_docs_with_progress(
                tok, ws_prog, outgoing
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var mentions = build_mention_index_snapshot(ws_files)
            var res_pair = compute_type_subtypes_with_stubs(
                in_item,
                ws_files,
                Optional(mentions^),
                self.rctx,
                self.include_roots,
                self.base_image,
                cancel=tok,
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            self._ws_progress_end(ws_prog, String("Done"), outgoing)
            for si in range(len(res_pair[1])):
                self._store_virtual_doc(res_pair[1][si][0], res_pair[1][si][1])
            var out_items = List[LspTypeHierarchyItem](
                capacity=len(res_pair[0])
            )
            for ii in range(len(res_pair[0])):
                if case .some(mi) = self._translate_out_type_item(
                    res_pair[0][ii]
                ):
                    out_items.append(mi.copy())
            outgoing.append(
                encode_response_result(
                    msg.id, encode_type_hierarchy_items(out_items)
                )
            )
            return

        if msg.method == "textDocument/codeLens":
            if not self.runtime_settings.code_lens.enabled:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var uri_opt: Optional[String] = None
            if case .some(p) = msg.params():
                uri_opt = decode_text_doc_uri(p)
            if not uri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            if is_mojoc_uri(uri_opt.value()):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tu = self._translate_req_doc_uri(uri_opt.value())
            var resolved_opt = self._resolve_doc_uri(tu[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tu[1]
            var lens_uri = cell_uri if cell_uri.byte_length() > 0 else doc_uri
            ref doc = self.docs[doc_uri]
            var lenses = compute_code_lenses(
                lens_uri,
                doc.tree,
                doc.item_tree,
                doc.interner,
                doc.text_arc.get(),
                doc.line_index,
                self.runtime_settings.code_lens,
                doc.version.or_else(Int64(0)),
            )
            if cell_uri.byte_length() > 0:
                var mapped = List[LspCodeLens]()
                for li in range(len(lenses)):
                    ref ln = lenses[li]
                    if case .some(mr) = self._translate_out_range(
                        cell_uri, ln.range
                    ):
                        var new_data = String("")
                        if ln.data_json.byte_length() > 0:
                            var dres = try_from_json[_CodeLensData](
                                ln.data_json, limits=LSP_JSON_LIMITS
                            )
                            if dres.is_ok():
                                var data = dres^.unsafe_take_value()
                                var kind = data.kind.copy()
                                var name = data.name.copy()
                                var ver = data.version.or_else(Int64(0))
                                new_data = _rewrite_lens_data(
                                    kind, cell_uri, mr.start, name, ver
                                )
                            else:
                                var derr = dres^.unsafe_take_error()
                                _ = String(derr)
                        mapped.append(LspCodeLens(mr, ln.command, new_data))
                outgoing.append(
                    encode_response_result(msg.id, encode_code_lenses(mapped))
                )
            else:
                outgoing.append(
                    encode_response_result(msg.id, encode_code_lenses(lenses))
                )
            return

        if msg.method == "codeLens/resolve":
            var lens_opt: Optional[LspCodeLens] = None
            if case .some(p) = msg.params():
                lens_opt = decode_code_lens_resolve(p)
            if not lens_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid codeLens/resolve params"),
                    )
                )
                return
            var lens = lens_opt.value().copy()
            var orig_range = lens.range
            if lens.command or lens.data_json.byte_length() == 0:
                outgoing.append(
                    encode_response_result(msg.id, encode_code_lens(lens))
                )
                return
            var dres = try_from_json[_CodeLensData](
                lens.data_json, limits=LSP_JSON_LIMITS
            )
            if dres.is_err():
                var derr = dres^.unsafe_take_error()
                _ = String(derr)
                outgoing.append(
                    encode_response_result(msg.id, encode_code_lens(lens))
                )
                return
            var data = dres^.unsafe_take_value()
            var kind = data.kind.copy()
            var data_uri = data.uri.copy()
            var name = data.name.copy()
            var line_i64 = data.line
            var char_i64 = data.char
            var data_ver = data.version.or_else(Int64(-1))
            if (
                data_uri.byte_length() == 0
                or is_mojoc_uri(data_uri)
                or line_i64 < Int64(0)
                or char_i64 < Int64(0)
                or line_i64 > Int64(0xFFFFFFFF)
                or char_i64 > Int64(0xFFFFFFFF)
            ):
                outgoing.append(
                    encode_response_result(msg.id, encode_code_lens(lens))
                )
                return
            var work_lens = lens.copy()
            var target_uri = data_uri.copy()
            if data_uri in self.cell_to_notebook:
                if case .some(tp) = self._translate_req_pos(
                    data_uri,
                    LspPosition(UInt32(line_i64), UInt32(char_i64)),
                ):
                    target_uri = tp[0].copy()
                    work_lens.data_json = _rewrite_lens_data(
                        kind, target_uri, tp[1], name, data_ver
                    )
                else:
                    outgoing.append(
                        encode_response_result(msg.id, encode_code_lens(lens))
                    )
                    return
            var resolved_opt = self._resolve_doc_uri(target_uri)
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, encode_code_lens(lens))
                )
                return
            var doc_uri = resolved_opt.value()
            if doc_uri != target_uri:
                work_lens.data_json = _rewrite_lens_data(
                    kind,
                    doc_uri,
                    LspPosition(UInt32(line_i64), UInt32(char_i64)),
                    name,
                    data_ver,
                )
            var ws_prog = _LazyWorkProgress(
                self._ws_progress_enabled(), String("Resolving code lens")
            )
            var ws_files = self._collect_workspace_file_docs_with_progress(
                tok, ws_prog, outgoing
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            var mentions = build_mention_index_snapshot(ws_files)
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var resolved = resolve_code_lens(
                work_lens,
                ws_files,
                Optional(mentions^),
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                snap_opt,
                current_version=doc.version.or_else(Int64(-1)),
                cancel=tok,
            )
            if tok.is_cancelled():
                self._ws_progress_end(ws_prog, String("Cancelled"), outgoing)
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            self._ws_progress_end(ws_prog, String("Done"), outgoing)
            outgoing.append(
                encode_response_result(
                    msg.id,
                    encode_code_lens(
                        LspCodeLens(orig_range, resolved.command, String(""))
                    ),
                )
            )
            return

        if msg.method == "textDocument/documentLink":
            var uri_opt: Optional[String] = None
            if case .some(p) = msg.params():
                uri_opt = decode_text_doc_uri(p)
            if not uri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var tu = self._translate_req_doc_uri(uri_opt.value())
            var resolved_opt = self._resolve_doc_uri(tu[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tu[1]
            ref doc = self.docs[doc_uri]
            var links = compute_document_links(
                doc_uri,
                doc.tree,
                doc.item_tree,
                doc.text_arc.get(),
                doc.line_index,
                doc.module_name,
                self.include_roots,
                self.rctx,
                self.base_image,
                None,
                self.disable_prebuilt_packages,
                cancel=tok,
            )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            if cell_uri.byte_length() > 0:
                var mapped = List[LspDocumentLink]()
                for li in range(len(links)):
                    ref l = links[li]
                    if case .some(mr) = self._translate_out_range(
                        cell_uri, l.range
                    ):
                        mapped.append(
                            LspDocumentLink(
                                mr, l.target, l.tooltip, l.data_json
                            )
                        )
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_document_links(mapped)
                    )
                )
            else:
                outgoing.append(
                    encode_response_result(msg.id, encode_document_links(links))
                )
            return

        if msg.method == "textDocument/formatting":
            if not self.runtime_settings.formatting.enabled:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var fp_opt: Optional[DocumentFormattingParams] = None
            if case .some(p) = msg.params():
                fp_opt = decode_document_formatting_params(p)
            if not fp_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid formatting params"),
                    )
                )
                return
            var fp = fp_opt.value().copy()
            if is_mojoc_uri(fp.uri):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            if case .some(p) = msg.params():
                self._apply_formatting_option_defaults(p, fp.options)
            var fmt_cfg = self.runtime_settings.formatting.copy()
            if fmt_cfg.backend != "builtin":
                self._ensure_formatter_discovered()
            var edits = List[LspTextEdit]()
            if case .some(nb_uri) = self.cell_to_notebook.find(fp.uri):
                if case .some(ref nb) = self.notebooks.find(nb_uri):
                    var cidx = nb.find_cell_index(fp.uri)
                    if cidx >= 0 and nb.cells[cidx].is_mojo_code:
                        var ctxt = nb.cells[cidx].text
                        edits = compute_document_formatting(
                            ctxt,
                            FileLineIndex(ctxt),
                            fp.options,
                            self._formatter_path,
                            self._formatter_kind,
                            line_length=fmt_cfg.line_length,
                            cancel=tok,
                            tree_opt=None,
                            quote_style=fmt_cfg.quote_style,
                            magic_trailing_comma=fmt_cfg.magic_trailing_comma,
                            backend=fmt_cfg.backend,
                        )
            elif case .some(doc_uri) = self._resolve_doc_uri(fp.uri):
                var struct_tree_opt: Optional[GreenTree] = None
                if fmt_cfg.backend == "builtin" or fmt_cfg.backend == "auto":
                    struct_tree_opt = Optional(
                        self.docs[doc_uri].get_or_build_structured_tree()
                    )
                ref doc = self.docs[doc_uri]
                edits = compute_document_formatting(
                    doc.text_arc.get(),
                    doc.line_index,
                    fp.options,
                    self._formatter_path,
                    self._formatter_kind,
                    line_length=fmt_cfg.line_length,
                    cancel=tok,
                    tree_opt=struct_tree_opt,
                    quote_style=fmt_cfg.quote_style,
                    magic_trailing_comma=fmt_cfg.magic_trailing_comma,
                    backend=fmt_cfg.backend,
                )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            outgoing.append(
                encode_response_result(msg.id, encode_text_edits(edits))
            )
            return

        if msg.method == "textDocument/rangeFormatting":
            if not self.runtime_settings.formatting.enabled:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var rp_opt: Optional[DocumentRangeFormattingParams] = None
            if case .some(p) = msg.params():
                rp_opt = decode_document_range_formatting_params(p)
            if not rp_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid rangeFormatting params"),
                    )
                )
                return
            var rp = rp_opt.value().copy()
            if is_mojoc_uri(rp.uri):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            if case .some(p) = msg.params():
                self._apply_formatting_option_defaults(p, rp.options)
            var fmt_cfg = self.runtime_settings.formatting.copy()
            if fmt_cfg.backend != "builtin":
                self._ensure_formatter_discovered()
            var edits = List[LspTextEdit]()
            if case .some(nb_uri) = self.cell_to_notebook.find(rp.uri):
                if case .some(ref nb) = self.notebooks.find(nb_uri):
                    var cidx = nb.find_cell_index(rp.uri)
                    if cidx >= 0 and nb.cells[cidx].is_mojo_code:
                        var ctxt = nb.cells[cidx].text
                        edits = compute_range_formatting(
                            ctxt,
                            FileLineIndex(ctxt),
                            rp.range,
                            rp.options,
                            self._formatter_path,
                            self._formatter_kind,
                            line_length=fmt_cfg.line_length,
                            cancel=tok,
                            tree_opt=None,
                            quote_style=fmt_cfg.quote_style,
                            magic_trailing_comma=fmt_cfg.magic_trailing_comma,
                            backend=fmt_cfg.backend,
                        )
            elif case .some(doc_uri) = self._resolve_doc_uri(rp.uri):
                var struct_tree_opt: Optional[GreenTree] = None
                if fmt_cfg.backend == "builtin" or fmt_cfg.backend == "auto":
                    struct_tree_opt = Optional(
                        self.docs[doc_uri].get_or_build_structured_tree()
                    )
                ref doc = self.docs[doc_uri]
                edits = compute_range_formatting(
                    doc.text_arc.get(),
                    doc.line_index,
                    rp.range,
                    rp.options,
                    self._formatter_path,
                    self._formatter_kind,
                    line_length=fmt_cfg.line_length,
                    cancel=tok,
                    tree_opt=struct_tree_opt,
                    quote_style=fmt_cfg.quote_style,
                    magic_trailing_comma=fmt_cfg.magic_trailing_comma,
                    backend=fmt_cfg.backend,
                )
            if tok.is_cancelled():
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_REQUEST_CANCELLED,
                        String("request cancelled"),
                    )
                )
                return
            outgoing.append(
                encode_response_result(msg.id, encode_text_edits(edits))
            )
            return

        if msg.method == "textDocument/onTypeFormatting":
            if (
                not self.runtime_settings.formatting.enabled
                or not self.runtime_settings.formatting.on_type
            ):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var op_opt: Optional[DocumentOnTypeFormattingParams] = None
            if case .some(p) = msg.params():
                op_opt = decode_document_on_type_formatting_params(p)
            if not op_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid onTypeFormatting params"),
                    )
                )
                return
            var op = op_opt.value().copy()
            if is_mojoc_uri(op.uri):
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            if case .some(p) = msg.params():
                self._apply_formatting_option_defaults(p, op.options)
            var edits = List[LspTextEdit]()
            if case .some(nb_uri) = self.cell_to_notebook.find(op.uri):
                if case .some(ref nb) = self.notebooks.find(nb_uri):
                    var cidx = nb.find_cell_index(op.uri)
                    if cidx >= 0 and nb.cells[cidx].is_mojo_code:
                        var ctxt = nb.cells[cidx].text
                        edits = compute_on_type_formatting(
                            ctxt,
                            FileLineIndex(ctxt),
                            op.position,
                            op.ch,
                            op.options,
                            ml_spans_opt=None,
                        )
            elif case .some(doc_uri) = self._resolve_doc_uri(op.uri):
                var ml_spans = self.docs[doc_uri].get_or_build_ml_spans()
                ref doc = self.docs[doc_uri]
                edits = compute_on_type_formatting(
                    doc.text_arc.get(),
                    doc.line_index,
                    op.position,
                    op.ch,
                    op.options,
                    ml_spans_opt=Optional(ml_spans),
                    tree_opt=Optional(doc.tree.copy()),
                )
            outgoing.append(
                encode_response_result(msg.id, encode_text_edits(edits))
            )
            return

        if msg.method == "textDocument/linkedEditingRange":
            var td: Optional[Tuple[String, LspPosition]] = None
            if case .some(p) = msg.params():
                td = decode_text_doc_position(p)
            if not td:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var p = td.value().copy()
            if is_mojoc_uri(p[0]):
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp_opt = self._translate_req_pos(p[0], p[1])
            if not tp_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var tp = tp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(tp[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc_uri = resolved_opt.value()
            var cell_uri = tp[2]
            var ml_spans = self.docs[doc_uri].get_or_build_ml_spans()
            ref doc = self.docs[doc_uri]
            var res_opt = compute_linked_editing_ranges(
                doc.text_arc.get(),
                doc.line_index,
                tp[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                ml_spans_opt=Optional(ml_spans),
            )
            if case .some(res) = res_opt:
                if cell_uri.byte_length() > 0:
                    var mapped = List[LspRange]()
                    for ri in range(len(res.ranges)):
                        if case .some(mr) = self._translate_out_range(
                            cell_uri, res.ranges[ri]
                        ):
                            mapped.append(mr)
                    if len(mapped) == 0:
                        outgoing.append(
                            encode_response_result(msg.id, String("null"))
                        )
                    else:
                        outgoing.append(
                            encode_response_result(
                                msg.id,
                                encode_linked_editing_ranges(
                                    Optional(
                                        LspLinkedEditingRanges(
                                            mapped, res.word_pattern
                                        )
                                    )
                                ),
                            )
                        )
                else:
                    outgoing.append(
                        encode_response_result(
                            msg.id,
                            encode_linked_editing_ranges(Optional(res.copy())),
                        )
                    )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "$/sync":
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wait_all_idle(tok)
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("request cancelled"),
                        )
                    )
                    return
                self._drain_async_diag_results()
            outgoing.append(encode_response_result(msg.id, String("null")))
            return

        outgoing.append(
            encode_response_error(
                msg.id,
                ERR_METHOD_NOT_FOUND,
                String("method not found: ", msg.method),
            )
        )

    def handle_message(mut self, payload: String) -> List[String]:
        """Dispatch one JSON-RPC 2.0 frame behind a strict raise boundary."""
        var outgoing = List[String]()
        var msg = decode_jsonrpc_message(payload)
        if (
            msg.kind == RpcMessageKind.parse_error
            or msg.kind == RpcMessageKind.invalid_request
        ):
            var emsg = (
                msg.error_message if msg.error_message.byte_length()
                > 0 else String("invalid JSON-RPC message")
            )
            _log_stderr("error", String("<decode>"), String("-"), emsg)
            var code = (
                ERR_PARSE_ERROR if msg.kind
                == RpcMessageKind.parse_error else ERR_INVALID_REQUEST
            )
            outgoing.append(encode_response_error(msg.id, code, emsg))
            return outgoing^

        if msg.kind == RpcMessageKind.response:
            return outgoing^

        if msg.kind == RpcMessageKind.notification:
            try:
                self._dispatch_notification(msg, outgoing)
            except err:
                _log_stderr("error", msg.method, String("-"), String(err))
            return outgoing^

        var id_key = msg.id.to_key()
        if self.log_level >= LOG_LEVEL_DEBUG:
            self._log(
                "debug",
                msg.method,
                id_key,
                String("prio=", classify_method_priority(msg.method)),
            )
        var uri = String("")
        var uri_opt: Optional[String] = None
        if case .some(p) = msg.params():
            uri_opt = decode_text_doc_uri(p)
        if case .some(u) = uri_opt:
            uri = u
        var reg = self.scheduler.begin_request(id_key, uri, msg.method)
        var tok = reg[0].copy()
        var pre_cancel = reg[1]
        if pre_cancel != CANCEL_NONE or (
            msg.method != "shutdown"
            and self._exit_signal.ptr()[].load[ordering=Ordering.acquire]()
            != UInt64(0)
        ):
            var ccode = (
                cancel_error_code(pre_cancel) if pre_cancel
                != CANCEL_NONE else ERR_REQUEST_CANCELLED
            )
            outgoing.append(
                encode_response_error(
                    msg.id,
                    ccode,
                    String("request cancelled"),
                )
            )
            _ = self.scheduler.finish_request(id_key)
            return outgoing^

        try:
            self._dispatch_request_inner(msg, tok, outgoing)
            var post_kind = self.scheduler.pending_cancel_kind(id_key)
            if post_kind != CANCEL_NONE or tok.is_request_cancelled():
                outgoing.clear()
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        cancel_error_code(post_kind),
                        String("request cancelled"),
                    )
                )
        except err:
            var emsg = String(err)
            _log_stderr("error", msg.method, id_key, emsg)
            var ckind = self.scheduler.pending_cancel_kind(id_key)
            if ckind != CANCEL_NONE or tok.is_request_cancelled():
                outgoing.clear()
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        cancel_error_code(ckind),
                        String("request cancelled"),
                    )
                )
            else:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INTERNAL_ERROR,
                        String("internal error: ", emsg),
                    )
                )
        self.rctx.set_cancel_token(CancelToken.none())
        _ = self.scheduler.finish_request(id_key)
        return outgoing^

    def run_stdio(mut self, record_path: String = "") raises -> Int:
        """Run the non-blocking `perno` `AsyncPipe` stdio JSON-RPC event loop.

        Reads frames on the `perno` reader fiber, executes `$/cancelRequest`
        out-of-band (immediately firing `StopSource` + waking blocked waits),
        and runs all other handlers sequentially on a persistent OS dispatch
        thread (`_LspDispatchWorker`) so long requests never block cancellation.
        """
        var recorder = _TranscriptRecorder(record_path)
        var diag_worker = _AsyncDiagWorker(
            self.include_roots,
            self.disable_prebuilt_packages,
            self.base_image,
            unused_warnings=self.runtime_settings.diagnostics.unused_warnings,
            deprecated_warnings=self.runtime_settings.diagnostics.deprecated_warnings,
            modern_caps=self.modern_caps,
            diag_tag_support=self.client_caps.diag_tag_support,
            log_level=self.log_level,
            work_done_progress=self._ws_progress_enabled(),
            initial_server_req_id=self._next_server_req_id_val,
        )
        diag_worker.start()
        var worker_ptr = Pointer(to=diag_worker).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._diag_worker_ptr = Optional(worker_ptr)
        var srv_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var disp_worker = _LspDispatchWorker(srv_ptr, worker_ptr)
        try:
            disp_worker.start()
        except err:
            self._diag_worker_ptr = None
            diag_worker.stop_and_join()
            recorder.close()
            raise err
        var disp_ptr = Pointer(to=disp_worker).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var cfg = RuntimeConfig(
            num_p_shards=1,
            num_e_workers=0,
            proactor_config=ProactorConfig(allow_epoll_fallback=True),
        )
        var rec_ptr = Pointer(to=recorder).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _stdio_loop(
            mut io: FiberIo[DefaultProactor],
        ) raises {
            imm srv_ptr, imm rec_ptr, imm worker_ptr, imm disp_ptr
        } -> Int:
            var reader, _writer = open_async_stdio()
            while True:
                var res = reader.read_message(io)
                if res.status == TransportStatus.eof:
                    break
                if res.status == TransportStatus.error:
                    _log_stderr(
                        "error",
                        String("transport"),
                        String("-"),
                        res.error_message,
                    )
                    var err_reply = encode_response_error(
                        JsonRpcId.none(), ERR_PARSE_ERROR, res.error_message
                    )
                    worker_ptr[].write_frame_stdout(err_reply)
                    continue
                rec_ptr[].record_payload(res.payload)
                if '"$/cancelRequest"' in res.payload:
                    var cmsg = decode_jsonrpc_message(res.payload)
                    if (
                        cmsg.kind == RpcMessageKind.notification
                        and cmsg.method == "$/cancelRequest"
                    ):
                        srv_ptr[]._handle_cancel(cmsg)
                        continue
                if '"exit"' in res.payload:
                    var emsg = decode_jsonrpc_message(res.payload)
                    if (
                        emsg.kind == RpcMessageKind.notification
                        and emsg.method == "exit"
                    ):
                        var graceful = disp_ptr[].enqueue_exit(
                            res.payload.copy()
                        )
                        if not graceful:
                            srv_ptr[]._exit_signal[].store[
                                ordering=Ordering.release
                            ](UInt64(1))
                            _ = srv_ptr[].scheduler.cancel_all(CANCEL_REQUESTED)
                            worker_ptr[].cancel_active()
                        break
                disp_ptr[].enqueue(res.payload.copy())
            return 0

        try:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](srv_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](rec_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](worker_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](disp_ptr.unsafe_bitcast[NoneType]())
            _ = perno_run(_stdio_loop, config=cfg)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](srv_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](rec_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](worker_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](disp_ptr.unsafe_bitcast[NoneType]())
        except err:
            disp_worker.stop_and_join()
            self._diag_worker_ptr = None
            diag_worker.stop_and_join()
            self._next_server_req_id_val = (
                diag_worker.current_next_server_req_id()
            )
            recorder.close()
            raise err
        disp_worker.drain_and_join()
        if not self.exit_requested:
            if not self.shutdown_requested:
                _log_stderr(
                    "error",
                    String("transport"),
                    String("-"),
                    String("Transport error: unexpected EOF before shutdown"),
                )
            self.exit_code = 0 if self.shutdown_requested else 1
        self._diag_worker_ptr = None
        diag_worker.stop_and_join()
        self._next_server_req_id_val = diag_worker.current_next_server_req_id()
        recorder.close()
        return self.exit_code

    def run_replay(mut self, replay_path: String) raises -> Int:
        """Deterministically replay a recorded LSP framed transcript file."""
        var raw = _read_file_bytes(replay_path)
        var decoder = LspFrameDecoder()
        decoder.push_bytes(ImmSpan(raw))
        decoder.mark_eof()
        var pipes_opt = Optional[List[String]](None)
        _ = pipes_opt^

        var frames_out = List[String]()
        while not self.exit_requested:
            var popped = decoder.try_pop_frame()
            if not popped:
                break
            var res = popped.value().copy()
            if res.status == TransportStatus.eof:
                self.exit_code = 0 if self.shutdown_requested else 1
                break
            if res.status == TransportStatus.error:
                _log_stderr(
                    "error", String("replay"), String("-"), res.error_message
                )
                frames_out.append(
                    encode_response_error(
                        JsonRpcId.none(), ERR_PARSE_ERROR, res.error_message
                    )
                )
                continue
            var out = self.handle_message(res.payload)
            for i in range(len(out)):
                frames_out.append(out[i])

        for i in range(len(frames_out)):
            var framed = encode_lsp_frame_bytes(frames_out[i].as_bytes())
            var total = len(framed)
            var off = 0
            while off < total:
                var addr = Int(framed.unsafe_ptr()) + off
                var n = posix_write(
                    c_int(1),
                    MutOpaquePointer[MutUnsafeUntrackedOrigin](
                        unsafe_from_address=addr
                    ),
                    total - off,
                )
                if n <= 0:
                    _log_stderr(
                        "error",
                        String("replay"),
                        String("-"),
                        String("stdout write failed during replay"),
                    )
                    return 1
                off += n
        return self.exit_code


def run_lsp_v4_cli() -> Int:
    """Entrypoint helper for `cmd/mo_lsp_cli.mojo`."""
    var raw_args = argv()
    var args = List[String]()
    for i in range(1, len(raw_args)):
        args.append(String(raw_args[i]))

    var parsed = parse_lsp_v4_cli_args(args)
    if not parsed.ok:
        print(parsed.error_message, file=stderr, flush=True)
        return parsed.exit_code
    if parsed.config.show_help:
        print(lsp_v4_usage_text(), end="", flush=True)
        return 0
    if parsed.config.show_version:
        print("mo-lsp", MO_LSP_V4_VERSION, flush=True)
        return 0
    if parsed.config.doctor_mode:
        var dres = run_doctor(
            workspace_dir=parsed.config.doctor_dir,
            json_output=parsed.config.doctor_json,
            server_version=String(MO_LSP_V4_VERSION),
            compat_upstream=parsed.config.compat_upstream,
            extended_caps=parsed.config.extended_capabilities,
            cache_dir=parsed.config.cache_dir,
        )
        print(dres[1], flush=True)
        return dres[0]

    var cfg = parsed.config.copy()
    if cfg.log_level >= LOG_LEVEL_DEBUG:
        _log_stderr(
            "debug",
            String("cli"),
            String("-"),
            String(
                "version=",
                MO_LSP_V4_VERSION,
                " log_level=",
                cfg.log_level,
                " compat_upstream=",
                cfg.compat_upstream,
                " extended_capabilities=",
                cfg.extended_capabilities,
                " disable_prebuilt_packages=",
                cfg.disable_prebuilt_packages,
            ),
            min_level=cfg.log_level,
        )
    var log_level = cfg.log_level
    var replay_path = cfg.replay_path
    var record_path = cfg.record_transcript_path
    try:
        var server = LspServerV4(cfg^)
        if replay_path.byte_length() > 0:
            return server.run_replay(replay_path)
        return server.run_stdio(record_path)
    except err:
        _log_stderr(
            "fatal",
            String("cli"),
            String("-"),
            String(err),
            min_level=log_level,
        )
        return 1
