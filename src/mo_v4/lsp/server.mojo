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
from std.collections import Array, Dict, ImmSpan, List, Optional
from std.ffi import c_int, external_call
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
from std.os.path import dirname, isdir, isfile, join, realpath
from std.sys import CompilationTarget, argv, inlined_assembly, stderr

from mo_v4.base import (
    CancelToken,
    Diagnostic,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    FileLineIndex,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
    fnv1a_64,
    fnv1a_64_extend,
    fnv1a_64_str,
)
from mo_v4.engine import CheckerConfig, CheckerEngine, load_or_build_base_image
from mo_v4.lsp.completion import (
    CompletionCache,
    CompletionHooks,
    CompletionLocalBinding,
    compute_completions_with_ctx_snap,
    resolve_completion_item,
    resolve_completion_item_base_only,
)
from mo_v4.lsp.json import JsonDoc, JsonKind, JsonWriter, bytes_to_lossy_utf8
from mo_v4.lsp.protocol import (
    DecodedRpcMessage,
    ERR_INTERNAL_ERROR,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    ERR_REQUEST_CANCELLED,
    ERR_SERVER_NOT_INITIALIZED,
    JsonRpcId,
    LSP_WATCH_CREATED,
    LSP_WATCH_DELETED,
    LspDiagnostic,
    LspDiagnosticsResult,
    LspFnSigSummary,
    LspMemberSummary,
    LspSemanticSnapshot,
    LspSymbolSummary,
    LspWorkspaceSymbol,
    RpcMessageKind,
    TextDocumentContentChange,
    WorkspaceDocumentDiagnosticReport,
    apply_content_changes,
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
    decode_initialize_roots,
    decode_inlay_hint_params,
    decode_jsonrpc_message,
    decode_range,
    decode_reference_params,
    decode_rename_params,
    decode_semantic_tokens_delta_params,
    decode_semantic_tokens_range_params,
    decode_selection_range_params,
    decode_text_doc_position,
    decode_text_doc_uri,
    decode_watched_file_events,
    decode_workspace_diagnostic_params,
    decode_workspace_symbol_query,
    encode_code_actions,
    encode_completion_item,
    encode_completion_list,
    encode_definition,
    encode_document_diagnostic_full,
    encode_document_diagnostic_unchanged,
    encode_document_highlights,
    encode_document_symbols,
    encode_folding_ranges,
    encode_hover,
    encode_initialize_result,
    encode_inlay_hints,
    encode_prepare_rename,
    encode_publish_diagnostics,
    encode_references,
    encode_response_error,
    encode_response_result,
    encode_selection_ranges,
    encode_semantic_tokens,
    encode_semantic_tokens_delta,
    encode_signature_help,
    encode_virtual_document,
    encode_workspace_diagnostic_report,
    encode_workspace_edit,
    encode_workspace_symbols,
    fs_path_to_uri,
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
    build_mention_index_snapshot,
    collect_match_diagnostics,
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
)
from mo_v4.lsp.syntax_features import (
    SemanticTokensCache,
    build_diagnostics_result,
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
from mo_v4.mojoc_base import (
    FrozenBaseImage,
    find_default_std_mojoc_path,
    posix_getenv,
)
from mo_v4.mojoc_base.mmap import (
    O_CLOEXEC,
    O_CREAT,
    O_RDONLY,
    O_TRUNC,
    O_WRONLY,
    posix_close,
    posix_open,
    posix_read,
    posix_write,
)
from mo_v4.resolve import ResolverContext, list_module_files
from mo_v4.sema_expr import FileSemaTables
from mo_v4.sig import DeclSignature, VariadicKind, print_decl_signature
from mo_v4.syntax import (
    FLAG_HAS_ERROR,
    FLAG_HAS_LEX_ERROR,
    FLAG_UNCLOSED_STR,
    GreenArena,
    GreenHandle,
    GreenTree,
    ItemTree,
    PARSE_FULL,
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


# ---------------------------------------------------------------------------
# Structured stderr logger & transcript POSIX helpers
# ---------------------------------------------------------------------------


def _log_stderr(
    level: StaticString, method: String, req_id: String, detail: String
):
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
    return external_call["poll", c_int](fds, nfds, timeout_ms)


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
                                )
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
    var o_nl = count_newlines(
        old_bs[Int(old_slot.blk_start_byte) : Int(old_slot.blk_end_byte)]
    )
    var n_nl = count_newlines(
        new_bs[Int(new_slot.blk_start_byte) : Int(new_slot.blk_end_byte)]
    )
    if o_nl != n_nl:
        return False
    var o_sig = _lex_nontrivia_sig(
        old_bs, Int(old_slot.blk_start_byte), Int(old_slot.blk_end_byte)
    )
    if not o_sig[0]:
        return False
    var n_sig = _lex_nontrivia_sig(
        new_bs, Int(new_slot.blk_start_byte), Int(new_slot.blk_end_byte)
    )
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
) -> MutPointer[CheckerEngine, MutUnsafeUntrackedOrigin]:
    var p = alloc(Layout[CheckerEngine](length=1)).unsafe_leak()
    var roots = include_roots.copy()
    var dis = disable_prebuilt_packages
    var img = base_image

    def _mk() {imm roots, imm dis, imm img} -> CheckerEngine:
        var ecfg = CheckerConfig()
        ecfg.include_roots = roots.copy()
        ecfg.disable_prebuilt_packages = dis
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

    def __init__(
        out self,
        uri: String,
        file_path: String,
        include_roots: List[String],
        disable_prebuilt_packages: Bool,
        base_image: Optional[FrozenBaseImage],
    ):
        self.uri = uri
        self.file_path = file_path
        self.include_roots = include_roots.copy()
        self.disable_prebuilt_packages = disable_prebuilt_packages
        self.base_image = base_image
        var ep = _alloc_checker_engine(
            include_roots, disable_prebuilt_packages, base_image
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

    def _clear_sema_tables(mut self):
        if case .some(tp) = self._tables_ptr:
            _free_sema_tables(tp)
        self._tables_ptr = None
        self.tables_slot_offsets.clear()
        self.tables_container_offsets.clear()
        self.last_arena_lineage_id = UInt64(0)

    def __deinit__(deinit self):
        if case .some(tp) = self._tables_ptr:
            _free_sema_tables(tp)
        _free_checker_engine(self.engine_ptr)

    def _reset_engine(mut self):
        # Free `FileSemaTables` BEFORE destroying the `ResolverContext` owning its `DeclId`s.
        self._clear_sema_tables()
        _free_checker_engine(self.engine_ptr)
        var ep = _alloc_checker_engine(
            self.include_roots,
            self.disable_prebuilt_packages,
            self.base_image,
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
            out.append(
                LspDiagnostic(
                    self.file_path,
                    rng,
                    rec.severity,
                    rec.code,
                    rec.message,
                    source=String("mojo"),
                    category=cat,
                )
            )
        return out^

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
        """Phase A for large `didOpen`: Pass 1 (`FileSemaTables`) + visible lines `0..120`.
        """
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
        if self.imports_warm or self.edit_count > 0:
            self._reset_engine()
        else:
            self._clear_sema_tables()
        self._clear_engine_diags()
        if self.working_dir.byte_length() > 0:
            self.engine_ptr[].resolver.set_working_dir(self.working_dir)

        var bounds = _compute_visible_phase_a_boundary(
            tree, text, line_index, visible_lines=120
        )
        var vis_end = bounds[0]
        var phase_a_end_byte = bounds[1]
        var phase_a_end_line = bounds[2]

        var tp = _alloc_prepared_sema_tables(
            self.engine_ptr,
            self.efid,
            self.file_path,
            text,
            tree,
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
                UInt32(0),
                UInt32(0),
                List[LspDiagnostic](),
            )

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
            min_byte=UInt32(0),
            max_byte=vis_end,
        )
        if fres.cancelled or cancel.is_cancelled():
            self._clear_sema_tables()
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
                UInt32(0),
                UInt32(0),
                List[LspDiagnostic](),
            )

        var combined = _collect_syntax_lsp_diags(
            self.file_path, tree, text, line_index
        )
        var order = fres.diags.ordered_deduplicated_indices()
        var sem_diags = self._convert_records(
            fres.diags.records, order, text, line_index
        )
        for i in range(len(sem_diags)):
            _append_diag_if_not_dup_line_msg(combined, sem_diags[i])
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
    ) -> Tuple[Bool, LspDiagnosticsResult]:
        """Phase B for large `didOpen`: complete full check reusing Phase-A `FileSemaTables`.
        """
        if cancel.is_cancelled() or not self._tables_ptr:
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

            var is_refresh_slot = List[Bool](
                length=len(new_snap.slots), fill=False
            )
            var refresh_slots = List[Int]()
            for si in range(len(new_snap.slots)):
                var rci = new_snap.slots[si].root_child_idx
                for j in range(len(changed_root_indices)):
                    if changed_root_indices[j] == rci:
                        is_refresh_slot[si] = True
                        refresh_slots.append(si)
                        break

            # Guard `top_level_fn_sigs` / `top_level_type_infos` keying by `abs_off`:
            # if an earlier edit shifted any refreshed item's own byte offset,
            # rebuild `FileSemaTables` cleanly via the full path below.
            var offsets_match = True
            for ri in range(len(refresh_slots)):
                var si = refresh_slots[ri]
                if (
                    si >= len(self.tables_slot_offsets)
                    or new_snap.slots[si].item_start_byte
                    != self.tables_slot_offsets[si]
                ):
                    offsets_match = False
                    break
            if offsets_match:
                for ci in range(len(refreshed_containers)):
                    var cid = refreshed_containers[ci]
                    var old_off = self.tables_container_offsets.get(cid)
                    var new_off = new_snap.container_offsets.get(cid)
                    if (
                        not old_off
                        or not new_off
                        or old_off.value() != new_off.value()
                    ):
                        offsets_match = False
                        break

            if offsets_match and not self.has_cross_file_diags:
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
                    only_child_indices=Optional(changed_root_indices^),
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
                    self.last_all_diags = merged.copy()
                    self.last_text = text
                    self.last_snapshot = new_snap^
                    self.edit_count += 1
                    return (
                        True,
                        build_diagnostics_result(self.file_path, text, merged),
                    )

        # Full isolated check (fresh CheckerEngine prevents cross-edit/header drift).
        if self.imports_warm or self.edit_count > 0:
            self._reset_engine()
        else:
            self._clear_sema_tables()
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

    def __init__(
        out self,
        include_roots: List[String],
        disable_prebuilt_packages: Bool,
        base_image: Optional[FrozenBaseImage],
        max_sessions: Int = _MAX_FILE_ENGINES,
    ):
        self._sessions = Dict[
            String, MutPointer[_FileDiagSession, MutUnsafeUntrackedOrigin]
        ]()
        self._order = List[String]()
        self._max_sessions = max_sessions if max_sessions > 0 else 1
        self.include_roots = include_roots.copy()
        self.disable_prebuilt_packages = disable_prebuilt_packages
        self.base_image = base_image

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
        self.include_roots.append(root)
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

        def _mk() {
            imm u, imm fp, imm roots, imm dis, imm img
        } -> _FileDiagSession:
            return _FileDiagSession(u, fp, roots, dis, img)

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
    var text: String
    var version: Optional[Int64]
    var generation: UInt64
    var tree: GreenTree
    var item_tree: ItemTree
    var interner: StringInterner
    var line_index: FileLineIndex
    var tree_has_full_diags: Bool
    var force_full: Bool
    var arena_lineage_id: UInt64

    def __init__(
        out self,
        uri: String,
        file_path: String,
        text: String,
        version: Optional[Int64],
        generation: UInt64,
        tree: GreenTree,
        item_tree: ItemTree,
        interner: StringInterner,
        line_index: FileLineIndex,
        tree_has_full_diags: Bool,
        force_full: Bool,
        arena_lineage_id: UInt64 = UInt64(0),
    ):
        self.uri = uri
        self.file_path = file_path
        self.text = text
        self.version = version
        self.generation = generation
        self.tree = tree.copy()
        self.item_tree = item_tree.copy()
        self.interner = interner.copy()
        self.line_index = line_index.copy()
        self.tree_has_full_diags = tree_has_full_diags
        self.force_full = force_full
        self.arena_lineage_id = arena_lineage_id

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.file_path = copy.file_path
        self.text = copy.text
        self.version = copy.version
        self.generation = copy.generation
        self.tree = copy.tree.copy()
        self.item_tree = copy.item_tree.copy()
        self.interner = copy.interner.copy()
        self.line_index = copy.line_index.copy()
        self.tree_has_full_diags = copy.tree_has_full_diags
        self.force_full = copy.force_full
        self.arena_lineage_id = copy.arena_lineage_id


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
    var _uri_gens: Dict[String, UInt64]
    var _uri_done_gen: Dict[String, UInt64]
    var _last_push_digest: Dict[String, UInt64]
    var _ready_results: Dict[String, _DiagReadyResult]
    var _active_uri: String
    var _active_cancel: CancelToken
    var _busy: Bool
    var _stopping: Bool
    var _started: Bool
    var _thread: Thread
    var _sessions: _FileDiagSessionCache

    def __init__(
        out self,
        include_roots: List[String],
        disable_prebuilt_packages: Bool,
        base_image: Optional[FrozenBaseImage],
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
        self._uri_gens = Dict[String, UInt64]()
        self._uri_done_gen = Dict[String, UInt64]()
        self._last_push_digest = Dict[String, UInt64]()
        self._ready_results = Dict[String, _DiagReadyResult]()
        self._active_uri = String("")
        self._active_cancel = CancelToken.new()
        self._busy = False
        self._stopping = False
        self._started = False
        self._thread = Thread()
        self._sessions = _FileDiagSessionCache(
            include_roots, disable_prebuilt_packages, base_image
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

    def add_include_root(mut self, root: String):
        self._mu.lock()
        self._pending_roots.append(root)
        self._invalidate_pending = True
        self._cv_work.signal()
        self._mu.unlock()

    def invalidate_all(mut self):
        self._mu.lock()
        self._invalidate_pending = True
        self._cv_work.signal()
        self._mu.unlock()

    def enqueue(mut self, var job: _DiagJob):
        self._mu.lock()
        self._uri_gens[job.uri] = job.generation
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
                )
        self._closed_uris.append(uri)
        self._cv_work.signal()
        self._cv_done.broadcast()
        self._mu.unlock()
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

    def wait_uri_gen(mut self, uri: String, target_gen: UInt64):
        if target_gen == UInt64(0):
            return
        self._mu.lock()
        while not self._stopping:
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

    def wait_all_idle(mut self):
        self._mu.lock()
        while not self._stopping:
            if len(self._queue) == 0 and not self._busy:
                break
            self._cv_done.wait(self._mu)
        self._mu.unlock()

    def run_loop(mut self):
        while True:
            var job_opt: Optional[_DiagJob] = None
            var cancel = CancelToken.new()
            var closes = List[String]()
            var roots = List[String]()
            var do_inv = False

            self._mu.lock()
            while (
                not self._stopping
                and len(self._queue) == 0
                and len(self._closed_uris) == 0
                and not self._invalidate_pending
            ):
                self._cv_work.wait(self._mu)

            if self._stopping:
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
            if len(self._queue) > 0:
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
                for i in range(len(roots)):
                    self._sessions.add_include_root(roots[i])
                self._sessions.clear_all()

            if case .some(job) = job_opt:
                var sess_p = self._sessions.get_or_create(
                    job.uri, job.file_path
                )
                var prev_snap_gen = sess_p[].sem_snapshot_gen
                var rev = UInt64(job.version.or_else(Int64(0)))
                var use_two_phase = (
                    job.force_full
                    and job.tree_has_full_diags
                    and len(job.line_index.line_starts) > 2000
                )
                var ran_ok = False
                var diag_res = build_diagnostics_result(
                    job.file_path, job.text, List[LspDiagnostic]()
                )

                if use_two_phase:
                    var pa = sess_p[].compute_diagnostics_phase_a(
                        job.tree,
                        job.item_tree,
                        job.interner,
                        job.text,
                        job.line_index,
                        rev,
                        cancel,
                    )
                    if pa[0]:
                        var vis_res = pa[1].copy()
                        var vis_payload = String("")
                        self._stdout_mu.lock()
                        self._mu.lock()
                        var cur_gen_a = UInt64(0)
                        if case .some(g) = self._uri_gens.find(job.uri):
                            cur_gen_a = g
                        var still_live = (
                            not self._stopping and cur_gen_a == job.generation
                        )
                        if still_live:
                            # Publish Phase-A visible-range diagnostics immediately,
                            # keeping `_uri_done_gen < job.generation` until Phase B completes.
                            self._last_push_digest[
                                job.uri
                            ] = vis_res.diag_digest
                            vis_payload = encode_publish_diagnostics(
                                job.uri, vis_res.diagnostics, job.version
                            )
                        self._mu.unlock()
                        if vis_payload.byte_length() > 0:
                            _ = _write_all_fd1(vis_payload)
                        self._stdout_mu.unlock()

                        if still_live and not cancel.is_cancelled():
                            var pb = sess_p[].compute_diagnostics_phase_b(
                                job.tree,
                                job.item_tree,
                                job.interner,
                                job.text,
                                job.line_index,
                                rev,
                                job.arena_lineage_id,
                                pa[2],
                                pa[3],
                                pa[4],
                                cancel,
                            )
                            ran_ok = pb[0]
                            diag_res = pb[1].copy()
                else:
                    var computed = sess_p[].compute_diagnostics(
                        job.tree,
                        job.item_tree,
                        job.interner,
                        job.text,
                        job.line_index,
                        rev,
                        job.tree_has_full_diags,
                        job.force_full,
                        cancel,
                        arena_lineage_id=job.arena_lineage_id,
                    )
                    ran_ok = computed[0]
                    diag_res = computed[1].copy()

                if ran_ok:
                    var pub_payload = String("")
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
                        if not had_prev or prev_d != diag_res.diag_digest:
                            self._last_push_digest[
                                job.uri
                            ] = diag_res.diag_digest
                            pub_payload = encode_publish_diagnostics(
                                job.uri, diag_res.diagnostics, job.version
                            )
                        self._uri_done_gen[job.uri] = job.generation
                    self._busy = False
                    self._active_uri = String("")
                    self._mu.unlock()
                    if pub_payload.byte_length() > 0:
                        _ = _write_all_fd1(pub_payload)
                    self._stdout_mu.unlock()
                    self._mu.lock()
                    self._cv_done.broadcast()
                    self._mu.unlock()
                else:
                    self._mu.lock()
                    self._busy = False
                    self._active_uri = String("")
                    self._cv_done.broadcast()
                    self._mu.unlock()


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
    var show_help: Bool
    var show_version: Bool

    def __init__(out self):
        self.include_roots = List[String]()
        self.cache_dir = String("")
        self.record_transcript_path = String("")
        self.replay_path = String("")
        self.disable_prebuilt_packages = False
        self.extended_capabilities = False
        self.show_help = False
        self.show_version = False

    def __init__(out self, *, copy: Self):
        self.include_roots = copy.include_roots.copy()
        self.cache_dir = copy.cache_dir
        self.record_transcript_path = copy.record_transcript_path
        self.replay_path = copy.replay_path
        self.disable_prebuilt_packages = copy.disable_prebuilt_packages
        self.extended_capabilities = copy.extended_capabilities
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
        "Usage: mo-lsp [options]\n\nOptions:\n  -I <dir>                     "
        " Add module search root (repeatable)\n  --cache-dir <dir>            "
        " Override BaseImage mmap cache directory\n  --record-transcript <path>"
        "    Record framed stdio requests for replay\n  --replay <path>        "
        "       Replay recorded transcript deterministically\n "
        " --disable-prebuilt-packages   Disable precompiled .mojoc/.moimg"
        " loading\n  --extended-capabilities       Advertise"
        " typeDefinitionProvider and workspaceSymbolProvider\n  -V, --version  "
        "               Print version and exit\n  -h, --help                   "
        " Show this help message and exit\n"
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
        elif arg == "--disable-prebuilt-packages":
            cfg.disable_prebuilt_packages = True
            i += 1
        elif arg == "--extended-capabilities":
            cfg.extended_capabilities = True
            i += 1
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


struct OpenDocV4(Copyable, Movable):
    var uri: String
    var file_path: String
    var module_name: String
    var file_id: FileId
    var text: String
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

    def __init__(
        out self,
        uri: String,
        file_path: String,
        file_id: FileId,
        text: String,
        version: Optional[Int64],
        skip_init_match_diags: Bool = False,
        module_name: String = "",
    ):
        self.uri = uri
        self.file_path = file_path
        self.module_name = module_name.copy()
        self.file_id = file_id
        self.text = text
        self.version = version
        self.tree = parse_source(text, PARSE_FULL)
        var interner = StringInterner()
        self.item_tree = extract_item_tree_from_tree(
            file_id, self.tree, interner
        )
        self.interner = interner^
        self.line_index = FileLineIndex(text)
        var init_diags = _collect_syntax_lsp_diags(
            file_path, self.tree, text, self.line_index
        )
        if not skip_init_match_diags:
            var mdiags = collect_match_diagnostics(
                file_path,
                text,
                self.line_index,
                self.tree,
                self.item_tree,
                self.interner,
            )
            for mi in range(len(mdiags)):
                init_diags.append(mdiags[mi].copy())
        _sort_and_dedup_diags(init_diags)
        self.last_diag_result = build_diagnostics_result(
            file_path, text, init_diags
        )
        self.last_push_digest = UInt64(0)
        self.has_published = False
        self.base_arena_nodes = self.tree.arena[].node_count()
        self.diag_gen = UInt64(0)
        self.tree_has_full_diags = True
        self.arena_lineage_id = UInt64(1)
        self.sem_snapshot = LspSemanticSnapshot()
        self.cached_extra_locals = List[CompletionLocalBinding]()

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.file_path = copy.file_path
        self.module_name = copy.module_name.copy()
        self.file_id = copy.file_id
        self.text = copy.text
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

    def refresh_text(mut self, new_text: String, version: Optional[Int64]):
        self.text = new_text
        self.version = version
        self.tree = parse_source(new_text, PARSE_FULL)
        var interner = StringInterner()
        self.item_tree = extract_item_tree_from_tree(
            self.file_id, self.tree, interner
        )
        self.interner = interner^
        self.line_index = FileLineIndex(new_text)
        self.base_arena_nodes = self.tree.arena[].node_count()
        self.tree_has_full_diags = True
        self.arena_lineage_id += UInt64(1)
        var sdiags = collect_syntax_diagnostics(
            self.file_path, self.tree, new_text, self.line_index
        )
        self.last_diag_result = build_diagnostics_result(
            self.file_path, new_text, sdiags
        )

    def refresh_text_tracked(
        mut self,
        new_text: String,
        version: Optional[Int64],
        single_ranged: Bool,
        edit_start: Int,
        edit_end: Int,
        replacement: String,
    ) -> Bool:
        var old_text = self.text
        var old_tree = self.tree.copy()
        var arena_cap = self.base_arena_nodes * 2 + 4096
        var used_incremental = False
        var did_fb = True
        if single_ranged and self.tree.arena[].node_count() <= arena_cap:
            # Keep `reparse_edit` rather than `reparse_edit_in_place` because:
            # 1. `GreenTree.copy()` shares `ArcPointer[GreenArena]` with `_AsyncDiagWorker`.
            # 2. `InPlaceIncrementalResult` discards spliced `SyntaxDiagnostic`s.
            var inc = reparse_edit(
                self.tree, old_text, edit_start, edit_end, replacement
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
            self.tree = parse_source(new_text, PARSE_FULL)
            self.base_arena_nodes = self.tree.arena[].node_count()
            self.tree_has_full_diags = True
            self.arena_lineage_id += UInt64(1)
        self.text = new_text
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
        if not (
            single_ranged
            and _try_update_line_index_single_line(
                self.line_index,
                old_text,
                new_text,
                edit_start,
                edit_end,
                replacement,
            )
        ):
            self.line_index = FileLineIndex(new_text)
        return patched_items


# ---------------------------------------------------------------------------
# `LspServerV4`
# ---------------------------------------------------------------------------


def _posix_setenv(name: String, value: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var k = name
        var v = value
        var kc = k.as_c_string_span()
        var vc = v.as_c_string_span()
        var rc = external_call["setenv", c_int](kc, vc, c_int(1))
        if rc != c_int(0):
            _log_stderr(
                "warn",
                String("startup"),
                String("-"),
                String("setenv failed for ", k, " rc=", rc),
            )


def _posix_unsetenv(name: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var k = name
        var kc = k.as_c_string_span()
        var rc = external_call["unsetenv", c_int](kc)
        if rc != c_int(0):
            _log_stderr(
                "warn",
                String("startup"),
                String("-"),
                String("unsetenv failed for ", k, " rc=", rc),
            )


def _check_conda_prefix_candidate(prefix: String) -> Optional[String]:
    if prefix.byte_length() == 0:
        return None
    var candidate = join(prefix, "lib", "mojo", "std.mojoc")
    if isfile(candidate):
        return Optional(prefix.copy())
    return None


def _resolve_lsp_conda_prefix_fallback() -> Optional[String]:
    """Locate a `<prefix>` containing `lib/mojo/std.mojoc` outside repo CWD."""
    var mod_home = posix_getenv("MODULAR_HOME")
    if mod_home.byte_length() > 0:
        if case .some(p) = _check_conda_prefix_candidate(mod_home):
            return Optional(p.copy())
        var mod_parent = dirname(mod_home)
        if case .some(p) = _check_conda_prefix_candidate(mod_parent):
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
                )

    for i in range(len(exe_candidates)):
        var exe_dir = dirname(exe_candidates[i])
        if exe_dir.byte_length() == 0:
            continue
        var parent1 = dirname(exe_dir)
        if case .some(p) = _check_conda_prefix_candidate(
            join(parent1, ".pixi", "envs", "default")
        ):
            return Optional(p.copy())
        if case .some(p) = _check_conda_prefix_candidate(parent1):
            return Optional(p.copy())
        var parent2 = dirname(parent1)
        if parent2.byte_length() > 0 and parent2 != parent1:
            if case .some(p) = _check_conda_prefix_candidate(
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
    var base_image: Optional[FrozenBaseImage]
    var _sync_sessions: _FileDiagSessionCache
    var _diag_worker_ptr: Optional[
        MutPointer[_AsyncDiagWorker, MutUnsafeUntrackedOrigin]
    ]
    var _next_diag_gen: UInt64
    var sem_cache: SemanticTokensCache
    var comp_cache: CompletionCache
    var include_roots: List[String]
    var last_completion_uri: String
    var docs: Dict[String, OpenDocV4]
    var doc_order: List[String]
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
        var bimg = base_image_override
        if not bimg and not config.disable_prebuilt_packages:
            var prev_conda = posix_getenv("CONDA_PREFIX")
            var restored_conda = False
            if not find_default_std_mojoc_path():
                if case .some(fb_prefix) = _resolve_lsp_conda_prefix_fallback():
                    _posix_setenv(String("CONDA_PREFIX"), fb_prefix)
                    restored_conda = True
            var loaded = load_or_build_base_image(
                cache_dir=config.cache_dir,
                disable_prebuilt=False,
            )
            if restored_conda:
                if prev_conda.byte_length() > 0:
                    _posix_setenv(String("CONDA_PREFIX"), prev_conda)
                else:
                    _posix_unsetenv(String("CONDA_PREFIX"))
            if loaded.image:
                bimg = loaded.image
            elif loaded.error_message.byte_length() > 0:
                _log_stderr(
                    "warn",
                    String("startup"),
                    String("-"),
                    loaded.error_message,
                )
            else:
                _log_stderr(
                    "warn",
                    String("startup"),
                    String("-"),
                    String(
                        "stdlib base image not loaded: std.mojoc not found via "
                        "CONDA_PREFIX, MODULAR_HOME, CWD, or executable path"
                    ),
                )
        self.disable_prebuilt_packages = config.disable_prebuilt_packages
        self.extended_capabilities = config.extended_capabilities
        self.base_image = bimg
        var vfs = VfsStore(OsFileSystem())
        self.include_roots = config.include_roots.copy()
        self.rctx = ResolverContext(
            vfs^,
            bimg,
            config.include_roots.copy(),
            String(""),
            config.disable_prebuilt_packages,
        )
        self._sync_sessions = _FileDiagSessionCache(
            config.include_roots.copy(),
            config.disable_prebuilt_packages,
            bimg,
        )
        self._diag_worker_ptr = None
        self._next_diag_gen = UInt64(0)
        self.sem_cache = SemanticTokensCache()
        self.comp_cache = CompletionCache()
        self.last_completion_uri = String("")
        self.docs = Dict[String, OpenDocV4]()
        self.doc_order = List[String]()
        self.virtual_docs = Dict[String, String]()
        self.virtual_doc_order = List[String]()
        self.initialized = False
        self.shutdown_requested = False
        self.exit_requested = False
        self.exit_code = 1
        self._pending_payload = String("")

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
                        )

    def _alloc_diag_gen(mut self) -> UInt64:
        self._next_diag_gen += UInt64(1)
        return self._next_diag_gen

    def _enqueue_or_run_diagnostics(
        mut self, uri: String, force_full: Bool, mut outgoing: List[String]
    ) raises:
        if uri not in self.docs:
            return
        if case .some(wp) = self._diag_worker_ptr:
            var wp_val = wp
            var gen = self._alloc_diag_gen()
            self.docs[uri].diag_gen = gen
            ref doc = self.docs[uri]
            var job = _DiagJob(
                uri=uri,
                file_path=doc.file_path,
                text=doc.text,
                version=doc.version,
                generation=gen,
                tree=doc.tree,
                item_tree=doc.item_tree,
                interner=doc.interner,
                line_index=doc.line_index,
                tree_has_full_diags=doc.tree_has_full_diags,
                force_full=force_full,
                arena_lineage_id=doc.arena_lineage_id,
            )
            wp_val[].enqueue(job^)
            return
        self._refresh_doc_diagnostics(uri, force_full=force_full)
        self._maybe_push_diagnostics(uri, outgoing)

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
            doc.text,
            doc.line_index,
            rev,
            doc.tree_has_full_diags,
            force_full,
            CancelToken.none(),
            arena_lineage_id=doc.arena_lineage_id,
        )
        if res_pair[0]:
            self.docs[uri].last_diag_result = res_pair[1].copy()
            if sess_p[].last_sem_snapshot.valid:
                self.docs[uri].sem_snapshot = sess_p[].last_sem_snapshot.copy()
                var ex = _snapshot_extra_locals(sess_p[].last_sem_snapshot)
                self.docs[uri].cached_extra_locals = ex^

    def _collect_workspace_file_docs(mut self) -> List[WorkspaceFileDoc]:
        var out = List[WorkspaceFileDoc]()
        var seen_paths = Dict[String, Bool]()
        for i in range(len(self.doc_order)):
            var u = self.doc_order[i]
            if case .some(doc) = self.docs.find(u):
                out.append(WorkspaceFileDoc(u, doc.file_path, doc.text, True))
                seen_paths[doc.file_path] = True
        var limit = 256
        for ri in range(len(self.include_roots)):
            if len(out) >= limit:
                break
            var discovered = list_module_files(
                self.rctx, self.include_roots[ri]
            )
            for fi in range(len(discovered)):
                if len(out) >= limit:
                    break
                var fp = discovered[fi]
                if fp in seen_paths:
                    continue
                seen_paths[fp] = True
                var fid = self.rctx.state.vfs.file_id_for_path(fp)
                if case .some(ft) = self.rctx.state.vfs.read(fid):
                    var txt = ft.get().text()
                    out.append(
                        WorkspaceFileDoc(fs_path_to_uri(fp), fp, txt, False)
                    )
        return out^

    def _completion_hooks(self, doc: OpenDocV4) -> CompletionHooks:
        var hooks = CompletionHooks()
        for i in range(len(self.include_roots)):
            hooks.include_roots.append(self.include_roots[i].copy())
        if doc.sem_snapshot.valid:
            hooks.local_types = doc.cached_extra_locals.copy()
        return hooks^

    def _decode_client_diagnostics(
        self, doc: JsonDoc, params_node: Int, fallback_path: String
    ) -> List[LspDiagnostic]:
        var out = List[LspDiagnostic]()
        var ctx_opt = doc.obj_get_object(params_node, "context")
        if not ctx_opt:
            return out^
        var arr_opt = doc.obj_get_array(ctx_opt.value(), "diagnostics")
        if not arr_opt:
            return out^
        var arr = arr_opt.value()
        for i in range(doc.arr_len(arr)):
            var item = doc.arr_get(arr, i)
            if doc.kind_of(item) != JsonKind.object:
                continue
            var rnode = doc.obj_get(item, "range")
            var msg_opt = doc.obj_get_string(item, "message")
            if not rnode or not msg_opt:
                continue
            var rng_opt = decode_range(doc, rnode.value())
            if not rng_opt:
                continue
            var sev_i = doc.obj_get_int(item, "severity").or_else(Int64(1))
            var sev = Severity.ERROR if sev_i == 1 else (
                Severity.WARNING if sev_i == 2 else Severity.NOTE
            )
            var code = doc.obj_get_string(item, "code").or_else(String(""))
            var source = doc.obj_get_string(item, "source").or_else(
                String("mojo")
            )
            var category = doc.obj_get_string(item, "category").or_else(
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
            outgoing.append(
                encode_publish_diagnostics(
                    uri,
                    self.docs[uri].last_diag_result.diagnostics,
                    self.docs[uri].version,
                )
            )
        except err:
            _log_stderr(
                "error", String("publishDiagnostics"), String("-"), String(err)
            )

    def _handle_did_open(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt = decode_did_open_params(msg.doc, msg.params_node)
        if not params_opt:
            _log_stderr(
                "warn",
                msg.method,
                String("-"),
                String("invalid didOpen params"),
            )
            return
        var p = params_opt.value().copy()
        var path = self._uri_to_path(p.uri)
        var fid = self.rctx.open_overlay(path, p.text)
        var mod_name = compute_lsp_module_name(path, self.include_roots)
        var doc = OpenDocV4(
            p.uri,
            path,
            fid,
            p.text,
            p.version,
            skip_init_match_diags=Bool(self._diag_worker_ptr),
            module_name=mod_name,
        )
        if p.uri not in self.docs:
            self.doc_order.append(p.uri)
        self.docs[p.uri] = doc^
        self.comp_cache.clear_imported_members()
        _ = self.scheduler.publish_snapshot(
            p.uri, fid, p.version.or_else(Int64(0)), p.text
        )
        self._enqueue_or_run_diagnostics(
            p.uri, force_full=True, outgoing=outgoing
        )

    def _handle_did_change(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt = decode_did_change_params(msg.doc, msg.params_node)
        if not params_opt:
            _log_stderr(
                "warn",
                msg.method,
                String("-"),
                String("invalid didChange params"),
            )
            return
        var p = params_opt.value().copy()
        var resolved_opt = self._resolve_doc_uri(p.uri)
        if not resolved_opt:
            return
        var doc_uri = resolved_opt.value()
        var tracked = _apply_content_changes_tracked(
            self.docs[doc_uri].text, self.docs[doc_uri].line_index, p.changes
        )
        var updated = tracked[0]
        var ver_i64 = p.version.or_else(Int64(0))
        var body_only = self.docs[doc_uri].refresh_text_tracked(
            updated, p.version, tracked[1], tracked[2], tracked[3], tracked[4]
        )
        var fid = self.docs[doc_uri].file_id
        _ = self.rctx.update_overlay(fid, updated)
        if body_only:
            self.comp_cache.invalidate_imported_for_file(fid)
        else:
            self.comp_cache.clear_imported_members()
        _ = self.scheduler.publish_snapshot(doc_uri, fid, ver_i64, updated)
        self._enqueue_or_run_diagnostics(
            doc_uri, force_full=False, outgoing=outgoing
        )
        if self._diag_worker_ptr:
            _ = self.scheduler.schedule_diag_debounce(doc_uri, ver_i64)

    def _handle_did_save(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt = decode_did_save_params(msg.doc, msg.params_node)
        if not params_opt:
            return
        var p = params_opt.value().copy()
        var resolved_opt = self._resolve_doc_uri(p.uri)
        if not resolved_opt:
            return
        var doc_uri = resolved_opt.value()
        var has_text = False
        if case .some(txt) = p.text:
            has_text = True
            var ver = self.docs[doc_uri].version
            _ = self.docs[doc_uri].refresh_text_tracked(
                txt, ver, False, 0, 0, String("")
            )
            var fid = self.docs[doc_uri].file_id
            _ = self.rctx.update_overlay(fid, txt)
            _ = self.scheduler.publish_snapshot(
                doc_uri, fid, ver.or_else(Int64(0)), txt
            )
            self.comp_cache.clear_imported_members()
        self._enqueue_or_run_diagnostics(
            doc_uri, force_full=has_text, outgoing=outgoing
        )

    def _handle_did_close(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var uri_opt = decode_did_close_uri(msg.doc, msg.params_node)
        if not uri_opt:
            return
        var raw_uri = uri_opt.value()
        var uri = raw_uri
        if case .some(resolved) = self._resolve_doc_uri(raw_uri):
            uri = resolved
        var closed_fid = Optional[FileId](None)
        if uri in self.docs:
            var cfid = self.docs[uri].file_id
            closed_fid = Optional(cfid)
            _ = self.docs.pop(uri)
            self.rctx.state.vfs.close_overlay(cfid)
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

    def _handle_watched_files(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var events = decode_watched_file_events(msg.doc, msg.params_node)
        if len(events) == 0:
            return
        var any_structural = False
        for i in range(len(events)):
            if (
                events[i].change_type == LSP_WATCH_CREATED
                or events[i].change_type == LSP_WATCH_DELETED
            ):
                any_structural = True
                break
        if any_structural:
            self.comp_cache.clear_imported_members()
        self._sync_sessions.clear_all()
        if case .some(wp) = self._diag_worker_ptr:
            wp[].invalidate_all()
        for i in range(len(events)):
            var ev = events[i].copy()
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
                    var wpath = self._uri_to_path(ev.uri)
                    if case .some(wfid) = self.rctx.state.vfs.lookup_file_id(
                        wpath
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
                    var wpath = self._uri_to_path(ev.uri)
                    if case .some(wfid) = self.rctx.state.vfs.lookup_file_id(
                        wpath
                    ):
                        if not any_structural:
                            self.comp_cache.invalidate_imported_for_file(wfid)
                        _ = self.rctx.state.vfs.reload_from_disk(wfid)

    def _handle_cancel(mut self, msg: DecodedRpcMessage):
        var cid = decode_cancel_id(msg.doc, msg.params_node)
        var key = cid.to_key()
        if key.byte_length() > 0:
            _ = self.scheduler.submit_cancel(key, CANCEL_REQUESTED)

    def _dispatch_notification(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        if msg.method == "initialized":
            self.initialized = True
        elif msg.method == "exit":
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
        elif (
            msg.method == "notebookDocument/didOpen"
            or msg.method == "notebookDocument/didChange"
            or msg.method == "notebookDocument/didSave"
            or msg.method == "notebookDocument/didClose"
        ):
            # Acknowledged cleanly without error spam; full notebook cell translation is deferred.
            return
        elif msg.method == "workspace/didChangeWatchedFiles":
            self._handle_watched_files(msg, outgoing)
        elif msg.method == "workspace/didChangeConfiguration":
            # Decode settings node; unrecognized/empty keys are ignored without wiping caches.
            _ = decode_did_change_configuration(msg.doc, msg.params_node)

    def _dispatch_request_inner(
        mut self,
        msg: DecodedRpcMessage,
        tok: CancelToken,
        mut outgoing: List[String],
    ) raises:
        if msg.method == "initialize":
            var roots = decode_initialize_roots(msg.doc, msg.params_node)
            for i in range(len(roots)):
                if isdir(roots[i]):
                    self.rctx.add_include_root(roots[i])
                    self._sync_sessions.add_include_root(roots[i])
                    if case .some(wp) = self._diag_worker_ptr:
                        wp[].add_include_root(roots[i])
                    self.include_roots.append(roots[i].copy())
                    self.comp_cache.clear_imported_members()
            for di in range(len(self.doc_order)):
                var u = self.doc_order[di]
                if u in self.docs:
                    self.docs[u].module_name = compute_lsp_module_name(
                        self.docs[u].file_path, self.include_roots
                    )
            self.initialized = True
            outgoing.append(
                encode_response_result(
                    msg.id,
                    encode_initialize_result(
                        "mojo-lsp-server",
                        String(MO_LSP_V4_VERSION),
                        include_extended_caps=self.extended_capabilities,
                    ),
                )
            )
            return

        if msg.method == "shutdown":
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wait_all_idle()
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
            var td = decode_text_doc_position(msg.doc, msg.params_node)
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
            var huri_opt = self._resolve_doc_uri(p[0])
            var hpos = p[1]
            if not huri_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var huri = huri_opt.value()
            ref doc = self.docs[huri]
            var hov = compute_hover_l1_snap(
                huri,
                doc.file_path,
                doc.tree,
                doc.item_tree,
                doc.interner,
                doc.text,
                doc.line_index,
                hpos,
                self.base_image,
                self.rctx,
                doc.sem_snapshot,
                doc.module_name,
            )
            if case .some(h) = hov:
                outgoing.append(encode_response_result(msg.id, encode_hover(h)))
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/definition":
            var td = decode_text_doc_position(msg.doc, msg.params_node)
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
            var duri_opt = self._resolve_doc_uri(p[0])
            var dpos = p[1]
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
                doc.text,
                doc.line_index,
                dpos,
                self.base_image,
                self.rctx,
                doc.sem_snapshot,
                doc.module_name,
            )
            if case .some(dt) = def_opt:
                if dt.is_mojoc:
                    if case .some(vuri) = dt.virtual_uri:
                        if case .some(stub) = dt.synthesized_stub:
                            self._store_virtual_doc(vuri, stub)
                outgoing.append(
                    encode_response_result(msg.id, encode_definition(dt))
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/typeDefinition":
            var td = decode_text_doc_position(msg.doc, msg.params_node)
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
            var duri_opt = self._resolve_doc_uri(p[0])
            var dpos = p[1]
            if not duri_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var duri = duri_opt.value()
            var ws_files = self._collect_workspace_file_docs()
            ref doc = self.docs[duri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var extra_locals = doc.cached_extra_locals.copy()
            var def_opt = compute_type_definition_with_ctx(
                doc.text,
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
                if dt.is_mojoc:
                    if case .some(vuri) = dt.virtual_uri:
                        if case .some(stub) = dt.synthesized_stub:
                            self._store_virtual_doc(vuri, stub)
                outgoing.append(
                    encode_response_result(msg.id, encode_definition(dt))
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/implementation":
            var td = decode_text_doc_position(msg.doc, msg.params_node)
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
            var duri_opt = self._resolve_doc_uri(p[0])
            var dpos = p[1]
            if not duri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var duri = duri_opt.value()
            var ws_files = self._collect_workspace_file_docs()
            ref doc = self.docs[duri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var impls = compute_implementation_with_ctx(
                doc.text,
                doc.line_index,
                dpos,
                ws_files,
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                snap_opt,
            )
            var w = JsonWriter(capacity=len(impls) * 160 + 8)
            w.write_raw_lit("[")
            for ii in range(len(impls)):
                if ii > 0:
                    w.write_raw_lit(",")
                if impls[ii].is_mojoc:
                    if case .some(vuri) = impls[ii].virtual_uri:
                        if case .some(stub) = impls[ii].synthesized_stub:
                            self._store_virtual_doc(vuri, stub)
                w.write_raw(encode_definition(impls[ii]))
            w.write_raw_lit("]")
            outgoing.append(encode_response_result(msg.id, w^.take()))
            return

        if msg.method == "mo-lsp/virtualDocument":
            var uri_opt = decode_text_doc_uri(msg.doc, msg.params_node)
            if not uri_opt:
                uri_opt = msg.doc.obj_get_string(msg.params_node, "uri")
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
            var uri_opt = decode_text_doc_uri(msg.doc, msg.params_node)
            if not uri_opt:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_PARAMS,
                        String("invalid documentSymbol params"),
                    )
                )
                return
            var resolved_opt = self._resolve_doc_uri(uri_opt.value())
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var uri = resolved_opt.value()
            ref doc = self.docs[uri]
            var syms = compute_document_symbols(
                doc.tree, doc.item_tree, doc.interner, doc.text, doc.line_index
            )
            outgoing.append(
                encode_response_result(msg.id, encode_document_symbols(syms))
            )
            return

        if msg.method == "workspace/symbol":
            var query = decode_workspace_symbol_query(msg.doc, msg.params_node)
            var entries = List[LspWorkspaceSymbol]()
            for i in range(len(self.doc_order)):
                var u = self.doc_order[i]
                if u in self.docs:
                    ref d = self.docs[u]
                    var fs = collect_file_workspace_symbols(
                        u, d.tree, d.item_tree, d.interner, d.text, d.line_index
                    )
                    for j in range(len(fs)):
                        entries.append(fs[j].copy())
            var matched = compute_workspace_symbols(
                query, entries, self.base_image
            )
            outgoing.append(
                encode_response_result(
                    msg.id, encode_workspace_symbols(matched)
                )
            )
            return

        if msg.method == "textDocument/foldingRange":
            var uri_opt = decode_text_doc_uri(msg.doc, msg.params_node)
            if not uri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var resolved_opt = self._resolve_doc_uri(uri_opt.value())
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var uri = resolved_opt.value()
            ref doc = self.docs[uri]
            var folds = compute_folding_ranges(
                doc.tree, doc.text, doc.line_index
            )
            outgoing.append(
                encode_response_result(msg.id, encode_folding_ranges(folds))
            )
            return

        if msg.method == "textDocument/selectionRange":
            var sp_opt = decode_selection_range_params(msg.doc, msg.params_node)
            if not sp_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var sp = sp_opt.value().copy()
            var suri_opt = self._resolve_doc_uri(sp[0])
            if not suri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var suri = suri_opt.value()
            ref doc = self.docs[suri]
            var chains = compute_selection_ranges(
                doc.tree, doc.text, doc.line_index, sp[1]
            )
            outgoing.append(
                encode_response_result(msg.id, encode_selection_ranges(chains))
            )
            return

        if msg.method == "textDocument/semanticTokens/full":
            var uri_opt = decode_text_doc_uri(msg.doc, msg.params_node)
            if not uri_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var resolved_opt = self._resolve_doc_uri(uri_opt.value())
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var uri = resolved_opt.value()
            ref doc = self.docs[uri]
            var st = self.sem_cache.compute_full(
                uri, doc.tree, doc.text, doc.line_index
            )
            outgoing.append(
                encode_response_result(msg.id, encode_semantic_tokens(st))
            )
            return

        if msg.method == "textDocument/semanticTokens/full/delta":
            var dp_opt = decode_semantic_tokens_delta_params(
                msg.doc, msg.params_node
            )
            if not dp_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var dp = dp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(dp.uri)
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var dres = self.sem_cache.compute_delta(
                doc_uri,
                dp.previous_result_id,
                doc.tree,
                doc.text,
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
            var rp_opt = decode_semantic_tokens_range_params(
                msg.doc, msg.params_node
            )
            if not rp_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var rp = rp_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(rp.uri)
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var st = self.sem_cache.compute_range(
                doc.tree, doc.text, doc.line_index, rp.range
            )
            outgoing.append(
                encode_response_result(msg.id, encode_semantic_tokens(st))
            )
            return

        if msg.method == "textDocument/diagnostic":
            var dp_opt = decode_document_diagnostic_params(
                msg.doc, msg.params_node
            )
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
            var resolved_opt = self._resolve_doc_uri(dp.uri)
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
                wp[].wait_uri_gen(doc_uri, wait_gen)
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
                wp[].wait_all_idle()
                self._drain_async_diag_results()
            var wp = decode_workspace_diagnostic_params(
                msg.doc, msg.params_node
            )
            var prev_map = Dict[String, String]()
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
            var cp_opt = decode_completion_params(msg.doc, msg.params_node)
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
            var resolved_opt = self._resolve_doc_uri(cp.uri)
            if not resolved_opt:
                outgoing.append(
                    encode_response_result(
                        msg.id, String('{"isIncomplete":false,"items":[]}')
                    )
                )
                return
            var doc_uri = resolved_opt.value()
            self.last_completion_uri = doc_uri.copy()
            ref doc = self.docs[doc_uri]
            var hooks = self._completion_hooks(doc)
            # Keep `vfs=None`: `VfsStore` is non-`Copyable` (`MutPointer[_VfsState]`);
            # `_complete_vfs_modules` uses `OsFileSystem` fallback when `vfs` is `None`.
            var clist = compute_completions_with_ctx_snap(
                doc.file_path,
                doc.text,
                doc.line_index,
                cp.position,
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
            )
            outgoing.append(
                encode_response_result(msg.id, encode_completion_list(clist))
            )
            return

        if msg.method == "completionItem/resolve":
            var item_opt = decode_completion_item_resolve(
                msg.doc, msg.params_node
            )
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
                var dparsed = JsonDoc.parse(item.data_json)
                if dparsed.ok:
                    data_src = dparsed.doc.obj_get_string(
                        dparsed.doc.root, "src"
                    ).or_else(String(""))
                    if case .some(uri_node) = dparsed.doc.obj_get(
                        dparsed.doc.root, "uri"
                    ):
                        has_data_uri = True
                        data_uri = dparsed.doc.as_string(uri_node).or_else(
                            String("")
                        )
                    data_ver = dparsed.doc.obj_get_int(dparsed.doc.root, "ver")
            var target_uri = String("")
            if has_data_uri:
                if data_uri.byte_length() > 0:
                    var r_opt = self._resolve_doc_uri(data_uri)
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
                    doc.text,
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
            var td = decode_text_doc_position(msg.doc, msg.params_node)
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
            var resolved_opt = self._resolve_doc_uri(p[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var extra_locals = doc.cached_extra_locals.copy()
            var sh_opt = compute_signature_help_with_ctx_snap(
                doc.text,
                doc.line_index,
                p[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.rctx,
                doc.sem_snapshot,
                doc.module_name,
                self.base_image,
                extra_locals,
                String(""),
            )
            if case .some(sh) = sh_opt:
                outgoing.append(
                    encode_response_result(msg.id, encode_signature_help(sh))
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/inlayHint":
            var ih_opt = decode_inlay_hint_params(msg.doc, msg.params_node)
            if not ih_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var p = ih_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(p[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var extra_locals = doc.cached_extra_locals.copy()
            var hints = compute_inlay_hints(
                doc.text,
                doc.line_index,
                p[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.base_image,
                extra_locals,
                snap_opt,
            )
            outgoing.append(
                encode_response_result(msg.id, encode_inlay_hints(hints))
            )
            return

        if msg.method == "textDocument/references":
            var rp_opt = decode_reference_params(msg.doc, msg.params_node)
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
            var resolved_opt = self._resolve_doc_uri(rp.uri)
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var ws_files = self._collect_workspace_file_docs()
            var mentions = build_mention_index_snapshot(ws_files)
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var locs = compute_workspace_references_with_ctx(
                doc_uri,
                doc.text,
                doc.line_index,
                rp.position,
                ws_files,
                self.rctx,
                self.include_roots,
                doc.module_name,
                rp.include_declaration,
                Optional(mentions^),
                snap_opt,
            )
            outgoing.append(
                encode_response_result(msg.id, encode_references(locs))
            )
            return

        if msg.method == "textDocument/documentHighlight":
            var td = decode_text_doc_position(msg.doc, msg.params_node)
            if not td:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var p = td.value().copy()
            var resolved_opt = self._resolve_doc_uri(p[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var hls = compute_document_highlight(
                doc.text,
                doc.line_index,
                p[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
            )
            outgoing.append(
                encode_response_result(msg.id, encode_document_highlights(hls))
            )
            return

        if msg.method == "textDocument/prepareRename":
            var td = decode_text_doc_position(msg.doc, msg.params_node)
            if not td:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var p = td.value().copy()
            var resolved_opt = self._resolve_doc_uri(p[0])
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc_uri = resolved_opt.value()
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var pr_opt = prepare_rename_with_ctx(
                doc.text,
                doc.line_index,
                p[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.rctx,
                doc.module_name,
                self.base_image,
                snap_opt,
            )
            if case .some(pr) = pr_opt:
                outgoing.append(
                    encode_response_result(msg.id, encode_prepare_rename(pr))
                )
            else:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return

        if msg.method == "textDocument/rename":
            var rn_opt = decode_rename_params(msg.doc, msg.params_node)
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
            var resolved_opt = self._resolve_doc_uri(rn.uri)
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc_uri = resolved_opt.value()
            var ws_files = self._collect_workspace_file_docs()
            var mentions = build_mention_index_snapshot(ws_files)
            ref doc = self.docs[doc_uri]
            var snap_opt: Optional[LspSemanticSnapshot] = Optional(
                doc.sem_snapshot.copy()
            ) if doc.sem_snapshot.valid else None
            var rres = compute_rename_with_ctx(
                doc_uri,
                doc.text,
                doc.line_index,
                rn.position,
                rn.new_name,
                ws_files,
                self.rctx,
                self.include_roots,
                doc.module_name,
                self.base_image,
                Optional(mentions^),
                snap_opt,
            )
            if case .some(ref edit) = rres[0]:
                outgoing.append(
                    encode_response_result(msg.id, encode_workspace_edit(edit))
                )
            else:
                outgoing.append(
                    encode_response_error(msg.id, ERR_INVALID_PARAMS, rres[1])
                )
            return

        if msg.method == "textDocument/codeAction":
            var ca_opt = decode_code_action_params(msg.doc, msg.params_node)
            if not ca_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var ca = ca_opt.value().copy()
            var resolved_opt = self._resolve_doc_uri(ca.uri)
            if not resolved_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc_uri = resolved_opt.value()
            var client_diags = self._decode_client_diagnostics(
                msg.doc, msg.params_node, self.docs[doc_uri].file_path
            )
            ref doc = self.docs[doc_uri]
            var actions = compute_code_actions(
                doc_uri,
                doc.text,
                doc.line_index,
                ca.range,
                client_diags,
                doc.tree,
                doc.item_tree,
                doc.interner,
                ca.only_kinds,
                match_client_diags_any_range=True,
            ) if len(client_diags) > 0 else compute_code_actions(
                doc_uri,
                doc.text,
                doc.line_index,
                ca.range,
                doc.last_diag_result.diagnostics,
                doc.tree,
                doc.item_tree,
                doc.interner,
                ca.only_kinds,
                match_client_diags_any_range=False,
            )
            outgoing.append(
                encode_response_result(msg.id, encode_code_actions(actions))
            )
            return

        if msg.method == "$/sync":
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wait_all_idle()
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
        var uri = String("")
        if case .some(u) = decode_text_doc_uri(msg.doc, msg.params_node):
            uri = u
        var reg = self.scheduler.begin_request(id_key, uri, msg.method)
        var tok = reg[0].copy()
        var pre_cancel = reg[1]
        if pre_cancel != CANCEL_NONE:
            var ccode = cancel_error_code(pre_cancel)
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
        except err:
            var emsg = String(err)
            _log_stderr("error", msg.method, id_key, emsg)
            var ckind = self.scheduler.pending_cancel_kind(id_key)
            if ckind != CANCEL_NONE or tok.is_cancelled():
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
        """
        self.scheduler.start()
        var recorder = _TranscriptRecorder(record_path)
        var diag_worker = _AsyncDiagWorker(
            self.include_roots,
            self.disable_prebuilt_packages,
            self.base_image,
        )
        diag_worker.start()
        var worker_ptr = Pointer(to=diag_worker).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._diag_worker_ptr = Optional(worker_ptr)
        var cfg = RuntimeConfig(
            num_p_shards=1,
            num_e_workers=0,
            proactor_config=ProactorConfig(allow_epoll_fallback=True),
        )
        var srv_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var rec_ptr = Pointer(to=recorder).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _stdio_loop(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm srv_ptr, imm rec_ptr, imm worker_ptr} -> Int:
            var reader, _writer = open_async_stdio()
            while not srv_ptr[].exit_requested:
                var res = reader.read_message(io)
                if res.status == TransportStatus.eof:
                    if not srv_ptr[].shutdown_requested:
                        _log_stderr(
                            "error",
                            String("transport"),
                            String("-"),
                            String(
                                "Transport error: unexpected EOF before"
                                " shutdown"
                            ),
                        )
                    srv_ptr[].exit_code = (
                        0 if srv_ptr[].shutdown_requested else 1
                    )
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
                srv_ptr[]._pending_payload = res.payload.copy()

                def _dispatch() {imm srv_ptr} -> List[String]:
                    var p = srv_ptr[]._pending_payload.copy()
                    return srv_ptr[].handle_message(p)

                # Run request handlers on an OS thread stack while background
                # diagnostics execute asynchronously on `_AsyncDiagWorker` so
                # interactive requests never experience head-of-line blocking.
                var outgoing = io.spawn_blocking(_dispatch)
                for i in range(len(outgoing)):
                    worker_ptr[].write_frame_stdout(outgoing[i])
            return srv_ptr[].exit_code

        var code: Int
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
            code = perno_run(_stdio_loop, config=cfg)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](srv_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](rec_ptr.unsafe_bitcast[NoneType]())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](worker_ptr.unsafe_bitcast[NoneType]())
        except err:
            self._diag_worker_ptr = None
            diag_worker.stop_and_join()
            recorder.close()
            self.scheduler.shutdown()
            raise err
        self._diag_worker_ptr = None
        diag_worker.stop_and_join()
        recorder.close()
        self.scheduler.shutdown()
        return code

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

    var cfg = parsed.config.copy()
    var replay_path = cfg.replay_path
    var record_path = cfg.record_transcript_path
    try:
        var server = LspServerV4(cfg^)
        if replay_path.byte_length() > 0:
            return server.run_replay(replay_path)
        return server.run_stdio(record_path)
    except err:
        _log_stderr("fatal", String("cli"), String("-"), String(err))
        return 1
