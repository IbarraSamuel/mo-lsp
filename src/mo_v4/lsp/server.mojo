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
from std.os.path import dirname, isdir, join
from std.sys import CompilationTarget, argv, inlined_assembly, stderr

from mo_v4.base import (
    CancelToken,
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
    compute_completions,
    resolve_completion_item,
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
    LspDiagnostic,
    LspDiagnosticsResult,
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
    compute_implementation,
    compute_inlay_hints,
    compute_rename,
    compute_signature_help,
    compute_type_definition,
    compute_workspace_references,
    prepare_rename,
)
from mo_v4.lsp.syntax_features import (
    SemanticTokensCache,
    build_diagnostics_result,
    build_workspace_diag_entry,
    collect_file_workspace_symbols,
    collect_syntax_diagnostics,
    compute_definition_l1,
    compute_document_symbols,
    compute_folding_ranges,
    compute_hover_l1,
    compute_selection_ranges,
    compute_workspace_symbols,
)
from mo_v4.lsp.transport import (
    LspFrameDecoder,
    TransportStatus,
    encode_lsp_frame_bytes,
    open_async_stdio,
)
from mo_v4.mojoc_base import FrozenBaseImage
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


def _log_stderr(level: StaticString, method: String, req_id: String, detail: String):
    print(
        "[mo-lsp-v4] level=",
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
    """Records inbound LSP framed messages verbatim for deterministic `--replay`."""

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
        var fd = posix_open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, c_int(0o644))
        if fd < 0:
            raise Error(String("failed to open transcript file for write: ", path))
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
            MutOpaquePointer[MutUnsafeUntrackedOrigin](unsafe_from_address=addr),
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
comptime _EAGAIN: Int32 = Int32(35) if CompilationTarget.is_macos() else Int32(11)
comptime _MAX_FILE_ENGINES: Int = 8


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
    """Write one framed LSP payload to stdout (FD 1), handling `EAGAIN`/`EINTR`."""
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
    """Return canonical parent directory of `file_path`, matching `driver.mojo`."""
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
    """Apply LSP edits, preserving byte range when there is a single ranged edit."""
    if len(changes) == 1:
        ref ch = changes[0]
        if case .some(rng) = ch.range:
            var cur_bs = source.as_bytes()
            var cur_len = len(cur_bs)
            var start_b = Int(line_index.byte_offset_from_utf16(source, rng.start))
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
            return (
                bytes_to_lossy_utf8(ImmSpan(out)),
                True,
                start_b,
                end_b,
                ch.text.copy(),
            )
    return (apply_content_changes(source, changes), False, 0, 0, String(""))


# ---------------------------------------------------------------------------
# Incremental top-level / method body stubbing & per-file isolated sessions
# ---------------------------------------------------------------------------


@fieldwise_init
struct _StubSlot(Copyable, Movable):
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
    var can_stub: Bool
    var blk_has_err_flag: Bool
    var blk_ends_with_nl: Bool


@fieldwise_init
struct _StubRemap(Copyable, Movable):
    var slot_idx: Int
    var stub_item_start: UInt32
    var stub_item_end: UInt32
    var orig_item_start: UInt32
    var orig_item_end: UInt32
    var stub_start_line: UInt32
    var stub_end_line: UInt32
    var orig_start_line: UInt32
    var orig_end_line: UInt32


struct _StubSnapshot(Copyable, Movable):
    var slots: List[_StubSlot]
    var skeleton_hash: UInt64
    var valid: Bool

    def __init__(out self):
        self.slots = List[_StubSlot]()
        self.skeleton_hash = FNV1A_64_OFFSET_BASIS
        self.valid = False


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
            return txt.byte_length() >= 4 and txt.startswith("__") and txt.endswith("__")
        return False
    return False


def _inspect_fn_node(
    arena: GreenArena,
    fn_node: GreenHandle,
    node_start: UInt32,
    node_end: UInt32,
    container_idx: Int,
    bs: ImmSpan[UInt8, _],
    line_index: FileLineIndex,
    mut slots: List[_StubSlot],
    mut skel_hash: UInt64,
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
        else:
            skel_hash = fnv1a_64_extend(skel_hash, bs[Int(cur) : Int(cur + tlen)])
        cur += tlen

    var hdr_ok = (
        hdr_count == 1
        and blk_count == 1
        and hdr.is_valid()
        and blk.is_valid()
        and (arena.child_flags(hdr) & FLAG_HAS_ERROR) == 0
        and _node_ends_with_newline(arena, bs, Int(hdr_start), Int(hdr_end))
    )
    var hhash = (
        compute_header_hash(arena, hdr) if hdr.is_valid() else UInt64(0)
    )
    var is_dunder = (
        container_idx >= 0 and hdr.is_valid() and _header_name_is_dunder(arena, hdr)
    )
    var can_stub = hdr_ok and not is_dunder and blk_end > blk_start
    var b_flags = arena.child_flags(blk) if blk.is_valid() else UInt16(0)
    var b_err = (b_flags & (FLAG_HAS_LEX_ERROR | FLAG_UNCLOSED_STR)) != 0
    var bhash = (
        fnv1a_64(bs[Int(blk_start) : Int(blk_end)])
        if blk.is_valid()
        else UInt64(0)
    )
    var blk_nl = _node_ends_with_newline(arena, bs, Int(blk_start), Int(blk_end))
    # Hash exact header text (including indent/decorators inside HEADER) into skeleton.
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
            container_idx=container_idx,
            item_start_byte=node_start,
            item_end_byte=node_end,
            blk_start_byte=blk_start,
            blk_end_byte=blk_end,
            start_line=s_line,
            end_line=e_line,
            body_indent=body_indent if body_indent > 0 else (4 if container_idx < 0 else 8),
            header_hash=hhash,
            body_hash=bhash,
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
            if (
                ck == SyntaxKind.TRIVIA_GROUP or ck == SyntaxKind.STMT_LINE
            ) and _is_blank_span(bs, Int(off), Int(end_off)):
                off = end_off
                continue
            _hash_u32_mix(skel, UInt32(ck.value))
            if ck == SyntaxKind.DECL_FUNC:
                _inspect_fn_node(
                    arena, ch, off, end_off, -1, bs, line_index, snap.slots, skel
                )
            elif (
                ck == SyntaxKind.DECL_STRUCT
                or ck == SyntaxKind.DECL_EXTENSION
                or ck == SyntaxKind.DECL_TRAIT
            ):
                var coff = off
                var cn = arena.node_child_count(ch)
                for j in range(cn):
                    var cch = arena.node_child_at(ch, j)
                    var ctlen = arena.child_text_len(cch)
                    if cch.is_node() and arena.child_kind(cch) == SyntaxKind.BLOCK:
                        var boff = coff
                        var bn = arena.node_child_count(cch)
                        for k in range(bn):
                            var mch = arena.node_child_at(cch, k)
                            var mtlen = arena.child_text_len(mch)
                            if (
                                mch.is_node()
                                and (
                                    arena.child_kind(mch) == SyntaxKind.TRIVIA_GROUP
                                    or arena.child_kind(mch) == SyntaxKind.STMT_LINE
                                )
                                and _is_blank_span(
                                    bs, Int(boff), Int(boff + mtlen)
                                )
                            ):
                                boff += mtlen
                                continue
                            if (
                                mch.is_node()
                                and arena.child_kind(mch) == SyntaxKind.DECL_FUNC
                            ):
                                _inspect_fn_node(
                                    arena,
                                    mch,
                                    boff,
                                    boff + mtlen,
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
            skel = fnv1a_64_extend(skel, bs[Int(off) : Int(end_off)])
        off = end_off

    snap.skeleton_hash = skel
    snap.valid = True
    return snap^


def _lex_nontrivia_sig(
    bs: ImmSpan[UInt8, _], start: Int, end: Int
) -> Tuple[Bool, List[UInt16], List[String], List[Int]]:
    """Return `(ok, token_kinds, token_texts, line_indents)` for a function BLOCK."""
    var arena = GreenArena()
    var out = List[GreenHandle]()
    var diags = List[SyntaxDiagnostic]()
    tokenize_range(arena, bs, start, end, out, diags, 0, False)
    if len(diags) > 0:
        return (False, List[UInt16](), List[String](), List[Int]())
    var kinds = List[UInt16]()
    var texts = List[String]()
    var indents = List[Int]()
    var cur_indent = 0
    var at_line_start = True
    for i in range(len(out)):
        var h = out[i]
        var td = arena.token_data(h)
        var k = SyntaxKind(td.kind)
        if k == SyntaxKind.ERROR or k == SyntaxKind.MISSING:
            return (False, List[UInt16](), List[String](), List[Int]())
        if k == SyntaxKind.TOK_NEWLINE:
            cur_indent = 0
            at_line_start = True
            continue
        if k == SyntaxKind.TOK_WS:
            if at_line_start:
                cur_indent += Int(td.text_len)
            continue
        if k == SyntaxKind.TOK_COMMENT:
            at_line_start = False
            continue
        if at_line_start:
            indents.append(cur_indent)
            at_line_start = False
        kinds.append(td.kind)
        texts.append(arena.token_text(h))
    return (True, kinds^, texts^, indents^)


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
        if o_sig[1][i] != n_sig[1][i] or o_sig[2][i] != n_sig[2][i]:
            return False
    for i in range(len(o_sig[3])):
        if o_sig[3][i] != n_sig[3][i]:
            return False
    return True


def _build_stubbed_source(
    new_text: String,
    new_slots: List[_StubSlot],
    changed_indices: List[Int],
) -> Tuple[String, List[_StubRemap]]:
    var bs = new_text.as_bytes()
    var is_changed = List[Bool](length=len(new_slots), fill=False)
    for i in range(len(changed_indices)):
        is_changed[changed_indices[i]] = True

    var out = List[UInt8](capacity=len(bs) // 8 + 4096)
    var remaps = List[_StubRemap](capacity=len(changed_indices))
    var cur = 0
    var cur_line: UInt32 = 0
    for si in range(len(new_slots)):
        ref sl = new_slots[si]
        var s_start = Int(sl.blk_start_byte)
        var s_end = Int(sl.blk_end_byte)
        if s_start < cur:
            continue
        if is_changed[si]:
            var pre_item_start = Int(sl.item_start_byte)
            if pre_item_start > cur:
                var pre = bs[cur:pre_item_start]
                out.extend(pre)
                cur_line += count_newlines(pre)
            var stub_item_start = UInt32(len(out))
            var stub_start_line = cur_line
            var item_bs = bs[pre_item_start : Int(sl.item_end_byte)]
            out.extend(item_bs)
            cur_line += count_newlines(item_bs)
            var stub_item_end = UInt32(len(out))
            var stub_end_line = (
                cur_line - UInt32(1)
                if cur_line > stub_start_line
                and len(item_bs) > 0
                and item_bs[len(item_bs) - 1] == UInt8(ord("\n"))
                else cur_line
            )
            remaps.append(
                _StubRemap(
                    slot_idx=si,
                    stub_item_start=stub_item_start,
                    stub_item_end=stub_item_end,
                    orig_item_start=sl.item_start_byte,
                    orig_item_end=sl.item_end_byte,
                    stub_start_line=stub_start_line,
                    stub_end_line=stub_end_line,
                    orig_start_line=sl.start_line,
                    orig_end_line=sl.end_line,
                )
            )
            cur = Int(sl.item_end_byte)
            continue

        if not sl.can_stub:
            continue
        if s_start > cur:
            var chunk = bs[cur:s_start]
            out.extend(chunk)
            cur_line += count_newlines(chunk)
        for _ in range(sl.body_indent):
            out.append(UInt8(ord(" ")))
        out.append(UInt8(ord(".")))
        out.append(UInt8(ord(".")))
        out.append(UInt8(ord(".")))
        if sl.blk_ends_with_nl:
            out.append(UInt8(ord("\n")))
            cur_line += UInt32(1)
        cur = s_end

    if cur < len(bs):
        out.extend(bs[cur : len(bs)])
    return (bytes_to_lossy_utf8(ImmSpan(out)), remaps^)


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
    dealloc(Allocation(unsafe_owned_ptr=p, layout=Layout[CheckerEngine](length=1)))


struct _FileDiagSession(Deinitable, not Movable):
    """Per-URI isolated `CheckerEngine` and incremental item diagnostic cache."""

    var uri: String
    var file_path: String
    var working_dir: String
    var include_roots: List[String]
    var disable_prebuilt_packages: Bool
    var base_image: Optional[FrozenBaseImage]
    var engine_ptr: MutPointer[CheckerEngine, MutUnsafeUntrackedOrigin]
    var efid: FileId
    var imports_warm: Bool
    var last_text: String
    var last_snapshot: _StubSnapshot
    var last_slot_diags: List[List[LspDiagnostic]]
    var last_other_diags: List[LspDiagnostic]
    var last_all_diags: List[LspDiagnostic]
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
        self.imports_warm = False
        self.last_text = String("")
        self.last_snapshot = _StubSnapshot()
        self.last_slot_diags = List[List[LspDiagnostic]]()
        self.last_other_diags = List[LspDiagnostic]()
        self.last_all_diags = List[LspDiagnostic]()
        self.edit_count = 0

    def __deinit__(deinit self):
        _free_checker_engine(self.engine_ptr)

    def _reset_engine(mut self):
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

    def _collect_engine_diags_for_tree(
        mut self,
        tree: GreenTree,
        item_tree: ItemTree,
        interner: StringInterner,
        text: String,
        line_index: FileLineIndex,
        rev: UInt64,
        cancel: CancelToken,
    ) -> Tuple[Bool, List[LspDiagnostic]]:
        var combined = List[LspDiagnostic]()
        var sdiags = collect_syntax_diagnostics(
            self.file_path, tree, text, line_index
        )
        for i in range(len(sdiags)):
            ref sd = sdiags[i]
            # Aligned `case` arms can trigger a stale syntax E_EMPTY_MATCH; let
            # `collect_match_diagnostics` (mo_v4.lifetimes) report true empty matches.
            if sd.code == "E_EMPTY_MATCH":
                continue
            combined.append(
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
        self._clear_engine_diags()
        if self.working_dir.byte_length() > 0:
            self.engine_ptr[].resolver.set_working_dir(self.working_dir)
        var fres = self.engine_ptr[].check_parsed_file(
            self.efid,
            self.file_path,
            text,
            tree,
            line_index,
            item_tree,
            interner,
            rev,
            cancel,
        )
        if fres.cancelled or cancel.is_cancelled():
            return (False, List[LspDiagnostic]())
        var order = fres.diags.ordered_deduplicated_indices()
        for oi in range(len(order)):
            ref rec = fres.diags.records[order[oi]]
            if rec.severity == Severity.NOTE:
                continue
            var rng: LspRange
            if rec.span.end_byte > rec.span.start_byte:
                rng = line_index.utf16_range(
                    text, rec.span.start_byte, rec.span.end_byte
                )
            else:
                var ln = rec.span.line - UInt32(1) if rec.span.line > UInt32(0) else UInt32(0)
                var cl = rec.span.col - UInt32(1) if rec.span.col > UInt32(0) else UInt32(0)
                rng = LspRange(LspPosition(ln, cl), LspPosition(ln, cl))
            var dup = False
            for ci in range(len(combined)):
                if (
                    combined[ci].range.start.line == rng.start.line
                    and combined[ci].message == rec.message
                ):
                    dup = True
                    break
            if dup:
                continue
            var cat = (
                String("Parse Error")
                if rec.severity == Severity.ERROR
                else String("Warning")
            )
            combined.append(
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
        # Emit upstream-compatible match diagnostics via mo_v4.lifetimes without duplicating engine output.
        var mdiags = collect_match_diagnostics(
            self.file_path, text, line_index, tree, item_tree, interner
        )
        for mi in range(len(mdiags)):
            ref md = mdiags[mi]
            var dup = False
            for ci in range(len(combined)):
                if (
                    combined[ci].range.start.line == md.range.start.line
                    and combined[ci].message == md.message
                ):
                    dup = True
                    break
            if not dup:
                combined.append(md.copy())
        return (True, combined^)

    def _partition_diags(
        mut self, snap: _StubSnapshot, all_diags: List[LspDiagnostic]
    ):
        var slot_buckets = List[List[LspDiagnostic]](capacity=len(snap.slots))
        for _ in range(len(snap.slots)):
            slot_buckets.append(List[LspDiagnostic]())
        var other = List[LspDiagnostic]()
        for di in range(len(all_diags)):
            ref d = all_diags[di]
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
        self.last_slot_diags = slot_buckets^
        self.last_other_diags = other^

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
    ) -> Tuple[Bool, LspDiagnosticsResult]:
        """Compute exact diagnostics for this file using isolated state + body stubbing."""
        if cancel.is_cancelled():
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )

        var new_snap = _collect_stub_snapshot(tree, text, line_index)
        var can_incremental = (
            not force_full
            and self.imports_warm
            and self.last_snapshot.valid
            and new_snap.valid
            and self.last_snapshot.skeleton_hash == new_snap.skeleton_hash
            and len(self.last_snapshot.slots) == len(new_snap.slots)
        )

        if can_incremental:
            var changed = List[Int]()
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
                self.last_text = text
                self.last_snapshot = new_snap^
                return (
                    True,
                    build_diagnostics_result(
                        self.file_path, text, self.last_all_diags
                    ),
                )

            if can_incremental and len(changed) == 1:
                var ci = changed[0]
                if _is_trivia_only_slot_change(
                    self.last_text,
                    self.last_snapshot.slots[ci],
                    text,
                    new_snap.slots[ci],
                ):
                    self.last_text = text
                    self.last_snapshot = new_snap^
                    return (
                        True,
                        build_diagnostics_result(
                            self.file_path, text, self.last_all_diags
                        ),
                    )

            if (
                can_incremental
                and len(changed) >= 1
                and len(changed) <= 3
                and len(changed) * 2 <= len(new_snap.slots)
            ):
                var stub_pair = _build_stubbed_source(
                    text, new_snap.slots, changed
                )
                var stub_text = stub_pair[0]
                var remaps = stub_pair[1].copy()
                if len(remaps) == len(changed):
                    self._clear_engine_diags()
                    if self.working_dir.byte_length() > 0:
                        self.engine_ptr[].resolver.set_working_dir(self.working_dir)
                    var stub_li = FileLineIndex(stub_text)
                    var stub_tree = parse_source(stub_text, PARSE_FULL)
                    var stub_int = StringInterner()
                    var stub_items = extract_item_tree_from_tree(
                        self.efid, stub_tree, stub_int
                    )
                    var fres = self.engine_ptr[].check_parsed_file(
                        self.efid,
                        self.file_path,
                        stub_text,
                        stub_tree,
                        stub_li,
                        stub_items,
                        stub_int,
                        rev,
                        cancel,
                    )
                    if fres.cancelled or cancel.is_cancelled():
                        return (
                            False,
                            build_diagnostics_result(
                                self.file_path, text, List[LspDiagnostic]()
                            ),
                        )

                    var fresh_slot_diags = List[List[LspDiagnostic]](
                        capacity=len(remaps)
                    )
                    for _ in range(len(remaps)):
                        fresh_slot_diags.append(List[LspDiagnostic]())

                    var order = fres.diags.ordered_deduplicated_indices()
                    for oi in range(len(order)):
                        ref rec = fres.diags.records[order[oi]]
                        if rec.severity == Severity.NOTE or rec.code == "E_EMPTY_MATCH":
                            continue
                        var sbyte = rec.span.start_byte
                        var ebyte = rec.span.end_byte
                        for ri in range(len(remaps)):
                            ref rm = remaps[ri]
                            if (
                                sbyte >= rm.stub_item_start
                                and sbyte <= rm.stub_item_end
                            ):
                                var delta_b = Int64(rm.orig_item_start) - Int64(
                                    rm.stub_item_start
                                )
                                var orig_s = UInt32(Int64(sbyte) + delta_b)
                                var orig_e = (
                                    UInt32(Int64(ebyte) + delta_b)
                                    if ebyte > sbyte
                                    else orig_s
                                )
                                var rng: LspRange
                                if orig_e > orig_s:
                                    rng = line_index.utf16_range(
                                        text, orig_s, orig_e
                                    )
                                else:
                                    var lc = line_index.line_col_0based(orig_s)
                                    rng = LspRange(
                                        LspPosition(lc[0], lc[1]),
                                        LspPosition(lc[0], lc[1]),
                                    )
                                var cat = (
                                    String("Parse Error")
                                    if rec.severity == Severity.ERROR
                                    else String("Warning")
                                )
                                fresh_slot_diags[ri].append(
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
                                break

                    var stub_mdiags = collect_match_diagnostics(
                        self.file_path,
                        stub_text,
                        stub_li,
                        stub_tree,
                        stub_items,
                        stub_int,
                    )
                    for mi in range(len(stub_mdiags)):
                        ref md = stub_mdiags[mi]
                        var mline = md.range.start.line
                        for ri in range(len(remaps)):
                            ref rm = remaps[ri]
                            if (
                                mline >= rm.stub_start_line
                                and mline <= rm.stub_end_line
                            ):
                                var ldelta = Int64(rm.orig_start_line) - Int64(
                                    rm.stub_start_line
                                )
                                var md_copy = md.copy()
                                _shift_diag_lines(md_copy, ldelta)
                                fresh_slot_diags[ri].append(md_copy^)
                                break

                    # Update changed slots and shift unaffected cached diagnostics
                    # using exact start_line deltas (handles blank lines absorbed
                    # into a block during unclosed-delimiter recovery).
                    var is_ch = List[Bool](
                        length=len(new_snap.slots), fill=False
                    )
                    for ri in range(len(remaps)):
                        var si = remaps[ri].slot_idx
                        is_ch[si] = True
                        self.last_slot_diags[si] = fresh_slot_diags[ri].copy()

                    for si in range(len(new_snap.slots)):
                        if is_ch[si]:
                            continue
                        var delta = Int64(
                            new_snap.slots[si].start_line
                        ) - Int64(self.last_snapshot.slots[si].start_line)
                        if delta != 0:
                            for di in range(len(self.last_slot_diags[si])):
                                _shift_diag_lines(
                                    self.last_slot_diags[si][di], delta
                                )

                    for oi in range(len(self.last_other_diags)):
                        var dline = self.last_other_diags[oi].range.start.line
                        var delta: Int64 = 0
                        var found_after = False
                        for si in range(len(self.last_snapshot.slots)):
                            if self.last_snapshot.slots[si].start_line > dline:
                                delta = Int64(
                                    new_snap.slots[si].start_line
                                ) - Int64(
                                    self.last_snapshot.slots[si].start_line
                                )
                                found_after = True
                                break
                        if not found_after and len(self.last_snapshot.slots) > 0:
                            var last_i = len(self.last_snapshot.slots) - 1
                            if self.last_snapshot.slots[last_i].end_line < dline:
                                delta = Int64(
                                    new_snap.slots[last_i].end_line
                                ) - Int64(
                                    self.last_snapshot.slots[last_i].end_line
                                )
                        if delta != 0:
                            _shift_diag_lines(self.last_other_diags[oi], delta)

                    var merged = List[LspDiagnostic]()
                    for oi in range(len(self.last_other_diags)):
                        merged.append(self.last_other_diags[oi].copy())
                    for si in range(len(self.last_slot_diags)):
                        for di in range(len(self.last_slot_diags[si])):
                            merged.append(self.last_slot_diags[si][di].copy())
                    _sort_and_dedup_diags(merged)

                    self.last_all_diags = merged.copy()
                    self.last_text = text
                    self.last_snapshot = new_snap^
                    self.edit_count += 1
                    return (
                        True,
                        build_diagnostics_result(
                            self.file_path, text, merged
                        ),
                    )

        # Full isolated check (fresh CheckerEngine prevents cross-edit/header drift).
        if self.imports_warm or self.edit_count > 0:
            self._reset_engine()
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
        var res_pair = self._collect_engine_diags_for_tree(
            full_tree, full_items, full_int, text, line_index, rev, cancel
        )
        if not res_pair[0]:
            return (
                False,
                build_diagnostics_result(
                    self.file_path, text, List[LspDiagnostic]()
                ),
            )
        var combined = res_pair[1].copy()
        _sort_and_dedup_diags(combined)
        var full_snap = _collect_stub_snapshot(full_tree, text, line_index)
        self._partition_diags(full_snap, combined)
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

        def _mk() {imm u, imm fp, imm roots, imm dis, imm img} -> _FileDiagSession:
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


struct _DiagReadyResult(Copyable, Movable):
    var uri: String
    var generation: UInt64
    var diag_result: LspDiagnosticsResult

    def __init__(
        out self,
        uri: String,
        generation: UInt64,
        diag_result: LspDiagnosticsResult,
    ):
        self.uri = uri
        self.generation = generation
        self.diag_result = diag_result.copy()

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.generation = copy.generation
        self.diag_result = copy.diag_result.copy()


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
                var rev = UInt64(job.version.or_else(Int64(0)))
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
                )
                var ran_ok = computed[0]
                var diag_res = computed[1].copy()

                if ran_ok:
                    var pub_payload = String("")
                    self._stdout_mu.lock()
                    self._mu.lock()
                    var cur_gen = UInt64(0)
                    if case .some(g) = self._uri_gens.find(job.uri):
                        cur_gen = g
                    if not self._stopping and cur_gen == job.generation:
                        self._ready_results[job.uri] = _DiagReadyResult(
                            job.uri, job.generation, diag_res
                        )
                        var prev_d = UInt64(0)
                        var had_prev = False
                        if case .some(pd) = self._last_push_digest.find(job.uri):
                            prev_d = pd
                            had_prev = True
                        if not had_prev or prev_d != diag_res.diag_digest:
                            self._last_push_digest[job.uri] = diag_res.diag_digest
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
    var show_help: Bool
    var show_version: Bool

    def __init__(out self):
        self.include_roots = List[String]()
        self.cache_dir = String("")
        self.record_transcript_path = String("")
        self.replay_path = String("")
        self.disable_prebuilt_packages = False
        self.show_help = False
        self.show_version = False

    def __init__(out self, *, copy: Self):
        self.include_roots = copy.include_roots.copy()
        self.cache_dir = copy.cache_dir
        self.record_transcript_path = copy.record_transcript_path
        self.replay_path = copy.replay_path
        self.disable_prebuilt_packages = copy.disable_prebuilt_packages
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
        "Usage: mo-lsp-v4 [options]\n\n"
        "Options:\n"
        "  -I <dir>                      Add module search root (repeatable)\n"
        "  --cache-dir <dir>             Override BaseImage mmap cache directory\n"
        "  --record-transcript <path>    Record framed stdio requests for replay\n"
        "  --replay <path>               Replay recorded transcript deterministically\n"
        "  --disable-prebuilt-packages   Disable precompiled .mojoc/.moimg loading\n"
        "  -V, --version                 Print version and exit\n"
        "  -h, --help                    Show this help message and exit\n"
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
        elif arg == "-I" or arg.startswith("-I"):
            var val: String
            if arg.byte_length() > 2:
                val = String(arg[byte = 2 :])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp-v4: missing value for option -I"),
                    LspV4CliConfig(),
                )
            cfg.include_roots.append(val^)
        elif arg == "--cache-dir" or arg.startswith("--cache-dir="):
            var val: String
            if arg.startswith("--cache-dir="):
                val = String(arg[byte = 12 :])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp-v4: missing value for --cache-dir"),
                    LspV4CliConfig(),
                )
            cfg.cache_dir = val^
        elif arg == "--record-transcript" or arg.startswith("--record-transcript="):
            var val: String
            if arg.startswith("--record-transcript="):
                val = String(arg[byte = 20 :])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp-v4: missing value for --record-transcript"),
                    LspV4CliConfig(),
                )
            cfg.record_transcript_path = val^
        elif arg == "--replay" or arg.startswith("--replay="):
            var val: String
            if arg.startswith("--replay="):
                val = String(arg[byte = 9 :])
                i += 1
            elif i + 1 < n:
                val = args[i + 1]
                i += 2
            else:
                return LspV4CliParseResult(
                    False,
                    2,
                    String("mo-lsp-v4: missing value for --replay"),
                    LspV4CliConfig(),
                )
            cfg.replay_path = val^
        else:
            return LspV4CliParseResult(
                False,
                2,
                String("mo-lsp-v4: unknown option: ", arg),
                LspV4CliConfig(),
            )
    return LspV4CliParseResult(True, 0, String(""), cfg^)


# ---------------------------------------------------------------------------
# Open Document State
# ---------------------------------------------------------------------------


struct OpenDocV4(Copyable, Movable):
    var uri: String
    var file_path: String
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

    def __init__(
        out self,
        uri: String,
        file_path: String,
        file_id: FileId,
        text: String,
        version: Optional[Int64],
    ):
        self.uri = uri
        self.file_path = file_path
        self.file_id = file_id
        self.text = text
        self.version = version
        self.tree = parse_source(text, PARSE_FULL)
        var interner = StringInterner()
        self.item_tree = extract_item_tree_from_tree(file_id, self.tree, interner)
        self.interner = interner^
        self.line_index = FileLineIndex(text)
        var init_diags = List[LspDiagnostic]()
        var sdiags = collect_syntax_diagnostics(
            file_path, self.tree, text, self.line_index
        )
        for i in range(len(sdiags)):
            ref sd = sdiags[i]
            if sd.code == "E_EMPTY_MATCH":
                continue
            init_diags.append(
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
        var mdiags = collect_match_diagnostics(
            file_path, text, self.line_index, self.tree, self.item_tree, self.interner
        )
        for mi in range(len(mdiags)):
            init_diags.append(mdiags[mi].copy())
        _sort_and_dedup_diags(init_diags)
        self.last_diag_result = build_diagnostics_result(file_path, text, init_diags)
        self.last_push_digest = UInt64(0)
        self.has_published = False
        self.base_arena_nodes = len(self.tree.arena[].nodes)
        self.diag_gen = UInt64(0)
        self.tree_has_full_diags = True

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.file_path = copy.file_path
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
        self.base_arena_nodes = len(self.tree.arena[].nodes)
        self.tree_has_full_diags = True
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
    ):
        var old_text = self.text
        var arena_cap = self.base_arena_nodes * 2 + 4096
        var used_incremental = False
        if single_ranged and len(self.tree.arena[].nodes) <= arena_cap:
            var inc = reparse_edit(
                self.tree, old_text, edit_start, edit_end, replacement
            )
            var did_fb = inc.did_fallback
            self.tree = inc.tree.copy()
            self.tree_has_full_diags = did_fb
            if did_fb:
                self.base_arena_nodes = len(self.tree.arena[].nodes)
            used_incremental = True
        if not used_incremental:
            self.tree = parse_source(new_text, PARSE_FULL)
            self.base_arena_nodes = len(self.tree.arena[].nodes)
            self.tree_has_full_diags = True
        self.text = new_text
        self.version = version
        var interner = StringInterner()
        self.item_tree = extract_item_tree_from_tree(
            self.file_id, self.tree, interner
        )
        self.interner = interner^
        self.line_index = FileLineIndex(new_text)


# ---------------------------------------------------------------------------
# `LspServerV4`
# ---------------------------------------------------------------------------


struct LspServerV4(Deinitable, not Movable):
    """Stateful concurrent LSP 3.17 server powered by `perno` + `mo_v4`."""

    var scheduler: LspScheduler
    var rctx: ResolverContext
    var disable_prebuilt_packages: Bool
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
            var loaded = load_or_build_base_image(
                cache_dir=config.cache_dir,
                disable_prebuilt=False,
            )
            if loaded.image:
                bimg = loaded.image
            elif loaded.error_message.byte_length() > 0:
                _log_stderr(
                    "warn",
                    String("startup"),
                    String("-"),
                    loaded.error_message,
                )
        self.disable_prebuilt_packages = config.disable_prebuilt_packages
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
            return String(uri[byte = 7 :])
        if uri.startswith("test://"):
            return String(uri[byte = 7 :])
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

    def _drain_async_diag_results(mut self):
        if case .some(wp) = self._diag_worker_ptr:
            var ready = wp[].drain_ready()
            for i in range(len(ready)):
                ref rr = ready[i]
                if rr.uri in self.docs:
                    try:
                        var doc = self.docs[rr.uri].copy()
                        if rr.generation >= doc.diag_gen:
                            doc.last_diag_result = rr.diag_result.copy()
                            doc.last_push_digest = rr.diag_result.diag_digest
                            doc.has_published = True
                            self.docs[rr.uri] = doc^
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
            var doc = self.docs[uri].copy()
            var gen = self._alloc_diag_gen()
            doc.diag_gen = gen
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
            )
            self.docs[uri] = doc^
            wp_val[].enqueue(job^)
            return
        self._refresh_doc_diagnostics(uri, force_full=force_full)
        self._maybe_push_diagnostics(uri, outgoing)

    def _refresh_doc_diagnostics(
        mut self, uri: String, force_full: Bool = False
    ) raises:
        if uri not in self.docs:
            return
        var doc = self.docs[uri].copy()
        var sess_p = self._sync_sessions.get_or_create(uri, doc.file_path)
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
        )
        if res_pair[0]:
            doc.last_diag_result = res_pair[1].copy()
        self.docs[uri] = doc^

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
            var discovered = list_module_files(self.rctx, self.include_roots[ri])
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

    def _completion_hooks(self) -> CompletionHooks:
        var hooks = CompletionHooks()
        for i in range(len(self.include_roots)):
            hooks.include_roots.append(self.include_roots[i].copy())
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
            var sev = (
                Severity.ERROR
                if sev_i == 1
                else (Severity.WARNING if sev_i == 2 else Severity.NOTE)
            )
            var code = doc.obj_get_string(item, "code").or_else(String(""))
            var source = doc.obj_get_string(item, "source").or_else(String("mojo"))
            var category = doc.obj_get_string(item, "category").or_else(String(""))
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

    def _maybe_push_diagnostics(mut self, uri: String, mut outgoing: List[String]):
        if uri not in self.docs:
            return
        try:
            var doc = self.docs[uri].copy()
            var dhash = doc.last_diag_result.diag_digest
            if doc.has_published and doc.last_push_digest == dhash:
                return
            doc.has_published = True
            doc.last_push_digest = dhash
            self.docs[uri] = doc.copy()
            outgoing.append(
                encode_publish_diagnostics(
                    uri, doc.last_diag_result.diagnostics, doc.version
                )
            )
        except err:
            _log_stderr("error", String("publishDiagnostics"), String("-"), String(err))

    def _handle_did_open(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt = decode_did_open_params(msg.doc, msg.params_node)
        if not params_opt:
            _log_stderr(
                "warn", msg.method, String("-"), String("invalid didOpen params")
            )
            return
        var p = params_opt.value().copy()
        var path = self._uri_to_path(p.uri)
        var fid = self.rctx.open_overlay(path, p.text)
        var doc = OpenDocV4(p.uri, path, fid, p.text, p.version)
        if p.uri not in self.docs:
            self.doc_order.append(p.uri)
        self.docs[p.uri] = doc^
        _ = self.scheduler.publish_snapshot(
            p.uri, fid, p.version.or_else(Int64(0)), p.text
        )
        self._enqueue_or_run_diagnostics(p.uri, force_full=True, outgoing=outgoing)

    def _handle_did_change(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt = decode_did_change_params(msg.doc, msg.params_node)
        if not params_opt:
            _log_stderr(
                "warn", msg.method, String("-"), String("invalid didChange params")
            )
            return
        var p = params_opt.value().copy()
        if p.uri not in self.docs:
            return
        var doc = self.docs[p.uri].copy()
        var tracked = _apply_content_changes_tracked(
            doc.text, doc.line_index, p.changes
        )
        var updated = tracked[0]
        var ver_i64 = p.version.or_else(Int64(0))
        doc.refresh_text_tracked(
            updated, p.version, tracked[1], tracked[2], tracked[3], tracked[4]
        )
        _ = self.rctx.update_overlay(doc.file_id, updated)
        var fid = doc.file_id
        self.docs[p.uri] = doc^
        _ = self.scheduler.publish_snapshot(p.uri, fid, ver_i64, updated)
        _ = self.scheduler.schedule_diag_debounce(p.uri, ver_i64)
        self._enqueue_or_run_diagnostics(p.uri, force_full=False, outgoing=outgoing)

    def _handle_did_save(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var params_opt = decode_did_save_params(msg.doc, msg.params_node)
        if not params_opt:
            return
        var p = params_opt.value().copy()
        if p.uri in self.docs:
            if case .some(txt) = p.text:
                var doc = self.docs[p.uri].copy()
                var ver = doc.version
                doc.refresh_text_tracked(
                    txt, ver, False, 0, 0, String("")
                )
                _ = self.rctx.update_overlay(doc.file_id, txt)
                var fid = doc.file_id
                self.docs[p.uri] = doc^
                _ = self.scheduler.publish_snapshot(p.uri, fid, Int64(0), txt)
            self._enqueue_or_run_diagnostics(p.uri, force_full=False, outgoing=outgoing)

    def _handle_did_close(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var uri_opt = decode_did_close_uri(msg.doc, msg.params_node)
        if not uri_opt:
            return
        var uri = uri_opt.value()
        if uri in self.docs:
            _ = self.docs.pop(uri)
        var kept = List[String](capacity=len(self.doc_order))
        for i in range(len(self.doc_order)):
            if self.doc_order[i] != uri:
                kept.append(self.doc_order[i])
        self.doc_order = kept^
        self.sem_cache.remove_uri(uri)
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
        if len(events) > 0:
            self._sync_sessions.clear_all()
            if case .some(wp) = self._diag_worker_ptr:
                wp[].invalidate_all()
        for i in range(len(events)):
            if events[i].uri in self.docs:
                self._enqueue_or_run_diagnostics(
                    events[i].uri, force_full=True, outgoing=outgoing
                )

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
        elif msg.method == "workspace/didChangeWatchedFiles":
            self._handle_watched_files(msg, outgoing)
        elif msg.method == "workspace/didChangeConfiguration":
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
            self.initialized = True
            outgoing.append(
                encode_response_result(
                    msg.id,
                    encode_initialize_result(
                        "mojo-lsp-server", String(MO_LSP_V4_VERSION)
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
                        msg.id, ERR_INVALID_PARAMS, String("invalid hover params")
                    )
                )
                return
            var p = td.value().copy()
            var huri = p[0]
            var hpos = p[1]
            if huri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc = self.docs[huri].copy()
            var hov = compute_hover_l1(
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
            var duri = p[0]
            var dpos = p[1]
            if duri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc = self.docs[duri].copy()
            var def_opt = compute_definition_l1(
                duri,
                doc.tree,
                doc.item_tree,
                doc.interner,
                doc.text,
                doc.line_index,
                dpos,
                self.base_image,
                self.rctx,
            )
            if case .some(dt) = def_opt:
                if dt.is_mojoc:
                    if case .some(vuri) = dt.virtual_uri:
                        if case .some(stub) = dt.synthesized_stub:
                            self.virtual_docs[vuri] = stub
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
            var duri = p[0]
            var dpos = p[1]
            if duri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc = self.docs[duri].copy()
            var ws_files = self._collect_workspace_file_docs()
            var def_opt = compute_type_definition(
                doc.text,
                doc.line_index,
                dpos,
                doc.tree,
                doc.item_tree,
                doc.interner,
                ws_files,
                self.base_image,
            )
            if case .some(dt) = def_opt:
                if dt.is_mojoc:
                    if case .some(vuri) = dt.virtual_uri:
                        if case .some(stub) = dt.synthesized_stub:
                            self.virtual_docs[vuri] = stub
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
            var duri = p[0]
            var dpos = p[1]
            if duri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc = self.docs[duri].copy()
            var ws_files = self._collect_workspace_file_docs()
            var impls = compute_implementation(
                doc.text,
                doc.line_index,
                dpos,
                ws_files,
                self.base_image,
            )
            var w = JsonWriter(capacity=len(impls) * 160 + 8)
            w.write_raw_lit("[")
            for ii in range(len(impls)):
                if ii > 0:
                    w.write_raw_lit(",")
                if impls[ii].is_mojoc:
                    if case .some(vuri) = impls[ii].virtual_uri:
                        if case .some(stub) = impls[ii].synthesized_stub:
                            self.virtual_docs[vuri] = stub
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
            var uri = uri_opt.value()
            if uri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc = self.docs[uri].copy()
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
                    var d = self.docs[u].copy()
                    var fs = collect_file_workspace_symbols(
                        u, d.tree, d.item_tree, d.interner, d.text, d.line_index
                    )
                    for j in range(len(fs)):
                        entries.append(fs[j].copy())
            var matched = compute_workspace_symbols(
                query, entries, self.base_image
            )
            outgoing.append(
                encode_response_result(msg.id, encode_workspace_symbols(matched))
            )
            return

        if msg.method == "textDocument/foldingRange":
            var uri_opt = decode_text_doc_uri(msg.doc, msg.params_node)
            if not uri_opt:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var uri = uri_opt.value()
            if uri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc = self.docs[uri].copy()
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
            var suri = sp[0]
            if suri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc = self.docs[suri].copy()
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
            var uri = uri_opt.value()
            if uri not in self.docs:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var doc = self.docs[uri].copy()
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
            if dp.uri not in self.docs:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var doc = self.docs[dp.uri].copy()
            var dres = self.sem_cache.compute_delta(
                dp.uri, dp.previous_result_id, doc.tree, doc.text, doc.line_index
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
            if rp.uri not in self.docs:
                outgoing.append(
                    encode_response_result(msg.id, String('{"data":[]}'))
                )
                return
            var doc = self.docs[rp.uri].copy()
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
            if dp.uri not in self.docs:
                outgoing.append(
                    encode_response_result(
                        msg.id,
                        encode_document_diagnostic_full(
                            String("empty"), List[LspDiagnostic]()
                        ),
                    )
                )
                return
            var doc = self.docs[dp.uri].copy()
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wait_uri_gen(dp.uri, doc.diag_gen)
                self._drain_async_diag_results()
                if dp.uri in self.docs:
                    doc = self.docs[dp.uri].copy()
            var rid = doc.last_diag_result.result_id
            if (
                dp.previous_result_id
                and dp.previous_result_id.value() == rid
            ):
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
                prev_map[wp.previous_result_ids[i].uri] = (
                    wp.previous_result_ids[i].value
                )
            var reports = List[WorkspaceDocumentDiagnosticReport]()
            for i in range(len(self.doc_order)):
                var u = self.doc_order[i]
                if u in self.docs:
                    var doc = self.docs[u].copy()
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
            if cp.uri not in self.docs:
                outgoing.append(
                    encode_response_result(
                        msg.id, String('{"isIncomplete":false,"items":[]}')
                    )
                )
                return
            self.last_completion_uri = cp.uri.copy()
            var doc = self.docs[cp.uri].copy()
            var hooks = self._completion_hooks()
            var clist = compute_completions(
                doc.file_path,
                doc.text,
                doc.line_index,
                cp.position,
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.comp_cache,
                self.base_image,
                None,
                hooks,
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
            if self.last_completion_uri in self.docs:
                var doc = self.docs[self.last_completion_uri].copy()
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
            else:
                var empty_tree = parse_source(String(""), PARSE_FULL)
                var empty_int = StringInterner()
                var empty_items = extract_item_tree_from_tree(
                    FileId(UInt32(0)), empty_tree, empty_int
                )
                var resolved = resolve_completion_item(
                    item,
                    String(""),
                    empty_tree,
                    empty_items,
                    empty_int,
                    self.base_image,
                )
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_completion_item(resolved)
                    )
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
            if p[0] not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc = self.docs[p[0]].copy()
            var sh_opt = compute_signature_help(
                doc.text,
                doc.line_index,
                p[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.base_image,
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
            if p[0] not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc = self.docs[p[0]].copy()
            var hints = compute_inlay_hints(
                doc.text,
                doc.line_index,
                p[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.base_image,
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
            if rp.uri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc = self.docs[rp.uri].copy()
            var ws_files = self._collect_workspace_file_docs()
            var mentions = build_mention_index_snapshot(ws_files)
            var locs = compute_workspace_references(
                rp.uri,
                doc.text,
                doc.line_index,
                rp.position,
                ws_files,
                rp.include_declaration,
                Optional(mentions^),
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
            if p[0] not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("[]")))
                return
            var doc = self.docs[p[0]].copy()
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
            if p[0] not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc = self.docs[p[0]].copy()
            var pr_opt = prepare_rename(
                doc.text,
                doc.line_index,
                p[1],
                doc.tree,
                doc.item_tree,
                doc.interner,
                self.base_image,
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
                        msg.id, ERR_INVALID_PARAMS, String("invalid rename params")
                    )
                )
                return
            var rn = rn_opt.value().copy()
            if rn.uri not in self.docs:
                outgoing.append(encode_response_result(msg.id, String("null")))
                return
            var doc = self.docs[rn.uri].copy()
            var ws_files = self._collect_workspace_file_docs()
            var mentions = build_mention_index_snapshot(ws_files)
            var rres = compute_rename(
                rn.uri,
                doc.text,
                doc.line_index,
                rn.position,
                rn.new_name,
                ws_files,
                self.base_image,
                Optional(mentions^),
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
            var doc = self.docs[doc_uri].copy()
            var client_diags = self._decode_client_diagnostics(
                msg.doc, msg.params_node, doc.file_path
            )
            var actions = (
                compute_code_actions(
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
                )
                if len(client_diags) > 0
                else compute_code_actions(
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
            )
            outgoing.append(
                encode_response_result(msg.id, encode_code_actions(actions))
            )
            return

        if msg.method == "$/sync":
            if case .some(wp) = self._diag_worker_ptr:
                wp[].wait_all_idle()
                self._drain_async_diag_results()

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
                msg.error_message
                if msg.error_message.byte_length() > 0
                else String("invalid JSON-RPC message")
            )
            _log_stderr("error", String("<decode>"), String("-"), emsg)
            var code = (
                ERR_PARSE_ERROR
                if msg.kind == RpcMessageKind.parse_error
                else ERR_INVALID_REQUEST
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
        _ = self.scheduler.finish_request(id_key)
        return outgoing^

    def run_stdio(mut self, record_path: String = "") raises -> Int:
        """Run the non-blocking `perno` `AsyncPipe` stdio JSON-RPC event loop."""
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
                            String("Transport error: unexpected EOF before shutdown"),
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
    """Entrypoint helper for `cmd/mo_lsp_v4_cli.mojo`."""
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
        print("mo-lsp-v4", MO_LSP_V4_VERSION, flush=True)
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
