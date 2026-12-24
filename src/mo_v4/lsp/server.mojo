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

from std.collections import Dict, List, Optional
from std.ffi import c_int
from std.memory import MutOpaquePointer
from std.os.path import isdir, join
from std.sys import argv, inlined_assembly, stderr

from mo_v4.base import (
    CancelToken,
    FileId,
    FileLineIndex,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
)
from mo_v4.engine import CheckerConfig, CheckerEngine, load_or_build_base_image
from mo_v4.lsp.completion import (
    CompletionCache,
    CompletionHooks,
    compute_completions,
    resolve_completion_item,
)
from mo_v4.lsp.json import JsonDoc, JsonKind, JsonWriter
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
from mo_v4.syntax import GreenTree, ItemTree, PARSE_FULL, extract_item_tree_from_tree, parse_source
from mo_v4.vfs import OsFileSystem, VfsStore
from perno import FiberIo, RuntimeConfig, run as perno_run
from perno.proactor import DefaultProactor
from perno.spi import ProactorConfig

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
        var sdiags = collect_syntax_diagnostics(
            file_path, self.tree, text, self.line_index
        )
        self.last_diag_result = build_diagnostics_result(file_path, text, sdiags)
        self.last_push_digest = UInt64(0)
        self.has_published = False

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
        var sdiags = collect_syntax_diagnostics(
            self.file_path, self.tree, new_text, self.line_index
        )
        self.last_diag_result = build_diagnostics_result(
            self.file_path, new_text, sdiags
        )


# ---------------------------------------------------------------------------
# `LspServerV4`
# ---------------------------------------------------------------------------


struct LspServerV4(Deinitable, not Movable):
    """Stateful concurrent LSP 3.17 server powered by `perno` + `mo_v4`."""

    var scheduler: LspScheduler
    var rctx: ResolverContext
    var diag_engine: CheckerEngine
    var base_image: Optional[FrozenBaseImage]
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
        var ecfg = CheckerConfig()
        ecfg.include_roots = config.include_roots.copy()
        ecfg.disable_prebuilt_packages = True
        self.diag_engine = CheckerEngine(
            ecfg^, VfsStore(OsFileSystem()), bimg
        )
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

    def _refresh_doc_diagnostics(mut self, uri: String) raises:
        if uri not in self.docs:
            return
        var doc = self.docs[uri].copy()
        var combined = List[LspDiagnostic]()
        var sdiags = collect_syntax_diagnostics(
            doc.file_path, doc.tree, doc.text, doc.line_index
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
        var efid = self.diag_engine.file_id_for_path(doc.file_path)
        var rev = UInt64(doc.version.or_else(Int64(0)))
        var fres = self.diag_engine.check_single_file_text(
            efid, doc.text, rev, doc.file_path
        )
        var order = fres.diags.ordered_deduplicated_indices()
        for oi in range(len(order)):
            ref rec = fres.diags.records[order[oi]]
            if rec.severity == Severity.NOTE:
                continue
            var rng: LspRange
            if rec.span.end_byte > rec.span.start_byte:
                rng = doc.line_index.utf16_range(
                    doc.text, rec.span.start_byte, rec.span.end_byte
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
                    doc.file_path,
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
            doc.file_path, doc.text, doc.line_index, doc.tree, doc.item_tree, doc.interner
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
        doc.last_diag_result = build_diagnostics_result(
            doc.file_path, doc.text, combined
        )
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
        self._refresh_doc_diagnostics(p.uri)
        _ = self.scheduler.publish_snapshot(
            p.uri, fid, p.version.or_else(Int64(0)), p.text
        )
        self._maybe_push_diagnostics(p.uri, outgoing)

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
        var updated = apply_content_changes(doc.text, p.changes)
        var ver_i64 = p.version.or_else(Int64(0))
        doc.refresh_text(updated, p.version)
        _ = self.rctx.update_overlay(doc.file_id, updated)
        var fid = doc.file_id
        self.docs[p.uri] = doc^
        self._refresh_doc_diagnostics(p.uri)
        _ = self.scheduler.publish_snapshot(p.uri, fid, ver_i64, updated)
        _ = self.scheduler.schedule_diag_debounce(p.uri, ver_i64)
        self._maybe_push_diagnostics(p.uri, outgoing)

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
                doc.refresh_text(txt, ver)
                _ = self.rctx.update_overlay(doc.file_id, txt)
                var fid = doc.file_id
                self.docs[p.uri] = doc^
                self._refresh_doc_diagnostics(p.uri)
                _ = self.scheduler.publish_snapshot(p.uri, fid, Int64(0), txt)
            self._maybe_push_diagnostics(p.uri, outgoing)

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
        outgoing.append(
            encode_publish_diagnostics(uri, List[LspDiagnostic](), None)
        )

    def _handle_watched_files(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ) raises:
        var events = decode_watched_file_events(msg.doc, msg.params_node)
        for i in range(len(events)):
            if events[i].uri in self.docs:
                self._maybe_push_diagnostics(events[i].uri, outgoing)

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
                    self.diag_engine.resolver.add_include_root(roots[i])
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
        ) raises {imm srv_ptr, imm rec_ptr} -> Int:
            var reader, writer = open_async_stdio()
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
                    writer.write_message(io, err_reply)
                    continue
                rec_ptr[].record_payload(res.payload)
                srv_ptr[]._pending_payload = res.payload.copy()

                def _dispatch() {imm srv_ptr} -> List[String]:
                    var p = srv_ptr[]._pending_payload.copy()
                    return srv_ptr[].handle_message(p)

                # Run semantic/overload checks on an OS thread stack rather than
                # the 64 KiB fiber stack while awaiting completion synchronously.
                var outgoing = io.spawn_blocking(_dispatch)
                for i in range(len(outgoing)):
                    writer.write_message(io, outgoing[i])
            return srv_ptr[].exit_code

        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](srv_ptr.unsafe_bitcast[NoneType]())
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](rec_ptr.unsafe_bitcast[NoneType]())
        var code = perno_run(_stdio_loop, config=cfg)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](srv_ptr.unsafe_bitcast[NoneType]())
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](rec_ptr.unsafe_bitcast[NoneType]())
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
