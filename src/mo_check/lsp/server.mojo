"""Stateful JSON-RPC 2.0 `LspServer` event loop and dispatcher over `WorkspaceDb` + `LspQueryApi`."""

from std.collections import Dict, List, Optional, Set
from std.os.path import isdir, join
from std.sys import argv, stderr
from mo_check.driver.checker import CheckerConfig
from mo_check.eval.comptime_ffi import ComptimeFFIPolicy
from mo_check.eval.target_env import TargetDescriptor
from mo_check.ir.sync import CancelToken
from mo_check.query.lsp_api import LspQueryApi
from mo_check.query.types import LspDiagnostic
from mo_check.vfs.fs import FsEntryKind
from mo_check.vfs.store import VfsStore
from mo_check.workspace.db import WorkspaceDb
from .json import JsonDoc, JsonKind
from .protocol import (
    DecodedRpcMessage,
    ERR_INTERNAL_ERROR,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    ERR_REQUEST_CANCELLED,
    ERR_SERVER_NOT_INITIALIZED,
    JsonRpcId,
    RpcMessageKind,
    apply_content_changes,
    decode_cancel_id,
    decode_did_change_params,
    decode_did_close_uri,
    decode_did_open_params,
    decode_initialize_roots,
    decode_jsonrpc_message,
    decode_text_doc_position,
    decode_watched_file_events,
    encode_completion_items,
    encode_definition,
    encode_hover,
    encode_initialize_result,
    encode_publish_diagnostics,
    encode_references,
    encode_response_error,
    encode_response_result,
    encode_signature_help,
    encode_virtual_document,
    uri_to_fs_path,
)
from .transport import StdioTransport, TransportStatus

comptime MO_LSP_VERSION: StaticString = "0.1.0"


@fieldwise_init
struct OpenDocState(Copyable, Movable):
    """Per-open-document editor buffer and diagnostic digest tracking."""

    var uri: String
    var canonical_path: String
    var text: String
    var version: Optional[Int64]
    var last_diag_digest: UInt64
    var has_published_diag: Bool


@fieldwise_init
struct LspCliConfig(Copyable, Movable):
    """Parsed CLI options for `bin/mo-lsp`."""

    var include_roots: List[String]
    var target_triple: String
    var disable_prebuilt_packages: Bool
    var show_help: Bool
    var show_version: Bool

    def __init__(out self):
        self.include_roots = List[String]()
        self.target_triple = String("")
        self.disable_prebuilt_packages = False
        self.show_help = False
        self.show_version = False


@fieldwise_init
struct LspCliParseResult(Copyable, Movable):
    """Result of parsing `bin/mo-lsp` command-line arguments."""

    var ok: Bool
    var exit_code: Int
    var error_message: String
    var config: LspCliConfig


def lsp_usage_text() -> String:
    return (
        "Usage: mo-lsp [options]\n\n"
        "Options:\n"
        "  -I <dir>                      Add module search root (repeatable)\n"
        "  --target <triple>             Compilation target triple\n"
        "  --disable-prebuilt-packages   Disable precompiled .mojoc/.mojopkg"
        " lookup\n"
        "  -V, --version                 Print version and exit\n"
        "  -h, --help                    Show this help message and exit\n"
    )


def parse_lsp_cli_args(args: List[String]) -> LspCliParseResult:
    """Parse CLI arguments for `bin/mo-lsp`."""
    var cfg = LspCliConfig()
    var i = 0
    var n = len(args)
    while i < n:
        var arg = args[i]
        if arg == "-h" or arg == "--help":
            cfg.show_help = True
            i += 1
            continue
        if arg == "-V" or arg == "--version":
            cfg.show_version = True
            i += 1
            continue
        if arg == "--disable-prebuilt-packages":
            cfg.disable_prebuilt_packages = True
            i += 1
            continue
        if arg == "-I" or arg.startswith("-I"):
            var val: String
            if arg.byte_length() > 2:
                val = String(arg[byte=2:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1].copy()
                i += 2
            else:
                return LspCliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for option -I"),
                    LspCliConfig(),
                )
            if val.byte_length() == 0:
                return LspCliParseResult(
                    False,
                    2,
                    String("mo-lsp: empty value for option -I"),
                    LspCliConfig(),
                )
            cfg.include_roots.append(val^)
            continue
        if arg == "--target" or arg.startswith("--target="):
            var val: String
            if arg.startswith("--target="):
                val = String(arg[byte=9:])
                i += 1
            elif i + 1 < n:
                val = args[i + 1].copy()
                i += 2
            else:
                return LspCliParseResult(
                    False,
                    2,
                    String("mo-lsp: missing value for option --target"),
                    LspCliConfig(),
                )
            if TargetDescriptor.from_triple(val) is None:
                return LspCliParseResult(
                    False,
                    2,
                    String(
                        "mo-lsp: invalid --target triple '",
                        val,
                        "' (supported: ",
                        TargetDescriptor.supported_triples_summary(),
                        ")",
                    ),
                    LspCliConfig(),
                )
            cfg.target_triple = val^
            continue
        return LspCliParseResult(
            False,
            2,
            String("mo-lsp: unknown option: ", arg),
            LspCliConfig(),
        )
    return LspCliParseResult(True, 0, String(""), cfg^)


def build_lsp_checker_config(cli_cfg: LspCliConfig) -> CheckerConfig:
    """Build a `CheckerConfig` with `ComptimeFFIPolicy.disabled_lsp` forced ON.
    """
    var cfg = CheckerConfig()
    cfg.include_roots = cli_cfg.include_roots.copy()
    cfg.target_triple = cli_cfg.target_triple.copy()
    cfg.disable_prebuilt_packages = cli_cfg.disable_prebuilt_packages
    cfg.allow_comptime_ffi = False
    cfg.ffi_policy = ComptimeFFIPolicy.disabled_lsp
    return cfg^


struct LspServer(Movable):
    """Stateful JSON-RPC 2.0 LSP server over `WorkspaceDb` and `LspQueryApi`.

    Enforces `ComptimeFFIPolicy.disabled_lsp`, `diag_digest` notification dedup,
    UTF-16 incremental `didChange` patching, `$/cancelRequest` cancellation,
    `workspace/didChangeWatchedFiles` invalidation, and `mojoc://` virtual stubs.
    """

    var db: WorkspaceDb
    var initialized: Bool
    var shutdown_requested: Bool
    var exit_requested: Bool
    var exit_code: Int
    var open_docs: Dict[String, OpenDocState]
    var open_doc_order: List[String]
    var virtual_docs: Dict[String, String]
    var cancelled_ids: Set[String]
    var active_tokens: Dict[String, CancelToken]

    @inline(.never)
    def __init__(
        out self,
        var config: CheckerConfig = CheckerConfig(),
        var vfs: VfsStore = VfsStore(),
    ):
        config.allow_comptime_ffi = False
        config.ffi_policy = ComptimeFFIPolicy.disabled_lsp
        self.db = WorkspaceDb(config^, vfs^)
        self.initialized = False
        self.shutdown_requested = False
        self.exit_requested = False
        self.exit_code = 1
        self.open_docs = Dict[String, OpenDocState]()
        self.open_doc_order = List[String]()
        self.virtual_docs = Dict[String, String]()
        self.cancelled_ids = Set[String]()
        self.active_tokens = Dict[String, CancelToken]()

    def _add_include_root_if_missing(mut self, root: String):
        if root.byte_length() == 0:
            return
        for i in range(len(self.db.config.include_roots)):
            if self.db.config.include_roots[i] == root:
                return
        self.db.config.include_roots.append(root.copy())
        if self.db._base_loaded:
            self.db._dm.pg.auto_import_dirs.append(root.copy())

    def _remove_missing_file_from_db(mut self, canon: String):
        """Safely detach a deleted/non-existent file from `WorkspaceDb` tracking
        while invalidating all dependent open files."""
        var dirty = self.db.reverse_deps.bfs_dirty_closure_single(canon)
        self.db.sig_revision += 1
        for df in dirty:
            if df != canon:
                self.db._pending_sig_dirty.add(df.copy())
                self.db._pending_body_dirty.discard(df)
                self.db._evict_artifact(df)

        self.db._pending_sig_dirty.discard(canon)
        self.db._pending_body_dirty.discard(canon)
        self.db._evict_artifact(canon)
        self.db._workspace_file_set.discard(canon)
        var kept = List[String](capacity=len(self.db._workspace_files))
        for i in range(len(self.db._workspace_files)):
            if self.db._workspace_files[i] != canon:
                kept.append(self.db._workspace_files[i].copy())
        self.db._workspace_files = kept^
        if canon in self.db._last_snapshots:
            try:
                _ = self.db._last_snapshots.pop(canon)
            except:
                pass

    @inline(.never)
    def _publish_diagnostics_for_doc(
        mut self,
        canon: String,
        mut outgoing: List[String],
        force_publish: Bool = False,
    ):
        var doc_opt = self.open_docs.find(canon)
        if not doc_opt:
            return
        var doc_state = doc_opt.take()
        var uri = doc_state.uri.copy()
        var ver = doc_state.version
        var prev_digest = doc_state.last_diag_digest
        var had_pub = doc_state.has_published_diag
        try:
            var res = LspQueryApi.diagnostics(self.db, canon)
            if res.cancelled:
                return
            if not force_publish and had_pub and res.diag_digest == prev_digest:
                return
            doc_state.last_diag_digest = res.diag_digest
            doc_state.has_published_diag = True
            self.open_docs[canon] = doc_state^
            outgoing.append(
                encode_publish_diagnostics(uri, res.diagnostics, ver)
            )
        except:
            pass

    @inline(.never)
    def _republish_affected_open_docs(
        mut self, exclude_canon: String, mut outgoing: List[String]
    ):
        for i in range(len(self.open_doc_order)):
            var fp = self.open_doc_order[i]
            if fp == exclude_canon:
                continue
            var doc_opt = self.open_docs.find(fp)
            if not doc_opt:
                continue
            var doc_state = doc_opt.take()
            var needs_pub = (
                fp in self.db._pending_sig_dirty
                or fp in self.db._pending_body_dirty
                or not doc_state.has_published_diag
            )
            if not needs_pub:
                if case .some(art) = self.db.get_artifact(fp):
                    if art.get().diag_digest != doc_state.last_diag_digest:
                        needs_pub = True
                else:
                    needs_pub = True
            if needs_pub:
                self._publish_diagnostics_for_doc(fp, outgoing, False)

    def _handle_initialize(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ):
        self.db.config.allow_comptime_ffi = False
        self.db.config.ffi_policy = ComptimeFFIPolicy.disabled_lsp
        var roots = decode_initialize_roots(msg.doc, msg.params_node)
        for i in range(len(roots)):
            self._add_include_root_if_missing(roots[i])
            var src_sub = join(roots[i], "src")
            if isdir(src_sub):
                self._add_include_root_if_missing(src_sub)
        self.initialized = True
        var res_json = encode_initialize_result(
            String("mo-lsp"), String(MO_LSP_VERSION)
        )
        outgoing.append(encode_response_result(msg.id, res_json))

    def _handle_did_open(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ):
        var p_opt = decode_did_open_params(msg.doc, msg.params_node)
        if not p_opt:
            return
        var p = p_opt.take()
        var path_opt = uri_to_fs_path(p.uri)
        if not path_opt:
            return
        var path = path_opt.take()
        var canon = self.db.vfs.canonical_path(path)
        if canon not in self.open_docs:
            self.open_doc_order.append(canon.copy())
        self.open_docs[canon] = OpenDocState(
            uri=p.uri.copy(),
            canonical_path=canon.copy(),
            text=p.text.copy(),
            version=p.version,
            last_diag_digest=UInt64(0),
            has_published_diag=False,
        )
        _ = self.db.set_file_overlay(canon, p.text)
        self._publish_diagnostics_for_doc(canon, outgoing, force_publish=True)
        self._republish_affected_open_docs(canon, outgoing)

    def _handle_did_change(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ):
        var p_opt = decode_did_change_params(msg.doc, msg.params_node)
        if not p_opt:
            return
        var p = p_opt.take()
        var path_opt = uri_to_fs_path(p.uri)
        if not path_opt:
            return
        var canon = self.db.vfs.canonical_path(path_opt.take())
        var cur_text = String("")
        var doc_state: OpenDocState
        if case .some(existing) = self.open_docs.find(canon):
            doc_state = existing.copy()
            cur_text = doc_state.text.copy()
        else:
            try:
                cur_text = self.db.vfs.read_text(canon)
            except:
                pass
            self.open_doc_order.append(canon.copy())
            doc_state = OpenDocState(
                uri=p.uri.copy(),
                canonical_path=canon.copy(),
                text=cur_text.copy(),
                version=p.version,
                last_diag_digest=UInt64(0),
                has_published_diag=False,
            )

        var new_text = apply_content_changes(cur_text, p.changes)
        doc_state.text = new_text.copy()
        doc_state.version = p.version
        self.open_docs[canon] = doc_state^
        _ = self.db.set_file_overlay(canon, new_text)
        self._publish_diagnostics_for_doc(canon, outgoing, force_publish=False)
        self._republish_affected_open_docs(canon, outgoing)

    def _handle_did_close(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ):
        var uri_opt = decode_did_close_uri(msg.doc, msg.params_node)
        if not uri_opt:
            return
        var uri = uri_opt.take()
        var path_opt = uri_to_fs_path(uri)
        if not path_opt:
            return
        var canon = self.db.vfs.canonical_path(path_opt.take())
        if canon in self.open_docs:
            try:
                _ = self.open_docs.pop(canon)
            except:
                pass
        var kept_order = List[String](capacity=len(self.open_doc_order))
        for i in range(len(self.open_doc_order)):
            if self.open_doc_order[i] != canon:
                kept_order.append(self.open_doc_order[i].copy())
        self.open_doc_order = kept_order^

        # Always clear editor diagnostics on close
        outgoing.append(
            encode_publish_diagnostics(uri, List[LspDiagnostic](), None)
        )

        _ = self.db.vfs.clear_overlay(canon)
        if self.db.vfs.stat_kind(canon) == FsEntryKind.missing:
            self._remove_missing_file_from_db(canon)
        else:
            _ = self.db.clear_file_overlay(canon)
        self._republish_affected_open_docs(canon, outgoing)

    def _handle_watched_files(
        mut self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ):
        var events = decode_watched_file_events(msg.doc, msg.params_node)
        for i in range(len(events)):
            var path_opt = uri_to_fs_path(events[i].uri)
            if not path_opt:
                continue
            var canon = self.db.vfs.canonical_path(path_opt.take())
            if canon in self.open_docs:
                # Open editor overlay shadows disk changes
                continue
            _ = self.db.vfs.invalidate_path(canon)
            if (
                events[i].change_type == 3
                or self.db.vfs.stat_kind(canon) == FsEntryKind.missing
            ):
                self._remove_missing_file_from_db(canon)
            else:
                _ = self.db.clear_file_overlay(canon)
        self._republish_affected_open_docs(String(""), outgoing)

    def _handle_cancel_request(mut self, msg: DecodedRpcMessage):
        var cid = decode_cancel_id(msg.doc, msg.params_node)
        if not cid.is_present():
            return
        var key = cid.to_key()
        self.cancelled_ids.add(key.copy())
        if case .some(tok) = self.active_tokens.find(key):
            tok.cancel()

    def _handle_virtual_document(
        self, msg: DecodedRpcMessage, mut outgoing: List[String]
    ):
        var uri_opt: Optional[String] = None
        if msg.doc.kind_of(msg.params_node) == JsonKind.object:
            uri_opt = msg.doc.obj_get_string(msg.params_node, "uri")
            if not uri_opt:
                if case .some(td) = msg.doc.obj_get(
                    msg.params_node, "textDocument"
                ):
                    uri_opt = msg.doc.obj_get_string(td, "uri")
        if not uri_opt:
            outgoing.append(
                encode_response_error(
                    msg.id,
                    ERR_INVALID_PARAMS,
                    String(
                        "expected 'uri' parameter for mo-lsp/virtualDocument"
                    ),
                )
            )
            return
        var uri = uri_opt.take()
        if case .some(stub) = self.virtual_docs.find(uri):
            outgoing.append(
                encode_response_result(
                    msg.id, encode_virtual_document(uri, stub)
                )
            )
        else:
            outgoing.append(encode_response_result(msg.id, String("null")))

    @inline(.never)
    def _dispatch_query_request(
        mut self,
        msg: DecodedRpcMessage,
        tok: CancelToken,
        mut outgoing: List[String],
    ):
        if tok.is_cancelled():
            outgoing.append(
                encode_response_error(
                    msg.id, ERR_REQUEST_CANCELLED, String("Request cancelled")
                )
            )
            return

        if msg.method == "mo-lsp/virtualDocument":
            self._handle_virtual_document(msg, outgoing)
            return

        var pos_req = decode_text_doc_position(msg.doc, msg.params_node)
        if not pos_req:
            outgoing.append(
                encode_response_error(
                    msg.id,
                    ERR_INVALID_PARAMS,
                    String("invalid textDocument/position parameters"),
                )
            )
            return
        var uri = pos_req.value()[0].copy()
        var pos = pos_req.value()[1]
        var path_opt = uri_to_fs_path(uri)
        if not path_opt:
            outgoing.append(encode_response_result(msg.id, String("null")))
            return
        var path = path_opt.take()

        try:
            if msg.method == "textDocument/hover":
                var hov = LspQueryApi.hover(self.db, path, pos, cancel=tok)
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("Request cancelled"),
                        )
                    )
                    return
                if case .some(h) = hov:
                    outgoing.append(
                        encode_response_result(msg.id, encode_hover(h))
                    )
                else:
                    outgoing.append(
                        encode_response_result(msg.id, String("null"))
                    )
                return

            if msg.method == "textDocument/definition":
                var def_opt = LspQueryApi.goto_definition(
                    self.db, path, pos, cancel=tok
                )
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("Request cancelled"),
                        )
                    )
                    return
                if case .some(d) = def_opt:
                    if d.is_mojoc:
                        if case .some(vuri) = d.virtual_uri:
                            if case .some(stub) = d.synthesized_stub:
                                self.virtual_docs[vuri] = stub.copy()
                    outgoing.append(
                        encode_response_result(msg.id, encode_definition(d))
                    )
                else:
                    outgoing.append(
                        encode_response_result(msg.id, String("null"))
                    )
                return

            if msg.method == "textDocument/references":
                var inc_decl = True
                if case .some(ctx_id) = msg.doc.obj_get(
                    msg.params_node, "context"
                ):
                    inc_decl = msg.doc.obj_get_bool(
                        ctx_id, "includeDeclaration"
                    ).or_else(True)
                var locs = LspQueryApi.references(
                    self.db, path, pos, include_decl=inc_decl, cancel=tok
                )
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("Request cancelled"),
                        )
                    )
                    return
                outgoing.append(
                    encode_response_result(msg.id, encode_references(locs))
                )
                return

            if msg.method == "textDocument/completion":
                var items = LspQueryApi.completion(
                    self.db, path, pos, cancel=tok
                )
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("Request cancelled"),
                        )
                    )
                    return
                outgoing.append(
                    encode_response_result(
                        msg.id, encode_completion_items(items)
                    )
                )
                return

            if msg.method == "textDocument/signatureHelp":
                var sh = LspQueryApi.signature_help(
                    self.db, path, pos, cancel=tok
                )
                if tok.is_cancelled():
                    outgoing.append(
                        encode_response_error(
                            msg.id,
                            ERR_REQUEST_CANCELLED,
                            String("Request cancelled"),
                        )
                    )
                    return
                if case .some(s) = sh:
                    outgoing.append(
                        encode_response_result(msg.id, encode_signature_help(s))
                    )
                else:
                    outgoing.append(
                        encode_response_result(msg.id, String("null"))
                    )
                return

            outgoing.append(
                encode_response_error(
                    msg.id,
                    ERR_METHOD_NOT_FOUND,
                    String("method not found: ", msg.method),
                )
            )
        except e:
            outgoing.append(
                encode_response_error(
                    msg.id,
                    ERR_INTERNAL_ERROR,
                    String("internal LSP error: ", e),
                )
            )

    @inline(.never)
    def handle_message_with_token(
        mut self, payload: String, cancel: CancelToken
    ) -> List[String]:
        """Dispatch one JSON-RPC 2.0 payload using an explicit `CancelToken`."""
        var outgoing = List[String]()
        var msg = decode_jsonrpc_message(payload)

        if msg.kind == RpcMessageKind.parse_error:
            outgoing.append(
                encode_response_error(
                    JsonRpcId.none(), ERR_PARSE_ERROR, msg.error_message
                )
            )
            return outgoing^
        if msg.kind == RpcMessageKind.invalid_request:
            outgoing.append(
                encode_response_error(
                    msg.id, ERR_INVALID_REQUEST, msg.error_message
                )
            )
            return outgoing^
        if msg.kind == RpcMessageKind.response:
            return outgoing^

        if msg.method == "exit":
            self.exit_requested = True
            self.exit_code = 0 if self.shutdown_requested else 1
            return outgoing^

        if msg.method == "$/cancelRequest":
            self._handle_cancel_request(msg)
            return outgoing^

        if msg.method == "initialize":
            self._handle_initialize(msg, outgoing)
            return outgoing^

        if msg.method == "initialized":
            return outgoing^

        if msg.method == "shutdown":
            self.shutdown_requested = True
            if msg.kind == RpcMessageKind.request:
                outgoing.append(encode_response_result(msg.id, String("null")))
            return outgoing^

        if self.shutdown_requested:
            if msg.kind == RpcMessageKind.request:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_INVALID_REQUEST,
                        String("server is shutting down"),
                    )
                )
            return outgoing^

        if not self.initialized:
            if msg.kind == RpcMessageKind.request:
                outgoing.append(
                    encode_response_error(
                        msg.id,
                        ERR_SERVER_NOT_INITIALIZED,
                        String("server not initialized"),
                    )
                )
            return outgoing^

        if msg.kind == RpcMessageKind.notification:
            if msg.method == "textDocument/didOpen":
                self._handle_did_open(msg, outgoing)
            elif msg.method == "textDocument/didChange":
                self._handle_did_change(msg, outgoing)
            elif msg.method == "textDocument/didClose":
                self._handle_did_close(msg, outgoing)
            elif msg.method == "workspace/didChangeWatchedFiles":
                self._handle_watched_files(msg, outgoing)
            return outgoing^

        # Request dispatch with cancellation check
        var id_key = msg.id.to_key()
        var tok = cancel
        if not tok.enabled:
            tok = self.db.spawn_cancel_token()
        if id_key.byte_length() > 0 and id_key in self.cancelled_ids:
            self.cancelled_ids.discard(id_key)
            tok.cancel()
        if id_key.byte_length() > 0:
            self.active_tokens[id_key] = tok

        self._dispatch_query_request(msg, tok, outgoing)

        if id_key.byte_length() > 0 and id_key in self.active_tokens:
            try:
                _ = self.active_tokens.pop(id_key)
            except:
                pass
        return outgoing^

    def handle_message(mut self, payload: String) -> List[String]:
        """Dispatch one JSON-RPC 2.0 message and return all outgoing JSON payloads.
        """
        return self.handle_message_with_token(payload, CancelToken.none())

    @inline(.never)
    def run_stdio(mut self) -> Int:
        """Run the blocking LSP JSON-RPC 2.0 event loop over stdin/stdout."""
        var transport = StdioTransport(0, 1)
        while not self.exit_requested:
            var res = transport.read_message()
            if res.status == TransportStatus.eof:
                self.exit_code = 0 if self.shutdown_requested else 1
                break
            if res.status == TransportStatus.error:
                var err_reply = encode_response_error(
                    JsonRpcId.none(), ERR_PARSE_ERROR, res.error_message
                )
                if not transport.write_message(err_reply):
                    self.exit_code = 1
                    break
                continue
            var outgoing = self.handle_message(res.payload)
            for i in range(len(outgoing)):
                if not transport.write_message(outgoing[i]):
                    self.exit_requested = True
                    self.exit_code = 1
                    break
        return self.exit_code


def run_lsp_cli() -> Int:
    """Entrypoint helper for `cmd/mo_lsp_cli.mojo`."""
    var raw_args = argv()
    var args = List[String]()
    for i in range(1, len(raw_args)):
        args.append(String(raw_args[i]))

    var parsed = parse_lsp_cli_args(args)
    if not parsed.ok:
        print(parsed.error_message, file=stderr, flush=True)
        return parsed.exit_code
    if parsed.config.show_help:
        print(lsp_usage_text(), end="", flush=True)
        return 0
    if parsed.config.show_version:
        print("mo-lsp", MO_LSP_VERSION, flush=True)
        return 0

    var checker_cfg = build_lsp_checker_config(parsed.config)
    var server = LspServer(checker_cfg^)
    return server.run_stdio()
