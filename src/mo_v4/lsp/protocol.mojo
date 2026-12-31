"""Complete LSP 3.17 protocol types, JSON-RPC 2.0 codecs, RFC 3986 `file://` & `mojoc://` URIs, and UTF-16 incremental edits."""

from std.collections import Dict, ImmSpan, List, Optional

from mo_v4.base.ids import DeclId
from mo_v4.base.line_index import FileLineIndex, LspPosition, LspRange
from mo_v4.base.diag import Severity
from mo_v4.lsp.json import (
    JsonDoc,
    JsonKind,
    JsonWriter,
    bytes_to_lossy_utf8,
    write_decimal_i64_bytes,
    write_json_escaped_bytes,
)

# ---------------------------------------------------------------------------- #
# JSON-RPC 2.0 & LSP 3.17 Error Codes
# ---------------------------------------------------------------------------- #

comptime ERR_PARSE_ERROR: Int64 = -32700
comptime ERR_INVALID_REQUEST: Int64 = -32600
comptime ERR_METHOD_NOT_FOUND: Int64 = -32601
comptime ERR_INVALID_PARAMS: Int64 = -32602
comptime ERR_INTERNAL_ERROR: Int64 = -32603
comptime ERR_SERVER_NOT_INITIALIZED: Int64 = -32002
comptime ERR_REQUEST_CANCELLED: Int64 = -32800
comptime ERR_CONTENT_MODIFIED: Int64 = -32801
comptime ERR_SERVER_CANCELLED: Int64 = -32802
comptime ERR_REQUEST_FAILED: Int64 = -32803

comptime REQUEST_CANCELLED: Int64 = ERR_REQUEST_CANCELLED
comptime CONTENT_MODIFIED: Int64 = ERR_CONTENT_MODIFIED

# ---------------------------------------------------------------------------- #
# LSP 3.17 Constants (SymbolKind, HighlightKind, InlayHintKind, SemanticTokens)
# ---------------------------------------------------------------------------- #

comptime LSP_SYM_FILE: Int = 1
comptime LSP_SYM_MODULE: Int = 2
comptime LSP_SYM_NAMESPACE: Int = 3
comptime LSP_SYM_PACKAGE: Int = 4
comptime LSP_SYM_CLASS: Int = 5
comptime LSP_SYM_METHOD: Int = 6
comptime LSP_SYM_PROPERTY: Int = 7
comptime LSP_SYM_FIELD: Int = 8
comptime LSP_SYM_CONSTRUCTOR: Int = 9
comptime LSP_SYM_ENUM: Int = 10
comptime LSP_SYM_INTERFACE: Int = 11
comptime LSP_SYM_FUNCTION: Int = 12
comptime LSP_SYM_VARIABLE: Int = 13
comptime LSP_SYM_CONSTANT: Int = 14
comptime LSP_SYM_STRING: Int = 15
comptime LSP_SYM_NUMBER: Int = 16
comptime LSP_SYM_BOOLEAN: Int = 17
comptime LSP_SYM_ARRAY: Int = 18
comptime LSP_SYM_OBJECT: Int = 19
comptime LSP_SYM_KEY: Int = 20
comptime LSP_SYM_NULL: Int = 21
comptime LSP_SYM_ENUM_MEMBER: Int = 22
comptime LSP_SYM_STRUCT: Int = 23
comptime LSP_SYM_EVENT: Int = 24
comptime LSP_SYM_OPERATOR: Int = 25
comptime LSP_SYM_TYPE_PARAMETER: Int = 26

comptime LSP_HIGHLIGHT_TEXT: Int = 1
comptime LSP_HIGHLIGHT_READ: Int = 2
comptime LSP_HIGHLIGHT_WRITE: Int = 3

comptime LSP_INLAY_TYPE: Int = 1
comptime LSP_INLAY_PARAMETER: Int = 2

comptime LSP_DIAG_TAG_UNNECESSARY: Int = 1
comptime LSP_DIAG_TAG_DEPRECATED: Int = 2

comptime LSP_WATCH_CREATED: Int = 1
comptime LSP_WATCH_CHANGED: Int = 2
comptime LSP_WATCH_DELETED: Int = 3

# Semantic token legend indices matching `default_semantic_tokens_legend()`.
comptime SEM_TOK_NAMESPACE: UInt32 = 0
comptime SEM_TOK_TYPE: UInt32 = 1
comptime SEM_TOK_CLASS: UInt32 = 2
comptime SEM_TOK_ENUM: UInt32 = 3
comptime SEM_TOK_INTERFACE: UInt32 = 4
comptime SEM_TOK_STRUCT: UInt32 = 5
comptime SEM_TOK_TYPE_PARAMETER: UInt32 = 6
comptime SEM_TOK_PARAMETER: UInt32 = 7
comptime SEM_TOK_VARIABLE: UInt32 = 8
comptime SEM_TOK_PROPERTY: UInt32 = 9
comptime SEM_TOK_ENUM_MEMBER: UInt32 = 10
comptime SEM_TOK_EVENT: UInt32 = 11
comptime SEM_TOK_FUNCTION: UInt32 = 12
comptime SEM_TOK_METHOD: UInt32 = 13
comptime SEM_TOK_MACRO: UInt32 = 14
comptime SEM_TOK_KEYWORD: UInt32 = 15
comptime SEM_TOK_MODIFIER: UInt32 = 16
comptime SEM_TOK_COMMENT: UInt32 = 17
comptime SEM_TOK_STRING: UInt32 = 18
comptime SEM_TOK_NUMBER: UInt32 = 19
comptime SEM_TOK_REGEXP: UInt32 = 20
comptime SEM_TOK_OPERATOR: UInt32 = 21
comptime SEM_TOK_DECORATOR: UInt32 = 22

# Semantic token modifier bitmasks matching `default_semantic_tokens_legend()`.
comptime SEM_MOD_DECLARATION: UInt32 = 1 << 0
comptime SEM_MOD_DEFINITION: UInt32 = 1 << 1
comptime SEM_MOD_READONLY: UInt32 = 1 << 2
comptime SEM_MOD_STATIC: UInt32 = 1 << 3
comptime SEM_MOD_DEPRECATED: UInt32 = 1 << 4
comptime SEM_MOD_ABSTRACT: UInt32 = 1 << 5
comptime SEM_MOD_ASYNC: UInt32 = 1 << 6
comptime SEM_MOD_MODIFICATION: UInt32 = 1 << 7
comptime SEM_MOD_DOCUMENTATION: UInt32 = 1 << 8
comptime SEM_MOD_DEFAULT_LIBRARY: UInt32 = 1 << 9

comptime CODE_ACTION_QUICKFIX: StaticString = "quickfix"
comptime CODE_ACTION_REFACTOR: StaticString = "refactor"
comptime CODE_ACTION_REFACTOR_REWRITE: StaticString = "refactor.rewrite"
comptime CODE_ACTION_REFACTOR_EXTRACT: StaticString = "refactor.extract"
comptime CODE_ACTION_FIX_ALL: StaticString = "source.fixAll"
comptime CODE_ACTION_ORGANIZE_IMPORTS: StaticString = "source.organizeImports"

comptime LSP_INSERT_TEXT_PLAIN: Int = 1
comptime LSP_INSERT_TEXT_SNIPPET: Int = 2


# ---------------------------------------------------------------------------- #
# JSON-RPC 2.0 Envelope Types
# ---------------------------------------------------------------------------- #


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
                var buf = List[UInt8](capacity=24)
                buf.append(UInt8(ord("i")))
                buf.append(UInt8(ord(":")))
                write_decimal_i64_bytes(buf, self.int_val)
                return bytes_to_lossy_utf8(ImmSpan(buf))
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

    def write_to(self, mut writer: Some[Writer]):
        match self.kind:
            case .absent:
                writer.write("null")
            case .int_id:
                writer.write(self.int_val)
            case .str_id:
                writer.write('"', self.str_val, '"')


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


# ---------------------------------------------------------------------------- #
# LSP 3.17 Core Feature Value Types
# ---------------------------------------------------------------------------- #


@fieldwise_init
struct LspLocation(Copyable, Equatable, Movable, Writable):
    """Source file path (or URI) and half-open UTF-16 `LspRange`."""

    var file_path: String
    var range: LspRange


@fieldwise_init
struct LspTextEdit(Copyable, Equatable, Movable):
    """Single LSP `TextEdit` replacing `range` with `new_text`."""

    var range: LspRange
    var new_text: String


struct LspWorkspaceEdit(Copyable, Movable):
    """Collection of per-URI `TextEdit` lists for rename / codeAction edits."""

    var uris: List[String]
    var edits: List[List[LspTextEdit]]

    def __init__(out self):
        self.uris = List[String]()
        self.edits = List[List[LspTextEdit]]()

    def add_edit(mut self, uri: String, edit: LspTextEdit):
        for i in range(len(self.uris)):
            if self.uris[i] == uri:
                self.edits[i].append(edit.copy())
                return
        self.uris.append(uri.copy())
        var lst = List[LspTextEdit]()
        lst.append(edit.copy())
        self.edits.append(lst^)

    def is_empty(self) -> Bool:
        return len(self.uris) == 0


@fieldwise_init
struct LspHover(Copyable, Equatable, Movable, Writable):
    """Hover payload combining formatted signature, docstring, and markdown contents.
    """

    var signature: String
    var docstring: Optional[String]
    var value_detail: Optional[String]
    var contents: String
    var range: Optional[LspRange]
    var target_decl: DeclId


@fieldwise_init
struct LspDefinitionTarget(Copyable, Equatable, Movable, Writable):
    """Go-to-definition / typeDefinition / implementation target (`.mojo` or `mojoc://`).
    """

    var location: Optional[LspLocation]
    var virtual_uri: Optional[String]
    var synthesized_stub: Optional[String]
    var is_mojoc: Bool
    var target_decl: DeclId


enum LspCompletionKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """LSP completion item kind."""

    case function
    case method
    case struct_type
    case trait_type
    case enum_type
    case enum_member
    case field
    case variable
    case parameter
    case constant
    case module
    case keyword


struct LspCompletionItem(Copyable, Equatable, Movable):
    """Single completion candidate (supports lazy `completionItem/resolve` via `data_json`).
    """

    var label: String
    var kind: LspCompletionKind
    var detail: String
    var insert_text: String
    var docstring: Optional[String]
    var sort_priority: UInt8
    var filter_text: String
    var data_json: String
    var insert_text_format: Int
    var label_detail: String
    var label_description: String
    var additional_text_edits: List[LspTextEdit]
    var deprecated: Bool
    var commit_characters: List[String]

    def __init__(
        out self,
        label: String,
        kind: LspCompletionKind,
        detail: String = "",
        insert_text: String = "",
        docstring: Optional[String] = None,
        sort_priority: UInt8 = UInt8(5),
        filter_text: String = "",
        data_json: String = "",
        insert_text_format: Int = LSP_INSERT_TEXT_PLAIN,
        label_detail: String = "",
        label_description: String = "",
        additional_text_edits: List[LspTextEdit] = List[LspTextEdit](),
        deprecated: Bool = False,
        commit_characters: List[String] = List[String](),
    ):
        self.label = label.copy()
        self.kind = kind
        self.detail = detail.copy()
        self.insert_text = insert_text.copy()
        self.docstring = docstring.copy()
        self.sort_priority = sort_priority
        self.filter_text = filter_text.copy()
        self.data_json = data_json.copy()
        self.insert_text_format = insert_text_format
        self.label_detail = label_detail.copy()
        self.label_description = label_description.copy()
        self.additional_text_edits = additional_text_edits.copy()
        self.deprecated = deprecated
        self.commit_characters = commit_characters.copy()

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.label != rhs.label
            or self.kind != rhs.kind
            or self.detail != rhs.detail
            or self.insert_text != rhs.insert_text
            or self.docstring != rhs.docstring
            or self.sort_priority != rhs.sort_priority
            or self.filter_text != rhs.filter_text
            or self.data_json != rhs.data_json
            or self.insert_text_format != rhs.insert_text_format
            or self.label_detail != rhs.label_detail
            or self.label_description != rhs.label_description
            or self.deprecated != rhs.deprecated
            or len(self.additional_text_edits) != len(rhs.additional_text_edits)
            or len(self.commit_characters) != len(rhs.commit_characters)
        ):
            return False
        for i in range(len(self.additional_text_edits)):
            if self.additional_text_edits[i] != rhs.additional_text_edits[i]:
                return False
        for i in range(len(self.commit_characters)):
            if self.commit_characters[i] != rhs.commit_characters[i]:
                return False
        return True


@fieldwise_init
struct LspCompletionList(Copyable, Movable):
    """LSP 3.17 `CompletionList`."""

    var is_incomplete: Bool
    var items: List[LspCompletionItem]


@fieldwise_init
struct LspParamInfo(Copyable, Equatable, Movable, Writable):
    """Single parameter descriptor inside an `LspSignatureInfo`."""

    var label: String
    var type_str: String
    var has_default: Bool


@fieldwise_init
struct LspSignatureInfo(Copyable, Equatable, Movable, Writable):
    """One callable overload signature returned by `signatureHelp`."""

    var label: String
    var docstring: Optional[String]
    var parameters: List[LspParamInfo]
    var target_decl: DeclId


@fieldwise_init
struct LspSignatureHelp(Copyable, Equatable, Movable, Writable):
    """Active call signature help with overload set and active parameter index.
    """

    var signatures: List[LspSignatureInfo]
    var active_signature: Int
    var active_parameter: Int


@fieldwise_init
struct LspDiagnosticNote(Copyable, Equatable, Movable, Writable):
    """Secondary diagnostic related information with UTF-16 `LspRange`."""

    var file_path: String
    var range: LspRange
    var message: String


struct LspDiagnostic(Copyable, Equatable, Movable):
    """Single LSP 3.17 diagnostic with UTF-16 `LspRange`, severity, code, tags, and notes.
    """

    var file_path: String
    var range: LspRange
    var severity: Severity
    var code: String
    var message: String
    var notes: List[LspDiagnosticNote]
    var source: String
    var tags: List[Int]
    var category: String

    def __init__(
        out self,
        file_path: String,
        range: LspRange,
        severity: Severity,
        code: String,
        message: String,
        notes: List[LspDiagnosticNote] = List[LspDiagnosticNote](),
        source: String = "mo-lsp",
        tags: List[Int] = List[Int](),
        category: String = "",
    ):
        self.file_path = file_path.copy()
        self.range = range
        self.severity = severity
        self.code = code.copy()
        self.message = message.copy()
        self.notes = notes.copy()
        self.source = source.copy()
        self.tags = tags.copy()
        self.category = category.copy()

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.file_path != rhs.file_path
            or self.range != rhs.range
            or self.severity != rhs.severity
            or self.code != rhs.code
            or self.message != rhs.message
            or self.source != rhs.source
            or self.category != rhs.category
            or len(self.notes) != len(rhs.notes)
            or len(self.tags) != len(rhs.tags)
        ):
            return False
        for i in range(len(self.notes)):
            if self.notes[i] != rhs.notes[i]:
                return False
        for i in range(len(self.tags)):
            if self.tags[i] != rhs.tags[i]:
                return False
        return True


struct LspDiagnosticsResult(Copyable, Movable):
    """Merged, cascade-suppressed, deterministically sorted file diagnostics with `resultId`.
    """

    var file_path: String
    var diagnostics: List[LspDiagnostic]
    var diag_digest: UInt64
    var result_id: String
    var cancelled: Bool

    def __init__(
        out self,
        file_path: String,
        diagnostics: List[LspDiagnostic],
        diag_digest: UInt64,
        result_id: String = "",
        cancelled: Bool = False,
    ):
        self.file_path = file_path.copy()
        self.diagnostics = diagnostics.copy()
        self.diag_digest = diag_digest
        if result_id.byte_length() > 0:
            self.result_id = result_id.copy()
        else:
            var buf = List[UInt8](capacity=20)
            write_decimal_i64_bytes(buf, Int64(diag_digest))
            self.result_id = bytes_to_lossy_utf8(ImmSpan(buf))
        self.cancelled = cancelled


@fieldwise_init
struct WorkspaceDocumentDiagnosticReport(Copyable, Movable):
    """Single item in `workspace/diagnostic` report (`full` or `unchanged`)."""

    var uri: String
    var version: Optional[Int64]
    var result_id: String
    var unchanged: Bool
    var items: List[LspDiagnostic]


@fieldwise_init
struct SemanticTokensLegend(Copyable, Movable):
    """LSP 3.17 `SemanticTokensLegend`."""

    var token_types: List[String]
    var token_modifiers: List[String]


def default_semantic_tokens_legend() -> SemanticTokensLegend:
    """Standard LSP 3.17 semantic token types and modifiers matching `SEM_TOK_*` / `SEM_MOD_*`.
    """
    var types = List[String](capacity=23)
    types.append(String("namespace"))
    types.append(String("type"))
    types.append(String("class"))
    types.append(String("enum"))
    types.append(String("interface"))
    types.append(String("struct"))
    types.append(String("typeParameter"))
    types.append(String("parameter"))
    types.append(String("variable"))
    types.append(String("property"))
    types.append(String("enumMember"))
    types.append(String("event"))
    types.append(String("function"))
    types.append(String("method"))
    types.append(String("macro"))
    types.append(String("keyword"))
    types.append(String("modifier"))
    types.append(String("comment"))
    types.append(String("string"))
    types.append(String("number"))
    types.append(String("regexp"))
    types.append(String("operator"))
    types.append(String("decorator"))

    var mods = List[String](capacity=10)
    mods.append(String("declaration"))
    mods.append(String("definition"))
    mods.append(String("readonly"))
    mods.append(String("static"))
    mods.append(String("deprecated"))
    mods.append(String("abstract"))
    mods.append(String("async"))
    mods.append(String("modification"))
    mods.append(String("documentation"))
    mods.append(String("defaultLibrary"))
    return SemanticTokensLegend(types^, mods^)


@fieldwise_init
struct SemanticTokens(Copyable, Movable):
    """LSP 3.17 `SemanticTokens` payload (5-tuple delta-encoded `UInt32` stream).
    """

    var result_id: Optional[String]
    var data: List[UInt32]


@fieldwise_init
struct SemanticTokensEdit(Copyable, Movable):
    """Single splice edit inside `SemanticTokensDelta`."""

    var start: UInt32
    var delete_count: UInt32
    var data: List[UInt32]


@fieldwise_init
struct SemanticTokensDelta(Copyable, Movable):
    """LSP 3.17 `SemanticTokensDelta` response."""

    var result_id: Optional[String]
    var edits: List[SemanticTokensEdit]


def compute_semantic_tokens_delta(
    prev: List[UInt32], curr: List[UInt32], result_id: String
) -> SemanticTokensDelta:
    """Compute a minimal single-edit `SemanticTokensDelta` transforming `prev` into `curr`.
    """
    var n_prev = len(prev)
    var n_curr = len(curr)
    var min_len = n_prev if n_prev < n_curr else n_curr
    var prefix = 0
    while prefix < min_len and prev[prefix] == curr[prefix]:
        prefix += 1

    if prefix == n_prev and prefix == n_curr:
        return SemanticTokensDelta(
            Optional(result_id.copy()), List[SemanticTokensEdit]()
        )

    var prev_rem = n_prev - prefix
    var curr_rem = n_curr - prefix
    var max_suffix = prev_rem if prev_rem < curr_rem else curr_rem
    var suffix = 0
    while (
        suffix < max_suffix
        and prev[n_prev - 1 - suffix] == curr[n_curr - 1 - suffix]
    ):
        suffix += 1

    var del_count = UInt32(prev_rem - suffix)
    var ins_len = curr_rem - suffix
    var ins = List[UInt32](capacity=ins_len)
    for i in range(prefix, prefix + ins_len):
        ins.append(curr[i])
    var edits = List[SemanticTokensEdit](capacity=1)
    edits.append(SemanticTokensEdit(UInt32(prefix), del_count, ins^))
    return SemanticTokensDelta(Optional(result_id.copy()), edits^)


struct LspDocumentSymbolNode(Copyable, Movable):
    """Single arena-stored hierarchical `DocumentSymbol`."""

    var name: String
    var detail: String
    var kind: Int
    var range: LspRange
    var selection_range: LspRange
    var deprecated: Bool
    var children: List[Int]

    def __init__(
        out self,
        name: String,
        kind: Int,
        range: LspRange,
        selection_range: LspRange,
        detail: String = "",
        deprecated: Bool = False,
    ):
        self.name = name.copy()
        self.detail = detail.copy()
        self.kind = kind
        self.range = range
        self.selection_range = selection_range
        self.deprecated = deprecated
        self.children = List[Int]()


struct DocumentSymbolTree(Copyable, Movable):
    """Arena-backed hierarchical `DocumentSymbol[]` tree (non-recursive value semantics).
    """

    var nodes: List[LspDocumentSymbolNode]
    var roots: List[Int]

    def __init__(out self):
        self.nodes = List[LspDocumentSymbolNode]()
        self.roots = List[Int]()

    def add_symbol(
        mut self,
        name: String,
        kind: Int,
        range: LspRange,
        selection_range: LspRange,
        detail: String = "",
        deprecated: Bool = False,
        parent_idx: Int = -1,
    ) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(
            LspDocumentSymbolNode(
                name, kind, range, selection_range, detail, deprecated
            )
        )
        if parent_idx >= 0 and parent_idx < idx:
            self.nodes[parent_idx].children.append(idx)
        else:
            self.roots.append(idx)
        return idx

    def len(self) -> Int:
        return len(self.nodes)


@fieldwise_init
struct LspWorkspaceSymbol(Copyable, Movable):
    """LSP `SymbolInformation` / `WorkspaceSymbol` entry."""

    var name: String
    var kind: Int
    var location: LspLocation
    var container_name: String


struct LspInlayHintLabelPart(Copyable, Equatable, Movable):
    """Single clickable/tooltip segment inside an LSP 3.17 `InlayHint.label` array.
    """

    var value: String
    var tooltip: Optional[String]
    var location: Optional[LspLocation]

    def __init__(
        out self,
        value: String,
        tooltip: Optional[String] = None,
        location: Optional[LspLocation] = None,
    ):
        self.value = value.copy()
        self.tooltip = tooltip.copy()
        self.location = location.copy()

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.value == rhs.value
            and self.tooltip == rhs.tooltip
            and self.location == rhs.location
        )


struct LspInlayHint(Copyable, Movable):
    """LSP 3.17 `InlayHint` entry."""

    var position: LspPosition
    var label: String
    var kind: Int
    var padding_left: Bool
    var padding_right: Bool
    var tooltip: Optional[String]
    var label_parts: List[LspInlayHintLabelPart]
    var data_json: String

    def __init__(
        out self,
        position: LspPosition,
        label: String,
        kind: Int,
        padding_left: Bool = False,
        padding_right: Bool = False,
        tooltip: Optional[String] = None,
        label_parts: List[LspInlayHintLabelPart] = List[
            LspInlayHintLabelPart
        ](),
        data_json: String = "",
    ):
        self.position = position
        self.label = label.copy()
        self.kind = kind
        self.padding_left = padding_left
        self.padding_right = padding_right
        self.tooltip = tooltip.copy()
        self.label_parts = label_parts.copy()
        self.data_json = data_json.copy()


@fieldwise_init
struct LspDocumentHighlight(Copyable, Equatable, Movable):
    """LSP `DocumentHighlight` entry."""

    var range: LspRange
    var kind: Int


@fieldwise_init
struct LspFoldingRange(Copyable, Movable):
    """LSP `FoldingRange` entry (`kind` is `""`, `"comment"`, `"imports"`, or `"region"`).
    """

    var start_line: UInt32
    var end_line: UInt32
    var start_character: Optional[UInt32]
    var end_character: Optional[UInt32]
    var kind: String


@fieldwise_init
struct LspPrepareRenameResult(Copyable, Movable):
    """LSP `prepareRename` response."""

    var range: LspRange
    var placeholder: String


struct LspCodeAction(Copyable, Movable):
    """LSP 3.17 `CodeAction` entry."""

    var title: String
    var kind: String
    var is_preferred: Bool
    var edit: Optional[LspWorkspaceEdit]
    var command_title: String
    var command_name: String
    var diagnostics: List[LspDiagnostic]

    def __init__(
        out self,
        title: String,
        kind: String = "quickfix",
        is_preferred: Bool = False,
        edit: Optional[LspWorkspaceEdit] = None,
        command_title: String = "",
        command_name: String = "",
        diagnostics: List[LspDiagnostic] = List[LspDiagnostic](),
    ):
        self.title = title.copy()
        self.kind = kind.copy()
        self.is_preferred = is_preferred
        self.edit = edit.copy()
        self.command_title = command_title.copy()
        self.command_name = command_name.copy()
        self.diagnostics = diagnostics.copy()


struct LspCallHierarchyItem(Copyable, Equatable, Movable):
    """LSP 3.17 `CallHierarchyItem`."""

    var name: String
    var kind: Int
    var tags: List[Int]
    var detail: String
    var uri: String
    var range: LspRange
    var selection_range: LspRange
    var data_json: String

    def __init__(
        out self,
        name: String,
        kind: Int,
        uri: String,
        range: LspRange,
        selection_range: LspRange,
        detail: String = "",
        tags: List[Int] = List[Int](),
        data_json: String = "",
    ):
        self.name = name.copy()
        self.kind = kind
        self.tags = tags.copy()
        self.detail = detail.copy()
        self.uri = uri.copy()
        self.range = range
        self.selection_range = selection_range
        self.data_json = data_json.copy()

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.name != rhs.name
            or self.kind != rhs.kind
            or self.detail != rhs.detail
            or self.uri != rhs.uri
            or self.range != rhs.range
            or self.selection_range != rhs.selection_range
            or self.data_json != rhs.data_json
            or len(self.tags) != len(rhs.tags)
        ):
            return False
        for i in range(len(self.tags)):
            if self.tags[i] != rhs.tags[i]:
                return False
        return True


@fieldwise_init
struct LspCallHierarchyIncomingCall(Copyable, Movable):
    """LSP 3.17 `CallHierarchyIncomingCall`."""

    var from_item: LspCallHierarchyItem
    var from_ranges: List[LspRange]


@fieldwise_init
struct LspCallHierarchyOutgoingCall(Copyable, Movable):
    """LSP 3.17 `CallHierarchyOutgoingCall`."""

    var to_item: LspCallHierarchyItem
    var from_ranges: List[LspRange]


struct LspTypeHierarchyItem(Copyable, Equatable, Movable):
    """LSP 3.17 `TypeHierarchyItem`."""

    var name: String
    var kind: Int
    var tags: List[Int]
    var detail: String
    var uri: String
    var range: LspRange
    var selection_range: LspRange
    var data_json: String

    def __init__(
        out self,
        name: String,
        kind: Int,
        uri: String,
        range: LspRange,
        selection_range: LspRange,
        detail: String = "",
        tags: List[Int] = List[Int](),
        data_json: String = "",
    ):
        self.name = name.copy()
        self.kind = kind
        self.tags = tags.copy()
        self.detail = detail.copy()
        self.uri = uri.copy()
        self.range = range
        self.selection_range = selection_range
        self.data_json = data_json.copy()

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.name != rhs.name
            or self.kind != rhs.kind
            or self.detail != rhs.detail
            or self.uri != rhs.uri
            or self.range != rhs.range
            or self.selection_range != rhs.selection_range
            or self.data_json != rhs.data_json
            or len(self.tags) != len(rhs.tags)
        ):
            return False
        for i in range(len(self.tags)):
            if self.tags[i] != rhs.tags[i]:
                return False
        return True


struct LspCommand(Copyable, Equatable, Movable):
    """LSP 3.17 `Command` descriptor (`arguments_json` is a raw JSON array or empty).
    """

    var title: String
    var command: String
    var arguments_json: String

    def __init__(
        out self,
        title: String,
        command: String,
        arguments_json: String = "",
    ):
        self.title = title.copy()
        self.command = command.copy()
        self.arguments_json = arguments_json.copy()


struct LspCodeLens(Copyable, Equatable, Movable):
    """LSP 3.17 `CodeLens` entry (supports lazy `codeLens/resolve` via `data_json`).
    """

    var range: LspRange
    var command: Optional[LspCommand]
    var data_json: String

    def __init__(
        out self,
        range: LspRange,
        command: Optional[LspCommand] = None,
        data_json: String = "",
    ):
        self.range = range
        self.command = command.copy()
        self.data_json = data_json.copy()


struct LspDocumentLink(Copyable, Equatable, Movable):
    """LSP 3.17 `DocumentLink` entry."""

    var range: LspRange
    var target: String
    var tooltip: String
    var data_json: String

    def __init__(
        out self,
        range: LspRange,
        target: String = "",
        tooltip: String = "",
        data_json: String = "",
    ):
        self.range = range
        self.target = target.copy()
        self.tooltip = tooltip.copy()
        self.data_json = data_json.copy()


struct LspFormattingOptions(Copyable, Equatable, Movable):
    """LSP 3.17 `FormattingOptions`."""

    var tab_size: Int
    var insert_spaces: Bool
    var trim_trailing_whitespace: Bool
    var insert_final_newline: Bool
    var trim_final_newlines: Bool

    def __init__(
        out self,
        tab_size: Int = 4,
        insert_spaces: Bool = True,
        trim_trailing_whitespace: Bool = False,
        insert_final_newline: Bool = False,
        trim_final_newlines: Bool = False,
    ):
        self.tab_size = tab_size if tab_size > 0 else 4
        self.insert_spaces = insert_spaces
        self.trim_trailing_whitespace = trim_trailing_whitespace
        self.insert_final_newline = insert_final_newline
        self.trim_final_newlines = trim_final_newlines


@fieldwise_init
struct DocumentFormattingParams(Copyable, Movable):
    """Decoded `textDocument/formatting` parameters."""

    var uri: String
    var options: LspFormattingOptions


@fieldwise_init
struct DocumentRangeFormattingParams(Copyable, Movable):
    """Decoded `textDocument/rangeFormatting` parameters."""

    var uri: String
    var range: LspRange
    var options: LspFormattingOptions


@fieldwise_init
struct DocumentOnTypeFormattingParams(Copyable, Movable):
    """Decoded `textDocument/onTypeFormatting` parameters."""

    var uri: String
    var position: LspPosition
    var ch: String
    var options: LspFormattingOptions


struct LspLinkedEditingRanges(Copyable, Movable):
    """LSP 3.17 `LinkedEditingRanges` payload."""

    var ranges: List[LspRange]
    var word_pattern: String

    def __init__(
        out self,
        ranges: List[LspRange],
        word_pattern: String = "",
    ):
        self.ranges = ranges.copy()
        self.word_pattern = word_pattern.copy()


@fieldwise_init
struct LspWorkspaceFolder(Copyable, Equatable, Movable):
    """LSP 3.17 `WorkspaceFolder` descriptor."""

    var uri: String
    var name: String


@fieldwise_init
struct WorkspaceFoldersChangeEvent(Copyable, Movable):
    """Decoded `workspace/didChangeWorkspaceFolders` event."""

    var added: List[LspWorkspaceFolder]
    var removed: List[LspWorkspaceFolder]


# ---------------------------------------------------------------------------- #
# Request / Notification Parameter Structs
# ---------------------------------------------------------------------------- #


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
struct DidSaveParams(Copyable, Movable):
    """Decoded `textDocument/didSave` parameters."""

    var uri: String
    var text: Optional[String]


@fieldwise_init
struct WatchedFileEvent(Copyable, Movable):
    """Single `workspace/didChangeWatchedFiles` event (`1`=Created, `2`=Changed, `3`=Deleted).
    """

    var uri: String
    var change_type: Int


@fieldwise_init
struct ReferenceParams(Copyable, Movable):
    """Decoded `textDocument/references` parameters."""

    var uri: String
    var position: LspPosition
    var include_declaration: Bool


@fieldwise_init
struct CompletionParams(Copyable, Movable):
    """Decoded `textDocument/completion` parameters."""

    var uri: String
    var position: LspPosition
    var trigger_kind: Int
    var trigger_character: String


@fieldwise_init
struct DocumentDiagnosticParams(Copyable, Movable):
    """Decoded `textDocument/diagnostic` pull parameters."""

    var uri: String
    var identifier: String
    var previous_result_id: Optional[String]


@fieldwise_init
struct PreviousResultId(Copyable, Movable):
    """Single `previousResultIds` entry for `workspace/diagnostic`."""

    var uri: String
    var value: String


@fieldwise_init
struct WorkspaceDiagnosticParams(Copyable, Movable):
    """Decoded `workspace/diagnostic` pull parameters."""

    var identifier: String
    var previous_result_ids: List[PreviousResultId]
    var work_done_token: Optional[String]
    var partial_result_token: Optional[String]


@fieldwise_init
struct SemanticTokensDeltaParams(Copyable, Movable):
    """Decoded `textDocument/semanticTokens/full/delta` parameters."""

    var uri: String
    var previous_result_id: String


@fieldwise_init
struct SemanticTokensRangeParams(Copyable, Movable):
    """Decoded `textDocument/semanticTokens/range` parameters."""

    var uri: String
    var range: LspRange


@fieldwise_init
struct RenameParams(Copyable, Movable):
    """Decoded `textDocument/rename` parameters."""

    var uri: String
    var position: LspPosition
    var new_name: String


@fieldwise_init
struct CodeActionParams(Copyable, Movable):
    """Decoded `textDocument/codeAction` parameters."""

    var uri: String
    var range: LspRange
    var only_kinds: List[String]
    var trigger_kind: Int


struct InitializeClientCaps(Copyable, Movable):
    """Relevant client capabilities extracted from `initialize`."""

    var position_encoding: String
    var pull_diagnostics: Bool
    var work_done_progress: Bool
    var dynamic_watched_files: Bool
    var semantic_tokens_delta: Bool
    var has_client_info: Bool
    var has_any_modern_cap: Bool
    var td_type_definition: Bool
    var td_call_hierarchy: Bool
    var td_type_hierarchy: Bool
    var td_code_lens: Bool
    var td_document_link: Bool
    var td_linked_editing_range: Bool
    var td_formatting: Bool
    var td_range_formatting: Bool
    var td_on_type_formatting: Bool
    var inlay_hint_resolve_support: Bool
    var code_action_resolve_support: Bool
    var completion_snippet_support: Bool
    var completion_label_details_support: Bool
    var completion_tag_support: Bool
    var completion_commit_chars_support: Bool
    var sig_help_label_offset_support: Bool
    var diag_tag_support: Bool
    var ws_symbol: Bool
    var ws_folders: Bool
    var ws_configuration: Bool
    var ws_inlay_hint_refresh: Bool
    var ws_code_lens_refresh: Bool
    var ws_semantic_tokens_refresh: Bool
    var ws_diagnostics_refresh: Bool
    var init_options_node: Int

    def __init__(
        out self,
        position_encoding: String = "utf-16",
        pull_diagnostics: Bool = False,
        work_done_progress: Bool = False,
        dynamic_watched_files: Bool = False,
        semantic_tokens_delta: Bool = False,
        has_client_info: Bool = False,
        has_any_modern_cap: Bool = False,
        td_type_definition: Bool = False,
        td_call_hierarchy: Bool = False,
        td_type_hierarchy: Bool = False,
        td_code_lens: Bool = False,
        td_document_link: Bool = False,
        td_linked_editing_range: Bool = False,
        td_formatting: Bool = False,
        td_range_formatting: Bool = False,
        td_on_type_formatting: Bool = False,
        inlay_hint_resolve_support: Bool = False,
        code_action_resolve_support: Bool = False,
        completion_snippet_support: Bool = False,
        completion_label_details_support: Bool = False,
        completion_tag_support: Bool = False,
        completion_commit_chars_support: Bool = False,
        sig_help_label_offset_support: Bool = False,
        diag_tag_support: Bool = False,
        ws_symbol: Bool = False,
        ws_folders: Bool = False,
        ws_configuration: Bool = False,
        ws_inlay_hint_refresh: Bool = False,
        ws_code_lens_refresh: Bool = False,
        ws_semantic_tokens_refresh: Bool = False,
        ws_diagnostics_refresh: Bool = False,
        init_options_node: Int = -1,
    ):
        self.position_encoding = position_encoding.copy()
        self.pull_diagnostics = pull_diagnostics
        self.work_done_progress = work_done_progress
        self.dynamic_watched_files = dynamic_watched_files
        self.semantic_tokens_delta = semantic_tokens_delta
        self.has_client_info = has_client_info
        self.has_any_modern_cap = has_any_modern_cap
        self.td_type_definition = td_type_definition
        self.td_call_hierarchy = td_call_hierarchy
        self.td_type_hierarchy = td_type_hierarchy
        self.td_code_lens = td_code_lens
        self.td_document_link = td_document_link
        self.td_linked_editing_range = td_linked_editing_range
        self.td_formatting = td_formatting
        self.td_range_formatting = td_range_formatting
        self.td_on_type_formatting = td_on_type_formatting
        self.inlay_hint_resolve_support = inlay_hint_resolve_support
        self.code_action_resolve_support = code_action_resolve_support
        self.completion_snippet_support = completion_snippet_support
        self.completion_label_details_support = completion_label_details_support
        self.completion_tag_support = completion_tag_support
        self.completion_commit_chars_support = completion_commit_chars_support
        self.sig_help_label_offset_support = sig_help_label_offset_support
        self.diag_tag_support = diag_tag_support
        self.ws_symbol = ws_symbol
        self.ws_folders = ws_folders
        self.ws_configuration = ws_configuration
        self.ws_inlay_hint_refresh = ws_inlay_hint_refresh
        self.ws_code_lens_refresh = ws_code_lens_refresh
        self.ws_semantic_tokens_refresh = ws_semantic_tokens_refresh
        self.ws_diagnostics_refresh = ws_diagnostics_refresh
        self.init_options_node = init_options_node


def compute_has_any_modern_cap(cc: InitializeClientCaps) -> Bool:
    """Return True if the client declared any modern LSP capability."""
    return (
        cc.pull_diagnostics
        or cc.work_done_progress
        or cc.dynamic_watched_files
        or cc.semantic_tokens_delta
        or cc.td_type_definition
        or cc.td_call_hierarchy
        or cc.td_type_hierarchy
        or cc.td_code_lens
        or cc.td_document_link
        or cc.td_linked_editing_range
        or cc.td_formatting
        or cc.td_range_formatting
        or cc.td_on_type_formatting
        or cc.inlay_hint_resolve_support
        or cc.code_action_resolve_support
        or cc.completion_snippet_support
        or cc.completion_label_details_support
        or cc.completion_tag_support
        or cc.completion_commit_chars_support
        or cc.sig_help_label_offset_support
        or cc.diag_tag_support
        or cc.ws_symbol
        or cc.ws_folders
        or cc.ws_configuration
        or cc.ws_inlay_hint_refresh
        or cc.ws_code_lens_refresh
        or cc.ws_semantic_tokens_refresh
        or cc.ws_diagnostics_refresh
    )


# ---------------------------------------------------------------------------- #
# RFC 3986 `file://` and `mojoc://` URI Helpers
# ---------------------------------------------------------------------------- #


@inline(.always)
def _hex_val(b: UInt8) -> Int:
    if b >= UInt8(48) and b <= UInt8(57):
        return Int(b - UInt8(48))
    if b >= UInt8(65) and b <= UInt8(70):
        return Int(b - UInt8(65)) + 10
    if b >= UInt8(97) and b <= UInt8(102):
        return Int(b - UInt8(97)) + 10
    return -1


@inline(.always)
def _hex_upper_char(n: UInt8) -> UInt8:
    if n < UInt8(10):
        return UInt8(48) + n
    return UInt8(65) + (n - UInt8(10))


@inline(.always)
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
    """Percent-decode `%XX` sequences into valid UTF-8 (zero aborts)."""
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
    """Percent-encode a POSIX path per RFC 3986 for `file://` / `mojoc://` URIs.
    """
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


def percent_encode_segment(seg: String) -> String:
    """Percent-encode a single URI path segment (encodes `/` as `%2F` as well).
    """
    var bs = seg.as_bytes()
    var n = len(bs)
    var out = List[UInt8](capacity=n + 8)
    for i in range(n):
        var b = bs[i]
        if b != UInt8(0x2F) and _is_uri_path_unreserved(b):
            out.append(b)
        else:
            out.append(UInt8(0x25))
            out.append(_hex_upper_char((b >> 4) & UInt8(0x0F)))
            out.append(_hex_upper_char(b & UInt8(0x0F)))
    return bytes_to_lossy_utf8(ImmSpan(out))


def is_file_uri(uri: String) -> Bool:
    return uri.startswith("file://")


def is_mojoc_uri(uri: String) -> Bool:
    return uri.startswith("mojoc://")


def uri_to_fs_path(uri: String) -> Optional[String]:
    """Convert a `file://` URI (with percent-decoding) to a local filesystem path.

    Returns `None` for non-`file://` URIs (e.g. `mojoc://...`).
    """
    if uri.startswith("file://localhost/"):
        return percent_decode(String(uri[byte=16:]))
    if uri.startswith("file:///"):
        return percent_decode(String(uri[byte=7:]))
    if uri.startswith("file://"):
        var rest = String(uri[byte=7:])
        if rest.byte_length() > 0 and rest.as_bytes()[0] == UInt8(0x2F):
            return percent_decode(rest)
    return None


def fs_path_to_uri(path: String) -> String:
    """Convert a local filesystem path to a percent-encoded RFC 3986 `file://` URI.
    """
    if (
        path.startswith("file://")
        or path.startswith("mojoc://")
        or path.startswith("vscode-notebook-cell:")
        or path.startswith("test://")
        or path.startswith("untitled:")
        or path.startswith("mo-notebook://")
    ):
        return path.copy()
    var encoded = percent_encode_path(path)
    if encoded.byte_length() > 0 and encoded.as_bytes()[0] == UInt8(0x2F):
        return String("file://", encoded)
    return String("file:///", encoded)


def make_mojoc_uri(
    archive_name: String, mount_path: String, decl_name: String
) -> String:
    """Build a canonical RFC 3986 `mojoc://<archive>/<mount_path>/<decl_name>.mojo` URI.
    """
    var arch_enc = percent_encode_segment(archive_name)
    var mount = mount_path
    var m_bs = mount.as_bytes()
    var m_start = 0
    while m_start < len(m_bs) and m_bs[m_start] == UInt8(0x2F):
        m_start += 1
    var m_end = len(m_bs)
    while m_end > m_start and m_bs[m_end - 1] == UInt8(0x2F):
        m_end -= 1
    var mount_trimmed = String(StringSpan(unsafe_from_utf8=m_bs[m_start:m_end]))
    var decl_enc = percent_encode_segment(decl_name)
    if mount_trimmed.byte_length() == 0:
        return String("mojoc://", arch_enc, "/", decl_enc, ".mojo")
    return String(
        "mojoc://",
        arch_enc,
        "/",
        percent_encode_path(mount_trimmed),
        "/",
        decl_enc,
        ".mojo",
    )


def parse_mojoc_uri(uri: String) -> Optional[Tuple[String, String, String]]:
    """Parse `mojoc://<archive>/<mount_path>/<decl>.mojo` into `(archive, mount_path, decl)`.
    """
    if not uri.startswith("mojoc://"):
        return None
    var rest = String(uri[byte=8:])
    var bs = rest.as_bytes()
    var n = len(bs)
    if n == 0:
        return None
    var first_slash = -1
    var last_slash = -1
    for i in range(n):
        if bs[i] == UInt8(0x2F):
            if first_slash < 0:
                first_slash = i
            last_slash = i
    if first_slash <= 0 or last_slash <= first_slash or last_slash + 1 >= n:
        return None
    var archive = percent_decode(
        String(StringSpan(unsafe_from_utf8=bs[0:first_slash]))
    )
    var mount_path = String("")
    if last_slash > first_slash + 1:
        mount_path = percent_decode(
            String(
                StringSpan(unsafe_from_utf8=bs[first_slash + 1 : last_slash])
            )
        )
    var decl_file = percent_decode(
        String(StringSpan(unsafe_from_utf8=bs[last_slash + 1 : n]))
    )
    if decl_file.endswith(".mojo"):
        var trimmed = String(decl_file[byte = 0 : decl_file.byte_length() - 5])
        decl_file = trimmed^
    return (archive^, mount_path^, decl_file^)


# ---------------------------------------------------------------------------- #
# UTF-16 Incremental Document Editing
# ---------------------------------------------------------------------------- #


@inline(.never)
def apply_content_changes(
    source: String, changes: List[TextDocumentContentChange]
) -> String:
    """Apply LSP `contentChanges` (full-document and UTF-16 incremental range edits).
    """
    var cur = source.copy()
    for i in range(len(changes)):
        ref ch = changes[i]
        if case .some(rng) = ch.range:
            var li = FileLineIndex(cur)
            var cur_bs = cur.as_bytes()
            var cur_len = len(cur_bs)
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
            cur = bytes_to_lossy_utf8(ImmSpan(out))
        else:
            cur = ch.text.copy()
    return cur^


# ---------------------------------------------------------------------------- #
# JSON-RPC 2.0 & LSP Parameter Decoders
# ---------------------------------------------------------------------------- #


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


def decode_text_doc_uri(doc: JsonDoc, params_id: Int) -> Optional[String]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    if case .some(td) = doc.obj_get(params_id, "textDocument"):
        return doc.obj_get_string(td, "uri")
    return None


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


def decode_did_save_params(
    doc: JsonDoc, params_id: Int
) -> Optional[DidSaveParams]:
    var uri_opt = decode_text_doc_uri(doc, params_id)
    if not uri_opt:
        return None
    var text = doc.obj_get_string(params_id, "text")
    return DidSaveParams(uri_opt.take(), text^)


def decode_did_close_uri(doc: JsonDoc, params_id: Int) -> Optional[String]:
    return decode_text_doc_uri(doc, params_id)


# ---------------------------------------------------------------------------
# LSP 3.17 `notebookDocument/*` Codecs (total: return `None` on empty `{}`)
# ---------------------------------------------------------------------------


struct NotebookCellOpenParam(Copyable, Movable):
    var uri: String
    var kind: Int64
    var language_id: String
    var text: String
    var version: Int64
    var has_open_doc: Bool

    def __init__(
        out self,
        uri: String,
        kind: Int64 = Int64(2),
        language_id: String = "mojo",
        text: String = "",
        version: Int64 = Int64(0),
        has_open_doc: Bool = True,
    ):
        self.uri = uri.copy()
        self.kind = kind
        self.language_id = language_id.copy()
        self.text = text.copy()
        self.version = version
        self.has_open_doc = has_open_doc

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri.copy()
        self.kind = copy.kind
        self.language_id = copy.language_id.copy()
        self.text = copy.text.copy()
        self.version = copy.version
        self.has_open_doc = copy.has_open_doc


struct NotebookDidOpenParams(Copyable, Movable):
    var notebook_uri: String
    var notebook_type: String
    var version: Int64
    var cells: List[NotebookCellOpenParam]

    def __init__(
        out self,
        notebook_uri: String,
        notebook_type: String,
        version: Int64,
        var cells: List[NotebookCellOpenParam],
    ):
        self.notebook_uri = notebook_uri.copy()
        self.notebook_type = notebook_type.copy()
        self.version = version
        self.cells = cells^

    def __init__(out self, *, copy: Self):
        self.notebook_uri = copy.notebook_uri.copy()
        self.notebook_type = copy.notebook_type.copy()
        self.version = copy.version
        self.cells = copy.cells.copy()


struct NotebookCellTextChange(Copyable, Movable):
    var uri: String
    var version: Int64
    var changes: List[TextDocumentContentChange]

    def __init__(
        out self,
        uri: String,
        version: Int64,
        var changes: List[TextDocumentContentChange],
    ):
        self.uri = uri.copy()
        self.version = version
        self.changes = changes^

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri.copy()
        self.version = copy.version
        self.changes = copy.changes.copy()


struct NotebookDidChangeParams(Copyable, Movable):
    var notebook_uri: String
    var version: Int64
    var has_structure: Bool
    var structure_start: Int
    var structure_delete_count: Int
    var added_cells: List[NotebookCellOpenParam]
    var text_changes: List[NotebookCellTextChange]
    var removed_cell_uris: List[String]

    def __init__(
        out self,
        notebook_uri: String,
        version: Int64,
        has_structure: Bool,
        structure_start: Int,
        structure_delete_count: Int,
        var added_cells: List[NotebookCellOpenParam],
        var text_changes: List[NotebookCellTextChange],
        var removed_cell_uris: List[String],
    ):
        self.notebook_uri = notebook_uri.copy()
        self.version = version
        self.has_structure = has_structure
        self.structure_start = structure_start
        self.structure_delete_count = structure_delete_count
        self.added_cells = added_cells^
        self.text_changes = text_changes^
        self.removed_cell_uris = removed_cell_uris^

    def __init__(out self, *, copy: Self):
        self.notebook_uri = copy.notebook_uri.copy()
        self.version = copy.version
        self.has_structure = copy.has_structure
        self.structure_start = copy.structure_start
        self.structure_delete_count = copy.structure_delete_count
        self.added_cells = copy.added_cells.copy()
        self.text_changes = copy.text_changes.copy()
        self.removed_cell_uris = copy.removed_cell_uris.copy()


struct NotebookDidSaveParams(Copyable, Movable):
    var notebook_uri: String

    def __init__(out self, notebook_uri: String):
        self.notebook_uri = notebook_uri.copy()

    def __init__(out self, *, copy: Self):
        self.notebook_uri = copy.notebook_uri.copy()


struct NotebookDidCloseParams(Copyable, Movable):
    var notebook_uri: String
    var cell_uris: List[String]

    def __init__(out self, notebook_uri: String, var cell_uris: List[String]):
        self.notebook_uri = notebook_uri.copy()
        self.cell_uris = cell_uris^

    def __init__(out self, *, copy: Self):
        self.notebook_uri = copy.notebook_uri.copy()
        self.cell_uris = copy.cell_uris.copy()


def _decode_nb_cell_text_docs(
    doc: JsonDoc, arr_id: Int
) -> List[NotebookCellOpenParam]:
    var out = List[NotebookCellOpenParam]()
    var n = doc.arr_len(arr_id)
    for i in range(n):
        var item = doc.arr_get(arr_id, i)
        if doc.kind_of(item) != JsonKind.object:
            continue
        var uri_opt = doc.obj_get_string(item, "uri")
        if not uri_opt:
            continue
        var lang = doc.obj_get_string(item, "languageId").or_else(
            String("mojo")
        )
        var ver = doc.obj_get_int(item, "version").or_else(Int64(0))
        var txt = doc.obj_get_string(item, "text").or_else(String(""))
        out.append(
            NotebookCellOpenParam(uri_opt.value(), Int64(2), lang, txt, ver)
        )
    return out^


def decode_notebook_did_open(
    doc: JsonDoc, params_id: Int
) -> Optional[NotebookDidOpenParams]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var nb_opt = doc.obj_get_object(params_id, "notebookDocument")
    if not nb_opt:
        return None
    var nb_id = nb_opt.value()
    var uri_opt = doc.obj_get_string(nb_id, "uri")
    if not uri_opt:
        return None
    var nb_type = doc.obj_get_string(nb_id, "notebookType").or_else(
        String("jupyter-notebook")
    )
    var ver = doc.obj_get_int(nb_id, "version").or_else(Int64(0))

    var cells_out = List[NotebookCellOpenParam]()
    var text_by_uri = Dict[String, Tuple[String, Int64, String]]()
    if case .some(cts_id) = doc.obj_get_array(params_id, "cellTextDocuments"):
        var parsed_tds = _decode_nb_cell_text_docs(doc, cts_id)
        for ti in range(len(parsed_tds)):
            text_by_uri[parsed_tds[ti].uri] = (
                parsed_tds[ti].text.copy(),
                parsed_tds[ti].version,
                parsed_tds[ti].language_id.copy(),
            )

    if case .some(cells_arr) = doc.obj_get_array(nb_id, "cells"):
        var cn = doc.arr_len(cells_arr)
        for ci in range(cn):
            var cobj = doc.arr_get(cells_arr, ci)
            if doc.kind_of(cobj) != JsonKind.object:
                continue
            var doc_uri_opt = doc.obj_get_string(cobj, "document")
            if not doc_uri_opt:
                continue
            var curi = doc_uri_opt.take()
            var ckind = doc.obj_get_int(cobj, "kind").or_else(Int64(2))
            var ctxt = String("")
            var cver = Int64(0)
            var clang = String("mojo")
            var has_od = False
            if case .some(tv) = text_by_uri.find(curi):
                ctxt = tv[0].copy()
                cver = tv[1]
                clang = tv[2].copy()
                has_od = True
            cells_out.append(
                NotebookCellOpenParam(
                    curi, ckind, clang, ctxt, cver, has_open_doc=has_od
                )
            )
    elif case .some(cts_id) = doc.obj_get_array(params_id, "cellTextDocuments"):
        cells_out = _decode_nb_cell_text_docs(doc, cts_id)

    return NotebookDidOpenParams(uri_opt.take(), nb_type, ver, cells_out^)


def decode_notebook_did_change(
    doc: JsonDoc, params_id: Int
) -> Optional[NotebookDidChangeParams]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var nb_opt = doc.obj_get_object(params_id, "notebookDocument")
    if not nb_opt:
        return None
    var nb_id = nb_opt.value()
    var uri_opt = doc.obj_get_string(nb_id, "uri")
    if not uri_opt:
        return None
    var ver = doc.obj_get_int(nb_id, "version").or_else(Int64(0))

    var has_structure = False
    var struct_start = 0
    var struct_del = 0
    var added_cells = List[NotebookCellOpenParam]()
    var text_changes = List[NotebookCellTextChange]()
    var removed_uris = List[String]()

    if case .some(ch_id) = doc.obj_get_object(params_id, "change"):
        if case .some(cells_id) = doc.obj_get_object(ch_id, "cells"):
            if case .some(st_id) = doc.obj_get_object(cells_id, "structure"):
                var open_docs_map = Dict[String, NotebookCellOpenParam]()
                if case .some(do_arr) = doc.obj_get_array(st_id, "didOpen"):
                    var parsed_open = _decode_nb_cell_text_docs(doc, do_arr)
                    for oi in range(len(parsed_open)):
                        open_docs_map[parsed_open[oi].uri] = parsed_open[
                            oi
                        ].copy()
                if case .some(dc_arr) = doc.obj_get_array(st_id, "didClose"):
                    var dcn = doc.arr_len(dc_arr)
                    for di in range(dcn):
                        var item = doc.arr_get(dc_arr, di)
                        if doc.kind_of(item) == JsonKind.object:
                            if case .some(ru) = doc.obj_get_string(item, "uri"):
                                removed_uris.append(ru.copy())
                if case .some(arr_id) = doc.obj_get_object(st_id, "array"):
                    has_structure = True
                    struct_start = Int(
                        doc.obj_get_int(arr_id, "start").or_else(Int64(0))
                    )
                    struct_del = Int(
                        doc.obj_get_int(arr_id, "deleteCount").or_else(Int64(0))
                    )
                    if case .some(new_arr) = doc.obj_get_array(arr_id, "cells"):
                        var nn = doc.arr_len(new_arr)
                        for ni in range(nn):
                            var nc = doc.arr_get(new_arr, ni)
                            if doc.kind_of(nc) != JsonKind.object:
                                continue
                            var du_opt = doc.obj_get_string(nc, "document")
                            if not du_opt:
                                continue
                            var du = du_opt.take()
                            var ckind = doc.obj_get_int(nc, "kind").or_else(
                                Int64(2)
                            )
                            var ctxt = String("")
                            var cver = Int64(0)
                            var clang = String("mojo")
                            var has_od = False
                            if case .some(od) = open_docs_map.find(du):
                                ctxt = od.text.copy()
                                cver = od.version
                                clang = od.language_id.copy()
                                has_od = True
                            added_cells.append(
                                NotebookCellOpenParam(
                                    du,
                                    ckind,
                                    clang,
                                    ctxt,
                                    cver,
                                    has_open_doc=has_od,
                                )
                            )
            if case .some(tc_arr) = doc.obj_get_array(cells_id, "textContent"):
                var tn = doc.arr_len(tc_arr)
                for ti in range(tn):
                    var tc = doc.arr_get(tc_arr, ti)
                    if doc.kind_of(tc) != JsonKind.object:
                        continue
                    var doc_opt = doc.obj_get_object(tc, "document")
                    if not doc_opt:
                        continue
                    var doc_id = doc_opt.value()
                    var cu_opt = doc.obj_get_string(doc_id, "uri")
                    if not cu_opt:
                        continue
                    var cver = doc.obj_get_int(doc_id, "version").or_else(
                        Int64(0)
                    )
                    var chs = List[TextDocumentContentChange]()
                    if case .some(cc_arr) = doc.obj_get_array(tc, "changes"):
                        var ccn = doc.arr_len(cc_arr)
                        for ci in range(ccn):
                            var citem = doc.arr_get(cc_arr, ci)
                            if doc.kind_of(citem) != JsonKind.object:
                                continue
                            var txt_opt = doc.obj_get_string(citem, "text")
                            if not txt_opt:
                                continue
                            var rng_opt: Optional[LspRange] = None
                            if case .some(rn) = doc.obj_get(citem, "range"):
                                rng_opt = decode_range(doc, rn)
                            chs.append(
                                TextDocumentContentChange(
                                    rng_opt, txt_opt.take()
                                )
                            )
                    text_changes.append(
                        NotebookCellTextChange(cu_opt.take(), cver, chs^)
                    )

    return NotebookDidChangeParams(
        uri_opt.take(),
        ver,
        has_structure,
        struct_start,
        struct_del,
        added_cells^,
        text_changes^,
        removed_uris^,
    )


def decode_notebook_did_save(
    doc: JsonDoc, params_id: Int
) -> Optional[NotebookDidSaveParams]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var nb_opt = doc.obj_get_object(params_id, "notebookDocument")
    if not nb_opt:
        return None
    var uri_opt = doc.obj_get_string(nb_opt.value(), "uri")
    if not uri_opt:
        return None
    return NotebookDidSaveParams(uri_opt.take())


def decode_notebook_did_close(
    doc: JsonDoc, params_id: Int
) -> Optional[NotebookDidCloseParams]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var nb_opt = doc.obj_get_object(params_id, "notebookDocument")
    if not nb_opt:
        return None
    var uri_opt = doc.obj_get_string(nb_opt.value(), "uri")
    if not uri_opt:
        return None
    var cell_uris = List[String]()
    if case .some(ct_arr) = doc.obj_get_array(params_id, "cellTextDocuments"):
        var n = doc.arr_len(ct_arr)
        for i in range(n):
            var item = doc.arr_get(ct_arr, i)
            if doc.kind_of(item) == JsonKind.object:
                if case .some(cu) = doc.obj_get_string(item, "uri"):
                    cell_uris.append(cu.copy())
    return NotebookDidCloseParams(uri_opt.take(), cell_uris^)


def decode_did_change_configuration(doc: JsonDoc, params_id: Int) -> Int:
    """Return the `settings` JSON node id inside `workspace/didChangeConfiguration`, or `-1`.
    """
    if doc.kind_of(params_id) != JsonKind.object:
        return -1
    return doc.obj_get(params_id, "settings").or_else(-1)


def decode_watched_file_events(
    doc: JsonDoc, params_id: Int
) -> List[WatchedFileEvent]:
    var out = List[WatchedFileEvent]()
    if doc.kind_of(params_id) != JsonKind.object:
        return out^
    var ch_opt = doc.obj_get_array(params_id, "changes")
    if not ch_opt:
        return out^
    var ch_id = ch_opt.value()
    var n = doc.arr_len(ch_id)
    out.reserve(n)
    for i in range(n):
        var ev = doc.arr_get(ch_id, i)
        if doc.kind_of(ev) != JsonKind.object:
            continue
        if case .some(uri) = doc.obj_get_string(ev, "uri"):
            var ctype = Int(
                doc.obj_get_int(ev, "type").or_else(Int64(LSP_WATCH_CHANGED))
            )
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
    if case .some(wf_id) = doc.obj_get_array(params_id, "workspaceFolders"):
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


def _has_non_ws(s: String) -> Bool:
    var bs = s.as_bytes()
    for i in range(len(bs)):
        var b = bs[i]
        if (
            b != UInt8(ord(" "))
            and b != UInt8(ord("\t"))
            and b != UInt8(ord("\r"))
            and b != UInt8(ord("\n"))
        ):
            return True
    return False


def decode_initialize_client_caps(
    doc: JsonDoc, params_id: Int
) -> InitializeClientCaps:
    var cc = InitializeClientCaps()

    if doc.kind_of(params_id) == JsonKind.object:
        if case .some(cinfo) = doc.obj_get_object(params_id, "clientInfo"):
            if case .some(cname) = doc.obj_get_string(cinfo, "name"):
                if _has_non_ws(cname):
                    cc.has_client_info = True
        cc.init_options_node = doc.obj_get(
            params_id, "initializationOptions"
        ).or_else(-1)
        if case .some(caps) = doc.obj_get_object(params_id, "capabilities"):
            if case .some(gen) = doc.obj_get_object(caps, "general"):
                if case .some(encs) = doc.obj_get_array(
                    gen, "positionEncodings"
                ):
                    for i in range(doc.arr_len(encs)):
                        if case .some(s) = doc.as_string(doc.arr_get(encs, i)):
                            if s == "utf-16":
                                cc.position_encoding = String("utf-16")
                                break
            if case .some(td) = doc.obj_get_object(caps, "textDocument"):
                if Bool(doc.obj_get_object(td, "diagnostic")):
                    cc.pull_diagnostics = True
                if case .some(st) = doc.obj_get_object(td, "semanticTokens"):
                    if case .some(reqs) = doc.obj_get_object(st, "requests"):
                        if case .some(full) = doc.obj_get_object(reqs, "full"):
                            cc.semantic_tokens_delta = doc.obj_get_bool(
                                full, "delta"
                            ).or_else(False)
                if Bool(doc.obj_get_object(td, "typeDefinition")):
                    cc.td_type_definition = True
                if Bool(doc.obj_get_object(td, "callHierarchy")):
                    cc.td_call_hierarchy = True
                if Bool(doc.obj_get_object(td, "typeHierarchy")):
                    cc.td_type_hierarchy = True
                if Bool(doc.obj_get_object(td, "codeLens")):
                    cc.td_code_lens = True
                if Bool(doc.obj_get_object(td, "documentLink")):
                    cc.td_document_link = True
                if Bool(doc.obj_get_object(td, "linkedEditingRange")):
                    cc.td_linked_editing_range = True
                if Bool(doc.obj_get_object(td, "formatting")):
                    cc.td_formatting = True
                if Bool(doc.obj_get_object(td, "rangeFormatting")):
                    cc.td_range_formatting = True
                if Bool(doc.obj_get_object(td, "onTypeFormatting")):
                    cc.td_on_type_formatting = True
                if case .some(ih) = doc.obj_get_object(td, "inlayHint"):
                    if case .some(rs) = doc.obj_get_object(
                        ih, "resolveSupport"
                    ):
                        if case .some(props) = doc.obj_get_array(
                            rs, "properties"
                        ):
                            for pi in range(doc.arr_len(props)):
                                var pe = doc.arr_get(props, pi)
                                if doc.kind_of(pe) == JsonKind.string:
                                    if case .some(ps) = doc.as_string(pe):
                                        if _has_non_ws(ps):
                                            cc.inlay_hint_resolve_support = True
                                            break
                if case .some(ca) = doc.obj_get_object(td, "codeAction"):
                    if case .some(rs) = doc.obj_get_object(
                        ca, "resolveSupport"
                    ):
                        if case .some(props) = doc.obj_get_array(
                            rs, "properties"
                        ):
                            for pi in range(doc.arr_len(props)):
                                var pe = doc.arr_get(props, pi)
                                if doc.kind_of(pe) == JsonKind.string:
                                    if case .some(ps) = doc.as_string(pe):
                                        if _has_non_ws(ps):
                                            cc.code_action_resolve_support = (
                                                True
                                            )
                                            break
                if case .some(cmp) = doc.obj_get_object(td, "completion"):
                    if case .some(ci) = doc.obj_get_object(
                        cmp, "completionItem"
                    ):
                        cc.completion_snippet_support = doc.obj_get_bool(
                            ci, "snippetSupport"
                        ).or_else(False)
                        cc.completion_label_details_support = doc.obj_get_bool(
                            ci, "labelDetailsSupport"
                        ).or_else(False)
                        if case .some(ts) = doc.obj_get_object(
                            ci, "tagSupport"
                        ):
                            if case .some(vs) = doc.obj_get_array(
                                ts, "valueSet"
                            ):
                                for vi in range(doc.arr_len(vs)):
                                    if (
                                        doc.as_int(doc.arr_get(vs, vi)).or_else(
                                            0
                                        )
                                        == 1
                                    ):
                                        cc.completion_tag_support = True
                                        break
                        cc.completion_commit_chars_support = doc.obj_get_bool(
                            ci, "commitCharactersSupport"
                        ).or_else(False)
                if case .some(sh) = doc.obj_get_object(td, "signatureHelp"):
                    if case .some(si) = doc.obj_get_object(
                        sh, "signatureInformation"
                    ):
                        if case .some(pi) = doc.obj_get_object(
                            si, "parameterInformation"
                        ):
                            cc.sig_help_label_offset_support = doc.obj_get_bool(
                                pi, "labelOffsetSupport"
                            ).or_else(False)
                if case .some(pd) = doc.obj_get_object(
                    td, "publishDiagnostics"
                ):
                    if case .some(ts) = doc.obj_get_object(pd, "tagSupport"):
                        if case .some(vs) = doc.obj_get_array(ts, "valueSet"):
                            for vi in range(doc.arr_len(vs)):
                                var ve = doc.arr_get(vs, vi)
                                if doc.kind_of(ve) == JsonKind.integer:
                                    if case .some(tv) = doc.as_int(ve):
                                        if tv == 1 or tv == 2:
                                            cc.diag_tag_support = True
                                            break
            if case .some(win) = doc.obj_get_object(caps, "window"):
                cc.work_done_progress = doc.obj_get_bool(
                    win, "workDoneProgress"
                ).or_else(False)
            if case .some(ws) = doc.obj_get_object(caps, "workspace"):
                if Bool(doc.obj_get_object(ws, "symbol")):
                    cc.ws_symbol = True
                cc.ws_folders = doc.obj_get_bool(
                    ws, "workspaceFolders"
                ).or_else(False)
                cc.ws_configuration = doc.obj_get_bool(
                    ws, "configuration"
                ).or_else(False)
                if case .some(dw) = doc.obj_get_object(
                    ws, "didChangeWatchedFiles"
                ):
                    cc.dynamic_watched_files = doc.obj_get_bool(
                        dw, "dynamicRegistration"
                    ).or_else(False)
                if case .some(wih) = doc.obj_get_object(ws, "inlayHint"):
                    cc.ws_inlay_hint_refresh = doc.obj_get_bool(
                        wih, "refreshSupport"
                    ).or_else(False)
                if case .some(wcl) = doc.obj_get_object(ws, "codeLens"):
                    cc.ws_code_lens_refresh = doc.obj_get_bool(
                        wcl, "refreshSupport"
                    ).or_else(False)
                if case .some(wst) = doc.obj_get_object(ws, "semanticTokens"):
                    cc.ws_semantic_tokens_refresh = doc.obj_get_bool(
                        wst, "refreshSupport"
                    ).or_else(False)
                if case .some(wdg) = doc.obj_get_object(ws, "diagnostics"):
                    cc.ws_diagnostics_refresh = doc.obj_get_bool(
                        wdg, "refreshSupport"
                    ).or_else(False)

    cc.has_any_modern_cap = compute_has_any_modern_cap(cc)
    return cc^


def decode_reference_params(
    doc: JsonDoc, params_id: Int
) -> Optional[ReferenceParams]:
    var base = decode_text_doc_position(doc, params_id)
    if not base:
        return None
    var incl = True
    if case .some(ctx) = doc.obj_get_object(params_id, "context"):
        incl = doc.obj_get_bool(ctx, "includeDeclaration").or_else(True)
    var pair = base.take()
    return ReferenceParams(pair[0].copy(), pair[1], incl)


def decode_completion_params(
    doc: JsonDoc, params_id: Int
) -> Optional[CompletionParams]:
    var base = decode_text_doc_position(doc, params_id)
    if not base:
        return None
    var tk = 1
    var tc = String("")
    if case .some(ctx) = doc.obj_get_object(params_id, "context"):
        tk = Int(doc.obj_get_int(ctx, "triggerKind").or_else(1))
        tc = doc.obj_get_string(ctx, "triggerCharacter").or_else(String(""))
    var pair = base.take()
    return CompletionParams(pair[0].copy(), pair[1], tk, tc^)


def _completion_kind_from_lsp_code(code: Int64) -> LspCompletionKind:
    if code == 2:
        return LspCompletionKind.method
    if code == 3:
        return LspCompletionKind.function
    if code == 5:
        return LspCompletionKind.field
    if code == 6:
        return LspCompletionKind.variable
    if code == 8:
        return LspCompletionKind.trait_type
    if code == 9:
        return LspCompletionKind.module
    if code == 13:
        return LspCompletionKind.enum_type
    if code == 14:
        return LspCompletionKind.keyword
    if code == 20:
        return LspCompletionKind.enum_member
    if code == 21:
        return LspCompletionKind.constant
    if code == 22:
        return LspCompletionKind.struct_type
    return LspCompletionKind.variable


def _decode_location(doc: JsonDoc, node_id: Int) -> Optional[LspLocation]:
    if doc.kind_of(node_id) != JsonKind.object:
        return None
    var uri_opt = doc.obj_get_string(node_id, "uri")
    var rng_opt = doc.obj_get(node_id, "range")
    if not uri_opt or not rng_opt:
        return None
    var rng = decode_range(doc, rng_opt.value())
    if not rng:
        return None
    return LspLocation(uri_opt.take(), rng.value())


def _decode_text_edits(doc: JsonDoc, arr_id: Int) -> List[LspTextEdit]:
    var out = List[LspTextEdit]()
    if doc.kind_of(arr_id) != JsonKind.array:
        return out^
    var n = doc.arr_len(arr_id)
    out.reserve(n)
    for i in range(n):
        var elem = doc.arr_get(arr_id, i)
        if doc.kind_of(elem) != JsonKind.object:
            continue
        var nt = doc.obj_get_string(elem, "newText")
        var rn = doc.obj_get(elem, "range")
        if not nt or not rn:
            continue
        if case .some(rng) = decode_range(doc, rn.value()):
            out.append(LspTextEdit(rng, nt.take()))
    return out^


def decode_completion_item_resolve(
    doc: JsonDoc, params_id: Int
) -> Optional[LspCompletionItem]:
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var lbl_opt = doc.obj_get_string(params_id, "label")
    if not lbl_opt:
        return None
    var kind = _completion_kind_from_lsp_code(
        doc.obj_get_int(params_id, "kind").or_else(6)
    )
    var detail = doc.obj_get_string(params_id, "detail").or_else(String(""))
    var insert_text = doc.obj_get_string(params_id, "insertText").or_else(
        String("")
    )
    var insert_text_format = Int(
        doc.obj_get_int(params_id, "insertTextFormat").or_else(
            Int64(LSP_INSERT_TEXT_PLAIN)
        )
    )
    var filter_text = doc.obj_get_string(params_id, "filterText").or_else(
        String("")
    )
    var ds: Optional[String] = None
    if case .some(dnode) = doc.obj_get(params_id, "documentation"):
        if doc.kind_of(dnode) == JsonKind.string:
            ds = doc.as_string(dnode)
        elif doc.kind_of(dnode) == JsonKind.object:
            ds = doc.obj_get_string(dnode, "value")
    var label_detail = String("")
    var label_description = String("")
    if case .some(ld) = doc.obj_get_object(params_id, "labelDetails"):
        label_detail = doc.obj_get_string(ld, "detail").or_else(String(""))
        label_description = doc.obj_get_string(ld, "description").or_else(
            String("")
        )
    var add_edits = List[LspTextEdit]()
    if case .some(ae) = doc.obj_get_array(params_id, "additionalTextEdits"):
        add_edits = _decode_text_edits(doc, ae)
    var deprecated = False
    if case .some(tags_arr) = doc.obj_get_array(params_id, "tags"):
        for ti in range(doc.arr_len(tags_arr)):
            if doc.as_int(doc.arr_get(tags_arr, ti)).or_else(0) == 1:
                deprecated = True
                break
    if not deprecated:
        deprecated = doc.obj_get_bool(params_id, "deprecated").or_else(False)
    var commit_chars = List[String]()
    if case .some(cc_arr) = doc.obj_get_array(params_id, "commitCharacters"):
        for ci in range(doc.arr_len(cc_arr)):
            if case .some(cs) = doc.as_string(doc.arr_get(cc_arr, ci)):
                commit_chars.append(cs.copy())
    var data_json = String("")
    if case .some(dn) = doc.obj_get(params_id, "data"):
        if doc.kind_of(dn) != JsonKind.null:
            data_json = doc.serialize_node(dn)
    return LspCompletionItem(
        label=lbl_opt.take(),
        kind=kind,
        detail=detail,
        insert_text=insert_text,
        docstring=ds,
        sort_priority=UInt8(5),
        filter_text=filter_text,
        data_json=data_json,
        insert_text_format=insert_text_format,
        label_detail=label_detail,
        label_description=label_description,
        additional_text_edits=add_edits,
        deprecated=deprecated,
        commit_characters=commit_chars,
    )


def decode_document_diagnostic_params(
    doc: JsonDoc, params_id: Int
) -> Optional[DocumentDiagnosticParams]:
    var uri_opt = decode_text_doc_uri(doc, params_id)
    if not uri_opt:
        return None
    var ident = doc.obj_get_string(params_id, "identifier").or_else(String(""))
    var prev = doc.obj_get_string(params_id, "previousResultId")
    return DocumentDiagnosticParams(uri_opt.take(), ident^, prev^)


def _decode_token_as_str(doc: JsonDoc, node_id: Int) -> Optional[String]:
    var k = doc.kind_of(node_id)
    if k == JsonKind.string:
        return doc.as_string(node_id)
    if k == JsonKind.integer:
        var buf = List[UInt8](capacity=24)
        write_decimal_i64_bytes(buf, doc.as_int(node_id).or_else(0))
        return bytes_to_lossy_utf8(ImmSpan(buf))
    return None


def decode_workspace_diagnostic_params(
    doc: JsonDoc, params_id: Int
) -> WorkspaceDiagnosticParams:
    var ident = String("")
    var prev_ids = List[PreviousResultId]()
    var wdt: Optional[String] = None
    var prt: Optional[String] = None
    if doc.kind_of(params_id) != JsonKind.object:
        return WorkspaceDiagnosticParams(ident^, prev_ids^, wdt^, prt^)
    ident = doc.obj_get_string(params_id, "identifier").or_else(String(""))
    if case .some(arr) = doc.obj_get_array(params_id, "previousResultIds"):
        var n = doc.arr_len(arr)
        prev_ids.reserve(n)
        for i in range(n):
            var item = doc.arr_get(arr, i)
            var u = doc.obj_get_string(item, "uri")
            var v = doc.obj_get_string(item, "value")
            if Bool(u) and Bool(v):
                prev_ids.append(PreviousResultId(u.take(), v.take()))
    if case .some(wn) = doc.obj_get(params_id, "workDoneToken"):
        wdt = _decode_token_as_str(doc, wn)
    if case .some(pn) = doc.obj_get(params_id, "partialResultToken"):
        prt = _decode_token_as_str(doc, pn)
    return WorkspaceDiagnosticParams(ident^, prev_ids^, wdt^, prt^)


def decode_semantic_tokens_delta_params(
    doc: JsonDoc, params_id: Int
) -> Optional[SemanticTokensDeltaParams]:
    var uri_opt = decode_text_doc_uri(doc, params_id)
    var prev_opt = doc.obj_get_string(params_id, "previousResultId")
    if not uri_opt or not prev_opt:
        return None
    return SemanticTokensDeltaParams(uri_opt.take(), prev_opt.take())


def decode_semantic_tokens_range_params(
    doc: JsonDoc, params_id: Int
) -> Optional[SemanticTokensRangeParams]:
    var uri_opt = decode_text_doc_uri(doc, params_id)
    var rng_node = doc.obj_get(params_id, "range")
    if not uri_opt or not rng_node:
        return None
    var rng = decode_range(doc, rng_node.value())
    if not rng:
        return None
    return SemanticTokensRangeParams(uri_opt.take(), rng.value())


def decode_inlay_hint_params(
    doc: JsonDoc, params_id: Int
) -> Optional[Tuple[String, LspRange]]:
    var uri_opt = decode_text_doc_uri(doc, params_id)
    var rng_node = doc.obj_get(params_id, "range")
    if not uri_opt or not rng_node:
        return None
    var rng = decode_range(doc, rng_node.value())
    if not rng:
        return None
    return (uri_opt.take(), rng.value())


def decode_rename_params(
    doc: JsonDoc, params_id: Int
) -> Optional[RenameParams]:
    var base = decode_text_doc_position(doc, params_id)
    var new_name = doc.obj_get_string(params_id, "newName")
    if not base or not new_name:
        return None
    var pair = base.take()
    return RenameParams(pair[0].copy(), pair[1], new_name.take())


def decode_workspace_symbol_query(doc: JsonDoc, params_id: Int) -> String:
    if doc.kind_of(params_id) != JsonKind.object:
        return String("")
    return doc.obj_get_string(params_id, "query").or_else(String(""))


def decode_code_action_params(
    doc: JsonDoc, params_id: Int
) -> Optional[CodeActionParams]:
    var uri_opt = decode_text_doc_uri(doc, params_id)
    var rng_node = doc.obj_get(params_id, "range")
    if not uri_opt or not rng_node:
        return None
    var rng = decode_range(doc, rng_node.value())
    if not rng:
        return None
    var only = List[String]()
    var tk = 1
    if case .some(ctx) = doc.obj_get_object(params_id, "context"):
        tk = Int(doc.obj_get_int(ctx, "triggerKind").or_else(1))
        if case .some(oa) = doc.obj_get_array(ctx, "only"):
            for i in range(doc.arr_len(oa)):
                if case .some(ks) = doc.as_string(doc.arr_get(oa, i)):
                    only.append(ks.copy())
    return CodeActionParams(uri_opt.take(), rng.value(), only^, tk)


def decode_selection_range_params(
    doc: JsonDoc, params_id: Int
) -> Optional[Tuple[String, List[LspPosition]]]:
    var uri_opt = decode_text_doc_uri(doc, params_id)
    var pos_arr = doc.obj_get_array(params_id, "positions")
    if not uri_opt or not pos_arr:
        return None
    var arr_id = pos_arr.value()
    var n = doc.arr_len(arr_id)
    var out = List[LspPosition](capacity=n)
    for i in range(n):
        if case .some(p) = decode_position(doc, doc.arr_get(arr_id, i)):
            out.append(p)
    return (uri_opt.take(), out^)


def _decode_int_list(doc: JsonDoc, arr_id: Int) -> List[Int]:
    var out = List[Int]()
    if doc.kind_of(arr_id) != JsonKind.array:
        return out^
    for i in range(doc.arr_len(arr_id)):
        if case .some(v) = doc.as_int(doc.arr_get(arr_id, i)):
            out.append(Int(v))
    return out^


def _decode_hierarchy_item_node(
    doc: JsonDoc, node_id: Int
) -> Optional[
    Tuple[String, Int, List[Int], String, String, LspRange, LspRange, String]
]:
    if doc.kind_of(node_id) != JsonKind.object:
        return None
    var name_opt = doc.obj_get_string(node_id, "name")
    var uri_opt = doc.obj_get_string(node_id, "uri")
    var rng_node = doc.obj_get(node_id, "range")
    var sel_node = doc.obj_get(node_id, "selectionRange")
    if (
        not name_opt
        or not uri_opt
        or not rng_node
        or not sel_node
        or not _has_non_ws(name_opt.value())
        or not _has_non_ws(uri_opt.value())
    ):
        return None
    var rng = decode_range(doc, rng_node.value())
    var sel = decode_range(doc, sel_node.value())
    if not rng or not sel:
        return None
    var kind = Int(
        doc.obj_get_int(node_id, "kind").or_else(Int64(LSP_SYM_FUNCTION))
    )
    var detail = doc.obj_get_string(node_id, "detail").or_else(String(""))
    var tags = List[Int]()
    if case .some(ta) = doc.obj_get_array(node_id, "tags"):
        tags = _decode_int_list(doc, ta)
    var data_json = String("")
    if case .some(dn) = doc.obj_get(node_id, "data"):
        if doc.kind_of(dn) != JsonKind.null:
            data_json = doc.serialize_node(dn)
    return (
        name_opt.take(),
        kind,
        tags^,
        detail^,
        uri_opt.take(),
        rng.value(),
        sel.value(),
        data_json^,
    )


def decode_call_hierarchy_item(
    doc: JsonDoc, params_id: Int
) -> Optional[LspCallHierarchyItem]:
    """Decode a `CallHierarchyItem` from `{"item": ...}` params or a raw item object.
    """
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var target = params_id
    if case .some(raw_it) = doc.obj_get(params_id, "item"):
        if doc.kind_of(raw_it) != JsonKind.object:
            return None
        target = raw_it
    if case .some(t) = _decode_hierarchy_item_node(doc, target):
        return LspCallHierarchyItem(
            name=t[0].copy(),
            kind=t[1],
            uri=t[4].copy(),
            range=t[5],
            selection_range=t[6],
            detail=t[3].copy(),
            tags=t[2].copy(),
            data_json=t[7].copy(),
        )
    return None


def decode_type_hierarchy_item(
    doc: JsonDoc, params_id: Int
) -> Optional[LspTypeHierarchyItem]:
    """Decode a `TypeHierarchyItem` from `{"item": ...}` params or a raw item object.
    """
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var target = params_id
    if case .some(raw_it) = doc.obj_get(params_id, "item"):
        if doc.kind_of(raw_it) != JsonKind.object:
            return None
        target = raw_it
    if case .some(t) = _decode_hierarchy_item_node(doc, target):
        return LspTypeHierarchyItem(
            name=t[0].copy(),
            kind=t[1],
            uri=t[4].copy(),
            range=t[5],
            selection_range=t[6],
            detail=t[3].copy(),
            tags=t[2].copy(),
            data_json=t[7].copy(),
        )
    return None


def decode_code_lens_resolve(
    doc: JsonDoc, params_id: Int
) -> Optional[LspCodeLens]:
    """Decode `codeLens/resolve` params."""
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var rng_node = doc.obj_get(params_id, "range")
    if not rng_node:
        return None
    var rng = decode_range(doc, rng_node.value())
    if not rng:
        return None
    var cmd: Optional[LspCommand] = None
    if case .some(cn) = doc.obj_get_object(params_id, "command"):
        var title = doc.obj_get_string(cn, "title").or_else(String(""))
        var cname = doc.obj_get_string(cn, "command").or_else(String(""))
        var args_json = String("")
        if case .some(an) = doc.obj_get_array(cn, "arguments"):
            args_json = doc.serialize_node(an)
        cmd = Optional(LspCommand(title, cname, args_json))
    var data_json = String("")
    if case .some(dn) = doc.obj_get(params_id, "data"):
        if doc.kind_of(dn) != JsonKind.null:
            data_json = doc.serialize_node(dn)
    return LspCodeLens(rng.value(), cmd, data_json)


def decode_inlay_hint_resolve(
    doc: JsonDoc, params_id: Int
) -> Optional[LspInlayHint]:
    """Decode `inlayHint/resolve` params."""
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var pos_node = doc.obj_get(params_id, "position")
    if not pos_node:
        return None
    var pos = decode_position(doc, pos_node.value())
    if not pos:
        return None
    var label = String("")
    var parts = List[LspInlayHintLabelPart]()
    if case .some(ln) = doc.obj_get(params_id, "label"):
        if doc.kind_of(ln) == JsonKind.string:
            label = doc.as_string(ln).or_else(String(""))
        elif doc.kind_of(ln) == JsonKind.array:
            var n = doc.arr_len(ln)
            parts.reserve(n)
            for i in range(n):
                var item = doc.arr_get(ln, i)
                if doc.kind_of(item) != JsonKind.object:
                    continue
                var val = doc.obj_get_string(item, "value").or_else(String(""))
                var ptip: Optional[String] = None
                if case .some(tn) = doc.obj_get(item, "tooltip"):
                    if doc.kind_of(tn) == JsonKind.string:
                        ptip = doc.as_string(tn)
                    elif doc.kind_of(tn) == JsonKind.object:
                        ptip = doc.obj_get_string(tn, "value")
                var ploc: Optional[LspLocation] = None
                if case .some(locn) = doc.obj_get_object(item, "location"):
                    ploc = _decode_location(doc, locn)
                label.write(val)
                parts.append(LspInlayHintLabelPart(val, ptip, ploc))
    var kind = Int(
        doc.obj_get_int(params_id, "kind").or_else(Int64(LSP_INLAY_TYPE))
    )
    var pad_left = doc.obj_get_bool(params_id, "paddingLeft").or_else(False)
    var pad_right = doc.obj_get_bool(params_id, "paddingRight").or_else(False)
    var tip: Optional[String] = None
    if case .some(tn) = doc.obj_get(params_id, "tooltip"):
        if doc.kind_of(tn) == JsonKind.string:
            tip = doc.as_string(tn)
        elif doc.kind_of(tn) == JsonKind.object:
            tip = doc.obj_get_string(tn, "value")
    var data_json = String("")
    if case .some(dn) = doc.obj_get(params_id, "data"):
        if doc.kind_of(dn) != JsonKind.null:
            data_json = doc.serialize_node(dn)
    return LspInlayHint(
        pos.value(),
        label,
        kind,
        pad_left,
        pad_right,
        tip,
        parts,
        data_json,
    )


def decode_formatting_options(
    doc: JsonDoc, node_id: Int
) -> LspFormattingOptions:
    """Decode LSP `FormattingOptions` with sensible defaults on missing fields.
    """
    if doc.kind_of(node_id) != JsonKind.object:
        return LspFormattingOptions()
    var tab_size_i64 = doc.obj_get_int(node_id, "tabSize").or_else(Int64(4))
    var tab_size = 4
    if tab_size_i64 > Int64(64):
        tab_size = 64
    elif tab_size_i64 > Int64(0):
        tab_size = Int(tab_size_i64)
    var insert_spaces = doc.obj_get_bool(node_id, "insertSpaces").or_else(True)
    var trim_ws = doc.obj_get_bool(node_id, "trimTrailingWhitespace").or_else(
        False
    )
    var ins_nl = doc.obj_get_bool(node_id, "insertFinalNewline").or_else(False)
    var trim_nl = doc.obj_get_bool(node_id, "trimFinalNewlines").or_else(False)
    return LspFormattingOptions(
        tab_size, insert_spaces, trim_ws, ins_nl, trim_nl
    )


def decode_document_formatting_params(
    doc: JsonDoc, params_id: Int
) -> Optional[DocumentFormattingParams]:
    """Decode `textDocument/formatting` parameters."""
    var uri_opt = decode_text_doc_uri(doc, params_id)
    if not uri_opt:
        return None
    var opts = LspFormattingOptions()
    if case .some(onode) = doc.obj_get_object(params_id, "options"):
        opts = decode_formatting_options(doc, onode)
    return DocumentFormattingParams(uri_opt.take(), opts^)


def decode_document_range_formatting_params(
    doc: JsonDoc, params_id: Int
) -> Optional[DocumentRangeFormattingParams]:
    """Decode `textDocument/rangeFormatting` parameters."""
    var uri_opt = decode_text_doc_uri(doc, params_id)
    var rng_node = doc.obj_get(params_id, "range")
    if not uri_opt or not rng_node:
        return None
    var rng = decode_range(doc, rng_node.value())
    if not rng:
        return None
    var opts = LspFormattingOptions()
    if case .some(onode) = doc.obj_get_object(params_id, "options"):
        opts = decode_formatting_options(doc, onode)
    return DocumentRangeFormattingParams(uri_opt.take(), rng.value(), opts^)


def decode_document_on_type_formatting_params(
    doc: JsonDoc, params_id: Int
) -> Optional[DocumentOnTypeFormattingParams]:
    """Decode `textDocument/onTypeFormatting` parameters."""
    var base = decode_text_doc_position(doc, params_id)
    var ch_opt = doc.obj_get_string(params_id, "ch")
    if not base or not ch_opt:
        return None
    var opts = LspFormattingOptions()
    if case .some(onode) = doc.obj_get_object(params_id, "options"):
        opts = decode_formatting_options(doc, onode)
    var pair = base.take()
    return DocumentOnTypeFormattingParams(
        pair[0].copy(), pair[1], ch_opt.take(), opts^
    )


def _decode_workspace_folder_array(
    doc: JsonDoc, arr_id: Int
) -> List[LspWorkspaceFolder]:
    var out = List[LspWorkspaceFolder]()
    if doc.kind_of(arr_id) != JsonKind.array:
        return out^
    var n = doc.arr_len(arr_id)
    out.reserve(n)
    for i in range(n):
        var elem = doc.arr_get(arr_id, i)
        if doc.kind_of(elem) != JsonKind.object:
            continue
        if case .some(u) = doc.obj_get_string(elem, "uri"):
            if not _has_non_ws(u):
                continue
            var nm = doc.obj_get_string(elem, "name").or_else(String(""))
            out.append(LspWorkspaceFolder(u.copy(), nm^))
    return out^


def decode_did_change_workspace_folders(
    doc: JsonDoc, params_id: Int
) -> Optional[WorkspaceFoldersChangeEvent]:
    """Decode `workspace/didChangeWorkspaceFolders` parameters."""
    if doc.kind_of(params_id) != JsonKind.object:
        return None
    var ev_opt = doc.obj_get_object(params_id, "event")
    if not ev_opt:
        return None
    var ev_id = ev_opt.value()
    var added = List[LspWorkspaceFolder]()
    var removed = List[LspWorkspaceFolder]()
    if case .some(aa) = doc.obj_get_array(ev_id, "added"):
        added = _decode_workspace_folder_array(doc, aa)
    if case .some(ra) = doc.obj_get_array(ev_id, "removed"):
        removed = _decode_workspace_folder_array(doc, ra)
    return WorkspaceFoldersChangeEvent(added^, removed^)


# ---------------------------------------------------------------------------- #
# Buffered JSON-RPC 2.0 & LSP 3.17 Encoders
# ---------------------------------------------------------------------------- #


def encode_response_result(id: JsonRpcId, result_json: String) -> String:
    var w = JsonWriter(capacity=result_json.byte_length() + 48)
    w.write_raw_lit('{"id":')
    id.write_json(w)
    w.write_raw_lit(',"jsonrpc":"2.0","result":')
    w.write_raw(result_json)
    w.write_raw_lit("}")
    return w^.take()


def encode_response_error(
    id: JsonRpcId, code: Int64, message: String, data_json: String = ""
) -> String:
    var w = JsonWriter(
        capacity=message.byte_length() + data_json.byte_length() + 96
    )
    w.write_raw_lit('{"error":{"code":')
    w.write_int(code)
    if data_json.byte_length() > 0:
        w.write_raw_lit(',"data":')
        w.write_raw(data_json)
    w.write_raw_lit(',"message":')
    w.write_str(message)
    w.write_raw_lit('},"id":')
    id.write_json(w)
    w.write_raw_lit(',"jsonrpc":"2.0"}')
    return w^.take()


def encode_diagnostic_server_cancellation(
    id: JsonRpcId, retrigger_request: Bool = True
) -> String:
    """Encode LSP 3.17 `ServerCancelled` (`-32802`) with `DiagnosticServerCancellationData`.
    """
    var data = String(
        '{"retriggerRequest":true}'
    ) if retrigger_request else String('{"retriggerRequest":false}')
    return encode_response_error(
        id, ERR_SERVER_CANCELLED, String("diagnostic request cancelled"), data
    )


def encode_notification(method: StaticString, params_json: String) -> String:
    var w = JsonWriter(
        capacity=method.byte_length() + params_json.byte_length() + 48
    )
    w.write_raw_lit('{"jsonrpc":"2.0","method":"')
    w.write_raw_lit(method)
    w.write_raw_lit('","params":')
    w.write_raw(params_json)
    w.write_raw_lit("}")
    return w^.take()


def encode_server_request(
    id: JsonRpcId, method: StaticString, params_json: String
) -> String:
    """Encode a server-to-client JSON-RPC request (e.g. `client/registerCapability`).
    """
    var w = JsonWriter(
        capacity=method.byte_length() + params_json.byte_length() + 64
    )
    w.write_raw_lit('{"id":')
    id.write_json(w)
    w.write_raw_lit(',"jsonrpc":"2.0","method":"')
    w.write_raw_lit(method)
    w.write_raw_lit('","params":')
    w.write_raw(params_json)
    w.write_raw_lit("}")
    return w^.take()


def _write_position(mut w: JsonWriter, pos: LspPosition):
    w.write_raw_lit('{"character":')
    w.write_uint(pos.col)
    w.write_raw_lit(',"line":')
    w.write_uint(pos.line)
    w.write_raw_lit("}")


def _write_range(mut w: JsonWriter, rng: LspRange):
    w.write_raw_lit('{"end":')
    _write_position(w, rng.end)
    w.write_raw_lit(',"start":')
    _write_position(w, rng.start)
    w.write_raw_lit("}")


def _write_location(mut w: JsonWriter, loc: LspLocation):
    w.write_raw_lit('{"range":')
    _write_range(w, loc.range)
    w.write_raw_lit(',"uri":')
    w.write_str(fs_path_to_uri(loc.file_path))
    w.write_raw_lit("}")


def _write_text_edit(mut w: JsonWriter, edit: LspTextEdit):
    w.write_raw_lit('{"newText":')
    w.write_str(edit.new_text)
    w.write_raw_lit(',"range":')
    _write_range(w, edit.range)
    w.write_raw_lit("}")


def _write_workspace_edit(mut w: JsonWriter, edit: LspWorkspaceEdit):
    w.write_raw_lit('{"changes":{')
    for i in range(len(edit.uris)):
        if i > 0:
            w.write_raw_lit(",")
        w.write_str(edit.uris[i])
        w.write_raw_lit(":[")
        ref elist = edit.edits[i]
        for j in range(len(elist)):
            if j > 0:
                w.write_raw_lit(",")
            _write_text_edit(w, elist[j])
        w.write_raw_lit("]")
    w.write_raw_lit("}}")


def encode_workspace_edit(edit: LspWorkspaceEdit) -> String:
    var w = JsonWriter(capacity=128)
    _write_workspace_edit(w, edit)
    return w^.take()


def encode_semantic_tokens_legend(legend: SemanticTokensLegend) -> String:
    var w = JsonWriter(capacity=256)
    w.write_raw_lit('{"tokenModifiers":[')
    for i in range(len(legend.token_modifiers)):
        if i > 0:
            w.write_raw_lit(",")
        w.write_str(legend.token_modifiers[i])
    w.write_raw_lit('],"tokenTypes":[')
    for i in range(len(legend.token_types)):
        if i > 0:
            w.write_raw_lit(",")
        w.write_str(legend.token_types[i])
    w.write_raw_lit("]}")
    return w^.take()


def encode_initialize_result(
    server_name: String = "mojo-lsp-server",
    server_version: String = "0.4.0",
    legend: SemanticTokensLegend = default_semantic_tokens_legend(),
    include_extended_caps: Bool = False,
    modern_caps: Bool = False,
    client_caps: Optional[InitializeClientCaps] = None,
) -> String:
    _ = client_caps
    var w = JsonWriter(capacity=1920 if modern_caps else 1280)
    w.write_raw_lit('{"capabilities":{')
    if modern_caps:
        w.write_raw_lit('"callHierarchyProvider":true,')
        w.write_raw_lit(
            '"codeActionProvider":{"codeActionKinds":["quickfix","refactor","refactor.extract","refactor.rewrite","source.fixAll","source.organizeImports"]},'
        )
        w.write_raw_lit('"codeLensProvider":{"resolveProvider":true},')
        w.write_raw_lit(
            '"completionProvider":{"resolveProvider":true,"triggerCharacters":[".","("]},'
        )
        w.write_raw_lit('"definitionProvider":true,')
        w.write_raw_lit(
            '"diagnosticProvider":{"identifier":"mo-lsp","interFileDependencies":true,"workspaceDiagnostics":true},'
        )
        w.write_raw_lit('"documentFormattingProvider":true,')
        w.write_raw_lit('"documentHighlightProvider":true,')
        w.write_raw_lit('"documentLinkProvider":true,')
        w.write_raw_lit(
            '"documentOnTypeFormattingProvider":{"firstTriggerCharacter":"\\n","moreTriggerCharacter":[":"]},'
        )
        w.write_raw_lit('"documentRangeFormattingProvider":true,')
        w.write_raw_lit('"documentSymbolProvider":true,')
        w.write_raw_lit('"foldingRangeProvider":true,')
        w.write_raw_lit('"hoverProvider":true,')
        w.write_raw_lit('"implementationProvider":true,')
        w.write_raw_lit('"inlayHintProvider":{"resolveProvider":true},')
        w.write_raw_lit('"linkedEditingRangeProvider":true,')
        w.write_raw_lit(
            '"notebookDocumentSync":{"notebookSelector":[{"cells":[{"language":"mojo"}],"notebook":{"notebookType":"jupyter-notebook","scheme":"file"}}]},'
        )
        w.write_raw_lit('"positionEncoding":"utf-16",')
        w.write_raw_lit('"referencesProvider":true,')
        w.write_raw_lit('"renameProvider":{"prepareProvider":true},')
        w.write_raw_lit('"selectionRangeProvider":true,')
        w.write_raw_lit(
            '"semanticTokensProvider":{"full":{"delta":true},"legend":'
        )
        w.write_raw(encode_semantic_tokens_legend(legend))
        w.write_raw_lit(',"range":true},')
        w.write_raw_lit(
            '"signatureHelpProvider":{"retriggerCharacters":[",",")"],"triggerCharacters":["(",","]},'
        )
        w.write_raw_lit(
            '"textDocumentSync":{"change":2,"openClose":true,"save":true},'
        )
        w.write_raw_lit('"typeDefinitionProvider":true,')
        w.write_raw_lit('"typeHierarchyProvider":true,')
        w.write_raw_lit(
            '"workspace":{"workspaceFolders":{"changeNotifications":true,"supported":true}},'
        )
        w.write_raw_lit('"workspaceSymbolProvider":true')
    else:
        w.write_raw_lit('"codeActionProvider":true,')
        w.write_raw_lit(
            '"completionProvider":{"resolveProvider":true,"triggerCharacters":[".","("]},'
        )
        w.write_raw_lit('"definitionProvider":true,')
        w.write_raw_lit(
            '"diagnosticProvider":{"identifier":"mo-lsp","interFileDependencies":true,"workspaceDiagnostics":true},'
        )
        w.write_raw_lit('"documentHighlightProvider":true,')
        w.write_raw_lit('"documentSymbolProvider":true,')
        w.write_raw_lit('"foldingRangeProvider":true,')
        w.write_raw_lit('"hoverProvider":true,')
        w.write_raw_lit('"implementationProvider":true,')
        w.write_raw_lit('"inlayHintProvider":true,')
        w.write_raw_lit(
            '"notebookDocumentSync":{"notebookSelector":[{"cells":[{"language":"mojo"}],"notebook":{"notebookType":"jupyter-notebook","scheme":"file"}}]},'
        )
        w.write_raw_lit('"positionEncoding":"utf-16",')
        w.write_raw_lit('"referencesProvider":true,')
        w.write_raw_lit('"renameProvider":{"prepareProvider":true},')
        w.write_raw_lit('"selectionRangeProvider":true,')
        w.write_raw_lit(
            '"semanticTokensProvider":{"full":{"delta":true},"legend":'
        )
        w.write_raw(encode_semantic_tokens_legend(legend))
        w.write_raw_lit(',"range":true},')
        w.write_raw_lit(
            '"signatureHelpProvider":{"triggerCharacters":["(",","]},'
        )
        w.write_raw_lit(
            '"textDocumentSync":{"change":2,"openClose":true,"save":true}'
        )
        if include_extended_caps:
            w.write_raw_lit(
                ',"typeDefinitionProvider":true,"workspaceSymbolProvider":true'
            )
    w.write_raw_lit('},"serverInfo":{"name":')
    w.write_str(server_name)
    w.write_raw_lit(',"version":')
    w.write_str(server_version)
    w.write_raw_lit("}}")
    return w^.take()


def encode_hover(hov: LspHover) -> String:
    var w = JsonWriter(capacity=hov.contents.byte_length() + 96)
    w.write_raw_lit('{"contents":{"kind":"markdown","value":')
    w.write_str(hov.contents)
    w.write_raw_lit("}")
    if case .some(rng) = hov.range:
        w.write_raw_lit(',"range":')
        _write_range(w, rng)
    w.write_raw_lit("}")
    return w^.take()


def _write_definition_target(mut w: JsonWriter, target: LspDefinitionTarget):
    if not target.is_mojoc:
        if case .some(loc) = target.location:
            _write_location(w, loc)
            return
        w.write_null()
        return
    if case .some(vuri) = target.virtual_uri:
        w.write_raw_lit('{"uri":')
        w.write_str(vuri)
        w.write_raw_lit(
            ',"range":{"start":{"line":0,"character":0},"end":{"line":0,"character":0}}}'
        )
        return
    w.write_null()


def encode_definition(target: LspDefinitionTarget) -> String:
    var w = JsonWriter(capacity=160)
    _write_definition_target(w, target)
    return w^.take()


def encode_references(locs: List[LspLocation]) -> String:
    var w = JsonWriter(capacity=len(locs) * 96 + 8)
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


def _write_sort_text_str(mut w: JsonWriter, priority: UInt8, label: String):
    var p = Int(priority)
    w.write_byte(UInt8(0x22))
    if p < 10:
        w.write_byte(UInt8(48))
        w.write_byte(UInt8(48 + p))
    else:
        w.write_uint(UInt32(p))
    w.write_byte(UInt8(0x5F))  # '_'
    write_json_escaped_bytes(w.buf, label)
    w.write_byte(UInt8(0x22))


def _write_completion_item(mut w: JsonWriter, it: LspCompletionItem):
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
    if it.insert_text_format != LSP_INSERT_TEXT_PLAIN:
        w.write_raw_lit(',"insertTextFormat":')
        w.write_int_val(it.insert_text_format)
    if it.filter_text.byte_length() > 0:
        w.write_raw_lit(',"filterText":')
        w.write_str(it.filter_text)
    w.write_raw_lit(',"sortText":')
    _write_sort_text_str(w, it.sort_priority, it.label)
    if (
        it.label_detail.byte_length() > 0
        or it.label_description.byte_length() > 0
    ):
        w.write_raw_lit(',"labelDetails":{')
        var lfirst = True
        if it.label_description.byte_length() > 0:
            w.write_key("description", first=lfirst)
            lfirst = False
            w.write_str(it.label_description)
        if it.label_detail.byte_length() > 0:
            w.write_key("detail", first=lfirst)
            w.write_str(it.label_detail)
        w.write_raw_lit("}")
    if case .some(doc) = it.docstring:
        if doc.byte_length() > 0:
            w.write_raw_lit(',"documentation":{"kind":"markdown","value":')
            w.write_str(doc)
            w.write_raw_lit("}")
    if len(it.commit_characters) > 0:
        w.write_raw_lit(',"commitCharacters":[')
        for ci in range(len(it.commit_characters)):
            if ci > 0:
                w.write_raw_lit(",")
            w.write_str(it.commit_characters[ci])
        w.write_raw_lit("]")
    if len(it.additional_text_edits) > 0:
        w.write_raw_lit(',"additionalTextEdits":[')
        for ei in range(len(it.additional_text_edits)):
            if ei > 0:
                w.write_raw_lit(",")
            _write_text_edit(w, it.additional_text_edits[ei])
        w.write_raw_lit("]")
    if it.deprecated:
        w.write_raw_lit(',"tags":[1]')
    if it.data_json.byte_length() > 0:
        w.write_raw_lit(',"data":')
        w.write_raw(it.data_json)
    w.write_raw_lit("}")


def encode_completion_item(it: LspCompletionItem) -> String:
    var w = JsonWriter(capacity=192)
    _write_completion_item(w, it)
    return w^.take()


def encode_completion_items(items: List[LspCompletionItem]) -> String:
    var w = JsonWriter(capacity=len(items) * 128 + 8)
    w.write_raw_lit("[")
    for i in range(len(items)):
        if i > 0:
            w.write_raw_lit(",")
        _write_completion_item(w, items[i])
    w.write_raw_lit("]")
    return w^.take()


def encode_completion_list(lst: LspCompletionList) -> String:
    var w = JsonWriter(capacity=len(lst.items) * 128 + 32)
    w.write_raw_lit('{"isIncomplete":')
    w.write_bool(lst.is_incomplete)
    w.write_raw_lit(',"items":[')
    for i in range(len(lst.items)):
        if i > 0:
            w.write_raw_lit(",")
        _write_completion_item(w, lst.items[i])
    w.write_raw_lit("]}")
    return w^.take()


def _utf16_unit_len(bytes: ImmSpan[UInt8, _]) -> Int:
    var total = 0
    var i = 0
    var n = len(bytes)
    while i < n:
        var b = bytes[i]
        if b < UInt8(0x80):
            total += 1
            i += 1
        elif (b & UInt8(0xE0)) == UInt8(0xC0) and i + 1 < n:
            total += 1
            i += 2
        elif (b & UInt8(0xF0)) == UInt8(0xE0) and i + 2 < n:
            total += 1
            i += 3
        elif (b & UInt8(0xF8)) == UInt8(0xF0) and i + 3 < n:
            total += 2
            i += 4
        else:
            total += 1
            i += 1
    return total


def _advance_sig_trivia(
    bs: ImmSpan[UInt8, _],
    mut i: Int,
    end: Int,
    mut quote: UInt8,
    mut is_triple: Bool,
) -> Bool:
    """Consume active string content, string openers, or `# ...\\n` line comments.
    """
    var b = bs[i]
    if quote != 0:
        if b == UInt8(ord("\\")) and i + 1 < end:
            i += 2
            return True
        if is_triple:
            if (
                b == quote
                and i + 2 < end
                and bs[i + 1] == quote
                and bs[i + 2] == quote
            ):
                i += 3
                quote = 0
                is_triple = False
                return True
        elif b == quote:
            quote = 0
        i += 1
        return True
    if b == UInt8(ord("#")):
        while i < end and bs[i] != UInt8(ord("\n")):
            i += 1
        if i < end:
            i += 1
        return True
    if b == UInt8(ord('"')) or b == UInt8(ord("'")):
        if i + 2 < end and bs[i + 1] == b and bs[i + 2] == b:
            quote = b
            is_triple = True
            i += 3
        else:
            quote = b
            is_triple = False
            i += 1
        return True
    return False


def _find_sig_param_parens(bytes: ImmSpan[UInt8, _]) -> Tuple[Int, Int]:
    var n = len(bytes)
    var bracket_depth = 0
    var brace_depth = 0
    var open_idx = -1
    var paren_depth = 0
    var quote: UInt8 = 0
    var is_triple = False
    var i = 0
    while i < n:
        if _advance_sig_trivia(bytes, i, n, quote, is_triple):
            continue
        var b = bytes[i]
        if b == UInt8(ord("[")):
            bracket_depth += 1
        elif b == UInt8(ord("]")) and bracket_depth > 0:
            bracket_depth -= 1
        elif b == UInt8(ord("{")):
            brace_depth += 1
        elif b == UInt8(ord("}")) and brace_depth > 0:
            brace_depth -= 1
        elif b == UInt8(ord("(")):
            if open_idx < 0 and bracket_depth == 0 and brace_depth == 0:
                open_idx = i
                paren_depth = 1
            elif open_idx >= 0:
                paren_depth += 1
        elif b == UInt8(ord(")")) and open_idx >= 0:
            paren_depth -= 1
            if paren_depth == 0:
                return (open_idx, i)
        i += 1
    return (-1, -1)


def _is_param_ws(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\n"))
        or b == UInt8(ord("\r"))
    )


def _is_param_boundary_after(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(")"))
        or b == UInt8(ord(","))
        or b == UInt8(ord(":"))
        or b == UInt8(ord("="))
        or b == UInt8(ord(" "))
        or b == UInt8(ord("\t"))
        or b == UInt8(ord("\n"))
        or b == UInt8(ord("\r"))
    )


def _split_sig_param_slots(
    sig_bytes: ImmSpan[UInt8, _], open_paren: Int, close_paren: Int
) -> List[Tuple[Int, Int]]:
    """Split top-level comma-separated parameter slots `[start, end)` inside `(...)`.
    """
    var slots = List[Tuple[Int, Int]]()
    if open_paren < 0 or close_paren <= open_paren + 1:
        return slots^
    var slot_s = open_paren + 1
    var paren_depth = 0
    var bracket_depth = 0
    var brace_depth = 0
    var quote: UInt8 = 0
    var is_triple = False
    var i = open_paren + 1
    while i < close_paren:
        if _advance_sig_trivia(sig_bytes, i, close_paren, quote, is_triple):
            continue
        var b = sig_bytes[i]
        if b == UInt8(ord("(")):
            paren_depth += 1
        elif b == UInt8(ord(")")):
            if paren_depth == 0:
                return List[Tuple[Int, Int]]()
            paren_depth -= 1
        elif b == UInt8(ord("[")):
            bracket_depth += 1
        elif b == UInt8(ord("]")):
            if bracket_depth == 0:
                return List[Tuple[Int, Int]]()
            bracket_depth -= 1
        elif b == UInt8(ord("{")):
            brace_depth += 1
        elif b == UInt8(ord("}")):
            if brace_depth == 0:
                return List[Tuple[Int, Int]]()
            brace_depth -= 1
        elif (
            b == UInt8(ord(","))
            and paren_depth == 0
            and bracket_depth == 0
            and brace_depth == 0
        ):
            var ts = slot_s
            var te = i
            while ts < te and _is_param_ws(sig_bytes[ts]):
                ts += 1
            while te > ts and _is_param_ws(sig_bytes[te - 1]):
                te -= 1
            if ts < te:
                slots.append((ts, te))
            slot_s = i + 1
        i += 1
    if quote != 0 or paren_depth != 0 or bracket_depth != 0 or brace_depth != 0:
        return List[Tuple[Int, Int]]()
    var ts = slot_s
    var te = close_paren
    while ts < te and _is_param_ws(sig_bytes[ts]):
        ts += 1
    while te > ts and _is_param_ws(sig_bytes[te - 1]):
        te -= 1
    if ts < te:
        slots.append((ts, te))
    return slots^


def _skip_param_keyword_at(
    sig_bytes: ImmSpan[UInt8, _], pos: Int, slot_e: Int, kw: StaticString
) -> Int:
    var kbs = kw.as_bytes()
    var klen = len(kbs)
    if pos + klen >= slot_e:
        return pos
    for i in range(klen):
        if sig_bytes[pos + i] != kbs[i]:
            return pos
    if not _is_param_ws(sig_bytes[pos + klen]):
        return pos
    var p = pos + klen
    while p < slot_e and _is_param_ws(sig_bytes[p]):
        p += 1
    return p


def _skip_ref_keyword_at(
    sig_bytes: ImmSpan[UInt8, _], pos: Int, slot_e: Int
) -> Int:
    if pos + 3 >= slot_e:
        return pos
    if (
        sig_bytes[pos] != UInt8(ord("r"))
        or sig_bytes[pos + 1] != UInt8(ord("e"))
        or sig_bytes[pos + 2] != UInt8(ord("f"))
    ):
        return pos
    var p = pos + 3
    var saw_ws = False
    while p < slot_e and _is_param_ws(sig_bytes[p]):
        saw_ws = True
        p += 1
    if p < slot_e and sig_bytes[p] == UInt8(ord("[")):
        var depth = 0
        var quote: UInt8 = 0
        var is_triple = False
        while p < slot_e:
            if _advance_sig_trivia(sig_bytes, p, slot_e, quote, is_triple):
                continue
            var b = sig_bytes[p]
            if b == UInt8(ord("[")):
                depth += 1
            elif b == UInt8(ord("]")):
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        if depth != 0 or quote != 0:
            return pos
        while p < slot_e and _is_param_ws(sig_bytes[p]):
            p += 1
        return p if p < slot_e else pos
    if not saw_ws or p >= slot_e:
        return pos
    return p


def _skip_ownership_keywords(
    sig_bytes: ImmSpan[UInt8, _], pos: Int, slot_e: Int
) -> Int:
    var p = pos
    while p < slot_e:
        var np = _skip_param_keyword_at(sig_bytes, p, slot_e, "read")
        if np == p:
            np = _skip_param_keyword_at(sig_bytes, p, slot_e, "mut")
        if np == p:
            np = _skip_param_keyword_at(sig_bytes, p, slot_e, "var")
        if np == p:
            np = _skip_param_keyword_at(sig_bytes, p, slot_e, "out")
        if np == p:
            np = _skip_param_keyword_at(sig_bytes, p, slot_e, "owned")
        if np == p:
            np = _skip_param_keyword_at(sig_bytes, p, slot_e, "deinit")
        if np == p:
            np = _skip_param_keyword_at(sig_bytes, p, slot_e, "borrowed")
        if np == p:
            np = _skip_param_keyword_at(sig_bytes, p, slot_e, "inout")
        if np == p:
            np = _skip_ref_keyword_at(sig_bytes, p, slot_e)
        if np == p:
            break
        p = np
    return p


def _match_slot_prefix(
    sig_bytes: ImmSpan[UInt8, _],
    cand_s: Int,
    slot_e: Int,
    param_bytes: ImmSpan[UInt8, _],
) -> Bool:
    var plen = len(param_bytes)
    if plen == 0 or cand_s < 0 or cand_s + plen > slot_e:
        return False
    for k in range(plen):
        if sig_bytes[cand_s + k] != param_bytes[k]:
            return False
    var after = cand_s + plen
    while after < slot_e and _is_param_ws(sig_bytes[after]):
        after += 1
    if after == slot_e:
        return True
    return _is_param_boundary_after(sig_bytes[after])


def _match_param_in_slot(
    sig_bytes: ImmSpan[UInt8, _],
    slot_s: Int,
    slot_e: Int,
    param_bytes: ImmSpan[UInt8, _],
) -> Tuple[Bool, Int, Int]:
    """Match `param_bytes` only against the parameter slot header, never `: Type` or `= default`.
    """
    var plen = len(param_bytes)
    if plen == 0 or slot_e <= slot_s:
        return (False, -1, -1)
    # Exact trimmed full-slot match (covers full `name: Type = default`, `*`, `/`, etc.).
    if slot_e - slot_s == plen:
        var full_eq = True
        for k in range(plen):
            if sig_bytes[slot_s + k] != param_bytes[k]:
                full_eq = False
                break
        if full_eq:
            return (True, slot_s, slot_e)
    # Parameter-name prefix right at slot start (covers `a` in `a: Int`, `*args` in `*args: Int`, etc.).
    if _match_slot_prefix(sig_bytes, slot_s, slot_e, param_bytes):
        return (True, slot_s, slot_s + plen)
    # After optional `*`/`**`.
    var star_s = slot_s
    while star_s < slot_e and sig_bytes[star_s] == UInt8(ord("*")):
        star_s += 1
    if star_s != slot_s and _match_slot_prefix(
        sig_bytes, star_s, slot_e, param_bytes
    ):
        return (True, star_s, star_s + plen)
    # After optional Mojo ownership keywords (`read`, `mut`, `var`, `out`, `owned`, `deinit`, `borrowed`, `inout`, `ref[...]`).
    var name_s = _skip_ownership_keywords(sig_bytes, star_s, slot_e)
    if (
        name_s != slot_s
        and name_s != star_s
        and _match_slot_prefix(sig_bytes, name_s, slot_e, param_bytes)
    ):
        return (True, name_s, name_s + plen)
    return (False, -1, -1)


def _locate_param_utf16_range_in_slots(
    sig_bytes: ImmSpan[UInt8, _],
    slots: List[Tuple[Int, Int]],
    start_slot: Int,
    param_bytes: ImmSpan[UInt8, _],
) -> Tuple[Bool, Int, Int, Int]:
    """Return `(found_unique, utf16_start, utf16_end, next_slot_idx)`."""
    if len(param_bytes) == 0 or start_slot < 0 or start_slot >= len(slots):
        return (False, 0, 0, start_slot)
    var matches = 0
    var hit_b0 = -1
    var hit_b1 = -1
    var hit_slot = -1
    for si in range(start_slot, len(slots)):
        var m = _match_param_in_slot(
            sig_bytes, slots[si][0], slots[si][1], param_bytes
        )
        if m[0]:
            matches += 1
            if matches == 1:
                hit_b0 = m[1]
                hit_b1 = m[2]
                hit_slot = si
    if matches != 1 or hit_b0 < 0:
        return (False, 0, 0, start_slot)
    var s_u16 = _utf16_unit_len(sig_bytes[0:hit_b0])
    var e_u16 = s_u16 + _utf16_unit_len(sig_bytes[hit_b0:hit_b1])
    return (True, s_u16, e_u16, hit_slot + 1)


def encode_signature_help(
    sh: LspSignatureHelp, label_offset_support: Bool = False
) -> String:
    var w = JsonWriter(capacity=len(sh.signatures) * 128 + 64)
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
        var sig_bytes = sig.label.as_bytes()
        var parens = _find_sig_param_parens(sig_bytes)
        var slots = _split_sig_param_slots(sig_bytes, parens[0], parens[1])
        var slot_pos = 0
        for pi in range(len(sig.parameters)):
            if pi > 0:
                w.write_raw_lit(",")
            w.write_raw_lit('{"label":')
            var emitted_offset = False
            if label_offset_support and len(slots) > 0:
                var loc = _locate_param_utf16_range_in_slots(
                    sig_bytes,
                    slots,
                    slot_pos,
                    sig.parameters[pi].label.as_bytes(),
                )
                if loc[0]:
                    w.write_raw_lit("[")
                    w.write_int_val(loc[1])
                    w.write_raw_lit(",")
                    w.write_int_val(loc[2])
                    w.write_raw_lit("]")
                    slot_pos = loc[3]
                    emitted_offset = True
            if not emitted_offset:
                w.write_str(sig.parameters[pi].label)
            w.write_raw_lit("}")
        w.write_raw_lit("]}")
    w.write_raw_lit('],"activeSignature":')
    w.write_int(Int64(sh.active_signature))
    w.write_raw_lit(',"activeParameter":')
    w.write_int(Int64(sh.active_parameter))
    w.write_raw_lit("}")
    return w^.take()


def _lsp_severity_code(sev: Severity) -> Int64:
    if sev == Severity.ERROR:
        return 1
    if sev == Severity.WARNING:
        return 2
    return 3


def _write_diagnostic(
    mut w: JsonWriter, d: LspDiagnostic, include_code: Bool = True
):
    w.write_raw_lit("{")
    var first = True
    if d.category.byte_length() > 0:
        w.write_key("category", first=first)
        first = False
        w.write_str(d.category)
    if include_code and d.code.byte_length() > 0:
        w.write_key("code", first=first)
        first = False
        w.write_str(d.code)
    w.write_key("message", first=first)
    w.write_str(d.message)
    w.write_raw_lit(',"range":')
    _write_range(w, d.range)
    if len(d.notes) > 0:
        w.write_raw_lit(',"relatedInformation":[')
        for ni in range(len(d.notes)):
            if ni > 0:
                w.write_raw_lit(",")
            ref note = d.notes[ni]
            w.write_raw_lit('{"location":{"range":')
            _write_range(w, note.range)
            w.write_raw_lit(',"uri":')
            w.write_str(fs_path_to_uri(note.file_path))
            w.write_raw_lit('},"message":')
            w.write_str(note.message)
            w.write_raw_lit("}")
        w.write_raw_lit("]")
    w.write_raw_lit(',"severity":')
    w.write_int(_lsp_severity_code(d.severity))
    w.write_raw_lit(',"source":')
    w.write_str(d.source if d.source.byte_length() > 0 else String("mojo"))
    if len(d.tags) > 0:
        w.write_raw_lit(',"tags":[')
        for ti in range(len(d.tags)):
            if ti > 0:
                w.write_raw_lit(",")
            w.write_int_val(d.tags[ti])
        w.write_raw_lit("]")
    w.write_raw_lit("}")


def encode_publish_diagnostics(
    uri: String,
    diags: List[LspDiagnostic],
    version: Optional[Int64] = None,
    include_code: Bool = False,
) -> String:
    var w = JsonWriter(capacity=len(diags) * 160 + uri.byte_length() + 64)
    w.write_raw_lit('{"diagnostics":[')
    for i in range(len(diags)):
        if i > 0:
            w.write_raw_lit(",")
        _write_diagnostic(w, diags[i], include_code=include_code)
    w.write_raw_lit('],"uri":')
    w.write_str(uri)
    if case .some(ver) = version:
        w.write_raw_lit(',"version":')
        w.write_int(ver)
    w.write_raw_lit("}")
    return encode_notification("textDocument/publishDiagnostics", w^.take())


def encode_document_diagnostic_full(
    result_id: String, diags: List[LspDiagnostic]
) -> String:
    """Encode LSP 3.17 `RelatedFullDocumentDiagnosticReport`."""
    var w = JsonWriter(capacity=len(diags) * 160 + result_id.byte_length() + 48)
    w.write_raw_lit('{"kind":"full","resultId":')
    w.write_str(result_id)
    w.write_raw_lit(',"items":[')
    for i in range(len(diags)):
        if i > 0:
            w.write_raw_lit(",")
        _write_diagnostic(w, diags[i])
    w.write_raw_lit("]}")
    return w^.take()


def encode_document_diagnostic_unchanged(result_id: String) -> String:
    """Encode LSP 3.17 `RelatedUnchangedDocumentDiagnosticReport`."""
    var w = JsonWriter(capacity=result_id.byte_length() + 40)
    w.write_raw_lit('{"kind":"unchanged","resultId":')
    w.write_str(result_id)
    w.write_raw_lit("}")
    return w^.take()


def encode_workspace_diagnostic_report(
    reports: List[WorkspaceDocumentDiagnosticReport],
) -> String:
    """Encode LSP 3.17 `WorkspaceDiagnosticReport`."""
    var w = JsonWriter(capacity=len(reports) * 192 + 32)
    w.write_raw_lit('{"items":[')
    for i in range(len(reports)):
        if i > 0:
            w.write_raw_lit(",")
        ref r = reports[i]
        w.write_raw_lit('{"kind":')
        if r.unchanged:
            w.write_raw_lit('"unchanged"')
        else:
            w.write_raw_lit('"full"')
        w.write_raw_lit(',"uri":')
        w.write_str(r.uri)
        if case .some(ver) = r.version:
            w.write_raw_lit(',"version":')
            w.write_int(ver)
        else:
            w.write_raw_lit(',"version":null')
        w.write_raw_lit(',"resultId":')
        w.write_str(r.result_id)
        if not r.unchanged:
            w.write_raw_lit(',"items":[')
            for j in range(len(r.items)):
                if j > 0:
                    w.write_raw_lit(",")
                _write_diagnostic(w, r.items[j])
            w.write_raw_lit("]")
        w.write_raw_lit("}")
    w.write_raw_lit("]}")
    return w^.take()


def encode_diagnostic_refresh_request(id: JsonRpcId) -> String:
    return encode_server_request(
        id, "workspace/diagnostic/refresh", String("null")
    )


def _write_u32_array(mut w: JsonWriter, data: List[UInt32]):
    w.write_raw_lit("[")
    for i in range(len(data)):
        if i > 0:
            w.write_raw_lit(",")
        w.write_uint(data[i])
    w.write_raw_lit("]")


def encode_semantic_tokens(tokens: SemanticTokens) -> String:
    var w = JsonWriter(capacity=len(tokens.data) * 4 + 48)
    w.write_raw_lit("{")
    var first = True
    if case .some(rid) = tokens.result_id:
        w.write_key("resultId", first=first)
        w.write_str(rid)
        first = False
    w.write_key("data", first=first)
    _write_u32_array(w, tokens.data)
    w.write_raw_lit("}")
    return w^.take()


def encode_semantic_tokens_delta(delta: SemanticTokensDelta) -> String:
    var w = JsonWriter(capacity=len(delta.edits) * 48 + 48)
    w.write_raw_lit("{")
    var first = True
    if case .some(rid) = delta.result_id:
        w.write_key("resultId", first=first)
        w.write_str(rid)
        first = False
    w.write_key("edits", first=first)
    w.write_raw_lit("[")
    for i in range(len(delta.edits)):
        if i > 0:
            w.write_raw_lit(",")
        ref e = delta.edits[i]
        w.write_raw_lit('{"start":')
        w.write_uint(e.start)
        w.write_raw_lit(',"deleteCount":')
        w.write_uint(e.delete_count)
        if len(e.data) > 0:
            w.write_raw_lit(',"data":')
            _write_u32_array(w, e.data)
        w.write_raw_lit("}")
    w.write_raw_lit("]}")
    return w^.take()


@inline(.never)
def _write_doc_symbol_node(
    tree: DocumentSymbolTree, idx: Int, mut w: JsonWriter, depth: Int
):
    if idx < 0 or idx >= len(tree.nodes) or depth > 64:
        return
    ref n = tree.nodes[idx]
    w.write_raw_lit('{"name":')
    w.write_str(n.name)
    if n.detail.byte_length() > 0:
        w.write_raw_lit(',"detail":')
        w.write_str(n.detail)
    w.write_raw_lit(',"kind":')
    w.write_int_val(n.kind)
    if n.deprecated:
        w.write_raw_lit(',"deprecated":true')
    w.write_raw_lit(',"range":')
    _write_range(w, n.range)
    w.write_raw_lit(',"selectionRange":')
    _write_range(w, n.selection_range)
    if len(n.children) > 0:
        w.write_raw_lit(',"children":[')
        for ci in range(len(n.children)):
            if ci > 0:
                w.write_raw_lit(",")
            _write_doc_symbol_node(tree, n.children[ci], w, depth + 1)
        w.write_raw_lit("]")
    w.write_raw_lit("}")


def encode_document_symbols(tree: DocumentSymbolTree) -> String:
    var w = JsonWriter(capacity=len(tree.nodes) * 140 + 8)
    w.write_raw_lit("[")
    for i in range(len(tree.roots)):
        if i > 0:
            w.write_raw_lit(",")
        _write_doc_symbol_node(tree, tree.roots[i], w, 0)
    w.write_raw_lit("]")
    return w^.take()


def encode_workspace_symbols(syms: List[LspWorkspaceSymbol]) -> String:
    var w = JsonWriter(capacity=len(syms) * 128 + 8)
    w.write_raw_lit("[")
    for i in range(len(syms)):
        if i > 0:
            w.write_raw_lit(",")
        ref s = syms[i]
        w.write_raw_lit('{"name":')
        w.write_str(s.name)
        w.write_raw_lit(',"kind":')
        w.write_int_val(s.kind)
        if s.container_name.byte_length() > 0:
            w.write_raw_lit(',"containerName":')
            w.write_str(s.container_name)
        w.write_raw_lit(',"location":')
        _write_location(w, s.location)
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def _write_inlay_hint(mut w: JsonWriter, h: LspInlayHint):
    w.write_raw_lit('{"position":')
    _write_position(w, h.position)
    w.write_raw_lit(',"label":')
    if len(h.label_parts) > 0:
        w.write_raw_lit("[")
        for pi in range(len(h.label_parts)):
            if pi > 0:
                w.write_raw_lit(",")
            ref part = h.label_parts[pi]
            w.write_raw_lit('{"value":')
            w.write_str(part.value)
            if case .some(ref loc) = part.location:
                w.write_raw_lit(',"location":')
                _write_location(w, loc)
            if case .some(ref ptip) = part.tooltip:
                w.write_raw_lit(',"tooltip":')
                w.write_str(ptip)
            w.write_raw_lit("}")
        w.write_raw_lit("]")
    else:
        w.write_str(h.label)
    w.write_raw_lit(',"kind":')
    w.write_int_val(h.kind)
    if h.padding_left:
        w.write_raw_lit(',"paddingLeft":true')
    if h.padding_right:
        w.write_raw_lit(',"paddingRight":true')
    if case .some(ref tip) = h.tooltip:
        w.write_raw_lit(',"tooltip":')
        w.write_str(tip)
    if h.data_json.byte_length() > 0:
        w.write_raw_lit(',"data":')
        w.write_raw(h.data_json)
    w.write_raw_lit("}")


def encode_inlay_hint(hint: LspInlayHint) -> String:
    var w = JsonWriter(capacity=160)
    _write_inlay_hint(w, hint)
    return w^.take()


def encode_inlay_hints(hints: List[LspInlayHint]) -> String:
    var w = JsonWriter(capacity=len(hints) * 96 + 8)
    w.write_raw_lit("[")
    for i in range(len(hints)):
        if i > 0:
            w.write_raw_lit(",")
        _write_inlay_hint(w, hints[i])
    w.write_raw_lit("]")
    return w^.take()


def encode_document_highlights(hls: List[LspDocumentHighlight]) -> String:
    var w = JsonWriter(capacity=len(hls) * 64 + 8)
    w.write_raw_lit("[")
    for i in range(len(hls)):
        if i > 0:
            w.write_raw_lit(",")
        w.write_raw_lit('{"range":')
        _write_range(w, hls[i].range)
        w.write_raw_lit(',"kind":')
        w.write_int_val(hls[i].kind)
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def encode_folding_ranges(ranges: List[LspFoldingRange]) -> String:
    var w = JsonWriter(capacity=len(ranges) * 64 + 8)
    w.write_raw_lit("[")
    for i in range(len(ranges)):
        if i > 0:
            w.write_raw_lit(",")
        ref r = ranges[i]
        w.write_raw_lit('{"startLine":')
        w.write_uint(r.start_line)
        w.write_raw_lit(',"endLine":')
        w.write_uint(r.end_line)
        if case .some(sc) = r.start_character:
            w.write_raw_lit(',"startCharacter":')
            w.write_uint(sc)
        if case .some(ec) = r.end_character:
            w.write_raw_lit(',"endCharacter":')
            w.write_uint(ec)
        if r.kind.byte_length() > 0:
            w.write_raw_lit(',"kind":')
            w.write_str(r.kind)
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def encode_selection_ranges(chains: List[List[LspRange]]) -> String:
    """Encode `SelectionRange[]` where each inner list is ordered innermost -> outermost.
    """
    var w = JsonWriter(capacity=len(chains) * 192 + 8)
    w.write_raw_lit("[")
    var emitted = 0
    for i in range(len(chains)):
        ref chain = chains[i]
        if len(chain) == 0:
            continue
        if emitted > 0:
            w.write_raw_lit(",")
        emitted += 1
        for j in range(len(chain)):
            w.write_raw_lit('{"range":')
            _write_range(w, chain[j])
            if j + 1 < len(chain):
                w.write_raw_lit(',"parent":')
        for _ in range(len(chain)):
            w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def encode_prepare_rename(res: LspPrepareRenameResult) -> String:
    var w = JsonWriter(capacity=96)
    w.write_raw_lit('{"range":')
    _write_range(w, res.range)
    w.write_raw_lit(',"placeholder":')
    w.write_str(res.placeholder)
    w.write_raw_lit("}")
    return w^.take()


def encode_code_actions(actions: List[LspCodeAction]) -> String:
    var w = JsonWriter(capacity=len(actions) * 160 + 8)
    w.write_raw_lit("[")
    for i in range(len(actions)):
        if i > 0:
            w.write_raw_lit(",")
        ref a = actions[i]
        w.write_raw_lit("{")
        var first = True
        if a.command_name.byte_length() > 0:
            w.write_key("command", first=first)
            first = False
            w.write_raw_lit('{"command":')
            w.write_str(a.command_name)
            w.write_raw_lit(',"title":')
            w.write_str(a.command_title)
            w.write_raw_lit("}")
        if len(a.diagnostics) > 0:
            w.write_key("diagnostics", first=first)
            first = False
            w.write_raw_lit("[")
            for di in range(len(a.diagnostics)):
                if di > 0:
                    w.write_raw_lit(",")
                _write_diagnostic(w, a.diagnostics[di])
            w.write_raw_lit("]")
        if case .some(ref edit) = a.edit:
            w.write_key("edit", first=first)
            first = False
            _write_workspace_edit(w, edit)
        if a.is_preferred:
            w.write_key("isPreferred", first=first)
            first = False
            w.write_raw_lit("true")
        if a.kind.byte_length() > 0:
            w.write_key("kind", first=first)
            first = False
            w.write_str(a.kind)
        w.write_key("title", first=first)
        w.write_str(a.title)
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def _write_hierarchy_item(
    mut w: JsonWriter,
    name: String,
    kind: Int,
    tags: List[Int],
    detail: String,
    uri: String,
    item_range: LspRange,
    selection_range: LspRange,
    data_json: String,
):
    w.write_raw_lit("{")
    var first = True
    if data_json.byte_length() > 0:
        w.write_key("data", first=first)
        first = False
        w.write_raw(data_json)
    if detail.byte_length() > 0:
        w.write_key("detail", first=first)
        first = False
        w.write_str(detail)
    w.write_key("kind", first=first)
    w.write_int_val(kind)
    w.write_raw_lit(',"name":')
    w.write_str(name)
    w.write_raw_lit(',"range":')
    _write_range(w, item_range)
    w.write_raw_lit(',"selectionRange":')
    _write_range(w, selection_range)
    if len(tags) > 0:
        w.write_raw_lit(',"tags":[')
        for ti in range(len(tags)):
            if ti > 0:
                w.write_raw_lit(",")
            w.write_int_val(tags[ti])
        w.write_raw_lit("]")
    w.write_raw_lit(',"uri":')
    w.write_str(fs_path_to_uri(uri))
    w.write_raw_lit("}")


def _write_range_array(mut w: JsonWriter, ranges: List[LspRange]):
    w.write_raw_lit("[")
    for i in range(len(ranges)):
        if i > 0:
            w.write_raw_lit(",")
        _write_range(w, ranges[i])
    w.write_raw_lit("]")


def encode_call_hierarchy_items(items: List[LspCallHierarchyItem]) -> String:
    """Encode `CallHierarchyItem[]`."""
    var w = JsonWriter(capacity=len(items) * 160 + 8)
    w.write_raw_lit("[")
    for i in range(len(items)):
        if i > 0:
            w.write_raw_lit(",")
        ref it = items[i]
        _write_hierarchy_item(
            w,
            it.name,
            it.kind,
            it.tags,
            it.detail,
            it.uri,
            it.range,
            it.selection_range,
            it.data_json,
        )
    w.write_raw_lit("]")
    return w^.take()


def encode_call_hierarchy_incoming_calls(
    calls: List[LspCallHierarchyIncomingCall],
) -> String:
    """Encode `CallHierarchyIncomingCall[]`."""
    var w = JsonWriter(capacity=len(calls) * 200 + 8)
    w.write_raw_lit("[")
    for i in range(len(calls)):
        if i > 0:
            w.write_raw_lit(",")
        ref c = calls[i]
        w.write_raw_lit('{"from":')
        _write_hierarchy_item(
            w,
            c.from_item.name,
            c.from_item.kind,
            c.from_item.tags,
            c.from_item.detail,
            c.from_item.uri,
            c.from_item.range,
            c.from_item.selection_range,
            c.from_item.data_json,
        )
        w.write_raw_lit(',"fromRanges":')
        _write_range_array(w, c.from_ranges)
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def encode_call_hierarchy_outgoing_calls(
    calls: List[LspCallHierarchyOutgoingCall],
) -> String:
    """Encode `CallHierarchyOutgoingCall[]`."""
    var w = JsonWriter(capacity=len(calls) * 200 + 8)
    w.write_raw_lit("[")
    for i in range(len(calls)):
        if i > 0:
            w.write_raw_lit(",")
        ref c = calls[i]
        w.write_raw_lit('{"fromRanges":')
        _write_range_array(w, c.from_ranges)
        w.write_raw_lit(',"to":')
        _write_hierarchy_item(
            w,
            c.to_item.name,
            c.to_item.kind,
            c.to_item.tags,
            c.to_item.detail,
            c.to_item.uri,
            c.to_item.range,
            c.to_item.selection_range,
            c.to_item.data_json,
        )
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def encode_type_hierarchy_items(items: List[LspTypeHierarchyItem]) -> String:
    """Encode `TypeHierarchyItem[]`."""
    var w = JsonWriter(capacity=len(items) * 160 + 8)
    w.write_raw_lit("[")
    for i in range(len(items)):
        if i > 0:
            w.write_raw_lit(",")
        ref it = items[i]
        _write_hierarchy_item(
            w,
            it.name,
            it.kind,
            it.tags,
            it.detail,
            it.uri,
            it.range,
            it.selection_range,
            it.data_json,
        )
    w.write_raw_lit("]")
    return w^.take()


def _write_code_lens(mut w: JsonWriter, lens: LspCodeLens):
    w.write_raw_lit("{")
    var first = True
    if case .some(ref cmd) = lens.command:
        w.write_key("command", first=first)
        first = False
        w.write_raw_lit("{")
        var cfirst = True
        if cmd.arguments_json.byte_length() > 0:
            w.write_key("arguments", first=cfirst)
            cfirst = False
            w.write_raw(cmd.arguments_json)
        w.write_key("command", first=cfirst)
        w.write_str(cmd.command)
        w.write_raw_lit(',"title":')
        w.write_str(cmd.title)
        w.write_raw_lit("}")
    if lens.data_json.byte_length() > 0:
        w.write_key("data", first=first)
        first = False
        w.write_raw(lens.data_json)
    w.write_key("range", first=first)
    _write_range(w, lens.range)
    w.write_raw_lit("}")


def encode_code_lens(lens: LspCodeLens) -> String:
    """Encode a single `CodeLens`."""
    var w = JsonWriter(capacity=160)
    _write_code_lens(w, lens)
    return w^.take()


def encode_code_lenses(lenses: List[LspCodeLens]) -> String:
    """Encode `CodeLens[]`."""
    var w = JsonWriter(capacity=len(lenses) * 128 + 8)
    w.write_raw_lit("[")
    for i in range(len(lenses)):
        if i > 0:
            w.write_raw_lit(",")
        _write_code_lens(w, lenses[i])
    w.write_raw_lit("]")
    return w^.take()


def encode_document_links(links: List[LspDocumentLink]) -> String:
    """Encode `DocumentLink[]`."""
    var w = JsonWriter(capacity=len(links) * 128 + 8)
    w.write_raw_lit("[")
    for i in range(len(links)):
        if i > 0:
            w.write_raw_lit(",")
        ref l = links[i]
        w.write_raw_lit("{")
        var first = True
        if l.data_json.byte_length() > 0:
            w.write_key("data", first=first)
            first = False
            w.write_raw(l.data_json)
        w.write_key("range", first=first)
        _write_range(w, l.range)
        if l.target.byte_length() > 0:
            w.write_raw_lit(',"target":')
            w.write_str(l.target)
        if l.tooltip.byte_length() > 0:
            w.write_raw_lit(',"tooltip":')
            w.write_str(l.tooltip)
        w.write_raw_lit("}")
    w.write_raw_lit("]")
    return w^.take()


def encode_text_edits(edits: List[LspTextEdit]) -> String:
    """Encode `TextEdit[]`."""
    var w = JsonWriter(capacity=len(edits) * 96 + 8)
    w.write_raw_lit("[")
    for i in range(len(edits)):
        if i > 0:
            w.write_raw_lit(",")
        _write_text_edit(w, edits[i])
    w.write_raw_lit("]")
    return w^.take()


def encode_linked_editing_ranges(
    res: Optional[LspLinkedEditingRanges],
) -> String:
    """Encode `LinkedEditingRanges` (or `null` when absent/empty)."""
    if not res:
        return String("null")
    ref val = res.value()
    if len(val.ranges) == 0:
        return String("null")
    var w = JsonWriter(capacity=len(val.ranges) * 64 + 32)
    w.write_raw_lit('{"ranges":')
    _write_range_array(w, val.ranges)
    if val.word_pattern.byte_length() > 0:
        w.write_raw_lit(',"wordPattern":')
        w.write_str(val.word_pattern)
    w.write_raw_lit("}")
    return w^.take()


def encode_register_watched_files_request(
    id: JsonRpcId,
    registration_id: String = "mo-lsp-watch-mojo",
    glob_pattern: String = "**/*.mojo",
) -> String:
    """Encode dynamic `client/registerCapability` for `workspace/didChangeWatchedFiles`.
    """
    var w = JsonWriter(capacity=192)
    w.write_raw_lit('{"registrations":[{"id":')
    w.write_str(registration_id)
    w.write_raw_lit(
        ',"method":"workspace/didChangeWatchedFiles","registerOptions":{"watchers":[{"globPattern":'
    )
    w.write_str(glob_pattern)
    w.write_raw_lit(',"kind":7}]}}]}')
    return encode_server_request(id, "client/registerCapability", w^.take())


def encode_register_watched_files_multi_request(
    id: JsonRpcId,
    registration_id: String,
    globs: List[String],
) -> String:
    """Encode dynamic `client/registerCapability` watching multiple glob patterns.
    """
    var w = JsonWriter(capacity=128 + len(globs) * 48)
    w.write_raw_lit('{"registrations":[{"id":')
    w.write_str(registration_id)
    w.write_raw_lit(
        ',"method":"workspace/didChangeWatchedFiles","registerOptions":{"watchers":['
    )
    for i in range(len(globs)):
        if i > 0:
            w.write_raw_lit(",")
        w.write_raw_lit('{"globPattern":')
        w.write_str(globs[i])
        w.write_raw_lit(',"kind":7}')
    w.write_raw_lit("]}}]}")
    return encode_server_request(id, "client/registerCapability", w^.take())


def encode_inlay_hint_refresh_request(id: JsonRpcId) -> String:
    return encode_server_request(
        id, "workspace/inlayHint/refresh", String("null")
    )


def encode_code_lens_refresh_request(id: JsonRpcId) -> String:
    return encode_server_request(
        id, "workspace/codeLens/refresh", String("null")
    )


def encode_semantic_tokens_refresh_request(id: JsonRpcId) -> String:
    return encode_server_request(
        id, "workspace/semanticTokens/refresh", String("null")
    )


def encode_unregister_capability_request(
    id: JsonRpcId, registration_id: String, method: String
) -> String:
    """Encode `client/unregisterCapability` request."""
    var w = JsonWriter(capacity=128)
    w.write_raw_lit('{"unregisterations":[{"id":')
    w.write_str(registration_id)
    w.write_raw_lit(',"method":')
    w.write_str(method)
    w.write_raw_lit("}]}")
    return encode_server_request(id, "client/unregisterCapability", w^.take())


def encode_work_done_progress_create(id: JsonRpcId, token: String) -> String:
    var w = JsonWriter(capacity=token.byte_length() + 24)
    w.write_raw_lit('{"token":')
    w.write_str(token)
    w.write_raw_lit("}")
    return encode_server_request(
        id, "window/workDoneProgress/create", w^.take()
    )


def encode_progress_begin(
    token: String,
    title: String,
    cancellable: Bool = False,
    message: String = "",
    percentage: Optional[UInt32] = None,
) -> String:
    var w = JsonWriter(capacity=160)
    w.write_raw_lit('{"token":')
    w.write_str(token)
    w.write_raw_lit(',"value":{"kind":"begin","title":')
    w.write_str(title)
    w.write_raw_lit(',"cancellable":')
    w.write_bool(cancellable)
    if message.byte_length() > 0:
        w.write_raw_lit(',"message":')
        w.write_str(message)
    if case .some(pct) = percentage:
        w.write_raw_lit(',"percentage":')
        w.write_uint(pct)
    w.write_raw_lit("}}")
    return encode_notification("$/progress", w^.take())


def encode_progress_report(
    token: String,
    message: String = "",
    cancellable: Optional[Bool] = None,
    percentage: Optional[UInt32] = None,
) -> String:
    var w = JsonWriter(capacity=128)
    w.write_raw_lit('{"token":')
    w.write_str(token)
    w.write_raw_lit(',"value":{"kind":"report"')
    if case .some(c) = cancellable:
        w.write_raw_lit(',"cancellable":')
        w.write_bool(c)
    if message.byte_length() > 0:
        w.write_raw_lit(',"message":')
        w.write_str(message)
    if case .some(pct) = percentage:
        w.write_raw_lit(',"percentage":')
        w.write_uint(pct)
    w.write_raw_lit("}}")
    return encode_notification("$/progress", w^.take())


def encode_progress_end(token: String, message: String = "") -> String:
    var w = JsonWriter(capacity=96)
    w.write_raw_lit('{"token":')
    w.write_str(token)
    w.write_raw_lit(',"value":{"kind":"end"')
    if message.byte_length() > 0:
        w.write_raw_lit(',"message":')
        w.write_str(message)
    w.write_raw_lit("}}")
    return encode_notification("$/progress", w^.take())


def encode_virtual_document(uri: String, content: String) -> String:
    var w = JsonWriter(capacity=uri.byte_length() + content.byte_length() + 48)
    w.write_raw_lit('{"uri":')
    w.write_str(uri)
    w.write_raw_lit(',"languageId":"mojo","content":')
    w.write_str(content)
    w.write_raw_lit("}")
    return w^.take()


# ---------------------------------------------------------------------------- #
# Race-Free Semantic Snapshot (copied from background worker `FileSemaTables`)
# ---------------------------------------------------------------------------- #


struct LspMemberSummary(Copyable, Movable):
    """Compact value summary of one struct/trait/extension member."""

    var type_name: String
    var is_method: Bool
    var is_static: Bool
    var alias_target: String
    var arg_names: List[String]

    def __init__(
        out self,
        type_name: String = "",
        is_method: Bool = False,
        is_static: Bool = False,
        alias_target: String = "",
        arg_names: List[String] = List[String](),
    ):
        self.type_name = type_name.copy()
        self.is_method = is_method
        self.is_static = is_static
        self.alias_target = alias_target.copy()
        self.arg_names = arg_names.copy()

    def __init__(out self, *, copy: Self):
        self.type_name = copy.type_name.copy()
        self.is_method = copy.is_method
        self.is_static = copy.is_static
        self.alias_target = copy.alias_target.copy()
        self.arg_names = copy.arg_names.copy()


struct LspFnSigSummary(Copyable, Movable):
    """Compact value summary of one function/method/init overload signature."""

    var name: String
    var owner_name: String
    var signature_text: String
    var arg_names: List[String]
    var arg_types: List[String]
    var arg_has_default: List[Bool]
    var return_type: String
    var is_init: Bool
    var is_static: Bool
    var is_variadic_args: Bool

    def __init__(
        out self,
        name: String = "",
        owner_name: String = "",
        signature_text: String = "",
        arg_names: List[String] = List[String](),
        arg_types: List[String] = List[String](),
        arg_has_default: List[Bool] = List[Bool](),
        return_type: String = "",
        is_init: Bool = False,
        is_static: Bool = False,
        is_variadic_args: Bool = False,
    ):
        self.name = name.copy()
        self.owner_name = owner_name.copy()
        self.signature_text = signature_text.copy()
        self.arg_names = arg_names.copy()
        self.arg_types = arg_types.copy()
        self.arg_has_default = arg_has_default.copy()
        self.return_type = return_type.copy()
        self.is_init = is_init
        self.is_static = is_static
        self.is_variadic_args = is_variadic_args

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.owner_name = copy.owner_name.copy()
        self.signature_text = copy.signature_text.copy()
        self.arg_names = copy.arg_names.copy()
        self.arg_types = copy.arg_types.copy()
        self.arg_has_default = copy.arg_has_default.copy()
        self.return_type = copy.return_type.copy()
        self.is_init = copy.is_init
        self.is_static = copy.is_static
        self.is_variadic_args = copy.is_variadic_args


struct LspSymbolSummary(Copyable, Movable):
    """Compact value summary of one file-scope binding."""

    var name: String
    var type_name: String
    var is_comptime: Bool
    var is_type_value: Bool
    var decl_offset: UInt32
    var decl_len: UInt32

    def __init__(
        out self,
        name: String = "",
        type_name: String = "",
        is_comptime: Bool = False,
        is_type_value: Bool = False,
        decl_offset: UInt32 = UInt32(0),
        decl_len: UInt32 = UInt32(0),
    ):
        self.name = name.copy()
        self.type_name = type_name.copy()
        self.is_comptime = is_comptime
        self.is_type_value = is_type_value
        self.decl_offset = decl_offset
        self.decl_len = decl_len

    def __init__(out self, *, copy: Self):
        self.name = copy.name.copy()
        self.type_name = copy.type_name.copy()
        self.is_comptime = copy.is_comptime
        self.is_type_value = copy.is_type_value
        self.decl_offset = copy.decl_offset
        self.decl_len = copy.decl_len


struct LspSemanticSnapshot(Copyable, Movable):
    """Thread-safe, pointer-free semantic summary copied once per full file check.
    """

    var valid: Bool
    var mod_name: String
    var revision: UInt64
    var local_alias_targets: Dict[String, String]
    var local_struct_traits: Dict[String, List[String]]
    var local_struct_members: Dict[String, Dict[String, LspMemberSummary]]
    var local_fn_sigs: Dict[String, List[LspFnSigSummary]]
    var local_init_sigs: Dict[String, List[LspFnSigSummary]]
    var file_scope_symbols: Dict[String, LspSymbolSummary]

    def __init__(out self):
        self.valid = False
        self.mod_name = String("")
        self.revision = UInt64(0)
        self.local_alias_targets = Dict[String, String]()
        self.local_struct_traits = Dict[String, List[String]]()
        self.local_struct_members = Dict[
            String, Dict[String, LspMemberSummary]
        ]()
        self.local_fn_sigs = Dict[String, List[LspFnSigSummary]]()
        self.local_init_sigs = Dict[String, List[LspFnSigSummary]]()
        self.file_scope_symbols = Dict[String, LspSymbolSummary]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.mod_name = copy.mod_name.copy()
        self.revision = copy.revision
        self.local_alias_targets = copy.local_alias_targets.copy()
        self.local_struct_traits = copy.local_struct_traits.copy()
        self.local_struct_members = copy.local_struct_members.copy()
        self.local_fn_sigs = copy.local_fn_sigs.copy()
        self.local_init_sigs = copy.local_init_sigs.copy()
        self.file_scope_symbols = copy.file_scope_symbols.copy()

    def unwrap_alias(self, name: String) -> String:
        var cur = name.copy()
        for _ in range(8):
            if case .some(rhs) = self.local_alias_targets.find(cur):
                if rhs.byte_length() == 0 or rhs == cur:
                    break
                cur = rhs.copy()
            else:
                break
        return cur^

    def lookup_symbol_type(self, name: String) -> String:
        if case .some(sym) = self.file_scope_symbols.find(name):
            return sym.type_name.copy()
        return String("")

    def lookup_member(
        self, owner_name: String, member_name: String
    ) -> Optional[LspMemberSummary]:
        if case .some(members) = self.local_struct_members.find(owner_name):
            if case .some(m) = members.find(member_name):
                return Optional(m.copy())
        return None
