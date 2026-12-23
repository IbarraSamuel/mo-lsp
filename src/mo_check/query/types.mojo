"""Clean LSP value types for `LspQueryApi` (`hover`, `goto_definition`, `references`, `completion`, `signature_help`, `diagnostics`)."""

from std.collections import List, Optional
from mo_check.diag.engine import DiagnosticSeverity
from mo_check.ir.ids import DeclId
from mo_check.ir.line_index import LspPosition, LspRange


@fieldwise_init
struct LspLocation(Copyable, Equatable, Movable, Writable):
    """Source file path and half-open UTF-16 `LspRange`."""

    var file_path: String
    var range: LspRange


@fieldwise_init
struct LspHover(Copyable, Equatable, Movable, Writable):
    """Hover payload combining formatted signature, docstring, and instantiated value detail.
    """

    var signature: String
    var docstring: Optional[String]
    var value_detail: Optional[String]
    var contents: String
    var range: Optional[LspRange]
    var target_decl: DeclId


@fieldwise_init
struct LspDefinitionTarget(Copyable, Equatable, Movable, Writable):
    """Go-to-definition target for either `.mojo` source or virtual `.mojoc` bytecode.

    - For `.mojo` source (`is_mojoc == False`): `location` holds the exact
      `name_span` `LspLocation`.
    - For `.mojoc` bytecode (`is_mojoc == True`): `virtual_uri` holds
      `mojoc://<archive_name>/<mount_path>/<decl_name>.mojo` and
      `synthesized_stub` holds a read-only Mojo signature stub.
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


@fieldwise_init
struct LspCompletionItem(Copyable, Equatable, Movable, Writable):
    """Single completion candidate."""

    var label: String
    var kind: LspCompletionKind
    var detail: String
    var insert_text: String
    var docstring: Optional[String]
    var sort_priority: UInt8


@fieldwise_init
struct LspParamInfo(Copyable, Equatable, Movable, Writable):
    """Single parameter descriptor inside an `LspSignatureInfo`."""

    var label: String
    var type_str: String
    var has_default: Bool


@fieldwise_init
struct LspSignatureInfo(Copyable, Equatable, Movable, Writable):
    """One callable overload signature returned by `signature_help`."""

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
    """Secondary diagnostic note with UTF-16 `LspRange`."""

    var file_path: String
    var range: LspRange
    var message: String


@fieldwise_init
struct LspDiagnostic(Copyable, Equatable, Movable, Writable):
    """Single LSP diagnostic with UTF-16 `LspRange`, severity, code, and notes.
    """

    var file_path: String
    var range: LspRange
    var severity: DiagnosticSeverity
    var code: String
    var message: String
    var notes: List[LspDiagnosticNote]


@fieldwise_init
struct LspDiagnosticsResult(Copyable, Equatable, Movable, Writable):
    """Merged, cascade-suppressed, deterministically sorted file diagnostics with digest.
    """

    var file_path: String
    var diagnostics: List[LspDiagnostic]
    var diag_digest: UInt64
    var cancelled: Bool
