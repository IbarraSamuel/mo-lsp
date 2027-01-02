"""Zero-config workspace discovery, project config parsing, thread-safe `.moimg` loader, and `--doctor`.

Layer: `mo_v4.lsp` (Layer 15; depends only on `base`, `core_ir`, `mojoc_base`,
`lsp.json`, and `motoml` — intentionally does NOT import `engine` or `server`).
"""

from std.collections import ImmSpan, List, Optional, Set
from std.ffi import c_int, external_call
from std.memory import ImmOpaquePointer
from std.os import listdir
from std.os.path import (
    basename,
    dirname,
    isdir,
    isfile,
    join,
    realpath,
)
from std.pathlib import cwd as os_cwd
from std.sys import inlined_assembly, stderr
from std.time import perf_counter_ns

from motoml import KindTag, Mode, Toml, try_parse_toml

from mo_v4.base import CancelToken
from mo_v4.lsp.json import (
    Json,
    JsonSerializable,
    JsonSerializer,
    KindTag as JsonKindTag,
    Mode as JsonMode,
    parse_lsp_json_strict,
    to_json,
)
from mo_v4.mojoc_base import (
    BASE_IMAGE_SCHEMA_SALT,
    BaseImageBuilder,
    FrozenBaseImage,
    MODULAR_SOURCE_TAG,
    MPKGHeader,
    O_CLOEXEC,
    O_CREAT,
    O_RDWR,
    atomic_write_file,
    base_image_cache_path,
    build_external_symbol_seed,
    compute_composite_base_source_sha,
    default_cache_dir,
    discover_extra_mojoc_paths,
    ensure_dir_all,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
    merge_core_module_into,
    parse_mpkg_header,
    posix_close,
    posix_errno,
    posix_getenv,
    posix_open,
    read_mpkg_header_for_path,
)
from mo_v4.mojoc_base.mpkg import (
    find_std_mojoc_in_roots,
    safe_normpath as _safe_normpath,
)


# Must stay in lockstep with `src/mo_v4/engine/driver.mojo`.
comptime _BASE_IMAGE_SCHEMA_SALT: StaticString = BASE_IMAGE_SCHEMA_SALT
comptime DEFAULT_MAX_WORKSPACE_FILES: Int = 512
comptime DEFAULT_DEBOUNCE_MS: Int = 75
comptime DEFAULT_TAB_SIZE: Int = 4
comptime DEFAULT_LINE_LENGTH: Int = 80
comptime DEFAULT_MAX_AUTO_IMPORT_ITEMS: Int = 25


def _log_config_warn(op: StaticString, detail: String):
    print(
        "[mo-lsp] level=warn method=workspace_config.",
        op,
        " id=- detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


def _contains_nul_byte(s: String) -> Bool:
    var bs = s.as_bytes()
    for i in range(len(bs)):
        if bs[i] == UInt8(0):
            return True
    return False


def _json_view_contains_nul[
    origin: ImmOrigin, mode: JsonMode
](root: Json[origin, mode]) -> Bool:
    var stack = List[Json[origin, mode]]()
    stack.append(root)
    while len(stack) > 0:
        var cur = stack.pop()
        var k = cur.kind()
        if k == JsonKindTag.string:
            if case .some(sv) = cur.as_string():
                if _contains_nul_byte(sv):
                    return True
        elif k == JsonKindTag.array:
            if case .some(arr) = cur.as_array():
                for elem in arr:
                    stack.append(elem)
        elif k == JsonKindTag.object:
            if case .some(obj) = cur.as_object():
                for key, child in obj.items():
                    if _contains_nul_byte(String(key)):
                        return True
                    stack.append(child)
    return False


# ---------------------------------------------------------------------------
# Runtime settings structs + explicit field-presence mask
# ---------------------------------------------------------------------------


struct InlayHintSettings(Copyable, Equatable, Movable):
    """Configurable LSP 3.17 inlay hint toggles."""

    var enabled: Bool
    var parameter_names: Bool
    var inferred_types: Bool
    var chained_types: Bool
    var ownership_hints: Bool
    var multiline_calls: Bool

    def __init__(
        out self,
        enabled: Bool = True,
        parameter_names: Bool = True,
        inferred_types: Bool = True,
        chained_types: Bool = True,
        ownership_hints: Bool = True,
        multiline_calls: Bool = True,
    ):
        self.enabled = enabled
        self.parameter_names = parameter_names
        self.inferred_types = inferred_types
        self.chained_types = chained_types
        self.ownership_hints = ownership_hints
        self.multiline_calls = multiline_calls


struct CompletionSettings(Copyable, Equatable, Movable):
    """Configurable completion behavior toggles."""

    var snippets: Bool
    var auto_import: Bool
    var postfix: Bool
    var fuzzy: Bool
    var max_auto_import_items: Int

    def __init__(
        out self,
        snippets: Bool = True,
        auto_import: Bool = True,
        postfix: Bool = True,
        fuzzy: Bool = True,
        max_auto_import_items: Int = DEFAULT_MAX_AUTO_IMPORT_ITEMS,
    ):
        self.snippets = snippets
        self.auto_import = auto_import
        self.postfix = postfix
        self.fuzzy = fuzzy
        self.max_auto_import_items = (
            max_auto_import_items if max_auto_import_items >= 0 else 0
        )


struct DiagnosticsSettings(Copyable, Equatable, Movable):
    """Configurable diagnostic toggles and debounce interval."""

    var unused_warnings: Bool
    var deprecated_warnings: Bool
    var debounce_ms: Int

    def __init__(
        out self,
        unused_warnings: Bool = True,
        deprecated_warnings: Bool = True,
        debounce_ms: Int = DEFAULT_DEBOUNCE_MS,
    ):
        self.unused_warnings = unused_warnings
        self.deprecated_warnings = deprecated_warnings
        self.debounce_ms = debounce_ms if debounce_ms >= 0 else 0


def _is_valid_quote_style(val: String) -> Bool:
    return val == "double" or val == "single" or val == "preserve"


def _is_valid_format_backend(val: String) -> Bool:
    return val == "builtin" or val == "mblack" or val == "auto"


struct FormattingSettings(Copyable, Equatable, Movable):
    """Configurable formatting and on-type formatting toggles."""

    var enabled: Bool
    var on_type: Bool
    var tab_size: Int
    var insert_spaces: Bool
    var line_length: Int
    var quote_style: String
    var magic_trailing_comma: Bool
    var backend: String

    def __init__(
        out self,
        enabled: Bool = True,
        on_type: Bool = True,
        tab_size: Int = DEFAULT_TAB_SIZE,
        insert_spaces: Bool = True,
        line_length: Int = DEFAULT_LINE_LENGTH,
        quote_style: String = "double",
        magic_trailing_comma: Bool = True,
        backend: String = "builtin",
    ):
        self.enabled = enabled
        self.on_type = on_type
        self.tab_size = tab_size if tab_size > 0 else DEFAULT_TAB_SIZE
        self.insert_spaces = insert_spaces
        self.line_length = (
            line_length if line_length > 0 else DEFAULT_LINE_LENGTH
        )
        self.quote_style = (
            quote_style.copy()
            if _is_valid_quote_style(quote_style)
            else String("double")
        )
        self.magic_trailing_comma = magic_trailing_comma
        self.backend = (
            backend.copy()
            if _is_valid_format_backend(backend)
            else String("builtin")
        )


struct CodeLensSettings(Copyable, Equatable, Movable):
    """Configurable Code Lens category toggles."""

    var enabled: Bool
    var references: Bool
    var implementations: Bool
    var run_main: Bool
    var run_tests: Bool

    def __init__(
        out self,
        enabled: Bool = True,
        references: Bool = True,
        implementations: Bool = True,
        run_main: Bool = True,
        run_tests: Bool = True,
    ):
        self.enabled = enabled
        self.references = references
        self.implementations = implementations
        self.run_main = run_main
        self.run_tests = run_tests


struct LspSettingsMask(Copyable, Equatable, Movable):
    """Bitmask-style explicit-presence flags for precedence merging."""

    var has_include_paths: Bool
    var has_exclude_paths: Bool
    var has_mojo_path: Bool
    var has_std_mojoc_path: Bool
    var has_max_workspace_files: Bool
    var has_ih_enabled: Bool
    var has_ih_parameter_names: Bool
    var has_ih_inferred_types: Bool
    var has_ih_chained_types: Bool
    var has_ih_ownership_hints: Bool
    var has_ih_multiline_calls: Bool
    var has_cmp_snippets: Bool
    var has_cmp_auto_import: Bool
    var has_cmp_postfix: Bool
    var has_cmp_fuzzy: Bool
    var has_cmp_max_auto_import_items: Bool
    var has_diag_unused_warnings: Bool
    var has_diag_deprecated_warnings: Bool
    var has_diag_debounce_ms: Bool
    var has_fmt_enabled: Bool
    var has_fmt_on_type: Bool
    var has_fmt_tab_size: Bool
    var has_fmt_insert_spaces: Bool
    var has_fmt_line_length: Bool
    var has_fmt_quote_style: Bool
    var has_fmt_magic_trailing_comma: Bool
    var has_fmt_backend: Bool
    var has_cl_enabled: Bool
    var has_cl_references: Bool
    var has_cl_implementations: Bool
    var has_cl_run_main: Bool
    var has_cl_run_tests: Bool

    def __init__(out self):
        self.has_include_paths = False
        self.has_exclude_paths = False
        self.has_mojo_path = False
        self.has_std_mojoc_path = False
        self.has_max_workspace_files = False
        self.has_ih_enabled = False
        self.has_ih_parameter_names = False
        self.has_ih_inferred_types = False
        self.has_ih_chained_types = False
        self.has_ih_ownership_hints = False
        self.has_ih_multiline_calls = False
        self.has_cmp_snippets = False
        self.has_cmp_auto_import = False
        self.has_cmp_postfix = False
        self.has_cmp_fuzzy = False
        self.has_cmp_max_auto_import_items = False
        self.has_diag_unused_warnings = False
        self.has_diag_deprecated_warnings = False
        self.has_diag_debounce_ms = False
        self.has_fmt_enabled = False
        self.has_fmt_on_type = False
        self.has_fmt_tab_size = False
        self.has_fmt_insert_spaces = False
        self.has_fmt_line_length = False
        self.has_fmt_quote_style = False
        self.has_fmt_magic_trailing_comma = False
        self.has_fmt_backend = False
        self.has_cl_enabled = False
        self.has_cl_references = False
        self.has_cl_implementations = False
        self.has_cl_run_main = False
        self.has_cl_run_tests = False


struct LspRuntimeSettings(Copyable, Movable):
    """Unified workspace & feature configuration applied live by `LspServerV4`.
    """

    var include_paths: List[String]
    var exclude_paths: List[String]
    var mojo_path: String
    var std_mojoc_path: String
    var max_workspace_files: Int
    var inlay_hints: InlayHintSettings
    var completion: CompletionSettings
    var diagnostics: DiagnosticsSettings
    var formatting: FormattingSettings
    var code_lens: CodeLensSettings
    var mask: LspSettingsMask

    def __init__(
        out self,
        include_paths: List[String] = List[String](),
        exclude_paths: List[String] = List[String](),
        mojo_path: String = "",
        std_mojoc_path: String = "",
        max_workspace_files: Int = DEFAULT_MAX_WORKSPACE_FILES,
        inlay_hints: InlayHintSettings = InlayHintSettings(),
        completion: CompletionSettings = CompletionSettings(),
        diagnostics: DiagnosticsSettings = DiagnosticsSettings(),
        formatting: FormattingSettings = FormattingSettings(),
        code_lens: CodeLensSettings = CodeLensSettings(),
    ):
        self.include_paths = include_paths.copy()
        self.exclude_paths = exclude_paths.copy()
        self.mojo_path = mojo_path.copy()
        self.std_mojoc_path = std_mojoc_path.copy()
        self.max_workspace_files = (
            max_workspace_files if max_workspace_files >= 0 else 0
        )
        self.inlay_hints = inlay_hints.copy()
        self.completion = completion.copy()
        self.diagnostics = diagnostics.copy()
        self.formatting = formatting.copy()
        self.code_lens = code_lens.copy()
        self.mask = LspSettingsMask()

    def _set_bool_key(mut self, section: String, key: String, val: Bool):
        if section == "inlayHints" or section == "inlay_hints":
            if key == "enabled":
                self.inlay_hints.enabled = val
                self.mask.has_ih_enabled = True
            elif key == "parameterNames" or key == "parameter_names":
                self.inlay_hints.parameter_names = val
                self.mask.has_ih_parameter_names = True
            elif key == "inferredTypes" or key == "inferred_types":
                self.inlay_hints.inferred_types = val
                self.mask.has_ih_inferred_types = True
            elif key == "chainedTypes" or key == "chained_types":
                self.inlay_hints.chained_types = val
                self.mask.has_ih_chained_types = True
            elif key == "ownershipHints" or key == "ownership_hints":
                self.inlay_hints.ownership_hints = val
                self.mask.has_ih_ownership_hints = True
            elif key == "multilineCalls" or key == "multiline_calls":
                self.inlay_hints.multiline_calls = val
                self.mask.has_ih_multiline_calls = True
        elif section == "completion":
            if key == "snippets":
                self.completion.snippets = val
                self.mask.has_cmp_snippets = True
            elif key == "autoImport" or key == "auto_import":
                self.completion.auto_import = val
                self.mask.has_cmp_auto_import = True
            elif key == "postfix":
                self.completion.postfix = val
                self.mask.has_cmp_postfix = True
            elif key == "fuzzy":
                self.completion.fuzzy = val
                self.mask.has_cmp_fuzzy = True
        elif section == "diagnostics":
            if key == "unusedWarnings" or key == "unused_warnings":
                self.diagnostics.unused_warnings = val
                self.mask.has_diag_unused_warnings = True
            elif key == "deprecatedWarnings" or key == "deprecated_warnings":
                self.diagnostics.deprecated_warnings = val
                self.mask.has_diag_deprecated_warnings = True
        elif section == "formatting":
            if key == "enabled":
                self.formatting.enabled = val
                self.mask.has_fmt_enabled = True
            elif key == "onType" or key == "on_type":
                self.formatting.on_type = val
                self.mask.has_fmt_on_type = True
            elif key == "insertSpaces" or key == "insert_spaces":
                self.formatting.insert_spaces = val
                self.mask.has_fmt_insert_spaces = True
            elif key == "magicTrailingComma" or key == "magic_trailing_comma":
                self.formatting.magic_trailing_comma = val
                self.mask.has_fmt_magic_trailing_comma = True
        elif section == "codeLens" or section == "code_lens":
            if key == "enabled":
                self.code_lens.enabled = val
                self.mask.has_cl_enabled = True
            elif key == "references":
                self.code_lens.references = val
                self.mask.has_cl_references = True
            elif key == "implementations":
                self.code_lens.implementations = val
                self.mask.has_cl_implementations = True
            elif key == "runMain" or key == "run_main":
                self.code_lens.run_main = val
                self.mask.has_cl_run_main = True
            elif key == "runTests" or key == "run_tests":
                self.code_lens.run_tests = val
                self.mask.has_cl_run_tests = True

    def _set_int_key(mut self, section: String, key: String, val: Int):
        if section.byte_length() == 0:
            if key == "maxWorkspaceFiles" or key == "max_workspace_files":
                self.max_workspace_files = val if val >= 0 else 0
                self.mask.has_max_workspace_files = True
        elif section == "completion":
            if key == "maxAutoImportItems" or key == "max_auto_import_items":
                self.completion.max_auto_import_items = val if val >= 0 else 0
                self.mask.has_cmp_max_auto_import_items = True
        elif section == "diagnostics":
            if key == "debounceMs" or key == "debounce_ms":
                self.diagnostics.debounce_ms = val if val >= 0 else 0
                self.mask.has_diag_debounce_ms = True
        elif section == "formatting":
            if key == "tabSize" or key == "tab_size":
                self.formatting.tab_size = val if val > 0 else DEFAULT_TAB_SIZE
                self.mask.has_fmt_tab_size = True
            elif key == "lineLength" or key == "line_length":
                if val > 0:
                    self.formatting.line_length = val
                    self.mask.has_fmt_line_length = True
                else:
                    _log_config_warn(
                        "_set_int_key",
                        String(
                            "ignoring invalid formatting.lineLength ",
                            val,
                            " (expected > 0)",
                        ),
                    )

    def _set_str_key(mut self, section: String, key: String, val: String):
        if _contains_nul_byte(val):
            _log_config_warn(
                "_set_str_key",
                String(
                    "ignoring string containing NUL byte for key '", key, "'"
                ),
            )
            return
        if section.byte_length() == 0:
            if key == "mojoPath" or key == "mojo_path":
                self.mojo_path = val.copy()
                self.mask.has_mojo_path = True
            elif key == "stdMojocPath" or key == "std_mojoc_path":
                self.std_mojoc_path = val.copy()
                self.mask.has_std_mojoc_path = True
        elif section == "formatting":
            if key == "quoteStyle" or key == "quote_style":
                if _is_valid_quote_style(val):
                    self.formatting.quote_style = val.copy()
                    self.mask.has_fmt_quote_style = True
                else:
                    _log_config_warn(
                        "_set_str_key",
                        String(
                            "ignoring invalid formatting.quoteStyle '",
                            val,
                            "' (expected double|single|preserve)",
                        ),
                    )
            elif key == "backend":
                if _is_valid_format_backend(val):
                    self.formatting.backend = val.copy()
                    self.mask.has_fmt_backend = True
                else:
                    _log_config_warn(
                        "_set_str_key",
                        String(
                            "ignoring invalid formatting.backend '",
                            val,
                            "' (expected builtin|mblack|auto)",
                        ),
                    )

    def _set_str_list_key(
        mut self, section: String, key: String, var vals: List[String]
    ):
        for i in range(len(vals)):
            if _contains_nul_byte(vals[i]):
                _log_config_warn(
                    "_set_str_list_key",
                    String(
                        "ignoring path list containing NUL byte for key '",
                        key,
                        "'",
                    ),
                )
                return
        if section.byte_length() == 0:
            if key == "includePaths" or key == "include_paths":
                self.include_paths = vals^
                self.mask.has_include_paths = True
            elif key == "excludePaths" or key == "exclude_paths":
                self.exclude_paths = vals^
                self.mask.has_exclude_paths = True

    def _apply_flat_json_obj(mut self, val: Json[_, _]):
        if val.kind() != JsonKindTag.object:
            return
        if case .some(obj) = val.as_object():
            for raw_key, child in obj.items():
                var key = String(raw_key)
                var vk = child.kind()

                # Nested section objects.
                if vk == JsonKindTag.object and (
                    key == "inlayHints"
                    or key == "inlay_hints"
                    or key == "completion"
                    or key == "diagnostics"
                    or key == "formatting"
                    or key == "codeLens"
                    or key == "code_lens"
                ):
                    if case .some(sub) = child.as_object():
                        for raw_sk, sv in sub.items():
                            var sk = String(raw_sk)
                            var svk = sv.kind()
                            if svk == JsonKindTag.boolean:
                                if case .some(bv) = sv.as_bool():
                                    self._set_bool_key(key, sk, bv)
                            elif svk == JsonKindTag.integer:
                                if case .some(iv) = sv.as_int64():
                                    self._set_int_key(key, sk, Int(iv))
                            elif svk == JsonKindTag.string:
                                if case .some(sval) = sv.as_string():
                                    self._set_str_key(key, sk, sval)
                    continue

                # Dotted flat keys (`inlayHints.enabled`, `completion.postfix`, ...).
                if case .some(dot_idx) = key.find("."):
                    var sec = String(key[byte=0:dot_idx])
                    var subk = String(key[byte = dot_idx + 1 :])
                    if vk == JsonKindTag.boolean:
                        if case .some(bv) = child.as_bool():
                            self._set_bool_key(sec, subk, bv)
                    elif vk == JsonKindTag.integer:
                        if case .some(iv) = child.as_int64():
                            self._set_int_key(sec, subk, Int(iv))
                    elif vk == JsonKindTag.string:
                        if case .some(sval) = child.as_string():
                            self._set_str_key(sec, subk, sval)
                    continue

                # Top-level scalars and string arrays.
                if vk == JsonKindTag.string:
                    if case .some(sv) = child.as_string():
                        self._set_str_key(String(""), key, sv)
                elif vk == JsonKindTag.integer:
                    if case .some(iv) = child.as_int64():
                        self._set_int_key(String(""), key, Int(iv))
                elif vk == JsonKindTag.array:
                    var arr = List[String]()
                    var an = 0
                    if case .some(jarr) = child.as_array():
                        an = len(jarr)
                        arr.reserve(an)
                        for elem in jarr:
                            if case .some(s) = elem.as_string():
                                arr.append(s.copy())
                    if an > 0 and len(arr) == 0:
                        _log_config_warn(
                            "_apply_flat_json_obj",
                            String(
                                "ignoring non-string array for key '", key, "'"
                            ),
                        )
                    else:
                        self._set_str_list_key(String(""), key, arr^)

    def apply_from_json(mut self, val: Json[_, _]):
        """Apply settings from a parsed `mojn.Json` view (unwrapping `settings`/`mo-lsp`/`moLsp`/`mojo.lsp`).
        """
        if val.kind() != JsonKindTag.object:
            return
        var target = val
        if case .some(settings_obj) = target.get("settings"):
            if settings_obj.kind() == JsonKindTag.object:
                target = settings_obj
        if case .some(wrapped) = target.get("mo-lsp"):
            if wrapped.kind() == JsonKindTag.object:
                target = wrapped
        elif case .some(wrapped) = target.get("moLsp"):
            if wrapped.kind() == JsonKindTag.object:
                target = wrapped
        elif case .some(mojo_obj) = target.get("mojo"):
            if mojo_obj.kind() == JsonKindTag.object:
                if case .some(lsp_obj) = mojo_obj.get("lsp"):
                    if lsp_obj.kind() == JsonKindTag.object:
                        target = lsp_obj
        self._apply_flat_json_obj(target)

    def apply_from_toml(mut self, text: String) -> Optional[String]:
        """Parse `[tool.mo-lsp]` (and subtables) from TOML text.

        Returns `None` on success or an error message if malformed syntax is
        encountered inside a `[tool.mo-lsp]` table.
        """
        return _parse_tool_mo_lsp_toml(self, text)

    def merge_from(mut self, other: Self):
        """Overlay fields explicitly set in `other` onto `self`."""
        if other.mask.has_include_paths:
            self.include_paths = other.include_paths.copy()
            self.mask.has_include_paths = True
        if other.mask.has_exclude_paths:
            self.exclude_paths = other.exclude_paths.copy()
            self.mask.has_exclude_paths = True
        if other.mask.has_mojo_path:
            self.mojo_path = other.mojo_path.copy()
            self.mask.has_mojo_path = True
        if other.mask.has_std_mojoc_path:
            self.std_mojoc_path = other.std_mojoc_path.copy()
            self.mask.has_std_mojoc_path = True
        if other.mask.has_max_workspace_files:
            self.max_workspace_files = other.max_workspace_files
            self.mask.has_max_workspace_files = True
        if other.mask.has_ih_enabled:
            self.inlay_hints.enabled = other.inlay_hints.enabled
            self.mask.has_ih_enabled = True
        if other.mask.has_ih_parameter_names:
            self.inlay_hints.parameter_names = other.inlay_hints.parameter_names
            self.mask.has_ih_parameter_names = True
        if other.mask.has_ih_inferred_types:
            self.inlay_hints.inferred_types = other.inlay_hints.inferred_types
            self.mask.has_ih_inferred_types = True
        if other.mask.has_ih_chained_types:
            self.inlay_hints.chained_types = other.inlay_hints.chained_types
            self.mask.has_ih_chained_types = True
        if other.mask.has_ih_ownership_hints:
            self.inlay_hints.ownership_hints = other.inlay_hints.ownership_hints
            self.mask.has_ih_ownership_hints = True
        if other.mask.has_ih_multiline_calls:
            self.inlay_hints.multiline_calls = other.inlay_hints.multiline_calls
            self.mask.has_ih_multiline_calls = True
        if other.mask.has_cmp_snippets:
            self.completion.snippets = other.completion.snippets
            self.mask.has_cmp_snippets = True
        if other.mask.has_cmp_auto_import:
            self.completion.auto_import = other.completion.auto_import
            self.mask.has_cmp_auto_import = True
        if other.mask.has_cmp_postfix:
            self.completion.postfix = other.completion.postfix
            self.mask.has_cmp_postfix = True
        if other.mask.has_cmp_fuzzy:
            self.completion.fuzzy = other.completion.fuzzy
            self.mask.has_cmp_fuzzy = True
        if other.mask.has_cmp_max_auto_import_items:
            self.completion.max_auto_import_items = (
                other.completion.max_auto_import_items
            )
            self.mask.has_cmp_max_auto_import_items = True
        if other.mask.has_diag_unused_warnings:
            self.diagnostics.unused_warnings = other.diagnostics.unused_warnings
            self.mask.has_diag_unused_warnings = True
        if other.mask.has_diag_deprecated_warnings:
            self.diagnostics.deprecated_warnings = (
                other.diagnostics.deprecated_warnings
            )
            self.mask.has_diag_deprecated_warnings = True
        if other.mask.has_diag_debounce_ms:
            self.diagnostics.debounce_ms = other.diagnostics.debounce_ms
            self.mask.has_diag_debounce_ms = True
        if other.mask.has_fmt_enabled:
            self.formatting.enabled = other.formatting.enabled
            self.mask.has_fmt_enabled = True
        if other.mask.has_fmt_on_type:
            self.formatting.on_type = other.formatting.on_type
            self.mask.has_fmt_on_type = True
        if other.mask.has_fmt_tab_size:
            self.formatting.tab_size = other.formatting.tab_size
            self.mask.has_fmt_tab_size = True
        if other.mask.has_fmt_insert_spaces:
            self.formatting.insert_spaces = other.formatting.insert_spaces
            self.mask.has_fmt_insert_spaces = True
        if other.mask.has_fmt_line_length:
            self.formatting.line_length = other.formatting.line_length
            self.mask.has_fmt_line_length = True
        if other.mask.has_fmt_quote_style:
            self.formatting.quote_style = other.formatting.quote_style.copy()
            self.mask.has_fmt_quote_style = True
        if other.mask.has_fmt_magic_trailing_comma:
            self.formatting.magic_trailing_comma = (
                other.formatting.magic_trailing_comma
            )
            self.mask.has_fmt_magic_trailing_comma = True
        if other.mask.has_fmt_backend:
            self.formatting.backend = other.formatting.backend.copy()
            self.mask.has_fmt_backend = True
        if other.mask.has_cl_enabled:
            self.code_lens.enabled = other.code_lens.enabled
            self.mask.has_cl_enabled = True
        if other.mask.has_cl_references:
            self.code_lens.references = other.code_lens.references
            self.mask.has_cl_references = True
        if other.mask.has_cl_implementations:
            self.code_lens.implementations = other.code_lens.implementations
            self.mask.has_cl_implementations = True
        if other.mask.has_cl_run_main:
            self.code_lens.run_main = other.code_lens.run_main
            self.mask.has_cl_run_main = True
        if other.mask.has_cl_run_tests:
            self.code_lens.run_tests = other.code_lens.run_tests
            self.mask.has_cl_run_tests = True

    def merge_workspace_folder_config(
        mut self, other: Self, folder_root: String
    ):
        """Merge a workspace folder's config file, unioning resolved `includePaths` and `excludePaths`."""
        var prev_has_inc = self.mask.has_include_paths
        var prev_inc = self.include_paths.copy()
        var prev_has_exc = self.mask.has_exclude_paths
        var prev_exc = self.exclude_paths.copy()
        self.merge_from(other)
        if prev_has_inc or other.mask.has_include_paths:
            var combined = List[String]()
            var seen = Set[String]()
            for i in range(len(prev_inc)):
                var p = prev_inc[i]
                if p.byte_length() == 0:
                    continue
                var key = _safe_normpath(_safe_realpath(p))
                if key not in seen:
                    seen.add(key^)
                    combined.append(p.copy())
            if other.mask.has_include_paths:
                for i in range(len(other.include_paths)):
                    var raw_p = other.include_paths[i]
                    if raw_p.byte_length() == 0:
                        continue
                    var resolved = (
                        _safe_normpath(raw_p)
                        if (
                            raw_p.startswith("/")
                            or folder_root.byte_length() == 0
                        )
                        else _safe_normpath(join(folder_root, raw_p))
                    )
                    var key = _safe_normpath(_safe_realpath(resolved))
                    if key not in seen:
                        seen.add(key^)
                        combined.append(resolved^)
            self.include_paths = combined^
            self.mask.has_include_paths = True
        if prev_has_exc or other.mask.has_exclude_paths:
            var combined_exc = List[String]()
            var seen_exc = Set[String]()
            for i in range(len(prev_exc)):
                var ex = prev_exc[i]
                if ex.byte_length() == 0:
                    continue
                if ex not in seen_exc:
                    seen_exc.add(ex.copy())
                    combined_exc.append(ex.copy())
            if other.mask.has_exclude_paths:
                for i in range(len(other.exclude_paths)):
                    var ex = other.exclude_paths[i]
                    if ex.byte_length() == 0:
                        continue
                    if ex not in seen_exc:
                        seen_exc.add(ex.copy())
                        combined_exc.append(ex.copy())
            self.exclude_paths = combined_exc^
            self.mask.has_exclude_paths = True


def merge_settings_precedence(
    auto_defaults: LspRuntimeSettings,
    config_file: LspRuntimeSettings,
    init_options: LspRuntimeSettings,
    did_change_config: LspRuntimeSettings,
    cli_overrides: LspRuntimeSettings,
) -> LspRuntimeSettings:
    """Merge settings with strict precedence: CLI > didChangeConfiguration > initializationOptions > config file > auto defaults.
    """
    var out = auto_defaults.copy()
    out.merge_from(config_file)
    out.merge_from(init_options)
    out.merge_from(did_change_config)
    out.merge_from(cli_overrides)
    return out^


# ---------------------------------------------------------------------------
# TOML 1.1 parser for `[tool.mo-lsp]` and subtables (backed by `motoml`)
# ---------------------------------------------------------------------------


def _known_key_kind(section: String, key: String) -> Int:
    """Return `0=unknown, 1=bool, 2=int, 3=string, 4=string_array, 5=table`."""
    if section.byte_length() == 0:
        if key == "maxWorkspaceFiles" or key == "max_workspace_files":
            return 2
        if (
            key == "mojoPath"
            or key == "mojo_path"
            or key == "stdMojocPath"
            or key == "std_mojoc_path"
        ):
            return 3
        if (
            key == "includePaths"
            or key == "include_paths"
            or key == "excludePaths"
            or key == "exclude_paths"
        ):
            return 4
        if (
            key == "inlayHints"
            or key == "inlay_hints"
            or key == "completion"
            or key == "diagnostics"
            or key == "formatting"
            or key == "codeLens"
            or key == "code_lens"
        ):
            return 5
        return 0
    if section == "inlayHints" or section == "inlay_hints":
        if (
            key == "enabled"
            or key == "parameterNames"
            or key == "parameter_names"
            or key == "inferredTypes"
            or key == "inferred_types"
            or key == "chainedTypes"
            or key == "chained_types"
            or key == "ownershipHints"
            or key == "ownership_hints"
            or key == "multilineCalls"
            or key == "multiline_calls"
        ):
            return 1
        return 0
    if section == "completion":
        if (
            key == "snippets"
            or key == "autoImport"
            or key == "auto_import"
            or key == "postfix"
            or key == "fuzzy"
        ):
            return 1
        if key == "maxAutoImportItems" or key == "max_auto_import_items":
            return 2
        return 0
    if section == "diagnostics":
        if (
            key == "unusedWarnings"
            or key == "unused_warnings"
            or key == "deprecatedWarnings"
            or key == "deprecated_warnings"
        ):
            return 1
        if key == "debounceMs" or key == "debounce_ms":
            return 2
        return 0
    if section == "formatting":
        if (
            key == "enabled"
            or key == "onType"
            or key == "on_type"
            or key == "insertSpaces"
            or key == "insert_spaces"
            or key == "magicTrailingComma"
            or key == "magic_trailing_comma"
        ):
            return 1
        if (
            key == "tabSize"
            or key == "tab_size"
            or key == "lineLength"
            or key == "line_length"
        ):
            return 2
        if key == "quoteStyle" or key == "quote_style" or key == "backend":
            return 3
        return 0
    if section == "codeLens" or section == "code_lens":
        if (
            key == "enabled"
            or key == "references"
            or key == "implementations"
            or key == "runMain"
            or key == "run_main"
            or key == "runTests"
            or key == "run_tests"
        ):
            return 1
        return 0
    return 0


def _toml_kind_name(k: Int) -> StaticString:
    if k == 1:
        return "boolean"
    if k == 2:
        return "integer"
    if k == 3:
        return "string"
    if k == 4:
        return "string array"
    if k == 5:
        return "table"
    return "value"


def _format_motoml_error(err: String) -> String:
    """Normalize `TOML parse error at L:C: rest` to `line L: rest`."""
    comptime PREFIX: StaticString = "TOML parse error at "
    if not err.startswith(PREFIX):
        return err.copy()
    var rest = String(err[byte = PREFIX.byte_length() :])
    var colon1 = rest.find(":")
    if not colon1:
        return err.copy()
    var line_str = String(rest[byte = 0 : colon1.value()])
    var lbs = line_str.as_bytes()
    if len(lbs) == 0:
        return err.copy()
    for i in range(len(lbs)):
        if lbs[i] < UInt8(ord("0")) or lbs[i] > UInt8(ord("9")):
            return err.copy()
    var after_colon1 = String(rest[byte = colon1.value() + 1 :])
    var msg_delim = after_colon1.find(": ")
    if not msg_delim:
        return String("line ", line_str, ": ", after_colon1)
    var col_str = String(after_colon1[byte = 0 : msg_delim.value()])
    var cbs = col_str.as_bytes()
    if len(cbs) == 0:
        return err.copy()
    for i in range(len(cbs)):
        if cbs[i] < UInt8(ord("0")) or cbs[i] > UInt8(ord("9")):
            return err.copy()
    var msg = String(after_colon1[byte = msg_delim.value() + 2 :])
    return String("line ", line_str, ": ", msg)


def _motoml_kind_name(k: KindTag) -> StaticString:
    if k == KindTag.Boolean:
        return "boolean"
    if k == KindTag.Integer:
        return "integer"
    if k == KindTag.Float:
        return "float"
    if k == KindTag.String:
        return "string"
    if k == KindTag.Date:
        return "date"
    if k == KindTag.Time:
        return "time"
    if k == KindTag.DateTime:
        return "datetime"
    if k == KindTag.Array:
        return "array"
    if k == KindTag.Table:
        return "table"
    return "value"


def _is_toml_hws(b: UInt8) -> Bool:
    return (
        b == UInt8(ord(" ")) or b == UInt8(ord("\t")) or b == UInt8(ord("\r"))
    )


def _is_toml_bare_key_char(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("-"))
        or b == UInt8(ord("_"))
    )


def _toml_hex_val(b: UInt8) -> Int:
    if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
        return Int(b - UInt8(ord("0")))
    if b >= UInt8(ord("a")) and b <= UInt8(ord("f")):
        return 10 + Int(b - UInt8(ord("a")))
    if b >= UInt8(ord("A")) and b <= UInt8(ord("F")):
        return 10 + Int(b - UInt8(ord("A")))
    return -1


def _decode_toml_basic_char(bs: ImmSpan[UInt8, _], mut p: Int, e: Int) -> Int:
    """Decode one byte or basic-string escape; returns `-1` on invalid escape."""
    if p >= e:
        return -1
    var b = bs[p]
    if b != UInt8(ord("\\")):
        p += 1
        return Int(b)
    if p + 1 >= e:
        return -1
    var esc = bs[p + 1]
    if esc == UInt8(ord("\\")):
        p += 2
        return Int(ord("\\"))
    if esc == UInt8(ord('"')):
        p += 2
        return Int(ord('"'))
    if esc == UInt8(ord("b")):
        p += 2
        return 0x08
    if esc == UInt8(ord("t")):
        p += 2
        return 0x09
    if esc == UInt8(ord("n")):
        p += 2
        return 0x0A
    if esc == UInt8(ord("f")):
        p += 2
        return 0x0C
    if esc == UInt8(ord("r")):
        p += 2
        return 0x0D
    if esc == UInt8(ord("e")):
        p += 2
        return 0x1B
    var digits: Int
    if esc == UInt8(ord("x")):
        digits = 2
    elif esc == UInt8(ord("u")):
        digits = 4
    elif esc == UInt8(ord("U")):
        digits = 8
    else:
        return -1
    if p + 2 + digits > e:
        return -1
    var cp = 0
    for j in range(digits):
        var hv = _toml_hex_val(bs[p + 2 + j])
        if hv < 0:
            return -1
        cp = (cp << 4) | hv
    if cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF):
        return -1
    p += 2 + digits
    return cp


def _has_closing_toml_quote(
    bs: ImmSpan[UInt8, _], p: Int, e: Int, quote: UInt8
) -> Bool:
    var i = p
    while i < e:
        var b = bs[i]
        if quote == UInt8(ord('"')) and b == UInt8(ord("\\")) and i + 1 < e:
            i += 2
            continue
        if b == quote:
            return True
        i += 1
    return False


def _match_toml_header_key(
    bs: ImmSpan[UInt8, _],
    mut p: Int,
    e: Int,
    target: StaticString,
    allow_unclosed: Bool = False,
) -> Bool:
    while p < e and _is_toml_hws(bs[p]):
        p += 1
    if p >= e:
        return False
    var tb = target.as_bytes()
    var tlen = len(tb)
    var quote: UInt8 = 0
    if bs[p] == UInt8(ord('"')) or bs[p] == UInt8(ord("'")):
        quote = bs[p]
        p += 1
    if quote == UInt8(ord('"')):
        for i in range(tlen):
            if p >= e or bs[p] == quote:
                return False
            var ch = _decode_toml_basic_char(bs, p, e)
            if ch != Int(tb[i]):
                return False
        if p < e and bs[p] == quote:
            p += 1
            return True
        if allow_unclosed and not _has_closing_toml_quote(bs, p, e, quote):
            return (
                p >= e
                or bs[p] == UInt8(ord("]"))
                or bs[p] == UInt8(ord("#"))
                or _is_toml_hws(bs[p])
            )
        return False
    if p + tlen > e:
        return False
    for i in range(tlen):
        if bs[p + i] != tb[i]:
            return False
    p += tlen
    if quote != 0:
        # Literal strings do not decode escape sequences.
        if p < e and bs[p] == quote:
            p += 1
            return True
        if allow_unclosed and not _has_closing_toml_quote(bs, p, e, quote):
            return (
                p >= e
                or bs[p] == UInt8(ord("]"))
                or bs[p] == UInt8(ord("#"))
                or _is_toml_hws(bs[p])
            )
        return False
    if p < e and _is_toml_bare_key_char(bs[p]):
        return False
    return True


def _line_starts_with_bracket(bs: ImmSpan[UInt8, _], s: Int, e: Int) -> Bool:
    var p = s
    while p < e and _is_toml_hws(bs[p]):
        p += 1
    return p < e and bs[p] == UInt8(ord("["))


def _line_has_tool_mo_lsp_header(
    bs: ImmSpan[UInt8, _], s: Int, e: Int
) -> Bool:
    var p = s
    while p < e and _is_toml_hws(bs[p]):
        p += 1
    if p >= e or bs[p] != UInt8(ord("[")):
        return False
    p += 1
    var is_aot = False
    if p < e and bs[p] == UInt8(ord("[")):
        is_aot = True
        p += 1
    if not _match_toml_header_key(bs, p, e, "tool"):
        return False
    while p < e and _is_toml_hws(bs[p]):
        p += 1
    # Also recognize mistyped bracketed root segment like `["\u0074ool"]."mo-lsp".x = [`.
    if not is_aot and p < e and bs[p] == UInt8(ord("]")):
        p += 1
        while p < e and _is_toml_hws(bs[p]):
            p += 1
    if p >= e or bs[p] != UInt8(ord(".")):
        return False
    p += 1
    return _match_toml_header_key(bs, p, e, "mo-lsp", allow_unclosed=True)


def _line_has_tool_mo_lsp_dotted(
    bs: ImmSpan[UInt8, _], s: Int, e: Int
) -> Bool:
    var p = s
    while p < e and _is_toml_hws(bs[p]):
        p += 1
    if p >= e or bs[p] == UInt8(ord("[")) or bs[p] == UInt8(ord("#")):
        return False
    if not _match_toml_header_key(bs, p, e, "tool"):
        return False
    while p < e and _is_toml_hws(bs[p]):
        p += 1
    if p >= e or bs[p] != UInt8(ord(".")):
        return False
    p += 1
    if not _match_toml_header_key(bs, p, e, "mo-lsp"):
        return False
    while p < e and _is_toml_hws(bs[p]):
        p += 1
    return p < e and (bs[p] == UInt8(ord(".")) or bs[p] == UInt8(ord("=")))


def _has_malformed_tool_mo_lsp_header(text: String) -> Bool:
    """Fallback header scan used only when strict `motoml` parsing fails."""
    var bs = text.as_bytes()
    var n = len(bs)
    var pos = 0
    if (
        n >= 3
        and bs[0] == UInt8(0xEF)
        and bs[1] == UInt8(0xBB)
        and bs[2] == UInt8(0xBF)
    ):
        pos = 3
    var ml_quote: UInt8 = 0
    var in_root_table = True
    while pos < n:
        var line_end = pos
        while line_end < n and bs[line_end] != UInt8(ord("\n")):
            line_end += 1
        if ml_quote == 0:
            if _line_has_tool_mo_lsp_header(bs, pos, line_end):
                return True
            if _line_starts_with_bracket(bs, pos, line_end):
                in_root_table = False
            elif in_root_table and _line_has_tool_mo_lsp_dotted(
                bs, pos, line_end
            ):
                return True
        var sq_quote: UInt8 = 0
        var i = pos
        while i < line_end:
            var b = bs[i]
            if ml_quote != 0:
                if (
                    ml_quote == UInt8(ord('"'))
                    and b == UInt8(ord("\\"))
                    and i + 1 < line_end
                ):
                    i += 2
                    continue
                if (
                    b == ml_quote
                    and i + 2 < line_end
                    and bs[i + 1] == ml_quote
                    and bs[i + 2] == ml_quote
                ):
                    var run = 3
                    while (
                        i + run < line_end
                        and bs[i + run] == ml_quote
                        and run < 5
                    ):
                        run += 1
                    i += run
                    ml_quote = 0
                    continue
                i += 1
                continue
            if sq_quote != 0:
                if (
                    sq_quote == UInt8(ord('"'))
                    and b == UInt8(ord("\\"))
                    and i + 1 < line_end
                ):
                    i += 2
                    continue
                if b == sq_quote:
                    sq_quote = 0
                i += 1
                continue
            if b == UInt8(ord("#")):
                break
            if (
                (b == UInt8(ord('"')) or b == UInt8(ord("'")))
                and i + 2 < line_end
                and bs[i + 1] == b
                and bs[i + 2] == b
            ):
                ml_quote = b
                i += 3
                continue
            if b == UInt8(ord('"')) or b == UInt8(ord("'")):
                sq_quote = b
            i += 1
        pos = line_end + 1
    return False


def has_tool_mo_lsp_section(text: String) -> Bool:
    """Return True if TOML `text` contains a `[tool.mo-lsp]` or `[tool.mo-lsp.*]` section header.
    """
    var res = try_parse_toml[Mode.Strict](StringSpan(text))
    if res.is_ok():
        var doc = res^.unsafe_take_value()
        if case .some(tool) = doc.get("tool"):
            return tool.kind() == KindTag.Table and Bool(tool.get("mo-lsp"))
        return False
    var e = res^.unsafe_take_error()
    _ = String(e)
    return _has_malformed_tool_mo_lsp_header(text)


def _apply_toml_table(
    mut settings: LspRuntimeSettings,
    root_table: Toml[_, _],
) -> Optional[String]:
    var stack = List[Tuple[String, Toml[root_table.origin, root_table.mode]]]()
    stack.append((String(""), root_table))
    while len(stack) > 0:
        var cur = stack.pop()
        var section = cur[0].copy()
        var table = cur[1]
        var subtables = List[
            Tuple[String, Toml[root_table.origin, root_table.mode]]
        ]()
        for item in table.items():
            var key = item[0]
            var val = item[1]
            if _contains_nul_byte(key):
                return Optional(String("TOML key contains NUL byte"))
            var raw_key = key.copy() if section.byte_length() == 0 else String(
                section, ".", key
            )
            var known_kind = _known_key_kind(section, key)
            var vk = val.kind()

            if vk == KindTag.Table:
                if known_kind != 0 and known_kind != 5:
                    return Optional(
                        String(
                            "expected ",
                            _toml_kind_name(known_kind),
                            " for '",
                            raw_key,
                            "', got table",
                        )
                    )
                subtables.append((raw_key^, val))
            elif vk == KindTag.Boolean:
                if known_kind != 0 and known_kind != 1:
                    return Optional(
                        String(
                            "expected ",
                            _toml_kind_name(known_kind),
                            " for '",
                            raw_key,
                            "', got boolean",
                        )
                    )
                var br = val.try_take[Bool]()
                if br.is_ok():
                    var bv = br^.unsafe_take_value()
                    settings._set_bool_key(section, key, bv)
                else:
                    var e = br^.unsafe_take_error()
                    return Optional(_format_motoml_error(String(e)))
            elif vk == KindTag.Integer:
                if known_kind != 0 and known_kind != 2:
                    return Optional(
                        String(
                            "expected ",
                            _toml_kind_name(known_kind),
                            " for '",
                            raw_key,
                            "', got integer",
                        )
                    )
                var ir = val.try_take[Int64]()
                if ir.is_ok():
                    var iv = ir^.unsafe_take_value()
                    settings._set_int_key(section, key, Int(iv))
                else:
                    var e = ir^.unsafe_take_error()
                    return Optional(_format_motoml_error(String(e)))
            elif vk == KindTag.String:
                var sr = val.try_take[String]()
                if not sr.is_ok():
                    var e = sr^.unsafe_take_error()
                    return Optional(_format_motoml_error(String(e)))
                var sv = sr^.unsafe_take_value()
                if _contains_nul_byte(sv):
                    return Optional(
                        String("string contains NUL byte for '", raw_key, "'")
                    )
                if known_kind != 0 and known_kind != 3:
                    return Optional(
                        String(
                            "expected ",
                            _toml_kind_name(known_kind),
                            " for '",
                            raw_key,
                            "', got string",
                        )
                    )
                settings._set_str_key(section, key, sv)
            elif vk == KindTag.Array:
                if known_kind != 0 and known_kind != 4:
                    return Optional(
                        String(
                            "expected ",
                            _toml_kind_name(known_kind),
                            " for '",
                            raw_key,
                            "', got array",
                        )
                    )
                var arr_vals = List[String]()
                for elem in val:
                    if elem.kind() != KindTag.String:
                        return Optional(
                            String(
                                "expected string element in array for '",
                                raw_key,
                                "'",
                            )
                        )
                    var er = elem.try_take[String]()
                    if not er.is_ok():
                        var e = er^.unsafe_take_error()
                        return Optional(_format_motoml_error(String(e)))
                    var es = er^.unsafe_take_value()
                    if _contains_nul_byte(es):
                        return Optional(
                            String(
                                "string array element contains NUL byte for '",
                                raw_key,
                                "'",
                            )
                        )
                    arr_vals.append(es^)
                settings._set_str_list_key(section, key, arr_vals^)
            else:
                if known_kind != 0:
                    return Optional(
                        String(
                            "expected ",
                            _toml_kind_name(known_kind),
                            " for '",
                            raw_key,
                            "', got ",
                            _motoml_kind_name(vk),
                        )
                    )
        var si = len(subtables) - 1
        while si >= 0:
            stack.append(subtables[si].copy())
            si -= 1
    return None


def _parse_tool_mo_lsp_toml(
    mut settings: LspRuntimeSettings, text: String
) -> Optional[String]:
    var res = try_parse_toml[Mode.Strict](StringSpan(text))
    if not res.is_ok():
        var e = res^.unsafe_take_error()
        return Optional(_format_motoml_error(String(e)))
    var doc = res^.unsafe_take_value()
    if case .some(tool) = doc.get("tool"):
        if tool.kind() != KindTag.Table:
            return None
        if case .some(mo_lsp) = tool.get("mo-lsp"):
            if mo_lsp.kind() == KindTag.Array:
                return Optional(
                    String("[tool.mo-lsp] cannot be an array of tables")
                )
            if mo_lsp.kind() != KindTag.Table:
                return Optional(String("[tool.mo-lsp] must be a table"))
            return _apply_toml_table(settings, mo_lsp)
    return None


# ---------------------------------------------------------------------------
# Project config loader
# ---------------------------------------------------------------------------


def _read_text_file(path: String) -> Tuple[Bool, String, String]:
    try:
        with open(path, "r") as f:
            var txt = f.read()
            return (True, txt^, String(""))
    except err:
        return (False, String(""), String(err))


def load_workspace_config_file_with_error(
    root: String,
) -> Tuple[Optional[Tuple[String, LspRuntimeSettings]], String, String]:
    """Load the highest-priority config file at `root`, also returning `(failed_path, error_msg)` on parse error.
    """
    if root.byte_length() == 0:
        return (None, String(""), String(""))
    var norm_root = _safe_normpath(root)
    var json_names = List[String]()
    json_names.append(String("mo-lsp.json"))
    json_names.append(String(".mo-lsp.json"))
    for i in range(len(json_names)):
        var cfg_path = join(norm_root, json_names[i])
        if not isfile(cfg_path):
            continue
        var rd = _read_text_file(cfg_path)
        if not rd[0]:
            var emsg = String("failed to read ", cfg_path, ": ", rd[2])
            _log_config_warn("load_workspace_config_file", emsg)
            return (None, cfg_path^, emsg^)
        var res = parse_lsp_json_strict(rd[1])
        if res.is_err():
            var err = res^.unsafe_take_error()
            var emsg = String(
                "invalid JSON in ", cfg_path, ": ", String(err)
            )
            _log_config_warn("load_workspace_config_file", emsg)
            return (None, cfg_path^, emsg^)
        var jdoc = res^.unsafe_take_value()
        var root = jdoc.root()
        if root.kind() != JsonKindTag.object:
            var emsg = String(
                "invalid JSON in ",
                cfg_path,
                ": root value must be a JSON object",
            )
            _log_config_warn("load_workspace_config_file", emsg)
            return (None, cfg_path^, emsg^)
        if _json_view_contains_nul(root):
            var emsg = String(
                "invalid JSON in ",
                cfg_path,
                ": string contains NUL byte (\\u0000)",
            )
            _log_config_warn("load_workspace_config_file", emsg)
            return (None, cfg_path^, emsg^)
        var st = LspRuntimeSettings()
        st.apply_from_json(root)
        return (Optional((cfg_path^, st^)), String(""), String(""))

    var toml_names = List[String]()
    toml_names.append(String("pixi.toml"))
    toml_names.append(String("mojoproject.toml"))
    toml_names.append(String("pyproject.toml"))
    for i in range(len(toml_names)):
        var cfg_path = join(norm_root, toml_names[i])
        if not isfile(cfg_path):
            continue
        var rd = _read_text_file(cfg_path)
        if not rd[0]:
            var emsg = String("failed to read ", cfg_path, ": ", rd[2])
            _log_config_warn("load_workspace_config_file", emsg)
            return (None, cfg_path^, emsg^)
        if not has_tool_mo_lsp_section(rd[1]):
            continue
        var st = LspRuntimeSettings()
        if case .some(terr) = st.apply_from_toml(rd[1]):
            var emsg = String("invalid TOML in ", cfg_path, ": ", terr)
            _log_config_warn("load_workspace_config_file", emsg)
            return (None, cfg_path^, emsg^)
        return (Optional((cfg_path^, st^)), String(""), String(""))

    return (None, String(""), String(""))


def load_workspace_config_file(
    root: String,
) -> Optional[Tuple[String, LspRuntimeSettings]]:
    """Load the highest-priority config file at `root`, if present.

    Probe order:
      1. `mo-lsp.json`
      2. `.mo-lsp.json`
      3. `pixi.toml` (only when `[tool.mo-lsp]` exists)
      4. `mojoproject.toml` (only when `[tool.mo-lsp]` exists)
      5. `pyproject.toml` (only when `[tool.mo-lsp]` exists)
    """
    var res = load_workspace_config_file_with_error(root)
    return res[0].copy()


# ---------------------------------------------------------------------------
# O(1) auto include-root & toolchain discovery
# ---------------------------------------------------------------------------


def _is_skipped_dir_name(name: String) -> Bool:
    if name.byte_length() == 0:
        return True
    if (
        name == ".git"
        or name == ".pixi"
        or name == ".magic"
        or name == ".cache"
        or name == "build"
        or name == "dist"
        or name == "node_modules"
        or name == "__pycache__"
        or name == "target"
    ):
        return True
    return name.as_bytes()[0] == UInt8(ord("."))


def _canon_if_exists(path: String) -> String:
    var norm = _safe_normpath(path)
    if isdir(norm) or isfile(norm):
        return _safe_normpath(_safe_realpath(norm))
    return norm^


def _path_has_rel_segment(path: String, root: String, target: String) -> Bool:
    """Return True if any segment of `path` strictly below `root` equals `target`.
    """
    if target.byte_length() == 0 or "/" in target or root.byte_length() == 0:
        return False
    var prefix = root if root.endswith("/") else String(root, "/")
    if not path.startswith(prefix):
        return False
    var pbs = path.as_bytes()
    var i = prefix.byte_length()
    var n = len(pbs)
    while i < n:
        while i < n and pbs[i] == UInt8(ord("/")):
            i += 1
        var s = i
        while i < n and pbs[i] != UInt8(ord("/")):
            i += 1
        if i > s and String(path[byte=s:i]) == target:
            return True
    return False


def _is_excluded_path(
    cand: String,
    root: String,
    exclude_paths: List[String],
    allow_leaf_match: Bool = True,
) -> Bool:
    var norm_cand = _safe_normpath(cand)
    var norm_root = _safe_normpath(root) if root.byte_length() > 0 else String(
        ""
    )
    var real_cand = _canon_if_exists(norm_cand)
    var real_root = _canon_if_exists(
        norm_root
    ) if norm_root.byte_length() > 0 else String("")
    var is_root = norm_root.byte_length() > 0 and norm_cand == norm_root
    var leaf = basename(norm_cand)
    for i in range(len(exclude_paths)):
        var raw = exclude_paths[i]
        if raw.byte_length() == 0 or raw == "." or raw == "./":
            continue
        var norm_raw = _safe_normpath(raw)
        if norm_raw == "." or norm_raw == "./":
            continue
        if allow_leaf_match and not is_root and norm_raw == leaf:
            return True
        if raw.startswith("/"):
            var real_raw = _canon_if_exists(norm_raw)
            if norm_raw == norm_cand or real_raw == real_cand:
                return True
            if (
                real_raw != "/"
                and real_raw != real_root
                and real_cand.startswith(String(real_raw, "/"))
            ):
                return True
        elif not is_root and norm_raw == norm_cand:
            return True
        if norm_root.byte_length() > 0:
            var rel = _safe_normpath(join(norm_root, raw))
            var real_rel = _canon_if_exists(rel)
            if (rel == norm_cand or real_rel == real_cand) and (
                raw.startswith("/") or not is_root
            ):
                return True
            if (
                rel != "/"
                and rel != norm_root
                and norm_cand.startswith(String(rel, "/"))
            ):
                return True
            if (
                real_rel != "/"
                and real_rel != real_root
                and real_cand.startswith(String(real_rel, "/"))
            ):
                return True
            if (
                allow_leaf_match
                and not is_root
                and _path_has_rel_segment(real_cand, real_root, norm_raw)
            ):
                return True
    return False


def _dir_has_direct_mojo_pkg(dir_path: String) -> Bool:
    """Strictly top-level (depth <= 2) check whether `dir_path` holds `.mojo` files or package subdirs.
    """
    var entries: List[String]
    try:
        entries = listdir(dir_path)
    except err:
        _log_config_warn(
            "_dir_has_direct_mojo_pkg",
            String("listdir failed for ", dir_path, ": ", err),
        )
        return False
    for i in range(len(entries)):
        var name = entries[i]
        if _is_skipped_dir_name(name):
            continue
        if name.endswith(".mojo") or name.endswith(".🔥"):
            var full = join(dir_path, name)
            if isfile(full):
                return True
        else:
            var sub = join(dir_path, name)
            if isdir(sub):
                if isfile(join(sub, "__init__.mojo")) or isfile(
                    join(sub, "__init__.🔥")
                ):
                    return True
    return False


def _safe_realpath(path: String) -> String:
    try:
        return realpath(path)
    except err:
        _log_config_warn(
            "_safe_realpath", String("realpath failed for ", path, ": ", err)
        )
        return path.copy()


def _append_unique_dir(
    mut out: List[String], mut seen: Set[String], raw: String
):
    if raw.byte_length() == 0:
        return
    var norm = _safe_normpath(raw)
    var canon = _safe_normpath(_safe_realpath(norm))
    if canon in seen:
        return
    seen.add(canon^)
    out.append(norm^)


def discover_include_roots_o1(
    roots: List[String], exclude_paths: List[String] = List[String]()
) -> List[String]:
    """O(1) stat/top-level include-root discovery (no recursive walk on startup).

    For each workspace root, adds `<root>`, `<root>/src`, `<root>/packages`,
    and direct package roots under `<root>/third_party/*` (including `<child>/src`
    or `<root>/third_party` when `<child>` itself contains `__init__.mojo`).
    """
    var out = List[String]()
    var seen = Set[String]()
    for i in range(len(roots)):
        var raw_root = roots[i]
        if raw_root.byte_length() == 0:
            continue
        var root = _safe_normpath(raw_root)
        if not isdir(root) or _is_excluded_path(
            root, root, exclude_paths, allow_leaf_match=False
        ):
            continue
        _append_unique_dir(out, seen, root)

        var src_dir = join(root, "src")
        if isdir(src_dir) and not _is_excluded_path(
            src_dir, root, exclude_paths
        ):
            _append_unique_dir(out, seen, src_dir)

        var pkgs_dir = join(root, "packages")
        if isdir(pkgs_dir) and not _is_excluded_path(
            pkgs_dir, root, exclude_paths
        ):
            _append_unique_dir(out, seen, pkgs_dir)

        var tp_dir = join(root, "third_party")
        if isdir(tp_dir) and not _is_excluded_path(tp_dir, root, exclude_paths):
            var children: List[String]
            try:
                children = listdir(tp_dir)
                sort(children)
            except err:
                _log_config_warn(
                    "discover_include_roots_o1",
                    String("listdir failed for ", tp_dir, ": ", err),
                )
                continue
            for j in range(len(children)):
                var cname = children[j]
                if _is_skipped_dir_name(cname):
                    continue
                var cpath = join(tp_dir, cname)
                if not isdir(cpath) or _is_excluded_path(
                    cpath, root, exclude_paths
                ):
                    continue
                if isfile(join(cpath, "__init__.mojo")) or isfile(
                    join(cpath, "__init__.🔥")
                ):
                    _append_unique_dir(out, seen, tp_dir)
                elif _dir_has_direct_mojo_pkg(cpath):
                    _append_unique_dir(out, seen, cpath)
                var csrc = join(cpath, "src")
                if (
                    isdir(csrc)
                    and not _is_excluded_path(
                        csrc, root, exclude_paths, allow_leaf_match=False
                    )
                    and _dir_has_direct_mojo_pkg(csrc)
                ):
                    _append_unique_dir(out, seen, csrc)
    return out^


@inline(.always)
def _keep_alive_imm(p: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


def _is_executable_file(path: String) -> Bool:
    if path.byte_length() == 0 or not isfile(path):
        return False
    var p = path.copy()
    var rc = external_call["access", c_int](p.as_c_string_span(), c_int(1))
    _keep_alive_imm(
        ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(p.as_bytes().unsafe_ptr())
        )
    )
    return rc == 0


def _find_executable_on_path(name: String) -> Optional[String]:
    if name.byte_length() == 0:
        return None
    var path_env = posix_getenv("PATH")
    if path_env.byte_length() == 0:
        return None
    var bs = path_env.as_bytes()
    var n = len(bs)
    var s = 0
    while s <= n:
        var e = s
        while e < n and bs[e] != UInt8(ord(":")):
            e += 1
        if e > s:
            var dir_str = String(StringSpan(unsafe_from_utf8=bs[s:e]))
            var cand = join(dir_str, name)
            if _is_executable_file(cand):
                return cand^
        s = e + 1
    return None


def _find_mojo_on_path() -> Optional[String]:
    return _find_executable_on_path(String("mojo"))


def _std_from_mojo_bin(mojo_bin: String) -> Optional[String]:
    if mojo_bin.byte_length() == 0:
        return None
    var real_bin = _safe_realpath(mojo_bin)
    var bin_dir = dirname(real_bin)
    if bin_dir.byte_length() == 0:
        return None
    var cand = _safe_normpath(join(bin_dir, "..", "lib"))
    cand = join(cand, "mojo", "std.mojoc")
    if isfile(cand):
        return cand^
    return None


def discover_mojo_cli_path(
    roots: List[String], configured_mojo_path: String = ""
) -> Optional[String]:
    """Locate executable `mojo` CLI from config, workspace `.pixi`/`.magic`, or `PATH`.
    """
    if configured_mojo_path.byte_length() > 0 and not _contains_nul_byte(
        configured_mojo_path
    ):
        if "/" in configured_mojo_path and _is_executable_file(
            configured_mojo_path
        ):
            return configured_mojo_path.copy()
        if isdir(configured_mojo_path):
            var bin_cand = join(configured_mojo_path, "bin", "mojo")
            if _is_executable_file(bin_cand):
                return bin_cand^
        if "/" not in configured_mojo_path:
            if case .some(resolved_bin) = _find_executable_on_path(
                configured_mojo_path
            ):
                return resolved_bin.copy()

    for i in range(len(roots)):
        var raw = roots[i]
        if raw.byte_length() == 0:
            continue
        var root = _safe_normpath(raw)
        var pixi_envs = join(root, ".pixi", "envs")
        var def_bin = join(pixi_envs, "default", "bin")
        def_bin = join(def_bin, "mojo")
        if _is_executable_file(def_bin):
            return def_bin^
        if isdir(pixi_envs):
            try:
                var envs = listdir(pixi_envs)
                sort(envs)
                for j in range(len(envs)):
                    var en = envs[j]
                    if en == "default" or en.byte_length() == 0:
                        continue
                    var cand = join(pixi_envs, en, "bin")
                    cand = join(cand, "mojo")
                    if _is_executable_file(cand):
                        return cand^
            except err:
                _log_config_warn(
                    "discover_mojo_cli_path",
                    String("listdir failed for ", pixi_envs, ": ", err),
                )
        var magic_envs = join(root, ".magic", "envs")
        if isdir(magic_envs):
            try:
                var envs = listdir(magic_envs)
                sort(envs)
                for j in range(len(envs)):
                    var en = envs[j]
                    if en.byte_length() == 0:
                        continue
                    var cand = join(magic_envs, en, "bin")
                    cand = join(cand, "mojo")
                    if _is_executable_file(cand):
                        return cand^
            except err:
                _log_config_warn(
                    "discover_mojo_cli_path",
                    String("listdir failed for ", magic_envs, ": ", err),
                )

    return _find_mojo_on_path()


def discover_std_mojoc_path(
    roots: List[String],
    configured_mojo_path: String = "",
    configured_std_path: String = "",
) -> Optional[String]:
    """Locate `std.mojoc` via explicit config, workspace envs, `CONDA_PREFIX`, or `mojo` on `PATH`.
    """
    if (
        configured_std_path.byte_length() > 0
        and not _contains_nul_byte(configured_std_path)
        and isfile(configured_std_path)
    ):
        return configured_std_path.copy()

    if configured_mojo_path.byte_length() > 0 and not _contains_nul_byte(
        configured_mojo_path
    ):
        if "/" in configured_mojo_path and _is_executable_file(
            configured_mojo_path
        ):
            if case .some(s) = _std_from_mojo_bin(configured_mojo_path):
                return s.copy()
        elif isdir(configured_mojo_path):
            var dir_cand = join(configured_mojo_path, "lib", "mojo")
            dir_cand = join(dir_cand, "std.mojoc")
            if isfile(dir_cand):
                return dir_cand^
            var dir_bin = join(configured_mojo_path, "bin", "mojo")
            if _is_executable_file(dir_bin):
                if case .some(s) = _std_from_mojo_bin(dir_bin):
                    return s.copy()
        if "/" not in configured_mojo_path:
            if case .some(resolved_bin) = _find_executable_on_path(
                configured_mojo_path
            ):
                if case .some(s) = _std_from_mojo_bin(resolved_bin):
                    return s.copy()

    if case .some(s) = find_std_mojoc_in_roots(roots):
        return s.copy()

    if case .some(s) = find_default_std_mojoc_path():
        return s.copy()

    if case .some(mojo_bin) = _find_mojo_on_path():
        if case .some(s) = _std_from_mojo_bin(mojo_bin):
            return s.copy()

    return None


# ---------------------------------------------------------------------------
# Thread-safe `.moimg` cache loader (NO `CONDA_PREFIX` / env mutation)
# ---------------------------------------------------------------------------


struct BaseImageLoadResult(Copyable, Movable):
    """Outcome and timing metadata from loading/building a `.moimg` at an explicit `std.mojoc` path.
    """

    var image: Optional[FrozenBaseImage]
    var std_mojoc_path: String
    var cache_path: String
    var cache_hit: Bool
    var open_us: UInt64
    var build_ms: Float64
    var error_message: String

    def __init__(
        out self,
        image: Optional[FrozenBaseImage] = None,
        std_mojoc_path: String = "",
        cache_path: String = "",
        cache_hit: Bool = False,
        open_us: UInt64 = UInt64(0),
        build_ms: Float64 = 0.0,
        error_message: String = "",
    ):
        self.image = image
        self.std_mojoc_path = std_mojoc_path.copy()
        self.cache_path = cache_path.copy()
        self.cache_hit = cache_hit
        self.open_us = open_us
        self.build_ms = build_ms
        self.error_message = error_message.copy()


def _read_mpkg_header_at(path: String) -> Tuple[Optional[MPKGHeader], String]:
    try:
        var head_bytes: List[UInt8]
        with open(path, "r") as f:
            head_bytes = f.read_bytes(4096)
        var hdr = parse_mpkg_header(ImmSpan(head_bytes), path)
        if hdr.format_version == 1:
            var full_bytes: List[UInt8]
            with open(path, "r") as f2:
                full_bytes = f2.read_bytes()
            return (parse_mpkg_header(ImmSpan(full_bytes), path), String(""))
        return (hdr^, String(""))
    except err:
        return (None, String(err))


def _collect_extra_mojocs(
    std_path: String,
    std_hdr: MPKGHeader,
    include_roots: List[String],
) -> Tuple[List[String], List[MPKGHeader]]:
    var discovered = discover_extra_mojoc_paths(
        std_path,
        include_roots,
        expected_mlir_checksum=std_hdr.mlir_checksum,
    )
    var paths = List[String](capacity=len(discovered))
    var hdrs = List[MPKGHeader](capacity=len(discovered))
    for i in range(len(discovered)):
        var p = discovered[i].copy()
        if case .some(h) = read_mpkg_header_for_path(p):
            paths.append(p^)
            hdrs.append(h.copy())
    return (paths^, hdrs^)


def _compute_moimg_cache_info(
    std_path: String,
    cache_dir: String,
    include_roots: List[String] = List[String](),
) -> Tuple[Bool, String, UInt64, String, String]:
    """Return `(ok, ver_str, source_sha, cache_path, err_msg)`."""
    var hdr_pair = _read_mpkg_header_at(std_path)
    if not hdr_pair[0]:
        return (
            False,
            String(""),
            UInt64(0),
            String(""),
            String(
                "failed to read MPKG header from '",
                std_path,
                "': ",
                hdr_pair[1],
            ),
        )
    var header = hdr_pair[0].value().copy()
    var ver_str = header.mojo_version.display()
    if ver_str.byte_length() == 0 or ver_str == "0.0.0":
        ver_str = String(MODULAR_SOURCE_TAG)
    var extras = _collect_extra_mojocs(std_path, header, include_roots)
    var source_sha = compute_composite_base_source_sha(
        header, std_path, extras[1], extras[0], _BASE_IMAGE_SCHEMA_SALT
    )
    var target_dir = (
        cache_dir if cache_dir.byte_length() > 0 else default_cache_dir()
    )
    var cache_path = base_image_cache_path(ver_str, source_sha, target_dir)
    return (True, ver_str^, source_sha, cache_path^, String(""))


comptime _FLOCK_EX: c_int = 2
comptime _FLOCK_UN: c_int = 8
comptime _LOCK_MODE_0644: c_int = 0o644
comptime _POSIX_EINTR: Int32 = 4


def _unique_tmp_suffix() -> String:
    var tid = external_call["pthread_self", UInt64]()
    var ns = perf_counter_ns()
    return String(tid, ".", ns)


def atomic_write_file_unique(target_path: String, data: Span[UInt8, _]) raises:
    """Thread-safe atomic file write using a unique per-thread/timestamp temp suffix.
    """
    atomic_write_file(target_path, data, tmp_suffix=_unique_tmp_suffix())


def _acquire_file_lock(lock_path: String) -> c_int:
    var fd = posix_open(
        lock_path, O_CREAT | O_RDWR | O_CLOEXEC, _LOCK_MODE_0644
    )
    if fd < 0:
        _log_config_warn(
            "_acquire_file_lock",
            String(
                "failed to open lock file '",
                lock_path,
                "' errno=",
                posix_errno(),
            ),
        )
        return -1
    while True:
        if external_call["flock", c_int](fd, _FLOCK_EX) == 0:
            return fd
        var err = posix_errno()
        if err == _POSIX_EINTR:
            continue
        _log_config_warn(
            "_acquire_file_lock",
            String("flock(LOCK_EX) failed on '", lock_path, "' errno=", err),
        )
        if posix_close(fd) != 0:
            _log_config_warn(
                "_acquire_file_lock",
                String(
                    "close failed on '", lock_path, "' errno=", posix_errno()
                ),
            )
        return -1


def _release_file_lock(fd: c_int, lock_path: String):
    if fd < 0:
        return
    if external_call["flock", c_int](fd, _FLOCK_UN) != 0:
        _log_config_warn(
            "_release_file_lock",
            String(
                "flock(LOCK_UN) failed on '",
                lock_path,
                "' errno=",
                posix_errno(),
            ),
        )
    if posix_close(fd) != 0:
        _log_config_warn(
            "_release_file_lock",
            String("close failed on '", lock_path, "' errno=", posix_errno()),
        )


def _try_open_cached_image(
    std_path: String, cache_path: String, log_corrupt: Bool
) -> Optional[BaseImageLoadResult]:
    if not isfile(cache_path):
        return None
    var t_open0 = perf_counter_ns()
    try:
        var img = FrozenBaseImage.open(
            cache_path, verify_checksum=False, advise_random=False
        )
        var open_us = UInt64((perf_counter_ns() - t_open0) // 1000)
        return BaseImageLoadResult(
            image=Optional(img),
            std_mojoc_path=std_path,
            cache_path=cache_path,
            cache_hit=True,
            open_us=open_us,
            build_ms=0.0,
            error_message="",
        )
    except err:
        if log_corrupt:
            _log_config_warn(
                "load_or_build_base_image_at_path",
                String(
                    "corrupt cached base image '",
                    cache_path,
                    "', rebuilding: ",
                    err,
                ),
            )
        return None


def load_or_build_base_image_at_path(
    std_path: String,
    cache_dir: String = "",
    disable_prebuilt: Bool = False,
    cancel: CancelToken = CancelToken.none(),
    include_roots: List[String] = List[String](),
) -> BaseImageLoadResult:
    """Thread-safely mmap cached `.moimg` or build it atomically for `std_path`.

    Serializes cold builds with `flock(LOCK_EX)` and writes temp files with a
    per-thread/timestamp unique suffix. Never reads or mutates `CONDA_PREFIX`.
    """
    if disable_prebuilt or std_path.byte_length() == 0:
        return BaseImageLoadResult(std_mojoc_path=std_path)
    if not isfile(std_path):
        return BaseImageLoadResult(
            std_mojoc_path=std_path,
            error_message=String("std.mojoc not found at '", std_path, "'"),
        )

    var hdr_pair = _read_mpkg_header_at(std_path)
    if not hdr_pair[0]:
        return BaseImageLoadResult(
            std_mojoc_path=std_path,
            error_message=String(
                "failed to read MPKG header from '",
                std_path,
                "': ",
                hdr_pair[1],
            ),
        )
    var header = hdr_pair[0].value().copy()
    var ver_str = header.mojo_version.display()
    if ver_str.byte_length() == 0 or ver_str == "0.0.0":
        ver_str = String(MODULAR_SOURCE_TAG)
    var extras = _collect_extra_mojocs(std_path, header, include_roots)
    var source_sha = compute_composite_base_source_sha(
        header, std_path, extras[1], extras[0], _BASE_IMAGE_SCHEMA_SALT
    )
    var target_dir = (
        cache_dir if cache_dir.byte_length() > 0 else default_cache_dir()
    )
    var cache_path = base_image_cache_path(ver_str, source_sha, target_dir)

    if case .some(hit) = _try_open_cached_image(
        std_path, cache_path, log_corrupt=True
    ):
        return hit.copy()

    if cancel.is_cancelled():
        return BaseImageLoadResult(
            std_mojoc_path=std_path,
            cache_path=cache_path,
            error_message="",
        )

    try:
        ensure_dir_all(target_dir)
    except err:
        return BaseImageLoadResult(
            std_mojoc_path=std_path,
            cache_path=cache_path,
            error_message=String(
                "failed to create cache dir '", target_dir, "': ", err
            ),
        )

    var lock_path = String(cache_path, ".lock")
    var lock_fd = _acquire_file_lock(lock_path)
    try:
        # Re-check after acquiring lock so concurrent cold callers reuse the first build.
        if case .some(hit2) = _try_open_cached_image(
            std_path, cache_path, log_corrupt=False
        ):
            return hit2.copy()

        if cancel.is_cancelled():
            return BaseImageLoadResult(
                std_mojoc_path=std_path,
                cache_path=cache_path,
                error_message="",
            )

        var t_build0 = perf_counter_ns()
        var core_mod = lower_mojoc_to_core_ir(
            std_path, lower_bodies=True, cancel=cancel
        )
        if cancel.is_cancelled():
            return BaseImageLoadResult(
                std_mojoc_path=std_path,
                cache_path=cache_path,
                error_message="",
            )
        if len(extras[0]) > 0:
            var seed = build_external_symbol_seed(core_mod)
            for ei in range(len(extras[0])):
                if cancel.is_cancelled():
                    return BaseImageLoadResult(
                        std_mojoc_path=std_path,
                        cache_path=cache_path,
                        error_message="",
                    )
                var extra_mod = lower_mojoc_to_core_ir(
                    extras[0][ei],
                    lower_bodies=True,
                    cancel=cancel,
                    external_seed=seed.copy(),
                )
                merge_core_module_into(core_mod, extra_mod)
        if cancel.is_cancelled():
            return BaseImageLoadResult(
                std_mojoc_path=std_path,
                cache_path=cache_path,
                error_message="",
            )
        var img_bytes = BaseImageBuilder.build_bytes(
            core_mod,
            toolchain_hash=source_sha,
            source_checksum=source_sha,
        )
        if cancel.is_cancelled():
            return BaseImageLoadResult(
                std_mojoc_path=std_path,
                cache_path=cache_path,
                error_message="",
            )
        try:
            atomic_write_file_unique(cache_path, Span(img_bytes))
        except write_err:
            if case .some(raced_hit) = _try_open_cached_image(
                std_path, cache_path, log_corrupt=False
            ):
                _log_config_warn(
                    "load_or_build_base_image_at_path",
                    String(
                        "atomic write raced on '",
                        cache_path,
                        "', reused winning cache file: ",
                        write_err,
                    ),
                )
                return raced_hit.copy()
            return BaseImageLoadResult(
                std_mojoc_path=std_path,
                cache_path=cache_path,
                error_message=String(
                    "failed to write base image cache '",
                    cache_path,
                    "': ",
                    write_err,
                ),
            )
        var build_ms = Float64(perf_counter_ns() - t_build0) / 1_000_000.0

        var t_open1 = perf_counter_ns()
        try:
            var img = FrozenBaseImage.open(
                cache_path, verify_checksum=False, advise_random=False
            )
            var open_us = UInt64((perf_counter_ns() - t_open1) // 1000)
            return BaseImageLoadResult(
                image=Optional(img),
                std_mojoc_path=std_path,
                cache_path=cache_path,
                cache_hit=False,
                open_us=open_us,
                build_ms=build_ms,
                error_message="",
            )
        except err:
            return BaseImageLoadResult(
                std_mojoc_path=std_path,
                cache_path=cache_path,
                build_ms=build_ms,
                error_message=String(
                    "failed to mmap built base image '", cache_path, "': ", err
                ),
            )
    except err:
        return BaseImageLoadResult(
            std_mojoc_path=std_path,
            cache_path=cache_path,
            error_message=String(
                "failed to build base image cache from '",
                std_path,
                "': ",
                err,
            ),
        )
    finally:
        _release_file_lock(lock_fd, lock_path)


# ---------------------------------------------------------------------------
# `--doctor [workspace_dir] [--json]`
# ---------------------------------------------------------------------------


@inline(.always)
def _write_opt_str_ser(mut out: Some[JsonSerializer], opt: Optional[String]):
    if case .some(ref s) = opt:
        out.write_str(s)
    else:
        out.write_null()


@fieldwise_init
struct _DoctorReport(Copyable, JsonSerializable, Movable):
    var cache_error: String
    var capability_profile: String
    var config_error: String
    var config_file: Optional[String]
    var healthy: Bool
    var include_roots: List[String]
    var moimg_cache_path: Optional[String]
    var moimg_cache_state: String
    var moimg_mmap_us: UInt64
    var mojo_path: Optional[String]
    var std_mojoc: Optional[String]
    var version: String
    var workspace: String

    def write_json(self, mut out: Some[JsonSerializer]):
        out.begin_object()
        if self.cache_error.byte_length() > 0:
            out.write_key("cacheError")
            out.write_str(self.cache_error)
            out.write_comma()
        out.write_key("capabilityProfile")
        out.write_str(self.capability_profile)
        if self.config_error.byte_length() > 0:
            out.write_comma()
            out.write_key("configError")
            out.write_str(self.config_error)
        out.write_comma()
        out.write_key("configFile")
        _write_opt_str_ser(out, self.config_file)
        out.write_comma()
        out.write_key("healthy")
        out.write_bool(self.healthy)
        out.write_comma()
        out.write_key("includeRoots")
        out.write_raw_json(to_json(self.include_roots))
        out.write_comma()
        out.write_key("moimgCachePath")
        _write_opt_str_ser(out, self.moimg_cache_path)
        out.write_comma()
        out.write_key("moimgCacheState")
        out.write_str(self.moimg_cache_state)
        out.write_comma()
        out.write_key("moimgMmapUs")
        out.write_u64(self.moimg_mmap_us)
        out.write_comma()
        out.write_key("mojoPath")
        _write_opt_str_ser(out, self.mojo_path)
        out.write_comma()
        out.write_key("stdMojoc")
        _write_opt_str_ser(out, self.std_mojoc)
        out.write_comma()
        out.write_key("version")
        out.write_str(self.version)
        out.write_comma()
        out.write_key("workspace")
        out.write_str(self.workspace)
        out.end_object()


def run_doctor(
    workspace_dir: String = "",
    json_output: Bool = False,
    server_version: String = "0.4.0",
    compat_upstream: Bool = False,
    extended_caps: Bool = False,
    cache_dir: String = "",
) -> Tuple[Int, String]:
    """Inspect workspace discovery, toolchain, `.moimg` cache health, config, and capability profile.
    """
    var root = workspace_dir.copy()
    if root.byte_length() == 0:
        try:
            root = String(os_cwd())
        except err:
            _log_config_warn("run_doctor", String("cwd() failed: ", err))
            root = String(".")
    root = _safe_normpath(root)

    var workspace_exists = isdir(root)
    var healthy = workspace_exists

    var roots = List[String]()
    if workspace_exists:
        roots.append(root.copy())

    var config_file: Optional[String] = None
    var config_err = String("")
    var settings = LspRuntimeSettings()
    if workspace_exists:
        var cfg_res = load_workspace_config_file_with_error(root)
        if case .some(loaded) = cfg_res[0]:
            config_file = Optional(loaded[0].copy())
            settings = loaded[1].copy()
        elif cfg_res[2].byte_length() > 0:
            if cfg_res[1].byte_length() > 0:
                config_file = Optional(cfg_res[1].copy())
            config_err = cfg_res[2].copy()
            healthy = False

    var include_roots = discover_include_roots_o1(roots, settings.exclude_paths)
    if settings.mask.has_include_paths:
        var seen_inc = Set[String]()
        for i in range(len(include_roots)):
            seen_inc.add(_safe_normpath(_safe_realpath(include_roots[i])))
        for i in range(len(settings.include_paths)):
            var raw_inc = settings.include_paths[i]
            if raw_inc.byte_length() == 0:
                continue
            var full_inc = raw_inc if raw_inc.startswith("/") else join(
                root, raw_inc
            )
            _append_unique_dir(include_roots, seen_inc, full_inc)

    var mojo_cli = discover_mojo_cli_path(roots, settings.mojo_path)
    var std_mojoc = discover_std_mojoc_path(
        roots, settings.mojo_path, settings.std_mojoc_path
    )

    var cache_path: Optional[String] = None
    var cache_state = String("unavailable")
    var mmap_us: UInt64 = UInt64(0)
    var cache_err = String("")
    if case .some(ref std_path) = std_mojoc:
        var info = _compute_moimg_cache_info(
            std_path, cache_dir, include_roots
        )
        if not info[0]:
            cache_state = String("error")
            cache_err = info[4].copy()
            healthy = False
        else:
            cache_path = Optional(info[3].copy())
            if isfile(info[3]):
                var t0 = perf_counter_ns()
                try:
                    var _img = FrozenBaseImage.open(
                        info[3], verify_checksum=False, advise_random=False
                    )
                    mmap_us = UInt64((perf_counter_ns() - t0) // 1000)
                    cache_state = String("hit")
                    _ = _img.module_count()
                except err:
                    cache_state = String("corrupt")
                    cache_err = String(err)
                    healthy = False
                    _log_config_warn(
                        "run_doctor",
                        String("corrupt .moimg cache '", info[3], "': ", err),
                    )
            else:
                cache_state = String("miss")
    else:
        healthy = False

    var cap_profile = String("auto-modern")
    if compat_upstream:
        cap_profile = String("compat-upstream")
    elif extended_caps:
        cap_profile = String("extended")

    var exit_code = 0 if healthy else 1
    if json_output:
        var doc_report = _DoctorReport(
            cache_err.copy(),
            cap_profile.copy(),
            config_err.copy(),
            config_file.copy(),
            healthy,
            include_roots.copy(),
            cache_path.copy(),
            cache_state.copy(),
            mmap_us,
            mojo_cli.copy(),
            std_mojoc.copy(),
            server_version.copy(),
            root.copy(),
        )
        return (exit_code, to_json(doc_report))

    var report = String()
    report.write("mo-lsp doctor (version ", server_version, ")\n")
    report.write(
        "  workspace: ",
        root,
        " (",
        "ok" if workspace_exists else "missing",
        ")\n",
    )
    report.write("  capability profile: ", cap_profile, "\n")
    report.write(
        "  config file: ",
        config_file.or_else(String("none")),
        "\n",
    )
    if config_err.byte_length() > 0:
        report.write("  config error: ", config_err, "\n")
    report.write(
        "  std.mojoc: ",
        std_mojoc.or_else(String("not found")),
        "\n",
    )
    report.write(
        "  .moimg cache: ",
        cache_state,
    )
    if case .some(ref cp) = cache_path:
        report.write(" (", cp, ")")
    if cache_state == "hit":
        report.write(" mmap=", mmap_us, "us")
    if cache_err.byte_length() > 0:
        report.write(" error=", cache_err)
    report.write("\n")
    report.write(
        "  mojo formatter/cli: ",
        mojo_cli.or_else(String("not found")),
        "\n",
    )
    report.write("  include roots (", len(include_roots), "):\n")
    for i in range(len(include_roots)):
        report.write("    - ", include_roots[i], "\n")
    report.write("  status: ", "healthy" if healthy else "unhealthy", "\n")
    return (exit_code, report^)
