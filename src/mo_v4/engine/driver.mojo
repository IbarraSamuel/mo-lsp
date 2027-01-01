"""V4 checking driver: BaseImage auto-cache, parallel ComputePool batching, and reusable single-file checking.

Layer: `mo_v4.engine` (depends on `base`, `syntax`, `vfs`, `query_db`, `core_ir`,
`mojoc_base`, `resolve`, `sig`, `interp`, `sema_expr`, and `perno`).
"""

from std.atomic import Atomic, Ordering
from std.collections import Dict, ImmSpan, List, Optional, Set
from std.memory import Pointer
from std.os.path import dirname, isfile
from std.sys.info import num_logical_cores
from std.time import perf_counter_ns

from mo_v4.base import (
    CancelToken,
    DeclId,
    DiagNote,
    Diagnostic,
    DiagnosticEngine,
    FileId,
    FileLineIndex,
    IndeterminateReason,
    Severity,
    StringInterner,
    TextSpan,
)
from mo_v4.core_ir import OriginTable
from mo_v4.interp import ComptimeFFIPolicy, InterpConfig
from mo_v4.lifetimes import (
    AccessContract,
    DestroyMode,
    FieldLifeMeta,
    LifetimeOptions,
    MatchCaseInput,
    MatchExhaustivenessResult,
    PatternSpace,
    PatternSpaceKind,
    PatternSpaceNode,
    VarLifeMeta,
    check_body_lifetimes,
    check_match_exhaustiveness,
    parse_accesses_contract,
    resolve_contract_origins,
)
from mo_v4.mojoc_base import (
    BASE_IMAGE_SCHEMA_SALT,
    BaseImageBuilder,
    FrozenBaseImage,
    MODULAR_SOURCE_TAG,
    MPKGHeader,
    base_image_cache_path,
    build_external_symbol_seed,
    compute_composite_base_source_sha,
    default_cache_dir,
    detect_active_std_mojoc_header,
    discover_extra_mojoc_paths,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
    merge_core_module_into,
    read_mpkg_header_for_path,
)
from mo_v4.resolve import (
    ParsedImport,
    ResolverContext,
    diagnose_module_lookup,
    module_scope,
    parse_imports_from_cst,
)
from mo_v4.sema_expr import (
    BodyMatchInfo,
    BodyVarMeta,
    CheckBodyOptions,
    FileSemaTables,
    LintConfig,
    check_file_bodies_with_tables,
    prepare_file_sema_tables,
)
from mo_v4.sig import SigMemoCache
from mo_v4.syntax import (
    GreenTree,
    ItemKind,
    ItemTree,
    PARSE_FULL,
    extract_item_tree_from_tree,
    parse_source,
)
from mo_v4.vfs import OsFileSystem, VfsStore
from perno.sched import ComputePool, compute_pool_config


comptime DEFAULT_LOOP_UNROLL_WARN_THRESHOLD: UInt64 = 65536
comptime DEFAULT_MAX_EXPR_NESTING_DEPTH: Int = 1000
comptime _BASE_IMAGE_SCHEMA_SALT: StaticString = BASE_IMAGE_SCHEMA_SALT
comptime _MAX_WORKER_CACHED_GREEN_TREES: Int = 180
comptime _MAX_WORKER_CACHED_MEMOS: Int = 12000
comptime _MAX_ENGINE_CACHED_GREEN_TREES: Int = 64
comptime _MAX_ENGINE_CACHED_MEMOS: Int = 16384
comptime _WORK_CHUNK_SIZE: Int = 4
comptime _LPT_HEAVY_PER_THREAD: Int = 3


# ===-----------------------------------------------------------------------===#
# Target triple validation (parity with `bin/mo-check`)
# ===-----------------------------------------------------------------------===#


def supported_triples_summary() -> String:
    return String(
        "arm64-apple-darwin, aarch64-apple-darwin, x86_64-apple-darwin, "
        "x86_64-unknown-linux-gnu, x86_64-linux-gnu, "
        "aarch64-unknown-linux-gnu, arm64-linux-gnu, "
        "nvptx64-nvidia-cuda, amdgcn-amd-amdhsa"
    )


def _matches_darwin_triple_prefix(triple: String, prefix: StaticString) -> Bool:
    if not triple.startswith(prefix):
        return False
    var tlen = triple.byte_length()
    var plen = prefix.byte_length()
    if tlen == plen:
        return True
    var tb = triple.as_bytes()
    for i in range(plen, tlen):
        var b = tb[i]
        var is_digit = b >= UInt8(ord("0")) and b <= UInt8(ord("9"))
        if not (is_digit or b == UInt8(ord("."))):
            return False
    return True


def is_supported_target_triple(triple: String) -> Bool:
    """Return True if `triple` is empty (host) or a supported Mojo target triple.
    """
    if triple.byte_length() == 0:
        return True
    if (
        _matches_darwin_triple_prefix(triple, "arm64-apple-darwin")
        or _matches_darwin_triple_prefix(triple, "aarch64-apple-darwin")
        or _matches_darwin_triple_prefix(triple, "arm64-apple-macosx")
        or _matches_darwin_triple_prefix(triple, "aarch64-apple-macosx")
        or _matches_darwin_triple_prefix(triple, "x86_64-apple-darwin")
        or _matches_darwin_triple_prefix(triple, "x86_64-apple-macosx")
    ):
        return True
    if (
        triple == "x86_64-unknown-linux-gnu"
        or triple == "x86_64-linux-gnu"
        or triple == "x86_64-pc-linux-gnu"
        or triple == "x86_64-unknown-linux-musl"
        or triple == "x86_64-linux-musl"
    ):
        return True
    if (
        triple == "aarch64-unknown-linux-gnu"
        or triple == "aarch64-linux-gnu"
        or triple == "arm64-unknown-linux-gnu"
        or triple == "arm64-linux-gnu"
        or triple == "aarch64-unknown-linux-musl"
        or triple == "arm64-linux-musl"
    ):
        return True
    if triple == "nvptx64-nvidia-cuda" or triple == "amdgcn-amd-amdhsa":
        return True
    if (
        triple == "wasm32-unknown-wasi"
        or triple == "wasm32-wasi"
        or triple == "wasm32-unknown-unknown"
    ):
        return True
    return False


# ===-----------------------------------------------------------------------===#
# Public configuration and result structs
# ===-----------------------------------------------------------------------===#


struct CheckerConfig(Copyable, Movable):
    """Configuration options controlling `CheckerEngine` and CLI execution."""

    var include_roots: List[String]
    var defines: List[String]
    var strict_origins: Bool
    var strict_generic_exclusivity: Bool
    var ignore_incompatible_precompiled_file_errors: Bool
    var expected_mlir_checksum: Optional[String]
    var disable_prebuilt_packages: Bool
    var disable_builtins: Bool
    var loop_unrolling_warn_threshold: UInt64
    var max_expr_nesting_depth: Int
    var allow_comptime_ffi: Bool
    var interpreter_libs: List[String]
    var output_format: String
    var target_triple: String
    var strict_target_asserts: Bool
    var warnings_as_errors: Bool
    var disable_warnings: Bool
    var enable_lints: Bool
    var warn_on_unstable_apis: Bool
    var diagnose_missing_doc_strings: Bool
    var ignored_deprecations: List[String]
    var check_decorator_syntax: Bool
    var check_unavailable: Bool
    var check_deprecated: Bool
    var check_api_author: Bool
    var max_notes_per_diagnostic: Int
    var diagnostic_format: String
    var use_mlir_diagnostics: Bool
    var cache_dir: String
    var jobs: Int

    def __init__(out self):
        self.include_roots = List[String]()
        self.defines = List[String]()
        self.strict_origins = False
        self.strict_generic_exclusivity = False
        self.ignore_incompatible_precompiled_file_errors = False
        self.expected_mlir_checksum = None
        self.disable_prebuilt_packages = False
        self.disable_builtins = False
        self.loop_unrolling_warn_threshold = DEFAULT_LOOP_UNROLL_WARN_THRESHOLD
        self.max_expr_nesting_depth = DEFAULT_MAX_EXPR_NESTING_DEPTH
        self.allow_comptime_ffi = False
        self.interpreter_libs = List[String]()
        self.output_format = String("human")
        self.target_triple = String("")
        self.strict_target_asserts = False
        self.warnings_as_errors = False
        self.disable_warnings = False
        self.enable_lints = False
        self.warn_on_unstable_apis = False
        self.diagnose_missing_doc_strings = False
        self.ignored_deprecations = List[String]()
        self.check_decorator_syntax = True
        self.check_unavailable = True
        self.check_deprecated = False
        self.check_api_author = True
        self.max_notes_per_diagnostic = 10
        self.diagnostic_format = String("")
        self.use_mlir_diagnostics = False
        self.cache_dir = String("")
        self.jobs = 0

    def to_lint_config(self) -> LintConfig:
        """Build `LintConfig` from `CheckerConfig`."""
        var c_dep = (
            self.check_deprecated
            or self.enable_lints
            or len(self.ignored_deprecations) > 0
        )
        var c_unav = self.check_unavailable or self.enable_lints
        var c_syn = self.check_decorator_syntax or self.enable_lints
        var c_auth = self.check_api_author or self.enable_lints
        var any_on = (
            self.enable_lints
            or self.warn_on_unstable_apis
            or self.diagnose_missing_doc_strings
            or c_dep
            or c_unav
            or c_syn
            or c_auth
            or len(self.ignored_deprecations) > 0
        )
        return LintConfig(
            enable_lints=any_on,
            check_deprecated=c_dep,
            check_unavailable=c_unav,
            check_unstable=self.warn_on_unstable_apis,
            check_docstrings=self.diagnose_missing_doc_strings,
            ignored_deprecations=self.ignored_deprecations,
            warn_on_unstable_apis=self.warn_on_unstable_apis,
            diagnose_missing_doc_strings=self.diagnose_missing_doc_strings,
            check_decorator_syntax=c_syn,
            check_api_author=c_auth,
        )

    def effective_cache_dir(self) -> String:
        if self.cache_dir.byte_length() > 0:
            return self.cache_dir.copy()
        return default_cache_dir()

    def to_interp_config(
        self, cancel: CancelToken = CancelToken.none()
    ) -> InterpConfig:
        """Build `mo_v4.interp.InterpConfig` from CLI/engine configuration.

        Forces `ComptimeFFIPolicy.DISABLED_CLI` unless `allow_comptime_ffi`
        (`--allow-comptime-ffi`) is explicitly enabled.
        """
        var policy = (
            ComptimeFFIPolicy.ALLOW_CLI if self.allow_comptime_ffi else ComptimeFFIPolicy.DISABLED_CLI
        )
        var triple = (
            self.target_triple.copy() if self.target_triple.byte_length()
            > 0 else String("x86_64-unknown-linux-gnu")
        )
        return InterpConfig(
            target_triple=triple,
            defines=_parse_defines_map(self.defines),
            ffi_policy=policy,
            loop_unroll_warn_threshold=self.loop_unrolling_warn_threshold,
            cancel_token=cancel,
        )


def _parse_defines_map(defines: List[String]) -> Dict[String, String]:
    """Parse repeatable `-D KEY[=VAL]` strings into an `InterpConfig` map."""
    var out = Dict[String, String]()
    for i in range(len(defines)):
        ref raw = defines[i]
        if raw.byte_length() == 0:
            continue
        var eq_pos = raw.find("=")
        if case .some(idx) = eq_pos:
            if idx == 0:
                continue
            out[String(raw[byte=:idx])] = String(raw[byte = idx + 1 :])
        else:
            out[raw.copy()] = String("1")
    return out^


# upstream: Mojo/lib/KGENDialect/KGENAttrs.cpp:2448,2458,2464
def _check_duplicate_defines(
    defines: List[String], file_path: String, mut out: FileDiagnostics
):
    var seen = Set[String]()
    for i in range(len(defines)):
        ref raw = defines[i]
        if raw.byte_length() == 0:
            continue
        var key = raw
        if case .some(idx) = raw.find("="):
            if idx == 0:
                continue
            key = String(raw[byte=:idx])
        if key in seen:
            _ = out.diags.emit_error(
                String("E_DUPLICATE_DEFINE"),
                String("'", raw, "' was defined more than once"),
                TextSpan(file_path, UInt32(0), UInt32(0), UInt32(1), UInt32(1)),
            )
        else:
            seen.add(key^)


struct BaseImageLoadInfo(Copyable, Movable):
    """Outcome and timing metadata from loading or lazily building the `FrozenBaseImage`.
    """

    var image: Optional[FrozenBaseImage]
    var cache_path: String
    var cache_hit: Bool
    var open_us: UInt64
    var build_ms: Float64
    var error_message: String

    def __init__(
        out self,
        image: Optional[FrozenBaseImage] = None,
        cache_path: String = "",
        cache_hit: Bool = False,
        open_us: UInt64 = UInt64(0),
        build_ms: Float64 = 0.0,
        error_message: String = "",
    ):
        self.image = image
        self.cache_path = cache_path
        self.cache_hit = cache_hit
        self.open_us = open_us
        self.build_ms = build_ms
        self.error_message = error_message


struct FileDiagnostics(Copyable, Movable):
    """Diagnostics and lightweight telemetry produced for a single file check.
    """

    var file_id: FileId
    var file_path: String
    var revision: UInt64
    var cancelled: Bool
    var errors: Int
    var warnings: Int
    var notes: Int
    var item_count: Int
    var imports_checked: Int
    var sigs_validated: Int
    var elapsed_ns: UInt64
    var source_text: String
    var diags: DiagnosticEngine

    def __init__(
        out self,
        file_id: FileId,
        file_path: String,
        revision: UInt64 = UInt64(0),
    ):
        self.file_id = file_id
        self.file_path = file_path
        self.revision = revision
        self.cancelled = False
        self.errors = 0
        self.warnings = 0
        self.notes = 0
        self.item_count = 0
        self.imports_checked = 0
        self.sigs_validated = 0
        self.elapsed_ns = UInt64(0)
        self.source_text = String("")
        self.diags = DiagnosticEngine()

    def refresh_counts(mut self):
        var indices = self.diags.ordered_deduplicated_indices()
        var errs = 0
        var warns = 0
        var nts = 0
        for i in range(len(indices)):
            var sev = self.diags.records[indices[i]].severity
            if sev == Severity.ERROR:
                errs += 1
            elif sev == Severity.WARNING:
                warns += 1
            elif sev == Severity.NOTE:
                nts += 1
        self.errors = errs
        self.warnings = warns
        self.notes = nts


struct CheckSummary(Copyable, Movable):
    """Aggregated outcome of `CheckerEngine.check_paths`."""

    var files_checked: Int
    var errors: Int
    var warnings: Int
    var notes: Int
    var exit_code: Int
    var wall_ms: Float64
    var diags: DiagnosticEngine
    var file_sources: Dict[String, String]
    var base_image_cache_hit: Bool
    var base_image_path: String
    var base_image_open_us: UInt64
    var base_image_build_ms: Float64
    var cancelled: Bool

    def __init__(out self):
        self.files_checked = 0
        self.errors = 0
        self.warnings = 0
        self.notes = 0
        self.exit_code = 0
        self.wall_ms = 0.0
        self.diags = DiagnosticEngine()
        self.file_sources = Dict[String, String]()
        self.base_image_cache_hit = False
        self.base_image_path = String("")
        self.base_image_open_us = UInt64(0)
        self.base_image_build_ms = 0.0
        self.cancelled = False

    def refresh_counts(
        mut self, warnings_as_errors: Bool, disable_warnings: Bool = False
    ):
        self.diags.apply_warning_policy(disable_warnings, warnings_as_errors)
        var indices = self.diags.ordered_deduplicated_indices()
        var errs = 0
        var warns = 0
        var nts = 0
        for i in range(len(indices)):
            var sev = self.diags.records[indices[i]].severity
            if sev == Severity.ERROR:
                errs += 1
            elif sev == Severity.WARNING:
                warns += 1
            elif sev == Severity.NOTE:
                nts += 1
        self.errors = errs
        self.warnings = warns
        self.notes = nts
        if errs > 0:
            self.exit_code = 1
        else:
            self.exit_code = 0


# ===-----------------------------------------------------------------------===#
# BaseImage cache auto-load / lazy atomic build
# ===-----------------------------------------------------------------------===#


def _to_lower_ascii(s: String) -> String:
    var b = s.as_bytes()
    var out = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        var c = b[i]
        if c >= UInt8(ord("A")) and c <= UInt8(ord("Z")):
            out.append(c + UInt8(32))
        else:
            out.append(c)
    var res = String()
    res.write(StringSpan(unsafe_from_utf8=Span(out)))
    return res^


def load_or_build_base_image(
    cache_dir: String = "",
    disable_prebuilt: Bool = False,
    ignore_incompatible: Bool = False,
    expected_mlir_checksum: Optional[String] = None,
    cancel: CancelToken = CancelToken.none(),
    include_roots: List[String] = List[String](),
) -> BaseImageLoadInfo:
    """Auto-load cached mmap `FrozenBaseImage` or lazily build it atomically.

    Stores the image at `<cache_dir>/base_<ver>_<sha>.moimg` (defaulting to
    `$XDG_CACHE_HOME/mo-lsp` or `~/.cache/mo-lsp`) so subsequent invocations
    mmap stdlib + discovered third-party `.mojoc` packages in < 1 ms.
    """
    if disable_prebuilt:
        return BaseImageLoadInfo()

    var path_opt = find_default_std_mojoc_path()
    if not path_opt:
        return BaseImageLoadInfo()
    var std_path = path_opt.value()

    var hdr_opt = read_mpkg_header_for_path(std_path)
    if not hdr_opt:
        hdr_opt = detect_active_std_mojoc_header()
    if not hdr_opt:
        return BaseImageLoadInfo(
            error_message=String(
                "failed to read MPKG header from '", std_path, "'"
            )
        )
    var header = hdr_opt.value().copy()

    var eff_expected_cksum = header.mlir_checksum
    if case .some(ref exp_cksum) = expected_mlir_checksum:
        eff_expected_cksum = exp_cksum.copy()
        if not ignore_incompatible:
            if header.mlir_checksum.byte_length() > 0:
                if _to_lower_ascii(header.mlir_checksum) != _to_lower_ascii(
                    exp_cksum
                ):
                    return BaseImageLoadInfo(
                        error_message=String(
                            (
                                "precompiled std.mojoc MLIR checksum mismatch:"
                                " got '"
                            ),
                            header.mlir_checksum,
                            "', expected '",
                            exp_cksum,
                            "'",
                        )
                    )

    var discovered = discover_extra_mojoc_paths(
        std_path,
        include_roots,
        expected_mlir_checksum=eff_expected_cksum,
        ignore_incompatible=ignore_incompatible,
    )
    var extra_paths = List[String](capacity=len(discovered))
    var extra_hdrs = List[MPKGHeader](capacity=len(discovered))
    for i in range(len(discovered)):
        var ep = discovered[i].copy()
        if case .some(eh) = read_mpkg_header_for_path(ep):
            extra_paths.append(ep^)
            extra_hdrs.append(eh.copy())

    var ver_str = header.mojo_version.display()
    if ver_str.byte_length() == 0 or ver_str == "0.0.0":
        ver_str = String(MODULAR_SOURCE_TAG)
    var source_sha = compute_composite_base_source_sha(
        header, std_path, extra_hdrs, extra_paths, _BASE_IMAGE_SCHEMA_SALT
    )
    var target_dir = (
        cache_dir if cache_dir.byte_length() > 0 else default_cache_dir()
    )
    var cache_path = base_image_cache_path(ver_str, source_sha, target_dir)

    # Warm path: mmap pre-built base image directly (< 1 ms, zero decompression).
    if isfile(cache_path):
        var t_open0 = perf_counter_ns()
        try:
            var img = FrozenBaseImage.open(
                cache_path, verify_checksum=False, advise_random=False
            )
            var open_us = UInt64((perf_counter_ns() - t_open0) // 1000)
            return BaseImageLoadInfo(
                image=Optional(img),
                cache_path=cache_path,
                cache_hit=True,
                open_us=open_us,
                build_ms=0.0,
                error_message="",
            )
        except:
            # Corrupt or stale image file; fall through and rebuild atomically.
            pass

    if cancel.is_cancelled():
        return BaseImageLoadInfo(
            cache_path=cache_path,
            error_message="",
        )

    # Cold path: decode std.mojoc + extra .mojoc archives -> composite CoreModule -> atomic MOV4BASE v1 write -> mmap.
    var t_build0 = perf_counter_ns()
    var built_path: String
    try:
        var core_mod = lower_mojoc_to_core_ir(
            std_path, lower_bodies=True, cancel=cancel
        )
        if len(extra_paths) > 0:
            var seed = build_external_symbol_seed(core_mod)
            for ei in range(len(extra_paths)):
                if cancel.is_cancelled():
                    return BaseImageLoadInfo(
                        cache_path=cache_path,
                        error_message="",
                    )
                var extra_mod = lower_mojoc_to_core_ir(
                    extra_paths[ei],
                    lower_bodies=True,
                    cancel=cancel,
                    external_seed=seed.copy(),
                )
                merge_core_module_into(core_mod, extra_mod)
        built_path = BaseImageBuilder.write_to_cache(
            core_mod,
            toolchain_ver=ver_str,
            source_sha=source_sha,
            toolchain_hash=source_sha,
            cache_dir=target_dir,
        )
    except e:
        return BaseImageLoadInfo(
            cache_path=cache_path,
            error_message=String(
                "failed to build base image cache from '",
                std_path,
                "': ",
                String(e),
            ),
        )
    var build_ms = Float64(perf_counter_ns() - t_build0) / 1_000_000.0

    var t_open1 = perf_counter_ns()
    try:
        var img = FrozenBaseImage.open(
            built_path, verify_checksum=False, advise_random=False
        )
        var open_us = UInt64((perf_counter_ns() - t_open1) // 1000)
        return BaseImageLoadInfo(
            image=Optional(img),
            cache_path=built_path,
            cache_hit=False,
            open_us=open_us,
            build_ms=build_ms,
            error_message="",
        )
    except e:
        return BaseImageLoadInfo(
            cache_path=built_path,
            build_ms=build_ms,
            error_message=String(
                "failed to mmap newly built base image '",
                built_path,
                "': ",
                String(e),
            ),
        )


# ===-----------------------------------------------------------------------===#
# Per-file checking pipeline
# ===-----------------------------------------------------------------------===#


def _resolve_include_roots(
    vfs: VfsStore, include_roots: List[String]
) -> List[String]:
    """Normalize non-empty `-I` include roots (including relative paths) via `vfs`.
    """
    var out = List[String](capacity=len(include_roots))
    for i in range(len(include_roots)):
        ref raw = include_roots[i]
        if raw.byte_length() == 0:
            continue
        out.append(vfs.normalize_path(raw))
    return out^


def _resolve_file_working_dir(vfs: VfsStore, file_path: String) -> String:
    """Return canonical directory of `file_path` for sibling import resolution.
    """
    if file_path.byte_length() == 0 or file_path.startswith("<"):
        return String("")
    var fdir = dirname(file_path)
    if fdir.byte_length() == 0:
        fdir = dirname(vfs.normalize_path(file_path))
    if fdir.byte_length() == 0:
        return String("")
    return vfs.normalize_path(fdir)


def _reset_resolver_for_file(mut ctx: ResolverContext, cancel: CancelToken):
    """Reset per-file fuel budget and stale resolve diagnostics before checking.
    """
    ctx.db.fuel.reset()
    ctx.db.diagnostics.records.clear()
    ctx.set_cancel_token(cancel)


def _append_resolver_diag(
    var d_in: Diagnostic,
    mut out: FileDiagnostics,
    file_path: String = "",
    line_idx_opt: Optional[FileLineIndex] = None,
):
    """Normalize span line/col and replace `unresolved-import` with `E_UNRESOLVED_IMPORT`.
    """
    var d = d_in^
    if (
        line_idx_opt
        and d.span.file_path == file_path
        and d.span.line <= UInt32(1)
        and d.span.col <= UInt32(1)
        and d.span.start_byte > UInt32(0)
    ):
        var lc = line_idx_opt.value().line_col(d.span.start_byte)
        d.span.line = lc[0]
        d.span.col = lc[1]
    if d.code == "E_UNRESOLVED_IMPORT":
        var replaced = False
        for ei in range(len(out.diags.records)):
            ref prev = out.diags.records[ei]
            if (
                prev.code == "unresolved-import"
                and prev.span.file_path == d.span.file_path
                and prev.span.start_byte == d.span.start_byte
            ):
                out.diags.records[ei] = d.copy()
                replaced = True
                break
        if replaced:
            return
    _ = out.diags.emit(d^)


def _drain_resolver_diags(
    mut ctx: ResolverContext,
    mut out: FileDiagnostics,
    file_path: String = "",
    line_idx_opt: Optional[FileLineIndex] = None,
):
    """Copy diagnostics emitted for the current file and clear the resolver buffer.
    """
    for di in range(len(ctx.db.diagnostics.records)):
        _append_resolver_diag(
            ctx.db.diagnostics.records[di].copy(), out, file_path, line_idx_opt
        )
    ctx.db.diagnostics.records.clear()


def _is_under_root(path: String, root: String) -> Bool:
    if root.byte_length() == 0:
        return False
    if root == "/":
        return path.startswith("/")
    if path == root:
        return True
    if not path.startswith(root):
        return False
    var rlen = root.byte_length()
    return path.byte_length() > rlen and path.as_bytes()[rlen] == UInt8(
        ord("/")
    )


def _is_under_any_root(path: String, resolved_roots: List[String]) -> Bool:
    for i in range(len(resolved_roots)):
        if _is_under_root(path, resolved_roots[i]):
            return True
    return False


def _first_dotted_segment(dotted: String) -> String:
    var dot = dotted.find(".")
    if case .some(idx) = dot:
        return String(dotted[byte=:idx])
    return dotted.copy()


def _has_sibling_import_conflict(
    vfs: VfsStore,
    file_path: String,
    fdir: String,
    resolved_roots: List[String],
    imports: List[ParsedImport],
) -> Bool:
    """Return True if a file relies on directory-local `working_dir` resolution.

    Standalone files outside all `-I` roots, and files under an `-I` root that
    have a non-relative import matching a sibling file/dir in `fdir`, are checked
    with an isolated per-file `ResolverContext` so sibling names never collide
    across directories in a reused worker cache.
    """
    if fdir.byte_length() == 0:
        return False
    if not _is_under_any_root(fdir, resolved_roots):
        return True
    for i in range(len(resolved_roots)):
        if fdir == resolved_roots[i]:
            return False
    if len(imports) == 0:
        return False
    var prefix = fdir if fdir == "/" else String(fdir, "/")
    for i in range(len(imports)):
        ref imp = imports[i]
        if imp.module_path.relative_level > 0:
            continue
        var mod_name = imp.module_path.to_dotted_string()
        if mod_name.byte_length() == 0:
            continue
        var seg = _first_dotted_segment(mod_name)
        if seg.byte_length() == 0:
            continue
        if (
            vfs.exists(String(prefix, seg, ".mojo"))
            or vfs.exists(String(prefix, seg, ".🔥"))
            or vfs.is_dir(String(prefix, seg))
        ):
            return True
    return False


def _cmp_ascii_str(a: String, b: String) -> Int:
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    var na = len(ab)
    var nb = len(bb)
    var lim = na if na < nb else nb
    for i in range(lim):
        if ab[i] < bb[i]:
            return -1
        if ab[i] > bb[i]:
            return 1
    if na < nb:
        return -1
    if na > nb:
        return 1
    return 0


def _sort_indices_by_path(paths: List[String]) -> List[Int]:
    var n = len(paths)
    var order = List[Int](capacity=n)
    for i in range(n):
        order.append(i)
    if n <= 1:
        return order^
    var stack_lo = List[Int]()
    var stack_hi = List[Int]()
    stack_lo.append(0)
    stack_hi.append(n - 1)
    while len(stack_lo) > 0:
        var lo = stack_lo.pop()
        var hi = stack_hi.pop()
        if hi - lo <= 16:
            for i in range(lo + 1, hi + 1):
                var key = order[i]
                var j = i - 1
                while (
                    j >= lo and _cmp_ascii_str(paths[order[j]], paths[key]) > 0
                ):
                    order[j + 1] = order[j]
                    j -= 1
                order[j + 1] = key
            continue
        var mid = lo + (hi - lo) // 2
        var pivot = order[mid]
        var i = lo
        var j = hi
        while i <= j:
            while _cmp_ascii_str(paths[order[i]], paths[pivot]) < 0:
                i += 1
            while _cmp_ascii_str(paths[order[j]], paths[pivot]) > 0:
                j -= 1
            if i <= j:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp
                i += 1
                j -= 1
        if lo < j:
            stack_lo.append(lo)
            stack_hi.append(j)
        if i < hi:
            stack_lo.append(i)
            stack_hi.append(hi)
    return order^


def _pos_size_comes_before(
    pos_a: Int,
    pos_b: Int,
    sorted_indices: List[Int],
    file_texts: List[String],
) -> Bool:
    var len_a = file_texts[sorted_indices[pos_a]].byte_length()
    var len_b = file_texts[sorted_indices[pos_b]].byte_length()
    if len_a != len_b:
        return len_a > len_b
    return pos_a < pos_b


def _sort_positions_desc_by_bytes(
    sorted_indices: List[Int],
    file_texts: List[String],
) -> List[Int]:
    """Sort positions `[0, n)` into `sorted_indices` by descending byte length.
    """
    var n = len(sorted_indices)
    var order = List[Int](capacity=n)
    for i in range(n):
        order.append(i)
    if n <= 1:
        return order^
    var stack_lo = List[Int]()
    var stack_hi = List[Int]()
    stack_lo.append(0)
    stack_hi.append(n - 1)
    while len(stack_lo) > 0:
        var lo = stack_lo.pop()
        var hi = stack_hi.pop()
        if hi - lo <= 16:
            for i in range(lo + 1, hi + 1):
                var key = order[i]
                var j = i - 1
                while j >= lo and _pos_size_comes_before(
                    key, order[j], sorted_indices, file_texts
                ):
                    order[j + 1] = order[j]
                    j -= 1
                order[j + 1] = key
            continue
        var mid = lo + (hi - lo) // 2
        var pivot = order[mid]
        var i = lo
        var j = hi
        while i <= j:
            while _pos_size_comes_before(
                order[i], pivot, sorted_indices, file_texts
            ):
                i += 1
            while _pos_size_comes_before(
                pivot, order[j], sorted_indices, file_texts
            ):
                j -= 1
            if i <= j:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp
                i += 1
                j -= 1
        if lo < j:
            stack_lo.append(lo)
            stack_hi.append(j)
        if i < hi:
            stack_lo.append(i)
            stack_hi.append(hi)
    return order^


def _build_lpt_chunked_tasks(
    sorted_indices: List[Int],
    file_texts: List[String],
    eff_threads: Int,
) -> Tuple[List[Int], List[Int], List[Int]]:
    """Build LPT single-file heavy tasks followed by path-contiguous chunks of 4.

    Returns `(task_order, task_starts, task_ends)` where each task `t` covers
    `task_order[task_starts[t]:task_ends[t]]`.
    """
    var n = len(sorted_indices)
    var task_order = List[Int](capacity=n)
    var task_starts = List[Int]()
    var task_ends = List[Int]()
    if n == 0:
        return (task_order^, task_starts^, task_ends^)

    var heavy_count = eff_threads * _LPT_HEAVY_PER_THREAD
    if heavy_count < 0:
        heavy_count = 0
    if heavy_count > n:
        heavy_count = n

    var by_size_pos = _sort_positions_desc_by_bytes(sorted_indices, file_texts)
    var is_heavy = List[Bool](length=n, fill=False)

    for h in range(heavy_count):
        var pos_si = by_size_pos[h]
        is_heavy[pos_si] = True
        var s = len(task_order)
        task_order.append(sorted_indices[pos_si])
        task_starts.append(s)
        task_ends.append(s + 1)

    for si in range(n):
        if not is_heavy[si]:
            task_order.append(sorted_indices[si])

    var c_start = heavy_count
    while c_start < n:
        var c_end = c_start + _WORK_CHUNK_SIZE
        if c_end > n:
            c_end = n
        task_starts.append(c_start)
        task_ends.append(c_end)
        c_start = c_end

    return (task_order^, task_starts^, task_ends^)


def _tree_has_expr_too_deep(tree: GreenTree) -> Bool:
    ref syntax_diags = tree.diagnostics[]
    for i in range(len(syntax_diags)):
        if syntax_diags[i].code == "E_EXPR_TOO_DEEP":
            return True
    return False


def _emit_syntax_diags(
    tree: GreenTree,
    line_idx: FileLineIndex,
    file_path: String,
    effective_max_depth: Int,
    mut out: FileDiagnostics,
) -> Bool:
    var has_expr_too_deep = False
    ref syntax_diags = tree.diagnostics[]
    for i in range(len(syntax_diags)):
        ref sd = syntax_diags[i]
        # `SyntaxDiagnostic.line/col` may be 0-based and chunk-relative; always
        # derive 1-based `(line, col)` from the authoritative byte offset.
        var lc = line_idx.line_col(sd.start_byte)
        var line = lc[0]
        var col = lc[1]
        var span = TextSpan(file_path, sd.start_byte, sd.end_byte, line, col)
        var notes = List[DiagNote]()
        if sd.code == "E_EXPR_TOO_DEEP":
            has_expr_too_deep = True
            notes.append(
                DiagNote(
                    String(
                        "the nesting limit is ",
                        effective_max_depth,
                        "; raise it with --max-expr-nesting-depth",
                    ),
                    span,
                )
            )
        _ = out.diags.emit_error(sd.code, sd.message, span, notes)
    return has_expr_too_deep


def _check_imports_with_context(
    mut ctx: ResolverContext,
    imports: List[ParsedImport],
    file_path: String,
    line_idx: FileLineIndex,
    cancel: CancelToken,
    mut out: FileDiagnostics,
):
    for ii in range(len(imports)):
        if (ii & 15) == 0 and cancel.is_cancelled():
            out.cancelled = True
            break
        ref imp = imports[ii]
        if imp.module_path.relative_level > 0:
            continue
        var mod_name = imp.module_path.to_dotted_string()
        if mod_name.byte_length() == 0:
            continue
        out.imports_checked += 1
        var _amb_msg = diagnose_module_lookup(
            ctx.state.vfs,
            mod_name,
            ctx.state.include_roots,
            ctx.state.working_dir,
            ctx.state.disable_prebuilt,
        )
        if _amb_msg.byte_length() > 0:
            var lc_a = line_idx.line_col(imp.byte_offset)
            _ = out.diags.emit_error(
                String("unresolved-import"),
                _amb_msg,
                TextSpan(
                    file_path,
                    imp.byte_offset,
                    imp.byte_offset,
                    lc_a[0],
                    lc_a[1],
                ),
            )
            continue
        var scope_res = module_scope(ctx, mod_name)
        if scope_res.is_known():
            var lc_m = line_idx.line_col(imp.byte_offset)
            ctx.record_and_check_import_mount(
                mod_name, file_path, imp.byte_offset, lc_m[0], lc_m[1]
            )
        if scope_res.is_indeterminate():
            if scope_res.reason == IndeterminateReason.CANCELLED:
                out.cancelled = True
                break
            elif scope_res.reason == IndeterminateReason.UNRESOLVED_IMPORT:
                var lc = line_idx.line_col(imp.byte_offset)
                var missing_seg = ctx.state.first_missing_module_segment(
                    mod_name
                )
                _ = out.diags.emit_error(
                    String("unresolved-import"),
                    String("unable to locate module '", missing_seg, "'"),
                    TextSpan(
                        file_path,
                        imp.byte_offset,
                        imp.byte_offset,
                        lc[0],
                        lc[1],
                    ),
                )
        elif scope_res.is_failed():
            var lc = line_idx.line_col(imp.byte_offset)
            _ = out.diags.emit_error(
                String("unresolved-import"),
                String("failed to resolve module '", mod_name, "'"),
                TextSpan(
                    file_path,
                    imp.byte_offset,
                    imp.byte_offset,
                    lc[0],
                    lc[1],
                ),
            )


def _validate_signatures_from_item_tree(
    tree: GreenTree,
    item_tree: ItemTree,
    local_interner: StringInterner,
    cancel: CancelToken,
    mut out: FileDiagnostics,
):
    _ = tree
    _ = local_interner
    for idx in range(len(item_tree.items)):
        if (idx & 31) == 0 and cancel.is_cancelled():
            out.cancelled = True
            break
        ref entry = item_tree.items[idx]
        if (
            entry.kind == ItemKind.FUNC
            or entry.kind == ItemKind.STRUCT
            or entry.kind == ItemKind.TRAIT
            or entry.kind == ItemKind.ENUM
            or entry.kind == ItemKind.UNION
            or entry.kind == ItemKind.ALIAS
        ):
            out.sigs_validated += 1


def _run_bodies_and_lifetimes(
    mut ctx: ResolverContext,
    mut tables: FileSemaTables,
    mut sig_cache: SigMemoCache,
    tree: GreenTree,
    line_idx: FileLineIndex,
    file_path: String,
    config: CheckerConfig,
    cancel: CancelToken,
    body_opts: CheckBodyOptions,
    mut out: FileDiagnostics,
    min_byte: UInt32 = UInt32(0),
    max_byte: UInt32 = UInt32.max,
    only_child_indices: Optional[List[Int]] = None,
    only_method_indices: Optional[Dict[Int, Set[Int]]] = None,
):
    """Run Pass-2 body checking with `tables` + `sig_cache` and lifetimes on returned bodies.
    """
    var body_res = check_file_bodies_with_tables(
        ctx,
        tables,
        sig_cache,
        tree,
        line_idx,
        cancel,
        body_opts,
        min_byte=min_byte,
        max_byte=max_byte,
        only_child_indices=only_child_indices,
        only_method_indices=only_method_indices,
    )
    if cancel.is_cancelled():
        out.cancelled = True
        return

    ref bodies = body_res[0]
    ref body_diags = body_res[1]
    # Collect spans of empty matches so `check_match_exhaustiveness` emits the
    # single verbatim upstream `E_EMPTY_MATCH` without duplicating `check_body`'s.
    var empty_match_starts = List[UInt32]()
    for bdi in range(len(bodies)):
        ref b_m = bodies[bdi]
        for mi in range(len(b_m.match_infos)):
            if len(b_m.match_infos[mi].cases) == 0:
                empty_match_starts.append(b_m.match_infos[mi].abs_start)
    for bi in range(len(body_diags)):
        ref bd = body_diags[bi]
        var skip_dup_empty = False
        if bd.code == "E_EMPTY_MATCH":
            for emi in range(len(empty_match_starts)):
                if bd.span.start_byte == empty_match_starts[emi]:
                    skip_dup_empty = True
                    break
        if not skip_dup_empty:
            _ = out.diags.emit(bd.copy())

    # Run Wave 7 lifetimes, init/deinit, linear, and match-exhaustiveness checks
    # directly on each returned body's CoreIR using zero-copy base origin views.
    # Note: `BodyOriginArena(base_origins)` forks `TIER_BASE` from
    # `FrozenBaseImage.as_origin_table_view()` (NOT `body.ir.origins`,
    # whose `TIER_BODY_LOCAL` refs would miss in `base_origins` and
    # cause `exclusivity.mojo` to skip checks on `table.get() == None`).
    var base_origins: OriginTable
    if case .some(ref bimg) = ctx.state.base_image:
        base_origins = bimg.as_origin_table_view()
    else:
        base_origins = OriginTable()
        base_origins.freeze_base()
    var life_opts = LifetimeOptions(
        strict_origins=config.strict_origins,
        strict_generic_exclusivity=config.strict_generic_exclusivity,
    )
    var opt_line_idx = Optional(line_idx.copy())
    for bidx in range(len(bodies)):
        if cancel.is_cancelled():
            out.cancelled = True
            break
        ref body = bodies[bidx]
        var var_metas = _convert_body_var_metas(
            body.var_metas, body.anchor_offset, file_path, line_idx
        )
        var match_results = List[MatchExhaustivenessResult]()
        for mi in range(len(body.match_infos)):
            ref minfo = body.match_infos[mi]
            if minfo.is_indeterminate and len(minfo.cases) > 0:
                continue
            var space = _convert_body_pattern_space(minfo)
            var cases = List[MatchCaseInput](capacity=len(minfo.cases))
            for ci in range(len(minfo.cases)):
                ref mc = minfo.cases[ci]
                var c_lc = line_idx.line_col(mc.abs_start)
                cases.append(
                    MatchCaseInput.from_text(
                        mc.pattern_text,
                        has_guard=mc.has_guard,
                        span=TextSpan(
                            file_path,
                            mc.abs_start,
                            mc.abs_end,
                            c_lc[0],
                            c_lc[1],
                        ),
                        case_indent=mc.case_indent,
                        body_indent=mc.body_indent,
                        is_same_line_body=mc.is_same_line_body,
                    )
                )
            var m_lc = line_idx.line_col(minfo.abs_start)
            var m_span = TextSpan(
                file_path,
                minfo.abs_start,
                minfo.abs_end,
                m_lc[0],
                m_lc[1],
            )
            match_results.append(
                check_match_exhaustiveness(
                    space,
                    cases,
                    match_span=m_span,
                    match_indent=minfo.match_indent,
                    emit_diagnostics=True,
                )
            )
        var fn_contract = AccessContract()
        if body.access_contract_text.byte_length() > 0:
            var a_lc = line_idx.line_col(body.anchor_offset)
            fn_contract = parse_accesses_contract(
                body.access_contract_text,
                TextSpan(
                    file_path,
                    body.anchor_offset,
                    body.anchor_offset,
                    a_lc[0],
                    a_lc[1],
                ),
            )
            if len(body.param_origin_refs) > 0:
                resolve_contract_origins(fn_contract, body.param_origin_refs)
        var callee_contracts = Dict[String, AccessContract]()
        if (
            len(body.callee_contracts_text) > 0
            or len(body.callee_nested_origin_access) > 0
        ):
            var cc_lc = line_idx.line_col(body.anchor_offset)
            var cc_span = TextSpan(
                file_path,
                body.anchor_offset,
                body.anchor_offset,
                cc_lc[0],
                cc_lc[1],
            )
            for kv in body.callee_contracts_text.items():
                var parsed_cc = parse_accesses_contract(kv.value, cc_span)
                if case .some(nc) = body.callee_nested_origin_access.find(
                    kv.key
                ):
                    if nc == UInt8(2):
                        parsed_cc.nested_read_none = True
                        parsed_cc.nested_read_only = True
                    elif nc == UInt8(1):
                        parsed_cc.nested_read_only = True
                callee_contracts[kv.key] = parsed_cc^
            for kv in body.callee_nested_origin_access.items():
                if kv.key in callee_contracts:
                    continue
                var cc_only = AccessContract(
                    has_contract=False, clause_span=cc_span
                )
                if kv.value == UInt8(2):
                    cc_only.nested_read_none = True
                    cc_only.nested_read_only = True
                elif kv.value == UInt8(1):
                    cc_only.nested_read_only = True
                callee_contracts[kv.key] = cc_only^
        var life_res = check_body_lifetimes(
            body,
            base_origins,
            life_opts,
            cancel,
            var_metas,
            match_results,
            opt_line_idx,
            fn_contract,
            callee_contracts,
        )
        if life_res.is_indeterminate():
            if life_res.reason == IndeterminateReason.CANCELLED:
                out.cancelled = True
                break
            # Still emit non-indeterminate match diagnostics (e.g. E_EMPTY_MATCH
            # whose check_body copy was deduplicated above) when a body had 0 ops.
            for mi in range(len(match_results)):
                ref mres = match_results[mi]
                for mdi in range(len(mres.diagnostics)):
                    if not mres.diagnostics[mdi].depends_on_indeterminate:
                        _ = out.diags.emit(mres.diagnostics[mdi].copy())
            continue
        if life_res.is_known():
            ref lval = life_res.value.value()
            for ldi in range(len(lval.diagnostics)):
                _ = out.diags.emit(lval.diagnostics[ldi].copy())
            # `lval.cfg.dead_code_sites` tracks post-terminator ops rather
            # than upstream `dead_code_warning.mojo`'s constant-condition /
            # unreachable-match warnings; leave unemitted to avoid corpus FPs.


def _check_parsed_file_with_context(
    mut ctx: ResolverContext,
    mut sig_cache: SigMemoCache,
    file_id: FileId,
    file_path: String,
    source_text: String,
    tree: GreenTree,
    line_idx: FileLineIndex,
    item_tree: ItemTree,
    local_interner: StringInterner,
    imports: List[ParsedImport],
    revision: UInt64,
    config: CheckerConfig,
    cancel: CancelToken,
    t0_ns: Int,
    use_file_working_dir: Bool = True,
) -> FileDiagnostics:
    """Resolve imports, validate signatures, check bodies & lifetimes from a parsed CST.
    """
    var out = FileDiagnostics(file_id, file_path, revision)
    if cancel.is_cancelled():
        out.cancelled = True
        out.elapsed_ns = UInt64(perf_counter_ns() - t0_ns)
        return out^

    _reset_resolver_for_file(ctx, cancel)
    _check_duplicate_defines(config.defines, file_path, out)

    var effective_max_depth = (
        config.max_expr_nesting_depth if config.max_expr_nesting_depth
        > 0 else DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var has_expr_too_deep = _emit_syntax_diags(
        tree, line_idx, file_path, effective_max_depth, out
    )

    if cancel.is_cancelled():
        out.cancelled = True
        _drain_resolver_diags(ctx, out, file_path, Optional(line_idx.copy()))
        out.refresh_counts()
        if len(out.diags.records) > 0:
            out.source_text = source_text.copy()
        out.elapsed_ns = UInt64(perf_counter_ns() - t0_ns)
        return out^

    out.item_count = len(item_tree.items)

    # Set canonical sibling directory before top-level import checks when using
    # a per-file/isolated context so sibling modules resolve consistently.
    var prev_wd = ctx.state.working_dir
    var changed_wd = False
    if use_file_working_dir and prev_wd.byte_length() == 0:
        var fdir = _resolve_file_working_dir(ctx.state.vfs, file_path)
        if fdir.byte_length() > 0:
            ctx.set_working_dir(fdir)
            changed_wd = True

    _check_imports_with_context(ctx, imports, file_path, line_idx, cancel, out)

    if not out.cancelled:
        _validate_signatures_from_item_tree(
            tree, item_tree, local_interner, cancel, out
        )

    # Bidirectional body checking & CoreIR emission via `mo_v4.sema_expr`.
    # Skip body checking if `parse_source` hit `max_expr_nesting_depth` so
    # recursive expression checking cannot overflow the stack.
    if not out.cancelled and not has_expr_too_deep:
        var interp_cfg = config.to_interp_config(cancel)
        var lint_cfg = config.to_lint_config()
        var body_opts = CheckBodyOptions(
            enable_lints=lint_cfg.enable_lints,
            file_path=file_path,
            lint_config=lint_cfg,
            max_expr_nesting_depth=effective_max_depth,
            interp_config=interp_cfg,
        )
        var tables = prepare_file_sema_tables(
            ctx, file_id, tree, line_idx, cancel, body_opts, sig_cache
        )
        if cancel.is_cancelled():
            out.cancelled = True
        else:
            _run_bodies_and_lifetimes(
                ctx,
                tables,
                sig_cache,
                tree,
                line_idx,
                file_path,
                config,
                cancel,
                body_opts,
                out,
            )

    if changed_wd:
        ctx.set_working_dir(prev_wd)

    # Propagate and clear any diagnostics recorded by `query_db` / `resolve`
    # so subsequent files or edits never inherit stale diagnostics.
    _drain_resolver_diags(ctx, out, file_path, Optional(line_idx.copy()))

    _ = config.strict_target_asserts

    out.refresh_counts()
    if len(out.diags.records) > 0:
        out.source_text = source_text.copy()
    out.elapsed_ns = UInt64(perf_counter_ns() - t0_ns)
    return out^


def _check_file_with_context(
    mut ctx: ResolverContext,
    mut sig_cache: SigMemoCache,
    file_id: FileId,
    file_path: String,
    source_text: String,
    revision: UInt64,
    config: CheckerConfig,
    cancel: CancelToken,
    use_file_working_dir: Bool = True,
) -> FileDiagnostics:
    """Parse CST/ItemTree once and run full semantic/lifetime checking."""
    var t0 = perf_counter_ns()
    if cancel.is_cancelled():
        var cancelled = FileDiagnostics(file_id, file_path, revision)
        cancelled.cancelled = True
        cancelled.elapsed_ns = UInt64(perf_counter_ns() - t0)
        return cancelled^

    var effective_max_depth = (
        config.max_expr_nesting_depth if config.max_expr_nesting_depth
        > 0 else DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var line_idx = FileLineIndex(source_text)
    var tree = parse_source(source_text, PARSE_FULL, effective_max_depth)
    var local_interner = StringInterner()
    var item_tree = extract_item_tree_from_tree(file_id, tree, local_interner)
    var imports = parse_imports_from_cst(tree.arena[], tree.root)
    return _check_parsed_file_with_context(
        ctx,
        sig_cache,
        file_id,
        file_path,
        source_text,
        tree,
        line_idx,
        item_tree,
        local_interner,
        imports,
        revision,
        config,
        cancel,
        t0,
        use_file_working_dir=use_file_working_dir,
    )


def _check_batch_file_with_worker(
    mut worker_ctx: ResolverContext,
    mut worker_sig_cache: SigMemoCache,
    idx: Int,
    paths: List[String],
    file_texts: List[String],
    results_ptr: MutPointer[FileDiagnostics, MutUnsafeUntrackedOrigin],
    base_image: Optional[FrozenBaseImage],
    resolved_roots: List[String],
    config: CheckerConfig,
    cancel: CancelToken,
    effective_max_depth: Int,
) -> Bool:
    """Check one batch file, isolating sibling-import conflicts. Returns True if worker cache hit cap.
    """
    var t0 = perf_counter_ns()
    ref file_path = paths[idx]
    ref source_text = file_texts[idx]
    var line_idx = FileLineIndex(source_text)
    var tree = parse_source(source_text, PARSE_FULL, effective_max_depth)
    var imports = parse_imports_from_cst(tree.arena[], tree.root)
    var fdir = _resolve_file_working_dir(worker_ctx.state.vfs, file_path)
    if _has_sibling_import_conflict(
        worker_ctx.state.vfs,
        file_path,
        fdir,
        resolved_roots,
        imports,
    ):
        var iso_ctx = ResolverContext(
            VfsStore(OsFileSystem()),
            base_image,
            resolved_roots.copy(),
            working_dir=fdir,
            disable_prebuilt=config.disable_prebuilt_packages,
            disable_builtins=config.disable_builtins,
            cancel_token=cancel,
        )
        var iso_sig_cache = SigMemoCache()
        var iso_fid = iso_ctx.open_overlay(file_path, source_text)
        var local_interner = StringInterner()
        var item_tree = extract_item_tree_from_tree(
            iso_fid, tree, local_interner
        )
        results_ptr[unsafe_offset=idx] = _check_parsed_file_with_context(
            iso_ctx,
            iso_sig_cache,
            iso_fid,
            file_path,
            source_text,
            tree,
            line_idx,
            item_tree,
            local_interner,
            imports,
            UInt64(1),
            config,
            cancel,
            t0,
            use_file_working_dir=False,
        )
        return False

    var local_fid = worker_ctx.state.vfs.file_id_for_path(file_path)
    var local_interner = StringInterner()
    var item_tree = extract_item_tree_from_tree(local_fid, tree, local_interner)
    results_ptr[unsafe_offset=idx] = _check_parsed_file_with_context(
        worker_ctx,
        worker_sig_cache,
        local_fid,
        file_path,
        source_text,
        tree,
        line_idx,
        item_tree,
        local_interner,
        imports,
        UInt64(1),
        config,
        cancel,
        t0,
        use_file_working_dir=False,
    )
    return (
        len(worker_ctx.state._green_trees) > _MAX_WORKER_CACHED_GREEN_TREES
        or len(worker_ctx.db.memos) > _MAX_WORKER_CACHED_MEMOS
    )


def _run_batch_bucket(
    bucket: List[Int],
    paths: List[String],
    file_texts: List[String],
    read_ok: List[Bool],
    results_ptr: MutPointer[FileDiagnostics, MutUnsafeUntrackedOrigin],
    base_image: Optional[FrozenBaseImage],
    resolved_roots: List[String],
    config: CheckerConfig,
    cancel: CancelToken,
    mut sig_cache: SigMemoCache,
):
    """Check one path-sorted sequence reusing a bounded worker `ResolverContext` + `sig_cache`.
    """
    var effective_max_depth = (
        config.max_expr_nesting_depth if config.max_expr_nesting_depth
        > 0 else DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var pos = 0
    var blen = len(bucket)
    while pos < blen:
        if cancel.is_cancelled():
            break
        sig_cache.clear()
        var worker_ctx = ResolverContext(
            VfsStore(OsFileSystem()),
            base_image,
            resolved_roots.copy(),
            working_dir="",
            disable_prebuilt=config.disable_prebuilt_packages,
            disable_builtins=config.disable_builtins,
            cancel_token=cancel,
        )
        while pos < blen:
            if cancel.is_cancelled():
                break
            var idx = bucket[pos]
            pos += 1
            if not read_ok[idx]:
                continue
            if _check_batch_file_with_worker(
                worker_ctx,
                sig_cache,
                idx,
                paths,
                file_texts,
                results_ptr,
                base_image,
                resolved_roots,
                config,
                cancel,
                effective_max_depth,
            ):
                break
    sig_cache.clear()


def _run_batch_work_stealing(
    cursor_ptr: MutPointer[Atomic[Int64], MutUnsafeUntrackedOrigin],
    task_order: List[Int],
    task_starts: List[Int],
    task_ends: List[Int],
    paths: List[String],
    file_texts: List[String],
    read_ok: List[Bool],
    results_ptr: MutPointer[FileDiagnostics, MutUnsafeUntrackedOrigin],
    base_image: Optional[FrozenBaseImage],
    resolved_roots: List[String],
    config: CheckerConfig,
    cancel: CancelToken,
):
    """Long-lived worker pulling LPT + chunk-4 tasks via an atomic cursor.

    Owns one bounded `ResolverContext` and one `SigMemoCache` across claimed
    tasks, dropping the old context and clearing `SigMemoCache` via lexical
    scope whenever the cache cap is exceeded.
    """
    var effective_max_depth = (
        config.max_expr_nesting_depth if config.max_expr_nesting_depth
        > 0 else DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var num_tasks = len(task_starts)
    var worker_sig_cache = SigMemoCache()
    var done = False
    var pending_tp = 0
    var pending_te = 0
    while not done:
        if cancel.is_cancelled():
            break
        worker_sig_cache.clear()
        var worker_ctx = ResolverContext(
            VfsStore(OsFileSystem()),
            base_image,
            resolved_roots.copy(),
            working_dir="",
            disable_prebuilt=config.disable_prebuilt_packages,
            disable_builtins=config.disable_builtins,
            cancel_token=cancel,
        )
        var reset_ctx = False
        while not reset_ctx:
            if cancel.is_cancelled():
                done = True
                break
            var ts = pending_tp
            var te = pending_te
            if ts >= te:
                var tidx = Int(
                    cursor_ptr[].fetch_add[ordering=Ordering.acquire_release](
                        Int64(1)
                    )
                )
                if tidx >= num_tasks:
                    done = True
                    break
                ts = task_starts[tidx]
                te = task_ends[tidx]
            else:
                pending_tp = 0
                pending_te = 0
            for tp in range(ts, te):
                if cancel.is_cancelled():
                    done = True
                    break
                var idx = task_order[tp]
                if not read_ok[idx]:
                    continue
                if _check_batch_file_with_worker(
                    worker_ctx,
                    worker_sig_cache,
                    idx,
                    paths,
                    file_texts,
                    results_ptr,
                    base_image,
                    resolved_roots,
                    config,
                    cancel,
                    effective_max_depth,
                ):
                    pending_tp = tp + 1
                    pending_te = te
                    reset_ctx = True
                    break
    worker_sig_cache.clear()


# ===-----------------------------------------------------------------------===#
# Adapters: `mo_v4.sema_expr` plain metadata -> `mo_v4.lifetimes`
# ===-----------------------------------------------------------------------===#


def _convert_body_var_metas(
    src: List[BodyVarMeta],
    anchor_offset: UInt32,
    file_path: String,
    line_idx: FileLineIndex,
) -> List[VarLifeMeta]:
    var out = List[VarLifeMeta](capacity=len(src))
    for i in range(len(src)):
        ref bv = src[i]
        var fmetas = List[FieldLifeMeta](capacity=len(bv.fields))
        for fi in range(len(bv.fields)):
            ref bf = bv.fields[fi]
            fmetas.append(
                FieldLifeMeta(
                    bf.name,
                    DestroyMode(bf.destroy_mode),
                    bf.custom_else_message.copy(),
                    bf.initially_initialized,
                    bf.field_type_name,
                )
            )
        var dm_spans = List[TextSpan](capacity=len(bv.deinit_method_offsets))
        for mi in range(len(bv.deinit_method_offsets)):
            var ms = bv.deinit_method_offsets[mi]
            var mlen = bv.deinit_method_lens[mi] if mi < len(
                bv.deinit_method_lens
            ) else UInt32(0)
            var mlc = line_idx.line_col(ms)
            dm_spans.append(TextSpan(file_path, ms, ms + mlen, mlc[0], mlc[1]))
        var abs_start = anchor_offset + bv.decl_offset
        var abs_end = abs_start + bv.decl_len
        var lc = line_idx.line_col(abs_start)
        var dspan = TextSpan(file_path, abs_start, abs_end, lc[0], lc[1])
        out.append(
            VarLifeMeta(
                name=bv.name,
                decl_id=bv.decl_id,
                type_name=bv.type_name,
                destroy_mode=DestroyMode(bv.destroy_mode),
                custom_else_message=bv.custom_else_message.copy(),
                deinit_methods=bv.deinit_methods.copy(),
                fields=fmetas,
                initially_initialized=bv.initially_initialized,
                is_linear_obligation=bv.is_linear_obligation,
                is_indeterminate=bv.is_indeterminate,
                decl_span=dspan,
                deinit_method_has_args=bv.deinit_method_has_args.copy(),
                deinit_method_spans=dm_spans,
                is_conditional_deinitable=bv.is_conditional_deinitable,
                is_trait_bound=bv.is_trait_bound,
                is_unnamed_target=bv.is_unnamed_target,
            )
        )
    return out^


def _convert_body_pattern_space(info: BodyMatchInfo) -> PatternSpace:
    if (
        len(info.space_nodes) == 0
        or info.space_root < 0
        or info.space_root >= len(info.space_nodes)
    ):
        return PatternSpace.open_space(info.subject_type_name)
    var nodes = List[PatternSpaceNode](capacity=len(info.space_nodes))
    for i in range(len(info.space_nodes)):
        ref sn = info.space_nodes[i]
        var n = PatternSpaceNode(
            PatternSpaceKind(sn.kind), sn.type_name, sn.is_exhaustive
        )
        n.case_names = sn.case_names.copy()
        n.payload_arities = sn.payload_arities.copy()
        n.field_names = sn.field_names.copy()
        n.children = sn.children.copy()
        nodes.append(n^)
    return PatternSpace(info.space_root, nodes^)


# ===-----------------------------------------------------------------------===#
# Human diagnostic rendering with source snippets and carets
# ===-----------------------------------------------------------------------===#


def _repeat_ascii(ch: StaticString, count: Int) -> String:
    var out = String()
    for _ in range(count):
        out.write(ch)
    return out^


def _make_caret_prefix(line_str: String, col0: Int) -> String:
    var out = String()
    var bytes = line_str.as_bytes()
    var lim = min(col0, len(bytes))
    for i in range(lim):
        if bytes[i] == UInt8(ord("\t")):
            out.write("\t")
        else:
            out.write(" ")
    return out^


def _write_human_snippet(
    mut out: String,
    source_text: String,
    line_idx: FileLineIndex,
    start_byte: UInt32,
    end_byte: UInt32,
    line: UInt32,
    col: UInt32,
):
    var line_str = line_idx.line_text(source_text, Int(line))
    if line_str.byte_length() == 0:
        return
    var ln_str = String(line)
    var gutter_pad = _repeat_ascii(" ", ln_str.byte_length())
    out.write(" ", ln_str, " | ", line_str, "\n")

    var col0 = Int(col) - 1
    if col0 < 0:
        col0 = 0
    var line_len = line_str.byte_length()
    if col0 > line_len:
        col0 = line_len
    var span_len = 1
    if end_byte > start_byte:
        var diff = Int(end_byte - start_byte)
        if diff > 1:
            span_len = diff
    var max_len = line_len - col0
    if max_len < 1:
        max_len = 1
    if span_len > max_len:
        span_len = max_len
    if span_len > 120:
        span_len = 120

    var prefix = _make_caret_prefix(line_str, col0)
    out.write(" ", gutter_pad, " | ", prefix, "^")
    if span_len > 1:
        out.write(_repeat_ascii("~", span_len - 1))
    out.write("\n")


def render_human_summary(
    summary: CheckSummary, max_notes_per_diagnostic: Int = 10
) -> String:
    """Render deterministic human-readable diagnostics with snippets, carets, and summary line.
    """
    var out = String()
    var line_cache = Dict[String, FileLineIndex]()
    var indices = summary.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref rec = summary.diags.records[indices[i]]
        var file_out = (
            rec.span.file_path if rec.span.file_path.byte_length()
            > 0 else String("<unknown>")
        )
        out.write(
            file_out,
            ":",
            rec.span.line,
            ":",
            rec.span.col,
            ": ",
            rec.severity.as_str(),
            " [",
            rec.code,
            "]: ",
            rec.message,
        )
        if case .some(ref custom_msg) = rec.custom_else_message:
            if custom_msg.byte_length() > 0 and custom_msg not in rec.message:
                out.write(" (else: ", custom_msg, ")")
        out.write("\n")
        if case .some(ref src_text) = summary.file_sources.find(file_out):
            if file_out not in line_cache:
                line_cache[file_out] = FileLineIndex(src_text)
            if case .some(ref lidx) = line_cache.find(file_out):
                _write_human_snippet(
                    out,
                    src_text,
                    lidx,
                    rec.span.start_byte,
                    rec.span.end_byte,
                    rec.span.line,
                    rec.span.col,
                )
        var total_notes = len(rec.notes)
        var shown_notes = total_notes
        if (
            max_notes_per_diagnostic >= 0
            and total_notes > max_notes_per_diagnostic
        ):
            shown_notes = max_notes_per_diagnostic
        for n_idx in range(shown_notes):
            ref note = rec.notes[n_idx]
            var nfile = (
                note.span.file_path if note.span.file_path.byte_length()
                > 0 else String("<unknown>")
            )
            out.write(
                "  note: ",
                nfile,
                ":",
                note.span.line,
                ":",
                note.span.col,
                ": ",
                note.message,
                "\n",
            )
        if shown_notes < total_notes:
            var omitted = total_notes - shown_notes
            out.write(
                "  note: ",
                file_out,
                ":",
                rec.span.line,
                ":",
                rec.span.col,
                ": ",
                omitted,
                " more notes omitted\n",
            )
    out.write(
        "Checked ",
        summary.files_checked,
        " target(s): ",
        summary.errors,
        " error(s), ",
        summary.warnings,
        " warning(s)",
    )
    return out^


# ===-----------------------------------------------------------------------===#
# `CheckerEngine`
# ===-----------------------------------------------------------------------===#


def _pin_alive[T: AnyType](ref x: T):
    """Extend `x`'s lexical lifetime past `unsafe_origin_cast` worker spawns."""
    from std.sys import inlined_assembly

    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=x))


struct CheckerEngine(Deinitable, not Movable):
    """Reusable checking engine owning mmap `FrozenBaseImage`, `ResolverContext`, and `SigMemoCache`.
    """

    var config: CheckerConfig
    var interp_config: InterpConfig
    var base_image_info: BaseImageLoadInfo
    var resolver: ResolverContext
    var sig_cache: SigMemoCache
    var diags: DiagnosticEngine
    var _uses_os_vfs: Bool
    var _resolved_roots: List[String]
    var _pass1_resolve_diags: Dict[FileId, List[Diagnostic]]

    def __init__(out self, var config: CheckerConfig):
        var os_vfs = VfsStore(OsFileSystem())
        var roots = _resolve_include_roots(os_vfs, config.include_roots)
        var info = load_or_build_base_image(
            cache_dir=config.effective_cache_dir(),
            disable_prebuilt=config.disable_prebuilt_packages,
            ignore_incompatible=config.ignore_incompatible_precompiled_file_errors,
            expected_mlir_checksum=config.expected_mlir_checksum,
            include_roots=roots,
        )
        var roots_copy = roots.copy()
        var disable_pre = config.disable_prebuilt_packages
        var disable_builts = config.disable_builtins
        var img = info.image
        var interp_cfg = config.to_interp_config()
        self.config = config^
        self.interp_config = interp_cfg^
        self.base_image_info = info^
        self.resolver = ResolverContext(
            os_vfs^,
            img,
            roots^,
            working_dir="",
            disable_prebuilt=disable_pre,
            disable_builtins=disable_builts,
        )
        self.sig_cache = SigMemoCache()
        self.diags = DiagnosticEngine()
        self._uses_os_vfs = True
        self._resolved_roots = roots_copy^
        self._pass1_resolve_diags = Dict[FileId, List[Diagnostic]]()

    def __init__(
        out self,
        var config: CheckerConfig,
        var vfs: VfsStore,
        base_image: Optional[FrozenBaseImage],
    ):
        var roots = _resolve_include_roots(vfs, config.include_roots)
        var roots_copy = roots.copy()
        var disable_pre = config.disable_prebuilt_packages
        var disable_builts = config.disable_builtins
        var interp_cfg = config.to_interp_config()
        self.config = config^
        self.interp_config = interp_cfg^
        self.base_image_info = BaseImageLoadInfo(image=base_image)
        self.resolver = ResolverContext(
            vfs^,
            base_image,
            roots^,
            working_dir="",
            disable_prebuilt=disable_pre,
            disable_builtins=disable_builts,
        )
        self.sig_cache = SigMemoCache()
        self.diags = DiagnosticEngine()
        self._uses_os_vfs = False
        self._resolved_roots = roots_copy^
        self._pass1_resolve_diags = Dict[FileId, List[Diagnostic]]()

    def base_image(self) -> Optional[FrozenBaseImage]:
        return self.base_image_info.image

    def file_id_for_path(mut self, path: String) -> FileId:
        return self.resolver.state.vfs.file_id_for_path(path)

    def _resolve_memory_path(
        self, file_id: FileId, file_path: String
    ) -> String:
        if file_path.byte_length() > 0:
            return file_path.copy()
        if case .some(p) = self.resolver.state.vfs.path_for_file_id(file_id):
            return p.copy()
        return String("<memory:", file_id.raw, ">")

    def prepare_file_tables(
        mut self,
        file_id: FileId,
        file_path: String,
        source_text: String,
        tree: GreenTree,
        line_index: FileLineIndex,
        cancel: CancelToken = CancelToken.none(),
    ) -> FileSemaTables:
        """Build Pass-1 `FileSemaTables` bound to `self.resolver` and `self.sig_cache`.
        """
        var resolved_path = self._resolve_memory_path(file_id, file_path)
        _reset_resolver_for_file(self.resolver, cancel)
        _ = self.resolver.update_overlay(file_id, source_text)

        var prev_wd = self.resolver.state.working_dir
        var changed_wd = False
        if prev_wd.byte_length() == 0:
            var fdir = _resolve_file_working_dir(
                self.resolver.state.vfs, resolved_path
            )
            if fdir.byte_length() > 0:
                self.resolver.set_working_dir(fdir)
                changed_wd = True

        var effective_max_depth = (
            self.config.max_expr_nesting_depth if self.config.max_expr_nesting_depth
            > 0 else DEFAULT_MAX_EXPR_NESTING_DEPTH
        )
        var interp_cfg = self.config.to_interp_config(cancel)
        var lint_cfg = self.config.to_lint_config()
        var body_opts = CheckBodyOptions(
            enable_lints=lint_cfg.enable_lints,
            file_path=resolved_path,
            lint_config=lint_cfg,
            max_expr_nesting_depth=effective_max_depth,
            interp_config=interp_cfg,
        )
        var tables = prepare_file_sema_tables(
            self.resolver,
            file_id,
            tree,
            line_index,
            cancel,
            body_opts,
            self.sig_cache,
        )

        if changed_wd:
            self.resolver.set_working_dir(prev_wd)
        # Preserve Pass-1 resolve diagnostics (e.g. invalid relative imports)
        # keyed by `file_id` so `check_file_with_tables` replays them without
        # leaking into unrelated files checked via `self.resolver`.
        var saved_pass1 = List[Diagnostic]()
        if not cancel.is_cancelled():
            for di in range(len(self.resolver.db.diagnostics.records)):
                saved_pass1.append(
                    self.resolver.db.diagnostics.records[di].copy()
                )
        self._pass1_resolve_diags[file_id] = saved_pass1^
        self.resolver.db.diagnostics.records.clear()
        self.resolver.set_cancel_token(CancelToken.none())
        return tables^

    def check_file_with_tables(
        mut self,
        file_id: FileId,
        file_path: String,
        source_text: String,
        tree: GreenTree,
        line_index: FileLineIndex,
        item_tree: ItemTree,
        local_interner: StringInterner,
        mut tables: FileSemaTables,
        rev: UInt64,
        cancel: CancelToken = CancelToken.none(),
        min_byte: UInt32 = UInt32(0),
        max_byte: UInt32 = UInt32.max,
        only_child_indices: Optional[List[Int]] = None,
        only_method_indices: Optional[Dict[Int, Set[Int]]] = None,
    ) -> FileDiagnostics:
        """Check a file (or filtered top-level items) reusing `tables`, `self.resolver`, and `self.sig_cache`.

        Contract:
        - Full pass (`only_child_indices=None`, `only_method_indices=None`,
          `min_byte=0`, `max_byte=UInt32.max`):
          emits syntax, import, signature validation, body, lifetime/match, saved
          Pass-1 resolve diagnostics (from `prepare_file_tables`), and Pass-2
          resolver diagnostics identically to `check_parsed_file`.
        - Filtered pass (`only_child_indices`/`only_method_indices` is set or
          `min_byte > 0` or `max_byte < UInt32.max`): skips import resolution,
          signature validation, saved Pass-1 resolve diagnostics, and file-wide
          syntax diagnostics (still guards `E_EXPR_TOO_DEEP` against stack
          overflow), runs `check_file_bodies_with_tables` on matching items
          without mutating Pass-1 `tables`, runs `check_body_lifetimes` and
          match exhaustiveness ONLY on returned `TypedBody`s, and drains Pass-2
          resolver diags.
        """
        var t0 = perf_counter_ns()
        var resolved_path = self._resolve_memory_path(file_id, file_path)
        var out = FileDiagnostics(file_id, resolved_path, rev)
        if cancel.is_cancelled():
            out.cancelled = True
            out.elapsed_ns = UInt64(perf_counter_ns() - t0)
            return out^

        var is_filtered = (
            Bool(only_child_indices)
            or Bool(only_method_indices)
            or min_byte > UInt32(0)
            or max_byte < UInt32.max
        )
        _reset_resolver_for_file(self.resolver, cancel)
        _ = self.resolver.update_overlay(file_id, source_text)
        var effective_max_depth = (
            self.config.max_expr_nesting_depth if self.config.max_expr_nesting_depth
            > 0 else DEFAULT_MAX_EXPR_NESTING_DEPTH
        )
        out.item_count = len(item_tree.items)

        var has_expr_too_deep: Bool
        if not is_filtered:
            has_expr_too_deep = _emit_syntax_diags(
                tree, line_index, resolved_path, effective_max_depth, out
            )
        else:
            has_expr_too_deep = _tree_has_expr_too_deep(tree)

        if cancel.is_cancelled():
            out.cancelled = True
            _drain_resolver_diags(
                self.resolver, out, resolved_path, Optional(line_index.copy())
            )
            self.resolver.set_cancel_token(CancelToken.none())
            out.refresh_counts()
            if len(out.diags.records) > 0:
                out.source_text = source_text.copy()
            out.elapsed_ns = UInt64(perf_counter_ns() - t0)
            return out^

        var prev_wd = self.resolver.state.working_dir
        var changed_wd = False
        if prev_wd.byte_length() == 0:
            var fdir = _resolve_file_working_dir(
                self.resolver.state.vfs, resolved_path
            )
            if fdir.byte_length() > 0:
                self.resolver.set_working_dir(fdir)
                changed_wd = True

        if not is_filtered:
            var imports = parse_imports_from_cst(tree.arena[], tree.root)
            _check_imports_with_context(
                self.resolver, imports, resolved_path, line_index, cancel, out
            )
            if not out.cancelled:
                _validate_signatures_from_item_tree(
                    tree, item_tree, local_interner, cancel, out
                )

        if not out.cancelled and not has_expr_too_deep:
            var interp_cfg = self.config.to_interp_config(cancel)
            var lint_cfg = self.config.to_lint_config()
            var body_opts = CheckBodyOptions(
                enable_lints=lint_cfg.enable_lints,
                file_path=resolved_path,
                lint_config=lint_cfg,
                max_expr_nesting_depth=effective_max_depth,
                interp_config=interp_cfg,
            )
            _run_bodies_and_lifetimes(
                self.resolver,
                tables,
                self.sig_cache,
                tree,
                line_index,
                resolved_path,
                self.config,
                cancel,
                body_opts,
                out,
                min_byte=min_byte,
                max_byte=max_byte,
                only_child_indices=only_child_indices,
                only_method_indices=only_method_indices,
            )

        if changed_wd:
            self.resolver.set_working_dir(prev_wd)

        var line_idx_opt = Optional(line_index.copy())
        if not is_filtered:
            _check_duplicate_defines(self.config.defines, resolved_path, out)
            if case .some(ref p1_diags) = self._pass1_resolve_diags.find(
                file_id
            ):
                for p1i in range(len(p1_diags)):
                    _append_resolver_diag(
                        p1_diags[p1i].copy(), out, resolved_path, line_idx_opt
                    )
        _drain_resolver_diags(self.resolver, out, resolved_path, line_idx_opt)
        self.resolver.set_cancel_token(CancelToken.none())

        out.refresh_counts()
        if len(out.diags.records) > 0:
            out.source_text = source_text.copy()
        out.elapsed_ns = UInt64(perf_counter_ns() - t0)
        return out^

    def check_file_with_fresh_context(
        self,
        file_path: String,
        source_text: String,
        rev: UInt64,
        cancel: CancelToken = CancelToken.none(),
    ) -> FileDiagnostics:
        """Check one file in a fresh isolated `ResolverContext` (thread-safe, zero leak).
        """
        var t0 = perf_counter_ns()
        if cancel.is_cancelled():
            var cancelled = FileDiagnostics(FileId.INVALID, file_path, rev)
            cancelled.cancelled = True
            cancelled.elapsed_ns = UInt64(perf_counter_ns() - t0)
            return cancelled^
        var fresh_vfs = VfsStore(OsFileSystem())
        var fresh_roots = _resolve_include_roots(
            fresh_vfs, self.config.include_roots
        )
        var fresh_ctx = ResolverContext(
            fresh_vfs^,
            self.base_image_info.image,
            fresh_roots^,
            working_dir="",
            disable_prebuilt=self.config.disable_prebuilt_packages,
            disable_builtins=self.config.disable_builtins,
            cancel_token=cancel,
        )
        var fresh_sig_cache = SigMemoCache()
        var fresh_fid = fresh_ctx.open_overlay(file_path, source_text)
        return _check_file_with_context(
            fresh_ctx,
            fresh_sig_cache,
            fresh_fid,
            file_path,
            source_text,
            rev,
            self.config,
            cancel,
            use_file_working_dir=True,
        )

    def check_parsed_file_with_fresh_context(
        self,
        file_path: String,
        source_text: String,
        tree: GreenTree,
        line_idx: FileLineIndex,
        item_tree: ItemTree,
        local_interner: StringInterner,
        rev: UInt64,
        cancel: CancelToken = CancelToken.none(),
    ) -> FileDiagnostics:
        """Check a pre-parsed file in a fresh isolated `ResolverContext` (thread-safe).
        """
        var t0 = perf_counter_ns()
        if cancel.is_cancelled():
            var cancelled = FileDiagnostics(FileId.INVALID, file_path, rev)
            cancelled.cancelled = True
            cancelled.elapsed_ns = UInt64(perf_counter_ns() - t0)
            return cancelled^
        var fresh_vfs = VfsStore(OsFileSystem())
        var fresh_roots = _resolve_include_roots(
            fresh_vfs, self.config.include_roots
        )
        var fresh_ctx = ResolverContext(
            fresh_vfs^,
            self.base_image_info.image,
            fresh_roots^,
            working_dir="",
            disable_prebuilt=self.config.disable_prebuilt_packages,
            disable_builtins=self.config.disable_builtins,
            cancel_token=cancel,
        )
        var fresh_sig_cache = SigMemoCache()
        var fresh_fid = fresh_ctx.open_overlay(file_path, source_text)
        var imports = parse_imports_from_cst(tree.arena[], tree.root)
        return _check_parsed_file_with_context(
            fresh_ctx,
            fresh_sig_cache,
            fresh_fid,
            file_path,
            source_text,
            tree,
            line_idx,
            item_tree,
            local_interner,
            imports,
            rev,
            self.config,
            cancel,
            t0,
            use_file_working_dir=True,
        )

    def check_parsed_file(
        mut self,
        file_id: FileId,
        file_path: String,
        source_text: String,
        tree: GreenTree,
        line_idx: FileLineIndex,
        item_tree: ItemTree,
        local_interner: StringInterner,
        rev: UInt64,
        cancel: CancelToken = CancelToken.none(),
    ) -> FileDiagnostics:
        """Check a pre-parsed file reusing engine caches without leaking diagnostics or fuel.
        """
        var t0 = perf_counter_ns()
        var resolved_path = self._resolve_memory_path(file_id, file_path)
        if cancel.is_cancelled():
            var cancelled = FileDiagnostics(file_id, resolved_path, rev)
            cancelled.cancelled = True
            cancelled.elapsed_ns = UInt64(perf_counter_ns() - t0)
            return cancelled^

        var imports = parse_imports_from_cst(tree.arena[], tree.root)
        if self._uses_os_vfs:
            var fdir = _resolve_file_working_dir(
                self.resolver.state.vfs, resolved_path
            )
            if (
                len(self.resolver.state._green_trees)
                > _MAX_ENGINE_CACHED_GREEN_TREES
                or len(self.resolver.db.memos) > _MAX_ENGINE_CACHED_MEMOS
                or _has_sibling_import_conflict(
                    self.resolver.state.vfs,
                    resolved_path,
                    fdir,
                    self._resolved_roots,
                    imports,
                )
            ):
                self.sig_cache.clear()
                var iso_ctx = ResolverContext(
                    VfsStore(OsFileSystem()),
                    self.base_image_info.image,
                    self._resolved_roots.copy(),
                    working_dir=fdir,
                    disable_prebuilt=self.config.disable_prebuilt_packages,
                    disable_builtins=self.config.disable_builtins,
                    cancel_token=cancel,
                )
                var iso_sig_cache = SigMemoCache()
                var iso_fid = iso_ctx.open_overlay(resolved_path, source_text)
                return _check_parsed_file_with_context(
                    iso_ctx,
                    iso_sig_cache,
                    iso_fid,
                    resolved_path,
                    source_text,
                    tree,
                    line_idx,
                    item_tree,
                    local_interner,
                    imports,
                    rev,
                    self.config,
                    cancel,
                    t0,
                    use_file_working_dir=False,
                )

        _reset_resolver_for_file(self.resolver, cancel)
        _ = self.resolver.update_overlay(file_id, source_text)
        var res = _check_parsed_file_with_context(
            self.resolver,
            self.sig_cache,
            file_id,
            resolved_path,
            source_text,
            tree,
            line_idx,
            item_tree,
            local_interner,
            imports,
            rev,
            self.config,
            cancel,
            t0,
            use_file_working_dir=True,
        )
        self.resolver.set_cancel_token(CancelToken.none())
        return res^

    def check_single_file_text(
        mut self,
        file_id: FileId,
        text: String,
        rev: UInt64,
        file_path: String = "",
        cancel: CancelToken = CancelToken.none(),
    ) -> FileDiagnostics:
        """Check an in-memory file buffer (reusable by both CLI and LSP)."""
        var t0 = perf_counter_ns()
        var resolved_path = self._resolve_memory_path(file_id, file_path)
        if cancel.is_cancelled():
            var cancelled = FileDiagnostics(file_id, resolved_path, rev)
            cancelled.cancelled = True
            cancelled.elapsed_ns = UInt64(perf_counter_ns() - t0)
            return cancelled^

        var effective_max_depth = (
            self.config.max_expr_nesting_depth if self.config.max_expr_nesting_depth
            > 0 else DEFAULT_MAX_EXPR_NESTING_DEPTH
        )
        var line_idx = FileLineIndex(text)
        var tree = parse_source(text, PARSE_FULL, effective_max_depth)
        var local_interner = StringInterner()
        var item_tree = extract_item_tree_from_tree(
            file_id, tree, local_interner
        )
        return self.check_parsed_file(
            file_id,
            resolved_path,
            text,
            tree,
            line_idx,
            item_tree,
            local_interner,
            rev,
            cancel=cancel,
        )

    def check_paths(
        mut self,
        paths: List[String],
        config: CheckerConfig,
        cancel: CancelToken = CancelToken.none(),
    ) -> CheckSummary:
        """Check all provided file paths in parallel using `perno` `ComputePool`.
        """
        var t0 = perf_counter_ns()
        var summary = CheckSummary()
        summary.base_image_cache_hit = self.base_image_info.cache_hit
        summary.base_image_path = self.base_image_info.cache_path.copy()
        summary.base_image_open_us = self.base_image_info.open_us
        summary.base_image_build_ms = self.base_image_info.build_ms

        if self.base_image_info.error_message.byte_length() > 0:
            _ = summary.diags.emit_error(
                String("precompiled-incompatible"),
                self.base_image_info.error_message,
                TextSpan.unknown(),
            )
            summary.files_checked = len(paths)
            summary.refresh_counts(
                config.warnings_as_errors, config.disable_warnings
            )
            summary.wall_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
            return summary^

        var n = len(paths)
        summary.files_checked = n
        if n == 0:
            summary.wall_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
            return summary^

        # Register files and preload source snapshots using a transient VFS when
        # OS-backed so `CheckerEngine` does not retain batch file texts forever.
        var file_ids = List[FileId](capacity=n)
        var file_texts = List[String](capacity=n)
        var read_ok = List[Bool](capacity=n)
        var resolved_roots: List[String]
        if self._uses_os_vfs:
            var read_vfs = VfsStore(OsFileSystem())
            resolved_roots = _resolve_include_roots(
                read_vfs, config.include_roots
            )
            for i in range(n):
                ref p = paths[i]
                var fid = read_vfs.file_id_for_path(p)
                file_ids.append(fid)
                if case .some(ft_arc) = read_vfs.read(fid):
                    file_texts.append(ft_arc.get().text().copy())
                    read_ok.append(True)
                else:
                    _ = summary.diags.emit_error(
                        String("io-read-error"),
                        String("unable to read file '", p, "'"),
                        TextSpan(p, UInt32(0), UInt32(0), UInt32(1), UInt32(1)),
                    )
                    file_texts.append(String(""))
                    read_ok.append(False)
        else:
            resolved_roots = _resolve_include_roots(
                self.resolver.state.vfs, config.include_roots
            )
            for i in range(n):
                ref p = paths[i]
                var fid = self.resolver.state.vfs.file_id_for_path(p)
                file_ids.append(fid)
                if case .some(ft_arc) = self.resolver.state.vfs.read(fid):
                    file_texts.append(ft_arc.get().text().copy())
                    read_ok.append(True)
                else:
                    _ = summary.diags.emit_error(
                        String("io-read-error"),
                        String("unable to read file '", p, "'"),
                        TextSpan(p, UInt32(0), UInt32(0), UInt32(1), UInt32(1)),
                    )
                    file_texts.append(String(""))
                    read_ok.append(False)

        var per_file = List[FileDiagnostics](capacity=n)
        for i in range(n):
            per_file.append(FileDiagnostics(file_ids[i], paths[i], UInt64(1)))

        var host_cores = num_logical_cores()
        if host_cores < 1:
            host_cores = 1
        var eff_threads = config.jobs if config.jobs > 0 else host_cores
        if eff_threads < 1:
            eff_threads = 1
        if eff_threads > n:
            eff_threads = n

        var sorted_indices = _sort_indices_by_path(paths)
        var results_ptr = per_file.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        if not self._uses_os_vfs:
            self.resolver.set_cancel_token(cancel)
            for si in range(n):
                if cancel.is_cancelled():
                    summary.cancelled = True
                    break
                var i = sorted_indices[si]
                if read_ok[i]:
                    per_file[i] = _check_file_with_context(
                        self.resolver,
                        self.sig_cache,
                        file_ids[i],
                        paths[i],
                        file_texts[i],
                        UInt64(1),
                        config,
                        cancel,
                    )
                    if per_file[i].cancelled:
                        summary.cancelled = True
            self.resolver.set_cancel_token(CancelToken.none())
        elif n == 1 or eff_threads == 1:
            # Single-threaded path: isolated bounded `ResolverContext` (no leak
            # into `self.resolver`, zero fuel exhaustion, zero stale diagnostics),
            # reusing `self.sig_cache` storage and clearing it before/after.
            _run_batch_bucket(
                sorted_indices,
                paths,
                file_texts,
                read_ok,
                results_ptr,
                self.base_image_info.image,
                resolved_roots,
                config,
                cancel,
                self.sig_cache,
            )
            if cancel.is_cancelled():
                summary.cancelled = True
        else:
            # Dynamic work-stealing batch execution across `eff_threads` long-lived
            # `perno` `ComputePool` worker threads: top `eff_threads * 3` heaviest
            # files scheduled LPT (1 file/claim), followed by path-contiguous chunks
            # of 4 via a shared atomic cursor. Each worker holds one bounded
            # `ResolverContext` and one `SigMemoCache` across claimed tasks.
            var plan = _build_lpt_chunked_tasks(
                sorted_indices, file_texts, eff_threads
            )
            ref task_order = plan[0]
            ref task_starts = plan[1]
            ref task_ends = plan[2]
            var cursor = Atomic[Int64](0)
            var cursor_ptr = Pointer(to=cursor).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var order_ptr = Pointer(to=task_order).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var starts_ptr = Pointer(to=task_starts).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var ends_ptr = Pointer(to=task_ends).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var paths_ptr = Pointer(to=paths).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var texts_ptr = Pointer(to=file_texts).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var ok_ptr = Pointer(to=read_ok).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var cfg_ptr = Pointer(to=config).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var cancel_ptr = Pointer(to=cancel).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var img_ptr = Pointer(
                to=self.base_image_info.image
            ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            var roots_ptr = Pointer(to=resolved_roots).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            var ran_parallel = True
            try:
                with ComputePool(
                    compute_pool_config(num_threads=eff_threads)
                ) as pool:

                    def _worker(
                        _widx: Int,
                    ) {
                        imm cursor_ptr,
                        imm order_ptr,
                        imm starts_ptr,
                        imm ends_ptr,
                        imm results_ptr,
                        imm paths_ptr,
                        imm texts_ptr,
                        imm ok_ptr,
                        imm cfg_ptr,
                        imm cancel_ptr,
                        imm img_ptr,
                        imm roots_ptr,
                    }:
                        _run_batch_work_stealing(
                            cursor_ptr,
                            order_ptr[],
                            starts_ptr[],
                            ends_ptr[],
                            paths_ptr[],
                            texts_ptr[],
                            ok_ptr[],
                            results_ptr,
                            img_ptr[],
                            roots_ptr[],
                            cfg_ptr[],
                            cancel_ptr[],
                        )

                    pool[].parallel_for(0, eff_threads, _worker, min_chunk=1)
            except:
                ran_parallel = False

            _pin_alive(cursor)
            _pin_alive(plan)
            _pin_alive(per_file)
            _pin_alive(paths)
            _pin_alive(file_texts)
            _pin_alive(read_ok)
            _pin_alive(config)
            _pin_alive(cancel)
            _pin_alive(self.base_image_info.image)
            _pin_alive(resolved_roots)

            if not ran_parallel:
                _run_batch_bucket(
                    sorted_indices,
                    paths,
                    file_texts,
                    read_ok,
                    results_ptr,
                    self.base_image_info.image,
                    resolved_roots,
                    config,
                    cancel,
                    self.sig_cache,
                )
            if cancel.is_cancelled():
                summary.cancelled = True

        # Deterministic merge in sorted input order.
        for i in range(n):
            ref fd = per_file[i]
            if fd.cancelled:
                summary.cancelled = True
            if len(fd.diags.records) > 0:
                summary.file_sources[fd.file_path] = fd.source_text.copy()
                for j in range(len(fd.diags.records)):
                    _ = summary.diags.emit(fd.diags.records[j].copy())

        summary.refresh_counts(
            config.warnings_as_errors, config.disable_warnings
        )
        summary.wall_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
        return summary^
