"""V4 checking driver: BaseImage auto-cache, parallel ComputePool batching, and reusable single-file checking.

Layer: `mo_v4.engine` (depends on `base`, `syntax`, `vfs`, `query_db`, `core_ir`,
`mojoc_base`, `resolve`, `sig`, `interp`, `sema_expr`, and `perno`).
"""

from std.collections import Dict, ImmSpan, List, Optional
from std.memory import Pointer
from std.os.path import dirname, isfile
from std.time import perf_counter_ns

from mo_v4.base import (
    AnalysisStatus,
    CancelToken,
    DeclId,
    DiagNote,
    DiagnosticEngine,
    FNV1A_64_OFFSET_BASIS,
    FileId,
    FileLineIndex,
    IndeterminateReason,
    Severity,
    StringInterner,
    TextSpan,
    fnv1a_64_extend,
    fnv1a_64_u32,
    fnv1a_64_u64,
)
from mo_v4.core_ir import FLAT_FORMAT_VERSION, OriginTable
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
)
from mo_v4.mojoc_base import (
    BaseImageBuilder,
    FrozenBaseImage,
    MODULAR_SOURCE_TAG,
    MPKGHeader,
    base_image_cache_path,
    default_cache_dir,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
    lower_mojoc_to_core_ir,
    parse_mpkg_header,
)
from mo_v4.resolve import (
    ResolverContext,
    load_module_item_tree,
    module_scope,
    parse_imports_from_cst,
)
from mo_v4.sema_expr import (
    BodyMatchInfo,
    BodyVarMeta,
    CheckBodyOptions,
    LintConfig,
    check_file_bodies_from_tree,
)
from mo_v4.sig import (
    build_decl_signature_from_cst,
    build_struct_layout_from_cst,
)
from mo_v4.syntax import (
    ItemKind,
    PARSE_FULL,
    extract_item_tree_from_tree,
    parse_source,
)
from mo_v4.vfs import OsFileSystem, VfsStore
from perno.sched import ComputePool, compute_pool_config


comptime DEFAULT_LOOP_UNROLL_WARN_THRESHOLD: UInt64 = 65536
comptime DEFAULT_MAX_EXPR_NESTING_DEPTH: Int = 1000
comptime _BASE_IMAGE_SCHEMA_SALT: StaticString = "mov4-base-v2"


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
    """Return True if `triple` is empty (host) or a supported Mojo target triple."""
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
    var loop_unrolling_warn_threshold: UInt64
    var max_expr_nesting_depth: Int
    var allow_comptime_ffi: Bool
    var interpreter_libs: List[String]
    var output_format: String
    var target_triple: String
    var strict_target_asserts: Bool
    var warnings_as_errors: Bool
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
        self.loop_unrolling_warn_threshold = DEFAULT_LOOP_UNROLL_WARN_THRESHOLD
        self.max_expr_nesting_depth = DEFAULT_MAX_EXPR_NESTING_DEPTH
        self.allow_comptime_ffi = False
        self.interpreter_libs = List[String]()
        self.output_format = String("human")
        self.target_triple = String("")
        self.strict_target_asserts = False
        self.warnings_as_errors = False
        self.cache_dir = String("")
        self.jobs = 0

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
            ComptimeFFIPolicy.ALLOW_CLI
            if self.allow_comptime_ffi
            else ComptimeFFIPolicy.DISABLED_CLI
        )
        var triple = (
            self.target_triple.copy()
            if self.target_triple.byte_length() > 0
            else String("x86_64-unknown-linux-gnu")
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


struct BaseImageLoadInfo(Copyable, Movable):
    """Outcome and timing metadata from loading or lazily building the `FrozenBaseImage`."""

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
    """Diagnostics and lightweight telemetry produced for a single file check."""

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

    def refresh_counts(mut self, warnings_as_errors: Bool):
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
        if errs > 0 or (warnings_as_errors and warns > 0):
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


def _compute_base_source_sha(
    header: MPKGHeader, std_mojoc_path: String
) -> UInt64:
    var h = FNV1A_64_OFFSET_BASIS
    h = fnv1a_64_extend(h, _BASE_IMAGE_SCHEMA_SALT.as_bytes())
    h = fnv1a_64_u32(h, FLAT_FORMAT_VERSION)
    h = fnv1a_64_extend(h, MODULAR_SOURCE_TAG.as_bytes())
    h = fnv1a_64_u32(h, UInt32(header.format_version))
    h = fnv1a_64_u64(h, header.uncompressed_size)
    h = fnv1a_64_extend(h, header.mlir_checksum.as_bytes())
    h = fnv1a_64_extend(h, header.mojo_version.display().as_bytes())
    h = fnv1a_64_extend(h, std_mojoc_path.as_bytes())
    return h


def _read_mpkg_header_for_path(path: String) -> Optional[MPKGHeader]:
    try:
        var head_bytes: List[UInt8]
        with open(path, "r") as f:
            head_bytes = f.read_bytes(4096)
        var hdr = parse_mpkg_header(ImmSpan(head_bytes), path)
        if hdr.format_version == 1:
            var full_bytes: List[UInt8]
            with open(path, "r") as f2:
                full_bytes = f2.read_bytes()
            return parse_mpkg_header(ImmSpan(full_bytes), path)
        return hdr^
    except:
        return None


def load_or_build_base_image(
    cache_dir: String = "",
    disable_prebuilt: Bool = False,
    ignore_incompatible: Bool = False,
    expected_mlir_checksum: Optional[String] = None,
    cancel: CancelToken = CancelToken.none(),
) -> BaseImageLoadInfo:
    """Auto-load cached mmap `FrozenBaseImage` or lazily build it atomically.

    Stores the image at `<cache_dir>/base_<ver>_<sha>.moimg` (defaulting to
    `$XDG_CACHE_HOME/mo-lsp` or `~/.cache/mo-lsp`) so subsequent invocations
    mmap stdlib in < 1 ms.
    """
    if disable_prebuilt:
        return BaseImageLoadInfo()

    var path_opt = find_default_std_mojoc_path()
    if not path_opt:
        return BaseImageLoadInfo()
    var std_path = path_opt.value()

    var hdr_opt = _read_mpkg_header_for_path(std_path)
    if not hdr_opt:
        hdr_opt = detect_active_std_mojoc_header()
    if not hdr_opt:
        return BaseImageLoadInfo(
            error_message=String(
                "failed to read MPKG header from '", std_path, "'"
            )
        )
    var header = hdr_opt.value().copy()

    if not ignore_incompatible:
        if case .some(ref exp_cksum) = expected_mlir_checksum:
            if header.mlir_checksum.byte_length() > 0:
                if _to_lower_ascii(header.mlir_checksum) != _to_lower_ascii(
                    exp_cksum
                ):
                    return BaseImageLoadInfo(
                        error_message=String(
                            "precompiled std.mojoc MLIR checksum mismatch: got '",
                            header.mlir_checksum,
                            "', expected '",
                            exp_cksum,
                            "'",
                        )
                    )

    var ver_str = header.mojo_version.display()
    if ver_str.byte_length() == 0 or ver_str == "0.0.0":
        ver_str = String(MODULAR_SOURCE_TAG)
    var source_sha = _compute_base_source_sha(header, std_path)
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

    # Cold path: decode std.mojoc -> CoreModule -> atomic MOV4BASE v1 (schema mov4-base-v2) write -> mmap.
    var t_build0 = perf_counter_ns()
    var built_path: String
    try:
        var core_mod = lower_mojoc_to_core_ir(
            std_path, lower_bodies=True, cancel=cancel
        )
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
    """Normalize non-empty `-I` include roots (including relative paths) via `vfs`."""
    var out = List[String](capacity=len(include_roots))
    for i in range(len(include_roots)):
        ref raw = include_roots[i]
        if raw.byte_length() == 0:
            continue
        out.append(vfs.normalize_path(raw))
    return out^


def _resolve_file_working_dir(vfs: VfsStore, file_path: String) -> String:
    """Return canonical directory of `file_path` for sibling import resolution."""
    if file_path.byte_length() == 0 or file_path.startswith("<"):
        return String("")
    var fdir = dirname(file_path)
    if fdir.byte_length() == 0:
        fdir = dirname(vfs.normalize_path(file_path))
    if fdir.byte_length() == 0:
        return String("")
    return vfs.normalize_path(fdir)


def _check_file_with_context(
    mut ctx: ResolverContext,
    file_id: FileId,
    file_path: String,
    source_text: String,
    revision: UInt64,
    config: CheckerConfig,
    cancel: CancelToken,
) -> FileDiagnostics:
    """Parse CST/ItemTree, resolve imports/names, and validate signatures for one file."""
    var t0 = perf_counter_ns()
    var out = FileDiagnostics(file_id, file_path, revision)
    if cancel.is_cancelled():
        out.cancelled = True
        out.elapsed_ns = UInt64(perf_counter_ns() - t0)
        return out^

    var effective_max_depth = (
        config.max_expr_nesting_depth
        if config.max_expr_nesting_depth > 0
        else DEFAULT_MAX_EXPR_NESTING_DEPTH
    )
    var line_idx = FileLineIndex(source_text)
    var tree = parse_source(source_text, PARSE_FULL, effective_max_depth)
    var has_expr_too_deep = False
    ref syntax_diags = tree.diagnostics[]
    for i in range(len(syntax_diags)):
        ref sd = syntax_diags[i]
        var line = sd.line
        var col = sd.col
        if line == UInt32(0) or col == UInt32(0):
            var lc = line_idx.line_col(sd.start_byte)
            line = lc[0]
            col = lc[1]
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

    if cancel.is_cancelled():
        out.cancelled = True
        out.refresh_counts()
        if len(out.diags.records) > 0:
            out.source_text = source_text.copy()
        out.elapsed_ns = UInt64(perf_counter_ns() - t0)
        return out^

    # Load memoized ItemTree via mo_v4.resolve (records query_db dep + CancelToken).
    var item_tree_res = load_module_item_tree(ctx, file_id)
    if (
        item_tree_res.is_indeterminate()
        and item_tree_res.reason == IndeterminateReason.CANCELLED
    ):
        out.cancelled = True
        out.refresh_counts()
        if len(out.diags.records) > 0:
            out.source_text = source_text.copy()
        out.elapsed_ns = UInt64(perf_counter_ns() - t0)
        return out^

    var local_interner = StringInterner()
    var item_tree = extract_item_tree_from_tree(file_id, tree, local_interner)
    if item_tree_res.status == AnalysisStatus.KNOWN:
        if case .some(ref it) = item_tree_res.value:
            out.item_count = len(it.items)
    else:
        out.item_count = len(item_tree.items)

    # Set canonical sibling directory before top-level import checks so
    # sibling modules resolve consistently in both import and body passes.
    var prev_wd = ctx.state.working_dir
    if prev_wd.byte_length() == 0:
        var fdir = _resolve_file_working_dir(ctx.state.vfs, file_path)
        if fdir.byte_length() > 0:
            ctx.set_working_dir(fdir)

    # Resolve top-level non-relative imports using mo_v4.resolve's CST import parser.
    var imports = parse_imports_from_cst(tree.arena[], tree.root)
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
        var scope_res = module_scope(ctx, mod_name)
        if scope_res.is_indeterminate():
            if scope_res.reason == IndeterminateReason.CANCELLED:
                out.cancelled = True
                break
            elif scope_res.reason == IndeterminateReason.UNRESOLVED_IMPORT:
                var lc = line_idx.line_col(imp.byte_offset)
                _ = out.diags.emit_error(
                    String("unresolved-import"),
                    String("cannot resolve module '", mod_name, "'"),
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

    # Validate declaration signatures and struct layouts via mo_v4.sig.
    if not out.cancelled:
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
                var sig_res = build_decl_signature_from_cst(
                    tree.arena[], entry, local_interner, DeclId.INVALID
                )
                if sig_res.is_known():
                    out.sigs_validated += 1
                if (
                    entry.kind == ItemKind.STRUCT
                    or entry.kind == ItemKind.ENUM
                    or entry.kind == ItemKind.UNION
                ):
                    _ = build_struct_layout_from_cst(
                        tree.arena[], entry, local_interner, DeclId.INVALID
                    )

    # Bidirectional body checking & CoreIR emission via `mo_v4.sema_expr`.
    # Lints remain opt-in (`enable_lints=False`) to preserve the CLI contract.
    # Skip body checking if `parse_source` hit `max_expr_nesting_depth` so
    # recursive expression checking cannot overflow the stack.
    if not out.cancelled and not has_expr_too_deep:
        var interp_cfg = config.to_interp_config(cancel)
        var body_opts = CheckBodyOptions(
            enable_lints=False,
            file_path=file_path,
            lint_config=LintConfig(enable_lints=False),
            interp_config=interp_cfg,
        )
        var body_res = check_file_bodies_from_tree(
            ctx, file_id, tree, line_idx, cancel, body_opts
        )
        if cancel.is_cancelled():
            out.cancelled = True
        else:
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
            # directly on each body's CoreIR using zero-copy base origin views.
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
                var life_res = check_body_lifetimes(
                    body,
                    base_origins,
                    life_opts,
                    cancel,
                    var_metas,
                    match_results,
                    opt_line_idx,
                    fn_contract,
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

    if prev_wd.byte_length() == 0:
        ctx.set_working_dir(prev_wd)

    # Propagate any diagnostics recorded by `query_db` / `resolve`.
    for di in range(len(ctx.db.diagnostics.records)):
        _ = out.diags.emit(ctx.db.diagnostics.records[di].copy())

    _ = config.strict_target_asserts

    out.refresh_counts()
    if len(out.diags.records) > 0:
        out.source_text = source_text.copy()
    out.elapsed_ns = UInt64(perf_counter_ns() - t0)
    return out^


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
                )
            )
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


def render_human_summary(summary: CheckSummary) -> String:
    """Render deterministic human-readable diagnostics with snippets, carets, and summary line."""
    var out = String()
    var line_cache = Dict[String, FileLineIndex]()
    var indices = summary.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref rec = summary.diags.records[indices[i]]
        var file_out = (
            rec.span.file_path
            if rec.span.file_path.byte_length() > 0
            else String("<unknown>")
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
        for n_idx in range(len(rec.notes)):
            ref note = rec.notes[n_idx]
            var nfile = (
                note.span.file_path
                if note.span.file_path.byte_length() > 0
                else String("<unknown>")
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


def _keep_alive_ptr[T: AnyType, o: Origin](p: Pointer[T, o]):
    from std.sys import inlined_assembly

    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


struct CheckerEngine(Deinitable, not Movable):
    """Reusable checking engine owning mmap `FrozenBaseImage` and `ResolverContext`."""

    var config: CheckerConfig
    var interp_config: InterpConfig
    var base_image_info: BaseImageLoadInfo
    var resolver: ResolverContext
    var diags: DiagnosticEngine

    def __init__(out self, var config: CheckerConfig):
        var info = load_or_build_base_image(
            cache_dir=config.effective_cache_dir(),
            disable_prebuilt=config.disable_prebuilt_packages,
            ignore_incompatible=config.ignore_incompatible_precompiled_file_errors,
            expected_mlir_checksum=config.expected_mlir_checksum,
        )
        var os_vfs = VfsStore(OsFileSystem())
        var roots = _resolve_include_roots(os_vfs, config.include_roots)
        var disable_pre = config.disable_prebuilt_packages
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
        )
        self.diags = DiagnosticEngine()

    def __init__(
        out self,
        var config: CheckerConfig,
        var vfs: VfsStore,
        base_image: Optional[FrozenBaseImage],
    ):
        var roots = _resolve_include_roots(vfs, config.include_roots)
        var disable_pre = config.disable_prebuilt_packages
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
        )
        self.diags = DiagnosticEngine()

    def base_image(self) -> Optional[FrozenBaseImage]:
        return self.base_image_info.image

    def file_id_for_path(mut self, path: String) -> FileId:
        return self.resolver.state.vfs.file_id_for_path(path)

    def check_single_file_text(
        mut self,
        file_id: FileId,
        text: String,
        rev: UInt64,
        file_path: String = "",
        cancel: CancelToken = CancelToken.none(),
    ) -> FileDiagnostics:
        """Check an in-memory file buffer (reusable by both CLI and LSP)."""
        var resolved_path = file_path.copy()
        if resolved_path.byte_length() == 0:
            if case .some(p) = self.resolver.state.vfs.path_for_file_id(file_id):
                resolved_path = p.copy()
            else:
                resolved_path = String("<memory:", file_id.raw, ">")

        self.resolver.set_cancel_token(cancel)
        _ = self.resolver.update_overlay(file_id, text)
        var res = _check_file_with_context(
            self.resolver,
            file_id,
            resolved_path,
            text,
            rev,
            self.config,
            cancel,
        )
        self.resolver.set_cancel_token(CancelToken.none())
        return res^

    def check_paths(
        mut self,
        paths: List[String],
        config: CheckerConfig,
        cancel: CancelToken = CancelToken.none(),
    ) -> CheckSummary:
        """Check all provided file paths in parallel using `perno` `ComputePool`."""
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
            summary.refresh_counts(config.warnings_as_errors)
            summary.wall_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
            return summary^

        var n = len(paths)
        summary.files_checked = n
        if n == 0:
            summary.wall_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
            return summary^

        # Register files and preload immutable `FrozenArc[FileText]` snapshots.
        var file_ids = List[FileId](capacity=n)
        var file_texts = List[String](capacity=n)
        var read_ok = List[Bool](capacity=n)
        for i in range(n):
            var p = paths[i]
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

        if n == 1 or config.jobs == 1:
            # Fast single-file / single-threaded path avoids thread-pool spawn latency.
            self.resolver.set_cancel_token(cancel)
            for i in range(n):
                if cancel.is_cancelled():
                    summary.cancelled = True
                    break
                if read_ok[i]:
                    per_file[i] = _check_file_with_context(
                        self.resolver,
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
        else:
            # Parallel batch execution across `perno` `ComputePool` worker threads.
            # Each worker builds a thread-local `ResolverContext` sharing the
            # immutable mmap `FrozenBaseImage` via zero-copy `FrozenArc`.
            var results_ptr = per_file.unsafe_ptr().unsafe_origin_cast[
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

            var num_threads = config.jobs if config.jobs > 0 else 0
            var ran_parallel = True
            try:
                with ComputePool(
                    compute_pool_config(num_threads=num_threads)
                ) as pool:

                    def _worker(idx: Int) {
                        imm results_ptr,
                        imm paths_ptr,
                        imm texts_ptr,
                        imm ok_ptr,
                        imm cfg_ptr,
                        imm cancel_ptr,
                        imm img_ptr,
                    }:
                        if not ok_ptr[][idx]:
                            return
                        var local_vfs = VfsStore(OsFileSystem())
                        var local_roots = _resolve_include_roots(
                            local_vfs, cfg_ptr[].include_roots
                        )
                        var local_ctx = ResolverContext(
                            local_vfs^,
                            img_ptr[],
                            local_roots^,
                            working_dir="",
                            disable_prebuilt=cfg_ptr[].disable_prebuilt_packages,
                            cancel_token=cancel_ptr[],
                        )
                        var local_fid = local_ctx.open_overlay(
                            paths_ptr[][idx], texts_ptr[][idx]
                        )
                        results_ptr[unsafe_offset=idx] = _check_file_with_context(
                            local_ctx,
                            local_fid,
                            paths_ptr[][idx],
                            texts_ptr[][idx],
                            UInt64(1),
                            cfg_ptr[],
                            cancel_ptr[],
                        )

                    pool[].parallel_for(0, n, _worker, min_chunk=1)
            except:
                ran_parallel = False

            _keep_alive_ptr(paths_ptr)
            _keep_alive_ptr(texts_ptr)
            _keep_alive_ptr(ok_ptr)
            _keep_alive_ptr(cfg_ptr)
            _keep_alive_ptr(cancel_ptr)
            _keep_alive_ptr(img_ptr)

            if not ran_parallel:
                self.resolver.set_cancel_token(cancel)
                for i in range(n):
                    if cancel.is_cancelled():
                        summary.cancelled = True
                        break
                    if read_ok[i]:
                        per_file[i] = _check_file_with_context(
                            self.resolver,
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

        # Deterministic merge in sorted input order.
        for i in range(n):
            ref fd = per_file[i]
            if fd.cancelled:
                summary.cancelled = True
            if len(fd.diags.records) > 0:
                summary.file_sources[fd.file_path] = fd.source_text.copy()
                for j in range(len(fd.diags.records)):
                    _ = summary.diags.emit(fd.diags.records[j].copy())

        summary.refresh_counts(config.warnings_as_errors)
        summary.wall_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
        return summary^
