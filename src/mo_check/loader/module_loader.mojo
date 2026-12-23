"""Phase 1/2 ModuleLoader, SourceFileTable, PackageGraphArena, and pure-query PackageProvider."""

from std.collections import Dict, ImmSpan, List, Optional
from std.os.path import (
    basename,
    dirname,
    is_absolute,
    join,
    normpath,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.decls import (
    DeclBody,
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    DeclSignature,
    ScopeKind,
    TypeConvention,
)
from mo_check.ir.ids import (
    ConformanceId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    ScopeId,
    SliceSpan,
    StmtId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.types import TypeKind
from mo_check.mojoc.dialects import (
    LitFileModuleProps,
    LitPackageProps,
)
from mo_check.mojoc.materializer import (
    MojocArenas,
    MojocMaterializer,
    MojocMountedPackage,
)
from mo_check.mojoc.mlir_bytecode import BytecodeHandleCodec
from mo_check.mojoc.mpkg import (
    MojoVersion,
    detect_active_std_mojoc_header,
)
from mo_check.syntax.ast import FileAstArena
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import MAX_PARSE_EXPR_DEPTH, parse_tokens
from mo_check.vfs.fs import (
    AnyFileSystem,
    FileSystemProvider,
    FsEntryKind,
    InMemoryFileSystem,
    OsFileSystem,
    fs_resolve_real_path,
)


enum ModuleSpecKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Classification of a resolved module or package candidate (01 §7.2)."""

    case source_package  # dir/__init__.mojo (or __init__.🔥)
    case precompiled  # name.mojoc
    case source_module  # name.mojo (or name.🔥)
    case source_dir  # plain directory namespace (no __init__)

    def rank(self) -> UInt8:
        match self:
            case .source_package:
                return 0
            case .precompiled:
                return 1
            case .source_module:
                return 2
            case .source_dir:
                return 3


@fieldwise_init
struct ModuleSpec(Copyable, Deinitable, Equatable):
    """Canonical specification for a resolved package or module (01 §7.2)."""

    var kind: ModuleSpecKind
    var canonical_path_sym: UInt32
    var package_name_sym: UInt32
    var namespace_path: SliceSpan  # SliceSpan[UInt32] in PackageGraphArena._sym_pool


@fieldwise_init
struct PackageHandle(Copyable, Deinitable):
    """Loaded package or module handle inside PackageGraphArena (01 §7.2)."""

    var module_id: ModuleId
    var root_decl: DeclId
    var init_scope: ScopeId
    var nested_modules: SliceSpan  # SliceSpan[ModuleId] in PackageGraphArena._mod_id_pool
    var spec: ModuleSpec
    var alias_of: ModuleId


@fieldwise_init
struct _DiscoveredCandidate(Copyable, Movable):
    """Transient import discovery candidate preserving raw filename for tie-break.
    """

    var kind: ModuleSpecKind
    var raw_path: String
    var raw_filename: String
    var canonical_path: String
    var package_name_sym: UInt32


def safe_realpath_with_fs[
    FS: FileSystemProvider
](fs: FS, path: String) -> String:
    """Resolve symlinks if path exists via `fs`, falling back cleanly to normpath.
    """
    if path.byte_length() == 0:
        return String("")
    if fs.stat_kind(path) != FsEntryKind.missing:
        return fs_resolve_real_path(fs, path)
    return normpath(path)


def safe_realpath(path: String) -> String:
    """Resolve symlinks if path exists, falling back cleanly to normpath."""
    return safe_realpath_with_fs(OsFileSystem(), path)


def canonicalize_or_norm_with_fs[
    FS: FileSystemProvider
](fs: FS, path: String) -> String:
    """Canonicalize path to an absolute normalized/realpath representation via `fs`.
    """
    if path.byte_length() == 0:
        return String("")
    var abs_p = path.copy()
    if not is_absolute(abs_p):
        var cur_wd = fs.cwd()
        if cur_wd.byte_length() > 0:
            abs_p = join(cur_wd, abs_p)
    return safe_realpath_with_fs(fs, abs_p)


def canonicalize_or_norm(path: String) -> String:
    """Canonicalize path to an absolute normalized/realpath representation."""
    return canonicalize_or_norm_with_fs(OsFileSystem(), path)


def is_source_package_dir_with_fs[
    FS: FileSystemProvider
](fs: FS, dir_path: String) -> Bool:
    """Return True iff dir_path is a directory containing __init__.mojo or __init__.🔥.
    """
    if dir_path.byte_length() == 0 or fs.stat_kind(dir_path) != FsEntryKind.dir:
        return False
    if fs.stat_kind(join(dir_path, "__init__.mojo")) == FsEntryKind.file:
        return True
    if fs.stat_kind(join(dir_path, "__init__.🔥")) == FsEntryKind.file:
        return True
    return False


def is_source_package_dir(dir_path: String) -> Bool:
    """Return True iff dir_path is a directory containing __init__.mojo or __init__.🔥.
    """
    return is_source_package_dir_with_fs(OsFileSystem(), dir_path)


def _find_init_file_in_dir_with_fs[
    FS: FileSystemProvider
](fs: FS, dir_path: String) -> Optional[String]:
    var p_mojo = join(dir_path, "__init__.mojo")
    if fs.stat_kind(p_mojo) == FsEntryKind.file:
        return p_mojo^
    var p_fire = join(dir_path, "__init__.🔥")
    if fs.stat_kind(p_fire) == FsEntryKind.file:
        return p_fire^
    return None


def outside_source_packages_with_fs[
    FS: FileSystemProvider
](fs: FS, start_dir: String) -> String:
    """Walk upward past enclosing source_package directories (02 §4.1)."""
    if start_dir.byte_length() == 0:
        return String("")
    var cur = normpath(start_dir)
    var steps = 0
    while cur.byte_length() > 0 and steps < 256:
        if not is_source_package_dir_with_fs(fs, cur):
            return cur^
        var parent = dirname(cur)
        if parent.byte_length() == 0 or parent == cur:
            break
        cur = parent^
        steps += 1
    return cur^


def outside_source_packages(start_dir: String) -> String:
    """Walk upward past enclosing source_package directories (02 §4.1)."""
    return outside_source_packages_with_fs(OsFileSystem(), start_dir)


def takes_import_precedence(
    lhs: _DiscoveredCandidate, rhs: _DiscoveredCandidate
) -> Bool:
    """Precedence: SourcePackage > Precompiled > SourceModule > SourceDir, then raw filename.
    """
    var lr = lhs.kind.rank()
    var rr = rhs.kind.rank()
    if lr != rr:
        return lr < rr
    return lhs.raw_filename < rhs.raw_filename


def _is_mojo_source_file(filename: String) -> Bool:
    return filename.endswith(".mojo") or filename.endswith(".🔥")


def _strip_mojo_extension(filename: String) -> String:
    if filename.endswith(".mojo"):
        return String(filename[byte = 0 : filename.byte_length() - 5])
    if filename.endswith(".🔥"):
        return String(filename[byte = 0 : filename.byte_length() - 4])
    return filename.copy()


def _is_init_filename(filename: String) -> Bool:
    return filename == "__init__.mojo" or filename == "__init__.🔥"


@fieldwise_init
struct SourceFileEntry(Copyable, Movable):
    """Metadata and text buffer for one registered source file."""

    var file_id: FileId
    var path: String
    var canonical_path: String
    var path_sym: UInt32
    var text: String
    var is_parsed: Bool
    var ast_idx: UInt32
    var owner_module: ModuleId


struct SourceFileTable(Movable):
    """FileId-indexed table of loaded source texts and lazy FileAstArenas."""

    var entries: List[SourceFileEntry]
    var asts: List[FileAstArena]
    var path_to_file: Dict[String, FileId]
    var max_expr_nesting_depth: Int
    var fs: AnyFileSystem

    def __init__(out self):
        self.entries = List[SourceFileEntry]()
        self.asts = List[FileAstArena]()
        self.path_to_file = Dict[String, FileId]()
        self.max_expr_nesting_depth = MAX_PARSE_EXPR_DEPTH
        self.fs = AnyFileSystem.os(OsFileSystem())

    def set_filesystem(mut self, var fs: AnyFileSystem):
        self.fs = fs^

    def use_in_memory_fs(mut self, var mem_fs: InMemoryFileSystem):
        self.fs = AnyFileSystem.memory(mem_fs^)

    def count(self) -> UInt32:
        return UInt32(len(self.entries))

    def has_file(self, fid: FileId) -> Bool:
        return fid.is_valid() and Int(fid.raw) < len(self.entries)

    def path_of(self, fid: FileId) -> String:
        if not self.has_file(fid):
            return String("<unknown>")
        return self.entries[Int(fid.raw)].path.copy()

    def register_file(
        mut self,
        path: String,
        var text: String,
        owner_module: ModuleId,
        mut interner: StringInterner,
    ) -> FileId:
        var canon = canonicalize_or_norm_with_fs(self.fs, path)
        if case .some(existing) = self.path_to_file.find(canon):
            if (
                owner_module.is_valid()
                and not self.entries[Int(existing.raw)].owner_module.is_valid()
            ):
                self.entries[Int(existing.raw)].owner_module = owner_module
            return existing
        var fid = FileId(UInt32(len(self.entries)))
        var psym = interner.intern(path)
        self.entries.append(
            SourceFileEntry(
                fid,
                path.copy(),
                canon.copy(),
                psym,
                text^,
                False,
                0xFFFF_FFFF,
                owner_module,
            )
        )
        self.path_to_file[canon] = fid
        return fid

    def open_file_with_fs[
        FS: FileSystemProvider
    ](
        mut self,
        fs: FS,
        path: String,
        owner_module: ModuleId,
        mut interner: StringInterner,
    ) raises -> FileId:
        var canon = canonicalize_or_norm_with_fs(fs, path)
        if case .some(existing) = self.path_to_file.find(canon):
            if (
                owner_module.is_valid()
                and not self.entries[Int(existing.raw)].owner_module.is_valid()
            ):
                self.entries[Int(existing.raw)].owner_module = owner_module
            return existing
        var text = fs.read_text(path)
        var fid = FileId(UInt32(len(self.entries)))
        var psym = interner.intern(path)
        self.entries.append(
            SourceFileEntry(
                fid,
                path.copy(),
                canon.copy(),
                psym,
                text^,
                False,
                0xFFFF_FFFF,
                owner_module,
            )
        )
        self.path_to_file[canon] = fid
        return fid

    def open_file_from_disk(
        mut self,
        path: String,
        owner_module: ModuleId,
        mut interner: StringInterner,
    ) raises -> FileId:
        var canon = canonicalize_or_norm_with_fs(self.fs, path)
        if case .some(existing) = self.path_to_file.find(canon):
            if (
                owner_module.is_valid()
                and not self.entries[Int(existing.raw)].owner_module.is_valid()
            ):
                self.entries[Int(existing.raw)].owner_module = owner_module
            return existing
        var text = self.fs.read_text(path)
        return self.register_file(path, text^, owner_module, interner)

    def ensure_parsed(
        mut self,
        fid: FileId,
        mut interner: StringInterner,
        mut diag: DiagnosticEngine,
        cancel: CancelToken = CancelToken.none(),
    ) -> UInt32:
        if not self.has_file(fid):
            return 0xFFFF_FFFF
        var idx = Int(fid.raw)
        if self.entries[idx].is_parsed:
            return self.entries[idx].ast_idx
        var text_copy = self.entries[idx].text.copy()
        var stream = lex_source(fid, text_copy, interner, diag, cancel=cancel)
        var ast = parse_tokens(
            stream^,
            text_copy,
            interner,
            diag,
            max_expr_nesting_depth=self.max_expr_nesting_depth,
            cancel=cancel,
        )
        var aidx = UInt32(len(self.asts))
        self.asts.append(ast^)
        self.entries[idx].is_parsed = True
        self.entries[idx].ast_idx = aidx
        return aidx

    def export_paths_and_sources(
        self,
    ) -> Tuple[List[String], List[String]]:
        var paths = List[String](capacity=len(self.entries))
        var srcs = List[String](capacity=len(self.entries))
        for i in range(len(self.entries)):
            paths.append(self.entries[i].path.copy())
            srcs.append(self.entries[i].text.copy())
        return (paths^, srcs^)

    def take_paths_and_sources(
        mut self,
    ) -> Tuple[List[String], List[String]]:
        """Move all registered paths and source buffers out while reclaiming ASTs.
        """
        var n = len(self.entries)
        var paths = List[String](capacity=n)
        var srcs = List[String](capacity=n)
        self.asts.clear()
        for i in range(n):
            var p = String()
            var s = String()
            swap(p, self.entries[i].path)
            swap(s, self.entries[i].text)
            paths.append(p^)
            srcs.append(s^)
        self.entries.clear()
        self.path_to_file.clear()
        return (paths^, srcs^)


struct PackageGraphArena(Movable):
    """Owns loaded PackageHandles, multi-root SourceDir portions, dep edges, and search config.
    """

    var handles: List[PackageHandle]
    var top_level_module: ModuleId
    var top_level_scope: ScopeId
    var top_level_decl: DeclId
    var _sym_pool: List[UInt32]
    var _mod_id_pool: List[ModuleId]

    var source_dir_portions: Dict[ModuleId, List[String]]
    var namespace_to_module: Dict[String, ModuleId]
    var raw_path_by_module: Dict[ModuleId, String]
    var canonical_to_module: Dict[String, ModuleId]
    var canonical_import_locs: Dict[ModuleId, FileSpan]
    var alias_warned_sites: Dict[Tuple[ModuleId, FileSpan], Bool]
    var module_mounts: Dict[ModuleId, String]
    var module_parent: Dict[ModuleId, ModuleId]
    var init_decl_of_package: Dict[ModuleId, DeclId]
    var decl_to_module: Dict[DeclId, ModuleId]
    var file_of_decl: Dict[DeclId, FileId]
    var file_of_module: Dict[ModuleId, FileId]
    var is_erroneous_module: Dict[ModuleId, DiagId]
    var dep_edges: Dict[FileId, List[FileId]]
    var is_source_pkg_dir_by_module: Dict[ModuleId, Bool]
    var archive_idx_of_module: Dict[ModuleId, UInt16]
    var mojoc_package_populated: Dict[ModuleId, Bool]
    var loading_canon_paths: Dict[String, Bool]

    var auto_import_dirs: List[String]
    var include_dirs: List[String]
    var main_file_id: FileId
    var disable_prebuilt_packages: Bool
    var ignore_incompatible_precompiled_file_errors: Bool
    var expected_mojo_version: MojoVersion
    var expected_mlir_checksum: String
    var has_explicit_checksum: Bool
    var bundled_std_mojoc_path: String
    var native_mojo_version: MojoVersion
    var native_mlir_checksum: String
    var resolved_from_fallback_std: Dict[String, Bool]

    def __init__(out self):
        self.handles = List[PackageHandle]()
        self.top_level_module = ModuleId.INVALID
        self.top_level_scope = ScopeId.INVALID
        self.top_level_decl = DeclId.INVALID
        self._sym_pool = List[UInt32]()
        self._mod_id_pool = List[ModuleId]()

        self.source_dir_portions = Dict[ModuleId, List[String]]()
        self.namespace_to_module = Dict[String, ModuleId]()
        self.raw_path_by_module = Dict[ModuleId, String]()
        self.canonical_to_module = Dict[String, ModuleId]()
        self.canonical_import_locs = Dict[ModuleId, FileSpan]()
        self.alias_warned_sites = Dict[Tuple[ModuleId, FileSpan], Bool]()
        self.module_mounts = Dict[ModuleId, String]()
        self.module_parent = Dict[ModuleId, ModuleId]()
        self.init_decl_of_package = Dict[ModuleId, DeclId]()
        self.decl_to_module = Dict[DeclId, ModuleId]()
        self.file_of_decl = Dict[DeclId, FileId]()
        self.file_of_module = Dict[ModuleId, FileId]()
        self.is_erroneous_module = Dict[ModuleId, DiagId]()
        self.dep_edges = Dict[FileId, List[FileId]]()
        self.is_source_pkg_dir_by_module = Dict[ModuleId, Bool]()
        self.archive_idx_of_module = Dict[ModuleId, UInt16]()
        self.mojoc_package_populated = Dict[ModuleId, Bool]()
        self.loading_canon_paths = Dict[String, Bool]()

        self.auto_import_dirs = List[String]()
        self.include_dirs = List[String]()
        self.main_file_id = FileId.INVALID
        self.disable_prebuilt_packages = False
        self.ignore_incompatible_precompiled_file_errors = False
        self.expected_mojo_version = MojoVersion.zero()
        self.expected_mlir_checksum = String("")
        self.has_explicit_checksum = False
        self.bundled_std_mojoc_path = String("")
        self.native_mojo_version = MojoVersion.zero()
        self.native_mlir_checksum = String("")
        self.resolved_from_fallback_std = Dict[String, Bool]()

    def init_default_checksum_if_unset(mut self):
        if (
            self.has_explicit_checksum
            or self.expected_mlir_checksum.byte_length() > 0
        ):
            return
        if case .some(hdr) = detect_active_std_mojoc_header():
            self.expected_mojo_version = hdr.mojo_version.copy()
            self.expected_mlir_checksum = hdr.mlir_checksum.copy()
            if self.native_mlir_checksum.byte_length() == 0:
                self.native_mojo_version = hdr.mojo_version.copy()
                self.native_mlir_checksum = hdr.mlir_checksum.copy()

    def ensure_top_level(mut self, mut arenas: MojocArenas) -> ModuleId:
        if self.top_level_module.is_valid():
            return self.top_level_module
        var mod_id = ModuleId(UInt32(len(self.handles)))
        var top_scope = arenas.scopes.create_scope(ScopeKind.module_scope)
        var top_sym = arenas.interner.intern("__top_level__")
        var top_decl = arenas.decls.alloc_decl(
            DeclEntry(
                DeclKind.module_decl,
                DeclOriginSource.mojo_source,
                DeclResolvedness.body,
                top_sym,
                DeclId.INVALID,
                mod_id,
                ScopeId.INVALID,
                FileSpan.INVALID,
                False,
                DiagId.INVALID,
                DeclEntry.INVALID_ARENA_IDX,
                DeclEntry.INVALID_ARENA_IDX,
                0,
            )
        )
        var top_tid = arenas.types.intern(TypeKind.module_type(mod_id))
        _ = arenas.decls.set_signature(
            top_decl,
            DeclSignature(
                top_decl,
                top_tid,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                top_scope,
                True,
                TypeConvention.memory_only,
                0,
                False,
            ),
        )
        _ = arenas.decls.set_body(
            top_decl,
            DeclBody(
                top_decl,
                StmtId.INVALID,
                ExprId.INVALID,
                None,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
            ),
        )
        var spec = ModuleSpec(
            ModuleSpecKind.source_dir,
            arenas.interner.intern(""),
            top_sym,
            SliceSpan.EMPTY,
        )
        self.handles.append(
            PackageHandle(
                mod_id,
                top_decl,
                top_scope,
                SliceSpan.EMPTY,
                spec^,
                ModuleId.INVALID,
            )
        )
        self.top_level_module = mod_id
        self.top_level_scope = top_scope
        self.top_level_decl = top_decl
        self.decl_to_module[top_decl] = mod_id
        self.module_mounts[mod_id] = String("")
        return mod_id

    def push_syms(mut self, syms: ImmSpan[UInt32, _]) -> SliceSpan:
        if len(syms) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._sym_pool))
        for i in range(len(syms)):
            self._sym_pool.append(syms[i])
        return SliceSpan(start, UInt32(len(syms)))

    def push_module_ids(mut self, mods: ImmSpan[ModuleId, _]) -> SliceSpan:
        if len(mods) == 0:
            return SliceSpan.EMPTY
        var start = UInt32(len(self._mod_id_pool))
        for i in range(len(mods)):
            self._mod_id_pool.append(mods[i])
        return SliceSpan(start, UInt32(len(mods)))

    def syms_snapshot(self, span: SliceSpan) -> List[UInt32]:
        var out = List[UInt32]()
        var end = Int(span.start) + Int(span.count)
        if span.is_empty() or end > len(self._sym_pool):
            return out^
        var view = span.view(ImmSpan(self._sym_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def nested_modules_snapshot(self, mod_id: ModuleId) -> List[ModuleId]:
        var out = List[ModuleId]()
        if not mod_id.is_valid() or Int(mod_id.raw) >= len(self.handles):
            return out^
        var span = self.handles[Int(mod_id.raw)].nested_modules
        var end = Int(span.start) + Int(span.count)
        if span.is_empty() or end > len(self._mod_id_pool):
            return out^
        var view = span.view(ImmSpan(self._mod_id_pool))
        for i in range(len(view)):
            out.append(view[i])
        return out^

    def has_module(self, mod_id: ModuleId) -> Bool:
        return mod_id.is_valid() and Int(mod_id.raw) < len(self.handles)

    def get_handle(self, mod_id: ModuleId) -> PackageHandle:
        return self.handles[Int(mod_id.raw)].copy()

    def alloc_module_slot(mut self, var handle: PackageHandle) -> ModuleId:
        var mod_id = ModuleId(UInt32(len(self.handles)))
        handle.module_id = mod_id
        self.handles.append(handle^)
        return mod_id

    def add_dep_edge(mut self, from_file: FileId, to_file: FileId):
        if not from_file.is_valid() or not to_file.is_valid():
            return
        if from_file == to_file:
            return
        ref edges = self.dep_edges.setdefault(from_file, List[FileId]())
        for i in range(len(edges)):
            if edges[i] == to_file:
                return
        edges.append(to_file)


def _join_sym_dots(
    interner: StringInterner, parts: ImmSpan[UInt32, _]
) -> String:
    var out = String("")
    for i in range(len(parts)):
        if i > 0:
            out += "."
        out += String(interner.resolve_ref(parts[i]))
    return out^


def _join_mount_path(
    ns: ImmSpan[UInt32, _], pkg_sym: UInt32, interner: StringInterner
) -> String:
    var out = _join_sym_dots(interner, ns)
    var leaf = String(interner.resolve_ref(pkg_sym))
    if out.byte_length() > 0 and leaf.byte_length() > 0:
        out += "."
    out += leaf
    return out^


def _scan_dir_for_module[
    FS: FileSystemProvider
](
    fs: FS,
    dir_path: String,
    mod_name: String,
    is_inside_source_package: Bool,
    disable_prebuilt: Bool,
    mut interner: StringInterner,
) -> Optional[_DiscoveredCandidate]:
    """Scan a single directory for candidates matching `mod_name`, keeping raw filename tie-break.
    """
    if dir_path.byte_length() == 0 or fs.stat_kind(dir_path) != FsEntryKind.dir:
        return None

    var pkg_sym = interner.intern(mod_name)
    var best: Optional[_DiscoveredCandidate] = None

    var sub_dir = join(dir_path, mod_name)
    if is_source_package_dir_with_fs(fs, sub_dir):
        best = _DiscoveredCandidate(
            ModuleSpecKind.source_package,
            sub_dir.copy(),
            mod_name.copy(),
            canonicalize_or_norm_with_fs(fs, sub_dir),
            pkg_sym,
        )
    elif fs.stat_kind(sub_dir) == FsEntryKind.dir:
        best = _DiscoveredCandidate(
            ModuleSpecKind.source_dir,
            sub_dir.copy(),
            mod_name.copy(),
            canonicalize_or_norm_with_fs(fs, sub_dir),
            pkg_sym,
        )

    if not is_inside_source_package and not disable_prebuilt:
        var mojoc_name = mod_name + ".mojoc"
        var mojoc_path = join(dir_path, mojoc_name)
        if fs.stat_kind(mojoc_path) == FsEntryKind.file:
            var cand = _DiscoveredCandidate(
                ModuleSpecKind.precompiled,
                mojoc_path.copy(),
                mojoc_name^,
                canonicalize_or_norm_with_fs(fs, mojoc_path),
                pkg_sym,
            )
            if not best or takes_import_precedence(cand, best.value()):
                best = cand^

    var mojo_name = mod_name + ".mojo"
    var mojo_path = join(dir_path, mojo_name)
    if fs.stat_kind(mojo_path) == FsEntryKind.file:
        var cand = _DiscoveredCandidate(
            ModuleSpecKind.source_module,
            mojo_path.copy(),
            mojo_name^,
            canonicalize_or_norm_with_fs(fs, mojo_path),
            pkg_sym,
        )
        if not best or takes_import_precedence(cand, best.value()):
            best = cand^

    var fire_name = mod_name + ".🔥"
    var fire_path = join(dir_path, fire_name)
    if fs.stat_kind(fire_path) == FsEntryKind.file:
        var cand = _DiscoveredCandidate(
            ModuleSpecKind.source_module,
            fire_path.copy(),
            fire_name^,
            canonicalize_or_norm_with_fs(fs, fire_path),
            pkg_sym,
        )
        if not best or takes_import_precedence(cand, best.value()):
            best = cand^

    return best^


def _classify_mpkg_or_mlir_diag_code(err_msg: String) -> String:
    if "Mojo precompiled file is incompatible" in err_msg:
        return String("mpkg-incompatible-version")
    if "invalid magic bytes" in err_msg:
        return String("mpkg-invalid-magic")
    if (
        "invalid header size" in err_msg
        or "invalid version encoding" in err_msg
        or "invalid checksum encoding" in err_msg
        or "invalid Mojo precompiled file" in err_msg
    ):
        return String("mpkg-invalid-header-size")
    if (
        "failed to decompress Mojo precompiled file" in err_msg
        or "libzstd" in err_msg
    ):
        return String("mpkg-zstd-error")
    if "magic" in err_msg:
        return String("mlir-invalid-magic")
    if "unsupported MLIR bytecode version" in err_msg or "version" in err_msg:
        return String("mlir-unsupported-version")
    return String("mlir-decode-error")


struct PackageProvider:
    """Stateless pure-query module discovery, loading, and namespace resolution (01 §7.2, 02 §4).
    """

    @staticmethod
    def build_search_dirs(
        pg: PackageGraphArena,
        files: SourceFileTable,
        working_dir_override: String = "",
    ) -> List[String]:
        var empty = List[String]()
        return PackageProvider.build_search_dirs_with_roots(
            pg, files, working_dir_override, ImmSpan(empty)
        )

    @staticmethod
    def build_search_dirs_with_roots(
        pg: PackageGraphArena,
        files: SourceFileTable,
        working_dir_override: String,
        extra_search_roots: ImmSpan[String, _],
    ) -> List[String]:
        """Search directory order: auto_import_dirs (-I) -> working_dir -> include_dirs.
        """
        var dirs = List[String]()
        for i in range(len(pg.auto_import_dirs)):
            var d = pg.auto_import_dirs[i]
            if d.byte_length() > 0:
                dirs.append(d.copy())
        for i in range(len(extra_search_roots)):
            var d = extra_search_roots[i]
            if d.byte_length() > 0:
                dirs.append(d.copy())

        var work = working_dir_override.copy()
        if work.byte_length() == 0:
            if pg.main_file_id.is_valid() and files.has_file(pg.main_file_id):
                var main_p = files.path_of(pg.main_file_id)
                var main_dir = dirname(main_p)
                if main_dir.byte_length() == 0:
                    main_dir = String(".")
                work = outside_source_packages_with_fs(
                    files.fs, canonicalize_or_norm_with_fs(files.fs, main_dir)
                )
            else:
                work = outside_source_packages_with_fs(files.fs, files.fs.cwd())
        else:
            work = outside_source_packages_with_fs(
                files.fs, canonicalize_or_norm_with_fs(files.fs, work)
            )
        if work.byte_length() > 0:
            dirs.append(work^)

        for i in range(len(pg.include_dirs)):
            var d = pg.include_dirs[i]
            if d.byte_length() > 0:
                dirs.append(d.copy())
        return dirs^

    @staticmethod
    def collect_namespace_portions_with_fs[
        FS: FileSystemProvider
    ](
        fs: FS,
        search_dirs: ImmSpan[String, _],
        namespace_parts: ImmSpan[UInt32, _],
        interner: StringInterner,
    ) -> List[String]:
        """Gather deduplicated SourceDir portion directories across all search roots (02 §4.2).
        """
        var portions = List[String]()
        var seen_canon = Dict[String, Bool]()

        for i in range(len(search_dirs)):
            var root = search_dirs[i]
            if root.byte_length() == 0 or fs.stat_kind(root) != FsEntryKind.dir:
                continue
            if is_source_package_dir_with_fs(fs, root):
                continue
            var cur = root.copy()
            var valid = True
            for j in range(len(namespace_parts)):
                var seg = String(interner.resolve_ref(namespace_parts[j]))
                cur = join(cur, seg)
                if fs.stat_kind(
                    cur
                ) != FsEntryKind.dir or is_source_package_dir_with_fs(fs, cur):
                    valid = False
                    break
            if not valid:
                continue
            var canon = canonicalize_or_norm_with_fs(fs, cur)
            if canon in seen_canon:
                continue
            seen_canon[canon] = True
            portions.append(cur^)
        return portions^

    @staticmethod
    def collect_namespace_portions(
        search_dirs: ImmSpan[String, _],
        namespace_parts: ImmSpan[UInt32, _],
        interner: StringInterner,
    ) -> List[String]:
        """Gather deduplicated SourceDir portion directories across all search roots (02 §4.2).
        """
        return PackageProvider.collect_namespace_portions_with_fs(
            OsFileSystem(), search_dirs, namespace_parts, interner
        )

    @staticmethod
    def resolve_namespace_sub_module_with_fs[
        FS: FileSystemProvider
    ](
        fs: FS,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        portions: ImmSpan[String, _],
        sub_name: String,
        disable_prebuilt: Bool,
        import_loc: FileSpan = FileSpan.INVALID,
        emit_errors: Bool = True,
    ) -> Tuple[Optional[_DiscoveredCandidate], Bool]:
        """Resolve `sub_name` across SourceDir portions; returns (candidate, was_ambiguous).
        """
        var closed_cands = List[_DiscoveredCandidate]()
        var seen_closed_canon = Dict[String, Bool]()
        var dir_cands = List[_DiscoveredCandidate]()

        for i in range(len(portions)):
            var cand_opt = _scan_dir_for_module(
                fs,
                portions[i],
                sub_name,
                False,
                disable_prebuilt,
                arenas.interner,
            )
            if not cand_opt:
                continue
            var cand = cand_opt.value().copy()
            if cand.kind == ModuleSpecKind.source_dir:
                dir_cands.append(cand^)
            else:
                if cand.canonical_path not in seen_closed_canon:
                    seen_closed_canon[cand.canonical_path] = True
                    closed_cands.append(cand^)

        if len(closed_cands) >= 2:
            if emit_errors:
                # Sort deterministically by raw_path / canonical_path for diagnostic stability
                var paths = List[String](capacity=len(closed_cands))
                for i in range(len(closed_cands)):
                    paths.append(closed_cands[i].raw_path.copy())
                sort(paths)
                var msg = String("ambiguous import '", sub_name, "': found ")
                for i in range(len(paths)):
                    if i > 0:
                        msg += ", "
                    msg += "'" + paths[i] + "'"
                _ = diag.emit("import-ambiguous", import_loc, msg)
            return (None, True)

        if len(closed_cands) == 1:
            return (closed_cands[0].copy(), False)

        if len(dir_cands) > 0:
            var best = dir_cands[0].copy()
            for i in range(1, len(dir_cands)):
                if takes_import_precedence(dir_cands[i], best):
                    best = dir_cands[i].copy()
            return (best^, False)

        return (None, False)

    @staticmethod
    def resolve_namespace_sub_module(
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        portions: ImmSpan[String, _],
        sub_name: String,
        disable_prebuilt: Bool,
        import_loc: FileSpan = FileSpan.INVALID,
        emit_errors: Bool = True,
    ) -> Tuple[Optional[_DiscoveredCandidate], Bool]:
        return PackageProvider.resolve_namespace_sub_module_with_fs(
            OsFileSystem(),
            arenas,
            diag,
            portions,
            sub_name,
            disable_prebuilt,
            import_loc,
            emit_errors,
        )

    @staticmethod
    def try_resolve_module_spec(
        mut pg: PackageGraphArena,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        files: SourceFileTable,
        import_path: ImmSpan[UInt32, _],
        working_dir_sym: UInt32,
        search_roots: ImmSpan[UInt32, _],
        import_loc: FileSpan = FileSpan.INVALID,
        is_inside_pkg: Bool = False,
    ) -> Tuple[Optional[ModuleSpec], Bool]:
        """Resolve import_path components to a ModuleSpec; returns (spec_opt, emitted_diagnostic).
        """
        if len(import_path) == 0:
            return (None, False)

        var work_dir = String(
            arenas.interner.resolve_ref(working_dir_sym)
        ) if working_dir_sym != 0 else String("")
        var extra_roots = List[String](capacity=len(search_roots))
        for i in range(len(search_roots)):
            extra_roots.append(
                String(arenas.interner.resolve_ref(search_roots[i]))
            )
        var search_dirs = PackageProvider.build_search_dirs_with_roots(
            pg, files, work_dir, ImmSpan(extra_roots)
        )
        var fallback_start_idx = len(search_dirs) - len(pg.include_dirs)

        var head_name = String(arenas.interner.resolve_ref(import_path[0]))
        var best_closed: Optional[_DiscoveredCandidate] = None
        var best_closed_idx = -1
        var first_source_dir: Optional[_DiscoveredCandidate] = None

        for i in range(len(search_dirs)):
            var root = search_dirs[i]
            if not is_inside_pkg and is_source_package_dir_with_fs(
                files.fs, root
            ):
                continue
            var cand_opt = _scan_dir_for_module(
                files.fs,
                root,
                head_name,
                is_inside_pkg,
                pg.disable_prebuilt_packages,
                arenas.interner,
            )
            if not cand_opt:
                continue
            var cand = cand_opt.value().copy()
            if cand.kind == ModuleSpecKind.source_dir:
                if not first_source_dir:
                    first_source_dir = cand^
            else:
                best_closed = cand^
                best_closed_idx = i
                break

        var winning_opt: Optional[_DiscoveredCandidate] = None
        if best_closed:
            winning_opt = best_closed.value().copy()
        elif first_source_dir:
            winning_opt = first_source_dir.value().copy()

        if not winning_opt:
            return (None, False)

        var cur = winning_opt.value().copy()
        var ns_parts = List[UInt32]()

        if cur.kind == ModuleSpecKind.precompiled:
            var from_fallback = (
                best_closed_idx >= fallback_start_idx
                and pg.bundled_std_mojoc_path.byte_length() > 0
                and cur.canonical_path == pg.bundled_std_mojoc_path
            )
            pg.resolved_from_fallback_std[cur.canonical_path] = from_fallback

        if len(import_path) == 1:
            var spec = ModuleSpec(
                cur.kind,
                arenas.interner.intern(cur.canonical_path),
                import_path[0],
                SliceSpan.EMPTY,
            )
            return (spec^, False)

        # Multi-segment traversal for len(import_path) > 1
        var inside_source_pkg = cur.kind == ModuleSpecKind.source_package
        for seg_idx in range(1, len(import_path)):
            var seg_sym = import_path[seg_idx]
            var seg_name = String(arenas.interner.resolve_ref(seg_sym))

            if cur.kind == ModuleSpecKind.source_dir and not inside_source_pkg:
                ns_parts.append(import_path[seg_idx - 1])
                var portions = (
                    PackageProvider.collect_namespace_portions_with_fs(
                        files.fs,
                        ImmSpan(search_dirs),
                        ImmSpan(ns_parts),
                        arenas.interner,
                    )
                )
                var sub_res = (
                    PackageProvider.resolve_namespace_sub_module_with_fs(
                        files.fs,
                        arenas,
                        diag,
                        ImmSpan(portions),
                        seg_name,
                        pg.disable_prebuilt_packages,
                        import_loc,
                    )
                )
                if sub_res[1]:
                    return (None, True)
                if not sub_res[0]:
                    return (None, False)
                cur = sub_res[0].value().copy()
                if cur.kind == ModuleSpecKind.source_package:
                    inside_source_pkg = True
                elif cur.kind == ModuleSpecKind.precompiled:
                    pg.resolved_from_fallback_std[cur.canonical_path] = False
            elif (
                cur.kind == ModuleSpecKind.source_package
                or cur.kind == ModuleSpecKind.source_dir
            ):
                if cur.kind == ModuleSpecKind.source_package:
                    inside_source_pkg = True
                var sub_res = _scan_dir_for_module(
                    files.fs,
                    cur.raw_path,
                    seg_name,
                    True,  # is_inside_source_package: always ignore .mojoc!
                    pg.disable_prebuilt_packages,
                    arenas.interner,
                )
                if not sub_res:
                    return (None, False)
                cur = sub_res.value().copy()
            elif cur.kind == ModuleSpecKind.precompiled:
                # Dotted import inside a .mojoc package: return root precompiled spec
                # and let PackageProvider/DeclMaterializer traverse nested_modules.
                var spec = ModuleSpec(
                    cur.kind,
                    arenas.interner.intern(cur.canonical_path),
                    cur.package_name_sym,
                    pg.push_syms(ImmSpan(ns_parts)),
                )
                return (spec^, False)
            else:
                # Cannot traverse inside a source_module
                var parent_name = String(
                    arenas.interner.resolve_ref(import_path[seg_idx - 1])
                )
                var msg = String(
                    "'",
                    parent_name,
                    (
                        "' is a module, not a package; it has no nested module"
                        " or package '"
                    ),
                    seg_name,
                    "'",
                )
                _ = diag.emit("import-not-a-package", import_loc, msg)
                return (None, True)

        var spec = ModuleSpec(
            cur.kind,
            arenas.interner.intern(cur.canonical_path),
            import_path[len(import_path) - 1],
            pg.push_syms(ImmSpan(ns_parts)),
        )
        return (spec^, False)

    @staticmethod
    def resolve_module_spec(
        mut pg: PackageGraphArena,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        files: SourceFileTable,
        import_path: ImmSpan[UInt32, _],
        working_dir_sym: UInt32,
        search_roots: ImmSpan[UInt32, _],
    ) raises -> ModuleSpec:
        """Canonical 01 §7.2 PackageProvider.resolve_module_spec boundary."""
        var res = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            import_path,
            working_dir_sym,
            search_roots,
            FileSpan.INVALID,
            False,
        )
        if not res[0]:
            var full_name = _join_sym_dots(arenas.interner, import_path)
            raise Error(t"unable to locate module '{full_name}'")
        return res[0].value().copy()

    @staticmethod
    def resolve_module_spec(
        mut pg: PackageGraphArena,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        files: SourceFileTable,
        import_path: ImmSpan[UInt32, _],
    ) raises -> ModuleSpec:
        var empty = List[UInt32]()
        return PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, import_path, 0, ImmSpan(empty)
        )

    @staticmethod
    def resolve_spec_in_dir_with_fs[
        FS: FileSystemProvider
    ](
        fs: FS,
        mut pg: PackageGraphArena,
        mut arenas: MojocArenas,
        dir_path: String,
        sub_name: String,
        is_inside_pkg: Bool,
    ) -> Optional[ModuleSpec]:
        """Resolve a single child name inside an explicit directory via `fs`."""
        var cand_opt = _scan_dir_for_module(
            fs,
            dir_path,
            sub_name,
            is_inside_pkg,
            pg.disable_prebuilt_packages,
            arenas.interner,
        )
        if not cand_opt:
            return None
        var cand = cand_opt.value().copy()
        return ModuleSpec(
            cand.kind,
            arenas.interner.intern(cand.canonical_path),
            cand.package_name_sym,
            SliceSpan.EMPTY,
        )

    @staticmethod
    def resolve_spec_in_dir(
        mut pg: PackageGraphArena,
        mut arenas: MojocArenas,
        dir_path: String,
        sub_name: String,
        is_inside_pkg: Bool,
    ) -> Optional[ModuleSpec]:
        """Resolve a single child name inside an explicit directory (for submodules).
        """
        return PackageProvider.resolve_spec_in_dir_with_fs(
            OsFileSystem(), pg, arenas, dir_path, sub_name, is_inside_pkg
        )

    @staticmethod
    def _populate_mojoc_package_handle(
        mut pg: PackageGraphArena,
        mut mojoc_mat: MojocMaterializer,
        mut arenas: MojocArenas,
        mod_id: ModuleId,
        pkg_decl: DeclId,
        canon_path: String,
        mount_ns_parts: List[UInt32],
    ) raises -> Tuple[ScopeId, SliceSpan]:
        """Materialize immediate lit.package children to fill init_scope & nested_modules.
        """
        mojoc_mat.materialize_mojoc_body(pkg_decl, arenas)
        var body = arenas.decls.get_body(pkg_decl).copy()
        var ch_view = arenas.decls.decl_ids_view(body.child_decls)
        var ch_list = List[DeclId](capacity=len(ch_view))
        for i in range(len(ch_view)):
            ch_list.append(ch_view[i])

        var init_scope = ScopeId.INVALID
        var nested = List[ModuleId]()
        var pkg_mount = pg.module_mounts.find(mod_id).or_else(String(""))
        var canon_sym = arenas.interner.intern(canon_path)

        for i in range(len(ch_list)):
            var cd = ch_list[i]
            var ce = arenas.decls.get_entry(cd).copy()
            if ce.kind == DeclKind.file_module_decl:
                var cname = String(arenas.interner.resolve_ref(ce.name_sym))
                if cname == "__init__":
                    mojoc_mat.resolve_mojoc_signature(cd, arenas)
                    init_scope = arenas.decls.get_signature(cd).members_scope
                    pg.init_decl_of_package[mod_id] = cd
                    pg.decl_to_module[cd] = mod_id
                else:
                    var child_spec = ModuleSpec(
                        ModuleSpecKind.precompiled,
                        canon_sym,
                        ce.name_sym,
                        pg.push_syms(ImmSpan(mount_ns_parts)),
                    )
                    var child_mod = pg.alloc_module_slot(
                        PackageHandle(
                            ModuleId.INVALID,
                            cd,
                            ScopeId.INVALID,
                            SliceSpan.EMPTY,
                            child_spec^,
                            ModuleId.INVALID,
                        )
                    )
                    pg.module_parent[child_mod] = mod_id
                    pg.decl_to_module[cd] = child_mod
                    var child_mount = (
                        String(pkg_mount, ".", cname) if pkg_mount.byte_length()
                        > 0 else cname.copy()
                    )
                    pg.module_mounts[child_mod] = child_mount^
                    if mod_id in pg.archive_idx_of_module:
                        pg.archive_idx_of_module[
                            child_mod
                        ] = pg.archive_idx_of_module[mod_id]
                    nested.append(child_mod)
            elif ce.kind == DeclKind.package_decl:
                var cname = String(arenas.interner.resolve_ref(ce.name_sym))
                var child_spec = ModuleSpec(
                    ModuleSpecKind.precompiled,
                    canon_sym,
                    ce.name_sym,
                    pg.push_syms(ImmSpan(mount_ns_parts)),
                )
                var child_mod = pg.alloc_module_slot(
                    PackageHandle(
                        ModuleId.INVALID,
                        cd,
                        ScopeId.INVALID,
                        SliceSpan.EMPTY,
                        child_spec^,
                        ModuleId.INVALID,
                    )
                )
                pg.module_parent[child_mod] = mod_id
                pg.decl_to_module[cd] = child_mod
                pg.is_source_pkg_dir_by_module[child_mod] = True
                var child_mount = (
                    String(pkg_mount, ".", cname) if pkg_mount.byte_length()
                    > 0 else cname.copy()
                )
                pg.module_mounts[child_mod] = child_mount^
                if mod_id in pg.archive_idx_of_module:
                    pg.archive_idx_of_module[
                        child_mod
                    ] = pg.archive_idx_of_module[mod_id]
                nested.append(child_mod)

        var nested_span = pg.push_module_ids(ImmSpan(nested))
        pg.handles[Int(mod_id.raw)].init_scope = init_scope
        pg.handles[Int(mod_id.raw)].nested_modules = nested_span
        pg.mojoc_package_populated[mod_id] = True
        return (init_scope, nested_span)

    @staticmethod
    def ensure_mojoc_package_populated(
        mut pg: PackageGraphArena,
        mut mojoc_mat: MojocMaterializer,
        mut arenas: MojocArenas,
        mod_id: ModuleId,
    ) raises:
        """Lazily populate init_scope & nested_modules for a nested .mojoc package.
        """
        if not pg.has_module(mod_id):
            return
        if mod_id in pg.mojoc_package_populated:
            return
        var h = pg.get_handle(mod_id)
        if h.spec.kind != ModuleSpecKind.precompiled:
            return
        var root_decl = h.root_decl
        if not root_decl.is_valid():
            return
        if arenas.decls.get_entry(root_decl).kind != DeclKind.package_decl:
            return
        var canon_path = String(
            arenas.interner.resolve_ref(h.spec.canonical_path_sym)
        )
        var ns_parts = pg.syms_snapshot(h.spec.namespace_path)
        ns_parts.append(h.spec.package_name_sym)
        _ = PackageProvider._populate_mojoc_package_handle(
            pg, mojoc_mat, arenas, mod_id, root_decl, canon_path, ns_parts
        )

    @staticmethod
    def ensure_mojoc_file_module_init_scope(
        mut pg: PackageGraphArena,
        mut mojoc_mat: MojocMaterializer,
        mut arenas: MojocArenas,
        mod_id: ModuleId,
    ) raises -> ScopeId:
        """Ensure init_scope is populated for a .mojoc file_module_decl."""
        if not pg.has_module(mod_id):
            return ScopeId.INVALID
        var h = pg.get_handle(mod_id)
        if h.init_scope.is_valid():
            return h.init_scope
        if (
            h.spec.kind != ModuleSpecKind.precompiled
            or not h.root_decl.is_valid()
        ):
            return ScopeId.INVALID
        var entry = arenas.decls.get_entry(h.root_decl).copy()
        if entry.kind == DeclKind.file_module_decl:
            mojoc_mat.resolve_mojoc_signature(h.root_decl, arenas)
            var scope = arenas.decls.get_signature(h.root_decl).members_scope
            pg.handles[Int(mod_id.raw)].init_scope = scope
            return scope
        if entry.kind == DeclKind.package_decl:
            PackageProvider.ensure_mojoc_package_populated(
                pg, mojoc_mat, arenas, mod_id
            )
            return pg.handles[Int(mod_id.raw)].init_scope
        return ScopeId.INVALID

    @staticmethod
    def _create_erroneous_module_handle(
        mut pg: PackageGraphArena,
        mut arenas: MojocArenas,
        spec: ModuleSpec,
        diag_id: DiagId,
    ) -> PackageHandle:
        var mod_id = pg.alloc_module_slot(
            PackageHandle(
                ModuleId.INVALID,
                DeclId.INVALID,
                ScopeId.INVALID,
                SliceSpan.EMPTY,
                spec.copy(),
                ModuleId.INVALID,
            )
        )
        pg.is_erroneous_module[mod_id] = diag_id
        return pg.get_handle(mod_id)

    @staticmethod
    def _scan_source_package_children(
        mut pg: PackageGraphArena,
        mut arenas: MojocArenas,
        mut files: SourceFileTable,
        pkg_mod: ModuleId,
        pkg_dir: String,
        pkg_decl: DeclId,
        pkg_scope: ScopeId,
        parent_ns: List[UInt32],
        pkg_mount: String,
    ) -> SliceSpan:
        var entries: List[String]
        try:
            entries = files.fs.list_dir(pkg_dir)
        except:
            return SliceSpan.EMPTY
        sort(entries)

        var child_mods = List[ModuleId]()
        var seen_names = Dict[String, Bool]()
        for i in range(len(entries)):
            var name = entries[i]
            if (
                _is_init_filename(name)
                or name.startswith(".")
                or name == "__pycache__"
            ):
                continue
            var full = join(pkg_dir, name)
            var child_name: String
            var is_pkg_or_dir = False
            var is_sub_pkg = False

            var kind = files.fs.stat_kind(full)
            if kind == FsEntryKind.dir:
                child_name = name.copy()
                is_pkg_or_dir = True
                is_sub_pkg = is_source_package_dir_with_fs(files.fs, full)
            elif kind == FsEntryKind.file and _is_mojo_source_file(name):
                child_name = _strip_mojo_extension(name)
            else:
                continue

            if child_name.byte_length() == 0 or child_name in seen_names:
                continue
            seen_names[child_name] = True

            var child_sym = arenas.interner.intern(child_name)
            var canon = canonicalize_or_norm_with_fs(files.fs, full)
            var canon_sym = arenas.interner.intern(canon)
            var child_mount = (
                String(pkg_mount, ".", child_name) if pkg_mount.byte_length()
                > 0 else child_name.copy()
            )
            var ns_span = pg.push_syms(ImmSpan(parent_ns))

            if is_pkg_or_dir:
                var kind = (
                    ModuleSpecKind.source_package if is_sub_pkg else ModuleSpecKind.source_dir
                )
                var child_spec = ModuleSpec(kind, canon_sym, child_sym, ns_span)
                var child_mod = pg.alloc_module_slot(
                    PackageHandle(
                        ModuleId.INVALID,
                        DeclId.INVALID,
                        ScopeId.INVALID,
                        SliceSpan.EMPTY,
                        child_spec^,
                        ModuleId.INVALID,
                    )
                )
                pg.module_parent[child_mod] = pkg_mod
                pg.raw_path_by_module[child_mod] = full.copy()
                pg.module_mounts[child_mod] = child_mount^
                if is_sub_pkg:
                    pg.is_source_pkg_dir_by_module[child_mod] = True
                child_mods.append(child_mod)
            else:
                var child_spec = ModuleSpec(
                    ModuleSpecKind.source_module, canon_sym, child_sym, ns_span
                )
                var child_mod = pg.alloc_module_slot(
                    PackageHandle(
                        ModuleId.INVALID,
                        DeclId.INVALID,
                        ScopeId.INVALID,
                        SliceSpan.EMPTY,
                        child_spec^,
                        ModuleId.INVALID,
                    )
                )
                pg.module_parent[child_mod] = pkg_mod
                pg.raw_path_by_module[child_mod] = full.copy()
                pg.module_mounts[child_mod] = child_mount^
                child_mods.append(child_mod)

        return pg.push_module_ids(ImmSpan(child_mods))

    @staticmethod
    def ensure_source_child_loaded(
        mut pg: PackageGraphArena,
        mut mojoc_mat: MojocMaterializer,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        mut files: SourceFileTable,
        child_mod: ModuleId,
        import_loc: FileSpan = FileSpan.INVALID,
    ) raises -> PackageHandle:
        """Lazily allocate DeclEntry / FileId for a placeholder child module of a source_package.
        """
        if not pg.has_module(child_mod):
            return PackageHandle(
                ModuleId.INVALID,
                DeclId.INVALID,
                ScopeId.INVALID,
                SliceSpan.EMPTY,
                ModuleSpec(ModuleSpecKind.source_module, 0, 0, SliceSpan.EMPTY),
                ModuleId.INVALID,
            )
        var h = pg.get_handle(child_mod)
        if h.root_decl.is_valid() or h.alias_of.is_valid():
            return h^

        var canon_path = String(
            arenas.interner.resolve_ref(h.spec.canonical_path_sym)
        )
        if h.spec.kind == ModuleSpecKind.source_dir:
            var child_mount = pg.module_mounts.find(child_mod).or_else(
                String("")
            )
            if child_mount.byte_length() > 0:
                if case .some(existing_ns_mod) = pg.namespace_to_module.find(
                    child_mount
                ):
                    if existing_ns_mod != child_mod:
                        var existing_h = pg.get_handle(existing_ns_mod)
                        pg.handles[
                            Int(child_mod.raw)
                        ].root_decl = existing_h.root_decl
                        pg.handles[
                            Int(child_mod.raw)
                        ].init_scope = existing_h.init_scope
                        pg.handles[
                            Int(child_mod.raw)
                        ].nested_modules = existing_h.nested_modules
                        pg.handles[
                            Int(child_mod.raw)
                        ].alias_of = existing_ns_mod
                        return pg.get_handle(child_mod)
        elif canon_path.byte_length() > 0:
            if case .some(existing_mod) = pg.canonical_to_module.find(
                canon_path
            ):
                if existing_mod != child_mod:
                    var existing_h = pg.get_handle(existing_mod)
                    pg.handles[
                        Int(child_mod.raw)
                    ].root_decl = existing_h.root_decl
                    pg.handles[
                        Int(child_mod.raw)
                    ].init_scope = existing_h.init_scope
                    pg.handles[
                        Int(child_mod.raw)
                    ].nested_modules = existing_h.nested_modules
                    pg.handles[Int(child_mod.raw)].alias_of = existing_mod
                    if existing_mod in pg.file_of_module:
                        pg.file_of_module[child_mod] = pg.file_of_module[
                            existing_mod
                        ]
                    if existing_mod in pg.init_decl_of_package:
                        pg.init_decl_of_package[
                            child_mod
                        ] = pg.init_decl_of_package[existing_mod]
                    return pg.get_handle(child_mod)

        var parent_mod = pg.module_parent.find(child_mod).or_else(
            pg.top_level_module
        )
        var ns_parts = pg.syms_snapshot(h.spec.namespace_path)
        var loaded = PackageProvider._populate_source_module_slot(
            pg,
            mojoc_mat,
            arenas,
            diag,
            files,
            child_mod,
            h.spec,
            ImmSpan(ns_parts),
            import_loc,
            parent_mod,
        )
        return loaded^

    @staticmethod
    def _populate_source_module_slot(
        mut pg: PackageGraphArena,
        mut mojoc_mat: MojocMaterializer,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        mut files: SourceFileTable,
        mod_id: ModuleId,
        spec: ModuleSpec,
        mount_namespace: ImmSpan[UInt32, _],
        import_loc: FileSpan,
        parent_mod: ModuleId,
    ) raises -> PackageHandle:
        var canon_path = String(
            arenas.interner.resolve_ref(spec.canonical_path_sym)
        )
        var raw_path = pg.raw_path_by_module.find(mod_id).or_else(
            canon_path.copy()
        )
        var mount_str = _join_mount_path(
            mount_namespace, spec.package_name_sym, arenas.interner
        )
        var parent_decl = pg.top_level_decl
        var parent_scope = pg.top_level_scope
        if pg.has_module(parent_mod):
            var ph = pg.get_handle(parent_mod)
            if ph.root_decl.is_valid():
                parent_decl = ph.root_decl
                if arenas.decls.has_signature(parent_decl):
                    parent_scope = arenas.decls.get_signature(
                        parent_decl
                    ).members_scope

        if spec.kind == ModuleSpecKind.source_package:
            var pkg_scope = arenas.scopes.create_scope(
                ScopeKind.package_scope, parent_scope
            )
            var pkg_decl = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.package_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.signature,
                    spec.package_name_sym,
                    parent_decl,
                    mod_id,
                    parent_scope,
                    FileSpan.INVALID,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            var mod_tid = arenas.types.intern(TypeKind.module_type(mod_id))
            _ = arenas.decls.set_signature(
                pkg_decl,
                DeclSignature(
                    pkg_decl,
                    mod_tid,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    pkg_scope,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            arenas.scopes.bind(parent_scope, spec.package_name_sym, pkg_decl)
            pg.decl_to_module[pkg_decl] = mod_id
            pg.is_source_pkg_dir_by_module[mod_id] = True
            pg.canonical_to_module[canon_path] = mod_id
            pg.canonical_import_locs[mod_id] = import_loc
            pg.module_mounts[mod_id] = mount_str.copy()
            if mount_str == "std" or mount_str == "builtin":
                arenas.std_symbols.mounted = True

            var init_scope = ScopeId.INVALID
            if case .some(init_path) = _find_init_file_in_dir_with_fs(
                files.fs, raw_path
            ):
                var init_fid = files.open_file_from_disk(
                    init_path, mod_id, arenas.interner
                )
                var init_sym = StringInterner.SYM_INIT
                var init_decl = arenas.decls.alloc_decl(
                    DeclEntry(
                        DeclKind.file_module_decl,
                        DeclOriginSource.mojo_source,
                        DeclResolvedness.unparsed,
                        init_sym,
                        pkg_decl,
                        mod_id,
                        pkg_scope,
                        FileSpan(
                            init_fid,
                            0,
                            UInt32(
                                files.entries[
                                    Int(init_fid.raw)
                                ].text.byte_length()
                            ),
                        ),
                        False,
                        DiagId.INVALID,
                        DeclEntry.INVALID_ARENA_IDX,
                        DeclEntry.INVALID_ARENA_IDX,
                        0,
                    )
                )
                init_scope = arenas.scopes.create_scope(
                    ScopeKind.module_scope, pkg_scope, init_decl
                )
                _ = arenas.decls.set_signature(
                    init_decl,
                    DeclSignature(
                        init_decl,
                        mod_tid,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        SliceSpan.EMPTY,
                        init_scope,
                        True,
                        TypeConvention.memory_only,
                        0,
                        False,
                    ),
                )
                arenas.decls.set_resolvedness(
                    init_decl, DeclResolvedness.signature
                )
                pg.init_decl_of_package[mod_id] = init_decl
                pg.file_of_decl[init_decl] = init_fid
                pg.file_of_decl[pkg_decl] = init_fid
                pg.file_of_module[mod_id] = init_fid
                pg.decl_to_module[init_decl] = mod_id

            var child_ns = List[UInt32]()
            for i in range(len(mount_namespace)):
                child_ns.append(mount_namespace[i])
            child_ns.append(spec.package_name_sym)
            var nested_span = PackageProvider._scan_source_package_children(
                pg,
                arenas,
                files,
                mod_id,
                raw_path,
                pkg_decl,
                pkg_scope,
                child_ns,
                mount_str,
            )

            pg.handles[Int(mod_id.raw)].root_decl = pkg_decl
            pg.handles[Int(mod_id.raw)].init_scope = init_scope
            pg.handles[Int(mod_id.raw)].nested_modules = nested_span
            return pg.get_handle(mod_id)

        elif spec.kind == ModuleSpecKind.source_module:
            var fid = files.open_file_from_disk(
                raw_path, mod_id, arenas.interner
            )
            var fspan = FileSpan(
                fid, 0, UInt32(files.entries[Int(fid.raw)].text.byte_length())
            )
            var file_decl = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.file_module_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.unparsed,
                    spec.package_name_sym,
                    parent_decl,
                    mod_id,
                    parent_scope,
                    fspan,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            var mod_scope = arenas.scopes.create_scope(
                ScopeKind.module_scope, parent_scope, file_decl
            )
            var mod_tid = arenas.types.intern(TypeKind.module_type(mod_id))
            _ = arenas.decls.set_signature(
                file_decl,
                DeclSignature(
                    file_decl,
                    mod_tid,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    mod_scope,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            arenas.decls.set_resolvedness(file_decl, DeclResolvedness.signature)
            arenas.scopes.bind(parent_scope, spec.package_name_sym, file_decl)

            pg.decl_to_module[file_decl] = mod_id
            pg.file_of_decl[file_decl] = fid
            pg.file_of_module[mod_id] = fid
            pg.canonical_to_module[canon_path] = mod_id
            pg.canonical_import_locs[mod_id] = import_loc
            if mount_str == "std" or mount_str == "builtin":
                arenas.std_symbols.mounted = True
            pg.module_mounts[mod_id] = mount_str^
            pg.handles[Int(mod_id.raw)].root_decl = file_decl
            pg.handles[Int(mod_id.raw)].init_scope = mod_scope
            pg.handles[Int(mod_id.raw)].nested_modules = SliceSpan.EMPTY
            return pg.get_handle(mod_id)

        else:
            # source_dir inside a source_package (or top-level namespace dir)
            var ns_scope = arenas.scopes.create_scope(
                ScopeKind.package_scope, parent_scope
            )
            var ns_decl = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.package_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.body,
                    spec.package_name_sym,
                    parent_decl,
                    mod_id,
                    parent_scope,
                    FileSpan.INVALID,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            var mod_tid = arenas.types.intern(TypeKind.module_type(mod_id))
            _ = arenas.decls.set_signature(
                ns_decl,
                DeclSignature(
                    ns_decl,
                    mod_tid,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ns_scope,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                ),
            )
            _ = arenas.decls.set_body(
                ns_decl,
                DeclBody(
                    ns_decl,
                    StmtId.INVALID,
                    ExprId.INVALID,
                    None,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                ),
            )
            pg.decl_to_module[ns_decl] = mod_id
            pg.module_mounts[mod_id] = mount_str.copy()
            if mount_str == "std" or mount_str == "builtin":
                arenas.std_symbols.mounted = True
            var child_ns = List[UInt32]()
            for i in range(len(mount_namespace)):
                child_ns.append(mount_namespace[i])
            child_ns.append(spec.package_name_sym)

            var search_dirs = PackageProvider.build_search_dirs(pg, files)
            var portions: List[String]
            if files.fs.stat_kind(
                raw_path
            ) == FsEntryKind.dir and not is_source_package_dir_with_fs(
                files.fs, raw_path
            ):
                portions = PackageProvider.collect_namespace_portions_with_fs(
                    files.fs,
                    ImmSpan(search_dirs),
                    ImmSpan(child_ns),
                    arenas.interner,
                )
                if len(portions) == 0:
                    portions.append(raw_path.copy())
            else:
                portions = List[String]()
                if files.fs.stat_kind(raw_path) == FsEntryKind.dir:
                    portions.append(raw_path.copy())
            pg.source_dir_portions[mod_id] = portions.copy()

            # Discover merged children across portions (emitting ambiguity error on conflicts)
            var seen_child_names = Dict[String, Bool]()
            var all_child_names = List[String]()
            for pi in range(len(portions)):
                try:
                    var ents = files.fs.list_dir(portions[pi])
                    for ei in range(len(ents)):
                        var en = ents[ei]
                        if en.startswith(".") or en == "__pycache__":
                            continue
                        var ep = join(portions[pi], en)
                        var ep_kind = files.fs.stat_kind(ep)
                        var cname = String("")
                        if ep_kind == FsEntryKind.dir:
                            cname = en.copy()
                        elif (
                            ep_kind == FsEntryKind.file
                            and _is_mojo_source_file(en)
                        ):
                            cname = _strip_mojo_extension(en)
                        elif (
                            ep_kind == FsEntryKind.file
                            and en.endswith(".mojoc")
                            and not pg.disable_prebuilt_packages
                        ):
                            cname = String(en[byte = 0 : en.byte_length() - 6])
                        if (
                            cname.byte_length() > 0
                            and cname not in seen_child_names
                        ):
                            seen_child_names[cname] = True
                            all_child_names.append(cname^)
                except:
                    pass
            sort(all_child_names)

            var child_mods = List[ModuleId]()
            for ci in range(len(all_child_names)):
                var cname = all_child_names[ci]
                var sub_res = (
                    PackageProvider.resolve_namespace_sub_module_with_fs(
                        files.fs,
                        arenas,
                        diag,
                        ImmSpan(portions),
                        cname,
                        pg.disable_prebuilt_packages,
                        import_loc,
                        emit_errors=False,
                    )
                )
                if sub_res[1] or not sub_res[0]:
                    continue
                var cand = sub_res[0].value().copy()
                var csym = arenas.interner.intern(cname)
                var ccanon_sym = arenas.interner.intern(cand.canonical_path)
                var c_ns_span = pg.push_syms(ImmSpan(child_ns))
                var cm = pg.alloc_module_slot(
                    PackageHandle(
                        ModuleId.INVALID,
                        DeclId.INVALID,
                        ScopeId.INVALID,
                        SliceSpan.EMPTY,
                        ModuleSpec(cand.kind, ccanon_sym, csym, c_ns_span),
                        ModuleId.INVALID,
                    )
                )
                pg.module_parent[cm] = mod_id
                pg.raw_path_by_module[cm] = cand.raw_path.copy()
                pg.module_mounts[cm] = String(mount_str, ".", cname)
                child_mods.append(cm)

            var nested_span = pg.push_module_ids(ImmSpan(child_mods))
            pg.handles[Int(mod_id.raw)].root_decl = ns_decl
            pg.handles[Int(mod_id.raw)].init_scope = ScopeId.INVALID
            pg.handles[Int(mod_id.raw)].nested_modules = nested_span
            if mount_str.byte_length() > 0:
                pg.namespace_to_module[mount_str] = mod_id
            return pg.get_handle(mod_id)

    @staticmethod
    def load_package(
        mut pg: PackageGraphArena,
        mut mojoc_mat: MojocMaterializer,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        mut files: SourceFileTable,
        spec: ModuleSpec,
        mount_namespace: ImmSpan[UInt32, _],
        import_loc: FileSpan = FileSpan.INVALID,
        parent_module: ModuleId = ModuleId.INVALID,
        raw_path_hint: String = "",
    ) raises -> PackageHandle:
        """Load a resolved ModuleSpec into PackageGraphArena (01 §7.2, 02 §4.3-4.4).
        """
        _ = pg.ensure_top_level(arenas)
        pg.init_default_checksum_if_unset()

        var canon_path = String(
            arenas.interner.resolve_ref(spec.canonical_path_sym)
        )
        var eff_ns = List[UInt32]()
        if len(mount_namespace) > 0:
            for i in range(len(mount_namespace)):
                eff_ns.append(mount_namespace[i])
        elif not spec.namespace_path.is_empty():
            eff_ns = pg.syms_snapshot(spec.namespace_path)

        var mount_str = _join_mount_path(
            ImmSpan(eff_ns), spec.package_name_sym, arenas.interner
        )

        # Deduplicate SourceDir PackageHandles by normalized dotted namespace path
        if spec.kind == ModuleSpecKind.source_dir:
            if mount_str.byte_length() > 0:
                if case .some(existing_ns_mod) = pg.namespace_to_module.find(
                    mount_str
                ):
                    return pg.get_handle(existing_ns_mod)
        # Canonical path deduplication (closed entities only; SourceDir spans multiple roots)
        elif spec.kind != ModuleSpecKind.source_dir:
            if case .some(existing_mod) = pg.canonical_to_module.find(
                canon_path
            ):
                var existing_h = pg.get_handle(existing_mod)
                var canon_mount = pg.module_mounts.find(existing_mod).or_else(
                    String("")
                )
                if mount_str == canon_mount:
                    return existing_h^

                # Create alias PackageHandle pointing to existing canonical module
                var alias_mod = pg.alloc_module_slot(
                    PackageHandle(
                        ModuleId.INVALID,
                        existing_h.root_decl,
                        existing_h.init_scope,
                        existing_h.nested_modules,
                        spec.copy(),
                        existing_mod,
                    )
                )
                pg.module_mounts[alias_mod] = mount_str.copy()
                if existing_mod in pg.file_of_module:
                    pg.file_of_module[alias_mod] = pg.file_of_module[
                        existing_mod
                    ]
                if existing_mod in pg.init_decl_of_package:
                    pg.init_decl_of_package[
                        alias_mod
                    ] = pg.init_decl_of_package[existing_mod]

                if import_loc.file.is_valid():
                    var warn_key = (existing_mod, import_loc)
                    if warn_key not in pg.alias_warned_sites:
                        pg.alias_warned_sites[warn_key] = True
                        var kind_word = "package" if (
                            spec.kind == ModuleSpecKind.source_package
                            or spec.kind == ModuleSpecKind.precompiled
                        ) else "module"
                        var wmsg = String(
                            "'",
                            mount_str,
                            "' and '",
                            canon_mount,
                            "' name the same ",
                            kind_word,
                            (
                                "; remove the duplicate import root or file"
                                " that reaches it twice"
                            ),
                        )
                        var wid = diag.emit(
                            "import-alias-warning",
                            import_loc,
                            wmsg,
                            DiagnosticSeverity.warning,
                        )
                        var first_loc = pg.canonical_import_locs.find(
                            existing_mod
                        ).or_else(FileSpan.INVALID)
                        if first_loc.file.is_valid():
                            diag.add_note(
                                wid,
                                first_loc,
                                String(
                                    "'",
                                    canon_mount,
                                    (
                                        "' is the name used in error messages"
                                        " and debug info"
                                    ),
                                ),
                            )
                return pg.get_handle(alias_mod)

        # Dispatch by ModuleSpecKind
        if spec.kind == ModuleSpecKind.precompiled:
            # Mount eligibility check: precompiled must mount at TopLevel or directly under SourceDir
            var eff_parent = (
                parent_module if parent_module.is_valid() else pg.top_level_module
            )
            if eff_parent != pg.top_level_module and pg.has_module(eff_parent):
                var ph = pg.get_handle(eff_parent)
                if ph.spec.kind != ModuleSpecKind.source_dir:
                    var mmsg = String(
                        "precompiled package '",
                        canon_path,
                        (
                            "' must be imported directly from an import root,"
                            " not as '"
                        ),
                        mount_str,
                        "'",
                    )
                    var did = diag.emit(
                        "import-mojoc-mount-invalid", import_loc, mmsg
                    )
                    return PackageProvider._create_erroneous_module_handle(
                        pg, arenas, spec, did
                    )

            var mod_id = pg.alloc_module_slot(
                PackageHandle(
                    ModuleId.INVALID,
                    DeclId.INVALID,
                    ScopeId.INVALID,
                    SliceSpan.EMPTY,
                    spec.copy(),
                    ModuleId.INVALID,
                )
            )
            pg.module_mounts[mod_id] = mount_str.copy()
            if mount_str == "std" or mount_str == "builtin":
                arenas.std_symbols.mounted = True
            pg.module_parent[mod_id] = eff_parent
            pg.raw_path_by_module[mod_id] = (
                raw_path_hint.copy() if raw_path_hint.byte_length()
                > 0 else canon_path.copy()
            )

            var use_native_bundled_std = (
                pg.bundled_std_mojoc_path.byte_length() > 0
                and canon_path == pg.bundled_std_mojoc_path
                and pg.native_mlir_checksum.byte_length() > 0
                and pg.resolved_from_fallback_std.find(canon_path).or_else(
                    False
                )
            )
            var check_mojo_ver = (
                pg.native_mojo_version.copy() if use_native_bundled_std else pg.expected_mojo_version.copy()
            )
            var check_mlir_cksum = (
                pg.native_mlir_checksum.copy() if use_native_bundled_std else pg.expected_mlir_checksum.copy()
            )
            var arch_idx: UInt16
            try:
                arch_idx = mojoc_mat.load_archive(
                    canon_path,
                    check_mojo_ver,
                    check_mlir_cksum,
                    pg.ignore_incompatible_precompiled_file_errors,
                )
            except err:
                var emsg = String(err)
                var code = _classify_mpkg_or_mlir_diag_code(emsg)
                var did = diag.emit(code, import_loc, emsg)
                pg.is_erroneous_module[mod_id] = did
                return pg.get_handle(mod_id)

            var mounted: MojocMountedPackage
            try:
                mounted = mojoc_mat.validate_and_mount_package(
                    arch_idx,
                    ImmSpan(eff_ns),
                    spec.package_name_sym,
                    mod_id,
                    arenas,
                )
            except err:
                var emsg = String(err)
                var code = String("import-mojoc-mount-invalid") if (
                    "must be imported directly from an import root" in emsg
                    or "was built to be imported as" in emsg
                ) else _classify_mpkg_or_mlir_diag_code(emsg)
                var did = diag.emit(code, import_loc, emsg)
                pg.is_erroneous_module[mod_id] = did
                return pg.get_handle(mod_id)

            pg.canonical_to_module[canon_path] = mod_id
            pg.canonical_import_locs[mod_id] = import_loc
            pg.archive_idx_of_module[mod_id] = arch_idx
            pg.handles[Int(mod_id.raw)].root_decl = mounted.root_decl
            pg.decl_to_module[mounted.root_decl] = mod_id
            pg.is_source_pkg_dir_by_module[mod_id] = True

            # Load declared archive dependencies recursively (guarding cycles)
            pg.loading_canon_paths[canon_path] = True
            for di in range(len(mounted.dependencies)):
                var dep_parts = mounted.dependencies[di].copy()
                if len(dep_parts) == 0:
                    continue
                if dep_parts[0] in mojoc_mat.package_by_root_sym:
                    continue
                var empty_roots = List[UInt32]()
                var dep_res = PackageProvider.try_resolve_module_spec(
                    pg,
                    arenas,
                    diag,
                    files,
                    ImmSpan(dep_parts),
                    0,
                    ImmSpan(empty_roots),
                    import_loc,
                    False,
                )
                if dep_res[0]:
                    var dep_spec = dep_res[0].value().copy()
                    var dep_canon = String(
                        arenas.interner.resolve_ref(dep_spec.canonical_path_sym)
                    )
                    if dep_canon not in pg.loading_canon_paths:
                        var dep_ns = pg.syms_snapshot(dep_spec.namespace_path)
                        _ = PackageProvider.load_package(
                            pg,
                            mojoc_mat,
                            arenas,
                            diag,
                            files,
                            dep_spec,
                            ImmSpan(dep_ns),
                            import_loc,
                            pg.top_level_module,
                        )
            _ = pg.loading_canon_paths.pop(canon_path, False)

            var child_ns = eff_ns.copy()
            child_ns.append(spec.package_name_sym)
            try:
                _ = PackageProvider._populate_mojoc_package_handle(
                    pg,
                    mojoc_mat,
                    arenas,
                    mod_id,
                    mounted.root_decl,
                    canon_path,
                    child_ns,
                )
            except err:
                var emsg = String(err)
                var code = _classify_mpkg_or_mlir_diag_code(emsg)
                var did = diag.emit(code, import_loc, emsg)
                pg.is_erroneous_module[mod_id] = did
            return pg.get_handle(mod_id)

        # Source package, source module, or source_dir
        var eff_parent = (
            parent_module if parent_module.is_valid() else pg.top_level_module
        )
        var mod_id = pg.alloc_module_slot(
            PackageHandle(
                ModuleId.INVALID,
                DeclId.INVALID,
                ScopeId.INVALID,
                SliceSpan.EMPTY,
                spec.copy(),
                ModuleId.INVALID,
            )
        )
        pg.module_parent[mod_id] = eff_parent
        pg.raw_path_by_module[mod_id] = (
            raw_path_hint.copy() if raw_path_hint.byte_length()
            > 0 else canon_path.copy()
        )
        return PackageProvider._populate_source_module_slot(
            pg,
            mojoc_mat,
            arenas,
            diag,
            files,
            mod_id,
            spec,
            ImmSpan(eff_ns),
            import_loc,
            eff_parent,
        )

    @staticmethod
    def load_package(
        mut pg: PackageGraphArena,
        mut mojoc_mat: MojocMaterializer,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        mut files: SourceFileTable,
        spec: ModuleSpec,
        import_loc: FileSpan = FileSpan.INVALID,
        parent_module: ModuleId = ModuleId.INVALID,
        raw_path_hint: String = "",
    ) raises -> PackageHandle:
        var empty_ns = List[UInt32]()
        return PackageProvider.load_package(
            pg,
            mojoc_mat,
            arenas,
            diag,
            files,
            spec,
            ImmSpan(empty_ns),
            import_loc,
            parent_module,
            raw_path_hint,
        )

    @staticmethod
    def resolve_relative_import_base(
        pg: PackageGraphArena,
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        from_module: ModuleId,
        relative_dots: UInt16,
        loc: FileSpan,
    ) -> Tuple[Bool, ModuleId]:
        """Resolve enclosing package ModuleId for `relative_dots >= 1`, emitting exact errors on invalid depth.
        """
        if relative_dots == 0:
            return (True, pg.top_level_module)
        if not pg.has_module(from_module):
            _ = diag.emit(
                "import-relative-top-level",
                loc,
                "cannot import relative to a top-level package",
            )
            return (False, ModuleId.INVALID)

        var h = pg.get_handle(from_module)
        var cur_pkg: ModuleId
        if h.spec.kind == ModuleSpecKind.source_package or (
            h.spec.kind == ModuleSpecKind.precompiled
            and h.root_decl.is_valid()
            and arenas.decls.get_entry(h.root_decl).kind
            == DeclKind.package_decl
        ):
            cur_pkg = from_module
        else:
            var parent = pg.module_parent.find(from_module).or_else(
                ModuleId.INVALID
            )
            if not parent.is_valid() or parent == pg.top_level_module:
                _ = diag.emit(
                    "import-relative-top-level",
                    loc,
                    "cannot import relative to a top-level package",
                )
                return (False, ModuleId.INVALID)
            var ph = pg.get_handle(parent)
            if ph.spec.kind == ModuleSpecKind.source_dir:
                _ = diag.emit(
                    "import-relative-top-level",
                    loc,
                    "cannot import relative to a top-level package",
                )
                return (False, ModuleId.INVALID)
            cur_pkg = parent

        # dots == 1 -> cur_pkg; dots > 1 -> climb dots - 1 parent packages
        var climb = Int(relative_dots) - 1
        for _ in range(climb):
            var p = pg.module_parent.find(cur_pkg).or_else(ModuleId.INVALID)
            if (
                not p.is_valid()
                or p == pg.top_level_module
                or (
                    pg.has_module(p)
                    and pg.get_handle(p).spec.kind == ModuleSpecKind.source_dir
                )
            ):
                _ = diag.emit(
                    "import-relative-top-level",
                    loc,
                    "attempted relative import with no known parent package",
                )
                return (False, ModuleId.INVALID)
            cur_pkg = p
        return (True, cur_pkg)

    @staticmethod
    def emit_missing_module_diagnostic(
        mut arenas: MojocArenas,
        mut diag: DiagnosticEngine,
        full_parts: ImmSpan[UInt32, _],
        loc: FileSpan,
    ) -> DiagId:
        """Emit 'unable to locate module' plus std.{runtime,gpu,algorithm} -> max note.
        """
        var full_name = _join_sym_dots(arenas.interner, full_parts)
        var did = diag.emit(
            "import-not-found",
            loc,
            String("unable to locate module '", full_name, "'"),
        )
        if len(full_parts) >= 2:
            var p0 = arenas.interner.resolve_ref(full_parts[0])
            var p1 = arenas.interner.resolve_ref(full_parts[1])
            if p0 == "std" and (
                p1 == "runtime" or p1 == "gpu" or p1 == "algorithm"
            ):
                diag.add_note(
                    did,
                    loc,
                    String(
                        (
                            "many stdlib items recently moved to the `max`"
                            " package, try `from max."
                        ),
                        p1,
                        "`",
                    ),
                )
        return did

    @staticmethod
    def record_module_import_dep_edges(
        mut pg: PackageGraphArena,
        importer_file: FileId,
        target_mod: ModuleId,
        extra_decl: DeclId = DeclId.INVALID,
    ):
        """Record importer_file -> target_file AND ancestor package __init__ FileIds (02 §4.4C).
        """
        if not importer_file.is_valid() or not pg.has_module(target_mod):
            return
        if target_mod in pg.is_erroneous_module:
            return
        var eff_mod = target_mod
        var h = pg.get_handle(eff_mod)
        if h.alias_of.is_valid():
            eff_mod = h.alias_of
            if eff_mod in pg.is_erroneous_module:
                return

        if case .some(tf) = pg.file_of_module.find(eff_mod):
            pg.add_dep_edge(importer_file, tf)

        # Walk ancestor packages upward so edits to any ancestor __init__.mojo invalidate importer
        var cur = eff_mod
        var steps = 0
        while pg.has_module(cur) and cur != pg.top_level_module and steps < 128:
            if case .some(init_d) = pg.init_decl_of_package.find(cur):
                if case .some(init_f) = pg.file_of_decl.find(init_d):
                    pg.add_dep_edge(importer_file, init_f)
            cur = pg.module_parent.find(cur).or_else(ModuleId.INVALID)
            steps += 1

        if extra_decl.is_valid():
            if case .some(ef) = pg.file_of_decl.find(extra_decl):
                pg.add_dep_edge(importer_file, ef)
