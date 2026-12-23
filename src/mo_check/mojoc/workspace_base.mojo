"""Immutable `WorkspaceBase` (`FrozenArc[WorkspaceBase]`) for decode-once `.mojoc` sharing."""

from std.collections import Dict, ImmSpan, List, Optional
from std.os.path import basename
from mo_check.ir.arenas import IrArenas
from mo_check.ir.ids import (
    DeclId,
    ModuleId,
    ScopeId,
    TAG_BASE,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import FrozenArc
from .materializer import (
    MojocArchive,
    MojocIndex,
    MojocMaterializer,
)
from .mpkg import (
    MPKGHeader,
    MojoVersion,
    decompress_mpkg_payload,
    find_default_std_mojoc_path,
    parse_mpkg_header,
    validate_mpkg_compatibility,
)


def _stem_package_name(path: String) -> String:
    """Derive a default package root name from a `.mojoc` filename (e.g. `std.mojoc` -> `std`).
    """
    var base = basename(path)
    if base.endswith(".mojoc"):
        return String(base[byte = 0 : base.byte_length() - 6])
    if base.endswith(".mojopkg"):
        return String(base[byte = 0 : base.byte_length() - 8])
    return base^


def _resolve_std_prelude_scope(
    mut mojoc: MojocMaterializer,
    mut arenas: IrArenas,
) -> ScopeId:
    """Locate and materialize `std.prelude`'s scope inside `TAG_BASE` arenas."""
    if case .some(std_root) = mojoc.package_by_root_sym.find(
        StringInterner.SYM_STD
    ):
        var prelude_decl = DeclId.INVALID
        try:
            if case .some(pd) = mojoc.lookup_user_symbol_path(
                String("std"), [String("prelude")], arenas
            ):
                prelude_decl = pd
        except:
            pass
        if not prelude_decl.is_valid():
            if case .some(pd) = mojoc.lookup_ml_symbol(
                std_root, StringInterner.SYM_PRELUDE
            ):
                prelude_decl = pd
        if prelude_decl.is_valid():
            try:
                _ = mojoc.resolve_mojoc_signature(prelude_decl, arenas)
                mojoc.materialize_mojoc_body(prelude_decl, arenas)
            except:
                pass
            if arenas.decls.has_signature(prelude_decl):
                var pscope = arenas.decls.get_signature(
                    prelude_decl
                ).members_scope
                if pscope.is_valid():
                    arenas.std_symbols.mounted = True
                    arenas.std_symbols.populate_from_scope(
                        pscope,
                        arenas.scopes,
                        arenas.decls,
                        arenas.interner,
                        arenas.types,
                        arenas.param_exprs,
                    )
                    return pscope
        # Fallback: mark std mounted using root package scope if prelude wasn't nested
        if arenas.decls.has_signature(std_root):
            arenas.std_symbols.mounted = True
            return arenas.decls.get_signature(std_root).members_scope
    return ScopeId.INVALID


struct WorkspaceBase(Movable):
    """Immutable workspace-wide `.mojoc` base tier (`TAG_BASE`).

    Decoded once per `(std_mojoc_path, std_checksum)` and wrapped in
    `FrozenArc[WorkspaceBase]` so unlimited incremental revisions and
    per-file query contexts share `.mojoc` IR read-only with 0ms re-decode.
    """

    var arenas: IrArenas
    var index: MojocIndex
    var archives: List[MojocArchive]
    var prelude_scope: ScopeId
    var std_mojoc_path: String
    var std_mojo_version: MojoVersion
    var std_checksum: String
    var mojoc_assert_cache: Dict[String, Tuple[Bool, String]]

    def __init__(out self):
        self.arenas = IrArenas(tier_tag=TAG_BASE)
        self.index = MojocIndex()
        self.archives = List[MojocArchive]()
        self.prelude_scope = ScopeId.INVALID
        self.std_mojoc_path = String("")
        self.std_mojo_version = MojoVersion.zero()
        self.std_checksum = String("")
        self.mojoc_assert_cache = Dict[String, Tuple[Bool, String]]()

    def has_std_mounted(self) -> Bool:
        return self.arenas.std_symbols.mounted

    def archive_count(self) -> Int:
        return len(self.archives)

    def decl_count(self) -> UInt32:
        return self.arenas.decls.count()

    def is_compatible_with(self, path: String, checksum: String) -> Bool:
        if checksum.byte_length() > 0 and self.std_checksum != checksum:
            return False
        if path.byte_length() > 0 and self.std_mojoc_path != path:
            return False
        return True


def build_empty_workspace_base() -> FrozenArc[WorkspaceBase]:
    """Create a frozen empty `WorkspaceBase` (no `.mojoc` archives loaded)."""
    return FrozenArc(WorkspaceBase())


def build_workspace_base(
    std_mojoc_path: String = String(""),
    extra_archive_paths: List[String] = List[String](),
    expected_mojo_version: MojoVersion = MojoVersion.zero(),
    expected_mlir_checksum: String = String(""),
    ignore_incompatible_errors: Bool = True,
    evict_raw_buffers: Bool = True,
) raises -> FrozenArc[WorkspaceBase]:
    """Decode `std.mojoc` (auto-detected if `std_mojoc_path` is empty) plus any
    extra `.mojoc` archives ONCE into a `TAG_BASE` `IrArenas` and freeze as
    `FrozenArc[WorkspaceBase]`.
    """
    var arenas = IrArenas(tier_tag=TAG_BASE)
    var mojoc = MojocMaterializer()
    var resolved_std_path = std_mojoc_path.copy()
    if resolved_std_path.byte_length() == 0:
        if case .some(found) = find_default_std_mojoc_path():
            resolved_std_path = found.copy()

    var next_mod_raw: UInt32 = 1
    var std_ver = MojoVersion.zero()
    var std_chk = String("")
    var empty_ns = List[UInt32]()

    if resolved_std_path.byte_length() > 0:
        var arch_idx = mojoc.load_archive(
            resolved_std_path,
            expected_mojo_version,
            expected_mlir_checksum,
            ignore_incompatible_errors,
        )
        std_ver = mojoc.archives[Int(arch_idx)].header.mojo_version.copy()
        std_chk = mojoc.archives[Int(arch_idx)].header.mlir_checksum.copy()
        var mod_id = ModuleId(next_mod_raw)
        next_mod_raw += 1
        _ = mojoc.validate_and_mount_package(
            arch_idx,
            ImmSpan(empty_ns),
            StringInterner.SYM_STD,
            mod_id,
            arenas,
        )

    for i in range(len(extra_archive_paths)):
        var p = extra_archive_paths[i]
        if p.byte_length() == 0:
            continue
        var arch_idx = mojoc.load_archive(
            p,
            expected_mojo_version,
            expected_mlir_checksum,
            ignore_incompatible_errors,
        )
        var pkg_name = _stem_package_name(p)
        var pkg_sym = arenas.interner.intern(pkg_name)
        var mod_id = ModuleId(next_mod_raw)
        next_mod_raw += 1
        _ = mojoc.validate_and_mount_package(
            arch_idx,
            ImmSpan(empty_ns),
            pkg_sym,
            mod_id,
            arenas,
        )

    var prelude_scope = _resolve_std_prelude_scope(mojoc, arenas)
    if evict_raw_buffers:
        mojoc.evict_all_raw_buffers()

    var extracted = mojoc^.extract_index()
    var (archives, index) = extracted^

    var base = WorkspaceBase()
    base.arenas = arenas^
    base.index = index^
    base.archives = archives^
    base.prelude_scope = prelude_scope
    base.std_mojoc_path = resolved_std_path^
    base.std_mojo_version = std_ver^
    base.std_checksum = std_chk^
    return FrozenArc(base^)


def build_workspace_base_from_bytes(
    var path: String,
    pkg_name: String,
    mpkg_bytes: ImmSpan[UInt8, _],
    ignore_incompatible_errors: Bool = True,
) raises -> FrozenArc[WorkspaceBase]:
    """Decode an in-memory `.mojoc` byte buffer into an immutable `FrozenArc[WorkspaceBase]`
    (ideal for synthetic `.mojoc` tests with zero disk I/O).
    """
    var hdr = parse_mpkg_header(mpkg_bytes, path)
    validate_mpkg_compatibility(
        hdr,
        path,
        MojoVersion.zero(),
        String(""),
        ignore_incompatible_errors,
    )
    var payload = mpkg_bytes[hdr.header_size :]
    var mlir_bytes = decompress_mpkg_payload(hdr, payload, path)
    var std_ver = hdr.mojo_version.copy()
    var std_chk = hdr.mlir_checksum.copy()

    var arenas = IrArenas(tier_tag=TAG_BASE)
    var mojoc = MojocMaterializer()
    var archive = MojocArchive(
        UInt16(0),
        path.copy(),
        hdr^,
        mlir_bytes^,
        backed_by_file=False,
    )
    mojoc.archives.append(archive^)
    var empty_ns = List[UInt32]()
    var pkg_sym = arenas.interner.intern(pkg_name)
    _ = mojoc.validate_and_mount_package(
        UInt16(0),
        ImmSpan(empty_ns),
        pkg_sym,
        ModuleId(1),
        arenas,
    )
    var prelude_scope = _resolve_std_prelude_scope(mojoc, arenas)
    var extracted = mojoc^.extract_index()
    var (archives, index) = extracted^

    var base = WorkspaceBase()
    base.arenas = arenas^
    base.index = index^
    base.archives = archives^
    base.prelude_scope = prelude_scope
    base.std_mojoc_path = path^
    base.std_mojo_version = std_ver^
    base.std_checksum = std_chk^
    return FrozenArc(base^)
