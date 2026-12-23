"""Incremental Salsa `WorkspaceDb` with decode-once `WorkspaceBase`, early-cutoff body edits,
exact `reverse_deps*` signature invalidation, and byte-for-byte batch diagnostic equivalence."""

from std.atomic import Atomic, Ordering
from std.collections import Dict, ImmSpan, List, Optional, Set
from std.memory import ArcPointer
from std.os.path import basename, dirname, normpath
from std.time import perf_counter_ns
from mo_check.diag.engine import (
    DiagnosticEngine,
    DiagnosticRecord,
    DiagnosticSeverity,
    StmtErrorRange,
)
from mo_check.diag.render import (
    count_deduplicated_errors_warnings,
    render_human_diagnostics,
    render_json_diagnostics,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.eval.comptime_cf import run_phase4_comptime_pass_with_summary
from mo_check.eval.comptime_core import Phase4Summary
from mo_check.index.ref_index import (
    DeclVisibilityScope,
    FileRefLocation,
    WorkspaceRefIndex,
)
from mo_check.index.semantic_index import (
    FileSemanticIndex,
    canonical_decl_key_for_dm,
)
from mo_check.index.spatial import SpatialSpanIndex
from mo_check.ir.arenas import FileBodyArena, IrArenas
from mo_check.ir.decls import DeclKind, DeclOriginSource
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ScopeId,
    SliceSpan,
    StmtId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken, FrozenArc
from mo_check.lifetimes.pipeline import run_phase5_lifetimes
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.import_helpers import ImportedSubmodKey
from mo_check.loader.module_loader import (
    ModuleSpec,
    ModuleSpecKind,
    PackageHandle,
    PackageProvider,
    canonicalize_or_norm,
    canonicalize_or_norm_with_fs,
    is_source_package_dir_with_fs,
)
from mo_check.mojoc.workspace_base import (
    WorkspaceBase,
    build_empty_workspace_base,
)
from mo_check.sema.infer import Phase3Summary, run_phase3_sema
from mo_check.sema.infer_core import FileTypedInfo
from mo_check.sema.param_inf import unwrap_import_decl_fast
from mo_check.sema.phase5_seal import seal_for_phase5
from mo_check.syntax.ast import (
    FileAstArena,
    collect_stmt_error_ranges,
)
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import MAX_PARSE_EXPR_DEPTH, parse_tokens
from mo_check.vfs.fs import AnyFileSystem, FsEntryKind, OsFileSystem
from mo_check.vfs.snapshot import FileSnapshot
from mo_check.vfs.store import VfsStore
from .invalidation import ReverseDepGraph, is_body_only_edit
from .revision import (
    FileCheckArtifact,
    QueryCell,
    Revision,
    compute_diag_digest,
)


def _strip_ext(name: String) -> String:
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.endswith(".🔥"):
        return String(name[byte = 0 : name.byte_length() - 4])
    return name.copy()


def _is_init_file_name(name: String) -> Bool:
    return name == "__init__.mojo" or name == "__init__.🔥"


def _copy_committed_records_for_file(
    src: DiagnosticEngine,
    fid: FileId,
    mut dst: DiagnosticEngine,
    include_invalid_file: Bool = False,
):
    for i in range(len(src.records)):
        if not src.is_committed[i] or src.is_discarded[i]:
            continue
        ref rec = src.records[i]
        var matches = rec.span.file == fid or (
            include_invalid_file and not rec.span.file.is_valid()
        )
        if not matches:
            continue
        var did = dst.emit_committed(
            rec.code,
            rec.span,
            rec.message,
            rec.severity,
            rec.custom_else_msg,
        )
        for ni in range(len(rec.notes)):
            dst.add_note(did, rec.notes[ni].span, rec.notes[ni].message)


def _append_record_list_to_diag(
    records: List[DiagnosticRecord], mut dst: DiagnosticEngine
):
    for i in range(len(records)):
        ref rec = records[i]
        var did = dst.emit_committed(
            rec.code,
            rec.span,
            rec.message,
            rec.severity,
            rec.custom_else_msg,
        )
        for ni in range(len(rec.notes)):
            dst.add_note(did, rec.notes[ni].span, rec.notes[ni].message)


def _snapshot_committed_records_for_file(
    src: DiagnosticEngine, fid: FileId
) -> List[DiagnosticRecord]:
    var out = List[DiagnosticRecord]()
    for i in range(len(src.records)):
        if not src.is_committed[i] or src.is_discarded[i]:
            continue
        if src.records[i].span.file == fid:
            out.append(src.records[i].copy())
    return out^


@inline(.never)
def _remap_decls_to_new_ast_stmts(
    mut dm: DeclMaterializer,
    fid: FileId,
    ast: FileAstArena,
    old_child_decls: List[DeclId],
    new_stmts_span: SliceSpan,
    depth: Int = 0,
) -> Bool:
    """Remap existing top-level/member `DeclId`s in a body-only edited file to
    their matching `StmtId`s and `FileSpan`s in the freshly parsed `FileAstArena`.

    Preserves `DeclId`s and `DeclSignature`s so importers remain 100% valid while
    resetting `fn_decl` body scopes so Phase 3 cleanly re-indexes the edited bodies.
    """
    if depth > 8:
        return False
    # Collect non-import / non-synthetic decls in statement order
    var new_sids = ast.view_stmt_ids(new_stmts_span)
    var used_decls = Set[DeclId]()

    for si in range(len(new_sids)):
        var sid = new_sids[si]
        if not sid.is_valid() or Int(sid.raw) >= len(ast.stmts):
            continue
        var snode = ast.get_stmt(sid)
        match snode.kind:
            case .def_decl(dd_idx):
                ref dd = ast.get_def_decl(dd_idx)
                var matched = DeclId.INVALID
                for ci in range(len(old_child_decls)):
                    var cd = old_child_decls[ci]
                    if cd in used_decls or not dm.arenas.decls.is_valid_id(cd):
                        continue
                    var ce = dm.arenas.decls.get_entry(cd).copy()
                    if (
                        ce.kind == DeclKind.fn_decl
                        and ce.name_sym == dd.name_sym
                    ):
                        matched = cd
                        break
                if not matched.is_valid():
                    return False
                used_decls.add(matched)
                dm.decl_ast_ref[matched] = (fid, sid)
                dm.arenas.decls.update_span(matched, snode.span)
                # Preserve signature params/args in `fn_scope`, clear body-local bindings
                if dm.arenas.decls.has_signature(matched):
                    var sig = dm.arenas.decls.get_signature(matched).copy()
                    var keep = Set[DeclId]()
                    var pview = dm.arenas.decls.decl_ids_view(sig.param_decls)
                    for pi in range(len(pview)):
                        keep.add(pview[pi])
                    for kv in dm.fn_arg_decls.items():
                        if kv.key[0] == matched:
                            keep.add(kv.value)
                    if sig.members_scope.is_valid():
                        dm.arenas.scopes.retain_bindings_matching(
                            sig.members_scope, keep
                        )
                dm.arenas.decls.clear_body(matched)
            case .type_decl(td_idx):
                ref td = ast.get_type_decl(td_idx)
                var matched = DeclId.INVALID
                for ci in range(len(old_child_decls)):
                    var cd = old_child_decls[ci]
                    if cd in used_decls or not dm.arenas.decls.is_valid_id(cd):
                        continue
                    var ce = dm.arenas.decls.get_entry(cd).copy()
                    var is_t = (
                        ce.kind == DeclKind.struct_decl
                        or ce.kind == DeclKind.enum_decl
                        or ce.kind == DeclKind.union_decl
                        or ce.kind == DeclKind.trait_decl
                        or ce.kind == DeclKind.extension_decl
                    )
                    if is_t and ce.name_sym == td.name_sym:
                        matched = cd
                        break
                if not matched.is_valid():
                    return False
                used_decls.add(matched)
                dm.decl_ast_ref[matched] = (fid, sid)
                dm.arenas.decls.update_span(matched, snode.span)
                if dm.arenas.decls.has_body(matched):
                    var tchildren = List[DeclId]()
                    var tv = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_body(matched).child_decls
                    )
                    for ti in range(len(tv)):
                        tchildren.append(tv[ti])
                    if not _remap_decls_to_new_ast_stmts(
                        dm, fid, ast, tchildren, td.body, depth + 1
                    ):
                        return False
            case .comptime_decl(cd_idx):
                ref cd_ast = ast.get_comptime_decl(cd_idx)
                for ci in range(len(old_child_decls)):
                    var cd = old_child_decls[ci]
                    if cd in used_decls or not dm.arenas.decls.is_valid_id(cd):
                        continue
                    var ce = dm.arenas.decls.get_entry(cd).copy()
                    if (
                        ce.kind == DeclKind.alias_decl
                        and ce.name_sym == cd_ast.name_sym
                    ):
                        used_decls.add(cd)
                        dm.decl_ast_ref[cd] = (fid, sid)
                        dm.arenas.decls.update_span(cd, snode.span)
                        break
            case .var_decl(_, _, _, _, _):
                for ci in range(len(old_child_decls)):
                    var cd = old_child_decls[ci]
                    if cd in used_decls or not dm.arenas.decls.is_valid_id(cd):
                        continue
                    var ce = dm.arenas.decls.get_entry(cd).copy()
                    if (
                        ce.kind == DeclKind.field_decl
                        or ce.kind == DeclKind.var_decl
                    ):
                        used_decls.add(cd)
                        dm.decl_ast_ref[cd] = (fid, sid)
                        dm.arenas.decls.update_span(cd, snode.span)
                        break
            case .enum_case_decl(nsym, _, _, _):
                for ci in range(len(old_child_decls)):
                    var cd = old_child_decls[ci]
                    if cd in used_decls or not dm.arenas.decls.is_valid_id(cd):
                        continue
                    var ce = dm.arenas.decls.get_entry(cd).copy()
                    if (
                        ce.kind == DeclKind.enum_case_decl
                        and ce.name_sym == nsym
                    ):
                        used_decls.add(cd)
                        dm.decl_ast_ref[cd] = (fid, sid)
                        dm.arenas.decls.update_span(cd, snode.span)
                        break
            case .import_stmt(_, items_sp, _):
                var iv = ast.view_import_items(items_sp)
                for ii in range(len(iv)):
                    if iv[ii].is_wildcard:
                        continue
                    for ci in range(len(old_child_decls)):
                        var cd = old_child_decls[ci]
                        if cd in used_decls or not dm.arenas.decls.is_valid_id(
                            cd
                        ):
                            continue
                        var ce = dm.arenas.decls.get_entry(cd).copy()
                        if ce.kind == DeclKind.import_decl:
                            used_decls.add(cd)
                            dm.decl_ast_ref[cd] = (fid, sid)
                            dm.arenas.decls.update_span(cd, iv[ii].span)
                            break
            case _:
                pass
    return True


struct WorkspaceDb(Movable):
    """Incremental Salsa-style workspace semantic database.

    Key guarantees:
    - Loads `std.mojoc` (`FrozenArc[WorkspaceBase]`) ONCE per workspace/checksum
      (`mojoc_decode_count == 1`, `last_mojoc_decode_ns == 0` on all warm edits).
    - Body-only edit (`interface_fingerprint` & `import_specs` match): `sig_revision`
      stays unchanged, ONLY the edited file re-checks, all importers advance
      `verified_at` in O(1) without re-checking.
    - Signature / import edit: bumps `sig_revision`, computes exact
      `dirty = bfs_dirty_closure(reverse_deps, {edited_file})`, re-indexes &
      re-checks ONLY `dirty` files (unrelated clean files stay cached & untouched).
    - Diagnostics match a fresh cold batch `CheckerDriver.check_files` byte-for-byte.
    """

    var config: CheckerConfig
    var vfs: VfsStore
    var rev_atomic: ArcPointer[Atomic[UInt64]]
    var workspace_revision: Revision
    var sig_revision: Revision
    var base: FrozenArc[WorkspaceBase]
    var _base_loaded: Bool
    var _std_mojoc_canon: String
    var _dm: DeclMaterializer
    var _workspace_files: List[String]
    var _workspace_file_set: Set[String]
    var _file_decls: Dict[String, DeclId]
    var _file_modules: Dict[String, ModuleId]
    var _file_ids_in_dm: Dict[String, FileId]
    var _phase12_diags_by_file: Dict[String, List[DiagnosticRecord]]
    var _last_snapshots: Dict[String, FrozenArc[FileSnapshot]]
    var reverse_deps: ReverseDepGraph
    var file_artifacts: Dict[String, QueryCell[FileCheckArtifact]]
    var _pending_body_dirty: Set[String]
    var _pending_sig_dirty: Set[String]

    # Lightweight instrumentation counters for observability & unit tests
    var mojoc_decode_count: Int
    var sig_rebuild_count: Int
    var last_rechecked_files: Set[String]
    var last_mojoc_decode_ns: UInt64

    @inline(.never)
    def __init__(
        out self,
        var config: CheckerConfig = CheckerConfig(),
        var vfs: VfsStore = VfsStore(),
    ):
        self.config = config^
        self.vfs = vfs^
        self.rev_atomic = ArcPointer(Atomic[UInt64](0))
        self.workspace_revision = 0
        self.sig_revision = 0
        self.base = build_empty_workspace_base()
        self._base_loaded = False
        self._std_mojoc_canon = String("")
        self._dm = DeclMaterializer()
        self._workspace_files = List[String]()
        self._workspace_file_set = Set[String]()
        self._file_decls = Dict[String, DeclId]()
        self._file_modules = Dict[String, ModuleId]()
        self._file_ids_in_dm = Dict[String, FileId]()
        self._phase12_diags_by_file = Dict[String, List[DiagnosticRecord]]()
        self._last_snapshots = Dict[String, FrozenArc[FileSnapshot]]()
        self.reverse_deps = ReverseDepGraph()
        self.file_artifacts = Dict[String, QueryCell[FileCheckArtifact]]()
        self._pending_body_dirty = Set[String]()
        self._pending_sig_dirty = Set[String]()
        self.mojoc_decode_count = 0
        self.sig_rebuild_count = 0
        self.last_rechecked_files = Set[String]()
        self.last_mojoc_decode_ns = 0

    def arenas(ref self) -> ref[self._dm.arenas] IrArenas:
        return self._dm.arenas

    def materializer(ref self) -> ref[self._dm] DeclMaterializer:
        return self._dm

    def spawn_cancel_token(self) -> CancelToken:
        """Spawn a request `CancelToken` pinned to `self.workspace_revision`."""
        return CancelToken.from_workspace_rev(
            self.rev_atomic, self.workspace_revision
        )

    def _bump_workspace_revision(mut self) -> Revision:
        var next_rev = (
            self.rev_atomic[].fetch_add[ordering=Ordering.acquire_release](1)
            + 1
        )
        self.workspace_revision = next_rev
        return next_rev

    def _sync_dm_filesystem(mut self):
        var fs = self.vfs.to_filesystem()
        if (
            self._std_mojoc_canon.byte_length() > 0
            and fs.stat_kind(self._std_mojoc_canon) == FsEntryKind.missing
        ):
            if case .memory(mem) = fs:
                var patched = mem.copy()
                patched.write_bytes(self._std_mojoc_canon, List[UInt8]())
                fs = AnyFileSystem.memory(patched^)
        self._dm.files.set_filesystem(fs^)

    @inline(.never)
    def _ensure_base_loaded(mut self):
        """Load & mount `std.mojoc` (`WorkspaceBase`) ONCE per workspace/checksum.
        Warm re-checks hit `_base_loaded == True` and spend literally 0ns decoding `.mojoc`.
        """
        self.last_mojoc_decode_ns = 0
        if self._base_loaded:
            return
        CheckerDriver._configure_materializer(self.config, self._dm)
        if not self.config.disable_prebuilt_packages:
            self._dm.files.set_filesystem(AnyFileSystem.os(OsFileSystem()))
            var t0 = perf_counter_ns()
            var base_diag = DiagnosticEngine()
            _ = self._dm.lookup_prelude_symbol(
                base_diag, StringInterner.SYM_SELF
            )
            var t1 = perf_counter_ns()
            if len(self._dm.mojoc.archives) > 0:
                self.mojoc_decode_count += 1
                self.last_mojoc_decode_ns = UInt64(t1 - t0)
                var wb = WorkspaceBase()
                wb.std_mojoc_path = self._dm.mojoc.archives[0].path.copy()
                wb.std_mojo_version = self._dm.mojoc.archives[
                    0
                ].header.mojo_version.copy()
                wb.std_checksum = self._dm.mojoc.archives[
                    0
                ].header.mlir_checksum.copy()
                wb.prelude_scope = self._dm._prelude_scope
                wb.arenas.std_symbols.mounted = (
                    self._dm.arenas.std_symbols.mounted
                )
                self._std_mojoc_canon = canonicalize_or_norm(wb.std_mojoc_path)
                self.base = FrozenArc(wb^)
        self._sync_dm_filesystem()
        self._base_loaded = True

    def _add_workspace_file(mut self, path: String) -> String:
        var canon = self.vfs.canonical_path(path)
        if canon.byte_length() > 0 and canon not in self._workspace_file_set:
            self._workspace_file_set.add(canon.copy())
            self._workspace_files.append(canon.copy())
        return canon^

    def open_workspace_files(mut self, paths: List[String]):
        """Register workspace files to track and mark them dirty for initial check.
        """
        for i in range(len(paths)):
            var canon = self._add_workspace_file(paths[i])
            if canon.byte_length() > 0:
                self._pending_sig_dirty.add(canon.copy())

    def _evict_artifact(mut self, canon: String):
        if canon in self.file_artifacts:
            try:
                _ = self.file_artifacts.pop(canon)
            except:
                pass

    @inline(.never)
    def _handle_file_content_change(
        mut self, canon: String, cancel: CancelToken = CancelToken.none()
    ) -> Revision:
        var rev = self._bump_workspace_revision()
        self._ensure_base_loaded()
        self._sync_dm_filesystem()

        var snap_interner = StringInterner()
        var new_snap_opt: Optional[FrozenArc[FileSnapshot]] = None
        try:
            new_snap_opt = self.vfs.get_snapshot(
                canon, snap_interner, cancel=cancel
            )
        except:
            pass

        var is_body_only = False
        if case .some(new_snap) = new_snap_opt:
            if case .some(old_snap) = self._last_snapshots.find(canon):
                if (
                    canon in self._file_decls
                    and canon not in self._pending_sig_dirty
                    and is_body_only_edit(old_snap.get(), new_snap.get())
                ):
                    is_body_only = True
            self._last_snapshots[canon] = new_snap

        if is_body_only:
            # Salsa Early Cutoff: interface & imports identical -> `sig_revision` UNCHANGED,
            # evict ONLY this file's artifact; importers stay valid in O(1)!
            self._pending_body_dirty.add(canon.copy())
            self._evict_artifact(canon)
        else:
            # Signature or import changed (or brand-new file): bump `sig_revision`
            # and evict exact transitive closure `{canon} ∪ reverse_deps*(canon)`!
            self.sig_revision += 1
            var dirty = self.reverse_deps.bfs_dirty_closure_single(canon)
            for df in dirty:
                self._pending_sig_dirty.add(df.copy())
                self._pending_body_dirty.discard(df)
                self._evict_artifact(df)
        return rev

    @inline(.never)
    def set_file_overlay(mut self, path: String, text: String) -> Revision:
        """Install/update an in-memory editor overlay for `path` and run early-cutoff
        or reverse-dep closure invalidation."""
        var canon = self._add_workspace_file(path)
        _ = self.vfs.set_overlay(canon, text)
        return self._handle_file_content_change(canon)

    def clear_file_overlay(mut self, path: String) -> Revision:
        """Clear an editor overlay for `path` (reverting to disk) and invalidate accordingly.
        """
        var canon = self.vfs.canonical_path(path)
        _ = self.vfs.clear_overlay(canon)
        return self._handle_file_content_change(canon)

    def get_artifact(
        self, path: String
    ) -> Optional[FrozenArc[FileCheckArtifact]]:
        var canon = self.vfs.canonical_path(path)
        if case .some(cell) = self.file_artifacts.find(canon):
            return cell.value
        return None

    def get_snapshot(self, path: String) -> Optional[FrozenArc[FileSnapshot]]:
        var canon = self.vfs.canonical_path(path)
        return self._last_snapshots.find(canon)

    @inline(.never)
    def _register_or_get_dm_file(
        mut self,
        canon: String,
        src: String,
        mut diag: DiagnosticEngine,
    ) raises -> Tuple[FileId, ModuleId, DeclId]:
        """VFS-aware equivalent of `CheckerDriver._register_target_file`."""
        var fid = self._dm.files.register_file(
            canon, src.copy(), ModuleId.INVALID, self._dm.arenas.interner
        )
        self._file_ids_in_dm[canon] = fid
        if not self._dm.pg.main_file_id.is_valid():
            self._dm.pg.main_file_id = fid

        if case .some(existing_fd) = self._file_decls.find(canon):
            var existing_m = self._file_modules.find(canon).or_else(
                ModuleId.INVALID
            )
            return (fid, existing_m, existing_fd)

        var fdir = dirname(canon)
        var fname = basename(canon)
        var pkg_chain = List[String]()
        var cur_dir = normpath(fdir)
        var steps = 0
        while cur_dir.byte_length() > 0 and steps < 64:
            if not is_source_package_dir_with_fs(self._dm.files.fs, cur_dir):
                break
            pkg_chain.append(cur_dir.copy())
            var parent_dir = dirname(cur_dir)
            if parent_dir.byte_length() == 0 or parent_dir == cur_dir:
                break
            cur_dir = parent_dir^
            steps += 1

        if len(pkg_chain) > 0:
            var outer_dir = pkg_chain[len(pkg_chain) - 1]
            var outer_name = basename(outer_dir)
            var outer_sym = self._dm.arenas.interner.intern(outer_name)
            var outer_canon_sym = self._dm.arenas.interner.intern(outer_dir)
            var ns_syms = List[UInt32]()
            var outer_parent = normpath(dirname(outer_dir))
            for ri in range(len(self._dm.pg.auto_import_dirs)):
                var canon_root = normpath(
                    canonicalize_or_norm_with_fs(
                        self._dm.files.fs, self._dm.pg.auto_import_dirs[ri]
                    )
                )
                if canon_root.byte_length() == 0:
                    continue
                var rev_names = List[String]()
                var walk = outer_parent.copy()
                var matched = False
                var depth = 0
                while walk.byte_length() > 0 and depth < 64:
                    if walk == canon_root:
                        matched = True
                        break
                    rev_names.append(basename(walk))
                    var up = dirname(walk)
                    if up.byte_length() == 0 or up == walk:
                        break
                    walk = up^
                    depth += 1
                if matched:
                    for ni in range(len(rev_names) - 1, -1, -1):
                        ns_syms.append(
                            self._dm.arenas.interner.intern(rev_names[ni])
                        )
                    break
            var ns_span = (
                self._dm.pg.push_syms(ImmSpan(ns_syms)) if len(ns_syms)
                > 0 else SliceSpan.EMPTY
            )
            var outer_spec = ModuleSpec(
                ModuleSpecKind.source_package,
                outer_canon_sym,
                outer_sym,
                ns_span,
            )
            var cur_h = PackageProvider.load_package(
                self._dm.pg,
                self._dm.mojoc,
                self._dm.arenas,
                diag,
                self._dm.files,
                outer_spec,
                ImmSpan(ns_syms),
                FileSpan(fid, 0, 0),
                self._dm.pg.top_level_module,
                outer_dir,
            )
            var cur_mod = cur_h.module_id
            for pi in range(len(pkg_chain) - 2, -1, -1):
                var sub_sym = self._dm.arenas.interner.intern(
                    basename(pkg_chain[pi])
                )
                var sub_m = self._dm.try_import_sub_module(
                    diag, cur_mod, sub_sym
                )
                if sub_m.is_valid():
                    cur_mod = sub_m
            if _is_init_file_name(fname):
                self._dm.files.entries[Int(fid.raw)].owner_module = cur_mod
                var init_d = self._dm.pg.init_decl_of_package.find(
                    cur_mod
                ).or_else(DeclId.INVALID)
                self._file_modules[canon] = cur_mod
                if init_d.is_valid():
                    self._file_decls[canon] = init_d
                return (fid, cur_mod, init_d)
            var mod_sym = self._dm.arenas.interner.intern(_strip_ext(fname))
            var child_m = self._dm.try_import_sub_module(diag, cur_mod, mod_sym)
            if child_m.is_valid():
                self._dm.files.entries[Int(fid.raw)].owner_module = child_m
                var ch = self._dm.pg.get_handle(child_m)
                self._file_modules[canon] = child_m
                if ch.root_decl.is_valid():
                    self._file_decls[canon] = ch.root_decl
                return (fid, child_m, ch.root_decl)

        # Standalone source module
        if case .some(existing_m) = self._dm.pg.canonical_to_module.find(canon):
            var eh = self._dm.pg.get_handle(existing_m)
            self._file_modules[canon] = existing_m
            if eh.root_decl.is_valid():
                self._file_decls[canon] = eh.root_decl
            return (fid, existing_m, eh.root_decl)

        var mod_name = _strip_ext(fname)
        var mod_sym = self._dm.arenas.interner.intern(mod_name)
        var canon_sym = self._dm.arenas.interner.intern(canon)
        var spec = ModuleSpec(
            ModuleSpecKind.source_module, canon_sym, mod_sym, SliceSpan.EMPTY
        )
        var mod_id = self._dm.pg.alloc_module_slot(
            PackageHandle(
                ModuleId.INVALID,
                DeclId.INVALID,
                ScopeId.INVALID,
                SliceSpan.EMPTY,
                spec^,
                ModuleId.INVALID,
            )
        )
        self._dm.files.entries[Int(fid.raw)].owner_module = mod_id
        self._dm.pg.module_parent[mod_id] = self._dm.pg.top_level_module
        self._dm.pg.raw_path_by_module[mod_id] = canon.copy()
        self._dm.pg.canonical_to_module[canon] = mod_id
        self._dm.pg.canonical_import_locs[mod_id] = FileSpan(fid, 0, 0)
        self._dm.pg.module_mounts[mod_id] = mod_name.copy()
        self._dm.pg.file_of_module[mod_id] = fid
        var file_decl = self._dm.index_file_module(
            diag,
            fid,
            mod_id,
            mod_sym,
            self._dm.pg.top_level_decl,
            self._dm.pg.top_level_scope,
        )
        var init_scope = self._dm.arenas.decls.get_signature(
            file_decl
        ).members_scope
        self._dm.pg.handles[Int(mod_id.raw)].root_decl = file_decl
        self._dm.pg.handles[Int(mod_id.raw)].init_scope = init_scope
        self._file_modules[canon] = mod_id
        self._file_decls[canon] = file_decl
        return (fid, mod_id, file_decl)

    @inline(.never)
    def _reset_sig_dirty_file(mut self, canon: String, new_src: String):
        """Reset Phase 1/2 state for a single signature-dirty file without touching
        `WorkspaceBase` (`.mojoc`) or any clean files."""
        var fid_opt = self._file_ids_in_dm.find(canon)
        var fd_opt = self._file_decls.find(canon)
        if not fid_opt or not fd_opt:
            return
        var fid = fid_opt.value()
        var file_decl = fd_opt.value()
        if not self._dm.files.has_file(fid):
            return
        self._dm.files.entries[Int(fid.raw)].text = new_src.copy()
        self._dm.files.entries[Int(fid.raw)].is_parsed = False
        self._dm.files.entries[Int(fid.raw)].ast_idx = 0xFFFF_FFFF

        if self._dm.arenas.decls.has_signature(file_decl):
            var msc = self._dm.arenas.decls.get_signature(
                file_decl
            ).members_scope
            if msc.is_valid():
                self._dm.arenas.scopes.clear_scope(msc)
                _ = self._dm.expanded_wildcards.pop(msc, default=False)
                _ = self._dm.imported_extensions.pop(
                    msc, default=List[DeclId]()
                )
                var rm_ext_pairs = List[Tuple[ModuleId, ScopeId]]()
                for kv in self._dm.imported_extension_pairs.items():
                    if kv.key[1] == msc:
                        rm_ext_pairs.append(kv.key)
                for i in range(len(rm_ext_pairs)):
                    _ = self._dm.imported_extension_pairs.pop(
                        rm_ext_pairs[i], default=False
                    )
                var kept_submods = Dict[ImportedSubmodKey, ModuleId]()
                for kv in self._dm.imported_submodules.items():
                    if kv.key.scope != msc:
                        kept_submods[kv.key] = kv.value
                self._dm.imported_submodules = kept_submods^

        self._dm.arenas.decls.clear_body(file_decl)
        _ = self._dm.pg.dep_edges.pop(fid, default=List[FileId]())

        # Remove stale per-file `decl_ast_ref`, `stmt_scope_map`, `fn_arg_decls`
        var rm_decls = List[DeclId]()
        for kv in self._dm.decl_ast_ref.items():
            if kv.value[0] == fid:
                rm_decls.append(kv.key)
        for i in range(len(rm_decls)):
            _ = self._dm.decl_ast_ref.pop(
                rm_decls[i], default=(FileId.INVALID, StmtId.INVALID)
            )
            try:
                _ = self._dm.import_meta.pop(rm_decls[i])
            except:
                pass
            _ = self._dm.import_resolved_target.pop(
                rm_decls[i], default=DeclId.INVALID
            )
            _ = self._dm.import_resolved_module.pop(
                rm_decls[i], default=ModuleId.INVALID
            )
            _ = self._dm.import_target_leaf_module.pop(
                rm_decls[i], default=ModuleId.INVALID
            )
            self._dm.finalized_sig_decls.discard(rm_decls[i])
            self._dm.finalized_where_decls.discard(rm_decls[i])

        var rm_stmts = List[Tuple[FileId, StmtId]]()
        for kv in self._dm.stmt_scope_map.items():
            if kv.key[0] == fid:
                rm_stmts.append(kv.key)
        for i in range(len(rm_stmts)):
            _ = self._dm.stmt_scope_map.pop(
                rm_stmts[i], default=List[ScopeId]()
            )

        var rm_fn_args = List[Tuple[DeclId, UInt32]]()
        for kv in self._dm.fn_arg_decls.items():
            if self._dm.arenas.decls.is_valid_id(kv.value):
                if self._dm.arenas.decls.get_entry(kv.value).span.file == fid:
                    rm_fn_args.append(kv.key)
        for i in range(len(rm_fn_args)):
            _ = self._dm.fn_arg_decls.pop(rm_fn_args[i], default=DeclId.INVALID)

        if case .some(mid) = self._file_modules.find(canon):
            var rm_exts = List[Tuple[ModuleId, UInt32]]()
            for kv in self._dm.source_extension_table.items():
                if kv.key[0] == mid:
                    rm_exts.append(kv.key)
            for i in range(len(rm_exts)):
                _ = self._dm.source_extension_table.pop(
                    rm_exts[i], default=List[DeclId]()
                )
        self._dm.container_ext_children_cache.clear()

        var kept_unsafe = List[Tuple[OriginId, OriginId, FileSpan, UInt8]]()
        for i in range(len(self._dm.unsafe_ref_conversions)):
            if self._dm.unsafe_ref_conversions[i][2].file != fid:
                kept_unsafe.append(self._dm.unsafe_ref_conversions[i])
        self._dm.unsafe_ref_conversions = kept_unsafe^

        var kept_mlir = List[Tuple[FileId, UInt32, ExprId, ScopeId, FileSpan]]()
        for i in range(len(self._dm.deferred_mlir_type_checks)):
            if self._dm.deferred_mlir_type_checks[i][0] != fid:
                kept_mlir.append(self._dm.deferred_mlir_type_checks[i])
        self._dm.deferred_mlir_type_checks = kept_mlir^

    @inline(.never)
    def _try_prepare_body_only_file(
        mut self,
        canon: String,
        new_src: String,
        mut parse_diag: DiagnosticEngine,
        cancel: CancelToken,
    ) -> Bool:
        """Re-parse a body-only edited file in place and remap its existing `DeclId`s
        without bumping `sig_revision` or touching importers."""
        var fid_opt = self._file_ids_in_dm.find(canon)
        var fd_opt = self._file_decls.find(canon)
        if not fid_opt or not fd_opt:
            return False
        var fid = fid_opt.value()
        var file_decl = fd_opt.value()
        if not self._dm.files.has_file(fid):
            return False
        var ast_idx = self._dm.files.entries[Int(fid.raw)].ast_idx
        if ast_idx == 0xFFFF_FFFF or Int(ast_idx) >= len(self._dm.files.asts):
            return False
        if not self._dm.arenas.decls.has_body(file_decl):
            return False

        var max_depth = (
            self.config.max_expr_nesting_depth if self.config.max_expr_nesting_depth
            > 0 else MAX_PARSE_EXPR_DEPTH
        )
        var stream = lex_source(
            fid, new_src, self._dm.arenas.interner, parse_diag, cancel=cancel
        )
        var new_ast = parse_tokens(
            stream^,
            new_src,
            self._dm.arenas.interner,
            parse_diag,
            max_expr_nesting_depth=max_depth,
            cancel=cancel,
        )
        if new_ast.cancelled:
            return False

        var old_children = List[DeclId]()
        var ch_v = self._dm.arenas.decls.decl_ids_view(
            self._dm.arenas.decls.get_body(file_decl).child_decls
        )
        for i in range(len(ch_v)):
            old_children.append(ch_v[i])

        if not _remap_decls_to_new_ast_stmts(
            self._dm, fid, new_ast, old_children, new_ast.module_stmts, 0
        ):
            return False

        self._dm.files.entries[Int(fid.raw)].text = new_src.copy()
        self._dm.files.entries[Int(fid.raw)].is_parsed = True
        self._dm.files.asts[Int(ast_idx)] = new_ast^

        # Clear per-file `stmt_scope_map` and `unsafe_ref_conversions` before re-running Phases 3-5
        var rm_stmts = List[Tuple[FileId, StmtId]]()
        for kv in self._dm.stmt_scope_map.items():
            if kv.key[0] == fid:
                rm_stmts.append(kv.key)
        for i in range(len(rm_stmts)):
            _ = self._dm.stmt_scope_map.pop(
                rm_stmts[i], default=List[ScopeId]()
            )
        var kept_unsafe = List[Tuple[OriginId, OriginId, FileSpan, UInt8]]()
        for i in range(len(self._dm.unsafe_ref_conversions)):
            if self._dm.unsafe_ref_conversions[i][2].file != fid:
                kept_unsafe.append(self._dm.unsafe_ref_conversions[i])
        self._dm.unsafe_ref_conversions = kept_unsafe^
        return True

    @inline(.never)
    def _update_reverse_deps_for_file(mut self, canon: String):
        var fid_opt = self._file_ids_in_dm.find(canon)
        if not fid_opt:
            return
        var fid = fid_opt.value()
        var deps = Set[String]()
        if case .some(edge_fids) = self._dm.pg.dep_edges.find(fid):
            for i in range(len(edge_fids)):
                var dep_fid = edge_fids[i]
                if self._dm.files.has_file(dep_fid):
                    var dep_canon = self._dm.files.entries[
                        Int(dep_fid.raw)
                    ].canonical_path
                    if dep_canon.byte_length() > 0 and dep_canon != canon:
                        deps.add(dep_canon.copy())
        # Also include resolved import modules for this file
        for kv in self._dm.decl_ast_ref.items():
            if kv.value[0] != fid:
                continue
            var d = kv.key
            if not self._dm.arenas.decls.is_valid_id(d):
                continue
            if self._dm.arenas.decls.get_entry(d).kind != DeclKind.import_decl:
                continue
            var tmod = self._dm.import_target_leaf_module.find(d).or_else(
                self._dm.import_resolved_module.find(d).or_else(
                    ModuleId.INVALID
                )
            )
            if tmod.is_valid():
                if case .some(dep_fid) = self._dm.pg.file_of_module.find(tmod):
                    if self._dm.files.has_file(dep_fid):
                        var dep_canon = self._dm.files.entries[
                            Int(dep_fid.raw)
                        ].canonical_path
                        if dep_canon.byte_length() > 0 and dep_canon != canon:
                            deps.add(dep_canon.copy())
        self.reverse_deps.set_file_deps(canon, deps)

    @inline(.never)
    def _build_and_store_artifact(
        mut self,
        canon: String,
        fid: FileId,
        file_decl: DeclId,
        p12_records: List[DiagnosticRecord],
        run_diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
        dm_paths: List[String],
        include_invalid_file_diags: Bool,
        was_cancelled: Bool,
    ) raises:
        var snap_interner = StringInterner()
        var snap = self.vfs.get_snapshot(canon, snap_interner)
        self._last_snapshots[canon] = snap

        var file_diag = DiagnosticEngine()
        _append_record_list_to_diag(p12_records, file_diag)
        _copy_committed_records_for_file(
            run_diag,
            fid,
            file_diag,
            include_invalid_file=include_invalid_file_diags,
        )
        if self.config.strict_origins:
            file_diag.apply_strict_origins_policy()

        var ast_idx = self._dm.files.entries[Int(fid.raw)].ast_idx
        var per_file_typed = phase3.typed_info.filter_for_file(fid)
        var mod_scope = self._dm.arenas.decls.get_signature(
            file_decl
        ).members_scope if self._dm.arenas.decls.has_signature(
            file_decl
        ) else ScopeId.INVALID
        var spatial_idx = SpatialSpanIndex(file_id=fid)
        var sem_idx = FileSemanticIndex(file_id=fid, file_path=canon)
        if ast_idx != 0xFFFF_FFFF and Int(ast_idx) < len(self._dm.files.asts):
            ref ast = self._dm.files.asts[Int(ast_idx)]
            if file_diag.committed_error_count() > 0:
                var stmt_ranges = List[StmtErrorRange]()
                collect_stmt_error_ranges(ast, stmt_ranges)
                file_diag.suppress_secondary_cascades(stmt_ranges)
            spatial_idx = SpatialSpanIndex.build(
                ast, per_file_typed.stmt_scopes, default_scope=mod_scope
            )
            sem_idx = FileSemanticIndex.build(
                fid, canon, ast, per_file_typed, self._dm
            )

        var digest = compute_diag_digest(file_diag, dm_paths)
        var artifact = FileCheckArtifact(
            file_id=fid,
            path=canon,
            file_revision=self.workspace_revision,
            sig_revision=self.sig_revision,
            snapshot=snap,
            body_arena=FileBodyArena(file_id=fid),
            typed_info=per_file_typed^,
            phase4_summary=phase4.copy(),
            spatial_index=spatial_idx^,
            semantic_index=sem_idx^,
            diag=file_diag^,
            diag_digest=digest,
            cancelled=was_cancelled,
        )
        self.file_artifacts[canon] = QueryCell(
            value=FrozenArc(artifact^),
            verified_at=self.workspace_revision,
            changed_at=self.workspace_revision,
            input_digest=snap.get().interface_fingerprint,
        )

    @inline(.never)
    def _run_incremental_check(
        mut self,
        target_paths: List[String],
        cancel: CancelToken = CancelToken.none(),
    ) raises:
        """Core incremental checking orchestrator supporting:
        - O(1) `verified_at` fast-path on clean cached files
        - Body-only early-cutoff re-check (re-checking ONLY edited file)
        - Signature/import closure re-check (re-indexing & re-checking ONLY `dirty`)
        """
        self._ensure_base_loaded()
        self._sync_dm_filesystem()
        self.last_rechecked_files.clear()

        if cancel.is_cancelled():
            return

        # 1. Partition dirty files into signature-dirty vs body-only-dirty
        var sig_dirty_list = List[String]()
        var body_dirty_list = List[String]()
        for i in range(len(self._workspace_files)):
            var p = self._workspace_files[i]
            if p in self._pending_sig_dirty or p not in self._file_decls:
                sig_dirty_list.append(p.copy())
            elif p in self._pending_body_dirty or p not in self.file_artifacts:
                body_dirty_list.append(p.copy())

        # Also include any explicitly requested target not yet registered
        for i in range(len(target_paths)):
            var tp = self._add_workspace_file(target_paths[i])
            if tp.byte_length() == 0:
                continue
            if tp not in self._file_decls and tp not in self._pending_sig_dirty:
                self._pending_sig_dirty.add(tp.copy())
                sig_dirty_list.append(tp.copy())
            elif (
                tp not in self.file_artifacts
                and tp not in self._pending_sig_dirty
                and tp not in self._pending_body_dirty
            ):
                body_dirty_list.append(tp.copy())

        # Advance `verified_at` in O(1) for all clean cached workspace files!
        for i in range(len(self._workspace_files)):
            var p = self._workspace_files[i]
            if (
                p not in self._pending_sig_dirty
                and p not in self._pending_body_dirty
                and p in self.file_artifacts
            ):
                self.file_artifacts[p].mark_verified(self.workspace_revision)

        if len(sig_dirty_list) == 0 and len(body_dirty_list) == 0:
            return

        var saved_cancel = self._dm.cancel
        if cancel.enabled:
            self._dm.cancel = cancel

        # 2. Try body-only fast path first; escalate any structural mismatch to sig_dirty
        var confirmed_body_paths = List[String]()
        var body_parse_diags = Dict[String, List[DiagnosticRecord]]()
        for i in range(len(body_dirty_list)):
            var p = body_dirty_list[i]
            var src = self.vfs.read_text(p)
            var pdiag = DiagnosticEngine()
            if self._try_prepare_body_only_file(p, src, pdiag, cancel):
                confirmed_body_paths.append(p.copy())
                var fid_b = self._file_ids_in_dm[p]
                body_parse_diags[p] = _snapshot_committed_records_for_file(
                    pdiag, fid_b
                )
            else:
                self.sig_revision += 1
                var closure = self.reverse_deps.bfs_dirty_closure_single(p)
                for df in closure:
                    if df not in self._pending_sig_dirty:
                        self._pending_sig_dirty.add(df.copy())
                        sig_dirty_list.append(df.copy())
                        self._evict_artifact(df)

        # 3. Signature-dirty Phase 1/2 re-indexing (ZERO `.mojoc` re-decode!)
        var recheck_paths = List[String]()
        var recheck_decls = List[DeclId]()
        var p12_diag = DiagnosticEngine()

        if len(sig_dirty_list) > 0:
            self.sig_rebuild_count += 1
            # Pre-register / reset all signature-dirty files before Phase 1/2
            var dirty_sources = List[String](capacity=len(sig_dirty_list))
            for i in range(len(sig_dirty_list)):
                var p = sig_dirty_list[i]
                var src = self.vfs.read_text(p)
                dirty_sources.append(src.copy())
                if p in self._file_decls:
                    self._reset_sig_dirty_file(p, src)
                else:
                    _ = self._dm.files.register_file(
                        p,
                        src.copy(),
                        ModuleId.INVALID,
                        self._dm.arenas.interner,
                    )

            var dirty_root_decls = List[DeclId]()
            var standalone_dirs = List[String]()
            for i in range(len(sig_dirty_list)):
                var p = sig_dirty_list[i]
                var reg = self._register_or_get_dm_file(
                    p, dirty_sources[i], p12_diag
                )
                if reg[2].is_valid():
                    dirty_root_decls.append(reg[2])
                    if not CheckerDriver._is_inside_source_package(
                        self._dm, reg[1]
                    ):
                        var td = dirname(p)
                        if (
                            td.byte_length() > 0
                            and not CheckerDriver._dir_in_list(
                                td, standalone_dirs
                            )
                        ):
                            standalone_dirs.append(td^)

            var phase12_checked = List[DeclId]()
            CheckerDriver._run_phase1_and_2(
                self._dm,
                p12_diag,
                dirty_root_decls,
                standalone_dirs,
                phase12_checked,
            )
            CheckerDriver._run_phase2b_sig_finalize(
                self.config, self._dm, p12_diag
            )
            for i in range(len(sig_dirty_list)):
                var p = sig_dirty_list[i]
                if case .some(fid) = self._file_ids_in_dm.find(p):
                    self._phase12_diags_by_file[
                        p
                    ] = _snapshot_committed_records_for_file(p12_diag, fid)
                self._update_reverse_deps_for_file(p)
                if case .some(fd) = self._file_decls.find(p):
                    recheck_paths.append(p.copy())
                    recheck_decls.append(fd)

        for i in range(len(confirmed_body_paths)):
            var p = confirmed_body_paths[i]
            if p not in self._pending_sig_dirty:
                if case .some(fd) = self._file_decls.find(p):
                    recheck_paths.append(p.copy())
                    recheck_decls.append(fd)

        # 4. Run Phases 3, 4, 5 ONLY on `recheck_decls`!
        var run_diag = DiagnosticEngine()
        var phase3 = Phase3Summary()
        if not self.config.disable_prebuilt_packages:
            phase3 = run_phase3_sema(
                self._dm,
                run_diag,
                recheck_decls,
                self.config.defines,
                self.config.loop_unrolling_warn_threshold,
                self.config.allow_comptime_ffi,
                self.config.interpreter_libs,
                self.config.ffi_policy,
                cancel=cancel,
            )
        var phase4 = run_phase4_comptime_pass_with_summary(
            self._dm,
            run_diag,
            recheck_decls,
            self.config.defines,
            self.config.loop_unrolling_warn_threshold,
            self.config.allow_comptime_ffi,
            self.config.interpreter_libs,
            phase3.completed,
            phase3.poisoned_exprs.copy(),
            phase3.handled_assign_exprs.copy(),
            self.config.target_triple,
            self.config.strict_target_asserts,
            self.config.ffi_policy,
        )
        var sealed = seal_for_phase5(
            self._dm, run_diag, recheck_decls, phase3, phase4
        )
        _ = run_phase5_lifetimes(
            self._dm,
            sealed,
            run_diag,
            recheck_decls,
            phase3,
            phase4,
            self.config.strict_origins,
            True,
            self.config.strict_generic_exclusivity,
            cancel=cancel,
        )

        self._dm.cancel = saved_cancel
        var was_cancelled = cancel.is_cancelled() or phase3.cancelled

        # 5. Materialize & cache `FileCheckArtifact` for each re-checked file
        var exported = self._dm.files.export_paths_and_sources()
        for i in range(len(recheck_paths)):
            var p = recheck_paths[i]
            var fd = recheck_decls[i]
            var fid = self._file_ids_in_dm[p]
            var p12_recs = List[DiagnosticRecord]()
            if p in body_parse_diags:
                p12_recs = body_parse_diags[p].copy()
            elif p in self._phase12_diags_by_file:
                p12_recs = self._phase12_diags_by_file[p].copy()
            self._build_and_store_artifact(
                canon=p,
                fid=fid,
                file_decl=fd,
                p12_records=p12_recs,
                run_diag=run_diag,
                phase3=phase3,
                phase4=phase4,
                dm_paths=exported[0],
                include_invalid_file_diags=(len(recheck_paths) == 1),
                was_cancelled=was_cancelled,
            )
            self.last_rechecked_files.add(p.copy())
            self._pending_sig_dirty.discard(p)
            self._pending_body_dirty.discard(p)

    @inline(.never)
    def check_workspace(
        mut self, cancel: CancelToken = CancelToken.none()
    ) raises:
        """Incrementally check all dirty files in the workspace, skipping clean files
        in O(1) and spending 0ms decoding `.mojoc` on warm checks."""
        self._run_incremental_check(self._workspace_files.copy(), cancel=cancel)

    @inline(.never)
    def check_file(
        mut self,
        path: String,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> FrozenArc[FileCheckArtifact]:
        """Incrementally check `path` (re-checking only dirty files as needed) and
        return its retained `FrozenArc[FileCheckArtifact]`."""
        var canon = self._add_workspace_file(path)
        var targets: List[String] = [canon.copy()]
        self._run_incremental_check(targets, cancel=cancel)
        if case .some(cell) = self.file_artifacts.find(canon):
            return cell.value
        raise Error(t"failed to produce FileCheckArtifact for '{canon}'")

    @inline(.never)
    def collect_workspace_diagnostics(
        mut self, cancel: CancelToken = CancelToken.none()
    ) raises -> Tuple[DiagnosticEngine, List[String], List[String]]:
        """Ensure the workspace is up to date and return a merged `DiagnosticEngine`
        plus `(file_paths, file_sources)` matching batch `CheckerDriver.check_files`.
        """
        self.check_workspace(cancel=cancel)
        var merged = DiagnosticEngine()
        for i in range(len(self._workspace_files)):
            var p = self._workspace_files[i]
            if case .some(cell) = self.file_artifacts.find(p):
                ref fdiag = cell.get().diag
                for ri in range(len(fdiag.records)):
                    if not fdiag.is_committed[ri] or fdiag.is_discarded[ri]:
                        continue
                    ref rec = fdiag.records[ri]
                    var did = merged.emit_committed(
                        rec.code,
                        rec.span,
                        rec.message,
                        rec.severity,
                        rec.custom_else_msg,
                    )
                    for ni in range(len(rec.notes)):
                        merged.add_note(
                            did, rec.notes[ni].span, rec.notes[ni].message
                        )
        var exported = self._dm.files.export_paths_and_sources()
        return (merged^, exported[0].copy(), exported[1].copy())

    @inline(.never)
    def render_workspace_diagnostics_human(
        mut self, cancel: CancelToken = CancelToken.none()
    ) raises -> String:
        """Render workspace diagnostics identically to batch `render_human_diagnostics`.
        """
        var bundle = self.collect_workspace_diagnostics(cancel=cancel)
        var counts = count_deduplicated_errors_warnings(bundle[0])
        return render_human_diagnostics(
            len(self._workspace_files),
            counts[0],
            counts[1],
            bundle[0],
            bundle[1],
            bundle[2],
        )

    @inline(.never)
    def render_workspace_diagnostics_json(
        mut self, cancel: CancelToken = CancelToken.none()
    ) raises -> String:
        """Render workspace diagnostics identically to batch `render_json_diagnostics`.
        """
        var bundle = self.collect_workspace_diagnostics(cancel=cancel)
        var counts = count_deduplicated_errors_warnings(bundle[0])
        var exit_code = 1 if (
            counts[0] > 0 or (self.config.warnings_as_errors and counts[1] > 0)
        ) else 0
        return render_json_diagnostics(
            exit_code,
            counts[0],
            counts[1],
            bundle[0],
            bundle[1],
            bundle[2],
        )

    @inline(.never)
    def find_references(
        mut self,
        decl_id: DeclId,
        include_decl: Bool = True,
        cancel: CancelToken = CancelToken.none(),
    ) raises -> Tuple[List[FileRefLocation], Bool]:
        """Visibility-pruned, mention-filtered cross-file `find_references` over
        all workspace files (including `.mojoc` stdlib declarations)."""
        self.check_workspace(cancel=cancel)
        var eff = unwrap_import_decl_fast(self._dm, decl_id)
        if not eff.is_valid() or not self._dm.arenas.decls.is_valid_id(eff):
            return (List[FileRefLocation](), False)
        var entry = self._dm.arenas.decls.get_entry(eff).copy()
        var vis = WorkspaceRefIndex.classify_visibility(eff, self._dm.arenas)
        var decl_name = String(
            self._dm.arenas.interner.resolve_ref(entry.name_sym)
        ) if entry.name_sym != 0 else String("")
        var decl_file = String("")
        if entry.span.file.is_valid() and self._dm.files.has_file(
            entry.span.file
        ):
            decl_file = self._dm.files.entries[
                Int(entry.span.file.raw)
            ].canonical_path.copy()
        var decl_pkg_dir = dirname(
            decl_file
        ) if decl_file.byte_length() > 0 else String("")
        var ckey = canonical_decl_key_for_dm(eff, self._dm)

        var file_pkg_dirs = Dict[String, String]()
        var sem_indices = Dict[String, FileSemanticIndex]()
        for i in range(len(self._workspace_files)):
            var fp = self._workspace_files[i]
            file_pkg_dirs[fp] = dirname(fp)
            if case .some(cell) = self.file_artifacts.find(fp):
                sem_indices[fp] = cell.get().semantic_index.copy()

        return WorkspaceRefIndex.find_references(
            decl_id=eff,
            canonical_key=ckey,
            decl_name=decl_name,
            decl_name_sym=entry.name_sym,
            decl_file=decl_file,
            decl_pkg_dir=decl_pkg_dir,
            visibility=vis,
            all_files=self._workspace_files,
            file_pkg_dirs=file_pkg_dirs,
            reverse_deps=self.reverse_deps.reverse_deps,
            snapshots=self._last_snapshots,
            semantic_indices=sem_indices,
            include_decl=include_decl,
            cancel=cancel,
        )
