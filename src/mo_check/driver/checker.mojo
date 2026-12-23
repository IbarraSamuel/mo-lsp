"""Pure-query 6-phase semantic checker driver (M2b Phase 1b/2 + M3-M5 phase slots)."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.os.path import basename, dirname, join, normpath
from mo_check.diag.engine import DiagnosticEngine, StmtErrorRange
from mo_check.diag.render import count_deduplicated_errors_warnings
from mo_check.eval.comptime_ffi import ComptimeFFIPolicy
from mo_check.eval.sig_finalize import SignatureFinalizer
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.eval.comptime_cf import run_phase4_comptime_pass_with_summary
from mo_check.eval.comptime_core import Phase4Summary
from mo_check.lifetimes.pipeline import run_phase5_lifetimes
from mo_check.sema.infer import Phase3Summary, run_phase3_sema
from mo_check.sema.phase5_seal import seal_for_phase5
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
    FileId,
    FileSpan,
    ModuleId,
    ScopeId,
    SliceSpan,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.module_loader import (
    ModuleSpec,
    ModuleSpecKind,
    PackageHandle,
    PackageProvider,
    canonicalize_or_norm,
    is_source_package_dir,
)
from mo_check.mojoc.materializer import MojocArenas
from mo_check.mojoc.mpkg import (
    MojoVersion,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
)
from mo_check.syntax.ast import collect_stmt_error_ranges
from mo_check.syntax.parser import MAX_PARSE_EXPR_DEPTH
from mo_check.vfs.fs import FsEntryKind


comptime DEFAULT_CHECKER_LOOP_THRESHOLD: UInt64 = 65536


@fieldwise_init
struct CheckerConfig(Copyable, Movable):
    """Configuration options driving pure-query semantic checking."""

    var include_roots: List[String]
    var defines: List[String]
    var strict_origins: Bool
    var strict_generic_exclusivity: Bool
    var ignore_incompatible_precompiled_file_errors: Bool
    var expected_mlir_checksum: Optional[String]
    var expected_mojo_version: Optional[MojoVersion]
    var disable_prebuilt_packages: Bool
    var loop_unrolling_warn_threshold: UInt64
    var allow_comptime_ffi: Bool
    var ffi_policy: ComptimeFFIPolicy
    var interpreter_libs: List[String]
    var warnings_as_errors: Bool
    var target_triple: String
    var strict_target_asserts: Bool
    var max_expr_nesting_depth: Int
    var target_paths: List[String]

    def __init__(out self):
        self.include_roots = List[String]()
        self.defines = List[String]()
        self.strict_origins = False
        self.strict_generic_exclusivity = False
        self.ignore_incompatible_precompiled_file_errors = False
        self.expected_mlir_checksum = None
        self.expected_mojo_version = None
        self.disable_prebuilt_packages = False
        self.loop_unrolling_warn_threshold = DEFAULT_CHECKER_LOOP_THRESHOLD
        self.allow_comptime_ffi = False
        self.ffi_policy = ComptimeFFIPolicy.cli_opt_in_typed
        self.interpreter_libs = List[String]()
        self.warnings_as_errors = False
        self.target_triple = ""
        self.strict_target_asserts = False
        self.max_expr_nesting_depth = MAX_PARSE_EXPR_DEPTH
        self.target_paths = List[String]()


struct CheckResult(Movable):
    """Completed checking state with arenas, diagnostics, loaded file tables, and counts.
    """

    var arenas: MojocArenas
    var diag: DiagnosticEngine
    var file_paths: List[String]
    var file_sources: List[String]
    var root_modules: List[ModuleId]
    var error_count: Int
    var warning_count: Int
    var exit_code: Int

    def __init__(
        out self,
        var arenas: MojocArenas,
        var diag: DiagnosticEngine,
        var file_paths: List[String],
        var file_sources: List[String],
        var root_modules: List[ModuleId],
        error_count: Int,
        warning_count: Int,
        exit_code: Int,
    ):
        self.arenas = arenas^
        self.diag = diag^
        self.file_paths = file_paths^
        self.file_sources = file_sources^
        self.root_modules = root_modules^
        self.error_count = error_count
        self.warning_count = warning_count
        self.exit_code = exit_code


def _strip_source_ext(name: String) -> String:
    if name.endswith(".mojo"):
        return String(name[byte = 0 : name.byte_length() - 5])
    if name.endswith(".🔥"):
        return String(name[byte = 0 : name.byte_length() - 4])
    return name.copy()


def _is_init_file(name: String) -> Bool:
    return name == "__init__.mojo" or name == "__init__.🔥"


def _compute_dedup_counts(diag: DiagnosticEngine) -> Tuple[Int, Int]:
    return count_deduplicated_errors_warnings(diag)


struct CheckerDriver:
    """Pure-query 6-phase semantic checker orchestrator."""

    @staticmethod
    def _configure_materializer(
        config: CheckerConfig, mut dm: DeclMaterializer
    ):
        dm.files.max_expr_nesting_depth = (
            config.max_expr_nesting_depth if config.max_expr_nesting_depth
            > 0 else MAX_PARSE_EXPR_DEPTH
        )
        dm.strict_generic_exclusivity = config.strict_generic_exclusivity
        dm.pg.auto_import_dirs = config.include_roots.copy()
        dm.pg.disable_prebuilt_packages = config.disable_prebuilt_packages
        dm.pg.ignore_incompatible_precompiled_file_errors = (
            config.ignore_incompatible_precompiled_file_errors
        )

        # Dynamic baseline from active environment std.mojoc (overridden by CLI flags)
        if case .some(hdr) = detect_active_std_mojoc_header():
            dm.pg.native_mojo_version = hdr.mojo_version.copy()
            dm.pg.native_mlir_checksum = hdr.mlir_checksum.copy()
            dm.pg.expected_mojo_version = hdr.mojo_version.copy()
            dm.pg.expected_mlir_checksum = hdr.mlir_checksum.copy()

        if case .some(ver) = config.expected_mojo_version:
            dm.pg.expected_mojo_version = ver.copy()

        if case .some(cksum) = config.expected_mlir_checksum:
            dm.pg.expected_mlir_checksum = cksum.copy()
            dm.pg.has_explicit_checksum = True

        # Append active environment std.mojoc dir at lowest priority (after -I and working_dir)
        if not config.disable_prebuilt_packages:
            if case .some(std_path) = find_default_std_mojoc_path():
                var std_dir = dirname(std_path)
                if std_dir.byte_length() > 0:
                    var std_dir_canon = canonicalize_or_norm(std_dir)
                    var std_file_canon = canonicalize_or_norm(std_path)
                    var user_supplied_bundled_dir = False
                    for i in range(len(dm.pg.auto_import_dirs)):
                        var root_i = dm.pg.auto_import_dirs[i]
                        if canonicalize_or_norm(root_i) == std_dir_canon:
                            user_supplied_bundled_dir = True
                            break
                        var user_std_cand = join(root_i, "std.mojoc")
                        if (
                            dm.files.fs.stat_kind(user_std_cand)
                            == FsEntryKind.file
                            and canonicalize_or_norm(user_std_cand)
                            == std_file_canon
                        ):
                            user_supplied_bundled_dir = True
                            break
                    if not user_supplied_bundled_dir:
                        dm.pg.bundled_std_mojoc_path = std_file_canon.copy()
                    dm.pg.include_dirs.append(std_dir^)

    @staticmethod
    def _register_target_file(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        fpath: String,
        var fsrc: String,
    ) raises -> Tuple[ModuleId, DeclId]:
        var fid = dm.files.register_file(
            fpath, fsrc^, ModuleId.INVALID, dm.arenas.interner
        )
        if not dm.pg.main_file_id.is_valid():
            dm.pg.main_file_id = fid

        var canon_file = canonicalize_or_norm(fpath)
        var fdir = dirname(canon_file)
        var fname = basename(canon_file)

        # Detect enclosing source_package chain so relative imports inside package files work
        var pkg_chain = List[String]()
        var cur_dir = normpath(fdir)
        var steps = 0
        while cur_dir.byte_length() > 0 and steps < 64:
            if not is_source_package_dir(cur_dir):
                break
            pkg_chain.append(cur_dir.copy())
            var parent_dir = dirname(cur_dir)
            if parent_dir.byte_length() == 0 or parent_dir == cur_dir:
                break
            cur_dir = parent_dir^
            steps += 1

        if len(pkg_chain) > 0:
            # pkg_chain is innermost..outermost; load outermost first
            var outer_dir = pkg_chain[len(pkg_chain) - 1]
            var outer_name = basename(outer_dir)
            var outer_sym = dm.arenas.interner.intern(outer_name)
            var outer_canon_sym = dm.arenas.interner.intern(outer_dir)

            # Detect pure-namespace parent segments under -I roots (e.g. -I src with src/mo_check/ir)
            var ns_syms = List[UInt32]()
            var outer_parent = normpath(dirname(outer_dir))
            for ri in range(len(dm.pg.auto_import_dirs)):
                var canon_root = normpath(
                    canonicalize_or_norm(dm.pg.auto_import_dirs[ri])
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
                        ns_syms.append(dm.arenas.interner.intern(rev_names[ni]))
                    break

            var ns_span = (
                dm.pg.push_syms(ImmSpan(ns_syms)) if len(ns_syms)
                > 0 else SliceSpan.EMPTY
            )
            var outer_spec = ModuleSpec(
                ModuleSpecKind.source_package,
                outer_canon_sym,
                outer_sym,
                ns_span,
            )
            var cur_h = PackageProvider.load_package(
                dm.pg,
                dm.mojoc,
                dm.arenas,
                diag,
                dm.files,
                outer_spec,
                ImmSpan(ns_syms),
                FileSpan(fid, 0, 0),
                dm.pg.top_level_module,
                outer_dir,
            )
            var cur_mod = cur_h.module_id
            # Descend any nested source_packages down to innermost package dir
            for pi in range(len(pkg_chain) - 2, -1, -1):
                var sub_dir = pkg_chain[pi]
                var sub_sym = dm.arenas.interner.intern(basename(sub_dir))
                var sub_m = dm.try_import_sub_module(diag, cur_mod, sub_sym)
                if sub_m.is_valid():
                    cur_mod = sub_m

            if _is_init_file(fname):
                dm.files.entries[Int(fid.raw)].owner_module = cur_mod
                var init_decl = dm.pg.init_decl_of_package.find(
                    cur_mod
                ).or_else(DeclId.INVALID)
                return (cur_mod, init_decl)
            else:
                var mod_sym = dm.arenas.interner.intern(
                    _strip_source_ext(fname)
                )
                var child_m = dm.try_import_sub_module(diag, cur_mod, mod_sym)
                if child_m.is_valid():
                    dm.files.entries[Int(fid.raw)].owner_module = child_m
                    var ch = dm.pg.get_handle(child_m)
                    return (child_m, ch.root_decl)

        # Standalone source_module outside any source_package
        var mod_name = _strip_source_ext(fname)
        var mod_sym = dm.arenas.interner.intern(mod_name)
        var canon_sym = dm.arenas.interner.intern(canon_file)
        if canon_file in dm.pg.canonical_to_module:
            var existing_m = dm.pg.canonical_to_module[canon_file]
            var eh = dm.pg.get_handle(existing_m)
            return (existing_m, eh.root_decl)

        var spec = ModuleSpec(
            ModuleSpecKind.source_module,
            canon_sym,
            mod_sym,
            SliceSpan.EMPTY,
        )
        var mod_id = dm.pg.alloc_module_slot(
            PackageHandle(
                ModuleId.INVALID,
                DeclId.INVALID,
                ScopeId.INVALID,
                SliceSpan.EMPTY,
                spec^,
                ModuleId.INVALID,
            )
        )
        dm.files.entries[Int(fid.raw)].owner_module = mod_id
        dm.pg.module_parent[mod_id] = dm.pg.top_level_module
        dm.pg.raw_path_by_module[mod_id] = fpath.copy()
        dm.pg.canonical_to_module[canon_file] = mod_id
        dm.pg.canonical_import_locs[mod_id] = FileSpan(fid, 0, 0)
        dm.pg.module_mounts[mod_id] = mod_name.copy()
        dm.pg.file_of_module[mod_id] = fid

        var file_decl = dm.index_file_module(
            diag,
            fid,
            mod_id,
            mod_sym,
            dm.pg.top_level_decl,
            dm.pg.top_level_scope,
        )
        var init_scope = dm.arenas.decls.get_signature(file_decl).members_scope
        dm.pg.handles[Int(mod_id.raw)].root_decl = file_decl
        dm.pg.handles[Int(mod_id.raw)].init_scope = init_scope
        return (mod_id, file_decl)

    @staticmethod
    def _is_inside_source_package(
        dm: DeclMaterializer, mod_id: ModuleId
    ) -> Bool:
        if not dm.pg.has_module(mod_id):
            return False
        var cur = mod_id
        var steps = 0
        while cur.is_valid() and dm.pg.has_module(cur) and steps < 64:
            var h = dm.pg.get_handle(cur)
            if h.alias_of.is_valid():
                cur = h.alias_of
                h = dm.pg.get_handle(cur)
            if h.spec.kind == ModuleSpecKind.source_package:
                return True
            if case .some(fid) = dm.pg.file_of_module.find(cur):
                if dm.files.has_file(fid):
                    var fp = dm.files.entries[Int(fid.raw)].path
                    if is_source_package_dir(dirname(canonicalize_or_norm(fp))):
                        return True
            var parent_m = dm.pg.module_parent.find(cur).or_else(
                ModuleId.INVALID
            )
            if not parent_m.is_valid() or parent_m == cur:
                return False
            cur = parent_m
            steps += 1
        return False

    @staticmethod
    def _file_decl_canon_path(
        dm: DeclMaterializer, file_decl: DeclId
    ) -> String:
        if not dm.arenas.decls.is_valid_id(file_decl):
            return String("")
        var f = dm.arenas.decls.get_entry(file_decl).span.file
        if f.is_valid() and dm.files.has_file(f):
            return canonicalize_or_norm(dm.files.entries[Int(f.raw)].path)
        var mod_id = dm.arenas.decls.get_entry(file_decl).owner_module
        if case .some(fid) = dm.pg.file_of_module.find(mod_id):
            if dm.files.has_file(fid):
                return canonicalize_or_norm(dm.files.entries[Int(fid.raw)].path)
        return String("")

    @staticmethod
    def _dir_in_list(dir_path: String, dirs: List[String]) -> Bool:
        if dir_path.byte_length() == 0:
            return False
        var i = 0
        while i < len(dirs):
            if dirs[i] == dir_path:
                return True
            i += 1
        return False

    @staticmethod
    def _is_sibling_standalone_module(
        dm: DeclMaterializer,
        file_decl: DeclId,
        target_standalone_dirs: List[String],
    ) -> Bool:
        if len(target_standalone_dirs) == 0 or not dm.arenas.decls.is_valid_id(
            file_decl
        ):
            return False
        var mod_id = dm.arenas.decls.get_entry(file_decl).owner_module
        if not dm.pg.has_module(mod_id):
            return False
        var eff_mod = mod_id
        var h = dm.pg.get_handle(eff_mod)
        if h.alias_of.is_valid():
            eff_mod = h.alias_of
            h = dm.pg.get_handle(eff_mod)
        if h.spec.kind != ModuleSpecKind.source_module:
            return False
        if CheckerDriver._is_inside_source_package(dm, eff_mod):
            return False
        var fpath = CheckerDriver._file_decl_canon_path(dm, file_decl)
        if fpath.byte_length() == 0:
            return False
        return CheckerDriver._dir_in_list(
            dirname(fpath), target_standalone_dirs
        )

    @staticmethod
    def _is_direct_local_non_std_pkg_file(
        dm: DeclMaterializer,
        file_decl: DeclId,
        target_standalone_dirs: List[String],
    ) -> Bool:
        if len(target_standalone_dirs) == 0 or not dm.arenas.decls.is_valid_id(
            file_decl
        ):
            return False
        if dm.is_std_package_decl(file_decl):
            return False
        var fpath = CheckerDriver._file_decl_canon_path(dm, file_decl)
        if fpath.byte_length() == 0:
            return False
        var pdir = dirname(fpath)
        if CheckerDriver._dir_in_list(pdir, target_standalone_dirs):
            return True
        var gpdir = dirname(pdir)
        return CheckerDriver._dir_in_list(gpdir, target_standalone_dirs)

    @staticmethod
    def _enqueue_module_source_decls(
        dm: DeclMaterializer,
        mod_id: ModuleId,
        target_standalone_dirs: List[String],
        mut worklist: List[DeclId],
        mut queued: Dict[DeclId, Bool],
        mut body_checked_set: Dict[DeclId, Bool],
    ):
        if not dm.pg.has_module(mod_id):
            return
        var eff_mod = mod_id
        var h = dm.pg.get_handle(eff_mod)
        if h.alias_of.is_valid():
            eff_mod = h.alias_of
            h = dm.pg.get_handle(eff_mod)
        if h.spec.kind == ModuleSpecKind.precompiled:
            return
        if case .some(init_d) = dm.pg.init_decl_of_package.find(eff_mod):
            if (
                init_d.is_valid()
                and dm.arenas.decls.get_entry(init_d).source_kind
                == DeclOriginSource.mojo_source
                and init_d not in queued
            ):
                var is_sib = CheckerDriver._is_sibling_standalone_module(
                    dm, init_d, target_standalone_dirs
                )
                var is_local_pkg = (
                    CheckerDriver._is_direct_local_non_std_pkg_file(
                        dm, init_d, target_standalone_dirs
                    )
                )
                if is_sib or is_local_pkg:
                    queued[init_d] = True
                    worklist.append(init_d)
                    if is_sib:
                        body_checked_set[init_d] = True
        if h.root_decl.is_valid():
            var re = dm.arenas.decls.get_entry(h.root_decl).copy()
            if (
                re.kind == DeclKind.file_module_decl
                and re.source_kind == DeclOriginSource.mojo_source
                and h.root_decl not in queued
            ):
                var is_sib = CheckerDriver._is_sibling_standalone_module(
                    dm, h.root_decl, target_standalone_dirs
                )
                var is_local_pkg = (
                    CheckerDriver._is_direct_local_non_std_pkg_file(
                        dm, h.root_decl, target_standalone_dirs
                    )
                )
                if is_sib or is_local_pkg:
                    queued[h.root_decl] = True
                    worklist.append(h.root_decl)
                    if is_sib:
                        body_checked_set[h.root_decl] = True

    @staticmethod
    def _run_phase1_and_2(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        root_file_decls: List[DeclId],
        mut body_checked_files: List[DeclId],
    ) raises:
        var empty_dirs = List[String]()
        Self._run_phase1_and_2(
            dm, diag, root_file_decls, empty_dirs, body_checked_files
        )

    @staticmethod
    def _run_phase1_and_2(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        root_file_decls: List[DeclId],
        target_standalone_dirs: List[String],
        mut body_checked_files: List[DeclId],
    ) raises:
        var worklist = List[DeclId]()
        var queued = Dict[DeclId, Bool]()
        var checked = Dict[DeclId, Bool]()
        var body_checked_set = Dict[DeclId, Bool]()

        for i in range(len(root_file_decls)):
            var fd = root_file_decls[i]
            if fd.is_valid() and fd not in queued:
                queued[fd] = True
                body_checked_set[fd] = True
                worklist.append(fd)

        var idx = 0
        while idx < len(worklist):
            var file_decl = worklist[idx]
            idx += 1
            if file_decl in checked:
                continue
            checked[file_decl] = True
            if file_decl in body_checked_set:
                body_checked_files.append(file_decl)

            var body = dm.materialize_decl_body(diag, file_decl)
            var mscope = dm.arenas.decls.get_signature(
                file_decl
            ).members_scope if dm.arenas.decls.has_signature(
                file_decl
            ) else ScopeId.INVALID
            if mscope.is_valid():
                dm._expand_scope_wildcards(diag, mscope)

            var children = List[DeclId]()
            var ch_view = dm.arenas.decls.decl_ids_view(body.child_decls)
            for ci in range(len(ch_view)):
                children.append(ch_view[ci])

            for ci in range(len(children)):
                var cd = children[ci]
                var ce = dm.arenas.decls.get_entry(cd).copy()
                _ = dm.resolve_decl_signature(diag, cd, ce.span)

                if ce.kind == DeclKind.import_decl:
                    if cd in dm.import_resolved_module:
                        CheckerDriver._enqueue_module_source_decls(
                            dm,
                            dm.import_resolved_module[cd],
                            target_standalone_dirs,
                            worklist,
                            queued,
                            body_checked_set,
                        )
                    if cd in dm.import_target_leaf_module:
                        CheckerDriver._enqueue_module_source_decls(
                            dm,
                            dm.import_target_leaf_module[cd],
                            target_standalone_dirs,
                            worklist,
                            queued,
                            body_checked_set,
                        )
                elif (
                    ce.kind == DeclKind.struct_decl
                    or ce.kind == DeclKind.enum_decl
                    or ce.kind == DeclKind.union_decl
                    or ce.kind == DeclKind.trait_decl
                    or ce.kind == DeclKind.extension_decl
                ):
                    var cbody = dm.materialize_decl_body(diag, cd, ce.span)
                    var members = List[DeclId]()
                    var mv = dm.arenas.decls.decl_ids_view(cbody.child_decls)
                    for mi in range(len(mv)):
                        members.append(mv[mi])
                    for mi in range(len(members)):
                        var md = members[mi]
                        var me = dm.arenas.decls.get_entry(md).copy()
                        _ = dm.resolve_decl_signature(diag, md, me.span)
                        if me.kind == DeclKind.import_decl:
                            if md in dm.import_resolved_module:
                                CheckerDriver._enqueue_module_source_decls(
                                    dm,
                                    dm.import_resolved_module[md],
                                    target_standalone_dirs,
                                    worklist,
                                    queued,
                                    body_checked_set,
                                )

            # Enqueue any sibling/local source modules newly loaded via wildcard expansion
            while len(dm.wildcard_loaded_modules) > 0:
                var wm = dm.wildcard_loaded_modules.pop()
                CheckerDriver._enqueue_module_source_decls(
                    dm,
                    wm,
                    target_standalone_dirs,
                    worklist,
                    queued,
                    body_checked_set,
                )

    @staticmethod
    def _run_phase2b_sig_finalize(
        config: CheckerConfig,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
    ):
        """Phase 2b hook: finalize all loaded `mojo_source` signatures & `where`
        clauses before Phase 3 so `DeclSignature` is immutable in Phases 3 & 5.
        """
        if config.disable_prebuilt_packages:
            return
        var defines = DefinesTable()
        for i in range(len(config.defines)):
            defines.parse_cli_define(config.defines[i])
        SignatureFinalizer.finalize_all_loaded_decls(
            dm,
            diag,
            defines,
            config.target_triple,
            config.ffi_policy,
        )

    @staticmethod
    def _run_phase3_deferred(
        config: CheckerConfig,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        checked_source_files: List[DeclId],
    ) -> Phase3Summary:
        """M4 Phase 3 hook: bidirectional inference, ParamInf, traits, overloads.
        """
        if config.disable_prebuilt_packages:
            return Phase3Summary()
        return run_phase3_sema(
            dm,
            diag,
            checked_source_files,
            config.defines,
            config.loop_unrolling_warn_threshold,
            config.allow_comptime_ffi,
            config.interpreter_libs,
            config.ffi_policy,
            populate_lsp_tables=False,
        )

    @staticmethod
    def _run_phase4_deferred(
        config: CheckerConfig,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        checked_source_files: List[DeclId],
        phase3: Phase3Summary,
    ) -> Phase4Summary:
        """M3 Phase 4 hook: Layer 2 comptime symbolic folding & bounded BytecodeInterpreter.
        """
        return run_phase4_comptime_pass_with_summary(
            dm,
            diag,
            checked_source_files,
            config.defines,
            config.loop_unrolling_warn_threshold,
            config.allow_comptime_ffi,
            config.interpreter_libs,
            phase3.completed,
            phase3.poisoned_exprs.copy(),
            phase3.handled_assign_exprs.copy(),
            config.target_triple,
            config.strict_target_asserts,
            config.ffi_policy,
        )

    @staticmethod
    def _run_phase5_deferred(
        config: CheckerConfig,
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        checked_source_files: List[DeclId],
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        """M5 Phase 5 hook: seals `dm` ahead of Phase 5, then runs read-only
        (`imm dm`) semantic CFG, origins, exclusivity & lifetimes/value semantics.
        """
        var sealed = seal_for_phase5(
            dm, diag, checked_source_files, phase3, phase4
        )
        _ = run_phase5_lifetimes(
            dm,
            sealed,
            diag,
            checked_source_files,
            phase3,
            phase4,
            config.strict_origins,
            True,
            config.strict_generic_exclusivity,
            retain_summary=False,
        )

    @staticmethod
    def check_files(
        config: CheckerConfig,
        var file_paths: List[String],
        var file_sources: List[String],
    ) -> CheckResult:
        """Execute Phase 1a + Phase 1b/2 checking over explicit file buffers."""
        var dm = DeclMaterializer()
        var diag = DiagnosticEngine()
        if (
            config.target_triple.byte_length() > 0
            and TargetDescriptor.from_triple(config.target_triple) is None
        ):
            _ = diag.emit(
                "invalid-target-triple",
                FileSpan.INVALID,
                String(
                    "invalid --target triple '",
                    config.target_triple,
                    "' (supported: ",
                    TargetDescriptor.supported_triples_summary(),
                    ")",
                ),
            )
            return CheckResult(
                dm^.into_arenas(),
                diag^,
                file_paths^,
                file_sources^,
                List[ModuleId](),
                1,
                0,
                2,
            )
        CheckerDriver._configure_materializer(config, dm)

        var root_modules = List[ModuleId]()
        var root_file_decls = List[DeclId]()
        var target_standalone_dirs = List[String]()
        var n = min(len(file_paths), len(file_sources))

        # Pre-register all caller buffers before any `load_package` disk reads
        # so unsaved in-memory buffers inside source packages are never overwritten.
        for i in range(n):
            var fid_pre = dm.files.register_file(
                file_paths[i],
                file_sources[i].copy(),
                ModuleId.INVALID,
                dm.arenas.interner,
            )
            if not dm.pg.main_file_id.is_valid():
                dm.pg.main_file_id = fid_pre

        for i in range(n):
            try:
                var reg = CheckerDriver._register_target_file(
                    dm, diag, file_paths[i], file_sources[i].copy()
                )
                if reg[0].is_valid():
                    root_modules.append(reg[0])
                if reg[1].is_valid():
                    root_file_decls.append(reg[1])
                    if not CheckerDriver._is_inside_source_package(dm, reg[0]):
                        var tdir = dirname(canonicalize_or_norm(file_paths[i]))
                        if (
                            tdir.byte_length() > 0
                            and not CheckerDriver._dir_in_list(
                                tdir, target_standalone_dirs
                            )
                        ):
                            target_standalone_dirs.append(tdir^)
            except err:
                _ = diag.emit(
                    "driver-load-error",
                    FileSpan.INVALID,
                    String(err),
                )
        file_sources.clear()

        var body_checked_files = List[DeclId]()
        try:
            CheckerDriver._run_phase1_and_2(
                dm,
                diag,
                root_file_decls,
                target_standalone_dirs,
                body_checked_files,
            )
        except err:
            _ = diag.emit(
                "driver-check-error",
                FileSpan.INVALID,
                String(err),
            )

        CheckerDriver._run_phase2b_sig_finalize(config, dm, diag)
        dm.mojoc.evict_all_raw_buffers()
        comptime _PHASE_CHUNK_SIZE = 2
        if (
            not config.disable_prebuilt_packages
            and len(body_checked_files) > _PHASE_CHUNK_SIZE
        ):
            var chunk_start = 0
            while chunk_start < len(body_checked_files):
                var chunk_end = min(
                    chunk_start + _PHASE_CHUNK_SIZE, len(body_checked_files)
                )
                var chunk_files = List[DeclId](capacity=chunk_end - chunk_start)
                for ci in range(chunk_start, chunk_end):
                    chunk_files.append(body_checked_files[ci])
                var phase3 = CheckerDriver._run_phase3_deferred(
                    config, dm, diag, chunk_files
                )
                var phase4 = CheckerDriver._run_phase4_deferred(
                    config, dm, diag, chunk_files, phase3
                )
                CheckerDriver._run_phase5_deferred(
                    config, dm, diag, chunk_files, phase3, phase4
                )
                dm.mojoc.evict_all_raw_buffers()
                if len(dm.clean_no_proj_types) > 8192:
                    dm.clean_no_proj_types.clear()
                if len(dm.clean_no_alias_pes) > 8192:
                    dm.clean_no_alias_pes.clear()
                if len(dm.container_ext_children_cache) > 4096:
                    dm.container_ext_children_cache.clear()
                chunk_start = chunk_end
        else:
            var phase3 = CheckerDriver._run_phase3_deferred(
                config, dm, diag, body_checked_files
            )
            var phase4 = CheckerDriver._run_phase4_deferred(
                config, dm, diag, body_checked_files, phase3
            )
            CheckerDriver._run_phase5_deferred(
                config, dm, diag, body_checked_files, phase3, phase4
            )

        # Phase 6: policy elevation (`--strict-origins`) & AST-scoped cascade suppression
        if config.strict_origins:
            diag.apply_strict_origins_policy()
        if diag.committed_error_count() > 0:
            var files_with_errors = Set[UInt32]()
            for ri in range(len(diag.records)):
                if diag.is_committed[ri] and not diag.is_discarded[ri]:
                    var f_id = diag.records[ri].span.file
                    if f_id.is_valid():
                        files_with_errors.add(f_id.raw)
            var stmt_ranges = List[StmtErrorRange]()
            for ai in range(len(dm.files.asts)):
                if dm.files.asts[ai].file_id.raw in files_with_errors:
                    collect_stmt_error_ranges(dm.files.asts[ai], stmt_ranges)
            diag.suppress_secondary_cascades(stmt_ranges)

        var (
            exported_paths,
            exported_sources,
        ) = dm.files.take_paths_and_sources()
        var counts = _compute_dedup_counts(diag)
        var errors = counts[0]
        var warnings = counts[1]
        var exit_code = 0
        if errors > 0 or (config.warnings_as_errors and warnings > 0):
            exit_code = 1

        return CheckResult(
            dm^.into_arenas(),
            diag^,
            exported_paths^,
            exported_sources^,
            root_modules^,
            errors,
            warnings,
            exit_code,
        )


def check_files(
    config: CheckerConfig,
    var file_paths: List[String],
    var file_sources: List[String],
) -> CheckResult:
    """Convenience entry point wrapping CheckerDriver.check_files."""
    return CheckerDriver.check_files(config, file_paths^, file_sources^)
