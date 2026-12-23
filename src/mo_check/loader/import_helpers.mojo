"""Phase 1/2 import resolution helpers, cycle/poison diagnostics, and source/mojoc body materialization."""

from std.collections import Dict, ImmSpan, List
from std.os.path import join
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
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.traits_ir import (
    ConformanceRecord,
    ConformanceSourceKind,
    ConformanceSpec,
)
from mo_check.mojoc.dialects import (
    DIALECT_LIT,
    LitImportProps,
    LitUnresolvedImportProps,
    LitUnresolvedWildcardImportProps,
)
from mo_check.mojoc.materializer import MojocArenas, MojocMaterializer
from mo_check.mojoc.mlir_bytecode import (
    BytecodeHandleCodec,
    MLIRBytecodeFile,
    MojocOpKind,
    ParsedOpHeader,
)
from mo_check.vfs.fs import FsEntryKind
from .bridge_types import (
    ActiveDeclStack,
    ComptimeScopeHook,
    SourceImportMeta,
    SourceWildcardMeta,
)
from .module_loader import (
    ModuleSpec,
    ModuleSpecKind,
    PackageGraphArena,
    PackageHandle,
    PackageProvider,
    SourceFileTable,
    _join_sym_dots,
    canonicalize_or_norm_with_fs,
)
from .scope_indexer import (
    _index_stmt_into_scope_impl,
    index_existing_file_module_impl,
    index_fn_body_scopes_impl,
)


def _emit_cycle_diagnostic_impl(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    active_decls: ActiveDeclStack,
    decl: DeclId,
    entry: DeclEntry,
    use_site: FileSpan,
) -> DiagId:
    var name = String(arenas.interner.resolve_ref(entry.name_sym))
    if name.byte_length() == 0:
        name = String("<declaration>")
    var err_span = entry.span if entry.span.file.is_valid() else use_site
    var did = diag.emit(
        "recursive-decl-cycle",
        err_span,
        String(
            "attempt to resolve a recursive reference to declaration '",
            name,
            "'",
        ),
    )
    # Attach stack-trace notes
    var n_frames = len(active_decls.frames)
    for idx in range(n_frames - 1, -1, -1):
        var fr = active_decls.frames[idx].copy()
        var fe = arenas.decls.get_entry(fr.decl).copy()
        var fname = String(arenas.interner.resolve_ref(fe.name_sym))
        var note_span = fr.use_site if fr.use_site.file.is_valid() else fe.span
        if note_span.file.is_valid():
            diag.add_note(
                did,
                note_span,
                String("by declaration '", fname, "'"),
            )
        if fr.decl == decl:
            break
    if use_site.file.is_valid():
        diag.add_note(did, use_site, "referenced through this use")
    arenas.decls.mark_erroneous(decl, did)
    return did


def _poison_decl_signature_impl(
    mut arenas: MojocArenas, decl: DeclId, diag_id: DiagId
) -> DeclSignature:
    arenas.decls.mark_erroneous(decl, diag_id)
    if arenas.decls.has_signature(decl):
        return arenas.decls.get_signature(decl).copy()
    var err_tid = arenas.types.make_error_type(diag_id)
    var sig = DeclSignature(
        decl,
        err_tid,
        SliceSpan.EMPTY,
        SliceSpan.EMPTY,
        SliceSpan.EMPTY,
        ScopeId.INVALID,
        True,
        TypeConvention.memory_only,
        0,
        False,
    )
    _ = arenas.decls.set_signature(decl, sig.copy())
    return sig^


# ------------------------------------------------------------------
# Unified DeclMaterializer (resolve_decl_signature & materialize_decl_body)
# ------------------------------------------------------------------


def _decode_mojoc_import_path_attr_impl(
    mut arenas: MojocArenas,
    mut mojoc: MojocMaterializer,
    archive_idx: UInt16,
    attr_idx: Int,
) raises -> Tuple[UInt16, List[UInt32]]:
    mojoc.archives[Int(archive_idx)].cache.decode_attr(
        mojoc.archives[Int(archive_idx)].bc,
        attr_idx,
        arenas.interner,
    )
    var rec = mojoc.archives[Int(archive_idx)].cache.attrs[attr_idx].copy()
    var rel_level = UInt16(rec.int_val0 if rec.int_val0 > 0 else 0)
    var comps = List[UInt32](capacity=Int(rec.child_attrs.count))
    for i in range(Int(rec.child_attrs.count)):
        var str_attr_idx = Int(
            mojoc.archives[Int(archive_idx)].cache.u32_pool[
                Int(rec.child_attrs.start) + i
            ]
        )
        comps.append(
            mojoc.archives[Int(archive_idx)].cache.get_string_attr_sym(
                mojoc.archives[Int(archive_idx)].bc,
                str_attr_idx,
                arenas.interner,
            )
        )
    return (rel_level, comps^)


def _find_enclosing_module_for_decl_impl(
    mut arenas: MojocArenas,
    mut mojoc: MojocMaterializer,
    mut pg: PackageGraphArena,
    decl: DeclId,
) raises -> ModuleId:
    var chain = List[DeclId]()
    var cur = decl
    var steps = 0
    var base_mod = ModuleId.INVALID
    while cur.is_valid() and steps < 64:
        if case .some(m) = pg.decl_to_module.find(cur):
            base_mod = m
            break
        chain.append(cur)
        cur = arenas.decls.get_entry(cur).parent_decl
        steps += 1
    if base_mod.is_valid() and len(chain) > 0:
        var cur_mod = base_mod
        for idx in range(len(chain) - 1, -1, -1):
            var target_d = chain[idx]
            var ch = pg.get_handle(cur_mod)
            if (
                ch.spec.kind == ModuleSpecKind.precompiled
                and ch.root_decl.is_valid()
                and not mojoc._is_active(ch.root_decl)
            ):
                PackageProvider.ensure_mojoc_package_populated(
                    pg, mojoc, arenas, cur_mod
                )
            if case .some(next_m) = pg.decl_to_module.find(target_d):
                cur_mod = next_m
            else:
                return cur_mod
        return cur_mod
    if base_mod.is_valid():
        return base_mod
    var e = arenas.decls.get_entry(decl).copy()
    return e.owner_module


def _materialize_mojoc_import_body_impl(
    mut arenas: MojocArenas,
    mut mojoc: MojocMaterializer,
    decl: DeclId,
    entry: DeclEntry,
) raises:
    arenas.decls.set_resolvedness(decl, DeclResolvedness.body)
    var region_sec_off = BytecodeHandleCodec.region_offset(
        entry.bytecode_handle
    )
    var child_decls = List[DeclId]()
    var arch_opt = mojoc.decl_to_archive.find(decl)
    if region_sec_off > 0 and arch_opt:
        var archive_idx = arch_opt.value()
        var members_scope = arenas.decls.get_signature(decl).members_scope
        if not members_scope.is_valid():
            members_scope = arenas.scopes.create_scope(
                ScopeKind.module_scope, entry.scope, decl
            )
        mojoc.archives[Int(archive_idx)].ensure_raw_loaded()
        var bc_len = mojoc.archives[Int(archive_idx)].bc.raw_len()
        var sc = mojoc.archives[Int(archive_idx)].bc.cursor_at(
            region_sec_off, bc_len
        )
        var sec = MLIRBytecodeFile.read_section_header(sc)
        _ = sc^
        var rc = mojoc.archives[Int(archive_idx)].bc.cursor_at(
            sec.payload_start, sec.payload_start + sec.payload_len
        )
        var reg = MLIRBytecodeFile.read_region_header(rc)
        var child_ops = List[ParsedOpHeader]()
        for _ in range(reg.num_blocks):
            var blk = MLIRBytecodeFile.read_block_header(rc)
            for _ in range(blk.num_ops):
                var ch = mojoc.archives[Int(archive_idx)].bc.read_op_header(rc)
                mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rc, ch)
                child_ops.append(ch^)
        _ = rc^
        var dummy_w = List[ConformanceId]()
        for ci in range(len(child_ops)):
            var ch = child_ops[ci].copy()
            var ch_kind = mojoc.archives[Int(archive_idx)].bc.op_kind(ch)
            mojoc._materialize_container_child(
                archive_idx,
                decl,
                members_scope,
                entry.owner_module,
                ch,
                ch_kind,
                child_decls,
                dummy_w,
                arenas,
            )
    var ch_span = arenas.decls.push_decl_ids(ImmSpan(child_decls))
    _ = arenas.decls.set_body(
        decl,
        DeclBody(
            decl,
            StmtId.INVALID,
            ExprId.INVALID,
            None,
            ch_span,
            SliceSpan.EMPTY,
        ),
    )


# ------------------------------------------------------------------
# Package Navigation, __init__ Redirect, selfReferential Guard & Extensions
# ------------------------------------------------------------------


def _traverse_sub_modules_impl(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    mut mojoc: MojocMaterializer,
    mut pg: PackageGraphArena,
    mut files: SourceFileTable,
    start_mod: ModuleId,
    segs: List[UInt32],
    loc: FileSpan,
    emit_errors: Bool = True,
) raises -> ModuleId:
    var cur = start_mod
    for i in range(len(segs)):
        if not pg.has_module(cur):
            return ModuleId.INVALID
        var h = pg.get_handle(cur)
        if h.alias_of.is_valid():
            cur = h.alias_of
            h = pg.get_handle(cur)
        if h.spec.kind == ModuleSpecKind.precompiled:
            PackageProvider.ensure_mojoc_package_populated(
                pg, mojoc, arenas, cur
            )
            h = pg.get_handle(cur)
        if h.spec.kind == ModuleSpecKind.source_module or (
            h.spec.kind == ModuleSpecKind.precompiled
            and h.root_decl.is_valid()
            and arenas.decls.get_entry(h.root_decl).kind
            == DeclKind.file_module_decl
        ):
            if emit_errors:
                var pname = String(
                    arenas.interner.resolve_ref(h.spec.package_name_sym)
                )
                var cname = String(arenas.interner.resolve_ref(segs[i]))
                _ = diag.emit(
                    "import-not-a-package",
                    loc,
                    String(
                        "'",
                        pname,
                        (
                            "' is a module, not a package; it has no nested"
                            " module or package '"
                        ),
                        cname,
                        "'",
                    ),
                )
            return ModuleId.INVALID

        var target_sym = segs[i]
        var nested = pg.nested_modules_snapshot(cur)
        var found_child = ModuleId.INVALID
        for ni in range(len(nested)):
            var cm = nested[ni]
            if pg.get_handle(cm).spec.package_name_sym == target_sym:
                found_child = cm
                break
        if (
            not found_child.is_valid()
            and target_sym == StringInterner.SYM_INIT
            and (
                h.spec.kind == ModuleSpecKind.source_package
                or h.spec.kind == ModuleSpecKind.precompiled
            )
        ):
            found_child = cur
        if not found_child.is_valid():
            if emit_errors:
                if (
                    h.spec.kind == ModuleSpecKind.source_package
                    and not pg.disable_prebuilt_packages
                ):
                    var pkg_dir = pg.raw_path_by_module.find(cur).or_else(
                        String(
                            arenas.interner.resolve_ref(
                                h.spec.canonical_path_sym
                            )
                        )
                    )
                    var cname = String(arenas.interner.resolve_ref(target_sym))
                    var mojoc_cand = join(pkg_dir, cname + ".mojoc")
                    if files.fs.stat_kind(mojoc_cand) == FsEntryKind.file:
                        var cur_mount = pg.module_mounts.find(cur).or_else(
                            String(
                                arenas.interner.resolve_ref(
                                    h.spec.package_name_sym
                                )
                            )
                        )
                        var mount_str = (
                            String(
                                cur_mount, ".", cname
                            ) if cur_mount.byte_length()
                            > 0 else cname.copy()
                        )
                        var canon_m = canonicalize_or_norm_with_fs(
                            files.fs, mojoc_cand
                        )
                        _ = diag.emit(
                            "import-mojoc-mount-invalid",
                            loc,
                            String(
                                "precompiled package '",
                                canon_m,
                                (
                                    "' must be imported directly from an"
                                    " import root, not as '"
                                ),
                                mount_str,
                                "'",
                            ),
                        )
                        return ModuleId.INVALID
                if (
                    h.spec.kind == ModuleSpecKind.source_dir
                    and h.module_id in pg.source_dir_portions
                ):
                    var cname = String(arenas.interner.resolve_ref(target_sym))
                    var portions = pg.source_dir_portions[h.module_id].copy()
                    var sub_res = (
                        PackageProvider.resolve_namespace_sub_module_with_fs(
                            files.fs,
                            arenas,
                            diag,
                            ImmSpan(portions),
                            cname,
                            pg.disable_prebuilt_packages,
                            loc,
                            emit_errors=True,
                        )
                    )
                    if sub_res[1]:
                        return ModuleId.INVALID
                var full_parts = List[UInt32]()
                full_parts.append(h.spec.package_name_sym)
                for j in range(i + 1):
                    full_parts.append(segs[j])
                _ = PackageProvider.emit_missing_module_diagnostic(
                    arenas, diag, ImmSpan(full_parts), loc
                )
            return ModuleId.INVALID
        var ch_h = pg.get_handle(found_child)
        if (
            ch_h.spec.kind != ModuleSpecKind.precompiled
            and not ch_h.root_decl.is_valid()
        ):
            _ = PackageProvider.ensure_source_child_loaded(
                pg,
                mojoc,
                arenas,
                diag,
                files,
                found_child,
                loc,
            )
        elif ch_h.spec.kind == ModuleSpecKind.precompiled:
            PackageProvider.ensure_mojoc_package_populated(
                pg, mojoc, arenas, found_child
            )
        cur = found_child
    return cur


def _resolve_import_target_module_impl(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    mut mojoc: MojocMaterializer,
    mut pg: PackageGraphArena,
    mut files: SourceFileTable,
    enclosing_module: ModuleId,
    relative_dots: UInt16,
    module_path: List[UInt32],
    loc: FileSpan,
    emit_errors: Bool = False,
) raises -> ModuleId:
    if relative_dots > 0:
        var base_res = PackageProvider.resolve_relative_import_base(
            pg, arenas, diag, enclosing_module, relative_dots, loc
        )
        if not base_res[0]:
            return ModuleId.INVALID
        var base_mod = base_res[1]
        if len(module_path) == 0:
            return base_mod
        return _traverse_sub_modules_impl(
            arenas,
            diag,
            mojoc,
            pg,
            files,
            base_mod,
            module_path,
            loc,
            emit_errors=emit_errors,
        )

    if len(module_path) == 0:
        return ModuleId.INVALID

    # Check self-import on standalone source_module
    if pg.has_module(enclosing_module):
        var eh = pg.get_handle(enclosing_module)
        var ep = pg.module_parent.find(enclosing_module).or_else(
            ModuleId.INVALID
        )
        if (
            len(module_path) == 1
            and eh.spec.kind == ModuleSpecKind.source_module
            and ep == pg.top_level_module
            and eh.spec.package_name_sym == module_path[0]
        ):
            if emit_errors:
                var mname = String(arenas.interner.resolve_ref(module_path[0]))
                _ = diag.emit(
                    "import-self",
                    loc,
                    String("module '", mname, "' cannot import itself"),
                )
            return ModuleId.INVALID

    var empty_roots = List[UInt32]()
    # Walk prefix until reaching the first closed entity (source_package, precompiled, source_module),
    # so sub-packages/sub-modules preserve full package parent ancestry for relative imports.
    var prefix = List[UInt32]()
    var root_spec_opt: Optional[ModuleSpec] = None
    var root_end_idx = 0

    for i in range(len(module_path)):
        prefix.append(module_path[i])
        var spec_res = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan(prefix),
            0,
            ImmSpan(empty_roots),
            loc,
            False,
        )
        if not spec_res[0]:
            if emit_errors and not spec_res[1]:
                _ = PackageProvider.emit_missing_module_diagnostic(
                    arenas, diag, ImmSpan(prefix), loc
                )
            return ModuleId.INVALID
        var cand_spec = spec_res[0].value().copy()
        root_spec_opt = cand_spec.copy()
        root_end_idx = i + 1
        if cand_spec.kind != ModuleSpecKind.source_dir:
            break

    if not root_spec_opt:
        return ModuleId.INVALID

    var spec = root_spec_opt.value().copy()
    var ns_parts = pg.syms_snapshot(spec.namespace_path)
    var handle = PackageProvider.load_package(
        pg,
        mojoc,
        arenas,
        diag,
        files,
        spec,
        ImmSpan(ns_parts),
        loc,
        pg.top_level_module,
    )
    if handle.module_id in pg.is_erroneous_module:
        return ModuleId.INVALID
    if root_end_idx < len(module_path):
        var rem = List[UInt32]()
        for i in range(root_end_idx, len(module_path)):
            rem.append(module_path[i])
        return _traverse_sub_modules_impl(
            arenas,
            diag,
            mojoc,
            pg,
            files,
            handle.module_id,
            rem,
            loc,
            emit_errors=emit_errors,
        )
    return handle.module_id


def try_import_sub_module_impl(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    mut mojoc: MojocMaterializer,
    mut pg: PackageGraphArena,
    mut files: SourceFileTable,
    pkg_mod: ModuleId,
    sub_sym: UInt32,
    loc: FileSpan = FileSpan.INVALID,
) raises -> ModuleId:
    """Look up a direct child submodule of `pkg_mod` without emitting missing-module diagnostics.
    """
    var segs: List[UInt32] = [sub_sym]
    return _traverse_sub_modules_impl(
        arenas, diag, mojoc, pg, files, pkg_mod, segs, loc, emit_errors=False
    )


def _ensure_mojoc_wildcard_meta_impl(
    mut arenas: MojocArenas,
    mut mojoc: MojocMaterializer,
    mut pg: PackageGraphArena,
    mut wildcard_meta: Dict[Tuple[ScopeId, UInt32], SourceWildcardMeta],
    scope: ScopeId,
) raises:
    var wimps_len = len(arenas.scopes.wildcard_imports_of(scope))
    if wimps_len == 0 or (scope, UInt32(0)) in wildcard_meta:
        return
    var owner_d = arenas.scopes.owner_decl_of(scope)
    if not owner_d.is_valid():
        return
    var owner_entry = arenas.decls.get_entry(owner_d).copy()
    if owner_entry.source_kind != DeclOriginSource.mojoc_bytecode:
        return
    var arch_opt = mojoc.decl_to_archive.find(owner_d)
    if not arch_opt:
        return
    var archive_idx = arch_opt.value()
    var region_sec_off = BytecodeHandleCodec.region_offset(
        owner_entry.bytecode_handle
    )
    if region_sec_off <= 0:
        return
    var enc_mod = _find_enclosing_module_for_decl_impl(
        arenas, mojoc, pg, owner_d
    )
    mojoc.archives[Int(archive_idx)].ensure_raw_loaded()
    var bc_len = mojoc.archives[Int(archive_idx)].bc.raw_len()
    var sc = mojoc.archives[Int(archive_idx)].bc.cursor_at(
        region_sec_off, bc_len
    )
    var sec = MLIRBytecodeFile.read_section_header(sc)
    _ = sc^
    var rc = mojoc.archives[Int(archive_idx)].bc.cursor_at(
        sec.payload_start, sec.payload_start + sec.payload_len
    )
    var reg = MLIRBytecodeFile.read_region_header(rc)
    var wildcard_ops = List[ParsedOpHeader]()
    for _ in range(reg.num_blocks):
        var blk = MLIRBytecodeFile.read_block_header(rc)
        for _ in range(blk.num_ops):
            var ch = mojoc.archives[Int(archive_idx)].bc.read_op_header(rc)
            mojoc.archives[Int(archive_idx)].bc.skip_op_regions(rc, ch)
            if (
                mojoc.archives[Int(archive_idx)].bc.op_kind(ch)
                == MojocOpKind.lit_unresolved_wildcard_import
            ):
                wildcard_ops.append(ch^)
    _ = rc^
    var limit = min(len(wildcard_ops), wimps_len)
    for wi in range(limit):
        var ch = wildcard_ops[wi].copy()
        if ch.prop_idx < 0:
            continue
        var pc = mojoc.archives[Int(archive_idx)].bc.prop_cursor(ch.prop_idx)
        var props = LitUnresolvedWildcardImportProps.read(pc)
        var mod_path_info = _decode_mojoc_import_path_attr_impl(
            arenas, mojoc, archive_idx, Int(props.module_path)
        )
        wildcard_meta[(scope, UInt32(wi))] = SourceWildcardMeta(
            mod_path_info[0], enc_mod, FileSpan.INVALID
        )


def import_module_extensions_impl(
    mut arenas: MojocArenas,
    mut mojoc: MojocMaterializer,
    mut pg: PackageGraphArena,
    active_decls: ActiveDeclStack,
    source_extension_table: Dict[Tuple[ModuleId, UInt32], List[DeclId]],
    mut imported_extensions: Dict[ScopeId, List[DeclId]],
    mut imported_extension_pairs: Dict[Tuple[ModuleId, ScopeId], Bool],
    source_module: ModuleId,
    dest_scope: ScopeId,
):
    """Propagate __extension blocks from source_module into dest_scope (02 §4.4B).
    """
    if not pg.has_module(source_module) or not dest_scope.is_valid():
        return
    var eff_mod = source_module
    var h = pg.get_handle(eff_mod)
    if h.alias_of.is_valid():
        eff_mod = h.alias_of
        h = pg.get_handle(eff_mod)
    var pair_key = (eff_mod, dest_scope)
    if pair_key in imported_extension_pairs:
        return
    imported_extension_pairs[pair_key] = True
    ref dest_exts = imported_extensions.setdefault(dest_scope, List[DeclId]())
    # Source extensions
    var src_keys = List[Tuple[ModuleId, UInt32]]()
    for entry in source_extension_table.items():
        if entry.key[0] == eff_mod:
            src_keys.append(entry.key)
    for ki in range(len(src_keys)):
        if case .some(found_lst) = source_extension_table.find(src_keys[ki]):
            var lst = found_lst.copy()
            for di in range(len(lst)):
                var ed = lst[di]
                var already = False
                for xi in range(len(dest_exts)):
                    if dest_exts[xi] == ed:
                        already = True
                        break
                if not already:
                    dest_exts.append(ed)
    # .mojoc extensions (check both root_decl and __init__ file_module_decl)
    var mojoc_parent_decls = List[DeclId]()
    if h.root_decl.is_valid():
        mojoc_parent_decls.append(h.root_decl)
    if h.spec.kind == ModuleSpecKind.precompiled:
        try:
            _ = PackageProvider.ensure_mojoc_file_module_init_scope(
                pg, mojoc, arenas, eff_mod
            )
        except:
            pass
        if case .some(init_d) = pg.init_decl_of_package.find(eff_mod):
            if init_d.is_valid():
                if not active_decls.contains(
                    init_d
                ) and not arenas.decls.has_body(init_d):
                    try:
                        mojoc.materialize_mojoc_body(init_d, arenas)
                    except:
                        pass
                if init_d != h.root_decl:
                    mojoc_parent_decls.append(init_d)
    if len(mojoc_parent_decls) > 0:
        var mojoc_keys = List[Tuple[DeclId, UInt32]]()
        for entry in mojoc.extension_table.items():
            if entry.key[0] in mojoc_parent_decls:
                mojoc_keys.append(entry.key)
        for ki in range(len(mojoc_keys)):
            if case .some(found_lst) = mojoc.extension_table.find(
                mojoc_keys[ki]
            ):
                var lst = found_lst.copy()
                for di in range(len(lst)):
                    var ed = lst[di]
                    var already = False
                    for xi in range(len(dest_exts)):
                        if dest_exts[xi] == ed:
                            already = True
                            break
                    if not already:
                        dest_exts.append(ed)


def _materialize_mojo_source_body_impl(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    mut pg: PackageGraphArena,
    mut files: SourceFileTable,
    mut decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    mut decl_var_sym_override: Dict[DeclId, UInt32],
    mut import_meta: Dict[DeclId, SourceImportMeta],
    mut wildcard_meta: Dict[Tuple[ScopeId, UInt32], SourceWildcardMeta],
    mut source_extension_table: Dict[Tuple[ModuleId, UInt32], List[DeclId]],
    mut source_ml_sym_table: Dict[Tuple[DeclId, UInt32], DeclId],
    mut comptime_cf_hooks: Dict[ScopeId, List[ComptimeScopeHook]],
    mut stmt_scope_map: Dict[Tuple[FileId, StmtId], List[ScopeId]],
    decl: DeclId,
    entry: DeclEntry,
) raises:
    arenas.decls.set_resolvedness(decl, DeclResolvedness.body)
    if entry.kind == DeclKind.file_module_decl:
        if decl in pg.file_of_decl:
            var fid = pg.file_of_decl[decl]
            var mscope = arenas.decls.get_signature(
                decl
            ).members_scope if arenas.decls.has_signature(decl) else entry.scope
            _ = index_existing_file_module_impl(
                arenas,
                diag,
                pg,
                files,
                decl_ast_ref,
                decl_var_sym_override,
                import_meta,
                wildcard_meta,
                source_extension_table,
                source_ml_sym_table,
                comptime_cf_hooks,
                stmt_scope_map,
                decl,
                fid,
                entry.owner_module,
                mscope,
            )
        return

    if decl not in decl_ast_ref:
        _ = arenas.decls.set_body(
            decl,
            DeclBody(
                decl,
                StmtId.INVALID,
                ExprId.INVALID,
                None,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
            ),
        )
        return

    var ast_ref = decl_ast_ref[decl]
    var file_id = ast_ref[0]
    var stmt_id = ast_ref[1]
    var ast_idx = files.entries[Int(file_id.raw)].ast_idx
    var stmt_kind = files.asts[Int(ast_idx)].get_stmt(stmt_id).kind

    match entry.kind:
        case .struct_decl | .enum_decl | .union_decl | .trait_decl | .extension_decl:
            if case .type_decl(td_idx) = stmt_kind:
                var td = files.asts[Int(ast_idx)].get_type_decl(td_idx)
                var members_scope = arenas.decls.get_signature(
                    decl
                ).members_scope if arenas.decls.has_signature(
                    decl
                ) else entry.scope
                var body_stmts = List[StmtId]()
                var bview = files.asts[Int(ast_idx)].view_stmt_ids(td.body)
                for i in range(len(bview)):
                    body_stmts.append(bview[i])
                var child_decls = List[DeclId]()
                for i in range(len(body_stmts)):
                    _index_stmt_into_scope_impl(
                        arenas,
                        diag,
                        pg,
                        files,
                        decl_ast_ref,
                        decl_var_sym_override,
                        import_meta,
                        wildcard_meta,
                        source_extension_table,
                        source_ml_sym_table,
                        comptime_cf_hooks,
                        stmt_scope_map,
                        body_stmts[i],
                        file_id,
                        ast_idx,
                        entry.owner_module,
                        decl,
                        entry.kind,
                        members_scope,
                        child_decls,
                    )
                # Register ConformanceRecords in ConformanceArena
                var cids = List[ConformanceId]()
                if arenas.decls.has_signature(decl):
                    var specs = arenas.decls.conformance_specs_view(
                        arenas.decls.get_signature(decl).conformances
                    )
                    var spec_list = List[ConformanceSpec](capacity=len(specs))
                    for si in range(len(specs)):
                        spec_list.append(specs[si])
                    var src_kind = (
                        ConformanceSourceKind.extension_decl if entry.kind
                        == DeclKind.extension_decl else ConformanceSourceKind.struct_decl
                    )
                    for si in range(len(spec_list)):
                        var cid = arenas.conformances.add_conformance(
                            ConformanceRecord(
                                decl,
                                spec_list[si],
                                src_kind,
                                decl,
                                SliceSpan.EMPTY,
                                SliceSpan.EMPTY,
                                False,
                                DiagId.INVALID,
                            )
                        )
                        cids.append(cid)
                var ch_span = arenas.decls.push_decl_ids(ImmSpan(child_decls))
                var wi_span = arenas.decls.push_conformance_ids(ImmSpan(cids))
                _ = arenas.decls.set_body(
                    decl,
                    DeclBody(
                        decl,
                        stmt_id,
                        ExprId.INVALID,
                        None,
                        ch_span,
                        wi_span,
                    ),
                )

        case .fn_decl:
            var first_stmt = StmtId.INVALID
            if case .def_decl(dd_idx) = stmt_kind:
                var dd = files.asts[Int(ast_idx)].get_def_decl(dd_idx)
                var bview = files.asts[Int(ast_idx)].view_stmt_ids(dd.body)
                if len(bview) > 0:
                    first_stmt = bview[0]
            var fn_children = index_fn_body_scopes_impl(
                arenas,
                diag,
                pg,
                files,
                decl_ast_ref,
                decl_var_sym_override,
                import_meta,
                wildcard_meta,
                source_extension_table,
                source_ml_sym_table,
                comptime_cf_hooks,
                stmt_scope_map,
                decl,
            )
            var ch_span = arenas.decls.push_decl_ids(ImmSpan(fn_children))
            _ = arenas.decls.set_body(
                decl,
                DeclBody(
                    decl,
                    first_stmt,
                    ExprId.INVALID,
                    None,
                    ch_span,
                    SliceSpan.EMPTY,
                ),
            )

        case .alias_decl:
            var init_e = ExprId.INVALID
            if case .comptime_decl(cd_idx) = stmt_kind:
                init_e = (
                    files.asts[Int(ast_idx)].get_comptime_decl(cd_idx).init_expr
                )
            _ = arenas.decls.set_body(
                decl,
                DeclBody(
                    decl,
                    stmt_id,
                    init_e,
                    None,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                ),
            )

        case .var_decl | .field_decl:
            var init_e = ExprId.INVALID
            if case .var_decl(_, _, _, ie, _) = stmt_kind:
                init_e = ie
            _ = arenas.decls.set_body(
                decl,
                DeclBody(
                    decl,
                    stmt_id,
                    init_e,
                    None,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                ),
            )

        case _:
            _ = arenas.decls.set_body(
                decl,
                DeclBody(
                    decl,
                    stmt_id,
                    ExprId.INVALID,
                    None,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                ),
            )


@fieldwise_init
struct ImportedSubmodKey(Equatable, Hashable, TrivialRegisterPassable):
    """Scope-local explicit dotted submodule import key: `(scope, parent_mod, child_sym)`.
    """

    var scope: ScopeId
    var parent_mod: ModuleId
    var child_sym: UInt32


def record_imported_submodule_chain_impl(
    mut arenas: MojocArenas,
    mut diag: DiagnosticEngine,
    mut mojoc: MojocMaterializer,
    mut pg: PackageGraphArena,
    mut files: SourceFileTable,
    mut imported_submodules: Dict[ImportedSubmodKey, ModuleId],
    bind_scope: ScopeId,
    meta: SourceImportMeta,
    target_mod: ModuleId,
) raises -> ModuleId:
    """Computes `bind_mod` for non-`from` `import a.b.c [as alias]` and records
    every explicitly imported `(scope, parent_mod, child_sym) -> child_mod` step.
    """
    var bind_mod = target_mod
    if (
        meta.is_from
        or meta.as_sym != 0
        or meta.relative_dots != 0
        or len(meta.module_path) <= 1
    ):
        return bind_mod
    var root_only: List[UInt32] = [meta.module_path[0]]
    var root_mod = _resolve_import_target_module_impl(
        arenas,
        diag,
        mojoc,
        pg,
        files,
        meta.enclosing_module,
        0,
        root_only,
        meta.span,
        emit_errors=False,
    )
    if root_mod.is_valid():
        bind_mod = root_mod
    if not bind_scope.is_valid():
        return bind_mod
    var cur_prefix = List[UInt32](capacity=len(meta.module_path))
    cur_prefix.append(meta.module_path[0])
    var cur_parent = bind_mod
    for k in range(1, len(meta.module_path)):
        var seg_sym = meta.module_path[k]
        cur_prefix.append(seg_sym)
        var child_mod = target_mod
        if k < len(meta.module_path) - 1:
            child_mod = _resolve_import_target_module_impl(
                arenas,
                diag,
                mojoc,
                pg,
                files,
                meta.enclosing_module,
                0,
                cur_prefix,
                meta.span,
                emit_errors=False,
            )
        if cur_parent.is_valid() and child_mod.is_valid():
            imported_submodules[
                ImportedSubmodKey(bind_scope, cur_parent, seg_sym)
            ] = child_mod
            if pg.has_module(cur_parent):
                var ph = pg.get_handle(cur_parent)
                if ph.alias_of.is_valid() and pg.has_module(ph.alias_of):
                    imported_submodules[
                        ImportedSubmodKey(bind_scope, ph.alias_of, seg_sym)
                    ] = child_mod
        cur_parent = child_mod
    return bind_mod
