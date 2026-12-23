"""Phase 1/2 AST-to-ScopeArena/DeclArena indexing free functions (disjoint field borrows)."""

from std.collections import Dict, ImmSpan, List, Set
from mo_check.diag.engine import DiagnosticEngine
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
from mo_check.mojoc.materializer import MojocArenas
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstCondClause,
    AstExceptClause,
    AstIfArm,
    AstImportItem,
    AstMatchCase,
    AstParamSpec,
    AstTypeDeclKind,
    AstUnaryOp,
    AstWithItem,
    FileAstArena,
)
from .bridge_types import (
    ComptimeScopeHook,
    SourceImportMeta,
    SourceWildcardMeta,
    _extract_extension_target_sym,
    _extract_pattern_leaf_syms,
    _extract_target_leaf_syms,
)
from .module_loader import PackageGraphArena, SourceFileTable, _join_sym_dots


def index_file_module_impl(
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
    file_id: FileId,
    owner_module: ModuleId,
    module_name_sym: UInt32,
    parent_decl: DeclId,
    parent_scope: ScopeId,
    cancel: CancelToken = CancelToken.none(),
) -> DeclId:
    """Create a file_module_decl, parse lazily if needed, and index top-level decls.
    """
    if cancel.is_cancelled():
        return DeclId.INVALID
    var src_len = UInt32(0)
    if files.has_file(file_id):
        src_len = UInt32(files.entries[Int(file_id.raw)].text.byte_length())
    var fspan = FileSpan(file_id, 0, src_len)
    var file_decl = arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.file_module_decl,
            DeclOriginSource.mojo_source,
            DeclResolvedness.signature,
            module_name_sym,
            parent_decl,
            owner_module,
            parent_scope,
            fspan,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var members_scope = arenas.scopes.create_scope(
        ScopeKind.module_scope, parent_scope, file_decl
    )
    var mod_tid = arenas.types.intern(TypeKind.module_type(owner_module))
    _ = arenas.decls.set_signature(
        file_decl,
        DeclSignature(
            file_decl,
            mod_tid,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            members_scope,
            True,
            TypeConvention.memory_only,
            0,
            False,
        ),
    )
    pg.file_of_decl[file_decl] = file_id
    pg.decl_to_module[file_decl] = owner_module
    source_ml_sym_table[(parent_decl, module_name_sym)] = file_decl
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
        file_decl,
        file_id,
        owner_module,
        members_scope,
        cancel=cancel,
    )
    return file_decl


def index_existing_file_module_impl(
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
    file_decl: DeclId,
    file_id: FileId,
    owner_module: ModuleId,
    members_scope: ScopeId,
    cancel: CancelToken = CancelToken.none(),
) -> SliceSpan:
    """Parse `file_id` lazily and index top-level AST statements into `members_scope`.
    """
    if cancel.is_cancelled():
        return SliceSpan.EMPTY
    var aidx = files.ensure_parsed(
        file_id, arenas.interner, diag, cancel=cancel
    )
    if aidx == 0xFFFF_FFFF or files.asts[Int(aidx)].cancelled:
        return SliceSpan.EMPTY
    var stmt_ids = List[StmtId]()
    var view = files.asts[Int(aidx)].view_stmt_ids(
        files.asts[Int(aidx)].module_stmts
    )
    for i in range(len(view)):
        stmt_ids.append(view[i])

    var is_std_mod = False
    if owner_module.is_valid():
        if case .some(mp) = pg.module_mounts.find(owner_module):
            is_std_mod = (
                mp == "std"
                or mp.startswith("std.")
                or mp == "builtin"
                or mp.startswith("builtin.")
            )
    if is_std_mod:
        arenas.std_symbols.mounted = True

    var child_decls = List[DeclId]()
    for i in range(len(stmt_ids)):
        if cancel.is_cancelled():
            break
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
            stmt_ids[i],
            file_id,
            aidx,
            owner_module,
            file_decl,
            DeclKind.file_module_decl,
            members_scope,
            child_decls,
            is_std_mod,
        )
    var ch_span = arenas.decls.push_decl_ids(ImmSpan(child_decls))
    _ = arenas.decls.set_body(
        file_decl,
        DeclBody(
            file_decl,
            StmtId.INVALID,
            ExprId.INVALID,
            None,
            ch_span,
            SliceSpan.EMPTY,
        ),
    )
    return ch_span


def _index_stmt_into_scope_impl(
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
    stmt_id: StmtId,
    file_id: FileId,
    ast_idx: UInt32,
    owner_module: ModuleId,
    parent_decl: DeclId,
    parent_kind: DeclKind,
    parent_scope: ScopeId,
    mut child_decls: List[DeclId],
    is_std_mod: Bool = False,
):
    var stmt = files.asts[Int(ast_idx)].get_stmt(stmt_id)
    var stmt_span = stmt.span
    match stmt.kind:
        case .type_decl(td_idx):
            var td = files.asts[Int(ast_idx)].get_type_decl(td_idx)
            var dkind: DeclKind
            var bind_sym = td.name_sym
            var is_ext = False
            var ext_target_sym = UInt32(0)
            match td.kind:
                case .struct_decl:
                    dkind = DeclKind.struct_decl
                case .enum_decl:
                    dkind = DeclKind.enum_decl
                case .union_decl:
                    dkind = DeclKind.union_decl
                case .trait_decl:
                    dkind = DeclKind.trait_decl
                case .extension_decl:
                    dkind = DeclKind.extension_decl
                    is_ext = True
                    ext_target_sym = _extract_extension_target_sym(
                        files.asts[Int(ast_idx)], td.target_expr
                    )
                    var tname = String(
                        arenas.interner.resolve_ref(ext_target_sym)
                    ) if ext_target_sym != 0 else String(
                        arenas.interner.resolve_ref(td.name_sym)
                    )
                    bind_sym = arenas.interner.intern(
                        String("extension:", tname)
                    )

            if not is_ext and bind_sym != 0:
                var prev_thits = arenas.scopes.lookup_local(
                    parent_scope, bind_sym
                )
                for pti in range(len(prev_thits)):
                    var ptk = arenas.decls.get_entry(prev_thits[pti]).kind
                    if (
                        ptk == DeclKind.struct_decl
                        or ptk == DeclKind.trait_decl
                        or ptk == DeclKind.enum_decl
                        or ptk == DeclKind.union_decl
                        or ptk == DeclKind.alias_decl
                        or ptk == DeclKind.fn_decl
                    ):
                        var tdup_nm = String(
                            arenas.interner.resolve_ref(bind_sym)
                        )
                        _ = diag.emit(
                            "invalid-redefinition",
                            td.span,
                            String("invalid redefinition of '", tdup_nm, "'"),
                        )
                        break
            var d = arenas.decls.alloc_decl(
                DeclEntry(
                    dkind,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.unparsed,
                    bind_sym,
                    parent_decl,
                    owner_module,
                    parent_scope,
                    td.span,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            decl_ast_ref[d] = (file_id, stmt_id)
            pg.file_of_decl[d] = file_id
            child_decls.append(d)
            if bind_sym != 0:
                arenas.scopes.bind(parent_scope, bind_sym, d)
                source_ml_sym_table[(parent_decl, bind_sym)] = d
                if (
                    is_std_mod
                    and not is_ext
                    and (
                        parent_kind == DeclKind.file_module_decl
                        or parent_kind == DeclKind.package_decl
                    )
                ):
                    arenas.std_symbols.register_std_decl(
                        d,
                        dkind,
                        bind_sym,
                        arenas.interner,
                        arenas.types,
                        arenas.param_exprs,
                    )
            if is_ext:
                var key = (owner_module, ext_target_sym)
                ref bucket = source_extension_table.setdefault(
                    key, List[DeclId]()
                )
                bucket.append(d)

        case .enum_case_decl(name_sym, _, _, _):
            var d = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.enum_case_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.unparsed,
                    name_sym,
                    parent_decl,
                    owner_module,
                    parent_scope,
                    stmt_span,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            decl_ast_ref[d] = (file_id, stmt_id)
            pg.file_of_decl[d] = file_id
            child_decls.append(d)
            if name_sym != 0:
                arenas.scopes.bind(parent_scope, name_sym, d)
                if arenas.scopes.is_nominal_type_scope(parent_scope):
                    arenas.scopes.mark_non_lexical_type_member(d)
                source_ml_sym_table[(parent_decl, name_sym)] = d

        case .def_decl(dd_idx):
            var dd = files.asts[Int(ast_idx)].get_def_decl(dd_idx)
            if dd.name_sym != 0:
                var prev_fhits = arenas.scopes.lookup_local(
                    parent_scope, dd.name_sym
                )
                for pfi in range(len(prev_fhits)):
                    var pfk = arenas.decls.get_entry(prev_fhits[pfi]).kind
                    if (
                        pfk == DeclKind.struct_decl
                        or pfk == DeclKind.trait_decl
                        or pfk == DeclKind.enum_decl
                        or pfk == DeclKind.union_decl
                        or pfk == DeclKind.field_decl
                    ):
                        var fdup_nm = String(
                            arenas.interner.resolve_ref(dd.name_sym)
                        )
                        _ = diag.emit(
                            "invalid-redefinition",
                            dd.span,
                            String("invalid redefinition of '", fdup_nm, "'"),
                        )
                        break
            var d = arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.fn_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.unparsed,
                    dd.name_sym,
                    parent_decl,
                    owner_module,
                    parent_scope,
                    dd.span,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            decl_ast_ref[d] = (file_id, stmt_id)
            pg.file_of_decl[d] = file_id
            child_decls.append(d)
            if dd.name_sym != 0:
                arenas.scopes.bind(parent_scope, dd.name_sym, d)
                if arenas.scopes.is_nominal_type_scope(parent_scope):
                    arenas.scopes.mark_non_lexical_type_member(d)
                source_ml_sym_table[(parent_decl, dd.name_sym)] = d

        case .comptime_decl(cd_idx):
            var cd = files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
            var is_type_body = (
                parent_kind == DeclKind.struct_decl
                or parent_kind == DeclKind.enum_decl
                or parent_kind == DeclKind.union_decl
                or parent_kind == DeclKind.trait_decl
                or parent_kind == DeclKind.extension_decl
            )
            if cd.name_sym != 0:
                if not cd.init_expr.is_valid():
                    if parent_kind != DeclKind.trait_decl:
                        var did = diag.emit(
                            "comptime-missing-initializer",
                            cd.span,
                            (
                                "only traits may contain a comptime member"
                                " without an initializer"
                            ),
                        )
                        var d = arenas.decls.alloc_decl(
                            DeclEntry(
                                DeclKind.alias_decl,
                                DeclOriginSource.mojo_source,
                                DeclResolvedness.signature,
                                cd.name_sym,
                                parent_decl,
                                owner_module,
                                parent_scope,
                                cd.span,
                                False,
                                DiagId.INVALID,
                                DeclEntry.INVALID_ARENA_IDX,
                                DeclEntry.INVALID_ARENA_IDX,
                                0,
                            )
                        )
                        arenas.decls.mark_erroneous(d, did)
                        child_decls.append(d)
                        return
                    elif not cd.type_ann.is_valid():
                        var did = diag.emit(
                            "comptime-missing-type",
                            cd.span,
                            (
                                "comptime value without an initializer must"
                                " have a type"
                            ),
                        )
                        var d = arenas.decls.alloc_decl(
                            DeclEntry(
                                DeclKind.alias_decl,
                                DeclOriginSource.mojo_source,
                                DeclResolvedness.signature,
                                cd.name_sym,
                                parent_decl,
                                owner_module,
                                parent_scope,
                                cd.span,
                                False,
                                DiagId.INVALID,
                                DeclEntry.INVALID_ARENA_IDX,
                                DeclEntry.INVALID_ARENA_IDX,
                                0,
                            )
                        )
                        arenas.decls.mark_erroneous(d, did)
                        child_decls.append(d)
                        return
                var is_wild_cd = cd.name_sym == StringInterner.SYM_WILDCARD
                if not is_wild_cd:
                    var prev_chits = arenas.scopes.lookup_local(
                        parent_scope, cd.name_sym
                    )
                    for pci in range(len(prev_chits)):
                        var pck = arenas.decls.get_entry(prev_chits[pci]).kind
                        if (
                            pck == DeclKind.struct_decl
                            or pck == DeclKind.trait_decl
                            or pck == DeclKind.enum_decl
                            or pck == DeclKind.union_decl
                            or pck == DeclKind.field_decl
                            or (
                                not is_type_body
                                and (
                                    pck == DeclKind.var_decl
                                    or pck == DeclKind.param_decl
                                )
                            )
                        ):
                            var cdup_nm = String(
                                arenas.interner.resolve_ref(cd.name_sym)
                            )
                            _ = diag.emit(
                                "invalid-redefinition",
                                cd.span,
                                String(
                                    "invalid redefinition of '", cdup_nm, "'"
                                ),
                            )
                            break
                var d = arenas.decls.alloc_decl(
                    DeclEntry(
                        DeclKind.alias_decl,
                        DeclOriginSource.mojo_source,
                        DeclResolvedness.unparsed,
                        cd.name_sym,
                        parent_decl,
                        owner_module,
                        parent_scope,
                        cd.span,
                        False,
                        DiagId.INVALID,
                        DeclEntry.INVALID_ARENA_IDX,
                        DeclEntry.INVALID_ARENA_IDX,
                        0,
                    )
                )
                decl_ast_ref[d] = (file_id, stmt_id)
                pg.file_of_decl[d] = file_id
                child_decls.append(d)
                arenas.scopes.bind(parent_scope, cd.name_sym, d)
                if arenas.scopes.is_nominal_type_scope(parent_scope):
                    arenas.scopes.mark_type_alias_member(d)
                source_ml_sym_table[(parent_decl, cd.name_sym)] = d
                if is_std_mod and (
                    parent_kind == DeclKind.file_module_decl
                    or parent_kind == DeclKind.package_decl
                ):
                    arenas.std_symbols.register_std_decl(
                        d,
                        DeclKind.alias_decl,
                        cd.name_sym,
                        arenas.interner,
                        arenas.types,
                        arenas.param_exprs,
                    )
            else:
                var leaves = List[Tuple[UInt32, FileSpan]]()
                _extract_target_leaf_syms(
                    files.asts[Int(ast_idx)], cd.target_expr, leaves
                )
                if is_type_body:
                    var err_msg = String(
                        "a trait's associated types must be declared"
                        " separately; break this into individual"
                        " declarations"
                    ) if parent_kind == DeclKind.trait_decl else String(
                        "'comptime' constants inside structs must be"
                        " declared separately; break this into individual"
                        " declarations"
                    )
                    var did = diag.emit(
                        "comptime-struct-destructure",
                        cd.span,
                        err_msg,
                    )
                    for li in range(len(leaves)):
                        var lsym = leaves[li][0]
                        var lspan = leaves[li][1]
                        var d = arenas.decls.alloc_decl(
                            DeclEntry(
                                DeclKind.alias_decl,
                                DeclOriginSource.mojo_source,
                                DeclResolvedness.signature,
                                lsym,
                                parent_decl,
                                owner_module,
                                parent_scope,
                                lspan,
                                False,
                                DiagId.INVALID,
                                DeclEntry.INVALID_ARENA_IDX,
                                DeclEntry.INVALID_ARENA_IDX,
                                0,
                            )
                        )
                        arenas.decls.mark_erroneous(d, did)
                        child_decls.append(d)
                    return
                for li in range(len(leaves)):
                    var lsym = leaves[li][0]
                    var lspan = leaves[li][1]
                    if lsym != 0 and lsym != StringInterner.SYM_WILDCARD:
                        var prev_chits_d = arenas.scopes.lookup_local(
                            parent_scope, lsym
                        )
                        for pci_d in range(len(prev_chits_d)):
                            var pck_d = arenas.decls.get_entry(
                                prev_chits_d[pci_d]
                            ).kind
                            if (
                                pck_d == DeclKind.struct_decl
                                or pck_d == DeclKind.trait_decl
                                or pck_d == DeclKind.enum_decl
                                or pck_d == DeclKind.union_decl
                                or pck_d == DeclKind.field_decl
                                or (
                                    not is_type_body
                                    and (
                                        pck_d == DeclKind.var_decl
                                        or pck_d == DeclKind.param_decl
                                    )
                                )
                            ):
                                var cdup_dnm = String(
                                    arenas.interner.resolve_ref(lsym)
                                )
                                _ = diag.emit(
                                    "invalid-redefinition",
                                    lspan,
                                    String(
                                        "invalid redefinition of '",
                                        cdup_dnm,
                                        "'",
                                    ),
                                )
                                break
                    var d = arenas.decls.alloc_decl(
                        DeclEntry(
                            DeclKind.alias_decl,
                            DeclOriginSource.mojo_source,
                            DeclResolvedness.unparsed,
                            lsym,
                            parent_decl,
                            owner_module,
                            parent_scope,
                            lspan,
                            False,
                            DiagId.INVALID,
                            DeclEntry.INVALID_ARENA_IDX,
                            DeclEntry.INVALID_ARENA_IDX,
                            0,
                        )
                    )
                    decl_ast_ref[d] = (file_id, stmt_id)
                    decl_var_sym_override[d] = lsym
                    pg.file_of_decl[d] = file_id
                    child_decls.append(d)
                    arenas.scopes.bind(parent_scope, lsym, d)
                    source_ml_sym_table[(parent_decl, lsym)] = d
                    if (
                        is_std_mod
                        and lsym != 0
                        and (
                            parent_kind == DeclKind.file_module_decl
                            or parent_kind == DeclKind.package_decl
                        )
                    ):
                        arenas.std_symbols.register_std_decl(
                            d,
                            DeclKind.alias_decl,
                            lsym,
                            arenas.interner,
                            arenas.types,
                            arenas.param_exprs,
                        )

        case .var_decl(_, target, _, _, _):
            var is_field = (
                parent_kind == DeclKind.struct_decl
                or parent_kind == DeclKind.enum_decl
                or parent_kind == DeclKind.union_decl
            )
            var vkind = DeclKind.field_decl if is_field else DeclKind.var_decl
            var leaves = List[Tuple[UInt32, FileSpan]]()
            _extract_target_leaf_syms(files.asts[Int(ast_idx)], target, leaves)
            for li in range(len(leaves)):
                var lsym = leaves[li][0]
                var lspan = leaves[li][1]
                var is_wild_u = lsym == 0 or lsym == StringInterner.SYM_WILDCARD
                if not is_wild_u:
                    var prev_vhits = arenas.scopes.lookup_local(
                        parent_scope, lsym
                    )
                    for pvi in range(len(prev_vhits)):
                        var pvk = arenas.decls.get_entry(prev_vhits[pvi]).kind
                        if (
                            is_field
                            and (
                                pvk == DeclKind.field_decl
                                or pvk == DeclKind.param_decl
                                or pvk == DeclKind.alias_decl
                                or pvk == DeclKind.fn_decl
                            )
                        ) or (
                            not is_field
                            and (
                                pvk == DeclKind.var_decl
                                or pvk == DeclKind.param_decl
                                or pvk == DeclKind.alias_decl
                            )
                        ):
                            var vdup_nm = String(
                                arenas.interner.resolve_ref(lsym)
                            )
                            _ = diag.emit(
                                "invalid-redefinition",
                                lspan,
                                String(
                                    "invalid redefinition of '", vdup_nm, "'"
                                ),
                            )
                            break
                var d = arenas.decls.alloc_decl(
                    DeclEntry(
                        vkind,
                        DeclOriginSource.mojo_source,
                        DeclResolvedness.unparsed,
                        lsym,
                        parent_decl,
                        owner_module,
                        parent_scope,
                        lspan,
                        False,
                        DiagId.INVALID,
                        DeclEntry.INVALID_ARENA_IDX,
                        DeclEntry.INVALID_ARENA_IDX,
                        0,
                    )
                )
                decl_ast_ref[d] = (file_id, stmt_id)
                decl_var_sym_override[d] = lsym
                pg.file_of_decl[d] = file_id
                child_decls.append(d)
                arenas.scopes.bind(parent_scope, lsym, d)
                if is_field or arenas.scopes.is_nominal_type_scope(
                    parent_scope
                ):
                    arenas.scopes.mark_non_lexical_type_member(d)
                source_ml_sym_table[(parent_decl, lsym)] = d

        case .import_stmt(_, items_span, is_from):
            var items = List[AstImportItem]()
            var item_view = files.asts[Int(ast_idx)].view_import_items(
                items_span
            )
            for ii in range(len(item_view)):
                items.append(item_view[ii])

            for ii in range(len(items)):
                var item = items[ii]
                var mod_syms = List[UInt32]()
                var mview = files.asts[Int(ast_idx)].view_syms(item.module_path)
                for mi in range(len(mview)):
                    mod_syms.append(mview[mi])

                if item.is_wildcard:
                    var w_idx = UInt32(
                        len(arenas.scopes.wildcard_imports_of(parent_scope))
                    )
                    arenas.scopes.add_wildcard_import(
                        parent_scope, ImmSpan(mod_syms), item.span
                    )
                    wildcard_meta[(parent_scope, w_idx)] = SourceWildcardMeta(
                        item.relative_dots, owner_module, item.span
                    )
                else:
                    var bind_sym = item.as_sym
                    if bind_sym == 0:
                        if is_from:
                            bind_sym = item.name_sym
                        elif len(mod_syms) > 0:
                            bind_sym = mod_syms[0]
                    var d = arenas.decls.alloc_decl(
                        DeclEntry(
                            DeclKind.import_decl,
                            DeclOriginSource.mojo_source,
                            DeclResolvedness.unparsed,
                            bind_sym,
                            parent_decl,
                            owner_module,
                            parent_scope,
                            item.span,
                            False,
                            DiagId.INVALID,
                            DeclEntry.INVALID_ARENA_IDX,
                            DeclEntry.INVALID_ARENA_IDX,
                            0,
                        )
                    )
                    decl_ast_ref[d] = (file_id, stmt_id)
                    pg.file_of_decl[d] = file_id
                    import_meta[d] = SourceImportMeta(
                        item.relative_dots,
                        mod_syms^,
                        item.name_sym,
                        item.as_sym,
                        is_from,
                        item.span,
                        owner_module,
                    )
                    child_decls.append(d)
                    if bind_sym != 0:
                        arenas.scopes.bind(parent_scope, bind_sym, d)
                        if is_std_mod and (
                            parent_kind == DeclKind.file_module_decl
                            or parent_kind == DeclKind.package_decl
                        ):
                            arenas.std_symbols.register_std_decl(
                                d,
                                DeclKind.import_decl,
                                bind_sym,
                                arenas.interner,
                                arenas.types,
                                arenas.param_exprs,
                            )

        case .if_stmt(arms_span, else_span, is_comptime):
            var arms = List[AstIfArm]()
            var arm_view = files.asts[Int(ast_idx)].view_if_arms(arms_span)
            for ai in range(len(arm_view)):
                arms.append(arm_view[ai])
            var arm_scopes = List[ScopeId]()
            for ai in range(len(arms)):
                var arm = arms[ai]
                var arm_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                arm_scopes.append(arm_scope)
                var clauses = List[AstCondClause]()
                var cview = files.asts[Int(ast_idx)].view_cond_clauses(
                    arm.clauses
                )
                for ci in range(len(cview)):
                    clauses.append(cview[ci])
                for ci in range(len(clauses)):
                    if clauses[ci].is_pattern:
                        var pat_syms = List[Tuple[UInt32, FileSpan]]()
                        _extract_pattern_leaf_syms(
                            files.asts[Int(ast_idx)],
                            clauses[ci].pattern,
                            pat_syms,
                        )
                        _bind_local_pattern_syms_impl(
                            arenas,
                            pg,
                            decl_ast_ref,
                            decl_var_sym_override,
                            pat_syms,
                            file_id,
                            stmt_id,
                            owner_module,
                            parent_decl,
                            arm_scope,
                            child_decls,
                        )
                var arm_stmts = List[StmtId]()
                var sview = files.asts[Int(ast_idx)].view_stmt_ids(arm.body)
                for si in range(len(sview)):
                    arm_stmts.append(sview[si])
                var dummy_decls = List[DeclId]()
                for si in range(len(arm_stmts)):
                    if not is_comptime and parent_kind != DeclKind.fn_decl:
                        var arm_st = files.asts[Int(ast_idx)].get_stmt(
                            arm_stmts[si]
                        )
                        if case .import_stmt(_, _, _) = arm_st.kind:
                            _ = diag.emit(
                                "invalid-import-placement",
                                arm_st.span,
                                (
                                    "imports are not allowed inside runtime"
                                    " 'if' blocks; use 'comptime if' or move to"
                                    " module top level"
                                ),
                            )
                            continue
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
                        arm_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        arm_scope,
                        dummy_decls,
                        is_std_mod,
                    )
            var else_stmts = List[StmtId]()
            var eview = files.asts[Int(ast_idx)].view_stmt_ids(else_span)
            for si in range(len(eview)):
                else_stmts.append(eview[si])
            if len(else_stmts) > 0:
                var else_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                arm_scopes.append(else_scope)
                var dummy_decls = List[DeclId]()
                for si in range(len(else_stmts)):
                    if not is_comptime and parent_kind != DeclKind.fn_decl:
                        var els_st = files.asts[Int(ast_idx)].get_stmt(
                            else_stmts[si]
                        )
                        if case .import_stmt(_, _, _) = els_st.kind:
                            _ = diag.emit(
                                "invalid-import-placement",
                                els_st.span,
                                (
                                    "imports are not allowed inside runtime"
                                    " 'if' blocks; use 'comptime if' or move to"
                                    " module top level"
                                ),
                            )
                            continue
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
                        else_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        else_scope,
                        dummy_decls,
                        is_std_mod,
                    )
            stmt_scope_map[(file_id, stmt_id)] = arm_scopes.copy()
            if is_comptime:
                ref hooks = comptime_cf_hooks.setdefault(
                    parent_scope, List[ComptimeScopeHook]()
                )
                hooks.append(
                    ComptimeScopeHook(
                        parent_scope,
                        stmt_id,
                        file_id,
                        ast_idx,
                        arm_scopes^,
                    )
                )

        case .guard_stmt(clauses_span, else_span, is_comptime):
            var else_scope = arenas.scopes.create_scope(
                ScopeKind.block_scope, parent_scope, parent_decl
            )
            arenas.scopes.register_guard_else_scope(parent_scope, else_scope)
            var else_stmts = List[StmtId]()
            var eview = files.asts[Int(ast_idx)].view_stmt_ids(else_span)
            for si in range(len(eview)):
                else_stmts.append(eview[si])
            var dummy_decls = List[DeclId]()
            for si in range(len(else_stmts)):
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
                    else_stmts[si],
                    file_id,
                    ast_idx,
                    owner_module,
                    parent_decl,
                    parent_kind,
                    else_scope,
                    dummy_decls,
                )
            var clauses = List[AstCondClause]()
            var cview = files.asts[Int(ast_idx)].view_cond_clauses(clauses_span)
            for ci in range(len(cview)):
                clauses.append(cview[ci])
            for ci in range(len(clauses)):
                if clauses[ci].is_pattern:
                    var pat_start = len(child_decls)
                    var pat_syms = List[Tuple[UInt32, FileSpan]]()
                    _extract_pattern_leaf_syms(
                        files.asts[Int(ast_idx)],
                        clauses[ci].pattern,
                        pat_syms,
                    )
                    _bind_local_pattern_syms_impl(
                        arenas,
                        pg,
                        decl_ast_ref,
                        decl_var_sym_override,
                        pat_syms,
                        file_id,
                        stmt_id,
                        owner_module,
                        parent_decl,
                        parent_scope,
                        child_decls,
                    )
                    if ci == len(clauses) - 1:
                        for di in range(pat_start, len(child_decls)):
                            arenas.scopes.exclude_guard_decl_for_parent(
                                parent_scope, child_decls[di]
                            )
            var arm_scopes: List[ScopeId] = [else_scope]
            stmt_scope_map[(file_id, stmt_id)] = arm_scopes.copy()
            if is_comptime:
                ref hooks = comptime_cf_hooks.setdefault(
                    parent_scope, List[ComptimeScopeHook]()
                )
                hooks.append(
                    ComptimeScopeHook(
                        parent_scope,
                        stmt_id,
                        file_id,
                        ast_idx,
                        arm_scopes^,
                    )
                )

        case .match_stmt(_, cases_span, is_comptime):
            var cases = List[AstMatchCase]()
            var mc_view = files.asts[Int(ast_idx)].view_match_cases(cases_span)
            for ci in range(len(mc_view)):
                cases.append(mc_view[ci])
            var case_scopes = List[ScopeId]()
            for ci in range(len(cases)):
                var mc = cases[ci]
                var case_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                case_scopes.append(case_scope)
                var pat_syms = List[Tuple[UInt32, FileSpan]]()
                _extract_pattern_leaf_syms(
                    files.asts[Int(ast_idx)], mc.pattern, pat_syms
                )
                _bind_local_pattern_syms_impl(
                    arenas,
                    pg,
                    decl_ast_ref,
                    decl_var_sym_override,
                    pat_syms,
                    file_id,
                    stmt_id,
                    owner_module,
                    parent_decl,
                    case_scope,
                    child_decls,
                )
                var body_stmts = List[StmtId]()
                var sview = files.asts[Int(ast_idx)].view_stmt_ids(mc.body)
                for si in range(len(sview)):
                    body_stmts.append(sview[si])
                var dummy_decls = List[DeclId]()
                for si in range(len(body_stmts)):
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
                        body_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        case_scope,
                        dummy_decls,
                    )
            stmt_scope_map[(file_id, stmt_id)] = case_scopes.copy()
            if is_comptime:
                ref hooks = comptime_cf_hooks.setdefault(
                    parent_scope, List[ComptimeScopeHook]()
                )
                hooks.append(
                    ComptimeScopeHook(
                        parent_scope,
                        stmt_id,
                        file_id,
                        ast_idx,
                        case_scopes^,
                    )
                )

        case .for_stmt(target, _, body_span, else_span, is_comptime):
            var loop_scope = arenas.scopes.create_scope(
                ScopeKind.block_scope, parent_scope, parent_decl
            )
            var loop_syms = List[Tuple[UInt32, FileSpan]]()
            _extract_target_leaf_syms(
                files.asts[Int(ast_idx)], target, loop_syms
            )
            _bind_local_pattern_syms_impl(
                arenas,
                pg,
                decl_ast_ref,
                decl_var_sym_override,
                loop_syms,
                file_id,
                stmt_id,
                owner_module,
                parent_decl,
                loop_scope,
                child_decls,
            )
            var body_stmts = List[StmtId]()
            var bview = files.asts[Int(ast_idx)].view_stmt_ids(body_span)
            for si in range(len(bview)):
                body_stmts.append(bview[si])
            var dummy_decls = List[DeclId]()
            for si in range(len(body_stmts)):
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
                    body_stmts[si],
                    file_id,
                    ast_idx,
                    owner_module,
                    parent_decl,
                    parent_kind,
                    loop_scope,
                    dummy_decls,
                )
            var scopes_out: List[ScopeId] = [loop_scope]
            var else_stmts = List[StmtId]()
            var eview = files.asts[Int(ast_idx)].view_stmt_ids(else_span)
            for si in range(len(eview)):
                else_stmts.append(eview[si])
            if len(else_stmts) > 0:
                var else_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                scopes_out.append(else_scope)
                for si in range(len(else_stmts)):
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
                        else_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        else_scope,
                        dummy_decls,
                        is_std_mod,
                    )
            stmt_scope_map[(file_id, stmt_id)] = scopes_out.copy()
            if is_comptime:
                ref hooks = comptime_cf_hooks.setdefault(
                    parent_scope, List[ComptimeScopeHook]()
                )
                hooks.append(
                    ComptimeScopeHook(
                        parent_scope,
                        stmt_id,
                        file_id,
                        ast_idx,
                        scopes_out^,
                    )
                )

        case .while_stmt(clauses_span, body_span, else_span):
            var loop_scope = arenas.scopes.create_scope(
                ScopeKind.block_scope, parent_scope, parent_decl
            )
            var clauses = List[AstCondClause]()
            var cview = files.asts[Int(ast_idx)].view_cond_clauses(clauses_span)
            for ci in range(len(cview)):
                clauses.append(cview[ci])
            for ci in range(len(clauses)):
                if clauses[ci].is_pattern:
                    var pat_syms = List[Tuple[UInt32, FileSpan]]()
                    _extract_pattern_leaf_syms(
                        files.asts[Int(ast_idx)],
                        clauses[ci].pattern,
                        pat_syms,
                    )
                    _bind_local_pattern_syms_impl(
                        arenas,
                        pg,
                        decl_ast_ref,
                        decl_var_sym_override,
                        pat_syms,
                        file_id,
                        stmt_id,
                        owner_module,
                        parent_decl,
                        loop_scope,
                        child_decls,
                    )
            var body_stmts = List[StmtId]()
            var bview = files.asts[Int(ast_idx)].view_stmt_ids(body_span)
            for si in range(len(bview)):
                body_stmts.append(bview[si])
            var dummy_decls = List[DeclId]()
            for si in range(len(body_stmts)):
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
                    body_stmts[si],
                    file_id,
                    ast_idx,
                    owner_module,
                    parent_decl,
                    parent_kind,
                    loop_scope,
                    dummy_decls,
                )
            var scopes_out: List[ScopeId] = [loop_scope]
            var else_stmts = List[StmtId]()
            var eview = files.asts[Int(ast_idx)].view_stmt_ids(else_span)
            for si in range(len(eview)):
                else_stmts.append(eview[si])
            if len(else_stmts) > 0:
                var else_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                scopes_out.append(else_scope)
                for si in range(len(else_stmts)):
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
                        else_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        else_scope,
                        dummy_decls,
                        is_std_mod,
                    )
            stmt_scope_map[(file_id, stmt_id)] = scopes_out^

        case .try_stmt(body_span, excepts_span, else_span, finally_span):
            var scopes_out = List[ScopeId]()
            var try_scope = arenas.scopes.create_scope(
                ScopeKind.block_scope, parent_scope, parent_decl
            )
            scopes_out.append(try_scope)
            var dummy_decls = List[DeclId]()
            var b_stmts = List[StmtId]()
            var bview = files.asts[Int(ast_idx)].view_stmt_ids(body_span)
            for si in range(len(bview)):
                b_stmts.append(bview[si])
            for si in range(len(b_stmts)):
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
                    b_stmts[si],
                    file_id,
                    ast_idx,
                    owner_module,
                    parent_decl,
                    parent_kind,
                    try_scope,
                    dummy_decls,
                )
            var exs = List[AstExceptClause]()
            var xview = files.asts[Int(ast_idx)].view_excepts(excepts_span)
            for xi in range(len(xview)):
                exs.append(xview[xi])
            for xi in range(len(exs)):
                var ex = exs[xi]
                var ex_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                scopes_out.append(ex_scope)
                if ex.target_expr.is_valid():
                    var ex_syms = List[Tuple[UInt32, FileSpan]]()
                    _extract_pattern_leaf_syms(
                        files.asts[Int(ast_idx)],
                        ex.target_expr,
                        ex_syms,
                    )
                    _bind_local_pattern_syms_impl(
                        arenas,
                        pg,
                        decl_ast_ref,
                        decl_var_sym_override,
                        ex_syms,
                        file_id,
                        stmt_id,
                        owner_module,
                        parent_decl,
                        ex_scope,
                        child_decls,
                    )
                var x_stmts = List[StmtId]()
                var xsview = files.asts[Int(ast_idx)].view_stmt_ids(ex.body)
                for si in range(len(xsview)):
                    x_stmts.append(xsview[si])
                for si in range(len(x_stmts)):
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
                        x_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        ex_scope,
                        dummy_decls,
                    )
            var else_stmts = List[StmtId]()
            var eview = files.asts[Int(ast_idx)].view_stmt_ids(else_span)
            for si in range(len(eview)):
                else_stmts.append(eview[si])
            if len(else_stmts) > 0:
                var else_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                scopes_out.append(else_scope)
                for si in range(len(else_stmts)):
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
                        else_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        else_scope,
                        dummy_decls,
                        is_std_mod,
                    )
            var fin_stmts = List[StmtId]()
            var fview = files.asts[Int(ast_idx)].view_stmt_ids(finally_span)
            for si in range(len(fview)):
                fin_stmts.append(fview[si])
            if len(fin_stmts) > 0:
                var fin_scope = arenas.scopes.create_scope(
                    ScopeKind.block_scope, parent_scope, parent_decl
                )
                scopes_out.append(fin_scope)
                for si in range(len(fin_stmts)):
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
                        fin_stmts[si],
                        file_id,
                        ast_idx,
                        owner_module,
                        parent_decl,
                        parent_kind,
                        fin_scope,
                        dummy_decls,
                    )
            stmt_scope_map[(file_id, stmt_id)] = scopes_out^

        case .with_stmt(items_span, body_span):
            var with_scope = arenas.scopes.create_scope(
                ScopeKind.block_scope, parent_scope, parent_decl
            )
            var items = List[AstWithItem]()
            var iview = files.asts[Int(ast_idx)].view_with_items(items_span)
            for ii in range(len(iview)):
                items.append(iview[ii])
            for ii in range(len(items)):
                if items[ii].target_expr.is_valid():
                    var w_syms = List[Tuple[UInt32, FileSpan]]()
                    _extract_target_leaf_syms(
                        files.asts[Int(ast_idx)],
                        items[ii].target_expr,
                        w_syms,
                    )
                    _bind_local_pattern_syms_impl(
                        arenas,
                        pg,
                        decl_ast_ref,
                        decl_var_sym_override,
                        w_syms,
                        file_id,
                        stmt_id,
                        owner_module,
                        parent_decl,
                        with_scope,
                        child_decls,
                    )
            var body_stmts = List[StmtId]()
            var bview = files.asts[Int(ast_idx)].view_stmt_ids(body_span)
            for si in range(len(bview)):
                body_stmts.append(bview[si])
            var dummy_decls = List[DeclId]()
            for si in range(len(body_stmts)):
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
                    body_stmts[si],
                    file_id,
                    ast_idx,
                    owner_module,
                    parent_decl,
                    parent_kind,
                    with_scope,
                    dummy_decls,
                )
            var scopes_out: List[ScopeId] = [with_scope]
            stmt_scope_map[(file_id, stmt_id)] = scopes_out^

        case .expr_stmt(e):
            # Support destructuring assignment with explicit `var`/`ref` pattern
            # elements such as `(ref reference, var owned) = make_pair()`.
            var eu = files.asts[Int(ast_idx)].unwrap_parens(e)
            if eu.is_valid():
                if case .binary_op(bop, lhs_e, _) = (
                    files.asts[Int(ast_idx)].get_expr(eu).kind
                ):
                    if bop == AstBinaryOp.assign:
                        var pat_syms = List[Tuple[UInt32, FileSpan]]()
                        _extract_explicit_var_ref_pat_syms(
                            files.asts[Int(ast_idx)], lhs_e, pat_syms, False
                        )
                        if len(pat_syms) > 0:
                            _bind_local_pattern_syms_impl(
                                arenas,
                                pg,
                                decl_ast_ref,
                                decl_var_sym_override,
                                pat_syms,
                                file_id,
                                stmt_id,
                                owner_module,
                                parent_decl,
                                parent_scope,
                                child_decls,
                            )

        case _:
            pass


def _extract_explicit_var_ref_pat_syms(
    ast: FileAstArena,
    expr: ExprId,
    mut out_syms: List[Tuple[UInt32, FileSpan]],
    in_decl_pat: Bool,
):
    """Collects identifier bindings wrapped in explicit `var`/`ref` pattern
    markers inside an assignment LHS such as `(ref a, var b) = rhs`."""
    var cur = ast.unwrap_parens(expr)
    if not cur.is_valid():
        return
    var node = ast.get_expr(cur)
    match node.kind:
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.var_pat or uop == AstUnaryOp.ref_pat:
                _extract_explicit_var_ref_pat_syms(ast, inner, out_syms, True)
            elif in_decl_pat and uop == AstUnaryOp.unpack_star:
                _extract_explicit_var_ref_pat_syms(ast, inner, out_syms, True)
        case .tuple_lit(esp):
            var ev = ast.view_expr_ids(esp)
            var elist = List[ExprId](capacity=len(ev))
            for i in range(len(ev)):
                elist.append(ev[i])
            for i in range(len(elist)):
                _extract_explicit_var_ref_pat_syms(
                    ast, elist[i], out_syms, in_decl_pat
                )
        case .decl_ref(sym, _):
            if in_decl_pat and sym != 0 and sym != StringInterner.SYM_WILDCARD:
                out_syms.append((sym, node.span))
        case _:
            pass


def _bind_local_pattern_syms_impl(
    mut arenas: MojocArenas,
    mut pg: PackageGraphArena,
    mut decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]],
    mut decl_var_sym_override: Dict[DeclId, UInt32],
    syms: List[Tuple[UInt32, FileSpan]],
    file_id: FileId,
    stmt_id: StmtId,
    owner_module: ModuleId,
    parent_decl: DeclId,
    target_scope: ScopeId,
    mut child_decls: List[DeclId],
):
    for i in range(len(syms)):
        var lsym = syms[i][0]
        var lspan = syms[i][1]
        var d = arenas.decls.alloc_decl(
            DeclEntry(
                DeclKind.var_decl,
                DeclOriginSource.mojo_source,
                DeclResolvedness.unparsed,
                lsym,
                parent_decl,
                owner_module,
                target_scope,
                lspan,
                False,
                DiagId.INVALID,
                DeclEntry.INVALID_ARENA_IDX,
                DeclEntry.INVALID_ARENA_IDX,
                0,
            )
        )
        decl_ast_ref[d] = (file_id, stmt_id)
        decl_var_sym_override[d] = lsym
        pg.file_of_decl[d] = file_id
        child_decls.append(d)
        arenas.scopes.bind(target_scope, lsym, d)


def index_fn_body_scopes_impl(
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
    fn_decl: DeclId,
    cancel: CancelToken = CancelToken.none(),
) -> List[DeclId]:
    """Lazily index nested statements, block scopes, and local decls inside `fn_decl`'s body.
    """
    var child_decls = List[DeclId]()
    if cancel.is_cancelled():
        return child_decls^
    var ast_ref_opt = decl_ast_ref.find(fn_decl)
    if not ast_ref_opt:
        return child_decls^
    var ast_ref = ast_ref_opt.value()
    var file_id = ast_ref[0]
    var stmt_id = ast_ref[1]
    if not files.has_file(file_id):
        return child_decls^
    var ast_idx = files.entries[Int(file_id.raw)].ast_idx
    if ast_idx == 0xFFFF_FFFF:
        return child_decls^
    var entry = arenas.decls.get_entry(fn_decl).copy()
    var fn_scope = entry.scope
    if arenas.decls.has_signature(fn_decl):
        var sig_scope = arenas.decls.get_signature(fn_decl).members_scope
        if sig_scope.is_valid():
            fn_scope = sig_scope
    var fn_sk = files.asts[Int(ast_idx)].get_stmt(stmt_id).kind
    if case .def_decl(dd_idx) = fn_sk:
        var dd = files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        # R1-GAP-5: reject top-level function body `var` / `comptime` declarations
        # that collide with the function's own runtime or comptime parameters
        # (while preserving valid inner-block shadowing like `if c: var x = 2`).
        var fn_arg_syms = Set[UInt32]()
        var arg_v = files.asts[Int(ast_idx)].view_params(dd.sig.args)
        for ai_r in range(len(arg_v)):
            var asym = arg_v[ai_r].name_sym
            if asym != 0 and arenas.interner.resolve_ref(asym) != "_":
                fn_arg_syms.add(asym)
        var bview = files.asts[Int(ast_idx)].view_stmt_ids(dd.body)
        var body_stmts = List[StmtId](capacity=len(bview))
        for i in range(len(bview)):
            body_stmts.append(bview[i])
        for i in range(len(body_stmts)):
            if cancel.is_cancelled():
                break
            if len(fn_arg_syms) > 0:
                var bsk = files.asts[Int(ast_idx)].get_stmt(body_stmts[i]).kind
                if case .var_decl(_, v_tgt, _, _, _) = bsk:
                    var v_leaves = List[Tuple[UInt32, FileSpan]]()
                    _extract_target_leaf_syms(
                        files.asts[Int(ast_idx)], v_tgt, v_leaves
                    )
                    for vli in range(len(v_leaves)):
                        var vsym = v_leaves[vli][0]
                        if vsym in fn_arg_syms:
                            var vnm = String(arenas.interner.resolve_ref(vsym))
                            _ = diag.emit(
                                "invalid-redefinition",
                                v_leaves[vli][1],
                                String("invalid redefinition of '", vnm, "'"),
                            )
                elif case .comptime_decl(cd_i_r) = bsk:
                    var cd_r = files.asts[Int(ast_idx)].get_comptime_decl(
                        cd_i_r
                    )
                    if cd_r.name_sym != 0:
                        if cd_r.name_sym in fn_arg_syms:
                            var cnm = String(
                                arenas.interner.resolve_ref(cd_r.name_sym)
                            )
                            _ = diag.emit(
                                "invalid-redefinition",
                                cd_r.span,
                                String("invalid redefinition of '", cnm, "'"),
                            )
                    else:
                        var c_leaves = List[Tuple[UInt32, FileSpan]]()
                        _extract_target_leaf_syms(
                            files.asts[Int(ast_idx)], cd_r.target_expr, c_leaves
                        )
                        for cli in range(len(c_leaves)):
                            var csym = c_leaves[cli][0]
                            if csym in fn_arg_syms:
                                var cnm = String(
                                    arenas.interner.resolve_ref(csym)
                                )
                                _ = diag.emit(
                                    "invalid-redefinition",
                                    c_leaves[cli][1],
                                    String(
                                        "invalid redefinition of '", cnm, "'"
                                    ),
                                )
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
                fn_decl,
                DeclKind.fn_decl,
                fn_scope,
                child_decls,
            )
    return child_decls^


def index_lambda_scope_impl(
    mut arenas: MojocArenas,
    files: SourceFileTable,
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    parent_scope: ScopeId,
    owner_module: ModuleId,
    parent_decl: DeclId,
) -> ScopeId:
    """Create and populate a `fn_scope` for a lambda closure expression."""
    var lam_scope = arenas.scopes.create_scope(
        ScopeKind.fn_scope, parent_scope, parent_decl
    )
    if ast_idx == 0xFFFF_FFFF or not expr_id.is_valid():
        return lam_scope
    var node = files.asts[Int(ast_idx)].get_expr(expr_id)
    if case .lambda_expr(sig_idx, _) = node.kind:
        var sig = files.asts[Int(ast_idx)].get_fn_sig(sig_idx)
        var pview = files.asts[Int(ast_idx)].view_params(sig.params)
        var ps_list = List[AstParamSpec](capacity=len(pview))
        for i in range(len(pview)):
            ps_list.append(pview[i])
        for i in range(len(ps_list)):
            var ps = ps_list[i]
            if ps.name_sym != 0:
                var pd = arenas.decls.alloc_decl(
                    DeclEntry(
                        DeclKind.param_decl,
                        DeclOriginSource.mojo_source,
                        DeclResolvedness.signature,
                        ps.name_sym,
                        parent_decl,
                        owner_module,
                        lam_scope,
                        ps.span,
                        False,
                        DiagId.INVALID,
                        DeclEntry.INVALID_ARENA_IDX,
                        DeclEntry.INVALID_ARENA_IDX,
                        0,
                    )
                )
                arenas.scopes.bind(lam_scope, ps.name_sym, pd)
        var aview = files.asts[Int(ast_idx)].view_params(sig.args)
        var ag_list = List[AstParamSpec](capacity=len(aview))
        for i in range(len(aview)):
            ag_list.append(aview[i])
        for i in range(len(ag_list)):
            var ag = ag_list[i]
            if ag.name_sym != 0:
                var ad = arenas.decls.alloc_decl(
                    DeclEntry(
                        DeclKind.var_decl,
                        DeclOriginSource.mojo_source,
                        DeclResolvedness.signature,
                        ag.name_sym,
                        parent_decl,
                        owner_module,
                        lam_scope,
                        ag.span,
                        False,
                        DiagId.INVALID,
                        DeclEntry.INVALID_ARENA_IDX,
                        DeclEntry.INVALID_ARENA_IDX,
                        0,
                    )
                )
                arenas.scopes.bind(lam_scope, ag.name_sym, ad)
    return lam_scope


# ------------------------------------------------------------------
# ActiveDeclStack Cycle Handling
# ------------------------------------------------------------------
