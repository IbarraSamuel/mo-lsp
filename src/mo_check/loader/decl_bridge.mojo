"""Unified Phase 1/2 DeclMaterializer bridge (.mojo_source + .mojoc_bytecode), ScopeBuilder, and ActiveDeclStack."""

from std.collections import Dict, ImmSpan, List, Optional, Set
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
    ConstraintId,
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TraitRefId,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.origins import OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamOpCode,
)
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.traits_ir import ConformanceSpec
from mo_check.ir.types import (
    ArgConvention,
    DynamicMlirArgInfo,
    FnParamSpec,
    PassingKind,
    TypeKind,
    is_valid_mlir_type_head,
    kgen_dtype_byte_size,
    parse_kgen_dtype_constant_code,
    parse_mlir_attr_struct_int_val,
    parse_mlir_attr_type_and_val,
    resolve_mlir_primitive_type,
)
from mo_check.mojoc.dialects import (
    DIALECT_LIT,
    LitImportProps,
    LitUnresolvedImportProps,
)
from mo_check.mojoc.materializer import (
    MojocArenas,
    MojocMaterializer,
)
from mo_check.mojoc.mlir_bytecode import (
    BytecodeHandleCodec,
    MojocOpKind,
    ParsedOpHeader,
)
from mo_check.syntax.ast import (
    AstArgUnpackStyle,
    AstBinaryOp,
    AstUnaryOp,
    AstCallArg,
    AstCaptureConv,
    AstCaptureItem,
    AstConformanceSpec,
    AstConstraint,
    AstMagicKind,
    AstParamSpec,
    AstPassingKind,
    ExprKind,
)
from .bridge_ast_helpers import (
    _alloc_and_bind_param_decl,
    _annotation_val_pe_type_id,
    _append_conformance_specs_from_type,
    _classify_alias_sig_for_pe,
    _classify_type_alias_comptime_value,
    _finalize_type_decl_sig_core,
    _lookup_comptime_decl_ast,
    lower_and_validate_ast_access_sets,
    make_some_trait_type,
    _make_fn_apply_pe,
    _build_fn_rt_arg_tables,
    _classify_mlir_comptime_value,
    _classify_mlir_decl_type_ann,
    _classify_mlir_init_expr_literal,
    _classify_mlir_non_type_alias_act,
    _collect_simple_where_child_exprs,
    _combine_trait_bit_and_type,
    _decl_needs_body_for_attr_lookup,
    _exclude_later_ancestor_decls_from_fn_scope,
    _extract_body_comptime_val_pe,
    _extract_fn_decl_and_bound_from_gen_pe,
    _extract_fn_decl_decorators,
    _extract_mlir_static_fragments,
    _extract_mojoc_alias_body_type_val,
    _extract_param_bound_trait_decls,
    _extract_trait_ref_from_meta_type,
    _extract_trait_ref_from_sig_type,
    _extract_type_decl_decorators,
    _finalize_alias_decl_signature,
    _finalize_dynamic_mlir_type,
    _finalize_enum_case_sig,
    _finalize_fn_type_expr,
    _finalize_var_or_field_sig,
    _fn_scope_owner_has_arg_sym,
    _fold_ceildiv_min_max_pe,
    _is_alias_type_sig_generator_meta,
    _is_bool_alias_decl_pe,
    _is_fn_type_static_in_arena,
    _is_trait_bound_type_id,
    _lower_ast_float_lit_pe,
    _lower_ast_if_else_select_pe,
    _lower_ast_string_lit_pe,
    _lower_conforms_to_trait_pe,
    _lower_float_literal_isa_method_pe,
    _lower_inferred_attr_default_pe,
    _lookup_struct_param_pe_by_decl,
    _lookup_submod_for_pe,
    _lookup_trait_hierarchy_member_alias,
    _make_fn_gen_pe,
    _make_member_alias_pe,
    _make_struct_member_fn_gen_pe,
    _match_where_fn_candidate_arity,
    _missing_default_struct_trait_syms,
    _module_id_of_decl_for_pe,
    _lower_ast_binary_op_pe_syntactic,
    _lower_ast_chained_cmp_pe_syntactic,
    _lower_ast_unary_op_pe_syntactic,
    _mojoc_alias_sig_blocks_type_val,
    _normalize_struct_subscript_args_core,
    _param_ref_pe_to_type_id,
    _promote_named_out_arg_and_finalize_fn_sig,
    _push_parent_type_param_scope,
    _record_variadic_param_decl,
    _refine_mlir_dyn_arg_type_override,
    _reorder_and_make_fn_gen_pe,
    _should_skip_struct_sub_norm,
    _snapshot_ast_call_args_fn,
    _snapshot_ast_expr_ids_fn,
    is_ellipsis_param_expr,
    merge_partial_struct_subscript_args,
    _snapshot_chained_cmp_ast_fn,
    _trait_member_alias_has_own_params,
    _try_build_self_trait_assoc_projection,
    _try_lower_nonstruct_subscript_type,
    _try_lower_std_param_list_length_pe,
    _try_origin_const_pe_from_id,
    _type_res_to_param_expr,
)
from .bridge_origins import (
    _OLCtx,
    _bind_gen_sub,
    _collect_origin_expr_syms,
    _decl_to_origin_impl,
    _low_o_impl,
    _named_origin_const_impl,
    _override_gen_body_tid_from_decl,
    _pe_orig,
    _reg_fn_arg,
    _try_lower_origin_pe_impl,
)
from .bridge_types import (
    ActiveDeclFrame,
    ActiveDeclStack,
    ComptimeEvalBridge,
    ComptimeScopeHook,
    NoopComptimeEvalBridge,
    ParameterScopeEntry,
    ParameterScopeKind,
    SourceImportMeta,
    SourceWildcardMeta,
    _classify_float_or_simd_type_fn,
    _classify_param_expr_float_or_simd_fn,
    _extract_call_return_type_fn,
    _extract_extension_target_sym,
    _extract_pattern_leaf_syms,
    is_builtin_type_of_callee,
    _extract_string_lit,
    _extract_target_leaf_syms,
    _is_origin_type_id_fn,
    _is_scalar_int_or_bool_type_id_fn,
    _is_type_or_meta_type_id_fn,
    _map_ast_arg_convention,
    _map_ast_param_passing_kind_fn,
    _map_ast_passing_kind,
    _normalize_never_error_type_fn,
    _resolve_param_ref_expr_fn,
    _set_simple_decl_sig,
    _strip_string_lit_quotes,
    _unpack_decorator_info,
    _unwrap_meta_type_id_fn,
    _validate_ast_param_or_arg_list_fn,
    is_std_package_decl_fn,
    strip_string_lit_quotes,
    unwrap_import_decl_cached,
)
from .import_helpers import (
    ImportedSubmodKey,
    _decode_mojoc_import_path_attr_impl,
    _emit_cycle_diagnostic_impl,
    _ensure_mojoc_wildcard_meta_impl,
    _find_enclosing_module_for_decl_impl,
    _materialize_mojo_source_body_impl,
    _materialize_mojoc_import_body_impl,
    _poison_decl_signature_impl,
    _resolve_import_target_module_impl,
    import_module_extensions_impl,
    record_imported_submodule_chain_impl,
    try_import_sub_module_impl,
)
from .module_loader import (
    ModuleSpecKind,
    PackageGraphArena,
    PackageHandle,
    PackageProvider,
    SourceFileTable,
)
from .param_scoping_checks import (
    check_bare_generic_struct_concrete_in_arenas,
    check_unqualified_struct_param_ref,
    collect_ast_param_specs,
    collect_trait_bound_decl_targets,
    finalize_trait_ancestors_closure,
    find_forward_param_refs_in_param_list,
)
from .scope_indexer import (
    index_existing_file_module_impl,
    index_file_module_impl,
    index_fn_body_scopes_impl,
    index_lambda_scope_impl,
)
from .sig_overlay import (
    BridgeQueryCtx,
    SourceDeclMeta,
    WorkspaceSignatureOverlay,
)


struct DeclMaterializer(Movable):
    """Unified Phase 1/2 materializer & ScopeBuilder across .mojo_source and .mojoc_bytecode.
    """

    var arenas: MojocArenas
    var mojoc: MojocMaterializer
    var pg: PackageGraphArena
    var files: SourceFileTable
    var active_decls: ActiveDeclStack

    var decl_ast_ref: Dict[DeclId, Tuple[FileId, StmtId]]
    var decl_var_sym_override: Dict[DeclId, UInt32]
    var import_meta: Dict[DeclId, SourceImportMeta]
    var wildcard_meta: Dict[Tuple[ScopeId, UInt32], SourceWildcardMeta]
    var import_resolved_module: Dict[DeclId, ModuleId]
    var import_target_leaf_module: Dict[DeclId, ModuleId]
    var import_resolved_target: Dict[DeclId, DeclId]
    var imported_submodules: Dict[ImportedSubmodKey, ModuleId]
    var source_extension_table: Dict[Tuple[ModuleId, UInt32], List[DeclId]]
    var container_ext_children_cache: Dict[
        DeclId, Tuple[UInt32, UInt32, List[DeclId]]
    ]
    var extension_target_type: Dict[DeclId, TypeId]
    var imported_extensions: Dict[ScopeId, List[DeclId]]
    var imported_extension_pairs: Dict[Tuple[ModuleId, ScopeId], Bool]
    var expanded_wildcards: Dict[ScopeId, Bool]
    var wildcard_loaded_modules: List[ModuleId]
    var referenced_from_bytecode: Dict[DeclId, Bool]
    var source_ml_sym_table: Dict[Tuple[DeclId, UInt32], DeclId]
    var resolving_import_targets: Dict[DeclId, Bool]
    var comptime_cf_hooks: Dict[ScopeId, List[ComptimeScopeHook]]
    var stmt_scope_map: Dict[Tuple[FileId, StmtId], List[ScopeId]]
    var fn_captures: Dict[DeclId, List[AstCaptureItem]]
    var fn_default_capture: Dict[DeclId, AstCaptureConv]
    var builtin_inline_fns: Set[DeclId]
    var nonmaterializable_decls: Dict[DeclId, UInt32]
    var arg_ref_origins: Dict[Tuple[DeclId, UInt32], OriginId]
    var param_scope_stack: List[ParameterScopeEntry]
    var decl_annotations: Dict[DeclId, List[Tuple[TypeId, ParamExprId]]]
    var variadic_param_decls: Dict[DeclId, Bool]
    var deferred_mlir_type_checks: List[
        Tuple[FileId, UInt32, ExprId, ScopeId, FileSpan]
    ]
    var _prelude_checked: Bool
    var _prelude_scope: ScopeId
    var mojoc_assert_cache: Dict[String, Tuple[Bool, String]]
    var clean_no_proj_types: Set[TypeId]
    var clean_no_alias_pes: Set[ParamExprId]
    var fn_arg_decls: Dict[Tuple[DeclId, UInt32], DeclId]
    var fn_arg_convs: Dict[DeclId, ArgConvention]
    var parametric_interior_origins: Set[OriginId]
    var unsafe_ref_conversions: List[Tuple[OriginId, OriginId, FileSpan, UInt8]]
    var active_struct_header_decl: DeclId
    var bridge_expr_depth: Int
    var decl_explicit_deinitable: Set[DeclId]
    var access_clause_spans: Dict[DeclId, FileSpan]
    var strict_generic_exclusivity: Bool
    var finalized_sig_decls: Set[DeclId]
    var finalized_where_decls: Set[DeclId]
    var cancel: CancelToken
    var was_cancelled: Bool

    def __init__(out self):
        self.arenas = MojocArenas()
        self.mojoc = MojocMaterializer()
        self.pg = PackageGraphArena()
        self.files = SourceFileTable()
        self.active_decls = ActiveDeclStack()

        self.decl_ast_ref = Dict[DeclId, Tuple[FileId, StmtId]]()
        self.decl_var_sym_override = Dict[DeclId, UInt32]()
        self.import_meta = Dict[DeclId, SourceImportMeta]()
        self.wildcard_meta = Dict[Tuple[ScopeId, UInt32], SourceWildcardMeta]()
        self.import_resolved_module = Dict[DeclId, ModuleId]()
        self.import_target_leaf_module = Dict[DeclId, ModuleId]()
        self.import_resolved_target = Dict[DeclId, DeclId]()
        self.imported_submodules = Dict[ImportedSubmodKey, ModuleId]()
        self.source_extension_table = Dict[
            Tuple[ModuleId, UInt32], List[DeclId]
        ]()
        self.container_ext_children_cache = Dict[
            DeclId, Tuple[UInt32, UInt32, List[DeclId]]
        ]()
        self.extension_target_type = Dict[DeclId, TypeId]()
        self.imported_extensions = Dict[ScopeId, List[DeclId]]()
        self.imported_extension_pairs = Dict[Tuple[ModuleId, ScopeId], Bool]()
        self.expanded_wildcards = Dict[ScopeId, Bool]()
        self.wildcard_loaded_modules = List[ModuleId]()
        self.referenced_from_bytecode = Dict[DeclId, Bool]()
        self.source_ml_sym_table = Dict[Tuple[DeclId, UInt32], DeclId]()
        self.resolving_import_targets = Dict[DeclId, Bool]()
        self.comptime_cf_hooks = Dict[ScopeId, List[ComptimeScopeHook]]()
        self.stmt_scope_map = Dict[Tuple[FileId, StmtId], List[ScopeId]]()
        self.fn_captures = Dict[DeclId, List[AstCaptureItem]]()
        self.fn_default_capture = Dict[DeclId, AstCaptureConv]()
        self.builtin_inline_fns = Set[DeclId]()
        self.nonmaterializable_decls = Dict[DeclId, UInt32]()
        self.arg_ref_origins = Dict[Tuple[DeclId, UInt32], OriginId]()
        self.param_scope_stack = List[ParameterScopeEntry]()
        self.decl_annotations = Dict[DeclId, List[Tuple[TypeId, ParamExprId]]]()
        self.variadic_param_decls = Dict[DeclId, Bool]()
        self.deferred_mlir_type_checks = List[
            Tuple[FileId, UInt32, ExprId, ScopeId, FileSpan]
        ]()
        self._prelude_checked = False
        self._prelude_scope = ScopeId.INVALID
        self.mojoc_assert_cache = Dict[String, Tuple[Bool, String]]()
        self.clean_no_proj_types = Set[TypeId]()
        self.clean_no_alias_pes = Set[ParamExprId]()
        self.fn_arg_decls = Dict[Tuple[DeclId, UInt32], DeclId]()
        self.fn_arg_convs = Dict[DeclId, ArgConvention]()
        self.parametric_interior_origins = Set[OriginId]()
        self.unsafe_ref_conversions = List[
            Tuple[OriginId, OriginId, FileSpan, UInt8]
        ]()
        self.active_struct_header_decl = DeclId.INVALID
        self.bridge_expr_depth = 0
        self.decl_explicit_deinitable = Set[DeclId]()
        self.access_clause_spans = Dict[DeclId, FileSpan]()
        self.strict_generic_exclusivity = False
        self.finalized_sig_decls = Set[DeclId]()
        self.finalized_where_decls = Set[DeclId]()
        self.cancel = CancelToken.none()
        self.was_cancelled = False
        _ = self.pg.ensure_top_level(self.arenas)

    def into_arenas(deinit self) -> MojocArenas:
        """Consume DeclMaterializer and return owned MojocArenas."""
        return self.arenas^

    def into_signature_overlay(
        deinit self, sig_revision: UInt64 = 0
    ) -> WorkspaceSignatureOverlay:
        """Consume `DeclMaterializer`, moving persistent Phase 2 arenas,
        `PackageGraphArena`, and `SourceDeclMeta` into a `WorkspaceSignatureOverlay`
        and computing `reverse_deps` (dropping transient walk stacks)."""
        var overlay = WorkspaceSignatureOverlay(sig_revision=sig_revision)
        overlay.arenas = self.arenas^
        overlay.pg = self.pg^
        overlay.meta.decl_ast_ref = self.decl_ast_ref^
        overlay.meta.decl_var_sym_override = self.decl_var_sym_override^
        overlay.meta.import_meta = self.import_meta^
        overlay.meta.wildcard_meta = self.wildcard_meta^
        overlay.meta.import_resolved_module = self.import_resolved_module^
        overlay.meta.import_target_leaf_module = self.import_target_leaf_module^
        overlay.meta.import_resolved_target = self.import_resolved_target^
        overlay.meta.imported_submodules = self.imported_submodules^
        overlay.meta.source_extension_table = self.source_extension_table^
        overlay.meta.container_ext_children_cache = (
            self.container_ext_children_cache^
        )
        overlay.meta.extension_target_type = self.extension_target_type^
        overlay.meta.imported_extensions = self.imported_extensions^
        overlay.meta.imported_extension_pairs = self.imported_extension_pairs^
        overlay.meta.expanded_wildcards = self.expanded_wildcards^
        overlay.meta.referenced_from_bytecode = self.referenced_from_bytecode^
        overlay.meta.source_ml_sym_table = self.source_ml_sym_table^
        overlay.meta.comptime_cf_hooks = self.comptime_cf_hooks^
        overlay.meta.stmt_scope_map = self.stmt_scope_map^
        overlay.meta.fn_captures = self.fn_captures^
        overlay.meta.fn_default_capture = self.fn_default_capture^
        overlay.meta.builtin_inline_fns = self.builtin_inline_fns^
        overlay.meta.nonmaterializable_decls = self.nonmaterializable_decls^
        overlay.meta.arg_ref_origins = self.arg_ref_origins^
        overlay.meta.decl_annotations = self.decl_annotations^
        overlay.meta.variadic_param_decls = self.variadic_param_decls^
        overlay.meta.deferred_mlir_type_checks = self.deferred_mlir_type_checks^
        overlay.meta.fn_arg_decls = self.fn_arg_decls^
        overlay.meta.fn_arg_convs = self.fn_arg_convs^
        overlay.meta.parametric_interior_origins = (
            self.parametric_interior_origins^
        )
        overlay.meta.unsafe_ref_conversions = self.unsafe_ref_conversions^
        overlay.meta.decl_explicit_deinitable = self.decl_explicit_deinitable^
        overlay.meta.access_clause_spans = self.access_clause_spans^
        overlay.meta.finalized_sig_decls = self.finalized_sig_decls^
        overlay.meta.finalized_where_decls = self.finalized_where_decls^
        overlay.meta.strict_generic_exclusivity = (
            self.strict_generic_exclusivity
        )
        overlay.compute_reverse_deps()
        return overlay^

    # ------------------------------------------------------------------
    # ScopeBuilder: AST Indexing into DeclArena & ScopeArena
    # ------------------------------------------------------------------

    def index_file_module(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        owner_module: ModuleId,
        module_name_sym: UInt32,
        parent_decl: DeclId,
        parent_scope: ScopeId,
    ) -> DeclId:
        if self.cancel.is_cancelled():
            self.was_cancelled = True
            return DeclId.INVALID
        return index_file_module_impl(
            self.arenas,
            diag,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.decl_var_sym_override,
            self.import_meta,
            self.wildcard_meta,
            self.source_extension_table,
            self.source_ml_sym_table,
            self.comptime_cf_hooks,
            self.stmt_scope_map,
            file_id,
            owner_module,
            module_name_sym,
            parent_decl,
            parent_scope,
            cancel=self.cancel,
        )

    def index_existing_file_module(
        mut self,
        mut diag: DiagnosticEngine,
        file_decl: DeclId,
        file_id: FileId,
        owner_module: ModuleId,
        members_scope: ScopeId,
    ) -> SliceSpan:
        if self.cancel.is_cancelled():
            self.was_cancelled = True
            return SliceSpan.EMPTY
        return index_existing_file_module_impl(
            self.arenas,
            diag,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.decl_var_sym_override,
            self.import_meta,
            self.wildcard_meta,
            self.source_extension_table,
            self.source_ml_sym_table,
            self.comptime_cf_hooks,
            self.stmt_scope_map,
            file_decl,
            file_id,
            owner_module,
            members_scope,
            cancel=self.cancel,
        )

    def index_fn_body_scopes(
        mut self, mut diag: DiagnosticEngine, fn_decl: DeclId
    ) -> List[DeclId]:
        if self.cancel.is_cancelled():
            self.was_cancelled = True
            return List[DeclId]()
        return index_fn_body_scopes_impl(
            self.arenas,
            diag,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.decl_var_sym_override,
            self.import_meta,
            self.wildcard_meta,
            self.source_extension_table,
            self.source_ml_sym_table,
            self.comptime_cf_hooks,
            self.stmt_scope_map,
            fn_decl,
            cancel=self.cancel,
        )

    def index_lambda_scope(
        mut self,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        parent_scope: ScopeId,
        owner_module: ModuleId,
        parent_decl: DeclId,
    ) -> ScopeId:
        return index_lambda_scope_impl(
            self.arenas,
            self.files,
            file_id,
            ast_idx,
            expr_id,
            parent_scope,
            owner_module,
            parent_decl,
        )

    def _emit_cycle_diagnostic(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        use_site: FileSpan,
    ) -> DiagId:
        return _emit_cycle_diagnostic_impl(
            self.arenas, diag, self.active_decls, decl, entry, use_site
        )

    def _poison_decl_signature(
        mut self, decl: DeclId, diag_id: DiagId
    ) -> DeclSignature:
        return _poison_decl_signature_impl(self.arenas, decl, diag_id)

    def resolve_decl_signature(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        use_site: FileSpan = FileSpan.INVALID,
    ) raises -> DeclSignature:
        """Stage 1 unified signature resolution across .mojo_source and .mojoc_bytecode.
        """
        if self.cancel.is_cancelled():
            self.was_cancelled = True
            return DeclSignature(
                decl,
                TypeId.INVALID,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                ScopeId.INVALID,
                False,
                TypeConvention.memory_only,
                0,
                False,
            )
        if not decl.is_valid():
            return DeclSignature(
                DeclId.INVALID,
                TypeId.INVALID,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                ScopeId.INVALID,
                False,
                TypeConvention.memory_only,
                0,
                False,
            )

        var entry = self.arenas.decls.get_entry(decl).copy()
        if (
            entry.kind == DeclKind.struct_decl
            or entry.kind == DeclKind.trait_decl
            or entry.kind == DeclKind.alias_decl
            or entry.kind == DeclKind.enum_decl
            or entry.kind == DeclKind.union_decl
            or entry.kind == DeclKind.import_decl
        ) and self.is_std_package_decl(decl):
            var parent_is_mod = False
            if self.arenas.decls.is_valid_id(entry.parent_decl):
                var pk = self.arenas.decls.get_entry(entry.parent_decl).kind
                parent_is_mod = (
                    pk == DeclKind.file_module_decl
                    or pk == DeclKind.package_decl
                )
            if parent_is_mod:
                self.arenas.std_symbols.register_std_decl(
                    decl,
                    entry.kind,
                    entry.name_sym,
                    self.arenas.interner,
                    self.arenas.types,
                    self.arenas.param_exprs,
                )
        if entry.is_erroneous:
            if self.arenas.decls.has_signature(decl):
                return self.arenas.decls.get_signature(decl).copy()
            return self._poison_decl_signature(decl, entry.primary_diag)

        if entry.resolvedness.at_least(DeclResolvedness.unresolved_slot):
            if self.arenas.decls.has_signature(decl):
                return self.arenas.decls.get_signature(decl).copy()
            if (
                entry.source_kind == DeclOriginSource.mojoc_bytecode
                and self.mojoc._is_active(decl)
            ):
                return DeclSignature(
                    decl,
                    TypeId.INVALID,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ScopeId.INVALID,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                )

        if self.active_decls.contains(decl):
            if entry.source_kind == DeclOriginSource.mojoc_bytecode:
                if self.arenas.decls.has_signature(decl):
                    return self.arenas.decls.get_signature(decl).copy()
                return DeclSignature(
                    decl,
                    TypeId.INVALID,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                    ScopeId.INVALID,
                    True,
                    TypeConvention.memory_only,
                    0,
                    False,
                )
            var did = self._emit_cycle_diagnostic(diag, decl, entry, use_site)
            return self._poison_decl_signature(decl, did)

        self.active_decls.push(decl, use_site)
        try:
            if (
                entry.kind == DeclKind.import_decl
                and entry.source_kind == DeclOriginSource.mojoc_bytecode
            ):
                self._resolve_mojoc_import_signature(diag, decl, entry)
            elif entry.source_kind == DeclOriginSource.mojoc_bytecode:
                self.mojoc.resolve_mojoc_signature(decl, self.arenas)
            else:
                self._resolve_mojo_source_signature(diag, decl, entry, use_site)
        finally:
            self.active_decls.pop(decl)

        if self.arenas.decls.has_signature(decl):
            return self.arenas.decls.get_signature(decl).copy()
        var post_entry = self.arenas.decls.get_entry(decl).copy()
        if post_entry.is_erroneous:
            return self._poison_decl_signature(decl, post_entry.primary_diag)
        return DeclSignature(
            decl,
            TypeId.INVALID,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            ScopeId.INVALID,
            True,
            TypeConvention.memory_only,
            0,
            False,
        )

    def resolve_decl_signature_with_bridge[
        B: ComptimeEvalBridge
    ](
        mut self,
        mut bridge: B,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        use_site: FileSpan = FileSpan.INVALID,
    ) raises -> DeclSignature:
        """Resolves a declaration signature and delegates Phase 2b finalization
        through `ComptimeEvalBridge` (no-op for `NoopComptimeEvalBridge`)."""
        if self.cancel.is_cancelled():
            self.was_cancelled = True
            return DeclSignature(
                decl,
                TypeId.INVALID,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
                ScopeId.INVALID,
                False,
                TypeConvention.memory_only,
                0,
                False,
            )
        var sig = self.resolve_decl_signature(diag, decl, use_site)
        if not self._prelude_checked:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        if bridge.finalize_decl_signature(
            self.arenas,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.builtin_inline_fns,
            self.import_resolved_target,
            self._prelude_scope,
            diag,
            decl,
            use_site,
        ) and self.arenas.decls.has_signature(decl):
            return self.arenas.decls.get_signature(decl).copy()
        return sig^

    def eval_sig_unary_op_with_bridge[
        B: ComptimeEvalBridge
    ](
        mut self,
        mut bridge: B,
        mut diag: DiagnosticEngine,
        uop: AstUnaryOp,
        operand_pe: ParamExprId,
        int_tid: TypeId,
    ) -> ParamExprId:
        if not self._prelude_checked:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        if case .some(res) = bridge.eval_sig_unary_op(
            self.arenas,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.builtin_inline_fns,
            self.import_resolved_target,
            self._prelude_scope,
            diag,
            uop,
            operand_pe,
            int_tid,
        ):
            return res
        return _lower_ast_unary_op_pe_syntactic(
            self.arenas, uop, operand_pe, int_tid
        )

    def eval_sig_binary_op_with_bridge[
        B: ComptimeEvalBridge
    ](
        mut self,
        mut bridge: B,
        mut diag: DiagnosticEngine,
        bop: AstBinaryOp,
        lhs_pe: ParamExprId,
        rhs_pe: ParamExprId,
        int_tid: TypeId,
    ) -> ParamExprId:
        if not self._prelude_checked:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        if case .some(res) = bridge.eval_sig_binary_op(
            self.arenas,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.builtin_inline_fns,
            self.import_resolved_target,
            self._prelude_scope,
            diag,
            bop,
            lhs_pe,
            rhs_pe,
            int_tid,
        ):
            return res
        return _lower_ast_binary_op_pe_syntactic(
            self.arenas,
            self.pg,
            self.import_resolved_target,
            bop,
            lhs_pe,
            rhs_pe,
            int_tid,
        )

    def eval_sig_chained_cmp_with_bridge[
        B: ComptimeEvalBridge
    ](
        mut self,
        mut bridge: B,
        mut diag: DiagnosticEngine,
        cops: ImmSpan[AstBinaryOp, _],
        pe_ops: ImmSpan[ParamExprId, _],
        int_tid: TypeId,
    ) -> ParamExprId:
        if not self._prelude_checked:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        if case .some(res) = bridge.eval_sig_chained_cmp(
            self.arenas,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.builtin_inline_fns,
            self.import_resolved_target,
            self._prelude_scope,
            diag,
            cops,
            pe_ops,
            int_tid,
        ):
            return res
        return _lower_ast_chained_cmp_pe_syntactic(
            self.arenas,
            self.pg,
            self.import_resolved_target,
            cops,
            pe_ops,
            int_tid,
        )

    def eval_sig_expr_with_bridge[
        B: ComptimeEvalBridge
    ](
        mut self,
        mut bridge: B,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        if not self._prelude_checked:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        if case .some(res) = bridge.eval_sig_expr(
            self.arenas,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.builtin_inline_fns,
            self.import_resolved_target,
            self._prelude_scope,
            diag,
            file_id,
            ast_idx,
            expr_id,
            scope,
            use_site,
        ):
            return (res, None)
        return self._lower_ast_to_param_expr(
            diag, file_id, ast_idx, expr_id, scope, use_site
        )

    def eval_alias_rhs_with_bridge[
        B: ComptimeEvalBridge
    ](
        mut self,
        mut bridge: B,
        mut diag: DiagnosticEngine,
        alias_decl: DeclId,
        use_site: FileSpan,
    ) -> Optional[ParamExprId]:
        if not self._prelude_checked:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        return bridge.eval_alias_rhs(
            self.arenas,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.builtin_inline_fns,
            self.import_resolved_target,
            self._prelude_scope,
            diag,
            alias_decl,
            use_site,
        )

    def materialize_decl_body(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        use_site: FileSpan = FileSpan.INVALID,
    ) raises -> DeclBody:
        """Stage 2 unified body materialization across .mojo_source and .mojoc_bytecode.
        """
        if self.cancel.is_cancelled():
            self.was_cancelled = True
            return DeclBody(
                decl,
                StmtId.INVALID,
                ExprId.INVALID,
                None,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
            )
        if not decl.is_valid():
            return DeclBody(
                DeclId.INVALID,
                StmtId.INVALID,
                ExprId.INVALID,
                None,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
            )

        _ = self.resolve_decl_signature(diag, decl, use_site)
        var entry = self.arenas.decls.get_entry(decl).copy()
        if entry.resolvedness.at_least(
            DeclResolvedness.body
        ) and self.arenas.decls.has_body(decl):
            return self.arenas.decls.get_body(decl).copy()

        if self.active_decls.contains(decl):
            if entry.source_kind == DeclOriginSource.mojoc_bytecode:
                if self.arenas.decls.has_body(decl):
                    return self.arenas.decls.get_body(decl).copy()
                return DeclBody(
                    decl,
                    StmtId.INVALID,
                    ExprId.INVALID,
                    None,
                    SliceSpan.EMPTY,
                    SliceSpan.EMPTY,
                )
            var did = self._emit_cycle_diagnostic(diag, decl, entry, use_site)
            _ = self._poison_decl_signature(decl, did)
            return DeclBody(
                decl,
                StmtId.INVALID,
                ExprId.INVALID,
                None,
                SliceSpan.EMPTY,
                SliceSpan.EMPTY,
            )

        self.active_decls.push(decl, use_site)
        try:
            if entry.source_kind == DeclOriginSource.mojoc_bytecode:
                if entry.kind == DeclKind.import_decl:
                    self._materialize_mojoc_import_body(decl, entry)
                else:
                    self.mojoc.materialize_mojoc_body(decl, self.arenas)
            else:
                self._materialize_mojo_source_body(diag, decl, entry)
        finally:
            self.active_decls.pop(decl)

        if self.arenas.decls.has_body(decl):
            return self.arenas.decls.get_body(decl).copy()
        return DeclBody(
            decl,
            StmtId.INVALID,
            ExprId.INVALID,
            None,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
        )

    # ------------------------------------------------------------------
    # .mojoc Import Interception (Gap #1 Bridge)
    # ------------------------------------------------------------------

    def _decode_mojoc_import_path_attr(
        mut self, archive_idx: UInt16, attr_idx: Int
    ) raises -> Tuple[UInt16, List[UInt32]]:
        return _decode_mojoc_import_path_attr_impl(
            self.arenas, self.mojoc, archive_idx, attr_idx
        )

    def _find_enclosing_module_for_decl(
        mut self, decl: DeclId
    ) raises -> ModuleId:
        return _find_enclosing_module_for_decl_impl(
            self.arenas, self.mojoc, self.pg, decl
        )

    def _resolve_mojoc_import_signature(
        mut self, mut diag: DiagnosticEngine, decl: DeclId, entry: DeclEntry
    ) raises:
        var arch_opt = self.mojoc.decl_to_archive.find(decl)
        if not arch_opt:
            return
        var archive_idx = arch_opt.value()
        var op_kind = self.mojoc.decl_op_kind(decl)
        var enc_mod = self._find_enclosing_module_for_decl(entry.parent_decl)
        var op_off = BytecodeHandleCodec.op_offset(entry.bytecode_handle)
        self.mojoc.archives[Int(archive_idx)].ensure_raw_loaded()
        var bc_len = self.mojoc.archives[Int(archive_idx)].bc.raw_len()
        var cur = self.mojoc.archives[Int(archive_idx)].bc.cursor_at(
            op_off, bc_len
        )
        var op_hdr = self.mojoc.archives[Int(archive_idx)].bc.read_op_header(
            cur
        )
        var pc = self.mojoc.archives[Int(archive_idx)].bc.prop_cursor(
            op_hdr.prop_idx
        )

        if op_kind == MojocOpKind.lit_unresolved_import:
            var props = LitUnresolvedImportProps.read(pc)
            var imp_name_sym = self.mojoc.archives[
                Int(archive_idx)
            ].cache.get_string_attr_sym(
                self.mojoc.archives[Int(archive_idx)].bc,
                Int(props.import_name),
                self.arenas.interner,
            )
            var decl_name_sym = imp_name_sym
            if props.decl_name >= 0:
                decl_name_sym = self.mojoc.archives[
                    Int(archive_idx)
                ].cache.get_string_attr_sym(
                    self.mojoc.archives[Int(archive_idx)].bc,
                    Int(props.decl_name),
                    self.arenas.interner,
                )
            var mod_path_info = self._decode_mojoc_import_path_attr(
                archive_idx, Int(props.module_path)
            )
            var rel_dots = mod_path_info[0]
            var comps = mod_path_info[1].copy()

            var target_mod = self._resolve_import_target_module(
                diag, enc_mod, rel_dots, comps, FileSpan.INVALID
            )
            if target_mod.is_valid():
                var sym_res = self.import_decl_from_module(
                    diag,
                    target_mod,
                    imp_name_sym,
                    entry.parent_decl,
                    FileSpan.INVALID,
                    emit_errors=False,
                )
                if sym_res[0].is_valid():
                    var target_decl = sym_res[0]
                    self.import_resolved_target[decl] = target_decl
                    self.import_resolved_module[decl] = target_mod
                    if decl_name_sym != imp_name_sym and entry.scope.is_valid():
                        self.arenas.scopes.bind(
                            entry.scope, decl_name_sym, decl
                        )
                    var tsig = self.resolve_decl_signature(diag, target_decl)
                    var tid = tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.intern(
                        TypeKind.module_type(target_mod)
                    )
                    _set_simple_decl_sig(
                        self.arenas, decl, tid, tsig.members_scope, True
                    )
                    return
                elif sym_res[1].is_valid():
                    var sub_mod = sym_res[1]
                    var sub_h = self.pg.get_handle(sub_mod)
                    self.import_resolved_module[decl] = sub_mod
                    var tid = self.arenas.types.intern(
                        TypeKind.module_type(sub_mod)
                    )
                    _set_simple_decl_sig(
                        self.arenas, decl, tid, sub_h.init_scope, True
                    )
                    return

            var fb_tid = self.arenas.types.intern(
                TypeKind.module_type(
                    enc_mod if enc_mod.is_valid() else entry.owner_module
                )
            )
            _set_simple_decl_sig(
                self.arenas, decl, fb_tid, ScopeId.INVALID, True
            )
        else:
            # lit.import
            var props = LitImportProps.read(pc)
            var is_pub = True
            if props.sym_visibility >= 0:
                var vsym = self.mojoc.archives[
                    Int(archive_idx)
                ].cache.get_string_attr_sym(
                    self.mojoc.archives[Int(archive_idx)].bc,
                    Int(props.sym_visibility),
                    self.arenas.interner,
                )
                is_pub = self.arenas.interner.resolve_ref(vsym) != "private"
            var mod_path_info = self._decode_mojoc_import_path_attr(
                archive_idx, Int(props.module_path)
            )
            var target_mod = self._resolve_import_target_module(
                diag,
                enc_mod,
                mod_path_info[0],
                mod_path_info[1],
                FileSpan.INVALID,
            )
            if not target_mod.is_valid() and len(mod_path_info[1]) >= 2:
                var p_comps = List[UInt32](capacity=len(mod_path_info[1]) - 1)
                for ci_l in range(len(mod_path_info[1]) - 1):
                    p_comps.append(mod_path_info[1][ci_l])
                var last_sym_l = mod_path_info[1][len(mod_path_info[1]) - 1]
                var p_mod_l = self._resolve_import_target_module(
                    diag, enc_mod, mod_path_info[0], p_comps, FileSpan.INVALID
                )
                if p_mod_l.is_valid():
                    var sym_res_l = self.import_decl_from_module(
                        diag,
                        p_mod_l,
                        last_sym_l,
                        entry.parent_decl,
                        FileSpan.INVALID,
                        emit_errors=False,
                    )
                    if sym_res_l[0].is_valid():
                        var td_l = sym_res_l[0]
                        self.import_resolved_target[decl] = td_l
                        self.import_resolved_module[decl] = p_mod_l
                        var tsig_l = self.resolve_decl_signature(diag, td_l)
                        var tid_l = tsig_l.type_id if tsig_l.type_id.is_valid() else self.arenas.types.intern(
                            TypeKind.module_type(p_mod_l)
                        )
                        _set_simple_decl_sig(
                            self.arenas,
                            decl,
                            tid_l,
                            tsig_l.members_scope,
                            is_pub,
                        )
                        return
            var eff_mod = (
                target_mod if target_mod.is_valid() else entry.owner_module
            )
            if target_mod.is_valid():
                self.import_resolved_module[decl] = target_mod
            var members_scope = ScopeId.INVALID
            if BytecodeHandleCodec.region_offset(entry.bytecode_handle) > 0:
                members_scope = self.arenas.scopes.create_scope(
                    ScopeKind.module_scope, entry.scope, decl
                )
            elif target_mod.is_valid():
                members_scope = self.resolve_init_module(diag, target_mod)
            var mod_tid = self.arenas.types.intern(
                TypeKind.module_type(eff_mod)
            )
            _set_simple_decl_sig(
                self.arenas, decl, mod_tid, members_scope, is_pub
            )

    def _materialize_mojoc_import_body(
        mut self, decl: DeclId, entry: DeclEntry
    ) raises:
        _materialize_mojoc_import_body_impl(
            self.arenas, self.mojoc, decl, entry
        )

    def _resolve_import_target_module(
        mut self,
        mut diag: DiagnosticEngine,
        enclosing_module: ModuleId,
        relative_dots: UInt16,
        module_path: List[UInt32],
        loc: FileSpan,
        emit_errors: Bool = False,
    ) raises -> ModuleId:
        return _resolve_import_target_module_impl(
            self.arenas,
            diag,
            self.mojoc,
            self.pg,
            self.files,
            enclosing_module,
            relative_dots,
            module_path,
            loc,
            emit_errors,
        )

    def resolve_init_module(
        mut self,
        mut diag: DiagnosticEngine,
        pkg_mod: ModuleId,
        use_site: FileSpan = FileSpan.INVALID,
    ) raises -> ScopeId:
        """Resolve package __init__ scope with body-level selfReferential guard (02 §4.4B).
        """
        if not self.pg.has_module(pkg_mod):
            return ScopeId.INVALID
        var h = self.pg.get_handle(pkg_mod)
        if h.alias_of.is_valid():
            var pkg_mod_eff = h.alias_of
            h = self.pg.get_handle(pkg_mod_eff)
        if h.spec.kind == ModuleSpecKind.source_dir:
            return ScopeId.INVALID
        if h.spec.kind == ModuleSpecKind.precompiled:
            _ = PackageProvider.ensure_mojoc_file_module_init_scope(
                self.pg, self.mojoc, self.arenas, h.module_id
            )
            h = self.pg.get_handle(h.module_id)

        if h.module_id in self.pg.init_decl_of_package:
            var init_decl = self.pg.init_decl_of_package[h.module_id]
            # Body-level selfReferential guard: if __init__ body is actively materializing, return INVALID!
            if self.active_decls.contains(init_decl):
                return ScopeId.INVALID
            _ = self.materialize_decl_body(diag, init_decl, use_site)
            return h.init_scope

        if (
            h.root_decl.is_valid()
            and self.arenas.decls.get_entry(h.root_decl).kind
            == DeclKind.file_module_decl
        ):
            if self.active_decls.contains(h.root_decl):
                return ScopeId.INVALID
            _ = self.materialize_decl_body(diag, h.root_decl, use_site)
            return h.init_scope

        return h.init_scope

    def try_import_sub_module(
        mut self,
        mut diag: DiagnosticEngine,
        pkg_mod: ModuleId,
        sub_sym: UInt32,
        loc: FileSpan = FileSpan.INVALID,
    ) raises -> ModuleId:
        return try_import_sub_module_impl(
            self.arenas,
            diag,
            self.mojoc,
            self.pg,
            self.files,
            pkg_mod,
            sub_sym,
            loc,
        )

    def _ensure_mojoc_wildcard_meta(mut self, scope: ScopeId) raises:
        _ensure_mojoc_wildcard_meta_impl(
            self.arenas, self.mojoc, self.pg, self.wildcard_meta, scope
        )

    def _expand_scope_wildcards(
        mut self,
        mut diag: DiagnosticEngine,
        scope: ScopeId,
        use_site: FileSpan = FileSpan.INVALID,
    ) raises:
        if not scope.is_valid() or scope in self.expanded_wildcards:
            return
        self.expanded_wildcards[scope] = True
        self._ensure_mojoc_wildcard_meta(scope)
        var wimps = self.arenas.scopes.wildcard_imports_of(scope)
        for wi in range(len(wimps)):
            var imp = wimps[wi].copy()
            var path_syms = self.arenas.scopes.wildcard_path_snapshot(imp)
            var rel_dots = UInt16(0)
            var enc_mod = ModuleId.INVALID
            if case .some(meta) = self.wildcard_meta.find((scope, UInt32(wi))):
                rel_dots = meta.relative_dots
                enc_mod = meta.enclosing_module
            else:
                var owner_d = self.arenas.scopes.owner_decl_of(scope)
                if owner_d.is_valid():
                    enc_mod = self._find_enclosing_module_for_decl(owner_d)

            var target_mod = self._resolve_import_target_module(
                diag, enc_mod, rel_dots, path_syms, imp.loc, emit_errors=True
            )
            if not target_mod.is_valid():
                continue
            self.wildcard_loaded_modules.append(target_mod)
            if enc_mod in self.pg.file_of_module:
                PackageProvider.record_module_import_dep_edges(
                    self.pg, self.pg.file_of_module[enc_mod], target_mod
                )
            self.import_module_extensions(target_mod, scope)
            var target_scope = self.resolve_init_module(
                diag, target_mod, use_site
            )
            if not target_scope.is_valid():
                continue
            self._expand_scope_wildcards(diag, target_scope, use_site)
            # Copy public bindings from target_scope into scope
            if Int(target_scope.raw) < len(self.arenas.scopes._scopes):
                var items_copy = List[Tuple[UInt32, List[DeclId]]]()
                for entry in self.arenas.scopes._scopes[
                    Int(target_scope.raw)
                ].bindings.items():
                    items_copy.append((entry.key, entry.value.copy()))
                for bi in range(len(items_copy)):
                    var bsym = items_copy[bi][0]
                    var bname = self.arenas.interner.resolve_ref(bsym)
                    if bname.startswith("_"):
                        continue
                    for di in range(len(items_copy[bi][1])):
                        self.arenas.scopes.bind(
                            scope, bsym, items_copy[bi][1][di]
                        )

    def import_module_extensions(
        mut self, source_module: ModuleId, dest_scope: ScopeId
    ):
        import_module_extensions_impl(
            self.arenas,
            self.mojoc,
            self.pg,
            self.active_decls,
            self.source_extension_table,
            self.imported_extensions,
            self.imported_extension_pairs,
            source_module,
            dest_scope,
        )

    def import_decl_from_module(
        mut self,
        mut diag: DiagnosticEngine,
        pkg_mod: ModuleId,
        source_name_sym: UInt32,
        current_dest_decl: DeclId,
        use_site: FileSpan = FileSpan.INVALID,
        emit_errors: Bool = True,
    ) raises -> Tuple[DeclId, ModuleId]:
        """Resolve `from pkg import sym` with dual selfReferential guard & submodule fallback.
        """
        if not self.pg.has_module(pkg_mod):
            return (DeclId.INVALID, ModuleId.INVALID)

        var self_referential = False
        var init_scope = ScopeId.INVALID
        if pkg_mod in self.pg.init_decl_of_package:
            var init_decl = self.pg.init_decl_of_package[pkg_mod]
            if self.active_decls.contains(init_decl):
                self_referential = True
            else:
                init_scope = self.resolve_init_module(diag, pkg_mod, use_site)
                if init_decl == current_dest_decl and init_scope.is_valid():
                    var local_hits = self.arenas.scopes.lookup_local(
                        init_scope, source_name_sym
                    )
                    for i in range(len(local_hits)):
                        if self.active_decls.contains(local_hits[i]):
                            self_referential = True
                            break
        else:
            init_scope = self.resolve_init_module(diag, pkg_mod, use_site)

        if not self_referential and init_scope.is_valid():
            self._expand_scope_wildcards(diag, init_scope, use_site)
            var hits = self.arenas.scopes.lookup_local(
                init_scope, source_name_sym
            )
            for i in range(len(hits)):
                var cand = hits[i]
                if (
                    self.arenas.decls.get_entry(cand).kind
                    == DeclKind.import_decl
                ):
                    if cand in self.resolving_import_targets:
                        continue
                    self.resolving_import_targets[cand] = True
                    _ = self.resolve_decl_signature(diag, cand, use_site)
                    _ = self.resolving_import_targets.pop(cand, False)
                    if cand in self.import_resolved_target:
                        return (
                            self.import_resolved_target[cand],
                            ModuleId.INVALID,
                        )
                    if cand in self.import_resolved_module:
                        return (
                            DeclId.INVALID,
                            self.import_resolved_module[cand],
                        )
                return (cand, ModuleId.INVALID)

        # Fallback to direct submodule lookup (try_import_sub_module)
        var sub_mod = self.try_import_sub_module(
            diag, pkg_mod, source_name_sym, use_site
        )
        if sub_mod.is_valid():
            return (DeclId.INVALID, sub_mod)

        # Every Mojo 1.3 source module implicitly wildcard-imports `std.prelude`
        # (`MojoParser/SharedState.cpp:1193-1195`), e.g. `from std.memory import MutUntrackedOrigin`.
        var h_pre = self.pg.get_handle(pkg_mod)
        if (
            h_pre.spec.kind == ModuleSpecKind.source_package
            or h_pre.spec.kind == ModuleSpecKind.source_module
            or h_pre.spec.kind == ModuleSpecKind.source_dir
        ):
            var pre_hits = self.lookup_prelude_symbol(diag, source_name_sym)
            if len(pre_hits) > 0:
                return (pre_hits[0], ModuleId.INVALID)

        if emit_errors:
            var h = self.pg.get_handle(pkg_mod)
            var is_pkg = (
                h.spec.kind == ModuleSpecKind.source_package
                or h.spec.kind == ModuleSpecKind.source_dir
                or (
                    h.spec.kind == ModuleSpecKind.precompiled
                    and h.root_decl.is_valid()
                    and self.arenas.decls.get_entry(h.root_decl).kind
                    == DeclKind.package_decl
                )
            )
            var kind_word = "package" if is_pkg else "module"
            var pkg_name = String(
                self.arenas.interner.resolve_ref(h.spec.package_name_sym)
            )
            var sym_name = String(
                self.arenas.interner.resolve_ref(source_name_sym)
            )
            _ = diag.emit(
                "import-not-found",
                use_site,
                String(
                    kind_word,
                    " '",
                    pkg_name,
                    "' does not contain '",
                    sym_name,
                    "'",
                ),
            )
        return (DeclId.INVALID, ModuleId.INVALID)

    def lookup_in_scope_with_wildcards(
        mut self,
        mut diag: DiagnosticEngine,
        scope: ScopeId,
        name_sym: UInt32,
        use_site: FileSpan = FileSpan.INVALID,
    ) raises -> List[DeclId]:
        """Lexical lookup expanding wildcard imports lazily along the scope chain.
        """
        var cur = scope
        var steps = 0
        var max_steps = Int(self.arenas.scopes.count()) + 1
        var has_excl = self.arenas.scopes.has_excluded_ancestor_decls()
        var skip_decls = Set[DeclId]()
        var deferred_type_aliases = List[DeclId]()
        while cur.is_valid() and steps < max_steps:
            if has_excl:
                self.arenas.scopes.collect_excluded_decls(cur, skip_decls)
            self._expand_scope_wildcards(diag, cur, use_site)
            var hits = self.arenas.scopes.lookup_local(cur, name_sym)
            var is_type_sc = self.arenas.scopes.is_nominal_type_scope(cur)
            var has_active_var = False
            if len(self.active_decls.frames) > 0:
                for hi in range(len(hits)):
                    var hv = hits[hi]
                    if (
                        self.arenas.decls.is_valid_id(hv)
                        and self.arenas.decls.get_entry(hv).kind
                        == DeclKind.var_decl
                        and self.active_decls.contains(hv)
                    ):
                        has_active_var = True
                        break
            if len(skip_decls) == 0 and not is_type_sc and not has_active_var:
                if len(hits) > 0:
                    return hits^
            else:
                var filtered = List[DeclId]()
                for i in range(len(hits)):
                    var h = hits[i]
                    if len(skip_decls) > 0 and h in skip_decls:
                        continue
                    if (
                        has_active_var
                        and self.arenas.decls.is_valid_id(h)
                        and self.arenas.decls.get_entry(h).kind
                        == DeclKind.var_decl
                        and self.active_decls.contains(h)
                    ):
                        continue
                    if is_type_sc and self.arenas.decls.is_valid_id(h):
                        var hk = self.arenas.decls.get_entry(h).kind
                        if (
                            hk == DeclKind.fn_decl
                            or hk == DeclKind.field_decl
                            or hk == DeclKind.enum_case_decl
                        ):
                            continue
                        if hk == DeclKind.alias_decl:
                            if not self.active_decls.contains(h):
                                if len(deferred_type_aliases) == 0:
                                    deferred_type_aliases.append(h)
                            continue
                    filtered.append(h)
                if len(filtered) > 0:
                    return filtered^
            cur = self.arenas.scopes.lexical_parent_of(cur)
            steps += 1
        if len(deferred_type_aliases) > 0:
            var prelude_hits = self.lookup_prelude_symbol(diag, name_sym)
            if len(prelude_hits) > 0:
                return prelude_hits^
            return deferred_type_aliases^
        return List[DeclId]()

    def lookup_local_with_wildcards(
        mut self,
        mut diag: DiagnosticEngine,
        scope: ScopeId,
        name_sym: UInt32,
        use_site: FileSpan = FileSpan.INVALID,
    ) raises -> List[DeclId]:
        if not scope.is_valid():
            return List[DeclId]()
        self._expand_scope_wildcards(diag, scope, use_site)
        return self.arenas.scopes.lookup_local(scope, name_sym)

    def lookup_prelude_symbol(
        mut self, mut diag: DiagnosticEngine, name_sym: UInt32
    ) -> List[DeclId]:
        """Look up a symbol in auto-imported `std.prelude` when prebuilt packages are enabled.
        """
        if self.pg.disable_prebuilt_packages or name_sym == 0:
            return List[DeclId]()
        if not self._prelude_checked:
            self._prelude_checked = True
            try:
                if case .some(pd) = self.lookup_user_symbol_path(
                    diag, "std", ["prelude"]
                ):
                    var pmod = self.pg.decl_to_module.find(pd).or_else(
                        ModuleId.INVALID
                    )
                    if pmod.is_valid():
                        var pscope = self.resolve_init_module(diag, pmod)
                        if pscope.is_valid():
                            self._expand_scope_wildcards(diag, pscope)
                            self._prelude_scope = pscope
                            self.arenas.std_symbols.mounted = True
                            self.arenas.std_symbols.populate_from_scope(
                                pscope,
                                self.arenas.scopes,
                                self.arenas.decls,
                                self.arenas.interner,
                                self.arenas.types,
                                self.arenas.param_exprs,
                            )
            except err:
                _ = err
        if self._prelude_scope.is_valid():
            return self.arenas.scopes.lookup_local(
                self._prelude_scope, name_sym
            )
        return List[DeclId]()

    # ------------------------------------------------------------------
    # Dual Lookup: User Symbol Path & MLIR Mangled Cross-Boundary Lookup
    # ------------------------------------------------------------------

    def lookup_user_symbol_path(
        mut self,
        mut diag: DiagnosticEngine,
        pkg_name: String,
        sub_path: List[String],
    ) raises -> Optional[DeclId]:
        """Resolve a user-facing dotted path (e.g. 'std', ['os', 'listdir']) via PackageProvider + DeclMaterializer.
        """
        var pkg_sym = self.arenas.interner.intern(pkg_name)
        var root_parts: List[UInt32] = [pkg_sym]
        var empty_roots = List[UInt32]()
        var spec_res = PackageProvider.try_resolve_module_spec(
            self.pg,
            self.arenas,
            diag,
            self.files,
            ImmSpan(root_parts),
            0,
            ImmSpan(empty_roots),
            FileSpan.INVALID,
            False,
        )
        if not spec_res[0]:
            return None
        var spec = spec_res[0].value().copy()
        var ns_parts = self.pg.syms_snapshot(spec.namespace_path)
        var handle = PackageProvider.load_package(
            self.pg,
            self.mojoc,
            self.arenas,
            diag,
            self.files,
            spec,
            ImmSpan(ns_parts),
            FileSpan.INVALID,
            self.pg.top_level_module,
        )
        if handle.module_id in self.pg.is_erroneous_module:
            return None

        if len(sub_path) == 0:
            return handle.root_decl

        var cur_mod = handle.module_id
        var cur_decl = DeclId.INVALID
        for si in range(len(sub_path)):
            var seg_sym = self.arenas.interner.intern(sub_path[si])
            if not cur_decl.is_valid():
                # Try __init__ / module scope first if at leaf OR if exported there;
                # otherwise try nested submodule
                var is_last = si == len(sub_path) - 1
                var scope = self.resolve_init_module(diag, cur_mod)
                var found_decl = DeclId.INVALID
                var next_mod = ModuleId.INVALID
                if scope.is_valid():
                    var res = self.import_decl_from_module(
                        diag,
                        cur_mod,
                        seg_sym,
                        DeclId.INVALID,
                        FileSpan.INVALID,
                        emit_errors=False,
                    )
                    found_decl = res[0]
                    next_mod = res[1]
                if found_decl.is_valid():
                    _ = self.resolve_decl_signature(diag, found_decl)
                    cur_decl = found_decl
                elif next_mod.is_valid():
                    cur_mod = next_mod
                    if is_last:
                        cur_decl = self.pg.get_handle(next_mod).root_decl
                else:
                    var sub_m = self.try_import_sub_module(
                        diag, cur_mod, seg_sym
                    )
                    if sub_m.is_valid():
                        cur_mod = sub_m
                        if is_last:
                            cur_decl = self.pg.get_handle(sub_m).root_decl
                    else:
                        return None
            else:
                _ = self.materialize_decl_body(diag, cur_decl)
                var mscope = ScopeId.INVALID
                if self.arenas.decls.has_signature(cur_decl):
                    mscope = self.arenas.decls.get_signature(
                        cur_decl
                    ).members_scope
                if not mscope.is_valid():
                    return None
                var hits = self.lookup_in_scope_with_wildcards(
                    diag, mscope, seg_sym
                )
                if len(hits) == 0:
                    return None
                cur_decl = hits[0]
                _ = self.resolve_decl_signature(diag, cur_decl)

        if cur_decl.is_valid():
            _ = self.resolve_decl_signature(diag, cur_decl)
            return cur_decl
        return None

    def ensure_referenced_from_bytecode(
        mut self, mut diag: DiagnosticEngine, container_decl: DeclId
    ) raises:
        """Cross-boundary .mojoc -> .mojo_source MLIR symbol index population (02 §3.3).
        """
        if not container_decl.is_valid():
            return
        if container_decl in self.referenced_from_bytecode:
            return
        var entry = self.arenas.decls.get_entry(container_decl).copy()
        if entry.source_kind != DeclOriginSource.mojo_source:
            return
        self.referenced_from_bytecode[container_decl] = True
        var body = self.materialize_decl_body(diag, container_decl)
        var ch_view = self.arenas.decls.decl_ids_view(body.child_decls)
        var ch_list = List[DeclId](capacity=len(ch_view))
        for i in range(len(ch_view)):
            ch_list.append(ch_view[i])
        for i in range(len(ch_list)):
            var cd = ch_list[i]
            _ = self.resolve_decl_signature(diag, cd)
            var ce = self.arenas.decls.get_entry(cd).copy()
            if ce.name_sym != 0:
                self.source_ml_sym_table[(container_decl, ce.name_sym)] = cd
                self.mojoc.container_ml_sym_table[
                    (container_decl, ce.name_sym)
                ] = cd
        if entry.kind == DeclKind.package_decl:
            var pkg_mod = self.pg.decl_to_module.find(container_decl).or_else(
                entry.owner_module
            )
            if self.pg.has_module(pkg_mod):
                if pkg_mod in self.pg.init_decl_of_package:
                    var init_d = self.pg.init_decl_of_package[pkg_mod]
                    _ = self.resolve_decl_signature(diag, init_d)
                    var init_sym = StringInterner.SYM_INIT
                    self.source_ml_sym_table[
                        (container_decl, init_sym)
                    ] = init_d
                    self.mojoc.container_ml_sym_table[
                        (container_decl, init_sym)
                    ] = init_d
                var nested = self.pg.nested_modules_snapshot(pkg_mod)
                for ni in range(len(nested)):
                    var cm = nested[ni]
                    var ch = self.pg.get_handle(cm)
                    if (
                        not ch.root_decl.is_valid()
                        and not ch.alias_of.is_valid()
                    ):
                        ch = PackageProvider.ensure_source_child_loaded(
                            self.pg,
                            self.mojoc,
                            self.arenas,
                            diag,
                            self.files,
                            cm,
                        )
                    if ch.root_decl.is_valid():
                        _ = self.resolve_decl_signature(diag, ch.root_decl)
                        var cname_sym = ch.spec.package_name_sym
                        if cname_sym != 0:
                            self.source_ml_sym_table[
                                (container_decl, cname_sym)
                            ] = ch.root_decl
                            self.mojoc.container_ml_sym_table[
                                (container_decl, cname_sym)
                            ] = ch.root_decl
            if entry.name_sym != 0:
                self.mojoc.package_by_root_sym[entry.name_sym] = container_decl

    def lookup_ml_symbol(
        mut self,
        mut diag: DiagnosticEngine,
        container: DeclId,
        mlir_sym_name_sym: UInt32,
    ) raises -> Optional[DeclId]:
        """Dual MLIR mangled symbol lookup across .mojoc and .mojo_source containers.
        """
        if case .some(d) = self.mojoc.lookup_ml_symbol(
            container, mlir_sym_name_sym
        ):
            return d
        if container.is_valid():
            var ce = self.arenas.decls.get_entry(container).copy()
            if ce.source_kind == DeclOriginSource.mojo_source:
                self.ensure_referenced_from_bytecode(diag, container)
                if case .some(d) = self.source_ml_sym_table.find(
                    (container, mlir_sym_name_sym)
                ):
                    return d
        return None

    # ------------------------------------------------------------------
    # .mojo_source Signature & Body Materialization
    # ------------------------------------------------------------------

    def _resolve_mojo_source_import_signature(
        mut self, mut diag: DiagnosticEngine, decl: DeclId, entry: DeclEntry
    ) raises:
        var meta_opt = self.import_meta.find(decl)
        if not meta_opt:
            var tid = self.arenas.types.intern(
                TypeKind.module_type(entry.owner_module)
            )
            _set_simple_decl_sig(self.arenas, decl, tid, ScopeId.INVALID, True)
            return
        var meta = meta_opt.value().copy()

        var target_mod = self._resolve_import_target_module(
            diag,
            meta.enclosing_module,
            meta.relative_dots,
            meta.module_path,
            meta.span,
            emit_errors=True,
        )
        if not target_mod.is_valid():
            var did = DiagId(
                UInt32(diag.total_count() - 1)
            ) if diag.total_count() > 0 else diag.emit(
                "import-not-found", meta.span, "failed to resolve import"
            )
            _ = self._poison_decl_signature(decl, did)
            return

        PackageProvider.record_module_import_dep_edges(
            self.pg, meta.span.file, target_mod
        )

        if not meta.is_from:
            # `import a.b.c [as alias]` -> bound name is `a` (root) unless aliased
            self.import_target_leaf_module[decl] = target_mod
            var bind_mod = record_imported_submodule_chain_impl(
                self.arenas,
                diag,
                self.mojoc,
                self.pg,
                self.files,
                self.imported_submodules,
                entry.scope,
                meta,
                target_mod,
            )
            self.import_resolved_module[decl] = bind_mod
            self.import_module_extensions(target_mod, entry.scope)
            if bind_mod != target_mod:
                self.import_module_extensions(bind_mod, entry.scope)
            var init_scope = self.resolve_init_module(diag, bind_mod, meta.span)
            var mod_tid = self.arenas.types.intern(
                TypeKind.module_type(bind_mod)
            )
            _set_simple_decl_sig(self.arenas, decl, mod_tid, init_scope, True)
            return

        # `from pkg import orig_name [as alias]`
        var sym_res = self.import_decl_from_module(
            diag,
            target_mod,
            meta.orig_name_sym,
            entry.parent_decl,
            meta.span,
            emit_errors=True,
        )
        var target_decl = sym_res[0]
        var sub_mod = sym_res[1]
        if target_decl.is_valid():
            self.import_resolved_target[decl] = target_decl
            self.import_resolved_module[decl] = target_mod
            PackageProvider.record_module_import_dep_edges(
                self.pg, meta.span.file, target_mod, target_decl
            )
            self.import_module_extensions(target_mod, entry.scope)
            var tsig = self.resolve_decl_signature(diag, target_decl, meta.span)
            var te = self.arenas.decls.get_entry(target_decl).copy()
            if (
                te.kind == DeclKind.fn_decl
                and te.source_kind == DeclOriginSource.mojo_source
                and te.scope.is_valid()
                and te.name_sym != 0
            ):
                var sib_fns = self.arenas.scopes.lookup_local(
                    te.scope, te.name_sym
                )
                for sfi in range(len(sib_fns)):
                    var sfd = sib_fns[sfi]
                    if (
                        sfd != target_decl
                        and self.arenas.decls.is_valid_id(sfd)
                        and self.arenas.decls.get_entry(sfd).kind
                        == DeclKind.fn_decl
                        and not self.arenas.decls.has_signature(sfd)
                        and not self.active_decls.contains(sfd)
                    ):
                        _ = self.resolve_decl_signature(diag, sfd, meta.span)
            if te.is_erroneous:
                _ = self._poison_decl_signature(decl, te.primary_diag)
                return
            var tid = tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.intern(
                TypeKind.module_type(target_mod)
            )
            _ = self.arenas.decls.set_signature(
                decl,
                DeclSignature(
                    decl,
                    tid,
                    tsig.param_decls,
                    tsig.where_constraints,
                    tsig.conformances,
                    tsig.members_scope,
                    True,
                    tsig.type_convention,
                    tsig.linear_error_msg_sym,
                    tsig.allow_legacy_any_origin_fields,
                ),
            )
            return

        if sub_mod.is_valid():
            self.import_resolved_module[decl] = sub_mod
            PackageProvider.record_module_import_dep_edges(
                self.pg, meta.span.file, sub_mod
            )
            self.import_module_extensions(sub_mod, entry.scope)
            var sub_scope = self.resolve_init_module(diag, sub_mod, meta.span)
            var sub_tid = self.arenas.types.intern(
                TypeKind.module_type(sub_mod)
            )
            _set_simple_decl_sig(self.arenas, decl, sub_tid, sub_scope, True)
            return

        var did = DiagId(
            UInt32(diag.total_count() - 1)
        ) if diag.total_count() > 0 else diag.emit(
            "import-not-found", meta.span, "symbol not found"
        )
        _ = self._poison_decl_signature(decl, did)

    def _unwrap_meta_type_id(self, tid: TypeId) -> TypeId:
        return _unwrap_meta_type_id_fn(self.arenas, tid)

    def _map_ast_param_passing_kind(
        self, p: AstPassingKind, param_tid: TypeId
    ) -> PassingKind:
        return _map_ast_param_passing_kind_fn(
            self.arenas, self.param_scope_stack, p, param_tid
        )

    def _extract_mojoc_alias_type_val(
        mut self,
        mut diag: DiagnosticEngine,
        target_d: DeclId,
        tsig_tid: TypeId,
        eff_site: FileSpan,
    ) raises -> Optional[TypeId]:
        """Resolves a non-parameterized `.mojoc` `alias_decl` (e.g. `Never = __mlir_type.!kgen.never`)
        whose signature type is its meta-kind (`AnyType` / `trait_type`) to its body `type_val`.
        """
        if not self.arenas.decls.is_valid_id(
            target_d
        ) or self.active_decls.contains(target_d):
            return None
        var te = self.arenas.decls.get_entry(target_d).copy()
        if (
            te.kind != DeclKind.alias_decl
            or te.source_kind != DeclOriginSource.mojoc_bytecode
        ):
            return None
        if _mojoc_alias_sig_blocks_type_val(self.arenas, tsig_tid):
            return None
        if not self.arenas.decls.has_body(target_d):
            _ = self.materialize_decl_body(diag, target_d, eff_site)
        return _extract_mojoc_alias_body_type_val(self.arenas, target_d)

    def _normalize_never_error_type(
        mut self, tid: TypeId, err_expr: ExprId, ast_idx: UInt32
    ) -> TypeId:
        return _normalize_never_error_type_fn(
            self.arenas,
            self.files,
            self.import_resolved_target,
            tid,
            err_expr,
            ast_idx,
        )

    def _resolve_type_sym_for_cycles_and_type(
        mut self,
        mut diag: DiagnosticEngine,
        sym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var hits = self.lookup_in_scope_with_wildcards(
            diag, scope, sym, eff_site
        )
        if len(hits) == 0:
            hits = self.lookup_prelude_symbol(diag, sym)
        if len(hits) == 0:
            return (None, None)
        var target_d = hits[0]
        var tsig = self.resolve_decl_signature(diag, target_d, eff_site)
        var te = self.arenas.decls.get_entry(target_d).copy()
        if te.is_erroneous:
            return (None, te.primary_diag)
        for _ in range(8):
            if te.kind != DeclKind.import_decl:
                break
            if case .some(td) = self.import_resolved_target.get(target_d):
                target_d = td
                tsig = self.resolve_decl_signature(diag, target_d, eff_site)
                te = self.arenas.decls.get_entry(target_d).copy()
                if te.is_erroneous:
                    return (None, te.primary_diag)
            else:
                break
        if te.kind == DeclKind.param_decl:
            var ptid = (
                tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.type_type()
            )
            var pe = self._resolve_param_ref_expr(target_d, ptid)
            if case .param_index_ref(d, idx, _) = (
                self.arenas.param_exprs.nodes[Int(pe.raw)]
            ):
                return (
                    self.arenas.types.intern(TypeKind.param_index_type(d, idx)),
                    None,
                )
            return (
                self.arenas.types.intern(TypeKind.param_decl_type(target_d)),
                None,
            )
        if (
            te.kind == DeclKind.struct_decl
            or te.kind == DeclKind.enum_decl
            or te.kind == DeclKind.union_decl
        ):
            return (
                self.arenas.types.intern(
                    TypeKind.struct_type(target_d, SliceSpan.EMPTY)
                ),
                None,
            )
        if case .some(alias_tv) = self._extract_mojoc_alias_type_val(
            diag, target_d, tsig.type_id, eff_site
        ):
            return (alias_tv, None)
        if tsig.type_id.is_valid():
            return (self._unwrap_meta_type_id(tsig.type_id), None)
        return (None, None)

    def _active_top_decl(self) -> DeclId:
        if self.active_struct_header_decl.is_valid():
            return self.active_struct_header_decl
        if len(self.active_decls.frames) > 0:
            return self.active_decls.frames[
                len(self.active_decls.frames) - 1
            ].decl
        return DeclId.INVALID

    def _active_top_decl_in_scope(self, scope: ScopeId) -> DeclId:
        var top = self._active_top_decl()
        if top.is_valid():
            return top
        var cur_sc = scope
        for _ in range(16):
            if not cur_sc.is_valid():
                break
            var owner_d = self.arenas.scopes.owner_decl_of(cur_sc)
            if self.arenas.decls.is_valid_id(owner_d):
                return owner_d
            cur_sc = self.arenas.scopes.lexical_parent_of(cur_sc)
        return DeclId.INVALID

    def _check_forward_param_list_refs(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        params: List[AstParamSpec],
        scope: ScopeId,
    ) raises -> Optional[DiagId]:
        var hits = find_forward_param_refs_in_param_list(
            self.files.asts[Int(ast_idx)], params
        )
        for hi in range(len(hits)):
            var sym = hits[hi][0]
            var sp = hits[hi][1]
            var cur_h = self.lookup_in_scope_with_wildcards(
                diag, scope, sym, sp
            )
            if len(cur_h) == 0:
                cur_h = self.lookup_prelude_symbol(diag, sym)
            if len(cur_h) == 0:
                var pname = String(self.arenas.interner.resolve_ref(sym))
                return diag.emit(
                    "undeclared-param",
                    sp,
                    String(
                        "use of parameter '", pname, "' before its declaration"
                    ),
                )
        return None

    def _resolve_expr_for_cycles_and_type(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
        require_concrete: Bool = False,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        """Walk AST type/comptime expr to trigger ActiveDeclStack cycles and resolve simple types.
        """
        if not expr_id.is_valid():
            return (None, None)
        if self.bridge_expr_depth >= 192:
            var nsp = self.files.asts[Int(ast_idx)].get_expr(expr_id).span
            var eff = nsp if nsp.file.is_valid() else use_site
            var d = diag.emit(
                "E-BRIDGE-NESTING-LIMIT",
                eff,
                "maximum type or comptime expression nesting depth exceeded",
            )
            return (None, d)
        self.bridge_expr_depth += 1
        try:
            var res = self._resolve_expr_for_cycles_and_type_impl(
                diag,
                file_id,
                ast_idx,
                expr_id,
                scope,
                use_site,
                require_concrete=require_concrete,
            )
            self.bridge_expr_depth -= 1
            return res
        except e:
            self.bridge_expr_depth -= 1
            raise e^

    @inline(.never)
    def _resolve_type_ident_or_lit(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
        require_concrete: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var node = self.files.asts[Int(ast_idx)].get_expr(expr_id)
        match node.kind:
            case .paren(inner):
                return self._resolve_expr_for_cycles_and_type(
                    diag,
                    file_id,
                    ast_idx,
                    inner,
                    scope,
                    eff_site,
                    require_concrete=require_concrete,
                )
            case .none_lit():
                return (self.arenas.types.none_type(), None)
            case .int_lit(_, _, _):
                return (
                    self.arenas.types.intern(TypeKind.pop_int_literal_type()),
                    None,
                )
            case .float_lit(_):
                var ftid = self.arenas.types.intern(
                    TypeKind.pop_float_literal_type()
                )
                self.arenas.param_exprs.mark_float_literal_type(ftid)
                return (ftid, None)
            case .string_lit(_, _):
                return (self.arenas.types.string_type(), None)
            case .self_type_lit():
                var hits = self.lookup_in_scope_with_wildcards(
                    diag, scope, StringInterner.SYM_SELF_TYPE, eff_site
                )
                if len(hits) == 0:
                    return (None, None)
                var target_d = hits[0]
                var tsig = self.resolve_decl_signature(diag, target_d, eff_site)
                var te = self.arenas.decls.get_entry(target_d).copy()
                if te.is_erroneous:
                    return (None, te.primary_diag)
                if tsig.type_id.is_valid():
                    return (self._unwrap_meta_type_id(tsig.type_id), None)
                return (None, None)
            case .decl_ref(sym, _):
                var hits = self.lookup_in_scope_with_wildcards(
                    diag, scope, sym, eff_site
                )
                if len(hits) == 0:
                    hits = self.lookup_prelude_symbol(diag, sym)
                if len(hits) == 0:
                    return (None, None)
                var target_d = hits[0]
                var tsig = self.resolve_decl_signature(diag, target_d, eff_site)
                var te = self.arenas.decls.get_entry(target_d).copy()
                if te.is_erroneous:
                    return (None, te.primary_diag)
                for _ in range(8):
                    if te.kind != DeclKind.import_decl:
                        break
                    if case .some(td) = self.import_resolved_target.get(
                        target_d
                    ):
                        target_d = td
                        tsig = self.resolve_decl_signature(
                            diag, target_d, eff_site
                        )
                        te = self.arenas.decls.get_entry(target_d).copy()
                        if te.is_erroneous:
                            return (None, te.primary_diag)
                    else:
                        break
                if te.kind == DeclKind.param_decl:
                    if case .some(unq_did) = check_unqualified_struct_param_ref(
                        self.arenas,
                        diag,
                        target_d,
                        self._active_top_decl_in_scope(scope),
                        eff_site,
                    ):
                        return (None, unq_did)
                    var ptid = (
                        tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.type_type()
                    )
                    var pe = self._resolve_param_ref_expr(target_d, ptid)
                    if case .param_index_ref(d, idx, _) = (
                        self.arenas.param_exprs.nodes[Int(pe.raw)]
                    ):
                        return (
                            self.arenas.types.intern(
                                TypeKind.param_index_type(d, idx)
                            ),
                            None,
                        )
                    return (
                        self.arenas.types.intern(
                            TypeKind.param_decl_type(target_d)
                        ),
                        None,
                    )
                if sym != StringInterner.SYM_SELF_TYPE and (
                    te.kind == DeclKind.struct_decl
                    or te.kind == DeclKind.enum_decl
                    or te.kind == DeclKind.union_decl
                ):
                    if require_concrete:
                        if case .some(
                            nc_did
                        ) = check_bare_generic_struct_concrete_in_arenas(
                            self.arenas, diag, target_d, sym, eff_site
                        ):
                            return (None, nc_did)
                    return (
                        self.arenas.types.intern(
                            TypeKind.struct_type(target_d, SliceSpan.EMPTY)
                        ),
                        None,
                    )
                if case .some(alias_tv) = self._extract_mojoc_alias_type_val(
                    diag, target_d, tsig.type_id, eff_site
                ):
                    return (alias_tv, None)
                if tsig.type_id.is_valid():
                    return (self._unwrap_meta_type_id(tsig.type_id), None)
                return (None, None)
            case _:
                return (None, None)

    @inline(.never)
    def _resolve_type_attr_self_param_alias(
        mut self,
        md: DeclId,
        me: DeclEntry,
    ) -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var p_has_params = not self.arenas.decls.get_param_specs(
            me.parent_decl
        ).is_empty()
        if not p_has_params and self.arenas.decls.has_signature(me.parent_decl):
            p_has_params = not self.arenas.decls.get_signature(
                me.parent_decl
            ).param_decls.is_empty()
        if p_has_params:
            if me.source_kind == DeclOriginSource.mojo_source:
                if case .some(cd_o_info) = (
                    _lookup_comptime_decl_ast(
                        self.files,
                        self.decl_ast_ref,
                        md,
                    )
                ):
                    var cd_o = cd_o_info[1]
                    if cd_o.params.is_empty() and cd_o.init_expr.is_valid():
                        var iu_o = self.files.asts[
                            Int(cd_o_info[0])
                        ].unwrap_parens(cd_o.init_expr)
                        if iu_o.is_valid():
                            var ik_o = (
                                self.files.asts[Int(cd_o_info[0])]
                                .get_expr(iu_o)
                                .kind
                            )
                            var t_psym_o = UInt32(0)
                            if case .decl_ref(ds_o, _) = ik_o:
                                t_psym_o = ds_o
                            elif case .attr_ref(ab_o, ms_o, _) = ik_o:
                                var abu_o = self.files.asts[
                                    Int(cd_o_info[0])
                                ].unwrap_parens(ab_o)
                                if abu_o.is_valid():
                                    var abk_o = (
                                        self.files.asts[Int(cd_o_info[0])]
                                        .get_expr(abu_o)
                                        .kind
                                    )
                                    match abk_o:
                                        case .self_type_lit():
                                            t_psym_o = ms_o
                                        case .decl_ref(abs_o, _):
                                            if (
                                                abs_o
                                                == StringInterner.SYM_SELF_TYPE
                                            ):
                                                t_psym_o = ms_o
                                        case _:
                                            pass
                            if (
                                t_psym_o != 0
                                and self.arenas.decls.has_signature(
                                    me.parent_decl
                                )
                            ):
                                var pds_own_o = self.arenas.decls.decl_ids_view(
                                    self.arenas.decls.get_signature(
                                        me.parent_decl
                                    ).param_decls
                                )
                                var found_pdo = DeclId.INVALID
                                for pio in range(len(pds_own_o)):
                                    var pdo_c = pds_own_o[pio]
                                    if (
                                        self.arenas.decls.is_valid_id(pdo_c)
                                        and self.arenas.decls.get_entry(
                                            pdo_c
                                        ).name_sym
                                        == t_psym_o
                                    ):
                                        found_pdo = pdo_c
                                        break
                                if self.arenas.decls.is_valid_id(
                                    found_pdo
                                ) and self.arenas.decls.has_signature(
                                    found_pdo
                                ):
                                    var pdo_t = (
                                        self.arenas.types.resolve_canonical(
                                            self.arenas.decls.get_signature(
                                                found_pdo
                                            ).type_id
                                        )
                                    )
                                    var pdo_is_ty = False
                                    if pdo_t.is_valid() and Int(
                                        pdo_t.raw
                                    ) < Int(self.arenas.types.count()):
                                        match self.arenas.types.get(pdo_t).kind:
                                            case (
                                                .type_type()
                                                | .trait_type(_)
                                                | .trait_intersection(_)
                                                | .some_trait(_)
                                                | .meta_type(_)
                                            ):
                                                pdo_is_ty = True
                                            case _:
                                                pass
                                    if pdo_is_ty:
                                        return (
                                            self.arenas.types.intern(
                                                TypeKind.param_decl_type(
                                                    found_pdo
                                                )
                                            ),
                                            None,
                                        )
            var self_st_t = self.arenas.types.intern(
                TypeKind.struct_type(me.parent_decl, SliceSpan.EMPTY)
            )
            return (
                self.arenas.types.intern(
                    TypeKind.type_projection(
                        self_st_t,
                        md,
                        ParamExprId.INVALID,
                    )
                ),
                None,
            )
        return (None, None)

    @inline(.never)
    def _resolve_type_attr_self_base(
        mut self,
        mut diag: DiagnosticEngine,
        scope: ScopeId,
        msym: UInt32,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        handled = True
        var hits = self.arenas.scopes.lookup_enclosing_type_member(scope, msym)
        if len(hits) == 0:
            hits = self.arenas.scopes.lookup_lexical(scope, msym)
        if len(hits) == 0:
            hits = self.lookup_in_scope_with_wildcards(
                diag, scope, msym, eff_site
            )
        if len(hits) == 0:
            var enc_t_sc = scope
            var enc_td_h = DeclId.INVALID
            for _ in range(16):
                if not enc_t_sc.is_valid():
                    break
                var o_td = self.arenas.scopes.owner_decl_of(enc_t_sc)
                if (
                    self.arenas.decls.is_valid_id(o_td)
                    and self.arenas.decls.get_entry(o_td).kind
                    == DeclKind.trait_decl
                ):
                    enc_td_h = o_td
                    break
                enc_t_sc = self.arenas.scopes.lexical_parent_of(enc_t_sc)
            if enc_td_h.is_valid():
                var inh_td = _lookup_trait_hierarchy_member_alias(
                    self.arenas,
                    self.import_resolved_target,
                    [enc_td_h],
                    msym,
                )
                if inh_td.is_valid():
                    hits.append(inh_td)
        if len(hits) > 0:
            var md = hits[0]
            var msig = self.resolve_decl_signature(diag, md, eff_site)
            var me = self.arenas.decls.get_entry(md).copy()
            if me.is_erroneous:
                return (None, me.primary_diag)
            if me.kind == DeclKind.param_decl:
                var ptid = (
                    msig.type_id if msig.type_id.is_valid() else self.arenas.types.type_type()
                )
                var pe = self._resolve_param_ref_expr(md, ptid)
                return (
                    _param_ref_pe_to_type_id(self.arenas, md, pe),
                    None,
                )
            if (
                me.kind == DeclKind.alias_decl
                and self.arenas.decls.is_valid_id(me.parent_decl)
                and self.arenas.decls.get_entry(me.parent_decl).kind
                == DeclKind.trait_decl
            ):
                if case .some(proj_tid) = (
                    _try_build_self_trait_assoc_projection(
                        self.arenas,
                        self.files,
                        self.decl_ast_ref,
                        md,
                        me,
                        msig.type_id,
                    )
                ):
                    return (proj_tid, None)
            if (
                me.kind == DeclKind.alias_decl
                and self.arenas.decls.is_valid_id(me.parent_decl)
                and self.arenas.decls.get_entry(me.parent_decl).kind
                == DeclKind.struct_decl
                and msig.type_id.is_valid()
                and _is_trait_bound_type_id(self.arenas, msig.type_id)
            ):
                var pa_res = self._resolve_type_attr_self_param_alias(md, me)
                if pa_res[0]:
                    return pa_res
            if msig.type_id.is_valid():
                return (
                    self._unwrap_meta_type_id(msig.type_id),
                    None,
                )
        handled = False
        return (None, None)

    @inline(.never)
    def _resolve_type_attr_pre_base(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        cur_base: ExprId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        handled = True
        if cur_base.is_valid():
            var base_kind = (
                self.files.asts[Int(ast_idx)].get_expr(cur_base).kind
            )
            if case .decl_ref(bsym, _) = base_kind:
                if bsym == StringInterner.SYM_MLIR_TYPE:
                    var attr_str = String(
                        self.arenas.interner.resolve_ref(msym)
                    )
                    if case .some(mtid) = resolve_mlir_primitive_type(
                        attr_str,
                        self.arenas.types,
                        self.arenas.interner,
                    ):
                        return (mtid, None)
                    var did = diag.emit(
                        "invalid-mlir-type",
                        eff_site,
                        "invalid MLIR type: " + attr_str,
                    )
                    return (None, did)
            var is_self_base = False
            if case .self_type_lit() = base_kind:
                is_self_base = True
            elif case .decl_ref(bsym, _) = base_kind:
                if bsym == StringInterner.SYM_SELF_TYPE:
                    is_self_base = True
            if is_self_base:
                var sb_handled = False
                var sb_res = self._resolve_type_attr_self_base(
                    diag, scope, msym, eff_site, sb_handled
                )
                if sb_handled:
                    return sb_res
        if cur_base.is_valid():
            var vp_bk = self.files.asts[Int(ast_idx)].get_expr(cur_base).kind
            if case .decl_ref(vp_bsym, _) = vp_bk:
                if msym == StringInterner.SYM_TS:
                    var vp_sc_w = scope
                    for _ in range(16):
                        if not vp_sc_w.is_valid():
                            break
                        var vp_own = self.arenas.scopes.owner_decl_of(vp_sc_w)
                        if (
                            self.arenas.decls.is_valid_id(vp_own)
                            and self.arenas.decls.get_entry(vp_own).kind
                            == DeclKind.fn_decl
                        ):
                            if case .some(vp_fad) = (
                                self.fn_arg_decls.find((vp_own, vp_bsym))
                            ):
                                if self.arenas.decls.is_valid_id(
                                    vp_fad
                                ) and self.arenas.decls.has_signature(vp_fad):
                                    var vp_ft = (
                                        self.arenas.types.resolve_canonical(
                                            self.arenas.decls.get_signature(
                                                vp_fad
                                            ).type_id
                                        )
                                    )
                                    if vp_ft.is_valid() and Int(
                                        vp_ft.raw
                                    ) < Int(self.arenas.types.count()):
                                        if case .ref_type(
                                            vp_rin, _, _
                                        ) = self.arenas.types.get(vp_ft).kind:
                                            vp_ft = self.arenas.types.resolve_canonical(
                                                vp_rin
                                            )
                                    if vp_ft.is_valid() and Int(
                                        vp_ft.raw
                                    ) < Int(self.arenas.types.count()):
                                        var vp_pd_hit = DeclId.INVALID
                                        match self.arenas.types.get(vp_ft).kind:
                                            case .param_decl_type(vp_p0):
                                                vp_pd_hit = vp_p0
                                            case .param_index_type(0, vp_pi0):
                                                if self.arenas.decls.has_signature(
                                                    vp_own
                                                ):
                                                    var own_pds = self.arenas.decls.decl_ids_view(
                                                        self.arenas.decls.get_signature(
                                                            vp_own
                                                        ).param_decls
                                                    )
                                                    if Int(vp_pi0) < len(
                                                        own_pds
                                                    ):
                                                        vp_pd_hit = own_pds[
                                                            Int(vp_pi0)
                                                        ]
                                            case _:
                                                pass
                                        if (
                                            self.arenas.decls.is_valid_id(
                                                vp_pd_hit
                                            )
                                            and vp_pd_hit
                                            in self.variadic_param_decls
                                        ):
                                            return (
                                                self.arenas.types.intern(
                                                    TypeKind.param_decl_type(
                                                        vp_pd_hit
                                                    )
                                                ),
                                                None,
                                            )
                                break
                        vp_sc_w = self.arenas.scopes.lexical_parent_of(vp_sc_w)
        handled = False
        return (None, None)

    @inline(.never)
    def _resolve_type_attr_struct_member(
        mut self,
        mut diag: DiagnosticEngine,
        base_tid: TypeId,
        bd: DeclId,
        pspan: SliceSpan,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        handled = True
        var bsig = self.resolve_decl_signature(diag, bd, eff_site)
        var be = self.arenas.decls.get_entry(bd).copy()
        if be.is_erroneous:
            return (None, be.primary_diag)
        if bsig.members_scope.is_valid():
            var mhits = self.lookup_local_with_wildcards(
                diag, bsig.members_scope, msym, eff_site
            )
            if (
                len(mhits) == 0
                and not self.active_decls.contains(bd)
                and _decl_needs_body_for_attr_lookup(self.arenas, bd)
            ):
                _ = self.materialize_decl_body(diag, bd, eff_site)
                mhits = self.lookup_local_with_wildcards(
                    diag, bsig.members_scope, msym, eff_site
                )
            if len(mhits) > 0:
                var md = mhits[0]
                var msig = self.resolve_decl_signature(diag, md, eff_site)
                var me = self.arenas.decls.get_entry(md).copy()
                if me.is_erroneous:
                    return (None, me.primary_diag)
                if not pspan.is_empty():
                    if me.kind == DeclKind.param_decl:
                        var md_is_var_ty = md in self.variadic_param_decls
                        var md_var_trait = TypeId.INVALID
                        if not md_is_var_ty and msig.type_id.is_valid():
                            var msc_vt = self.arenas.types.resolve_canonical(
                                msig.type_id
                            )
                            if msc_vt.is_valid() and Int(msc_vt.raw) < Int(
                                self.arenas.types.count()
                            ):
                                if case .param_list_type(
                                    plt_tr
                                ) = self.arenas.types.get(msc_vt).kind:
                                    md_is_var_ty = True
                                    md_var_trait = plt_tr
                        if md_is_var_ty:
                            if (
                                not md_var_trait.is_valid()
                                and msig.type_id.is_valid()
                            ):
                                var msc_vt2 = self._unwrap_meta_type_id(
                                    msig.type_id
                                )
                                if msc_vt2.is_valid() and Int(
                                    msc_vt2.raw
                                ) < Int(self.arenas.types.count()):
                                    match self.arenas.types.get(msc_vt2).kind:
                                        case .param_list_type(plt_tr2):
                                            md_var_trait = plt_tr2
                                        case (
                                            .trait_type(_)
                                            | .trait_intersection(_)
                                        ):
                                            md_var_trait = msc_vt2
                                        case _:
                                            pass
                            if not md_var_trait.is_valid():
                                md_var_trait = self.arenas.types.type_type()
                            var tl_sym = self.arenas.interner.intern(
                                StdSymbols.canonical_name(
                                    StdSymbolKind.type_list
                                )
                            )
                            var tl_hits = self.lookup_prelude_symbol(
                                diag, tl_sym
                            )
                            if len(tl_hits) == 0:
                                tl_hits = self.lookup_in_scope_with_wildcards(
                                    diag,
                                    scope,
                                    tl_sym,
                                    eff_site,
                                )
                            var tl_decl = DeclId.INVALID
                            for tli in range(len(tl_hits)):
                                var tl_cand = self._unwrap_import_resolving(
                                    diag, tl_hits[tli], eff_site
                                )
                                if (
                                    self.arenas.decls.is_valid_id(tl_cand)
                                    and self.is_std_package_decl(tl_cand)
                                    and self.arenas.decls.get_entry(
                                        tl_cand
                                    ).kind
                                    == DeclKind.struct_decl
                                ):
                                    tl_decl = tl_cand
                                    break
                            if tl_decl.is_valid():
                                var p_els_v = (
                                    self.arenas.types.param_slice_view(pspan)
                                )
                                var vp_list = List[ParamExprId](
                                    capacity=len(p_els_v)
                                )
                                for vpi in range(len(p_els_v)):
                                    vp_list.append(p_els_v[vpi])
                                var vp_span = self.arenas.param_exprs.push_args(
                                    ImmSpan(vp_list)
                                )
                                var vp_pe = self.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.param_list_val(
                                            md_var_trait,
                                            vp_span,
                                        )
                                    )
                                )
                                var tl_args: List[ParamExprId] = [
                                    self.arenas.param_exprs.make_type(
                                        md_var_trait
                                    ),
                                    vp_pe,
                                ]
                                var tl_tid = self.arenas.types.intern(
                                    TypeKind.struct_type(
                                        tl_decl,
                                        self.arenas.types.intern_param_slice(
                                            ImmSpan(tl_args)
                                        ),
                                    )
                                )
                                return (tl_tid, None)
                        if not md_is_var_ty:
                            var p_hit_t = _lookup_struct_param_pe_by_decl(
                                self.arenas,
                                bsig.param_decls,
                                pspan,
                                md,
                                bd,
                            )
                            if p_hit_t.is_valid() and Int(p_hit_t.raw) < len(
                                self.arenas.param_exprs.nodes
                            ):
                                var p_tid_h = TypeId.INVALID
                                match self.arenas.param_exprs.nodes[
                                    Int(p_hit_t.raw)
                                ]:
                                    case (
                                        .value(.type_val(ptv_h))
                                        | .value(.singleton_val(ptv_h))
                                        | .type_param(ptv_h, _)
                                    ):
                                        p_tid_h = ptv_h
                                    case .param_decl_ref(pd_h, _):
                                        p_tid_h = self.arenas.types.intern(
                                            TypeKind.param_decl_type(pd_h)
                                        )
                                    case _:
                                        pass
                                if (
                                    p_tid_h.is_valid()
                                    and p_tid_h != self.arenas.types.type_type()
                                ):
                                    return (p_tid_h, None)
                    return (
                        self.arenas.types.intern(
                            TypeKind.type_projection(
                                base_tid,
                                md,
                                ParamExprId.INVALID,
                            )
                        ),
                        None,
                    )
                if msig.type_id.is_valid():
                    return (
                        self._unwrap_meta_type_id(msig.type_id),
                        None,
                    )
        handled = False
        return (None, None)

    @inline(.never)
    def _resolve_type_attr_resolved_base(
        mut self,
        mut diag: DiagnosticEngine,
        raw_base_tid: TypeId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        handled = True
        var base_tid = self.arenas.types.resolve_canonical(raw_base_tid)
        if not base_tid.is_valid() or Int(base_tid.raw) >= Int(
            self.arenas.types.count()
        ):
            return (None, None)
        var base_tkind = self.arenas.types.get(base_tid).kind
        if case .param_decl_type(bpd_vp) = base_tkind:
            if bpd_vp in self.variadic_param_decls:
                if msym == StringInterner.SYM_TS:
                    return (base_tid, None)
        elif case .param_index_type(bd_vp, bi_vp) = base_tkind:
            var stk_vp = len(self.param_scope_stack) - 1 - Int(bd_vp)
            if stk_vp >= 0 and stk_vp < len(self.param_scope_stack):
                if Int(bi_vp) < len(self.param_scope_stack[stk_vp].param_decls):
                    var bpd_vp2 = self.param_scope_stack[stk_vp].param_decls[
                        Int(bi_vp)
                    ]
                    if bpd_vp2 in self.variadic_param_decls:
                        if msym == StringInterner.SYM_TS:
                            return (
                                self.arenas.types.intern(
                                    TypeKind.param_decl_type(bpd_vp2)
                                ),
                                None,
                            )
        if case .struct_type(bd, pspan) = base_tkind:
            var sm_handled = False
            var sm_res = self._resolve_type_attr_struct_member(
                diag, base_tid, bd, pspan, msym, scope, eff_site, sm_handled
            )
            if sm_handled:
                return sm_res
        else:
            var pb_tds = _extract_param_bound_trait_decls(
                self.arenas,
                self.import_resolved_target,
                self.param_scope_stack,
                base_tkind,
            )
            if len(pb_tds) > 0:
                var t_md = _lookup_trait_hierarchy_member_alias(
                    self.arenas,
                    self.import_resolved_target,
                    pb_tds,
                    msym,
                )
                if not t_md.is_valid():
                    for ti in range(len(pb_tds)):
                        var tdi = pb_tds[ti]
                        if not self.active_decls.contains(
                            tdi
                        ) and not self.arenas.decls.has_body(tdi):
                            _ = self.materialize_decl_body(diag, tdi, eff_site)
                    t_md = _lookup_trait_hierarchy_member_alias(
                        self.arenas,
                        self.import_resolved_target,
                        pb_tds,
                        msym,
                    )
                var base_is_some_tr = False
                if case .some_trait(_) = base_tkind:
                    base_is_some_tr = True
                var md_is_type_assoc = False
                if t_md.is_valid():
                    if not self.arenas.decls.has_signature(
                        t_md
                    ) and not self.active_decls.contains(t_md):
                        _ = self.resolve_decl_signature(diag, t_md, eff_site)
                    if self.arenas.decls.has_signature(t_md):
                        var t_msig_tid = self.arenas.decls.get_signature(
                            t_md
                        ).type_id
                        if t_msig_tid.is_valid() and (
                            _classify_alias_sig_for_pe(self.arenas, t_msig_tid)[
                                0
                            ]
                            or _is_trait_bound_type_id(self.arenas, t_msig_tid)
                        ):
                            md_is_type_assoc = True
                if t_md.is_valid() and (
                    base_is_some_tr
                    or md_is_type_assoc
                    or _trait_member_alias_has_own_params(
                        self.arenas,
                        self.files,
                        self.decl_ast_ref,
                        t_md,
                    )
                ):
                    return (
                        self.arenas.types.intern(
                            TypeKind.type_projection(
                                base_tid, t_md, ParamExprId.INVALID
                            )
                        ),
                        None,
                    )
        handled = False
        return (None, None)

    @inline(.never)
    def _resolve_type_attr_module_chain(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        cur_base: ExprId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        if cur_base.is_valid():
            var mod_chain = List[UInt32]()
            var walk_e = cur_base
            var chain_ok = False
            for _ in range(16):
                if not walk_e.is_valid():
                    break
                var wk = self.files.asts[Int(ast_idx)].get_expr(walk_e).kind
                if case .decl_ref(rsym, _) = wk:
                    mod_chain.append(rsym)
                    chain_ok = True
                    break
                elif case .attr_ref(prev_e, seg_sym, _) = wk:
                    mod_chain.append(seg_sym)
                    walk_e = self.files.asts[Int(ast_idx)].unwrap_parens(prev_e)
                else:
                    break
            if chain_ok and len(mod_chain) == 1:
                var bsym = mod_chain[0]
                var bhits = self.lookup_in_scope_with_wildcards(
                    diag, scope, bsym, eff_site
                )
                if len(bhits) > 0:
                    var bd = bhits[0]
                    var bsig = self.resolve_decl_signature(diag, bd, eff_site)
                    if bsig.members_scope.is_valid():
                        var mhits = self.lookup_local_with_wildcards(
                            diag, bsig.members_scope, msym, eff_site
                        )
                        if len(mhits) > 0:
                            var md = mhits[0]
                            var msig = self.resolve_decl_signature(
                                diag, md, eff_site
                            )
                            var me = self.arenas.decls.get_entry(md).copy()
                            if me.is_erroneous:
                                return (None, me.primary_diag)
                            if msig.type_id.is_valid():
                                return (
                                    self._unwrap_meta_type_id(msig.type_id),
                                    None,
                                )
            elif chain_ok and len(mod_chain) >= 2:
                # Multi-segment qualified module path (e.g. `std.traits.ImplicitlyCopyable`)
                var root_sym = mod_chain[len(mod_chain) - 1]
                var bhits = self.lookup_in_scope_with_wildcards(
                    diag, scope, root_sym, eff_site
                )
                if len(bhits) > 0:
                    var bd = bhits[0]
                    var bsig = self.resolve_decl_signature(diag, bd, eff_site)
                    var cur_mod = ModuleId.INVALID
                    if case .some(rm) = self.import_resolved_module.find(bd):
                        cur_mod = rm
                    elif bsig.type_id.is_valid() and Int(
                        bsig.type_id.raw
                    ) < Int(self.arenas.types.count()):
                        if case .module_type(mt_m) = (
                            self.arenas.types.get(bsig.type_id).kind
                        ):
                            cur_mod = mt_m
                    var seg_i = len(mod_chain) - 2
                    while seg_i >= 0 and cur_mod.is_valid():
                        var seg_sym = mod_chain[seg_i]
                        var next_mod = ModuleId.INVALID
                        var sc_w = scope
                        for _ in range(32):
                            if not sc_w.is_valid():
                                break
                            var skey = ImportedSubmodKey(sc_w, cur_mod, seg_sym)
                            if case .some(sm) = self.imported_submodules.find(
                                skey
                            ):
                                next_mod = sm
                                break
                            sc_w = self.arenas.scopes.lexical_parent_of(sc_w)
                        if not next_mod.is_valid():
                            try:
                                next_mod = self.try_import_sub_module(
                                    diag, cur_mod, seg_sym
                                )
                            except:
                                next_mod = ModuleId.INVALID
                        cur_mod = next_mod
                        seg_i -= 1
                    if cur_mod.is_valid():
                        var mod_sc = self.resolve_init_module(
                            diag, cur_mod, eff_site
                        )
                        if mod_sc.is_valid():
                            var mhits = self.lookup_local_with_wildcards(
                                diag, mod_sc, msym, eff_site
                            )
                            if len(mhits) > 0:
                                var md = mhits[0]
                                var msig = self.resolve_decl_signature(
                                    diag, md, eff_site
                                )
                                var me = self.arenas.decls.get_entry(md).copy()
                                if me.is_erroneous:
                                    return (None, me.primary_diag)
                                if msig.type_id.is_valid():
                                    return (
                                        self._unwrap_meta_type_id(msig.type_id),
                                        None,
                                    )
        return (None, None)

    @inline(.never)
    def _resolve_type_attr_ref(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var cur_base = self.files.asts[Int(ast_idx)].unwrap_parens(base)
        var pre_handled = False
        var pre_res = self._resolve_type_attr_pre_base(
            diag, ast_idx, cur_base, msym, scope, eff_site, pre_handled
        )
        if pre_handled:
            return pre_res
        var bres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, base, scope, eff_site
        )
        if bres[1]:
            return (None, bres[1])
        if bres[0]:
            var rb_handled = False
            var rb_res = self._resolve_type_attr_resolved_base(
                diag, bres[0].value(), msym, scope, eff_site, rb_handled
            )
            if rb_handled:
                return rb_res
        return self._resolve_type_attr_module_chain(
            diag, ast_idx, cur_base, msym, scope, eff_site
        )

    @inline(.never)
    def _resolve_type_sub_special_base(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        base: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        handled = True
        var bu_mlir = self.files.asts[Int(ast_idx)].unwrap_parens(base)
        if bu_mlir.is_valid():
            if case .decl_ref(bsym, _) = (
                self.files.asts[Int(ast_idx)].get_expr(bu_mlir).kind
            ):
                var bsym_sub = bsym
                if bsym_sub == StringInterner.SYM_MLIR_TYPE:
                    return self._resolve_mlir_type_subscript_in_type_pos(
                        diag,
                        file_id,
                        ast_idx,
                        expr_id,
                        args_span,
                        scope,
                        eff_site,
                    )
                elif (
                    bsym_sub == StringInterner.SYM_DOWNCAST
                    or bsym_sub == StringInterner.SYM_UPCAST
                ):
                    var sh_dc = self.lookup_in_scope_with_wildcards(
                        diag, scope, bsym_sub, eff_site
                    )
                    if len(sh_dc) == 0:
                        sh_dc = self.lookup_prelude_symbol(diag, bsym_sub)
                    if len(sh_dc) > 0:
                        var sd_dc = self._unwrap_import_resolving(
                            diag, sh_dc[0], eff_site
                        )
                        if (
                            self.arenas.decls.is_valid_id(sd_dc)
                            and self.is_std_package_decl(sd_dc)
                            and self.arenas.decls.get_entry(sd_dc).kind
                            == DeclKind.alias_decl
                        ):
                            var dc_args = _snapshot_ast_call_args_fn(
                                self.files.asts[Int(ast_idx)], args_span
                            )
                            if len(dc_args) >= 2:
                                var d_in_res = (
                                    self._resolve_expr_for_cycles_and_type(
                                        diag,
                                        file_id,
                                        ast_idx,
                                        dc_args[0].value,
                                        scope,
                                        dc_args[0].span,
                                    )
                                )
                                if d_in_res[1]:
                                    return (None, d_in_res[1])
                                if d_in_res[0]:
                                    var d_in_t = self._unwrap_meta_type_id(
                                        d_in_res[0].value()
                                    )
                                    if d_in_t.is_valid():
                                        return (d_in_t, None)
                elif (
                    StdSymbols.classify_sym(bsym_sub, self.arenas.interner)[0]
                    == StdSymbolKind.some
                ):
                    var sh_some = self.lookup_in_scope_with_wildcards(
                        diag, scope, bsym_sub, eff_site
                    )
                    if len(sh_some) == 0:
                        sh_some = self.lookup_prelude_symbol(diag, bsym_sub)
                    if len(sh_some) > 0:
                        var sd_some = self._unwrap_import_resolving(
                            diag, sh_some[0], eff_site
                        )
                        if (
                            self.arenas.std_symbols.is_kind(
                                sd_some, StdSymbolKind.some
                            )
                            and self.arenas.decls.get_entry(sd_some).kind
                            == DeclKind.alias_decl
                        ):
                            var some_args = _snapshot_ast_call_args_fn(
                                self.files.asts[Int(ast_idx)], args_span
                            )
                            if len(some_args) == 1:
                                var s_in_res = (
                                    self._resolve_expr_for_cycles_and_type(
                                        diag,
                                        file_id,
                                        ast_idx,
                                        some_args[0].value,
                                        scope,
                                        some_args[0].span,
                                    )
                                )
                                if s_in_res[1]:
                                    return (None, s_in_res[1])
                                if s_in_res[0]:
                                    var s_in_t = self._unwrap_meta_type_id(
                                        s_in_res[0].value()
                                    )
                                    if s_in_t.is_valid():
                                        return (
                                            make_some_trait_type(
                                                self.arenas,
                                                s_in_t,
                                            ),
                                            None,
                                        )
        handled = False
        return (None, None)

    @inline(.never)
    def _resolve_type_sub_formal_specs(
        mut self,
        mut diag: DiagnosticEngine,
        base_tid_opt: Optional[TypeId],
        eff_site: FileSpan,
        mut sub_exp_pspecs: List[FnParamSpec],
        mut sub_filled_slots: List[Bool],
    ) raises:
        if base_tid_opt:
            var bt_pre = self.arenas.types.resolve_canonical(
                base_tid_opt.value()
            )
            if bt_pre.is_valid() and Int(bt_pre.raw) < Int(
                self.arenas.types.count()
            ):
                match self.arenas.types.get(bt_pre).kind:
                    case .struct_type(sb_d_raw, sb_pspan):
                        var sb_pspan_c = sb_pspan
                        var sb_d = self._unwrap_import_resolving(
                            diag, sb_d_raw, eff_site
                        )
                        if self.arenas.decls.is_valid_id(sb_d):
                            if not self.arenas.decls.has_signature(
                                sb_d
                            ) and not self.active_decls.contains(sb_d):
                                try:
                                    _ = self.resolve_decl_signature(
                                        diag, sb_d, eff_site
                                    )
                                except:
                                    pass
                            var sb_ps = self.arenas.decls.get_param_specs(sb_d)
                            if (
                                sb_ps.is_empty()
                                and self.arenas.decls.has_signature(sb_d)
                            ):
                                var sb_st = self.arenas.types.resolve_canonical(
                                    self.arenas.decls.get_signature(
                                        sb_d
                                    ).type_id
                                )
                                if sb_st.is_valid() and Int(sb_st.raw) < Int(
                                    self.arenas.types.count()
                                ):
                                    if case .type_signature(
                                        sb_ts
                                    ) = self.arenas.types.get(sb_st).kind:
                                        sb_ps = sb_ts
                            if not sb_ps.is_empty():
                                var sb_pv = (
                                    self.arenas.types.fn_param_slice_view(sb_ps)
                                )
                                for si_p in range(len(sb_pv)):
                                    sub_exp_pspecs.append(sb_pv[si_p])
                                    sub_filled_slots.append(False)
                                if not sb_pspan_c.is_empty():
                                    var bpv_e = (
                                        self.arenas.types.param_slice_view(
                                            sb_pspan_c
                                        )
                                    )
                                    for bi_p in range(
                                        min(
                                            len(bpv_e),
                                            len(sub_filled_slots),
                                        )
                                    ):
                                        if not is_ellipsis_param_expr(
                                            self.arenas, bpv_e[bi_p]
                                        ):
                                            sub_filled_slots[bi_p] = True
                    case .generator_type(gp_sp_e, _, _):
                        if not gp_sp_e.is_empty():
                            var gpv_e = self.arenas.types.fn_param_slice_view(
                                gp_sp_e
                            )
                            for gi_p in range(len(gpv_e)):
                                sub_exp_pspecs.append(gpv_e[gi_p])
                                sub_filled_slots.append(False)
                    case _:
                        pass

    @inline(.never)
    def _resolve_type_sub_lower_normal_arg(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        arg_i: AstCallArg,
        exp_slot_tid: TypeId,
        scope: ScopeId,
        eff_site: FileSpan,
        mut arg_pids: List[ParamExprId],
        mut arg_kws: List[UInt32],
        mut arg_unpacked: List[Bool],
        mut non_ell_args: List[AstCallArg],
        mut all_valid: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var ares = self._lower_ast_to_param_expr(
            diag,
            file_id,
            ast_idx,
            arg_i.value,
            scope,
            arg_i.span,
            require_concrete=True,
        )
        if ares[1]:
            return (None, ares[1])
        if ares[0].is_valid():
            # T4B-R1 #3a/3b: reject user-defined struct/trait passed where
            # an Origin parameter is expected on a type/struct subscript
            # (e.g. `Pointer[Int, MutAnyOrigin]` when `struct MutAnyOrigin:`
            # shadows std `MutAnyOrigin`; skip overloaded fn subscripts like `rebind[Date]`).
            var base_is_type_sub = False
            var base_u_orig = self.files.asts[Int(ast_idx)].unwrap_parens(base)
            if base_u_orig.is_valid():
                var b_ek_o = (
                    self.files.asts[Int(ast_idx)].get_expr(base_u_orig).kind
                )
                if case .decl_ref(bsym_o, _) = b_ek_o:
                    var bhits_o = self.lookup_in_scope_with_wildcards(
                        diag, scope, bsym_o, eff_site
                    )
                    if len(bhits_o) == 0:
                        bhits_o = self.lookup_prelude_symbol(diag, bsym_o)
                    if len(bhits_o) > 0:
                        var bdu_o = unwrap_import_decl_cached(
                            self.arenas.decls,
                            self.import_resolved_target,
                            bhits_o[0],
                        )
                        if self.arenas.decls.is_valid_id(bdu_o):
                            var bk_o = self.arenas.decls.get_entry(bdu_o).kind
                            if (
                                bk_o == DeclKind.struct_decl
                                or bk_o == DeclKind.alias_decl
                            ):
                                base_is_type_sub = True
            if base_is_type_sub and exp_slot_tid.is_valid():
                var is_orig_slot = False
                var esc = self.arenas.types.resolve_canonical(exp_slot_tid)
                if esc.is_valid() and Int(esc.raw) < Int(
                    self.arenas.types.count()
                ):
                    match self.arenas.types.get(esc).kind:
                        case .origin_type(_):
                            is_orig_slot = True
                        case .struct_type(osd_r, _):
                            var osd = unwrap_import_decl_cached(
                                self.arenas.decls,
                                self.import_resolved_target,
                                osd_r,
                            )
                            if StdSymbols.is_origin_kind(
                                self.arenas.std_symbols.kind_of_decl(osd)
                            ):
                                is_orig_slot = True
                        case _:
                            pass
                if is_orig_slot and Int(ares[0].raw) < len(
                    self.arenas.param_exprs.nodes
                ):
                    if case .value(
                        .type_val(arg_tv)
                    ) = self.arenas.param_exprs.nodes[Int(ares[0].raw)]:
                        var arg_tc = self.arenas.types.resolve_canonical(arg_tv)
                        if arg_tc.is_valid() and Int(arg_tc.raw) < Int(
                            self.arenas.types.count()
                        ):
                            if case .struct_type(
                                asd_r, _
                            ) = self.arenas.types.get(arg_tc).kind:
                                var asd = unwrap_import_decl_cached(
                                    self.arenas.decls,
                                    self.import_resolved_target,
                                    asd_r,
                                )
                                if self.arenas.decls.is_valid_id(
                                    asd
                                ) and not self.is_std_package_decl(asd):
                                    var anm = String(
                                        self.arenas.interner.resolve_ref(
                                            self.arenas.decls.get_entry(
                                                asd
                                            ).name_sym
                                        )
                                    )
                                    var did_io = diag.emit(
                                        "invalid-origin",
                                        arg_i.span,
                                        String(
                                            "'",
                                            anm,
                                            "' is not a valid origin",
                                        ),
                                    )
                                    return (None, did_io)
            var eff_arg_pe = ares[0]
            if arg_i.unpack_style == AstArgUnpackStyle.star and Int(
                eff_arg_pe.raw
            ) < len(self.arenas.param_exprs.nodes):
                if case .apply(_, _, _) = (
                    self.arenas.param_exprs.nodes[Int(eff_arg_pe.raw)]
                ):
                    eff_arg_pe = self.arenas.param_exprs.intern(
                        ParamExprNode.unpacked(eff_arg_pe)
                    )
            arg_pids.append(eff_arg_pe)
            arg_kws.append(arg_i.keyword_sym)
            arg_unpacked.append(arg_i.unpack_style == AstArgUnpackStyle.star)
            non_ell_args.append(arg_i)
        else:
            all_valid = False
        return (None, None)

    @inline(.never)
    def _resolve_type_sub_lower_args(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        args: List[AstCallArg],
        sub_exp_pspecs: List[FnParamSpec],
        sub_filled_slots: List[Bool],
        scope: ScopeId,
        eff_site: FileSpan,
        mut arg_pids: List[ParamExprId],
        mut arg_kws: List[UInt32],
        mut arg_unpacked: List[Bool],
        mut non_ell_args: List[AstCallArg],
        mut all_valid: Bool,
        mut has_trailing_ellipsis: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var sub_pos_slot = 0
        for i in range(len(args)):
            var exp_slot_tid = TypeId.INVALID
            if len(sub_exp_pspecs) > 0:
                var akw_i = args[i].keyword_sym
                if akw_i != 0:
                    for si_k in range(len(sub_exp_pspecs)):
                        if sub_exp_pspecs[si_k].name_sym == akw_i:
                            exp_slot_tid = sub_exp_pspecs[si_k].type_id
                            break
                else:
                    while sub_pos_slot < len(sub_exp_pspecs) and (
                        sub_filled_slots[sub_pos_slot]
                        or sub_exp_pspecs[sub_pos_slot].passing
                        == PassingKind.infer_only
                        or sub_exp_pspecs[sub_pos_slot].passing
                        == PassingKind.implicit
                    ):
                        sub_pos_slot += 1
                    if (
                        sub_pos_slot < len(sub_exp_pspecs)
                        and sub_exp_pspecs[sub_pos_slot].passing
                        != PassingKind.kw_only
                    ):
                        exp_slot_tid = sub_exp_pspecs[sub_pos_slot].type_id
                        sub_pos_slot += 1
            var arg_u = self.files.asts[Int(ast_idx)].unwrap_parens(
                args[i].value
            )
            var is_hole = False
            var is_ellipsis_pack = False
            var is_inf_attr_arg = False
            if arg_u.is_valid():
                var arg_k = self.files.asts[Int(ast_idx)].get_expr(arg_u).kind
                if case .discard_lit() = arg_k:
                    is_hole = True
                elif case .ellipsis_lit() = arg_k:
                    is_ellipsis_pack = True
                elif case .decl_ref(asym, _) = arg_k:
                    if asym == StringInterner.SYM_WILDCARD:
                        is_hole = True
                elif case .inferred_attr_ref(_, _) = arg_k:
                    is_inf_attr_arg = True
            if is_ellipsis_pack:
                has_trailing_ellipsis = True
            elif is_hole:
                arg_pids.append(
                    self.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.ellipsis_val())
                    )
                )
                arg_kws.append(args[i].keyword_sym)
                non_ell_args.append(args[i])
            elif is_inf_attr_arg and exp_slot_tid.is_valid():
                var ia_pe = self._lower_inferred_attr_for_param_type(
                    diag,
                    ast_idx,
                    args[i].value,
                    exp_slot_tid,
                    args[i].span,
                )
                if ia_pe.is_valid():
                    arg_pids.append(ia_pe)
                    arg_kws.append(args[i].keyword_sym)
                    non_ell_args.append(args[i])
                else:
                    if arg_u.is_valid():
                        if case .inferred_attr_ref(ia_msym, _) = (
                            self.files.asts[Int(ast_idx)].get_expr(arg_u).kind
                        ):
                            var e_tc = self.arenas.types.resolve_canonical(
                                exp_slot_tid
                            )
                            if e_tc.is_valid() and Int(e_tc.raw) < Int(
                                self.arenas.types.count()
                            ):
                                if case .struct_type(e_sd_r, _) = (
                                    self.arenas.types.get(e_tc).kind
                                ):
                                    var e_sd = unwrap_import_decl_cached(
                                        self.arenas.decls,
                                        self.import_resolved_target,
                                        e_sd_r,
                                    )
                                    if (
                                        self.arenas.decls.is_valid_id(e_sd)
                                        and not self.active_decls.contains(e_sd)
                                        and self.arenas.decls.has_signature(
                                            e_sd
                                        )
                                        and self.arenas.decls.has_body(e_sd)
                                    ):
                                        var e_ent = self.arenas.decls.get_entry(
                                            e_sd
                                        ).copy()
                                        var e_ms = (
                                            self.arenas.decls.get_signature(
                                                e_sd
                                            ).members_scope
                                        )
                                        if (
                                            not e_ent.is_erroneous
                                            and e_ms.is_valid()
                                            and len(
                                                self.arenas.scopes.lookup_local(
                                                    e_ms, ia_msym
                                                )
                                            )
                                            == 0
                                        ):
                                            var snm_ia = String(
                                                self.arenas.interner.resolve_ref(
                                                    e_ent.name_sym
                                                )
                                            )
                                            var mnm_ia = String(
                                                self.arenas.interner.resolve_ref(
                                                    ia_msym
                                                )
                                            )
                                            var ia_sp = (
                                                args[i]
                                                .span if args[i]
                                                .span.file.is_valid() else eff_site
                                            )
                                            var did_ia = diag.emit(
                                                "undefined-member",
                                                ia_sp,
                                                "type '"
                                                + snm_ia
                                                + "' has no member '"
                                                + mnm_ia
                                                + "'",
                                            )
                                            return (None, did_ia)
                    all_valid = False
            else:
                var nres = self._resolve_type_sub_lower_normal_arg(
                    diag,
                    file_id,
                    ast_idx,
                    base,
                    args[i],
                    exp_slot_tid,
                    scope,
                    eff_site,
                    arg_pids,
                    arg_kws,
                    arg_unpacked,
                    non_ell_args,
                    all_valid,
                )
                if nres[1]:
                    return nres
        return (None, None)

    @inline(.never)
    def _resolve_type_sub_apply_struct_or_gen(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        base_tkind: TypeKind,
        args: List[AstCallArg],
        arg_pids: List[ParamExprId],
        arg_kws: List[UInt32],
        arg_unpacked: List[Bool],
        non_ell_args: List[AstCallArg],
        has_trailing_ellipsis: Bool,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        handled = True
        match base_tkind:
            case .struct_type(base_decl, base_pspan):
                if (
                    len(args) > 0
                    or has_trailing_ellipsis
                    or base_pspan.is_empty()
                ):
                    var norm_pids = self._normalize_struct_subscript_args(
                        diag,
                        base_decl,
                        arg_pids,
                        arg_kws,
                        eff_site,
                        base_pspan,
                        fill_trailing_ellipsis=has_trailing_ellipsis,
                        arg_unpacked=arg_unpacked,
                    )
                    var pspan = self.arenas.types.intern_param_slice(
                        ImmSpan(norm_pids)
                    )
                    return (
                        self.arenas.types.intern(
                            TypeKind.struct_type(base_decl, pspan)
                        ),
                        None,
                    )
            case .generator_type(gp_span, body_tid, _):
                var eff_body_tid = body_tid
                var gd_opt: Optional[DeclId] = None
                var bu_gen = self.files.asts[Int(ast_idx)].unwrap_parens(base)
                if bu_gen.is_valid():
                    var bk_gen = (
                        self.files.asts[Int(ast_idx)].get_expr(bu_gen).kind
                    )
                    if case .decl_ref(gsym, _) = bk_gen:
                        var ghits = self.lookup_in_scope_with_wildcards(
                            diag, scope, gsym, eff_site
                        )
                        if len(ghits) == 0:
                            ghits = self.lookup_prelude_symbol(diag, gsym)
                        if len(ghits) > 0:
                            gd_opt = ghits[0]
                    elif case .attr_ref(g_base_e, g_msym, _) = (bk_gen):
                        var gbu_a = self.files.asts[Int(ast_idx)].unwrap_parens(
                            g_base_e
                        )
                        var gbu_is_self = False
                        if gbu_a.is_valid():
                            var gbu_k = (
                                self.files.asts[Int(ast_idx)]
                                .get_expr(gbu_a)
                                .kind
                            )
                            if case .self_type_lit() = gbu_k:
                                gbu_is_self = True
                            elif case .decl_ref(gbsym_s, _) = gbu_k:
                                if gbsym_s == StringInterner.SYM_SELF_TYPE:
                                    gbu_is_self = True
                        if gbu_is_self:
                            var gmh_self = self.arenas.scopes.lookup_lexical(
                                scope, g_msym
                            )
                            if len(gmh_self) > 0:
                                gd_opt = gmh_self[0]
                        if not gd_opt:
                            var gb_res = self._resolve_expr_for_cycles_and_type(
                                diag,
                                file_id,
                                ast_idx,
                                g_base_e,
                                scope,
                                eff_site,
                            )
                            if gb_res[0]:
                                var gb_t = self._unwrap_meta_type_id(
                                    gb_res[0].value()
                                )
                                var gb_c = self.arenas.types.resolve_canonical(
                                    gb_t
                                )
                                if gb_c.is_valid() and Int(gb_c.raw) < Int(
                                    self.arenas.types.count()
                                ):
                                    if case .struct_type(
                                        gb_sd_r, _
                                    ) = self.arenas.types.get(gb_c).kind:
                                        var gb_sd = unwrap_import_decl_cached(
                                            self.arenas.decls,
                                            self.import_resolved_target,
                                            gb_sd_r,
                                        )
                                        if self.arenas.decls.is_valid_id(
                                            gb_sd
                                        ) and self.arenas.decls.has_signature(
                                            gb_sd
                                        ):
                                            var gb_ms = (
                                                self.arenas.decls.get_signature(
                                                    gb_sd
                                                ).members_scope
                                            )
                                            if gb_ms.is_valid():
                                                var gmh = self.lookup_local_with_wildcards(
                                                    diag,
                                                    gb_ms,
                                                    g_msym,
                                                    eff_site,
                                                )
                                                if len(gmh) > 0:
                                                    gd_opt = gmh[0]
                var gd_for_sub = DeclId.INVALID
                if gd_opt:
                    var gd = unwrap_import_decl_cached(
                        self.arenas.decls,
                        self.import_resolved_target,
                        gd_opt.value(),
                    )
                    gd_for_sub = gd
                    if (
                        self.arenas.decls.is_valid_id(gd)
                        and self.arenas.decls.get_entry(gd).kind
                        == DeclKind.alias_decl
                        and self.arenas.decls.get_entry(gd).source_kind
                        == DeclOriginSource.mojo_source
                        and not self.active_decls.contains(gd)
                    ):
                        if not self.arenas.decls.has_body(gd):
                            _ = self.materialize_decl_body(diag, gd, eff_site)
                        eff_body_tid = _override_gen_body_tid_from_decl(
                            self.arenas, gd, eff_body_tid
                        )
                var outer_shift: UInt16 = 0
                if self.arenas.decls.is_valid_id(gd_for_sub):
                    var gd_par = self.arenas.decls.get_entry(
                        gd_for_sub
                    ).parent_decl
                    if self.arenas.decls.is_valid_id(gd_par):
                        var psk_i = len(self.param_scope_stack) - 1
                        while psk_i >= 0:
                            if (
                                self.param_scope_stack[psk_i].owner_decl
                                == gd_par
                            ):
                                outer_shift = UInt16(
                                    len(self.param_scope_stack) - 1 - psk_i
                                )
                                break
                            psk_i -= 1
                if case .some(sub_tid) = _bind_gen_sub(
                    self.arenas,
                    self.pg,
                    self.import_resolved_target,
                    gp_span,
                    eff_body_tid,
                    non_ell_args,
                    arg_pids,
                    gd_for_sub,
                    has_trailing_ellipsis=has_trailing_ellipsis,
                    outer_depth_shift=outer_shift,
                ):
                    return (sub_tid, None)
            case _:
                pass
        handled = False
        return (None, None)

    @inline(.never)
    def _resolve_type_sub_apply_other(
        mut self,
        mut diag: DiagnosticEngine,
        base_tkind: TypeKind,
        args: List[AstCallArg],
        arg_pids: List[ParamExprId],
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        handled = True
        if case .some(ns_tid) = (
            _try_lower_nonstruct_subscript_type(
                self.arenas,
                self.pg,
                self.import_resolved_target,
                self.variadic_param_decls,
                self.param_scope_stack,
                base_tkind,
                arg_pids,
            )
        ):
            return (ns_tid, None)
        if len(args) > 0:
            var unsub_pd = DeclId.INVALID
            if case .param_decl_type(pd_u) = base_tkind:
                unsub_pd = pd_u
            elif case .param_index_type(d_u, idx_u) = base_tkind:
                var stk_u = len(self.param_scope_stack) - 1 - Int(d_u)
                if stk_u >= 0 and stk_u < len(self.param_scope_stack):
                    if Int(idx_u) < len(
                        self.param_scope_stack[stk_u].param_decls
                    ):
                        unsub_pd = self.param_scope_stack[stk_u].param_decls[
                            Int(idx_u)
                        ]
            if (
                self.arenas.decls.is_valid_id(unsub_pd)
                and unsub_pd not in self.variadic_param_decls
                and self.arenas.decls.has_signature(unsub_pd)
            ):
                var up_st = self.arenas.types.resolve_canonical(
                    self.arenas.decls.get_signature(unsub_pd).type_id
                )
                if up_st.is_valid() and Int(up_st.raw) < Int(
                    self.arenas.types.count()
                ):
                    if case .meta_type(up_in) = (
                        self.arenas.types.get(up_st).kind
                    ):
                        up_st = self.arenas.types.resolve_canonical(up_in)
                if up_st.is_valid() and Int(up_st.raw) < Int(
                    self.arenas.types.count()
                ):
                    if case .struct_type(up_sd_r, _) = self.arenas.types.get(
                        up_st
                    ).kind:
                        var up_sd = self._unwrap_import_resolving(
                            diag, up_sd_r, eff_site
                        )
                        var is_std_pl_struct = False
                        var up_k = self.arenas.std_symbols.kind_of_decl(up_sd)
                        if (
                            up_k == StdSymbolKind.type_list
                            or up_k == StdSymbolKind.parameter_list
                            or up_k == StdSymbolKind.variadic_pack
                        ):
                            is_std_pl_struct = True
                        if (
                            self.arenas.decls.is_valid_id(up_sd)
                            and not is_std_pl_struct
                        ):
                            if not self.arenas.decls.has_body(
                                up_sd
                            ) and not self.active_decls.contains(up_sd):
                                _ = self.materialize_decl_body(
                                    diag, up_sd, eff_site
                                )
                            var has_gi = False
                            if self.arenas.decls.has_signature(up_sd):
                                var up_ms = self.arenas.decls.get_signature(
                                    up_sd
                                ).members_scope
                                if up_ms.is_valid():
                                    var gi_sym = self.arenas.interner.intern(
                                        "__getitem__"
                                    )
                                    var gip_sym = self.arenas.interner.intern(
                                        "__getitem_param__"
                                    )
                                    if (
                                        len(
                                            self.arenas.scopes.lookup_local(
                                                up_ms,
                                                gi_sym,
                                            )
                                        )
                                        > 0
                                        or len(
                                            self.arenas.scopes.lookup_local(
                                                up_ms,
                                                gip_sym,
                                            )
                                        )
                                        > 0
                                    ):
                                        has_gi = True
                            if not has_gi:
                                var up_tnm = String(
                                    self.arenas.interner.resolve_ref(
                                        self.arenas.decls.get_entry(
                                            up_sd
                                        ).name_sym
                                    )
                                )
                                var did_ns = diag.emit(
                                    "not-subscriptable",
                                    eff_site,
                                    String(
                                        "'",
                                        up_tnm,
                                        "' is not subscriptable",
                                    ),
                                )
                                return (None, did_ns)
        handled = False
        return (None, None)

    @inline(.never)
    def _resolve_type_subscript(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        base: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var sp_handled = False
        var sp_res = self._resolve_type_sub_special_base(
            diag,
            file_id,
            ast_idx,
            expr_id,
            base,
            args_span,
            scope,
            eff_site,
            sp_handled,
        )
        if sp_handled:
            return sp_res
        var bres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, base, scope, eff_site
        )
        if bres[1]:
            return (None, bres[1])
        var args = _snapshot_ast_call_args_fn(
            self.files.asts[Int(ast_idx)], args_span
        )
        var sub_exp_pspecs = List[FnParamSpec]()
        var sub_filled_slots = List[Bool]()
        self._resolve_type_sub_formal_specs(
            diag, bres[0], eff_site, sub_exp_pspecs, sub_filled_slots
        )
        var arg_pids = List[ParamExprId](capacity=len(args))
        var arg_kws = List[UInt32](capacity=len(args))
        var arg_unpacked = List[Bool](capacity=len(args))
        var non_ell_args = List[AstCallArg](capacity=len(args))
        var all_valid = True
        var has_trailing_ellipsis = False
        var la_res = self._resolve_type_sub_lower_args(
            diag,
            file_id,
            ast_idx,
            base,
            args,
            sub_exp_pspecs,
            sub_filled_slots,
            scope,
            eff_site,
            arg_pids,
            arg_kws,
            arg_unpacked,
            non_ell_args,
            all_valid,
            has_trailing_ellipsis,
        )
        if la_res[1]:
            return la_res
        if bres[0] and all_valid:
            var base_tid = self.arenas.types.resolve_canonical(bres[0].value())
            if not base_tid.is_valid() or Int(base_tid.raw) >= Int(
                self.arenas.types.count()
            ):
                return (None, None)
            var base_tkind = self.arenas.types.get(base_tid).kind
            var sg_handled = False
            var sg_res = self._resolve_type_sub_apply_struct_or_gen(
                diag,
                file_id,
                ast_idx,
                base,
                base_tkind,
                args,
                arg_pids,
                arg_kws,
                arg_unpacked,
                non_ell_args,
                has_trailing_ellipsis,
                scope,
                eff_site,
                sg_handled,
            )
            if sg_handled:
                return sg_res
            var ot_handled = False
            var ot_res = self._resolve_type_sub_apply_other(
                diag, base_tkind, args, arg_pids, eff_site, ot_handled
            )
            if ot_handled:
                return ot_res
        return (bres[0], None)

    @inline(.never)
    def _resolve_type_magic_call(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        mk_t: AstMagicKind,
        m_args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        if mk_t == AstMagicKind.magic_type_of:
            var m_targs = _snapshot_ast_call_args_fn(
                self.files.asts[Int(ast_idx)], m_args_span
            )
            if len(m_targs) >= 1:
                var mtu_e = self.files.asts[Int(ast_idx)].unwrap_parens(
                    m_targs[0].value
                )
                if mtu_e.is_valid():
                    if case .decl_ref(mtsym, _) = (
                        self.files.asts[Int(ast_idx)].get_expr(mtu_e).kind
                    ):
                        var mt_decl = DeclId.INVALID
                        var msc_w = scope
                        for _ in range(16):
                            if not msc_w.is_valid():
                                break
                            var m_own = self.arenas.scopes.owner_decl_of(msc_w)
                            if (
                                self.arenas.decls.is_valid_id(m_own)
                                and self.arenas.decls.get_entry(m_own).kind
                                == DeclKind.fn_decl
                            ):
                                if case .some(fad) = (
                                    self.fn_arg_decls.find((m_own, mtsym))
                                ):
                                    mt_decl = fad
                                    break
                            msc_w = self.arenas.scopes.lexical_parent_of(msc_w)
                        if not mt_decl.is_valid():
                            var mthits = self.arenas.scopes.lookup_lexical(
                                scope, mtsym
                            )
                            if len(mthits) > 0:
                                mt_decl = self._unwrap_import_resolving(
                                    diag, mthits[0], eff_site
                                )
                        if self.arenas.decls.is_valid_id(
                            mt_decl
                        ) and self.arenas.decls.has_signature(mt_decl):
                            var mtt = self.arenas.decls.get_signature(
                                mt_decl
                            ).type_id
                            if mtt.is_valid():
                                var mttc = self.arenas.types.resolve_canonical(
                                    mtt
                                )
                                if mttc.is_valid() and Int(mttc.raw) < Int(
                                    self.arenas.types.count()
                                ):
                                    if case .ref_type(mt_in, _, _) = (
                                        self.arenas.types.get(mttc).kind
                                    ):
                                        mttc = mt_in
                                var mttc_has_wild = False
                                if mttc.is_valid() and Int(mttc.raw) < Int(
                                    self.arenas.types.count()
                                ):
                                    if case .struct_type(_, m_psp) = (
                                        self.arenas.types.get(mttc).kind
                                    ):
                                        var m_pv = (
                                            self.arenas.types.param_slice_view(
                                                m_psp
                                            )
                                        )
                                        for _mpi in range(len(m_pv)):
                                            var _mpe = m_pv[_mpi]
                                            if _mpe.is_valid() and Int(
                                                _mpe.raw
                                            ) < len(
                                                self.arenas.param_exprs.nodes
                                            ):
                                                if case .value(
                                                    .ellipsis_val()
                                                ) = self.arenas.param_exprs.nodes[
                                                    Int(_mpe.raw)
                                                ]:
                                                    mttc_has_wild = True
                                                    break
                                if (
                                    not mttc_has_wild
                                    and mttc.is_valid()
                                    and mttc != self.arenas.types.type_type()
                                ):
                                    return (mttc, None)
        return (None, None)

    @inline(.never)
    def _resolve_type_call(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        callee: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var cu_t = self.files.asts[Int(ast_idx)].unwrap_parens(callee)
        if cu_t.is_valid():
            if case .decl_ref(csym_t, _) = (
                self.files.asts[Int(ast_idx)].get_expr(cu_t).kind
            ):
                if is_builtin_type_of_callee(
                    self.arenas,
                    self.pg,
                    self.import_resolved_target,
                    scope,
                    csym_t,
                ):
                    var c_targs = _snapshot_ast_call_args_fn(
                        self.files.asts[Int(ast_idx)], args_span
                    )
                    if len(c_targs) >= 1:
                        var ctu_e = self.files.asts[Int(ast_idx)].unwrap_parens(
                            c_targs[0].value
                        )
                        if ctu_e.is_valid():
                            if case .decl_ref(ctsym, _) = (
                                self.files.asts[Int(ast_idx)]
                                .get_expr(ctu_e)
                                .kind
                            ):
                                var ct_decl = DeclId.INVALID
                                var csc_w = scope
                                for _ in range(16):
                                    if not csc_w.is_valid():
                                        break
                                    var c_own = (
                                        self.arenas.scopes.owner_decl_of(csc_w)
                                    )
                                    if (
                                        self.arenas.decls.is_valid_id(c_own)
                                        and self.arenas.decls.get_entry(
                                            c_own
                                        ).kind
                                        == DeclKind.fn_decl
                                    ):
                                        if case .some(fad2) = (
                                            self.fn_arg_decls.find(
                                                (c_own, ctsym)
                                            )
                                        ):
                                            ct_decl = fad2
                                            break
                                    csc_w = (
                                        self.arenas.scopes.lexical_parent_of(
                                            csc_w
                                        )
                                    )
                                if not ct_decl.is_valid():
                                    var cthits = (
                                        self.arenas.scopes.lookup_lexical(
                                            scope, ctsym
                                        )
                                    )
                                    if len(cthits) > 0:
                                        ct_decl = self._unwrap_import_resolving(
                                            diag, cthits[0], eff_site
                                        )
                                if self.arenas.decls.is_valid_id(
                                    ct_decl
                                ) and self.arenas.decls.has_signature(ct_decl):
                                    var ctt = self.arenas.decls.get_signature(
                                        ct_decl
                                    ).type_id
                                    if ctt.is_valid():
                                        var cttc = (
                                            self.arenas.types.resolve_canonical(
                                                ctt
                                            )
                                        )
                                        if cttc.is_valid() and Int(
                                            cttc.raw
                                        ) < Int(self.arenas.types.count()):
                                            if case .ref_type(
                                                ct_in, _, _
                                            ) = self.arenas.types.get(
                                                cttc
                                            ).kind:
                                                cttc = ct_in
                                        var cttc_has_wild = False
                                        if cttc.is_valid() and Int(
                                            cttc.raw
                                        ) < Int(self.arenas.types.count()):
                                            if case .struct_type(
                                                _, c_psp
                                            ) = self.arenas.types.get(
                                                cttc
                                            ).kind:
                                                var c_pv = self.arenas.types.param_slice_view(
                                                    c_psp
                                                )
                                                for _cpi in range(len(c_pv)):
                                                    var _cpe = c_pv[_cpi]
                                                    if _cpe.is_valid() and Int(
                                                        _cpe.raw
                                                    ) < len(
                                                        self.arenas.param_exprs.nodes
                                                    ):
                                                        if case .value(
                                                            .ellipsis_val()
                                                        ) = self.arenas.param_exprs.nodes[
                                                            Int(_cpe.raw)
                                                        ]:
                                                            cttc_has_wild = True
                                                            break
                                        if (
                                            not cttc_has_wild
                                            and cttc.is_valid()
                                            and cttc
                                            != self.arenas.types.type_type()
                                        ):
                                            return (cttc, None)
        var cres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, callee, scope, eff_site
        )
        if cres[1]:
            return (None, cres[1])
        var args = _snapshot_ast_call_args_fn(
            self.files.asts[Int(ast_idx)], args_span
        )
        for i in range(len(args)):
            var ares = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                args[i].value,
                scope,
                args[i].span,
            )
            if ares[1]:
                return (None, ares[1])
        return (None, None)

    @inline(.never)
    def _resolve_type_compound(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var node = self.files.asts[Int(ast_idx)].get_expr(expr_id)
        match node.kind:
            case .unary_op(_, operand):
                return self._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, operand, scope, eff_site
                )

            case .binary_op(bop, lhs, rhs):
                if bop == AstBinaryOp.type_pat:
                    var rr = self._resolve_expr_for_cycles_and_type(
                        diag, file_id, ast_idx, rhs, scope, eff_site
                    )
                    if rr[1]:
                        return (None, rr[1])
                    var tp = self._unwrap_meta_type_id(
                        rr[0].or_else(self.arenas.types.type_type())
                    )
                    var ro = self._lower_ast_to_origin_id(
                        diag,
                        file_id,
                        ast_idx,
                        lhs,
                        scope,
                        eff_site,
                        emit_invalid_diag=True,
                    )
                    return (
                        self.arenas.types.intern(TypeKind.ref_type(tp, ro, 0)),
                        None,
                    )
                var lres = self._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, lhs, scope, eff_site
                )
                if lres[1]:
                    return (None, lres[1])
                var rres = self._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, rhs, scope, eff_site
                )
                if rres[1]:
                    return (None, rres[1])
                if bop == AstBinaryOp.bit_and and lres[0] and rres[0]:
                    if case .some(ti_tid) = _combine_trait_bit_and_type(
                        self.arenas, lres[0].value(), rres[0].value()
                    ):
                        return (ti_tid, None)
                return (None, None)

            case .if_else(t_br, cond, f_br):
                var cres = self._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, cond, scope, eff_site
                )
                if cres[1]:
                    return (None, cres[1])
                var tres = self._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, t_br, scope, eff_site
                )
                if tres[1]:
                    return (None, tres[1])
                var fres = self._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, f_br, scope, eff_site
                )
                if fres[1]:
                    return (None, fres[1])
                if tres[0] and fres[0]:
                    var tu = self._unwrap_meta_type_id(tres[0].value())
                    var fu = self._unwrap_meta_type_id(fres[0].value())
                    if tu == fu and tu.is_valid():
                        return (tu, None)
                    if tu.is_valid() and fu.is_valid():
                        var cpe_r = self._lower_ast_to_param_expr(
                            diag, file_id, ast_idx, cond, scope, eff_site
                        )
                        if not cpe_r[1] and cpe_r[0].is_valid():
                            var t_pe = self.arenas.param_exprs.make_type(tu)
                            var tu_c = self.arenas.types.resolve_canonical(tu)
                            if tu_c.is_valid() and Int(tu_c.raw) < Int(
                                self.arenas.types.count()
                            ):
                                if case .generator_type(_, _, _) = (
                                    self.arenas.types.get(tu_c).kind
                                ):
                                    var tpe_r = self._lower_ast_to_param_expr(
                                        diag,
                                        file_id,
                                        ast_idx,
                                        t_br,
                                        scope,
                                        eff_site,
                                    )
                                    if not tpe_r[1] and tpe_r[0].is_valid():
                                        t_pe = tpe_r[0]
                            var f_pe = self.arenas.param_exprs.make_type(fu)
                            var fu_c = self.arenas.types.resolve_canonical(fu)
                            if fu_c.is_valid() and Int(fu_c.raw) < Int(
                                self.arenas.types.count()
                            ):
                                if case .generator_type(_, _, _) = (
                                    self.arenas.types.get(fu_c).kind
                                ):
                                    var fpe_r = self._lower_ast_to_param_expr(
                                        diag,
                                        file_id,
                                        ast_idx,
                                        f_br,
                                        scope,
                                        eff_site,
                                    )
                                    if not fpe_r[1] and fpe_r[0].is_valid():
                                        f_pe = fpe_r[0]
                            var sel_pe = _lower_ast_if_else_select_pe(
                                self.arenas,
                                cpe_r[0],
                                t_pe,
                                f_pe,
                                self.arenas.types.type_type(),
                            )
                            if sel_pe.is_valid() and Int(sel_pe.raw) < len(
                                self.arenas.param_exprs.nodes
                            ):
                                if case .value(.type_val(folded_t)) = (
                                    self.arenas.param_exprs.nodes[
                                        Int(sel_pe.raw)
                                    ]
                                ):
                                    if folded_t.is_valid():
                                        return (folded_t, None)
                            return (
                                self.arenas.types.intern(
                                    TypeKind.type_projection(
                                        self.arenas.types.type_type(),
                                        DeclId.INVALID,
                                        sel_pe,
                                    )
                                ),
                                None,
                            )
                return (None, None)

            case .tuple_lit(elems_span) | .list_lit(elems_span):
                var elems = List[ExprId]()
                var eview = self.files.asts[Int(ast_idx)].view_expr_ids(
                    elems_span
                )
                for i in range(len(eview)):
                    elems.append(eview[i])
                for i in range(len(elems)):
                    var er = self._resolve_expr_for_cycles_and_type(
                        diag, file_id, ast_idx, elems[i], scope, eff_site
                    )
                    if er[1]:
                        return (None, er[1])
                return (None, None)
            case _:
                return (None, None)

    @inline(.never)
    def _resolve_type_fn_type(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        fs_idx: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var fsig = self.files.asts[Int(ast_idx)].get_fn_sig(fs_idx)
        var ft_pview = self.files.asts[Int(ast_idx)].view_params(fsig.params)
        var ft_ast_params = List[AstParamSpec](capacity=len(ft_pview))
        for i in range(len(ft_pview)):
            ft_ast_params.append(ft_pview[i])
        var ft_aview = self.files.asts[Int(ast_idx)].view_params(fsig.args)
        var ft_ast_args = List[AstParamSpec](capacity=len(ft_aview))
        for i in range(len(ft_aview)):
            ft_ast_args.append(ft_aview[i])
        var ft_scope = scope
        if len(ft_ast_params) > 0:
            ft_scope = self.arenas.scopes.create_scope(
                ScopeKind.fn_scope, scope, DeclId.INVALID
            )
        var ft_scope_idx = len(self.param_scope_stack)
        self._push_param_scope(
            ft_scope,
            ParameterScopeKind.fn_type_generator,
            DeclId.INVALID,
            List[DeclId](),
        )
        var ft_tp_specs = List[FnParamSpec](capacity=len(ft_ast_params))
        for i in range(len(ft_ast_params)):
            var ps = ft_ast_params[i]
            var pt_res = self._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, ps.type_expr, ft_scope, ps.span
            )
            if pt_res[1]:
                self._pop_param_scope()
                return (None, pt_res[1])
            var ptid = pt_res[0].value() if pt_res[
                0
            ] else self.arenas.types.type_type()
            var pd = _alloc_and_bind_param_decl(
                self.arenas,
                ps.name_sym,
                DeclId.INVALID,
                ModuleId.INVALID,
                ft_scope,
                ps.span,
                ptid,
            )
            self.param_scope_stack[ft_scope_idx].param_decls.append(pd)
            var def_pid = ParamExprId.INVALID
            if ps.default_expr.is_valid():
                var dres = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    ps.default_expr,
                    ft_scope,
                    ps.span,
                )
                if dres[1]:
                    self._pop_param_scope()
                    return (None, dres[1])
                def_pid = dres[0]
            ft_tp_specs.append(
                FnParamSpec(
                    ps.name_sym,
                    ptid,
                    ArgConvention.comptime_param,
                    self._map_ast_param_passing_kind(ps.passing, ptid),
                    ps.default_expr.is_valid(),
                    def_pid,
                )
            )
        var ft_ap_specs = List[FnParamSpec](capacity=len(ft_ast_args))
        var ft_out_ret_tid = TypeId.INVALID
        for i in range(len(ft_ast_args)):
            var ag = ft_ast_args[i]
            var arg_name_sym = ag.name_sym
            var at_res: Tuple[Optional[TypeId], Optional[DiagId]]
            if ag.type_expr.is_valid():
                at_res = self._resolve_expr_for_cycles_and_type(
                    diag,
                    file_id,
                    ast_idx,
                    ag.type_expr,
                    ft_scope,
                    ag.span,
                )
            elif ag.name_sym != 0 and (
                ag.passing == AstPassingKind.variadic_pos
                or ag.passing == AstPassingKind.variadic_pack
            ):
                # Unnamed variadic element type in fn type (`def(mut *Int) thin -> None`)
                at_res = self._resolve_type_sym_for_cycles_and_type(
                    diag, ag.name_sym, ft_scope, ag.span
                )
                if at_res[0]:
                    arg_name_sym = 0
            else:
                at_res = (None, None)
            if at_res[1]:
                self._pop_param_scope()
                return (None, at_res[1])
            var atid = at_res[0].value() if at_res[
                0
            ] else self.arenas.types.type_type()
            var conv = _map_ast_arg_convention(ag.convention)
            if conv == ArgConvention.out:
                if not ft_out_ret_tid.is_valid():
                    ft_out_ret_tid = atid
                continue
            if conv == ArgConvention.ref_arg:
                var oid = self._lower_ast_to_origin_id(
                    diag,
                    file_id,
                    ast_idx,
                    ag.ref_origin_expr,
                    ft_scope,
                    ag.span,
                    emit_invalid_diag=True,
                )
                atid = self.arenas.types.intern(TypeKind.ref_type(atid, oid, 0))
            if ag.passing == AstPassingKind.variadic_kw:
                atid = self._wrap_variadic_kw_arg_type(diag, atid, ag.span)
            ft_ap_specs.append(
                FnParamSpec(
                    arg_name_sym,
                    atid,
                    conv,
                    _map_ast_passing_kind(ag.passing),
                    ag.default_expr.is_valid(),
                    ParamExprId.INVALID,
                )
            )
        var ft_ret_tid = (
            ft_out_ret_tid if ft_out_ret_tid.is_valid() else self.arenas.types.none_type()
        )
        if fsig.return_type.is_valid():
            var rres = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                fsig.return_type,
                ft_scope,
                fsig.span,
            )
            if rres[1]:
                self._pop_param_scope()
                return (None, rres[1])
            if rres[0]:
                ft_ret_tid = rres[0].value()
            else:
                ft_ret_tid = self.arenas.types.type_type()
        var ft_err_tid = self.arenas.types.never_type()
        if fsig.is_raising:
            if fsig.error_type.is_valid():
                var eres = self._resolve_expr_for_cycles_and_type(
                    diag,
                    file_id,
                    ast_idx,
                    fsig.error_type,
                    ft_scope,
                    fsig.span,
                )
                if eres[1]:
                    self._pop_param_scope()
                    return (None, eres[1])
                if eres[0]:
                    ft_err_tid = self._normalize_never_error_type(
                        eres[0].value(), fsig.error_type, ast_idx
                    )
                else:
                    var norm_never = self._normalize_never_error_type(
                        TypeId.INVALID, fsig.error_type, ast_idx
                    )
                    ft_err_tid = (
                        norm_never if norm_never.is_valid() else self.arenas.types.type_type()
                    )
            else:
                ft_err_tid = self.arenas.types.intern(
                    TypeKind.mlir_deferred_type(
                        self.arenas.interner.intern(
                            StdSymbols.canonical_name(StdSymbolKind.error)
                        )
                    )
                )
        var ft_parent_td = DeclId.INVALID
        var ft_arg_decls = List[DeclId]()
        var ft_acc_res = self.lower_and_validate_access_sets(
            diag,
            file_id,
            Int(ast_idx),
            ft_scope,
            DeclId.INVALID,
            ft_parent_td,
            ft_tp_specs,
            ft_ap_specs,
            ft_arg_decls,
            fsig.access_specs,
            emit_diags=True,
        )
        self._pop_param_scope()
        return (
            _finalize_fn_type_expr(
                self.arenas,
                fsig,
                ft_tp_specs,
                ft_ap_specs,
                ft_ret_tid,
                ft_err_tid,
                ft_acc_res[0],
            ),
            None,
        )

    def _resolve_expr_for_cycles_and_type_impl(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
        require_concrete: Bool = False,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        if not expr_id.is_valid():
            return (None, None)
        var node = self.files.asts[Int(ast_idx)].get_expr(expr_id)
        var eff_site = node.span if node.span.file.is_valid() else use_site
        match node.kind:
            case .attr_ref(base, msym, _):
                return self._resolve_type_attr_ref(
                    diag, file_id, ast_idx, base, msym, scope, eff_site
                )
            case .subscript(base, args_span):
                return self._resolve_type_subscript(
                    diag,
                    file_id,
                    ast_idx,
                    expr_id,
                    base,
                    args_span,
                    scope,
                    eff_site,
                )
            case .magic_call(mk_t, m_args_span):
                return self._resolve_type_magic_call(
                    diag, file_id, ast_idx, mk_t, m_args_span, scope, eff_site
                )
            case .call(callee, args_span):
                return self._resolve_type_call(
                    diag, file_id, ast_idx, callee, args_span, scope, eff_site
                )
            case .fn_type(fs_idx):
                return self._resolve_type_fn_type(
                    diag, file_id, ast_idx, fs_idx, scope, eff_site
                )
            case .unary_op(_, _) | .binary_op(_, _, _) | .if_else(
                _, _, _
            ) | .tuple_lit(_) | .list_lit(_):
                return self._resolve_type_compound(
                    diag, file_id, ast_idx, expr_id, scope, eff_site
                )
            case _:
                return self._resolve_type_ident_or_lit(
                    diag,
                    file_id,
                    ast_idx,
                    expr_id,
                    scope,
                    eff_site,
                    require_concrete,
                )

    def _push_param_scope(
        mut self,
        scope: ScopeId,
        kind: ParameterScopeKind,
        owner_decl: DeclId,
        var param_decls: List[DeclId],
    ):
        self.param_scope_stack.append(
            ParameterScopeEntry(scope, kind, owner_decl, param_decls^)
        )

    def _pop_param_scope(mut self):
        if len(self.param_scope_stack) > 0:
            _ = self.param_scope_stack.pop()

    def is_std_package_decl(self, decl: DeclId) -> Bool:
        return is_std_package_decl_fn(self.arenas, self.pg, decl)

    def _is_type_or_meta_type_id(self, tid: TypeId) -> Bool:
        return _is_type_or_meta_type_id_fn(self.arenas, tid)

    def _is_origin_type_id(
        self, tid: TypeId, unwrap_meta: Bool = False
    ) -> Bool:
        return _is_origin_type_id_fn(
            self.arenas,
            self.pg,
            self.import_resolved_target,
            tid,
            unwrap_meta,
        )

    def _is_type_alias_decl(
        mut self,
        mut diag: DiagnosticEngine,
        in_decl: DeclId,
        eff_site: FileSpan,
    ) raises -> Tuple[Bool, Optional[TypeId]]:
        var cur = in_decl
        var visited = Set[DeclId]()
        var steps = 0
        while steps < 16 and self.arenas.decls.is_valid_id(cur):
            steps += 1
            cur = unwrap_import_decl_cached(
                self.arenas.decls, self.import_resolved_target, cur
            )
            if not self.arenas.decls.is_valid_id(cur) or cur in visited:
                return (False, None)
            visited.add(cur)
            var e = self.arenas.decls.get_entry(cur).copy()
            if (
                e.kind == DeclKind.struct_decl
                or e.kind == DeclKind.enum_decl
                or e.kind == DeclKind.union_decl
                or e.kind == DeclKind.trait_decl
            ):
                return (
                    True,
                    self.arenas.types.intern(
                        TypeKind.struct_type(cur, SliceSpan.EMPTY)
                    ),
                )
            if e.kind != DeclKind.alias_decl:
                return (False, None)
            if not self.active_decls.contains(cur):
                if not self.arenas.decls.has_body(cur):
                    _ = self.materialize_decl_body(diag, cur, eff_site)
                if self.arenas.decls.has_body(cur):
                    if case .some(cv) = (
                        self.arenas.decls.get_body(cur).comptime_value
                    ):
                        var cv_cls = _classify_type_alias_comptime_value(
                            cv, True
                        )
                        if cv_cls[0] > 0:
                            return (True, cv_cls[1])
                        if cv_cls[0] < 0:
                            return (False, None)
            if cur in self.decl_ast_ref:
                var ast_ref = self.decl_ast_ref[cur]
                var ad_file_id = ast_ref[0]
                var ad_stmt_id = ast_ref[1]
                var ad_ast_idx = self.files.entries[Int(ad_file_id.raw)].ast_idx
                var ad_stmt_kind = (
                    self.files.asts[Int(ad_ast_idx)].get_stmt(ad_stmt_id).kind
                )
                if case .comptime_decl(cd_idx) = ad_stmt_kind:
                    var cd = self.files.asts[Int(ad_ast_idx)].get_comptime_decl(
                        cd_idx
                    )
                    var asig = self.resolve_decl_signature(diag, cur, eff_site)
                    var act_opt: Optional[
                        TypeId
                    ] = asig.type_id if asig.type_id.is_valid() else None
                    if cd.type_ann.is_valid():
                        return (
                            self._is_type_or_meta_type_id(asig.type_id),
                            act_opt,
                        )
                    if cd.init_expr.is_valid():
                        var u_init = self.files.asts[
                            Int(ad_ast_idx)
                        ].unwrap_parens(cd.init_expr)
                        if u_init.is_valid():
                            var ik = (
                                self.files.asts[Int(ad_ast_idx)]
                                .get_expr(u_init)
                                .kind
                            )
                            if case .decl_ref(rsym, _) = ik:
                                var rhits = self.lookup_in_scope_with_wildcards(
                                    diag, e.scope, rsym, eff_site
                                )
                                if len(rhits) == 0:
                                    rhits = self.lookup_prelude_symbol(
                                        diag, rsym
                                    )
                                if len(rhits) > 0:
                                    cur = rhits[0]
                                    continue
                                return (False, None)
                            elif case .subscript(sbase, _) = ik:
                                var sbu = self.files.asts[
                                    Int(ad_ast_idx)
                                ].unwrap_parens(sbase)
                                if sbu.is_valid():
                                    var sbk = (
                                        self.files.asts[Int(ad_ast_idx)]
                                        .get_expr(sbu)
                                        .kind
                                    )
                                    if case .decl_ref(sbsym, _) = sbk:
                                        if (
                                            sbsym
                                            == StringInterner.SYM_MLIR_ATTR
                                        ):
                                            return (False, None)
                                        var sbhits = (
                                            self.lookup_in_scope_with_wildcards(
                                                diag, e.scope, sbsym, eff_site
                                            )
                                        )
                                        if len(sbhits) == 0:
                                            sbhits = self.lookup_prelude_symbol(
                                                diag, sbsym
                                            )
                                        if len(sbhits) > 0:
                                            var sbd = unwrap_import_decl_cached(
                                                self.arenas.decls,
                                                self.import_resolved_target,
                                                sbhits[0],
                                            )
                                            if self.arenas.decls.is_valid_id(
                                                sbd
                                            ):
                                                var sbe = (
                                                    self.arenas.decls.get_entry(
                                                        sbd
                                                    ).copy()
                                                )
                                                if (
                                                    sbe.kind
                                                    == DeclKind.struct_decl
                                                    or sbe.kind
                                                    == DeclKind.enum_decl
                                                    or sbe.kind
                                                    == DeclKind.union_decl
                                                    or sbe.kind
                                                    == DeclKind.trait_decl
                                                ):
                                                    return (True, act_opt)
                                                if (
                                                    sbe.kind
                                                    == DeclKind.alias_decl
                                                ):
                                                    if not self.active_decls.contains(
                                                        sbd
                                                    ):
                                                        if not self.arenas.decls.has_body(
                                                            sbd
                                                        ):
                                                            _ = self.materialize_decl_body(
                                                                diag,
                                                                sbd,
                                                                eff_site,
                                                            )
                                                        if self.arenas.decls.has_body(
                                                            sbd
                                                        ):
                                                            if case .some(
                                                                scv
                                                            ) = self.arenas.decls.get_body(
                                                                sbd
                                                            ).comptime_value:
                                                                var scv_cls = _classify_type_alias_comptime_value(
                                                                    scv, False
                                                                )
                                                                if (
                                                                    scv_cls[0]
                                                                    > 0
                                                                ):
                                                                    return (
                                                                        True,
                                                                        act_opt,
                                                                    )
                                                                if (
                                                                    scv_cls[0]
                                                                    < 0
                                                                ):
                                                                    return (
                                                                        False,
                                                                        None,
                                                                    )
                                                    if (
                                                        sbe.source_kind
                                                        != DeclOriginSource.mojo_source
                                                    ):
                                                        var sbsig = self.resolve_decl_signature(
                                                            diag, sbd, eff_site
                                                        )
                                                        return (
                                                            self._is_type_or_meta_type_id(
                                                                sbsig.type_id
                                                            ),
                                                            act_opt,
                                                        )
                                                    cur = sbd
                                                    continue
                                    elif case .attr_ref(_, _, _) = sbk:
                                        var sbres = self._resolve_expr_for_cycles_and_type(
                                            diag,
                                            ad_file_id,
                                            ad_ast_idx,
                                            sbu,
                                            e.scope,
                                            eff_site,
                                        )
                                        if sbres[0]:
                                            var sbt = self.arenas.types.resolve_canonical(
                                                sbres[0].value()
                                            )
                                            if sbt.is_valid() and Int(
                                                sbt.raw
                                            ) < Int(self.arenas.types.count()):
                                                if case .struct_type(
                                                    _, _
                                                ) = self.arenas.types.get(
                                                    sbt
                                                ).kind:
                                                    return (True, act_opt)
                                return (False, None)
                            elif case .attr_ref(abase, amsym, _) = ik:
                                var abu = self.files.asts[
                                    Int(ad_ast_idx)
                                ].unwrap_parens(abase)
                                if abu.is_valid():
                                    if case .decl_ref(asym, _) = (
                                        self.files.asts[Int(ad_ast_idx)]
                                        .get_expr(abu)
                                        .kind
                                    ):
                                        var ahits = (
                                            self.lookup_in_scope_with_wildcards(
                                                diag, e.scope, asym, eff_site
                                            )
                                        )
                                        if len(ahits) > 0:
                                            var ad_mod = ahits[0]
                                            var imp_m = 0
                                            while (
                                                imp_m < 16
                                                and self.arenas.decls.is_valid_id(
                                                    ad_mod
                                                )
                                                and self.arenas.decls.get_entry(
                                                    ad_mod
                                                ).kind
                                                == DeclKind.import_decl
                                                and ad_mod
                                                not in self.import_resolved_module
                                            ):
                                                if case .some(ntd) = (
                                                    self.import_resolved_target.get(
                                                        ad_mod
                                                    )
                                                ):
                                                    ad_mod = ntd
                                                else:
                                                    break
                                                imp_m += 1
                                            var msig = (
                                                self.resolve_decl_signature(
                                                    diag, ad_mod, eff_site
                                                )
                                            )
                                            if msig.members_scope.is_valid():
                                                var mhits = self.lookup_in_scope_with_wildcards(
                                                    diag,
                                                    msig.members_scope,
                                                    amsym,
                                                    eff_site,
                                                )
                                                if len(mhits) > 0:
                                                    cur = mhits[0]
                                                    continue
                                return (False, None)
                            else:
                                return (False, None)
            var fsig = self.resolve_decl_signature(diag, cur, eff_site)
            if fsig.type_id.is_valid() and self._is_type_or_meta_type_id(
                fsig.type_id
            ):
                return (True, fsig.type_id)
            return (False, None)
        return (False, None)

    def _is_scalar_int_or_bool_type_id(self, tid: TypeId) -> Bool:
        return _is_scalar_int_or_bool_type_id_fn(
            self.arenas, self.pg, self.import_resolved_target, tid
        )

    @inline(.never)
    def _classify_mlir_dyn_arg_attr_ref(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        attr_b: ExprId,
        attr_m: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut res_t_override: Optional[TypeId],
        mut iv_opt: Optional[Int64],
        mut is_non_t: Bool,
        mut is_dt: Bool,
        mut is_orig: Bool,
        mut reject_origin_type_alias: Bool,
    ) raises:
        if attr_m == StringInterner.SYM_VALUES:
            var ab_u = self.files.asts[Int(ast_idx)].unwrap_parens(attr_b)
            var pl_elem_o = self._param_list_elem_type_for_expr(
                diag,
                file_id,
                ast_idx,
                ab_u,
                scope,
                eff_site,
            )
            if pl_elem_o:
                res_t_override = self.arenas.types.intern(
                    TypeKind.param_list_type(pl_elem_o.value())
                )
            else:
                var ab_res = self._resolve_expr_for_cycles_and_type(
                    diag,
                    file_id,
                    ast_idx,
                    ab_u,
                    scope,
                    eff_site,
                )
                var ab_is_tl = False
                if ab_res[0]:
                    var ab_c = self.arenas.types.resolve_canonical(
                        ab_res[0].value()
                    )
                    if ab_c.is_valid() and Int(ab_c.raw) < Int(
                        self.arenas.types.count()
                    ):
                        if case .struct_type(
                            ab_sd_r, _
                        ) = self.arenas.types.get(ab_c).kind:
                            var ab_sdu = unwrap_import_decl_cached(
                                self.arenas.decls,
                                self.import_resolved_target,
                                ab_sd_r,
                            )
                            var ab_k = self.arenas.std_symbols.kind_of_decl(
                                ab_sdu
                            )
                            if (
                                ab_k == StdSymbolKind.type_list
                                or ab_k == StdSymbolKind.parameter_list
                            ):
                                ab_is_tl = True
                if not ab_is_tl and ab_u.is_valid():
                    var ab_uk = (
                        self.files.asts[Int(ast_idx)].get_expr(ab_u).kind
                    )
                    var ab_call_e = ExprId.INVALID
                    if case .call(_, _) = ab_uk:
                        ab_call_e = ab_u
                    elif case .attr_ref(_, ab_am, _) = ab_uk:
                        var ab_am_c: UInt32 = ab_am
                        var am_hits = self.lookup_in_scope_with_wildcards(
                            diag, scope, ab_am_c, eff_site
                        )
                        if len(am_hits) > 0:
                            var am_d = self._unwrap_import_resolving(
                                diag, am_hits[0], eff_site
                            )
                            if (
                                self.arenas.decls.is_valid_id(am_d)
                                and self.arenas.decls.get_entry(am_d).kind
                                == DeclKind.alias_decl
                            ):
                                if case .some(cd_tl) = (
                                    _lookup_comptime_decl_ast(
                                        self.files,
                                        self.decl_ast_ref,
                                        am_d,
                                    )
                                ):
                                    if cd_tl[0] == ast_idx:
                                        ab_call_e = self.files.asts[
                                            Int(ast_idx)
                                        ].unwrap_parens(cd_tl[1].init_expr)
                    if ab_call_e.is_valid():
                        var ab_ce_opt = ExprId.INVALID
                        if case .call(ab_ce, _) = (
                            self.files.asts[Int(ast_idx)]
                            .get_expr(ab_call_e)
                            .kind
                        ):
                            ab_ce_opt = ab_ce
                        if ab_ce_opt.is_valid():
                            var ab_cu = self.files.asts[
                                Int(ast_idx)
                            ].unwrap_parens(ab_ce_opt)
                            if ab_cu.is_valid():
                                var ab_head = ab_cu
                                if case .subscript(ab_sb, _) = (
                                    self.files.asts[Int(ast_idx)]
                                    .get_expr(ab_cu)
                                    .kind
                                ):
                                    ab_head = self.files.asts[
                                        Int(ast_idx)
                                    ].unwrap_parens(ab_sb)
                                if ab_head.is_valid():
                                    if case .attr_ref(ab_tb, _, _) = (
                                        self.files.asts[Int(ast_idx)]
                                        .get_expr(ab_head)
                                        .kind
                                    ):
                                        var ab_tbu = self.files.asts[
                                            Int(ast_idx)
                                        ].unwrap_parens(ab_tb)
                                        if ab_tbu.is_valid():
                                            if case .decl_ref(ab_tsym, _) = (
                                                self.files.asts[Int(ast_idx)]
                                                .get_expr(ab_tbu)
                                                .kind
                                            ):
                                                var ab_tsym_c: UInt32 = ab_tsym
                                                var ab_thits = self.lookup_in_scope_with_wildcards(
                                                    diag,
                                                    scope,
                                                    ab_tsym_c,
                                                    eff_site,
                                                )
                                                if len(ab_thits) == 0:
                                                    ab_thits = self.lookup_prelude_symbol(
                                                        diag,
                                                        ab_tsym_c,
                                                    )
                                                if len(ab_thits) > 0:
                                                    var ab_td = self._unwrap_import_resolving(
                                                        diag,
                                                        ab_thits[0],
                                                        eff_site,
                                                    )
                                                    var ab_tk = self.arenas.std_symbols.kind_of_decl(
                                                        ab_td
                                                    )
                                                    if (
                                                        ab_tk
                                                        == StdSymbolKind.type_list
                                                        or ab_tk
                                                        == StdSymbolKind.parameter_list
                                                    ):
                                                        ab_is_tl = True
                if ab_is_tl:
                    res_t_override = self.arenas.types.intern(
                        TypeKind.param_list_type(self.arenas.types.type_type())
                    )

    @inline(.never)
    def _classify_mlir_dyn_arg_decl_ref(
        mut self,
        mut diag: DiagnosticEngine,
        asym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut res_t_override: Optional[TypeId],
        mut iv_opt: Optional[Int64],
        mut is_non_t: Bool,
        mut is_dt: Bool,
        mut is_orig: Bool,
        mut reject_origin_type_alias: Bool,
    ) raises:
        var ahits = self.lookup_in_scope_with_wildcards(
            diag, scope, asym, eff_site
        )
        if len(ahits) == 0:
            ahits = self.lookup_prelude_symbol(diag, asym)
        if len(ahits) > 0:
            var ad = unwrap_import_decl_cached(
                self.arenas.decls,
                self.import_resolved_target,
                ahits[0],
            )
            if self.arenas.decls.is_valid_id(ad):
                var ae = self.arenas.decls.get_entry(ad).copy()
                if ae.kind == DeclKind.alias_decl:
                    var got_cv = False
                    if not self.active_decls.contains(ad):
                        if not self.arenas.decls.has_body(ad):
                            _ = self.materialize_decl_body(diag, ad, eff_site)
                        if self.arenas.decls.has_body(ad):
                            if case .some(cv) = (
                                self.arenas.decls.get_body(ad).comptime_value
                            ):
                                got_cv = True
                                _classify_mlir_comptime_value(
                                    self.arenas,
                                    self.pg,
                                    self.import_resolved_target,
                                    cv,
                                    iv_opt,
                                    is_non_t,
                                    is_dt,
                                    is_orig,
                                    reject_origin_type_alias,
                                )
                    if not got_cv:
                        if case .some(cd_info_m) = (
                            _lookup_comptime_decl_ast(
                                self.files,
                                self.decl_ast_ref,
                                ad,
                            )
                        ):
                            var ad_ast_idx = cd_info_m[0]
                            var cd = cd_info_m[1]
                            var asig = self.resolve_decl_signature(
                                diag, ad, eff_site
                            )
                            var act = TypeId.INVALID
                            if asig.type_id.is_valid():
                                act = self.arenas.types.resolve_canonical(
                                    asig.type_id
                                )
                            if (
                                cd.type_ann.is_valid()
                                and act.is_valid()
                                and Int(act.raw)
                                < Int(self.arenas.types.count())
                            ):
                                _classify_mlir_decl_type_ann(
                                    self.arenas,
                                    self.pg,
                                    self.import_resolved_target,
                                    act,
                                    is_dt,
                                    is_orig,
                                    is_non_t,
                                    res_t_override,
                                )
                            elif cd.init_expr.is_valid():
                                _classify_mlir_init_expr_literal(
                                    self.arenas,
                                    self.files.asts[Int(ad_ast_idx)],
                                    cd.init_expr,
                                    iv_opt,
                                    is_non_t,
                                    res_t_override,
                                )
                                if (
                                    not is_non_t
                                    and act.is_valid()
                                    and Int(act.raw)
                                    < Int(self.arenas.types.count())
                                ):
                                    var ta_info = self._is_type_alias_decl(
                                        diag, ad, eff_site
                                    )
                                    if ta_info[0]:
                                        var ta_tid = ta_info[
                                            1
                                        ].value() if ta_info[1] else act
                                        if self._is_origin_type_id(
                                            ta_tid,
                                            unwrap_meta=True,
                                        ):
                                            is_non_t = True
                                            is_orig = False
                                            reject_origin_type_alias = True
                                    else:
                                        _classify_mlir_non_type_alias_act(
                                            self.arenas,
                                            self.pg,
                                            self.import_resolved_target,
                                            act,
                                            is_dt,
                                            is_orig,
                                            is_non_t,
                                        )
                elif (
                    ae.kind == DeclKind.param_decl
                    or ae.kind == DeclKind.var_decl
                ):
                    var asig = self.resolve_decl_signature(diag, ad, eff_site)
                    if asig.type_id.is_valid():
                        var act = self.arenas.types.resolve_canonical(
                            asig.type_id
                        )
                        if act.is_valid() and Int(act.raw) < Int(
                            self.arenas.types.count()
                        ):
                            _classify_mlir_decl_type_ann(
                                self.arenas,
                                self.pg,
                                self.import_resolved_target,
                                act,
                                is_dt,
                                is_orig,
                                is_non_t,
                                res_t_override,
                            )

    @inline(.never)
    def _resolve_mlir_dyn_arg(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        arg_expr: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
        mut dargs: List[DynamicMlirArgInfo],
        mut has_unresolved_dyn: Bool,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var ares = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, arg_expr, scope, eff_site
        )
        if ares[1]:
            return (None, ares[1])
        var u = self.files.asts[Int(ast_idx)].unwrap_parens(arg_expr)
        var is_non_t = False
        var iv_opt: Optional[Int64] = None
        var is_dt = False
        var is_orig = False
        var reject_origin_type_alias = False
        var res_t_override = ares[0]
        var u_chk = u
        var u_unwrap = ExprId.INVALID
        if u_chk.is_valid():
            var u_ck = self.files.asts[Int(ast_idx)].get_expr(u_chk).kind
            if case .magic_call(mc_k, mc_args) = u_ck:
                if mc_k == AstMagicKind.magic_type_of:
                    var mc_v = _snapshot_ast_call_args_fn(
                        self.files.asts[Int(ast_idx)], mc_args
                    )
                    if len(mc_v) == 1:
                        u_unwrap = self.files.asts[Int(ast_idx)].unwrap_parens(
                            mc_v[0].value
                        )
            elif case .call(tc_cal, tc_args) = u_ck:
                var tc_cu = self.files.asts[Int(ast_idx)].unwrap_parens(tc_cal)
                if tc_cu.is_valid():
                    if case .decl_ref(tc_sym, _) = (
                        self.files.asts[Int(ast_idx)].get_expr(tc_cu).kind
                    ):
                        var tc_sym_c: UInt32 = tc_sym
                        if is_builtin_type_of_callee(
                            self.arenas,
                            self.pg,
                            self.import_resolved_target,
                            scope,
                            tc_sym_c,
                        ):
                            var tc_v = _snapshot_ast_call_args_fn(
                                self.files.asts[Int(ast_idx)],
                                tc_args,
                            )
                            if len(tc_v) == 1:
                                u_unwrap = self.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(tc_v[0].value)
        if u_unwrap.is_valid():
            if case .attr_ref(_, u_am, _) = (
                self.files.asts[Int(ast_idx)].get_expr(u_unwrap).kind
            ):
                if u_am == StringInterner.SYM_VALUES:
                    u_chk = u_unwrap
        if u_chk.is_valid():
            var ak = self.files.asts[Int(ast_idx)].get_expr(u_chk).kind
            if case .int_lit(iv, _, _) = ak:
                iv_opt = Int64(iv)
                is_non_t = True
                res_t_override = self.arenas.types.intern(
                    TypeKind.pop_int_literal_type()
                )
            elif case .string_lit(_, _) = ak:
                is_non_t = True
            elif case .bool_lit(_) = ak:
                is_non_t = True
            elif case .float_lit(_) = ak:
                is_non_t = True
            elif case .list_lit(_) = ak:
                is_non_t = True
            elif case .unary_op(uop_m, uin_m) = ak:
                if uop_m == AstUnaryOp.invert:
                    var uin_res = self._resolve_expr_for_cycles_and_type(
                        diag,
                        file_id,
                        ast_idx,
                        uin_m,
                        scope,
                        eff_site,
                    )
                    if uin_res[0]:
                        res_t_override = uin_res[0]
                    if not res_t_override:
                        res_t_override = self.arenas.types.intern(
                            TypeKind.param_list_type(
                                self.arenas.types.type_type()
                            )
                        )
                else:
                    is_non_t = True
            elif case .binary_op(bop, _, _) = ak:
                if bop != AstBinaryOp.bit_and:
                    is_non_t = True
            elif case .attr_ref(attr_b, attr_m, _) = ak:
                self._classify_mlir_dyn_arg_attr_ref(
                    diag,
                    file_id,
                    ast_idx,
                    attr_b,
                    attr_m,
                    scope,
                    eff_site,
                    res_t_override,
                    iv_opt,
                    is_non_t,
                    is_dt,
                    is_orig,
                    reject_origin_type_alias,
                )
            elif case .decl_ref(asym, _) = ak:
                self._classify_mlir_dyn_arg_decl_ref(
                    diag,
                    asym,
                    scope,
                    eff_site,
                    res_t_override,
                    iv_opt,
                    is_non_t,
                    is_dt,
                    is_orig,
                    reject_origin_type_alias,
                )
        dargs.append(
            _refine_mlir_dyn_arg_type_override(
                self.arenas,
                self.pg,
                self.import_resolved_target,
                res_t_override,
                iv_opt,
                reject_origin_type_alias,
                is_non_t,
                is_dt,
                is_orig,
                has_unresolved_dyn,
            )
        )
        return (None, None)

    def _resolve_mlir_type_subscript_in_type_pos(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[Optional[TypeId], Optional[DiagId]]:
        var aview = self.files.asts[Int(ast_idx)].view_call_args(args_span)
        var n_args = len(aview)
        if n_args == 0:
            var did = diag.emit(
                "invalid-mlir-type",
                eff_site,
                "mlir magic expanded to an empty string",
            )
            return (None, did)
        var frag_res = _extract_mlir_static_fragments(
            self.files.asts[Int(ast_idx)], self.arenas.interner, args_span
        )
        var args = frag_res[0].copy()
        var frags = frag_res[1].copy()
        var all_static = frag_res[2]
        if all_static:
            var full_str = String("")
            for i in range(n_args):
                full_str += frags[i].value()
            if case .some(mtid) = resolve_mlir_primitive_type(
                full_str, self.arenas.types, self.arenas.interner
            ):
                return (mtid, None)
            var did = diag.emit(
                "invalid-mlir-type",
                eff_site,
                "invalid MLIR type: " + full_str,
            )
            return (None, did)
        if frags[0]:
            var head = frags[0].value()
            if not is_valid_mlir_type_head(head):
                var did = diag.emit(
                    "invalid-mlir-type",
                    eff_site,
                    "invalid MLIR type: " + head,
                )
                return (None, did)
            var dargs = List[DynamicMlirArgInfo](capacity=n_args)
            var label = String("")
            var has_unresolved_dyn = False
            for i in range(n_args):
                if frags[i]:
                    label += frags[i].value()
                    dargs.append(
                        DynamicMlirArgInfo(
                            True,
                            frags[i].value(),
                            None,
                            False,
                            None,
                            False,
                            False,
                            False,
                        )
                    )
                else:
                    var dr = self._resolve_mlir_dyn_arg(
                        diag,
                        file_id,
                        ast_idx,
                        args[i],
                        scope,
                        eff_site,
                        dargs,
                        has_unresolved_dyn,
                    )
                    if dr[1]:
                        return dr
                    label += "<expr>"
            return _finalize_dynamic_mlir_type(
                self.arenas,
                diag,
                self.deferred_mlir_type_checks,
                dargs,
                label,
                has_unresolved_dyn,
                file_id,
                ast_idx,
                expr_id,
                scope,
                eff_site,
            )
        if n_args == 1:
            var ares = self._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, args[0], scope, eff_site
            )
            if ares[1]:
                return (None, ares[1])
            if ares[0]:
                return (ares[0], None)
        var did = diag.emit(
            "invalid-mlir-type",
            eff_site,
            "invalid MLIR type subscript expression",
        )
        return (None, did)

    def _lower_inferred_attr_for_param_type(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        expr_id: ExprId,
        ptid: TypeId,
        use_site: FileSpan,
    ) -> ParamExprId:
        if not expr_id.is_valid() or not ptid.is_valid():
            return ParamExprId.INVALID
        var pt_c = self.arenas.types.resolve_canonical(ptid)
        if pt_c.is_valid() and Int(pt_c.raw) < Int(self.arenas.types.count()):
            if case .struct_type(psd_r, _) = self.arenas.types.get(pt_c).kind:
                var psd = psd_r
                try:
                    psd = self._unwrap_import_resolving(diag, psd_r, use_site)
                except:
                    pass
                if self.arenas.decls.is_valid_id(
                    psd
                ) and not self.active_decls.contains(psd):
                    if not self.arenas.decls.has_signature(psd):
                        try:
                            _ = self.resolve_decl_signature(diag, psd, use_site)
                        except:
                            pass
                    if not self.arenas.decls.has_body(psd):
                        try:
                            _ = self.materialize_decl_body(diag, psd, use_site)
                        except:
                            pass
        return _lower_inferred_attr_default_pe(
            self.arenas,
            self.pg,
            self.files,
            self.import_resolved_target,
            ast_idx,
            expr_id,
            ptid,
        )

    def _normalize_struct_subscript_args(
        mut self,
        mut diag: DiagnosticEngine,
        base_decl: DeclId,
        arg_pids: List[ParamExprId],
        arg_kws: List[UInt32],
        eff_site: FileSpan,
        base_pspan: SliceSpan = SliceSpan.EMPTY,
        fill_trailing_ellipsis: Bool = False,
        arg_unpacked: List[Bool] = List[Bool](),
    ) -> List[ParamExprId]:
        var eff_opt = _should_skip_struct_sub_norm(
            self.arenas, self.import_resolved_target, base_decl, arg_pids
        )
        if not eff_opt:
            return arg_pids.copy()
        var eff_decl = eff_opt.value()
        if not self.arenas.decls.has_signature(
            eff_decl
        ) and not self.active_decls.contains(eff_decl):
            try:
                _ = self.resolve_decl_signature(diag, eff_decl, eff_site)
            except:
                return arg_pids.copy()
        return merge_partial_struct_subscript_args(
            self.arenas,
            self.pg,
            self.import_resolved_target,
            eff_decl,
            base_pspan,
            arg_pids,
            arg_kws,
            fill_trailing_ellipsis=fill_trailing_ellipsis,
            arg_unpacked=arg_unpacked,
        )

    def _classify_float_or_simd_type(self, tid: TypeId) -> Tuple[Bool, Bool]:
        return _classify_float_or_simd_type_fn(
            self.arenas, self.pg, self.import_resolved_target, tid
        )

    def _classify_param_expr_float_or_simd(
        self, pid: ParamExprId
    ) -> Tuple[Bool, Bool]:
        return _classify_param_expr_float_or_simd_fn(
            self.arenas, self.pg, self.import_resolved_target, pid
        )

    def _resolve_param_ref_expr(
        mut self, param_decl: DeclId, param_tid: TypeId
    ) -> ParamExprId:
        return _resolve_param_ref_expr_fn(
            self.arenas,
            self.pg,
            self.import_resolved_target,
            self.param_scope_stack,
            param_decl,
            param_tid,
        )

    def _validate_ast_param_or_arg_list(
        mut self,
        mut diag: DiagnosticEngine,
        specs: List[AstParamSpec],
        is_param_list: Bool,
    ) -> Optional[DiagId]:
        return _validate_ast_param_or_arg_list_fn(
            self.arenas, diag, specs, is_param_list
        )

    def _prepare_origin_scope(
        mut self, mut diag: DiagnosticEngine, scope: ScopeId, use_site: FileSpan
    ) -> ScopeId:
        var cur = scope
        var steps = 0
        var max_steps = Int(self.arenas.scopes.count()) + 1
        while cur.is_valid() and steps < max_steps:
            try:
                self._expand_scope_wildcards(diag, cur, use_site)
            except:
                pass
            cur = self.arenas.scopes.lexical_parent_of(cur)
            steps += 1
        if not self._prelude_checked and not self.pg.disable_prebuilt_packages:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        return self._prelude_scope

    def _pre_resolve_origin_expr_imports(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
        depth: Int = 0,
    ):
        if depth > 4 or not expr_id.is_valid():
            return
        var syms = List[UInt32]()
        _collect_origin_expr_syms(self.files, Int(ast_idx), expr_id, syms)
        for i in range(len(syms)):
            var sym_v = syms[i]
            var hits: List[DeclId]
            try:
                hits = self.lookup_in_scope_with_wildcards(
                    diag, scope, sym_v, use_site
                )
            except:
                hits = self.arenas.scopes.lookup_lexical(scope, sym_v)
            if len(hits) == 0:
                hits = self.lookup_prelude_symbol(diag, sym_v)
            if len(hits) == 0:
                var cur_sc_f = scope
                for _ in range(16):
                    if not cur_sc_f.is_valid() or Int(cur_sc_f.raw) >= len(
                        self.arenas.scopes._scopes
                    ):
                        break
                    var own_f = self.arenas.scopes._scopes[
                        Int(cur_sc_f.raw)
                    ].owner_decl
                    if self.arenas.decls.is_valid_id(own_f):
                        var ok_f = self.arenas.decls.get_entry(own_f).kind
                        if (
                            ok_f == DeclKind.struct_decl
                            or ok_f == DeclKind.enum_decl
                            or ok_f == DeclKind.union_decl
                        ) and self.arenas.decls.has_signature(own_f):
                            var oms_f = self.arenas.decls.get_signature(
                                own_f
                            ).members_scope
                            if oms_f.is_valid():
                                var fhits_o = self.arenas.scopes.lookup_local(
                                    oms_f, sym_v
                                )
                                if len(fhits_o) > 0:
                                    hits = fhits_o^
                                    break
                    cur_sc_f = self.arenas.scopes.lexical_parent_of(cur_sc_f)
            if len(hits) == 0:
                continue
            var td = hits[0]
            try:
                self._unwrap_import_decl_for_sig(
                    diag, td, DeclId.INVALID, use_site
                )
            except:
                pass
            if not self.arenas.decls.is_valid_id(td):
                continue
            var te = self.arenas.decls.get_entry(td).copy()
            if (
                te.kind == DeclKind.field_decl
                and not self.arenas.decls.has_signature(td)
                and not self.active_decls.contains(td)
            ):
                try:
                    _ = self.resolve_decl_signature(diag, td, use_site)
                except:
                    pass
                continue
            if te.kind != DeclKind.alias_decl or self.active_decls.contains(td):
                continue
            if (
                te.source_kind != DeclOriginSource.mojo_source
                and not self.arenas.decls.has_body(td)
            ):
                try:
                    _ = self.materialize_decl_body(diag, td, use_site)
                except:
                    pass
            elif te.source_kind == DeclOriginSource.mojo_source:
                if case .some(aref) = self.decl_ast_ref.find(td):
                    if self.files.has_file(aref[0]):
                        var a_ai = self.files.entries[Int(aref[0].raw)].ast_idx
                        if a_ai != 0xFFFF_FFFF and Int(a_ai) < len(
                            self.files.asts
                        ):
                            var ask = (
                                self.files.asts[Int(a_ai)]
                                .get_stmt(aref[1])
                                .kind
                            )
                            if case .comptime_decl(cd_i) = ask:
                                var ie = (
                                    self.files.asts[Int(a_ai)]
                                    .get_comptime_decl(cd_i)
                                    .init_expr
                                )
                                if ie.is_valid():
                                    self._pre_resolve_origin_expr_imports(
                                        diag,
                                        a_ai,
                                        ie,
                                        te.scope,
                                        te.span,
                                        depth + 1,
                                    )

    def lower_and_validate_access_sets(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: Int,
        fn_scope: ScopeId,
        fn_decl: DeclId,
        parent_type_decl: DeclId,
        tp_specs: List[FnParamSpec],
        ap_specs: List[FnParamSpec],
        arg_decls: List[DeclId],
        access_specs: SliceSpan,
        emit_diags: Bool = True,
    ) -> Tuple[SliceSpan, Optional[FileSpan]]:
        """Resolves, validates, and lowers `__accesses(...)` clauses into
        alpha-invariant `SliceSpan[OriginAccessSetEntry]` (`Signatures.cpp:2931-3109`).
        """
        if access_specs.is_empty():
            return (SliceSpan.EMPTY, None)
        var pscope = self._prepare_origin_scope(
            diag, fn_scope, FileSpan.INVALID
        )
        return lower_and_validate_ast_access_sets(
            self.arenas,
            self.pg,
            self.files,
            self.import_resolved_target,
            self.fn_arg_decls,
            self.fn_arg_convs,
            self.decl_ast_ref,
            self.parametric_interior_origins,
            pscope,
            diag,
            file_id,
            ast_idx,
            fn_scope,
            fn_decl,
            parent_type_decl,
            tp_specs,
            ap_specs,
            arg_decls,
            self.arg_ref_origins,
            access_specs,
            emit_diags,
            self.strict_generic_exclusivity,
        )

    def _lower_ast_to_origin_id(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
        depth: Int = 0,
        emit_invalid_diag: Bool = False,
    ) -> OriginId:
        var pscope = self._prepare_origin_scope(diag, scope, use_site)
        self._pre_resolve_origin_expr_imports(
            diag, ast_idx, expr_id, scope, use_site
        )
        if (
            emit_invalid_diag
            and depth == 0
            and pscope.is_valid()
            and expr_id.is_valid()
            and Int(ast_idx) < len(self.files.asts)
        ):
            var eu_o = self.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
            if eu_o.is_valid():
                if case .decl_ref(osym_r, _) = (
                    self.files.asts[Int(ast_idx)].get_expr(eu_o).kind
                ):
                    var osym: UInt32 = osym_r
                    var ohits = self.arenas.scopes.lookup_lexical(scope, osym)
                    if len(ohits) > 0:
                        var od = unwrap_import_decl_cached(
                            self.arenas.decls,
                            self.import_resolved_target,
                            ohits[0],
                        )
                        if self.arenas.decls.is_valid_id(
                            od
                        ) and not self.is_std_package_decl(od):
                            var ok = self.arenas.decls.get_entry(od).kind
                            if (
                                ok == DeclKind.struct_decl
                                or ok == DeclKind.enum_decl
                                or ok == DeclKind.union_decl
                                or ok == DeclKind.trait_decl
                            ):
                                var onm = String(
                                    self.arenas.interner.resolve_ref(osym)
                                )
                                var osp = (
                                    self.files.asts[Int(ast_idx)]
                                    .get_expr(eu_o)
                                    .span
                                )
                                _ = diag.emit(
                                    "invalid-origin",
                                    osp if osp.file.is_valid() else use_site,
                                    String("'", onm, "' is not a valid origin"),
                                )
        return _low_o_impl(
            self.arenas,
            self.pg,
            self.files,
            self.import_resolved_target,
            self.fn_arg_decls,
            self.fn_arg_convs,
            self.decl_ast_ref,
            self.parametric_interior_origins,
            pscope,
            _OLCtx(file_id, Int(ast_idx), scope, use_site),
            expr_id,
            depth,
        )

    def _param_list_elem_type_for_expr(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
    ) raises -> Optional[TypeId]:
        if not expr_id.is_valid():
            return None
        var cur = self.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
        if not cur.is_valid():
            return None
        var node = self.files.asts[Int(ast_idx)].get_expr(cur)
        if case .decl_ref(sym, _) = node.kind:
            var hits = self.lookup_in_scope_with_wildcards(
                diag, scope, sym, use_site
            )
            if len(hits) > 0:
                var td = hits[0]
                if td in self.variadic_param_decls:
                    if self.arenas.decls.has_signature(td):
                        return self.arenas.decls.get_signature(td).type_id
                    return self.arenas.types.type_type()
                if self.arenas.decls.has_signature(td):
                    var t = self.arenas.types.resolve_canonical(
                        self.arenas.decls.get_signature(td).type_id
                    )
                    if t.is_valid() and Int(t.raw) < Int(
                        self.arenas.types.count()
                    ):
                        if case .param_list_type(inner) = (
                            self.arenas.types.get(t).kind
                        ):
                            return inner
        var tres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, cur, scope, use_site
        )
        if tres[0]:
            var t = self.arenas.types.resolve_canonical(tres[0].value())
            if t.is_valid() and Int(t.raw) < Int(self.arenas.types.count()):
                if case .param_list_type(inner) = self.arenas.types.get(t).kind:
                    return inner
        return None

    def _wrap_variadic_kw_arg_type(
        mut self,
        mut diag: DiagnosticEngine,
        elem_tid: TypeId,
        use_site: FileSpan,
    ) -> TypeId:
        """Wraps a `**kwargs: V` value type `V` in `std.collections.dict.StringDict[V]`
        (falling back to `OwnedKwargsDict[V]` if present)."""
        var ec = self.arenas.types.resolve_canonical(elem_tid)
        if ec.is_valid() and Int(ec.raw) < Int(self.arenas.types.count()):
            if case .struct_type(esd_r, _) = self.arenas.types.get(ec).kind:
                var esd = esd_r
                try:
                    self._unwrap_import_decl_for_sig(
                        diag, esd, DeclId.INVALID, use_site
                    )
                except:
                    pass
                if StdSymbols.is_kwargs_dict_kind(
                    self.arenas.std_symbols.kind_of_decl(esd)
                ):
                    return elem_tid
        var dict_decl = DeclId.INVALID
        try:
            var path_sd: List[String] = ["collections", "dict", "StringDict"]
            if case .some(sd_d) = self.lookup_user_symbol_path(
                diag, "std", path_sd
            ):
                var sd_u = sd_d
                self._unwrap_import_decl_for_sig(
                    diag, sd_u, DeclId.INVALID, use_site
                )
                if (
                    self.arenas.decls.is_valid_id(sd_u)
                    and self.arenas.decls.get_entry(sd_u).kind
                    == DeclKind.struct_decl
                ):
                    dict_decl = sd_u
        except:
            pass
        if not dict_decl.is_valid():
            try:
                var path_ok: List[String] = [
                    "collections",
                    "dict",
                    "OwnedKwargsDict",
                ]
                if case .some(ok_d) = self.lookup_user_symbol_path(
                    diag, "std", path_ok
                ):
                    var ok_u = ok_d
                    self._unwrap_import_decl_for_sig(
                        diag, ok_u, DeclId.INVALID, use_site
                    )
                    if (
                        self.arenas.decls.is_valid_id(ok_u)
                        and self.arenas.decls.get_entry(ok_u).kind
                        == DeclKind.struct_decl
                    ):
                        dict_decl = ok_u
            except:
                pass
        if dict_decl.is_valid():
            var p_elem = self.arenas.param_exprs.make_type(elem_tid)
            var p_list: List[ParamExprId] = [p_elem]
            var pspan = self.arenas.types.intern_param_slice(ImmSpan(p_list))
            return self.arenas.types.intern(
                TypeKind.struct_type(dict_decl, pspan)
            )
        _ = use_site
        return elem_tid

    def _extract_call_return_type(mut self, sig_tid: TypeId) -> TypeId:
        return _extract_call_return_type_fn(self.arenas, sig_tid)

    def _record_ast_annotations(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        file_id: FileId,
        ast_idx: UInt32,
        dec_exprs: List[ExprId],
        scope: ScopeId,
        use_site: FileSpan,
    ) raises:
        for di in range(len(dec_exprs)):
            var dcur = self.files.asts[Int(ast_idx)].unwrap_parens(
                dec_exprs[di]
            )
            if not dcur.is_valid():
                continue
            if case .call(callee, args_span) = (
                self.files.asts[Int(ast_idx)].get_expr(dcur).kind
            ):
                var callee_c = callee
                var args_span_c = args_span
                var ccur = self.files.asts[Int(ast_idx)].unwrap_parens(callee_c)
                if not ccur.is_valid():
                    continue
                if case .decl_ref(dsym, _) = (
                    self.files.asts[Int(ast_idx)].get_expr(ccur).kind
                ):
                    if self.arenas.interner.resolve_ref(dsym) != "__annotation":
                        continue
                    var cargs = _snapshot_ast_call_args_fn(
                        self.files.asts[Int(ast_idx)], args_span_c
                    )
                    var ann_items = List[Tuple[TypeId, ParamExprId]]()
                    for ai in range(len(cargs)):
                        var a_expr = cargs[ai].value
                        var a_res = self._lower_ast_to_param_expr(
                            diag,
                            file_id,
                            ast_idx,
                            a_expr,
                            scope,
                            cargs[ai].span,
                        )
                        var val_pe = a_res[0]
                        var ty_id = self.arenas.types.type_type()
                        if val_pe.is_valid() and Int(val_pe.raw) < len(
                            self.arenas.param_exprs.nodes
                        ):
                            ty_id = _annotation_val_pe_type_id(
                                self.arenas, val_pe
                            )
                        else:
                            var tr = self._resolve_expr_for_cycles_and_type(
                                diag, file_id, ast_idx, a_expr, scope, use_site
                            )
                            if tr[0]:
                                ty_id = tr[0].value()
                                val_pe = self.arenas.param_exprs.make_type(
                                    ty_id
                                )
                        if val_pe.is_valid():
                            ann_items.append((ty_id, val_pe))
                    if len(ann_items) > 0:
                        ref bucket = self.decl_annotations.setdefault(
                            decl, List[Tuple[TypeId, ParamExprId]]()
                        )
                        for ai in range(len(ann_items)):
                            bucket.append(ann_items[ai])

    def _ast_expr_is_type_expr(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
        depth: Int = 0,
    ) raises -> Bool:
        if depth > 8 or not expr_id.is_valid():
            return False
        var cur = self.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
        if not cur.is_valid():
            return False
        match self.files.asts[Int(ast_idx)].get_expr(cur).kind:
            case .self_type_lit() | .fn_type(_):
                return True
            case .decl_ref(sym, _):
                var sym_u: UInt32 = sym
                if sym_u == StringInterner.SYM_MLIR_TYPE:
                    return True
                var hits = self.lookup_in_scope_with_wildcards(
                    diag, scope, sym_u, use_site
                )
                if len(hits) == 0:
                    hits = self.lookup_prelude_symbol(diag, sym_u)
                if len(hits) == 0:
                    return False
                var td = hits[0]
                self._unwrap_import_decl_for_sig(
                    diag, td, DeclId.INVALID, use_site
                )
                if not self.arenas.decls.is_valid_id(td):
                    return False
                var te = self.arenas.decls.get_entry(td).copy()
                if (
                    te.kind == DeclKind.struct_decl
                    or te.kind == DeclKind.enum_decl
                    or te.kind == DeclKind.union_decl
                    or te.kind == DeclKind.trait_decl
                ):
                    return True
                if te.kind == DeclKind.alias_decl:
                    var tsig = self.resolve_decl_signature(diag, td, use_site)
                    if tsig.type_id.is_valid() and Int(tsig.type_id.raw) < Int(
                        self.arenas.types.count()
                    ):
                        var tct = self.arenas.types.resolve_canonical(
                            tsig.type_id
                        )
                        if tct.is_valid() and Int(tct.raw) < Int(
                            self.arenas.types.count()
                        ):
                            if case .meta_type(_) = self.arenas.types.get(
                                tct
                            ).kind:
                                return True
                            if case .generator_type(_, gb_t, _) = (
                                self.arenas.types.get(tct).kind
                            ):
                                var gbc = self.arenas.types.resolve_canonical(
                                    gb_t
                                )
                                if gbc.is_valid() and Int(gbc.raw) < Int(
                                    self.arenas.types.count()
                                ):
                                    if case .meta_type(_) = (
                                        self.arenas.types.get(gbc).kind
                                    ):
                                        return True
                        if self.is_std_package_decl(td):
                            var td_nm = self.arenas.interner.resolve_ref(
                                te.name_sym
                            )
                            if td_nm == "platform_type_map":
                                return True
                    if te.source_kind == DeclOriginSource.mojo_source:
                        if case .some(cd_info) = _lookup_comptime_decl_ast(
                            self.files, self.decl_ast_ref, td
                        ):
                            var cd = cd_info[1]
                            if (
                                not cd.type_ann.is_valid()
                                and cd.init_expr.is_valid()
                            ):
                                return self._ast_expr_is_type_expr(
                                    diag,
                                    cd_info[0],
                                    cd.init_expr,
                                    te.scope,
                                    use_site,
                                    depth + 1,
                                )
                return False
            case .subscript(sb, _):
                return self._ast_expr_is_type_expr(
                    diag, ast_idx, sb, scope, use_site, depth + 1
                )
            case .attr_ref(base_e, _, _):
                var bu = self.files.asts[Int(ast_idx)].unwrap_parens(base_e)
                if bu.is_valid():
                    if case .decl_ref(bsym, _) = (
                        self.files.asts[Int(ast_idx)].get_expr(bu).kind
                    ):
                        if bsym == StringInterner.SYM_MLIR_TYPE:
                            return True
                return False
            case .binary_op(bop, _, _):
                return bop == AstBinaryOp.bit_and
            case _:
                return False

    def _resolve_mod_id_for_pe(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
        depth: Int = 0,
    ) raises -> ModuleId:
        if depth > 12 or not expr_id.is_valid():
            return ModuleId.INVALID
        var cu = self.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
        if not cu.is_valid():
            return ModuleId.INVALID
        var ek = self.files.asts[Int(ast_idx)].get_expr(cu).kind
        match ek:
            case .decl_ref(bsym, _):
                var bsym_v: UInt32 = bsym
                var bhits = self.lookup_in_scope_with_wildcards(
                    diag, scope, bsym_v, eff_site
                )
                if len(bhits) == 0:
                    bhits = self.lookup_prelude_symbol(diag, bsym_v)
                if len(bhits) == 0:
                    return ModuleId.INVALID
                var bd = bhits[0]
                if not self.arenas.decls.has_signature(
                    bd
                ) and not self.active_decls.contains(bd):
                    _ = self.resolve_decl_signature(diag, bd, eff_site)
                return _module_id_of_decl_for_pe(
                    self.arenas, self.pg, self.import_resolved_module, bd
                )
            case .attr_ref(inner_base, msym, _):
                var inner_c = inner_base
                var msym_c: UInt32 = msym
                var pm = self._resolve_mod_id_for_pe(
                    diag, ast_idx, inner_c, scope, eff_site, depth + 1
                )
                if not pm.is_valid():
                    return ModuleId.INVALID
                var sm = _lookup_submod_for_pe(
                    self.arenas,
                    self.pg,
                    self.imported_submodules,
                    scope,
                    pm,
                    msym_c,
                )
                if sm.is_valid():
                    return sm
                var isc = self.resolve_init_module(diag, pm, eff_site)
                if isc.is_valid():
                    var rhits = self.lookup_local_with_wildcards(
                        diag, isc, msym_c, eff_site
                    )
                    if len(rhits) > 0:
                        var rd = rhits[0]
                        if not self.arenas.decls.has_signature(
                            rd
                        ) and not self.active_decls.contains(rd):
                            _ = self.resolve_decl_signature(diag, rd, eff_site)
                        return _module_id_of_decl_for_pe(
                            self.arenas,
                            self.pg,
                            self.import_resolved_module,
                            rd,
                        )
                return ModuleId.INVALID
            case _:
                return ModuleId.INVALID

    def _lower_ast_args_into_pes(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        args: List[AstCallArg],
        scope: ScopeId,
        mut out_pes: List[ParamExprId],
    ) raises -> Tuple[Bool, Optional[DiagId]]:
        var all_ok = True
        for i in range(len(args)):
            var ar = self._lower_ast_to_param_expr(
                diag, file_id, ast_idx, args[i].value, scope, args[i].span
            )
            if ar[1]:
                return (False, ar[1])
            if ar[0].is_valid():
                out_pes.append(ar[0])
            else:
                all_ok = False
        return (all_ok, None)

    def _try_fold_std_size_of_call(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        arg_expr: ExprId,
        scope: ScopeId,
        fn_nm: StringSpan[_],
        eff_site: FileSpan,
    ) raises -> Optional[Int64]:
        """Folds concrete `std.sys.info.{size_of,align_of,bit_width_of}[T]()`
        for concrete scalar/SIMD types and `DType`s to exact integer values."""
        var is_align = fn_nm == "align_of"
        var is_bits = fn_nm == "bit_width_of"
        var elem_bytes: Int64 = 0
        var width: Int64 = 1

        # First try resolving as a concrete DType param expr (e.g. `size_of[DType.uint16]()`)
        var pe_r = self._lower_ast_to_param_expr(
            diag, file_id, ast_idx, arg_expr, scope, eff_site
        )
        if (
            not pe_r[1]
            and pe_r[0].is_valid()
            and Int(pe_r[0].raw) < len(self.arenas.param_exprs.nodes)
        ):
            if case .value(.dtype_val(dt_c)) = self.arenas.param_exprs.nodes[
                Int(pe_r[0].raw)
            ]:
                if case .some(bs) = kgen_dtype_byte_size(dt_c):
                    elem_bytes = bs

        if elem_bytes == 0:
            var ty_r = self._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, arg_expr, scope, eff_site
            )
            if ty_r[1] or not ty_r[0]:
                return None
            var tid = self.arenas.types.resolve_canonical(
                self._unwrap_meta_type_id(ty_r[0].value())
            )
            if not tid.is_valid() or Int(tid.raw) >= Int(
                self.arenas.types.count()
            ):
                return None
            match self.arenas.types.get(tid).kind:
                case .mlir_int_type(bits, _):
                    elem_bytes = max(Int64(1), Int64(bits) // 8)
                case .mlir_index_type():
                    elem_bytes = 8
                case .simd_type(dt_pe, w_pe):
                    if dt_pe.is_valid() and Int(dt_pe.raw) < len(
                        self.arenas.param_exprs.nodes
                    ):
                        if case .value(.dtype_val(dt_s)) = (
                            self.arenas.param_exprs.nodes[Int(dt_pe.raw)]
                        ):
                            if case .some(bs) = kgen_dtype_byte_size(dt_s):
                                elem_bytes = bs
                    if w_pe.is_valid() and Int(w_pe.raw) < len(
                        self.arenas.param_exprs.nodes
                    ):
                        if case .value(.int_val(wv, _)) = (
                            self.arenas.param_exprs.nodes[Int(w_pe.raw)]
                        ):
                            if wv > 0:
                                width = wv
                            else:
                                return None
                        else:
                            return None
                    else:
                        return None
                case .struct_type(sd_r, pspan):
                    var pspan_c = pspan
                    var sd = self._unwrap_import_resolving(diag, sd_r, eff_site)
                    var sk = self.arenas.std_symbols.kind_of_decl(sd)
                    if sk == StdSymbolKind.none:
                        return None
                    if (
                        sk == StdSymbolKind.bool_type
                        or sk == StdSymbolKind.int8
                        or sk == StdSymbolKind.uint8
                    ):
                        elem_bytes = 1
                    elif (
                        sk == StdSymbolKind.int16
                        or sk == StdSymbolKind.uint16
                        or sk == StdSymbolKind.float16
                        or sk == StdSymbolKind.bfloat16
                    ):
                        elem_bytes = 2
                    elif (
                        sk == StdSymbolKind.int32
                        or sk == StdSymbolKind.uint32
                        or sk == StdSymbolKind.float32
                    ):
                        elem_bytes = 4
                    elif (
                        sk == StdSymbolKind.int64
                        or sk == StdSymbolKind.uint64
                        or sk == StdSymbolKind.float64
                        or sk == StdSymbolKind.int_type
                        or sk == StdSymbolKind.uint_type
                    ):
                        elem_bytes = 8
                    elif (
                        sk == StdSymbolKind.int128
                        or sk == StdSymbolKind.uint128
                    ):
                        elem_bytes = 16
                    elif (
                        sk == StdSymbolKind.int256
                        or sk == StdSymbolKind.uint256
                    ):
                        elem_bytes = 32
                    elif sk == StdSymbolKind.simd or sk == StdSymbolKind.scalar:
                        var pv = self.arenas.types.param_slice_view(pspan_c)
                        if len(pv) < 1:
                            return None
                        var p0 = pv[0]
                        if not p0.is_valid() or Int(p0.raw) >= len(
                            self.arenas.param_exprs.nodes
                        ):
                            return None
                        if case .value(.dtype_val(dt_s)) = (
                            self.arenas.param_exprs.nodes[Int(p0.raw)]
                        ):
                            if case .some(bs) = kgen_dtype_byte_size(dt_s):
                                elem_bytes = bs
                        elif case .value(.struct_val(_, dfsp)) = (
                            self.arenas.param_exprs.nodes[Int(p0.raw)]
                        ):
                            var dfv = self.arenas.param_exprs._snapshot_args(
                                dfsp
                            )
                            if (
                                len(dfv) == 1
                                and dfv[0].is_valid()
                                and Int(dfv[0].raw)
                                < len(self.arenas.param_exprs.nodes)
                            ):
                                if case .value(.dtype_val(dt_s2)) = (
                                    self.arenas.param_exprs.nodes[
                                        Int(dfv[0].raw)
                                    ]
                                ):
                                    if case .some(bs) = kgen_dtype_byte_size(
                                        dt_s2
                                    ):
                                        elem_bytes = bs
                        if sk == StdSymbolKind.simd:
                            if len(pv) < 2:
                                return None
                            var p1 = pv[1]
                            if not p1.is_valid() or Int(p1.raw) >= len(
                                self.arenas.param_exprs.nodes
                            ):
                                return None
                            var got_w = False
                            if case .value(.int_val(wv, _)) = (
                                self.arenas.param_exprs.nodes[Int(p1.raw)]
                            ):
                                if wv > 0:
                                    width = wv
                                    got_w = True
                            elif case .value(.struct_val(_, wfsp)) = (
                                self.arenas.param_exprs.nodes[Int(p1.raw)]
                            ):
                                var wfv = (
                                    self.arenas.param_exprs._snapshot_args(wfsp)
                                )
                                if (
                                    len(wfv) == 1
                                    and wfv[0].is_valid()
                                    and Int(wfv[0].raw)
                                    < len(self.arenas.param_exprs.nodes)
                                ):
                                    if case .value(.int_val(wv2, _)) = (
                                        self.arenas.param_exprs.nodes[
                                            Int(wfv[0].raw)
                                        ]
                                    ):
                                        if wv2 > 0:
                                            width = wv2
                                            got_w = True
                            if not got_w:
                                return None
                    else:
                        return None
                case _:
                    return None

        if elem_bytes <= 0:
            return None
        if is_align:
            return elem_bytes * width if width > 1 else elem_bytes
        if is_bits:
            return elem_bytes * width * 8
        return elem_bytes * width

    def _lower_ast_to_param_expr(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
        require_concrete: Bool = False,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        """Lower an AST parameter/constraint expression into Layer 1 ParamExprId using De Bruijn scoping.
        """
        if not expr_id.is_valid():
            return (ParamExprId.INVALID, None)
        if self.bridge_expr_depth >= 192:
            var nsp = self.files.asts[Int(ast_idx)].get_expr(expr_id).span
            var eff = nsp if nsp.file.is_valid() else use_site
            var d = diag.emit(
                "E-BRIDGE-NESTING-LIMIT",
                eff,
                "maximum type or comptime expression nesting depth exceeded",
            )
            return (ParamExprId.INVALID, d)
        self.bridge_expr_depth += 1
        try:
            var res = self._lower_ast_to_param_expr_impl(
                diag,
                file_id,
                ast_idx,
                expr_id,
                scope,
                use_site,
                require_concrete=require_concrete,
            )
            self.bridge_expr_depth -= 1
            return res
        except e:
            self.bridge_expr_depth -= 1
            raise e^

    @inline(.never)
    def _lower_pe_literal(
        mut self,
        ast_idx: UInt32,
        cur: ExprId,
        int_tid: TypeId,
    ) -> Tuple[ParamExprId, Optional[DiagId]]:
        var node = self.files.asts[Int(ast_idx)].get_expr(cur)
        match node.kind:
            case .int_lit(val, _, _):
                return (
                    self.arenas.param_exprs.make_int(Int64(val), int_tid),
                    None,
                )
            case .float_lit(fsym):
                return (_lower_ast_float_lit_pe(self.arenas, fsym), None)
            case .bool_lit(b):
                return (self.arenas.param_exprs.make_bool(b), None)
            case .none_lit():
                return (
                    self.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.none_val())
                    ),
                    None,
                )
            case .ellipsis_lit():
                return (
                    self.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.ellipsis_val())
                    ),
                    None,
                )
            case .string_lit(sspan, _):
                return (
                    _lower_ast_string_lit_pe(
                        self.arenas, self.files.asts[Int(ast_idx)], sspan
                    ),
                    None,
                )
            case _:
                return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_decl_ref(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        sym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        require_concrete: Bool,
        int_tid: TypeId,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        var hits = self.lookup_in_scope_with_wildcards(
            diag, scope, sym, eff_site
        )
        if len(hits) == 0:
            hits = self.lookup_prelude_symbol(diag, sym)
        if len(hits) > 0:
            var target_d = hits[0]
            var tsig = self.resolve_decl_signature(diag, target_d, eff_site)
            var te = self.arenas.decls.get_entry(target_d).copy()
            if te.is_erroneous:
                return (
                    self.arenas.param_exprs.make_error_pval(te.primary_diag),
                    te.primary_diag,
                )
            for _ in range(8):
                if te.kind != DeclKind.import_decl:
                    break
                if case .some(td) = self.import_resolved_target.get(target_d):
                    target_d = td
                    tsig = self.resolve_decl_signature(diag, target_d, eff_site)
                    te = self.arenas.decls.get_entry(target_d).copy()
                    if te.is_erroneous:
                        return (
                            self.arenas.param_exprs.make_error_pval(
                                te.primary_diag
                            ),
                            te.primary_diag,
                        )
                else:
                    break
            if te.kind == DeclKind.param_decl:
                if case .some(unq_did) = check_unqualified_struct_param_ref(
                    self.arenas,
                    diag,
                    target_d,
                    self._active_top_decl_in_scope(scope),
                    eff_site,
                ):
                    return (
                        self.arenas.param_exprs.make_error_pval(unq_did),
                        unq_did,
                    )
                var ptid = (
                    tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.type_type()
                )
                return (
                    self._resolve_param_ref_expr(target_d, ptid),
                    None,
                )
            if te.kind == DeclKind.trait_decl:
                var inner_t = tsig.type_id
                if case .meta_type(ut) = self.arenas.types.get(
                    tsig.type_id
                ).kind:
                    inner_t = ut
                return (
                    self.arenas.param_exprs.make_type(inner_t),
                    None,
                )
            if (
                te.kind == DeclKind.struct_decl
                or te.kind == DeclKind.enum_decl
                or te.kind == DeclKind.union_decl
            ):
                if require_concrete:
                    if case .some(
                        nc_did
                    ) = check_bare_generic_struct_concrete_in_arenas(
                        self.arenas, diag, target_d, sym, eff_site
                    ):
                        return (
                            self.arenas.param_exprs.make_error_pval(nc_did),
                            nc_did,
                        )
                var st_tid = self.arenas.types.intern(
                    TypeKind.struct_type(target_d, SliceSpan.EMPTY)
                )
                return (
                    self.arenas.param_exprs.make_type(st_tid),
                    None,
                )
            if te.kind == DeclKind.alias_decl:
                if self.is_std_package_decl(target_d):
                    if case .some(nc_oid) = _named_origin_const_impl(
                        self.arenas, te.name_sym
                    ):
                        return (_pe_orig(self.arenas, nc_oid), None)
                var acls = _classify_alias_sig_for_pe(self.arenas, tsig.type_id)
                if case .some(inner_t) = acls[2]:
                    return (
                        self.arenas.param_exprs.make_type(inner_t),
                        None,
                    )
                var is_type_alias = acls[0] and acls[1]
                if (
                    not is_type_alias
                    and te.source_kind == DeclOriginSource.mojo_source
                ):
                    if case .some(cd_info) = _lookup_comptime_decl_ast(
                        self.files, self.decl_ast_ref, target_d
                    ):
                        var cd = cd_info[1]
                        if (
                            not cd.type_ann.is_valid()
                            and cd.init_expr.is_valid()
                            and self._ast_expr_is_type_expr(
                                diag,
                                cd_info[0],
                                cd.init_expr,
                                te.scope,
                                eff_site,
                            )
                        ):
                            is_type_alias = True
                if is_type_alias and tsig.type_id.is_valid():
                    return (
                        self.arenas.param_exprs.make_type(tsig.type_id),
                        None,
                    )
                if te.source_kind != DeclOriginSource.mojo_source:
                    _ = self.materialize_decl_body(diag, target_d, eff_site)
                    var cv_pe = _extract_body_comptime_val_pe(
                        self.arenas, target_d
                    )
                    if cv_pe.is_valid():
                        return (cv_pe, None)
                if te.source_kind == DeclOriginSource.mojo_source:
                    var pscope_a = self._prepare_origin_scope(
                        diag, te.scope, eff_site
                    )
                    if case .some(ao_id) = _decl_to_origin_impl(
                        self.arenas,
                        self.pg,
                        self.files,
                        self.import_resolved_target,
                        self.fn_arg_decls,
                        self.fn_arg_convs,
                        self.decl_ast_ref,
                        self.parametric_interior_origins,
                        pscope_a,
                        target_d,
                        0,
                    ):
                        var oc_pe = _try_origin_const_pe_from_id(
                            self.arenas, ao_id
                        )
                        if oc_pe.is_valid():
                            return (oc_pe, None)
                    if self.is_std_package_decl(
                        target_d
                    ) and not self.active_decls.contains(target_d):
                        if case .some(cd_info_tv) = _lookup_comptime_decl_ast(
                            self.files, self.decl_ast_ref, target_d
                        ):
                            var cd_tv = cd_info_tv[1]
                            if (
                                cd_tv.params.is_empty()
                                and cd_tv.init_expr.is_valid()
                            ):
                                var iu_tv = self.files.asts[
                                    Int(cd_info_tv[0])
                                ].unwrap_parens(cd_tv.init_expr)
                                if iu_tv.is_valid():
                                    var is_ma_tv = False
                                    if case .subscript(ma_b_tv, _) = (
                                        self.files.asts[Int(cd_info_tv[0])]
                                        .get_expr(iu_tv)
                                        .kind
                                    ):
                                        var mabu_tv = self.files.asts[
                                            Int(cd_info_tv[0])
                                        ].unwrap_parens(ma_b_tv)
                                        if mabu_tv.is_valid():
                                            if case .decl_ref(ma_s_tv, _) = (
                                                self.files.asts[
                                                    Int(cd_info_tv[0])
                                                ]
                                                .get_expr(mabu_tv)
                                                .kind
                                            ):
                                                if (
                                                    ma_s_tv
                                                    == StringInterner.SYM_MLIR_ATTR
                                                ):
                                                    is_ma_tv = True
                                    if is_ma_tv:
                                        var tv_fid = (
                                            self.arenas.decls.get_entry(
                                                target_d
                                            ).span.file
                                        )
                                        var tv_res = (
                                            self._lower_ast_to_param_expr(
                                                diag,
                                                tv_fid,
                                                cd_info_tv[0],
                                                iu_tv,
                                                te.scope,
                                                eff_site,
                                            )
                                        )
                                        if (
                                            not tv_res[1]
                                            and tv_res[0].is_valid()
                                            and Int(tv_res[0].raw)
                                            < len(self.arenas.param_exprs.nodes)
                                        ):
                                            if case .value(.target_val(_)) = (
                                                self.arenas.param_exprs.nodes[
                                                    Int(tv_res[0].raw)
                                                ]
                                            ):
                                                return (tv_res[0], None)
                var ptid = (
                    tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.type_type()
                )
                return (
                    self.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(target_d, ptid)
                    ),
                    None,
                )
            if te.kind == DeclKind.fn_decl:
                return (_make_fn_gen_pe(self.arenas, target_d), None)
            if tsig.type_id.is_valid():
                if case .meta_type(inner_t) = self.arenas.types.get(
                    tsig.type_id
                ).kind:
                    return (
                        self.arenas.param_exprs.make_type(inner_t),
                        None,
                    )
                return (
                    self.arenas.param_exprs.make_type(tsig.type_id),
                    None,
                )
        if len(hits) == 0:
            if case .some(nc_oid) = _named_origin_const_impl(self.arenas, sym):
                return (_pe_orig(self.arenas, nc_oid), None)
        var tres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, cur, scope, eff_site
        )
        return _type_res_to_param_expr(self.arenas, tres)

    @inline(.never)
    def _lower_pe_attr_self_alias(
        mut self,
        mut diag: DiagnosticEngine,
        td: DeclId,
        te: DeclEntry,
        tsig: DeclSignature,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if (
            te.kind == DeclKind.alias_decl
            and te.source_kind == DeclOriginSource.mojo_source
            and not te.is_erroneous
        ):
            # Expand `comptime Alias = Self.Param` / `comptime Alias = Param`
            # inside a struct directly to the enclosing struct's `param_decl`
            # (e.g. `_LinkedListIter.Element = Self.ElementType`) so param
            # expressions match the canonical struct parameter identity.
            if (
                self.arenas.decls.is_valid_id(te.parent_decl)
                and self.arenas.decls.get_entry(te.parent_decl).kind
                == DeclKind.struct_decl
                and self.arenas.decls.has_signature(te.parent_decl)
            ):
                if case .some(cd_info_p) = (
                    _lookup_comptime_decl_ast(self.files, self.decl_ast_ref, td)
                ):
                    var cd_p = cd_info_p[1]
                    if cd_p.params.is_empty() and cd_p.init_expr.is_valid():
                        var iu_p = self.files.asts[
                            Int(cd_info_p[0])
                        ].unwrap_parens(cd_p.init_expr)
                        if iu_p.is_valid():
                            var ik_p = (
                                self.files.asts[Int(cd_info_p[0])]
                                .get_expr(iu_p)
                                .kind
                            )
                            var t_psym_p = UInt32(0)
                            if case .decl_ref(ds_p, _) = ik_p:
                                t_psym_p = ds_p
                            elif case .attr_ref(ab_p, ms_p, _) = ik_p:
                                var abu_p = self.files.asts[
                                    Int(cd_info_p[0])
                                ].unwrap_parens(ab_p)
                                if abu_p.is_valid():
                                    var abk_p = (
                                        self.files.asts[Int(cd_info_p[0])]
                                        .get_expr(abu_p)
                                        .kind
                                    )
                                    match abk_p:
                                        case .self_type_lit():
                                            t_psym_p = ms_p
                                        case .decl_ref(abs_p, _):
                                            if (
                                                abs_p
                                                == StringInterner.SYM_SELF_TYPE
                                            ):
                                                t_psym_p = ms_p
                                        case _:
                                            pass
                            if t_psym_p != 0:
                                var pds_own_p = self.arenas.decls.decl_ids_view(
                                    self.arenas.decls.get_signature(
                                        te.parent_decl
                                    ).param_decls
                                )
                                var found_pdp = DeclId.INVALID
                                for pip in range(len(pds_own_p)):
                                    var pdp_c = pds_own_p[pip]
                                    if (
                                        self.arenas.decls.is_valid_id(pdp_c)
                                        and self.arenas.decls.get_entry(
                                            pdp_c
                                        ).name_sym
                                        == t_psym_p
                                    ):
                                        found_pdp = pdp_c
                                        break
                                if found_pdp.is_valid():
                                    var pdp_sig = self.resolve_decl_signature(
                                        diag,
                                        found_pdp,
                                        eff_site,
                                    )
                                    var pdp_tid = (
                                        pdp_sig.type_id if pdp_sig.type_id.is_valid() else self.arenas.types.type_type()
                                    )
                                    return (
                                        self._resolve_param_ref_expr(
                                            found_pdp,
                                            pdp_tid,
                                        ),
                                        None,
                                    )
            var is_self_val_alias = False
            var is_self_ty_alias = _classify_alias_sig_for_pe(
                self.arenas, tsig.type_id
            )[0]
            var is_trait_member_alias = (
                self.arenas.decls.is_valid_id(te.parent_decl)
                and self.arenas.decls.get_entry(te.parent_decl).kind
                == DeclKind.trait_decl
            )
            if not is_self_ty_alias and not is_trait_member_alias:
                if case .some(cd_info_s) = (
                    _lookup_comptime_decl_ast(self.files, self.decl_ast_ref, td)
                ):
                    var cd_s = cd_info_s[1]
                    if (
                        cd_s.params.is_empty()
                        and cd_s.init_expr.is_valid()
                        and not cd_s.type_ann.is_valid()
                        and tsig.type_id.is_valid()
                    ):
                        var tsig_c_tp = self.arenas.types.resolve_canonical(
                            tsig.type_id
                        )
                        if tsig_c_tp.is_valid() and Int(tsig_c_tp.raw) < Int(
                            self.arenas.types.count()
                        ):
                            if case .type_projection(
                                _, _, _
                            ) = self.arenas.types.get(tsig_c_tp).kind:
                                return (
                                    self.arenas.param_exprs.make_type(
                                        tsig_c_tp
                                    ),
                                    None,
                                )
                    if (
                        cd_s.params.is_empty()
                        and cd_s.init_expr.is_valid()
                        and not (
                            not cd_s.type_ann.is_valid()
                            and self._ast_expr_is_type_expr(
                                diag,
                                cd_info_s[0],
                                cd_s.init_expr,
                                te.scope,
                                eff_site,
                            )
                        )
                    ):
                        is_self_val_alias = True
            if is_self_val_alias:
                var ptid_s = (
                    tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.type_type()
                )
                return (
                    self.arenas.param_exprs.intern(
                        ParamExprNode.param_decl_ref(td, ptid_s)
                    ),
                    None,
                )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_attr_pre_base(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        base: ExprId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if msym == StringInterner.SYM_SUBTREE_UNDER:
            var so_id = self._lower_ast_to_origin_id(
                diag, file_id, ast_idx, cur, scope, eff_site
            )
            return (_pe_orig(self.arenas, so_id), None)
        var base_u = self.files.asts[Int(ast_idx)].unwrap_parens(base)
        if base_u.is_valid():
            var bk = self.files.asts[Int(ast_idx)].get_expr(base_u).kind
            var is_self_type = False
            if case .self_type_lit() = bk:
                is_self_type = True
            if case .decl_ref(bsym, _) = bk:
                if bsym == StringInterner.SYM_MLIR_ATTR:
                    var attr_s = self.arenas.interner.resolve_ref(msym)
                    var ma_p = parse_mlir_attr_type_and_val(
                        attr_s, self.arenas.types, self.arenas.interner
                    )
                    if ma_p[1] == 1:
                        return (
                            self.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.dtype_val(UInt16(ma_p[2]))
                                )
                            ),
                            None,
                        )
                    if ma_p[1] == 2:
                        return (
                            self.arenas.param_exprs.make_bool(ma_p[2] != 0),
                            None,
                        )
                    if ma_p[1] == 3:
                        return (
                            self.arenas.param_exprs.make_int(ma_p[2], ma_p[0]),
                            None,
                        )
                    if attr_s.startswith("#kgen.param.expr<current_target>"):
                        var tgt_tid_db = self.arenas.types.intern(
                            TypeKind.mlir_opaque_type(
                                self.arenas.interner.intern("!kgen.target")
                            )
                        )
                        return (
                            self.arenas.param_exprs.intern(
                                ParamExprNode.param_op(
                                    ParamOpCode.current_target,
                                    SliceSpan.EMPTY,
                                    tgt_tid_db,
                                )
                            ),
                            None,
                        )
                if bsym == StringInterner.SYM_SELF_TYPE:
                    is_self_type = True
                elif (
                    bsym == StringInterner.SYM_SELF
                    and msym != StringInterner.SYM_ORIGIN
                ):
                    var self_mhits = (
                        self.arenas.scopes.lookup_enclosing_type_member(
                            scope, msym
                        )
                    )
                    for smi in range(len(self_mhits)):
                        var smd = unwrap_import_decl(
                            self, diag, self_mhits[smi], eff_site
                        )
                        if self.arenas.decls.is_valid_id(smd):
                            var smk = self.arenas.decls.get_entry(smd).kind
                            if (
                                smk == DeclKind.param_decl
                                or smk == DeclKind.alias_decl
                            ):
                                is_self_type = True
                                break
            if is_self_type:
                var hits = self.arenas.scopes.lookup_enclosing_type_member(
                    scope, msym
                )
                if len(hits) == 0:
                    hits = self.arenas.scopes.lookup_lexical(scope, msym)
                if len(hits) == 0:
                    var enc_p_sc = scope
                    var enc_pd_h = DeclId.INVALID
                    for _ in range(16):
                        if not enc_p_sc.is_valid():
                            break
                        var o_pd = self.arenas.scopes.owner_decl_of(enc_p_sc)
                        if (
                            self.arenas.decls.is_valid_id(o_pd)
                            and self.arenas.decls.get_entry(o_pd).kind
                            == DeclKind.trait_decl
                        ):
                            enc_pd_h = o_pd
                            break
                        enc_p_sc = self.arenas.scopes.lexical_parent_of(
                            enc_p_sc
                        )
                    if enc_pd_h.is_valid():
                        var inh_pd = _lookup_trait_hierarchy_member_alias(
                            self.arenas,
                            self.import_resolved_target,
                            [enc_pd_h],
                            msym,
                        )
                        if inh_pd.is_valid():
                            hits.append(inh_pd)
                if len(hits) > 0:
                    var td = self._unwrap_import_resolving(
                        diag, hits[0], eff_site
                    )
                    var tsig = self.resolve_decl_signature(diag, td, eff_site)
                    var te = self.arenas.decls.get_entry(td).copy()
                    if te.kind == DeclKind.param_decl:
                        var ptid = (
                            tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.type_type()
                        )
                        return (
                            self._resolve_param_ref_expr(td, ptid),
                            None,
                        )
                    if (
                        te.kind == DeclKind.alias_decl
                        and self.arenas.decls.is_valid_id(te.parent_decl)
                        and self.arenas.decls.get_entry(te.parent_decl).kind
                        == DeclKind.trait_decl
                        and not te.is_erroneous
                    ):
                        if case .some(proj_tid_p) = (
                            _try_build_self_trait_assoc_projection(
                                self.arenas,
                                self.files,
                                self.decl_ast_ref,
                                td,
                                te,
                                tsig.type_id,
                            )
                        ):
                            return (
                                self.arenas.param_exprs.make_type(proj_tid_p),
                                None,
                            )
                    var sa_handled = False
                    var sa_res = self._lower_pe_attr_self_alias(
                        diag, td, te, tsig, eff_site, sa_handled
                    )
                    if sa_handled:
                        return sa_res
            if (
                msym == StringInterner.SYM_LENGTH
                or msym == StringInterner.SYM_VALUES
            ):
                var elem_opt = self._param_list_elem_type_for_expr(
                    diag, file_id, ast_idx, base_u, scope, eff_site
                )
                if elem_opt:
                    var bpe = self._lower_ast_to_param_expr(
                        diag, file_id, ast_idx, base_u, scope, eff_site
                    )
                    if bpe[1] or not bpe[0].is_valid():
                        return bpe
                    if msym == StringInterner.SYM_VALUES:
                        return (bpe[0], None)
                    return (
                        self.arenas.param_exprs.intern(
                            ParamExprNode.param_list_size(bpe[0])
                        ),
                        None,
                    )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_attr_btid_pre(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut btid_attr: TypeId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var base_u = self.files.asts[Int(ast_idx)].unwrap_parens(base)
        var bres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, base, scope, eff_site
        )
        btid_attr = TypeId.INVALID
        if not bres[1] and bres[0]:
            btid_attr = self.arenas.types.resolve_canonical(bres[0].value())
        if not bres[1] and (
            not btid_attr.is_valid()
            or btid_attr == self.arenas.types.type_type()
        ):
            var b_pe_c = self._lower_ast_to_param_expr(
                diag, file_id, ast_idx, base, scope, eff_site
            )
            if (
                not b_pe_c[1]
                and b_pe_c[0].is_valid()
                and Int(b_pe_c[0].raw) < len(self.arenas.param_exprs.nodes)
            ):
                match self.arenas.param_exprs.nodes[Int(b_pe_c[0].raw)]:
                    case .value(.struct_val(sv_bt, _)):
                        btid_attr = self.arenas.types.resolve_canonical(sv_bt)
                    case .value(.type_val(tv_bt)) | .value(
                        .singleton_val(tv_bt)
                    ):
                        btid_attr = self.arenas.types.resolve_canonical(tv_bt)
                    case .apply(_, _, _):
                        if (
                            msym == StringInterner.SYM_LENGTH
                            or msym == StringInterner.SYM_SIZE
                        ):
                            return (
                                self.arenas.param_exprs.intern(
                                    ParamExprNode.param_list_size(b_pe_c[0])
                                ),
                                None,
                            )
                        if msym == StringInterner.SYM_VALUES:
                            return (b_pe_c[0], None)
                    case _:
                        pass
        if btid_attr.is_valid() and Int(btid_attr.raw) < Int(
            self.arenas.types.count()
        ):
            var len_alias_md = DeclId.INVALID
            if case .type_projection(_, tp_md_a, _) = (
                self.arenas.types.get(btid_attr).kind
            ):
                len_alias_md = tp_md_a
            elif msym == StringInterner.SYM_LENGTH and base_u.is_valid():
                if case .struct_type(st_bd_l, st_psp_l) = (
                    self.arenas.types.get(btid_attr).kind
                ):
                    if st_psp_l.is_empty():
                        var st_bd_u = self._unwrap_import_resolving(
                            diag, st_bd_l, eff_site
                        )
                        var st_k_l = self.arenas.std_symbols.kind_of_decl(
                            st_bd_u
                        )
                        if (
                            st_k_l == StdSymbolKind.type_list
                            or st_k_l == StdSymbolKind.parameter_list
                        ):
                            var bu_k_l = (
                                self.files.asts[Int(ast_idx)]
                                .get_expr(base_u)
                                .kind
                            )
                            if case .attr_ref(lb_e, lm_sym, _) = bu_k_l:
                                var lbu = self.files.asts[
                                    Int(ast_idx)
                                ].unwrap_parens(lb_e)
                                var is_self_lb = False
                                if lbu.is_valid():
                                    var lbk = (
                                        self.files.asts[Int(ast_idx)]
                                        .get_expr(lbu)
                                        .kind
                                    )
                                    if case .self_type_lit() = lbk:
                                        is_self_lb = True
                                    elif case .decl_ref(lbs, _) = lbk:
                                        if lbs == StringInterner.SYM_SELF_TYPE:
                                            is_self_lb = True
                                if is_self_lb:
                                    var lhits = self.arenas.scopes.lookup_enclosing_type_member(
                                        scope, lm_sym
                                    )
                                    if len(lhits) > 0:
                                        len_alias_md = lhits[0]
            if self.arenas.decls.is_valid_id(len_alias_md):
                var tp_md_u = self._unwrap_import_resolving(
                    diag, len_alias_md, eff_site
                )
                if (
                    self.arenas.decls.is_valid_id(tp_md_u)
                    and self.arenas.decls.get_entry(tp_md_u).kind
                    == DeclKind.alias_decl
                    and self.arenas.decls.get_entry(tp_md_u).source_kind
                    == DeclOriginSource.mojo_source
                    and msym == StringInterner.SYM_LENGTH
                ):
                    if case .some(cd_tp_i) = _lookup_comptime_decl_ast(
                        self.files, self.decl_ast_ref, tp_md_u
                    ):
                        var cd_tp = cd_tp_i[1]
                        if (
                            cd_tp.params.is_empty()
                            and cd_tp.init_expr.is_valid()
                            and not self.active_decls.contains(tp_md_u)
                        ):
                            var tp_e = self.arenas.decls.get_entry(
                                tp_md_u
                            ).copy()
                            var tp_fid = file_id
                            if case .some(tp_aref) = (
                                self.decl_ast_ref.find(tp_md_u)
                            ):
                                tp_fid = tp_aref[0]
                            var tp_init_r = (
                                self._resolve_expr_for_cycles_and_type(
                                    diag,
                                    tp_fid,
                                    cd_tp_i[0],
                                    cd_tp.init_expr,
                                    tp_e.scope,
                                    eff_site,
                                )
                            )
                            if not tp_init_r[1] and tp_init_r[0]:
                                btid_attr = self.arenas.types.resolve_canonical(
                                    tp_init_r[0].value()
                                )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_attr_struct_member_hit(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        btid: TypeId,
        bd: DeclId,
        pspan_c: SliceSpan,
        is_empty_pspan: Bool,
        bsig: DeclSignature,
        mhits: List[DeclId],
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var md = self._unwrap_import_resolving(diag, mhits[0], eff_site)
        var me = self.arenas.decls.get_entry(md).copy()
        if me.kind == DeclKind.fn_decl:
            return (
                _make_struct_member_fn_gen_pe(self.arenas, md, bd, pspan_c),
                None,
            )
        if me.kind == DeclKind.enum_case_decl and is_empty_pspan:
            var ec_sig = self.resolve_decl_signature(diag, md, eff_site)
            var ec_is_unit = True
            var ec_tc = self.arenas.types.resolve_canonical(ec_sig.type_id)
            if ec_tc.is_valid() and Int(ec_tc.raw) < Int(
                self.arenas.types.count()
            ):
                match self.arenas.types.get(ec_tc).kind:
                    case (.fn_type(_, _, _, _) | .generator_type(_, _, _)):
                        ec_is_unit = False
                    case _:
                        pass
            if ec_is_unit:
                var case_tag = UInt32(0)
                if not self.arenas.decls.has_body(
                    bd
                ) and not self.active_decls.contains(bd):
                    _ = self.materialize_decl_body(diag, bd, eff_site)
                if self.arenas.decls.has_body(bd):
                    var pch_e = self.arenas.decls.decl_ids_view(
                        self.arenas.decls.get_body(bd).child_decls
                    )
                    var tag_i = 0
                    for pci in range(len(pch_e)):
                        if (
                            self.arenas.decls.is_valid_id(pch_e[pci])
                            and self.arenas.decls.get_entry(pch_e[pci]).kind
                            == DeclKind.enum_case_decl
                        ):
                            if pch_e[pci] == md:
                                case_tag = UInt32(tag_i)
                                break
                            tag_i += 1
                return (
                    self.arenas.param_exprs.intern(
                        ParamExprNode.value(
                            PValue.enum_val(
                                btid,
                                case_tag,
                                SliceSpan.EMPTY,
                            )
                        )
                    ),
                    None,
                )
        if not is_empty_pspan and me.kind == DeclKind.param_decl:
            var p_hit = _lookup_struct_param_pe_by_decl(
                self.arenas,
                bsig.param_decls,
                pspan_c,
                md,
                bd,
            )
            if p_hit.is_valid():
                return (p_hit, None)
        if me.kind == DeclKind.alias_decl:
            var msig_a = self.resolve_decl_signature(diag, md, eff_site)
            var mcls = _classify_alias_sig_for_pe(self.arenas, msig_a.type_id)
            if is_empty_pspan:
                if case .some(inner_mt) = mcls[2]:
                    return (
                        self.arenas.param_exprs.make_type(inner_mt),
                        None,
                    )
            var is_m_type_alias = mcls[0]
            var is_m_parametric_alias = mcls[1]
            if me.source_kind == DeclOriginSource.mojo_source:
                if case .some(cd_info_m) = (
                    _lookup_comptime_decl_ast(
                        self.files,
                        self.decl_ast_ref,
                        md,
                    )
                ):
                    var a_ast_m = cd_info_m[0]
                    var cd_m = cd_info_m[1]
                    if not cd_m.params.is_empty():
                        is_m_parametric_alias = True
                    if (
                        not is_m_type_alias
                        and not cd_m.type_ann.is_valid()
                        and cd_m.init_expr.is_valid()
                        and self._ast_expr_is_type_expr(
                            diag,
                            a_ast_m,
                            cd_m.init_expr,
                            me.scope,
                            eff_site,
                        )
                    ):
                        is_m_type_alias = True
            if is_empty_pspan and is_m_type_alias and msig_a.type_id.is_valid():
                return (
                    self.arenas.param_exprs.make_type(msig_a.type_id),
                    None,
                )
            if (
                is_empty_pspan
                and me.source_kind != DeclOriginSource.mojo_source
            ):
                _ = self.materialize_decl_body(diag, md, eff_site)
                var cv_pe = _extract_body_comptime_val_pe(self.arenas, md)
                if cv_pe.is_valid():
                    return (cv_pe, None)
            elif (
                (
                    me.source_kind == DeclOriginSource.mojo_source
                    or not is_empty_pspan
                )
                and not self.arenas.decls.get_entry(md).is_erroneous
                and (
                    not is_m_parametric_alias
                    or (
                        me.source_kind != DeclOriginSource.mojo_source
                        and not is_empty_pspan
                        and not is_m_type_alias
                        and msig_a.param_decls.is_empty()
                    )
                )
                and (not is_empty_pspan or not is_m_type_alias)
            ):
                return (
                    _make_member_alias_pe(
                        self.arenas,
                        self.pg,
                        self.import_resolved_target,
                        md,
                        btid,
                        msym,
                        msig_a.type_id,
                        is_m_type_alias,
                        is_empty_pspan,
                        bsig.param_decls,
                    ),
                    None,
                )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_attr_struct_member(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        btid: TypeId,
        bd_raw: DeclId,
        pspan: SliceSpan,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var pspan_c = pspan
        var is_empty_pspan = pspan_c.is_empty()
        var bd = self._unwrap_import_resolving(diag, bd_raw, eff_site)
        var pl_sz_pe = _try_lower_std_param_list_length_pe(
            self.arenas, self.pg, bd, pspan_c, msym
        )
        if pl_sz_pe.is_valid():
            return (pl_sz_pe, None)
        if is_empty_pspan and self.arenas.std_symbols.is_kind(
            bd, StdSymbolKind.dtype
        ):
            if case .some(dt_code) = (
                parse_kgen_dtype_constant_code(
                    self.arenas.interner.resolve_ref(msym)
                )
            ):
                return (
                    self.arenas.param_exprs.intern(
                        ParamExprNode.value(PValue.dtype_val(dt_code))
                    ),
                    None,
                )
        var bsig = self.resolve_decl_signature(diag, bd, eff_site)
        if bsig.members_scope.is_valid():
            var mhits = self.lookup_local_with_wildcards(
                diag, bsig.members_scope, msym, eff_site
            )
            if len(mhits) == 0 and not self.active_decls.contains(bd):
                _ = self.materialize_decl_body(diag, bd, eff_site)
                mhits = self.lookup_local_with_wildcards(
                    diag,
                    bsig.members_scope,
                    msym,
                    eff_site,
                )
            if len(mhits) > 0:
                var mh_handled = False
                var mh_res = self._lower_pe_attr_struct_member_hit(
                    diag,
                    file_id,
                    ast_idx,
                    base,
                    btid,
                    bd,
                    pspan_c,
                    is_empty_pspan,
                    bsig,
                    mhits,
                    msym,
                    scope,
                    eff_site,
                    mh_handled,
                )
                if mh_handled:
                    return mh_res
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_attr_param_bound(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base: ExprId,
        btid: TypeId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var p_tr_roots = List[DeclId]()
        var p_base_pe = ParamExprId.INVALID
        if case .param_decl_type(pb_pd_r) = (self.arenas.types.get(btid).kind):
            var pb_pd = self._unwrap_import_resolving(diag, pb_pd_r, eff_site)
            if self.arenas.decls.is_valid_id(
                pb_pd
            ) and self.arenas.decls.has_signature(pb_pd):
                var pb_pt = self.arenas.types.resolve_canonical(
                    self.arenas.decls.get_signature(pb_pd).type_id
                )
                p_base_pe = self.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pb_pd, pb_pt)
                )
                if pb_pt.is_valid() and Int(pb_pt.raw) < Int(
                    self.arenas.types.count()
                ):
                    match self.arenas.types.get(pb_pt).kind:
                        case .trait_type(pb_tr):
                            if pb_tr.is_valid() and Int(pb_tr.raw) < len(
                                self.arenas.traits._nodes
                            ):
                                p_tr_roots.append(
                                    self.arenas.traits.get(pb_tr).decl
                                )
                        case .trait_intersection(pb_tsp):
                            var pb_tv = self.arenas.types.trait_ref_slice_view(
                                pb_tsp
                            )
                            for pb_ti in range(len(pb_tv)):
                                if pb_tv[pb_ti].is_valid() and Int(
                                    pb_tv[pb_ti].raw
                                ) < len(self.arenas.traits._nodes):
                                    p_tr_roots.append(
                                        self.arenas.traits.get(
                                            pb_tv[pb_ti]
                                        ).decl
                                    )
                        case _:
                            pass
        elif case .param_index_type(pb_d, pb_i) = (
            self.arenas.types.get(btid).kind
        ):
            var pb_dv = Int(pb_d)
            var pb_iv = Int(pb_i)
            var pb_b_lr = self._lower_ast_to_param_expr(
                diag,
                file_id,
                ast_idx,
                base,
                scope,
                eff_site,
            )
            if not pb_b_lr[1] and pb_b_lr[0].is_valid():
                p_base_pe = pb_b_lr[0]
            if pb_dv < len(self.param_scope_stack):
                var pb_pdi = DeclId.INVALID
                var ps_idx = len(self.param_scope_stack) - 1 - pb_dv
                if pb_iv < len(self.param_scope_stack[ps_idx].param_decls):
                    pb_pdi = self.param_scope_stack[ps_idx].param_decls[pb_iv]
                if self.arenas.decls.is_valid_id(
                    pb_pdi
                ) and self.arenas.decls.has_signature(pb_pdi):
                    var pb_pti = self.arenas.types.resolve_canonical(
                        self.arenas.decls.get_signature(pb_pdi).type_id
                    )
                    if pb_pti.is_valid() and Int(pb_pti.raw) < Int(
                        self.arenas.types.count()
                    ):
                        match self.arenas.types.get(pb_pti).kind:
                            case .trait_type(pb_tr2):
                                if pb_tr2.is_valid() and Int(pb_tr2.raw) < len(
                                    self.arenas.traits._nodes
                                ):
                                    p_tr_roots.append(
                                        self.arenas.traits.get(pb_tr2).decl
                                    )
                            case .trait_intersection(pb_tsp2):
                                var pb_tv2 = (
                                    self.arenas.types.trait_ref_slice_view(
                                        pb_tsp2
                                    )
                                )
                                for pb_ti2 in range(len(pb_tv2)):
                                    if pb_tv2[pb_ti2].is_valid() and Int(
                                        pb_tv2[pb_ti2].raw
                                    ) < len(self.arenas.traits._nodes):
                                        p_tr_roots.append(
                                            self.arenas.traits.get(
                                                pb_tv2[pb_ti2]
                                            ).decl
                                        )
                            case _:
                                pass
        if len(p_tr_roots) > 0 and p_base_pe.is_valid():
            var tr_val_md = _lookup_trait_hierarchy_member_alias(
                self.arenas,
                self.import_resolved_target,
                p_tr_roots,
                msym,
            )
            if self.arenas.decls.is_valid_id(tr_val_md):
                var tr_vsig = self.resolve_decl_signature(
                    diag, tr_val_md, eff_site
                )
                var tr_vcls = _classify_alias_sig_for_pe(
                    self.arenas, tr_vsig.type_id
                )
                var tr_is_val = (
                    not tr_vcls[0]
                    and not tr_vcls[1]
                    and not Bool(tr_vcls[2])
                    and tr_vsig.type_id.is_valid()
                    and tr_vsig.type_id != self.arenas.types.type_type()
                )
                if tr_is_val:
                    return (
                        self.arenas.param_exprs.intern(
                            ParamExprNode.struct_extract_named(
                                p_base_pe,
                                msym,
                                tr_vsig.type_id,
                            )
                        ),
                        None,
                    )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_attr_ref(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        base: ExprId,
        msym: UInt32,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        var pre_handled = False
        var pre_res = self._lower_pe_attr_pre_base(
            diag,
            file_id,
            ast_idx,
            cur,
            base,
            msym,
            scope,
            eff_site,
            int_tid,
            pre_handled,
        )
        if pre_handled:
            return pre_res
        var btid_attr = TypeId.INVALID
        var bp_handled = False
        var bp_res = self._lower_pe_attr_btid_pre(
            diag,
            file_id,
            ast_idx,
            base,
            msym,
            scope,
            eff_site,
            btid_attr,
            bp_handled,
        )
        if bp_handled:
            return bp_res
        if btid_attr.is_valid() and Int(btid_attr.raw) < Int(
            self.arenas.types.count()
        ):
            if case .struct_type(bd_raw, pspan) = self.arenas.types.get(
                btid_attr
            ).kind:
                var sm_handled = False
                var sm_res = self._lower_pe_attr_struct_member(
                    diag,
                    file_id,
                    ast_idx,
                    base,
                    btid_attr,
                    bd_raw,
                    pspan,
                    msym,
                    scope,
                    eff_site,
                    sm_handled,
                )
                if sm_handled:
                    return sm_res
            else:
                var pb_handled = False
                var pb_res = self._lower_pe_attr_param_bound(
                    diag,
                    file_id,
                    ast_idx,
                    base,
                    btid_attr,
                    msym,
                    scope,
                    eff_site,
                    pb_handled,
                )
                if pb_handled:
                    return pb_res
        var mod_id_attr = self._resolve_mod_id_for_pe(
            diag, ast_idx, base, scope, eff_site
        )
        if mod_id_attr.is_valid():
            var isc_a = self.resolve_init_module(diag, mod_id_attr, eff_site)
            if isc_a.is_valid():
                var mhits_a = self.lookup_local_with_wildcards(
                    diag, isc_a, msym, eff_site
                )
                if len(mhits_a) > 0:
                    var md_a = self._unwrap_import_resolving(
                        diag, mhits_a[0], eff_site
                    )
                    if (
                        self.arenas.decls.is_valid_id(md_a)
                        and self.arenas.decls.get_entry(md_a).kind
                        == DeclKind.fn_decl
                    ):
                        return (
                            _make_fn_gen_pe(self.arenas, md_a),
                            None,
                        )
        var tres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, cur, scope, eff_site
        )
        return _type_res_to_param_expr(self.arenas, tres)

    @inline(.never)
    def _lower_pe_binary_op(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        bop: AstBinaryOp,
        lhs: ExprId,
        rhs: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        var lr = self._lower_ast_to_param_expr(
            diag, file_id, ast_idx, lhs, scope, eff_site
        )
        if lr[1]:
            return lr
        var rr = self._lower_ast_to_param_expr(
            diag, file_id, ast_idx, rhs, scope, eff_site
        )
        if rr[1]:
            return rr
        if (bop == AstBinaryOp.cmp_eq or bop == AstBinaryOp.cmp_ne) and (
            not lr[0].is_valid() or not rr[0].is_valid()
        ):
            if lr[0].is_valid() and not rr[0].is_valid():
                var ru_ia = self.files.asts[Int(ast_idx)].unwrap_parens(rhs)
                if ru_ia.is_valid():
                    if case .inferred_attr_ref(_, _) = (
                        self.files.asts[Int(ast_idx)].get_expr(ru_ia).kind
                    ):
                        var l_ptid = TypeId.INVALID
                        if Int(lr[0].raw) < len(self.arenas.param_exprs.nodes):
                            match self.arenas.param_exprs.nodes[Int(lr[0].raw)]:
                                case .param_decl_ref(lpd_ia, lpt_ia):
                                    l_ptid = lpt_ia
                                    if (
                                        not l_ptid.is_valid()
                                        and self.arenas.decls.is_valid_id(
                                            lpd_ia
                                        )
                                        and self.arenas.decls.has_signature(
                                            lpd_ia
                                        )
                                    ):
                                        l_ptid = (
                                            self.arenas.decls.get_signature(
                                                lpd_ia
                                            ).type_id
                                        )
                                case .param_index_ref(
                                    _, _, lpt_ia
                                ) | .struct_extract_named(_, _, lpt_ia):
                                    l_ptid = lpt_ia
                                case .value(.struct_val(lpt_ia, _)) | .value(
                                    .enum_val(lpt_ia, _, _)
                                ):
                                    l_ptid = lpt_ia
                                case _:
                                    pass
                        if l_ptid.is_valid():
                            var ia_r = self._lower_inferred_attr_for_param_type(
                                diag,
                                ast_idx,
                                rhs,
                                l_ptid,
                                eff_site,
                            )
                            if ia_r.is_valid():
                                rr = (ia_r, None)
            elif rr[0].is_valid() and not lr[0].is_valid():
                var lu_ia = self.files.asts[Int(ast_idx)].unwrap_parens(lhs)
                if lu_ia.is_valid():
                    if case .inferred_attr_ref(_, _) = (
                        self.files.asts[Int(ast_idx)].get_expr(lu_ia).kind
                    ):
                        var r_ptid = TypeId.INVALID
                        if Int(rr[0].raw) < len(self.arenas.param_exprs.nodes):
                            match self.arenas.param_exprs.nodes[Int(rr[0].raw)]:
                                case .param_decl_ref(rpd_ia, rpt_ia):
                                    r_ptid = rpt_ia
                                    if (
                                        not r_ptid.is_valid()
                                        and self.arenas.decls.is_valid_id(
                                            rpd_ia
                                        )
                                        and self.arenas.decls.has_signature(
                                            rpd_ia
                                        )
                                    ):
                                        r_ptid = (
                                            self.arenas.decls.get_signature(
                                                rpd_ia
                                            ).type_id
                                        )
                                case .param_index_ref(
                                    _, _, rpt_ia
                                ) | .struct_extract_named(_, _, rpt_ia):
                                    r_ptid = rpt_ia
                                case .value(.struct_val(rpt_ia, _)) | .value(
                                    .enum_val(rpt_ia, _, _)
                                ):
                                    r_ptid = rpt_ia
                                case _:
                                    pass
                        if r_ptid.is_valid():
                            var ia_l = self._lower_inferred_attr_for_param_type(
                                diag,
                                ast_idx,
                                lhs,
                                r_ptid,
                                eff_site,
                            )
                            if ia_l.is_valid():
                                lr = (ia_l, None)
        if not lr[0].is_valid() or not rr[0].is_valid():
            return (ParamExprId.INVALID, None)
        if bop == AstBinaryOp.bit_and:
            var l_tid = TypeId.INVALID
            var r_tid = TypeId.INVALID
            if Int(lr[0].raw) < len(self.arenas.param_exprs.nodes):
                match self.arenas.param_exprs.nodes[Int(lr[0].raw)]:
                    case .value(.type_val(tv)) | .value(
                        .singleton_val(tv)
                    ) | .type_param(tv, _):
                        l_tid = tv
                    case _:
                        pass
            if Int(rr[0].raw) < len(self.arenas.param_exprs.nodes):
                match self.arenas.param_exprs.nodes[Int(rr[0].raw)]:
                    case .value(.type_val(tv)) | .value(
                        .singleton_val(tv)
                    ) | .type_param(tv, _):
                        r_tid = tv
                    case _:
                        pass
            if l_tid.is_valid() and r_tid.is_valid():
                if case .some(ti_tid) = _combine_trait_bit_and_type(
                    self.arenas, l_tid, r_tid
                ):
                    return (
                        self.arenas.param_exprs.make_type(ti_tid),
                        None,
                    )
        if not self._prelude_checked:
            _ = self.lookup_prelude_symbol(diag, StringInterner.SYM_SELF)
        return (
            _lower_ast_binary_op_pe_syntactic(
                self.arenas,
                self.pg,
                self.import_resolved_target,
                bop,
                lr[0],
                rr[0],
                int_tid,
            ),
            None,
        )

    @inline(.never)
    def _lower_pe_unary_chained_if(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        var node = self.files.asts[Int(ast_idx)].get_expr(cur)
        match node.kind:
            case .binary_op(bop, lhs, rhs):
                return self._lower_pe_binary_op(
                    diag,
                    file_id,
                    ast_idx,
                    cur,
                    bop,
                    lhs,
                    rhs,
                    scope,
                    eff_site,
                    int_tid,
                )
            case .magic_call(mk, args_span):
                return self._lower_pe_magic_call(
                    diag, file_id, ast_idx, cur, mk, args_span, scope, eff_site
                )
            case .unary_op(uop, operand):
                var op_res = self._lower_ast_to_param_expr(
                    diag, file_id, ast_idx, operand, scope, eff_site
                )
                if op_res[1]:
                    return op_res
                if not op_res[0].is_valid():
                    return (ParamExprId.INVALID, None)
                return (
                    _lower_ast_unary_op_pe_syntactic(
                        self.arenas, uop, op_res[0], int_tid
                    ),
                    None,
                )

            case .chained_cmp(ops_span, cmp_ops_span):
                var cc_snap = _snapshot_chained_cmp_ast_fn(
                    self.files.asts[Int(ast_idx)], ops_span, cmp_ops_span
                )
                ref ops_snap = cc_snap[0]
                ref cops_snap = cc_snap[1]
                if len(ops_snap) >= 2 and len(cops_snap) == len(ops_snap) - 1:
                    var pe_ops = List[ParamExprId](capacity=len(ops_snap))
                    for oi in range(len(ops_snap)):
                        var or_i = self._lower_ast_to_param_expr(
                            diag,
                            file_id,
                            ast_idx,
                            ops_snap[oi],
                            scope,
                            eff_site,
                        )
                        if or_i[1]:
                            return or_i
                        if not or_i[0].is_valid():
                            return (ParamExprId.INVALID, None)
                        pe_ops.append(or_i[0])
                    if not self._prelude_checked:
                        _ = self.lookup_prelude_symbol(
                            diag, StringInterner.SYM_SELF
                        )
                    return (
                        _lower_ast_chained_cmp_pe_syntactic(
                            self.arenas,
                            self.pg,
                            self.import_resolved_target,
                            ImmSpan(cops_snap),
                            ImmSpan(pe_ops),
                            int_tid,
                        ),
                        None,
                    )
                return (ParamExprId.INVALID, None)

            case .if_else(t_br, cond, f_br):
                var cr = self._lower_ast_to_param_expr(
                    diag, file_id, ast_idx, cond, scope, eff_site
                )
                if cr[1]:
                    return cr
                var tr = self._lower_ast_to_param_expr(
                    diag, file_id, ast_idx, t_br, scope, eff_site
                )
                if tr[1]:
                    return tr
                var fr = self._lower_ast_to_param_expr(
                    diag, file_id, ast_idx, f_br, scope, eff_site
                )
                if fr[1]:
                    return fr
                if cr[0].is_valid() and tr[0].is_valid() and fr[0].is_valid():
                    return (
                        _lower_ast_if_else_select_pe(
                            self.arenas, cr[0], tr[0], fr[0], int_tid
                        ),
                        None,
                    )
                return (ParamExprId.INVALID, None)
            case _:
                return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_magic_call(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        mk: AstMagicKind,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        if mk == AstMagicKind.magic_conforms_to:
            var cargs = _snapshot_ast_call_args_fn(
                self.files.asts[Int(ast_idx)], args_span
            )
            if len(cargs) >= 2:
                var t_res = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    cargs[0].value,
                    scope,
                    eff_site,
                )
                if t_res[1]:
                    return t_res
                var t_pe_c = t_res[0]
                if not t_pe_c.is_valid():
                    var ty_fb = self._resolve_expr_for_cycles_and_type(
                        diag,
                        file_id,
                        ast_idx,
                        cargs[0].value,
                        scope,
                        eff_site,
                    )
                    if ty_fb[1]:
                        var fb_did = ty_fb[1].value()
                        if fb_did.is_valid():
                            return (
                                self.arenas.param_exprs.make_error_pval(fb_did),
                                ty_fb[1],
                            )
                        return (ParamExprId.INVALID, ty_fb[1])
                    if ty_fb[0]:
                        var fb_t = self.arenas.types.resolve_canonical(
                            _unwrap_meta_type_id_fn(
                                self.arenas, ty_fb[0].value()
                            )
                        )
                        if (
                            fb_t.is_valid()
                            and not self.arenas.types.is_error_type(fb_t)
                        ):
                            t_pe_c = self.arenas.param_exprs.make_type(fb_t)
                var tr_res = self._resolve_expr_for_cycles_and_type(
                    diag,
                    file_id,
                    ast_idx,
                    cargs[1].value,
                    scope,
                    eff_site,
                )
                if tr_res[1]:
                    return (
                        self.arenas.param_exprs.make_error_pval(
                            tr_res[1].value()
                        ),
                        tr_res[1],
                    )
                if t_pe_c.is_valid() and tr_res[0]:
                    var conf_pe = _lower_conforms_to_trait_pe(
                        self.arenas, t_pe_c, tr_res[0].value()
                    )
                    if conf_pe.is_valid():
                        return (conf_pe, None)
        elif mk == AstMagicKind.magic_origin_of:
            var o_id = self._lower_ast_to_origin_id(
                diag, file_id, ast_idx, cur, scope, eff_site
            )
            return (_pe_orig(self.arenas, o_id), None)
        elif mk == AstMagicKind.magic_type_of:
            var targs = _snapshot_ast_call_args_fn(
                self.files.asts[Int(ast_idx)], args_span
            )
            if len(targs) >= 1:
                var tu_e = self.files.asts[Int(ast_idx)].unwrap_parens(
                    targs[0].value
                )
                if tu_e.is_valid():
                    var tu_kind = (
                        self.files.asts[Int(ast_idx)].get_expr(tu_e).kind
                    )
                    if case .decl_ref(tsym, _) = tu_kind:
                        var thits = self.arenas.scopes.lookup_lexical(
                            scope, tsym
                        )
                        if len(thits) > 0:
                            var td = self._unwrap_import_resolving(
                                diag, thits[0], eff_site
                            )
                            if self.arenas.decls.is_valid_id(
                                td
                            ) and self.arenas.decls.has_signature(td):
                                var tt = self.arenas.decls.get_signature(
                                    td
                                ).type_id
                                if tt.is_valid():
                                    var ttc = (
                                        self.arenas.types.resolve_canonical(tt)
                                    )
                                    if ttc.is_valid() and Int(ttc.raw) < Int(
                                        self.arenas.types.count()
                                    ):
                                        if case .ref_type(
                                            tin, _, _
                                        ) = self.arenas.types.get(ttc).kind:
                                            ttc = tin
                                    if (
                                        ttc.is_valid()
                                        and ttc != self.arenas.types.type_type()
                                    ):
                                        return (
                                            self.arenas.param_exprs.make_type(
                                                ttc
                                            ),
                                            None,
                                        )
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_sub_origin_and_downcast(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        base_u: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var pscope_sub = self._prepare_origin_scope(diag, scope, eff_site)
        self._pre_resolve_origin_expr_imports(
            diag, ast_idx, cur, scope, eff_site
        )
        if case .some(orig_pe) = _try_lower_origin_pe_impl(
            self.arenas,
            self.pg,
            self.files,
            self.import_resolved_target,
            self.fn_arg_decls,
            self.fn_arg_convs,
            self.decl_ast_ref,
            self.parametric_interior_origins,
            pscope_sub,
            _OLCtx(file_id, Int(ast_idx), scope, eff_site),
            cur,
        ):
            return (orig_pe, None)
        if base_u.is_valid():
            if case .decl_ref(dc_bsym, _) = (
                self.files.asts[Int(ast_idx)].get_expr(base_u).kind
            ):
                var dc_bsym_c: UInt32 = dc_bsym
                if dc_bsym_c == StringInterner.SYM_DOWNCAST:
                    var dc_hits = self.lookup_in_scope_with_wildcards(
                        diag, scope, dc_bsym_c, eff_site
                    )
                    if len(dc_hits) == 0:
                        dc_hits = self.lookup_prelude_symbol(diag, dc_bsym_c)
                    if len(dc_hits) > 0:
                        var dc_d = self._unwrap_import_resolving(
                            diag, dc_hits[0], eff_site
                        )
                        if (
                            self.arenas.decls.is_valid_id(dc_d)
                            and self.is_std_package_decl(dc_d)
                            and self.arenas.decls.get_entry(dc_d).kind
                            == DeclKind.alias_decl
                        ):
                            var dc_args = _snapshot_ast_call_args_fn(
                                self.files.asts[Int(ast_idx)], args_span
                            )
                            if len(dc_args) >= 2:
                                var d_in_res = (
                                    self._resolve_expr_for_cycles_and_type(
                                        diag,
                                        file_id,
                                        ast_idx,
                                        dc_args[0].value,
                                        scope,
                                        dc_args[0].span,
                                    )
                                )
                                if d_in_res[1]:
                                    return (
                                        ParamExprId.INVALID,
                                        d_in_res[1],
                                    )
                                var d_tr_res = (
                                    self._resolve_expr_for_cycles_and_type(
                                        diag,
                                        file_id,
                                        ast_idx,
                                        dc_args[1].value,
                                        scope,
                                        dc_args[1].span,
                                    )
                                )
                                if d_tr_res[1]:
                                    return (
                                        ParamExprId.INVALID,
                                        d_tr_res[1],
                                    )
                                var dc_pe = ParamExprId.INVALID
                                if d_in_res[0]:
                                    var d_in_t = self._unwrap_meta_type_id(
                                        d_in_res[0].value()
                                    )
                                    if d_in_t.is_valid():
                                        dc_pe = (
                                            self.arenas.param_exprs.make_type(
                                                d_in_t
                                            )
                                        )
                                if not dc_pe.is_valid():
                                    var sp_dc0 = diag.begin_spec_scope()
                                    var low_dc0 = self._lower_ast_to_param_expr(
                                        diag,
                                        file_id,
                                        ast_idx,
                                        dc_args[0].value,
                                        scope,
                                        dc_args[0].span,
                                    )
                                    diag.end_spec_scope_rollback(sp_dc0)
                                    if low_dc0[0].is_valid() and not low_dc0[1]:
                                        dc_pe = low_dc0[0]
                                    else:
                                        dc_pe = (
                                            self.arenas.param_exprs.make_type(
                                                self.arenas.types.type_type()
                                            )
                                        )
                                if dc_pe.is_valid():
                                    if d_tr_res[0]:
                                        var tr_t = self._unwrap_meta_type_id(
                                            d_tr_res[0].value()
                                        )
                                        var tr_c = (
                                            self.arenas.types.resolve_canonical(
                                                tr_t
                                            )
                                        )
                                        if tr_c.is_valid() and Int(
                                            tr_c.raw
                                        ) < Int(self.arenas.types.count()):
                                            match self.arenas.types.get(
                                                tr_c
                                            ).kind:
                                                case .trait_type(tref):
                                                    dc_pe = self.arenas.param_exprs.intern(
                                                        ParamExprNode.downcast(
                                                            dc_pe,
                                                            tref,
                                                        )
                                                    )
                                                case .trait_intersection(tsp):
                                                    var tv = self.arenas.types.trait_ref_slice_view(
                                                        tsp
                                                    )
                                                    var tlist = List[
                                                        TraitRefId
                                                    ](capacity=len(tv))
                                                    for ti in range(len(tv)):
                                                        tlist.append(tv[ti])
                                                    for ti in range(len(tlist)):
                                                        dc_pe = self.arenas.param_exprs.intern(
                                                            ParamExprNode.downcast(
                                                                dc_pe,
                                                                tlist[ti],
                                                            )
                                                        )
                                                case _:
                                                    pass
                                    return (dc_pe, None)
        var elem_opt = self._param_list_elem_type_for_expr(
            diag, file_id, ast_idx, base_u, scope, eff_site
        )
        if elem_opt:
            var cargs = _snapshot_ast_call_args_fn(
                self.files.asts[Int(ast_idx)], args_span
            )
            if len(cargs) == 1:
                var bpe = self._lower_ast_to_param_expr(
                    diag, file_id, ast_idx, base_u, scope, eff_site
                )
                if bpe[1]:
                    return bpe
                var ipe = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    cargs[0].value,
                    scope,
                    cargs[0].span,
                )
                if ipe[1]:
                    return ipe
                if bpe[0].is_valid() and ipe[0].is_valid():
                    return (
                        self.arenas.param_exprs.intern(
                            ParamExprNode.param_list_get(
                                bpe[0], ipe[0], elem_opt.value()
                            )
                        ),
                        None,
                    )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_sub_mlir_and_fn(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        base_u: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if base_u.is_valid():
            var bk = self.files.asts[Int(ast_idx)].get_expr(base_u).kind
            if case .attr_ref(_, sub_msym, _) = bk:
                if sub_msym == StringInterner.SYM_GET_ELEMENT:
                    var el_oid = self._lower_ast_to_origin_id(
                        diag, file_id, ast_idx, cur, scope, eff_site
                    )
                    return (_pe_orig(self.arenas, el_oid), None)
            var sub_fd = DeclId.INVALID
            var sub_bound = SliceSpan.EMPTY
            if case .decl_ref(bsym, _) = bk:
                var bsym_v: UInt32 = bsym
                if bsym_v == StringInterner.SYM_MLIR_ATTR:
                    var ma_args = _snapshot_ast_call_args_fn(
                        self.files.asts[Int(ast_idx)], args_span
                    )
                    var ma_txt = String("")
                    for mai in range(len(ma_args)):
                        var mau = self.files.asts[Int(ast_idx)].unwrap_parens(
                            ma_args[mai].value
                        )
                        if not mau.is_valid():
                            continue
                        var mak = (
                            self.files.asts[Int(ast_idx)].get_expr(mau).kind
                        )
                        if case .decl_ref(ms_id, is_esc) = mak:
                            if is_esc:
                                ma_txt += String(
                                    self.arenas.interner.resolve_ref(ms_id)
                                )
                        elif case .string_lit(sp_ma, _) = mak:
                            var sv_ma = self.files.asts[Int(ast_idx)].view_syms(
                                sp_ma
                            )
                            for svi in range(len(sv_ma)):
                                ma_txt += String(
                                    self.arenas.interner.resolve_ref(sv_ma[svi])
                                )
                    if case .some(ma_iv) = (
                        parse_mlir_attr_struct_int_val(ma_txt)
                    ):
                        return (
                            self.arenas.param_exprs.make_int(ma_iv, int_tid),
                            None,
                        )
                    if ": !pop.float_literal" in ma_txt:
                        var pfl_t = self.arenas.types.intern(
                            TypeKind.pop_float_literal_type()
                        )
                        return (
                            self.arenas.param_exprs.intern(
                                ParamExprNode.value(PValue.float_val(0, pfl_t))
                            ),
                            None,
                        )
                    if ": !pop.int_literal" in ma_txt:
                        var pil_t = self.arenas.types.intern(
                            TypeKind.pop_int_literal_type()
                        )
                        return (
                            self.arenas.param_exprs.make_int(0, pil_t),
                            None,
                        )
                    if ma_txt.startswith("#kgen.target<"):
                        var tgt_sym_db = self.arenas.interner.intern(ma_txt)
                        return (
                            self.arenas.param_exprs.intern(
                                ParamExprNode.value(
                                    PValue.target_val(tgt_sym_db)
                                )
                            ),
                            None,
                        )
                    if "#lit.origin.element<" in ma_txt:
                        var oe_id = self._lower_ast_to_origin_id(
                            diag, file_id, ast_idx, cur, scope, eff_site
                        )
                        return (_pe_orig(self.arenas, oe_id), None)
                var bhits = self.lookup_in_scope_with_wildcards(
                    diag, scope, bsym_v, eff_site
                )
                if len(bhits) == 0:
                    bhits = self.lookup_prelude_symbol(diag, bsym_v)
                if len(bhits) > 0:
                    var fd_c = self._unwrap_import_resolving(
                        diag, bhits[0], eff_site
                    )
                    if (
                        self.arenas.decls.is_valid_id(fd_c)
                        and self.arenas.decls.get_entry(fd_c).kind
                        == DeclKind.alias_decl
                    ):
                        var ok_sub = self.arenas.std_symbols.kind_of_decl(fd_c)
                        if (
                            ok_sub == StdSymbolKind.any_origin
                            or ok_sub == StdSymbolKind.untracked_origin
                        ):
                            var o_sub = self._lower_ast_to_origin_id(
                                diag,
                                file_id,
                                ast_idx,
                                cur,
                                scope,
                                eff_site,
                            )
                            if o_sub.is_valid():
                                return (
                                    _pe_orig(self.arenas, o_sub),
                                    None,
                                )
                    if not self._prelude_checked:
                        _ = self.lookup_prelude_symbol(
                            diag, StringInterner.SYM_SELF
                        )
                    if self.arenas.decls.is_valid_id(fd_c) and (
                        self.arenas.decls.get_entry(fd_c).kind
                        == DeclKind.fn_decl
                        or _is_bool_alias_decl_pe(
                            self.arenas,
                            self.pg,
                            self.files,
                            self.decl_ast_ref,
                            self.import_resolved_target,
                            self._prelude_scope,
                            fd_c,
                        )
                    ):
                        sub_fd = fd_c
            elif case .attr_ref(_, _, _) = bk:
                var bpe_fn = self._lower_ast_to_param_expr(
                    diag, file_id, ast_idx, base_u, scope, eff_site
                )
                if bpe_fn[1]:
                    return (ParamExprId.INVALID, bpe_fn[1])
                var fn_gb = _extract_fn_decl_and_bound_from_gen_pe(
                    self.arenas, bpe_fn[0]
                )
                sub_fd = fn_gb[0]
                sub_bound = fn_gb[1]
            if sub_fd.is_valid():
                _ = self.resolve_decl_signature(diag, sub_fd, eff_site)
                var args_snap = _snapshot_ast_call_args_fn(
                    self.files.asts[Int(ast_idx)], args_span
                )
                var fpes = List[ParamExprId]()
                var fr = self._lower_ast_args_into_pes(
                    diag, file_id, ast_idx, args_snap, scope, fpes
                )
                if fr[1]:
                    return (ParamExprId.INVALID, fr[1])
                if fr[0]:
                    return (
                        _reorder_and_make_fn_gen_pe(
                            self.arenas,
                            sub_fd,
                            sub_bound,
                            args_snap,
                            fpes,
                        ),
                        None,
                    )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_sub_alias_find(
        mut self,
        mut diag: DiagnosticEngine,
        ast_idx: UInt32,
        base_u: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
        mut alias_sub_d: DeclId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        alias_sub_d = DeclId.INVALID
        if base_u.is_valid():
            if case .decl_ref(sbsym, _) = (
                self.files.asts[Int(ast_idx)].get_expr(base_u).kind
            ):
                var sbhits = self.lookup_in_scope_with_wildcards(
                    diag, scope, sbsym, eff_site
                )
                if len(sbhits) > 0:
                    var sbd = self._unwrap_import_resolving(
                        diag, sbhits[0], eff_site
                    )
                    if (
                        self.arenas.decls.is_valid_id(sbd)
                        and self.arenas.decls.get_entry(sbd).kind
                        == DeclKind.alias_decl
                    ):
                        alias_sub_d = sbd
                        if self.arenas.decls.has_signature(sbd):
                            var sbt = self.arenas.types.resolve_canonical(
                                self.arenas.decls.get_signature(sbd).type_id
                            )
                            var is_type_or_list_alias = False
                            if sbt.is_valid() and Int(sbt.raw) < Int(
                                self.arenas.types.count()
                            ):
                                match self.arenas.types.get(sbt).kind:
                                    case (
                                        .meta_type(_)
                                        | .type_type()
                                        | .generator_type(_, _, _)
                                        | .param_list_type(_)
                                        | .non_struct_type()
                                    ):
                                        is_type_or_list_alias = True
                                    case .struct_type(sb_sd, _):
                                        var sb_sdu = (
                                            self._unwrap_import_resolving(
                                                diag, sb_sd, eff_site
                                            )
                                        )
                                        var sb_k = self.arenas.std_symbols.kind_of_decl(
                                            sb_sdu
                                        )
                                        if (
                                            sb_k == StdSymbolKind.type_list
                                            or sb_k
                                            == StdSymbolKind.parameter_list
                                            or sb_k == StdSymbolKind.variadic
                                        ):
                                            is_type_or_list_alias = True
                                    case _:
                                        pass
                            if not is_type_or_list_alias:
                                return (ParamExprId.INVALID, None)
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_sub_mojo_alias_fold(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        args_span: SliceSpan,
        alias_sub_d: DeclId,
        tres_tid_opt: Optional[TypeId],
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if (
            self.arenas.decls.is_valid_id(alias_sub_d)
            and self.arenas.decls.get_entry(alias_sub_d).source_kind
            == DeclOriginSource.mojo_source
        ):
            var tres_collapsed = True
            if tres_tid_opt:
                var tc_al = self.arenas.types.resolve_canonical(
                    tres_tid_opt.value()
                )
                if (
                    tc_al.is_valid()
                    and tc_al != self.arenas.types.type_type()
                    and Int(tc_al.raw) < Int(self.arenas.types.count())
                ):
                    match self.arenas.types.get(tc_al).kind:
                        case .param_list_type(pel_al):
                            var pel_al_c = pel_al
                            if (
                                pel_al_c.is_valid()
                                and pel_al_c != self.arenas.types.type_type()
                            ):
                                tres_collapsed = False
                        case .generator_type(_, _, _):
                            pass
                        case .mlir_int_type(1, _):
                            pass
                        case .struct_type(al_bsd, _):
                            var al_bsdu = self._unwrap_import_resolving(
                                diag, al_bsd, eff_site
                            )
                            if not self.arenas.std_symbols.is_kind(
                                al_bsdu, StdSymbolKind.bool_type
                            ):
                                tres_collapsed = False
                        case _:
                            tres_collapsed = False
            if tres_collapsed and self.arenas.decls.has_signature(alias_sub_d):
                var alias_rhs_keep_apply = False
                if case .some(cd_al_s) = _lookup_comptime_decl_ast(
                    self.files, self.decl_ast_ref, alias_sub_d
                ):
                    if cd_al_s[1].type_ann.is_valid():
                        alias_rhs_keep_apply = True
                    var al_iu = self.files.asts[Int(cd_al_s[0])].unwrap_parens(
                        cd_al_s[1].init_expr
                    )
                    if not alias_rhs_keep_apply and al_iu.is_valid():
                        match self.files.asts[Int(cd_al_s[0])].get_expr(
                            al_iu
                        ).kind:
                            case (
                                .call(_, _)
                                | .binary_op(_, _, _)
                                | .unary_op(_, _)
                                | .if_else(_, _, _)
                            ):
                                alias_rhs_keep_apply = True
                            case .subscript(al_sb, _):
                                var al_sbu = self.files.asts[
                                    Int(cd_al_s[0])
                                ].unwrap_parens(al_sb)
                                if al_sbu.is_valid():
                                    if case .attr_ref(_, _, _) = (
                                        self.files.asts[Int(cd_al_s[0])]
                                        .get_expr(al_sbu)
                                        .kind
                                    ):
                                        alias_rhs_keep_apply = True
                            case _:
                                pass
                var asbt = self.arenas.types.resolve_canonical(
                    self.arenas.decls.get_signature(alias_sub_d).type_id
                )
                if (
                    alias_rhs_keep_apply
                    and asbt.is_valid()
                    and Int(asbt.raw) < Int(self.arenas.types.count())
                ):
                    if case .generator_type(_, _, _) = (
                        self.arenas.types.get(asbt).kind
                    ):
                        var a_snap = _snapshot_ast_call_args_fn(
                            self.files.asts[Int(ast_idx)], args_span
                        )
                        var a_pes = List[ParamExprId]()
                        var a_lr = self._lower_ast_args_into_pes(
                            diag,
                            file_id,
                            ast_idx,
                            a_snap,
                            scope,
                            a_pes,
                        )
                        if a_lr[1]:
                            return (ParamExprId.INVALID, a_lr[1])
                        var fn_pdr = self.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(alias_sub_d, asbt)
                        )
                        var args_sp_pe = self.arenas.param_exprs.push_args(
                            ImmSpan(a_pes)
                        ) if a_lr[0] else SliceSpan.EMPTY
                        return (
                            self.arenas.param_exprs.intern(
                                ParamExprNode.apply(
                                    fn_pdr,
                                    args_sp_pe,
                                    self.arenas.types.type_type(),
                                )
                            ),
                            None,
                        )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_sub_mojoc_alias_fold(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        args_span: SliceSpan,
        alias_sub_d: DeclId,
        tres_tid_opt: Optional[TypeId],
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if (
            self.arenas.decls.is_valid_id(alias_sub_d)
            and self.arenas.decls.get_entry(alias_sub_d).source_kind
            != DeclOriginSource.mojo_source
            and self.arenas.decls.has_signature(alias_sub_d)
        ):
            var m_collapsed = True
            if tres_tid_opt:
                var tc_m = self.arenas.types.resolve_canonical(
                    tres_tid_opt.value()
                )
                if (
                    tc_m.is_valid()
                    and tc_m != self.arenas.types.type_type()
                    and Int(tc_m.raw) < Int(self.arenas.types.count())
                ):
                    if case .generator_type(_, _, _) = (
                        self.arenas.types.get(tc_m).kind
                    ):
                        pass
                    else:
                        m_collapsed = False
            if m_collapsed:
                var asbt_m = self.arenas.types.resolve_canonical(
                    self.arenas.decls.get_signature(alias_sub_d).type_id
                )
                if asbt_m.is_valid() and Int(asbt_m.raw) < Int(
                    self.arenas.types.count()
                ):
                    if case .generator_type(gp_sp_m, _, _) = (
                        self.arenas.types.get(asbt_m).kind
                    ):
                        var gp_m_v = self.arenas.types.fn_param_slice_view(
                            gp_sp_m
                        )
                        var n_gpm = len(gp_m_v)
                        var single_var_m = False
                        var var_el_m = self.arenas.types.type_type()
                        if n_gpm == 1:
                            var pk_m0 = gp_m_v[0].passing
                            var gp_m0_tid = gp_m_v[0].type_id
                            if (
                                pk_m0 == PassingKind.variadic_types
                                or pk_m0 == PassingKind.variadic_vals
                            ):
                                single_var_m = True
                            var pt_m0 = self.arenas.types.resolve_canonical(
                                gp_m0_tid
                            )
                            if pt_m0.is_valid() and Int(pt_m0.raw) < Int(
                                self.arenas.types.count()
                            ):
                                if case .param_list_type(et_m0) = (
                                    self.arenas.types.get(pt_m0).kind
                                ):
                                    single_var_m = True
                                    var_el_m = et_m0
                                elif single_var_m:
                                    var_el_m = pt_m0
                        var a_snap_m = _snapshot_ast_call_args_fn(
                            self.files.asts[Int(ast_idx)], args_span
                        )
                        var a_pes_m = List[ParamExprId]()
                        var a_lr_m = self._lower_ast_args_into_pes(
                            diag,
                            file_id,
                            ast_idx,
                            a_snap_m,
                            scope,
                            a_pes_m,
                        )
                        if a_lr_m[1]:
                            return (ParamExprId.INVALID, a_lr_m[1])
                        if a_lr_m[0]:
                            var packed_m = List[ParamExprId]()
                            if single_var_m:
                                var v_els_m = List[ParamExprId](
                                    capacity=len(a_pes_m)
                                )
                                for mi in range(len(a_pes_m)):
                                    var me_i = a_pes_m[mi]
                                    if (
                                        mi < len(a_snap_m)
                                        and a_snap_m[mi].unpack_style
                                        == AstArgUnpackStyle.star
                                        and me_i.is_valid()
                                        and Int(me_i.raw)
                                        < len(self.arenas.param_exprs.nodes)
                                    ):
                                        if case .unpacked(_) = (
                                            self.arenas.param_exprs.nodes[
                                                Int(me_i.raw)
                                            ]
                                        ):
                                            pass
                                        else:
                                            me_i = (
                                                self.arenas.param_exprs.intern(
                                                    ParamExprNode.unpacked(me_i)
                                                )
                                            )
                                    v_els_m.append(me_i)
                                if (
                                    len(v_els_m) == 1
                                    and len(a_snap_m) >= 1
                                    and a_snap_m[0].unpack_style
                                    == AstArgUnpackStyle.star
                                ):
                                    packed_m.append(v_els_m[0])
                                else:
                                    packed_m.append(
                                        self.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.param_list_val(
                                                    var_el_m,
                                                    self.arenas.param_exprs.push_args(
                                                        ImmSpan(v_els_m)
                                                    ),
                                                )
                                            )
                                        )
                                    )
                            else:
                                for mi in range(len(a_pes_m)):
                                    var me_i = a_pes_m[mi]
                                    if (
                                        mi < len(a_snap_m)
                                        and a_snap_m[mi].unpack_style
                                        == AstArgUnpackStyle.star
                                        and me_i.is_valid()
                                        and Int(me_i.raw)
                                        < len(self.arenas.param_exprs.nodes)
                                    ):
                                        if case .unpacked(_) = (
                                            self.arenas.param_exprs.nodes[
                                                Int(me_i.raw)
                                            ]
                                        ):
                                            pass
                                        else:
                                            me_i = (
                                                self.arenas.param_exprs.intern(
                                                    ParamExprNode.unpacked(me_i)
                                                )
                                            )
                                    packed_m.append(me_i)
                            var fn_pdr_m = self.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(
                                    alias_sub_d, asbt_m
                                )
                            )
                            var args_sp_m = self.arenas.param_exprs.push_args(
                                ImmSpan(packed_m)
                            )
                            return (
                                self.arenas.param_exprs.intern(
                                    ParamExprNode.apply(
                                        fn_pdr_m,
                                        args_sp_m,
                                        self.arenas.types.type_type(),
                                    )
                                ),
                                None,
                            )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_subscript(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        base: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        var base_u = self.files.asts[Int(ast_idx)].unwrap_parens(base)
        var h1 = False
        var r1 = self._lower_pe_sub_origin_and_downcast(
            diag, file_id, ast_idx, cur, base_u, args_span, scope, eff_site, h1
        )
        if h1:
            return r1
        var h2 = False
        var r2 = self._lower_pe_sub_mlir_and_fn(
            diag,
            file_id,
            ast_idx,
            cur,
            base_u,
            args_span,
            scope,
            eff_site,
            int_tid,
            h2,
        )
        if h2:
            return r2
        var alias_sub_d = DeclId.INVALID
        var h3 = False
        var r3 = self._lower_pe_sub_alias_find(
            diag, ast_idx, base_u, scope, eff_site, alias_sub_d, h3
        )
        if h3:
            return r3
        var tres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, cur, scope, eff_site
        )
        if tres[1]:
            return (
                self.arenas.param_exprs.make_error_pval(tres[1].value()),
                tres[1],
            )
        var h4 = False
        var r4 = self._lower_pe_sub_mojo_alias_fold(
            diag,
            file_id,
            ast_idx,
            args_span,
            alias_sub_d,
            tres[0],
            scope,
            eff_site,
            h4,
        )
        if h4:
            return r4
        var h5 = False
        var r5 = self._lower_pe_sub_mojoc_alias_fold(
            diag,
            file_id,
            ast_idx,
            args_span,
            alias_sub_d,
            tres[0],
            scope,
            eff_site,
            h5,
        )
        if h5:
            return r5
        return _type_res_to_param_expr(self.arenas, tres)

    @inline(.never)
    def _lower_pe_call_decl_builtins(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        sym: UInt32,
        cargs: List[AstCallArg],
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if (
            StdSymbols.classify_sym(sym, self.arenas.interner)[0]
            == StdSymbolKind.dtype
            and len(cargs) == 1
        ):
            var dt_hits = self.lookup_in_scope_with_wildcards(
                diag, scope, sym, eff_site
            )
            if len(dt_hits) == 0:
                dt_hits = self.lookup_prelude_symbol(diag, sym)
            var is_std_dtype_ctor = False
            if len(dt_hits) > 0:
                var dt_d = self._unwrap_import_resolving(
                    diag, dt_hits[0], eff_site
                )
                if self.arenas.std_symbols.is_kind(dt_d, StdSymbolKind.dtype):
                    var dt_ek = self.arenas.decls.get_entry(dt_d).kind
                    if (
                        dt_ek == DeclKind.struct_decl
                        or dt_ek == DeclKind.alias_decl
                    ):
                        is_std_dtype_ctor = True
            if is_std_dtype_ctor:
                var dt_ar = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    cargs[0].value,
                    scope,
                    cargs[0].span,
                )
                if dt_ar[0].is_valid() and Int(dt_ar[0].raw) < len(
                    self.arenas.param_exprs.nodes
                ):
                    if case .value(.dtype_val(_)) = (
                        self.arenas.param_exprs.nodes[Int(dt_ar[0].raw)]
                    ):
                        return (dt_ar[0], None)
        var cname = self.arenas.interner.resolve_ref(sym)
        if cname == "next_power_of_two" and len(cargs) == 1:
            var np_hits = self.lookup_in_scope_with_wildcards(
                diag, scope, sym, eff_site
            )
            if len(np_hits) == 0:
                np_hits = self.lookup_prelude_symbol(diag, sym)
            var is_std_np2 = False
            for nhi in range(len(np_hits)):
                var np_d = self._unwrap_import_resolving(
                    diag, np_hits[nhi], eff_site
                )
                if self.arenas.decls.is_valid_id(
                    np_d
                ) and self.is_std_package_decl(np_d):
                    var np_e = self.arenas.decls.get_entry(np_d).copy()
                    if (
                        np_e.kind == DeclKind.fn_decl
                        and self.arenas.interner.resolve_ref(np_e.name_sym)
                        == "next_power_of_two"
                    ):
                        is_std_np2 = True
                        break
            if is_std_np2:
                var np_ar = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    cargs[0].value,
                    scope,
                    cargs[0].span,
                )
                if np_ar[1]:
                    return np_ar
                if np_ar[0].is_valid() and Int(np_ar[0].raw) < len(
                    self.arenas.param_exprs.nodes
                ):
                    var np_iv: Optional[Int64] = None
                    match self.arenas.param_exprs.nodes[Int(np_ar[0].raw)]:
                        case .value(.int_val(iv_n, _)):
                            np_iv = iv_n
                        case .param_decl_ref(pdr_n, _):
                            var pdr_u = unwrap_import_decl_cached(
                                self.arenas.decls,
                                self.import_resolved_target,
                                pdr_n,
                            )
                            if self.arenas.decls.is_valid_id(pdr_u):
                                if self.arenas.decls.has_body(pdr_u):
                                    if case .some(.int_val(iv_b, _)) = (
                                        self.arenas.decls.get_body(
                                            pdr_u
                                        ).comptime_value
                                    ):
                                        np_iv = iv_b
                                if not np_iv:
                                    if case .some(cd_np) = (
                                        _lookup_comptime_decl_ast(
                                            self.files,
                                            self.decl_ast_ref,
                                            pdr_u,
                                        )
                                    ):
                                        var init_np = self.files.asts[
                                            Int(cd_np[0])
                                        ].unwrap_parens(cd_np[1].init_expr)
                                        if init_np.is_valid():
                                            if case .int_lit(iv_l, _, _) = (
                                                self.files.asts[Int(cd_np[0])]
                                                .get_expr(init_np)
                                                .kind
                                            ):
                                                np_iv = Int64(iv_l)
                        case _:
                            pass
                    if case .some(iv_v) = np_iv:
                        var p2: Int64 = 1
                        var p2_ok = True
                        if iv_v > 1:
                            while p2 < iv_v:
                                if p2 > (Int64.max // 2):
                                    p2_ok = False
                                    break
                                p2 *= 2
                        if p2_ok:
                            return (
                                self.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.int_val(p2, int_tid)
                                    )
                                ),
                                None,
                            )
        if (cname == "ceildiv" or cname == "min" or cname == "max") and len(
            cargs
        ) == 2:
            var ar0 = self._lower_ast_to_param_expr(
                diag,
                file_id,
                ast_idx,
                cargs[0].value,
                scope,
                cargs[0].span,
            )
            if ar0[1]:
                return ar0
            var ar1 = self._lower_ast_to_param_expr(
                diag,
                file_id,
                ast_idx,
                cargs[1].value,
                scope,
                cargs[1].span,
            )
            if ar1[1]:
                return ar1
            if ar0[0].is_valid() and ar1[0].is_valid():
                return (
                    _fold_ceildiv_min_max_pe(
                        self.arenas,
                        cname,
                        ar0[0],
                        ar1[0],
                        int_tid,
                    ),
                    None,
                )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_call_decl_hits(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        sym: UInt32,
        cargs: List[AstCallArg],
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var hits = self.lookup_in_scope_with_wildcards(
            diag, scope, sym, eff_site
        )
        if len(hits) == 0:
            hits = self.lookup_prelude_symbol(diag, sym)
        if len(hits) > 0:
            var td = self._unwrap_import_resolving(diag, hits[0], eff_site)
            var te = self.arenas.decls.get_entry(td).copy()
            if te.is_erroneous:
                return (
                    self.arenas.param_exprs.make_error_pval(te.primary_diag),
                    te.primary_diag,
                )
            if (
                te.kind == DeclKind.struct_decl
                or te.kind == DeclKind.enum_decl
                or te.kind == DeclKind.union_decl
            ):
                _ = self.resolve_decl_signature(diag, td, eff_site)
                var arg_pes = List[ParamExprId](capacity=len(cargs))
                var all_ok = True
                for ai in range(len(cargs)):
                    var ar = self._lower_ast_to_param_expr(
                        diag,
                        file_id,
                        ast_idx,
                        cargs[ai].value,
                        scope,
                        cargs[ai].span,
                    )
                    if ar[1]:
                        return ar
                    if ar[0].is_valid():
                        arg_pes.append(ar[0])
                    else:
                        all_ok = False
                if all_ok:
                    var st_tid = self.arenas.types.intern(
                        TypeKind.struct_type(td, SliceSpan.EMPTY)
                    )
                    return (
                        self.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.struct_val(
                                    st_tid,
                                    self.arenas.param_exprs.push_args(
                                        ImmSpan(arg_pes)
                                    ),
                                )
                            )
                        ),
                        None,
                    )
            if te.kind == DeclKind.fn_decl or te.kind == DeclKind.alias_decl:
                var tsig = self.resolve_decl_signature(diag, td, eff_site)
                var is_type_alias = (
                    te.kind == DeclKind.alias_decl
                    and _is_alias_type_sig_generator_meta(
                        self.arenas, tsig.type_id
                    )
                )
                if not is_type_alias:
                    var arg_pes = List[ParamExprId](capacity=len(cargs))
                    var r_ca = self._lower_ast_args_into_pes(
                        diag,
                        file_id,
                        ast_idx,
                        cargs,
                        scope,
                        arg_pes,
                    )
                    if r_ca[1]:
                        return (ParamExprId.INVALID, r_ca[1])
                    if r_ca[0]:
                        return (
                            _make_fn_apply_pe(
                                self.arenas,
                                td,
                                tsig.type_id,
                                arg_pes,
                            ),
                            None,
                        )
                elif self.is_std_package_decl(td) and len(cargs) >= 1:
                    var alias_rtid = self._unwrap_meta_type_id(tsig.type_id)
                    var a_fcls = _classify_float_or_simd_type_fn(
                        self.arenas,
                        self.pg,
                        self.import_resolved_target,
                        alias_rtid,
                    )
                    var is_single_int_lit = False
                    if len(cargs) == 1:
                        var cu0 = self.files.asts[Int(ast_idx)].unwrap_parens(
                            cargs[0].value
                        )
                        if cu0.is_valid():
                            if case .int_lit(_, _, _) = (
                                self.files.asts[Int(ast_idx)].get_expr(cu0).kind
                            ):
                                is_single_int_lit = True
                    if a_fcls[0] and not is_single_int_lit:
                        var arg_pes = List[ParamExprId](capacity=len(cargs))
                        var r_ca = self._lower_ast_args_into_pes(
                            diag,
                            file_id,
                            ast_idx,
                            cargs,
                            scope,
                            arg_pes,
                        )
                        if r_ca[1]:
                            return (
                                ParamExprId.INVALID,
                                r_ca[1],
                            )
                        if r_ca[0]:
                            var fn_ty_pe = self.arenas.param_exprs.make_type(
                                alias_rtid
                            )
                            var ap_pe = self.arenas.param_exprs.intern(
                                ParamExprNode.apply(
                                    fn_ty_pe,
                                    self.arenas.param_exprs.push_args(
                                        ImmSpan(arg_pes)
                                    ),
                                    alias_rtid,
                                )
                            )
                            self.arenas.param_exprs.mark_may_be_float(ap_pe)
                            return (ap_pe, None)
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_call_sub_attr(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        callee_u: ExprId,
        list_base: ExprId,
        msym: UInt32,
        sargs: List[AstCallArg],
        cargs: List[AstCallArg],
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if (
            self.arenas.interner.resolve_ref(msym) == "all_conforms_to"
            and len(sargs) >= 1
            and len(cargs) == 0
        ):
            var lpe = self._lower_ast_to_param_expr(
                diag,
                file_id,
                ast_idx,
                list_base,
                scope,
                eff_site,
            )
            if lpe[1]:
                return lpe
            var tr_res = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                sargs[0].value,
                scope,
                sargs[0].span,
            )
            if tr_res[1]:
                return (
                    self.arenas.param_exprs.make_error_pval(tr_res[1].value()),
                    tr_res[1],
                )
            if lpe[0].is_valid() and tr_res[0]:
                var conf_pe = _lower_conforms_to_trait_pe(
                    self.arenas,
                    lpe[0],
                    tr_res[0].value(),
                )
                if conf_pe.is_valid():
                    return (conf_pe, None)
        else:
            var mnm_sub = self.arenas.interner.resolve_ref(msym)
            var top_d_sub = self._active_top_decl()
            var in_std_where = self.arenas.decls.is_valid_id(
                top_d_sub
            ) and self.is_std_package_decl(top_d_sub)
            var is_std_tpl_ctor = False
            if (
                msym == StringInterner.SYM_OF_LOWER
                or msym == StringInterner.SYM_OF_UPPER
                or mnm_sub == "_concat"
                or mnm_sub == "_Concat"
            ):
                var lbu_sub = self.files.asts[Int(ast_idx)].unwrap_parens(
                    list_base
                )
                if lbu_sub.is_valid():
                    if case .decl_ref(lb_sym, _) = (
                        self.files.asts[Int(ast_idx)].get_expr(lbu_sub).kind
                    ):
                        var lb_sym_c: UInt32 = lb_sym
                        var lb_hits = self.lookup_in_scope_with_wildcards(
                            diag,
                            scope,
                            lb_sym_c,
                            eff_site,
                        )
                        if len(lb_hits) == 0:
                            lb_hits = self.lookup_prelude_symbol(diag, lb_sym_c)
                        if len(lb_hits) > 0:
                            var lbd = self._unwrap_import_resolving(
                                diag,
                                lb_hits[0],
                                eff_site,
                            )
                            var lb_k = self.arenas.std_symbols.kind_of_decl(lbd)
                            if (
                                lb_k == StdSymbolKind.type_list
                                or lb_k == StdSymbolKind.parameter_list
                            ):
                                is_std_tpl_ctor = True
            if (
                is_std_tpl_ctor
                and (
                    msym == StringInterner.SYM_OF_LOWER
                    or msym == StringInterner.SYM_OF_UPPER
                )
                and len(cargs) == 0
            ):
                var of_pes = List[ParamExprId]()
                var of_ok = True
                for soi in range(len(sargs)):
                    if sargs[soi].keyword_sym != 0:
                        continue
                    var so_r = self._lower_ast_to_param_expr(
                        diag,
                        file_id,
                        ast_idx,
                        sargs[soi].value,
                        scope,
                        sargs[soi].span,
                    )
                    if so_r[1]:
                        return so_r
                    if not so_r[0].is_valid():
                        of_ok = False
                        break
                    of_pes.append(so_r[0])
                if of_ok:
                    return (
                        self.arenas.param_exprs.intern(
                            ParamExprNode.value(
                                PValue.param_list_val(
                                    self.arenas.types.type_type(),
                                    self.arenas.param_exprs.push_args(
                                        ImmSpan(of_pes)
                                    ),
                                )
                            )
                        ),
                        None,
                    )
            if not in_std_where and not is_std_tpl_ctor:
                var lpe_m = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    list_base,
                    scope,
                    eff_site,
                )
                if lpe_m[1]:
                    return lpe_m
                if lpe_m[0].is_valid():
                    var bool_t_m = self.arenas.types.intern(
                        TypeKind.mlir_int_type(1, False)
                    )
                    var all_m_pes = List[ParamExprId](
                        capacity=len(sargs) + len(cargs)
                    )
                    _ = self._lower_ast_args_into_pes(
                        diag,
                        file_id,
                        ast_idx,
                        sargs,
                        scope,
                        all_m_pes,
                    )
                    _ = self._lower_ast_args_into_pes(
                        diag,
                        file_id,
                        ast_idx,
                        cargs,
                        scope,
                        all_m_pes,
                    )
                    var fn_m_pe = self.arenas.param_exprs.intern(
                        ParamExprNode.struct_extract_named(
                            lpe_m[0], msym, bool_t_m
                        )
                    )
                    return (
                        self.arenas.param_exprs.intern(
                            ParamExprNode.apply(
                                fn_m_pe,
                                self.arenas.param_exprs.push_args(
                                    ImmSpan(all_m_pes)
                                ),
                                bool_t_m,
                            )
                        ),
                        None,
                    )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_call_sub_decl_kw_bind(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        td: DeclId,
        te: DeclEntry,
        tsig: DeclSignature,
        sargs: List[AstCallArg],
        cargs: List[AstCallArg],
        has_sarg_kw: Bool,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        if has_sarg_kw and te.kind == DeclKind.fn_decl:
            var fp_span_b = SliceSpan.EMPTY
            var st_bc = self.arenas.types.resolve_canonical(tsig.type_id)
            if st_bc.is_valid() and Int(st_bc.raw) < Int(
                self.arenas.types.count()
            ):
                match self.arenas.types.get(st_bc).kind:
                    case .fn_type(ps_b, _, _, _):
                        fp_span_b = ps_b
                    case .generator_type(ps_b, _, _):
                        fp_span_b = ps_b
                    case _:
                        pass
            var n_fp_b = Int(fp_span_b.count)
            if n_fp_b > 0:
                var slot_pes_b = List[ParamExprId](capacity=n_fp_b)
                for _ in range(n_fp_b):
                    slot_pes_b.append(ParamExprId.INVALID)
                var kw_match_ok = True
                var pos_cursor = 0
                for sai in range(len(sargs)):
                    var ar_b = self._lower_ast_to_param_expr(
                        diag,
                        file_id,
                        ast_idx,
                        sargs[sai].value,
                        scope,
                        sargs[sai].span,
                    )
                    if ar_b[1]:
                        return (
                            ParamExprId.INVALID,
                            ar_b[1],
                        )
                    if not ar_b[0].is_valid():
                        kw_match_ok = False
                        break
                    var fp_specs_b = self.arenas.types.fn_param_slice_view(
                        fp_span_b
                    )
                    var kw_b = sargs[sai].keyword_sym
                    if kw_b != 0:
                        var found_kw = False
                        for fpi in range(n_fp_b):
                            if fp_specs_b[fpi].name_sym == kw_b:
                                slot_pes_b[fpi] = ar_b[0]
                                found_kw = True
                                break
                        if not found_kw:
                            kw_match_ok = False
                            break
                    else:
                        while pos_cursor < n_fp_b:
                            var pk_b = fp_specs_b[pos_cursor].passing
                            if (
                                pk_b == PassingKind.pos_or_kw
                                or pk_b == PassingKind.pos_only
                            ) and not slot_pes_b[pos_cursor].is_valid():
                                break
                            pos_cursor += 1
                        if pos_cursor < n_fp_b:
                            slot_pes_b[pos_cursor] = ar_b[0]
                            pos_cursor += 1
                        else:
                            kw_match_ok = False
                            break
                if kw_match_ok:
                    var ca_pes_b = List[ParamExprId](capacity=len(cargs))
                    var r_ca_b = self._lower_ast_args_into_pes(
                        diag,
                        file_id,
                        ast_idx,
                        cargs,
                        scope,
                        ca_pes_b,
                    )
                    if r_ca_b[1]:
                        return (
                            ParamExprId.INVALID,
                            r_ca_b[1],
                        )
                    if r_ca_b[0]:
                        var mask_pes_b = List[ParamExprId](capacity=n_fp_b)
                        var bval_pes_b = List[ParamExprId](capacity=len(sargs))
                        for fpi in range(n_fp_b):
                            if slot_pes_b[fpi].is_valid():
                                mask_pes_b.append(
                                    self.arenas.param_exprs.make_bool(True)
                                )
                                bval_pes_b.append(slot_pes_b[fpi])
                            else:
                                mask_pes_b.append(
                                    self.arenas.param_exprs.make_bool(False)
                                )
                        var ret_tid_b = _extract_call_return_type_fn(
                            self.arenas,
                            tsig.type_id,
                        )
                        var fn_pe_b = self.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(
                                td,
                                tsig.type_id if tsig.type_id.is_valid() else self.arenas.types.type_type(),
                            )
                        )
                        var bp_pe_b = self.arenas.param_exprs.intern(
                            ParamExprNode.bind_params(
                                fn_pe_b,
                                self.arenas.param_exprs.push_args(
                                    ImmSpan(mask_pes_b)
                                ),
                                self.arenas.param_exprs.push_args(
                                    ImmSpan(bval_pes_b)
                                ),
                            )
                        )
                        return (
                            self.arenas.param_exprs.intern(
                                ParamExprNode.apply(
                                    bp_pe_b,
                                    self.arenas.param_exprs.push_args(
                                        ImmSpan(ca_pes_b)
                                    ),
                                    ret_tid_b,
                                )
                            ),
                            None,
                        )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_call_sub_decl(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        callee_u: ExprId,
        sym: UInt32,
        sargs: List[AstCallArg],
        cargs: List[AstCallArg],
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var hits = self.lookup_in_scope_with_wildcards(
            diag, scope, sym, eff_site
        )
        if len(hits) == 0:
            hits = self.lookup_prelude_symbol(diag, sym)
        if len(hits) > 0:
            var td = self._unwrap_import_resolving(diag, hits[0], eff_site)
            var te = self.arenas.decls.get_entry(td).copy()
            if te.is_erroneous:
                return (
                    self.arenas.param_exprs.make_error_pval(te.primary_diag),
                    te.primary_diag,
                )
            if te.kind == DeclKind.fn_decl or te.kind == DeclKind.alias_decl:
                var tsig = self.resolve_decl_signature(diag, td, eff_site)
                var is_type_alias = (
                    te.kind == DeclKind.alias_decl
                    and _is_alias_type_sig_generator_meta(
                        self.arenas, tsig.type_id
                    )
                )
                if is_type_alias and len(cargs) == 0:
                    var ta_res = self._resolve_expr_for_cycles_and_type(
                        diag,
                        file_id,
                        ast_idx,
                        callee_u,
                        scope,
                        eff_site,
                    )
                    if ta_res[1]:
                        return (
                            ParamExprId.INVALID,
                            ta_res[1],
                        )
                    if ta_res[0]:
                        var ta_tid = self.arenas.types.resolve_canonical(
                            self._unwrap_meta_type_id(ta_res[0].value())
                        )
                        var ta_wrap_struct = False
                        if ta_tid.is_valid() and Int(ta_tid.raw) < Int(
                            self.arenas.types.count()
                        ):
                            if case .struct_type(
                                ta_sd, _
                            ) = self.arenas.types.get(ta_tid).kind:
                                var ta_sdu = self._unwrap_import_resolving(
                                    diag,
                                    ta_sd,
                                    eff_site,
                                )
                                var ta_k = self.arenas.std_symbols.kind_of_decl(
                                    ta_sdu
                                )
                                var is_ta_plist = (
                                    ta_k == StdSymbolKind.type_list
                                    or ta_k == StdSymbolKind.parameter_list
                                    or ta_k == StdSymbolKind.variadic
                                )
                                if not is_ta_plist:
                                    ta_wrap_struct = True
                        if ta_wrap_struct:
                            return (
                                self.arenas.param_exprs.intern(
                                    ParamExprNode.value(
                                        PValue.struct_val(
                                            ta_tid,
                                            SliceSpan.EMPTY,
                                        )
                                    )
                                ),
                                None,
                            )
                    var s_pes_ta = List[ParamExprId](capacity=len(sargs))
                    var r_sa_ta = self._lower_ast_args_into_pes(
                        diag,
                        file_id,
                        ast_idx,
                        sargs,
                        scope,
                        s_pes_ta,
                    )
                    if r_sa_ta[1]:
                        return (
                            ParamExprId.INVALID,
                            r_sa_ta[1],
                        )
                    if r_sa_ta[0]:
                        var td_pdr_ta = self.arenas.param_exprs.intern(
                            ParamExprNode.param_decl_ref(td, tsig.type_id)
                        )
                        return (
                            self.arenas.param_exprs.intern(
                                ParamExprNode.apply(
                                    td_pdr_ta,
                                    self.arenas.param_exprs.push_args(
                                        ImmSpan(s_pes_ta)
                                    ),
                                    self.arenas.types.type_type(),
                                )
                            ),
                            None,
                        )
                if not is_type_alias:
                    if (
                        self.is_std_package_decl(td)
                        and len(sargs) == 1
                        and len(cargs) == 0
                    ):
                        var sz_fn_nm = self.arenas.interner.resolve_ref(
                            te.name_sym
                        )
                        if (
                            sz_fn_nm == "size_of"
                            or sz_fn_nm == "align_of"
                            or sz_fn_nm == "bit_width_of"
                        ):
                            if case .some(
                                sz_val
                            ) = self._try_fold_std_size_of_call(
                                diag,
                                file_id,
                                ast_idx,
                                sargs[0].value,
                                scope,
                                sz_fn_nm,
                                eff_site,
                            ):
                                return (
                                    self.arenas.param_exprs.make_int(
                                        sz_val,
                                        int_tid,
                                    ),
                                    None,
                                )
                    var has_sarg_kw = False
                    for ski in range(len(sargs)):
                        if sargs[ski].keyword_sym != 0:
                            has_sarg_kw = True
                            break
                    var kw_handled = False
                    var kw_res = self._lower_pe_call_sub_decl_kw_bind(
                        diag,
                        file_id,
                        ast_idx,
                        td,
                        te,
                        tsig,
                        sargs,
                        cargs,
                        has_sarg_kw,
                        scope,
                        eff_site,
                        int_tid,
                        kw_handled,
                    )
                    if kw_handled:
                        return kw_res
                    var all_pes = List[ParamExprId](
                        capacity=len(sargs) + len(cargs)
                    )
                    var r_sa = self._lower_ast_args_into_pes(
                        diag,
                        file_id,
                        ast_idx,
                        sargs,
                        scope,
                        all_pes,
                    )
                    if r_sa[1]:
                        return (
                            ParamExprId.INVALID,
                            r_sa[1],
                        )
                    var r_ca2 = self._lower_ast_args_into_pes(
                        diag,
                        file_id,
                        ast_idx,
                        cargs,
                        scope,
                        all_pes,
                    )
                    if r_ca2[1]:
                        return (
                            ParamExprId.INVALID,
                            r_ca2[1],
                        )
                    if r_sa[0] and r_ca2[0]:
                        return (
                            _make_fn_apply_pe(
                                self.arenas,
                                td,
                                tsig.type_id,
                                all_pes,
                            ),
                            None,
                        )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_call_attr_ref_zero_and_plist(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base_e: ExprId,
        msym: UInt32,
        cargs: List[AstCallArg],
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var mname = self.arenas.interner.resolve_ref(msym)
        if len(cargs) == 0:
            var ct_bu = self.files.asts[Int(ast_idx)].unwrap_parens(base_e)
            if ct_bu.is_valid():
                if case .decl_ref(ct_bsym_r, _) = (
                    self.files.asts[Int(ast_idx)].get_expr(ct_bu).kind
                ):
                    var ct_bsym: UInt32 = ct_bsym_r
                    if (
                        StdSymbols.classify_sym(ct_bsym, self.arenas.interner)[
                            0
                        ]
                        == StdSymbolKind.compilation_target
                    ):
                        var ct_hits = self.lookup_in_scope_with_wildcards(
                            diag, scope, ct_bsym, eff_site
                        )
                        if len(ct_hits) == 0:
                            ct_hits = self.lookup_prelude_symbol(diag, ct_bsym)
                        if len(ct_hits) > 0:
                            var ct_td = self._unwrap_import_resolving(
                                diag, ct_hits[0], eff_site
                            )
                            if (
                                self.arenas.decls.is_valid_id(ct_td)
                                and self.is_std_package_decl(ct_td)
                                and self.arenas.decls.get_entry(ct_td).kind
                                == DeclKind.struct_decl
                                and not self.active_decls.contains(ct_td)
                            ):
                                var ct_sig = self.resolve_decl_signature(
                                    diag, ct_td, eff_site
                                )
                                if ct_sig.members_scope.is_valid():
                                    var m_hits = (
                                        self.arenas.scopes.lookup_local(
                                            ct_sig.members_scope,
                                            msym,
                                        )
                                    )
                                    for mhi in range(len(m_hits)):
                                        var mhd = self._unwrap_import_resolving(
                                            diag,
                                            m_hits[mhi],
                                            eff_site,
                                        )
                                        if (
                                            self.arenas.decls.is_valid_id(mhd)
                                            and self.arenas.decls.get_entry(
                                                mhd
                                            ).kind
                                            == DeclKind.fn_decl
                                        ):
                                            var mh_sig = (
                                                self.resolve_decl_signature(
                                                    diag,
                                                    mhd,
                                                    eff_site,
                                                )
                                            )
                                            var no_pes = List[ParamExprId]()
                                            return (
                                                _make_fn_apply_pe(
                                                    self.arenas,
                                                    mhd,
                                                    mh_sig.type_id,
                                                    no_pes,
                                                ),
                                                None,
                                            )
        if (mname == "is_nan" or mname == "is_neg_zero") and len(cargs) == 0:
            var bpe = self._lower_ast_to_param_expr(
                diag, file_id, ast_idx, base_e, scope, eff_site
            )
            if bpe[1]:
                return bpe
            var bres = self._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, base_e, scope, eff_site
            )
            if case .some(fl_pe) = (
                _lower_float_literal_isa_method_pe(
                    self.arenas,
                    self.pg,
                    self.import_resolved_target,
                    String(mname),
                    bpe[0],
                    bres[0],
                    int_tid,
                )
            ):
                return (fl_pe, None)
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_call_attr_ref_member_fn(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        base_e: ExprId,
        msym: UInt32,
        cargs: List[AstCallArg],
        scope: ScopeId,
        eff_site: FileSpan,
        mut handled: Bool,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        handled = True
        var bu_op = self.files.asts[Int(ast_idx)].unwrap_parens(base_e)
        if bu_op.is_valid():
            var emit_non_std_attr_apply = False
            var base_pe_op = ParamExprId.INVALID
            var buk_op = self.files.asts[Int(ast_idx)].get_expr(bu_op).kind
            if case .decl_ref(bsym_op_r, _) = buk_op:
                var bsym_op: UInt32 = bsym_op_r
                var bh_op = self.lookup_in_scope_with_wildcards(
                    diag, scope, bsym_op, eff_site
                )
                if len(bh_op) == 0:
                    bh_op = self.lookup_prelude_symbol(diag, bsym_op)
                if len(bh_op) > 0:
                    var bdu_op = self._unwrap_import_resolving(
                        diag, bh_op[0], eff_site
                    )
                    if self.arenas.decls.is_valid_id(
                        bdu_op
                    ) and not self.is_std_package_decl(bdu_op):
                        var bke_op = self.arenas.decls.get_entry(bdu_op).kind
                        if (
                            bke_op == DeclKind.struct_decl
                            or bke_op == DeclKind.trait_decl
                            or bke_op == DeclKind.enum_decl
                            or bke_op == DeclKind.union_decl
                        ):
                            var is_type_alias_member = False
                            if (
                                self.arenas.decls.has_signature(bdu_op)
                                and self.arenas.decls.get_signature(
                                    bdu_op
                                ).members_scope.is_valid()
                            ):
                                var mem_hits_op = (
                                    self.arenas.scopes.lookup_local(
                                        self.arenas.decls.get_signature(
                                            bdu_op
                                        ).members_scope,
                                        msym,
                                    )
                                )
                                for mhi_op in range(len(mem_hits_op)):
                                    var mhd_op = self._unwrap_import_resolving(
                                        diag, mem_hits_op[mhi_op], eff_site
                                    )
                                    if (
                                        self.arenas.decls.is_valid_id(mhd_op)
                                        and self.arenas.decls.get_entry(
                                            mhd_op
                                        ).kind
                                        == DeclKind.alias_decl
                                    ):
                                        is_type_alias_member = True
                                        break
                            if not is_type_alias_member:
                                emit_non_std_attr_apply = True
                        elif bke_op == DeclKind.param_decl:
                            var is_std_val_p = False
                            if self.arenas.decls.has_signature(bdu_op):
                                var pt_op = self.arenas.types.resolve_canonical(
                                    self.arenas.decls.get_signature(
                                        bdu_op
                                    ).type_id
                                )
                                if pt_op.is_valid() and Int(pt_op.raw) < Int(
                                    self.arenas.types.count()
                                ):
                                    match self.arenas.types.get(pt_op).kind:
                                        case (
                                            .dtype_type() | .param_list_type(_)
                                        ):
                                            is_std_val_p = True
                                        case .struct_type(psd_r, _):
                                            var psd_u = (
                                                self._unwrap_import_resolving(
                                                    diag,
                                                    psd_r,
                                                    eff_site,
                                                )
                                            )
                                            if self.arenas.decls.is_valid_id(
                                                psd_u
                                            ) and self.is_std_package_decl(
                                                psd_u
                                            ):
                                                is_std_val_p = True
                                        case _:
                                            pass
                            if not is_std_val_p:
                                emit_non_std_attr_apply = True
                        if emit_non_std_attr_apply:
                            base_pe_op = self.arenas.param_exprs.intern(
                                ParamExprNode.param_decl_ref(
                                    bdu_op,
                                    self.arenas.types.type_type(),
                                )
                            )
            if emit_non_std_attr_apply and base_pe_op.is_valid():
                var bool_t_op = self.arenas.types.intern(
                    TypeKind.mlir_int_type(1, False)
                )
                var ca_op_pes = List[ParamExprId](capacity=len(cargs))
                _ = self._lower_ast_args_into_pes(
                    diag,
                    file_id,
                    ast_idx,
                    cargs,
                    scope,
                    ca_op_pes,
                )
                var fn_op_pe = self.arenas.param_exprs.intern(
                    ParamExprNode.struct_extract_named(
                        base_pe_op, msym, bool_t_op
                    )
                )
                return (
                    self.arenas.param_exprs.intern(
                        ParamExprNode.apply(
                            fn_op_pe,
                            self.arenas.param_exprs.push_args(
                                ImmSpan(ca_op_pes)
                            ),
                            bool_t_op,
                        )
                    ),
                    None,
                )
        handled = False
        return (ParamExprId.INVALID, None)

    @inline(.never)
    def _lower_pe_call(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        callee: ExprId,
        args_span: SliceSpan,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        var callee_u = self.files.asts[Int(ast_idx)].unwrap_parens(callee)
        var cargs = _snapshot_ast_call_args_fn(
            self.files.asts[Int(ast_idx)], args_span
        )
        if callee_u.is_valid():
            var pscope_call = self._prepare_origin_scope(diag, scope, eff_site)
            self._pre_resolve_origin_expr_imports(
                diag, ast_idx, cur, scope, eff_site
            )
            if case .some(oc_pe) = _try_lower_origin_pe_impl(
                self.arenas,
                self.pg,
                self.files,
                self.import_resolved_target,
                self.fn_arg_decls,
                self.fn_arg_convs,
                self.decl_ast_ref,
                self.parametric_interior_origins,
                pscope_call,
                _OLCtx(file_id, Int(ast_idx), scope, eff_site),
                cur,
            ):
                return (oc_pe, None)
            var cnode = self.files.asts[Int(ast_idx)].get_expr(callee_u)
            if case .decl_ref(sym, _) = cnode.kind:
                var h1 = False
                var r1 = self._lower_pe_call_decl_builtins(
                    diag,
                    file_id,
                    ast_idx,
                    sym,
                    cargs,
                    scope,
                    eff_site,
                    int_tid,
                    h1,
                )
                if h1:
                    return r1
                var h2 = False
                var r2 = self._lower_pe_call_decl_hits(
                    diag, file_id, ast_idx, sym, cargs, scope, eff_site, h2
                )
                if h2:
                    return r2
            elif case .subscript(sub_base, sub_args_span) = cnode.kind:
                var sb_u = self.files.asts[Int(ast_idx)].unwrap_parens(sub_base)
                var sargs = _snapshot_ast_call_args_fn(
                    self.files.asts[Int(ast_idx)], sub_args_span
                )
                if sb_u.is_valid():
                    var sb_node = self.files.asts[Int(ast_idx)].get_expr(sb_u)
                    if case .attr_ref(list_base, msym, _) = sb_node.kind:
                        var h3 = False
                        var r3 = self._lower_pe_call_sub_attr(
                            diag,
                            file_id,
                            ast_idx,
                            callee_u,
                            list_base,
                            msym,
                            sargs,
                            cargs,
                            scope,
                            eff_site,
                            h3,
                        )
                        if h3:
                            return r3
                    elif case .decl_ref(sym, _) = sb_node.kind:
                        var h4 = False
                        var r4 = self._lower_pe_call_sub_decl(
                            diag,
                            file_id,
                            ast_idx,
                            callee_u,
                            sym,
                            sargs,
                            cargs,
                            scope,
                            eff_site,
                            int_tid,
                            h4,
                        )
                        if h4:
                            return r4
            elif case .attr_ref(base_e, msym, _) = cnode.kind:
                var h5 = False
                var r5 = self._lower_pe_call_attr_ref_zero_and_plist(
                    diag,
                    file_id,
                    ast_idx,
                    base_e,
                    msym,
                    cargs,
                    scope,
                    eff_site,
                    int_tid,
                    h5,
                )
                if h5:
                    return r5
                var h6 = False
                var r6 = self._lower_pe_call_attr_ref_member_fn(
                    diag,
                    file_id,
                    ast_idx,
                    base_e,
                    msym,
                    cargs,
                    scope,
                    eff_site,
                    h6,
                )
                if h6:
                    return r6
        if callee_u.is_valid():
            var cal_tres = self._resolve_expr_for_cycles_and_type(
                diag, file_id, ast_idx, callee_u, scope, eff_site
            )
            if cal_tres[1]:
                return (ParamExprId.INVALID, cal_tres[1])
            if case .some(cal_tid_raw) = cal_tres[0]:
                var cal_tid = self.arenas.types.resolve_canonical(cal_tid_raw)
                if cal_tid.is_valid() and Int(cal_tid.raw) < Int(
                    self.arenas.types.count()
                ):
                    if case .struct_type(cal_sd, _) = self.arenas.types.get(
                        cal_tid
                    ).kind:
                        var cal_fcls = _classify_float_or_simd_type_fn(
                            self.arenas,
                            self.pg,
                            self.import_resolved_target,
                            cal_tid,
                        )
                        var skip_flt_int_lit = False
                        if cal_fcls[0] and len(cargs) == 1:
                            var cu0_f = self.files.asts[
                                Int(ast_idx)
                            ].unwrap_parens(cargs[0].value)
                            if cu0_f.is_valid():
                                if case .int_lit(_, _, _) = (
                                    self.files.asts[Int(ast_idx)]
                                    .get_expr(cu0_f)
                                    .kind
                                ):
                                    skip_flt_int_lit = True
                        var cal_sdu = self._unwrap_import_resolving(
                            diag, cal_sd, eff_site
                        )
                        if (
                            not skip_flt_int_lit
                            and self.arenas.decls.is_valid_id(cal_sdu)
                        ):
                            var cal_sk = self.arenas.decls.get_entry(
                                cal_sdu
                            ).kind
                            if (
                                cal_sk == DeclKind.struct_decl
                                or cal_sk == DeclKind.enum_decl
                                or cal_sk == DeclKind.union_decl
                            ):
                                var ctor_pes = List[ParamExprId](
                                    capacity=len(cargs)
                                )
                                var ctor_r = self._lower_ast_args_into_pes(
                                    diag,
                                    file_id,
                                    ast_idx,
                                    cargs,
                                    scope,
                                    ctor_pes,
                                )
                                if ctor_r[1]:
                                    return (ParamExprId.INVALID, ctor_r[1])
                                if ctor_r[0]:
                                    return (
                                        self.arenas.param_exprs.intern(
                                            ParamExprNode.value(
                                                PValue.struct_val(
                                                    cal_tid,
                                                    self.arenas.param_exprs.push_args(
                                                        ImmSpan(ctor_pes)
                                                    ),
                                                )
                                            )
                                        ),
                                        None,
                                    )
        var tres = self._resolve_expr_for_cycles_and_type(
            diag, file_id, ast_idx, cur, scope, eff_site
        )
        return _type_res_to_param_expr(self.arenas, tres)

    @inline(.never)
    def _lower_pe_access_or_call(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        cur: ExprId,
        scope: ScopeId,
        eff_site: FileSpan,
        int_tid: TypeId,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        var node = self.files.asts[Int(ast_idx)].get_expr(cur)
        match node.kind:
            case .attr_ref(base, msym, _):
                return self._lower_pe_attr_ref(
                    diag,
                    file_id,
                    ast_idx,
                    cur,
                    base,
                    msym,
                    scope,
                    eff_site,
                    int_tid,
                )
            case .subscript(base, args_span):
                return self._lower_pe_subscript(
                    diag,
                    file_id,
                    ast_idx,
                    cur,
                    base,
                    args_span,
                    scope,
                    eff_site,
                    int_tid,
                )
            case .call(callee, args_span):
                return self._lower_pe_call(
                    diag,
                    file_id,
                    ast_idx,
                    cur,
                    callee,
                    args_span,
                    scope,
                    eff_site,
                    int_tid,
                )
            case _:
                var tres = self._resolve_expr_for_cycles_and_type(
                    diag, file_id, ast_idx, cur, scope, eff_site
                )
                return _type_res_to_param_expr(self.arenas, tres)

    def _lower_ast_to_param_expr_impl(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        use_site: FileSpan,
        require_concrete: Bool = False,
    ) raises -> Tuple[ParamExprId, Optional[DiagId]]:
        if not expr_id.is_valid():
            return (ParamExprId.INVALID, None)
        var cur = self.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
        if not cur.is_valid():
            return (ParamExprId.INVALID, None)
        var node = self.files.asts[Int(ast_idx)].get_expr(cur)
        var eff_site = node.span if node.span.file.is_valid() else use_site
        var int_tid = self.arenas.types.intern(TypeKind.mlir_index_type())
        match node.kind:
            case .int_lit(_, _, _) | .float_lit(_) | .bool_lit(
                _
            ) | .none_lit() | .ellipsis_lit() | .string_lit(_, _):
                return self._lower_pe_literal(ast_idx, cur, int_tid)
            case .decl_ref(sym, _):
                return self._lower_pe_decl_ref(
                    diag,
                    file_id,
                    ast_idx,
                    cur,
                    sym,
                    scope,
                    eff_site,
                    require_concrete,
                    int_tid,
                )
            case .binary_op(_, _, _) | .unary_op(_, _) | .chained_cmp(
                _, _
            ) | .if_else(_, _, _) | .magic_call(_, _):
                return self._lower_pe_unary_chained_if(
                    diag, file_id, ast_idx, cur, scope, eff_site, int_tid
                )
            case _:
                return self._lower_pe_access_or_call(
                    diag, file_id, ast_idx, cur, scope, eff_site, int_tid
                )

    def _lookup_runtime_var_in_where(
        mut self,
        mut diag: DiagnosticEngine,
        sym: UInt32,
        scope: ScopeId,
        fn_rt_arg_syms: Set[UInt32],
        eff_site: FileSpan,
    ) raises -> Tuple[Bool, TypeId]:
        """Returns (is_runtime_var, optional_type_id) for `sym` in a `where` clause, honoring lexical shadowing.
        """
        if sym in fn_rt_arg_syms:
            return (True, TypeId.INVALID)
        var cur = scope
        var steps = 0
        var max_steps = len(self.arenas.scopes._scopes)
        var has_excl = self.arenas.scopes.has_excluded_ancestor_decls()
        var skip_decls = Set[DeclId]()
        while (
            cur.is_valid()
            and Int(cur.raw) < len(self.arenas.scopes._scopes)
            and steps < max_steps
        ):
            if has_excl:
                self.arenas.scopes.collect_excluded_decls(cur, skip_decls)
            var raw_hits = self.arenas.scopes.lookup_local(cur, sym)
            var hits = List[DeclId]()
            if len(skip_decls) == 0:
                hits = raw_hits^
            else:
                for hi in range(len(raw_hits)):
                    if raw_hits[hi] not in skip_decls:
                        hits.append(raw_hits[hi])
            if len(hits) > 0:
                var td = hits[len(hits) - 1]
                self._unwrap_import_decl_for_sig(
                    diag, td, DeclId.INVALID, eff_site
                )
                if self.arenas.decls.is_valid_id(td):
                    var te = self.arenas.decls.get_entry(td).copy()
                    if te.kind == DeclKind.var_decl:
                        if not self.arenas.decls.has_signature(
                            td
                        ) and not self.active_decls.contains(td):
                            _ = self.resolve_decl_signature(diag, td, eff_site)
                        var vtid = self.arenas.decls.get_signature(
                            td
                        ).type_id if self.arenas.decls.has_signature(
                            td
                        ) else TypeId.INVALID
                        return (True, vtid)
                return (False, TypeId.INVALID)
            var snode = self.arenas.scopes._scopes[Int(cur.raw)].copy()
            if (
                snode.kind == ScopeKind.fn_scope
                and _fn_scope_owner_has_arg_sym(
                    self.arenas,
                    self.files,
                    self.decl_ast_ref,
                    snode.owner_decl,
                    sym,
                )
            ):
                return (True, TypeId.INVALID)
            cur = snode.parent
            steps += 1
        var whits = self.lookup_in_scope_with_wildcards(
            diag, scope, sym, eff_site
        )
        if len(whits) > 0:
            var td = whits[0]
            self._unwrap_import_decl_for_sig(diag, td, DeclId.INVALID, eff_site)
            if self.arenas.decls.is_valid_id(td):
                var te = self.arenas.decls.get_entry(td).copy()
                if te.kind == DeclKind.var_decl:
                    var vtid = self.arenas.decls.get_signature(
                        td
                    ).type_id if self.arenas.decls.has_signature(
                        td
                    ) else TypeId.INVALID
                    return (True, vtid)
        return (False, TypeId.INVALID)

    def _collect_member_decls_on_rt_base_in_where(
        mut self,
        mut diag: DiagnosticEngine,
        base_tid: TypeId,
        base_struct_decl: DeclId,
        msym: UInt32,
        eff_site: FileSpan,
    ) raises -> List[DeclId]:
        var out_hits = List[DeclId]()
        var target_decls = List[DeclId]()
        if self.arenas.decls.is_valid_id(base_struct_decl):
            target_decls.append(base_struct_decl)
        elif base_tid.is_valid():
            var ct = self.arenas.types.resolve_canonical(base_tid)
            if ct.is_valid() and Int(ct.raw) < Int(self.arenas.types.count()):
                if case .ref_type(inner_t, _, _) = self.arenas.types.get(
                    ct
                ).kind:
                    ct = self.arenas.types.resolve_canonical(inner_t)
            if ct.is_valid() and Int(ct.raw) < Int(self.arenas.types.count()):
                if case .struct_type(sd_raw, _) = self.arenas.types.get(
                    ct
                ).kind:
                    target_decls.append(sd_raw)
                else:
                    var trait_bound_tid = ct
                    if case .param_decl_type(pd_raw) = self.arenas.types.get(
                        ct
                    ).kind:
                        var pd = pd_raw
                        if self.arenas.decls.is_valid_id(pd):
                            if not self.arenas.decls.has_signature(
                                pd
                            ) and not self.active_decls.contains(pd):
                                _ = self.resolve_decl_signature(
                                    diag, pd, eff_site
                                )
                            if self.arenas.decls.has_signature(pd):
                                trait_bound_tid = (
                                    self.arenas.types.resolve_canonical(
                                        self.arenas.decls.get_signature(
                                            pd
                                        ).type_id
                                    )
                                )
                    var tb_decls = collect_trait_bound_decl_targets(
                        self.arenas, trait_bound_tid
                    )
                    for ti in range(len(tb_decls)):
                        target_decls.append(tb_decls[ti])
        for di in range(len(target_decls)):
            var sd = target_decls[di]
            if not self.arenas.decls.is_valid_id(sd):
                continue
            self._unwrap_import_decl_for_sig(diag, sd, DeclId.INVALID, eff_site)
            if not self.arenas.decls.is_valid_id(sd):
                continue
            if not self.arenas.decls.has_signature(
                sd
            ) and not self.active_decls.contains(sd):
                _ = self.resolve_decl_signature(diag, sd, eff_site)
            if not self.arenas.decls.has_body(
                sd
            ) and not self.active_decls.contains(sd):
                _ = self.materialize_decl_body(diag, sd, eff_site)
            if not self.arenas.decls.has_signature(sd):
                continue
            var sd_sig = self.arenas.decls.get_signature(sd).copy()
            var sd_pds = self.arenas.decls.decl_ids_view(sd_sig.param_decls)
            for pdi in range(len(sd_pds)):
                var pd_m = sd_pds[pdi]
                if (
                    self.arenas.decls.is_valid_id(pd_m)
                    and self.arenas.decls.get_entry(pd_m).name_sym == msym
                ):
                    out_hits.append(pd_m)
            var mscope = sd_sig.members_scope
            if not mscope.is_valid():
                continue
            var mhits = self.arenas.scopes.lookup_local(mscope, msym)
            if len(mhits) == 0:
                mhits = self.lookup_in_scope_with_wildcards(
                    diag, mscope, msym, eff_site
                )
            for mi in range(len(mhits)):
                var md = mhits[mi]
                self._unwrap_import_decl_for_sig(
                    diag, md, DeclId.INVALID, eff_site
                )
                if self.arenas.decls.is_valid_id(md):
                    out_hits.append(md)
        return out_hits^

    def _is_comptime_member_on_rt_base_in_where(
        mut self,
        mut diag: DiagnosticEngine,
        base_tid: TypeId,
        base_struct_decl: DeclId,
        msym: UInt32,
        eff_site: FileSpan,
    ) raises -> Bool:
        if base_tid.is_valid():
            if (
                msym == StringInterner.SYM_ORIGIN
                or msym == StringInterner.SYM_ELEMENT_TYPES
                or msym == StringInterner.SYM_IS_MUTABLE
            ):
                var btc = self.arenas.types.resolve_canonical(base_tid)
                if btc.is_valid() and Int(btc.raw) < Int(
                    self.arenas.types.count()
                ):
                    if case .param_decl_type(pd_vp) = self.arenas.types.get(
                        btc
                    ).kind:
                        if pd_vp in self.variadic_param_decls:
                            return True
                        if self.arenas.decls.is_valid_id(
                            pd_vp
                        ) and self.arenas.decls.has_signature(pd_vp):
                            var pd_t = self.arenas.types.resolve_canonical(
                                self.arenas.decls.get_signature(pd_vp).type_id
                            )
                            if pd_t.is_valid() and Int(pd_t.raw) < Int(
                                self.arenas.types.count()
                            ):
                                match self.arenas.types.get(pd_t).kind:
                                    case .param_list_type(_):
                                        return True
                                    case .struct_type(ps_vp, _):
                                        var ps_u = ps_vp
                                        self._unwrap_import_decl_for_sig(
                                            diag, ps_u, DeclId.INVALID, eff_site
                                        )
                                        var ps_k = self.arenas.std_symbols.kind_of_decl(
                                            ps_u
                                        )
                                        if (
                                            ps_k == StdSymbolKind.type_list
                                            or ps_k
                                            == StdSymbolKind.parameter_list
                                            or ps_k
                                            == StdSymbolKind.variadic_pack
                                        ):
                                            return True
                                    case _:
                                        pass
                    elif case .param_list_type(_) = self.arenas.types.get(
                        btc
                    ).kind:
                        return True
                    elif case .ref_pack(_, _, _) = self.arenas.types.get(
                        btc
                    ).kind:
                        return True
        var mhits = self._collect_member_decls_on_rt_base_in_where(
            diag, base_tid, base_struct_decl, msym, eff_site
        )
        for mi in range(len(mhits)):
            var md = mhits[mi]
            if self.arenas.decls.is_valid_id(md):
                var mk = self.arenas.decls.get_entry(md).kind
                if mk == DeclKind.alias_decl or mk == DeclKind.param_decl:
                    return True
        return False

    def _select_where_fn_candidate(
        mut self,
        mut diag: DiagnosticEngine,
        fhits: List[DeclId],
        sarg_count: Int,
        sarg_keywords: List[UInt32],
        call_arg_count: Int,
        eff_site: FileSpan,
        receiver_is_instance: Bool,
    ) raises -> Optional[DeclId]:
        if len(fhits) == 0:
            return None
        if len(fhits) == 1:
            return fhits[0]
        var non_generic_matches = List[DeclId]()
        var generic_matches = List[DeclId]()
        for hi in range(len(fhits)):
            var fd = fhits[hi]
            self._unwrap_import_decl_for_sig(diag, fd, DeclId.INVALID, eff_site)
            if not self.arenas.decls.is_valid_id(fd):
                continue
            var fe = self.arenas.decls.get_entry(fd).copy()
            if fe.kind != DeclKind.fn_decl:
                continue
            if not self.arenas.decls.has_signature(
                fd
            ) and not self.active_decls.contains(fd):
                _ = self.resolve_decl_signature(diag, fd, eff_site)
            if not self.arenas.decls.has_signature(fd):
                continue
            var mres = _match_where_fn_candidate_arity(
                self.arenas,
                fd,
                sarg_count,
                sarg_keywords,
                call_arg_count,
                receiver_is_instance,
            )
            if mres[0]:
                if mres[1]:
                    generic_matches.append(fd)
                else:
                    non_generic_matches.append(fd)
        if sarg_count == 0:
            if len(non_generic_matches) > 0:
                return non_generic_matches[0]
            if len(generic_matches) == 1:
                return generic_matches[0]
            return None
        if len(generic_matches) == 1:
            return generic_matches[0]
        return None

    def _is_staticmethod_fn_decl_in_where(
        mut self, mut diag: DiagnosticEngine, md: DeclId, eff_site: FileSpan
    ) raises -> Bool:
        if not self.arenas.decls.is_valid_id(md):
            return False
        if self.arenas.decls.get_entry(md).kind != DeclKind.fn_decl:
            return False
        if not self.arenas.decls.has_signature(
            md
        ) and not self.active_decls.contains(md):
            _ = self.resolve_decl_signature(diag, md, eff_site)
        if not self.arenas.decls.has_signature(md):
            return False
        return _is_fn_type_static_in_arena(
            self.arenas, self.arenas.decls.get_signature(md).type_id
        )

    def _scan_where_expr_for_runtime_value(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        expr_id: ExprId,
        scope: ScopeId,
        fn_rt_arg_syms: Set[UInt32],
        fn_rt_arg_types: Dict[UInt32, TypeId],
        fn_self_struct_decl: DeclId,
        fallback_span: FileSpan,
        depth: Int = 0,
    ) raises -> Optional[DiagId]:
        if depth > 24 or not expr_id.is_valid():
            return None
        var cur = self.files.asts[Int(ast_idx)].unwrap_parens(expr_id)
        if not cur.is_valid():
            return None
        var node = self.files.asts[Int(ast_idx)].get_expr(cur)
        var eff_site = node.span if node.span.file.is_valid() else fallback_span
        match node.kind:
            case .decl_ref(sym, _):
                var sym_id: UInt32 = sym
                var rchk = self._lookup_runtime_var_in_where(
                    diag, sym_id, scope, fn_rt_arg_syms, eff_site
                )
                if rchk[0]:
                    var vname = String(self.arenas.interner.resolve_ref(sym_id))
                    var did = diag.emit(
                        "non-comptime-value-in-comptime",
                        eff_site,
                        "non-comptime value '"
                        + vname
                        + "' cannot be used in 'where' clause",
                    )
                    return did
                return None
            case (
                .unary_op(_, _)
                | .binary_op(_, _, _)
                | .chained_cmp(_, _)
                | .if_else(_, _, _)
                | .tuple_lit(_)
                | .list_lit(_)
                | .dict_lit(_)
                | .set_init_lit(_)
                | .slice_lit(_, _, _)
                | .magic_call(_, _)
                | .subscript(_, _)
            ):
                var ch = _collect_simple_where_child_exprs(
                    self.files.asts[Int(ast_idx)], cur
                )
                for ci in range(len(ch[1])):
                    var cd = self._scan_where_expr_for_runtime_value(
                        diag,
                        file_id,
                        ast_idx,
                        ch[1][ci],
                        scope,
                        fn_rt_arg_syms,
                        fn_rt_arg_types,
                        fn_self_struct_decl,
                        eff_site,
                        depth + 1,
                    )
                    if cd:
                        return cd
                return None
            case .attr_ref(base_e, msym, _):
                var bu = self.files.asts[Int(ast_idx)].unwrap_parens(base_e)
                if bu.is_valid():
                    var bk = self.files.asts[Int(ast_idx)].get_expr(bu).kind
                    if case .self_type_lit() = bk:
                        return None
                    if case .decl_ref(bsym, _) = bk:
                        if bsym == StringInterner.SYM_SELF_TYPE:
                            return None
                        var bsym_u: UInt32 = bsym
                        var rchk = self._lookup_runtime_var_in_where(
                            diag, bsym_u, scope, fn_rt_arg_syms, eff_site
                        )
                        if rchk[0]:
                            var btid = fn_rt_arg_types.find(bsym_u).or_else(
                                rchk[1]
                            )
                            var bstruct = fn_self_struct_decl if (
                                fn_self_struct_decl.is_valid()
                                and bsym_u == StringInterner.SYM_SELF
                            ) else DeclId.INVALID
                            if self._is_comptime_member_on_rt_base_in_where(
                                diag, btid, bstruct, msym, eff_site
                            ):
                                return None
                return self._scan_where_expr_for_runtime_value(
                    diag,
                    file_id,
                    ast_idx,
                    base_e,
                    scope,
                    fn_rt_arg_syms,
                    fn_rt_arg_types,
                    fn_self_struct_decl,
                    eff_site,
                    depth + 1,
                )
            case .call(callee, args_span):
                var cu = self.files.asts[Int(ast_idx)].unwrap_parens(callee)
                if cu.is_valid():
                    if case .decl_ref(csym, _) = (
                        self.files.asts[Int(ast_idx)].get_expr(cu).kind
                    ):
                        if (
                            is_builtin_type_of_callee(
                                self.arenas,
                                self.pg,
                                self.import_resolved_target,
                                scope,
                                csym,
                            )
                            or csym == StringInterner.SYM_ORIGIN_OF
                            or csym == StringInterner.SYM_DUNDER_ORIGIN_OF
                        ):
                            return None
                var ca_snap = _snapshot_ast_call_args_fn(
                    self.files.asts[Int(ast_idx)], args_span
                )
                var alist = List[ExprId](capacity=len(ca_snap))
                for i in range(len(ca_snap)):
                    alist.append(ca_snap[i].value)
                var skip_attr_rec = False
                var attr_sargs = List[ExprId]()
                var attr_skws = List[UInt32]()
                if cu.is_valid():
                    var ckind = self.files.asts[Int(ast_idx)].get_expr(cu).kind
                    var attr_rec_e = ExprId.INVALID
                    var attr_msym = UInt32(0)
                    var has_attr_callee = False
                    if case .attr_ref(rec_e, msym, _) = ckind:
                        attr_rec_e = rec_e
                        attr_msym = msym
                        has_attr_callee = True
                    elif case .subscript(sb, sargs_span) = ckind:
                        var sbu = self.files.asts[Int(ast_idx)].unwrap_parens(
                            sb
                        )
                        if sbu.is_valid():
                            if case .attr_ref(rec_e, msym, _) = (
                                self.files.asts[Int(ast_idx)].get_expr(sbu).kind
                            ):
                                attr_rec_e = rec_e
                                attr_msym = msym
                                has_attr_callee = True
                                var sv = self.files.asts[
                                    Int(ast_idx)
                                ].view_call_args(sargs_span)
                                for si in range(len(sv)):
                                    attr_sargs.append(sv[si].value)
                                    attr_skws.append(sv[si].keyword_sym)
                    if has_attr_callee:
                        var ru = self.files.asts[Int(ast_idx)].unwrap_parens(
                            attr_rec_e
                        )
                        if ru.is_valid():
                            if case .decl_ref(bsym, _) = (
                                self.files.asts[Int(ast_idx)].get_expr(ru).kind
                            ):
                                var bsym_u: UInt32 = bsym
                                var rchk = self._lookup_runtime_var_in_where(
                                    diag,
                                    bsym_u,
                                    scope,
                                    fn_rt_arg_syms,
                                    eff_site,
                                )
                                if rchk[0]:
                                    var btid = fn_rt_arg_types.find(
                                        bsym_u
                                    ).or_else(rchk[1])
                                    var bstruct = fn_self_struct_decl if (
                                        fn_self_struct_decl.is_valid()
                                        and bsym_u == StringInterner.SYM_SELF
                                    ) else DeclId.INVALID
                                    var mhits = self._collect_member_decls_on_rt_base_in_where(
                                        diag, btid, bstruct, attr_msym, eff_site
                                    )
                                    var cand_opt = (
                                        self._select_where_fn_candidate(
                                            diag,
                                            mhits,
                                            len(attr_sargs),
                                            attr_skws,
                                            len(alist),
                                            eff_site,
                                            receiver_is_instance=True,
                                        )
                                    )
                                    if case .some(cand_fd) = cand_opt:
                                        if self._is_staticmethod_fn_decl_in_where(
                                            diag, cand_fd, eff_site
                                        ):
                                            skip_attr_rec = True
                                    else:
                                        var any_fn = False
                                        var all_static = True
                                        for mi in range(len(mhits)):
                                            var md = mhits[mi]
                                            if (
                                                self.arenas.decls.is_valid_id(
                                                    md
                                                )
                                                and self.arenas.decls.get_entry(
                                                    md
                                                ).kind
                                                == DeclKind.fn_decl
                                            ):
                                                any_fn = True
                                                if not self._is_staticmethod_fn_decl_in_where(
                                                    diag, md, eff_site
                                                ):
                                                    all_static = False
                                                    break
                                        if any_fn and all_static:
                                            skip_attr_rec = True
                if skip_attr_rec:
                    for si in range(len(attr_sargs)):
                        var sd = self._scan_where_expr_for_runtime_value(
                            diag,
                            file_id,
                            ast_idx,
                            attr_sargs[si],
                            scope,
                            fn_rt_arg_syms,
                            fn_rt_arg_types,
                            fn_self_struct_decl,
                            eff_site,
                            depth + 1,
                        )
                        if sd:
                            return sd
                else:
                    var cd = self._scan_where_expr_for_runtime_value(
                        diag,
                        file_id,
                        ast_idx,
                        callee,
                        scope,
                        fn_rt_arg_syms,
                        fn_rt_arg_types,
                        fn_self_struct_decl,
                        eff_site,
                        depth + 1,
                    )
                    if cd:
                        return cd
                for i in range(len(alist)):
                    var ad = self._scan_where_expr_for_runtime_value(
                        diag,
                        file_id,
                        ast_idx,
                        alist[i],
                        scope,
                        fn_rt_arg_syms,
                        fn_rt_arg_types,
                        fn_self_struct_decl,
                        eff_site,
                        depth + 1,
                    )
                    if ad:
                        return ad
                return None
            case .list_comp(_, _) | .set_comp(_, _) | .dict_comp(_, _, _):
                return diag.emit(
                    "non-comptime-value-in-comptime",
                    eff_site,
                    "comprehension must execute in runtime contexts",
                )
            case _:
                return None

    def _lower_ast_constraints(
        mut self,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        ast_idx: UInt32,
        clauses_span: SliceSpan,
        scope: ScopeId,
        fn_rt_arg_syms: Set[UInt32] = Set[UInt32](),
        fn_rt_arg_types: Dict[UInt32, TypeId] = Dict[UInt32, TypeId](),
        fn_self_struct_decl: DeclId = DeclId.INVALID,
    ) raises -> Tuple[SliceSpan, Optional[DiagId]]:
        var clauses = List[AstConstraint]()
        var cview = self.files.asts[Int(ast_idx)].view_constraints(clauses_span)
        for i in range(len(cview)):
            clauses.append(cview[i])
        if len(clauses) == 0:
            return (SliceSpan.EMPTY, None)
        var cids = List[ConstraintId](capacity=len(clauses))
        for i in range(len(clauses)):
            var ac = clauses[i]
            if case .some(rt_diag) = self._scan_where_expr_for_runtime_value(
                diag,
                file_id,
                ast_idx,
                ac.condition,
                scope,
                fn_rt_arg_syms,
                fn_rt_arg_types,
                fn_self_struct_decl,
                ac.span,
            ):
                return (SliceSpan.EMPTY, rt_diag)
            var pres = self._lower_ast_to_param_expr(
                diag, file_id, ast_idx, ac.condition, scope, ac.span
            )
            if pres[1]:
                return (SliceSpan.EMPTY, pres[1])
            var emsg_sym = UInt32(0)
            if ac.else_msg_expr.is_valid():
                if case .some(s) = _extract_string_lit(
                    self.files.asts[Int(ast_idx)],
                    ac.else_msg_expr,
                    self.arenas.interner,
                ):
                    emsg_sym = self.arenas.interner.intern(s)
            var prop_pid = pres[0] if pres[
                0
            ].is_valid() else self.arenas.param_exprs.make_bool(True)
            cids.append(
                self.arenas.constraints.intern(prop_pid, emsg_sym, ac.span)
            )
        return (self.arenas.decls.push_constraints(ImmSpan(cids)), None)

    def _unwrap_import_resolving(
        mut self, mut diag: DiagnosticEngine, in_d: DeclId, eff_site: FileSpan
    ) raises -> DeclId:
        var d = in_d
        var steps = 0
        while (
            steps < 16
            and self.arenas.decls.is_valid_id(d)
            and self.arenas.decls.get_entry(d).kind == DeclKind.import_decl
        ):
            _ = self.resolve_decl_signature(diag, d, eff_site)
            if case .some(ntd) = self.import_resolved_target.get(d):
                d = ntd
            else:
                break
            steps += 1
        return d

    def _unwrap_import_decl_for_sig(
        mut self,
        mut diag: DiagnosticEngine,
        mut d: DeclId,
        exclude_decl: DeclId,
        span: FileSpan,
    ) raises:
        var steps = 0
        while (
            steps < 8
            and self.arenas.decls.is_valid_id(d)
            and self.arenas.decls.get_entry(d).kind == DeclKind.import_decl
        ):
            if d == exclude_decl or self.active_decls.contains(d):
                break
            if (
                d not in self.import_resolved_target
                and not self.arenas.decls.has_signature(d)
            ):
                _ = self.resolve_decl_signature(diag, d, span)
            if case .some(nxt) = self.import_resolved_target.get(d):
                d = nxt
                steps += 1
            else:
                break

    def _compute_trait_ancestors(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        imm_parents: List[TraitRefId],
        scope: ScopeId,
        use_site: FileSpan,
    ) raises -> List[TraitRefId]:
        """Computes sorted, deduplicated transitive supertrait closure plus implicit AnyType.
        """
        var out = List[TraitRefId]()
        var seen = Set[TraitRefId]()
        var work = List[TraitRefId]()
        for i in range(len(imm_parents)):
            var p = imm_parents[i]
            if p not in seen:
                seen.add(p)
                out.append(p)
                work.append(p)
        # Implicit AnyType supertrait unless declaring AnyType itself
        var is_any_type_self = (
            self.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                decl, self.arenas.decls, self.arenas.interner
            )
            == StdSymbolKind.any_type
        )
        if not is_any_type_self:
            var any_sym = self.arenas.interner.intern(
                StdSymbols.canonical_name(StdSymbolKind.any_type)
            )
            var any_hits = self.lookup_in_scope_with_wildcards(
                diag, scope, any_sym, use_site
            )
            if len(any_hits) == 0:
                any_hits = self.lookup_prelude_symbol(diag, any_sym)
            for i in range(len(any_hits)):
                var ad = any_hits[i]
                self._unwrap_import_decl_for_sig(diag, ad, decl, use_site)
                if (
                    self.arenas.decls.is_valid_id(ad)
                    and ad != decl
                    and not self.active_decls.contains(ad)
                    and not self.arenas.decls.get_entry(ad).is_erroneous
                    and self.arenas.decls.get_entry(ad).kind
                    == DeclKind.trait_decl
                ):
                    var asig = self.resolve_decl_signature(diag, ad, use_site)
                    if case .some(any_tref) = _extract_trait_ref_from_meta_type(
                        self.arenas, asig.type_id
                    ):
                        if any_tref not in seen:
                            seen.add(any_tref)
                            out.append(any_tref)
                            work.append(any_tref)
                    break

        finalize_trait_ancestors_closure(self.arenas, out, seen, work)
        return out^

    @inline(.never)
    def _resolve_sig_type_decl_params(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        td_idx: UInt32,
        members_scope: ScopeId,
        mut pdecls: List[DeclId],
        mut param_exprs: List[ParamExprId],
        mut tp_specs: List[FnParamSpec],
    ) raises -> Bool:
        var td = self.files.asts[Int(ast_idx)].get_type_decl(td_idx)
        var ast_params = collect_ast_param_specs(
            self.files.asts[Int(ast_idx)], td.params
        )
        if case .some(p_err) = self._validate_ast_param_or_arg_list(
            diag, ast_params, True
        ):
            _ = self._poison_decl_signature(decl, p_err)
            return False
        if case .some(fwd_err) = self._check_forward_param_list_refs(
            diag, ast_idx, ast_params, members_scope
        ):
            _ = self._poison_decl_signature(decl, fwd_err)
            return False
        var type_scope_idx = len(self.param_scope_stack)
        self._push_param_scope(
            members_scope,
            ParameterScopeKind.type_signature,
            decl,
            List[DeclId](),
        )
        for i in range(len(ast_params)):
            var ap = ast_params[i]
            var pd = self.arenas.decls.alloc_decl(
                DeclEntry(
                    DeclKind.param_decl,
                    DeclOriginSource.mojo_source,
                    DeclResolvedness.signature,
                    ap.name_sym,
                    decl,
                    entry.owner_module,
                    members_scope,
                    ap.span,
                    False,
                    DiagId.INVALID,
                    DeclEntry.INVALID_ARENA_IDX,
                    DeclEntry.INVALID_ARENA_IDX,
                    0,
                )
            )
            var ptid_res = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                ap.type_expr,
                members_scope,
                ap.span,
            )
            if ptid_res[1]:
                self._pop_param_scope()
                _ = self._poison_decl_signature(decl, ptid_res[1].value())
                return False
            var ptid = ptid_res[0].value() if ptid_res[
                0
            ] else self.arenas.types.type_type()
            _set_simple_decl_sig(self.arenas, pd, ptid, ScopeId.INVALID, True)
            if ap.name_sym != 0:
                self.arenas.scopes.bind(members_scope, ap.name_sym, pd)
            pdecls.append(pd)
            _ = self.arenas.types.intern(TypeKind.param_decl_type(pd))
            self.param_scope_stack[type_scope_idx].param_decls.append(pd)
            param_exprs.append(
                self.arenas.param_exprs.intern(
                    ParamExprNode.param_decl_ref(pd, ptid)
                )
            )
            var def_pid = ParamExprId.INVALID
            if ap.default_expr.is_valid():
                var dres = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    ap.default_expr,
                    members_scope,
                    ap.span,
                )
                if dres[1]:
                    self._pop_param_scope()
                    _ = self._poison_decl_signature(decl, dres[1].value())
                    return False
                def_pid = dres[0]
                if not def_pid.is_valid():
                    def_pid = self._lower_inferred_attr_for_param_type(
                        diag,
                        ast_idx,
                        ap.default_expr,
                        ptid,
                        ap.span,
                    )
            var mapped_pk = self._map_ast_param_passing_kind(ap.passing, ptid)
            _record_variadic_param_decl(
                self.variadic_param_decls, pd, mapped_pk
            )
            tp_specs.append(
                FnParamSpec(
                    ap.name_sym,
                    ptid,
                    ArgConvention.comptime_param,
                    mapped_pk,
                    ap.default_expr.is_valid(),
                    def_pid,
                )
            )
        return True

    @inline(.never)
    def _resolve_sig_type_decl_confs(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        td_idx: UInt32,
        members_scope: ScopeId,
        mut cspecs: List[ConformanceSpec],
        mut imm_trait_parents: List[TraitRefId],
        mut lin_msg_sym: UInt32,
    ) raises -> Bool:
        var td = self.files.asts[Int(ast_idx)].get_type_decl(td_idx)
        var ast_confs = List[AstConformanceSpec]()
        var cview = self.files.asts[Int(ast_idx)].view_conformances(
            td.conformances
        )
        for i in range(len(cview)):
            ast_confs.append(cview[i])
        for i in range(len(ast_confs)):
            var ac = ast_confs[i]
            var tres = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                ac.trait_expr,
                members_scope,
                ac.span,
            )
            if tres[1]:
                self._pop_param_scope()
                _ = self._poison_decl_signature(decl, tres[1].value())
                return False
            var emsg_sym = UInt32(0)
            if ac.else_msg_expr.is_valid():
                if case .some(s) = _extract_string_lit(
                    self.files.asts[Int(ast_idx)],
                    ac.else_msg_expr,
                    self.arenas.interner,
                ):
                    emsg_sym = self.arenas.interner.intern(s)
                    if ac.is_negated:
                        lin_msg_sym = emsg_sym
            var conf_cond_id = ConstraintId.INVALID
            if ac.where_cond.is_valid():
                var wres = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    ac.where_cond,
                    members_scope,
                    ac.span,
                )
                if wres[1]:
                    self._pop_param_scope()
                    _ = self._poison_decl_signature(decl, wres[1].value())
                    return False
                if wres[0].is_valid():
                    conf_cond_id = self.arenas.constraints.intern(
                        wres[0], emsg_sym, ac.span
                    )
            if tres[0]:
                _append_conformance_specs_from_type(
                    self.arenas,
                    tres[0].value(),
                    conf_cond_id,
                    ac.is_negated,
                    emsg_sym,
                    imm_trait_parents,
                    cspecs,
                )
        if (
            entry.kind == DeclKind.struct_decl
            or entry.kind == DeclKind.enum_decl
            or entry.kind == DeclKind.union_decl
        ):
            # Record whether the struct/enum/union EXPLICITLY listed
            # unconditional std `Deinitable` / `ImplicitlyDestructible`
            # before `_missing_default_struct_trait_syms` appends
            # implicit default conformances (AUD-T5-V3).
            for eci in range(len(cspecs)):
                var ecs = cspecs[eci]
                if ecs.is_negated or ecs.condition.is_valid():
                    continue
                var etr = ecs.trait_ref
                if etr.is_valid() and Int(etr.raw) < Int(
                    self.arenas.traits.count()
                ):
                    var etd = unwrap_import_decl_cached(
                        self.arenas.decls,
                        self.import_resolved_target,
                        self.arenas.traits.get(etr).decl,
                    )
                    if self.arenas.std_symbols.has_trait_bit(
                        etd, StdSymbols.TRAIT_BIT_DEINITABLE
                    ):
                        self.decl_explicit_deinitable.add(decl)
                        break
            var def_syms = _missing_default_struct_trait_syms(
                self.arenas,
                self.import_resolved_target,
                entry.kind,
                cspecs,
            )
            for dsi in range(len(def_syms)):
                var dsym = def_syms[dsi]
                var dhits = self.lookup_in_scope_with_wildcards(
                    diag, members_scope, dsym, td.span
                )
                if len(dhits) == 0:
                    dhits = self.lookup_prelude_symbol(diag, dsym)
                for hi in range(len(dhits)):
                    var dd = dhits[hi]
                    self._unwrap_import_decl_for_sig(diag, dd, decl, td.span)
                    if (
                        self.arenas.decls.is_valid_id(dd)
                        and dd != decl
                        and not self.active_decls.contains(dd)
                        and not self.arenas.decls.get_entry(dd).is_erroneous
                        and self.arenas.decls.get_entry(dd).kind
                        == DeclKind.trait_decl
                    ):
                        var dsig = self.resolve_decl_signature(
                            diag, dd, td.span
                        )
                        if case .some(dtref) = (
                            _extract_trait_ref_from_sig_type(
                                self.arenas, dsig.type_id
                            )
                        ):
                            cspecs.append(
                                ConformanceSpec(
                                    dtref,
                                    ConstraintId.INVALID,
                                    False,
                                    0,
                                )
                            )
                        break
        return True

    @inline(.never)
    def _resolve_sig_extension_target(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        td_idx: UInt32,
        members_scope: ScopeId,
        pdecls: List[DeclId],
    ) raises -> Optional[TypeId]:
        var td = self.files.asts[Int(ast_idx)].get_type_decl(td_idx)
        # P1-10: `__extension` target MUST resolve directly to a `struct` (not a `comptime` alias like `AliasS` or `Int`)
        var tgt_eu = self.files.asts[Int(ast_idx)].unwrap_parens(td.target_expr)
        if tgt_eu.is_valid():
            var tgt_head_e = tgt_eu
            if case .subscript(sub_t_b, _) = (
                self.files.asts[Int(ast_idx)].get_expr(tgt_eu).kind
            ):
                tgt_head_e = self.files.asts[Int(ast_idx)].unwrap_parens(
                    sub_t_b
                )
            if tgt_head_e.is_valid():
                if case .decl_ref(tgt_sym, _) = (
                    self.files.asts[Int(ast_idx)].get_expr(tgt_head_e).kind
                ):
                    var tgt_sym_c: UInt32 = tgt_sym
                    var tgt_hits = self.lookup_in_scope_with_wildcards(
                        diag,
                        entry.scope,
                        tgt_sym_c,
                        td.span,
                    )
                    if len(tgt_hits) == 0:
                        tgt_hits = self.lookup_prelude_symbol(diag, tgt_sym_c)
                    if len(tgt_hits) > 0:
                        var tgt_d0 = self._unwrap_import_resolving(
                            diag, tgt_hits[0], td.span
                        )
                        if self.arenas.decls.is_valid_id(tgt_d0):
                            var tgt_k0 = self.arenas.decls.get_entry(
                                tgt_d0
                            ).kind
                            if (
                                tgt_k0 != DeclKind.struct_decl
                                and tgt_k0 != DeclKind.enum_decl
                                and tgt_k0 != DeclKind.union_decl
                            ):
                                var tnm_ext = String(
                                    self.arenas.interner.resolve_ref(tgt_sym_c)
                                )
                                var did_ext_al = diag.emit(
                                    "invalid-extension-target",
                                    td.span,
                                    String(
                                        "can't find a struct named '",
                                        tnm_ext,
                                        "'",
                                    ),
                                )
                                self._pop_param_scope()
                                var err_et = self.arenas.types.make_error_type(
                                    did_ext_al
                                )
                                _ = self.arenas.decls.set_signature(
                                    decl,
                                    DeclSignature(
                                        decl,
                                        err_et,
                                        SliceSpan.EMPTY,
                                        SliceSpan.EMPTY,
                                        SliceSpan.EMPTY,
                                        members_scope,
                                        False,
                                        TypeConvention.memory_only,
                                        0,
                                        False,
                                    ),
                                )
                                self.arenas.decls.mark_erroneous(
                                    decl, did_ext_al
                                )
                                return None
                    else:
                        var tnm_ext_nf = String(
                            self.arenas.interner.resolve_ref(tgt_sym_c)
                        )
                        var did_ext_nf = diag.emit(
                            "invalid-extension-target",
                            td.span,
                            String(
                                "can't find a struct named '",
                                tnm_ext_nf,
                                "'",
                            ),
                        )
                        self._pop_param_scope()
                        var err_et_nf = self.arenas.types.make_error_type(
                            did_ext_nf
                        )
                        _ = self.arenas.decls.set_signature(
                            decl,
                            DeclSignature(
                                decl,
                                err_et_nf,
                                SliceSpan.EMPTY,
                                SliceSpan.EMPTY,
                                SliceSpan.EMPTY,
                                members_scope,
                                False,
                                TypeConvention.memory_only,
                                0,
                                False,
                            ),
                        )
                        self.arenas.decls.mark_erroneous(decl, did_ext_nf)
                        return None
        var tgt_res = self._resolve_expr_for_cycles_and_type(
            diag,
            file_id,
            ast_idx,
            td.target_expr,
            entry.scope,
            td.span,
        )
        if tgt_res[1]:
            self._pop_param_scope()
            _ = self._poison_decl_signature(decl, tgt_res[1].value())
            return None
        var tgt_tid = tgt_res[0].value() if tgt_res[
            0
        ] else self.arenas.types.type_type()
        self.extension_target_type[decl] = tgt_tid
        if len(pdecls) == 0:
            var tgt_inner = self._unwrap_meta_type_id(tgt_tid)
            var tgt_c = self.arenas.types.resolve_canonical(tgt_inner)
            if tgt_c.is_valid() and Int(tgt_c.raw) < Int(
                self.arenas.types.count()
            ):
                if case .struct_type(tgt_sd_r, tgt_pspan_r) = (
                    self.arenas.types.get(tgt_c).kind
                ):
                    var tgt_pspan_empty = tgt_pspan_r.is_empty()
                    var tgt_sd = self._unwrap_import_resolving(
                        diag, tgt_sd_r, td.span
                    )
                    if self.arenas.decls.is_valid_id(
                        tgt_sd
                    ) and not self.active_decls.contains(tgt_sd):
                        var tgt_sig = self.resolve_decl_signature(
                            diag, tgt_sd, td.span
                        )
                        var tgt_pd_v = self.arenas.decls.decl_ids_view(
                            tgt_sig.param_decls
                        )
                        var tgt_pds = List[DeclId](capacity=len(tgt_pd_v))
                        for tpi in range(len(tgt_pd_v)):
                            tgt_pds.append(tgt_pd_v[tpi])
                        var bound_tgt_pes = List[ParamExprId](
                            capacity=len(tgt_pds)
                        )
                        for tpi in range(len(tgt_pds)):
                            var tpd = tgt_pds[tpi]
                            if not self.arenas.decls.is_valid_id(tpd):
                                continue
                            var tpe = self.arenas.decls.get_entry(tpd).copy()
                            var tpt = self.arenas.decls.get_signature(
                                tpd
                            ).type_id if self.arenas.decls.has_signature(
                                tpd
                            ) else self.arenas.types.type_type()
                            bound_tgt_pes.append(
                                self.arenas.param_exprs.intern(
                                    ParamExprNode.param_decl_ref(tpd, tpt)
                                )
                            )
                            self.arenas.scopes.bind(
                                members_scope,
                                tpe.name_sym,
                                tpd,
                            )
                        if tgt_pspan_empty and len(bound_tgt_pes) > 0:
                            var bound_tgt_tid = self.arenas.types.intern(
                                TypeKind.struct_type(
                                    tgt_sd,
                                    self.arenas.types.intern_param_slice(
                                        ImmSpan(bound_tgt_pes)
                                    ),
                                )
                            )
                            tgt_tid = bound_tgt_tid
                            self.extension_target_type[decl] = bound_tgt_tid
        return self.arenas.types.make_meta_type(tgt_tid)

    @inline(.never)
    def _resolve_sig_type_decl(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        td_idx: UInt32,
        use_site: FileSpan,
    ) raises:
        var td = self.files.asts[Int(ast_idx)].get_type_decl(td_idx)
        var skind = (
            ScopeKind.trait_scope if entry.kind
            == DeclKind.trait_decl else (
                ScopeKind.extension_scope if entry.kind
                == DeclKind.extension_decl else ScopeKind.struct_scope
            )
        )
        var members_scope = self.arenas.scopes.create_scope(
            skind, entry.scope, decl
        )

        # Decorators
        var dec_ids = List[ExprId]()
        var dec_view = self.files.asts[Int(ast_idx)].view_expr_ids(
            td.decorators
        )
        for i in range(len(dec_view)):
            dec_ids.append(dec_view[i])
        var tdec = _extract_type_decl_decorators(
            self.arenas, self.files.asts[Int(ast_idx)], dec_ids
        )
        var conv = tdec[0]
        var allow_legacy = tdec[1]
        var lin_msg_sym = tdec[2]
        self._record_ast_annotations(
            diag,
            decl,
            file_id,
            ast_idx,
            dec_ids,
            entry.scope,
            use_site,
        )

        # Params
        var pdecls = List[DeclId]()
        var param_exprs = List[ParamExprId]()
        var tp_specs = List[FnParamSpec]()
        if not self._resolve_sig_type_decl_params(
            diag,
            decl,
            entry,
            file_id,
            ast_idx,
            td_idx,
            members_scope,
            pdecls,
            param_exprs,
            tp_specs,
        ):
            return
        var pdecls_span = self.arenas.decls.push_decl_ids(ImmSpan(pdecls))
        if len(tp_specs) > 0:
            self.arenas.decls.set_param_specs(
                decl,
                self.arenas.types.intern_fn_param_slice(ImmSpan(tp_specs)),
            )
        var cspecs = List[ConformanceSpec]()
        var imm_trait_parents = List[TraitRefId]()
        if not self._resolve_sig_type_decl_confs(
            diag,
            decl,
            entry,
            file_id,
            ast_idx,
            td_idx,
            members_scope,
            cspecs,
            imm_trait_parents,
            lin_msg_sym,
        ):
            return
        var conf_span = self.arenas.decls.push_conformance_specs(
            ImmSpan(cspecs)
        )

        var where_res = self._lower_ast_constraints(
            diag, file_id, ast_idx, td.where_clauses, members_scope
        )
        if where_res[1]:
            self._pop_param_scope()
            _ = self._poison_decl_signature(decl, where_res[1].value())
            return
        var where_span = where_res[0]

        var sig_tid: TypeId
        if entry.kind == DeclKind.trait_decl:
            var p_span = self.arenas.types.intern_param_slice(
                ImmSpan(param_exprs)
            )
            var canon_anc = self._compute_trait_ancestors(
                diag,
                decl,
                imm_trait_parents,
                members_scope,
                td.span,
            )
            var tref = self.arenas.traits.intern_trait_ref(
                decl,
                p_span,
                ImmSpan(imm_trait_parents),
                ImmSpan(canon_anc),
                False,
            )
            var tr_tid = self.arenas.types.intern(TypeKind.trait_type(tref))
            sig_tid = self.arenas.types.make_meta_type(tr_tid)
        elif entry.kind == DeclKind.extension_decl:
            var ext_res = self._resolve_sig_extension_target(
                diag,
                decl,
                entry,
                file_id,
                ast_idx,
                td_idx,
                members_scope,
                pdecls,
            )
            if not ext_res:
                return
            sig_tid = ext_res.value()
        else:
            var p_span = self.arenas.types.intern_param_slice(
                ImmSpan(param_exprs)
            )
            var st_tid = self.arenas.types.intern(
                TypeKind.struct_type(decl, p_span)
            )
            sig_tid = self.arenas.types.make_meta_type(st_tid)

        self._pop_param_scope()
        _finalize_type_decl_sig_core(
            self.arenas,
            decl,
            sig_tid,
            pdecls_span,
            where_span,
            conf_span,
            members_scope,
            conv,
            lin_msg_sym,
            allow_legacy,
        )

    @inline(.never)
    def _resolve_sig_fn_decl_params(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        dd_idx: UInt32,
        fn_scope: ScopeId,
        mut pushed_scopes: Int,
        mut param_specs: List[AstParamSpec],
        mut pdecls: List[DeclId],
        mut tp_specs: List[FnParamSpec],
    ) raises -> Bool:
        var dd = self.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        param_specs = collect_ast_param_specs(
            self.files.asts[Int(ast_idx)], dd.sig.params
        )
        if case .some(p_err) = self._validate_ast_param_or_arg_list(
            diag, param_specs, True
        ):
            for _ in range(pushed_scopes):
                self._pop_param_scope()
            _ = self._poison_decl_signature(decl, p_err)
            return False
        if case .some(fwd_err) = self._check_forward_param_list_refs(
            diag, ast_idx, param_specs, fn_scope
        ):
            for _ in range(pushed_scopes):
                self._pop_param_scope()
            _ = self._poison_decl_signature(decl, fwd_err)
            return False
        var fn_gen_scope_idx = len(self.param_scope_stack)
        self._push_param_scope(
            fn_scope,
            ParameterScopeKind.fn_type_generator,
            decl,
            List[DeclId](),
        )
        pushed_scopes += 1
        for i in range(len(param_specs)):
            var ps = param_specs[i]
            var pt_res = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                ps.type_expr,
                fn_scope,
                ps.span,
            )
            if pt_res[1]:
                for _ in range(pushed_scopes):
                    self._pop_param_scope()
                _ = self._poison_decl_signature(decl, pt_res[1].value())
                return False
            var ptid = pt_res[0].value() if pt_res[
                0
            ] else self.arenas.types.type_type()
            var pd = _alloc_and_bind_param_decl(
                self.arenas,
                ps.name_sym,
                decl,
                entry.owner_module,
                fn_scope,
                ps.span,
                ptid,
            )
            pdecls.append(pd)
            _ = self.arenas.types.intern(TypeKind.param_decl_type(pd))
            self.param_scope_stack[fn_gen_scope_idx].param_decls.append(pd)
            var def_pid = ParamExprId.INVALID
            if ps.default_expr.is_valid():
                var dres = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    ps.default_expr,
                    fn_scope,
                    ps.span,
                )
                if dres[1]:
                    for _ in range(pushed_scopes):
                        self._pop_param_scope()
                    _ = self._poison_decl_signature(decl, dres[1].value())
                    return False
                def_pid = dres[0]
                if not def_pid.is_valid():
                    def_pid = self._lower_inferred_attr_for_param_type(
                        diag,
                        ast_idx,
                        ps.default_expr,
                        ptid,
                        ps.span,
                    )
            var mapped_pk = self._map_ast_param_passing_kind(ps.passing, ptid)
            _record_variadic_param_decl(
                self.variadic_param_decls, pd, mapped_pk
            )
            tp_specs.append(
                FnParamSpec(
                    ps.name_sym,
                    ptid,
                    ArgConvention.comptime_param,
                    mapped_pk,
                    ps.default_expr.is_valid(),
                    def_pid,
                )
            )
        return True

    @inline(.never)
    def _resolve_sig_fn_decl_args(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        fn_scope: ScopeId,
        pushed_scopes: Int,
        is_static: Bool,
        arg_specs: List[AstParamSpec],
        mut ap_specs: List[FnParamSpec],
        mut named_out_idx: Int16,
    ) raises -> Bool:
        for i in range(len(arg_specs)):
            var ag = arg_specs[i]
            var at_res = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                ag.type_expr,
                fn_scope,
                ag.span,
            )
            if at_res[1]:
                for _ in range(pushed_scopes):
                    self._pop_param_scope()
                _ = self._poison_decl_signature(decl, at_res[1].value())
                return False
            var atid = at_res[0].value() if at_res[
                0
            ] else self.arenas.types.type_type()
            if (
                i == 0
                and not is_static
                and ag.name_sym == StringInterner.SYM_SELF
                and not ag.type_expr.is_valid()
                and self.arenas.decls.is_valid_id(entry.parent_decl)
            ):
                var enc_p = entry.parent_decl
                if case .some(ep_u) = (self.import_resolved_target.find(enc_p)):
                    enc_p = ep_u
                if self.arenas.decls.is_valid_id(enc_p):
                    var epk = self.arenas.decls.get_entry(enc_p).kind
                    if epk == DeclKind.extension_decl:
                        if case .some(ext_t) = (
                            self.extension_target_type.find(enc_p)
                        ):
                            var ext_in = self._unwrap_meta_type_id(ext_t)
                            if ext_in.is_valid():
                                atid = ext_in
                    elif epk == DeclKind.trait_decl:
                        var tr_self_t = self.arenas.types.intern(
                            TypeKind.trait_type(
                                self.arenas.traits.intern_simple(enc_p)
                            )
                        )
                        if self.arenas.decls.has_signature(enc_p):
                            var tr_ms = self.arenas.decls.get_signature(
                                enc_p
                            ).members_scope
                            if tr_ms.is_valid():
                                var tr_sh = self.arenas.scopes.lookup_local(
                                    tr_ms,
                                    StringInterner.SYM_SELF_TYPE,
                                )
                                if (
                                    len(tr_sh) > 0
                                    and self.arenas.decls.is_valid_id(tr_sh[0])
                                    and self.arenas.decls.get_entry(
                                        tr_sh[0]
                                    ).kind
                                    == DeclKind.param_decl
                                ):
                                    tr_self_t = self.arenas.types.intern(
                                        TypeKind.param_decl_type(tr_sh[0])
                                    )
                        atid = tr_self_t
                    elif (
                        epk == DeclKind.struct_decl
                        or epk == DeclKind.enum_decl
                        or epk == DeclKind.union_decl
                    ) and self.arenas.decls.has_signature(enc_p):
                        var esig_t = self.arenas.decls.get_signature(
                            enc_p
                        ).type_id
                        var esig_c = self.arenas.types.resolve_canonical(esig_t)
                        if esig_c.is_valid() and Int(esig_c.raw) < Int(
                            self.arenas.types.count()
                        ):
                            if case .meta_type(mi_self) = (
                                self.arenas.types.get(esig_c).kind
                            ):
                                if mi_self.is_valid():
                                    atid = mi_self
            var conv = _map_ast_arg_convention(ag.convention)
            var is_bare_ref_arg = False
            if conv == ArgConvention.ref_arg:
                if not ag.ref_origin_expr.is_valid():
                    is_bare_ref_arg = True
                else:
                    var mu_ro = self.files.asts[Int(ast_idx)].unwrap_parens(
                        ag.ref_origin_expr
                    )
                    if mu_ro.is_valid():
                        match self.files.asts[Int(ast_idx)].get_expr(
                            mu_ro
                        ).kind:
                            case .discard_lit():
                                is_bare_ref_arg = True
                            case .decl_ref(ws_ro, _):
                                if ws_ro == StringInterner.SYM_WILDCARD:
                                    is_bare_ref_arg = True
                            case _:
                                pass
            if (
                conv == ArgConvention.ref_arg
                and is_bare_ref_arg
                and ag.name_sym != 0
            ):
                _reg_fn_arg(
                    self.arenas,
                    self.fn_arg_decls,
                    self.fn_arg_convs,
                    decl,
                    entry,
                    fn_scope,
                    ag,
                    atid,
                    conv,
                )
                var ad_ref = self.fn_arg_decls.find(
                    (decl, ag.name_sym)
                ).or_else(DeclId.INVALID)
                var oid = self.arenas.origins.intern_param_decl_ref(
                    ad_ref,
                    OriginMutability.parametric(ParamExprId.INVALID),
                ) if ad_ref.is_valid() else self.arenas.origins.intern_untracked_origin(
                    OriginMutability.parametric(ParamExprId.INVALID)
                )
                self.arg_ref_origins[(decl, UInt32(i))] = oid
                atid = self.arenas.types.intern(TypeKind.ref_type(atid, oid, 0))
                if ad_ref.is_valid():
                    var ad_inner = self.arenas.decls.get_signature(
                        ad_ref
                    ).type_id if self.arenas.decls.has_signature(
                        ad_ref
                    ) else atid
                    var ad_ref_tid = self.arenas.types.intern(
                        TypeKind.ref_type(ad_inner, oid, 0)
                    )
                    _set_simple_decl_sig(self.arenas, ad_ref, ad_ref_tid)
            else:
                if conv == ArgConvention.ref_arg:
                    var oid = self._lower_ast_to_origin_id(
                        diag,
                        file_id,
                        ast_idx,
                        ag.ref_origin_expr,
                        fn_scope,
                        ag.span,
                        emit_invalid_diag=True,
                    )
                    self.arg_ref_origins[(decl, UInt32(i))] = oid
                    atid = self.arenas.types.intern(
                        TypeKind.ref_type(atid, oid, 0)
                    )
                if ag.name_sym != 0:
                    _reg_fn_arg(
                        self.arenas,
                        self.fn_arg_decls,
                        self.fn_arg_convs,
                        decl,
                        entry,
                        fn_scope,
                        ag,
                        atid,
                        conv,
                    )
            if conv == ArgConvention.out and named_out_idx < 0:
                named_out_idx = Int16(i)
            var arg_def_pid = ParamExprId.INVALID
            if ag.default_expr.is_valid():
                var dres = self._lower_ast_to_param_expr(
                    diag,
                    file_id,
                    ast_idx,
                    ag.default_expr,
                    fn_scope,
                    ag.span,
                )
                if dres[1]:
                    for _ in range(pushed_scopes):
                        self._pop_param_scope()
                    _ = self._poison_decl_signature(decl, dres[1].value())
                    return False
                arg_def_pid = dres[0]
            if ag.passing == AstPassingKind.variadic_kw:
                atid = self._wrap_variadic_kw_arg_type(diag, atid, ag.span)
            ap_specs.append(
                FnParamSpec(
                    ag.name_sym,
                    atid,
                    conv,
                    _map_ast_passing_kind(ag.passing),
                    ag.default_expr.is_valid(),
                    arg_def_pid,
                )
            )
        return True

    @inline(.never)
    def _resolve_sig_fn_decl_ret_where_finalize(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        dd_idx: UInt32,
        fn_scope: ScopeId,
        pushed_scopes: Int,
        pdecls: List[DeclId],
        tp_specs: List[FnParamSpec],
        mut ap_specs: List[FnParamSpec],
        n_args: Int,
        mut named_out_idx: Int16,
        is_static: Bool,
        is_implicit: Bool,
        is_comptime_only: Bool,
        is_nested_ro: Bool,
        allow_legacy: Bool,
        is_c_abi: Bool,
        fn_nested_access: UInt8,
    ) raises:
        var dd = self.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        var ret_tid = self.arenas.types.none_type()
        if dd.sig.return_type.is_valid():
            var rres = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                dd.sig.return_type,
                fn_scope,
                dd.sig.span,
                require_concrete=True,
            )
            if rres[1]:
                for _ in range(pushed_scopes):
                    self._pop_param_scope()
                _ = self._poison_decl_signature(decl, rres[1].value())
                return
            if rres[0]:
                ret_tid = rres[0].value()

        var err_tid = self.arenas.types.never_type()
        if dd.sig.is_raising:
            if dd.sig.error_type.is_valid():
                var eres = self._resolve_expr_for_cycles_and_type(
                    diag,
                    file_id,
                    ast_idx,
                    dd.sig.error_type,
                    fn_scope,
                    dd.sig.span,
                )
                if eres[1]:
                    for _ in range(pushed_scopes):
                        self._pop_param_scope()
                    _ = self._poison_decl_signature(decl, eres[1].value())
                    return
                if eres[0]:
                    err_tid = self._normalize_never_error_type(
                        eres[0].value(), dd.sig.error_type, ast_idx
                    )
                else:
                    var norm_never_d = self._normalize_never_error_type(
                        TypeId.INVALID,
                        dd.sig.error_type,
                        ast_idx,
                    )
                    if norm_never_d.is_valid():
                        err_tid = norm_never_d
            else:
                err_tid = self.arenas.types.intern(
                    TypeKind.mlir_deferred_type(
                        self.arenas.interner.intern(
                            StdSymbols.canonical_name(StdSymbolKind.error)
                        )
                    )
                )

        var rt_tbl = _build_fn_rt_arg_tables(self.arenas, entry, ap_specs)
        var fn_rt_arg_syms = rt_tbl[0].copy()
        var fn_rt_arg_types = rt_tbl[1].copy()
        var fn_self_struct_decl = rt_tbl[2]
        var fn_where_res = self._lower_ast_constraints(
            diag,
            file_id,
            ast_idx,
            dd.sig.where_clauses,
            fn_scope,
            fn_rt_arg_syms,
            fn_rt_arg_types,
            fn_self_struct_decl,
        )
        if fn_where_res[1]:
            for _ in range(pushed_scopes):
                self._pop_param_scope()
            _ = self._poison_decl_signature(decl, fn_where_res[1].value())
            return

        # Capture metadata
        if dd.sig.has_capture_list:
            var cap_items = List[AstCaptureItem]()
            var cap_view = self.files.asts[Int(ast_idx)].view_captures(
                dd.sig.captures
            )
            for ci in range(len(cap_view)):
                cap_items.append(cap_view[ci])
            self.fn_captures[decl] = cap_items^
            self.fn_default_capture[decl] = dd.sig.default_capture

        var fn_arg_decl_list = List[DeclId](capacity=len(ap_specs))
        for ai_ad in range(len(ap_specs)):
            var asym_ad = ap_specs[ai_ad].name_sym
            if asym_ad != 0:
                fn_arg_decl_list.append(
                    self.fn_arg_decls.find((decl, asym_ad)).or_else(
                        DeclId.INVALID
                    )
                )
            else:
                fn_arg_decl_list.append(DeclId.INVALID)
        var fn_access_res = self.lower_and_validate_access_sets(
            diag,
            file_id,
            Int(ast_idx),
            fn_scope,
            decl,
            fn_self_struct_decl,
            tp_specs,
            ap_specs,
            fn_arg_decl_list,
            dd.sig.access_specs,
            emit_diags=True,
        )
        if case .some(csp) = fn_access_res[1]:
            self.access_clause_spans[decl] = csp

        for _ in range(pushed_scopes):
            self._pop_param_scope()

        _promote_named_out_arg_and_finalize_fn_sig(
            self.arenas,
            self.arg_ref_origins,
            decl,
            entry,
            fn_scope,
            dd.sig,
            pdecls,
            tp_specs,
            ap_specs,
            n_args,
            ret_tid,
            err_tid,
            named_out_idx,
            fn_where_res[0],
            is_static,
            is_implicit,
            is_comptime_only,
            is_nested_ro,
            allow_legacy,
            is_c_abi,
            fn_nested_access,
            fn_access_res[0],
        )

    @inline(.never)
    def _resolve_sig_fn_decl(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        dd_idx: UInt32,
        use_site: FileSpan,
    ) raises:
        var dd = self.files.asts[Int(ast_idx)].get_def_decl(dd_idx)
        var fn_scope = self.arenas.scopes.create_scope(
            ScopeKind.fn_scope, entry.scope, decl
        )
        _exclude_later_ancestor_decls_from_fn_scope(
            self.arenas, entry, fn_scope
        )
        var dec_ids = List[ExprId]()
        var dec_view = self.files.asts[Int(ast_idx)].view_expr_ids(
            dd.decorators
        )
        for i in range(len(dec_view)):
            dec_ids.append(dec_view[i])
        var fdec = _extract_fn_decl_decorators(
            self.arenas,
            self.builtin_inline_fns,
            self.nonmaterializable_decls,
            self.files.asts[Int(ast_idx)],
            decl,
            dec_ids,
            dd.sig.abi_sym,
        )
        var is_static = fdec[0]
        var is_implicit = fdec[1]
        var is_comptime_only = fdec[2]
        var is_nested_ro = fdec[3]
        var allow_legacy = fdec[4]
        var is_c_abi = fdec[5]
        var fn_nested_access = fdec[6]
        var pushed_scopes = _push_parent_type_param_scope(
            self.arenas, self.param_scope_stack, entry.parent_decl
        )

        var param_specs = List[AstParamSpec]()
        var pdecls = List[DeclId]()
        var tp_specs = List[FnParamSpec]()
        if not self._resolve_sig_fn_decl_params(
            diag,
            decl,
            entry,
            file_id,
            ast_idx,
            dd_idx,
            fn_scope,
            pushed_scopes,
            param_specs,
            pdecls,
            tp_specs,
        ):
            return
        var arg_specs = collect_ast_param_specs(
            self.files.asts[Int(ast_idx)], dd.sig.args
        )
        if case .some(a_err) = self._validate_ast_param_or_arg_list(
            diag, arg_specs, False
        ):
            for _ in range(pushed_scopes):
                self._pop_param_scope()
            _ = self._poison_decl_signature(decl, a_err)
            return
        if len(param_specs) > 0 and len(arg_specs) > 0:
            var ct_param_syms = Set[UInt32]()
            for pi_c in range(len(param_specs)):
                var psym_c = param_specs[pi_c].name_sym
                if psym_c != 0 and psym_c != StringInterner.SYM_WILDCARD:
                    ct_param_syms.add(psym_c)
            for ai_c in range(len(arg_specs)):
                var asym_c = arg_specs[ai_c].name_sym
                if asym_c in ct_param_syms:
                    var dup_pn = String(
                        self.arenas.interner.resolve_ref(asym_c)
                    )
                    var dup_did = diag.emit(
                        "invalid-redefinition",
                        arg_specs[ai_c].span,
                        String(
                            "invalid redefinition of '",
                            dup_pn,
                            "'",
                        ),
                    )
                    for _ in range(pushed_scopes):
                        self._pop_param_scope()
                    _ = self._poison_decl_signature(decl, dup_did)
                    return
        var ap_specs = List[FnParamSpec]()
        var named_out_idx = Int16(-1)
        if not self._resolve_sig_fn_decl_args(
            diag,
            decl,
            entry,
            file_id,
            ast_idx,
            fn_scope,
            pushed_scopes,
            is_static,
            arg_specs,
            ap_specs,
            named_out_idx,
        ):
            return
        self._resolve_sig_fn_decl_ret_where_finalize(
            diag,
            decl,
            entry,
            file_id,
            ast_idx,
            dd_idx,
            fn_scope,
            pushed_scopes,
            pdecls,
            tp_specs,
            ap_specs,
            len(arg_specs),
            named_out_idx,
            is_static,
            is_implicit,
            is_comptime_only,
            is_nested_ro,
            allow_legacy,
            is_c_abi,
            fn_nested_access,
        )

    @inline(.never)
    def _resolve_sig_alias_decl(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        cd_idx: UInt32,
        use_site: FileSpan,
    ) raises:
        var cd = self.files.asts[Int(ast_idx)].get_comptime_decl(cd_idx)
        # Do NOT set .signature before resolving target so CycA = CycB triggers ActiveDeclStack!
        var pushed_scopes = _push_parent_type_param_scope(
            self.arenas, self.param_scope_stack, entry.parent_decl
        )

        var alias_params = List[AstParamSpec]()
        var ap_view = self.files.asts[Int(ast_idx)].view_params(cd.params)
        for i in range(len(ap_view)):
            alias_params.append(ap_view[i])

        var eval_scope = entry.scope
        var pdecls = List[DeclId]()
        var gen_param_specs = List[FnParamSpec]()
        if len(alias_params) > 0:
            if case .some(p_err) = self._validate_ast_param_or_arg_list(
                diag, alias_params, True
            ):
                for _ in range(pushed_scopes):
                    self._pop_param_scope()
                _ = self._poison_decl_signature(decl, p_err)
                return
            eval_scope = self.arenas.scopes.create_scope(
                ScopeKind.param_scope, entry.scope, decl
            )
            if case .some(fwd_err) = self._check_forward_param_list_refs(
                diag, ast_idx, alias_params, eval_scope
            ):
                for _ in range(pushed_scopes):
                    self._pop_param_scope()
                _ = self._poison_decl_signature(decl, fwd_err)
                return
            var gen_scope_idx = len(self.param_scope_stack)
            self._push_param_scope(
                eval_scope,
                ParameterScopeKind.generator,
                decl,
                List[DeclId](),
            )
            pushed_scopes += 1
            for i in range(len(alias_params)):
                var ap = alias_params[i]
                var pt_res = self._resolve_expr_for_cycles_and_type(
                    diag,
                    file_id,
                    ast_idx,
                    ap.type_expr,
                    eval_scope,
                    ap.span,
                )
                if pt_res[1]:
                    for _ in range(pushed_scopes):
                        self._pop_param_scope()
                    _ = self._poison_decl_signature(decl, pt_res[1].value())
                    return
                var ptid = pt_res[0].value() if pt_res[
                    0
                ] else self.arenas.types.type_type()
                var pd = _alloc_and_bind_param_decl(
                    self.arenas,
                    ap.name_sym,
                    decl,
                    entry.owner_module,
                    eval_scope,
                    ap.span,
                    ptid,
                )
                pdecls.append(pd)
                _ = self.arenas.types.intern(TypeKind.param_decl_type(pd))
                self.param_scope_stack[gen_scope_idx].param_decls.append(pd)
                var def_pid = ParamExprId.INVALID
                if ap.default_expr.is_valid():
                    var dres = self._lower_ast_to_param_expr(
                        diag,
                        file_id,
                        ast_idx,
                        ap.default_expr,
                        eval_scope,
                        ap.span,
                    )
                    if dres[1]:
                        for _ in range(pushed_scopes):
                            self._pop_param_scope()
                        _ = self._poison_decl_signature(decl, dres[1].value())
                        return
                    def_pid = dres[0]
                    if not def_pid.is_valid():
                        def_pid = self._lower_inferred_attr_for_param_type(
                            diag,
                            ast_idx,
                            ap.default_expr,
                            ptid,
                            ap.span,
                        )
                var mapped_pk = self._map_ast_param_passing_kind(
                    ap.passing, ptid
                )
                _record_variadic_param_decl(
                    self.variadic_param_decls, pd, mapped_pk
                )
                gen_param_specs.append(
                    FnParamSpec(
                        ap.name_sym,
                        ptid,
                        ArgConvention.comptime_param,
                        mapped_pk,
                        ap.default_expr.is_valid(),
                        def_pid,
                    )
                )

        var resolved_tid = TypeId.INVALID
        if cd.type_ann.is_valid():
            var tres = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                cd.type_ann,
                eval_scope,
                cd.span,
                require_concrete=True,
            )
            if tres[1]:
                for _ in range(pushed_scopes):
                    self._pop_param_scope()
                _ = self._poison_decl_signature(decl, tres[1].value())
                return
            if tres[0]:
                resolved_tid = tres[0].value()
        if cd.init_expr.is_valid():
            var ires = self._resolve_expr_for_cycles_and_type(
                diag,
                file_id,
                ast_idx,
                cd.init_expr,
                eval_scope,
                cd.span,
            )
            if ires[1]:
                for _ in range(pushed_scopes):
                    self._pop_param_scope()
                _ = self._poison_decl_signature(decl, ires[1].value())
                return
            if ires[0]:
                var init_tid_c = self._unwrap_meta_type_id(ires[0].value())
                var init_is_gen_or_ty = (
                    not init_tid_c.is_valid()
                    or init_tid_c == self.arenas.types.type_type()
                )
                if not init_is_gen_or_ty and Int(init_tid_c.raw) < Int(
                    self.arenas.types.count()
                ):
                    if case .generator_type(_, _, _) = self.arenas.types.get(
                        init_tid_c
                    ).kind:
                        init_is_gen_or_ty = True
                if not resolved_tid.is_valid() or (
                    _is_trait_bound_type_id(self.arenas, resolved_tid)
                    and not init_is_gen_or_ty
                ):
                    resolved_tid = ires[0].value()

        var cd_where_res = self._lower_ast_constraints(
            diag, file_id, ast_idx, cd.where_clauses, eval_scope
        )
        if cd_where_res[1]:
            for _ in range(pushed_scopes):
                self._pop_param_scope()
            _ = self._poison_decl_signature(decl, cd_where_res[1].value())
            return
        for _ in range(pushed_scopes):
            self._pop_param_scope()

        _finalize_alias_decl_signature(
            self.arenas,
            decl,
            eval_scope,
            pdecls,
            gen_param_specs,
            resolved_tid,
            cd_where_res[0],
        )

    @inline(.never)
    def _resolve_sig_var_field_or_enum_case(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        file_id: FileId,
        ast_idx: UInt32,
        stmt_id: StmtId,
        use_site: FileSpan,
    ) raises:
        var stmt_kind = self.files.asts[Int(ast_idx)].get_stmt(stmt_id).kind
        match entry.kind:
            case .var_decl | .field_decl:
                if case .var_decl(
                    decs_span, _, type_ann, init_e, _
                ) = stmt_kind:
                    if (
                        entry.kind == DeclKind.field_decl
                        and not decs_span.is_empty()
                    ):
                        var dec_ids = _snapshot_ast_expr_ids_fn(
                            self.files.asts[Int(ast_idx)], decs_span
                        )
                        self._record_ast_annotations(
                            diag,
                            decl,
                            file_id,
                            ast_idx,
                            dec_ids,
                            entry.scope,
                            use_site,
                        )
                    var resolved_tid = TypeId.INVALID
                    if type_ann.is_valid():
                        var tres = self._resolve_expr_for_cycles_and_type(
                            diag,
                            file_id,
                            ast_idx,
                            type_ann,
                            entry.scope,
                            entry.span,
                            require_concrete=(
                                entry.kind == DeclKind.field_decl
                                or not init_e.is_valid()
                            ),
                        )
                        if tres[1]:
                            _ = self._poison_decl_signature(
                                decl, tres[1].value()
                            )
                            return
                        if tres[0]:
                            resolved_tid = tres[0].value()
                    elif init_e.is_valid():
                        var ires = self._resolve_expr_for_cycles_and_type(
                            diag,
                            file_id,
                            ast_idx,
                            init_e,
                            entry.scope,
                            entry.span,
                        )
                        if ires[1]:
                            _ = self._poison_decl_signature(
                                decl, ires[1].value()
                            )
                            return
                    _finalize_var_or_field_sig(
                        self.arenas, decl, entry, resolved_tid
                    )

            case .enum_case_decl:
                var pt_tids = List[TypeId]()
                var has_parens_ec = False
                if case .enum_case_decl(
                    _, payload_span, has_parens, _
                ) = stmt_kind:
                    has_parens_ec = has_parens
                    if not payload_span.is_empty():
                        var payload_exprs = _snapshot_ast_expr_ids_fn(
                            self.files.asts[Int(ast_idx)], payload_span
                        )
                        for pi in range(len(payload_exprs)):
                            var ptres = self._resolve_expr_for_cycles_and_type(
                                diag,
                                file_id,
                                ast_idx,
                                payload_exprs[pi],
                                entry.scope,
                                entry.span,
                                require_concrete=True,
                            )
                            if ptres[1]:
                                _ = self._poison_decl_signature(
                                    decl, ptres[1].value()
                                )
                                return
                            pt_tids.append(
                                ptres[0].value() if ptres[
                                    0
                                ] else self.arenas.types.type_type()
                            )
                _finalize_enum_case_sig(
                    self.arenas, decl, entry.parent_decl, pt_tids, has_parens_ec
                )

            case _:
                pass

    def _resolve_mojo_source_signature(
        mut self,
        mut diag: DiagnosticEngine,
        decl: DeclId,
        entry: DeclEntry,
        use_site: FileSpan,
    ) raises:
        if entry.kind == DeclKind.import_decl:
            self._resolve_mojo_source_import_signature(diag, decl, entry)
            return
        if decl not in self.decl_ast_ref:
            return
        var ast_ref = self.decl_ast_ref[decl]
        var file_id = ast_ref[0]
        var stmt_id = ast_ref[1]
        var ast_idx = self.files.entries[Int(file_id.raw)].ast_idx
        var stmt_kind = self.files.asts[Int(ast_idx)].get_stmt(stmt_id).kind
        match entry.kind:
            case .struct_decl | .enum_decl | .union_decl | .trait_decl | .extension_decl:
                if case .type_decl(td_idx) = stmt_kind:
                    self._resolve_sig_type_decl(
                        diag, decl, entry, file_id, ast_idx, td_idx, use_site
                    )
            case .fn_decl:
                if case .def_decl(dd_idx) = stmt_kind:
                    self._resolve_sig_fn_decl(
                        diag, decl, entry, file_id, ast_idx, dd_idx, use_site
                    )
            case .alias_decl:
                if case .comptime_decl(cd_idx) = stmt_kind:
                    self._resolve_sig_alias_decl(
                        diag, decl, entry, file_id, ast_idx, cd_idx, use_site
                    )
            case .var_decl | .field_decl | .enum_case_decl:
                self._resolve_sig_var_field_or_enum_case(
                    diag, decl, entry, file_id, ast_idx, stmt_id, use_site
                )
            case _:
                pass

    def _materialize_mojo_source_body(
        mut self, mut diag: DiagnosticEngine, decl: DeclId, entry: DeclEntry
    ) raises:
        _materialize_mojo_source_body_impl(
            self.arenas,
            diag,
            self.pg,
            self.files,
            self.decl_ast_ref,
            self.decl_var_sym_override,
            self.import_meta,
            self.wildcard_meta,
            self.source_extension_table,
            self.source_ml_sym_table,
            self.comptime_cf_hooks,
            self.stmt_scope_map,
            decl,
            entry,
        )


struct ScopeBuilder:
    """Stateless Phase 1/2 AST-to-ScopeArena/DeclArena indexing facade."""

    @staticmethod
    def index_file_module(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        file_id: FileId,
        owner_module: ModuleId,
        module_name_sym: UInt32,
        parent_decl: DeclId,
        parent_scope: ScopeId,
    ) -> DeclId:
        return dm.index_file_module(
            diag,
            file_id,
            owner_module,
            module_name_sym,
            parent_decl,
            parent_scope,
        )

    @staticmethod
    def index_existing_file_module(
        mut dm: DeclMaterializer,
        mut diag: DiagnosticEngine,
        file_decl: DeclId,
        file_id: FileId,
        owner_module: ModuleId,
        members_scope: ScopeId,
    ) -> SliceSpan:
        return dm.index_existing_file_module(
            diag, file_decl, file_id, owner_module, members_scope
        )

    @staticmethod
    def index_fn_body_scopes(
        mut dm: DeclMaterializer, mut diag: DiagnosticEngine, fn_decl: DeclId
    ) -> List[DeclId]:
        return dm.index_fn_body_scopes(diag, fn_decl)


def unwrap_import_decl(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    in_d: DeclId,
    span: FileSpan = FileSpan.INVALID,
    emit_diag: Bool = False,
) -> DeclId:
    """Canonical lazy `import_decl` unwrapper across `loader/`, `eval/`, and `sema/`.
    """
    var d = in_d
    var steps = 0
    while (
        steps < 16
        and dm.arenas.decls.is_valid_id(d)
        and dm.arenas.decls.get_entry(d).kind == DeclKind.import_decl
    ):
        if d not in dm.import_resolved_target and not dm.active_decls.contains(
            d
        ):
            try:
                _ = dm.resolve_decl_signature(diag, d, span)
            except err:
                if emit_diag:
                    _ = diag.emit(
                        "decl-materialization-error", span, String(err)
                    )
                break
        if case .some(td) = dm.import_resolved_target.get(d):
            d = td
        else:
            break
        steps += 1
    return d
