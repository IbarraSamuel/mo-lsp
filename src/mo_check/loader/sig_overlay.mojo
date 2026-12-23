"""Phase 2 persistent `SourceDeclMeta`, `WorkspaceSignatureOverlay` (`TAG_SIG`), reverse-dep BFS invalidation, and stack-scoped `BridgeQueryCtx`."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.memory import ImmPointer, MutPointer
from mo_check.diag.engine import (
    DiagnosticSeverity,
    FileDiagEngine,
)
from mo_check.ir.arenas import IrArenas, LayeredIrView
from mo_check.ir.decls import (
    DeclBody,
    DeclEntry,
    DeclSignature,
    ScopeKind,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    ExprId,
    FileId,
    FileSpan,
    ModuleId,
    OriginId,
    ParamExprId,
    ScopeId,
    StmtId,
    TAG_SIG,
    TypeId,
    id_tier_tag,
)
from mo_check.ir.sync import CancelToken, FrozenArc
from mo_check.ir.types import ArgConvention, TypeKind
from mo_check.mojoc.materializer import MojocWalkScratch
from mo_check.mojoc.workspace_base import WorkspaceBase
from mo_check.syntax.ast import AstCaptureConv, AstCaptureItem
from mo_check.vfs.store import VfsStore
from .bridge_types import (
    ActiveDeclStack,
    ComptimeScopeHook,
    ParameterScopeEntry,
    SourceImportMeta,
    SourceWildcardMeta,
)
from .import_helpers import ImportedSubmodKey
from .module_loader import PackageGraphArena


struct SourceDeclMeta(Movable):
    """Persistent Phase 2 source declaration metadata separated from transient walk stacks.

    Owned inside `WorkspaceSignatureOverlay` (and movable out of `DeclMaterializer`)
    so Phases 3–5 read Phase 2 metadata immutably without carrying per-walk scratch.
    """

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
    var referenced_from_bytecode: Dict[DeclId, Bool]
    var source_ml_sym_table: Dict[Tuple[DeclId, UInt32], DeclId]
    var comptime_cf_hooks: Dict[ScopeId, List[ComptimeScopeHook]]
    var stmt_scope_map: Dict[Tuple[FileId, StmtId], List[ScopeId]]
    var fn_captures: Dict[DeclId, List[AstCaptureItem]]
    var fn_default_capture: Dict[DeclId, AstCaptureConv]
    var builtin_inline_fns: Set[DeclId]
    var nonmaterializable_decls: Dict[DeclId, UInt32]
    var arg_ref_origins: Dict[Tuple[DeclId, UInt32], OriginId]
    var decl_annotations: Dict[DeclId, List[Tuple[TypeId, ParamExprId]]]
    var variadic_param_decls: Dict[DeclId, Bool]
    var deferred_mlir_type_checks: List[
        Tuple[FileId, UInt32, ExprId, ScopeId, FileSpan]
    ]
    var fn_arg_decls: Dict[Tuple[DeclId, UInt32], DeclId]
    var fn_arg_convs: Dict[DeclId, ArgConvention]
    var parametric_interior_origins: Set[OriginId]
    var unsafe_ref_conversions: List[Tuple[OriginId, OriginId, FileSpan, UInt8]]
    var decl_explicit_deinitable: Set[DeclId]
    var access_clause_spans: Dict[DeclId, FileSpan]
    var finalized_sig_decls: Set[DeclId]
    var finalized_where_decls: Set[DeclId]
    var strict_generic_exclusivity: Bool

    def __init__(out self):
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
        self.referenced_from_bytecode = Dict[DeclId, Bool]()
        self.source_ml_sym_table = Dict[Tuple[DeclId, UInt32], DeclId]()
        self.comptime_cf_hooks = Dict[ScopeId, List[ComptimeScopeHook]]()
        self.stmt_scope_map = Dict[Tuple[FileId, StmtId], List[ScopeId]]()
        self.fn_captures = Dict[DeclId, List[AstCaptureItem]]()
        self.fn_default_capture = Dict[DeclId, AstCaptureConv]()
        self.builtin_inline_fns = Set[DeclId]()
        self.nonmaterializable_decls = Dict[DeclId, UInt32]()
        self.arg_ref_origins = Dict[Tuple[DeclId, UInt32], OriginId]()
        self.decl_annotations = Dict[DeclId, List[Tuple[TypeId, ParamExprId]]]()
        self.variadic_param_decls = Dict[DeclId, Bool]()
        self.deferred_mlir_type_checks = List[
            Tuple[FileId, UInt32, ExprId, ScopeId, FileSpan]
        ]()
        self.fn_arg_decls = Dict[Tuple[DeclId, UInt32], DeclId]()
        self.fn_arg_convs = Dict[DeclId, ArgConvention]()
        self.parametric_interior_origins = Set[OriginId]()
        self.unsafe_ref_conversions = List[
            Tuple[OriginId, OriginId, FileSpan, UInt8]
        ]()
        self.decl_explicit_deinitable = Set[DeclId]()
        self.access_clause_spans = Dict[DeclId, FileSpan]()
        self.finalized_sig_decls = Set[DeclId]()
        self.finalized_where_decls = Set[DeclId]()
        self.strict_generic_exclusivity = False


struct WorkspaceSignatureOverlay(Movable):
    """Frozen Phase 2 workspace signature overlay (`TAG_SIG`).

    Holds `TAG_SIG` `IrArenas`, `PackageGraphArena`, persistent `SourceDeclMeta`,
    inverted `reverse_deps` for transitive invalidation, Phase 2 diagnostics, and
    on-demand `.mojoc` body overlays (so `WorkspaceBase` is never mutated).
    """

    var arenas: IrArenas
    var pg: PackageGraphArena
    var meta: SourceDeclMeta
    var reverse_deps: Dict[FileId, Set[FileId]]
    var phase2_diags: FileDiagEngine
    var mojoc_body_overlay: Dict[DeclId, DeclBody]
    var sig_revision: UInt64

    def __init__(out self, sig_revision: UInt64 = 0):
        self.arenas = IrArenas(tier_tag=TAG_SIG)
        self.pg = PackageGraphArena()
        self.meta = SourceDeclMeta()
        self.reverse_deps = Dict[FileId, Set[FileId]]()
        self.phase2_diags = FileDiagEngine()
        self.mojoc_body_overlay = Dict[DeclId, DeclBody]()
        self.sig_revision = sig_revision

    def record_dep_edge(mut self, importer: FileId, imported: FileId):
        """Record a forward `importer -> imported` dependency and update `reverse_deps` in O(1).
        """
        if not importer.is_valid() or not imported.is_valid():
            return
        ref fwd = self.pg.dep_edges.setdefault(importer, List[FileId]())
        var exists = False
        for i in range(len(fwd)):
            if fwd[i] == imported:
                exists = True
                break
        if not exists:
            fwd.append(imported)
        ref rev = self.reverse_deps.setdefault(imported, Set[FileId]())
        rev.add(importer)

    def compute_reverse_deps(mut self):
        """Rebuild `reverse_deps` (`imported -> Set[importer]`) from `self.pg.dep_edges`.
        """
        self.reverse_deps.clear()
        for kv in self.pg.dep_edges.items():
            var importer = kv.key
            if not importer.is_valid():
                continue
            for i in range(len(kv.value)):
                var imported = kv.value[i]
                if not imported.is_valid():
                    continue
                ref rev = self.reverse_deps.setdefault(imported, Set[FileId]())
                rev.add(importer)

    def bfs_dirty_closure(self, seeds: ImmSpan[FileId, _]) -> Set[FileId]:
        """Compute transitive reverse-dependency closure `{seeds} ∪ reverse_deps*(seeds)` via BFS.
        """
        var dirty = Set[FileId]()
        var queue = List[FileId]()
        for i in range(len(seeds)):
            var fid = seeds[i]
            if fid.is_valid() and fid not in dirty:
                dirty.add(fid)
                queue.append(fid)
        var head = 0
        while head < len(queue):
            var cur = queue[head]
            head += 1
            if case .some(importers) = self.reverse_deps.find(cur):
                for imp in importers:
                    if imp.is_valid() and imp not in dirty:
                        dirty.add(imp)
                        queue.append(imp)
        return dirty^

    def bfs_dirty_closure_single(self, seed: FileId) -> Set[FileId]:
        """Compute transitive reverse-dependency closure for a single edited file.
        """
        var seeds: List[FileId] = [seed]
        return self.bfs_dirty_closure(ImmSpan(seeds))

    def cache_mojoc_body(mut self, decl: DeclId, var body: DeclBody):
        """Store an on-demand `.mojoc` decoded body in the overlay without mutating `WorkspaceBase`.
        """
        if decl.is_valid():
            self.mojoc_body_overlay[decl] = body^

    def freeze(deinit self) -> FrozenArc[WorkspaceSignatureOverlay]:
        """Freeze this signature overlay into an immutable `FrozenArc`."""
        return FrozenArc(self^)


struct BridgeQueryCtx[
    base_o: ImmOrigin,
    sig_o: MutOrigin,
    vfs_o: ImmOrigin,
    diag_o: MutOrigin,
](Movable):
    """Stack-scoped Phase 2 bridge context holding only transient walk stacks
    and tracked-origin pointers (no unchecked origin escapes).

    Borrows `WorkspaceBase` and `VfsStore` strictly immutably (`ImmPointer`),
    mutating only the active `WorkspaceSignatureOverlay` (`TAG_SIG`) and `FileDiagEngine`.
    """

    var base: ImmPointer[WorkspaceBase, Self.base_o]
    var sig: MutPointer[WorkspaceSignatureOverlay, Self.sig_o]
    var vfs: ImmPointer[VfsStore, Self.vfs_o]
    var diag: MutPointer[FileDiagEngine, Self.diag_o]
    var cancel: CancelToken
    var was_cancelled: Bool

    # Transient per-walk stacks (never persisted on `WorkspaceSignatureOverlay`)
    var active_decls: ActiveDeclStack
    var resolving_import_targets: Dict[DeclId, Bool]
    var param_scope_stack: List[ParameterScopeEntry]
    var wildcard_loaded_modules: List[ModuleId]
    var active_struct_header_decl: DeclId
    var bridge_expr_depth: Int
    var clean_no_proj_types: Set[TypeId]
    var clean_no_alias_pes: Set[ParamExprId]
    var mojoc_scratch: MojocWalkScratch

    def __init__(
        out self,
        base: ImmPointer[WorkspaceBase, Self.base_o],
        sig: MutPointer[WorkspaceSignatureOverlay, Self.sig_o],
        vfs: ImmPointer[VfsStore, Self.vfs_o],
        diag: MutPointer[FileDiagEngine, Self.diag_o],
        cancel: CancelToken = CancelToken.none(),
    ) __accesses(
        none Self.base_o,
        none Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        self.base = base
        self.sig = sig
        self.vfs = vfs
        self.diag = diag
        self.cancel = cancel
        self.was_cancelled = False
        self.active_decls = ActiveDeclStack()
        self.resolving_import_targets = Dict[DeclId, Bool]()
        self.param_scope_stack = List[ParameterScopeEntry]()
        self.wildcard_loaded_modules = List[ModuleId]()
        self.active_struct_header_decl = DeclId.INVALID
        self.bridge_expr_depth = 0
        self.clean_no_proj_types = Set[TypeId]()
        self.clean_no_alias_pes = Set[ParamExprId]()
        self.mojoc_scratch = MojocWalkScratch()

    def check_cancelled(
        mut self,
    ) -> Bool __accesses(
        none Self.base_o,
        none Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        if self.cancel.is_cancelled():
            self.was_cancelled = True
            return True
        return False

    def emit_diag(
        mut self,
        code: String,
        span: FileSpan,
        message: String,
        severity: DiagnosticSeverity = DiagnosticSeverity.error,
        custom_else_msg: Optional[String] = None,
    ) -> DiagId __accesses(
        none Self.base_o,
        none Self.sig_o,
        none Self.vfs_o,
        mut Self.diag_o,
    ):
        return self.diag[].emit(code, span, message, severity, custom_else_msg)

    def intern_sig_sym(
        mut self, s: StringSpan[_]
    ) -> UInt32 __accesses(
        imm Self.base_o,
        mut Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        """Check `base` interner read-only first; allocate `TAG_SIG` symbol only on miss.
        """
        if case .some(sym) = self.base[].arenas.interner.lookup(s):
            return sym
        return self.sig[].arenas.interner.intern(s)

    def intern_sig_type(
        mut self, kind: TypeKind
    ) -> TypeId __accesses(
        imm Self.base_o,
        mut Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        """Check `base` `TypeArena` read-only first; allocate `TAG_SIG` `TypeId` only on miss.
        """
        var hit = self.base[].arenas.types.find_interned(kind)
        if hit.is_valid():
            return hit
        return self.sig[].arenas.types.intern(kind)

    def alloc_sig_decl(
        mut self, var entry: DeclEntry
    ) -> DeclId __accesses(
        none Self.base_o,
        mut Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        return self.sig[].arenas.decls.alloc_decl(entry^)

    def set_sig_signature(
        mut self, decl: DeclId, var signature: DeclSignature
    ) -> UInt32 __accesses(
        none Self.base_o,
        mut Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        return self.sig[].arenas.decls.set_signature(decl, signature^)

    def create_sig_scope(
        mut self,
        kind: ScopeKind,
        parent: ScopeId = ScopeId.INVALID,
        owner_decl: DeclId = DeclId.INVALID,
    ) -> ScopeId __accesses(
        none Self.base_o,
        mut Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        return self.sig[].arenas.scopes.create_scope(kind, parent, owner_decl)

    def resolve_sym(
        self, sym: UInt32
    ) -> String __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        if id_tier_tag(sym) == TAG_SIG:
            return self.sig[].arenas.interner.resolve(sym)
        return self.base[].arenas.interner.resolve(sym)

    def path_for_file(
        self, fid: FileId
    ) -> String __accesses(
        none Self.base_o,
        none Self.sig_o,
        imm Self.vfs_o,
        none Self.diag_o,
    ):
        return self.vfs[].path_for_file_id(fid)

    def layered_view(
        self,
    ) -> LayeredIrView[
        Self.base_o, ImmOrigin(Self.sig_o), ImmOrigin(Self.sig_o)
    ] __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        none Self.vfs_o,
        none Self.diag_o,
    ):
        """Construct a zero-copy read-only `LayeredIrView` over `base` and `sig`.
        """
        return LayeredIrView[
            Self.base_o, ImmOrigin(Self.sig_o), ImmOrigin(Self.sig_o)
        ](
            ImmPointer[IrArenas, Self.base_o](to=self.base[].arenas),
            ImmPointer[IrArenas, ImmOrigin(Self.sig_o)](to=self.sig[].arenas),
            None,
        )
