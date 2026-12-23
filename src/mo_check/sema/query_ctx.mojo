"""Stack-scoped Phase 3 `InferQueryCtx` borrowing `WorkspaceBase` & `WorkspaceSignatureOverlay` immutably."""

from std.collections import Optional
from std.memory import ImmPointer, MutPointer
from mo_check.diag.engine import (
    DiagnosticSeverity,
    FileDiagEngine,
)
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.ir.arenas import FileBodyArena, IrArenas, LayeredIrView
from mo_check.ir.decls import DeclEntry, ScopeKind
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
    TypeId,
)
from mo_check.ir.origins import OriginNode
from mo_check.ir.param_expr import ParamExprNode
from mo_check.ir.sync import CancelToken
from mo_check.ir.types import TypeKind
from mo_check.loader.sig_overlay import WorkspaceSignatureOverlay
from mo_check.mojoc.workspace_base import WorkspaceBase
from .infer_core import InferCursor, Phase3TypedInfo
from .solver_ctx import SolverContext


comptime FileTypedInfo = Phase3TypedInfo


struct InferQueryCtx[
    base_o: ImmOrigin,
    sig_o: ImmOrigin,
    body_o: MutOrigin,
    diag_o: MutOrigin,
](Movable):
    """Stack-scoped Phase 3 type inference query context.

    Borrows `WorkspaceBase` (`TAG_BASE`) and `WorkspaceSignatureOverlay` (`TAG_SIG`)
    strictly immutably via tracked `ImmPointer`s, allocating body-local decls, scopes,
    and instantiated types strictly into `FileBodyArena` (`TAG_LOCAL`), with no
    unchecked origin escapes and no throwaway diagnostic engines.
    """

    var base: ImmPointer[WorkspaceBase, Self.base_o]
    var sig: ImmPointer[WorkspaceSignatureOverlay, Self.sig_o]
    var body: MutPointer[FileBodyArena, Self.body_o]
    var diag: MutPointer[FileDiagEngine, Self.diag_o]
    var file_id: FileId
    var cancel: CancelToken
    var was_cancelled: Bool

    var cursor: InferCursor
    var solver: SolverContext
    var typed_info: FileTypedInfo

    def __init__(
        out self,
        base: ImmPointer[WorkspaceBase, Self.base_o],
        sig: ImmPointer[WorkspaceSignatureOverlay, Self.sig_o],
        body: MutPointer[FileBodyArena, Self.body_o],
        diag: MutPointer[FileDiagEngine, Self.diag_o],
        file_id: FileId = FileId.INVALID,
        ast_idx: UInt32 = 0,
        scope: ScopeId = ScopeId.INVALID,
        var defines: DefinesTable = DefinesTable(),
        var target: TargetDescriptor = TargetDescriptor.macos_arm64(),
        cancel: CancelToken = CancelToken.none(),
    ) __accesses(
        none Self.base_o,
        none Self.sig_o,
        none Self.body_o,
        none Self.diag_o,
    ):
        self.base = base
        self.sig = sig
        self.body = body
        self.diag = diag
        self.file_id = file_id
        self.cancel = cancel
        self.was_cancelled = False
        self.cursor = InferCursor(
            file_id=file_id,
            ast_idx=ast_idx,
            scope=scope,
            cancel=cancel,
        )
        self.solver = SolverContext(defines^, target^)
        self.solver.eval_ctx.budget.cancel = cancel
        self.typed_info = FileTypedInfo()

    def check_cancelled(
        mut self,
    ) -> Bool __accesses(
        none Self.base_o,
        none Self.sig_o,
        none Self.body_o,
        none Self.diag_o,
    ):
        if (
            self.cancel.is_cancelled()
            or self.cursor.cancelled
            or self.solver.eval_ctx.budget.was_cancelled
        ):
            self.was_cancelled = True
            self.cursor.cancelled = True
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
        none Self.body_o,
        mut Self.diag_o,
    ):
        return self.diag[].emit(code, span, message, severity, custom_else_msg)

    def alloc_local_decl(
        mut self, var entry: DeclEntry
    ) -> DeclId __accesses(
        none Self.base_o,
        none Self.sig_o,
        mut Self.body_o,
        none Self.diag_o,
    ):
        """Allocate a body-local `DeclId` tagged `TAG_LOCAL` in `FileBodyArena`.
        """
        return self.body[].alloc_decl(entry^)

    def create_local_scope(
        mut self,
        kind: ScopeKind,
        parent: ScopeId = ScopeId.INVALID,
        owner_decl: DeclId = DeclId.INVALID,
    ) -> ScopeId __accesses(
        none Self.base_o,
        none Self.sig_o,
        mut Self.body_o,
        none Self.diag_o,
    ):
        """Allocate a body-local `ScopeId` tagged `TAG_LOCAL` in `FileBodyArena`.
        """
        return self.body[].create_scope(kind, parent, owner_decl)

    def intern_local_sym(
        mut self, s: StringSpan[_]
    ) -> UInt32 __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        mut Self.body_o,
        none Self.diag_o,
    ):
        """Layered string interning (`base -> sig -> local`)."""
        return self.body[].intern_str_layered(
            self.base[].arenas, self.sig[].arenas, s
        )

    def intern_local_type(
        mut self, kind: TypeKind
    ) -> TypeId __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        mut Self.body_o,
        none Self.diag_o,
    ):
        """Layered type hash-consing (`base -> sig -> local`)."""
        return self.body[].intern_type_layered(
            self.base[].arenas, self.sig[].arenas, kind
        )

    def intern_local_param_expr(
        mut self, node: ParamExprNode
    ) -> ParamExprId __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        mut Self.body_o,
        none Self.diag_o,
    ):
        """Layered `ParamExprNode` hash-consing (`base -> sig -> local`)."""
        return self.body[].intern_param_expr_layered(
            self.base[].arenas, self.sig[].arenas, node
        )

    def intern_local_origin(
        mut self, node: OriginNode
    ) -> OriginId __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        mut Self.body_o,
        none Self.diag_o,
    ):
        """Layered `OriginNode` hash-consing (`base -> sig -> local`)."""
        return self.body[].intern_origin_layered(
            self.base[].arenas, self.sig[].arenas, node
        )

    def layered_view(
        self,
    ) -> LayeredIrView[
        Self.base_o, Self.sig_o, ImmOrigin(Self.body_o)
    ] __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        imm Self.body_o,
        none Self.diag_o,
    ):
        """Construct a zero-copy read-only `LayeredIrView` over `base -> sig -> local`.
        """
        return LayeredIrView[Self.base_o, Self.sig_o, ImmOrigin(Self.body_o)](
            ImmPointer[IrArenas, Self.base_o](to=self.base[].arenas),
            ImmPointer[IrArenas, Self.sig_o](to=self.sig[].arenas),
            ImmPointer[IrArenas, ImmOrigin(Self.body_o)](to=self.body[].arenas),
        )

    def into_typed_info(deinit self) -> FileTypedInfo:
        """Consume `InferQueryCtx`, returning the per-file `FileTypedInfo` in O(1).
        """
        return self.typed_info^
