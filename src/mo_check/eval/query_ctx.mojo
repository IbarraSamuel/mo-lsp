"""Stack-scoped Phase 4 `EvalQueryCtx` composing 6 cohesive sub-structs over read-only `WorkspaceBase` + `WorkspaceSignatureOverlay`."""

from std.collections import Optional
from std.memory import ImmPointer, MutPointer
from mo_check.diag.engine import (
    DiagnosticSeverity,
    FileDiagEngine,
)
from mo_check.ir.arenas import FileBodyArena, IrArenas, LayeredIrView
from mo_check.ir.ids import (
    DiagId,
    FileSpan,
    OriginId,
    ParamExprId,
    TypeId,
)
from mo_check.ir.origins import OriginNode
from mo_check.ir.param_expr import ParamExprNode
from mo_check.ir.sync import CancelToken
from mo_check.ir.types import TypeKind
from mo_check.loader.sig_overlay import WorkspaceSignatureOverlay
from mo_check.mojoc.workspace_base import WorkspaceBase
from .assumptions import EvalBudget, EvalContext, WhereAssumptionSet
from .comptime_core import (
    ComptimeCFContext,
    ComptimeExecState,
    ComptimeQueryMemo,
    ComptimeRecursionGuard,
    EvalConfig,
    Phase3BridgeState,
    Phase4Summary,
)


struct EvalQueryCtx[
    base_o: ImmOrigin,
    sig_o: ImmOrigin,
    body_o: MutOrigin,
    diag_o: MutOrigin,
](Movable):
    """Stack-scoped Phase 4 comptime evaluation query context.

    Borrows `WorkspaceBase` (`TAG_BASE`) and `WorkspaceSignatureOverlay` (`TAG_SIG`)
    strictly immutably via tracked `ImmPointer`s, allocating body-local IR only in
    `FileBodyArena` (`TAG_LOCAL`) and diagnostics in `FileDiagEngine`.
    Groups evaluation state into 6 cohesive sub-structs (`EvalConfig`, `EvalContext`,
    `ComptimeRecursionGuard`, `ComptimeQueryMemo`, `ComptimeExecState`, `Phase4Summary`
    plus read-only `Phase3BridgeState`).
    """

    var base: ImmPointer[WorkspaceBase, Self.base_o]
    var sig: ImmPointer[WorkspaceSignatureOverlay, Self.sig_o]
    var body: MutPointer[FileBodyArena, Self.body_o]
    var diag: MutPointer[FileDiagEngine, Self.diag_o]
    var cancel: CancelToken
    var was_cancelled: Bool

    var config: EvalConfig
    var eval_ctx: EvalContext
    var recursion: ComptimeRecursionGuard
    var memo: ComptimeQueryMemo
    var exec: ComptimeExecState
    var phase3: Phase3BridgeState
    var summary: Phase4Summary

    def __init__(
        out self,
        base: ImmPointer[WorkspaceBase, Self.base_o],
        sig: ImmPointer[WorkspaceSignatureOverlay, Self.sig_o],
        body: MutPointer[FileBodyArena, Self.body_o],
        diag: MutPointer[FileDiagEngine, Self.diag_o],
        var config: EvalConfig = EvalConfig(),
        var phase3: Phase3BridgeState = Phase3BridgeState(),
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
        self.cancel = cancel
        self.was_cancelled = False
        self.config = config^
        var budget = EvalBudget.default_checker()
        budget.cancel = cancel
        self.eval_ctx = EvalContext(budget^, WhereAssumptionSet.empty())
        self.recursion = ComptimeRecursionGuard()
        self.memo = ComptimeQueryMemo()
        self.exec = ComptimeExecState()
        self.phase3 = phase3^
        self.summary = Phase4Summary()

    def check_cancelled(
        mut self,
    ) -> Bool __accesses(
        none Self.base_o,
        none Self.sig_o,
        none Self.body_o,
        none Self.diag_o,
    ):
        if self.cancel.is_cancelled() or self.eval_ctx.budget.was_cancelled:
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
        none Self.body_o,
        mut Self.diag_o,
    ):
        return self.diag[].emit(code, span, message, severity, custom_else_msg)

    def intern_local_sym(
        mut self, s: StringSpan[_]
    ) -> UInt32 __accesses(
        imm Self.base_o,
        imm Self.sig_o,
        mut Self.body_o,
        none Self.diag_o,
    ):
        """Layered string interning (`base -> sig -> local`), mutating only `FileBodyArena`.
        """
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
        """Layered type hash-consing (`base -> sig -> local`), mutating only `FileBodyArena`.
        """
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
        """Construct a zero-copy read-only `LayeredIrView` spanning all 3 tiers (`base -> sig -> local`).
        """
        return LayeredIrView[Self.base_o, Self.sig_o, ImmOrigin(Self.body_o)](
            ImmPointer[IrArenas, Self.base_o](to=self.base[].arenas),
            ImmPointer[IrArenas, Self.sig_o](to=self.sig[].arenas),
            ImmPointer[IrArenas, ImmOrigin(Self.body_o)](to=self.body[].arenas),
        )

    def into_summary(deinit self) -> Phase4Summary:
        """Consume `EvalQueryCtx`, returning the per-file `Phase4Summary` in O(1).
        """
        return self.summary^
