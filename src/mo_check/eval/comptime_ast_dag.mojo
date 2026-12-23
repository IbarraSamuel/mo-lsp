"""Phase 4 iterative O(|V|) DAG comptime AST evaluator and alias instantiation engine."""

from std.collections import List
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.ids import ExprId, FileId, ScopeId, TypeId
from mo_check.ir.param_expr import PValue
from mo_check.ir.types import TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer
from .assumptions import EvalContext, EvalResult
from .comptime_core import ComptimeCFContext, ComptimeEvalDispatch
from .comptime_dag_ctrl import (
    _AstDagFrame,
    _AstDagFrameKind,
    _abstract_trait_assoc_fallback_pval,
    _dag_step_eval_expr,
    _unwind_ast_dag_stack,
)
from .comptime_dag_ops import _dag_step_ops
from .comptime_dag_sub import _dag_step_sub
from .comptime_dag_attr_alias import _dag_step_attr_alias


@inline(.never)
def _dag_dispatch_frame[
    H: ComptimeEvalDispatch
](
    var frame: _AstDagFrame,
    int_tid: TypeId,
    mut last_res: EvalResult,
    mut stack: List[_AstDagFrame],
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    mut early_ret: Bool,
) -> EvalResult:
    var kind = frame.kind
    match kind:
        case .eval_expr:
            return _dag_step_eval_expr[H](
                frame^,
                int_tid,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case (
            .sub_after_base
            | .sub_list_idx_finish
            | .sub_plist_idx_finish
            | .sub_struct_collect
            | .sub_alias_collect
        ):
            return _dag_step_sub[H](
                frame^,
                int_tid,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case (
            .alias_inst_finish
            | .alias_nonparam_finish
            | .attr_alias_finish
            | .attr_after_base
        ):
            return _dag_step_attr_alias[H](
                frame^,
                int_tid,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )
        case _:
            return _dag_step_ops[H](
                frame^,
                int_tid,
                last_res,
                stack,
                dm,
                diag,
                ctx,
                cf_ctx,
                early_ret,
            )


def _eval_comptime_ast_dag_iter[
    H: ComptimeEvalDispatch
](
    file_id: FileId,
    ast_idx: UInt32,
    expr_id: ExprId,
    scope: ScopeId,
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    mut ctx: EvalContext,
    mut cf_ctx: ComptimeCFContext,
    require_comptime: Bool = False,
    is_unevaluated: Bool = False,
) -> EvalResult:
    """Iterative heap-worklist AST evaluator for arbitrarily deep parameterized DAGs (`O(1)` native stack).
    """
    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var last_res = EvalResult.ok(PValue.none_val())
    var stack = List[_AstDagFrame]()
    stack.append(
        _AstDagFrame.eval_expr(
            file_id,
            ast_idx,
            expr_id,
            scope,
            require_comptime,
            is_unevaluated,
        )
    )

    while len(stack) > 0:
        var frame = stack.pop()
        var early_ret = False
        var step_res = _dag_dispatch_frame[H](
            frame^,
            int_tid,
            last_res,
            stack,
            dm,
            diag,
            ctx,
            cf_ctx,
            early_ret,
        )
        if early_ret:
            if len(stack) > 0:
                _unwind_ast_dag_stack(stack, dm, diag, ctx, cf_ctx)
            return step_res^

    return last_res^
