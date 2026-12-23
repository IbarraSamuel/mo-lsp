"""Phase 5 Layer 2: Semantic CFG IR, `LowerSemanticCF`, Cooper-Harvey-Kennedy
iterative `DomTree`, and control-flow parity checks (`08-value-semantics-and-lifetimes.md` §4.4).
"""

from std.collections import (
    Dict,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalContext
from mo_check.eval.comptime_core import (
    Phase4Summary,
    phase4_stmt_key,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileId,
    FileSpan,
    OriginId,
    ParamExprId,
    ScopeId,
    SliceSpan,
    StmtId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.std_symbols import StdSymbolKind, StdSymbols
from mo_check.ir.types import (
    ArgConvention,
    LoweredArgConvention,
    PassingKind,
    TypeKind,
)
from mo_check.loader.bridge_origins import extract_origin_from_pvalue
from mo_check.loader.bridge_types import is_builtin_type_of_callee
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    unwrap_import_decl_cached,
)
from mo_check.sema.infer_core import (
    ClosureCaptureInfo,
    FnLocalBindingInfo,
    Phase3Summary,
    ResolvedCallInfo,
    ResolvedTryInfo,
    ResolvedWithInfo,
    ResolvedWithItemInfo,
    UnsafeRefConvSite,
    p3_expr_key,
    p3_stmt_key,
)
from mo_check.sema.param_helpers import is_mutable_lvalue_cvalue
from mo_check.sema.param_matcher import classify_unsafe_ref_origin_conv
from mo_check.sema.phase5_seal import (
    Phase5SealedData,
    canonicalize_simd_type_const,
    normalize_default_error_type_const,
    query_trait_conformance_const,
)
from mo_check.sema.solver_ctx import (
    ValueCategory,
    is_effectively_raising_flags,
    is_effectively_raising_readonly,
)
from mo_check.syntax.ast import (
    AstArgConvention,
    AstBinaryOp,
    AstCaptureConv,
    AstCondClause,
    AstExceptClause,
    AstFnSignature,
    AstIfArm,
    AstMagicKind,
    AstMatchCase,
    AstParamSpec,
    AstUnaryOp,
    ExceptClauseKind,
    FileAstArena,
)
from .lifecycle import is_trivial_register_passable
from .match_space import check_match_exhaustiveness
from .origin_utils import (
    collect_embedded_origins,
    format_origin_in,
    format_type_short,
    is_never_type_id,
    is_none_type_id,
    is_statically_immut_view_type,
    lower_arg_convention,
)


comptime MAX_FINALLY_CLONE_DEPTH: Int = 8


@fieldwise_init
struct CfgBlockId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF


@fieldwise_init
struct CfgOpId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF


@fieldwise_init
struct CfgValueId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var raw: UInt32
    comptime INVALID = Self(0xFFFF_FFFF)

    def is_valid(self) -> Bool:
        return self.raw != 0xFFFF_FFFF


enum CfgOpKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case var_decl
    case assign
    case call
    case read_place
    case rebind
    case transfer
    case closure_create
    case comptime_assert
    case runtime_assert
    case noop


struct CfgOp(Copyable, Movable):
    var id: CfgOpId
    var block: CfgBlockId
    var kind: CfgOpKind
    var stmt_id: StmtId
    var expr_id: ExprId
    var target_decl: DeclId
    var target_expr: ExprId
    var rhs_expr: ExprId
    var type_id: TypeId
    var origin_id: OriginId
    var is_raising: Bool
    var is_diverging: Bool
    var in_try_catch: Bool
    var span: FileSpan
    var has_unwind_edge: Bool

    def __init__(
        out self,
        id: CfgOpId,
        block: CfgBlockId,
        kind: CfgOpKind,
        stmt_id: StmtId,
        expr_id: ExprId,
        target_decl: DeclId,
        target_expr: ExprId,
        rhs_expr: ExprId,
        type_id: TypeId,
        origin_id: OriginId,
        is_raising: Bool,
        is_diverging: Bool,
        in_try_catch: Bool,
        span: FileSpan,
        has_unwind_edge: Bool = False,
    ):
        self.id = id
        self.block = block
        self.kind = kind
        self.stmt_id = stmt_id
        self.expr_id = expr_id
        self.target_decl = target_decl
        self.target_expr = target_expr
        self.rhs_expr = rhs_expr
        self.type_id = type_id
        self.origin_id = origin_id
        self.is_raising = is_raising
        self.is_diverging = is_diverging
        self.in_try_catch = in_try_catch
        self.span = span
        self.has_unwind_edge = has_unwind_edge

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.block = copy.block
        self.kind = copy.kind
        self.stmt_id = copy.stmt_id
        self.expr_id = copy.expr_id
        self.target_decl = copy.target_decl
        self.target_expr = copy.target_expr
        self.rhs_expr = copy.rhs_expr
        self.type_id = copy.type_id
        self.origin_id = copy.origin_id
        self.is_raising = copy.is_raising
        self.is_diverging = copy.is_diverging
        self.in_try_catch = copy.in_try_catch
        self.span = copy.span
        self.has_unwind_edge = copy.has_unwind_edge


union CfgTerminator(Copyable, Movable):
    case fallthrough(CfgBlockId)
    case cond_branch(ExprId, CfgBlockId, CfgBlockId)
    case switch_branch(ExprId, List[CfgBlockId])
    case ret(ExprId, FileSpan)
    case raise_exc(ExprId, CfgBlockId, FileSpan)
    case unreachable(FileSpan)
    case incomplete()


struct BasicBlock(Copyable, Movable):
    var id: CfgBlockId
    var ops: List[CfgOpId]
    var term: CfgTerminator
    var preds: List[CfgBlockId]
    var succs: List[CfgBlockId]
    var active_assumptions: List[ParamExprId]
    var is_reachable: Bool
    var is_finally_clone: Bool
    var region_id: UInt32

    def __init__(
        out self,
        id: CfgBlockId,
        is_finally_clone: Bool = False,
        region_id: UInt32 = 0,
    ):
        self.id = id
        self.ops = List[CfgOpId]()
        self.term = CfgTerminator.incomplete()
        self.preds = List[CfgBlockId]()
        self.succs = List[CfgBlockId]()
        self.active_assumptions = List[ParamExprId]()
        self.is_reachable = False
        self.is_finally_clone = is_finally_clone
        self.region_id = region_id

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.ops = copy.ops.copy()
        self.term = copy.term.copy()
        self.preds = copy.preds.copy()
        self.succs = copy.succs.copy()
        self.active_assumptions = copy.active_assumptions.copy()
        self.is_reachable = copy.is_reachable
        self.is_finally_clone = copy.is_finally_clone
        self.region_id = copy.region_id

    def is_open(self) -> Bool:
        if case .incomplete() = self.term:
            return True
        return False


@fieldwise_init
struct CfgValueMeta(Copyable, Movable):
    var id: CfgValueId
    var decl_id: DeclId
    var name_sym: UInt32
    var type_id: TypeId
    var origin_id: OriginId
    var convention: ArgConvention
    var is_param: Bool
    var is_named_out: Bool
    var is_ref_binding: Bool
    var is_immutable: Bool
    var is_capture: Bool
    var span: FileSpan


@fieldwise_init
struct CfgMatchArmMeta(Copyable, Movable):
    """Pattern-matching arm metadata for Phase 5 `pattern_move_out` & `__guard` checks.
    """

    var arm_bb: CfgBlockId
    var match_stmt: StmtId
    var scrutinee_expr: ExprId
    var pattern_expr: ExprId
    var guard_expr: ExprId
    var is_guard_stmt: Bool
    var is_if_case: Bool


@fieldwise_init
struct CfgTryMeta(Copyable, Movable):
    """Structured `try`/`except`/`finally` metadata for Phase 5 `RaiseContext` & unwind cleanup.
    """

    var try_stmt: StmtId
    var try_region: UInt32
    var dispatch_bb: CfgBlockId
    var except_span: SliceSpan
    var finally_stmts: List[StmtId]
    var body_span: SliceSpan
    var span: FileSpan
    var handler_blocks: List[CfgBlockId]


@fieldwise_init
struct CfgWithMeta(Copyable, Movable):
    """Structured `with` statement metadata for Phase 5 unwind `__exit__` consumption.
    """

    var with_stmt: StmtId
    var with_region: UInt32
    var span: FileSpan


struct DomTree(Copyable, Movable):
    """Cooper-Harvey-Kennedy iterative dominator tree over `SemanticCFG` blocks.
    """

    var rpo_order: List[CfgBlockId]
    var rpo_index: List[Int]
    var idom: List[CfgBlockId]

    def __init__(out self):
        self.rpo_order = List[CfgBlockId]()
        self.rpo_index = List[Int]()
        self.idom = List[CfgBlockId]()

    def __init__(out self, *, copy: Self):
        self.rpo_order = copy.rpo_order.copy()
        self.rpo_index = copy.rpo_index.copy()
        self.idom = copy.idom.copy()

    def dominates_block(self, a: CfgBlockId, b: CfgBlockId) -> Bool:
        if not a.is_valid() or not b.is_valid():
            return False
        var ai = Int(a.raw)
        var bi = Int(b.raw)
        if ai >= len(self.rpo_index) or bi >= len(self.rpo_index):
            return False
        if self.rpo_index[ai] < 0 or self.rpo_index[bi] < 0:
            return False
        var cur = b
        var steps = 0
        var lim = len(self.idom) + 1
        while cur.is_valid() and steps < lim:
            if cur == a:
                return True
            var nxt = self.idom[Int(cur.raw)]
            if not nxt.is_valid() or nxt == cur:
                break
            cur = nxt
            steps += 1
        return False

    def find_common_dom_block(self, a: CfgBlockId, b: CfgBlockId) -> CfgBlockId:
        if not a.is_valid() or not b.is_valid():
            return CfgBlockId.INVALID
        var ai = Int(a.raw)
        var bi = Int(b.raw)
        if ai >= len(self.rpo_index) or bi >= len(self.rpo_index):
            return CfgBlockId.INVALID
        if self.rpo_index[ai] < 0 or self.rpo_index[bi] < 0:
            return CfgBlockId.INVALID
        var f1 = a
        var f2 = b
        var steps = 0
        var lim = len(self.idom) * 2 + 2
        while f1 != f2 and steps < lim:
            steps += 1
            while self.rpo_index[Int(f1.raw)] > self.rpo_index[Int(f2.raw)]:
                var p1 = self.idom[Int(f1.raw)]
                if not p1.is_valid() or p1 == f1:
                    break
                f1 = p1
            while self.rpo_index[Int(f2.raw)] > self.rpo_index[Int(f1.raw)]:
                var p2 = self.idom[Int(f2.raw)]
                if not p2.is_valid() or p2 == f2:
                    break
                f2 = p2
        return f1

    def dominates_op(self, cfg: SemanticCFG, a: CfgOpId, b: CfgOpId) -> Bool:
        if not a.is_valid() or not b.is_valid():
            return False
        if Int(a.raw) >= len(cfg.ops) or Int(b.raw) >= len(cfg.ops):
            return False
        if a == b:
            return True
        var ba = cfg.ops[Int(a.raw)].block
        var bb = cfg.ops[Int(b.raw)].block
        if ba == bb:
            if Int(a.raw) < len(cfg.block_op_index) and Int(b.raw) < len(
                cfg.block_op_index
            ):
                return (
                    cfg.block_op_index[Int(a.raw)]
                    <= cfg.block_op_index[Int(b.raw)]
                )
            ref ops_v = cfg.blocks[Int(ba.raw)].ops
            for i in range(len(ops_v)):
                if ops_v[i] == a:
                    return True
                if ops_v[i] == b:
                    return False
            return False
        return self.dominates_block(ba, bb)

    def find_common_dom_op(
        self, cfg: SemanticCFG, a: CfgOpId, b: CfgOpId
    ) -> CfgOpId:
        if not a.is_valid() or not b.is_valid():
            return CfgOpId.INVALID
        if Int(a.raw) >= len(cfg.ops) or Int(b.raw) >= len(cfg.ops):
            return CfgOpId.INVALID
        if a == b:
            return a
        var ba = cfg.ops[Int(a.raw)].block
        var bb = cfg.ops[Int(b.raw)].block
        if ba == bb:
            return a if self.dominates_op(cfg, a, b) else b
        var lca = self.find_common_dom_block(ba, bb)
        if not lca.is_valid():
            return CfgOpId.INVALID
        if lca == ba:
            return a
        if lca == bb:
            return b
        # Walk up from `lca` to the nearest dominating block containing an op
        var cur = lca
        var steps = 0
        var lim = len(self.idom) + 1
        while cur.is_valid() and steps < lim:
            ref bops = cfg.blocks[Int(cur.raw)].ops
            if len(bops) > 0:
                return bops[len(bops) - 1]
            var nxt = self.idom[Int(cur.raw)]
            if not nxt.is_valid() or nxt == cur:
                break
            cur = nxt
            steps += 1
        return CfgOpId.INVALID


struct SemanticCFG(Copyable, Movable):
    """Per-function / per-closure Phase 5 semantic control-flow graph."""

    var fn_decl: DeclId
    var file_id: FileId
    var ast_idx: UInt32
    var span: FileSpan
    var is_lambda: Bool
    var lambda_expr: ExprId
    var entry: CfgBlockId
    var return_type: TypeId
    var error_type: TypeId
    var fn_raises: Bool
    var has_named_out: Bool
    var named_out_sym: UInt32
    var is_init: Bool
    var is_skipped: Bool
    var blocks: List[BasicBlock]
    var ops: List[CfgOp]
    var values: List[CfgValueMeta]
    var dom: DomTree
    var region_parent_region: List[UInt32]
    var region_parent_op: List[CfgOpId]
    var ctrl_header_ops: Set[CfgOpId]
    var match_arm_metas: List[CfgMatchArmMeta]
    var try_metas: List[CfgTryMeta]
    var with_metas: List[CfgWithMeta]
    var match_scrutinee_transfers: Set[ExprId]
    var comptime_shadow_exprs: Set[ExprId]
    var cur_active_assumptions: List[ParamExprId]
    # M9 Wave 4 O(1) lookup indices
    var decl_to_value: Dict[DeclId, CfgValueId]
    var sym_to_values: Dict[UInt32, List[CfgValueId]]
    var decl_def_ops: Dict[DeclId, List[CfgOpId]]
    var op_by_expr: Dict[ExprId, CfgOpId]
    var block_op_index: List[UInt32]

    def __init__(
        out self,
        fn_decl: DeclId = DeclId.INVALID,
        file_id: FileId = FileId.INVALID,
        ast_idx: UInt32 = 0,
        span: FileSpan = FileSpan.INVALID,
    ):
        self.fn_decl = fn_decl
        self.file_id = file_id
        self.ast_idx = ast_idx
        self.span = span
        self.is_lambda = False
        self.lambda_expr = ExprId.INVALID
        self.entry = CfgBlockId.INVALID
        self.return_type = TypeId.INVALID
        self.error_type = TypeId.INVALID
        self.fn_raises = False
        self.has_named_out = False
        self.named_out_sym = 0
        self.is_init = False
        self.is_skipped = False
        self.blocks = List[BasicBlock]()
        self.ops = List[CfgOp]()
        self.values = List[CfgValueMeta]()
        self.dom = DomTree()
        self.region_parent_region = [UInt32(0)]
        self.region_parent_op = [CfgOpId.INVALID]
        self.ctrl_header_ops = Set[CfgOpId]()
        self.match_arm_metas = List[CfgMatchArmMeta]()
        self.try_metas = List[CfgTryMeta]()
        self.with_metas = List[CfgWithMeta]()
        self.match_scrutinee_transfers = Set[ExprId]()
        self.comptime_shadow_exprs = Set[ExprId]()
        self.cur_active_assumptions = List[ParamExprId]()
        self.decl_to_value = Dict[DeclId, CfgValueId]()
        self.sym_to_values = Dict[UInt32, List[CfgValueId]]()
        self.decl_def_ops = Dict[DeclId, List[CfgOpId]]()
        self.op_by_expr = Dict[ExprId, CfgOpId]()
        self.block_op_index = List[UInt32]()

    def __init__(out self, *, copy: Self):
        self.fn_decl = copy.fn_decl
        self.file_id = copy.file_id
        self.ast_idx = copy.ast_idx
        self.span = copy.span
        self.is_lambda = copy.is_lambda
        self.lambda_expr = copy.lambda_expr
        self.entry = copy.entry
        self.return_type = copy.return_type
        self.error_type = copy.error_type
        self.fn_raises = copy.fn_raises
        self.has_named_out = copy.has_named_out
        self.named_out_sym = copy.named_out_sym
        self.is_init = copy.is_init
        self.is_skipped = copy.is_skipped
        self.blocks = copy.blocks.copy()
        self.ops = copy.ops.copy()
        self.values = copy.values.copy()
        self.dom = copy.dom.copy()
        self.region_parent_region = copy.region_parent_region.copy()
        self.region_parent_op = copy.region_parent_op.copy()
        self.ctrl_header_ops = copy.ctrl_header_ops.copy()
        self.match_arm_metas = copy.match_arm_metas.copy()
        self.try_metas = copy.try_metas.copy()
        self.with_metas = copy.with_metas.copy()
        self.match_scrutinee_transfers = copy.match_scrutinee_transfers.copy()
        self.comptime_shadow_exprs = copy.comptime_shadow_exprs.copy()
        self.cur_active_assumptions = copy.cur_active_assumptions.copy()
        self.decl_to_value = copy.decl_to_value.copy()
        self.sym_to_values = copy.sym_to_values.copy()
        self.decl_def_ops = copy.decl_def_ops.copy()
        self.op_by_expr = copy.op_by_expr.copy()
        self.block_op_index = copy.block_op_index.copy()

    def alloc_value(mut self, var meta: CfgValueMeta) -> CfgValueId:
        var vid = CfgValueId(UInt32(len(self.values)))
        meta.id = vid
        if meta.decl_id.is_valid():
            self.decl_to_value[meta.decl_id] = vid
        if meta.name_sym != 0:
            ref slist = self.sym_to_values.setdefault(
                meta.name_sym, List[CfgValueId]()
            )
            slist.append(vid)
        self.values.append(meta^)
        return vid

    def alloc_region(
        mut self, parent_region: UInt32, parent_op: CfgOpId
    ) -> UInt32:
        var rid = UInt32(len(self.region_parent_region))
        self.region_parent_region.append(parent_region)
        self.region_parent_op.append(parent_op)
        if parent_op.is_valid():
            self.ctrl_header_ops.add(parent_op)
        return rid

    def is_ctrl_header_op(self, op: CfgOpId) -> Bool:
        return op.is_valid() and op in self.ctrl_header_ops

    def alloc_block(
        mut self, is_finally_clone: Bool = False, region_id: UInt32 = 0
    ) -> CfgBlockId:
        var bid = CfgBlockId(UInt32(len(self.blocks)))
        var bb = BasicBlock(bid, is_finally_clone, region_id)
        for ai in range(len(self.cur_active_assumptions)):
            bb.active_assumptions.append(self.cur_active_assumptions[ai])
        self.blocks.append(bb^)
        return bid

    def append_op(mut self, bb: CfgBlockId, var op: CfgOp) -> CfgOpId:
        var oid = CfgOpId(UInt32(len(self.ops)))
        op.id = oid
        op.block = bb
        var b_idx = UInt32(0)
        if bb.is_valid() and Int(bb.raw) < len(self.blocks):
            b_idx = UInt32(len(self.blocks[Int(bb.raw)].ops))
            self.blocks[Int(bb.raw)].ops.append(oid)
        self.block_op_index.append(b_idx)
        if op.expr_id.is_valid() and op.expr_id not in self.op_by_expr:
            self.op_by_expr[op.expr_id] = oid
        if op.target_decl.is_valid() and (
            op.kind == CfgOpKind.var_decl
            or op.kind == CfgOpKind.rebind
            or op.kind == CfgOpKind.assign
            or op.kind == CfgOpKind.closure_create
        ):
            ref dops = self.decl_def_ops.setdefault(
                op.target_decl, List[CfgOpId]()
            )
            dops.append(oid)
        self.ops.append(op^)
        return oid

    def _add_edge(mut self, src: CfgBlockId, dst: CfgBlockId):
        if (
            not src.is_valid()
            or not dst.is_valid()
            or Int(src.raw) >= len(self.blocks)
            or Int(dst.raw) >= len(self.blocks)
        ):
            return
        ref succs = self.blocks[Int(src.raw)].succs
        var found_s = False
        for i in range(len(succs)):
            if succs[i] == dst:
                found_s = True
                break
        if not found_s:
            succs.append(dst)
        ref preds = self.blocks[Int(dst.raw)].preds
        var found_p = False
        for i in range(len(preds)):
            if preds[i] == src:
                found_p = True
                break
        if not found_p:
            preds.append(src)

    def terminate(mut self, bb: CfgBlockId, var term: CfgTerminator):
        if not bb.is_valid() or Int(bb.raw) >= len(self.blocks):
            return
        if not self.blocks[Int(bb.raw)].is_open():
            return
        match term:
            case .fallthrough(dst):
                self._add_edge(bb, dst)
            case .cond_branch(_, t_bb, f_bb):
                self._add_edge(bb, t_bb)
                self._add_edge(bb, f_bb)
            case .switch_branch(_, targets):
                var t_copy = targets.copy()
                for i in range(len(t_copy)):
                    self._add_edge(bb, t_copy[i])
            case .raise_exc(_, catch_bb, _):
                if catch_bb.is_valid():
                    self._add_edge(bb, catch_bb)
            case _:
                pass
        self.blocks[Int(bb.raw)].term = term^


def compute_reachability_and_domtree(mut cfg: SemanticCFG):
    """Iterative DFS RPO + Cooper-Harvey-Kennedy dominator tree computation."""
    var n = len(cfg.blocks)
    cfg.dom = DomTree()
    if n == 0 or not cfg.entry.is_valid() or Int(cfg.entry.raw) >= n:
        return
    for i in range(n):
        cfg.blocks[i].is_reachable = False
        cfg.dom.rpo_index.append(-1)
        cfg.dom.idom.append(CfgBlockId.INVALID)

    # Iterative post-order DFS from `cfg.entry`
    var visited = List[Bool](capacity=n)
    for _ in range(n):
        visited.append(False)
    var post = List[CfgBlockId](capacity=n)
    var stack = List[Tuple[CfgBlockId, Int]]()
    visited[Int(cfg.entry.raw)] = True
    cfg.blocks[Int(cfg.entry.raw)].is_reachable = True
    stack.append((cfg.entry, 0))
    while len(stack) > 0:
        var top_idx = len(stack) - 1
        var cur = stack[top_idx][0]
        var next_child = stack[top_idx][1]
        var num_succs = len(cfg.blocks[Int(cur.raw)].succs)
        if next_child < num_succs:
            stack[top_idx] = (cur, next_child + 1)
            var succ = cfg.blocks[Int(cur.raw)].succs[next_child]
            if (
                succ.is_valid()
                and Int(succ.raw) < n
                and not visited[Int(succ.raw)]
            ):
                visited[Int(succ.raw)] = True
                cfg.blocks[Int(succ.raw)].is_reachable = True
                stack.append((succ, 0))
        else:
            _ = stack.pop()
            post.append(cur)

    # Reverse post-order
    var rpo_len = len(post)
    cfg.dom.rpo_order = List[CfgBlockId](capacity=rpo_len)
    for i in range(rpo_len - 1, -1, -1):
        var bb = post[i]
        cfg.dom.rpo_index[Int(bb.raw)] = len(cfg.dom.rpo_order)
        cfg.dom.rpo_order.append(bb)

    # Cooper-Harvey-Kennedy iterative fixpoint
    cfg.dom.idom[Int(cfg.entry.raw)] = cfg.entry
    var changed = True
    var iters = 0
    while changed and iters < n + 4:
        changed = False
        iters += 1
        for ri in range(1, len(cfg.dom.rpo_order)):
            var b = cfg.dom.rpo_order[ri]
            var new_idom = CfgBlockId.INVALID
            ref preds = cfg.blocks[Int(b.raw)].preds
            for pi in range(len(preds)):
                var p = preds[pi]
                if not p.is_valid() or Int(p.raw) >= n:
                    continue
                if not cfg.dom.idom[Int(p.raw)].is_valid():
                    continue
                if not new_idom.is_valid():
                    new_idom = p
                else:
                    new_idom = cfg.dom.find_common_dom_block(p, new_idom)
            if new_idom.is_valid() and cfg.dom.idom[Int(b.raw)] != new_idom:
                cfg.dom.idom[Int(b.raw)] = new_idom
                changed = True


# ============================================================================
# LowerSemanticCF Helpers
# ============================================================================


@fieldwise_init
struct _LoopFrame(Copyable, Movable):
    var continue_bb: CfgBlockId
    var break_bb: CfgBlockId
    var has_break: Bool
    var finally_depth_at_entry: Int


@fieldwise_init
struct _TryFrame(Copyable, Movable):
    var catches: Bool
    var catch_bb: CfgBlockId
    var finally_depth_at_entry: Int
    var handler_bbs: List[CfgBlockId]
    var handler_is_typed: List[Bool]
    var handler_matched_types: List[List[TypeId]]
    var has_unhandled: Bool


@fieldwise_init
struct _FinallyFrame(Copyable, Movable):
    var stmts: List[StmtId]
    var try_depth_at_entry: Int
    var lowered_once: Bool
    var with_exit_stmt: StmtId
    var with_exit_span: FileSpan


def _expr_is_const_bool(
    ast: FileAstArena, expr_id: ExprId, depth: Int = 0
) -> Optional[Bool]:
    if depth > 16 or not expr_id.is_valid():
        return None
    var u = ast.unwrap_parens(expr_id)
    if not u.is_valid():
        return None
    match ast.get_expr(u).kind:
        case .bool_lit(b):
            return b
        case .unary_op(uop, inner):
            if uop == AstUnaryOp.bool_not:
                if case .some(bv) = _expr_is_const_bool(ast, inner, depth + 1):
                    return not bv
        case .binary_op(bop, lhs, rhs):
            if bop == AstBinaryOp.bool_and:
                var lb = _expr_is_const_bool(ast, lhs, depth + 1)
                if lb == Optional[Bool](False):
                    return False
                if lb == Optional[Bool](True):
                    return _expr_is_const_bool(ast, rhs, depth + 1)
            elif bop == AstBinaryOp.bool_or:
                var lb = _expr_is_const_bool(ast, lhs, depth + 1)
                if lb == Optional[Bool](True):
                    return True
                if lb == Optional[Bool](False):
                    return _expr_is_const_bool(ast, rhs, depth + 1)
        case _:
            pass
    return None


def _arm_is_const_true(ast: FileAstArena, arm: AstIfArm) -> Bool:
    var cv = ast.view_cond_clauses(arm.clauses)
    return (
        len(cv) == 1
        and not cv[0].is_pattern
        and _expr_is_const_bool(ast, cv[0].expr) == Optional[Bool](True)
    )


def _is_abstract_trait_or_extern_stub(
    fn_decl: DeclId,
    ast: FileAstArena,
    decs_span: SliceSpan,
    body_span: SliceSpan,
    dm: DeclMaterializer,
) -> Bool:
    # Check `@extern` decorator
    var dv = ast.view_expr_ids(decs_span)
    for i in range(len(dv)):
        var du = ast.unwrap_parens(dv[i])
        if not du.is_valid():
            continue
        var dk = ast.get_expr(du).kind
        var dsym: UInt32 = 0
        if case .decl_ref(s, _) = dk:
            dsym = s
        elif case .call(ce, _) = dk:
            var cu = ast.unwrap_parens(ce)
            if cu.is_valid():
                if case .decl_ref(s2, _) = ast.get_expr(cu).kind:
                    dsym = s2
        if dsym != 0:
            var dn = dm.arenas.interner.resolve_ref(dsym)
            if dn == "extern" or dn == "__extern":
                return True

    # R16: trait method stub (`...`, `pass`, empty, or docstring-only inside `trait_decl`)
    var is_in_trait = False
    if dm.arenas.decls.is_valid_id(fn_decl):
        var pd = dm.arenas.decls.get_entry(fn_decl).parent_decl
        if dm.arenas.decls.is_valid_id(pd):
            if dm.arenas.decls.get_entry(pd).kind == DeclKind.trait_decl:
                is_in_trait = True
    var sv = ast.view_stmt_ids(body_span)
    if len(sv) == 0:
        return True
    if not is_in_trait:
        return False
    for i in range(len(sv)):
        match ast.get_stmt(sv[i]).kind:
            case .ellipsis_stmt() | .pass_stmt():
                pass
            case .expr_stmt(e):
                var eu = ast.unwrap_parens(
                    e
                ) if e.is_valid() else ExprId.INVALID
                if eu.is_valid():
                    if case .string_lit(_, _) = ast.get_expr(eu).kind:
                        continue
                return False
            case _:
                return False
    return True


def _is_diverging_call_expr(
    file_id: FileId,
    fn_decl: DeclId,
    ast: FileAstArena,
    e: ExprId,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> Bool:
    if not e.is_valid():
        return False
    var u = ast.unwrap_parens(e)
    if not u.is_valid():
        return False
    var resolved_call_bound = False
    if file_id.is_valid():
        var key = p3_expr_key(file_id, u)
        if case .some(ci) = phase3.typed_info.call_info.find(key):
            if ci.is_diverging:
                return True
            if ci.callee_decl.is_valid():
                var cd = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, ci.callee_decl
                )
                if not dm.arenas.decls.is_valid_id(
                    cd
                ) or not dm.is_std_package_decl(cd):
                    return False
                resolved_call_bound = True
        if case .some(cv) = phase3.typed_info.expr_cvalues.find(key):
            if is_never_type_id(cv.type_id, dm):
                return True
    match ast.get_expr(u).kind:
        case .call(callee, _):
            var cu = ast.unwrap_parens(callee)
            if cu.is_valid():
                var ck = ast.get_expr(cu).kind
                if case .decl_ref(sym, _) = ck:
                    if file_id.is_valid():
                        if case .some(rd_raw) = (
                            phase3.typed_info.expr_ref_decls.find(
                                p3_expr_key(file_id, cu)
                            )
                        ):
                            var rd = unwrap_import_decl_cached(
                                dm.arenas.decls,
                                dm.import_resolved_target,
                                rd_raw,
                            )
                            if not dm.arenas.decls.is_valid_id(
                                rd
                            ) or not dm.is_std_package_decl(rd):
                                return False
                            var rnm = dm.arenas.interner.resolve_ref(
                                dm.arenas.decls.get_entry(rd).name_sym
                            )
                            if (
                                rnm == "abort"
                                or rnm == "unreachable"
                                or rnm == "_abort"
                            ):
                                return True
                            return False
                    if not resolved_call_bound:
                        var fn_scope = ScopeId.INVALID
                        if dm.arenas.decls.is_valid_id(fn_decl):
                            if dm.arenas.decls.has_signature(fn_decl):
                                fn_scope = dm.arenas.decls.get_signature(
                                    fn_decl
                                ).members_scope
                            if not fn_scope.is_valid():
                                fn_scope = dm.arenas.decls.get_entry(
                                    fn_decl
                                ).scope
                        if fn_scope.is_valid():
                            var lhits = dm.arenas.scopes.lookup_lexical(
                                fn_scope, sym
                            )
                            if len(lhits) > 0:
                                for hi in range(len(lhits)):
                                    var hd = unwrap_import_decl_cached(
                                        dm.arenas.decls,
                                        dm.import_resolved_target,
                                        lhits[hi],
                                    )
                                    if dm.arenas.decls.is_valid_id(
                                        hd
                                    ) and dm.is_std_package_decl(hd):
                                        var hnm = (
                                            dm.arenas.interner.resolve_ref(
                                                dm.arenas.decls.get_entry(
                                                    hd
                                                ).name_sym
                                            )
                                        )
                                        if (
                                            hnm == "abort"
                                            or hnm == "unreachable"
                                            or hnm == "_abort"
                                        ):
                                            return True
                                return False
                        var no_std_loaded = dm.pg.disable_prebuilt_packages or (
                            len(dm.pg.auto_import_dirs) == 0
                            and len(dm.pg.mojoc_package_populated) == 0
                        )
                        if no_std_loaded:
                            var nm = dm.arenas.interner.resolve_ref(sym)
                            if (
                                nm == "abort"
                                or nm == "unreachable"
                                or nm == "_abort"
                            ):
                                return True
                elif case .subscript(sb, sargs) = ck:
                    var sbu = ast.unwrap_parens(sb)
                    if sbu.is_valid():
                        if case .decl_ref(bsym, _) = ast.get_expr(sbu).kind:
                            if (
                                dm.arenas.interner.resolve_ref(bsym)
                                == "__mlir_op"
                            ):
                                var sav = ast.view_call_args(sargs)
                                if len(sav) > 0:
                                    var a0u = ast.unwrap_parens(sav[0].value)
                                    if a0u.is_valid():
                                        if case .string_lit(
                                            sp, _
                                        ) = ast.get_expr(a0u).kind:
                                            var sv = ast.view_syms(sp)
                                            for pi in range(len(sv)):
                                                var ps = dm.arenas.interner.resolve_ref(
                                                    sv[pi]
                                                )
                                                if "unreachable" in ps:
                                                    return True
        case _:
            pass
    return False


def _effective_call_raises(
    call_info: ResolvedCallInfo,
    cfg_fn_decl: DeclId,
    dm: DeclMaterializer,
) -> Bool:
    """Determines whether a resolved call can genuinely raise at runtime (`MOCO-4470`).
    """
    if not is_effectively_raising_flags(
        call_info.is_raising, call_info.error_type, dm
    ):
        return False
    var err_t = call_info.error_type
    if not err_t.is_valid():
        return True
    if is_never_type_id(err_t, dm):
        return False
    var ct = dm.arenas.types.resolve_canonical(err_t)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return True
    match dm.arenas.types.get(ct).kind:
        case .never_type():
            return False
        case .param_index_type(_, _) | .type_projection(_, _, _):
            # Unsubstituted callee generic `raises E` (e.g. `apply[E](f) raises E`)
            return False
        case .param_decl_type(pd):
            # Only raising if `pd` is a param of the ENCLOSING function (not an unsubstituted callee param)
            if dm.arenas.decls.is_valid_id(pd):
                var par = dm.arenas.decls.get_entry(pd).parent_decl
                if par != cfg_fn_decl:
                    return False
            return True
        case _:
            return True


# ============================================================================
# LowerSemanticCF Builder + CF Parity Checks
# ============================================================================


struct LowerSemanticCF(Movable):
    """Lowers one `.mojo_source` function (and queues nested `def`s / `lambda`s separately)
    into `SemanticCFG`, preserving parametric assumptions, post-order `finally` cloning,
    and emitting M5a CF parity diagnostics.
    """

    var cfg: SemanticCFG
    var cur_bb: CfgBlockId
    var cur_region: UInt32
    var loop_stack: List[_LoopFrame]
    var try_stack: List[_TryFrame]
    var finally_stack: List[_FinallyFrame]
    var finally_clone_depth: Int
    var emit_cf_diags: Bool
    var nested_def_sids: List[Tuple[StmtId, CfgOpId]]
    var pending_lambdas: List[Tuple[ExprId, UInt32, ExprId]]
    var comptime_shadow_stack: List[Set[UInt32]]

    def __init__(
        out self,
        fn_decl: DeclId,
        file_id: FileId,
        ast_idx: UInt32,
        span: FileSpan,
        emit_cf_diags: Bool = True,
    ):
        self.cfg = SemanticCFG(fn_decl, file_id, ast_idx, span)
        self.cur_bb = CfgBlockId.INVALID
        self.cur_region = 0
        self.loop_stack = List[_LoopFrame]()
        self.try_stack = List[_TryFrame]()
        self.finally_stack = List[_FinallyFrame]()
        self.finally_clone_depth = 0
        self.emit_cf_diags = emit_cf_diags
        self.nested_def_sids = List[Tuple[StmtId, CfgOpId]]()
        self.pending_lambdas = List[Tuple[ExprId, UInt32, ExprId]]()
        self.comptime_shadow_stack = List[Set[UInt32]]()

    def _is_comptime_shadowed(self, sym: UInt32) -> Bool:
        var n = len(self.comptime_shadow_stack)
        if n == 0 or sym == 0:
            return False
        return sym in self.comptime_shadow_stack[n - 1]

    def _mark_comptime_shadow_refs_in_expr(
        mut self, root_e: ExprId, dm: DeclMaterializer
    ):
        var n = len(self.comptime_shadow_stack)
        if n == 0 or len(self.comptime_shadow_stack[n - 1]) == 0:
            return
        if not root_e.is_valid():
            return
        ref active = self.comptime_shadow_stack[n - 1]
        var ast_i = Int(self.cfg.ast_idx)
        var work: List[ExprId] = [root_e]
        var steps = 0
        while len(work) > 0 and steps < 256:
            steps += 1
            var cur = dm.files.asts[ast_i].unwrap_parens(work.pop())
            if not cur.is_valid():
                continue
            match dm.files.asts[ast_i].get_expr(cur).kind:
                case .decl_ref(sym, _):
                    if sym != 0 and sym in active:
                        self.cfg.comptime_shadow_exprs.add(cur)
                case .attr_ref(base, _, _):
                    work.append(base)
                case .subscript(base, asp):
                    work.append(base)
                    var av = dm.files.asts[ast_i].view_call_args(asp)
                    for i in range(len(av)):
                        work.append(av[i].value)
                case .call(callee, asp):
                    work.append(callee)
                    var av = dm.files.asts[ast_i].view_call_args(asp)
                    for i in range(len(av)):
                        work.append(av[i].value)
                case .binary_op(_, l, r):
                    work.append(l)
                    work.append(r)
                case .unary_op(_, inner):
                    work.append(inner)
                case .tuple_lit(sp) | .list_lit(sp):
                    var ev = dm.files.asts[ast_i].view_expr_ids(sp)
                    for i in range(len(ev)):
                        work.append(ev[i])
                case .if_else(c, t, f):
                    work.append(c)
                    work.append(t)
                    work.append(f)
                case _:
                    pass

    def _alloc_block(mut self, is_finally_clone: Bool = False) -> CfgBlockId:
        return self.cfg.alloc_block(is_finally_clone, self.cur_region)

    def _emit_ctrl_header_op(mut self, sid: StmtId, span: FileSpan) -> CfgOpId:
        """Emits a region-header anchor op in `self.cur_bb` (enclosing region)
        representing a structured control-flow construct (`CheckLifetimes.cpp:1696-1717`).
        """
        if not self.cur_bb.is_valid():
            return CfgOpId.INVALID
        var op_id = self.cfg.append_op(
            self.cur_bb,
            CfgOp(
                CfgOpId.INVALID,
                self.cur_bb,
                CfgOpKind.noop,
                sid,
                ExprId.INVALID,
                DeclId.INVALID,
                ExprId.INVALID,
                ExprId.INVALID,
                TypeId.INVALID,
                OriginId.INVALID,
                False,
                False,
                self._in_catching_try(),
                span,
            ),
        )
        self.cfg.ctrl_header_ops.add(op_id)
        return op_id

    def _in_catching_try(self) -> Bool:
        """R11: True ONLY if an active enclosing `try` has `>= 1` `except` clause.
        """
        for i in range(len(self.try_stack) - 1, -1, -1):
            if self.try_stack[i].catches:
                return True
        return False

    def _active_catch_bb(self) -> CfgBlockId:
        for i in range(len(self.try_stack) - 1, -1, -1):
            if self.try_stack[i].catches:
                return self.try_stack[i].catch_bb
        return CfgBlockId.INVALID

    def _active_catch_finally_depth(self) -> Int:
        for i in range(len(self.try_stack) - 1, -1, -1):
            if self.try_stack[i].catches:
                return self.try_stack[i].finally_depth_at_entry
        return 0

    def _resolve_try_unwind_target(
        self,
        err_tid_raw: TypeId,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
    ) -> Tuple[CfgBlockId, Int]:
        """Resolves the exact unwind target block and enclosing `finally` target
        depth for a raising op or `raise` statement with error type `err_tid_raw`.
        Returns `(CfgBlockId.INVALID, 0)` when escaping past all `try` frames.
        """
        var err_tid = TypeId.INVALID
        if err_tid_raw.is_valid():
            var en = normalize_default_error_type_const(err_tid_raw, dm, sealed)
            if en.is_valid() and Int(en.raw) < Int(dm.arenas.types.count()):
                err_tid = dm.arenas.types.resolve_canonical(en)
        var has_concrete_err = (
            err_tid.is_valid()
            and Int(err_tid.raw) < Int(dm.arenas.types.count())
            and not dm.arenas.types.is_error_type(err_tid)
        )
        for ti in range(len(self.try_stack) - 1, -1, -1):
            ref tf = self.try_stack[ti]
            if not tf.catches:
                continue
            if (
                has_concrete_err
                and len(tf.handler_bbs) > 0
                and len(tf.handler_matched_types) == len(tf.handler_bbs)
                and len(tf.handler_is_typed) == len(tf.handler_bbs)
            ):
                var matched_bb = CfgBlockId.INVALID
                for xi in range(len(tf.handler_bbs)):
                    ref mlist = tf.handler_matched_types[xi]
                    var hit = False
                    for mi in range(len(mlist)):
                        var mn = normalize_default_error_type_const(
                            mlist[mi], dm, sealed
                        )
                        if not mn.is_valid() or Int(mn.raw) >= Int(
                            dm.arenas.types.count()
                        ):
                            continue
                        var mc = dm.arenas.types.resolve_canonical(mn)
                        if mc == err_tid or not _types_concretely_disagree(
                            dm, sealed, err_tid, mc, 0
                        ):
                            hit = True
                            break
                    if hit or not tf.handler_is_typed[xi]:
                        matched_bb = tf.handler_bbs[xi]
                        break
                if matched_bb.is_valid():
                    return (matched_bb, tf.finally_depth_at_entry)
                if tf.has_unhandled:
                    continue
            return (tf.catch_bb, tf.finally_depth_at_entry)
        return (CfgBlockId.INVALID, 0)

    def _emit_invoke_unwind_split(
        mut self,
        op_id: CfgOpId,
        err_tid_raw: TypeId,
        op_span: FileSpan,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        """Per-op `try` invoke split (M9 Wave 4): splits `self.cur_bb` right
        after a raising op inside `try` into normal continuation BB + exact
        typed unwind edge through any intervening cloned `finally`/`with` frames.
        """
        if (
            not self.cur_bb.is_valid()
            or len(self.try_stack) == 0
            or self.finally_clone_depth > 0
        ):
            return
        if op_id.is_valid() and Int(op_id.raw) < len(self.cfg.ops):
            self.cfg.ops[Int(op_id.raw)].has_unwind_edge = True
        var tgt = self._resolve_try_unwind_target(err_tid_raw, dm, sealed)
        var catch_bb = tgt[0]
        var fin_target = tgt[1]
        var normal_bb = self._alloc_block()
        var unwind_bb = self._alloc_block()
        self.cfg.terminate(
            self.cur_bb,
            CfgTerminator.cond_branch(ExprId.INVALID, normal_bb, unwind_bb),
        )
        self.cur_bb = unwind_bb
        self._emit_finally_clones_down_to(
            fin_target, dm, sealed, diag, phase3, phase4
        )
        if self.cur_bb.is_valid():
            if catch_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(catch_bb)
                )
            else:
                self.cfg.terminate(
                    self.cur_bb,
                    CfgTerminator.raise_exc(
                        ExprId.INVALID, CfgBlockId.INVALID, op_span
                    ),
                )
        self.cur_bb = normal_bb

    def _emit_finally_clones_down_to(
        mut self,
        target_depth: Int,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        """Post-order `finally` cloning along exit paths (`MAX_FINALLY_CLONE_DEPTH = 8`).

        Truncates BOTH `finally_stack` (preventing self-cloning on exits inside
        `finally`) and `try_stack` (preventing exiting `try`'s `except:` from
        falsely catching raises inside its own `finally:`).
        """
        if self.finally_clone_depth >= MAX_FINALLY_CLONE_DEPTH:
            return
        var start_idx = len(self.finally_stack) - 1
        if start_idx < target_depth:
            return
        self.finally_clone_depth += 1
        var saved_fin = List[_FinallyFrame]()
        var saved_try = List[_TryFrame]()
        var cur_fi = start_idx
        while cur_fi >= target_depth:
            if not self.cur_bb.is_valid():
                break
            while len(self.finally_stack) > cur_fi:
                saved_fin.append(self.finally_stack.pop())
            var was_lowered = saved_fin[len(saved_fin) - 1].lowered_once
            saved_fin[len(saved_fin) - 1].lowered_once = True
            var frame = saved_fin[len(saved_fin) - 1].copy()
            var td = frame.try_depth_at_entry
            while len(self.try_stack) > td:
                saved_try.append(self.try_stack.pop())
            var f_bb = self._alloc_block(is_finally_clone=True)
            self.cfg.terminate(self.cur_bb, CfgTerminator.fallthrough(f_bb))
            self.cur_bb = f_bb
            var prev_emit = self.emit_cf_diags
            if was_lowered:
                self.emit_cf_diags = False
            if frame.with_exit_stmt.is_valid():
                self._emit_with_exit_ops(
                    frame.with_exit_stmt, frame.with_exit_span, dm, phase3
                )
            else:
                self._lower_stmt_list(
                    frame.stmts, dm, sealed, diag, phase3, phase4
                )
            self.emit_cf_diags = prev_emit
            cur_fi -= 1
        while len(saved_try) > 0:
            self.try_stack.append(saved_try.pop())
        while len(saved_fin) > 0:
            self.finally_stack.append(saved_fin.pop())
        self.finally_clone_depth -= 1

    def _emit_with_exit_ops(
        mut self,
        with_sid: StmtId,
        with_span: FileSpan,
        dm: DeclMaterializer,
        phase3: Phase3Summary,
    ):
        """Emits synthetic `CfgOpKind.call` ops in LIFO order for lvalue `with`
        context managers whose `__exit__` takes `var self` or `deinit self`, so
        Phase 5 consumes linear/non-`Copyable` managers cleanly on normal and
        early-exit paths.
        """
        if not self.cur_bb.is_valid() or not self.cfg.file_id.is_valid():
            return
        if case .some(rwi) = phase3.typed_info.resolved_with_info.find(
            p3_stmt_key(self.cfg.file_id, with_sid)
        ):
            for wi in range(len(rwi.items) - 1, -1, -1):
                ref it = rwi.items[wi]
                if not it.has_exit or not it.context_is_lvalue:
                    continue
                if not it.context_expr.is_valid():
                    continue
                var exit_consumes = (
                    it.exit_self_conv == ArgConvention.owned_var
                    or it.exit_self_conv == ArgConvention.deinit_arg
                    or it.exit_err_self_conv == ArgConvention.owned_var
                    or it.exit_err_self_conv == ArgConvention.deinit_arg
                )
                if not exit_consumes:
                    continue
                var cal_d = (
                    it.exit_decl if it.exit_decl.is_valid() else it.exit_err_decl
                )
                _ = self.cfg.append_op(
                    self.cur_bb,
                    CfgOp(
                        CfgOpId.INVALID,
                        self.cur_bb,
                        CfgOpKind.call,
                        with_sid,
                        ExprId.INVALID,
                        cal_d,
                        it.context_expr,
                        ExprId.INVALID,
                        TypeId.INVALID,
                        OriginId.INVALID,
                        False,
                        False,
                        self._in_catching_try(),
                        with_span,
                    ),
                )

    def _lower_expr_ops(
        mut self,
        root_e: ExprId,
        stmt_id: StmtId,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        """Lowers calls, assignments, transfers, and closures inside an expression into CFG ops.
        """
        if not root_e.is_valid() or not self.cur_bb.is_valid():
            return
        var ast_i = Int(self.cfg.ast_idx)
        var u = dm.files.asts[ast_i].unwrap_parens(root_e)
        if not u.is_valid():
            return
        var enode = dm.files.asts[ast_i].get_expr(u)
        if case .decl_ref(dsym, _) = enode.kind:
            if self._is_comptime_shadowed(dsym):
                self.cfg.comptime_shadow_exprs.add(u)
        match enode.kind:
            case .lambda_expr(sig_idx, body_e):
                self.pending_lambdas.append((u, sig_idx, body_e))
                _ = self.cfg.append_op(
                    self.cur_bb,
                    CfgOp(
                        CfgOpId.INVALID,
                        self.cur_bb,
                        CfgOpKind.closure_create,
                        stmt_id,
                        u,
                        DeclId.INVALID,
                        ExprId.INVALID,
                        ExprId.INVALID,
                        TypeId.INVALID,
                        OriginId.INVALID,
                        False,
                        False,
                        self._in_catching_try(),
                        enode.span,
                    ),
                )
                return
            case .magic_call(mk, _):
                # Unevaluated magic calls (`type_of`, `origin_of`, `conforms_to`) do not run at runtime
                if (
                    mk == AstMagicKind.magic_type_of
                    or mk == AstMagicKind.magic_origin_of
                    or mk == AstMagicKind.magic_conforms_to
                ):
                    return
            case .call(callee, args_span):
                # Skip unevaluated `origin_of(...)` / `type_of(...)` calls
                var cu = dm.files.asts[ast_i].unwrap_parens(callee)
                if cu.is_valid():
                    var ck = dm.files.asts[ast_i].get_expr(cu).kind
                    if case .decl_ref(csym, _) = ck:
                        var cnm = dm.arenas.interner.resolve_ref(csym)
                        var cfg_sc = ScopeId.INVALID
                        if dm.arenas.decls.is_valid_id(self.cfg.fn_decl):
                            if dm.arenas.decls.has_signature(self.cfg.fn_decl):
                                cfg_sc = dm.arenas.decls.get_signature(
                                    self.cfg.fn_decl
                                ).members_scope
                            if not cfg_sc.is_valid():
                                cfg_sc = dm.arenas.decls.get_entry(
                                    self.cfg.fn_decl
                                ).scope
                        if (
                            cnm == "origin_of"
                            or cnm == "__origin_of"
                            or is_builtin_type_of_callee(
                                dm.arenas,
                                dm.pg,
                                dm.import_resolved_target,
                                cfg_sc,
                                csym,
                            )
                            or cnm == "conforms_to"
                        ):
                            return
                var av = dm.files.asts[ast_i].view_call_args(args_span)
                var a_es = List[ExprId](capacity=len(av))
                for i in range(len(av)):
                    a_es.append(av[i].value)
                var lowered_callee = False
                if cu.is_valid():
                    if case .subscript(sub_base, _) = (
                        dm.files.asts[ast_i].get_expr(cu).kind
                    ):
                        # Generic call parameter lists `f[T, ImmOrigin(origin_of(self))](...)`
                        # are comptime-only (not runtime `__getitem__` calls); lower only `sub_base`.
                        if not (
                            self.cfg.file_id.is_valid()
                            and p3_expr_key(self.cfg.file_id, cu)
                            in phase3.typed_info.call_info
                        ):
                            self._lower_expr_ops(
                                sub_base,
                                stmt_id,
                                dm,
                                sealed,
                                diag,
                                phase3,
                                phase4,
                            )
                            lowered_callee = True
                if not lowered_callee:
                    self._lower_expr_ops(
                        callee, stmt_id, dm, sealed, diag, phase3, phase4
                    )
                for i in range(len(a_es)):
                    self._lower_expr_ops(
                        a_es[i], stmt_id, dm, sealed, diag, phase3, phase4
                    )
                    if not self.cur_bb.is_valid():
                        return
                var c_raises = False
                var c_err_tid = TypeId.INVALID
                var c_div = _is_diverging_call_expr(
                    self.cfg.file_id,
                    self.cfg.fn_decl,
                    dm.files.asts[ast_i],
                    u,
                    dm,
                    phase3,
                )
                var c_decl = DeclId.INVALID
                var c_tid = TypeId.INVALID
                var c_oid = OriginId.INVALID
                if self.cfg.file_id.is_valid():
                    var key = p3_expr_key(self.cfg.file_id, u)
                    if case .some(ci) = phase3.typed_info.call_info.find(key):
                        c_decl = ci.callee_decl
                        c_tid = ci.result_type
                        c_oid = ci.result_origin
                        c_err_tid = ci.error_type
                        c_raises = _effective_call_raises(
                            ci, self.cfg.fn_decl, dm
                        )
                        if ci.is_diverging:
                            c_div = True
                var in_catch = self._in_catching_try()
                var cop_id = self.cfg.append_op(
                    self.cur_bb,
                    CfgOp(
                        CfgOpId.INVALID,
                        self.cur_bb,
                        CfgOpKind.call,
                        stmt_id,
                        u,
                        c_decl,
                        callee,
                        ExprId.INVALID,
                        c_tid,
                        c_oid,
                        c_raises,
                        c_div,
                        in_catch,
                        enode.span,
                    ),
                )
                if c_div:
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.unreachable(enode.span)
                    )
                    self.cur_bb = CfgBlockId.INVALID
                elif c_raises:
                    self._emit_invoke_unwind_split(
                        cop_id,
                        c_err_tid,
                        enode.span,
                        dm,
                        sealed,
                        diag,
                        phase3,
                        phase4,
                    )
                return
            case .binary_op(bop, lhs, rhs):
                var is_assign = (
                    bop == AstBinaryOp.assign
                    or bop == AstBinaryOp.walrus
                    or bop == AstBinaryOp.aug_add
                    or bop == AstBinaryOp.aug_sub
                    or bop == AstBinaryOp.aug_mul
                    or bop == AstBinaryOp.aug_true_div
                    or bop == AstBinaryOp.aug_floor_div
                    or bop == AstBinaryOp.aug_mod
                    or bop == AstBinaryOp.aug_pow
                    or bop == AstBinaryOp.aug_matmul
                    or bop == AstBinaryOp.aug_bit_and
                    or bop == AstBinaryOp.aug_bit_or
                    or bop == AstBinaryOp.aug_bit_xor
                    or bop == AstBinaryOp.aug_lshift
                    or bop == AstBinaryOp.aug_rshift
                )
                if is_assign:
                    self._lower_expr_ops(
                        rhs, stmt_id, dm, sealed, diag, phase3, phase4
                    )
                    if not self.cur_bb.is_valid():
                        return
                    # Lower sub-expressions inside `lhs` (e.g. subscript index or receiver call)
                    var lu = dm.files.asts[ast_i].unwrap_parens(lhs)
                    if lu.is_valid():
                        var lk = dm.files.asts[ast_i].get_expr(lu).kind
                        match lk:
                            case .subscript(sb, sargs):
                                var sav = dm.files.asts[ast_i].view_call_args(
                                    sargs
                                )
                                var sa_es = List[ExprId](capacity=len(sav))
                                for i in range(len(sav)):
                                    sa_es.append(sav[i].value)
                                self._lower_expr_ops(
                                    sb,
                                    stmt_id,
                                    dm,
                                    sealed,
                                    diag,
                                    phase3,
                                    phase4,
                                )
                                for i in range(len(sa_es)):
                                    self._lower_expr_ops(
                                        sa_es[i],
                                        stmt_id,
                                        dm,
                                        sealed,
                                        diag,
                                        phase3,
                                        phase4,
                                    )
                            case .attr_ref(ab, _, _):
                                self._lower_expr_ops(
                                    ab,
                                    stmt_id,
                                    dm,
                                    sealed,
                                    diag,
                                    phase3,
                                    phase4,
                                )
                            case _:
                                pass
                    if not self.cur_bb.is_valid():
                        return
                    var a_raises = False
                    var a_err_tid = TypeId.INVALID
                    var a_tid = TypeId.INVALID
                    var a_oid = OriginId.INVALID
                    var a_decl = DeclId.INVALID
                    if self.cfg.file_id.is_valid():
                        if case .some(ci) = phase3.typed_info.call_info.find(
                            p3_expr_key(self.cfg.file_id, u)
                        ):
                            a_err_tid = ci.error_type
                            a_raises = _effective_call_raises(
                                ci, self.cfg.fn_decl, dm
                            )
                        if lu.is_valid():
                            var lkey = p3_expr_key(self.cfg.file_id, lu)
                            if case .some(lcv) = (
                                phase3.typed_info.expr_cvalues.find(lkey)
                            ):
                                a_tid = lcv.type_id
                                a_oid = lcv.origin
                            if case .some(ld) = (
                                phase3.typed_info.expr_ref_decls.find(lkey)
                            ):
                                a_decl = ld
                    var aop_id = self.cfg.append_op(
                        self.cur_bb,
                        CfgOp(
                            CfgOpId.INVALID,
                            self.cur_bb,
                            CfgOpKind.assign,
                            stmt_id,
                            u,
                            a_decl,
                            lhs,
                            rhs,
                            a_tid,
                            a_oid,
                            a_raises,
                            False,
                            self._in_catching_try(),
                            enode.span,
                        ),
                    )
                    if a_raises:
                        self._emit_invoke_unwind_split(
                            aop_id,
                            a_err_tid,
                            enode.span,
                            dm,
                            sealed,
                            diag,
                            phase3,
                            phase4,
                        )
                    return
                # Iteratively flatten left-leaning non-assign binary_op chains
                # so long flat expressions (`1 + 1 + ... + 1`) lower in O(1) stack depth.
                var bchain_cfg = List[Tuple[ExprId, ExprId, ExprId, FileSpan]]()
                var cur_u_cfg = u
                var cur_l_cfg = lhs
                var cur_r_cfg = rhs
                var cur_sp_cfg = enode.span
                while True:
                    bchain_cfg.append(
                        (cur_u_cfg, cur_l_cfg, cur_r_cfg, cur_sp_cfg)
                    )
                    var lu_cfg = dm.files.asts[ast_i].unwrap_parens(cur_l_cfg)
                    if not lu_cfg.is_valid():
                        break
                    var lnode_cfg = dm.files.asts[ast_i].get_expr(lu_cfg)
                    if case .binary_op(nbop_c, nl_c, nr_c) = lnode_cfg.kind:
                        var n_is_assign = (
                            nbop_c == AstBinaryOp.assign
                            or nbop_c == AstBinaryOp.walrus
                            or nbop_c == AstBinaryOp.aug_add
                            or nbop_c == AstBinaryOp.aug_sub
                            or nbop_c == AstBinaryOp.aug_mul
                            or nbop_c == AstBinaryOp.aug_true_div
                            or nbop_c == AstBinaryOp.aug_floor_div
                            or nbop_c == AstBinaryOp.aug_mod
                            or nbop_c == AstBinaryOp.aug_pow
                            or nbop_c == AstBinaryOp.aug_matmul
                            or nbop_c == AstBinaryOp.aug_bit_and
                            or nbop_c == AstBinaryOp.aug_bit_or
                            or nbop_c == AstBinaryOp.aug_bit_xor
                            or nbop_c == AstBinaryOp.aug_lshift
                            or nbop_c == AstBinaryOp.aug_rshift
                        )
                        if not n_is_assign:
                            cur_u_cfg = lu_cfg
                            cur_l_cfg = nl_c
                            cur_r_cfg = nr_c
                            cur_sp_cfg = lnode_cfg.span
                            continue
                    break
                self._lower_expr_ops(
                    bchain_cfg[len(bchain_cfg) - 1][1],
                    stmt_id,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                for bci in range(len(bchain_cfg) - 1, -1, -1):
                    if not self.cur_bb.is_valid():
                        return
                    var step_u_c = bchain_cfg[bci][0]
                    var step_l_c = bchain_cfg[bci][1]
                    var step_r_c = bchain_cfg[bci][2]
                    var step_sp_c = bchain_cfg[bci][3]
                    self._lower_expr_ops(
                        step_r_c, stmt_id, dm, sealed, diag, phase3, phase4
                    )
                    if self.cur_bb.is_valid() and self.cfg.file_id.is_valid():
                        if case .some(ci) = phase3.typed_info.call_info.find(
                            p3_expr_key(self.cfg.file_id, step_u_c)
                        ):
                            var b_raises = _effective_call_raises(
                                ci, self.cfg.fn_decl, dm
                            )
                            var bop_id = self.cfg.append_op(
                                self.cur_bb,
                                CfgOp(
                                    CfgOpId.INVALID,
                                    self.cur_bb,
                                    CfgOpKind.call,
                                    stmt_id,
                                    step_u_c,
                                    ci.callee_decl,
                                    step_l_c,
                                    step_r_c,
                                    ci.result_type,
                                    ci.result_origin,
                                    b_raises,
                                    ci.is_diverging,
                                    self._in_catching_try(),
                                    step_sp_c,
                                ),
                            )
                            if ci.is_diverging:
                                self.cfg.terminate(
                                    self.cur_bb,
                                    CfgTerminator.unreachable(step_sp_c),
                                )
                                self.cur_bb = CfgBlockId.INVALID
                            elif b_raises:
                                self._emit_invoke_unwind_split(
                                    bop_id,
                                    ci.error_type,
                                    step_sp_c,
                                    dm,
                                    sealed,
                                    diag,
                                    phase3,
                                    phase4,
                                )
                return
            case .unary_op(uop, operand):
                if uop == AstUnaryOp.comptime_expr:
                    # Comptime subexpression evaluated in Phase 4, not a runtime raising op
                    return
                self._lower_expr_ops(
                    operand, stmt_id, dm, sealed, diag, phase3, phase4
                )
                if uop == AstUnaryOp.transfer_caret and self.cur_bb.is_valid():
                    var t_tid = TypeId.INVALID
                    var t_oid = OriginId.INVALID
                    var t_decl = DeclId.INVALID
                    var op_u = dm.files.asts[ast_i].unwrap_parens(operand)
                    if self.cfg.file_id.is_valid() and op_u.is_valid():
                        var tkey = p3_expr_key(self.cfg.file_id, op_u)
                        if case .some(tcv) = (
                            phase3.typed_info.expr_cvalues.find(tkey)
                        ):
                            t_tid = tcv.type_id
                            t_oid = tcv.origin
                        if case .some(td) = (
                            phase3.typed_info.expr_ref_decls.find(tkey)
                        ):
                            t_decl = td
                    _ = self.cfg.append_op(
                        self.cur_bb,
                        CfgOp(
                            CfgOpId.INVALID,
                            self.cur_bb,
                            CfgOpKind.transfer,
                            stmt_id,
                            u,
                            t_decl,
                            operand,
                            ExprId.INVALID,
                            t_tid,
                            t_oid,
                            False,
                            False,
                            self._in_catching_try(),
                            enode.span,
                        ),
                    )
                elif self.cur_bb.is_valid() and self.cfg.file_id.is_valid():
                    if case .some(ci) = phase3.typed_info.call_info.find(
                        p3_expr_key(self.cfg.file_id, u)
                    ):
                        var u_raises = _effective_call_raises(
                            ci, self.cfg.fn_decl, dm
                        )
                        var uop_id = self.cfg.append_op(
                            self.cur_bb,
                            CfgOp(
                                CfgOpId.INVALID,
                                self.cur_bb,
                                CfgOpKind.call,
                                stmt_id,
                                u,
                                ci.callee_decl,
                                operand,
                                ExprId.INVALID,
                                ci.result_type,
                                ci.result_origin,
                                u_raises,
                                ci.is_diverging,
                                self._in_catching_try(),
                                enode.span,
                            ),
                        )
                        if ci.is_diverging:
                            self.cfg.terminate(
                                self.cur_bb,
                                CfgTerminator.unreachable(enode.span),
                            )
                            self.cur_bb = CfgBlockId.INVALID
                        elif u_raises:
                            self._emit_invoke_unwind_split(
                                uop_id,
                                ci.error_type,
                                enode.span,
                                dm,
                                sealed,
                                diag,
                                phase3,
                                phase4,
                            )
                return
            case .attr_ref(base, _, _):
                self._lower_expr_ops(
                    base, stmt_id, dm, sealed, diag, phase3, phase4
                )
                return
            case .subscript(base, args_span):
                var av = dm.files.asts[ast_i].view_call_args(args_span)
                var a_es = List[ExprId](capacity=len(av))
                for i in range(len(av)):
                    a_es.append(av[i].value)
                self._lower_expr_ops(
                    base, stmt_id, dm, sealed, diag, phase3, phase4
                )
                for i in range(len(a_es)):
                    self._lower_expr_ops(
                        a_es[i], stmt_id, dm, sealed, diag, phase3, phase4
                    )
                if self.cur_bb.is_valid() and self.cfg.file_id.is_valid():
                    if case .some(ci) = phase3.typed_info.call_info.find(
                        p3_expr_key(self.cfg.file_id, u)
                    ):
                        var s_raises = _effective_call_raises(
                            ci, self.cfg.fn_decl, dm
                        )
                        var sop_id = self.cfg.append_op(
                            self.cur_bb,
                            CfgOp(
                                CfgOpId.INVALID,
                                self.cur_bb,
                                CfgOpKind.call,
                                stmt_id,
                                u,
                                ci.callee_decl,
                                base,
                                ExprId.INVALID,
                                ci.result_type,
                                ci.result_origin,
                                s_raises,
                                ci.is_diverging,
                                self._in_catching_try(),
                                enode.span,
                            ),
                        )
                        if ci.is_diverging:
                            self.cfg.terminate(
                                self.cur_bb,
                                CfgTerminator.unreachable(enode.span),
                            )
                            self.cur_bb = CfgBlockId.INVALID
                        elif s_raises:
                            self._emit_invoke_unwind_split(
                                sop_id,
                                ci.error_type,
                                enode.span,
                                dm,
                                sealed,
                                diag,
                                phase3,
                                phase4,
                            )
                return
            case .if_else(then_e, cond_e, else_e):
                self._lower_expr_ops(
                    cond_e, stmt_id, dm, sealed, diag, phase3, phase4
                )
                if not self.cur_bb.is_valid():
                    return
                var saved_r = self.cur_region
                var ctrl_op = self._emit_ctrl_header_op(stmt_id, enode.span)
                var t_r = self.cfg.alloc_region(saved_r, ctrl_op)
                var f_r = self.cfg.alloc_region(saved_r, ctrl_op)
                var t_bb = self.cfg.alloc_block(False, t_r)
                var f_bb = self.cfg.alloc_block(False, f_r)
                var m_bb = self.cfg.alloc_block(False, saved_r)
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.cond_branch(cond_e, t_bb, f_bb)
                )
                self.cur_region = t_r
                self.cur_bb = t_bb
                self._lower_expr_ops(
                    then_e, stmt_id, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(m_bb)
                    )
                self.cur_region = f_r
                self.cur_bb = f_bb
                self._lower_expr_ops(
                    else_e, stmt_id, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(m_bb)
                    )
                self.cur_region = saved_r
                self.cur_bb = (
                    m_bb if len(self.cfg.blocks[Int(m_bb.raw)].preds)
                    > 0 else CfgBlockId.INVALID
                )
                return
            case .tuple_lit(espan) | .list_lit(espan):
                var ev = dm.files.asts[ast_i].view_expr_ids(espan)
                var es = List[ExprId](capacity=len(ev))
                for i in range(len(ev)):
                    es.append(ev[i])
                for i in range(len(es)):
                    self._lower_expr_ops(
                        es[i], stmt_id, dm, sealed, diag, phase3, phase4
                    )
                return
            case .dict_lit(dspan):
                var dv = dm.files.asts[ast_i].view_dict_entries(dspan)
                var ks = List[ExprId](capacity=len(dv))
                var vs = List[ExprId](capacity=len(dv))
                for i in range(len(dv)):
                    ks.append(dv[i].key)
                    vs.append(dv[i].value)
                for i in range(len(ks)):
                    self._lower_expr_ops(
                        ks[i], stmt_id, dm, sealed, diag, phase3, phase4
                    )
                    self._lower_expr_ops(
                        vs[i], stmt_id, dm, sealed, diag, phase3, phase4
                    )
                return
            case .set_init_lit(dspan):
                var dv = dm.files.asts[ast_i].view_dict_entries(dspan)
                var vs = List[ExprId](capacity=len(dv))
                for i in range(len(dv)):
                    vs.append(dv[i].value)
                for i in range(len(vs)):
                    self._lower_expr_ops(
                        vs[i], stmt_id, dm, sealed, diag, phase3, phase4
                    )
                return
            case .slice_lit(a, b, c):
                self._lower_expr_ops(
                    a, stmt_id, dm, sealed, diag, phase3, phase4
                )
                self._lower_expr_ops(
                    b, stmt_id, dm, sealed, diag, phase3, phase4
                )
                self._lower_expr_ops(
                    c, stmt_id, dm, sealed, diag, phase3, phase4
                )
                return
            case _:
                return

    def _emit_pattern_bindings(
        mut self,
        pat_e: ExprId,
        scrut_e: ExprId,
        stmt_id: StmtId,
        dm: DeclMaterializer,
        phase3: Phase3Summary,
    ):
        """Emits `CfgOpKind.rebind` ops for pattern-bound variables (`if case`,
        `__guard case`, `match case`) so Phase 5 interior-origin tracking records
        the exact program point where each pattern ref is formed.
        """
        if not pat_e.is_valid() or not self.cur_bb.is_valid():
            return
        var ast_i = Int(self.cfg.ast_idx)
        var work: List[ExprId] = [pat_e]
        var steps = 0
        while len(work) > 0 and steps < 64:
            steps += 1
            var cur = dm.files.asts[ast_i].unwrap_parens(work.pop())
            if not cur.is_valid():
                continue
            var node = dm.files.asts[ast_i].get_expr(cur)
            match node.kind:
                case .decl_ref(sym, _):
                    if sym != 0 and len(self.comptime_shadow_stack) > 0:
                        self.comptime_shadow_stack[
                            len(self.comptime_shadow_stack) - 1
                        ].discard(sym)
                    if sym != 0 and sym != StringInterner.SYM_WILDCARD:
                        var p_decl = DeclId.INVALID
                        var p_tid = TypeId.INVALID
                        var p_oid = OriginId.INVALID
                        if self.cfg.file_id.is_valid():
                            var pkey = p3_expr_key(self.cfg.file_id, cur)
                            p_decl = phase3.typed_info.expr_ref_decls.find(
                                pkey
                            ).or_else(DeclId.INVALID)
                            if case .some(cv) = (
                                phase3.typed_info.expr_cvalues.find(pkey)
                            ):
                                p_tid = cv.type_id
                                p_oid = cv.origin
                        _ = self.cfg.append_op(
                            self.cur_bb,
                            CfgOp(
                                CfgOpId.INVALID,
                                self.cur_bb,
                                CfgOpKind.rebind,
                                stmt_id,
                                cur,
                                p_decl,
                                cur,
                                scrut_e,
                                p_tid,
                                p_oid,
                                False,
                                False,
                                self._in_catching_try(),
                                node.span,
                            ),
                        )
                case .call(_, args_sp):
                    var av = dm.files.asts[ast_i].view_call_args(args_sp)
                    for i in range(len(av)):
                        work.append(av[i].value)
                case .tuple_lit(sp) | .list_lit(sp):
                    var ev = dm.files.asts[ast_i].view_expr_ids(sp)
                    for i in range(len(ev)):
                        work.append(ev[i])
                case .unary_op(_, inner):
                    work.append(inner)
                case .binary_op(bop, l, r):
                    if bop == AstBinaryOp.bit_or:
                        work.append(l)
                        work.append(r)
                case _:
                    pass

    def _lower_cond_clauses_chain(
        mut self,
        clauses_span: SliceSpan,
        stmt_id: StmtId,
        target_bb: CfgBlockId,
        target_r: UInt32,
        fail_bb: CfgBlockId,
        is_guard_stmt: Bool,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        """Lowers semicolon-separated condition clauses left-to-right as a
        short-circuit CFG chain so pattern bindings in clause `i` dominate
        clause `i + 1` and the target block (`09` §3.7, `T2-E15`)."""
        if not self.cur_bb.is_valid():
            return
        var ast_i = Int(self.cfg.ast_idx)
        var cv = dm.files.asts[ast_i].view_cond_clauses(clauses_span)
        var clauses = List[AstCondClause](capacity=len(cv))
        for i in range(len(cv)):
            clauses.append(cv[i])
        if len(clauses) == 0:
            self.cfg.terminate(
                self.cur_bb, CfgTerminator.fallthrough(target_bb)
            )
            self.cur_region = target_r
            self.cur_bb = target_bb
            return
        for ci in range(len(clauses)):
            if not self.cur_bb.is_valid():
                return
            var cl = clauses[ci]
            if cl.is_pattern and cl.expr.is_valid():
                var pu = dm.files.asts[ast_i].unwrap_parens(cl.expr)
                if pu.is_valid():
                    self.cfg.match_scrutinee_transfers.add(pu)
            self._lower_expr_ops(
                cl.expr, stmt_id, dm, sealed, diag, phase3, phase4
            )
            if not self.cur_bb.is_valid():
                return
            var is_last = ci == len(clauses) - 1
            var next_true_r = target_r
            var next_true_bb = target_bb if is_last else self.cfg.alloc_block(
                False, next_true_r
            )
            if fail_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb,
                    CfgTerminator.cond_branch(cl.expr, next_true_bb, fail_bb),
                )
            else:
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(next_true_bb)
                )
            self.cur_region = next_true_r
            self.cur_bb = next_true_bb
            if cl.is_pattern and cl.pattern.is_valid():
                self.cfg.match_arm_metas.append(
                    CfgMatchArmMeta(
                        self.cur_bb,
                        stmt_id,
                        cl.expr,
                        cl.pattern,
                        ExprId.INVALID,
                        is_guard_stmt,
                        not is_guard_stmt,
                    )
                )
                self._emit_pattern_bindings(
                    cl.pattern, cl.expr, stmt_id, dm, phase3
                )

    def _lower_stmt_list(
        mut self,
        stmts: List[StmtId],
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        var saved_assump_len = len(self.cfg.cur_active_assumptions)
        var next_shadow = (
            self.comptime_shadow_stack[
                len(self.comptime_shadow_stack) - 1
            ].copy() if len(self.comptime_shadow_stack)
            > 0 else Set[UInt32]()
        )
        self.comptime_shadow_stack.append(next_shadow^)
        for i in range(len(stmts)):
            if not self.cur_bb.is_valid():
                break
            self._lower_stmt(stmts[i], dm, sealed, diag, phase3, phase4)
        _ = self.comptime_shadow_stack.pop()
        self.cfg.cur_active_assumptions.shrink(saved_assump_len)

    def _lower_stmt_span(
        mut self,
        span: SliceSpan,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        var sv = dm.files.asts[Int(self.cfg.ast_idx)].view_stmt_ids(span)
        var stmts = List[StmtId](capacity=len(sv))
        for i in range(len(sv)):
            stmts.append(sv[i])
        self._lower_stmt_list(stmts, dm, sealed, diag, phase3, phase4)

    def _lower_stmt(
        mut self,
        sid: StmtId,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        if not sid.is_valid() or not self.cur_bb.is_valid():
            return
        var ast_i = Int(self.cfg.ast_idx)
        var snode = dm.files.asts[ast_i].get_stmt(sid)
        match snode.kind:
            case .comptime_decl(cd_idx):
                if len(self.comptime_shadow_stack) > 0:
                    var cd = dm.files.asts[ast_i].get_comptime_decl(cd_idx)
                    if cd.name_sym != 0:
                        self.comptime_shadow_stack[
                            len(self.comptime_shadow_stack) - 1
                        ].add(cd.name_sym)
                    elif cd.target_expr.is_valid():
                        var cwork: List[ExprId] = [cd.target_expr]
                        var csteps = 0
                        while len(cwork) > 0 and csteps < 32:
                            csteps += 1
                            var cu = dm.files.asts[ast_i].unwrap_parens(
                                cwork.pop()
                            )
                            if not cu.is_valid():
                                continue
                            match dm.files.asts[ast_i].get_expr(cu).kind:
                                case .decl_ref(cs, _):
                                    if (
                                        cs != 0
                                        and cs != StringInterner.SYM_WILDCARD
                                    ):
                                        self.comptime_shadow_stack[
                                            len(self.comptime_shadow_stack) - 1
                                        ].add(cs)
                                case .tuple_lit(csp) | .list_lit(csp):
                                    var cev = dm.files.asts[
                                        ast_i
                                    ].view_expr_ids(csp)
                                    for ci in range(len(cev)):
                                        cwork.append(cev[ci])
                                case _:
                                    pass
                return

            case (
                .error_stmt(_)
                | .pass_stmt()
                | .ellipsis_stmt()
                | .import_stmt(_, _, _)
                | .mlir_region_decl(_, _, _)
                | .global_stmt(_)
                | .nonlocal_stmt(_)
                | .enum_case_decl(_, _, _, _)
                | .type_decl(_)
            ):
                return

            case .def_decl(dd_idx):
                # Nested `def`: emit `closure_create` in outer CFG, lower body separately!
                var dd = dm.files.asts[ast_i].get_def_decl(dd_idx)
                var cop_id = self.cfg.append_op(
                    self.cur_bb,
                    CfgOp(
                        CfgOpId.INVALID,
                        self.cur_bb,
                        CfgOpKind.closure_create,
                        sid,
                        ExprId.INVALID,
                        DeclId.INVALID,
                        ExprId.INVALID,
                        ExprId.INVALID,
                        TypeId.INVALID,
                        OriginId.INVALID,
                        False,
                        False,
                        self._in_catching_try(),
                        dd.span,
                    ),
                )
                self.nested_def_sids.append((sid, cop_id))
                return

            case .var_decl(_, target_e, _, init_e, is_ref):
                if init_e.is_valid():
                    self._lower_expr_ops(
                        init_e, sid, dm, sealed, diag, phase3, phase4
                    )
                if not self.cur_bb.is_valid():
                    return
                var okind = CfgOpKind.rebind if is_ref else CfgOpKind.var_decl
                var v_decl = DeclId.INVALID
                var v_tid = TypeId.INVALID
                var v_oid = OriginId.INVALID
                var t_sym = UInt32(0)
                if target_e.is_valid():
                    var tu = dm.files.asts[ast_i].unwrap_parens(target_e)
                    if tu.is_valid():
                        if case .decl_ref(ts, _) = (
                            dm.files.asts[ast_i].get_expr(tu).kind
                        ):
                            t_sym = ts
                if t_sym != 0 and len(self.comptime_shadow_stack) > 0:
                    self.comptime_shadow_stack[
                        len(self.comptime_shadow_stack) - 1
                    ].discard(t_sym)
                # Match exact binding in `cfg.values` by span first, then name_sym
                for vi in range(len(self.cfg.values)):
                    ref vm = self.cfg.values[vi]
                    if (
                        not vm.is_param
                        and not vm.is_capture
                        and vm.span.file == snode.span.file
                        and vm.span.start_byte == snode.span.start_byte
                    ):
                        v_decl = vm.decl_id
                        v_tid = vm.type_id
                        v_oid = vm.origin_id
                        break
                if not v_decl.is_valid() and t_sym != 0:
                    for vi in range(len(self.cfg.values) - 1, -1, -1):
                        ref vm = self.cfg.values[vi]
                        if (
                            not vm.is_param
                            and not vm.is_capture
                            and vm.name_sym == t_sym
                        ):
                            v_decl = vm.decl_id
                            v_tid = vm.type_id
                            v_oid = vm.origin_id
                            break
                if init_e.is_valid() and self.cfg.file_id.is_valid():
                    var iu = dm.files.asts[ast_i].unwrap_parens(init_e)
                    if iu.is_valid():
                        if case .some(icv) = (
                            phase3.typed_info.expr_cvalues.find(
                                p3_expr_key(self.cfg.file_id, iu)
                            )
                        ):
                            if not v_tid.is_valid():
                                v_tid = icv.type_id
                            if is_ref and icv.origin.is_valid():
                                if not v_oid.is_valid():
                                    v_oid = icv.origin
                _ = self.cfg.append_op(
                    self.cur_bb,
                    CfgOp(
                        CfgOpId.INVALID,
                        self.cur_bb,
                        okind,
                        sid,
                        init_e,
                        v_decl,
                        target_e,
                        init_e,
                        v_tid,
                        v_oid,
                        False,
                        False,
                        self._in_catching_try(),
                        snode.span,
                    ),
                )
                return

            case .expr_stmt(e):
                self._mark_comptime_shadow_refs_in_expr(e, dm)
                self._lower_expr_ops(e, sid, dm, sealed, diag, phase3, phase4)
                if self.cur_bb.is_valid() and e.is_valid():
                    var eu = dm.files.asts[ast_i].unwrap_parens(e)
                    if eu.is_valid():
                        var ek = dm.files.asts[ast_i].get_expr(eu).kind
                        var is_bare_place = False
                        if case .decl_ref(_, _) = ek:
                            is_bare_place = True
                        elif case .attr_ref(_, _, _) = ek:
                            is_bare_place = True
                        if is_bare_place:
                            var r_tid = TypeId.INVALID
                            var r_oid = OriginId.INVALID
                            var r_decl = DeclId.INVALID
                            if self.cfg.file_id.is_valid():
                                var rkey = p3_expr_key(self.cfg.file_id, eu)
                                if case .some(rcv) = (
                                    phase3.typed_info.expr_cvalues.find(rkey)
                                ):
                                    r_tid = rcv.type_id
                                    r_oid = rcv.origin
                                if case .some(rd) = (
                                    phase3.typed_info.expr_ref_decls.find(rkey)
                                ):
                                    r_decl = rd
                            _ = self.cfg.append_op(
                                self.cur_bb,
                                CfgOp(
                                    CfgOpId.INVALID,
                                    self.cur_bb,
                                    CfgOpKind.read_place,
                                    sid,
                                    eu,
                                    r_decl,
                                    eu,
                                    ExprId.INVALID,
                                    r_tid,
                                    r_oid,
                                    False,
                                    False,
                                    self._in_catching_try(),
                                    snode.span,
                                ),
                            )
                return

            case .return_stmt(ret_e):
                if ret_e.is_valid():
                    self._lower_expr_ops(
                        ret_e, sid, dm, sealed, diag, phase3, phase4
                    )
                if not self.cur_bb.is_valid():
                    return
                self._emit_finally_clones_down_to(
                    0, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.ret(ret_e, snode.span)
                    )
                    self.cur_bb = CfgBlockId.INVALID
                elif (
                    not ret_e.is_valid()
                    and self.emit_cf_diags
                    and _cfg_needs_return_value(self.cfg, dm, sealed)
                ):
                    var fn_nm_r = String("<fn>")
                    if dm.arenas.decls.is_valid_id(self.cfg.fn_decl):
                        var fsym_r = dm.arenas.decls.get_entry(
                            self.cfg.fn_decl
                        ).name_sym
                        if fsym_r != 0:
                            fn_nm_r = String(
                                dm.arenas.interner.resolve_ref(fsym_r)
                            )
                    var ret_tn_r = format_type_short(self.cfg.return_type, dm)
                    _ = diag.emit(
                        "E-MISSING-RETURN",
                        (
                            snode.span if snode.span.file.is_valid() else (
                                self.cfg.span
                            )
                        ),
                        "non-void function '"
                        + fn_nm_r
                        + "' must return a value of type '"
                        + ret_tn_r
                        + "'",
                    )
                return

            case .raise_stmt(exc_e):
                if exc_e.is_valid():
                    self._lower_expr_ops(
                        exc_e, sid, dm, sealed, diag, phase3, phase4
                    )
                if not self.cur_bb.is_valid():
                    return
                var exc_tid = TypeId.INVALID
                if exc_e.is_valid() and self.cfg.file_id.is_valid():
                    var exu = dm.files.asts[ast_i].unwrap_parens(exc_e)
                    if exu.is_valid():
                        if case .some(ecv) = (
                            phase3.typed_info.expr_cvalues.find(
                                p3_expr_key(self.cfg.file_id, exu)
                            )
                        ):
                            exc_tid = ecv.type_id
                var in_catch = self._in_catching_try()
                var r_tgt = self._resolve_try_unwind_target(exc_tid, dm, sealed)
                var catch_bb = r_tgt[0]
                var fin_target = r_tgt[1]
                if not in_catch and not self.cfg.fn_raises:
                    var exc_poisoned = (
                        exc_e.is_valid()
                        and self.cfg.file_id.is_valid()
                        and p3_expr_key(self.cfg.file_id, exc_e)
                        in phase3.poisoned_exprs
                    )
                    if not exc_poisoned and self.emit_cf_diags:
                        _ = diag.emit(
                            "E-UNHANDLED-RAISES",
                            snode.span,
                            "unhandled 'raise' inside non-raising function",
                        )
                self._emit_finally_clones_down_to(
                    fin_target, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb,
                        CfgTerminator.raise_exc(exc_e, catch_bb, snode.span),
                    )
                    self.cur_bb = CfgBlockId.INVALID
                return

            case .break_stmt():
                if len(self.loop_stack) == 0:
                    if self.emit_cf_diags:
                        _ = diag.emit(
                            "E-BREAK-OUTSIDE-LOOP",
                            snode.span,
                            "'break' outside loop",
                        )
                    return
                var top = len(self.loop_stack) - 1
                self.loop_stack[top].has_break = True
                var target_bb = self.loop_stack[top].break_bb
                var fin_d = self.loop_stack[top].finally_depth_at_entry
                self._emit_finally_clones_down_to(
                    fin_d, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(target_bb)
                    )
                    self.cur_bb = CfgBlockId.INVALID
                return

            case .continue_stmt():
                if len(self.loop_stack) == 0:
                    if self.emit_cf_diags:
                        _ = diag.emit(
                            "E-BREAK-OUTSIDE-LOOP",
                            snode.span,
                            "'continue' outside loop",
                        )
                    return
                var top = len(self.loop_stack) - 1
                var target_bb = self.loop_stack[top].continue_bb
                var fin_d = self.loop_stack[top].finally_depth_at_entry
                self._emit_finally_clones_down_to(
                    fin_d, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(target_bb)
                    )
                    self.cur_bb = CfgBlockId.INVALID
                return

            case .assert_stmt(cond_e, msg_e, is_ct):
                if is_ct:
                    var cb = _expr_is_const_bool(dm.files.asts[ast_i], cond_e)
                    _ = self.cfg.append_op(
                        self.cur_bb,
                        CfgOp(
                            CfgOpId.INVALID,
                            self.cur_bb,
                            CfgOpKind.comptime_assert,
                            sid,
                            cond_e,
                            DeclId.INVALID,
                            ExprId.INVALID,
                            msg_e,
                            TypeId.INVALID,
                            OriginId.INVALID,
                            False,
                            cb == Optional[Bool](False),
                            self._in_catching_try(),
                            snode.span,
                        ),
                    )
                    var p4_assert_diverged = (
                        self.cfg.file_id.is_valid()
                        and phase4_stmt_key(self.cfg.file_id, sid)
                        in phase4.diverged_comptime_asserts
                    )
                    if cb == Optional[Bool](False) or p4_assert_diverged:
                        self.cfg.terminate(
                            self.cur_bb, CfgTerminator.unreachable(snode.span)
                        )
                        self.cur_bb = CfgBlockId.INVALID
                    elif cond_e.is_valid():
                        var pe_ca = ParamExprId.INVALID
                        if self.cfg.file_id.is_valid():
                            var ckey = p3_expr_key(self.cfg.file_id, cond_e)
                            if case .some(cv_ca) = (
                                phase3.typed_info.expr_cvalues.find(ckey)
                            ):
                                if case .some(.symbolic_param_expr(spe_ca)) = (
                                    cv_ca.pval
                                ):
                                    pe_ca = spe_ca
                            if not pe_ca.is_valid():
                                if case .some(spe_s) = (
                                    sealed.ast_param_exprs.find(ckey)
                                ):
                                    pe_ca = spe_s
                        if pe_ca.is_valid():
                            self.cfg.cur_active_assumptions.append(pe_ca)
                            if self.cur_bb.is_valid() and Int(
                                self.cur_bb.raw
                            ) < len(self.cfg.blocks):
                                self.cfg.blocks[
                                    Int(self.cur_bb.raw)
                                ].active_assumptions.append(pe_ca)
                    return
                self._lower_expr_ops(
                    cond_e, sid, dm, sealed, diag, phase3, phase4
                )
                if msg_e.is_valid():
                    self._lower_expr_ops(
                        msg_e, sid, dm, sealed, diag, phase3, phase4
                    )
                return

            case .if_stmt(arms_span, else_span, is_ct):
                self._lower_if_stmt(
                    sid,
                    arms_span,
                    else_span,
                    is_ct,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                return

            case .guard_stmt(clauses_span, else_span, is_ct):
                self._lower_guard_stmt(
                    sid,
                    clauses_span,
                    else_span,
                    is_ct,
                    snode.span,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                return

            case .match_stmt(scrut, cases_span, is_ct):
                self._lower_match_stmt(
                    sid,
                    scrut,
                    cases_span,
                    is_ct,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                return

            case .while_stmt(cond_e, body_span, else_span):
                self._lower_while_stmt(
                    sid,
                    cond_e,
                    body_span,
                    else_span,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                return

            case .for_stmt(target_e, iter_e, body_span, else_span, is_ct):
                self._lower_for_stmt(
                    sid,
                    target_e,
                    iter_e,
                    body_span,
                    else_span,
                    is_ct,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                return

            case .try_stmt(body_span, exc_span, else_span, fin_span):
                self._lower_try_stmt(
                    sid,
                    body_span,
                    exc_span,
                    else_span,
                    fin_span,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                return

            case .del_stmt(e):
                self._lower_expr_ops(e, sid, dm, sealed, diag, phase3, phase4)
                return

            case .yield_stmt(e):
                if e.is_valid():
                    self._lower_expr_ops(
                        e, sid, dm, sealed, diag, phase3, phase4
                    )
                return

            case .with_stmt(items_span, body_span):
                var iv = dm.files.asts[ast_i].view_with_items(items_span)
                var w_es = List[ExprId](capacity=len(iv))
                var w_ts = List[ExprId](capacity=len(iv))
                for i in range(len(iv)):
                    w_es.append(iv[i].context_expr)
                    w_ts.append(iv[i].target_expr)
                var rwi_opt = Optional[ResolvedWithInfo](None)
                if self.cfg.file_id.is_valid():
                    if case .some(rwi_f) = (
                        phase3.typed_info.resolved_with_info.find(
                            p3_stmt_key(self.cfg.file_id, sid)
                        )
                    ):
                        rwi_opt = rwi_f.copy()
                var has_consuming_exit = False
                for i in range(len(w_es)):
                    self._lower_expr_ops(
                        w_es[i], sid, dm, sealed, diag, phase3, phase4
                    )
                    if not self.cur_bb.is_valid():
                        return
                    var ent_res_tid = TypeId.INVALID
                    if case .some(rwi) = rwi_opt:
                        if i < len(rwi.items):
                            ent_res_tid = rwi.items[i].enter_result_type
                            if (
                                rwi.items[i].has_exit
                                and rwi.items[i].context_is_lvalue
                                and (
                                    rwi.items[i].exit_self_conv
                                    == ArgConvention.owned_var
                                    or rwi.items[i].exit_self_conv
                                    == ArgConvention.deinit_arg
                                    or rwi.items[i].exit_err_self_conv
                                    == ArgConvention.owned_var
                                    or rwi.items[i].exit_err_self_conv
                                    == ArgConvention.deinit_arg
                                )
                            ):
                                has_consuming_exit = True
                            elif (
                                not rwi.items[i].has_exit
                                and rwi.items[i].context_is_lvalue
                                and rwi.items[i].context_expr.is_valid()
                                and dm.arenas.decls.is_valid_id(
                                    rwi.items[i].enter_decl
                                )
                                and dm.arenas.decls.has_signature(
                                    rwi.items[i].enter_decl
                                )
                            ):
                                # Non-`__exit__` context manager with consuming `__enter__(var/deinit self)`
                                var eft = dm.arenas.decls.get_signature(
                                    rwi.items[i].enter_decl
                                ).type_id
                                if eft.is_valid() and Int(eft.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .generator_type(_, egb, _) = (
                                        dm.arenas.types.get(eft).kind
                                    ):
                                        eft = egb
                                if eft.is_valid() and Int(eft.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .fn_type(_, ea_sp, _, _) = (
                                        dm.arenas.types.get(eft).kind
                                    ):
                                        var eav = (
                                            dm.arenas.types.fn_param_slice_view(
                                                ea_sp
                                            )
                                        )
                                        if len(eav) > 0 and (
                                            eav[0].convention
                                            == ArgConvention.owned_var
                                            or eav[0].convention
                                            == ArgConvention.deinit_arg
                                        ):
                                            _ = self.cfg.append_op(
                                                self.cur_bb,
                                                CfgOp(
                                                    CfgOpId.INVALID,
                                                    self.cur_bb,
                                                    CfgOpKind.call,
                                                    sid,
                                                    ExprId.INVALID,
                                                    rwi.items[i].enter_decl,
                                                    rwi.items[i].context_expr,
                                                    ExprId.INVALID,
                                                    TypeId.INVALID,
                                                    OriginId.INVALID,
                                                    False,
                                                    False,
                                                    self._in_catching_try(),
                                                    snode.span,
                                                ),
                                            )
                    if w_ts[i].is_valid():
                        _ = self.cfg.append_op(
                            self.cur_bb,
                            CfgOp(
                                CfgOpId.INVALID,
                                self.cur_bb,
                                CfgOpKind.rebind,
                                sid,
                                w_ts[i],
                                DeclId.INVALID,
                                w_ts[i],
                                w_es[i],
                                ent_res_tid,
                                OriginId.INVALID,
                                False,
                                False,
                                self._in_catching_try(),
                                snode.span,
                            ),
                        )
                if has_consuming_exit and self.cur_bb.is_valid():
                    var saved_wr = self.cur_region
                    var w_ctrl_op = self._emit_ctrl_header_op(sid, snode.span)
                    var with_r = self.cfg.alloc_region(saved_wr, w_ctrl_op)
                    var with_body_bb = self.cfg.alloc_block(False, with_r)
                    self.cfg.with_metas.append(
                        CfgWithMeta(sid, with_r, snode.span)
                    )
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(with_body_bb)
                    )
                    self.cur_region = with_r
                    self.cur_bb = with_body_bb
                    self.finally_stack.append(
                        _FinallyFrame(
                            List[StmtId](),
                            len(self.try_stack),
                            False,
                            sid,
                            snode.span,
                        )
                    )
                    self._lower_stmt_span(
                        body_span, dm, sealed, diag, phase3, phase4
                    )
                    _ = self.finally_stack.pop()
                    if self.cur_bb.is_valid():
                        self._emit_with_exit_ops(sid, snode.span, dm, phase3)
                        var after_w_bb = self.cfg.alloc_block(False, saved_wr)
                        self.cfg.terminate(
                            self.cur_bb, CfgTerminator.fallthrough(after_w_bb)
                        )
                        self.cur_bb = after_w_bb
                    self.cur_region = saved_wr
                else:
                    self._lower_stmt_span(
                        body_span, dm, sealed, diag, phase3, phase4
                    )
                return

    def _lower_if_stmt(
        mut self,
        sid: StmtId,
        arms_span: SliceSpan,
        else_span: SliceSpan,
        is_ct: Bool,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        var ast_i = Int(self.cfg.ast_idx)
        var av = dm.files.asts[ast_i].view_if_arms(arms_span)
        var arms = List[AstIfArm](capacity=len(av))
        for i in range(len(av)):
            arms.append(av[i])
        var ev = dm.files.asts[ast_i].view_stmt_ids(else_span)
        var else_stmts = List[StmtId](capacity=len(ev))
        for i in range(len(ev)):
            else_stmts.append(ev[i])

        if is_ct:
            # R8 / R15: File-qualified dead-arm pruning & explicit taken-arm verdict from Phase4Summary
            var skey = phase4_stmt_key(self.cfg.file_id, sid)
            if case .some(ta) = phase4.taken_stmt_arm.find(skey):
                if ta >= 0 and ta < len(arms):
                    self._lower_stmt_span(
                        arms[ta].body, dm, sealed, diag, phase3, phase4
                    )
                    return
                if ta == -1 and len(else_stmts) > 0:
                    self._lower_stmt_list(
                        else_stmts, dm, sealed, diag, phase3, phase4
                    )
                    return
                if ta == -2:
                    return
            var pruned = Set[Int]()
            if case .some(plist) = phase4.pruned_stmt_arms.find(skey):
                for pi in range(len(plist)):
                    pruned.add(plist[pi])
            var live_arms = List[Int]()
            for ai in range(len(arms)):
                if ai not in pruned:
                    live_arms.append(ai)
            var else_live = len(else_stmts) > 0 and len(arms) not in pruned
            # Fallback when Phase 4 wasn't populated (direct LowerSemanticCF unit test) on const `True`
            if len(live_arms) == 1 and not else_live and len(arms) == 1:
                var c0v = dm.files.asts[ast_i].view_cond_clauses(
                    arms[0].clauses
                )
                if (
                    len(c0v) == 1
                    and not c0v[0].is_pattern
                    and _expr_is_const_bool(dm.files.asts[ast_i], c0v[0].expr)
                    == Optional[Bool](True)
                ):
                    self._lower_stmt_span(
                        arms[0].body, dm, sealed, diag, phase3, phase4
                    )
                    return
            if len(live_arms) == 0:
                if else_live:
                    self._lower_stmt_list(
                        else_stmts, dm, sealed, diag, phase3, phase4
                    )
                return
            # Parametric `comptime if`: retain live arms with `active_assumptions`
            var p4_uncond = phase4.comptime_if_uncond_arm.find(skey)
            var eff_live_arms = List[Int](capacity=len(live_arms))
            var has_uncond_arm = False
            for li in range(len(live_arms)):
                var arm_idx = live_arms[li]
                eff_live_arms.append(arm_idx)
                if _arm_is_const_true(dm.files.asts[ast_i], arms[arm_idx]) or (
                    p4_uncond and p4_uncond.value() == arm_idx
                ):
                    has_uncond_arm = True
                    else_live = False
                    break
            var saved_r_ct = self.cur_region
            var ctrl_op_ct = self._emit_ctrl_header_op(
                sid, dm.files.asts[ast_i].get_stmt(sid).span
            )
            var merge_bb = self.cfg.alloc_block(False, saved_r_ct)
            var targets = List[CfgBlockId]()
            var arm_bbs = List[CfgBlockId](capacity=len(eff_live_arms))
            var arm_rs = List[UInt32](capacity=len(eff_live_arms))
            var arm_pes = List[ParamExprId](capacity=len(eff_live_arms))
            for li in range(len(eff_live_arms)):
                var ar_li = self.cfg.alloc_region(saved_r_ct, ctrl_op_ct)
                var abb = self.cfg.alloc_block(False, ar_li)
                # Record condition param expr assumption on parametric arm block
                var cls_v = dm.files.asts[ast_i].view_cond_clauses(
                    arms[eff_live_arms[li]].clauses
                )
                var pe_opt = ParamExprId.INVALID
                if len(cls_v) > 0 and cls_v[0].expr.is_valid():
                    var ce0 = cls_v[0].expr
                    if self.cfg.file_id.is_valid():
                        var ckey0 = p3_expr_key(self.cfg.file_id, ce0)
                        if case .some(cv) = phase3.typed_info.expr_cvalues.find(
                            ckey0
                        ):
                            if case .some(.symbolic_param_expr(spe)) = cv.pval:
                                pe_opt = spe
                        if not pe_opt.is_valid():
                            if case .some(spe_s) = sealed.ast_param_exprs.find(
                                ckey0
                            ):
                                pe_opt = spe_s
                    if not pe_opt.is_valid() and sealed.bool_true_pe.is_valid():
                        pe_opt = sealed.bool_true_pe
                    if pe_opt.is_valid():
                        self.cfg.blocks[Int(abb.raw)].active_assumptions.append(
                            pe_opt
                        )
                arm_pes.append(pe_opt)
                arm_bbs.append(abb)
                arm_rs.append(ar_li)
                targets.append(abb)
            var else_bb = CfgBlockId.INVALID
            var else_r_ct = saved_r_ct
            if else_live:
                else_r_ct = self.cfg.alloc_region(saved_r_ct, ctrl_op_ct)
                else_bb = self.cfg.alloc_block(False, else_r_ct)
                targets.append(else_bb)
            elif not has_uncond_arm:
                targets.append(merge_bb)
            self.cfg.terminate(
                self.cur_bb,
                CfgTerminator.switch_branch(ExprId.INVALID, targets^),
            )
            for li in range(len(eff_live_arms)):
                self.cur_region = arm_rs[li]
                self.cur_bb = arm_bbs[li]
                var saved_arm_a = len(self.cfg.cur_active_assumptions)
                if arm_pes[li].is_valid():
                    self.cfg.cur_active_assumptions.append(arm_pes[li])
                self._lower_stmt_span(
                    arms[eff_live_arms[li]].body,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                self.cfg.cur_active_assumptions.shrink(saved_arm_a)
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                    )
            if else_live:
                self.cur_region = else_r_ct
                self.cur_bb = else_bb
                self._lower_stmt_list(
                    else_stmts, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                    )
            self.cur_region = saved_r_ct
            self.cur_bb = (
                merge_bb if len(self.cfg.blocks[Int(merge_bb.raw)].preds)
                > 0 else CfgBlockId.INVALID
            )
            return

        # Runtime `if` / `elif` / `else`
        if len(arms) == 1 and len(else_stmts) == 0:
            if _arm_is_const_true(dm.files.asts[ast_i], arms[0]):
                self._lower_stmt_span(
                    arms[0].body, dm, sealed, diag, phase3, phase4
                )
                return

        var saved_r = self.cur_region
        var if_span = dm.files.asts[ast_i].get_stmt(sid).span
        var merge_bb = self.cfg.alloc_block(False, saved_r)
        var ctrl_op = CfgOpId.INVALID
        var hit_const_true = False
        for ai in range(len(arms)):
            if not self.cur_bb.is_valid():
                break
            var arm_const_true = _arm_is_const_true(
                dm.files.asts[ast_i], arms[ai]
            )
            if ai == 0:
                ctrl_op = self._emit_ctrl_header_op(sid, if_span)
            var arm_r = self.cfg.alloc_region(saved_r, ctrl_op)
            var arm_bb = self.cfg.alloc_block(False, arm_r)
            if arm_const_true:
                hit_const_true = True
                self._lower_cond_clauses_chain(
                    arms[ai].clauses,
                    sid,
                    arm_bb,
                    arm_r,
                    CfgBlockId.INVALID,
                    False,
                    dm,
                    sealed,
                    diag,
                    phase3,
                    phase4,
                )
                if self.cur_bb.is_valid():
                    self._lower_stmt_span(
                        arms[ai].body, dm, sealed, diag, phase3, phase4
                    )
                    if self.cur_bb.is_valid():
                        self.cfg.terminate(
                            self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                        )
                self.cur_bb = CfgBlockId.INVALID
                break
            var is_last = ai == len(arms) - 1
            var next_r = saved_r
            var next_bb = merge_bb
            if not is_last or len(else_stmts) > 0:
                next_r = self.cfg.alloc_region(saved_r, ctrl_op)
                next_bb = self.cfg.alloc_block(False, next_r)
            self._lower_cond_clauses_chain(
                arms[ai].clauses,
                sid,
                arm_bb,
                arm_r,
                next_bb,
                False,
                dm,
                sealed,
                diag,
                phase3,
                phase4,
            )
            if self.cur_bb.is_valid():
                self._lower_stmt_span(
                    arms[ai].body, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                    )
            self.cur_region = next_r
            self.cur_bb = (
                next_bb if len(self.cfg.blocks[Int(next_bb.raw)].preds)
                > 0 else CfgBlockId.INVALID
            )
        if (
            not hit_const_true
            and len(else_stmts) > 0
            and self.cur_bb.is_valid()
        ):
            self._lower_stmt_list(else_stmts, dm, sealed, diag, phase3, phase4)
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                )
        self.cur_region = saved_r
        self.cur_bb = (
            merge_bb if len(self.cfg.blocks[Int(merge_bb.raw)].preds)
            > 0 else CfgBlockId.INVALID
        )

    def _lower_guard_stmt(
        mut self,
        sid: StmtId,
        clauses_span: SliceSpan,
        else_span: SliceSpan,
        is_ct: Bool,
        span: FileSpan,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        if is_ct:
            if case .some(v) = phase4.comptime_guard_verdicts.find(
                phase4_stmt_key(self.cfg.file_id, sid)
            ):
                if v == TriBool.yes:
                    return
                if v == TriBool.no:
                    self._lower_stmt_span(
                        else_span, dm, sealed, diag, phase3, phase4
                    )
                    return
        var saved_r = self.cur_region
        var ctrl_op = self._emit_ctrl_header_op(sid, span)
        var else_r = self.cfg.alloc_region(saved_r, ctrl_op)
        var cont_bb = self.cfg.alloc_block(False, saved_r)
        var else_bb = self.cfg.alloc_block(False, else_r)
        self._lower_cond_clauses_chain(
            clauses_span,
            sid,
            cont_bb,
            saved_r,
            else_bb,
            True,
            dm,
            sealed,
            diag,
            phase3,
            phase4,
        )
        if len(self.cfg.blocks[Int(else_bb.raw)].preds) > 0:
            self.cur_region = else_r
            self.cur_bb = else_bb
            self._lower_stmt_span(else_span, dm, sealed, diag, phase3, phase4)
            if self.cur_bb.is_valid():
                if not is_ct and self.emit_cf_diags:
                    _ = diag.emit(
                        "E-GUARD-ELSE-FALLTHROUGH",
                        span,
                        (
                            "body of 'guard' else clause cannot fall through;"
                            " it must exit the enclosing scope"
                        ),
                    )
                self.cfg.terminate(self.cur_bb, CfgTerminator.unreachable(span))
        self.cur_region = saved_r
        self.cur_bb = (
            cont_bb if len(self.cfg.blocks[Int(cont_bb.raw)].preds)
            > 0 else CfgBlockId.INVALID
        )

    def _lower_match_stmt(
        mut self,
        sid: StmtId,
        scrut: ExprId,
        cases_span: SliceSpan,
        is_ct: Bool,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        var ast_i = Int(self.cfg.ast_idx)
        var cv = dm.files.asts[ast_i].view_match_cases(cases_span)
        var cases = List[AstMatchCase](capacity=len(cv))
        for i in range(len(cv)):
            cases.append(cv[i])

        if is_ct:
            var skey = phase4_stmt_key(self.cfg.file_id, sid)
            if case .some(ta) = phase4.taken_stmt_arm.find(skey):
                if ta >= 0 and ta < len(cases):
                    self._lower_stmt_span(
                        cases[ta].body, dm, sealed, diag, phase3, phase4
                    )
                    return
                if ta == -2:
                    return
            var pruned = Set[Int]()
            if case .some(plist) = phase4.pruned_stmt_arms.find(skey):
                for pi in range(len(plist)):
                    pruned.add(plist[pi])
            var live = List[Int]()
            for ci in range(len(cases)):
                if ci not in pruned:
                    live.append(ci)
            if len(live) == 0:
                return
            var saved_r_mct = self.cur_region
            var ctrl_op_mct = self._emit_ctrl_header_op(
                sid, dm.files.asts[ast_i].get_stmt(sid).span
            )
            var merge_bb = self.cfg.alloc_block(False, saved_r_mct)
            var targets = List[CfgBlockId]()
            var cbbs = List[CfgBlockId](capacity=len(live))
            var crs = List[UInt32](capacity=len(live))
            for _ in range(len(live)):
                var cr_i = self.cfg.alloc_region(saved_r_mct, ctrl_op_mct)
                var cbb = self.cfg.alloc_block(False, cr_i)
                cbbs.append(cbb)
                crs.append(cr_i)
                targets.append(cbb)
            var live_cases = List[AstMatchCase](capacity=len(live))
            for li in range(len(live)):
                live_cases.append(cases[live[li]])
            var exh = check_match_exhaustiveness(
                self.cfg.file_id,
                self.cfg.fn_decl,
                UInt32(ast_i),
                scrut,
                live_cases,
                dm,
                diag,
                phase3,
                sealed=sealed,
                emit_warnings=False,
                match_span=dm.files.asts[ast_i].get_stmt(sid).span,
            ).is_exhaustive
            if not exh:
                targets.append(merge_bb)
            self.cfg.terminate(
                self.cur_bb, CfgTerminator.switch_branch(scrut, targets^)
            )
            for li in range(len(live)):
                self.cur_region = crs[li]
                self.cur_bb = cbbs[li]
                self._lower_stmt_span(
                    cases[live[li]].body, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                    )
            self.cur_region = saved_r_mct
            self.cur_bb = (
                merge_bb if len(self.cfg.blocks[Int(merge_bb.raw)].preds)
                > 0 else CfgBlockId.INVALID
            )
            return

        # Runtime `match`
        var scrut_u = dm.files.asts[ast_i].unwrap_parens(scrut)
        if scrut_u.is_valid():
            self.cfg.match_scrutinee_transfers.add(scrut_u)
        self._lower_expr_ops(scrut, sid, dm, sealed, diag, phase3, phase4)
        if not self.cur_bb.is_valid():
            return
        if len(cases) == 0:
            return
        var exh = check_match_exhaustiveness(
            self.cfg.file_id,
            self.cfg.fn_decl,
            UInt32(ast_i),
            scrut,
            cases,
            dm,
            diag,
            phase3,
            sealed=sealed,
            emit_warnings=self.emit_cf_diags and self.finally_clone_depth == 0,
            match_span=dm.files.asts[ast_i].get_stmt(sid).span,
        ).is_exhaustive
        var saved_r_m = self.cur_region
        var ctrl_op_m = self._emit_ctrl_header_op(
            sid, dm.files.asts[ast_i].get_stmt(sid).span
        )
        var merge_bb = self.cfg.alloc_block(False, saved_r_m)
        var targets = List[CfgBlockId]()
        var cbbs = List[CfgBlockId](capacity=len(cases))
        var crs = List[UInt32](capacity=len(cases))
        for _ in range(len(cases)):
            var cr_i = self.cfg.alloc_region(saved_r_m, ctrl_op_m)
            var cbb = self.cfg.alloc_block(False, cr_i)
            cbbs.append(cbb)
            crs.append(cr_i)
            targets.append(cbb)
        if not exh:
            targets.append(merge_bb)
        self.cfg.terminate(
            self.cur_bb, CfgTerminator.switch_branch(scrut, targets^)
        )
        for ci in range(len(cases)):
            self.cur_region = crs[ci]
            self.cur_bb = cbbs[ci]
            self.cfg.match_arm_metas.append(
                CfgMatchArmMeta(
                    cbbs[ci],
                    sid,
                    scrut,
                    cases[ci].pattern,
                    cases[ci].guard_expr,
                    False,
                    False,
                )
            )
            if cases[ci].pattern.is_valid():
                self._emit_pattern_bindings(
                    cases[ci].pattern, scrut, sid, dm, phase3
                )
            if cases[ci].guard_expr.is_valid():
                self._lower_expr_ops(
                    cases[ci].guard_expr, sid, dm, sealed, diag, phase3, phase4
                )
            self._lower_stmt_span(
                cases[ci].body, dm, sealed, diag, phase3, phase4
            )
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                )
        self.cur_region = saved_r_m
        self.cur_bb = (
            merge_bb if len(self.cfg.blocks[Int(merge_bb.raw)].preds)
            > 0 else CfgBlockId.INVALID
        )

    def _lower_while_stmt(
        mut self,
        sid: StmtId,
        clauses_span: SliceSpan,
        body_span: SliceSpan,
        else_span: SliceSpan,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        var ast_i = Int(self.cfg.ast_idx)
        var wcv = dm.files.asts[ast_i].view_cond_clauses(clauses_span)
        var is_const_true = (
            len(wcv) == 1
            and not wcv[0].is_pattern
            and _expr_is_const_bool(dm.files.asts[ast_i], wcv[0].expr)
            == Optional[Bool](True)
        )
        var ev = dm.files.asts[ast_i].view_stmt_ids(else_span)
        var else_stmts = List[StmtId](capacity=len(ev))
        for i in range(len(ev)):
            else_stmts.append(ev[i])

        var saved_r = self.cur_region
        var ctrl_op = self._emit_ctrl_header_op(
            sid, dm.files.asts[ast_i].get_stmt(sid).span
        )
        var header_r = self.cfg.alloc_region(saved_r, ctrl_op)
        var body_r = self.cfg.alloc_region(saved_r, ctrl_op)
        var header_bb = self.cfg.alloc_block(False, header_r)
        var body_bb = self.cfg.alloc_block(False, body_r)
        var after_bb = self.cfg.alloc_block(False, saved_r)
        self.cfg.terminate(self.cur_bb, CfgTerminator.fallthrough(header_bb))

        if is_const_true:
            # R9: breakless `while True:` has NO false-exit edge to `after_bb`!
            self.cfg.terminate(header_bb, CfgTerminator.fallthrough(body_bb))
            self.loop_stack.append(
                _LoopFrame(header_bb, after_bb, False, len(self.finally_stack))
            )
            self.cur_region = body_r
            self.cur_bb = body_bb
            self._lower_stmt_span(body_span, dm, sealed, diag, phase3, phase4)
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(header_bb)
                )
            var frame = self.loop_stack.pop()
            self.cur_region = saved_r
            self.cur_bb = after_bb if frame.has_break else CfgBlockId.INVALID
            return

        var else_r = saved_r
        var exit_bb = after_bb
        if len(else_stmts) > 0:
            else_r = self.cfg.alloc_region(saved_r, ctrl_op)
            exit_bb = self.cfg.alloc_block(False, else_r)
        self.cur_region = header_r
        self.cur_bb = header_bb
        self._lower_cond_clauses_chain(
            clauses_span,
            sid,
            body_bb,
            body_r,
            exit_bb,
            False,
            dm,
            sealed,
            diag,
            phase3,
            phase4,
        )
        self.loop_stack.append(
            _LoopFrame(header_bb, after_bb, False, len(self.finally_stack))
        )
        if self.cur_bb.is_valid():
            self._lower_stmt_span(body_span, dm, sealed, diag, phase3, phase4)
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(header_bb)
                )
        _ = self.loop_stack.pop()
        if len(else_stmts) > 0:
            self.cur_region = else_r
            self.cur_bb = exit_bb
            self._lower_stmt_list(else_stmts, dm, sealed, diag, phase3, phase4)
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(after_bb)
                )
        self.cur_region = saved_r
        self.cur_bb = (
            after_bb if len(self.cfg.blocks[Int(after_bb.raw)].preds)
            > 0 else CfgBlockId.INVALID
        )

    def _lower_for_stmt(
        mut self,
        sid: StmtId,
        target_e: ExprId,
        iter_e: ExprId,
        body_span: SliceSpan,
        else_span: SliceSpan,
        is_ct: Bool,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        var ast_i = Int(self.cfg.ast_idx)
        var ev = dm.files.asts[ast_i].view_stmt_ids(else_span)
        var else_stmts = List[StmtId](capacity=len(ev))
        for i in range(len(ev)):
            else_stmts.append(ev[i])

        if is_ct:
            if case .some(trips) = phase4.comptime_for_trip_counts.find(
                phase4_stmt_key(self.cfg.file_id, sid)
            ):
                if trips == 0:
                    if len(else_stmts) > 0:
                        self._lower_stmt_list(
                            else_stmts, dm, sealed, diag, phase3, phase4
                        )
                    return
                if trips == 1:
                    # Single-trip concrete `comptime for`: straight-line single pass (no backedge)
                    var after_bb = self._alloc_block()
                    var next_iter_bb = self._alloc_block()
                    self.loop_stack.append(
                        _LoopFrame(
                            next_iter_bb,
                            after_bb,
                            False,
                            len(self.finally_stack),
                        )
                    )
                    self._emit_pattern_bindings(
                        target_e, iter_e, sid, dm, phase3
                    )
                    self._lower_stmt_span(
                        body_span, dm, sealed, diag, phase3, phase4
                    )
                    if self.cur_bb.is_valid():
                        self.cfg.terminate(
                            self.cur_bb, CfgTerminator.fallthrough(next_iter_bb)
                        )
                    var frame = self.loop_stack.pop()
                    if len(self.cfg.blocks[Int(next_iter_bb.raw)].preds) > 0:
                        self.cur_bb = next_iter_bb
                        if len(else_stmts) > 0:
                            self._lower_stmt_list(
                                else_stmts, dm, sealed, diag, phase3, phase4
                            )
                        if self.cur_bb.is_valid():
                            self.cfg.terminate(
                                self.cur_bb, CfgTerminator.fallthrough(after_bb)
                            )
                    self.cur_bb = after_bb if (
                        frame.has_break
                        or len(self.cfg.blocks[Int(after_bb.raw)].preds) > 0
                    ) else CfgBlockId.INVALID
                    return
                if trips >= 2:
                    # Multi-trip concrete `comptime for` (M9 Wave 4): body definitely
                    # executes >= 1 time AND has a real backedge (`latch_bb -> body_bb`)
                    # so move-in-loop (`consume(x^)`) is caught while guaranteed-entry
                    # properties (`return` / definite-init) are preserved!
                    var saved_r_ct = self.cur_region
                    var ctrl_op_ct = self._emit_ctrl_header_op(
                        sid, dm.files.asts[ast_i].get_stmt(sid).span
                    )
                    var body_r_ct = self.cfg.alloc_region(
                        saved_r_ct, ctrl_op_ct
                    )
                    var latch_r_ct = self.cfg.alloc_region(
                        saved_r_ct, ctrl_op_ct
                    )
                    var body_bb_ct = self.cfg.alloc_block(False, body_r_ct)
                    var latch_bb_ct = self.cfg.alloc_block(False, latch_r_ct)
                    var after_bb_ct = self.cfg.alloc_block(False, saved_r_ct)
                    var else_r_ct = saved_r_ct
                    var exit_bb_ct = after_bb_ct
                    if len(else_stmts) > 0:
                        else_r_ct = self.cfg.alloc_region(
                            saved_r_ct, ctrl_op_ct
                        )
                        exit_bb_ct = self.cfg.alloc_block(False, else_r_ct)
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(body_bb_ct)
                    )
                    self.loop_stack.append(
                        _LoopFrame(
                            latch_bb_ct,
                            after_bb_ct,
                            False,
                            len(self.finally_stack),
                        )
                    )
                    self.cur_region = body_r_ct
                    self.cur_bb = body_bb_ct
                    self._emit_pattern_bindings(
                        target_e, iter_e, sid, dm, phase3
                    )
                    self._lower_stmt_span(
                        body_span, dm, sealed, diag, phase3, phase4
                    )
                    if self.cur_bb.is_valid():
                        self.cfg.terminate(
                            self.cur_bb, CfgTerminator.fallthrough(latch_bb_ct)
                        )
                    var frame_ct = self.loop_stack.pop()
                    if len(self.cfg.blocks[Int(latch_bb_ct.raw)].preds) > 0:
                        self.cfg.terminate(
                            latch_bb_ct,
                            CfgTerminator.cond_branch(
                                ExprId.INVALID, body_bb_ct, exit_bb_ct
                            ),
                        )
                    if (
                        len(else_stmts) > 0
                        and len(self.cfg.blocks[Int(exit_bb_ct.raw)].preds) > 0
                    ):
                        self.cur_region = else_r_ct
                        self.cur_bb = exit_bb_ct
                        self._lower_stmt_list(
                            else_stmts, dm, sealed, diag, phase3, phase4
                        )
                        if self.cur_bb.is_valid():
                            self.cfg.terminate(
                                self.cur_bb,
                                CfgTerminator.fallthrough(after_bb_ct),
                            )
                    self.cur_region = saved_r_ct
                    self.cur_bb = after_bb_ct if (
                        frame_ct.has_break
                        or len(self.cfg.blocks[Int(after_bb_ct.raw)].preds) > 0
                    ) else CfgBlockId.INVALID
                    return
        else:
            self._lower_expr_ops(iter_e, sid, dm, sealed, diag, phase3, phase4)
            if not self.cur_bb.is_valid():
                return

        var saved_r = self.cur_region
        var ctrl_op = self._emit_ctrl_header_op(
            sid, dm.files.asts[ast_i].get_stmt(sid).span
        )
        var header_r = self.cfg.alloc_region(saved_r, ctrl_op)
        var body_r = self.cfg.alloc_region(saved_r, ctrl_op)
        var header_bb = self.cfg.alloc_block(False, header_r)
        var body_bb = self.cfg.alloc_block(False, body_r)
        var after_bb = self.cfg.alloc_block(False, saved_r)
        var else_r = saved_r
        var exit_bb = after_bb
        if len(else_stmts) > 0:
            else_r = self.cfg.alloc_region(saved_r, ctrl_op)
            exit_bb = self.cfg.alloc_block(False, else_r)
        self.cfg.terminate(self.cur_bb, CfgTerminator.fallthrough(header_bb))
        self.cfg.terminate(
            header_bb,
            CfgTerminator.cond_branch(
                ExprId.INVALID if is_ct else iter_e, body_bb, exit_bb
            ),
        )
        self.loop_stack.append(
            _LoopFrame(header_bb, after_bb, False, len(self.finally_stack))
        )
        self.cur_region = body_r
        self.cur_bb = body_bb
        self._emit_pattern_bindings(target_e, iter_e, sid, dm, phase3)
        self._lower_stmt_span(body_span, dm, sealed, diag, phase3, phase4)
        if self.cur_bb.is_valid():
            self.cfg.terminate(
                self.cur_bb, CfgTerminator.fallthrough(header_bb)
            )
        _ = self.loop_stack.pop()
        if len(else_stmts) > 0:
            self.cur_region = else_r
            self.cur_bb = exit_bb
            self._lower_stmt_list(else_stmts, dm, sealed, diag, phase3, phase4)
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(after_bb)
                )
        self.cur_region = saved_r
        self.cur_bb = (
            after_bb if len(self.cfg.blocks[Int(after_bb.raw)].preds)
            > 0 else CfgBlockId.INVALID
        )

    def _lower_try_stmt(
        mut self,
        sid: StmtId,
        body_span: SliceSpan,
        exc_span: SliceSpan,
        else_span: SliceSpan,
        fin_span: SliceSpan,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        phase4: Phase4Summary,
    ):
        var ast_i = Int(self.cfg.ast_idx)
        var exv = dm.files.asts[ast_i].view_excepts(exc_span)
        var exc_clauses = List[AstExceptClause](capacity=len(exv))
        for i in range(len(exv)):
            exc_clauses.append(exv[i])
        var esv = dm.files.asts[ast_i].view_stmt_ids(else_span)
        var else_stmts = List[StmtId](capacity=len(esv))
        for i in range(len(esv)):
            else_stmts.append(esv[i])
        var fsv = dm.files.asts[ast_i].view_stmt_ids(fin_span)
        var fin_stmts = List[StmtId](capacity=len(fsv))
        for i in range(len(fsv)):
            fin_stmts.append(fsv[i])

        var has_except = len(exc_clauses) > 0
        var has_fin = len(fin_stmts) > 0
        var saved_r = self.cur_region
        var ctrl_op = self._emit_ctrl_header_op(
            sid, dm.files.asts[ast_i].get_stmt(sid).span
        )
        var merge_bb = self.cfg.alloc_block(False, saved_r)
        var dispatch_r = self.cfg.alloc_region(
            saved_r, ctrl_op
        ) if has_except else saved_r
        var dispatch_bb = self.cfg.alloc_block(
            False, dispatch_r
        ) if has_except else CfgBlockId.INVALID

        # Pre-allocate handler blocks & unpack `ResolvedTryInfo` BEFORE lowering
        # `try` body so per-op invoke splits route directly to exact typed handlers!
        var rti_opt = Optional[ResolvedTryInfo](None)
        var targets = List[CfgBlockId](capacity=len(exc_clauses))
        var reach_targets = List[CfgBlockId](capacity=len(exc_clauses))
        var exc_rs = List[UInt32](capacity=len(exc_clauses))
        var frame_is_typed = List[Bool](capacity=len(exc_clauses))
        var frame_matched_types = List[List[TypeId]](capacity=len(exc_clauses))
        var frame_has_unhandled = False
        if has_except:
            if self.cfg.file_id.is_valid():
                if case .some(rti_f) = (
                    phase3.typed_info.resolved_try_info.find(
                        p3_stmt_key(self.cfg.file_id, sid)
                    )
                ):
                    rti_opt = rti_f.copy()
            for xi in range(len(exc_clauses)):
                var er_i = self.cfg.alloc_region(saved_r, ctrl_op)
                exc_rs.append(er_i)
                var h_bb = self.cfg.alloc_block(False, er_i)
                targets.append(h_bb)
                var is_reach = True
                var is_t_xi = exc_clauses[xi].kind == ExceptClauseKind.typed
                var m_ts = List[TypeId]()
                if case .some(rti) = rti_opt:
                    if xi < len(rti.handler_reachable):
                        is_reach = rti.handler_reachable[xi]
                    if xi < len(rti.handler_is_typed):
                        is_t_xi = rti.handler_is_typed[xi]
                    if xi < len(rti.handler_matched_types):
                        m_ts = rti.handler_matched_types[xi].copy()
                    if len(rti.unhandled_types) > 0:
                        frame_has_unhandled = True
                if is_reach:
                    reach_targets.append(h_bb)
                frame_is_typed.append(is_t_xi)
                frame_matched_types.append(m_ts^)

        var try_depth_before = len(self.try_stack)
        if has_fin:
            self.finally_stack.append(
                _FinallyFrame(
                    fin_stmts.copy(),
                    try_depth_before,
                    False,
                    StmtId.INVALID,
                    FileSpan.INVALID,
                )
            )
        # R11: `catches` is True ONLY when `len(exc_clauses) > 0`!
        self.try_stack.append(
            _TryFrame(
                has_except,
                dispatch_bb,
                len(self.finally_stack),
                targets.copy(),
                frame_is_typed^,
                frame_matched_types^,
                frame_has_unhandled,
            )
        )

        var try_r = self.cfg.alloc_region(saved_r, ctrl_op)
        var try_body_bb = self.cfg.alloc_block(False, try_r)
        self.cfg.try_metas.append(
            CfgTryMeta(
                sid,
                try_r,
                dispatch_bb,
                exc_span,
                fin_stmts.copy(),
                body_span,
                dm.files.asts[ast_i].get_stmt(sid).span,
                targets.copy(),
            )
        )
        self.cfg.terminate(self.cur_bb, CfgTerminator.fallthrough(try_body_bb))
        self.cur_region = try_r
        self.cur_bb = try_body_bb
        self._lower_stmt_span(body_span, dm, sealed, diag, phase3, phase4)

        # Pop TryFrame BEFORE lowering `except:` / `else:` so calls inside `except` are NOT caught by this `try`!
        _ = self.try_stack.pop()

        # Normal try completion -> `else:` -> `merge_bb`
        if self.cur_bb.is_valid():
            if len(else_stmts) > 0:
                self._lower_stmt_list(
                    else_stmts, dm, sealed, diag, phase3, phase4
                )
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                )

        if has_except:
            if len(reach_targets) > 0:
                self.cfg.terminate(
                    dispatch_bb,
                    CfgTerminator.switch_branch(
                        ExprId.INVALID, reach_targets.copy()
                    ),
                )
            else:
                self.cfg.terminate(
                    dispatch_bb,
                    CfgTerminator.unreachable(
                        dm.files.asts[ast_i].get_stmt(sid).span
                    ),
                )
            for xi in range(len(exc_clauses)):
                self.cur_region = exc_rs[xi]
                self.cur_bb = targets[xi]
                var ex_c = exc_clauses[xi]
                var is_typed_xi = ex_c.kind == ExceptClauseKind.typed
                var bound_tid_xi = TypeId.INVALID
                if case .some(rti) = rti_opt:
                    if xi < len(rti.handler_is_typed):
                        is_typed_xi = rti.handler_is_typed[xi]
                    if xi < len(rti.handler_bound_types):
                        bound_tid_xi = rti.handler_bound_types[xi]
                var has_bind_xi = ex_c.target_expr.is_valid() and (
                    ex_c.kind == ExceptClauseKind.catch_all_bind
                    or ex_c.kind == ExceptClauseKind.typed
                    or (
                        ex_c.kind == ExceptClauseKind.legacy_ident
                        and not is_typed_xi
                    )
                )
                if has_bind_xi:
                    _ = self.cfg.append_op(
                        self.cur_bb,
                        CfgOp(
                            CfgOpId.INVALID,
                            self.cur_bb,
                            CfgOpKind.rebind,
                            sid,
                            ex_c.target_expr,
                            DeclId.INVALID,
                            ex_c.target_expr,
                            ExprId.INVALID,
                            bound_tid_xi,
                            OriginId.INVALID,
                            False,
                            False,
                            self._in_catching_try(),
                            ex_c.span,
                        ),
                    )
                self._lower_stmt_span(
                    exc_clauses[xi].body, dm, sealed, diag, phase3, phase4
                )
                if self.cur_bb.is_valid():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(merge_bb)
                    )

        var fin_already_lowered = False
        if has_fin:
            var popped_fin = self.finally_stack.pop()
            fin_already_lowered = popped_fin.lowered_once

        self.cur_region = saved_r
        if len(self.cfg.blocks[Int(merge_bb.raw)].preds) > 0:
            self.cur_bb = merge_bb
            if has_fin:
                var prev_emit_fin = self.emit_cf_diags
                if fin_already_lowered:
                    self.emit_cf_diags = False
                self._lower_stmt_list(
                    fin_stmts, dm, sealed, diag, phase3, phase4
                )
                self.emit_cf_diags = prev_emit_fin
        elif has_fin and not fin_already_lowered:
            # Unwind-only / post-abort `finally:`: lower once in a checked reachable block
            # so `E-BREAK-OUTSIDE-LOOP` / `E-UNHANDLED-RAISES` inside `finally:` are caught,
            # then terminate any fallthrough as `unreachable` so `try: abort() finally: pass`
            # never emits a false `E-MISSING-RETURN`.
            var fin_bb = self._alloc_block(is_finally_clone=True)
            self.cfg._add_edge(try_body_bb, fin_bb)
            self.cur_bb = fin_bb
            self._lower_stmt_list(fin_stmts, dm, sealed, diag, phase3, phase4)
            if self.cur_bb.is_valid():
                self.cfg.terminate(
                    self.cur_bb,
                    CfgTerminator.unreachable(
                        dm.files.asts[ast_i].get_stmt(sid).span
                    ),
                )
                self.cur_bb = CfgBlockId.INVALID
        else:
            self.cur_bb = CfgBlockId.INVALID


def _cfg_needs_return_value(
    cfg: SemanticCFG, dm: DeclMaterializer, sealed: Phase5SealedData
) -> Bool:
    var tt = (
        sealed.type_type_tid if sealed.type_type_tid.is_valid() else dm.arenas.types.find_type_type()
    )
    return (
        not cfg.is_lambda
        and not cfg.is_init
        and not cfg.has_named_out
        and cfg.return_type.is_valid()
        and not is_none_type_id(cfg.return_type, dm)
        and not dm.arenas.types.is_error_type(cfg.return_type)
        and (not tt.is_valid() or cfg.return_type != tt)
    )


def _callee_param_is_mut_ref(
    ci: ResolvedCallInfo,
    param_index: Int,
    dm: DeclMaterializer,
) -> Bool:
    """True when callee parameter `param_index` lowers to `LoweredArgConvention.mut_ref`
    (`ref[o]` with `o: MutOrigin` or `ref[MutAnyOrigin]`).
    """
    if param_index < 0:
        return False
    var fn_tid = ci.callee_fn_type
    if (
        not fn_tid.is_valid()
        and dm.arenas.decls.is_valid_id(ci.callee_decl)
        and dm.arenas.decls.has_signature(ci.callee_decl)
    ):
        fn_tid = dm.arenas.decls.get_signature(ci.callee_decl).type_id
    if fn_tid.is_valid() and Int(fn_tid.raw) < Int(dm.arenas.types.count()):
        var ft = dm.arenas.types.resolve_canonical(fn_tid)
        if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
            if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
                ft = dm.arenas.types.resolve_canonical(gb)
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, args_span, _, _) = dm.arenas.types.get(
                    ft
                ).kind:
                    var specs = dm.arenas.types.fn_param_slice_view(args_span)
                    if param_index < len(specs):
                        if (
                            lower_arg_convention(
                                ArgConvention.ref_arg,
                                specs[param_index].type_id,
                                False,
                                dm,
                            )
                            == LoweredArgConvention.mut_ref
                        ):
                            return True
    if dm.arenas.decls.is_valid_id(ci.callee_decl):
        if case .some(aro) = dm.arg_ref_origins.find(
            (ci.callee_decl, UInt32(param_index))
        ):
            if (
                aro.is_valid()
                and Int(aro.raw) < Int(dm.arenas.origins.count())
                and dm.arenas.origins.mutability_of(aro)
                == OriginMutability.mut()
            ):
                return True
    return False


def _peel_mut_root_sym_and_expr(
    cfg: SemanticCFG,
    target_e: ExprId,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
    assign_expr: ExprId = ExprId.INVALID,
) -> Tuple[UInt32, ExprId]:
    """Peels `.field` and mutating-subscript projections to root `decl_ref(sym)` + its `ExprId`.

    Returns `(0, ExprId.INVALID)` if a subscript/deref uses an `imm` receiver convention
    (`Pointer`/`Span`/`TileTensor`, R3) so indirect view writes are NEVER flagged.
    """
    if not target_e.is_valid() or not dm.files.has_file(cfg.file_id):
        return (UInt32(0), ExprId.INVALID)
    var ast_i = Int(cfg.ast_idx)
    var cur = dm.files.asts[ast_i].unwrap_parens(target_e)
    if not cur.is_valid():
        return (UInt32(0), ExprId.INVALID)
    if assign_expr.is_valid() and cfg.file_id.is_valid():
        if case .subscript(_, _) = dm.files.asts[ast_i].get_expr(cur).kind:
            if case .some(ci_set) = phase3.typed_info.call_info.find(
                p3_expr_key(cfg.file_id, assign_expr)
            ):
                if ci_set.receiver_convention == ArgConvention.imm:
                    return (UInt32(0), ExprId.INVALID)
    var steps = 0
    while cur.is_valid() and steps < 16:
        steps += 1
        var ru = dm.files.asts[ast_i].unwrap_parens(cur)
        if not ru.is_valid():
            return (UInt32(0), ExprId.INVALID)
        match dm.files.asts[ast_i].get_expr(ru).kind:
            case .attr_ref(b, _, _):
                cur = b
            case .subscript(sb, _):
                if cfg.file_id.is_valid():
                    if case .some(ci_sub) = phase3.typed_info.call_info.find(
                        p3_expr_key(cfg.file_id, ru)
                    ):
                        if ci_sub.receiver_convention == ArgConvention.imm:
                            return (UInt32(0), ExprId.INVALID)
                    elif assign_expr.is_valid():
                        if case .some(ci_s) = phase3.typed_info.call_info.find(
                            p3_expr_key(cfg.file_id, assign_expr)
                        ):
                            if ci_s.receiver_convention == ArgConvention.imm:
                                return (UInt32(0), ExprId.INVALID)
                        else:
                            # Subscript assign without recorded call_info: conservatively skip
                            return (UInt32(0), ExprId.INVALID)
                    else:
                        return (UInt32(0), ExprId.INVALID)
                cur = sb
            case .decl_ref(sym, _):
                return (sym, ru)
            case _:
                return (UInt32(0), ExprId.INVALID)
    return (UInt32(0), ExprId.INVALID)


def _emit_imm_mut_for_root(
    rsym: UInt32,
    root_e: ExprId,
    cfg: SemanticCFG,
    phase3: Phase3Summary,
    mut_decls: Set[DeclId],
    imm_cap_decls: Set[DeclId],
    imm_ref_decls: Set[DeclId],
    imm_param_decls: Set[DeclId],
    mut_syms: Set[UInt32],
    imm_cap_syms: Set[UInt32],
    imm_ref_syms: Set[UInt32],
    imm_param_syms: Set[UInt32],
    handled_by_p3: Bool,
    span: FileSpan,
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
) -> Int:
    """Emits `E-MUTATE-IMMUTABLE` using exact `DeclId` resolution via `expr_ref_decls`
    (preventing nested-block `var` shadowing from silencing outer `{imm}` captures),
    falling back to `name_sym` sets only when `expr_ref_decls` has no entry.

    Returns `1` if a diagnostic was emitted (or deferred to Phase 3), `2` if root is a
    known mutable local binding, or `0` if unresolved/non-root.
    """
    if rsym == 0:
        return 0
    var resolved_d = DeclId.INVALID
    if root_e.is_valid() and cfg.file_id.is_valid():
        if case .some(rd) = phase3.typed_info.expr_ref_decls.find(
            p3_expr_key(cfg.file_id, root_e)
        ):
            resolved_d = rd
    if resolved_d.is_valid():
        if resolved_d in mut_decls:
            return 2
        if resolved_d in imm_cap_decls:
            var nm = String(dm.arenas.interner.resolve_ref(rsym))
            _ = diag.emit(
                "E-MUTATE-IMMUTABLE",
                span,
                "cannot mutate immutable capture '" + nm + "'",
            )
            return 1
        if resolved_d in imm_ref_decls:
            var nm = String(dm.arenas.interner.resolve_ref(rsym))
            _ = diag.emit(
                "E-MUTATE-IMMUTABLE",
                span,
                "cannot mutate immutable reference '" + nm + "'",
            )
            return 1
        if resolved_d in imm_param_decls:
            if not handled_by_p3:
                var nm = String(dm.arenas.interner.resolve_ref(rsym))
                _ = diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    span,
                    "cannot mutate immutable value '" + nm + "'",
                )
            return 1
        # If `resolved_d` is a mutable local `var` inside `cfg.fn_decl`, never flag via outer sym
        if dm.arenas.decls.is_valid_id(resolved_d) and cfg.fn_decl.is_valid():
            var re = dm.arenas.decls.get_entry(resolved_d).copy()
            if re.parent_decl == cfg.fn_decl and re.kind == DeclKind.var_decl:
                return 2
    if rsym in mut_syms:
        return 2
    if rsym in imm_cap_syms:
        var nm = String(dm.arenas.interner.resolve_ref(rsym))
        _ = diag.emit(
            "E-MUTATE-IMMUTABLE",
            span,
            "cannot mutate immutable capture '" + nm + "'",
        )
        return 1
    elif rsym in imm_ref_syms:
        var nm = String(dm.arenas.interner.resolve_ref(rsym))
        _ = diag.emit(
            "E-MUTATE-IMMUTABLE",
            span,
            "cannot mutate immutable reference '" + nm + "'",
        )
        return 1
    elif rsym in imm_param_syms:
        if not handled_by_p3:
            var nm = String(dm.arenas.interner.resolve_ref(rsym))
            _ = diag.emit(
                "E-MUTATE-IMMUTABLE",
                span,
                "cannot mutate immutable value '" + nm + "'",
            )
        return 1
    return 0


def _check_non_root_mut_ref_arg(
    expr_id: ExprId,
    cfg: SemanticCFG,
    phase3: Phase3Summary,
    span: FileSpan,
    dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
):
    """Validates non-`decl_ref` expressions (immutable `Pointer`/`Span` derefs,
    immutable `ref` call returns, temporary rvalues, `comptime` constants) passed to
    `ref[MutOrigin]` / `ref[MutAnyOrigin]` parameters or receivers.
    """
    if not cfg.file_id.is_valid() or not expr_id.is_valid():
        return
    var ekey = p3_expr_key(cfg.file_id, expr_id)
    if ekey in phase3.poisoned_exprs:
        return
    if case .some(arg_cv) = phase3.typed_info.expr_cvalues.find(ekey):
        if not arg_cv.type_id.is_valid() or dm.arenas.types.is_error_type(
            arg_cv.type_id
        ):
            return
        if not is_mutable_lvalue_cvalue(dm, arg_cv):
            if (
                arg_cv.category == ValueCategory.rvalue
                or arg_cv.category == ValueCategory.pvalue
            ):
                _ = diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    span,
                    "mutable reference argument cannot bind to temporary value",
                )
            else:
                _ = diag.emit(
                    "E-MUTATE-IMMUTABLE",
                    span,
                    (
                        "cannot pass immutable value to mutable reference"
                        " parameter"
                    ),
                )


def _peel_concrete_pe_for_prop(
    dm: DeclMaterializer, pe_in: ParamExprId
) -> ParamExprId:
    var cur = pe_in
    var hops = 0
    while (
        hops < 8
        and cur.is_valid()
        and Int(cur.raw) < len(dm.arenas.param_exprs.nodes)
    ):
        hops += 1
        match dm.arenas.param_exprs.nodes[Int(cur.raw)]:
            case .value(.symbolic_param_expr(inn)):
                cur = inn
            case .upcast(inn, _) | .downcast(inn, _):
                cur = inn
            case .value(.simd_val(sv_sp, _)):
                var sv_v = dm.arenas.param_exprs.args_view(sv_sp)
                if len(sv_v) == 1:
                    cur = sv_v[0]
                    continue
                break
            case .value(.struct_val(sv_tid, sv_fsp)):
                var fv = dm.arenas.param_exprs.args_view(sv_fsp)
                if len(fv) == 1:
                    var stc = dm.arenas.types.resolve_canonical(sv_tid)
                    var unwrap_ok = False
                    if stc.is_valid() and Int(stc.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        match dm.arenas.types.get(stc).kind:
                            case (
                                .mlir_int_type(_, _)
                                | .mlir_index_type()
                                | .simd_type(_, _)
                                | .dtype_type()
                                | .kgen_struct_type(_, _, _, _)
                            ):
                                unwrap_ok = True
                            case .struct_type(sd_r, _):
                                var sdu = unwrap_import_decl_cached(
                                    dm.arenas.decls,
                                    dm.import_resolved_target,
                                    sd_r,
                                )
                                if dm.arenas.decls.is_valid_id(
                                    sdu
                                ) and dm.is_std_package_decl(sdu):
                                    var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                                        sdu, dm.arenas.decls, dm.arenas.interner
                                    )
                                    if (
                                        sk == StdSymbolKind.int_type
                                        or sk == StdSymbolKind.uint_type
                                        or sk == StdSymbolKind.simd
                                        or sk == StdSymbolKind.bool_type
                                        or sk == StdSymbolKind.dtype
                                    ):
                                        unwrap_ok = True
                            case _:
                                pass
                    if unwrap_ok:
                        cur = fv[0]
                        continue
                break
            case _:
                break
    return cur


def _is_concrete_outer_type_for_prop(dm: DeclMaterializer, tid: TypeId) -> Bool:
    match dm.arenas.types.get(tid).kind:
        case (
            .struct_type(_, _)
            | .mlir_int_type(_, _)
            | .simd_type(_, _)
            | .none_type()
            | .never_type()
        ):
            return True
        case _:
            return False


def _types_concretely_disagree(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    at: TypeId,
    et: TypeId,
    depth: Int,
) -> Bool:
    if depth >= 4:
        return False
    var atc = dm.arenas.types.resolve_canonical(at)
    var etc = dm.arenas.types.resolve_canonical(et)
    if atc.is_valid():
        atc = dm.arenas.types.resolve_canonical(
            canonicalize_simd_type_const(dm, atc, sealed)
        )
    if etc.is_valid():
        etc = dm.arenas.types.resolve_canonical(
            canonicalize_simd_type_const(dm, etc, sealed)
        )
    if (
        not atc.is_valid()
        or not etc.is_valid()
        or atc == etc
        or Int(atc.raw) >= Int(dm.arenas.types.count())
        or Int(etc.raw) >= Int(dm.arenas.types.count())
    ):
        return False
    if is_none_type_id(atc, dm) and is_none_type_id(etc, dm):
        return False
    var ak = dm.arenas.types.get(atc).kind
    var ek = dm.arenas.types.get(etc).kind
    match (ak, ek):
        case (.struct_type(sda_r, psa), .struct_type(sde_r, pse)):
            var sda = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sda_r
            )
            var sde = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sde_r
            )
            if not dm.arenas.decls.is_valid_id(
                sda
            ) or not dm.arenas.decls.is_valid_id(sde):
                return False
            if sda != sde:
                return True
            return _struct_param_spans_concretely_disagree(
                dm, sealed, psa, pse, depth + 1
            )
        case (.simd_type(dta, wa), .simd_type(dte, we)):
            if _param_exprs_concretely_disagree(
                dm, sealed, dta, dte, depth + 1
            ):
                return True
            return _param_exprs_concretely_disagree(
                dm, sealed, wa, we, depth + 1
            )
        case (.mlir_int_type(wa, sa), .mlir_int_type(we, se)):
            return wa != we or sa != se
        case (.tuple_type(tsa), .tuple_type(tse)):
            var na = len(dm.arenas.types.type_slice_view(tsa))
            var ne = len(dm.arenas.types.type_slice_view(tse))
            if na != ne:
                return False
            for i in range(na):
                var a_t = dm.arenas.types.type_slice_view(tsa)[i]
                var e_t = dm.arenas.types.type_slice_view(tse)[i]
                if _types_concretely_disagree(dm, sealed, a_t, e_t, depth + 1):
                    return True
            return False
        case (.none_type(), .none_type()) | (.never_type(), .never_type()):
            return False
        case _:
            return _is_concrete_outer_type_for_prop(
                dm, atc
            ) and _is_concrete_outer_type_for_prop(dm, etc)


def _param_exprs_concretely_disagree(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    a_pe: ParamExprId,
    e_pe: ParamExprId,
    depth: Int,
) -> Bool:
    if depth >= 4:
        return False
    var ap = _peel_concrete_pe_for_prop(dm, a_pe)
    var ep = _peel_concrete_pe_for_prop(dm, e_pe)
    if ap == ep:
        return False
    if (
        not ap.is_valid()
        or not ep.is_valid()
        or Int(ap.raw) >= len(dm.arenas.param_exprs.nodes)
        or Int(ep.raw) >= len(dm.arenas.param_exprs.nodes)
    ):
        return False
    var an = dm.arenas.param_exprs.nodes[Int(ap.raw)]
    var en = dm.arenas.param_exprs.nodes[Int(ep.raw)]
    match an:
        case .value(.int_val(ai, _)):
            if case .value(.int_val(ei, _)) = en:
                return ai != ei
        case .value(.bool_val(ab)):
            if case .value(.bool_val(eb)) = en:
                return ab != eb
        case .value(.string_val(as_)):
            if case .value(.string_val(es_)) = en:
                return as_ != es_
        case .value(.dtype_val(ad)):
            if case .value(.dtype_val(ed)) = en:
                return ad != ed
        case .value(.type_val(at)):
            if case .value(.type_val(et)) = en:
                return _types_concretely_disagree(dm, sealed, at, et, depth)
        case .value(.param_list_val(_, la)):
            if case .value(.param_list_val(_, le)) = en:
                var na = len(dm.arenas.param_exprs.args_view(la))
                var ne = len(dm.arenas.param_exprs.args_view(le))
                if na == ne:
                    for j in range(na):
                        var a_el = dm.arenas.param_exprs.args_view(la)[j]
                        var e_el = dm.arenas.param_exprs.args_view(le)[j]
                        if _param_exprs_concretely_disagree(
                            dm, sealed, a_el, e_el, depth + 1
                        ):
                            return True
        case _:
            pass
    return False


def _struct_param_spans_concretely_disagree(
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    a_pspan: SliceSpan,
    e_pspan: SliceSpan,
    depth: Int = 0,
) -> Bool:
    """Returns True when two parameter spans of the same nominal error struct
    have concretely disagreeing parameter arguments (e.g. `GE[1]` vs `GE[2]`),
    while conservatively returning False if either side is symbolic."""
    if depth >= 4 or a_pspan == e_pspan:
        return False
    var na = len(dm.arenas.types.param_slice_view(a_pspan))
    var ne = len(dm.arenas.types.param_slice_view(e_pspan))
    if na != ne:
        return False
    for i in range(na):
        var a_el = dm.arenas.types.param_slice_view(a_pspan)[i]
        var e_el = dm.arenas.types.param_slice_view(e_pspan)[i]
        if _param_exprs_concretely_disagree(dm, sealed, a_el, e_el, depth):
            return True
    return False


def _error_types_compatible_for_prop(
    callee_err_in: TypeId,
    caller_err_in: TypeId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
) -> Bool:
    """Checks whether a propagated raising call's concrete error type is
    compatible with (or implicitly convertible to) the enclosing function's
    declared error type (`P1-7`)."""
    var a_err = normalize_default_error_type_const(callee_err_in, dm, sealed)
    var e_err = normalize_default_error_type_const(caller_err_in, dm, sealed)
    if not a_err.is_valid() or not e_err.is_valid():
        return True
    var ac = dm.arenas.types.resolve_canonical(a_err)
    var ec = dm.arenas.types.resolve_canonical(e_err)
    if (
        not ac.is_valid()
        or not ec.is_valid()
        or Int(ac.raw) >= Int(dm.arenas.types.count())
        or Int(ec.raw) >= Int(dm.arenas.types.count())
    ):
        return True
    if ac == ec or is_never_type_id(ac, dm) or is_never_type_id(ec, dm):
        return True
    var a_sd: DeclId
    var e_sd: DeclId
    var a_pspan: SliceSpan
    var e_pspan: SliceSpan
    match dm.arenas.types.get(ac).kind:
        case .struct_type(sd_a, ps_a):
            a_sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_a
            )
            a_pspan = ps_a
        case _:
            return True
    match dm.arenas.types.get(ec).kind:
        case .struct_type(sd_e, ps_e):
            e_sd = unwrap_import_decl_cached(
                dm.arenas.decls, dm.import_resolved_target, sd_e
            )
            e_pspan = ps_e
        case _:
            return True
    if not dm.arenas.decls.is_valid_id(a_sd) or not dm.arenas.decls.is_valid_id(
        e_sd
    ):
        return True
    if a_sd == e_sd:
        if not _struct_param_spans_concretely_disagree(
            dm, sealed, a_pspan, e_pspan
        ):
            return True
    # Check if `e_sd` has an `@implicit __init__` accepting `ac` (e.g. `Error` from `String` or custom `@implicit`)
    if dm.arenas.decls.has_signature(e_sd):
        var ms = dm.arenas.decls.get_signature(e_sd).members_scope
        if ms.is_valid():
            var init_sym_opt = dm.arenas.interner.lookup("__init__")
            if not init_sym_opt:
                return False
            var init_sym = init_sym_opt.value()
            var err_s = dm.arenas.interner.lookup("__error__").or_else(
                UInt32(0)
            )
            var res_s = dm.arenas.interner.lookup("__result__").or_else(
                UInt32(0)
            )
            var hits = dm.arenas.scopes.lookup_local(ms, init_sym)
            for hi in range(len(hits)):
                var hd = unwrap_import_decl_cached(
                    dm.arenas.decls, dm.import_resolved_target, hits[hi]
                )
                if not dm.arenas.decls.is_valid_id(
                    hd
                ) or not dm.arenas.decls.has_signature(hd):
                    continue
                var ft = dm.arenas.types.resolve_canonical(
                    dm.arenas.decls.get_signature(hd).type_id
                )
                if not ft.is_valid() or Int(ft.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                var gen_pspan = SliceSpan.EMPTY
                if case .generator_type(gp_sp, gb, _) = dm.arenas.types.get(
                    ft
                ).kind:
                    gen_pspan = gp_sp
                    ft = dm.arenas.types.resolve_canonical(gb)
                if not ft.is_valid() or Int(ft.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                if case .fn_type(fn_pspan, aspan, _, midx) = (
                    dm.arenas.types.get(ft).kind
                ):
                    if Int(midx) >= len(dm.arenas.types._fn_metadata_pool):
                        continue
                    if not dm.arenas.types.fn_metadata(midx).is_implicit:
                        continue
                    var eff_pspan = (
                        fn_pspan if not fn_pspan.is_empty() else gen_pspan
                    )
                    var av = dm.arenas.types.fn_param_slice_view(aspan)
                    var arg_tids = List[TypeId]()
                    var has_var_arg = False
                    var req_non_var = 0
                    for ai in range(len(av)):
                        if (
                            av[ai].convention == ArgConvention.out
                            or av[ai].passing == PassingKind.kw_only
                            or av[ai].name_sym == err_s
                            or av[ai].name_sym == res_s
                        ):
                            continue
                        var is_va = (
                            av[ai].passing == PassingKind.variadic_vals
                            or av[ai].passing == PassingKind.variadic_types
                        )
                        if not is_va:
                            var av_tc = dm.arenas.types.resolve_canonical(
                                av[ai].type_id
                            )
                            if av_tc.is_valid() and Int(av_tc.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .struct_type(vsd_r, _) = (
                                    dm.arenas.types.get(av_tc).kind
                                ):
                                    var vsdu = unwrap_import_decl_cached(
                                        dm.arenas.decls,
                                        dm.import_resolved_target,
                                        vsd_r,
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(vsdu)
                                        and dm.is_std_package_decl(vsdu)
                                        and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                            vsdu,
                                            dm.arenas.decls,
                                            dm.arenas.interner,
                                            StdSymbolKind.variadic_pack,
                                        )
                                    ):
                                        is_va = True
                        if is_va:
                            has_var_arg = True
                        else:
                            if not av[ai].has_default:
                                req_non_var += 1
                            arg_tids.append(av[ai].type_id)
                    if (
                        has_var_arg
                        and req_non_var == 0
                        and not eff_pspan.is_empty()
                    ):
                        var pv_v = dm.arenas.types.fn_param_slice_view(
                            eff_pspan
                        )
                        var var_bnd_t = TypeId.INVALID
                        for pvi in range(len(pv_v)):
                            var pt_v = dm.arenas.types.resolve_canonical(
                                pv_v[pvi].type_id
                            )
                            if not pt_v.is_valid() or Int(pt_v.raw) >= Int(
                                dm.arenas.types.count()
                            ):
                                continue
                            var cand_bt = pt_v
                            match dm.arenas.types.get(cand_bt).kind:
                                case .param_list_type(pl_in):
                                    cand_bt = dm.arenas.types.resolve_canonical(
                                        pl_in
                                    )
                                case .struct_type(tl_sd_r, tl_psp):
                                    var tl_sdu = unwrap_import_decl_cached(
                                        dm.arenas.decls,
                                        dm.import_resolved_target,
                                        tl_sd_r,
                                    )
                                    if (
                                        dm.arenas.decls.is_valid_id(tl_sdu)
                                        and dm.is_std_package_decl(tl_sdu)
                                        and dm.arenas.std_symbols.is_kind_or_unmounted_mock(
                                            tl_sdu,
                                            dm.arenas.decls,
                                            dm.arenas.interner,
                                            StdSymbolKind.type_list,
                                        )
                                    ):
                                        var tl_pv = (
                                            dm.arenas.types.param_slice_view(
                                                tl_psp
                                            )
                                        )
                                        if (
                                            len(tl_pv) > 0
                                            and tl_pv[0].is_valid()
                                            and Int(tl_pv[0].raw)
                                            < len(dm.arenas.param_exprs.nodes)
                                        ):
                                            match dm.arenas.param_exprs.nodes[
                                                Int(tl_pv[0].raw)
                                            ]:
                                                case (
                                                    .type_param(tlt, _)
                                                    | .value(.type_val(tlt))
                                                    | .value(
                                                        .singleton_val(tlt)
                                                    )
                                                ):
                                                    cand_bt = dm.arenas.types.resolve_canonical(
                                                        tlt
                                                    )
                                                case _:
                                                    pass
                                case _:
                                    pass
                            if cand_bt.is_valid() and Int(cand_bt.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                if case .meta_type(mi_v) = dm.arenas.types.get(
                                    cand_bt
                                ).kind:
                                    cand_bt = dm.arenas.types.resolve_canonical(
                                        mi_v
                                    )
                            if cand_bt.is_valid() and Int(cand_bt.raw) < Int(
                                dm.arenas.types.count()
                            ):
                                match dm.arenas.types.get(cand_bt).kind:
                                    case .trait_type(_) | .trait_intersection(
                                        _
                                    ):
                                        var_bnd_t = cand_bt
                                    case _:
                                        pass
                            if var_bnd_t.is_valid():
                                break
                        if var_bnd_t.is_valid():
                            var ectx_v = EvalContext()
                            if (
                                query_trait_conformance_const(
                                    dm, ectx_v, ac, var_bnd_t, sealed
                                ).verdict
                                == TriBool.yes
                            ):
                                return True
                    if len(arg_tids) == 1:
                        var pt = dm.arenas.types.resolve_canonical(arg_tids[0])
                        if pt.is_valid() and Int(pt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            if case .ref_type(pin, _, _) = dm.arenas.types.get(
                                pt
                            ).kind:
                                pt = dm.arenas.types.resolve_canonical(pin)
                        if pt == ac:
                            return True
                        if pt.is_valid() and Int(pt.raw) < Int(
                            dm.arenas.types.count()
                        ):
                            match dm.arenas.types.get(pt).kind:
                                case .struct_type(psd_r, p_pspan):
                                    var psd = unwrap_import_decl_cached(
                                        dm.arenas.decls,
                                        dm.import_resolved_target,
                                        psd_r,
                                    )
                                    if (
                                        psd == a_sd
                                        and not _struct_param_spans_concretely_disagree(
                                            dm, sealed, a_pspan, p_pspan
                                        )
                                    ):
                                        return True
                                case .param_decl_type(ppd_r):
                                    var ppd = unwrap_import_decl_cached(
                                        dm.arenas.decls,
                                        dm.import_resolved_target,
                                        ppd_r,
                                    )
                                    if dm.arenas.decls.is_valid_id(
                                        ppd
                                    ) and dm.arenas.decls.has_signature(ppd):
                                        var bnd_t = (
                                            dm.arenas.types.resolve_canonical(
                                                dm.arenas.decls.get_signature(
                                                    ppd
                                                ).type_id
                                            )
                                        )
                                        if bnd_t.is_valid() and Int(
                                            bnd_t.raw
                                        ) < Int(dm.arenas.types.count()):
                                            if case .meta_type(bi) = (
                                                dm.arenas.types.get(bnd_t).kind
                                            ):
                                                bnd_t = dm.arenas.types.resolve_canonical(
                                                    bi
                                                )
                                        if bnd_t.is_valid() and Int(
                                            bnd_t.raw
                                        ) < Int(dm.arenas.types.count()):
                                            match dm.arenas.types.get(
                                                bnd_t
                                            ).kind:
                                                case (
                                                    .trait_type(_)
                                                    | .trait_intersection(_)
                                                ):
                                                    var ectx_p = EvalContext()
                                                    if (
                                                        query_trait_conformance_const(
                                                            dm,
                                                            ectx_p,
                                                            ac,
                                                            bnd_t,
                                                            sealed,
                                                        ).verdict
                                                        == TriBool.yes
                                                    ):
                                                        return True
                                                case _:
                                                    pass
                                case .param_index_type(pdep, pidx):
                                    if pdep == 0 and not eff_pspan.is_empty():
                                        var pv_p = (
                                            dm.arenas.types.fn_param_slice_view(
                                                eff_pspan
                                            )
                                        )
                                        if Int(pidx) < len(pv_p):
                                            var bnd_t = dm.arenas.types.resolve_canonical(
                                                pv_p[Int(pidx)].type_id
                                            )
                                            if bnd_t.is_valid() and Int(
                                                bnd_t.raw
                                            ) < Int(dm.arenas.types.count()):
                                                if case .meta_type(bi) = (
                                                    dm.arenas.types.get(
                                                        bnd_t
                                                    ).kind
                                                ):
                                                    bnd_t = dm.arenas.types.resolve_canonical(
                                                        bi
                                                    )
                                            if bnd_t.is_valid() and Int(
                                                bnd_t.raw
                                            ) < Int(dm.arenas.types.count()):
                                                match dm.arenas.types.get(
                                                    bnd_t
                                                ).kind:
                                                    case (
                                                        .trait_type(_)
                                                        | .trait_intersection(_)
                                                    ):
                                                        var ectx_p = (
                                                            EvalContext()
                                                        )
                                                        if (
                                                            query_trait_conformance_const(
                                                                dm,
                                                                ectx_p,
                                                                ac,
                                                                bnd_t,
                                                                sealed,
                                                            ).verdict
                                                            == TriBool.yes
                                                        ):
                                                            return True
                                                    case _:
                                                        pass
                                case _:
                                    pass
    return False


def _check_cfg_cf_parity(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
):
    """Runs M5a CFG-driven parity checks on a lowered `SemanticCFG` after `DomTree`:
    - `E-MISSING-RETURN` (including bare `return` in value-returning functions)
    - `E-UNHANDLED-RAISES` (on reachable raising call/operator/assign ops)
    - `E-MUTATE-IMMUTABLE` (assignments, mutating subscripts, `mut` args, `mut_ref` args, `mut self` methods, honoring R3)
    """
    if cfg.is_skipped or len(cfg.blocks) == 0:
        return

    # 1. `E-MISSING-RETURN`
    var needs_ret = _cfg_needs_return_value(cfg, dm, sealed)
    if needs_ret and dm.arenas.decls.is_valid_id(cfg.fn_decl):
        if case .some(fref_u) = dm.decl_ast_ref.find(cfg.fn_decl):
            var ffid_u = fref_u[0]
            if dm.files.has_file(ffid_u):
                var fai_u = dm.files.entries[Int(ffid_u.raw)].ast_idx
                if fai_u != 0xFFFF_FFFF and Int(fai_u) < len(dm.files.asts):
                    if case .def_decl(ddi_u) = (
                        dm.files.asts[Int(fai_u)].get_stmt(fref_u[1]).kind
                    ):
                        var decs_u = dm.files.asts[Int(fai_u)].view_expr_ids(
                            dm.files.asts[Int(fai_u)]
                            .get_def_decl(ddi_u)
                            .decorators
                        )
                        for di_u in range(len(decs_u)):
                            var de_u = dm.files.asts[Int(fai_u)].unwrap_parens(
                                decs_u[di_u]
                            )
                            if de_u.is_valid():
                                if case .call(dc_u, _) = (
                                    dm.files.asts[Int(fai_u)]
                                    .get_expr(de_u)
                                    .kind
                                ):
                                    de_u = dm.files.asts[
                                        Int(fai_u)
                                    ].unwrap_parens(dc_u)
                            if de_u.is_valid():
                                if case .decl_ref(dsym_u, _) = (
                                    dm.files.asts[Int(fai_u)]
                                    .get_expr(de_u)
                                    .kind
                                ):
                                    if (
                                        dm.arenas.interner.resolve_ref(dsym_u)
                                        == "unavailable"
                                    ):
                                        needs_ret = False
                                        break
    if needs_ret:
        var has_open_exit = False
        var fn_nm = String("<fn>")
        if dm.arenas.decls.is_valid_id(cfg.fn_decl):
            var fsym = dm.arenas.decls.get_entry(cfg.fn_decl).name_sym
            if fsym != 0:
                fn_nm = String(dm.arenas.interner.resolve_ref(fsym))
        var ret_tname = format_type_short(cfg.return_type, dm)
        for bi in range(len(cfg.blocks)):
            if not cfg.blocks[bi].is_reachable:
                continue
            if cfg.blocks[bi].is_open():
                has_open_exit = True
            elif case .ret(ret_e, rspan) = cfg.blocks[bi].term:
                if not ret_e.is_valid():
                    _ = diag.emit(
                        "E-MISSING-RETURN",
                        rspan if rspan.file.is_valid() else cfg.span,
                        "non-void function '"
                        + fn_nm
                        + "' must return a value of type '"
                        + ret_tname
                        + "'",
                    )
        if has_open_exit:
            _ = diag.emit(
                "E-MISSING-RETURN",
                cfg.span,
                (
                    "missing return statement in function with non-None return"
                    " type"
                ),
            )

    # Build DeclId-keyed & fallback name_sym-keyed lookup sets for Phase 5 `E-MUTATE-IMMUTABLE`
    var imm_cap_decls = Set[DeclId]()
    var imm_param_decls = Set[DeclId]()
    var mut_decls = Set[DeclId]()
    var imm_ref_decls = Set[DeclId]()
    var imm_cap_syms = Set[UInt32]()
    var imm_param_syms = Set[UInt32]()
    var mut_syms = Set[UInt32]()
    var imm_ref_syms = Set[UInt32]()
    for vi in range(len(cfg.values)):
        var vm = cfg.values[vi].copy()
        var has_d = vm.decl_id.is_valid()
        if vm.name_sym == 0 and not has_d:
            continue
        if vm.is_capture:
            if vm.is_immutable:
                if has_d:
                    imm_cap_decls.add(vm.decl_id)
                if vm.name_sym != 0:
                    imm_cap_syms.add(vm.name_sym)
            else:
                if has_d:
                    mut_decls.add(vm.decl_id)
                if vm.name_sym != 0:
                    mut_syms.add(vm.name_sym)
        elif vm.is_param:
            if vm.is_ref_binding:
                if vm.is_immutable:
                    if has_d:
                        imm_ref_decls.add(vm.decl_id)
                    if vm.name_sym != 0:
                        imm_ref_syms.add(vm.name_sym)
                else:
                    if has_d:
                        mut_decls.add(vm.decl_id)
                    if vm.name_sym != 0:
                        mut_syms.add(vm.name_sym)
            elif vm.is_immutable:
                if has_d:
                    imm_param_decls.add(vm.decl_id)
                if vm.name_sym != 0:
                    imm_param_syms.add(vm.name_sym)
            else:
                if has_d:
                    mut_decls.add(vm.decl_id)
                if vm.name_sym != 0:
                    mut_syms.add(vm.name_sym)
        else:
            if vm.is_ref_binding and vm.is_immutable:
                if has_d:
                    imm_ref_decls.add(vm.decl_id)
                if vm.name_sym != 0:
                    imm_ref_syms.add(vm.name_sym)
            else:
                if has_d:
                    mut_decls.add(vm.decl_id)
                if vm.name_sym != 0 and not has_d:
                    mut_syms.add(vm.name_sym)

    # 2. Check `-> ref[ret_oid] T` return soundness (`T4B-R1 #2a/2b/2c` & `P1-3`)
    _check_ref_return_origins(
        cfg,
        imm_cap_decls,
        imm_param_decls,
        mut_decls,
        imm_ref_decls,
        imm_cap_syms,
        imm_param_syms,
        mut_syms,
        imm_ref_syms,
        dm,
        origins,
        diag,
        phase3,
    )

    # 3. Walk reachable ops for `E-UNHANDLED-RAISES` and Phase 5 `E-MUTATE-IMMUTABLE`
    # Deduplicate by `op.expr_id` so cloned `finally` blocks never double-emit diagnostics.
    var seen_cf_exprs = Set[ExprId]()
    for bi in range(len(cfg.blocks)):
        if not cfg.blocks[bi].is_reachable:
            continue
        ref bops = cfg.blocks[bi].ops
        for oi in range(len(bops)):
            var op = cfg.ops[Int(bops[oi].raw)].copy()
            if op.expr_id.is_valid():
                if op.expr_id in seen_cf_exprs:
                    continue
                seen_cf_exprs.add(op.expr_id)
            # `E-UNHANDLED-RAISES` and `P1-7` typed `raises` error-type propagation check
            if (
                op.is_raising
                and not op.in_try_catch
                and (op.kind == CfgOpKind.call or op.kind == CfgOpKind.assign)
            ):
                var call_poisoned = (
                    op.expr_id.is_valid()
                    and cfg.file_id.is_valid()
                    and p3_expr_key(cfg.file_id, op.expr_id)
                    in phase3.poisoned_exprs
                )
                if not call_poisoned:
                    if not cfg.fn_raises:
                        _ = diag.emit(
                            "E-UNHANDLED-RAISES",
                            op.span,
                            (
                                "call may raise, but enclosing function does"
                                " not declare 'raises' and call is not inside a"
                                " 'try...except' block"
                            ),
                        )
                    elif op.expr_id.is_valid() and cfg.file_id.is_valid():
                        if case .some(
                            ci_err
                        ) = phase3.typed_info.call_info.find(
                            p3_expr_key(cfg.file_id, op.expr_id)
                        ):
                            if not _error_types_compatible_for_prop(
                                ci_err.error_type, cfg.error_type, dm, sealed
                            ):
                                var ae_norm = (
                                    normalize_default_error_type_const(
                                        ci_err.error_type, dm, sealed
                                    )
                                )
                                var ee_norm = (
                                    normalize_default_error_type_const(
                                        cfg.error_type, dm, sealed
                                    )
                                )
                                _ = diag.emit(
                                    "incompatible-error-type",
                                    op.span,
                                    String(
                                        "cannot implicitly convert '",
                                        format_type_short(ae_norm, dm),
                                        "' error to '",
                                        format_type_short(ee_norm, dm),
                                        "'",
                                    ),
                                )

            # Phase 5 `P1-1`: reject transfer `^` out of immutable params,
            # `ImmOrigin` refs, immutable captures, and immutable struct fields
            # (preserving `TrivialRegisterPassable` where Mojo 1.3 only warns).
            if op.kind == CfgOpKind.transfer and op.target_expr.is_valid():
                var xfer_poisoned = False
                if cfg.file_id.is_valid():
                    if (
                        op.expr_id.is_valid()
                        and p3_expr_key(cfg.file_id, op.expr_id)
                        in phase3.poisoned_exprs
                    ) or p3_expr_key(
                        cfg.file_id, op.target_expr
                    ) in phase3.poisoned_exprs:
                        xfer_poisoned = True
                if not xfer_poisoned:
                    var is_trp_xfer = False
                    if cfg.file_id.is_valid():
                        if case .some(xcv) = (
                            phase3.typed_info.expr_cvalues.find(
                                p3_expr_key(cfg.file_id, op.target_expr)
                            )
                        ):
                            if xcv.type_id.is_valid():
                                var x_ec = EvalContext()
                                if (
                                    is_trivial_register_passable(
                                        xcv.type_id,
                                        dm,
                                        sealed,
                                        x_ec,
                                        cfg.fn_decl,
                                    )
                                    == TriBool.yes
                                ):
                                    is_trp_xfer = True
                    if not is_trp_xfer:
                        # Phase 5 `R1-GAP-4`: reject transfer `^` out of subscript or
                        # pointer dereference (`p[]^`, `s[0]^`, `xs[0]^`, `t[0]^`, `p[].f^`).
                        var x_has_sub_deref = False
                        if dm.files.has_file(cfg.file_id):
                            var x_ast_i = Int(cfg.ast_idx)
                            var x_cur = dm.files.asts[x_ast_i].unwrap_parens(
                                op.target_expr
                            )
                            var x_steps = 0
                            while x_cur.is_valid() and x_steps < 16:
                                x_steps += 1
                                var x_ck = (
                                    dm.files.asts[x_ast_i].get_expr(x_cur).kind
                                )
                                if case .subscript(_, _) = x_ck:
                                    x_has_sub_deref = True
                                    break
                                elif case .attr_ref(xb, _, _) = x_ck:
                                    x_cur = dm.files.asts[
                                        x_ast_i
                                    ].unwrap_parens(xb)
                                else:
                                    break
                        if x_has_sub_deref:
                            _ = diag.emit(
                                "E-MUTATE-IMMUTABLE",
                                op.span,
                                (
                                    "expression does not designate a value with"
                                    " an origin"
                                ),
                            )
                        else:
                            var xroot = _peel_mut_root_sym_and_expr(
                                cfg, op.target_expr, dm, phase3
                            )
                            if xroot[0] != 0:
                                var x_imm_bad = False
                                var x_rd = DeclId.INVALID
                                if (
                                    xroot[1].is_valid()
                                    and cfg.file_id.is_valid()
                                ):
                                    if case .some(
                                        x_rd_f
                                    ) = phase3.typed_info.expr_ref_decls.find(
                                        p3_expr_key(cfg.file_id, xroot[1])
                                    ):
                                        x_rd = x_rd_f
                                if x_rd.is_valid():
                                    if x_rd in mut_decls:
                                        pass
                                    elif (
                                        x_rd in imm_cap_decls
                                        or x_rd in imm_ref_decls
                                        or x_rd in imm_param_decls
                                    ):
                                        x_imm_bad = True
                                else:
                                    if xroot[0] in mut_syms:
                                        pass
                                    elif (
                                        xroot[0] in imm_cap_syms
                                        or xroot[0] in imm_ref_syms
                                        or xroot[0] in imm_param_syms
                                    ):
                                        x_imm_bad = True
                                if x_imm_bad:
                                    _ = diag.emit(
                                        "E-MUTATE-IMMUTABLE",
                                        op.span,
                                        (
                                            "cannot transfer out of immutable"
                                            " reference"
                                        ),
                                    )

            # Phase 5 `E-MUTATE-IMMUTABLE` on assignments & mutating subscripts (honoring R3)
            if op.kind == CfgOpKind.assign and op.target_expr.is_valid():
                if cfg.file_id.is_valid():
                    if (
                        p3_expr_key(cfg.file_id, op.expr_id)
                        in phase3.poisoned_exprs
                        or p3_expr_key(cfg.file_id, op.target_expr)
                        in phase3.poisoned_exprs
                    ):
                        continue
                var root_a = _peel_mut_root_sym_and_expr(
                    cfg, op.target_expr, dm, phase3, op.expr_id
                )
                var handled_by_p3 = (
                    phase3.completed
                    and cfg.file_id.is_valid()
                    and p3_expr_key(cfg.file_id, op.expr_id)
                    in phase3.handled_assign_exprs
                )
                _ = _emit_imm_mut_for_root(
                    root_a[0],
                    root_a[1],
                    cfg,
                    phase3,
                    mut_decls,
                    imm_cap_decls,
                    imm_ref_decls,
                    imm_param_decls,
                    mut_syms,
                    imm_cap_syms,
                    imm_ref_syms,
                    imm_param_syms,
                    handled_by_p3,
                    op.span,
                    dm,
                    diag,
                )

            # Phase 5 `E-MUTATE-IMMUTABLE` on `mut self` / `mut_ref` methods and `mut` / `mut_ref` call args
            if (
                op.kind == CfgOpKind.call
                and op.expr_id.is_valid()
                and cfg.file_id.is_valid()
                and p3_expr_key(cfg.file_id, op.expr_id)
                not in phase3.poisoned_exprs
            ):
                if case .some(ci) = phase3.typed_info.call_info.find(
                    p3_expr_key(cfg.file_id, op.expr_id)
                ):
                    var rec_is_mut_ref = (
                        ci.receiver_convention == ArgConvention.ref_arg
                        and _callee_param_is_mut_ref(ci, 0, dm)
                    )
                    if (
                        ci.receiver_expr.is_valid()
                        and (
                            ci.receiver_convention == ArgConvention.mut
                            or rec_is_mut_ref
                        )
                        and p3_expr_key(cfg.file_id, ci.receiver_expr)
                        not in phase3.poisoned_exprs
                    ):
                        var rec_root = _peel_mut_root_sym_and_expr(
                            cfg, ci.receiver_expr, dm, phase3
                        )
                        var rec_res = _emit_imm_mut_for_root(
                            rec_root[0],
                            rec_root[1],
                            cfg,
                            phase3,
                            mut_decls,
                            imm_cap_decls,
                            imm_ref_decls,
                            imm_param_decls,
                            mut_syms,
                            imm_cap_syms,
                            imm_ref_syms,
                            imm_param_syms,
                            False if rec_is_mut_ref else phase3.completed,
                            op.span,
                            dm,
                            diag,
                        )
                        if rec_is_mut_ref and rec_res == 0:
                            _check_non_root_mut_ref_arg(
                                ci.receiver_expr, cfg, phase3, op.span, dm, diag
                            )
                    for ai in range(len(ci.args)):
                        var ca = ci.args[ai].copy()
                        var is_mut_ref_arg = (
                            ca.convention == ArgConvention.ref_arg
                            and _callee_param_is_mut_ref(ci, ca.param_index, dm)
                        )
                        if (
                            ca.convention == ArgConvention.mut
                            or ca.convention == ArgConvention.out
                            or is_mut_ref_arg
                        ) and ca.expr.is_valid():
                            if (
                                p3_expr_key(cfg.file_id, ca.expr)
                                in phase3.poisoned_exprs
                            ):
                                continue
                            var aroot = _peel_mut_root_sym_and_expr(
                                cfg, ca.expr, dm, phase3
                            )
                            var arg_res = _emit_imm_mut_for_root(
                                aroot[0],
                                aroot[1],
                                cfg,
                                phase3,
                                mut_decls,
                                imm_cap_decls,
                                imm_ref_decls,
                                imm_param_decls,
                                mut_syms,
                                imm_cap_syms,
                                imm_ref_syms,
                                imm_param_syms,
                                False if is_mut_ref_arg else phase3.completed,
                                op.span,
                                dm,
                                diag,
                            )
                            if is_mut_ref_arg and arg_res == 0:
                                _check_non_root_mut_ref_arg(
                                    ca.expr, cfg, phase3, op.span, dm, diag
                                )


def _resolve_any_ptr_span_origin_from_expr(
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    depth: Int = 0,
) -> OriginId:
    """Resolves any concrete/parametric `OriginId` from a `Pointer`/`Span`
    expression (including `ImmUntrackedOrigin` / `MutUntrackedOrigin`), peeking
    through `.unsafe_mut_cast[cond]()` and local `var` bindings."""
    if (
        depth > 4
        or not expr_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return OriginId.INVALID
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return OriginId.INVALID
    var uk = dm.files.asts[ast_i].get_expr(u).kind
    match uk:
        case .call(mc_callee, _):
            var mcu = dm.files.asts[ast_i].unwrap_parens(mc_callee)
            if mcu.is_valid():
                var mc_chk = mcu
                var mc_mut_opt = Optional[Bool](None)
                var mcu_k = dm.files.asts[ast_i].get_expr(mcu).kind
                if case .subscript(mcb, mc_args) = mcu_k:
                    mc_chk = dm.files.asts[ast_i].unwrap_parens(mcb)
                    var mav = dm.files.asts[ast_i].view_call_args(mc_args)
                    if len(mav) > 0:
                        mc_mut_opt = _expr_is_const_bool(
                            dm.files.asts[ast_i], mav[0].value
                        )
                if mc_chk.is_valid():
                    var mcc_k = dm.files.asts[ast_i].get_expr(mc_chk).kind
                    if case .attr_ref(mc_recv, mc_sym, _) = mcc_k:
                        if dm.arenas.interner.resolve_ref(
                            mc_sym
                        ) == "unsafe_mut_cast" and _expr_call_or_recv_is_std_gated(
                            cfg.file_id,
                            dm.files.asts[ast_i],
                            u,
                            mc_chk,
                            mc_recv,
                            dm,
                            phase3,
                        ):
                            var rpo = _resolve_any_ptr_span_origin_from_expr(
                                cfg, mc_recv, dm, origins, phase3, depth + 1
                            )
                            if rpo.is_valid():
                                if mc_mut_opt == Optional[Bool](True):
                                    return origins.intern_mut_cast(
                                        rpo, OriginMutability.mut()
                                    )
                                if mc_mut_opt == Optional[Bool](False):
                                    return origins.intern_mut_cast(
                                        rpo, OriginMutability.imm()
                                    )
                                return rpo
        case .decl_ref(sym, _):
            for vi in range(len(cfg.values)):
                if cfg.values[vi].name_sym == sym:
                    if cfg.values[vi].type_id.is_valid():
                        var po = _origin_from_pointer_or_span_type(
                            cfg.values[vi].type_id, dm
                        )
                        if po.is_valid():
                            return po
                    var vd = cfg.values[vi].decl_id
                    if dm.arenas.decls.is_valid_id(
                        vd
                    ) and dm.arenas.decls.has_signature(vd):
                        var po_s = _origin_from_pointer_or_span_type(
                            dm.arenas.decls.get_signature(vd).type_id, dm
                        )
                        if po_s.is_valid():
                            return po_s
            if dm.arenas.decls.is_valid_id(cfg.fn_decl):
                if case .some(ad) = dm.fn_arg_decls.find((cfg.fn_decl, sym)):
                    if dm.arenas.decls.is_valid_id(
                        ad
                    ) and dm.arenas.decls.has_signature(ad):
                        var po_a = _origin_from_pointer_or_span_type(
                            dm.arenas.decls.get_signature(ad).type_id, dm
                        )
                        if po_a.is_valid():
                            return po_a
            for oi in range(len(cfg.ops)):
                if (
                    cfg.ops[oi].kind == CfgOpKind.var_decl
                    and cfg.ops[oi].rhs_expr.is_valid()
                    and cfg.ops[oi].target_expr.is_valid()
                ):
                    var tu = dm.files.asts[ast_i].unwrap_parens(
                        cfg.ops[oi].target_expr
                    )
                    if tu.is_valid():
                        var tuk = dm.files.asts[ast_i].get_expr(tu).kind
                        if case .decl_ref(tsym, _) = tuk:
                            if tsym == sym:
                                var io = _resolve_any_ptr_span_origin_from_expr(
                                    cfg,
                                    cfg.ops[oi].rhs_expr,
                                    dm,
                                    origins,
                                    phase3,
                                    depth + 1,
                                )
                                if io.is_valid():
                                    return io
        case _:
            pass
    if case .some(bcv) = phase3.typed_info.expr_cvalues.find(
        p3_expr_key(cfg.file_id, u)
    ):
        var po2 = _origin_from_pointer_or_span_type(bcv.type_id, dm)
        if po2.is_valid():
            return po2
    return OriginId.INVALID


def _check_ref_return_origins(
    cfg: SemanticCFG,
    imm_cap_decls: Set[DeclId],
    imm_param_decls: Set[DeclId],
    mut_decls: Set[DeclId],
    imm_ref_decls: Set[DeclId],
    imm_cap_syms: Set[UInt32],
    imm_param_syms: Set[UInt32],
    mut_syms: Set[UInt32],
    imm_ref_syms: Set[UInt32],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
):
    """Validates `return expr` statements in `-> ref[ret_oid] T` functions:
    1. Rejects returning rvalue temporaries (`1 + 2`, literals, by-value calls)
       without a memory origin (`P1-3b`).
    2. Rejects returning immutable borrows, `ImmOrigin` refs, or `ImmPointer`/
       `ImmUntrackedOrigin` derefs as `-> ref[MutAnyOrigin]` / `MutUntrackedOrigin`
       / mutable `ref[...]` (`T4B-R1 #2a/2b/2c`).
    3. Rejects returning a local stack `var` as a parametric `-> ref[o]` (`P1-3a`).
    """
    if (
        cfg.is_skipped
        or not cfg.file_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
        or not cfg.return_type.is_valid()
        or Int(cfg.return_type.raw) >= Int(dm.arenas.types.count())
    ):
        return
    var rtc = dm.arenas.types.resolve_canonical(cfg.return_type)
    if not rtc.is_valid() or Int(rtc.raw) >= Int(dm.arenas.types.count()):
        return
    var ret_inner: TypeId
    var ret_oid: OriginId
    if case .ref_type(ri, ro, _) = dm.arenas.types.get(rtc).kind:
        ret_inner = ri
        ret_oid = ro
    else:
        return
    if not ret_oid.is_valid() or Int(ret_oid.raw) >= Int(
        dm.arenas.origins.count()
    ):
        return
    var ast_i = Int(cfg.ast_idx)
    var ret_is_mut = (
        dm.arenas.origins.mutability_of(ret_oid) == OriginMutability.mut()
    )
    var ret_stripped = dm.arenas.origins.strip_mut_cast(ret_oid)
    var ret_is_param_origin = False
    if ret_stripped.is_valid() and Int(ret_stripped.raw) < Int(
        dm.arenas.origins.count()
    ):
        match dm.arenas.origins.get(ret_stripped):
            case .param_decl_ref(_, _) | .param_index_ref(_, _, _):
                ret_is_param_origin = True
            case _:
                pass

    # Build lookup sets for non-param, non-capture, non-ref local `var` bindings
    var local_var_decls = Set[DeclId]()
    var local_var_syms = Set[UInt32]()
    var param_or_ref_syms = Set[UInt32]()
    for vi in range(len(cfg.values)):
        var vm = cfg.values[vi].copy()
        if vm.is_param or vm.is_capture or vm.is_ref_binding:
            if vm.name_sym != 0:
                param_or_ref_syms.add(vm.name_sym)
        else:
            if vm.decl_id.is_valid():
                local_var_decls.add(vm.decl_id)
            if vm.name_sym != 0:
                local_var_syms.add(vm.name_sym)

    for bi in range(len(cfg.blocks)):
        if not cfg.blocks[bi].is_reachable:
            continue
        if case .ret(ret_e, rspan) = cfg.blocks[bi].term:
            if not ret_e.is_valid():
                continue
            if p3_expr_key(cfg.file_id, ret_e) in phase3.poisoned_exprs:
                continue
            var emit_span = rspan if rspan.file.is_valid() else cfg.span
            # Expand ternary `a if c else b` arms (including nested ternaries)
            # so immutable / local / rvalue places smuggled through either arm
            # are checked identically (`R1-GAP-8`).
            var ret_arms = List[ExprId]()
            var ret_work: List[ExprId] = [ret_e]
            var rw_steps = 0
            while len(ret_work) > 0 and rw_steps < 32:
                rw_steps += 1
                var rwe = ret_work.pop()
                if not rwe.is_valid():
                    continue
                if p3_expr_key(cfg.file_id, rwe) in phase3.poisoned_exprs:
                    continue
                var rwu = dm.files.asts[ast_i].unwrap_parens(rwe)
                if not rwu.is_valid():
                    continue
                if case .if_else(then_e, _, else_e) = (
                    dm.files.asts[ast_i].get_expr(rwu).kind
                ):
                    if else_e.is_valid():
                        ret_work.append(else_e)
                    if then_e.is_valid():
                        ret_work.append(then_e)
                else:
                    ret_arms.append(rwu)

            var rai = 0
            while rai < len(ret_arms):
                var u = ret_arms[rai]
                rai += 1
                var uk = dm.files.asts[ast_i].get_expr(u).kind
                # 1. Rvalue temporary without memory origin (`P1-3b`)
                var is_rval_temp = False
                match uk:
                    case (
                        .binary_op(_, _, _)
                        | .unary_op(_, _)
                        | .chained_cmp(_, _)
                        | .int_lit(_, _, _)
                        | .float_lit(_)
                        | .string_lit(_, _)
                        | .bool_lit(_)
                        | .none_lit()
                        | .list_lit(_)
                        | .tuple_lit(_)
                        | .dict_lit(_)
                        | .set_init_lit(_)
                        | .tstring_lit(_, _)
                    ):
                        is_rval_temp = True
                    case .call(c_callee, _):
                        var skip_call_rval = _expr_is_unsafe_origin_cast(
                            cfg.file_id, dm.files.asts[ast_i], u, dm, phase3
                        )
                        if not skip_call_rval:
                            var cu = dm.files.asts[ast_i].unwrap_parens(
                                c_callee
                            )
                            if cu.is_valid():
                                if case .subscript(cb, _) = (
                                    dm.files.asts[ast_i].get_expr(cu).kind
                                ):
                                    cu = dm.files.asts[ast_i].unwrap_parens(cb)
                            if cu.is_valid():
                                var cnm = String("")
                                var recv_for_std = ExprId.INVALID
                                match dm.files.asts[ast_i].get_expr(cu).kind:
                                    case .decl_ref(csym, _):
                                        cnm = String(
                                            dm.arenas.interner.resolve_ref(csym)
                                        )
                                    case .attr_ref(crecv, csym, _):
                                        cnm = String(
                                            dm.arenas.interner.resolve_ref(csym)
                                        )
                                        recv_for_std = crecv
                                    case _:
                                        pass
                                if (
                                    cnm == "__mlir_op"
                                    or cnm == "__get_mvalue_as_litref"
                                ):
                                    skip_call_rval = True
                                elif (
                                    cnm == "rebind"
                                    or cnm == "unsafe_origin_cast"
                                    or cnm == "unsafe_mut_cast"
                                    or cnm == "unsafe_cast"
                                ):
                                    # Strictly std-gated (`AUD-T5-V2` / `REV-T5-B3`)
                                    skip_call_rval = (
                                        _expr_call_or_recv_is_std_gated(
                                            cfg.file_id,
                                            dm.files.asts[ast_i],
                                            u,
                                            cu,
                                            recv_for_std,
                                            dm,
                                            phase3,
                                        )
                                    )
                        if not skip_call_rval:
                            if case .some(
                                ci_r
                            ) = phase3.typed_info.call_info.find(
                                p3_expr_key(cfg.file_id, u)
                            ):
                                var c_ret = TypeId.INVALID
                                var cft = ci_r.callee_fn_type
                                if (
                                    not cft.is_valid()
                                    and dm.arenas.decls.is_valid_id(
                                        ci_r.callee_decl
                                    )
                                    and dm.arenas.decls.has_signature(
                                        ci_r.callee_decl
                                    )
                                ):
                                    cft = dm.arenas.decls.get_signature(
                                        ci_r.callee_decl
                                    ).type_id
                                if cft.is_valid() and Int(cft.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    var cft_c = (
                                        dm.arenas.types.resolve_canonical(cft)
                                    )
                                    if cft_c.is_valid() and Int(
                                        cft_c.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .generator_type(_, g_b, _) = (
                                            dm.arenas.types.get(cft_c).kind
                                        ):
                                            cft_c = dm.arenas.types.resolve_canonical(
                                                g_b
                                            )
                                    if cft_c.is_valid() and Int(
                                        cft_c.raw
                                    ) < Int(dm.arenas.types.count()):
                                        if case .fn_type(_, _, fn_rt, _) = (
                                            dm.arenas.types.get(cft_c).kind
                                        ):
                                            c_ret = dm.arenas.types.resolve_canonical(
                                                fn_rt
                                            )
                                if c_ret.is_valid() and Int(c_ret.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    match dm.arenas.types.get(c_ret).kind:
                                        case (
                                            .ref_type(_, _, _)
                                            | .ref_pack(_, _, _)
                                            | .error_type(_)
                                            | .type_type()
                                            | .non_struct_type()
                                            | .mlir_opaque_type(_)
                                            | .mlir_deferred_type(_)
                                            | .param_decl_type(_)
                                            | .param_index_type(_, _)
                                            | .type_projection(_, _, _)
                                        ):
                                            pass
                                        case _:
                                            is_rval_temp = True
                    case _:
                        pass
                if is_rval_temp:
                    var tname = format_type_short(ret_inner, dm)
                    _ = diag.emit(
                        "E-ORIGIN-MUTABILITY",
                        emit_span,
                        "value of type '"
                        + tname
                        + "' doesn't have a memory origin in return value",
                    )
                    break

                # Peel `.attr_ref` chain down to the innermost base (stopping at
                # `.subscript`, `.decl_ref`, or `.call` because `p[].x` derives
                # its origin/mutability from `p[]`, not from parameter `p`).
                var cur_e = u
                var peel_steps = 0
                while peel_steps < 32 and cur_e.is_valid():
                    cur_e = dm.files.asts[ast_i].unwrap_parens(cur_e)
                    if not cur_e.is_valid():
                        break
                    if case .attr_ref(ab, _, _) = (
                        dm.files.asts[ast_i].get_expr(cur_e).kind
                    ):
                        cur_e = ab
                        peel_steps += 1
                        continue
                    break
                if not cur_e.is_valid():
                    continue

                # 2. Returning immutable place as mutable `-> ref[Mut...]` (`T4B-R1 #2a/2b/2c`)
                if ret_is_mut:
                    var is_imm_ret = False
                    match dm.files.asts[ast_i].get_expr(cur_e).kind:
                        case .subscript(sb, _):
                            var po = _resolve_any_ptr_span_origin_from_expr(
                                cfg, sb, dm, origins, phase3
                            )
                            if po.is_valid() and Int(po.raw) < Int(
                                origins.count()
                            ):
                                if (
                                    origins.mutability_of(po)
                                    == OriginMutability.imm()
                                ):
                                    is_imm_ret = True
                            if not is_imm_ret:
                                if case .some(
                                    sub_cv
                                ) = phase3.typed_info.expr_cvalues.find(
                                    p3_expr_key(cfg.file_id, cur_e)
                                ):
                                    var sc = dm.arenas.types.resolve_canonical(
                                        sub_cv.type_id
                                    )
                                    if sc.is_valid() and Int(sc.raw) < Int(
                                        dm.arenas.types.count()
                                    ):
                                        if case .ref_type(_, sro, _) = (
                                            dm.arenas.types.get(sc).kind
                                        ):
                                            if sro.is_valid() and Int(
                                                sro.raw
                                            ) < Int(dm.arenas.origins.count()):
                                                if (
                                                    dm.arenas.origins.mutability_of(
                                                        sro
                                                    )
                                                    == OriginMutability.imm()
                                                ):
                                                    is_imm_ret = True
                        case .decl_ref(rsym, _):
                            var rd = DeclId.INVALID
                            if case .some(
                                rd_f
                            ) = phase3.typed_info.expr_ref_decls.find(
                                p3_expr_key(cfg.file_id, cur_e)
                            ):
                                rd = rd_f
                            if rd.is_valid():
                                if rd in mut_decls:
                                    pass
                                elif (
                                    rd in imm_param_decls
                                    or rd in imm_ref_decls
                                    or rd in imm_cap_decls
                                ):
                                    is_imm_ret = True
                            elif rsym != 0:
                                if rsym in mut_syms:
                                    pass
                                elif (
                                    rsym in imm_param_syms
                                    or rsym in imm_ref_syms
                                    or rsym in imm_cap_syms
                                ):
                                    is_imm_ret = True
                        case .call(_, _):
                            if case .some(
                                ccv
                            ) = phase3.typed_info.expr_cvalues.find(
                                p3_expr_key(cfg.file_id, cur_e)
                            ):
                                var cc = dm.arenas.types.resolve_canonical(
                                    ccv.type_id
                                )
                                if cc.is_valid() and Int(cc.raw) < Int(
                                    dm.arenas.types.count()
                                ):
                                    if case .ref_type(_, cro, _) = (
                                        dm.arenas.types.get(cc).kind
                                    ):
                                        if cro.is_valid() and Int(
                                            cro.raw
                                        ) < Int(dm.arenas.origins.count()):
                                            if (
                                                dm.arenas.origins.mutability_of(
                                                    cro
                                                )
                                                == OriginMutability.imm()
                                            ):
                                                is_imm_ret = True
                        case _:
                            pass
                    if is_imm_ret:
                        _ = diag.emit(
                            "E-ORIGIN-MUTABILITY",
                            emit_span,
                            "cannot return immutable reference as mutable '"
                            + format_origin_in(ret_oid, origins, dm)
                            + "'",
                        )
                        break

                # 3. Returning stack local `var` as parametric `-> ref[o]` (`P1-3a`)
                if ret_is_param_origin:
                    if case .decl_ref(lsym, _) = (
                        dm.files.asts[ast_i].get_expr(cur_e).kind
                    ):
                        var is_local_stack = False
                        var lrd = DeclId.INVALID
                        if case .some(
                            lrd_f
                        ) = phase3.typed_info.expr_ref_decls.find(
                            p3_expr_key(cfg.file_id, cur_e)
                        ):
                            lrd = lrd_f
                        if lrd.is_valid():
                            if lrd in local_var_decls:
                                is_local_stack = True
                        elif (
                            lsym != 0
                            and lsym in local_var_syms
                            and lsym not in param_or_ref_syms
                        ):
                            is_local_stack = True
                        if is_local_stack:
                            var lnm = String(
                                dm.arenas.interner.resolve_ref(lsym)
                            ) if lsym != 0 else String("<local>")
                            _ = diag.emit(
                                "E-ORIGIN-MUTABILITY",
                                emit_span,
                                "cannot return reference with incompatible"
                                " origin: 'origin_of("
                                + lnm
                                + ")' vs '"
                                + format_origin_in(ret_oid, origins, dm)
                                + "'",
                            )
                            break


def _populate_cfg_fn_metadata(
    mut cfg: SemanticCFG,
    fn_decl: DeclId,
    dd_idx: UInt32,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
):
    var ast_i = Int(cfg.ast_idx)
    var dd = dm.files.asts[ast_i].get_def_decl(dd_idx)
    cfg.span = dd.span
    if dm.arenas.decls.is_valid_id(fn_decl):
        var sym = dm.arenas.decls.get_entry(fn_decl).name_sym
        if sym != 0:
            var nm = dm.arenas.interner.resolve_ref(sym)
            if nm == "__init__":
                cfg.is_init = True
    cfg.fn_raises = dd.sig.is_raising
    # Check signature `FnMetadata` for `MOCO-4470` (`raises Never`) and `return_type`
    if dm.arenas.decls.is_valid_id(fn_decl) and dm.arenas.decls.has_signature(
        fn_decl
    ):
        var ft = dm.arenas.types.resolve_canonical(
            dm.arenas.decls.get_signature(fn_decl).type_id
        )
        if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
            if case .generator_type(_, gb, _) = dm.arenas.types.get(ft).kind:
                ft = dm.arenas.types.resolve_canonical(gb)
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                if case .fn_type(_, _, ret_t, midx) = dm.arenas.types.get(
                    ft
                ).kind:
                    cfg.return_type = ret_t
                    if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                        var fm = dm.arenas.types.fn_metadata(midx)
                        cfg.error_type = fm.error_type
                        cfg.fn_raises = is_effectively_raising_readonly(fm, dm)

    # G7 / M4: Detect named `out` parameter (including `__init__(out self)`) directly from `AstDefDecl.sig.args`
    var av = dm.files.asts[ast_i].view_params(dd.sig.args)
    for i in range(len(av)):
        if av[i].convention == AstArgConvention.out:
            cfg.has_named_out = True
            cfg.named_out_sym = av[i].name_sym
            break

    # Populate `cfg.values` from Phase 3 `fn_local_bindings` + `closure_captures`
    var seen_syms = Set[UInt32]()
    if case .some(blist) = phase3.typed_info.fn_local_bindings.find(fn_decl):
        for i in range(len(blist)):
            var b = blist[i].copy()
            if b.is_named_out:
                cfg.has_named_out = True
                cfg.named_out_sym = b.name_sym
            _ = cfg.alloc_value(
                CfgValueMeta(
                    CfgValueId.INVALID,
                    b.decl_id,
                    b.name_sym,
                    b.type_id,
                    b.origin,
                    b.convention,
                    b.is_param,
                    b.is_named_out,
                    b.is_ref_binding,
                    b.is_immutable,
                    False,
                    b.span,
                )
            )
            if b.name_sym != 0:
                seen_syms.add(b.name_sym)

    # Also add AST args not present in Phase 3 bindings (fallback when Phase 3 disabled)
    for i in range(len(av)):
        if av[i].name_sym != 0 and av[i].name_sym not in seen_syms:
            var is_imm = (
                av[i].convention == AstArgConvention.imm
                or av[i].convention == AstArgConvention.read_deprecated
                or av[i].convention == AstArgConvention.unspecified
            )
            var is_ref = av[i].convention == AstArgConvention.ref_arg
            var is_out = av[i].convention == AstArgConvention.out
            _ = cfg.alloc_value(
                CfgValueMeta(
                    CfgValueId.INVALID,
                    DeclId.INVALID,
                    av[i].name_sym,
                    TypeId.INVALID,
                    OriginId.INVALID,
                    ArgConvention.out if is_out else (
                        ArgConvention.ref_arg if is_ref else (
                            ArgConvention.imm if is_imm else ArgConvention.mut
                        )
                    ),
                    True,
                    is_out,
                    is_ref,
                    is_imm,
                    False,
                    av[i].span,
                )
            )
            seen_syms.add(av[i].name_sym)

    # Populate closure captures from Phase 3 `closure_captures` + AST `{...}`
    var cap_syms_added = Set[UInt32]()
    if case .some(clist) = phase3.typed_info.closure_captures.find(fn_decl):
        for i in range(len(clist)):
            var c = clist[i].copy()
            var is_imm_c = c.convention == ArgConvention.imm
            _ = cfg.alloc_value(
                CfgValueMeta(
                    CfgValueId.INVALID,
                    c.captured_decl,
                    c.name_sym,
                    c.type_id,
                    c.origin,
                    c.convention,
                    False,
                    False,
                    c.convention == ArgConvention.ref_arg,
                    is_imm_c,
                    True,
                    c.span,
                )
            )
            if c.name_sym != 0:
                cap_syms_added.add(c.name_sym)
    var cap_v = dm.files.asts[ast_i].view_captures(dd.sig.captures)
    for i in range(len(cap_v)):
        if cap_v[i].name_sym != 0 and cap_v[i].name_sym not in cap_syms_added:
            var is_imm_c = (
                cap_v[i].convention == AstCaptureConv.imm
                or cap_v[i].convention == AstCaptureConv.read_deprecated
                or (
                    cap_v[i].convention == AstCaptureConv.unspecified
                    and (
                        dd.sig.default_capture == AstCaptureConv.imm
                        or dd.sig.default_capture
                        == AstCaptureConv.read_deprecated
                        or dd.sig.default_capture == AstCaptureConv.unspecified
                    )
                )
            )
            _ = cfg.alloc_value(
                CfgValueMeta(
                    CfgValueId.INVALID,
                    DeclId.INVALID,
                    cap_v[i].name_sym,
                    TypeId.INVALID,
                    OriginId.INVALID,
                    ArgConvention.imm if is_imm_c else ArgConvention.mut,
                    False,
                    False,
                    cap_v[i].convention == AstCaptureConv.ref_cap,
                    is_imm_c,
                    True,
                    cap_v[i].span,
                )
            )


def _populate_cfg_lambda_metadata(
    mut cfg: SemanticCFG,
    lam_e: ExprId,
    lsig: AstFnSignature,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
):
    """Populates `cfg.values` for a lambda from `lsig.args`, Phase 3 `lambda_captures`,
    and AST `lsig.captures` (including explicit `{imm c}` and default `{imm}` captures).
    """
    var ast_i = Int(cfg.ast_idx)
    var seen_arg_syms = Set[UInt32]()
    var av = dm.files.asts[ast_i].view_params(lsig.args)
    for i in range(len(av)):
        if av[i].name_sym != 0 and av[i].name_sym not in seen_arg_syms:
            var is_imm = (
                av[i].convention == AstArgConvention.imm
                or av[i].convention == AstArgConvention.read_deprecated
                or av[i].convention == AstArgConvention.unspecified
            )
            var is_ref = av[i].convention == AstArgConvention.ref_arg
            var is_out = av[i].convention == AstArgConvention.out
            _ = cfg.alloc_value(
                CfgValueMeta(
                    CfgValueId.INVALID,
                    DeclId.INVALID,
                    av[i].name_sym,
                    TypeId.INVALID,
                    OriginId.INVALID,
                    ArgConvention.out if is_out else (
                        ArgConvention.ref_arg if is_ref else (
                            ArgConvention.imm if is_imm else ArgConvention.mut
                        )
                    ),
                    True,
                    is_out,
                    is_ref,
                    is_imm,
                    False,
                    av[i].span,
                )
            )
            seen_arg_syms.add(av[i].name_sym)

    var cap_syms_added = Set[UInt32]()
    if cfg.file_id.is_valid() and lam_e.is_valid():
        if case .some(clist) = phase3.typed_info.lambda_captures.find(
            p3_expr_key(cfg.file_id, lam_e)
        ):
            for i in range(len(clist)):
                var c = clist[i].copy()
                if c.name_sym != 0 and c.name_sym in seen_arg_syms:
                    continue
                var is_imm_c = c.convention == ArgConvention.imm or (
                    c.convention == ArgConvention.ref_arg
                    and c.origin.is_valid()
                    and Int(c.origin.raw) < Int(dm.arenas.origins.count())
                    and dm.arenas.origins.mutability_of(c.origin)
                    == OriginMutability.imm()
                )
                _ = cfg.alloc_value(
                    CfgValueMeta(
                        CfgValueId.INVALID,
                        c.captured_decl,
                        c.name_sym,
                        c.type_id,
                        c.origin,
                        c.convention,
                        False,
                        False,
                        c.convention == ArgConvention.ref_arg,
                        is_imm_c,
                        True,
                        c.span,
                    )
                )
                if c.name_sym != 0:
                    cap_syms_added.add(c.name_sym)

    var cap_v = dm.files.asts[ast_i].view_captures(lsig.captures)
    for i in range(len(cap_v)):
        var csym = cap_v[i].name_sym
        if (
            csym != 0
            and csym not in cap_syms_added
            and csym not in seen_arg_syms
        ):
            var is_imm_c = (
                cap_v[i].convention == AstCaptureConv.imm
                or cap_v[i].convention == AstCaptureConv.read_deprecated
                or (
                    cap_v[i].convention == AstCaptureConv.unspecified
                    and (
                        lsig.default_capture == AstCaptureConv.imm
                        or lsig.default_capture
                        == AstCaptureConv.read_deprecated
                        or lsig.default_capture == AstCaptureConv.unspecified
                    )
                )
            )
            _ = cfg.alloc_value(
                CfgValueMeta(
                    CfgValueId.INVALID,
                    DeclId.INVALID,
                    csym,
                    TypeId.INVALID,
                    OriginId.INVALID,
                    ArgConvention.imm if is_imm_c else ArgConvention.mut,
                    False,
                    False,
                    cap_v[i].convention == AstCaptureConv.ref_cap,
                    is_imm_c,
                    True,
                    cap_v[i].span,
                )
            )
            cap_syms_added.add(csym)


def build_stmt_fn_map(dm: DeclMaterializer) -> Dict[UInt64, DeclId]:
    """Builds an O(1) `(file_id << 32) | stmt_id -> DeclId` map for `fn_decl`s.
    """
    var m = Dict[UInt64, DeclId]()
    for kv in dm.decl_ast_ref.items():
        var d = kv.key
        if dm.arenas.decls.is_valid_id(d):
            if dm.arenas.decls.get_entry(d).kind == DeclKind.fn_decl:
                m[phase4_stmt_key(kv.value[0], kv.value[1])] = d
    return m^


def lower_fn_and_nested_cfgs(
    root_fn_decl: DeclId,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    phase4: Phase4Summary,
    stmt_fn_map: Dict[UInt64, DeclId],
    mut out_cfgs: List[SemanticCFG],
    emit_cf_diags: Bool = True,
    cancel: CancelToken = CancelToken.none(),
):
    """Lowers `root_fn_decl` and all nested `def` closures / `lambda`s into separate
    `SemanticCFG`s (each with fresh empty `loop_stack` & `try_stack`), computes `DomTree`,
    and runs M5a CF parity checks.
    """
    if cancel.is_cancelled():
        return
    var work = List[Tuple[DeclId, StmtId]]()
    if case .some(aref) = dm.decl_ast_ref.find(root_fn_decl):
        work.append((root_fn_decl, aref[1]))
    else:
        return

    var seen_fns = Set[DeclId]()
    while len(work) > 0:
        if cancel.is_cancelled():
            return
        var item = work.pop()
        var fn_d = item[0]
        var fn_sid = item[1]
        if not dm.arenas.decls.is_valid_id(fn_d) or fn_d in seen_fns:
            continue
        seen_fns.add(fn_d)
        var fe = dm.arenas.decls.get_entry(fn_d).copy()
        if (
            fe.source_kind != DeclOriginSource.mojo_source
            or fe.is_erroneous
            or fn_d in phase3.typed_info.poisoned_decls
        ):
            continue
        var fid = FileId.INVALID
        if case .some(aref) = dm.decl_ast_ref.find(fn_d):
            fid = aref[0]
            fn_sid = aref[1]
        if not fid.is_valid() or not dm.files.has_file(fid):
            continue
        var ai = dm.files.entries[Int(fid.raw)].ast_idx
        if ai == 0xFFFF_FFFF or Int(ai) >= len(dm.files.asts):
            continue
        var sk = dm.files.asts[Int(ai)].get_stmt(fn_sid).kind
        var dd_idx: UInt32
        if case .def_decl(di) = sk:
            dd_idx = di
        else:
            continue
        var dd = dm.files.asts[Int(ai)].get_def_decl(dd_idx)

        var builder = LowerSemanticCF(fn_d, fid, ai, dd.span, emit_cf_diags)
        if _is_abstract_trait_or_extern_stub(
            fn_d, dm.files.asts[Int(ai)], dd.decorators, dd.body, dm
        ):
            builder.cfg.is_skipped = True
            out_cfgs.append(builder.cfg.copy())
            continue

        _populate_cfg_fn_metadata(builder.cfg, fn_d, dd_idx, dm, phase3)
        builder.cfg.entry = builder.cfg.alloc_block()
        builder.cur_bb = builder.cfg.entry
        builder._lower_stmt_span(dd.body, dm, sealed, diag, phase3, phase4)

        # Resolve nested `def` decl IDs in O(1) via `stmt_fn_map` & backfill `closure_create` ops
        for ni in range(len(builder.nested_def_sids)):
            var nsid = builder.nested_def_sids[ni][0]
            var cop_id = builder.nested_def_sids[ni][1]
            if case .some(nd) = stmt_fn_map.find(phase4_stmt_key(fid, nsid)):
                if cop_id.is_valid() and Int(cop_id.raw) < len(builder.cfg.ops):
                    builder.cfg.ops[Int(cop_id.raw)].target_decl = nd
                    ref nd_ops = builder.cfg.decl_def_ops.setdefault(
                        nd, List[CfgOpId]()
                    )
                    nd_ops.append(cop_id)
                work.append((nd, nsid))

        compute_reachability_and_domtree(builder.cfg)

        if emit_cf_diags:
            _check_cfg_cf_parity(builder.cfg, dm, sealed, origins, diag, phase3)

        # Lower any lambdas inside this function as separate `SemanticCFG`s
        var lams = builder.pending_lambdas.copy()
        out_cfgs.append(builder.cfg.copy())
        var li = 0
        while li < len(lams):
            var lam_e = lams[li][0]
            var lam_sig_idx = lams[li][1]
            var lam_body_e = lams[li][2]
            li += 1
            var lsig = dm.files.asts[Int(ai)].get_fn_sig(lam_sig_idx)
            var lbuilder = LowerSemanticCF(
                DeclId.INVALID, fid, ai, lsig.span, emit_cf_diags
            )
            lbuilder.cfg.is_lambda = True
            lbuilder.cfg.lambda_expr = lam_e
            lbuilder.cfg.fn_raises = lsig.is_raising
            var lam_meta_resolved = False
            if fid.is_valid() and lam_e.is_valid():
                if case .some(lam_cv) = phase3.typed_info.expr_cvalues.find(
                    p3_expr_key(fid, lam_e)
                ):
                    var lam_ft = dm.arenas.types.resolve_canonical(
                        lam_cv.type_id
                    )
                    if lam_ft.is_valid() and Int(lam_ft.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .generator_type(_, lgb, _) = (
                            dm.arenas.types.get(lam_ft).kind
                        ):
                            lam_ft = dm.arenas.types.resolve_canonical(lgb)
                    if lam_ft.is_valid() and Int(lam_ft.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .fn_type(_, _, lret_t, lmidx) = (
                            dm.arenas.types.get(lam_ft).kind
                        ):
                            lbuilder.cfg.return_type = lret_t
                            if Int(lmidx) < len(
                                dm.arenas.types._fn_metadata_pool
                            ):
                                var lfm = dm.arenas.types.fn_metadata(lmidx)
                                lbuilder.cfg.error_type = lfm.error_type
                                lbuilder.cfg.fn_raises = (
                                    is_effectively_raising_readonly(lfm, dm)
                                )
                                lam_meta_resolved = True
            if (
                not lam_meta_resolved
                and lsig.is_raising
                and lsig.error_type.is_valid()
            ):
                var leu = dm.files.asts[Int(ai)].unwrap_parens(lsig.error_type)
                if leu.is_valid():
                    if case .decl_ref(esym_l, _) = (
                        dm.files.asts[Int(ai)].get_expr(leu).kind
                    ):
                        if (
                            StdSymbols.classify_sym(esym_l, dm.arenas.interner)[
                                0
                            ]
                            == StdSymbolKind.never
                        ):
                            lbuilder.cfg.fn_raises = False
            _populate_cfg_lambda_metadata(lbuilder.cfg, lam_e, lsig, dm, phase3)
            lbuilder.cfg.entry = lbuilder.cfg.alloc_block()
            lbuilder.cur_bb = lbuilder.cfg.entry
            lbuilder._lower_expr_ops(
                lam_body_e,
                StmtId.INVALID,
                dm,
                sealed,
                diag,
                phase3,
                phase4,
            )
            if lbuilder.cur_bb.is_valid():
                lbuilder.cfg.terminate(
                    lbuilder.cur_bb, CfgTerminator.ret(lam_body_e, lsig.span)
                )
            for nli in range(len(lbuilder.pending_lambdas)):
                lams.append(lbuilder.pending_lambdas[nli])
            compute_reachability_and_domtree(lbuilder.cfg)
            if emit_cf_diags:
                _check_cfg_cf_parity(
                    lbuilder.cfg, dm, sealed, origins, diag, phase3
                )
            out_cfgs.append(lbuilder.cfg.copy())


def _expr_call_or_recv_is_std_gated(
    file_id: FileId,
    ast: FileAstArena,
    call_expr: ExprId,
    callee_head_expr: ExprId,
    recv_expr: ExprId,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> Bool:
    """Strictly verifies that a call (`rebind`, `unsafe_origin_cast`,
    `unsafe_mut_cast`, `unsafe_cast`) resolves via `call_info`, `expr_ref_decls`,
    or its receiver's struct type to a `std` package declaration (`AUD-T5-V2`).
    Never matches user-defined functions or methods with the same name."""
    if not file_id.is_valid():
        return False
    if call_expr.is_valid():
        if case .some(ci) = phase3.typed_info.call_info.find(
            p3_expr_key(file_id, call_expr)
        ):
            if ci.callee_decl.is_valid():
                var cd = unwrap_import_decl_cached(
                    dm.arenas.decls,
                    dm.import_resolved_target,
                    ci.callee_decl,
                )
                return dm.arenas.decls.is_valid_id(
                    cd
                ) and dm.is_std_package_decl(cd)
    if callee_head_expr.is_valid():
        if case .some(rd_raw) = phase3.typed_info.expr_ref_decls.find(
            p3_expr_key(file_id, callee_head_expr)
        ):
            var rd = unwrap_import_decl_cached(
                dm.arenas.decls,
                dm.import_resolved_target,
                rd_raw,
            )
            return dm.arenas.decls.is_valid_id(rd) and dm.is_std_package_decl(
                rd
            )
    if recv_expr.is_valid():
        var recv_u = ast.unwrap_parens(recv_expr)
        if recv_u.is_valid():
            if case .some(rcv) = phase3.typed_info.expr_cvalues.find(
                p3_expr_key(file_id, recv_u)
            ):
                if rcv.type_id.is_valid():
                    var rct = dm.arenas.types.resolve_canonical(rcv.type_id)
                    if rct.is_valid() and Int(rct.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .ref_type(inner_t, _, _) = dm.arenas.types.get(
                            rct
                        ).kind:
                            rct = dm.arenas.types.resolve_canonical(inner_t)
                    if rct.is_valid() and Int(rct.raw) < Int(
                        dm.arenas.types.count()
                    ):
                        if case .struct_type(rsd_raw, _) = dm.arenas.types.get(
                            rct
                        ).kind:
                            var rsd = unwrap_import_decl_cached(
                                dm.arenas.decls,
                                dm.import_resolved_target,
                                rsd_raw,
                            )
                            return dm.arenas.decls.is_valid_id(
                                rsd
                            ) and dm.is_std_package_decl(rsd)
    return False


def _expr_is_unsafe_origin_cast(
    file_id: FileId,
    ast: FileAstArena,
    expr_id: ExprId,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> Bool:
    """True when `expr_id` is an explicit stdlib `.unsafe_origin_cast[...]` call
    (does NOT exempt `.unsafe_mut_cast[...]` which preserves underlying `AnyOrigin`,
    and NEVER matches user-defined `.unsafe_origin_cast` methods).
    """
    if not expr_id.is_valid():
        return False
    var u = ast.unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    var target = u
    if case .subscript(sb, _) = ast.get_expr(u).kind:
        target = ast.unwrap_parens(sb)
    if target.is_valid():
        if case .call(callee, _) = ast.get_expr(target).kind:
            var cu = ast.unwrap_parens(callee)
            if cu.is_valid():
                var check_e = cu
                if case .subscript(cb, _) = ast.get_expr(cu).kind:
                    check_e = ast.unwrap_parens(cb)
                if check_e.is_valid():
                    if case .attr_ref(recv_e, msym, _) = ast.get_expr(
                        check_e
                    ).kind:
                        var mn = dm.arenas.interner.resolve_ref(msym)
                        if mn == "unsafe_origin_cast":
                            if file_id.is_valid():
                                if case .some(ci) = (
                                    phase3.typed_info.call_info.find(
                                        p3_expr_key(file_id, target)
                                    )
                                ):
                                    if ci.callee_decl.is_valid():
                                        var cd = unwrap_import_decl_cached(
                                            dm.arenas.decls,
                                            dm.import_resolved_target,
                                            ci.callee_decl,
                                        )
                                        return dm.arenas.decls.is_valid_id(
                                            cd
                                        ) and dm.is_std_package_decl(cd)
                                if case .some(rd_raw) = (
                                    phase3.typed_info.expr_ref_decls.find(
                                        p3_expr_key(file_id, check_e)
                                    )
                                ):
                                    var rd = unwrap_import_decl_cached(
                                        dm.arenas.decls,
                                        dm.import_resolved_target,
                                        rd_raw,
                                    )
                                    return dm.arenas.decls.is_valid_id(
                                        rd
                                    ) and dm.is_std_package_decl(rd)
                                var recv_u = ast.unwrap_parens(recv_e)
                                if recv_u.is_valid():
                                    if case .some(rcv) = (
                                        phase3.typed_info.expr_cvalues.find(
                                            p3_expr_key(file_id, recv_u)
                                        )
                                    ):
                                        if rcv.type_id.is_valid():
                                            var rct = dm.arenas.types.resolve_canonical(
                                                rcv.type_id
                                            )
                                            if rct.is_valid() and Int(
                                                rct.raw
                                            ) < Int(dm.arenas.types.count()):
                                                if case .ref_type(
                                                    inner_t, _, _
                                                ) = dm.arenas.types.get(
                                                    rct
                                                ).kind:
                                                    rct = dm.arenas.types.resolve_canonical(
                                                        inner_t
                                                    )
                                            if rct.is_valid() and Int(
                                                rct.raw
                                            ) < Int(dm.arenas.types.count()):
                                                if case .struct_type(
                                                    rsd_raw, _
                                                ) = dm.arenas.types.get(
                                                    rct
                                                ).kind:
                                                    var rsd = unwrap_import_decl_cached(
                                                        dm.arenas.decls,
                                                        dm.import_resolved_target,
                                                        rsd_raw,
                                                    )
                                                    return dm.arenas.decls.is_valid_id(
                                                        rsd
                                                    ) and dm.is_std_package_decl(
                                                        rsd
                                                    )
                            var no_std_loaded = (
                                dm.pg.disable_prebuilt_packages
                                or (
                                    len(dm.pg.auto_import_dirs) == 0
                                    and len(dm.pg.mojoc_package_populated) == 0
                                )
                            )
                            return no_std_loaded
    return False


def _origin_from_pointer_or_span_type(
    tid: TypeId, dm: DeclMaterializer
) -> OriginId:
    var ct = dm.arenas.types.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(dm.arenas.types.count()):
        return OriginId.INVALID
    if case .struct_type(sd_raw, pspan) = dm.arenas.types.get(ct).kind:
        var sd = unwrap_import_decl_cached(
            dm.arenas.decls, dm.import_resolved_target, sd_raw
        )
        if dm.arenas.decls.is_valid_id(sd) and dm.is_std_package_decl(sd):
            var sk = dm.arenas.std_symbols.kind_of_decl_or_unmounted_mock(
                sd, dm.arenas.decls, dm.arenas.interner
            )
            if StdSymbols.is_pointer_or_span_kind(sk):
                var pv = dm.arenas.types.param_slice_view(pspan)
                for i in range(len(pv)):
                    var pe = pv[i]
                    if pe.is_valid() and Int(pe.raw) < len(
                        dm.arenas.param_exprs.nodes
                    ):
                        match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                            case .value(v):
                                if case .some(ov) = extract_origin_from_pvalue(
                                    dm.arenas,
                                    dm.pg,
                                    dm.import_resolved_target,
                                    v,
                                ):
                                    return ov
                            case .param_decl_ref(pd, _):
                                if dm.arenas.decls.is_valid_id(
                                    pd
                                ) and dm.arenas.decls.has_body(pd):
                                    if case .some(acv) = (
                                        dm.arenas.decls.get_body(
                                            pd
                                        ).comptime_value
                                    ):
                                        if case .some(
                                            ov2
                                        ) = extract_origin_from_pvalue(
                                            dm.arenas,
                                            dm.pg,
                                            dm.import_resolved_target,
                                            acv,
                                        ):
                                            return ov2
                            case _:
                                pass
    return OriginId.INVALID


def _any_origin_from_ptr_span_type(
    tid: TypeId, dm: DeclMaterializer
) -> OriginId:
    var po = _origin_from_pointer_or_span_type(tid, dm)
    if po.is_valid():
        var po_s = dm.arenas.origins.strip_mut_cast(po)
        if po_s.is_valid() and Int(po_s.raw) < Int(dm.arenas.origins.count()):
            if case .any_origin(_) = dm.arenas.origins.get(po_s):
                return po
    return OriginId.INVALID


def _resolve_ptr_span_origin_from_expr(
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    depth: Int = 0,
) -> OriginId:
    """Resolves the origin parameter of a `Pointer`/`Span` expression, peeking through
    `.unsafe_mut_cast[cond]()` (which preserves `AnyOrigin`) and local `var` bindings.
    """
    if (
        depth > 4
        or not expr_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return OriginId.INVALID
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return OriginId.INVALID
    var uk = dm.files.asts[ast_i].get_expr(u).kind
    match uk:
        case .call(mc_callee, _):
            var mcu = dm.files.asts[ast_i].unwrap_parens(mc_callee)
            if mcu.is_valid():
                var mc_chk = mcu
                var mc_mut_opt = Optional[Bool](None)
                var mcu_k = dm.files.asts[ast_i].get_expr(mcu).kind
                if case .subscript(mcb, mc_args) = mcu_k:
                    mc_chk = dm.files.asts[ast_i].unwrap_parens(mcb)
                    var mav = dm.files.asts[ast_i].view_call_args(mc_args)
                    if len(mav) > 0:
                        mc_mut_opt = _expr_is_const_bool(
                            dm.files.asts[ast_i], mav[0].value
                        )
                if mc_chk.is_valid():
                    var mcc_k = dm.files.asts[ast_i].get_expr(mc_chk).kind
                    if case .attr_ref(mc_recv, mc_sym, _) = mcc_k:
                        if dm.arenas.interner.resolve_ref(
                            mc_sym
                        ) == "unsafe_mut_cast" and _expr_call_or_recv_is_std_gated(
                            cfg.file_id,
                            dm.files.asts[ast_i],
                            u,
                            mc_chk,
                            mc_recv,
                            dm,
                            phase3,
                        ):
                            var rpo = _resolve_ptr_span_origin_from_expr(
                                cfg, mc_recv, dm, origins, phase3, depth + 1
                            )
                            if rpo.is_valid():
                                if mc_mut_opt == Optional[Bool](True):
                                    return origins.intern_mut_cast(
                                        rpo, OriginMutability.mut()
                                    )
                                if mc_mut_opt == Optional[Bool](False):
                                    return origins.intern_mut_cast(
                                        rpo, OriginMutability.imm()
                                    )
                                return rpo
        case .decl_ref(sym, _):
            for vi in range(len(cfg.values)):
                if cfg.values[vi].name_sym == sym:
                    if cfg.values[vi].type_id.is_valid():
                        var po = _any_origin_from_ptr_span_type(
                            cfg.values[vi].type_id, dm
                        )
                        if po.is_valid():
                            return po
                    var vd = cfg.values[vi].decl_id
                    if dm.arenas.decls.is_valid_id(
                        vd
                    ) and dm.arenas.decls.has_signature(vd):
                        var po_s = _any_origin_from_ptr_span_type(
                            dm.arenas.decls.get_signature(vd).type_id, dm
                        )
                        if po_s.is_valid():
                            return po_s
            if dm.arenas.decls.is_valid_id(cfg.fn_decl):
                if case .some(ad) = dm.fn_arg_decls.find((cfg.fn_decl, sym)):
                    if dm.arenas.decls.is_valid_id(
                        ad
                    ) and dm.arenas.decls.has_signature(ad):
                        var po_a = _any_origin_from_ptr_span_type(
                            dm.arenas.decls.get_signature(ad).type_id, dm
                        )
                        if po_a.is_valid():
                            return po_a
            for oi in range(len(cfg.ops)):
                if (
                    cfg.ops[oi].kind == CfgOpKind.var_decl
                    and cfg.ops[oi].rhs_expr.is_valid()
                    and cfg.ops[oi].target_expr.is_valid()
                ):
                    var tu = dm.files.asts[ast_i].unwrap_parens(
                        cfg.ops[oi].target_expr
                    )
                    if tu.is_valid():
                        var tuk = dm.files.asts[ast_i].get_expr(tu).kind
                        if case .decl_ref(tsym, _) = tuk:
                            if tsym == sym:
                                var io = _resolve_ptr_span_origin_from_expr(
                                    cfg,
                                    cfg.ops[oi].rhs_expr,
                                    dm,
                                    origins,
                                    phase3,
                                    depth + 1,
                                )
                                if io.is_valid():
                                    return io
        case _:
            pass
    if case .some(bcv) = phase3.typed_info.expr_cvalues.find(
        p3_expr_key(cfg.file_id, u)
    ):
        var po_any = _any_origin_from_ptr_span_type(bcv.type_id, dm)
        if po_any.is_valid():
            return po_any
        var po2 = _origin_from_pointer_or_span_type(bcv.type_id, dm)
        if po2.is_valid():
            return po2
    return OriginId.INVALID


def _resolve_expr_origin_for_ref_conv(
    cfg: SemanticCFG,
    expr_id: ExprId,
    val_origins: Dict[UInt32, OriginId],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
) -> OriginId:
    """Resolves the source `OriginId` of an expression participating in a raw `!lit.ref` conversion.
    """
    if not expr_id.is_valid() or not dm.files.has_file(cfg.file_id):
        return OriginId.INVALID
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return OriginId.INVALID
    if _expr_is_unsafe_origin_cast(
        cfg.file_id, dm.files.asts[ast_i], u, dm, phase3
    ):
        return OriginId.INVALID
    var cv_opt = phase3.typed_info.expr_cvalues.find(
        p3_expr_key(cfg.file_id, u)
    )
    if cv_opt:
        var cv = cv_opt.value().copy()
        if cv.origin.is_valid() and Int(cv.origin.raw) < Int(origins.count()):
            var st = origins.strip_mut_cast(cv.origin)
            match origins.get(st):
                case .any_origin(_) | .comptime_origin(_):
                    return cv.origin
                case _:
                    pass
        if cv.is_comptime or cv.category == ValueCategory.pvalue:
            return origins.intern_comptime_origin(OriginMutability.imm())
    match dm.files.asts[ast_i].get_expr(u).kind:
        case .decl_ref(sym, _):
            if case .some(vo) = val_origins.find(sym):
                if vo.is_valid():
                    return vo
            if case .some(rd) = phase3.typed_info.expr_ref_decls.find(
                p3_expr_key(cfg.file_id, u)
            ):
                if (
                    dm.arenas.decls.is_valid_id(rd)
                    and dm.arenas.decls.get_entry(rd).kind
                    == DeclKind.alias_decl
                ):
                    return origins.intern_comptime_origin(
                        OriginMutability.imm()
                    )
        case .subscript(sb, _):
            var po = _resolve_ptr_span_origin_from_expr(
                cfg, sb, dm, origins, phase3
            )
            if po.is_valid():
                return po
        case _:
            pass
    if cv_opt:
        return cv_opt.value().origin
    return OriginId.INVALID


def collect_cfg_unsafe_ref_conversions(
    cfgs: List[SemanticCFG],
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut origins: OriginArena,
    phase3: Phase3Summary,
) -> List[UnsafeRefConvSite]:
    """Phase 5 CFG scan detecting unsafe raw `!lit.ref` origin conversions (`07` §2.4, G9).

    Checks `return expr` in `-> ref[ret_oid] T` functions and call arguments bound to
    callee `ref[param_oid]` parameters (substituting explicit origin params).
    """
    var out = List[UnsafeRefConvSite]()
    for ci_cfg in range(len(cfgs)):
        ref cfg = cfgs[ci_cfg]
        if (
            cfg.is_skipped
            or not cfg.file_id.is_valid()
            or not dm.files.has_file(cfg.file_id)
        ):
            continue
        var ast_i = Int(cfg.ast_idx)
        var val_origins = Dict[UInt32, OriginId]()
        for vi in range(len(cfg.values)):
            if (
                cfg.values[vi].name_sym != 0
                and cfg.values[vi].origin_id.is_valid()
            ):
                val_origins[cfg.values[vi].name_sym] = cfg.values[vi].origin_id

        # Determine if `cfg.return_type` is an un-unwrapped `TypeKind.ref_type(_, ret_oid, _)`
        var ret_oid = OriginId.INVALID
        if cfg.return_type.is_valid() and Int(cfg.return_type.raw) < Int(
            dm.arenas.types.count()
        ):
            var rtc = dm.arenas.types.resolve_canonical(cfg.return_type)
            if rtc.is_valid() and Int(rtc.raw) < Int(dm.arenas.types.count()):
                if case .ref_type(_, ro, _) = dm.arenas.types.get(rtc).kind:
                    ret_oid = ro

        for bi in range(len(cfg.blocks)):
            if not cfg.blocks[bi].is_reachable:
                continue
            # 1. Return statements returning raw `!lit.ref`
            if ret_oid.is_valid():
                if case .ret(ret_e, rspan) = cfg.blocks[bi].term:
                    if (
                        ret_e.is_valid()
                        and p3_expr_key(cfg.file_id, ret_e)
                        not in phase3.poisoned_exprs
                    ):
                        var from_o = _resolve_expr_origin_for_ref_conv(
                            cfg, ret_e, val_origins, dm, origins, phase3
                        )
                        var ukind = classify_unsafe_ref_origin_conv(
                            origins, from_o, ret_oid
                        )
                        if ukind != 0:
                            out.append(
                                UnsafeRefConvSite(
                                    rspan if rspan.file.is_valid() else cfg.span,
                                    ukind,
                                    from_o,
                                    ret_oid,
                                )
                            )

            # 2. Call arguments passed to callee `ref[param_oid]` parameters
            ref bops = cfg.blocks[bi].ops
            for oi in range(len(bops)):
                var op = cfg.ops[Int(bops[oi].raw)].copy()
                if (
                    op.kind != CfgOpKind.call
                    or not op.expr_id.is_valid()
                    or p3_expr_key(cfg.file_id, op.expr_id)
                    in phase3.poisoned_exprs
                ):
                    continue
                if _expr_is_unsafe_origin_cast(
                    cfg.file_id, dm.files.asts[ast_i], op.expr_id, dm, phase3
                ):
                    continue
                var ci_opt = phase3.typed_info.call_info.find(
                    p3_expr_key(cfg.file_id, op.expr_id)
                )
                if not ci_opt:
                    continue
                var cinfo = ci_opt.value().copy()
                var has_ref_arg = False
                for ai in range(len(cinfo.args)):
                    if cinfo.args[ai].convention == ArgConvention.ref_arg:
                        has_ref_arg = True
                        break
                if not has_ref_arg:
                    continue
                # Extract callee fn_type `args_span` & `param_decls`
                var fn_tid = cinfo.callee_fn_type
                if (
                    not fn_tid.is_valid()
                    and dm.arenas.decls.is_valid_id(cinfo.callee_decl)
                    and dm.arenas.decls.has_signature(cinfo.callee_decl)
                ):
                    fn_tid = dm.arenas.decls.get_signature(
                        cinfo.callee_decl
                    ).type_id
                if not fn_tid.is_valid() or Int(fn_tid.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                var ft_c = dm.arenas.types.resolve_canonical(fn_tid)
                if not ft_c.is_valid() or Int(ft_c.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                if case .generator_type(_, gb, _) = dm.arenas.types.get(
                    ft_c
                ).kind:
                    ft_c = dm.arenas.types.resolve_canonical(gb)
                if not ft_c.is_valid() or Int(ft_c.raw) >= Int(
                    dm.arenas.types.count()
                ):
                    continue
                var args_span: SliceSpan
                if case .fn_type(_, a_sp, _, _) = dm.arenas.types.get(
                    ft_c
                ).kind:
                    args_span = a_sp
                else:
                    continue
                var specs_v = dm.arenas.types.fn_param_slice_view(args_span)
                var specs = List[TypeId](capacity=len(specs_v))
                for si in range(len(specs_v)):
                    specs.append(specs_v[si].type_id)
                # Collect callee's own generic param_decls and explicit call-site origin subs
                var callee_pdecl_set = Set[DeclId]()
                var callee_pdecl_list = List[DeclId]()
                if dm.arenas.decls.is_valid_id(
                    cinfo.callee_decl
                ) and dm.arenas.decls.has_signature(cinfo.callee_decl):
                    var cpv = dm.arenas.decls.decl_ids_view(
                        dm.arenas.decls.get_signature(
                            cinfo.callee_decl
                        ).param_decls
                    )
                    for pi in range(len(cpv)):
                        callee_pdecl_set.add(cpv[pi])
                        callee_pdecl_list.append(cpv[pi])
                var explicit_decl_subs = Dict[DeclId, OriginId]()
                var explicit_idx_subs = Dict[Int, OriginId]()
                var call_u = dm.files.asts[ast_i].unwrap_parens(op.expr_id)
                if call_u.is_valid():
                    var call_k = dm.files.asts[ast_i].get_expr(call_u).kind
                    if case .call(ce, _) = call_k:
                        var ceu = dm.files.asts[ast_i].unwrap_parens(ce)
                        if ceu.is_valid():
                            var ceu_k = dm.files.asts[ast_i].get_expr(ceu).kind
                            if case .subscript(_, pspan) = ceu_k:
                                var pav = dm.files.asts[ast_i].view_call_args(
                                    pspan
                                )
                                var p_es = List[ExprId](capacity=len(pav))
                                for pi in range(len(pav)):
                                    p_es.append(pav[pi].value)
                                for pi in range(len(p_es)):
                                    var p_oid = sealed.ast_origins.find(
                                        p3_expr_key(cfg.file_id, p_es[pi])
                                    ).or_else(OriginId.INVALID)
                                    if p_oid.is_valid():
                                        explicit_idx_subs[pi] = p_oid
                                        if pi < len(callee_pdecl_list):
                                            explicit_decl_subs[
                                                callee_pdecl_list[pi]
                                            ] = p_oid
                for ai in range(len(cinfo.args)):
                    var ca = cinfo.args[ai].copy()
                    if (
                        ca.convention != ArgConvention.ref_arg
                        or not ca.expr.is_valid()
                        or ca.param_index < 0
                        or ca.param_index >= len(specs)
                    ):
                        continue
                    if (
                        p3_expr_key(cfg.file_id, ca.expr)
                        in phase3.poisoned_exprs
                    ):
                        continue
                    var pt_c = dm.arenas.types.resolve_canonical(
                        specs[ca.param_index]
                    )
                    if not pt_c.is_valid() or Int(pt_c.raw) >= Int(
                        dm.arenas.types.count()
                    ):
                        continue
                    if case .ref_type(_, p_oid_raw, _) = dm.arenas.types.get(
                        pt_c
                    ).kind:
                        if not p_oid_raw.is_valid() or Int(
                            p_oid_raw.raw
                        ) >= Int(origins.count()):
                            continue
                        var to_o = p_oid_raw
                        var st_p = origins.strip_mut_cast(p_oid_raw)
                        var is_unbound_generic = False
                        match origins.get(st_p):
                            case .param_decl_ref(pd, _):
                                if pd in callee_pdecl_set:
                                    if case .some(
                                        sub_o
                                    ) = explicit_decl_subs.find(pd):
                                        to_o = sub_o
                                    else:
                                        is_unbound_generic = True
                            case .param_index_ref(_, idx, _):
                                if case .some(sub_o) = explicit_idx_subs.find(
                                    Int(idx)
                                ):
                                    to_o = sub_o
                                else:
                                    is_unbound_generic = True
                            case .implicit_origin_ref(_, _, _):
                                is_unbound_generic = True
                            case _:
                                pass
                        if is_unbound_generic:
                            continue
                        var from_o = _resolve_expr_origin_for_ref_conv(
                            cfg, ca.expr, val_origins, dm, origins, phase3
                        )
                        var ukind = classify_unsafe_ref_origin_conv(
                            origins, from_o, to_o
                        )
                        if ukind != 0:
                            out.append(
                                UnsafeRefConvSite(op.span, ukind, from_o, to_o)
                            )
    return out^


# ============================================================================
# Shared Closure-Expression Capture Resolution Helpers (Layer 2 -> Layer 3)
# ============================================================================


def is_fn_like_type_m5(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """True when canonical `tid` is a callable closure/function type
    (`fn_type` or `fn_literal`, unwrapping `ref_type`/`generator_type`)."""
    var cur = tid
    for _ in range(6):
        if not cur.is_valid() or Int(cur.raw) >= Int(dm.arenas.types.count()):
            return False
        cur = dm.arenas.types.resolve_canonical(cur)
        if not cur.is_valid() or Int(cur.raw) >= Int(dm.arenas.types.count()):
            return False
        match dm.arenas.types.get(cur).kind:
            case .fn_type(_, _, _, _) | .fn_literal(_, _):
                return True
            case .ref_type(inner, _, _) | .generator_type(_, inner, _):
                cur = inner
            case _:
                return False
    return False


def _is_closure_or_fn_typed_decl(
    rd: DeclId,
    cfg: SemanticCFG,
    key: UInt64,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> Bool:
    """True when `rd` is a closure `fn_decl` or a variable/binding whose type is
    a callable function/closure type (as opposed to a struct/tuple wrapper)."""
    if rd in phase3.typed_info.closure_captures:
        return True
    if (
        dm.arenas.decls.is_valid_id(rd)
        and dm.arenas.decls.get_entry(rd).kind == DeclKind.fn_decl
    ):
        return True
    var u_tid = TypeId.INVALID
    if case .some(ucv) = phase3.typed_info.expr_cvalues.find(key):
        u_tid = ucv.type_id
    if not u_tid.is_valid():
        for vi in range(len(cfg.values)):
            if (
                cfg.values[vi].decl_id == rd
                and cfg.values[vi].type_id.is_valid()
            ):
                u_tid = cfg.values[vi].type_id
                break
    if (
        not u_tid.is_valid()
        and dm.arenas.decls.is_valid_id(rd)
        and dm.arenas.decls.has_signature(rd)
    ):
        u_tid = dm.arenas.decls.get_signature(rd).type_id
    if u_tid.is_valid():
        return is_fn_like_type_m5(u_tid, dm)
    return True


def _append_capture_type_embedded_origins(
    cap_list: List[ClosureCaptureInfo],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    mut out: List[OriginId],
    mut seen: Set[OriginId],
):
    for ci in range(len(cap_list)):
        ref cap = cap_list[ci]
        if dm.arenas.decls.is_valid_id(cap.captured_decl):
            if (
                dm.arenas.decls.get_entry(cap.captured_decl).kind
                == DeclKind.alias_decl
            ):
                continue
            if cap.captured_decl in phase3.typed_info.closure_captures or (
                cap.captured_decl in promoted_fn_captures
                and is_fn_like_type_m5(cap.type_id, dm)
            ):
                continue
        var tid = cap.type_id
        if not tid.is_valid():
            continue
        var narrow_imm = is_statically_immut_view_type(tid, dm)
        var embs = collect_embedded_origins(tid, dm, origins)
        for ei in range(len(embs)):
            var eo = embs[ei]
            if eo.is_valid() and Int(eo.raw) < Int(origins.count()):
                if narrow_imm:
                    eo = origins.intern_mut_cast(eo, OriginMutability.imm())
                if eo not in seen:
                    seen.add(eo)
                    out.append(eo)


def expand_closure_capture_infos_transitive(
    cap_list: List[ClosureCaptureInfo],
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> List[ClosureCaptureInfo]:
    """Transitively expands captured closures (`def c2() {imm c1}: c1()`) into a
    cycle-safe flat list of `ClosureCaptureInfo` entries."""
    var out = List[ClosureCaptureInfo](capacity=len(cap_list))
    var work = List[ClosureCaptureInfo](capacity=len(cap_list))
    for i in range(len(cap_list) - 1, -1, -1):
        work.append(cap_list[i].copy())
    var visited_closures = Set[DeclId]()
    var steps = 0
    while len(work) > 0 and steps < 256:
        steps += 1
        var cap = work.pop()
        out.append(cap.copy())
        if (
            cap.captured_decl.is_valid()
            and cap.captured_decl not in visited_closures
        ):
            visited_closures.add(cap.captured_decl)
            if case .some(sub_caps) = phase3.typed_info.closure_captures.find(
                cap.captured_decl
            ):
                for si in range(len(sub_caps) - 1, -1, -1):
                    work.append(sub_caps[si].copy())
    _ = dm
    return out^


def resolve_decl_closure_capture_infos(
    decl_id: DeclId,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
) -> List[ClosureCaptureInfo]:
    """Returns transitively expanded `ClosureCaptureInfo` entries for closure `decl_id`.
    """
    if not dm.arenas.decls.is_valid_id(decl_id):
        return List[ClosureCaptureInfo]()
    if case .some(clist) = phase3.typed_info.closure_captures.find(decl_id):
        return expand_closure_capture_infos_transitive(clist, dm, phase3)
    return List[ClosureCaptureInfo]()


def _append_origins_from_closure_decl_transitive(
    decl_id: DeclId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    mut visited_closures: Set[DeclId],
    mut out: List[OriginId],
    mut seen: Set[OriginId],
    depth: Int = 0,
):
    if (
        depth > 12
        or not dm.arenas.decls.is_valid_id(decl_id)
        or decl_id in visited_closures
    ):
        return
    visited_closures.add(decl_id)
    if case .some(pf) = promoted_fn_captures.find(decl_id):
        var els = origins.snapshot_origin_set(pf)
        for ei in range(len(els)):
            var eo = els[ei].origin
            if eo.is_valid() and Int(eo.raw) < Int(origins.count()):
                eo = origins.intern_mut_cast(eo, els[ei].mutability)
                if eo not in seen:
                    seen.add(eo)
                    out.append(eo)
        if case .some(cc) = phase3.typed_info.closure_captures.find(decl_id):
            _append_capture_type_embedded_origins(
                cc, dm, origins, phase3, promoted_fn_captures, out, seen
            )
            for ci in range(len(cc)):
                if cc[ci].captured_decl.is_valid():
                    _append_origins_from_closure_decl_transitive(
                        cc[ci].captured_decl,
                        dm,
                        origins,
                        phase3,
                        promoted_fn_captures,
                        visited_closures,
                        out,
                        seen,
                        depth + 1,
                    )
        return
    if case .some(cc) = phase3.typed_info.closure_captures.find(decl_id):
        for ci in range(len(cc)):
            ref cap = cc[ci]
            if (
                cap.convention != ArgConvention.owned_var
                and cap.origin.is_valid()
            ):
                if Int(cap.origin.raw) < Int(origins.count()):
                    var eff_m = OriginMutability.imm()
                    if cap.convention == ArgConvention.mut:
                        eff_m = OriginMutability.mut()
                    elif cap.convention == ArgConvention.ref_arg:
                        eff_m = origins.mutability_of(cap.origin)
                    var co = origins.intern_mut_cast(cap.origin, eff_m)
                    if co not in seen:
                        seen.add(co)
                        out.append(co)
        _append_capture_type_embedded_origins(
            cc, dm, origins, phase3, promoted_fn_captures, out, seen
        )
        for ci in range(len(cc)):
            if cc[ci].captured_decl.is_valid():
                _append_origins_from_closure_decl_transitive(
                    cc[ci].captured_decl,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    visited_closures,
                    out,
                    seen,
                    depth + 1,
                )


def _extract_origins_from_capture_list(
    cap_list: List[ClosureCaptureInfo],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
) -> List[OriginId]:
    var out = List[OriginId]()
    var seen = Set[OriginId]()
    var visited_closures = Set[DeclId]()
    for ci in range(len(cap_list)):
        ref cap = cap_list[ci]
        if cap.convention != ArgConvention.owned_var and cap.origin.is_valid():
            if Int(cap.origin.raw) < Int(origins.count()):
                var eff_m = OriginMutability.imm()
                if cap.convention == ArgConvention.mut:
                    eff_m = OriginMutability.mut()
                elif cap.convention == ArgConvention.ref_arg:
                    eff_m = origins.mutability_of(cap.origin)
                var co = origins.intern_mut_cast(cap.origin, eff_m)
                if co not in seen:
                    seen.add(co)
                    out.append(co)
    _append_capture_type_embedded_origins(
        cap_list, dm, origins, phase3, promoted_fn_captures, out, seen
    )
    for ci in range(len(cap_list)):
        if cap_list[ci].captured_decl.is_valid():
            _append_origins_from_closure_decl_transitive(
                cap_list[ci].captured_decl,
                dm,
                origins,
                phase3,
                promoted_fn_captures,
                visited_closures,
                out,
                seen,
            )
    return out^


def _extract_origins_from_origin_set_span(
    span: SliceSpan,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    extra_caps: Optional[List[ClosureCaptureInfo]] = None,
) -> List[OriginId]:
    var out = List[OriginId]()
    var seen = Set[OriginId]()
    var visited_closures = Set[DeclId]()
    var els = origins.snapshot_origin_set(span)
    for ei in range(len(els)):
        var eo = els[ei].origin
        if eo.is_valid() and Int(eo.raw) < Int(origins.count()):
            eo = origins.intern_mut_cast(eo, els[ei].mutability)
            if eo not in seen:
                seen.add(eo)
                out.append(eo)
            var st_eo = origins.strip_mut_cast(els[ei].origin)
            if st_eo.is_valid() and Int(st_eo.raw) < Int(origins.count()):
                if case .param_decl_ref(sub_d, _) = origins.get(st_eo):
                    if sub_d.is_valid():
                        _append_origins_from_closure_decl_transitive(
                            sub_d,
                            dm,
                            origins,
                            phase3,
                            promoted_fn_captures,
                            visited_closures,
                            out,
                            seen,
                        )
    if case .some(clist) = extra_caps:
        _append_capture_type_embedded_origins(
            clist, dm, origins, phase3, promoted_fn_captures, out, seen
        )
        for ci in range(len(clist)):
            if clist[ci].captured_decl.is_valid():
                _append_origins_from_closure_decl_transitive(
                    clist[ci].captured_decl,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    visited_closures,
                    out,
                    seen,
                )
    return out^


def resolve_expr_closure_capture_origins(
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
    depth: Int = 0,
) -> Tuple[Bool, List[OriginId]]:
    """If `expr_id` refers to a closure/lambda (direct lambda, nested `def`, or
    local `var f = cls_or_lambda`), returns `(True, effective_capture_origins)`
    honoring promoted capture sets (`07` §4.4 #3), transitive captures, and
    mutable embedded origins."""
    if (
        depth > 6
        or not expr_id.is_valid()
        or not cfg.file_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return (False, List[OriginId]())
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return (False, List[OriginId]())
    if case .unary_op(uop, inner) = dm.files.asts[ast_i].get_expr(u).kind:
        if uop == AstUnaryOp.transfer_caret:
            u = dm.files.asts[ast_i].unwrap_parens(inner)
            if not u.is_valid():
                return (False, List[OriginId]())

    var key = p3_expr_key(cfg.file_id, u)
    # 1. Direct lambda expression
    if case .some(pl) = promoted_lambda_captures.find(key):
        var l_extra = Optional[List[ClosureCaptureInfo]](None)
        if case .some(lc) = phase3.typed_info.lambda_captures.find(key):
            l_extra = Optional[List[ClosureCaptureInfo]](lc.copy())
        return (
            True,
            _extract_origins_from_origin_set_span(
                pl, dm, origins, phase3, promoted_fn_captures, l_extra
            ),
        )
    if case .some(lc) = phase3.typed_info.lambda_captures.find(key):
        return (
            True,
            _extract_origins_from_capture_list(
                lc, dm, origins, phase3, promoted_fn_captures
            ),
        )

    # 2. Referenced decl (nested `def` closure or local `var f = cls_or_lambda`)
    var rd = phase3.typed_info.expr_ref_decls.find(key).or_else(DeclId.INVALID)
    if dm.arenas.decls.is_valid_id(rd):
        if case .some(pf) = promoted_fn_captures.find(rd):
            if not _is_closure_or_fn_typed_decl(rd, cfg, key, dm, phase3):
                return (False, List[OriginId]())
            var c_extra = Optional[List[ClosureCaptureInfo]](None)
            if case .some(cc) = phase3.typed_info.closure_captures.find(rd):
                c_extra = Optional[List[ClosureCaptureInfo]](cc.copy())
            return (
                True,
                _extract_origins_from_origin_set_span(
                    pf, dm, origins, phase3, promoted_fn_captures, c_extra
                ),
            )
        if case .some(cc) = phase3.typed_info.closure_captures.find(rd):
            return (
                True,
                _extract_origins_from_capture_list(
                    cc, dm, origins, phase3, promoted_fn_captures
                ),
            )
        # Walk local `var f = cls_or_lambda` / `ref f = cls`
        for oi in range(len(cfg.ops)):
            if (
                (
                    cfg.ops[oi].kind == CfgOpKind.var_decl
                    or cfg.ops[oi].kind == CfgOpKind.rebind
                )
                and cfg.ops[oi].target_decl == rd
                and cfg.ops[oi].rhs_expr.is_valid()
            ):
                var rres = resolve_expr_closure_capture_origins(
                    cfg,
                    cfg.ops[oi].rhs_expr,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                    depth + 1,
                )
                if rres[0]:
                    return rres^
        # Fallback: `FnMetadata.capture_origins` on the referenced decl's signature
        if dm.arenas.decls.has_signature(rd):
            var ft = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(rd).type_id
            )
            if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                if case .generator_type(_, gb, _) = dm.arenas.types.get(
                    ft
                ).kind:
                    ft = dm.arenas.types.resolve_canonical(gb)
                if ft.is_valid() and Int(ft.raw) < Int(dm.arenas.types.count()):
                    if case .fn_type(_, _, _, midx) = dm.arenas.types.get(
                        ft
                    ).kind:
                        if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                            var fm = dm.arenas.types.fn_metadata(midx)
                            if not fm.capture_origins.is_empty():
                                return (
                                    True,
                                    _extract_origins_from_origin_set_span(
                                        fm.capture_origins,
                                        dm,
                                        origins,
                                        phase3,
                                        promoted_fn_captures,
                                    ),
                                )

    # 3. Symbol fallback for local `var f = cls_or_lambda` when `expr_ref_decls` missed
    var dsym_val = UInt32(0)
    if case .decl_ref(dsym, _) = dm.files.asts[ast_i].get_expr(u).kind:
        dsym_val = dsym
    if dsym_val != 0:
        for oi in range(len(cfg.ops)):
            if (
                (
                    cfg.ops[oi].kind == CfgOpKind.var_decl
                    or cfg.ops[oi].kind == CfgOpKind.rebind
                )
                and cfg.ops[oi].target_expr.is_valid()
                and cfg.ops[oi].rhs_expr.is_valid()
            ):
                var tu = dm.files.asts[ast_i].unwrap_parens(
                    cfg.ops[oi].target_expr
                )
                if tu.is_valid():
                    var tsym_val = UInt32(0)
                    if case .decl_ref(tsym, _) = (
                        dm.files.asts[ast_i].get_expr(tu).kind
                    ):
                        tsym_val = tsym
                    if tsym_val == dsym_val:
                        var sres = resolve_expr_closure_capture_origins(
                            cfg,
                            cfg.ops[oi].rhs_expr,
                            dm,
                            origins,
                            phase3,
                            promoted_fn_captures,
                            promoted_lambda_captures,
                            depth + 1,
                        )
                        if sres[0]:
                            return sres^
    return (False, List[OriginId]())


def resolve_expr_closure_capture_infos(
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
    phase3: Phase3Summary,
    depth: Int = 0,
) -> List[ClosureCaptureInfo]:
    """Resolves transitively expanded `ClosureCaptureInfo` entries for a
    closure/lambda expression (direct lambda, nested `def`, or local `var f = cls`).
    """
    if (
        depth > 6
        or not expr_id.is_valid()
        or not cfg.file_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return List[ClosureCaptureInfo]()
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return List[ClosureCaptureInfo]()
    if case .unary_op(uop, inner) = dm.files.asts[ast_i].get_expr(u).kind:
        if uop == AstUnaryOp.transfer_caret:
            u = dm.files.asts[ast_i].unwrap_parens(inner)
            if not u.is_valid():
                return List[ClosureCaptureInfo]()
    var key = p3_expr_key(cfg.file_id, u)
    if case .some(lc) = phase3.typed_info.lambda_captures.find(key):
        return expand_closure_capture_infos_transitive(lc, dm, phase3)
    var rd = phase3.typed_info.expr_ref_decls.find(key).or_else(DeclId.INVALID)
    if dm.arenas.decls.is_valid_id(rd):
        if case .some(cc) = phase3.typed_info.closure_captures.find(rd):
            return expand_closure_capture_infos_transitive(cc, dm, phase3)
        for oi in range(len(cfg.ops)):
            if (
                (
                    cfg.ops[oi].kind == CfgOpKind.var_decl
                    or cfg.ops[oi].kind == CfgOpKind.rebind
                )
                and cfg.ops[oi].target_decl == rd
                and cfg.ops[oi].rhs_expr.is_valid()
            ):
                var rinfos = resolve_expr_closure_capture_infos(
                    cfg, cfg.ops[oi].rhs_expr, dm, phase3, depth + 1
                )
                if len(rinfos) > 0:
                    return rinfos^
    if case .decl_ref(dsym, _) = dm.files.asts[ast_i].get_expr(u).kind:
        if dsym != 0:
            for oi in range(len(cfg.ops)):
                if (
                    (
                        cfg.ops[oi].kind == CfgOpKind.var_decl
                        or cfg.ops[oi].kind == CfgOpKind.rebind
                    )
                    and cfg.ops[oi].target_expr.is_valid()
                    and cfg.ops[oi].rhs_expr.is_valid()
                ):
                    var tu = dm.files.asts[ast_i].unwrap_parens(
                        cfg.ops[oi].target_expr
                    )
                    if tu.is_valid():
                        if case .decl_ref(tsym, _) = (
                            dm.files.asts[ast_i].get_expr(tu).kind
                        ):
                            if tsym == dsym:
                                var sinfos = resolve_expr_closure_capture_infos(
                                    cfg,
                                    cfg.ops[oi].rhs_expr,
                                    dm,
                                    phase3,
                                    depth + 1,
                                )
                                if len(sinfos) > 0:
                                    return sinfos^
    return List[ClosureCaptureInfo]()


def _type_contains_nonthin_fn_type(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """Iterative cycle-safe check for whether `tid` embeds a non-thin `fn_type`
    (e.g. a generic wrapper struct `Holder[F]` or tuple storing a capturing closure).
    """
    if not tid.is_valid() or Int(tid.raw) >= Int(dm.arenas.types.count()):
        return False
    var work_t: List[TypeId] = [tid]
    var work_pe = List[ParamExprId]()
    var seen_t = Set[TypeId]()
    var seen_pe = Set[ParamExprId]()
    while len(work_t) > 0 or len(work_pe) > 0:
        while len(work_pe) > 0:
            var pe = work_pe.pop()
            if (
                not pe.is_valid()
                or Int(pe.raw) >= len(dm.arenas.param_exprs.nodes)
                or pe in seen_pe
            ):
                continue
            seen_pe.add(pe)
            match dm.arenas.param_exprs.nodes[Int(pe.raw)]:
                case (
                    .value(.type_val(it))
                    | .value(.singleton_val(it))
                    | .type_param(it, _)
                ):
                    work_t.append(it)
                case .value(.struct_val(st, fsp)):
                    work_t.append(st)
                    var fv = dm.arenas.param_exprs.args_view(fsp)
                    for fi in range(len(fv)):
                        work_pe.append(fv[fi])
                case (
                    .value(.symbolic_param_expr(ip))
                    | .upcast(ip, _)
                    | .downcast(ip, _)
                    | .quote_node(ip)
                    | .unpacked(ip)
                ):
                    work_pe.append(ip)
                case .value(.param_list_val(_, vsp)):
                    var vv = dm.arenas.param_exprs.args_view(vsp)
                    for vi in range(len(vv)):
                        work_pe.append(vv[vi])
                case _:
                    pass
        if len(work_t) == 0:
            break
        var cur = dm.arenas.types.resolve_canonical(work_t.pop())
        if (
            not cur.is_valid()
            or Int(cur.raw) >= Int(dm.arenas.types.count())
            or cur in seen_t
        ):
            continue
        seen_t.add(cur)
        match dm.arenas.types.get(cur).kind:
            case .fn_type(_, _, _, midx):
                if Int(midx) < len(dm.arenas.types._fn_metadata_pool):
                    if not dm.arenas.types.fn_metadata(midx).is_thin:
                        return True
            case .fn_literal(fd_l, psp_l):
                if dm.arenas.decls.is_valid_id(
                    fd_l
                ) and dm.arenas.decls.has_signature(fd_l):
                    work_t.append(dm.arenas.decls.get_signature(fd_l).type_id)
                var pv_l = dm.arenas.types.param_slice_view(psp_l)
                for li in range(len(pv_l)):
                    work_pe.append(pv_l[li])
            case .struct_type(_, psp):
                var pv = dm.arenas.types.param_slice_view(psp)
                for pi in range(len(pv)):
                    work_pe.append(pv[pi])
            case .tuple_type(esp):
                var ev = dm.arenas.types.type_slice_view(esp)
                for ei in range(len(ev)):
                    work_t.append(ev[ei])
            case .ref_type(inner, _, _) | .meta_type(inner) | .generator_type(
                _, inner, _
            ):
                work_t.append(inner)
            case _:
                pass
    return False


def type_contains_nonthin_fn_type(tid: TypeId, dm: DeclMaterializer) -> Bool:
    """Iterative cycle-safe check for whether `tid` embeds a non-thin `fn_type`
    (e.g. a generic wrapper struct or tuple storing a capturing closure).
    """
    return _type_contains_nonthin_fn_type(tid, dm)


def resolve_expr_wrapper_closure_capture_origins(
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
    depth: Int = 0,
) -> List[OriginId]:
    """Resolves promoted capture origins of closures stored inside aggregate or
    generic wrapper values (e.g. `var h = Holder(c1)`, `Holder(c1)`, `(c1, x)`),
    gated strictly on the wrapper's type carrying a non-thin `fn_type`."""
    var out = List[OriginId]()
    if (
        depth > 6
        or not expr_id.is_valid()
        or not cfg.file_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return out^
    var ast_i = Int(cfg.ast_idx)
    var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
    if not u.is_valid():
        return out^
    if case .unary_op(uop, inner) = dm.files.asts[ast_i].get_expr(u).kind:
        if uop == AstUnaryOp.transfer_caret:
            u = dm.files.asts[ast_i].unwrap_parens(inner)
            if not u.is_valid():
                return out^

    var key = p3_expr_key(cfg.file_id, u)
    var seen_o = Set[OriginId]()
    var uk = dm.files.asts[ast_i].get_expr(u).kind

    if case .decl_ref(dsym, _) = uk:
        var u_tid = TypeId.INVALID
        if case .some(ucv) = phase3.typed_info.expr_cvalues.find(key):
            u_tid = ucv.type_id
        var rd = phase3.typed_info.expr_ref_decls.find(key).or_else(
            DeclId.INVALID
        )
        if not u_tid.is_valid() and dm.arenas.decls.is_valid_id(rd):
            for vi in range(len(cfg.values)):
                if (
                    cfg.values[vi].decl_id == rd
                    and cfg.values[vi].type_id.is_valid()
                ):
                    u_tid = cfg.values[vi].type_id
                    break
        if u_tid.is_valid() and not _type_contains_nonthin_fn_type(u_tid, dm):
            return out^
        if dm.arenas.decls.is_valid_id(rd):
            if case .some(pf) = promoted_fn_captures.find(rd):
                return _extract_origins_from_origin_set_span(
                    pf, dm, origins, phase3, promoted_fn_captures
                )
            for oi in range(len(cfg.ops)):
                if (
                    (
                        cfg.ops[oi].kind == CfgOpKind.var_decl
                        or cfg.ops[oi].kind == CfgOpKind.rebind
                    )
                    and cfg.ops[oi].target_decl == rd
                    and cfg.ops[oi].rhs_expr.is_valid()
                ):
                    return resolve_expr_wrapper_closure_capture_origins(
                        cfg,
                        cfg.ops[oi].rhs_expr,
                        dm,
                        origins,
                        phase3,
                        promoted_fn_captures,
                        promoted_lambda_captures,
                        depth + 1,
                    )
        if dsym != 0:
            for oi in range(len(cfg.ops)):
                if (
                    (
                        cfg.ops[oi].kind == CfgOpKind.var_decl
                        or cfg.ops[oi].kind == CfgOpKind.rebind
                    )
                    and cfg.ops[oi].target_expr.is_valid()
                    and cfg.ops[oi].rhs_expr.is_valid()
                ):
                    var tu = dm.files.asts[ast_i].unwrap_parens(
                        cfg.ops[oi].target_expr
                    )
                    if tu.is_valid():
                        if case .decl_ref(tsym, _) = (
                            dm.files.asts[ast_i].get_expr(tu).kind
                        ):
                            if tsym == dsym:
                                return resolve_expr_wrapper_closure_capture_origins(
                                    cfg,
                                    cfg.ops[oi].rhs_expr,
                                    dm,
                                    origins,
                                    phase3,
                                    promoted_fn_captures,
                                    promoted_lambda_captures,
                                    depth + 1,
                                )
        return out^

    if case .tuple_lit(espan) = uk:
        var ev_raw = dm.files.asts[ast_i].view_expr_ids(espan)
        var elems = List[ExprId](capacity=len(ev_raw))
        for ei in range(len(ev_raw)):
            elems.append(ev_raw[ei])
        for ei in range(len(elems)):
            var cr = resolve_expr_closure_capture_origins(
                cfg,
                elems[ei],
                dm,
                origins,
                phase3,
                promoted_fn_captures,
                promoted_lambda_captures,
                depth + 1,
            )
            if cr[0]:
                for ci in range(len(cr[1])):
                    var co = cr[1][ci]
                    if co.is_valid() and co not in seen_o:
                        seen_o.add(co)
                        out.append(co)
            else:
                var sub = resolve_expr_wrapper_closure_capture_origins(
                    cfg,
                    elems[ei],
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                    depth + 1,
                )
                for si in range(len(sub)):
                    if sub[si].is_valid() and sub[si] not in seen_o:
                        seen_o.add(sub[si])
                        out.append(sub[si])
        return out^

    if case .call(_, _) = uk:
        var ci_opt = phase3.typed_info.call_info.find(key)
        if not ci_opt:
            return out^
        var ci = ci_opt.value().copy()
        var res_tid = ci.result_type
        if not res_tid.is_valid():
            if case .some(ucv_c) = phase3.typed_info.expr_cvalues.find(key):
                res_tid = ucv_c.type_id
        if (
            not res_tid.is_valid()
            or not _type_contains_nonthin_fn_type(res_tid, dm)
            or is_statically_immut_view_type(res_tid, dm)
        ):
            return out^
        # Honor `__accesses("__unsafe_nested_origins_read_{only,none}")` /
        # `@__unsafe_nested_origins_read_only` on the wrapper constructor/factory
        var narrow_nested_ro = False
        if dm.arenas.decls.is_valid_id(
            ci.callee_decl
        ) and dm.arenas.decls.has_signature(ci.callee_decl):
            var cft = dm.arenas.types.resolve_canonical(
                dm.arenas.decls.get_signature(ci.callee_decl).type_id
            )
            if cft.is_valid() and Int(cft.raw) < Int(dm.arenas.types.count()):
                if case .generator_type(_, cgb, _) = dm.arenas.types.get(
                    cft
                ).kind:
                    cft = dm.arenas.types.resolve_canonical(cgb)
                if cft.is_valid() and Int(cft.raw) < Int(
                    dm.arenas.types.count()
                ):
                    if case .fn_type(_, _, _, cmidx) = dm.arenas.types.get(
                        cft
                    ).kind:
                        if Int(cmidx) < len(dm.arenas.types._fn_metadata_pool):
                            var cfm = dm.arenas.types.fn_metadata(cmidx)
                            if cfm.is_nested_origins_read_none():
                                return out^
                            if cfm.is_nested_ro():
                                narrow_nested_ro = True
        for ai in range(len(ci.args)):
            var a_expr = ci.args[ai].expr
            if not a_expr.is_valid():
                continue
            var cr = resolve_expr_closure_capture_origins(
                cfg,
                a_expr,
                dm,
                origins,
                phase3,
                promoted_fn_captures,
                promoted_lambda_captures,
                depth + 1,
            )
            if cr[0]:
                for ci_o in range(len(cr[1])):
                    var co = cr[1][ci_o]
                    if co.is_valid():
                        if narrow_nested_ro:
                            co = origins.intern_mut_cast(
                                co, OriginMutability.imm()
                            )
                        if co not in seen_o:
                            seen_o.add(co)
                            out.append(co)
            else:
                var sub = resolve_expr_wrapper_closure_capture_origins(
                    cfg,
                    a_expr,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                    depth + 1,
                )
                for si in range(len(sub)):
                    var so = sub[si]
                    if so.is_valid():
                        if narrow_nested_ro:
                            so = origins.intern_mut_cast(
                                so, OriginMutability.imm()
                            )
                        if so not in seen_o:
                            seen_o.add(so)
                            out.append(so)
        return out^

    return out^
