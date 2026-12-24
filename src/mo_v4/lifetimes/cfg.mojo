"""Semantic control-flow graph constructed once directly from `TypedBody` CoreIR.

Layer: `mo_v4.lifetimes` (depends on `base`, `core_ir`, `sema_expr`).

Walks `CoreRegion` / `CoreBlock` / `CoreOp` in `TypedBody.ir` with zero AST
re-walk and zero re-lowering. Computes reachability, reverse post-order,
Cooper-Harvey-Kennedy iterative dominators and post-dominators, back-edges,
natural loop headers/bodies, and dead/unreachable block markers.

# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:50 (LowerSemanticCF)
# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:261 (handleSemanticTerminatorOp)
# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:627 (lowerBlock)
"""

from std.collections import Dict, List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base import DeclId, INVALID_RAW_ID, SymId, TypeId
from mo_v4.core_ir import (
    BlockId,
    CoreOp,
    CoreOpKind,
    CoreTypeKind,
    OpId,
    OriginRef,
    RegionId,
)
from mo_v4.sema_expr import TypedBody


# ===-----------------------------------------------------------------------===#
# CoreOp.flags bits consumed by CFG lowering (mirror of typed_body.mojo)
# ===-----------------------------------------------------------------------===#

comptime LIFE_FLAG_INFINITE_LOOP: UInt8 = UInt8(1 << 5)
comptime LIFE_FLAG_TRY_HAS_FINALLY: UInt8 = UInt8(1 << 6)


# ===-----------------------------------------------------------------------===#
# Compact CFG IDs, edge kinds, and terminator records
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct CfgBlockId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Dense 32-bit identifier for a basic block inside `SemanticCFG`."""

    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID

    @always_inline
    def index(self) -> Int:
        return Int(self.raw)

    def write_to(self, mut writer: Some[Writer]):
        if not self.is_valid():
            writer.write("bbINVALID")
            return
        writer.write("bb", self.raw)


@fieldwise_init
struct CfgEdgeKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Control-flow edge classification between `CfgBlock` nodes."""

    var code: UInt8

    comptime FALLTHROUGH = Self(0)
    comptime BRANCH_TRUE = Self(1)
    comptime BRANCH_FALSE = Self(2)
    comptime SWITCH_CASE = Self(3)
    comptime BACK_EDGE = Self(4)
    comptime BREAK = Self(5)
    comptime CONTINUE = Self(6)
    comptime EXCEPT = Self(7)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "fallthrough"
        if c == 1:
            return "branch_true"
        if c == 2:
            return "branch_false"
        if c == 3:
            return "switch_case"
        if c == 4:
            return "back_edge"
        if c == 5:
            return "break"
        if c == 6:
            return "continue"
        if c == 7:
            return "except"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct CfgEdge(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Directed control-flow edge between two `CfgBlockId`s."""

    var src: CfgBlockId
    var dst: CfgBlockId
    var kind: CfgEdgeKind
    var label: UInt32

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.src, " -> ", self.dst, " (", self.kind, ")")


@fieldwise_init
struct CfgTerminatorKind(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Discriminant for `CfgTerminator`."""

    var code: UInt8

    comptime NONE = Self(0)
    comptime FALLTHROUGH = Self(1)
    comptime BRANCH = Self(2)
    comptime SWITCH = Self(3)
    comptime RETURN = Self(4)
    comptime RAISE = Self(5)
    comptime BREAK = Self(6)
    comptime CONTINUE = Self(7)
    comptime UNREACHABLE = Self(8)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "none"
        if c == 1:
            return "fallthrough"
        if c == 2:
            return "branch"
        if c == 3:
            return "switch"
        if c == 4:
            return "return"
        if c == 5:
            return "raise"
        if c == 6:
            return "break"
        if c == 7:
            return "continue"
        if c == 8:
            return "unreachable"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct CfgTerminator(Copyable, Movable, Writable):
    """Block terminator lowered from structured CoreIR control flow.

    # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:950 (terminator handling)
    """

    var kind: CfgTerminatorKind
    var op_id: OpId
    var true_target: CfgBlockId
    var false_target: CfgBlockId
    var targets: List[CfgBlockId]
    var span_start: UInt32
    var span_end: UInt32

    def __init__(
        out self,
        kind: CfgTerminatorKind = CfgTerminatorKind.NONE,
        op_id: OpId = OpId.INVALID,
        true_target: CfgBlockId = CfgBlockId.INVALID,
        false_target: CfgBlockId = CfgBlockId.INVALID,
        var targets: List[CfgBlockId] = List[CfgBlockId](),
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ):
        self.kind = kind
        self.op_id = op_id
        self.true_target = true_target
        self.false_target = false_target
        self.targets = targets^
        self.span_start = span_start
        self.span_end = span_end

    @staticmethod
    def none() -> Self:
        return Self(kind=CfgTerminatorKind.NONE)

    @staticmethod
    def fallthrough(
        dst: CfgBlockId,
        op_id: OpId = OpId.INVALID,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.FALLTHROUGH,
            op_id=op_id,
            true_target=dst,
            span_start=span_start,
            span_end=span_end,
        )

    @staticmethod
    def branch(
        op_id: OpId,
        true_target: CfgBlockId,
        false_target: CfgBlockId,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.BRANCH,
            op_id=op_id,
            true_target=true_target,
            false_target=false_target,
            span_start=span_start,
            span_end=span_end,
        )

    @staticmethod
    def switch_term(
        op_id: OpId,
        var targets: List[CfgBlockId],
        fallback: CfgBlockId = CfgBlockId.INVALID,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.SWITCH,
            op_id=op_id,
            false_target=fallback,
            targets=targets^,
            span_start=span_start,
            span_end=span_end,
        )

    @staticmethod
    def ret(
        op_id: OpId = OpId.INVALID,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.RETURN,
            op_id=op_id,
            span_start=span_start,
            span_end=span_end,
        )

    @staticmethod
    def raise_term(
        op_id: OpId = OpId.INVALID,
        unwind_target: CfgBlockId = CfgBlockId.INVALID,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.RAISE,
            op_id=op_id,
            true_target=unwind_target,
            span_start=span_start,
            span_end=span_end,
        )

    @staticmethod
    def break_term(
        op_id: OpId,
        dst: CfgBlockId,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.BREAK,
            op_id=op_id,
            true_target=dst,
            span_start=span_start,
            span_end=span_end,
        )

    @staticmethod
    def continue_term(
        op_id: OpId,
        dst: CfgBlockId,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.CONTINUE,
            op_id=op_id,
            true_target=dst,
            span_start=span_start,
            span_end=span_end,
        )

    @staticmethod
    def unreachable(
        op_id: OpId = OpId.INVALID,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            kind=CfgTerminatorKind.UNREACHABLE,
            op_id=op_id,
            span_start=span_start,
            span_end=span_end,
        )

    @always_inline
    def is_none(self) -> Bool:
        return self.kind == CfgTerminatorKind.NONE

    @always_inline
    def is_exiting(self) -> Bool:
        return (
            self.kind == CfgTerminatorKind.RETURN
            or self.kind == CfgTerminatorKind.UNREACHABLE
            or (
                self.kind == CfgTerminatorKind.RAISE
                and not self.true_target.is_valid()
            )
        )

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.kind)
        if self.kind == CfgTerminatorKind.BRANCH:
            writer.write("(", self.true_target, ", ", self.false_target, ")")
        elif (
            self.kind == CfgTerminatorKind.FALLTHROUGH
            or self.kind == CfgTerminatorKind.BREAK
            or self.kind == CfgTerminatorKind.CONTINUE
        ):
            writer.write("(", self.true_target, ")")
        elif self.kind == CfgTerminatorKind.RAISE and self.true_target.is_valid():
            writer.write("(catch=", self.true_target, ")")


# ===-----------------------------------------------------------------------===#
# Lightweight op references, basic blocks, loops, and dead-code markers
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct CfgOpRef(Equatable, TrivialRegisterPassable):
    """Non-owning reference to a `CoreOp` in `TypedBody.ir`."""

    var op_id: OpId
    var core_block: BlockId
    var region_id: RegionId
    var kind: CoreOpKind
    var type_id: TypeId
    var origin: OriginRef
    var callee_decl: DeclId
    var name_sym: SymId
    var span_start: UInt32
    var span_end: UInt32
    var is_dead: Bool

    @staticmethod
    def from_core_op(
        op_id: OpId,
        core_block: BlockId,
        region_id: RegionId,
        op: CoreOp,
        is_dead: Bool = False,
    ) -> Self:
        return Self(
            op_id=op_id,
            core_block=core_block,
            region_id=region_id,
            kind=op.kind,
            type_id=op.type_id,
            origin=op.origin,
            callee_decl=op.callee_decl,
            name_sym=op.name_sym,
            span_start=op.span_start,
            span_end=op.span_end,
            is_dead=is_dead,
        )


struct CfgBlock(Copyable, Movable):
    """Basic block node within `SemanticCFG`."""

    var id: CfgBlockId
    var core_block: BlockId
    var region_id: RegionId
    var ops: List[CfgOpRef]
    var terminator: CfgTerminator
    var preds: List[CfgBlockId]
    var succs: List[CfgBlockId]
    var edges_in: List[CfgEdge]
    var edges_out: List[CfgEdge]
    var is_reachable: Bool
    var is_dead: Bool
    var is_comptime_dead: Bool
    var is_loop_header: Bool
    var is_exit: Bool
    var idom: CfgBlockId
    var ipdom: CfgBlockId
    var dom_depth: Int
    var loop_header: CfgBlockId
    var dead_reason: StaticString
    var dead_span_start: UInt32
    var dead_span_end: UInt32

    def __init__(
        out self,
        id: CfgBlockId,
        core_block: BlockId = BlockId.INVALID,
        region_id: RegionId = RegionId.INVALID,
    ):
        self.id = id
        self.core_block = core_block
        self.region_id = region_id
        self.ops = List[CfgOpRef]()
        self.terminator = CfgTerminator.none()
        self.preds = List[CfgBlockId]()
        self.succs = List[CfgBlockId]()
        self.edges_in = List[CfgEdge]()
        self.edges_out = List[CfgEdge]()
        self.is_reachable = False
        self.is_dead = False
        self.is_comptime_dead = False
        self.is_loop_header = False
        self.is_exit = False
        self.idom = CfgBlockId.INVALID
        self.ipdom = CfgBlockId.INVALID
        self.dom_depth = -1
        self.loop_header = CfgBlockId.INVALID
        self.dead_reason = ""
        self.dead_span_start = UInt32(0)
        self.dead_span_end = UInt32(0)

    @always_inline
    def is_open(self) -> Bool:
        return self.terminator.is_none()

    @always_inline
    def has_terminator(self) -> Bool:
        return not self.terminator.is_none()

    @always_inline
    def op_count(self) -> Int:
        return len(self.ops)

    def add_op(mut self, op_ref: CfgOpRef):
        self.ops.append(op_ref)


struct LoopInfo(Copyable, Movable):
    """Natural loop summary identified by dominator back-edges."""

    var header: CfgBlockId
    var latch_blocks: List[CfgBlockId]
    var body_blocks: List[CfgBlockId]
    var exit_blocks: List[CfgBlockId]
    var is_infinite: Bool

    def __init__(out self, header: CfgBlockId):
        self.header = header
        self.latch_blocks = List[CfgBlockId]()
        self.body_blocks = List[CfgBlockId]()
        self.exit_blocks = List[CfgBlockId]()
        self.is_infinite = False

    def contains(self, bb: CfgBlockId) -> Bool:
        for i in range(len(self.body_blocks)):
            if self.body_blocks[i] == bb:
                return True
        return False


@fieldwise_init
struct DeadCodeSite(Copyable, Movable):
    """Unreachable/dead op site recorded during CFG lowering.

    # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:261 (handleSemanticTerminatorOp)
    """

    var block: CfgBlockId
    var op_id: OpId
    var reason: StaticString
    var span_start: UInt32
    var span_end: UInt32
    var is_comptime_dead: Bool


# ===-----------------------------------------------------------------------===#
# SemanticCFG
# ===-----------------------------------------------------------------------===#


struct SemanticCFG(Copyable, Movable):
    """Control-flow graph built once from a `TypedBody` CoreIR region.

    Stores basic blocks, explicit predecessor/successor edges, dominator and
    post-dominator trees, detected loops/loop headers, and dead-code markers.
    """

    var fn_decl_id: DeclId
    var entry: CfgBlockId
    var blocks: List[CfgBlock]
    var exit_blocks: List[CfgBlockId]
    var rpo_order: List[CfgBlockId]
    var rpo_index: List[Int]
    var post_order: List[CfgBlockId]
    var idom: List[CfgBlockId]
    var ipdom: List[CfgBlockId]
    var loop_headers: List[CfgBlockId]
    var loops: List[LoopInfo]
    var back_edges: List[CfgEdge]
    var dead_blocks: List[CfgBlockId]
    var dead_code_sites: List[DeadCodeSite]
    var op_to_block: Dict[OpId, CfgBlockId]
    var core_block_to_cfg: Dict[BlockId, CfgBlockId]
    var has_back_edge: Bool

    def __init__(out self, fn_decl_id: DeclId = DeclId.INVALID):
        self.fn_decl_id = fn_decl_id
        self.entry = CfgBlockId.INVALID
        self.blocks = List[CfgBlock]()
        self.exit_blocks = List[CfgBlockId]()
        self.rpo_order = List[CfgBlockId]()
        self.rpo_index = List[Int]()
        self.post_order = List[CfgBlockId]()
        self.idom = List[CfgBlockId]()
        self.ipdom = List[CfgBlockId]()
        self.loop_headers = List[CfgBlockId]()
        self.loops = List[LoopInfo]()
        self.back_edges = List[CfgEdge]()
        self.dead_blocks = List[CfgBlockId]()
        self.dead_code_sites = List[DeadCodeSite]()
        self.op_to_block = Dict[OpId, CfgBlockId]()
        self.core_block_to_cfg = Dict[BlockId, CfgBlockId]()
        self.has_back_edge = False

    @always_inline
    def block_count(self) -> Int:
        return len(self.blocks)

    def op_count(self) -> Int:
        var total = 0
        for i in range(len(self.blocks)):
            total += len(self.blocks[i].ops)
        return total

    def edge_count(self) -> Int:
        var total = 0
        for i in range(len(self.blocks)):
            total += len(self.blocks[i].edges_out)
        return total

    def add_block(
        mut self,
        core_block: BlockId = BlockId.INVALID,
        region_id: RegionId = RegionId.INVALID,
    ) -> CfgBlockId:
        var id = CfgBlockId(UInt32(len(self.blocks)))
        self.blocks.append(CfgBlock(id, core_block, region_id))
        if core_block.is_valid() and core_block not in self.core_block_to_cfg:
            self.core_block_to_cfg[core_block] = id
        if not self.entry.is_valid():
            self.entry = id
        return id

    def append_op(mut self, bb: CfgBlockId, op_ref: CfgOpRef):
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return
        self.blocks[bb.index()].add_op(op_ref)
        if op_ref.op_id.is_valid() and op_ref.op_id not in self.op_to_block:
            self.op_to_block[op_ref.op_id] = bb

    def add_edge(
        mut self,
        src: CfgBlockId,
        dst: CfgBlockId,
        kind: CfgEdgeKind = CfgEdgeKind.FALLTHROUGH,
        label: UInt32 = UInt32(0),
    ):
        if (
            not src.is_valid()
            or not dst.is_valid()
            or src.index() >= len(self.blocks)
            or dst.index() >= len(self.blocks)
        ):
            return
        var edge = CfgEdge(src, dst, kind, label)
        ref s_blk = self.blocks[src.index()]
        var has_succ = False
        for i in range(len(s_blk.succs)):
            if s_blk.succs[i] == dst:
                has_succ = True
                break
        if not has_succ:
            s_blk.succs.append(dst)
        var has_edge_out = False
        for i in range(len(s_blk.edges_out)):
            if (
                s_blk.edges_out[i].dst == dst
                and s_blk.edges_out[i].kind == kind
            ):
                has_edge_out = True
                break
        if not has_edge_out:
            s_blk.edges_out.append(edge)

        ref d_blk = self.blocks[dst.index()]
        var has_pred = False
        for i in range(len(d_blk.preds)):
            if d_blk.preds[i] == src:
                has_pred = True
                break
        if not has_pred:
            d_blk.preds.append(src)
        var has_edge_in = False
        for i in range(len(d_blk.edges_in)):
            if (
                d_blk.edges_in[i].src == src
                and d_blk.edges_in[i].kind == kind
            ):
                has_edge_in = True
                break
        if not has_edge_in:
            d_blk.edges_in.append(edge)

    def terminate(mut self, bb: CfgBlockId, var term: CfgTerminator):
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return
        if not self.blocks[bb.index()].is_open():
            return
        var kind = term.kind
        if kind == CfgTerminatorKind.FALLTHROUGH:
            self.add_edge(bb, term.true_target, CfgEdgeKind.FALLTHROUGH)
        elif kind == CfgTerminatorKind.BRANCH:
            self.add_edge(bb, term.true_target, CfgEdgeKind.BRANCH_TRUE)
            self.add_edge(bb, term.false_target, CfgEdgeKind.BRANCH_FALSE)
        elif kind == CfgTerminatorKind.SWITCH:
            for i in range(len(term.targets)):
                self.add_edge(
                    bb, term.targets[i], CfgEdgeKind.SWITCH_CASE, UInt32(i)
                )
            if term.false_target.is_valid():
                self.add_edge(bb, term.false_target, CfgEdgeKind.BRANCH_FALSE)
        elif kind == CfgTerminatorKind.RAISE:
            if term.true_target.is_valid():
                self.add_edge(bb, term.true_target, CfgEdgeKind.EXCEPT)
            else:
                self.blocks[bb.index()].is_exit = True
        elif kind == CfgTerminatorKind.BREAK:
            self.add_edge(bb, term.true_target, CfgEdgeKind.BREAK)
        elif kind == CfgTerminatorKind.CONTINUE:
            self.add_edge(bb, term.true_target, CfgEdgeKind.CONTINUE)
        elif (
            kind == CfgTerminatorKind.RETURN
            or kind == CfgTerminatorKind.UNREACHABLE
        ):
            self.blocks[bb.index()].is_exit = True
        self.blocks[bb.index()].terminator = term^

    def is_reachable(self, bb: CfgBlockId) -> Bool:
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return False
        return self.blocks[bb.index()].is_reachable

    def is_dead(self, bb: CfgBlockId) -> Bool:
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return True
        return self.blocks[bb.index()].is_dead

    def is_loop_header(self, bb: CfgBlockId) -> Bool:
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return False
        return self.blocks[bb.index()].is_loop_header

    def immediate_dominator(self, bb: CfgBlockId) -> CfgBlockId:
        if not bb.is_valid() or bb.index() >= len(self.idom):
            return CfgBlockId.INVALID
        return self.idom[bb.index()]

    def immediate_post_dominator(self, bb: CfgBlockId) -> CfgBlockId:
        if not bb.is_valid() or bb.index() >= len(self.ipdom):
            return CfgBlockId.INVALID
        return self.ipdom[bb.index()]

    def dominates(self, a: CfgBlockId, b: CfgBlockId) -> Bool:
        """Return True iff reachable block `a` dominates reachable block `b`."""
        if not a.is_valid() or not b.is_valid():
            return False
        var ai = a.index()
        var bi = b.index()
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
            var nxt = self.idom[cur.index()]
            if not nxt.is_valid() or nxt == cur:
                break
            cur = nxt
            steps += 1
        return False

    def strictly_dominates(self, a: CfgBlockId, b: CfgBlockId) -> Bool:
        return a != b and self.dominates(a, b)

    def common_dominator(self, a: CfgBlockId, b: CfgBlockId) -> CfgBlockId:
        """Cooper-Harvey-Kennedy dominator intersection."""
        if not a.is_valid() or not b.is_valid():
            return CfgBlockId.INVALID
        var ai = a.index()
        var bi = b.index()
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
            while self.rpo_index[f1.index()] > self.rpo_index[f2.index()]:
                var p1 = self.idom[f1.index()]
                if not p1.is_valid() or p1 == f1:
                    break
                f1 = p1
            while self.rpo_index[f2.index()] > self.rpo_index[f1.index()]:
                var p2 = self.idom[f2.index()]
                if not p2.is_valid() or p2 == f2:
                    break
                f2 = p2
        return f1

    def post_dominates(self, a: CfgBlockId, b: CfgBlockId) -> Bool:
        """Return True iff `a` post-dominates `b` across reachable exit paths."""
        if not a.is_valid() or not b.is_valid():
            return False
        var ai = a.index()
        var bi = b.index()
        if ai >= len(self.ipdom) or bi >= len(self.ipdom):
            return False
        if not self.is_reachable(a) or not self.is_reachable(b):
            return False
        if a == b:
            return True
        var cur = self.ipdom[bi]
        var steps = 0
        var lim = len(self.ipdom) + 1
        while cur.is_valid() and steps < lim:
            if cur == a:
                return True
            var nxt = self.ipdom[cur.index()]
            if not nxt.is_valid() or nxt == cur:
                break
            cur = nxt
            steps += 1
        return False

    def predecessors(self, bb: CfgBlockId) -> List[CfgBlockId]:
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return List[CfgBlockId]()
        return self.blocks[bb.index()].preds.copy()

    def successors(self, bb: CfgBlockId) -> List[CfgBlockId]:
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return List[CfgBlockId]()
        return self.blocks[bb.index()].succs.copy()

    def block_ops(self, bb: CfgBlockId) -> List[CfgOpRef]:
        if not bb.is_valid() or bb.index() >= len(self.blocks):
            return List[CfgOpRef]()
        return self.blocks[bb.index()].ops.copy()

    def reachable_blocks(self) -> List[CfgBlockId]:
        var out = List[CfgBlockId]()
        for i in range(len(self.rpo_order)):
            out.append(self.rpo_order[i])
        return out^

    def unreachable_blocks(self) -> List[CfgBlockId]:
        return self.dead_blocks.copy()

    def find_block_for_core_block(self, core_blk: BlockId) -> CfgBlockId:
        if case .some(bid) = self.core_block_to_cfg.find(core_blk):
            return bid
        return CfgBlockId.INVALID

    def find_block_for_op(self, op_id: OpId) -> CfgBlockId:
        if case .some(bid) = self.op_to_block.find(op_id):
            return bid
        return CfgBlockId.INVALID

    def finalize(mut self):
        """Recompute reachability, dominators, post-dominators, loops, and dead blocks."""
        _compute_cfg_analyses(self)


# ===-----------------------------------------------------------------------===#
# Dominance, post-dominance, loop detection, and dead-block analysis
# ===-----------------------------------------------------------------------===#


def _intersect_raw(
    a: Int, b: Int, rpo_idx: List[Int], idom: List[Int]
) -> Int:
    var f1 = a
    var f2 = b
    var steps = 0
    var lim = len(idom) * 2 + 2
    while f1 != f2 and steps < lim:
        steps += 1
        while rpo_idx[f1] > rpo_idx[f2]:
            var p1 = idom[f1]
            if p1 < 0 or p1 == f1:
                break
            f1 = p1
        while rpo_idx[f2] > rpo_idx[f1]:
            var p2 = idom[f2]
            if p2 < 0 or p2 == f2:
                break
            f2 = p2
    return f1


def _compute_post_dominators(mut cfg: SemanticCFG):
    """Compute post-dominators over reachable blocks via virtual exit node `n`."""
    var n = len(cfg.blocks)
    cfg.ipdom = List[CfgBlockId](capacity=n)
    for i in range(n):
        cfg.ipdom.append(CfgBlockId.INVALID)
        cfg.blocks[i].ipdom = CfgBlockId.INVALID

    var exits = List[Int]()
    cfg.exit_blocks.clear()
    for i in range(n):
        if not cfg.blocks[i].is_reachable:
            continue
        if len(cfg.blocks[i].succs) == 0 or cfg.blocks[i].is_exit:
            cfg.blocks[i].is_exit = True
            cfg.exit_blocks.append(cfg.blocks[i].id)
            exits.append(i)
    if len(exits) == 0:
        return

    var total = n + 1
    var v_exit = n
    var visited = List[Bool](capacity=total)
    var rpo_idx = List[Int](capacity=total)
    var idom_raw = List[Int](capacity=total)
    for _ in range(total):
        visited.append(False)
        rpo_idx.append(-1)
        idom_raw.append(-1)

    # Iterative DFS post-order on reversed CFG rooted at `v_exit`.
    var post = List[Int](capacity=total)
    var stack = List[Tuple[Int, Int]]()
    visited[v_exit] = True
    stack.append((v_exit, 0))
    while len(stack) > 0:
        var top_i = len(stack) - 1
        var cur = stack[top_i][0]
        var next_c = stack[top_i][1]
        var child_count = (
            len(exits) if cur == v_exit else len(cfg.blocks[cur].preds)
        )
        if next_c < child_count:
            stack[top_i] = (cur, next_c + 1)
            var nxt = (
                exits[next_c]
                if cur == v_exit
                else cfg.blocks[cur].preds[next_c].index()
            )
            if nxt >= 0 and nxt < n and cfg.blocks[nxt].is_reachable:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append((nxt, 0))
        else:
            _ = stack.pop()
            post.append(cur)

    var rpo = List[Int](capacity=len(post))
    for i in range(len(post) - 1, -1, -1):
        var node = post[i]
        rpo_idx[node] = len(rpo)
        rpo.append(node)

    idom_raw[v_exit] = v_exit
    var changed = True
    var iters = 0
    while changed and iters < total + 4:
        changed = False
        iters += 1
        for ri in range(1, len(rpo)):
            var b = rpo[ri]
            var new_idom = -1
            if cfg.blocks[b].is_exit:
                new_idom = v_exit
            ref succs = cfg.blocks[b].succs
            for si in range(len(succs)):
                var s = succs[si].index()
                if s < 0 or s >= n or idom_raw[s] < 0:
                    continue
                if new_idom < 0:
                    new_idom = s
                else:
                    new_idom = _intersect_raw(s, new_idom, rpo_idx, idom_raw)
            if new_idom >= 0 and idom_raw[b] != new_idom:
                idom_raw[b] = new_idom
                changed = True

    for i in range(n):
        var p = idom_raw[i]
        if p >= 0 and p < n:
            var pid = CfgBlockId(UInt32(p))
            cfg.ipdom[i] = pid
            cfg.blocks[i].ipdom = pid


def _compute_cfg_analyses(mut cfg: SemanticCFG):
    var n = len(cfg.blocks)
    cfg.rpo_order.clear()
    cfg.rpo_index.clear()
    cfg.post_order.clear()
    cfg.idom.clear()
    cfg.ipdom.clear()
    cfg.loop_headers.clear()
    cfg.loops.clear()
    cfg.back_edges.clear()
    cfg.dead_blocks.clear()
    cfg.exit_blocks.clear()
    cfg.has_back_edge = False

    if n == 0 or not cfg.entry.is_valid() or cfg.entry.index() >= n:
        return

    for i in range(n):
        ref blk = cfg.blocks[i]
        blk.is_reachable = False
        blk.is_dead = False
        blk.is_loop_header = False
        blk.idom = CfgBlockId.INVALID
        blk.ipdom = CfgBlockId.INVALID
        blk.dom_depth = -1
        blk.loop_header = CfgBlockId.INVALID
        cfg.rpo_index.append(-1)
        cfg.idom.append(CfgBlockId.INVALID)

    # 1. Iterative DFS reachability & post-order from `cfg.entry`.
    var visited = List[Bool](capacity=n)
    for _ in range(n):
        visited.append(False)
    var stack = List[Tuple[CfgBlockId, Int]]()
    var entry_i = cfg.entry.index()
    visited[entry_i] = True
    cfg.blocks[entry_i].is_reachable = True
    stack.append((cfg.entry, 0))
    while len(stack) > 0:
        var top_i = len(stack) - 1
        var cur = stack[top_i][0]
        var next_c = stack[top_i][1]
        var num_succs = len(cfg.blocks[cur.index()].succs)
        if next_c < num_succs:
            stack[top_i] = (cur, next_c + 1)
            var succ = cfg.blocks[cur.index()].succs[next_c]
            if (
                succ.is_valid()
                and succ.index() < n
                and not visited[succ.index()]
            ):
                visited[succ.index()] = True
                cfg.blocks[succ.index()].is_reachable = True
                stack.append((succ, 0))
        else:
            _ = stack.pop()
            cfg.post_order.append(cur)

    # 2. Reverse post-order and unreachable/dead block marking.
    for i in range(len(cfg.post_order) - 1, -1, -1):
        var bb = cfg.post_order[i]
        cfg.rpo_index[bb.index()] = len(cfg.rpo_order)
        cfg.rpo_order.append(bb)

    for i in range(n):
        if not cfg.blocks[i].is_reachable:
            cfg.blocks[i].is_dead = True
            if cfg.blocks[i].dead_reason == "":
                cfg.blocks[i].dead_reason = "unreachable"
            for j in range(len(cfg.blocks[i].ops)):
                cfg.blocks[i].ops[j].is_dead = True
            cfg.dead_blocks.append(cfg.blocks[i].id)

    # 3. Cooper-Harvey-Kennedy iterative dominator tree.
    cfg.idom[entry_i] = cfg.entry
    cfg.blocks[entry_i].idom = cfg.entry
    var changed = True
    var iters = 0
    while changed and iters < n + 4:
        changed = False
        iters += 1
        for ri in range(1, len(cfg.rpo_order)):
            var b = cfg.rpo_order[ri]
            var new_idom = CfgBlockId.INVALID
            ref preds = cfg.blocks[b.index()].preds
            for pi in range(len(preds)):
                var p = preds[pi]
                if not p.is_valid() or p.index() >= n:
                    continue
                if not cfg.idom[p.index()].is_valid():
                    continue
                if not new_idom.is_valid():
                    new_idom = p
                else:
                    new_idom = cfg.common_dominator(p, new_idom)
            if new_idom.is_valid() and cfg.idom[b.index()] != new_idom:
                cfg.idom[b.index()] = new_idom
                cfg.blocks[b.index()].idom = new_idom
                changed = True

    # Compute dominator tree depths for innermost-loop attribution.
    cfg.blocks[entry_i].dom_depth = 0
    for ri in range(1, len(cfg.rpo_order)):
        var bi = cfg.rpo_order[ri].index()
        var p = cfg.idom[bi]
        if p.is_valid() and p.index() < n and cfg.blocks[p.index()].dom_depth >= 0:
            cfg.blocks[bi].dom_depth = cfg.blocks[p.index()].dom_depth + 1

    # 4. Back-edge and natural loop-header detection.
    var header_to_loop_idx = Dict[CfgBlockId, Int]()
    for ri in range(len(cfg.rpo_order)):
        var src = cfg.rpo_order[ri]
        var num_s = len(cfg.blocks[src.index()].succs)
        for si in range(num_s):
            var dst = cfg.blocks[src.index()].succs[si]
            if not cfg.dominates(dst, src):
                continue
            cfg.has_back_edge = True
            cfg.back_edges.append(
                CfgEdge(src, dst, CfgEdgeKind.BACK_EDGE, UInt32(0))
            )
            cfg.blocks[dst.index()].is_loop_header = True
            var loop_idx: Int
            if case .some(existing_idx) = header_to_loop_idx.find(dst):
                loop_idx = existing_idx
            else:
                loop_idx = len(cfg.loops)
                header_to_loop_idx[dst] = loop_idx
                cfg.loop_headers.append(dst)
                cfg.loops.append(LoopInfo(dst))
            ref lp = cfg.loops[loop_idx]
            var has_latch = False
            for li in range(len(lp.latch_blocks)):
                if lp.latch_blocks[li] == src:
                    has_latch = True
                    break
            if not has_latch:
                lp.latch_blocks.append(src)

    # Collect natural loop body blocks and exit blocks for each header.
    for li in range(len(cfg.loops)):
        var header = cfg.loops[li].header
        var in_loop = List[Bool](capacity=n)
        for _ in range(n):
            in_loop.append(False)
        var body = List[CfgBlockId]()
        in_loop[header.index()] = True
        body.append(header)
        var work = List[CfgBlockId]()
        for lat_i in range(len(cfg.loops[li].latch_blocks)):
            var latch = cfg.loops[li].latch_blocks[lat_i]
            if not in_loop[latch.index()]:
                in_loop[latch.index()] = True
                body.append(latch)
                work.append(latch)
        while len(work) > 0:
            var cur = work.pop()
            ref preds = cfg.blocks[cur.index()].preds
            for pi in range(len(preds)):
                var p = preds[pi]
                if (
                    p.is_valid()
                    and p.index() < n
                    and cfg.blocks[p.index()].is_reachable
                    and not in_loop[p.index()]
                ):
                    in_loop[p.index()] = True
                    body.append(p)
                    work.append(p)
        var exits = List[CfgBlockId]()
        var header_depth = cfg.blocks[header.index()].dom_depth
        for bi in range(len(body)):
            var b = body[bi]
            var prev_hdr = cfg.blocks[b.index()].loop_header
            if (
                not prev_hdr.is_valid()
                or header_depth >= cfg.blocks[prev_hdr.index()].dom_depth
            ):
                cfg.blocks[b.index()].loop_header = header
            ref succs = cfg.blocks[b.index()].succs
            for si in range(len(succs)):
                var s = succs[si]
                if s.is_valid() and s.index() < n and not in_loop[s.index()]:
                    var dup = False
                    for ei in range(len(exits)):
                        if exits[ei] == s:
                            dup = True
                            break
                    if not dup:
                        exits.append(s)
        cfg.loops[li].body_blocks = body^
        cfg.loops[li].is_infinite = len(exits) == 0
        cfg.loops[li].exit_blocks = exits^

    # 5. Post-dominators over reachable blocks.
    _compute_post_dominators(cfg)


# ===-----------------------------------------------------------------------===#
# CoreIR -> SemanticCFG lowering (zero AST re-walk)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _LoopFrame(Copyable, Movable):
    var continue_target: CfgBlockId
    var break_target: CfgBlockId
    var saw_break: Bool


@fieldwise_init
struct _TryFrame(Copyable, Movable):
    var catch_target: CfgBlockId
    var has_handler: Bool


struct _CfgBuilder:
    var cfg: SemanticCFG
    var cur_bb: CfgBlockId
    var loop_stack: List[_LoopFrame]
    var try_stack: List[_TryFrame]
    var dead_reason: StaticString
    var is_comptime_dead: Bool

    def __init__(out self, fn_decl_id: DeclId):
        self.cfg = SemanticCFG(fn_decl_id)
        self.cur_bb = CfgBlockId.INVALID
        self.loop_stack = List[_LoopFrame]()
        self.try_stack = List[_TryFrame]()
        self.dead_reason = ""
        self.is_comptime_dead = False

    def _start_dead_block(
        mut self,
        core_blk: BlockId,
        region_id: RegionId,
        reason: StaticString,
        span_start: UInt32,
        span_end: UInt32,
        comptime_dead: Bool = False,
    ):
        """Redirect trailing ops after a terminator into a fresh unreachable block.

        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:261 (handleSemanticTerminatorOp)
        """
        var dead_bb = self.cfg.add_block(core_blk, region_id)
        self.cfg.blocks[dead_bb.index()].is_dead = True
        self.cfg.blocks[dead_bb.index()].is_comptime_dead = comptime_dead
        self.cfg.blocks[dead_bb.index()].dead_reason = reason
        self.cfg.blocks[dead_bb.index()].dead_span_start = span_start
        self.cfg.blocks[dead_bb.index()].dead_span_end = span_end
        self.cur_bb = dead_bb
        self.dead_reason = reason
        self.is_comptime_dead = comptime_dead

    def _record_op(
        mut self,
        op_id: OpId,
        core_blk: BlockId,
        region_id: RegionId,
        op: CoreOp,
    ):
        var is_dead = self.dead_reason != ""
        var op_ref = CfgOpRef.from_core_op(
            op_id, core_blk, region_id, op, is_dead=is_dead
        )
        self.cfg.append_op(self.cur_bb, op_ref)
        if is_dead:
            self.cfg.dead_code_sites.append(
                DeadCodeSite(
                    self.cur_bb,
                    op_id,
                    self.dead_reason,
                    op.span_start,
                    op.span_end,
                    self.is_comptime_dead,
                )
            )

    def _op_regions(self, body: TypedBody, op: CoreOp) -> List[RegionId]:
        var out = List[RegionId](capacity=Int(op.region_count))
        var start = Int(op.region_start)
        var total = len(body.ir.op_regions)
        for i in range(Int(op.region_count)):
            var idx = start + i
            if idx >= 0 and idx < total:
                out.append(body.ir.op_regions[idx])
        return out^

    @always_inline
    def _is_live_open(self) -> Bool:
        return (
            self.cur_bb.is_valid()
            and self.dead_reason == ""
            and self.cfg.blocks[self.cur_bb.index()].is_open()
        )

    def _lower_region(mut self, body: TypedBody, region_id: RegionId):
        if not region_id.is_valid() or region_id.raw >= UInt32(
            len(body.ir.regions)
        ):
            return
        var blocks = body.ir.get_region_blocks(region_id)
        for bi in range(len(blocks)):
            var core_blk = blocks[bi]
            if bi > 0:
                var next_bb = self.cfg.add_block(core_blk, region_id)
                if self._is_live_open():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(next_bb)
                    )
                else:
                    # Preceding block already terminated; subsequent block is
                    # unreachable unless targeted by an explicit edge.
                    self.dead_reason = "unreachable"
                self.cur_bb = next_bb
            self._lower_block_ops(body, core_blk, region_id)

    def _is_never_type(self, body: TypedBody, ty: TypeId) -> Bool:
        if not ty.is_valid() or Int(ty.raw) >= len(body.ir.types):
            return False
        return body.ir.types.get(ty).kind == CoreTypeKind.NEVER

    def _is_diverging_name(self, name: String) -> Bool:
        return (
            name == "abort"
            or name == "trap"
            or name == "llvm.trap"
            or name == "os.abort"
            or name == "std.os.abort"
            or name == "_abort"
            or name == "__builtin_trap"
            or name == "__mlir_op.kgen.unreachable"
        )

    def _is_diverging_call(
        self, body: TypedBody, op_id: OpId, op: CoreOp
    ) -> Bool:
        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:261 (handleSemanticTerminatorOp)
        if self._is_never_type(body, op.type_id):
            return True
        var res_v = body.ir.get_op_result(op_id, 0)
        if res_v.is_valid() and Int(res_v.raw) < len(body.ir.value_types):
            if self._is_never_type(body, body.ir.value_types[Int(res_v.raw)]):
                return True
        if op.name_sym.is_valid():
            if self._is_diverging_name(body.ir.resolve_str(op.name_sym)):
                return True
        if op.callee_decl.is_valid():
            for di in range(len(body.ir.decls)):
                ref d = body.ir.decls[di]
                if d.decl_id != op.callee_decl:
                    continue
                if self._is_never_type(body, d.return_type):
                    return True
                if d.name.is_valid():
                    if self._is_diverging_name(body.ir.resolve_str(d.name)):
                        return True
                break
        return False

    def _lower_block_ops(
        mut self, body: TypedBody, core_blk: BlockId, region_id: RegionId
    ):
        if not core_blk.is_valid() or core_blk.raw >= UInt32(
            len(body.ir.blocks)
        ):
            return
        var ops = body.ir.get_block_ops(core_blk)
        for oi in range(len(ops)):
            var op_id = ops[oi]
            if not op_id.is_valid() or op_id.raw >= UInt32(len(body.ir.ops)):
                continue
            var op = body.ir.ops[Int(op_id.raw)]
            var k = op.kind

            # Semantic terminators (`LowerSemanticCF.cpp:641-691`).
            if k == CoreOpKind.LIT_RETURN:
                self._record_op(op_id, core_blk, region_id, op)
                self.cfg.terminate(
                    self.cur_bb,
                    CfgTerminator.ret(op_id, op.span_start, op.span_end),
                )
                self._start_dead_block(
                    core_blk,
                    region_id,
                    "return statement",
                    op.span_start,
                    op.span_end,
                )
                continue

            if k == CoreOpKind.HLCF_RAISE:
                self._record_op(op_id, core_blk, region_id, op)
                var catch_bb = CfgBlockId.INVALID
                if len(self.try_stack) > 0:
                    ref tf = self.try_stack[len(self.try_stack) - 1]
                    if tf.has_handler:
                        catch_bb = tf.catch_target
                self.cfg.terminate(
                    self.cur_bb,
                    CfgTerminator.raise_term(
                        op_id, catch_bb, op.span_start, op.span_end
                    ),
                )
                self._start_dead_block(
                    core_blk,
                    region_id,
                    "raise statement",
                    op.span_start,
                    op.span_end,
                )
                continue

            if k == CoreOpKind.HLCF_BREAK:
                self._record_op(op_id, core_blk, region_id, op)
                if len(self.loop_stack) > 0:
                    var top = len(self.loop_stack) - 1
                    var brk_dst = self.loop_stack[top].break_target
                    self.loop_stack[top].saw_break = True
                    self.cfg.terminate(
                        self.cur_bb,
                        CfgTerminator.break_term(
                            op_id, brk_dst, op.span_start, op.span_end
                        ),
                    )
                else:
                    self.cfg.terminate(
                        self.cur_bb,
                        CfgTerminator.unreachable(
                            op_id, op.span_start, op.span_end
                        ),
                    )
                self._start_dead_block(
                    core_blk,
                    region_id,
                    "break statement",
                    op.span_start,
                    op.span_end,
                )
                continue

            if k == CoreOpKind.HLCF_CONTINUE:
                self._record_op(op_id, core_blk, region_id, op)
                if len(self.loop_stack) > 0:
                    var cont_dst = self.loop_stack[
                        len(self.loop_stack) - 1
                    ].continue_target
                    self.cfg.terminate(
                        self.cur_bb,
                        CfgTerminator.continue_term(
                            op_id, cont_dst, op.span_start, op.span_end
                        ),
                    )
                else:
                    self.cfg.terminate(
                        self.cur_bb,
                        CfgTerminator.unreachable(
                            op_id, op.span_start, op.span_end
                        ),
                    )
                self._start_dead_block(
                    core_blk,
                    region_id,
                    "continue statement",
                    op.span_start,
                    op.span_end,
                )
                continue

            # Structured control flow with nested CoreRegions.
            if (
                k == CoreOpKind.HLCF_RUNTIME_IF
                or k == CoreOpKind.HLCF_COMPTIME_IF
            ):
                self._lower_if(body, op_id, core_blk, region_id, op)
                continue

            if k == CoreOpKind.HLCF_COMPTIME_MATCH:
                self._lower_match(body, op_id, core_blk, region_id, op)
                continue

            if (
                k == CoreOpKind.HLCF_RUNTIME_WHILE
                or k == CoreOpKind.HLCF_RUNTIME_FOR
                or k == CoreOpKind.HLCF_COMPTIME_WHILE
                or k == CoreOpKind.HLCF_COMPTIME_FOR
            ):
                self._lower_loop(body, op_id, core_blk, region_id, op)
                continue

            if k == CoreOpKind.HLCF_TRY:
                self._lower_try(body, op_id, core_blk, region_id, op)
                continue

            # Coroutine suspend/await region is fallthrough only
            # (`LowerSemanticCF.cpp:757-762`).
            if k == CoreOpKind.CO_SUSPEND:
                self._record_op(op_id, core_blk, region_id, op)
                var regs = self._op_regions(body, op)
                for ri in range(len(regs)):
                    self._lower_region(body, regs[ri])
                continue

            # Diverging calls (`abort`, `trap`, `llvm.trap`, `os.abort`, `Never` return)
            # terminate the block so aborted branches do not merge into continuations.
            if (
                k == CoreOpKind.LIT_CALL or k == CoreOpKind.POP_CALL
            ) and self._is_diverging_call(body, op_id, op):
                self._record_op(op_id, core_blk, region_id, op)
                self.cfg.terminate(
                    self.cur_bb,
                    CfgTerminator.unreachable(
                        op_id, op.span_start, op.span_end
                    ),
                )
                self._start_dead_block(
                    core_blk,
                    region_id,
                    "diverging call",
                    op.span_start,
                    op.span_end,
                )
                continue

            # Nested functions & type declarations are separate CFGs
            # (`LowerSemanticCF.cpp:210,563,766,1021`).
            self._record_op(op_id, core_blk, region_id, op)

    def _lower_if(
        mut self,
        body: TypedBody,
        op_id: OpId,
        core_blk: BlockId,
        region_id: RegionId,
        op: CoreOp,
    ):
        """Lower `HLCF_RUNTIME_IF` / `HLCF_COMPTIME_IF` into diamond/branch CFG.

        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:310 (lowerIfOp)
        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:890 (IfOp / ComptimeIfOp)
        """
        self._record_op(op_id, core_blk, region_id, op)
        var regs = self._op_regions(body, op)
        var saved_dead = self.dead_reason
        var saved_ct_dead = self.is_comptime_dead
        var header_bb = self.cur_bb

        if len(regs) == 0:
            return

        var join_bb = self.cfg.add_block(core_blk, region_id)
        var any_falls_through = False

        if len(regs) == 1:
            # Single-arm `if`: `header -> (then_bb, join_bb)`.
            var then_entry = self.cfg.add_block(
                _first_block_of(body, regs[0]), regs[0]
            )
            self.cfg.terminate(
                header_bb,
                CfgTerminator.branch(
                    op_id, then_entry, join_bb, op.span_start, op.span_end
                ),
            )
            self.cur_bb = then_entry
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead
            self._lower_region(body, regs[0])
            if self._is_live_open():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(join_bb)
                )
            any_falls_through = True
        elif len(regs) == 2:
            # Two-arm `if`/`else`: diamond `header -> (then_bb, else_bb) -> join_bb`.
            var then_entry = self.cfg.add_block(
                _first_block_of(body, regs[0]), regs[0]
            )
            var else_entry = self.cfg.add_block(
                _first_block_of(body, regs[1]), regs[1]
            )
            self.cfg.terminate(
                header_bb,
                CfgTerminator.branch(
                    op_id, then_entry, else_entry, op.span_start, op.span_end
                ),
            )

            self.cur_bb = then_entry
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead
            self._lower_region(body, regs[0])
            if self._is_live_open():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(join_bb)
                )
                any_falls_through = True

            self.cur_bb = else_entry
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead
            self._lower_region(body, regs[1])
            if self._is_live_open():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(join_bb)
                )
                any_falls_through = True
        else:
            # Multi-arm `if`/`elif`/`else`: switch fan-out to each arm.
            var arm_entries = List[CfgBlockId](capacity=len(regs))
            for ri in range(len(regs)):
                arm_entries.append(
                    self.cfg.add_block(_first_block_of(body, regs[ri]), regs[ri])
                )
            self.cfg.terminate(
                header_bb,
                CfgTerminator.switch_term(
                    op_id,
                    arm_entries.copy(),
                    CfgBlockId.INVALID,
                    op.span_start,
                    op.span_end,
                ),
            )
            for ri in range(len(regs)):
                self.cur_bb = arm_entries[ri]
                self.dead_reason = saved_dead
                self.is_comptime_dead = saved_ct_dead
                self._lower_region(body, regs[ri])
                if self._is_live_open():
                    self.cfg.terminate(
                        self.cur_bb, CfgTerminator.fallthrough(join_bb)
                    )
                    any_falls_through = True

        self.cur_bb = join_bb
        if not any_falls_through and saved_dead == "":
            self.cfg.blocks[join_bb.index()].is_dead = True
            self.cfg.blocks[join_bb.index()].is_comptime_dead = (
                op.kind == CoreOpKind.HLCF_COMPTIME_IF
            )
            self.cfg.blocks[join_bb.index()].dead_reason = (
                "if statement with then/else that do not fall through"
            )
            self.dead_reason = (
                "if statement with then/else that do not fall through"
            )
            self.is_comptime_dead = op.kind == CoreOpKind.HLCF_COMPTIME_IF
        else:
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead

    def _lower_match(
        mut self,
        body: TypedBody,
        op_id: OpId,
        core_blk: BlockId,
        region_id: RegionId,
        op: CoreOp,
    ):
        """Lower `HLCF_COMPTIME_MATCH` into switch CFG across arm regions.

        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:403 (lowerMatchOp)
        """
        self._record_op(op_id, core_blk, region_id, op)
        var regs = self._op_regions(body, op)
        if len(regs) == 0:
            return
        var saved_dead = self.dead_reason
        var saved_ct_dead = self.is_comptime_dead
        var header_bb = self.cur_bb
        var join_bb = self.cfg.add_block(core_blk, region_id)
        var targets = List[CfgBlockId](capacity=len(regs))
        for ri in range(len(regs)):
            targets.append(
                self.cfg.add_block(_first_block_of(body, regs[ri]), regs[ri])
            )
        self.cfg.terminate(
            header_bb,
            CfgTerminator.switch_term(
                op_id,
                targets.copy(),
                join_bb,
                op.span_start,
                op.span_end,
            ),
        )
        for ri in range(len(regs)):
            self.cur_bb = targets[ri]
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead
            self._lower_region(body, regs[ri])
            if self._is_live_open():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(join_bb)
                )
        self.cur_bb = join_bb
        self.dead_reason = saved_dead
        self.is_comptime_dead = saved_ct_dead

    def _lower_loop(
        mut self,
        body: TypedBody,
        op_id: OpId,
        core_blk: BlockId,
        region_id: RegionId,
        op: CoreOp,
    ):
        """Lower `while`/`for` loop CoreOp into header, body, optional else, and exit blocks.

        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:455 (lowerLITLoop)
        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:519 (lowerParamFor)
        """
        self._record_op(op_id, core_blk, region_id, op)
        var regs = self._op_regions(body, op)
        var saved_dead = self.dead_reason
        var saved_ct_dead = self.is_comptime_dead
        var is_infinite_while = (
            op.kind == CoreOpKind.HLCF_RUNTIME_WHILE
            and (op.flags & LIFE_FLAG_INFINITE_LOOP) != UInt8(0)
        )

        var header_bb = self.cfg.add_block(core_blk, region_id)
        var body_entry = (
            self.cfg.add_block(_first_block_of(body, regs[0]), regs[0])
            if len(regs) > 0
            else self.cfg.add_block(core_blk, region_id)
        )
        var after_bb = self.cfg.add_block(core_blk, region_id)

        if self._is_live_open():
            self.cfg.terminate(
                self.cur_bb, CfgTerminator.fallthrough(header_bb)
            )

        var false_dst = after_bb
        var else_entry = CfgBlockId.INVALID
        if not is_infinite_while and len(regs) >= 2:
            else_entry = self.cfg.add_block(
                _first_block_of(body, regs[1]), regs[1]
            )
            false_dst = else_entry

        if is_infinite_while:
            # `while True:` never exits through the loop header; exits occur
            # only via `break`/`return`/`raise`.
            self.cfg.terminate(
                header_bb,
                CfgTerminator.fallthrough(
                    body_entry, op_id, op.span_start, op.span_end
                ),
            )
        else:
            self.cfg.terminate(
                header_bb,
                CfgTerminator.branch(
                    op_id, body_entry, false_dst, op.span_start, op.span_end
                ),
            )

        self.loop_stack.append(_LoopFrame(header_bb, after_bb, False))
        self.cur_bb = body_entry
        self.dead_reason = saved_dead
        self.is_comptime_dead = saved_ct_dead
        if len(regs) > 0:
            self._lower_region(body, regs[0])
        if self._is_live_open():
            self.cfg.terminate(
                self.cur_bb, CfgTerminator.fallthrough(header_bb)
            )
        var popped = self.loop_stack.pop()

        if else_entry.is_valid():
            self.cur_bb = else_entry
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead
            self._lower_region(body, regs[1])
            if self._is_live_open():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(after_bb)
                )

        self.cur_bb = after_bb
        if is_infinite_while and not popped.saw_break and saved_dead == "":
            self.cfg.blocks[after_bb.index()].is_dead = True
            self.cfg.blocks[after_bb.index()].dead_reason = (
                "infinite loop without break"
            )
            self.dead_reason = "infinite loop without break"
            self.is_comptime_dead = False
        else:
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead

    def _lower_try(
        mut self,
        body: TypedBody,
        op_id: OpId,
        core_blk: BlockId,
        region_id: RegionId,
        op: CoreOp,
    ):
        """Lower `HLCF_TRY` into protected try body, optional handlers, finally, and join block.

        # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:775 (LIT::TryOp)
        """
        self._record_op(op_id, core_blk, region_id, op)
        var regs = self._op_regions(body, op)
        if len(regs) == 0:
            return
        var saved_dead = self.dead_reason
        var saved_ct_dead = self.is_comptime_dead

        var try_entry = self.cfg.add_block(
            _first_block_of(body, regs[0]), regs[0]
        )
        var join_bb = self.cfg.add_block(core_blk, region_id)

        if self._is_live_open():
            self.cfg.terminate(
                self.cur_bb, CfgTerminator.fallthrough(try_entry)
            )

        var has_finally = (
            (op.flags & LIFE_FLAG_TRY_HAS_FINALLY) != UInt8(0)
            and len(regs) >= 2
        )
        var handler_end = (len(regs) - 1) if has_finally else len(regs)
        var has_handler = handler_end > 1
        var finally_entry = CfgBlockId.INVALID
        if has_finally:
            var finally_reg = regs[len(regs) - 1]
            finally_entry = self.cfg.add_block(
                _first_block_of(body, finally_reg), finally_reg
            )

        var dispatch_bb = CfgBlockId.INVALID
        var handler_entries = List[CfgBlockId]()
        if has_handler:
            for ri in range(1, handler_end):
                handler_entries.append(
                    self.cfg.add_block(_first_block_of(body, regs[ri]), regs[ri])
                )
            if len(handler_entries) == 1:
                dispatch_bb = handler_entries[0]
            else:
                dispatch_bb = self.cfg.add_block(core_blk, region_id)
                self.cfg.terminate(
                    dispatch_bb,
                    CfgTerminator.switch_term(
                        op_id,
                        handler_entries.copy(),
                        CfgBlockId.INVALID,
                        op.span_start,
                        op.span_end,
                    ),
                )
        elif has_finally:
            dispatch_bb = finally_entry

        var normal_dst = finally_entry if has_finally else join_bb
        self.try_stack.append(
            _TryFrame(dispatch_bb, has_handler or has_finally)
        )
        self.cur_bb = try_entry
        self.dead_reason = saved_dead
        self.is_comptime_dead = saved_ct_dead
        self._lower_region(body, regs[0])
        if self._is_live_open():
            self.cfg.terminate(
                self.cur_bb, CfgTerminator.fallthrough(normal_dst)
            )
        _ = self.try_stack.pop()

        # Connect handlers/finally as reachable via potential raise inside try body.
        if (has_handler or has_finally) and dispatch_bb.is_valid():
            self.cfg.add_edge(try_entry, dispatch_bb, CfgEdgeKind.EXCEPT)
        for hi in range(len(handler_entries)):
            if has_finally:
                self.try_stack.append(_TryFrame(finally_entry, True))
            self.cur_bb = handler_entries[hi]
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead
            self._lower_region(body, regs[hi + 1])
            if self._is_live_open():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(normal_dst)
                )
            if has_finally:
                self.cfg.add_edge(
                    handler_entries[hi], finally_entry, CfgEdgeKind.EXCEPT
                )
                _ = self.try_stack.pop()

        if has_finally:
            var finally_reg = regs[len(regs) - 1]
            self.cur_bb = finally_entry
            self.dead_reason = saved_dead
            self.is_comptime_dead = saved_ct_dead
            self._lower_region(body, finally_reg)
            var finally_falls_through = False
            if self._is_live_open():
                self.cfg.terminate(
                    self.cur_bb, CfgTerminator.fallthrough(join_bb)
                )
                finally_falls_through = True
            self.cur_bb = join_bb
            if not finally_falls_through and saved_dead == "":
                self.cfg.blocks[join_bb.index()].is_dead = True
                self.cfg.blocks[join_bb.index()].dead_reason = (
                    "finally block does not fall through"
                )
                self.dead_reason = "finally block does not fall through"
                self.is_comptime_dead = False
            else:
                self.dead_reason = saved_dead
                self.is_comptime_dead = saved_ct_dead
            return

        self.cur_bb = join_bb
        self.dead_reason = saved_dead
        self.is_comptime_dead = saved_ct_dead


def _first_block_of(body: TypedBody, region_id: RegionId) -> BlockId:
    if not region_id.is_valid() or region_id.raw >= UInt32(
        len(body.ir.regions)
    ):
        return BlockId.INVALID
    var blocks = body.ir.get_region_blocks(region_id)
    if len(blocks) == 0:
        return BlockId.INVALID
    return blocks[0]


def build_semantic_cfg_for_region(
    body: TypedBody, region_id: RegionId
) -> SemanticCFG:
    """Build a finalized `SemanticCFG` for one `CoreRegion` of `body.ir`.

    # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:1052 (LowerSemanticCF::run)
    """
    var builder = _CfgBuilder(body.fn_decl_id)
    var entry_core_blk = _first_block_of(body, region_id)
    builder.cur_bb = builder.cfg.add_block(entry_core_blk, region_id)
    builder.cfg.entry = builder.cur_bb
    builder._lower_region(body, region_id)
    builder.cfg.finalize()
    var out = builder.cfg.copy()
    return out^


def build_semantic_cfg(body: TypedBody) -> SemanticCFG:
    """Build the single `SemanticCFG` directly from `body`'s root CoreIR region.

    Zero AST re-walk and zero re-lowering: consumes `TypedBody.ir` directly.

    # upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:1052 (LowerSemanticCF::run)
    """
    return build_semantic_cfg_for_region(body, body.region_id)
