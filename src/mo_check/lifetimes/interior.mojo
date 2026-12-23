"""Phase 5 Layer 3: Flow-sensitive `InteriorOriginTracker`, `OriginSubtree`
self-invalidation, closure origin outlining/promotion, and conservative
`#lit.any.origin` lifetime extension (`07-origins-and-interior-origins.md` §4).

Independent Layer 3 peer of `exclusivity.mojo` (imports ONLY `cfg`,
`origin_utils`, and lower packages — strictly acyclic DAG!).
"""

from std.collections import (
    Dict,
    List,
    Optional,
    Set,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalContext
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
)
from mo_check.ir.ids import (
    DeclId,
    ExprId,
    FileSpan,
    OriginId,
    SliceSpan,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.origins import (
    OriginArena,
    OriginMutability,
    OriginSetElem,
)
from mo_check.ir.types import (
    AccessPerm,
    ArgConvention,
    FnMetadata,
    LoweredArgConvention,
)
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.sema.infer_core import (
    ClosureCaptureInfo,
    Phase3Summary,
    ResolvedCallInfo,
    p3_expr_key,
)
from mo_check.sema.phase5_seal import Phase5SealedData
from mo_check.syntax.ast import (
    AstBinaryOp,
    AstMagicKind,
    AstUnaryOp,
)
from .access_contract import (
    build_call_arg_places,
    compute_effective_accesses,
    substitute_access_origin,
)
from .cfg import (
    CfgBlockId,
    CfgOp,
    CfgOpId,
    CfgOpKind,
    CfgValueId,
    SemanticCFG,
    expand_closure_capture_infos_transitive,
    is_fn_like_type_m5,
    resolve_decl_closure_capture_infos,
    resolve_expr_closure_capture_infos,
    resolve_expr_closure_capture_origins,
    resolve_expr_wrapper_closure_capture_origins,
    type_contains_nonthin_fn_type,
)
from .origin_utils import (
    canonical_origin_key,
    collect_embedded_origins,
    element_origin_may_invalidate_base,
    format_origin_in,
    install_fn_where_assumptions_phase5,
    is_register_passable,
    is_statically_immut_view_type,
    origin_has_any_origin_in,
    origin_has_element,
)
from .place_resolver import (
    build_call_origin_subst,
    extract_callee_meta,
    is_untracked_or_invalid_origin,
    resolve_place,
)
from .scratch import Phase5Scratch


comptime MAX_INTERIOR_DATAFLOW_ITERS: Int = 64
comptime ENTRY_PSEUDO_OP = CfgOpId(0xFFFF_FFFE)
comptime BLOCK_ENTRY_OP_TAG: UInt32 = 0x4000_0000
comptime BLOCK_END_OP_TAG: UInt32 = 0x2000_0000


# ============================================================================
# 3-State `InteriorEntry` Lattice & Result Structs (`07` §4.1)
# ============================================================================


def _block_entry_op(bb: CfgBlockId) -> CfgOpId:
    """Synthetic program point strictly at the entry of `bb` (before `bb.ops[0]`).
    """
    return CfgOpId(BLOCK_ENTRY_OP_TAG | bb.raw)


def _is_block_entry_op(op: CfgOpId) -> Bool:
    return (
        op.is_valid()
        and op != ENTRY_PSEUDO_OP
        and (op.raw & BLOCK_ENTRY_OP_TAG) != 0
        and (op.raw & 0x8000_0000) == 0
    )


def _block_entry_op_block(op: CfgOpId) -> CfgBlockId:
    return CfgBlockId(op.raw & ~BLOCK_ENTRY_OP_TAG)


def _block_end_op(bb: CfgBlockId) -> CfgOpId:
    """Synthetic program point at the terminator of `bb` (after all ops in `bb`,
    before all strictly dominated successor blocks — matching MLIR structured CF
    `findCommonAncestor` in `CheckLifetimes.cpp:1703-1717`).
    """
    return CfgOpId(BLOCK_END_OP_TAG | bb.raw)


def _is_block_end_op(op: CfgOpId) -> Bool:
    return (
        op.is_valid()
        and op != ENTRY_PSEUDO_OP
        and (op.raw & BLOCK_END_OP_TAG) != 0
        and (op.raw & (BLOCK_ENTRY_OP_TAG | 0x8000_0000)) == 0
    )


def _block_end_op_block(op: CfgOpId) -> CfgBlockId:
    return CfgBlockId(op.raw & ~BLOCK_END_OP_TAG)


def _op_block_and_pos(cfg: SemanticCFG, op: CfgOpId) -> Tuple[CfgBlockId, Int]:
    """Returns `(block_id, pos)` where `pos`: 0=entry, 1=normal op, 2=end/term.
    """
    if op == ENTRY_PSEUDO_OP:
        return (cfg.entry, 0)
    if _is_block_entry_op(op):
        return (_block_entry_op_block(op), 0)
    if _is_block_end_op(op):
        return (_block_end_op_block(op), 2)
    if op.is_valid() and Int(op.raw) < len(cfg.ops):
        return (cfg.ops[Int(op.raw)].block, 1)
    return (CfgBlockId.INVALID, 1)


def _block_end_note_span(
    cfg: SemanticCFG, bb: CfgBlockId, dm: DeclMaterializer
) -> FileSpan:
    if bb.is_valid() and Int(bb.raw) < len(cfg.blocks):
        var bi = Int(bb.raw)
        if dm.files.has_file(cfg.file_id):
            match cfg.blocks[bi].term:
                case .cond_branch(ce, _, _):
                    if ce.is_valid():
                        return dm.files.asts[Int(cfg.ast_idx)].get_expr(ce).span
                case .switch_branch(se, _):
                    if se.is_valid():
                        return dm.files.asts[Int(cfg.ast_idx)].get_expr(se).span
                case _:
                    pass
        if len(cfg.blocks[bi].ops) > 0:
            var lop = cfg.blocks[bi].ops[len(cfg.blocks[bi].ops) - 1]
            if lop.is_valid() and Int(lop.raw) < len(cfg.ops):
                return cfg.ops[Int(lop.raw)].span
    return cfg.span


def _block_entry_note_span(
    cfg: SemanticCFG, bb: CfgBlockId, dm: DeclMaterializer
) -> FileSpan:
    if bb.is_valid() and Int(bb.raw) < len(cfg.blocks):
        var bi = Int(bb.raw)
        if bi < len(cfg.dom.idom):
            var idom_bb = cfg.dom.idom[bi]
            if idom_bb.is_valid() and Int(idom_bb.raw) < len(cfg.blocks):
                return _block_end_note_span(cfg, idom_bb, dm)
        if len(cfg.blocks[bi].ops) > 0:
            var fop = cfg.blocks[bi].ops[0]
            if fop.is_valid() and Int(fop.raw) < len(cfg.ops):
                return cfg.ops[Int(fop.raw)].span
    return cfg.span


def _dom_op_safe(cfg: SemanticCFG, a: CfgOpId, b: CfgOpId) -> Bool:
    """Dominance check over `CfgOpId` handling `ENTRY_PSEUDO_OP`, `_block_entry_op`,
    and `_block_end_op`.
    """
    if not a.is_valid() or not b.is_valid():
        return False
    if a == ENTRY_PSEUDO_OP:
        return True
    if b == ENTRY_PSEUDO_OP:
        return a == ENTRY_PSEUDO_OP
    if a == b:
        return True
    var a_bp = _op_block_and_pos(cfg, a)
    var b_bp = _op_block_and_pos(cfg, b)
    if a_bp[1] != 1 or b_bp[1] != 1:
        if not a_bp[0].is_valid() or not b_bp[0].is_valid():
            return False
        if a_bp[0] == b_bp[0]:
            return a_bp[1] <= b_bp[1]
        return cfg.dom.dominates_block(a_bp[0], b_bp[0])
    return cfg.dom.dominates_op(cfg, a, b)


def _common_dom_op_safe(cfg: SemanticCFG, a: CfgOpId, b: CfgOpId) -> CfgOpId:
    """Lowest common dominating `CfgOpId` handling `ENTRY_PSEUDO_OP`, synthetic
    block anchors, and `INVALID`.
    """
    if not a.is_valid():
        return b
    if not b.is_valid():
        return a
    if a == ENTRY_PSEUDO_OP or b == ENTRY_PSEUDO_OP:
        return ENTRY_PSEUDO_OP
    var a_bp = _op_block_and_pos(cfg, a)
    var b_bp = _op_block_and_pos(cfg, b)
    if a_bp[1] != 1 or b_bp[1] != 1:
        if not a_bp[0].is_valid() or not b_bp[0].is_valid():
            return ENTRY_PSEUDO_OP
        if a_bp[0] == b_bp[0]:
            return _block_entry_op(a_bp[0])
        var cbb = cfg.dom.find_common_dom_block(a_bp[0], b_bp[0])
        if cbb.is_valid():
            return _block_end_op(cbb)
        return ENTRY_PSEUDO_OP
    var c = cfg.dom.find_common_dom_op(cfg, a, b)
    if c.is_valid():
        return c
    return ENTRY_PSEUDO_OP


def _op_region_id(cfg: SemanticCFG, op: CfgOpId) -> UInt32:
    if op == ENTRY_PSEUDO_OP or not op.is_valid():
        return 0
    var bp = _op_block_and_pos(cfg, op)
    if bp[0].is_valid() and Int(bp[0].raw) < len(cfg.blocks):
        return cfg.blocks[Int(bp[0].raw)].region_id
    return 0


def _lift_to_common_region(
    cfg: SemanticCFG, op: CfgOpId, other: CfgOpId
) -> CfgOpId:
    """Lifts `op` up its enclosing structured region chain until `op`'s region is
    an ancestor of `other`'s region (`CheckLifetimes.cpp:1696-1701`)."""
    if not op.is_valid() or op == ENTRY_PSEUDO_OP:
        return op
    var other_r = _op_region_id(cfg, other)
    var anc = Set[UInt32]()
    var cur_r = other_r
    var steps = 0
    var lim = len(cfg.region_parent_region) + 1
    while steps < lim:
        anc.add(cur_r)
        if cur_r == 0 or Int(cur_r) >= len(cfg.region_parent_region):
            break
        var pr = cfg.region_parent_region[Int(cur_r)]
        if pr == cur_r:
            break
        cur_r = pr
        steps += 1
    anc.add(0)
    var cur_op = op
    steps = 0
    while steps < lim:
        var cr = _op_region_id(cfg, cur_op)
        if cr in anc or cr == 0 or Int(cr) >= len(cfg.region_parent_op):
            break
        var pop = cfg.region_parent_op[Int(cr)]
        if not pop.is_valid() or pop == cur_op:
            break
        cur_op = pop
        steps += 1
    return cur_op


def _find_nearest_common_ancestor(
    cfg: SemanticCFG,
    op1: CfgOpId,
    op2: CfgOpId,
    merge_bb: CfgBlockId = CfgBlockId.INVALID,
) -> CfgOpId:
    """Selects the shorter-lifetime valid defining point across a CFG join
    (`CheckLifetimes.cpp:1707-1717`)."""
    if op1 == op2:
        return op1
    if not op1.is_valid():
        return op2
    if not op2.is_valid():
        return op1
    var b1 = _op_block_and_pos(cfg, op1)[0]
    var b2 = _op_block_and_pos(cfg, op2)[0]
    if b1.is_valid() and b1 == b2:
        return op2 if _dom_op_safe(cfg, op1, op2) else op1
    var c1 = _lift_to_common_region(cfg, op1, op2)
    var c2 = _lift_to_common_region(cfg, op2, op1)
    if c1 == c2:
        return c1
    if _dom_op_safe(cfg, c1, c2):
        if merge_bb.is_valid() and not _dom_op_safe(
            cfg, c2, _block_entry_op(merge_bb)
        ):
            return _block_entry_op(merge_bb)
        return c2
    if _dom_op_safe(cfg, c2, c1):
        if merge_bb.is_valid() and not _dom_op_safe(
            cfg, c1, _block_entry_op(merge_bb)
        ):
            return _block_entry_op(merge_bb)
        return c1
    if merge_bb.is_valid():
        return _block_entry_op(merge_bb)
    return _common_dom_op_safe(cfg, c1, c2)


@fieldwise_init
struct InteriorEntry(Equatable, TrivialRegisterPassable):
    """3-state lattice per tracked interior origin (`CheckLifetimes.cpp:1635-1640`).

    States:
    - `(False, INVALID)`: Never initialized.
    - `(False, op)`:      Invalidated by `op`.
    - `(True,  def_op)`:  Valid, first defined at `def_op` (or `ENTRY_PSEUDO_OP`).
    """

    var is_valid: Bool
    var op: CfgOpId

    comptime NEVER_INIT = Self(False, CfgOpId.INVALID)

    def is_never_init(self) -> Bool:
        return not self.is_valid and not self.op.is_valid()

    def is_invalidated(self) -> Bool:
        return not self.is_valid and self.op.is_valid()

    @staticmethod
    def merge[
        F: def(CfgOpId, CfgOpId) -> CfgOpId
    ](
        lhs: InteriorEntry,
        rhs: InteriorEntry,
        find_common_ancestor: F,
    ) -> InteriorEntry:
        """CFG join rule (`CheckLifetimes.cpp:1733-1746`)."""
        if lhs.is_valid and not rhs.is_valid:
            return rhs  # Invalidation / NeverInit dominates valid
        if not lhs.is_valid and rhs.is_valid:
            return lhs  # Commutative: NeverInit / Invalidated dominates valid
        if not lhs.op.is_valid() and rhs.op.is_valid():
            return InteriorEntry(lhs.is_valid, rhs.op)
        if lhs.is_valid and rhs.is_valid:
            return InteriorEntry(True, find_common_ancestor(lhs.op, rhs.op))
        return lhs

    @staticmethod
    def merge_in_cfg(
        lhs: InteriorEntry,
        rhs: InteriorEntry,
        cfg: SemanticCFG,
        merge_bb: CfgBlockId = CfgBlockId.INVALID,
    ) -> InteriorEntry:
        """CFG join rule selecting the later / shorter-lifetime valid defining point
        (`CheckLifetimes.cpp:1703-1717`).
        """
        if lhs.is_valid and not rhs.is_valid:
            return rhs
        if not lhs.is_valid and rhs.is_valid:
            return lhs
        if not lhs.op.is_valid() and rhs.op.is_valid():
            return InteriorEntry(lhs.is_valid, rhs.op)
        if lhs.is_valid and rhs.is_valid:
            if lhs.op == rhs.op:
                return lhs
            return InteriorEntry(
                True,
                _find_nearest_common_ancestor(cfg, lhs.op, rhs.op, merge_bb),
            )
        return lhs


struct InteriorCheckResult(Copyable, Movable):
    """Per-CFG output from `InteriorOriginTracker` including `extra_origin_uses` for M5c.
    """

    var extra_origin_uses: Dict[CfgOpId, List[CfgValueId]]
    var tracked_interior_count: Int
    var diagnostics_emitted: Int

    def __init__(out self):
        self.extra_origin_uses = Dict[CfgOpId, List[CfgValueId]]()
        self.tracked_interior_count = 0
        self.diagnostics_emitted = 0

    def __init__(out self, *, copy: Self):
        self.extra_origin_uses = copy.extra_origin_uses.copy()
        self.tracked_interior_count = copy.tracked_interior_count
        self.diagnostics_emitted = copy.diagnostics_emitted


struct ClosurePromotionResult(Copyable, Movable):
    """Closure origin outlining & promotion results (`07` §4.4 #3)."""

    var promoted_fn_captures: Dict[DeclId, SliceSpan]
    var promoted_lambda_captures: Dict[UInt64, SliceSpan]
    var closure_alias_diags: Int

    def __init__(out self):
        self.promoted_fn_captures = Dict[DeclId, SliceSpan]()
        self.promoted_lambda_captures = Dict[UInt64, SliceSpan]()
        self.closure_alias_diags = 0

    def __init__(out self, *, copy: Self):
        self.promoted_fn_captures = copy.promoted_fn_captures.copy()
        self.promoted_lambda_captures = copy.promoted_lambda_captures.copy()
        self.closure_alias_diags = copy.closure_alias_diags


# ============================================================================
# Local Interior Helpers (Place/Callee Helpers Shared via `place_resolver.mojo`)
# ============================================================================


def _is_parametric_interior_tag(
    oid: OriginId,
    tag_sym: UInt32,
    dm: DeclMaterializer,
    origins: OriginArena,
) -> Bool:
    if oid in dm.parametric_interior_origins:
        return True
    if oid.is_valid() and Int(oid.raw) < Int(origins.count()):
        var st = origins.strip_mut_cast(oid)
        if st in dm.parametric_interior_origins:
            return True
    if tag_sym != 0:
        var tname = dm.arenas.interner.resolve_ref(tag_sym)
        if tname.startswith("<parametric:"):
            return True
    return False


def _expr_is_discard_target(
    cfg: SemanticCFG, expr_id: ExprId, dm: DeclMaterializer
) -> Bool:
    if not expr_id.is_valid() or not dm.files.has_file(cfg.file_id):
        return False
    var u = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(expr_id)
    if not u.is_valid():
        return False
    match dm.files.asts[Int(cfg.ast_idx)].get_expr(u).kind:
        case .discard_lit():
            return True
        case .decl_ref(sym, _):
            return sym == StringInterner.SYM_WILDCARD
        case _:
            return False


def _origin_is_mutable_place_int(oid: OriginId, origins: OriginArena) -> Bool:
    if (
        not oid.is_valid()
        or Int(oid.raw) >= Int(origins.count())
        or is_untracked_or_invalid_origin(origins, oid)
    ):
        return False
    return origins.mutability_of(oid) == OriginMutability.mut()


def _span_line_num(dm: DeclMaterializer, span: FileSpan) -> UInt32:
    if not span.file.is_valid() or not dm.files.has_file(span.file):
        return 0
    ref txt = dm.files.entries[Int(span.file.raw)].text
    var bytes = txt.as_bytes()
    var limit = Int(span.start_byte)
    if limit > len(bytes):
        limit = len(bytes)
    var line: UInt32 = 1
    for i in range(limit):
        if bytes[i] == 10:
            line += 1
    return line


# ============================================================================
# `InteriorOriginTracker` (`07` §4.1–§4.4)
# ============================================================================


struct InteriorOriginTracker(Movable):
    """Per-function flow-sensitive interior & subtree origin tracker."""

    var subtree_for_origin: Dict[OriginId, OriginId]
    var interior_to_idx: Dict[OriginId, UInt32]
    var idx_to_interior: List[OriginId]
    var idx_to_tag_sym: List[UInt32]
    var parametric_ids: Set[UInt32]
    var observed_origins: Set[OriginId]
    var invalidation_map: Dict[OriginId, List[UInt32]]

    def __init__(out self):
        self.subtree_for_origin = Dict[OriginId, OriginId]()
        self.interior_to_idx = Dict[OriginId, UInt32]()
        self.idx_to_interior = List[OriginId]()
        self.idx_to_tag_sym = List[UInt32]()
        self.parametric_ids = Set[UInt32]()
        self.observed_origins = Set[OriginId]()
        self.invalidation_map = Dict[OriginId, List[UInt32]]()

    def _register_interior(
        mut self,
        canon_interior: OriginId,
        tag_sym: UInt32,
        is_parametric: Bool,
    ) -> UInt32:
        if case .some(existing) = self.interior_to_idx.find(canon_interior):
            if is_parametric:
                self.parametric_ids.add(existing)
            return existing
        var idx = UInt32(len(self.idx_to_interior))
        self.interior_to_idx[canon_interior] = idx
        self.idx_to_interior.append(canon_interior)
        self.idx_to_tag_sym.append(tag_sym)
        if is_parametric:
            self.parametric_ids.add(idx)
        return idx

    def prescan_origin(
        mut self,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        raw_oid: OriginId,
        depth: Int = 0,
    ):
        """Discovers all interior origins, synthetic `base["<magic>"]` subtrees,
        and observed derived origins inside `raw_oid`.
        """
        if (
            depth > 20
            or not raw_oid.is_valid()
            or Int(raw_oid.raw) >= Int(origins.count())
        ):
            return
        var st = origins.strip_mut_cast(raw_oid)
        if not st.is_valid() or Int(st.raw) >= Int(origins.count()):
            return
        match origins.get(st):
            case .origin_union(span, _):
                var ops = origins.snapshot_union_ids(span)
                for i in range(len(ops)):
                    self.prescan_origin(dm, origins, ops[i], depth + 1)
                return
            case .untracked_origin(_) | .any_origin(_):
                return
            case _:
                pass

        var canon = canonical_origin_key(origins, st)
        if not canon.is_valid():
            return
        self.observed_origins.add(canon)

        match origins.get(st):
            case .origin_subtree(base, _):
                var canon_base = canonical_origin_key(origins, base)
                if canon_base.is_valid():
                    self.observed_origins.add(canon_base)
                    var magic_sym = origins.subtree_magic_sym()
                    if canon_base not in self.subtree_for_origin:
                        try:
                            var syn = origins.intern_interior(
                                canon_base, magic_sym
                            )
                            var canon_syn = canonical_origin_key(origins, syn)
                            self.subtree_for_origin[canon_base] = canon_syn
                            _ = self._register_interior(
                                canon_syn, magic_sym, False
                            )
                        except:
                            pass
                self.prescan_origin(dm, origins, base, depth + 1)
            case .interior_origin(base, tsym, _):
                var is_param = _is_parametric_interior_tag(
                    raw_oid, tsym, dm, origins
                )
                _ = self._register_interior(canon, tsym, is_param)
                self.prescan_origin(dm, origins, base, depth + 1)
            case .origin_field(base, _, _, _):
                self.prescan_origin(dm, origins, base, depth + 1)
            case .origin_element(base, _, _):
                self.prescan_origin(dm, origins, base, depth + 1)
            case _:
                pass

    def _prescan_type(
        mut self, dm: DeclMaterializer, mut origins: OriginArena, tid: TypeId
    ):
        if not tid.is_valid():
            return
        var embs = collect_embedded_origins(tid, dm, origins)
        for i in range(len(embs)):
            self.prescan_origin(dm, origins, embs[i])

    def _prescan_expr(
        mut self,
        cfg: SemanticCFG,
        expr_id: ExprId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
    ):
        if (
            not expr_id.is_valid()
            or not cfg.file_id.is_valid()
            or not dm.files.has_file(cfg.file_id)
        ):
            return
        var ast_i = Int(cfg.ast_idx)
        var work: List[ExprId] = [expr_id]
        var steps = 0
        while len(work) > 0 and steps < 256:
            steps += 1
            var cur = dm.files.asts[ast_i].unwrap_parens(work.pop())
            if not cur.is_valid():
                continue
            var k = p3_expr_key(cfg.file_id, cur)
            if case .some(cv) = phase3.typed_info.expr_cvalues.find(k):
                if cv.origin.is_valid():
                    self.prescan_origin(dm, origins, cv.origin)
                if cv.type_id.is_valid():
                    self._prescan_type(dm, origins, cv.type_id)
            var pr = resolve_place(cfg, cur, dm, origins, phase3)
            if pr.origin.is_valid():
                self.prescan_origin(dm, origins, pr.origin)
            match dm.files.asts[ast_i].get_expr(cur).kind:
                case .attr_ref(b, _, _):
                    work.append(b)
                case .unary_op(_, op_e):
                    work.append(op_e)
                case .binary_op(_, l, r):
                    work.append(l)
                    work.append(r)
                case .subscript(b, args_sp):
                    work.append(b)
                    var av = dm.files.asts[ast_i].view_call_args(args_sp)
                    for i in range(len(av)):
                        work.append(av[i].value)
                case .call(ce, args_sp):
                    work.append(ce)
                    var av = dm.files.asts[ast_i].view_call_args(args_sp)
                    for i in range(len(av)):
                        work.append(av[i].value)
                case .tuple_lit(sp) | .list_lit(sp):
                    var ev = dm.files.asts[ast_i].view_expr_ids(sp)
                    for i in range(len(ev)):
                        work.append(ev[i])
                case .if_else(te, ce, ee):
                    work.append(te)
                    work.append(ce)
                    work.append(ee)
                case _:
                    pass

    def _add_invalidation_entry(
        mut self, mutated_key: OriginId, interior_id: UInt32
    ):
        if not mutated_key.is_valid():
            return
        ref lst = self.invalidation_map.setdefault(mutated_key, List[UInt32]())
        for i in range(len(lst)):
            if lst[i] == interior_id:
                return
        lst.append(interior_id)

    def build_invalidation_map(
        mut self,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut origins: OriginArena,
        fn_decl: DeclId = DeclId.INVALID,
    ):
        """Builds the inverted `invalidation_map` (`07` §4.1):
        - Rule 1 (Ancestors): walks `interior.base` upward through `origin_field`,
          `origin_element`, `interior_origin`, and `origin_subtree`.
        - Rule 2 (`notice_invalidated_subtree_origins`): for EVERY observed origin `X`,
          walks strictly through `origin_mut_cast`, `origin_field`, `origin_element`,
          and `origin_subtree` (NEVER through `interior_origin`!), adding
          `subtree_for_origin[cur]` to `invalidation_map[X]`.
        - Rule 3 (Symbolic `origin_element` overlap): links any observed
          `origin_element` mutation `X` to tracked interiors whose element-bearing
          base may overlap `X` (disjoint concrete `tup[0]` vs `tup[1]` or proven
          `where i != j` are NOT linked).
        """
        # Rule 1: ancestor invalidation for every tracked interior (including synthetic subtrees)
        for id_i in range(len(self.idx_to_interior)):
            var int_oid = self.idx_to_interior[id_i]
            var int_id = UInt32(id_i)
            var cur = OriginId.INVALID
            if case .interior_origin(b, _, _) = origins.get(int_oid):
                cur = canonical_origin_key(origins, b)
            var steps = 0
            while cur.is_valid() and steps < 64:
                steps += 1
                self._add_invalidation_entry(cur, int_id)
                match origins.get(cur):
                    case .origin_field(b, _, _, _):
                        cur = canonical_origin_key(origins, b)
                    case .origin_element(b, _, _):
                        cur = canonical_origin_key(origins, b)
                    case .interior_origin(b, _, _):
                        cur = canonical_origin_key(origins, b)
                    case .origin_subtree(b, _):
                        cur = canonical_origin_key(origins, b)
                    case _:
                        break

        # Rule 2 (`notice_invalidated_subtree_origins`, `CheckLifetimes.cpp:1991-2059`)
        if len(self.subtree_for_origin) > 0:
            var obs_list = List[OriginId]()
            for o in self.observed_origins:
                obs_list.append(o)
            for oi in range(len(obs_list)):
                var x_key = obs_list[oi]
                var cur = x_key
                var steps = 0
                while cur.is_valid() and steps < 64:
                    steps += 1
                    if case .some(syn) = self.subtree_for_origin.find(cur):
                        if case .some(sub_id) = self.interior_to_idx.find(syn):
                            self._add_invalidation_entry(x_key, sub_id)
                    match origins.get(cur):
                        case .origin_mut_cast(_, inner):
                            cur = canonical_origin_key(origins, inner)
                        case .origin_field(b, _, _, _):
                            cur = canonical_origin_key(origins, b)
                        case .origin_element(b, _, _):
                            cur = canonical_origin_key(origins, b)
                        case .origin_subtree(b, _):
                            cur = canonical_origin_key(origins, b)
                        case _:
                            # STRICTLY stops at `interior_origin` and leaves!
                            break

        # Rule 3: symbolic `origin_element` overlap for tracked interiors.
        var elem_interiors = List[Tuple[UInt32, OriginId]]()
        for id_i in range(len(self.idx_to_interior)):
            var int_oid = self.idx_to_interior[id_i]
            if case .interior_origin(ib, _, _) = origins.get(int_oid):
                if origin_has_element(origins, ib):
                    elem_interiors.append((UInt32(id_i), ib))
        if len(elem_interiors) > 0:
            var elem_obs = List[OriginId]()
            for o in self.observed_origins:
                if origin_has_element(origins, o):
                    elem_obs.append(o)
            if len(elem_obs) > 0:
                var eval_ctx = EvalContext()
                install_fn_where_assumptions_phase5(
                    fn_decl, dm, sealed, eval_ctx
                )
                for oi in range(len(elem_obs)):
                    var x_key = elem_obs[oi]
                    for ii in range(len(elem_interiors)):
                        var iid = elem_interiors[ii][0]
                        var ibase = elem_interiors[ii][1]
                        if element_origin_may_invalidate_base(
                            origins,
                            dm.arenas.param_exprs,
                            dm.arenas.types,
                            dm.arenas.traits,
                            eval_ctx,
                            x_key,
                            ibase,
                        ):
                            self._add_invalidation_entry(x_key, iid)

    def prescan_cfg(
        mut self,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[
            DeclId, SliceSpan
        ](),
        promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
            UInt64, SliceSpan
        ](),
    ):
        """Pre-scans all values, reachable ops, and terminators in `cfg` and builds `invalidation_map`.
        """
        for vi in range(len(cfg.values)):
            ref vm = cfg.values[vi]
            if vm.origin_id.is_valid():
                self.prescan_origin(dm, origins, vm.origin_id)
            if vm.type_id.is_valid():
                self._prescan_type(dm, origins, vm.type_id)

        for bi in range(len(cfg.blocks)):
            if not cfg.blocks[bi].is_reachable:
                continue
            ref bops = cfg.blocks[bi].ops
            for oi in range(len(bops)):
                var op = cfg.ops[Int(bops[oi].raw)].copy()
                if op.origin_id.is_valid():
                    self.prescan_origin(dm, origins, op.origin_id)
                if op.type_id.is_valid():
                    self._prescan_type(dm, origins, op.type_id)
                if op.expr_id.is_valid() and cfg.file_id.is_valid():
                    self._prescan_expr(cfg, op.expr_id, dm, origins, phase3)
                    if case .some(ci) = phase3.typed_info.call_info.find(
                        p3_expr_key(cfg.file_id, op.expr_id)
                    ):
                        if ci.result_origin.is_valid():
                            self.prescan_origin(dm, origins, ci.result_origin)
                        if ci.result_type.is_valid():
                            self._prescan_type(dm, origins, ci.result_type)
                        if ci.receiver_expr.is_valid():
                            self._prescan_expr(
                                cfg, ci.receiver_expr, dm, origins, phase3
                            )
                            var r_cls = resolve_expr_closure_capture_origins(
                                cfg,
                                ci.receiver_expr,
                                dm,
                                origins,
                                phase3,
                                promoted_fn_captures,
                                promoted_lambda_captures,
                            )
                            for rci in range(len(r_cls[1])):
                                self.prescan_origin(dm, origins, r_cls[1][rci])
                        for ai in range(len(ci.args)):
                            if ci.args[ai].expr.is_valid():
                                self._prescan_expr(
                                    cfg, ci.args[ai].expr, dm, origins, phase3
                                )
                                var a_cls = (
                                    resolve_expr_closure_capture_origins(
                                        cfg,
                                        ci.args[ai].expr,
                                        dm,
                                        origins,
                                        phase3,
                                        promoted_fn_captures,
                                        promoted_lambda_captures,
                                    )
                                )
                                for aci in range(len(a_cls[1])):
                                    self.prescan_origin(
                                        dm, origins, a_cls[1][aci]
                                    )
                                var a_cinfos = (
                                    resolve_expr_closure_capture_infos(
                                        cfg, ci.args[ai].expr, dm, phase3
                                    )
                                )
                                for aii in range(len(a_cinfos)):
                                    if a_cinfos[aii].origin.is_valid():
                                        self.prescan_origin(
                                            dm, origins, a_cinfos[aii].origin
                                        )
                                    if a_cinfos[aii].type_id.is_valid():
                                        self._prescan_type(
                                            dm, origins, a_cinfos[aii].type_id
                                        )
                        if dm.arenas.decls.is_valid_id(ci.callee_decl):
                            var cclist = resolve_decl_closure_capture_infos(
                                ci.callee_decl, dm, phase3
                            )
                            for cci in range(len(cclist)):
                                if cclist[cci].origin.is_valid():
                                    self.prescan_origin(
                                        dm, origins, cclist[cci].origin
                                    )
                                if cclist[cci].type_id.is_valid():
                                    self._prescan_type(
                                        dm, origins, cclist[cci].type_id
                                    )
                        var meta_info = extract_callee_meta(ci, dm)
                        if not meta_info.capture_origins.is_empty():
                            var cels = origins.snapshot_origin_set(
                                meta_info.capture_origins
                            )
                            for cei in range(len(cels)):
                                self.prescan_origin(
                                    dm, origins, cels[cei].origin
                                )
                        if not meta_info.access_sets.is_empty():
                            var arg_tops = Dict[Int, OriginId]()
                            var act_tids = List[TypeId]()
                            var act_oids = List[OriginId]()
                            var f_slots = List[Int]()
                            if ci.receiver_expr.is_valid():
                                var r_pl = resolve_place(
                                    cfg, ci.receiver_expr, dm, origins, phase3
                                )
                                if r_pl.origin.is_valid():
                                    arg_tops[0] = r_pl.origin
                                act_tids.append(r_pl.type_id)
                                act_oids.append(r_pl.origin)
                                f_slots.append(0)
                            for ai_p in range(len(ci.args)):
                                if ci.args[ai_p].expr.is_valid():
                                    var a_pl = resolve_place(
                                        cfg,
                                        ci.args[ai_p].expr,
                                        dm,
                                        origins,
                                        phase3,
                                    )
                                    var sl = ci.args[ai_p].param_index
                                    if (
                                        sl >= 0
                                        and not ci.args[ai_p].is_variadic
                                        and a_pl.origin.is_valid()
                                    ):
                                        arg_tops[sl] = a_pl.origin
                                    act_tids.append(a_pl.type_id)
                                    act_oids.append(a_pl.origin)
                                    f_slots.append(sl)
                            var osub = build_call_origin_subst(
                                ci,
                                meta_info,
                                act_tids,
                                act_oids,
                                f_slots,
                                dm,
                                origins,
                            )
                            var as_spans = List[SliceSpan]()
                            var asv = dm.arenas.types.access_set_view(
                                meta_info.access_sets
                            )
                            for asi in range(len(asv)):
                                as_spans.append(asv[asi].allowed)
                            for asi in range(len(as_spans)):
                                if as_spans[asi].is_empty():
                                    continue
                                var raw_os = List[OriginId]()
                                var aov = dm.arenas.types.access_origin_view(
                                    as_spans[asi]
                                )
                                for aoi in range(len(aov)):
                                    raw_os.append(aov[aoi])
                                for aoi in range(len(raw_os)):
                                    var so = substitute_access_origin(
                                        origins,
                                        raw_os[aoi],
                                        arg_tops,
                                        osub,
                                    )
                                    if so.is_valid():
                                        self.prescan_origin(dm, origins, so)
                if op.target_expr.is_valid():
                    self._prescan_expr(cfg, op.target_expr, dm, origins, phase3)
                if op.rhs_expr.is_valid():
                    self._prescan_expr(cfg, op.rhs_expr, dm, origins, phase3)
            match cfg.blocks[bi].term:
                case .ret(re, _):
                    if re.is_valid():
                        self._prescan_expr(cfg, re, dm, origins, phase3)
                case .cond_branch(ce, _, _):
                    if ce.is_valid():
                        self._prescan_expr(cfg, ce, dm, origins, phase3)
                case .switch_branch(se, _):
                    if se.is_valid():
                        self._prescan_expr(cfg, se, dm, origins, phase3)
                case .raise_exc(ee, _, _):
                    if ee.is_valid():
                        self._prescan_expr(cfg, ee, dm, origins, phase3)
                case _:
                    pass

        self.build_invalidation_map(dm, sealed, origins, cfg.fn_decl)

    def _collect_tracked_ids_from_origin(
        self,
        mut origins: OriginArena,
        raw_oid: OriginId,
        mut out_ids: List[UInt32],
        depth: Int = 0,
    ):
        """Maps `raw_oid` (distributing over `origin_union`, walking through `origin_field`,
        mapping `origin_subtree(base)` -> synthetic `base["<magic>"]`) to tracked interior IDs.
        """
        if (
            depth > 20
            or not raw_oid.is_valid()
            or Int(raw_oid.raw) >= Int(origins.count())
        ):
            return
        var st = origins.strip_mut_cast(raw_oid)
        if not st.is_valid() or Int(st.raw) >= Int(origins.count()):
            return
        match origins.get(st):
            case .origin_union(span, _):
                var ops = origins.snapshot_union_ids(span)
                for i in range(len(ops)):
                    self._collect_tracked_ids_from_origin(
                        origins, ops[i], out_ids, depth + 1
                    )
            case .origin_subtree(base, _):
                var cb = canonical_origin_key(origins, base)
                if case .some(syn) = self.subtree_for_origin.find(cb):
                    if case .some(sid) = self.interior_to_idx.find(syn):
                        out_ids.append(sid)
                self._collect_tracked_ids_from_origin(
                    origins, base, out_ids, depth + 1
                )
            case .interior_origin(base, _, _):
                var ci = canonical_origin_key(origins, st)
                if case .some(iid) = self.interior_to_idx.find(ci):
                    out_ids.append(iid)
                self._collect_tracked_ids_from_origin(
                    origins, base, out_ids, depth + 1
                )
            case .origin_field(base, _, _, _):
                self._collect_tracked_ids_from_origin(
                    origins, base, out_ids, depth + 1
                )
            case .origin_element(base, _, _):
                self._collect_tracked_ids_from_origin(
                    origins, base, out_ids, depth + 1
                )
            case _:
                pass

    def _collect_tracked_ids_from_type(
        self,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        tid: TypeId,
        mut out_ids: List[UInt32],
    ):
        if not tid.is_valid():
            return
        var embs = collect_embedded_origins(tid, dm, origins)
        for i in range(len(embs)):
            self._collect_tracked_ids_from_origin(origins, embs[i], out_ids)

    def _mark_live(
        self,
        mut state: List[InteriorEntry],
        id: UInt32,
        def_op: CfgOpId,
        cfg: SemanticCFG,
    ):
        """`mark_interior_origin_live` (`CheckLifetimes.cpp:2181-2209`): maximizes live window
        when already valid and dominating, or updates to `def_op` otherwise.
        """
        var idx = Int(id)
        if idx < 0 or idx >= len(state):
            return
        var cur = state[idx]
        if cur.is_valid:
            if _dom_op_safe(cfg, cur.op, def_op):
                return
            state[idx] = InteriorEntry(True, def_op)
        else:
            state[idx] = InteriorEntry(True, def_op)

    def _invalidate_origin(
        self,
        mut state: List[InteriorEntry],
        mut origins: OriginArena,
        mutated_oid: OriginId,
        cur_op: CfgOpId,
        depth: Int = 0,
    ):
        if (
            depth > 16
            or not mutated_oid.is_valid()
            or Int(mutated_oid.raw) >= Int(origins.count())
        ):
            return
        var st = origins.strip_mut_cast(mutated_oid)
        if not st.is_valid() or Int(st.raw) >= Int(origins.count()):
            return
        if case .origin_union(span, _) = origins.get(st):
            var ops = origins.snapshot_union_ids(span)
            for i in range(len(ops)):
                self._invalidate_origin(
                    state, origins, ops[i], cur_op, depth + 1
                )
            return
        var key = canonical_origin_key(origins, st)
        if key.is_valid():
            if case .some(affected) = self.invalidation_map.find(key):
                for ai in range(len(affected)):
                    var aid = Int(affected[ai])
                    if aid < len(state):
                        state[aid] = InteriorEntry(False, cur_op)
        # Mutating `origin_subtree(base)` also invalidates every interior rooted under `base` (`07` §4.1)
        if case .origin_subtree(base, _) = origins.get(st):
            self._invalidate_origin(state, origins, base, cur_op, depth + 1)

    def _check_use_id(
        self,
        state: List[InteriorEntry],
        id: UInt32,
        operand_def_op: CfgOpId,
        use_op: CfgOpId,
        use_span: FileSpan,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        origins: OriginArena,
        mut diag: DiagnosticEngine,
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
    ):
        var idx = Int(id)
        if idx < 0 or idx >= len(state):
            return
        var pair_key = (use_op.raw, id)
        if pair_key in emitted_pairs:
            return
        var entry = state[idx]
        var orig_str = format_origin_in(self.idx_to_interior[idx], origins, dm)

        # 1. Parametric non-literal interior tag constraint (`07` §4.2)
        if id in self.parametric_ids:
            emitted_pairs.add(pair_key)
            _ = diag.emit(
                "E-INTERIOR-NON-LITERAL-TAG",
                use_span,
                (
                    "interior origin name must be a string literal, it cannot"
                    " be parametric when used"
                ),
            )
            diag_count += 1
            return

        # 2. Never initialized (`CheckLifetimes.cpp:2763-2765`)
        if entry.is_never_init():
            emitted_pairs.add(pair_key)
            _ = diag.emit(
                "E-INTERIOR-NEVER-INIT",
                use_span,
                "use of a never-initialized interior reference '"
                + orig_str
                + "'",
            )
            diag_count += 1
            return

        # 3. Explicitly invalidated (`CheckLifetimes.cpp:2758-2762`)
        if entry.is_invalidated():
            emitted_pairs.add(pair_key)
            var line_key = (use_span.file.raw, _span_line_num(dm, use_span), id)
            if line_key in emitted_inval_lines:
                return
            emitted_inval_lines.add(line_key)
            var did = diag.emit(
                "E-INTERIOR-INVALIDATED",
                use_span,
                "use of invalidated interior reference '" + orig_str + "'",
            )
            if entry.op.is_valid() and Int(entry.op.raw) < len(cfg.ops):
                diag.add_note(
                    did,
                    cfg.ops[Int(entry.op.raw)].span,
                    "origin was invalidated here",
                )
            diag_count += 1
            return

        # 4. Dominance check across re-definition (`CheckLifetimes.cpp:2769-2830`)
        if entry.is_valid and operand_def_op.is_valid():
            var dom_ok = _dom_op_safe(cfg, entry.op, operand_def_op)
            if not dom_ok and use_op.is_valid():
                var l_def = _lift_to_common_region(cfg, entry.op, use_op)
                var l_use = _lift_to_common_region(cfg, operand_def_op, use_op)
                if _dom_op_safe(cfg, l_def, l_use):
                    dom_ok = True
            if not dom_ok:
                emitted_pairs.add(pair_key)
                var line_key = (
                    use_span.file.raw,
                    _span_line_num(dm, use_span),
                    id,
                )
                if line_key in emitted_inval_lines:
                    return
                emitted_inval_lines.add(line_key)
                var did = diag.emit(
                    "E-INTERIOR-INVALIDATED",
                    use_span,
                    "use of invalidated interior reference '" + orig_str + "'",
                )
                if _is_block_end_op(entry.op):
                    diag.add_note(
                        did,
                        _block_end_note_span(
                            cfg, _block_end_op_block(entry.op), dm
                        ),
                        "origin was defined inside this control structure",
                    )
                elif _is_block_entry_op(entry.op):
                    diag.add_note(
                        did,
                        _block_entry_note_span(
                            cfg, _block_entry_op_block(entry.op), dm
                        ),
                        "origin was defined inside this control structure",
                    )
                elif cfg.is_ctrl_header_op(entry.op) and Int(
                    entry.op.raw
                ) < len(cfg.ops):
                    diag.add_note(
                        did,
                        cfg.ops[Int(entry.op.raw)].span,
                        "origin was defined inside this control structure",
                    )
                elif entry.op.is_valid() and Int(entry.op.raw) < len(cfg.ops):
                    diag.add_note(
                        did,
                        cfg.ops[Int(entry.op.raw)].span,
                        (
                            "origin was defined here, after the reference was"
                            " formed"
                        ),
                    )
                diag_count += 1

    def _check_capture_list_uses(
        self,
        state: List[InteriorEntry],
        cap_list: List[ClosureCaptureInfo],
        use_op: CfgOpId,
        use_span: FileSpan,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
    ):
        for ci_c in range(len(cap_list)):
            if _is_comptime_alias_capture(cap_list[ci_c], dm):
                continue
            var cids = List[UInt32]()
            if cap_list[ci_c].origin.is_valid():
                self._collect_tracked_ids_from_origin(
                    origins, cap_list[ci_c].origin, cids
                )
            if cap_list[ci_c].type_id.is_valid():
                self._collect_tracked_ids_from_type(
                    dm, origins, cap_list[ci_c].type_id, cids
                )
            if len(cids) == 0:
                continue
            var cdef = decl_def_op.find(cap_list[ci_c].captured_decl).or_else(
                sym_def_op.find(cap_list[ci_c].name_sym).or_else(
                    CfgOpId.INVALID
                )
            )
            for ii in range(len(cids)):
                self._check_use_id(
                    state,
                    cids[ii],
                    cdef,
                    use_op,
                    use_span,
                    cfg,
                    dm,
                    origins,
                    diag,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )

    def _lookup_expr_def_op(
        self,
        cfg: SemanticCFG,
        expr_id: ExprId,
        dm: DeclMaterializer,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
        depth: Int = 0,
    ) -> CfgOpId:
        """Traces an operand expression back to the `CfgOpId` that formed its interior reference
        (`get_program_point_that_defined_interior_origin`, `07` §4.2).
        """
        if (
            depth > 16
            or not expr_id.is_valid()
            or not cfg.file_id.is_valid()
            or not dm.files.has_file(cfg.file_id)
        ):
            return CfgOpId.INVALID
        var ast_i = Int(cfg.ast_idx)
        var u = dm.files.asts[ast_i].unwrap_parens(expr_id)
        if not u.is_valid():
            return CfgOpId.INVALID
        if case .some(ed) = expr_def_op.find(u):
            return ed
        match dm.files.asts[ast_i].get_expr(u).kind:
            case .decl_ref(sym, _):
                var key = p3_expr_key(cfg.file_id, u)
                if case .some(rd) = phase3.typed_info.expr_ref_decls.find(key):
                    if case .some(dd) = decl_def_op.find(rd):
                        return dd
                if case .some(sd) = sym_def_op.find(sym):
                    return sd
            case .attr_ref(base, _, _):
                return self._lookup_expr_def_op(
                    cfg,
                    base,
                    dm,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                    depth + 1,
                )
            case .unary_op(uop, inner):
                if uop == AstUnaryOp.transfer_caret:
                    return self._lookup_expr_def_op(
                        cfg,
                        inner,
                        dm,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        depth + 1,
                    )
            case _:
                pass
        return CfgOpId.INVALID

    def _expr_has_undominated_call_base(
        self,
        cfg: SemanticCFG,
        expr_id: ExprId,
        use_op: CfgOpId,
        expr_def_op: Dict[ExprId, CfgOpId],
        dm: DeclMaterializer,
        phase3: Phase3Summary,
    ) -> Bool:
        """True if `expr_id` (or its `.attr_ref`/unary base) is a call/subscript
        producer whose `CfgOpKind.call` definition does not dominate `use_op`
        (e.g. `arm_scopes[ai]` evaluated inside a ternary `if_else` branch whose
        result was already copied in that branch before merging).
        """
        if not cfg.file_id.is_valid() or not dm.files.has_file(cfg.file_id):
            return False
        var ast_i = Int(cfg.ast_idx)
        var walk = expr_id
        for _ in range(16):
            var u = dm.files.asts[ast_i].unwrap_parens(walk)
            if not u.is_valid():
                return False
            var key = p3_expr_key(cfg.file_id, u)
            if key in phase3.typed_info.call_info:
                if case .some(cdef) = expr_def_op.find(u):
                    if _dom_op_safe(cfg, cdef, use_op):
                        return False
                return True
            match dm.files.asts[ast_i].get_expr(u).kind:
                case .attr_ref(b, _, _):
                    walk = b
                case .unary_op(_, inner):
                    walk = inner
                case .if_else(_, _, _):
                    return True
                case _:
                    return False
        return False

    def _check_expr_uses(
        self,
        state: List[InteriorEntry],
        cfg: SemanticCFG,
        root_e: ExprId,
        use_op: CfgOpId,
        use_span: FileSpan,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
        skip_nested_calls: Bool = True,
    ):
        """Checks all interior/subtree origins referenced by `root_e`."""
        if (
            not root_e.is_valid()
            or not cfg.file_id.is_valid()
            or not dm.files.has_file(cfg.file_id)
        ):
            return
        var ast_i = Int(cfg.ast_idx)
        var work: List[ExprId] = [root_e]
        var steps = 0
        while len(work) > 0 and steps < 128:
            steps += 1
            var cur = dm.files.asts[ast_i].unwrap_parens(work.pop())
            if not cur.is_valid():
                continue
            var key = p3_expr_key(cfg.file_id, cur)
            if key in phase3.poisoned_exprs:
                continue
            var skip_cur_origin = self._expr_has_undominated_call_base(
                cfg, cur, use_op, expr_def_op, dm, phase3
            )
            if not skip_cur_origin:
                var ids = List[UInt32]()
                var pr = resolve_place(cfg, cur, dm, origins, phase3)
                if pr.origin.is_valid():
                    self._collect_tracked_ids_from_origin(
                        origins, pr.origin, ids
                    )
                if pr.type_id.is_valid():
                    self._collect_tracked_ids_from_type(
                        dm, origins, pr.type_id, ids
                    )
                if len(ids) > 0:
                    var op_def = self._lookup_expr_def_op(
                        cfg,
                        cur,
                        dm,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                    )
                    for ii in range(len(ids)):
                        self._check_use_id(
                            state,
                            ids[ii],
                            op_def,
                            use_op,
                            use_span,
                            cfg,
                            dm,
                            origins,
                            diag,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
            match dm.files.asts[ast_i].get_expr(cur).kind:
                case .decl_ref(_, _):
                    pass
                case .attr_ref(b, _, _):
                    if not skip_cur_origin:
                        work.append(b)
                case .unary_op(uop, inner):
                    if uop != AstUnaryOp.comptime_expr and not skip_cur_origin:
                        work.append(inner)
                case .binary_op(_, l, r):
                    if (
                        not skip_nested_calls
                        or key not in phase3.typed_info.call_info
                    ):
                        work.append(l)
                        work.append(r)
                case .subscript(b, args_sp):
                    if (
                        not skip_nested_calls
                        or key not in phase3.typed_info.call_info
                        or cur not in expr_def_op
                    ):
                        work.append(b)
                        var av = dm.files.asts[ast_i].view_call_args(args_sp)
                        for i in range(len(av)):
                            work.append(av[i].value)
                case .call(ce, args_sp):
                    if not skip_nested_calls:
                        work.append(ce)
                        var av = dm.files.asts[ast_i].view_call_args(args_sp)
                        for i in range(len(av)):
                            work.append(av[i].value)
                case .tuple_lit(sp) | .list_lit(sp):
                    var ev = dm.files.asts[ast_i].view_expr_ids(sp)
                    for i in range(len(ev)):
                        work.append(ev[i])
                case .if_else(te, _, ee):
                    work.append(te)
                    work.append(ee)
                case .magic_call(_, _):
                    pass
                case _:
                    pass

    @inline(.never)
    def _transfer_op_step1_call_uses(
        self,
        state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
    ):
        var checked_via_ci = False
        if op.expr_id.is_valid() and cfg.file_id.is_valid():
            if case .some(ci) = phase3.typed_info.call_info.find(
                p3_expr_key(cfg.file_id, op.expr_id)
            ):
                checked_via_ci = True
                if ci.receiver_expr.is_valid():
                    self._check_expr_uses(
                        state,
                        cfg,
                        ci.receiver_expr,
                        op_id,
                        op.span,
                        dm,
                        origins,
                        diag,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        emitted_pairs,
                        emitted_inval_lines,
                        diag_count,
                    )
                    var r_cinfos = resolve_expr_closure_capture_infos(
                        cfg, ci.receiver_expr, dm, phase3
                    )
                    if len(r_cinfos) > 0:
                        self._check_capture_list_uses(
                            state,
                            r_cinfos,
                            op_id,
                            op.span,
                            cfg,
                            dm,
                            origins,
                            diag,
                            decl_def_op,
                            sym_def_op,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
                for ai in range(len(ci.args)):
                    if ci.args[ai].expr.is_valid():
                        self._check_expr_uses(
                            state,
                            cfg,
                            ci.args[ai].expr,
                            op_id,
                            op.span,
                            dm,
                            origins,
                            diag,
                            phase3,
                            expr_def_op,
                            decl_def_op,
                            sym_def_op,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
                        # Check captured interior origins of higher-order closure arguments!
                        var a_cinfos = resolve_expr_closure_capture_infos(
                            cfg, ci.args[ai].expr, dm, phase3
                        )
                        if len(a_cinfos) > 0:
                            self._check_capture_list_uses(
                                state,
                                a_cinfos,
                                op_id,
                                op.span,
                                cfg,
                                dm,
                                origins,
                                diag,
                                decl_def_op,
                                sym_def_op,
                                emitted_pairs,
                                emitted_inval_lines,
                                diag_count,
                            )
                # Check callee's captured interior origins (`CheckLifetimes.cpp:2788-2789`)
                var checked_callee_caps = False
                if dm.arenas.decls.is_valid_id(ci.callee_decl):
                    var cclist = resolve_decl_closure_capture_infos(
                        ci.callee_decl, dm, phase3
                    )
                    if len(cclist) > 0:
                        checked_callee_caps = True
                        self._check_capture_list_uses(
                            state,
                            cclist,
                            op_id,
                            op.span,
                            cfg,
                            dm,
                            origins,
                            diag,
                            decl_def_op,
                            sym_def_op,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
                if not checked_callee_caps and op.target_expr.is_valid():
                    var tgt_cinfos = resolve_expr_closure_capture_infos(
                        cfg, op.target_expr, dm, phase3
                    )
                    if len(tgt_cinfos) > 0:
                        checked_callee_caps = True
                        self._check_capture_list_uses(
                            state,
                            tgt_cinfos,
                            op_id,
                            op.span,
                            cfg,
                            dm,
                            origins,
                            diag,
                            decl_def_op,
                            sym_def_op,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
                if not checked_callee_caps:
                    var cmeta = extract_callee_meta(ci, dm)
                    if not cmeta.capture_origins.is_empty():
                        var cels = origins.snapshot_origin_set(
                            cmeta.capture_origins
                        )
                        for cei in range(len(cels)):
                            var cids = List[UInt32]()
                            self._collect_tracked_ids_from_origin(
                                origins, cels[cei].origin, cids
                            )
                            for ii in range(len(cids)):
                                self._check_use_id(
                                    state,
                                    cids[ii],
                                    CfgOpId.INVALID,
                                    op_id,
                                    op.span,
                                    cfg,
                                    dm,
                                    origins,
                                    diag,
                                    emitted_pairs,
                                    emitted_inval_lines,
                                    diag_count,
                                )
                # Check indirect callee expression if it is a closure/variable
                if (
                    not dm.arenas.decls.is_valid_id(ci.callee_decl)
                    and op.target_expr.is_valid()
                ):
                    self._check_expr_uses(
                        state,
                        cfg,
                        op.target_expr,
                        op_id,
                        op.span,
                        dm,
                        origins,
                        diag,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        emitted_pairs,
                        emitted_inval_lines,
                        diag_count,
                    )
        if not checked_via_ci:
            if op.target_expr.is_valid():
                self._check_expr_uses(
                    state,
                    cfg,
                    op.target_expr,
                    op_id,
                    op.span,
                    dm,
                    origins,
                    diag,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )
            if op.rhs_expr.is_valid():
                self._check_expr_uses(
                    state,
                    cfg,
                    op.rhs_expr,
                    op_id,
                    op.span,
                    dm,
                    origins,
                    diag,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )

    @inline(.never)
    def _transfer_op_step1_assign_uses(
        self,
        state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
    ):
        var has_ast = cfg.file_id.is_valid() and dm.files.has_file(cfg.file_id)
        var ast_i = Int(cfg.ast_idx) if has_ast else -1
        # Check RHS uses (e.g. `_ = r`, `x = r`)
        if op.rhs_expr.is_valid():
            self._check_expr_uses(
                state,
                cfg,
                op.rhs_expr,
                op_id,
                op.span,
                dm,
                origins,
                diag,
                phase3,
                expr_def_op,
                decl_def_op,
                sym_def_op,
                emitted_pairs,
                emitted_inval_lines,
                diag_count,
            )
        # Check LHS if assigning through an interior/subtree ref (`r += 1`, `r = 5`, `a[r] = 5`),
        # but skip bare whole-variable overwrite of a non-`ref` local (`p = Pointer(to=xs[1])`),
        # which redefines `p` rather than dereferencing its previous value.
        if op.target_expr.is_valid() and not _expr_is_discard_target(
            cfg, op.target_expr, dm
        ):
            var is_whole_var_redef = False
            if has_ast:
                var is_aug = False
                if op.expr_id.is_valid():
                    var eu_a = dm.files.asts[ast_i].unwrap_parens(op.expr_id)
                    if eu_a.is_valid():
                        if case .binary_op(bop_a, _, _) = (
                            dm.files.asts[ast_i].get_expr(eu_a).kind
                        ):
                            if bop_a != AstBinaryOp.assign:
                                is_aug = True
                if not is_aug:
                    var tu_lhs = dm.files.asts[ast_i].unwrap_parens(
                        op.target_expr
                    )
                    if tu_lhs.is_valid():
                        if case .decl_ref(lsym_a, _) = (
                            dm.files.asts[ast_i].get_expr(tu_lhs).kind
                        ):
                            var ldecl_a = op.target_decl
                            if (
                                not ldecl_a.is_valid()
                                and cfg.file_id.is_valid()
                            ):
                                ldecl_a = phase3.typed_info.expr_ref_decls.find(
                                    p3_expr_key(cfg.file_id, tu_lhs)
                                ).or_else(DeclId.INVALID)
                            var lvid = CfgValueId.INVALID
                            if ldecl_a.is_valid():
                                lvid = cfg.decl_to_value.find(ldecl_a).or_else(
                                    CfgValueId.INVALID
                                )
                            if not lvid.is_valid() and lsym_a != 0:
                                if case .some(slist_a) = cfg.sym_to_values.find(
                                    lsym_a
                                ):
                                    if len(slist_a) > 0:
                                        lvid = slist_a[len(slist_a) - 1]
                            if (
                                lvid.is_valid()
                                and Int(lvid.raw) < len(cfg.values)
                                and not cfg.values[Int(lvid.raw)].is_ref_binding
                            ):
                                is_whole_var_redef = True
            if not is_whole_var_redef:
                self._check_expr_uses(
                    state,
                    cfg,
                    op.target_expr,
                    op_id,
                    op.span,
                    dm,
                    origins,
                    diag,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )

    @inline(.never)
    def _transfer_op_step1_other_uses(
        self,
        state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
    ):
        match op.kind:
            case .var_decl | .rebind:
                if op.rhs_expr.is_valid():
                    self._check_expr_uses(
                        state,
                        cfg,
                        op.rhs_expr,
                        op_id,
                        op.span,
                        dm,
                        origins,
                        diag,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        emitted_pairs,
                        emitted_inval_lines,
                        diag_count,
                    )
            case .read_place:
                if op.expr_id.is_valid():
                    self._check_expr_uses(
                        state,
                        cfg,
                        op.expr_id,
                        op_id,
                        op.span,
                        dm,
                        origins,
                        diag,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        emitted_pairs,
                        emitted_inval_lines,
                        diag_count,
                    )
                elif op.origin_id.is_valid():
                    var rids = List[UInt32]()
                    self._collect_tracked_ids_from_origin(
                        origins, op.origin_id, rids
                    )
                    var op_def = decl_def_op.find(op.target_decl).or_else(
                        CfgOpId.INVALID
                    ) if op.target_decl.is_valid() else CfgOpId.INVALID
                    for ii in range(len(rids)):
                        self._check_use_id(
                            state,
                            rids[ii],
                            op_def,
                            op_id,
                            op.span,
                            cfg,
                            dm,
                            origins,
                            diag,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
            case .transfer:
                if op.target_expr.is_valid():
                    self._check_expr_uses(
                        state,
                        cfg,
                        op.target_expr,
                        op_id,
                        op.span,
                        dm,
                        origins,
                        diag,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        emitted_pairs,
                        emitted_inval_lines,
                        diag_count,
                    )
            case .runtime_assert:
                if op.expr_id.is_valid():
                    self._check_expr_uses(
                        state,
                        cfg,
                        op.expr_id,
                        op_id,
                        op.span,
                        dm,
                        origins,
                        diag,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        emitted_pairs,
                        emitted_inval_lines,
                        diag_count,
                    )
                if op.rhs_expr.is_valid():
                    self._check_expr_uses(
                        state,
                        cfg,
                        op.rhs_expr,
                        op_id,
                        op.span,
                        dm,
                        origins,
                        diag,
                        phase3,
                        expr_def_op,
                        decl_def_op,
                        sym_def_op,
                        emitted_pairs,
                        emitted_inval_lines,
                        diag_count,
                    )
            case .closure_create:
                # Capturing an interior ref uses it at closure creation
                if dm.arenas.decls.is_valid_id(op.target_decl):
                    var clist = resolve_decl_closure_capture_infos(
                        op.target_decl, dm, phase3
                    )
                    if len(clist) > 0:
                        self._check_capture_list_uses(
                            state,
                            clist,
                            op_id,
                            op.span,
                            cfg,
                            dm,
                            origins,
                            diag,
                            decl_def_op,
                            sym_def_op,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
                elif op.expr_id.is_valid() and cfg.file_id.is_valid():
                    if case .some(
                        llist_raw
                    ) = phase3.typed_info.lambda_captures.find(
                        p3_expr_key(cfg.file_id, op.expr_id)
                    ):
                        var llist = expand_closure_capture_infos_transitive(
                            llist_raw, dm, phase3
                        )
                        self._check_capture_list_uses(
                            state,
                            llist,
                            op_id,
                            op.span,
                            cfg,
                            dm,
                            origins,
                            diag,
                            decl_def_op,
                            sym_def_op,
                            emitted_pairs,
                            emitted_inval_lines,
                            diag_count,
                        )
            case _:
                pass

    @inline(.never)
    def _transfer_op_step1_uses(
        self,
        state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
    ):
        match op.kind:
            case .call:
                self._transfer_op_step1_call_uses(
                    state,
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    diag,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )
            case .assign:
                self._transfer_op_step1_assign_uses(
                    state,
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    diag,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )
            case _:
                self._transfer_op_step1_other_uses(
                    state,
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    diag,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )

    @inline(.never)
    def _transfer_op_step2_assign_invalidations(
        self,
        mut state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan],
        promoted_lambda_captures: Dict[UInt64, SliceSpan],
    ):
        if op.target_expr.is_valid() and not _expr_is_discard_target(
            cfg, op.target_expr, dm
        ):
            var handled_via_ci = False
            if op.expr_id.is_valid() and cfg.file_id.is_valid():
                if case .some(ci_a) = phase3.typed_info.call_info.find(
                    p3_expr_key(cfg.file_id, op.expr_id)
                ):
                    handled_via_ci = True
                    var ameta = extract_callee_meta(ci_a, dm)
                    var abuilt = build_call_arg_places(
                        cfg,
                        ci_a,
                        ameta,
                        dm,
                        origins,
                        phase3,
                        promoted_fn_captures,
                        promoted_lambda_captures,
                    )
                    var aeff = compute_effective_accesses(
                        ameta,
                        abuilt.places,
                        abuilt.origin_subst,
                        dm,
                        origins,
                        include_imm_reg_loads=False,
                    )
                    for aei in range(len(aeff)):
                        if aeff[aei].perm == AccessPerm.mut:
                            self._invalidate_origin(
                                state, origins, aeff[aei].origin, op_id
                            )
            if not handled_via_ci:
                var t_res = resolve_place(
                    cfg, op.target_expr, dm, origins, phase3
                )
                var m_oid = (
                    t_res.origin if t_res.origin.is_valid() else op.origin_id
                )
                if m_oid.is_valid():
                    self._invalidate_origin(state, origins, m_oid, op_id)
        elif not op.target_expr.is_valid() and op.origin_id.is_valid():
            self._invalidate_origin(state, origins, op.origin_id, op_id)

    @inline(.never)
    def _transfer_op_step2_call_invalidations(
        self,
        mut state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan],
        promoted_lambda_captures: Dict[UInt64, SliceSpan],
    ):
        if op.expr_id.is_valid() and cfg.file_id.is_valid():
            if case .some(ci) = phase3.typed_info.call_info.find(
                p3_expr_key(cfg.file_id, op.expr_id)
            ):
                var meta_info = extract_callee_meta(ci, dm)
                var nested_ro = meta_info.is_nested_ro()
                var cap_origins = meta_info.capture_origins

                # Pure element-projection `__getitem__` / `__getitem_param__` on
                # `Tuple` / `VariadicPack` / `VariadicListMem` / `VariadicList`
                # returns `ref[base[idx]]` without mutating the whole container `base`.
                var is_pure_elem_proj = False
                if (
                    ci.result_origin.is_valid()
                    and Int(ci.result_origin.raw) < Int(origins.count())
                    and dm.arenas.decls.is_valid_id(ci.callee_decl)
                ):
                    var res_st = origins.strip_mut_cast(ci.result_origin)
                    if case .origin_element(_, _, _) = origins.get(res_st):
                        var cnm = dm.arenas.interner.resolve_ref(
                            dm.arenas.decls.get_entry(ci.callee_decl).name_sym
                        )
                        if cnm == "__getitem__" or cnm == "__getitem_param__":
                            is_pure_elem_proj = True

                # Per-path invalidation driven by `compute_effective_accesses`:
                # invalidates strictly `ea.origin` entries with `ea.perm == AccessPerm.mut`.
                var built = build_call_arg_places(
                    cfg,
                    ci,
                    meta_info,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                )
                var eff = compute_effective_accesses(
                    meta_info,
                    built.places,
                    built.origin_subst,
                    dm,
                    origins,
                    include_imm_reg_loads=False,
                )
                for ei in range(len(eff)):
                    if eff[ei].perm != AccessPerm.mut:
                        continue
                    if is_pure_elem_proj and eff[ei].source_slot == 0:
                        continue
                    self._invalidate_origin(
                        state, origins, eff[ei].origin, op_id
                    )

                # Closure capture mutations (if not `@__unsafe_nested_origins_read_only`,
                # honoring closure promotion so read-only `{mut xs}` closures do not invalidate)
                if not nested_ro:
                    var eff_caps = cap_origins
                    var found_prom_fn = False
                    var handled_via_tgt_cls = False
                    if dm.arenas.decls.is_valid_id(ci.callee_decl):
                        if case .some(pf) = promoted_fn_captures.find(
                            ci.callee_decl
                        ):
                            eff_caps = pf
                            found_prom_fn = True
                    if not found_prom_fn and op.target_expr.is_valid():
                        var tgt_cls = resolve_expr_closure_capture_origins(
                            cfg,
                            op.target_expr,
                            dm,
                            origins,
                            phase3,
                            promoted_fn_captures,
                            promoted_lambda_captures,
                        )
                        if tgt_cls[0]:
                            handled_via_tgt_cls = True
                            for tci in range(len(tgt_cls[1])):
                                var tco = tgt_cls[1][tci]
                                if (
                                    origins.mutability_of(tco)
                                    != OriginMutability.imm()
                                ):
                                    self._invalidate_origin(
                                        state, origins, tco, op_id
                                    )
                    if not handled_via_tgt_cls and not eff_caps.is_empty():
                        var cels = origins.snapshot_origin_set(eff_caps)
                        for cei in range(len(cels)):
                            if cels[cei].mutability != OriginMutability.imm():
                                self._invalidate_origin(
                                    state, origins, cels[cei].origin, op_id
                                )

    @inline(.never)
    def _transfer_op_step2_invalidations(
        self,
        mut state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan],
        promoted_lambda_captures: Dict[UInt64, SliceSpan],
    ):
        match op.kind:
            case .assign:
                self._transfer_op_step2_assign_invalidations(
                    state,
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                )
            case .call:
                self._transfer_op_step2_call_invalidations(
                    state,
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                )
            case .transfer:
                var tr_oid = op.origin_id
                if not tr_oid.is_valid() and op.target_expr.is_valid():
                    tr_oid = resolve_place(
                        cfg, op.target_expr, dm, origins, phase3
                    ).origin
                if tr_oid.is_valid():
                    self._invalidate_origin(state, origins, tr_oid, op_id)
            case _:
                pass

    @inline(.never)
    def _transfer_op_step3_call_defs(
        self,
        mut state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        mut expr_def_op: Dict[ExprId, CfgOpId],
        decl_def_op: Dict[DeclId, CfgOpId],
        sym_def_op: Dict[UInt32, CfgOpId],
    ):
        var out_ids = List[UInt32]()
        if op.origin_id.is_valid():
            self._collect_tracked_ids_from_origin(
                origins, op.origin_id, out_ids
            )
        if op.type_id.is_valid():
            self._collect_tracked_ids_from_type(
                dm, origins, op.type_id, out_ids
            )
        if len(out_ids) == 0:
            return
        # Only derive/re-validate IDs NOT already present in call inputs
        # (so `Pointer(to=r1)` preserves `r1`'s original def_op instead of re-validating!)
        # Only inherit `def_op` from call inputs whose tracked interior IDs
        # actually intersect `out_ids` (so an unrelated interior origin on a
        # receiver/arg such as `fspan.view(ImmSpan(self.arg_pool))` never
        # backdates the returned interior origin to `fspan`), picking the
        # later dominating def when multiple matching inputs contribute.
        var out_ids_set = Set[UInt32]()
        for oi_s in range(len(out_ids)):
            out_ids_set.add(out_ids[oi_s])
        var in_ids_set = Set[UInt32]()
        var inherited_def = CfgOpId.INVALID
        if op.expr_id.is_valid() and cfg.file_id.is_valid():
            if case .some(ci) = phase3.typed_info.call_info.find(
                p3_expr_key(cfg.file_id, op.expr_id)
            ):
                if ci.receiver_expr.is_valid():
                    var rr = resolve_place(
                        cfg, ci.receiver_expr, dm, origins, phase3
                    )
                    var r_in = List[UInt32]()
                    if rr.origin.is_valid():
                        self._collect_tracked_ids_from_origin(
                            origins, rr.origin, r_in
                        )
                    if rr.type_id.is_valid():
                        self._collect_tracked_ids_from_type(
                            dm, origins, rr.type_id, r_in
                        )
                    var r_matches_out = False
                    for ri in range(len(r_in)):
                        in_ids_set.add(r_in[ri])
                        if r_in[ri] in out_ids_set:
                            r_matches_out = True
                    if r_matches_out:
                        var r_def = self._lookup_expr_def_op(
                            cfg,
                            ci.receiver_expr,
                            dm,
                            phase3,
                            expr_def_op,
                            decl_def_op,
                            sym_def_op,
                        )
                        if r_def.is_valid():
                            if not inherited_def.is_valid():
                                inherited_def = r_def
                            elif _dom_op_safe(cfg, inherited_def, r_def):
                                inherited_def = r_def
                            elif not _dom_op_safe(cfg, r_def, inherited_def):
                                inherited_def = op_id
                for ai in range(len(ci.args)):
                    if ci.args[ai].expr.is_valid():
                        var ar = resolve_place(
                            cfg, ci.args[ai].expr, dm, origins, phase3
                        )
                        # Plain by-value `ImmReg` arguments with zero embedded origins
                        # (e.g. `id: ExprId` passed to `self.arena.get_expr(inner)`)
                        # cannot forward an interior origin into the call's return ref!
                        var is_plain_imm_val_arg = (
                            ci.args[ai].convention == ArgConvention.imm
                            and ar.type_id.is_valid()
                            and is_register_passable(ar.type_id, dm)
                            == TriBool.yes
                            and len(
                                collect_embedded_origins(
                                    ar.type_id, dm, origins
                                )
                            )
                            == 0
                        )
                        if is_plain_imm_val_arg:
                            continue
                        var a_in = List[UInt32]()
                        if ar.origin.is_valid():
                            self._collect_tracked_ids_from_origin(
                                origins, ar.origin, a_in
                            )
                        if ar.type_id.is_valid():
                            self._collect_tracked_ids_from_type(
                                dm, origins, ar.type_id, a_in
                            )
                        var a_matches_out = False
                        for xi in range(len(a_in)):
                            in_ids_set.add(a_in[xi])
                            if a_in[xi] in out_ids_set:
                                a_matches_out = True
                        if a_matches_out:
                            var a_def = self._lookup_expr_def_op(
                                cfg,
                                ci.args[ai].expr,
                                dm,
                                phase3,
                                expr_def_op,
                                decl_def_op,
                                sym_def_op,
                            )
                            if a_def.is_valid():
                                if not inherited_def.is_valid():
                                    inherited_def = a_def
                                elif _dom_op_safe(cfg, inherited_def, a_def):
                                    inherited_def = a_def
                                elif not _dom_op_safe(
                                    cfg, a_def, inherited_def
                                ):
                                    inherited_def = op_id
        var any_fresh = False
        for oi_d in range(len(out_ids)):
            if out_ids[oi_d] not in in_ids_set:
                self._mark_live(state, out_ids[oi_d], op_id, cfg)
                any_fresh = True
        if op.expr_id.is_valid():
            expr_def_op[op.expr_id] = op_id if any_fresh else (
                inherited_def if inherited_def.is_valid() else op_id
            )

    @inline(.never)
    def _transfer_op_step3_assign_defs(
        self,
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        mut decl_def_op: Dict[DeclId, CfgOpId],
        mut sym_def_op: Dict[UInt32, CfgOpId],
    ):
        var has_ast = cfg.file_id.is_valid() and dm.files.has_file(cfg.file_id)
        var ast_i = Int(cfg.ast_idx) if has_ast else -1
        # Re-assigning a local variable holding an interior-carrying value
        # (e.g. `p = Pointer(to=list[0])`, NOT `r = 5`) updates its def_op!
        if (
            has_ast
            and op.target_expr.is_valid()
            and op.rhs_expr.is_valid()
            and not _expr_is_discard_target(cfg, op.target_expr, dm)
        ):
            var tu_a = dm.files.asts[ast_i].unwrap_parens(op.target_expr)
            if tu_a.is_valid():
                if case .decl_ref(tsym_a, _) = (
                    dm.files.asts[ast_i].get_expr(tu_a).kind
                ):
                    var rh_a = resolve_place(
                        cfg, op.rhs_expr, dm, origins, phase3
                    )
                    var rh_a_ids = List[UInt32]()
                    if rh_a.origin.is_valid():
                        self._collect_tracked_ids_from_origin(
                            origins, rh_a.origin, rh_a_ids
                        )
                    if rh_a.type_id.is_valid():
                        self._collect_tracked_ids_from_type(
                            dm, origins, rh_a.type_id, rh_a_ids
                        )
                    if len(rh_a_ids) > 0:
                        var rhs_def_a = self._lookup_expr_def_op(
                            cfg,
                            op.rhs_expr,
                            dm,
                            phase3,
                            expr_def_op,
                            decl_def_op,
                            sym_def_op,
                        )
                        var eff_def_a = (
                            rhs_def_a if rhs_def_a.is_valid() else op_id
                        )
                        var td_a = op.target_decl
                        if not td_a.is_valid():
                            td_a = phase3.typed_info.expr_ref_decls.find(
                                p3_expr_key(cfg.file_id, tu_a)
                            ).or_else(DeclId.INVALID)
                        if td_a.is_valid():
                            decl_def_op[td_a] = eff_def_a
                        sym_def_op[tsym_a] = eff_def_a

    @inline(.never)
    def _transfer_op_step3_bind_defs(
        self,
        mut state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        expr_def_op: Dict[ExprId, CfgOpId],
        mut decl_def_op: Dict[DeclId, CfgOpId],
        mut sym_def_op: Dict[UInt32, CfgOpId],
    ):
        var has_ast = cfg.file_id.is_valid() and dm.files.has_file(cfg.file_id)
        var ast_i = Int(cfg.ast_idx) if has_ast else -1
        var bind_ids = List[UInt32]()
        if op.origin_id.is_valid():
            self._collect_tracked_ids_from_origin(
                origins, op.origin_id, bind_ids
            )
        if op.type_id.is_valid():
            self._collect_tracked_ids_from_type(
                dm, origins, op.type_id, bind_ids
            )
        var rhs_def = CfgOpId.INVALID
        var rhs_in_ids = Set[UInt32]()
        if op.rhs_expr.is_valid():
            rhs_def = self._lookup_expr_def_op(
                cfg,
                op.rhs_expr,
                dm,
                phase3,
                expr_def_op,
                decl_def_op,
                sym_def_op,
            )
            var rh = resolve_place(cfg, op.rhs_expr, dm, origins, phase3)
            var rh_ids = List[UInt32]()
            if rh.origin.is_valid():
                self._collect_tracked_ids_from_origin(
                    origins, rh.origin, rh_ids
                )
            if rh.type_id.is_valid():
                self._collect_tracked_ids_from_type(
                    dm, origins, rh.type_id, rh_ids
                )
            for rhi in range(len(rh_ids)):
                rhs_in_ids.add(rh_ids[rhi])
            if len(bind_ids) == 0:
                for rhi in range(len(rh_ids)):
                    bind_ids.append(rh_ids[rhi])
        var any_fresh_bind = False
        if len(bind_ids) > 0 and op.rhs_expr.is_valid():
            for bi_d in range(len(bind_ids)):
                if bind_ids[bi_d] not in rhs_in_ids:
                    self._mark_live(state, bind_ids[bi_d], op_id, cfg)
                    any_fresh_bind = True
            if not any_fresh_bind and not rhs_def.is_valid():
                # Direct synthetic `rebind` without a preceding call op
                var rhs_is_local_ref = False
                if has_ast:
                    var ru = dm.files.asts[ast_i].unwrap_parens(op.rhs_expr)
                    if ru.is_valid():
                        if case .decl_ref(_, _) = (
                            dm.files.asts[ast_i].get_expr(ru).kind
                        ):
                            rhs_is_local_ref = True
                if not rhs_is_local_ref:
                    for bi_d in range(len(bind_ids)):
                        self._mark_live(state, bind_ids[bi_d], op_id, cfg)
                    any_fresh_bind = True
        var eff_def = op_id if any_fresh_bind else (
            rhs_def if rhs_def.is_valid() else op_id
        )
        # Pattern bindings (`if case` / `match case`) form block-argument
        # references inside the arm block (matching MLIR structured CF):
        # when `rhs_def` is in a strictly dominating outer block and the
        # scrutinee is not a plain local `ref` alias, anchor at `op_id`.
        if (
            not any_fresh_bind
            and rhs_def.is_valid()
            and op.kind == CfgOpKind.rebind
            and op.target_expr.is_valid()
            and op.expr_id == op.target_expr
        ):
            var pat_rhs_is_decl_ref = False
            if has_ast and op.rhs_expr.is_valid():
                var pru = dm.files.asts[ast_i].unwrap_parens(op.rhs_expr)
                if pru.is_valid():
                    if case .decl_ref(_, _) = (
                        dm.files.asts[ast_i].get_expr(pru).kind
                    ):
                        pat_rhs_is_decl_ref = True
            if not pat_rhs_is_decl_ref:
                var rhs_bb = _op_block_and_pos(cfg, rhs_def)[0]
                if (
                    rhs_bb.is_valid()
                    and op.block.is_valid()
                    and rhs_bb != op.block
                    and cfg.dom.dominates_block(rhs_bb, op.block)
                ):
                    eff_def = op_id
        if op.target_decl.is_valid():
            decl_def_op[op.target_decl] = eff_def
        if has_ast and op.target_expr.is_valid():
            var tu = dm.files.asts[ast_i].unwrap_parens(op.target_expr)
            if tu.is_valid():
                if case .decl_ref(tsym, _) = (
                    dm.files.asts[ast_i].get_expr(tu).kind
                ):
                    sym_def_op[tsym] = eff_def

    @inline(.never)
    def _transfer_op_step3_defs(
        self,
        mut state: List[InteriorEntry],
        cfg: SemanticCFG,
        op: CfgOp,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        mut expr_def_op: Dict[ExprId, CfgOpId],
        mut decl_def_op: Dict[DeclId, CfgOpId],
        mut sym_def_op: Dict[UInt32, CfgOpId],
    ):
        match op.kind:
            case .call:
                self._transfer_op_step3_call_defs(
                    state,
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                )
            case .assign:
                self._transfer_op_step3_assign_defs(
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                )
            case .rebind | .var_decl:
                self._transfer_op_step3_bind_defs(
                    state,
                    cfg,
                    op,
                    op_id,
                    dm,
                    origins,
                    phase3,
                    expr_def_op,
                    decl_def_op,
                    sym_def_op,
                )
            case _:
                pass

    def _transfer_op(
        self,
        mut state: List[InteriorEntry],
        cfg: SemanticCFG,
        op_id: CfgOpId,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan],
        promoted_lambda_captures: Dict[UInt64, SliceSpan],
        mut expr_def_op: Dict[ExprId, CfgOpId],
        mut decl_def_op: Dict[DeclId, CfgOpId],
        mut sym_def_op: Dict[UInt32, CfgOpId],
        emit: Bool,
        mut emitted_pairs: Set[Tuple[UInt32, UInt32]],
        mut emitted_inval_lines: Set[Tuple[UInt32, UInt32, UInt32]],
        mut diag_count: Int,
    ):
        """Transfers `state` across a single `CfgOp` in strict order:
        1. Check Uses -> 2. Apply Mutations / Invalidations -> 3. Apply Definitions.
        """
        var op = cfg.ops[Int(op_id.raw)].copy()
        if op.expr_id.is_valid() and cfg.file_id.is_valid():
            if p3_expr_key(cfg.file_id, op.expr_id) in phase3.poisoned_exprs:
                return
        # STEP 1: CHECK USES (strictly BEFORE invalidation for self-invalidation!)
        if emit:
            self._transfer_op_step1_uses(
                state,
                cfg,
                op,
                op_id,
                dm,
                origins,
                diag,
                phase3,
                expr_def_op,
                decl_def_op,
                sym_def_op,
                emitted_pairs,
                emitted_inval_lines,
                diag_count,
            )
        # STEP 2: APPLY MUTATIONS / INVALIDATIONS (via `compute_effective_accesses`)
        self._transfer_op_step2_invalidations(
            state,
            cfg,
            op,
            op_id,
            dm,
            origins,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
        )
        # STEP 3: APPLY INTERIOR DEFINITIONS
        self._transfer_op_step3_defs(
            state,
            cfg,
            op,
            op_id,
            dm,
            origins,
            phase3,
            expr_def_op,
            decl_def_op,
            sym_def_op,
        )

    @inline(.never)
    def _seed_entry_state(
        self,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        phase3: Phase3Summary,
        n_int: Int,
        mut entry_state: List[InteriorEntry],
        mut base_decl_def: Dict[DeclId, CfgOpId],
        mut base_sym_def: Dict[UInt32, CfgOpId],
    ):
        for vi in range(len(cfg.values)):
            ref vm = cfg.values[vi]
            if vm.is_param or vm.is_capture:
                var p_ids = List[UInt32]()
                if vm.origin_id.is_valid():
                    self._collect_tracked_ids_from_origin(
                        origins, vm.origin_id, p_ids
                    )
                    if vm.is_capture or (
                        vm.convention != ArgConvention.out
                        and not vm.is_named_out
                    ):
                        var vm_root = canonical_origin_key(
                            origins, vm.origin_id
                        )
                        for id_i in range(n_int):
                            var cur_o = self.idx_to_interior[id_i]
                            var steps_o = 0
                            while cur_o.is_valid() and steps_o < 64:
                                steps_o += 1
                                var ck_o = canonical_origin_key(origins, cur_o)
                                if ck_o == vm_root:
                                    p_ids.append(UInt32(id_i))
                                    break
                                match origins.get(ck_o):
                                    case .interior_origin(b, _, _):
                                        cur_o = b
                                    case .origin_field(b, _, _, _):
                                        cur_o = b
                                    case .origin_element(b, _, _):
                                        cur_o = b
                                    case .origin_subtree(b, _):
                                        cur_o = b
                                    case .origin_mut_cast(_, b):
                                        cur_o = b
                                    case _:
                                        break
                if vm.type_id.is_valid():
                    self._collect_tracked_ids_from_type(
                        dm, origins, vm.type_id, p_ids
                    )
                for pi in range(len(p_ids)):
                    entry_state[Int(p_ids[pi])] = InteriorEntry(
                        True, ENTRY_PSEUDO_OP
                    )
                if vm.decl_id.is_valid():
                    base_decl_def[vm.decl_id] = ENTRY_PSEUDO_OP
                if vm.name_sym != 0:
                    base_sym_def[vm.name_sym] = ENTRY_PSEUDO_OP
                # Seed transitive captures of captured closures (`def c2() {imm c1}: c1()`)
                if vm.is_capture and vm.decl_id.is_valid():
                    var sub_caps = resolve_decl_closure_capture_infos(
                        vm.decl_id, dm, phase3
                    )
                    for sci in range(len(sub_caps)):
                        var sc_ids = List[UInt32]()
                        if sub_caps[sci].origin.is_valid():
                            self._collect_tracked_ids_from_origin(
                                origins, sub_caps[sci].origin, sc_ids
                            )
                        if sub_caps[sci].type_id.is_valid():
                            self._collect_tracked_ids_from_type(
                                dm, origins, sub_caps[sci].type_id, sc_ids
                            )
                        for spi in range(len(sc_ids)):
                            entry_state[Int(sc_ids[spi])] = InteriorEntry(
                                True, ENTRY_PSEUDO_OP
                            )
                        if sub_caps[sci].captured_decl.is_valid():
                            base_decl_def[
                                sub_caps[sci].captured_decl
                            ] = ENTRY_PSEUDO_OP
                        if sub_caps[sci].name_sym != 0:
                            base_sym_def[
                                sub_caps[sci].name_sym
                            ] = ENTRY_PSEUDO_OP
        # Also seed transitive captures directly from this closure/lambda's capture list
        var self_trans_caps = List[ClosureCaptureInfo]()
        if (
            cfg.is_lambda
            and cfg.file_id.is_valid()
            and cfg.lambda_expr.is_valid()
        ):
            if case .some(self_ll) = phase3.typed_info.lambda_captures.find(
                p3_expr_key(cfg.file_id, cfg.lambda_expr)
            ):
                self_trans_caps = expand_closure_capture_infos_transitive(
                    self_ll, dm, phase3
                )
        elif dm.arenas.decls.is_valid_id(cfg.fn_decl):
            self_trans_caps = resolve_decl_closure_capture_infos(
                cfg.fn_decl, dm, phase3
            )
        for tci in range(len(self_trans_caps)):
            var tc_ids = List[UInt32]()
            if self_trans_caps[tci].origin.is_valid():
                self._collect_tracked_ids_from_origin(
                    origins, self_trans_caps[tci].origin, tc_ids
                )
            if self_trans_caps[tci].type_id.is_valid():
                self._collect_tracked_ids_from_type(
                    dm, origins, self_trans_caps[tci].type_id, tc_ids
                )
            for tpi in range(len(tc_ids)):
                entry_state[Int(tc_ids[tpi])] = InteriorEntry(
                    True, ENTRY_PSEUDO_OP
                )
            if self_trans_caps[tci].captured_decl.is_valid():
                base_decl_def[
                    self_trans_caps[tci].captured_decl
                ] = ENTRY_PSEUDO_OP
            if self_trans_caps[tci].name_sym != 0:
                base_sym_def[self_trans_caps[tci].name_sym] = ENTRY_PSEUDO_OP

    @inline(.never)
    def _run_dataflow_fixpoint(
        self,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan],
        promoted_lambda_captures: Dict[UInt64, SliceSpan],
        n_int: Int,
        entry_state: List[InteriorEntry],
        base_decl_def: Dict[DeclId, CfgOpId],
        base_sym_def: Dict[UInt32, CfgOpId],
        mut has_out: List[Bool],
        mut in_states: List[List[InteriorEntry]],
        mut out_states: List[List[InteriorEntry]],
        mut expr_def_op: Dict[ExprId, CfgOpId],
        mut out_decl_def: List[Dict[DeclId, CfgOpId]],
        mut out_sym_def: List[Dict[UInt32, CfgOpId]],
    ):
        var n_bb = len(cfg.blocks)
        var dummy_emitted = Set[Tuple[UInt32, UInt32]]()
        var dummy_inval_lines = Set[Tuple[UInt32, UInt32, UInt32]]()
        var dummy_dc = 0
        # Worklist fixpoint (silent, `emit = False`, bounded at `MAX_INTERIOR_DATAFLOW_ITERS`)
        var changed = True
        var iters = 0
        while changed and iters < MAX_INTERIOR_DATAFLOW_ITERS:
            changed = False
            iters += 1
            for ri in range(len(cfg.dom.rpo_order)):
                var bb_id = cfg.dom.rpo_order[ri]
                var bi = Int(bb_id.raw)
                var st = entry_state.copy()
                var blk_decl_def = base_decl_def.copy()
                var blk_sym_def = base_sym_def.copy()
                if bb_id != cfg.entry:
                    ref preds = cfg.blocks[bi].preds
                    var first_pred = True
                    var phi_op = _block_entry_op(bb_id)
                    for pi in range(len(preds)):
                        var p_i = Int(preds[pi].raw)
                        if (
                            p_i >= 0
                            and p_i < n_bb
                            and cfg.blocks[p_i].is_reachable
                            and has_out[p_i]
                        ):
                            if first_pred:
                                st = out_states[p_i].copy()
                                blk_decl_def = out_decl_def[p_i].copy()
                                blk_sym_def = out_sym_def[p_i].copy()
                                first_pred = False
                            else:
                                for k in range(n_int):
                                    st[k] = InteriorEntry.merge_in_cfg(
                                        st[k], out_states[p_i][k], cfg, bb_id
                                    )
                                # Join reaching `decl_def` / `sym_def` across ALL visited reachable preds
                                for dkv in out_decl_def[p_i].items():
                                    if case .some(prev_d) = blk_decl_def.find(
                                        dkv.key
                                    ):
                                        if prev_d != dkv.value:
                                            blk_decl_def[dkv.key] = phi_op
                                    else:
                                        blk_decl_def[dkv.key] = phi_op
                                for skv in out_sym_def[p_i].items():
                                    if case .some(prev_s) = blk_sym_def.find(
                                        skv.key
                                    ):
                                        if prev_s != skv.value:
                                            blk_sym_def[skv.key] = phi_op
                                    else:
                                        blk_sym_def[skv.key] = phi_op
                in_states[bi] = st.copy()
                ref bops = cfg.blocks[bi].ops
                for oi in range(len(bops)):
                    self._transfer_op(
                        st,
                        cfg,
                        bops[oi],
                        dm,
                        origins,
                        diag,
                        phase3,
                        promoted_fn_captures,
                        promoted_lambda_captures,
                        expr_def_op,
                        blk_decl_def,
                        blk_sym_def,
                        False,
                        dummy_emitted,
                        dummy_inval_lines,
                        dummy_dc,
                    )
                if not has_out[bi]:
                    has_out[bi] = True
                    out_states[bi] = st^
                    out_decl_def[bi] = blk_decl_def^
                    out_sym_def[bi] = blk_sym_def^
                    changed = True
                else:
                    var diff = False
                    for k in range(n_int):
                        if out_states[bi][k] != st[k]:
                            diff = True
                            break
                    if not diff:
                        if len(out_decl_def[bi]) != len(blk_decl_def):
                            diff = True
                        else:
                            for dkv in blk_decl_def.items():
                                if (
                                    out_decl_def[bi]
                                    .find(dkv.key)
                                    .or_else(CfgOpId.INVALID)
                                    != dkv.value
                                ):
                                    diff = True
                                    break
                    if not diff:
                        if len(out_sym_def[bi]) != len(blk_sym_def):
                            diff = True
                        else:
                            for skv in blk_sym_def.items():
                                if (
                                    out_sym_def[bi]
                                    .find(skv.key)
                                    .or_else(CfgOpId.INVALID)
                                    != skv.value
                                ):
                                    diff = True
                                    break
                    if diff:
                        out_states[bi] = st^
                        out_decl_def[bi] = blk_decl_def^
                        out_sym_def[bi] = blk_sym_def^
                        changed = True

    @inline(.never)
    def _emit_converged_diagnostics(
        self,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan],
        promoted_lambda_captures: Dict[UInt64, SliceSpan],
        base_decl_def: Dict[DeclId, CfgOpId],
        base_sym_def: Dict[UInt32, CfgOpId],
        has_out: List[Bool],
        in_states: List[List[InteriorEntry]],
        expr_def_op: Dict[ExprId, CfgOpId],
        out_decl_def: List[Dict[DeclId, CfgOpId]],
        out_sym_def: List[Dict[UInt32, CfgOpId]],
        mut diag_count: Int,
    ):
        # Single converged diagnostic emission pass (`emit = True`),
        # joining reaching `decl_def`/`sym_def` across ALL visited reachable
        # predecessors (using converged `out_decl_def`/`out_sym_def`!).
        var n_bb = len(cfg.blocks)
        var emitted_pairs = Set[Tuple[UInt32, UInt32]]()
        var emitted_inval_lines = Set[Tuple[UInt32, UInt32, UInt32]]()
        var final_expr_def = expr_def_op.copy()
        for ri in range(len(cfg.dom.rpo_order)):
            var bb_id = cfg.dom.rpo_order[ri]
            var bi = Int(bb_id.raw)
            var st = in_states[bi].copy()
            var blk_decl_def = base_decl_def.copy()
            var blk_sym_def = base_sym_def.copy()
            if bb_id != cfg.entry:
                ref preds = cfg.blocks[bi].preds
                var first_pred = True
                var phi_op = _block_entry_op(bb_id)
                for pi in range(len(preds)):
                    var p_i = Int(preds[pi].raw)
                    if (
                        p_i >= 0
                        and p_i < n_bb
                        and cfg.blocks[p_i].is_reachable
                        and has_out[p_i]
                    ):
                        if first_pred:
                            blk_decl_def = out_decl_def[p_i].copy()
                            blk_sym_def = out_sym_def[p_i].copy()
                            first_pred = False
                        else:
                            for dkv in out_decl_def[p_i].items():
                                if case .some(prev_d) = blk_decl_def.find(
                                    dkv.key
                                ):
                                    if prev_d != dkv.value:
                                        blk_decl_def[dkv.key] = phi_op
                                else:
                                    blk_decl_def[dkv.key] = phi_op
                            for skv in out_sym_def[p_i].items():
                                if case .some(prev_s) = blk_sym_def.find(
                                    skv.key
                                ):
                                    if prev_s != skv.value:
                                        blk_sym_def[skv.key] = phi_op
                                else:
                                    blk_sym_def[skv.key] = phi_op
            ref bops = cfg.blocks[bi].ops
            for oi in range(len(bops)):
                self._transfer_op(
                    st,
                    cfg,
                    bops[oi],
                    dm,
                    origins,
                    diag,
                    phase3,
                    promoted_fn_captures,
                    promoted_lambda_captures,
                    final_expr_def,
                    blk_decl_def,
                    blk_sym_def,
                    True,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )
            # Check terminator uses (`return r`, `if r:`, `match r:`, `raise r`)
            var term_op = CfgOpId(UInt32(0x8000_0000 + bi))
            var term_expr = ExprId.INVALID
            var term_span = cfg.span
            match cfg.blocks[bi].term:
                case .ret(re, rspan):
                    if re.is_valid():
                        term_expr = re
                        term_span = rspan if rspan.file.is_valid() else cfg.span
                case .cond_branch(ce, _, _):
                    if ce.is_valid():
                        term_expr = ce
                        term_span = (
                            dm.files.asts[Int(cfg.ast_idx)]
                            .get_expr(ce)
                            .span if dm.files.has_file(
                                cfg.file_id
                            ) else cfg.span
                        )
                case .switch_branch(se, _):
                    if se.is_valid():
                        term_expr = se
                        term_span = (
                            dm.files.asts[Int(cfg.ast_idx)]
                            .get_expr(se)
                            .span if dm.files.has_file(
                                cfg.file_id
                            ) else cfg.span
                        )
                case .raise_exc(ee, _, espan):
                    if ee.is_valid():
                        term_expr = ee
                        term_span = espan if espan.file.is_valid() else cfg.span
                case _:
                    pass
            if term_expr.is_valid():
                self._check_expr_uses(
                    st,
                    cfg,
                    term_expr,
                    term_op,
                    term_span,
                    dm,
                    origins,
                    diag,
                    phase3,
                    final_expr_def,
                    blk_decl_def,
                    blk_sym_def,
                    emitted_pairs,
                    emitted_inval_lines,
                    diag_count,
                )

    @inline(.never)
    def _run_dataflow_and_emit(
        self,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan],
        promoted_lambda_captures: Dict[UInt64, SliceSpan],
        n_int: Int,
        mut diag_count: Int,
    ):
        var n_bb = len(cfg.blocks)
        var entry_state = List[InteriorEntry](capacity=n_int)
        for _ in range(n_int):
            entry_state.append(InteriorEntry.NEVER_INIT)
        var base_decl_def = Dict[DeclId, CfgOpId]()
        var base_sym_def = Dict[UInt32, CfgOpId]()
        self._seed_entry_state(
            cfg,
            dm,
            origins,
            phase3,
            n_int,
            entry_state,
            base_decl_def,
            base_sym_def,
        )
        var has_out = List[Bool](capacity=n_bb)
        var in_states = List[List[InteriorEntry]](capacity=n_bb)
        var out_states = List[List[InteriorEntry]](capacity=n_bb)
        var out_decl_def = List[Dict[DeclId, CfgOpId]](capacity=n_bb)
        var out_sym_def = List[Dict[UInt32, CfgOpId]](capacity=n_bb)
        for _ in range(n_bb):
            has_out.append(False)
            in_states.append(entry_state.copy())
            out_states.append(entry_state.copy())
            out_decl_def.append(base_decl_def.copy())
            out_sym_def.append(base_sym_def.copy())
        var expr_def_op = Dict[ExprId, CfgOpId]()
        self._run_dataflow_fixpoint(
            cfg,
            dm,
            origins,
            diag,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
            n_int,
            entry_state,
            base_decl_def,
            base_sym_def,
            has_out,
            in_states,
            out_states,
            expr_def_op,
            out_decl_def,
            out_sym_def,
        )
        self._emit_converged_diagnostics(
            cfg,
            dm,
            origins,
            diag,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
            base_decl_def,
            base_sym_def,
            has_out,
            in_states,
            expr_def_op,
            out_decl_def,
            out_sym_def,
            diag_count,
        )

    def run_on_cfg(
        mut self,
        cfg: SemanticCFG,
        dm: DeclMaterializer,
        sealed: Phase5SealedData,
        mut origins: OriginArena,
        mut diag: DiagnosticEngine,
        phase3: Phase3Summary,
        promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[
            DeclId, SliceSpan
        ](),
        promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
            UInt64, SliceSpan
        ](),
    ) -> InteriorCheckResult:
        """Executes full pre-scan, forward RPO worklist dataflow, final diagnostic pass,
        and conservative `#lit.any.origin` extension over `cfg`.
        """
        var result = InteriorCheckResult()
        if (
            cfg.is_skipped
            or len(cfg.blocks) == 0
            or len(cfg.dom.rpo_order) == 0
        ):
            return result^
        if dm.arenas.decls.is_valid_id(cfg.fn_decl):
            var fe = dm.arenas.decls.get_entry(cfg.fn_decl).copy()
            if (
                fe.source_kind != DeclOriginSource.mojo_source
                or fe.is_erroneous
                or cfg.fn_decl in phase3.typed_info.poisoned_decls
            ):
                return result^

        # 1. Pre-scan & build inverted `invalidation_map`
        self.prescan_cfg(
            cfg,
            dm,
            sealed,
            origins,
            phase3,
            promoted_fn_captures,
            promoted_lambda_captures,
        )
        var n_int = len(self.idx_to_interior)
        result.tracked_interior_count = n_int

        # 2-3. Forward RPO worklist dataflow + single converged emission pass
        if n_int > 0:
            self._run_dataflow_and_emit(
                cfg,
                dm,
                origins,
                diag,
                phase3,
                promoted_fn_captures,
                promoted_lambda_captures,
                n_int,
                result.diagnostics_emitted,
            )

        # 4. Conservative `#lit.any.origin` extension (`07` §4.4 #4, for M5c ASAP destruction)
        _compute_any_origin_extra_uses(
            cfg, dm, origins, phase3, result.extra_origin_uses
        )
        return result^


# ============================================================================
# Conservative `#lit.any.origin` Lifetime Extension (`07` §4.4 #4)
# ============================================================================


def _op_accesses_any_origin(
    cfg: SemanticCFG,
    op_id: CfgOpId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
) -> Bool:
    var op = cfg.ops[Int(op_id.raw)].copy()
    if op.origin_id.is_valid() and origin_has_any_origin_in(
        op.origin_id, origins, dm
    ):
        return True
    if op.type_id.is_valid():
        var embs = collect_embedded_origins(op.type_id, dm, origins)
        for i in range(len(embs)):
            if origin_has_any_origin_in(embs[i], origins, dm):
                return True
    if (
        op.kind == CfgOpKind.call
        and op.expr_id.is_valid()
        and cfg.file_id.is_valid()
    ):
        if case .some(ci) = phase3.typed_info.call_info.find(
            p3_expr_key(cfg.file_id, op.expr_id)
        ):
            if ci.receiver_expr.is_valid():
                var rr = resolve_place(
                    cfg, ci.receiver_expr, dm, origins, phase3
                )
                if rr.origin.is_valid() and origin_has_any_origin_in(
                    rr.origin, origins, dm
                ):
                    return True
                if rr.type_id.is_valid():
                    var rembs = collect_embedded_origins(
                        rr.type_id, dm, origins
                    )
                    for ei in range(len(rembs)):
                        if origin_has_any_origin_in(rembs[ei], origins, dm):
                            return True
            for ai in range(len(ci.args)):
                if ci.args[ai].expr.is_valid():
                    var ar = resolve_place(
                        cfg, ci.args[ai].expr, dm, origins, phase3
                    )
                    if ar.origin.is_valid() and origin_has_any_origin_in(
                        ar.origin, origins, dm
                    ):
                        return True
                    if ar.type_id.is_valid():
                        var aembs = collect_embedded_origins(
                            ar.type_id, dm, origins
                        )
                        for ei in range(len(aembs)):
                            if origin_has_any_origin_in(aembs[ei], origins, dm):
                                return True
            var meta = extract_callee_meta(ci, dm)
            if not meta.capture_origins.is_empty():
                var cels = origins.snapshot_origin_set(meta.capture_origins)
                for cei in range(len(cels)):
                    if origin_has_any_origin_in(cels[cei].origin, origins, dm):
                        return True
    if op.rhs_expr.is_valid() and cfg.file_id.is_valid():
        var rr = resolve_place(cfg, op.rhs_expr, dm, origins, phase3)
        if rr.origin.is_valid() and origin_has_any_origin_in(
            rr.origin, origins, dm
        ):
            return True
        if rr.type_id.is_valid():
            var rembs = collect_embedded_origins(rr.type_id, dm, origins)
            for ei in range(len(rembs)):
                if origin_has_any_origin_in(rembs[ei], origins, dm):
                    return True
    return False


def _compute_any_origin_extra_uses(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    mut extra_uses: Dict[CfgOpId, List[CfgValueId]],
):
    """Records conservative `extra_origin_uses` (`CheckLifetimes.cpp:2858-2918`):
    whenever an op accesses an `any_origin` value, extends lifetimes of all
    dominating live indirect `CfgValueId`s (excluding the value defined by `op` itself).
    """
    if len(cfg.values) == 0 or len(cfg.ops) == 0:
        return

    # Map each indirect `CfgValueId` to its defining op (`ENTRY_PSEUDO_OP` for params, `var_decl` op for locals)
    var val_def_op = Dict[CfgValueId, CfgOpId]()
    var decl_to_vid = Dict[DeclId, CfgValueId]()
    var sym_to_vid = Dict[UInt32, CfgValueId]()
    for vi in range(len(cfg.values)):
        ref vm = cfg.values[vi]
        if vm.is_ref_binding or vm.is_capture:
            continue
        if vm.decl_id.is_valid():
            decl_to_vid[vm.decl_id] = vm.id
        if vm.name_sym != 0:
            sym_to_vid[vm.name_sym] = vm.id
        if vm.is_param:
            val_def_op[vm.id] = ENTRY_PSEUDO_OP

    var has_ast = cfg.file_id.is_valid() and dm.files.has_file(cfg.file_id)
    for ri in range(len(cfg.dom.rpo_order)):
        var bi = Int(cfg.dom.rpo_order[ri].raw)
        ref bops = cfg.blocks[bi].ops
        for oi in range(len(bops)):
            var oid = bops[oi]
            ref op = cfg.ops[Int(oid.raw)]
            if op.kind == CfgOpKind.var_decl:
                var vid = CfgValueId.INVALID
                if op.target_decl.is_valid():
                    vid = decl_to_vid.find(op.target_decl).or_else(
                        CfgValueId.INVALID
                    )
                if not vid.is_valid() and has_ast and op.target_expr.is_valid():
                    var tu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(
                        op.target_expr
                    )
                    if tu.is_valid():
                        if case .decl_ref(tsym, _) = (
                            dm.files.asts[Int(cfg.ast_idx)].get_expr(tu).kind
                        ):
                            vid = sym_to_vid.find(tsym).or_else(
                                CfgValueId.INVALID
                            )
                if vid.is_valid() and vid not in val_def_op:
                    val_def_op[vid] = oid

    if len(val_def_op) == 0:
        return

    for ri in range(len(cfg.dom.rpo_order)):
        var bi = Int(cfg.dom.rpo_order[ri].raw)
        ref bops = cfg.blocks[bi].ops
        for oi in range(len(bops)):
            var op_id = bops[oi]
            if not _op_accesses_any_origin(cfg, op_id, dm, origins, phase3):
                continue
            var ext = List[CfgValueId]()
            for vi in range(len(cfg.values)):
                ref vm = cfg.values[vi]
                if case .some(def_op) = val_def_op.find(vm.id):
                    # Strictly dominating live indirect values (excluding self-definition op)
                    if def_op != op_id and _dom_op_safe(cfg, def_op, op_id):
                        ext.append(vm.id)
            if len(ext) > 0:
                extra_uses[op_id] = ext^


# ============================================================================
# Closure Origin Outlining & Promotion (`07` §4.4 #3)
# ============================================================================


def _collect_origin_roots_for_closure(
    mut origins: OriginArena,
    oid: OriginId,
    mut mutated_decls: Set[DeclId],
    mut mutated_origins: Set[OriginId],
    depth: Int = 0,
):
    """Walks `oid` upward through `origin_union`, `origin_field`, `interior_origin`,
    and `origin_subtree`, recording every canonical ancestor origin and root `DeclId`.
    """
    if depth > 16 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return
    var st = origins.strip_mut_cast(oid)
    if not st.is_valid() or Int(st.raw) >= Int(origins.count()):
        return
    if case .origin_union(span, _) = origins.get(st):
        var ops = origins.snapshot_union_ids(span)
        for i in range(len(ops)):
            _collect_origin_roots_for_closure(
                origins, ops[i], mutated_decls, mutated_origins, depth + 1
            )
        return
    var cur = st
    var steps = 0
    while cur.is_valid() and Int(cur.raw) < Int(origins.count()) and steps < 32:
        steps += 1
        var ck = canonical_origin_key(origins, cur)
        if ck.is_valid():
            mutated_origins.add(ck)
        match origins.get(cur):
            case .param_decl_ref(d, _):
                if d.is_valid():
                    mutated_decls.add(d)
                break
            case .origin_field(b, _, _, _):
                cur = origins.strip_mut_cast(b)
            case .origin_element(b, _, _):
                cur = origins.strip_mut_cast(b)
            case .interior_origin(b, _, _):
                cur = origins.strip_mut_cast(b)
            case .origin_subtree(b, _):
                cur = origins.strip_mut_cast(b)
            case .origin_union(span, _):
                var ops = origins.snapshot_union_ids(span)
                for i in range(len(ops)):
                    _collect_origin_roots_for_closure(
                        origins,
                        ops[i],
                        mutated_decls,
                        mutated_origins,
                        depth + 1,
                    )
                break
            case _:
                break


def _record_mutated_place_root(
    cfg: SemanticCFG,
    expr_id: ExprId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    mut mutated_decls: Set[DeclId],
    mut mutated_syms: Set[UInt32],
    mut mutated_origins: Set[OriginId],
    mut visited_decls: Set[DeclId],
    depth: Int = 0,
):
    """Peels AST place projections (`attr_ref`, `subscript`, `^`), walks resolved
    `OriginId` roots upward, and chases local `ref` / mutable view aliases back
    to captured root vars.
    """
    if (
        depth > 10
        or not expr_id.is_valid()
        or not cfg.file_id.is_valid()
        or not dm.files.has_file(cfg.file_id)
    ):
        return
    var ast_i = Int(cfg.ast_idx)
    var cur = expr_id
    var peeled_subscript = False
    for _ in range(16):
        var u = dm.files.asts[ast_i].unwrap_parens(cur)
        if not u.is_valid():
            break
        var r = resolve_place(cfg, u, dm, origins, phase3)
        if r.origin.is_valid():
            _collect_origin_roots_for_closure(
                origins, r.origin, mutated_decls, mutated_origins
            )
        if r.decl_id.is_valid():
            mutated_decls.add(r.decl_id)
        if r.root_sym != 0:
            mutated_syms.add(r.root_sym)
        if (
            peeled_subscript
            and r.type_id.is_valid()
            and not is_statically_immut_view_type(r.type_id, dm)
        ):
            var u_embs = collect_embedded_origins(r.type_id, dm, origins)
            for ei in range(len(u_embs)):
                if origins.mutability_of(u_embs[ei]) == OriginMutability.mut():
                    _collect_origin_roots_for_closure(
                        origins,
                        u_embs[ei],
                        mutated_decls,
                        mutated_origins,
                    )
        match dm.files.asts[ast_i].get_expr(u).kind:
            case .unary_op(uop, inner):
                if uop == AstUnaryOp.transfer_caret:
                    cur = inner
                    continue
                break
            case .attr_ref(base_e, _, _):
                cur = base_e
                continue
            case .subscript(base_e, _):
                peeled_subscript = True
                cur = base_e
                continue
            case .decl_ref(dsym, _):
                var dsym_val = dsym
                if dsym_val != 0:
                    mutated_syms.add(dsym_val)
                var rd = phase3.typed_info.expr_ref_decls.find(
                    p3_expr_key(cfg.file_id, u)
                ).or_else(r.decl_id)
                if rd.is_valid():
                    mutated_decls.add(rd)
                # Follow local `ref a = xs` / `var s = Span(xs)` bindings back to their root container!
                var already_seen = rd.is_valid() and rd in visited_decls
                if not already_seen:
                    if rd.is_valid():
                        visited_decls.add(rd)
                    for oi in range(len(cfg.ops)):
                        if (
                            cfg.ops[oi].kind != CfgOpKind.rebind
                            and cfg.ops[oi].kind != CfgOpKind.var_decl
                        ):
                            continue
                        var matches_decl = (
                            rd.is_valid() and cfg.ops[oi].target_decl == rd
                        )
                        var matches_sym = False
                        if (
                            not matches_decl
                            and dsym_val != 0
                            and cfg.ops[oi].target_expr.is_valid()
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
                                    matches_sym = True
                        if matches_decl or matches_sym:
                            if cfg.ops[oi].origin_id.is_valid():
                                _collect_origin_roots_for_closure(
                                    origins,
                                    cfg.ops[oi].origin_id,
                                    mutated_decls,
                                    mutated_origins,
                                )
                            if (
                                peeled_subscript
                                and cfg.ops[oi].type_id.is_valid()
                                and not is_statically_immut_view_type(
                                    cfg.ops[oi].type_id, dm
                                )
                            ):
                                var op_embs = collect_embedded_origins(
                                    cfg.ops[oi].type_id, dm, origins
                                )
                                for oei in range(len(op_embs)):
                                    if (
                                        origins.mutability_of(op_embs[oei])
                                        == OriginMutability.mut()
                                    ):
                                        _collect_origin_roots_for_closure(
                                            origins,
                                            op_embs[oei],
                                            mutated_decls,
                                            mutated_origins,
                                        )
                            if cfg.ops[oi].rhs_expr.is_valid():
                                _record_mutated_place_root(
                                    cfg,
                                    cfg.ops[oi].rhs_expr,
                                    dm,
                                    origins,
                                    phase3,
                                    mutated_decls,
                                    mutated_syms,
                                    mutated_origins,
                                    visited_decls,
                                    depth + 1,
                                )
                break
            case _:
                break


def _record_mutated_closure_decl_roots(
    decl_id: DeclId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    mut mutated_decls: Set[DeclId],
    mut mutated_syms: Set[UInt32],
    mut mutated_origins: Set[OriginId],
    mut visited_closures: Set[DeclId],
    depth: Int = 0,
):
    """Marks all roots reachable via mutable captures (or mutable embedded
    origins of captures) of `decl_id` and its transitively captured closures."""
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
            if els[ei].mutability != OriginMutability.imm():
                _collect_origin_roots_for_closure(
                    origins,
                    els[ei].origin,
                    mutated_decls,
                    mutated_origins,
                )
        if case .some(cc) = phase3.typed_info.closure_captures.find(decl_id):
            for ci in range(len(cc)):
                if cc[ci].captured_decl.is_valid():
                    _record_mutated_closure_decl_roots(
                        cc[ci].captured_decl,
                        dm,
                        origins,
                        phase3,
                        promoted_fn_captures,
                        mutated_decls,
                        mutated_syms,
                        mutated_origins,
                        visited_closures,
                        depth + 1,
                    )
        return
    if case .some(cc) = phase3.typed_info.closure_captures.find(decl_id):
        for ci in range(len(cc)):
            if cc[ci].convention == ArgConvention.mut:
                if cc[ci].captured_decl.is_valid():
                    mutated_decls.add(cc[ci].captured_decl)
                if cc[ci].name_sym != 0:
                    mutated_syms.add(cc[ci].name_sym)
                if cc[ci].origin.is_valid():
                    _collect_origin_roots_for_closure(
                        origins,
                        cc[ci].origin,
                        mutated_decls,
                        mutated_origins,
                    )
            if cc[ci].type_id.is_valid() and not is_statically_immut_view_type(
                cc[ci].type_id, dm
            ):
                var cembs = collect_embedded_origins(
                    cc[ci].type_id, dm, origins
                )
                for ei in range(len(cembs)):
                    if (
                        origins.mutability_of(cembs[ei])
                        != OriginMutability.imm()
                    ):
                        _collect_origin_roots_for_closure(
                            origins,
                            cembs[ei],
                            mutated_decls,
                            mutated_origins,
                        )
            if cc[ci].captured_decl.is_valid():
                _record_mutated_closure_decl_roots(
                    cc[ci].captured_decl,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    mutated_decls,
                    mutated_syms,
                    mutated_origins,
                    visited_closures,
                    depth + 1,
                )


def _collect_closure_mutated_roots(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    promoted_lambda_captures: Dict[UInt64, SliceSpan],
    mut mutated_decls: Set[DeclId],
    mut mutated_syms: Set[UInt32],
    mut mutated_origins: Set[OriginId],
):
    """Collects all captured `DeclId`s, `name_sym`s, and canonical `OriginId`s
    used mutably inside `cfg` (including field writes, field method mutations,
    subscript writes, local `ref`/view alias writes, mutable embedded view args,
    and callee / HOF closure captures).
    """
    var visited_decls = Set[DeclId]()
    for bi in range(len(cfg.blocks)):
        if not cfg.blocks[bi].is_reachable:
            continue
        ref bops = cfg.blocks[bi].ops
        for oi in range(len(bops)):
            var op = cfg.ops[Int(bops[oi].raw)].copy()
            match op.kind:
                case .assign:
                    if (
                        op.target_expr.is_valid()
                        and not _expr_is_discard_target(cfg, op.target_expr, dm)
                    ):
                        var handled_assign_ci = False
                        if op.expr_id.is_valid() and cfg.file_id.is_valid():
                            if case .some(
                                ci_a
                            ) = phase3.typed_info.call_info.find(
                                p3_expr_key(cfg.file_id, op.expr_id)
                            ):
                                handled_assign_ci = True
                                var ameta = extract_callee_meta(ci_a, dm)
                                var abuilt = build_call_arg_places(
                                    cfg,
                                    ci_a,
                                    ameta,
                                    dm,
                                    origins,
                                    phase3,
                                    promoted_fn_captures,
                                    promoted_lambda_captures,
                                )
                                var aeff = compute_effective_accesses(
                                    ameta,
                                    abuilt.places,
                                    abuilt.origin_subst,
                                    dm,
                                    origins,
                                    include_imm_reg_loads=False,
                                )
                                for aei in range(len(aeff)):
                                    if aeff[aei].perm == AccessPerm.mut:
                                        _collect_origin_roots_for_closure(
                                            origins,
                                            aeff[aei].origin,
                                            mutated_decls,
                                            mutated_origins,
                                        )
                                        if (
                                            aeff[aei].source_slot == 0
                                            and not aeff[aei].is_nested
                                            and ci_a.receiver_expr.is_valid()
                                        ):
                                            _record_mutated_place_root(
                                                cfg,
                                                ci_a.receiver_expr,
                                                dm,
                                                origins,
                                                phase3,
                                                mutated_decls,
                                                mutated_syms,
                                                mutated_origins,
                                                visited_decls,
                                            )
                        if not handled_assign_ci:
                            _record_mutated_place_root(
                                cfg,
                                op.target_expr,
                                dm,
                                origins,
                                phase3,
                                mutated_decls,
                                mutated_syms,
                                mutated_origins,
                                visited_decls,
                            )
                case .transfer:
                    if op.target_expr.is_valid():
                        _record_mutated_place_root(
                            cfg,
                            op.target_expr,
                            dm,
                            origins,
                            phase3,
                            mutated_decls,
                            mutated_syms,
                            mutated_origins,
                            visited_decls,
                        )
                case .call:
                    if op.expr_id.is_valid() and cfg.file_id.is_valid():
                        if case .some(ci) = phase3.typed_info.call_info.find(
                            p3_expr_key(cfg.file_id, op.expr_id)
                        ):
                            var meta = extract_callee_meta(ci, dm)
                            var nested_ro = meta.is_nested_ro()
                            var cap_origins = meta.capture_origins
                            var cbuilt = build_call_arg_places(
                                cfg,
                                ci,
                                meta,
                                dm,
                                origins,
                                phase3,
                                promoted_fn_captures,
                                promoted_lambda_captures,
                            )
                            var ceff = compute_effective_accesses(
                                meta,
                                cbuilt.places,
                                cbuilt.origin_subst,
                                dm,
                                origins,
                                include_imm_reg_loads=False,
                            )
                            for cei_m in range(len(ceff)):
                                if ceff[cei_m].perm != AccessPerm.mut:
                                    continue
                                _collect_origin_roots_for_closure(
                                    origins,
                                    ceff[cei_m].origin,
                                    mutated_decls,
                                    mutated_origins,
                                )
                                if not ceff[cei_m].is_nested:
                                    if (
                                        ceff[cei_m].source_slot == 0
                                        and ci.receiver_expr.is_valid()
                                    ):
                                        _record_mutated_place_root(
                                            cfg,
                                            ci.receiver_expr,
                                            dm,
                                            origins,
                                            phase3,
                                            mutated_decls,
                                            mutated_syms,
                                            mutated_origins,
                                            visited_decls,
                                        )
                                    else:
                                        for ai_m in range(len(ci.args)):
                                            if (
                                                ci.args[ai_m].param_index
                                                == ceff[cei_m].source_slot
                                                and ci.args[
                                                    ai_m
                                                ].expr.is_valid()
                                            ):
                                                _record_mutated_place_root(
                                                    cfg,
                                                    ci.args[ai_m].expr,
                                                    dm,
                                                    origins,
                                                    phase3,
                                                    mutated_decls,
                                                    mutated_syms,
                                                    mutated_origins,
                                                    visited_decls,
                                                )
                            # Callee closure captures (`inner()` inside `outer()`)
                            if not nested_ro:
                                var handled_callee = False
                                if dm.arenas.decls.is_valid_id(ci.callee_decl):
                                    if (
                                        ci.callee_decl in promoted_fn_captures
                                        or ci.callee_decl
                                        in phase3.typed_info.closure_captures
                                    ):
                                        handled_callee = True
                                        var vis_c = Set[DeclId]()
                                        _record_mutated_closure_decl_roots(
                                            ci.callee_decl,
                                            dm,
                                            origins,
                                            phase3,
                                            promoted_fn_captures,
                                            mutated_decls,
                                            mutated_syms,
                                            mutated_origins,
                                            vis_c,
                                        )
                                if (
                                    not handled_callee
                                    and op.target_expr.is_valid()
                                ):
                                    var t_cls = (
                                        resolve_expr_closure_capture_origins(
                                            cfg,
                                            op.target_expr,
                                            dm,
                                            origins,
                                            phase3,
                                            promoted_fn_captures,
                                            promoted_lambda_captures,
                                        )
                                    )
                                    if t_cls[0]:
                                        handled_callee = True
                                        for tci in range(len(t_cls[1])):
                                            var tco = t_cls[1][tci]
                                            if (
                                                origins.mutability_of(tco)
                                                != OriginMutability.imm()
                                            ):
                                                _collect_origin_roots_for_closure(
                                                    origins,
                                                    tco,
                                                    mutated_decls,
                                                    mutated_origins,
                                                )
                                if (
                                    not handled_callee
                                    and not cap_origins.is_empty()
                                ):
                                    var cels = origins.snapshot_origin_set(
                                        cap_origins
                                    )
                                    for cei in range(len(cels)):
                                        if (
                                            cels[cei].mutability
                                            != OriginMutability.imm()
                                        ):
                                            _collect_origin_roots_for_closure(
                                                origins,
                                                cels[cei].origin,
                                                mutated_decls,
                                                mutated_origins,
                                            )
                case .closure_create:
                    # Nested closure mutably capturing an outer variable counts as mutable use
                    if dm.arenas.decls.is_valid_id(op.target_decl):
                        var vis_cc = Set[DeclId]()
                        _record_mutated_closure_decl_roots(
                            op.target_decl,
                            dm,
                            origins,
                            phase3,
                            promoted_fn_captures,
                            mutated_decls,
                            mutated_syms,
                            mutated_origins,
                            vis_cc,
                        )
                    elif op.expr_id.is_valid() and cfg.file_id.is_valid():
                        if case .some(
                            llist
                        ) = phase3.typed_info.lambda_captures.find(
                            p3_expr_key(cfg.file_id, op.expr_id)
                        ):
                            for li_c in range(len(llist)):
                                if llist[li_c].convention == ArgConvention.mut:
                                    if llist[li_c].captured_decl.is_valid():
                                        mutated_decls.add(
                                            llist[li_c].captured_decl
                                        )
                                    if llist[li_c].name_sym != 0:
                                        mutated_syms.add(llist[li_c].name_sym)
                                    if llist[li_c].origin.is_valid():
                                        _collect_origin_roots_for_closure(
                                            origins,
                                            llist[li_c].origin,
                                            mutated_decls,
                                            mutated_origins,
                                        )
                case _:
                    pass


def _collect_interior_base_containers(
    mut origins: OriginArena,
    oid: OriginId,
    mut bases_out: Set[OriginId],
    depth: Int = 0,
):
    """Extracts canonical base container origins for any `interior_origin` or `origin_subtree`
    inside `oid` (including field-stripped ancestor containers).
    """
    if depth > 16 or not oid.is_valid() or Int(oid.raw) >= Int(origins.count()):
        return
    var st = origins.strip_mut_cast(oid)
    if not st.is_valid() or Int(st.raw) >= Int(origins.count()):
        return
    match origins.get(st):
        case .origin_union(span, _):
            var ops = origins.snapshot_union_ids(span)
            for i in range(len(ops)):
                _collect_interior_base_containers(
                    origins, ops[i], bases_out, depth + 1
                )
        case .interior_origin(base, _, _) | .origin_subtree(base, _):
            var cur = canonical_origin_key(origins, base)
            var steps = 0
            while cur.is_valid() and steps < 32:
                steps += 1
                bases_out.add(cur)
                if case .origin_field(fb, _, _, _) = origins.get(cur):
                    cur = canonical_origin_key(origins, fb)
                elif case .origin_element(eb, _, _) = origins.get(cur):
                    cur = canonical_origin_key(origins, eb)
                else:
                    break
        case .origin_field(base, _, _, _):
            _collect_interior_base_containers(
                origins, base, bases_out, depth + 1
            )
        case .origin_element(base, _, _):
            _collect_interior_base_containers(
                origins, base, bases_out, depth + 1
            )
        case _:
            pass


def _add_promoted_elem_dedup(
    mut origins: OriginArena,
    mut elems: List[OriginSetElem],
    mut idx_by_key: Dict[OriginId, Int],
    eff_mut: OriginMutability,
    raw_oid: OriginId,
):
    if not raw_oid.is_valid() or is_untracked_or_invalid_origin(
        origins, raw_oid
    ):
        return
    var ck = canonical_origin_key(origins, raw_oid)
    if not ck.is_valid():
        return
    var prom_oid = (
        origins.intern_mut_cast(raw_oid, eff_mut) if eff_mut
        == OriginMutability.imm() else raw_oid
    )
    if case .some(pos) = idx_by_key.find(ck):
        if (
            eff_mut == OriginMutability.mut()
            and elems[pos].mutability != OriginMutability.mut()
        ):
            elems[pos] = OriginSetElem(eff_mut, prom_oid)
        return
    idx_by_key[ck] = len(elems)
    elems.append(OriginSetElem(eff_mut, prom_oid))


def _append_transitive_promoted_captures(
    decl_id: DeclId,
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan],
    mut elems: List[OriginSetElem],
    mut idx_by_key: Dict[OriginId, Int],
    mut visited_closures: Set[DeclId],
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
            _add_promoted_elem_dedup(
                origins, elems, idx_by_key, els[ei].mutability, els[ei].origin
            )
        if case .some(cc) = phase3.typed_info.closure_captures.find(decl_id):
            for ci in range(len(cc)):
                if cc[ci].captured_decl.is_valid():
                    _append_transitive_promoted_captures(
                        cc[ci].captured_decl,
                        dm,
                        origins,
                        phase3,
                        promoted_fn_captures,
                        elems,
                        idx_by_key,
                        visited_closures,
                        depth + 1,
                    )
        return
    if case .some(cc) = phase3.typed_info.closure_captures.find(decl_id):
        for ci in range(len(cc)):
            var cap = cc[ci].copy()
            if _is_comptime_alias_capture(cap, dm):
                continue
            if (
                cap.convention != ArgConvention.owned_var
                and cap.origin.is_valid()
            ):
                var cm = OriginMutability.imm()
                if cap.convention == ArgConvention.mut:
                    cm = OriginMutability.mut()
                elif cap.convention == ArgConvention.ref_arg:
                    cm = origins.mutability_of(cap.origin)
                    if case .parametric(_) = cm:
                        cm = OriginMutability.imm()
                _add_promoted_elem_dedup(
                    origins, elems, idx_by_key, cm, cap.origin
                )
            var sub_is_cls = cap.captured_decl.is_valid() and (
                cap.captured_decl in phase3.typed_info.closure_captures
                or (
                    cap.captured_decl in promoted_fn_captures
                    and is_fn_like_type_m5(cap.type_id, dm)
                )
            )
            if cap.type_id.is_valid() and not sub_is_cls:
                var narrow_imm = is_statically_immut_view_type(cap.type_id, dm)
                var embs = collect_embedded_origins(cap.type_id, dm, origins)
                for ei in range(len(embs)):
                    var eo = embs[ei]
                    if eo.is_valid() and Int(eo.raw) < Int(origins.count()):
                        var eo_m = OriginMutability.imm() if narrow_imm else origins.mutability_of(
                            eo
                        )
                        _add_promoted_elem_dedup(
                            origins, elems, idx_by_key, eo_m, eo
                        )
            if cap.captured_decl.is_valid():
                _append_transitive_promoted_captures(
                    cap.captured_decl,
                    dm,
                    origins,
                    phase3,
                    promoted_fn_captures,
                    elems,
                    idx_by_key,
                    visited_closures,
                    depth + 1,
                )


def _is_comptime_alias_capture(
    cap: ClosureCaptureInfo, dm: DeclMaterializer
) -> Bool:
    """True when `cap` refers to a `comptime` alias (`DeclKind.alias_decl`),
    which is compile-time only and never a runtime closure capture."""
    return (
        dm.arenas.decls.is_valid_id(cap.captured_decl)
        and dm.arenas.decls.get_entry(cap.captured_decl).kind
        == DeclKind.alias_decl
    )


def _origin_set_elems_equal(
    origins: OriginArena, prev_span: SliceSpan, next_elems: List[OriginSetElem]
) -> Bool:
    var prev_els = origins.snapshot_origin_set(prev_span)
    if len(prev_els) != len(next_elems):
        return False
    for i in range(len(prev_els)):
        if (
            prev_els[i].mutability != next_elems[i].mutability
            or prev_els[i].origin != next_elems[i].origin
        ):
            return False
    return True


def _compute_single_closure_promotion(
    cfg: SemanticCFG,
    cap_list: List[ClosureCaptureInfo],
    cfgs: List[SemanticCFG],
    wrapper_decl_rhs: Dict[DeclId, Tuple[Int, ExprId]],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    phase3: Phase3Summary,
    mut res: ClosurePromotionResult,
) -> Bool:
    """Computes promoted capture `OriginSet` for one closure CFG (including
    embedded origins of `{imm s}`/`{imm p}`/`{imm b}` captures, wrapper structs
    holding closures `{imm h}`, and transitive captures of captured closures).
    Returns `True` iff the entry changed.
    """
    if len(cap_list) == 0:
        return False

    var mutated_decls = Set[DeclId]()
    var mutated_syms = Set[UInt32]()
    var mutated_origins = Set[OriginId]()
    _collect_closure_mutated_roots(
        cfg,
        dm,
        origins,
        phase3,
        res.promoted_fn_captures,
        res.promoted_lambda_captures,
        mutated_decls,
        mutated_syms,
        mutated_origins,
    )

    var promoted_elems = List[OriginSetElem]()
    var elem_idx_by_key = Dict[OriginId, Int]()
    var visited_closures = Set[DeclId]()
    if dm.arenas.decls.is_valid_id(cfg.fn_decl):
        visited_closures.add(cfg.fn_decl)

    for ci in range(len(cap_list)):
        var cap = cap_list[ci].copy()
        if _is_comptime_alias_capture(cap, dm):
            continue

        # 1a. Top-level capture origin (promoted `mut -> imm` when never mutated)
        if cap.convention != ArgConvention.owned_var and cap.origin.is_valid():
            var is_mut_used = (
                (
                    cap.captured_decl.is_valid()
                    and cap.captured_decl in mutated_decls
                )
                or (cap.name_sym != 0 and cap.name_sym in mutated_syms)
                or (
                    cap.origin.is_valid()
                    and canonical_origin_key(origins, cap.origin)
                    in mutated_origins
                )
            )
            var eff_mut = OriginMutability.imm()
            if cap.convention == ArgConvention.mut:
                eff_mut = (
                    OriginMutability.mut() if is_mut_used else OriginMutability.imm()
                )
            elif cap.convention == ArgConvention.ref_arg:
                if (
                    is_mut_used
                    and origins.mutability_of(cap.origin)
                    == OriginMutability.mut()
                ):
                    eff_mut = OriginMutability.mut()
            _add_promoted_elem_dedup(
                origins, promoted_elems, elem_idx_by_key, eff_mut, cap.origin
            )

        # 1b. Preserve embedded origins of captured views (`{imm s}`, `{imm p}`,
        # `{imm b}`, `{var s}`) honoring `is_statically_immut_view_type`!
        # Skip when `cap.captured_decl` is a nested closure handled with
        # promoted mutabilities by step 1c below.
        var cap_is_tracked_closure = cap.captured_decl.is_valid() and (
            cap.captured_decl in phase3.typed_info.closure_captures
            or (
                cap.captured_decl in res.promoted_fn_captures
                and is_fn_like_type_m5(cap.type_id, dm)
            )
        )
        if cap.type_id.is_valid() and not cap_is_tracked_closure:
            var narrow_imm = is_statically_immut_view_type(cap.type_id, dm)
            var embs = collect_embedded_origins(cap.type_id, dm, origins)
            for ei in range(len(embs)):
                var eo = embs[ei]
                if eo.is_valid() and Int(eo.raw) < Int(origins.count()):
                    var eo_m = OriginMutability.imm() if narrow_imm else origins.mutability_of(
                        eo
                    )
                    _add_promoted_elem_dedup(
                        origins, promoted_elems, elem_idx_by_key, eo_m, eo
                    )
        if (
            not cap_is_tracked_closure
            and cap.captured_decl.is_valid()
            and cap.captured_decl not in res.promoted_fn_captures
        ):
            if case .some(w_ref) = wrapper_decl_rhs.find(cap.captured_decl):
                # Follow local / cross-CFG closure & wrapper alias chains
                # (`var f1 = c1; var f2 = f1` or outer `f1` -> inner `f2`).
                var cur_w_idx = w_ref[0]
                var cur_w_rhs = w_ref[1]
                var seen_w_decls = Set[DeclId]()
                seen_w_decls.add(cap.captured_decl)
                for _ in range(8):
                    if cur_w_idx < 0 or cur_w_idx >= len(cfgs):
                        break
                    ref w_cfg = cfgs[cur_w_idx]
                    if (
                        not w_cfg.file_id.is_valid()
                        or not dm.files.has_file(w_cfg.file_id)
                        or not cur_w_rhs.is_valid()
                    ):
                        break
                    var wu = dm.files.asts[Int(w_cfg.ast_idx)].unwrap_parens(
                        cur_w_rhs
                    )
                    if wu.is_valid():
                        if case .unary_op(uop, w_in) = (
                            dm.files.asts[Int(w_cfg.ast_idx)].get_expr(wu).kind
                        ):
                            if uop == AstUnaryOp.transfer_caret:
                                wu = dm.files.asts[
                                    Int(w_cfg.ast_idx)
                                ].unwrap_parens(w_in)
                    if not wu.is_valid():
                        break
                    var wkey = p3_expr_key(w_cfg.file_id, wu)
                    var nxt_d = phase3.typed_info.expr_ref_decls.find(
                        wkey
                    ).or_else(DeclId.INVALID)
                    if not nxt_d.is_valid() or nxt_d in seen_w_decls:
                        break
                    if case .some(nxt_ref) = wrapper_decl_rhs.find(nxt_d):
                        seen_w_decls.add(nxt_d)
                        cur_w_idx = nxt_ref[0]
                        cur_w_rhs = nxt_ref[1]
                    else:
                        break
                if cur_w_idx >= 0 and cur_w_idx < len(cfgs):
                    var cls_res = resolve_expr_closure_capture_origins(
                        cfgs[cur_w_idx],
                        cur_w_rhs,
                        dm,
                        origins,
                        phase3,
                        res.promoted_fn_captures,
                        res.promoted_lambda_captures,
                    )
                    if cls_res[0]:
                        for ci_o in range(len(cls_res[1])):
                            var co = cls_res[1][ci_o]
                            if co.is_valid() and Int(co.raw) < Int(
                                origins.count()
                            ):
                                var co_m = origins.mutability_of(co)
                                _add_promoted_elem_dedup(
                                    origins,
                                    promoted_elems,
                                    elem_idx_by_key,
                                    co_m,
                                    co,
                                )
                    else:
                        var w_caps = (
                            resolve_expr_wrapper_closure_capture_origins(
                                cfgs[cur_w_idx],
                                cur_w_rhs,
                                dm,
                                origins,
                                phase3,
                                res.promoted_fn_captures,
                                res.promoted_lambda_captures,
                            )
                        )
                        for wi in range(len(w_caps)):
                            var wo = w_caps[wi]
                            if wo.is_valid() and Int(wo.raw) < Int(
                                origins.count()
                            ):
                                var wo_m = origins.mutability_of(wo)
                                _add_promoted_elem_dedup(
                                    origins,
                                    promoted_elems,
                                    elem_idx_by_key,
                                    wo_m,
                                    wo,
                                )

        # 1c. Transitively propagate captures of captured closures (`def c2() {imm c1}: c1()`)
        if cap.captured_decl.is_valid():
            _append_transitive_promoted_captures(
                cap.captured_decl,
                dm,
                origins,
                phase3,
                res.promoted_fn_captures,
                promoted_elems,
                elem_idx_by_key,
                visited_closures,
            )

    if len(promoted_elems) == 0:
        return False

    if cfg.is_lambda and cfg.file_id.is_valid() and cfg.lambda_expr.is_valid():
        var lkey = p3_expr_key(cfg.file_id, cfg.lambda_expr)
        if case .some(prev_l) = res.promoted_lambda_captures.find(lkey):
            if _origin_set_elems_equal(origins, prev_l, promoted_elems):
                return False
        res.promoted_lambda_captures[lkey] = origins.intern_origin_set_elems(
            promoted_elems
        )
        return True
    elif dm.arenas.decls.is_valid_id(cfg.fn_decl):
        if case .some(prev_f) = res.promoted_fn_captures.find(cfg.fn_decl):
            if _origin_set_elems_equal(origins, prev_f, promoted_elems):
                return False
        res.promoted_fn_captures[cfg.fn_decl] = origins.intern_origin_set_elems(
            promoted_elems
        )
        return True
    return False


def _check_single_closure_interior_aliasing(
    cfg: SemanticCFG,
    cap_list: List[ClosureCaptureInfo],
    dm: DeclMaterializer,
    mut origins: OriginArena,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    mut res: ClosurePromotionResult,
):
    """Checks `E-CLOSURE-INTERIOR-ALIAS` (`ClosureEmitter.cpp:1401-1408`) once
    per closure CFG."""
    if len(cap_list) == 0:
        return
    var captured_interior_bases = Set[OriginId]()
    var captured_container_keys = Set[OriginId]()
    var captured_interior_keys = Set[OriginId]()

    for ci in range(len(cap_list)):
        var cap = cap_list[ci].copy()
        if _is_comptime_alias_capture(cap, dm):
            continue
        if cap.origin.is_valid() and not is_untracked_or_invalid_origin(
            origins, cap.origin
        ):
            var local_bases = Set[OriginId]()
            _collect_interior_base_containers(origins, cap.origin, local_bases)
            if len(local_bases) > 0:
                for lb in local_bases:
                    captured_interior_bases.add(lb)
                captured_interior_keys.add(
                    canonical_origin_key(origins, cap.origin)
                )
            else:
                captured_container_keys.add(
                    canonical_origin_key(origins, cap.origin)
                )
        if cap.type_id.is_valid():
            var embs = collect_embedded_origins(cap.type_id, dm, origins)
            for ei in range(len(embs)):
                var emb_bases = Set[OriginId]()
                _collect_interior_base_containers(origins, embs[ei], emb_bases)
                if len(emb_bases) > 0:
                    for lb in emb_bases:
                        captured_interior_bases.add(lb)
                    captured_interior_keys.add(
                        canonical_origin_key(origins, embs[ei])
                    )

    if len(captured_interior_bases) == 0 or len(captured_container_keys) == 0:
        return
    var overlapping_containers = Set[OriginId]()
    for ck in captured_container_keys:
        if ck in captured_interior_bases:
            overlapping_containers.add(ck)
    if len(overlapping_containers) == 0:
        return

    var reported_ops = Set[CfgOpId]()
    for bi in range(len(cfg.blocks)):
        if not cfg.blocks[bi].is_reachable:
            continue
        ref bops = cfg.blocks[bi].ops
        for oi in range(len(bops)):
            var op_id = bops[oi]
            if op_id in reported_ops:
                continue
            var op = cfg.ops[Int(op_id.raw)].copy()
            if op.kind != CfgOpKind.call:
                continue
            if op.expr_id.is_valid() and cfg.file_id.is_valid():
                if (
                    p3_expr_key(cfg.file_id, op.expr_id)
                    in phase3.poisoned_exprs
                ):
                    continue
            var derived_bases = Set[OriginId]()
            if op.origin_id.is_valid():
                _collect_interior_base_containers(
                    origins, op.origin_id, derived_bases
                )
            if op.type_id.is_valid():
                var embs = collect_embedded_origins(op.type_id, dm, origins)
                for ei in range(len(embs)):
                    _collect_interior_base_containers(
                        origins, embs[ei], derived_bases
                    )
            if len(derived_bases) == 0:
                continue
            # Ensure call actually derives from one of `overlapping_containers` (not merely reading captured interior ref)
            var hits_overlap = False
            for db in derived_bases:
                if db in overlapping_containers:
                    hits_overlap = True
                    break
            if not hits_overlap:
                continue
            # Exclude calls whose input ALREADY IS the captured interior ref (e.g. `Pointer(to=r)`)
            var input_is_captured_int = False
            if op.expr_id.is_valid() and cfg.file_id.is_valid():
                if case .some(ci) = phase3.typed_info.call_info.find(
                    p3_expr_key(cfg.file_id, op.expr_id)
                ):
                    if ci.receiver_expr.is_valid():
                        var rr = resolve_place(
                            cfg, ci.receiver_expr, dm, origins, phase3
                        )
                        if rr.origin.is_valid():
                            if (
                                canonical_origin_key(origins, rr.origin)
                                in captured_interior_keys
                            ):
                                input_is_captured_int = True
                    for ai in range(len(ci.args)):
                        if ci.args[ai].expr.is_valid():
                            var ar = resolve_place(
                                cfg, ci.args[ai].expr, dm, origins, phase3
                            )
                            if ar.origin.is_valid():
                                if (
                                    canonical_origin_key(origins, ar.origin)
                                    in captured_interior_keys
                                ):
                                    input_is_captured_int = True
            if input_is_captured_int:
                continue
            reported_ops.add(op_id)
            _ = diag.emit(
                "E-CLOSURE-INTERIOR-ALIAS",
                op.span,
                (
                    "cannot derive an interior origin from a captured container"
                    " while an interior reference to the container is also"
                    " captured"
                ),
            )
            res.closure_alias_diags += 1


def analyze_closure_origin_promotion_and_aliasing(
    cfgs: List[SemanticCFG],
    dm: DeclMaterializer,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
) -> ClosurePromotionResult:
    """Runs bounded fixpoint closure origin outlining/promotion (`mut -> imm`,
    transitive nested closure captures, mutable embedded view origins) followed
    by single-pass `E-CLOSURE-INTERIOR-ALIAS` checking (`07` §4.4 #3).
    """
    var res = ClosurePromotionResult()
    # Index outer local `var_decl`/`rebind` RHS expressions so closures capturing
    # wrapper structs (`var w = Wrapper(c1); def c2() {imm w}: w.run()`) can also
    # propagate promoted origins of closures stored inside `h`.
    var wrapper_decl_rhs = Dict[DeclId, Tuple[Int, ExprId]]()
    var alias_wrap_candidates = List[DeclId]()
    var seen_alias_wrap = Set[DeclId]()
    for i in range(len(cfgs)):
        ref cfg = cfgs[i]
        if cfg.is_skipped or len(cfg.blocks) == 0:
            continue
        for oi in range(len(cfg.ops)):
            if (
                (
                    cfg.ops[oi].kind == CfgOpKind.var_decl
                    or cfg.ops[oi].kind == CfgOpKind.rebind
                )
                and cfg.ops[oi].target_decl.is_valid()
                and cfg.ops[oi].rhs_expr.is_valid()
            ):
                var tdecl = cfg.ops[oi].target_decl
                var wrhs = cfg.ops[oi].rhs_expr
                wrapper_decl_rhs[tdecl] = (i, wrhs)
                var w_tid = cfg.ops[oi].type_id
                if (
                    not w_tid.is_valid()
                    and cfg.file_id.is_valid()
                    and dm.files.has_file(cfg.file_id)
                ):
                    var wu = dm.files.asts[Int(cfg.ast_idx)].unwrap_parens(wrhs)
                    if wu.is_valid():
                        if case .some(wcv) = (
                            phase3.typed_info.expr_cvalues.find(
                                p3_expr_key(cfg.file_id, wu)
                            )
                        ):
                            w_tid = wcv.type_id
                if tdecl not in seen_alias_wrap and (
                    not w_tid.is_valid()
                    or is_fn_like_type_m5(w_tid, dm)
                    or type_contains_nonthin_fn_type(w_tid, dm)
                ):
                    seen_alias_wrap.add(tdecl)
                    alias_wrap_candidates.append(tdecl)

    # 1. Bounded fixpoint for closure promotion (converges order-independently
    #    for nested/sibling closures `c1 -> c2 -> c3` and cross-CFG closure/wrapper
    #    aliases `var f = c1` / `var w = Wrapper(c1)`).
    for _ in range(8):
        var any_changed = False
        for i in range(len(cfgs)):
            ref cfg = cfgs[i]
            if cfg.is_skipped or len(cfg.blocks) == 0:
                continue
            if (
                cfg.is_lambda
                and cfg.file_id.is_valid()
                and cfg.lambda_expr.is_valid()
            ):
                if case .some(llist) = phase3.typed_info.lambda_captures.find(
                    p3_expr_key(cfg.file_id, cfg.lambda_expr)
                ):
                    if _compute_single_closure_promotion(
                        cfg,
                        llist,
                        cfgs,
                        wrapper_decl_rhs,
                        dm,
                        scratch.origins,
                        phase3,
                        res,
                    ):
                        any_changed = True
            elif dm.arenas.decls.is_valid_id(cfg.fn_decl):
                var fe = dm.arenas.decls.get_entry(cfg.fn_decl).copy()
                if (
                    fe.source_kind != DeclOriginSource.mojo_source
                    or fe.is_erroneous
                    or cfg.fn_decl in phase3.typed_info.poisoned_decls
                ):
                    continue
                if case .some(clist) = phase3.typed_info.closure_captures.find(
                    cfg.fn_decl
                ):
                    if _compute_single_closure_promotion(
                        cfg,
                        clist,
                        cfgs,
                        wrapper_decl_rhs,
                        dm,
                        scratch.origins,
                        phase3,
                        res,
                    ):
                        any_changed = True
        for awi in range(len(alias_wrap_candidates)):
            var aw_decl = alias_wrap_candidates[awi]
            if (
                not dm.arenas.decls.is_valid_id(aw_decl)
                or aw_decl in phase3.typed_info.closure_captures
                or dm.arenas.decls.get_entry(aw_decl).kind == DeclKind.fn_decl
            ):
                continue
            if case .some(aw_ref) = wrapper_decl_rhs.find(aw_decl):
                var w_idx = aw_ref[0]
                var w_rhs = aw_ref[1]
                if w_idx < 0 or w_idx >= len(cfgs):
                    continue
                var cls_res = resolve_expr_closure_capture_origins(
                    cfgs[w_idx],
                    w_rhs,
                    dm,
                    scratch.origins,
                    phase3,
                    res.promoted_fn_captures,
                    res.promoted_lambda_captures,
                )
                var aw_oids = cls_res[1].copy() if cls_res[0] else (
                    resolve_expr_wrapper_closure_capture_origins(
                        cfgs[w_idx],
                        w_rhs,
                        dm,
                        scratch.origins,
                        phase3,
                        res.promoted_fn_captures,
                        res.promoted_lambda_captures,
                    )
                )
                if len(aw_oids) == 0:
                    continue
                var aw_elems = List[OriginSetElem]()
                var aw_idx_by_key = Dict[OriginId, Int]()
                for oi_a in range(len(aw_oids)):
                    var ao = aw_oids[oi_a]
                    if ao.is_valid() and Int(ao.raw) < Int(
                        scratch.origins.count()
                    ):
                        var ao_m = scratch.origins.mutability_of(ao)
                        _add_promoted_elem_dedup(
                            scratch.origins, aw_elems, aw_idx_by_key, ao_m, ao
                        )
                if len(aw_elems) == 0:
                    continue
                if case .some(prev_aw) = res.promoted_fn_captures.find(aw_decl):
                    if _origin_set_elems_equal(
                        scratch.origins, prev_aw, aw_elems
                    ):
                        continue
                res.promoted_fn_captures[
                    aw_decl
                ] = scratch.origins.intern_origin_set_elems(aw_elems)
                any_changed = True
        if not any_changed:
            break

    # 2. Single pass for `E-CLOSURE-INTERIOR-ALIAS` (zero duplicate diagnostics)
    for i in range(len(cfgs)):
        ref cfg = cfgs[i]
        if cfg.is_skipped or len(cfg.blocks) == 0:
            continue
        if (
            cfg.is_lambda
            and cfg.file_id.is_valid()
            and cfg.lambda_expr.is_valid()
        ):
            if case .some(llist) = phase3.typed_info.lambda_captures.find(
                p3_expr_key(cfg.file_id, cfg.lambda_expr)
            ):
                _check_single_closure_interior_aliasing(
                    cfg, llist, dm, scratch.origins, diag, phase3, res
                )
        elif dm.arenas.decls.is_valid_id(cfg.fn_decl):
            var fe = dm.arenas.decls.get_entry(cfg.fn_decl).copy()
            if (
                fe.source_kind != DeclOriginSource.mojo_source
                or fe.is_erroneous
                or cfg.fn_decl in phase3.typed_info.poisoned_decls
            ):
                continue
            if case .some(clist) = phase3.typed_info.closure_captures.find(
                cfg.fn_decl
            ):
                _check_single_closure_interior_aliasing(
                    cfg, clist, dm, scratch.origins, diag, phase3, res
                )
    return res^


def check_cfg_interior_origins(
    cfg: SemanticCFG,
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[DeclId, SliceSpan](),
    promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
        UInt64, SliceSpan
    ](),
) -> InteriorCheckResult:
    """Runs `InteriorOriginTracker` on a single `SemanticCFG`."""
    var tracker = InteriorOriginTracker()
    return tracker.run_on_cfg(
        cfg,
        dm,
        sealed,
        scratch.origins,
        diag,
        phase3,
        promoted_fn_captures,
        promoted_lambda_captures,
    )


def check_cfgs_interior_origins(
    cfgs: List[SemanticCFG],
    dm: DeclMaterializer,
    sealed: Phase5SealedData,
    mut scratch: Phase5Scratch,
    mut diag: DiagnosticEngine,
    phase3: Phase3Summary,
    promoted_fn_captures: Dict[DeclId, SliceSpan] = Dict[DeclId, SliceSpan](),
    promoted_lambda_captures: Dict[UInt64, SliceSpan] = Dict[
        UInt64, SliceSpan
    ](),
    cancel: CancelToken = CancelToken.none(),
) -> List[InteriorCheckResult]:
    """Runs `InteriorOriginTracker` across all lowered `SemanticCFG`s, returning
    per-CFG `InteriorCheckResult`s (including `extra_origin_uses` for M5c ASAP destruction).
    """
    var results = List[InteriorCheckResult](capacity=len(cfgs))
    for i in range(len(cfgs)):
        if cancel.is_cancelled():
            break
        results.append(
            check_cfg_interior_origins(
                cfgs[i],
                dm,
                sealed,
                scratch,
                diag,
                phase3,
                promoted_fn_captures,
                promoted_lambda_captures,
            )
        )
    return results^
