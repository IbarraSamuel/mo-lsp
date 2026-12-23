"""Layer 2 WhereAssumptionSet, transactional rollback, SpecToken buffers, and R25-1/R25-2 SCC memoization."""

from std.collections import Dict, ImmSpan, List, Optional, Set
from std.hash import Hashable, Hasher, hash
from std.memory import bitcast
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclEntry, DeclOriginSource, DeclResolvedness
from mo_check.ir.ids import (
    ConstraintId,
    DeclId,
    DiagId,
    FileSpan,
    OriginId,
    ParamExprId,
    SliceSpan,
    TraitRefId,
    TriBool,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.ir.origins import OriginArena, OriginMutability, OriginNode
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    _SopTerm,
    _checked_add,
    _checked_ceildiv,
    _checked_floordiv,
    _checked_mod,
    _checked_mul,
    _checked_neg,
    _checked_rem_s,
    _checked_sub,
)
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.transform import type_contains_error_cached
from mo_check.ir.types import TypeArena, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer
from .target_env import DefinesTable


@fieldwise_init
struct ModConstraint(Equatable, Hashable, TrivialRegisterPassable):
    """Normalized modular congruence `expr % divisor == rem` with 0 <= rem < divisor.
    """

    var divisor: Int64
    var rem: Int64


def _norm_mod(val: Int64, divisor: Int64) -> Int64:
    """Overflow-safe canonical remainder in [0, divisor) for divisor > 0."""
    var r = val % divisor
    if r < 0:
        r += divisor
    return r


def _gcd_i64(a: Int64, b: Int64) -> Int64:
    """Overflow-safe Euclidean GCD across the full `Int64` domain."""
    var ua = UInt64(a) if a >= 0 else UInt64(-(a + 1)) + 1
    var ub = UInt64(b) if b >= 0 else UInt64(-(b + 1)) + 1
    while ub != 0:
        var t = ua % ub
        ua = ub
        ub = t
    if ua > UInt64(Int64.max):
        return Int64.max
    return Int64(ua)


def _extended_gcd(a: Int64, b: Int64) -> Tuple[Int64, Int64, Int64]:
    """Returns (g, x, y) such that a * x + b * y == g for a > 0, b >= 0."""
    var old_r = a
    var r = b
    var old_s: Int64 = 1
    var s: Int64 = 0
    var old_t: Int64 = 0
    var t: Int64 = 1
    while r != 0:
        var q = old_r // r
        var next_r = old_r - q * r
        old_r = r
        r = next_r
        var next_s = old_s - q * s
        old_s = s
        s = next_s
        var next_t = old_t - q * t
        old_t = t
        t = next_t
    return (old_r, old_s, old_t)


def _mul_mod_i64(var a: Int64, var b: Int64, m: Int64) -> Int64:
    """Overflow-safe (a * b) % m for m > 0 using binary Russian peasant method.
    """
    a = _norm_mod(a, m)
    b = _norm_mod(b, m)
    var res: Int64 = 0
    while b > 0:
        if (b & 1) != 0:
            if res >= m - a:
                res = res - (m - a)
            else:
                res += a
        b >>= 1
        if b > 0:
            if a >= m - a:
                a = a - (m - a)
            else:
                a += a
    return res


@fieldwise_init
struct IntConstraintFact(Copyable, Deinitable, Equatable):
    """Order-independent normalized integer interval & multi-divisor CRT fact.
    """

    var expr: ParamExprId
    var has_lower: Bool
    var lower_inclusive: Int64
    var has_upper: Bool
    var upper_inclusive: Int64
    var excluded_vals: List[Int64]
    var mod_constraints: List[ModConstraint]
    var excluded_mods: List[ModConstraint]
    var contradictory: Bool

    @staticmethod
    def unconstrained(expr: ParamExprId) -> Self:
        return Self(
            expr=expr,
            has_lower=False,
            lower_inclusive=Int64.min,
            has_upper=False,
            upper_inclusive=Int64.max,
            excluded_vals=List[Int64](),
            mod_constraints=List[ModConstraint](),
            excluded_mods=List[ModConstraint](),
            contradictory=False,
        )

    def is_contradictory(self) -> Bool:
        if self.contradictory:
            return True
        if (
            self.has_lower
            and self.has_upper
            and self.lower_inclusive > self.upper_inclusive
        ):
            return True
        return False

    def normalize_bounds(mut self):
        """Tightens lower/upper bounds across excluded_vals and modular congruences without Int64 wraparound.
        """
        var changed = True
        var iters = 0
        while changed and not self.is_contradictory() and iters < 1024:
            changed = False
            iters += 1
            if self.has_lower and self.lower_inclusive in self.excluded_vals:
                if self.lower_inclusive == Int64.max:
                    self.contradictory = True
                    return
                self.lower_inclusive += 1
                changed = True
            if self.has_upper and self.upper_inclusive in self.excluded_vals:
                if self.upper_inclusive == Int64.min:
                    self.contradictory = True
                    return
                self.upper_inclusive -= 1
                changed = True
            if not self.is_contradictory() and len(self.mod_constraints) > 0:
                for i in range(len(self.mod_constraints)):
                    var mc = self.mod_constraints[i]
                    if mc.divisor <= 0:
                        continue
                    if self.has_lower:
                        var rem_lo = _norm_mod(self.lower_inclusive, mc.divisor)
                        var delta = (mc.rem - rem_lo) if (
                            mc.rem >= rem_lo
                        ) else (mc.divisor - (rem_lo - mc.rem))
                        if delta > 0:
                            if self.lower_inclusive > Int64.max - delta:
                                self.contradictory = True
                                return
                            self.lower_inclusive += delta
                            changed = True
                    if self.has_upper:
                        var rem_hi = _norm_mod(self.upper_inclusive, mc.divisor)
                        var delta = (rem_hi - mc.rem) if (
                            rem_hi >= mc.rem
                        ) else (mc.divisor - (mc.rem - rem_hi))
                        if delta > 0:
                            if self.upper_inclusive < Int64.min + delta:
                                self.contradictory = True
                                return
                            self.upper_inclusive -= delta
                            changed = True
        if (
            self.has_lower
            and self.has_upper
            and self.lower_inclusive == self.upper_inclusive
        ):
            for i in range(len(self.mod_constraints)):
                var mc = self.mod_constraints[i]
                if _norm_mod(self.lower_inclusive, mc.divisor) != mc.rem:
                    self.contradictory = True
                    return
            for i in range(len(self.excluded_mods)):
                var em = self.excluded_mods[i]
                if _norm_mod(self.lower_inclusive, em.divisor) == em.rem:
                    self.contradictory = True
                    return

    def tighten_ge(mut self, bound: Int64):
        if not self.has_lower or bound > self.lower_inclusive:
            self.has_lower = True
            self.lower_inclusive = bound
        self.normalize_bounds()

    def tighten_gt(mut self, bound: Int64):
        if bound == Int64.max:
            self.contradictory = True
            return
        self.tighten_ge(bound + 1)

    def tighten_le(mut self, bound: Int64):
        if not self.has_upper or bound < self.upper_inclusive:
            self.has_upper = True
            self.upper_inclusive = bound
        self.normalize_bounds()

    def tighten_lt(mut self, bound: Int64):
        if bound == Int64.min:
            self.contradictory = True
            return
        self.tighten_le(bound - 1)

    def tighten_eq(mut self, val: Int64):
        self.tighten_ge(val)
        self.tighten_le(val)

    def tighten_ne(mut self, val: Int64):
        if val not in self.excluded_vals:
            self.excluded_vals.append(val)
        self.normalize_bounds()

    def add_mod_eq(mut self, divisor: Int64, rem: Int64) -> Bool:
        """Adds `expr % divisor == rem`, combining via CRT or flagging contradiction.
        """
        if divisor <= 0:
            return False
        var norm_r = _norm_mod(rem, divisor)
        var merged = ModConstraint(divisor, norm_r)
        var kept = List[ModConstraint]()

        for i in range(len(self.mod_constraints)):
            var cur = self.mod_constraints[i]
            var g = _gcd_i64(merged.divisor, cur.divisor)
            if _norm_mod(merged.rem, g) != _norm_mod(cur.rem, g):
                self.contradictory = True
                return True
            var step = cur.divisor // g
            var merged_div_g = merged.divisor // g
            if merged_div_g <= Int64.max // cur.divisor:
                var lcm = merged_div_g * cur.divisor
                var eg = _extended_gcd(merged.divisor, cur.divisor)
                var x = eg[1]
                var diff_div_g = (cur.rem - merged.rem) // g
                var k = _mul_mod_i64(x, diff_div_g, step)
                merged = ModConstraint(
                    lcm, _norm_mod(merged.rem + merged.divisor * k, lcm)
                )
            else:
                kept.append(cur)

        kept.append(merged)
        self.mod_constraints = kept^
        for i in range(len(self.excluded_mods)):
            var em = self.excluded_mods[i]
            for j in range(len(self.mod_constraints)):
                var mc = self.mod_constraints[j]
                if (
                    mc.divisor % em.divisor == 0
                    and _norm_mod(mc.rem, em.divisor) == em.rem
                ):
                    self.contradictory = True
                    return True
        self.normalize_bounds()
        return True

    def add_mod_ne(mut self, divisor: Int64, rem: Int64) -> Bool:
        """Adds `expr % divisor != rem`; for d == 2 reduces to complementary congruence.
        """
        if divisor <= 0:
            return False
        var norm_r = _norm_mod(rem, divisor)
        if divisor == 2:
            return self.add_mod_eq(2, 1 - norm_r)
        var em = ModConstraint(divisor, norm_r)
        if em not in self.excluded_mods:
            self.excluded_mods.append(em)
        for i in range(len(self.mod_constraints)):
            var mc = self.mod_constraints[i]
            if (
                mc.divisor % divisor == 0
                and _norm_mod(mc.rem, divisor) == norm_r
            ):
                self.contradictory = True
                return True
        self.normalize_bounds()
        return True

    def merge_from(mut self, other: Self):
        if other.contradictory:
            self.contradictory = True
            return
        if other.has_lower:
            self.tighten_ge(other.lower_inclusive)
        if other.has_upper:
            self.tighten_le(other.upper_inclusive)
        for i in range(len(other.excluded_vals)):
            self.tighten_ne(other.excluded_vals[i])
        for i in range(len(other.mod_constraints)):
            var mc = other.mod_constraints[i]
            _ = self.add_mod_eq(mc.divisor, mc.rem)
        for i in range(len(other.excluded_mods)):
            var em = other.excluded_mods[i]
            _ = self.add_mod_ne(em.divisor, em.rem)

    def proves_gt(self, rhs: Int64) -> TriBool:
        if self.is_contradictory():
            return TriBool.unknown
        if self.has_lower and self.lower_inclusive > rhs:
            return TriBool.yes
        if self.has_upper and self.upper_inclusive <= rhs:
            return TriBool.no
        return TriBool.unknown

    def proves_ge(self, rhs: Int64) -> TriBool:
        if self.is_contradictory():
            return TriBool.unknown
        if self.has_lower and self.lower_inclusive >= rhs:
            return TriBool.yes
        if self.has_upper and self.upper_inclusive < rhs:
            return TriBool.no
        return TriBool.unknown

    def proves_le(self, rhs: Int64) -> TriBool:
        if self.is_contradictory():
            return TriBool.unknown
        if self.has_upper and self.upper_inclusive <= rhs:
            return TriBool.yes
        if self.has_lower and self.lower_inclusive > rhs:
            return TriBool.no
        return TriBool.unknown

    def proves_lt(self, rhs: Int64) -> TriBool:
        if self.is_contradictory():
            return TriBool.unknown
        if self.has_upper and self.upper_inclusive < rhs:
            return TriBool.yes
        if self.has_lower and self.lower_inclusive >= rhs:
            return TriBool.no
        return TriBool.unknown

    def proves_eq(self, rhs: Int64) -> TriBool:
        if self.is_contradictory():
            return TriBool.unknown
        if (
            self.has_lower
            and self.has_upper
            and self.lower_inclusive == rhs
            and self.upper_inclusive == rhs
        ):
            return TriBool.yes
        if (
            (self.has_lower and rhs < self.lower_inclusive)
            or (self.has_upper and rhs > self.upper_inclusive)
            or (rhs in self.excluded_vals)
        ):
            return TriBool.no
        for i in range(len(self.mod_constraints)):
            var mc = self.mod_constraints[i]
            if _norm_mod(rhs, mc.divisor) != mc.rem:
                return TriBool.no
        for i in range(len(self.excluded_mods)):
            var em = self.excluded_mods[i]
            if _norm_mod(rhs, em.divisor) == em.rem:
                return TriBool.no
        return TriBool.unknown

    def proves_ne(self, rhs: Int64) -> TriBool:
        return self.proves_eq(rhs).logical_not()

    def proves_mod_eq(self, divisor: Int64, rem: Int64) -> TriBool:
        if divisor <= 0 or self.is_contradictory():
            return TriBool.unknown
        if rem < 0 or rem >= divisor:
            return TriBool.no
        var norm_rem = rem
        if (
            self.has_lower
            and self.has_upper
            and self.lower_inclusive == self.upper_inclusive
        ):
            return (
                TriBool.yes if _norm_mod(self.lower_inclusive, divisor)
                == norm_rem else TriBool.no
            )
        for i in range(len(self.mod_constraints)):
            var mc = self.mod_constraints[i]
            if (mc.divisor % divisor) == 0:
                if _norm_mod(mc.rem, divisor) == norm_rem:
                    return TriBool.yes
                return TriBool.no
            var g = _gcd_i64(mc.divisor, divisor)
            if g > 1 and _norm_mod(mc.rem, g) != _norm_mod(norm_rem, g):
                return TriBool.no
        for i in range(len(self.excluded_mods)):
            var em = self.excluded_mods[i]
            if (divisor % em.divisor) == 0 and _norm_mod(
                norm_rem, em.divisor
            ) == em.rem:
                return TriBool.no
        return TriBool.unknown

    def try_get_constant(self) -> Optional[Int64]:
        if self.is_contradictory():
            return None
        if (
            self.has_lower
            and self.has_upper
            and self.lower_inclusive == self.upper_inclusive
        ):
            return self.lower_inclusive
        return None


enum IntCmpOp(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case eq
    case ne
    case lt
    case le
    case gt
    case ge


union ConstraintExpr(Equatable, Hashable, ImplicitlyCopyable):
    """Concrete proposition AST stored in ConstraintArena / WhereAssumptionSet.
    """

    case bool_const(Bool)
    case identical(ParamExprId, ParamExprId)
    case trait_conformance(ParamExprId, TraitRefId)
    case int_cmp(IntCmpOp, ParamExprId, Int64)
    case int_mod_eq(ParamExprId, Int64, Int64)
    case conj(ConstraintId, ConstraintId)
    case disj(ConstraintId, ConstraintId)
    case neg(ConstraintId)


@fieldwise_init
struct EqUndoEntry(Copyable, Deinitable):
    var key: ParamExprId
    var prev_val: Optional[ParamExprId]


@fieldwise_init
struct TraitUndoEntry(Copyable, Deinitable):
    var key: ParamExprId
    var prev_list: Optional[List[TraitRefId]]


@fieldwise_init
struct IntUndoEntry(Copyable, Deinitable):
    var key: ParamExprId
    var prev_fact: Optional[IntConstraintFact]


@fieldwise_init
struct BoolConstraintUndoEntry(Copyable, Deinitable):
    """Undo log entry restoring `bool_constraints` on transactional pop."""

    var key: ParamExprId
    var prev_cid: Optional[ConstraintId]


@fieldwise_init
struct EqPoisonUndoEntry(Copyable, Deinitable):
    """Undo log entry restoring `poisoned_eq_roots` on transactional pop."""

    var key: ParamExprId
    var prev_diag: Optional[DiagId]


@fieldwise_init
struct EqConstUndoEntry(Copyable, Deinitable):
    """Undo log entry restoring `eq_root_const_witness` on transactional pop."""

    var key: ParamExprId
    var prev_val: Optional[PValue]


struct EqPoisonCache(Movable):
    """Cached derived poison closure for active `poisoned_eq_roots` (invalidated by `eq_poison_version`).
    """

    var synced_version: UInt64
    var is_valid: Bool
    var has_any: Bool
    var poisoned_roots: Set[ParamExprId]
    var poisoned_decls: Set[DeclId]
    var poisoned_index_refs: Set[UInt32]
    var poisoned_type_ids: Set[TypeId]
    var poisoned_origin_ids: Set[OriginId]

    def __init__(out self):
        self.synced_version = 0
        self.is_valid = False
        self.has_any = False
        self.poisoned_roots = Set[ParamExprId]()
        self.poisoned_decls = Set[DeclId]()
        self.poisoned_index_refs = Set[UInt32]()
        self.poisoned_type_ids = Set[TypeId]()
        self.poisoned_origin_ids = Set[OriginId]()

    def invalidate(mut self):
        self.is_valid = False
        self.has_any = False

    def clear(mut self):
        self.is_valid = False
        self.has_any = False
        self.poisoned_roots.clear()
        self.poisoned_decls.clear()
        self.poisoned_index_refs.clear()
        self.poisoned_type_ids.clear()
        self.poisoned_origin_ids.clear()

    def refresh_has_any(mut self):
        self.has_any = (
            len(self.poisoned_roots) > 0
            or len(self.poisoned_decls) > 0
            or len(self.poisoned_index_refs) > 0
            or len(self.poisoned_type_ids) > 0
            or len(self.poisoned_origin_ids) > 0
        )


def _extract_eq_direct_error(
    expr_store: ParamExprStore, eid: ParamExprId
) -> Optional[DiagId]:
    var cur = eid
    var steps = 0
    while steps < 8 and cur.is_valid() and Int(cur.raw) < len(expr_store.nodes):
        if case .value(pv) = expr_store.nodes[Int(cur.raw)]:
            match pv:
                case .symbolic_param_expr(sub):
                    cur = sub
                    steps += 1
                    continue
                case .error_pval(did):
                    return did
                case _:
                    return None
        break
    return None


def _extract_eq_const_witness(
    expr_store: ParamExprStore, eid: ParamExprId
) -> Optional[PValue]:
    var cur = eid
    var steps = 0
    while steps < 8 and cur.is_valid() and Int(cur.raw) < len(expr_store.nodes):
        if case .value(pv) = expr_store.nodes[Int(cur.raw)]:
            match pv:
                case .symbolic_param_expr(sub):
                    cur = sub
                    steps += 1
                    continue
                case (
                    .int_val(_, _)
                    | .bool_val(_)
                    | .string_val(_)
                    | .dtype_val(_)
                    | .float_val(_, _)
                    | .none_val()
                    | .ellipsis_val()
                ):
                    return pv
                case _:
                    return None
        break
    return None


def _const_witnesses_contradict(a: PValue, b: PValue) -> Bool:
    match (a, b):
        case (.int_val(ia, _), .int_val(ib, _)):
            return ia != ib
        case (.bool_val(ba), .bool_val(bb)):
            return ba != bb
        case (.string_val(sa), .string_val(sb)):
            return sa != sb
        case (.dtype_val(da), .dtype_val(db)):
            return da != db
        case (.float_val(fa, _), .float_val(fb, _)):
            var da = bitcast[.float64](fa)
            var db = bitcast[.float64](fb)
            return not (da == db)
        case (.int_val(ia, _), .bool_val(bb)):
            return (ia != 0) != bb
        case (.bool_val(ba), .int_val(ib, _)):
            return ba != (ib != 0)
        case _:
            return False


@fieldwise_init
struct AssumptionFrameMarker(Equatable, Hashable, TrivialRegisterPassable):
    var raw_len: Int
    var neg_raw_len: Int
    var neg_eq_len: Int
    var origin_eq_len: Int
    var eq_undo_len: Int
    var eq_poison_undo_len: Int
    var eq_const_undo_len: Int
    var eq_edges_len: Int
    var eq_arena_scanned_len: Int
    var trait_undo_len: Int
    var neg_trait_undo_len: Int
    var int_undo_len: Int
    var bool_undo_len: Int


@fieldwise_init
struct AssumptionGuard(Equatable, Hashable, TrivialRegisterPassable):
    """Scoped marker token for transactional WhereAssumptionSet push/pop."""

    var marker_idx: Int


def _resolve_canonical_type(arena: TypeArena, tid: TypeId) -> TypeId:
    var curr = tid
    var steps = 0
    var max_steps = len(arena._nodes)
    while steps < max_steps:
        if not curr.is_valid() or Int(curr.raw) >= len(arena._nodes):
            return curr
        var canon = arena._nodes[Int(curr.raw)].canonical_id
        if not canon.is_valid() or canon == curr:
            return curr
        curr = canon
        steps += 1
    return curr


def _type_is_symbolic_memo(
    arena: TypeArena,
    expr_store: ParamExprStore,
    has_origin_arena: Bool,
    origin_arena: OriginArena,
    start_tid: TypeId,
    mut type_memo: Dict[TypeId, Bool],
    mut expr_memo: Dict[ParamExprId, Bool],
) -> Bool:
    if not start_tid.is_valid() or Int(start_tid.raw) >= len(arena._nodes):
        return False
    if case .some(cached) = type_memo.find(start_tid):
        return cached
    var dfs_stack = List[Tuple[Bool, Bool, UInt32]]()
    var active_types = Set[TypeId]()
    var active_exprs = Set[ParamExprId]()
    dfs_stack.append((True, False, start_tid.raw))

    while len(dfs_stack) > 0:
        var item = dfs_stack.pop()
        var is_type = item[0]
        var is_exit = item[1]
        var raw_id = item[2]
        if is_exit:
            if is_type:
                var tid = TypeId(raw_id)
                active_types.discard(tid)
                if tid not in type_memo:
                    type_memo[tid] = False
            else:
                var eid = ParamExprId(raw_id)
                active_exprs.discard(eid)
                if eid not in expr_memo:
                    expr_memo[eid] = False
            continue
        if is_type:
            var tid = TypeId(raw_id)
            if not tid.is_valid() or Int(tid.raw) >= len(arena._nodes):
                continue
            if tid in type_memo or tid in active_types:
                continue
            active_types.add(tid)
            dfs_stack.append((True, True, tid.raw))
            match arena._nodes[Int(tid.raw)].kind:
                case .param_index_type(_, _) | .param_decl_type(
                    _
                ) | .type_projection(_, _, _):
                    type_memo[tid] = True
                    return True
                case .struct_type(_, pspan) | .fn_literal(_, pspan):
                    var pview = arena.param_slice_view(pspan)
                    for i in range(len(pview)):
                        dfs_stack.append((False, False, pview[i].raw))
                case .tuple_type(tspan):
                    var tview = arena.type_slice_view(tspan)
                    for i in range(len(tview)):
                        dfs_stack.append((True, False, tview[i].raw))
                case .some_trait(inner) | .meta_type(inner) | .param_list_type(
                    inner
                ) | .pointer_type(inner, _, _):
                    dfs_stack.append((True, False, inner.raw))
                case .ref_type(inner, oid, _):
                    dfs_stack.append((True, False, inner.raw))
                    if has_origin_arena and oid.is_valid():
                        if case .parametric(pe) = origin_arena.mutability_of(
                            oid
                        ):
                            dfs_stack.append((False, False, pe.raw))
                case .simd_type(dt_e, sz_e):
                    dfs_stack.append((False, False, dt_e.raw))
                    dfs_stack.append((False, False, sz_e.raw))
                case .fn_type(pspan, aspan, ret_tid, _):
                    dfs_stack.append((True, False, ret_tid.raw))
                    var pview = arena.fn_param_slice_view(pspan)
                    for i in range(len(pview)):
                        dfs_stack.append((True, False, pview[i].type_id.raw))
                    var aview = arena.fn_param_slice_view(aspan)
                    for i in range(len(aview)):
                        dfs_stack.append((True, False, aview[i].type_id.raw))
                case _:
                    pass
        else:
            var eid = ParamExprId(raw_id)
            if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
                continue
            if eid in expr_memo or eid in active_exprs:
                continue
            active_exprs.add(eid)
            dfs_stack.append((False, True, eid.raw))
            match expr_store.nodes[Int(eid.raw)]:
                case .param_index_ref(_, _, _) | .param_decl_ref(
                    _, _
                ) | .quote_node(_) | .param_op(_, _, _) | .apply(
                    _, _, _
                ) | .param_identical(
                    _
                ) | .type_conforms_to_trait(
                    _, _
                ) | .origin_eq(
                    _, _
                ) | .struct_extract(
                    _, _, _
                ) | .struct_extract_named(
                    _, _, _
                ):
                    expr_memo[eid] = True
                    return True
                case .value(pv):
                    if case .type_val(inner_t) = pv:
                        dfs_stack.append((True, False, inner_t.raw))
                    elif case .symbolic_param_expr(sub_e) = pv:
                        dfs_stack.append((False, False, sub_e.raw))
                case _:
                    pass
    return type_memo.find(start_tid).or_else(False)


struct WhereAssumptionSet(Movable):
    """Unified scope assumption store supporting PropositionFold, MOCO-4308,
    MOCO-4355 (ParamIdentical union-find), MOCO-4525 (short-circuit scopes),
    MOCO-4110 (POC::Cond), normalized integer/CRT facts, and transactional rollback.
    """

    var raw_facts: List[ParamExprId]
    var negated_raw_facts: List[ParamExprId]
    var negated_eq_pairs: List[Tuple[ParamExprId, ParamExprId]]
    var eq_parent: Dict[ParamExprId, ParamExprId]
    var trait_bounds: Dict[ParamExprId, List[TraitRefId]]
    var negated_trait_bounds: Dict[ParamExprId, List[TraitRefId]]
    var declared_traits: Dict[ParamExprId, List[TraitRefId]]
    var declared_negated_traits: Dict[ParamExprId, List[TraitRefId]]
    var trait_ancestors: Dict[TraitRefId, List[TraitRefId]]
    var int_facts: Dict[ParamExprId, IntConstraintFact]
    var constraint_specs: Dict[ConstraintId, ConstraintExpr]
    var bool_constraints: Dict[ParamExprId, ConstraintId]
    var slot_expr_bindings: Dict[ParamExprId, UInt32]
    var fixed_values: Dict[ParamExprId, PValue]
    var assumed_origin_eqs: List[Tuple[OriginId, OriginId]]
    var symbolic_type_ids: Set[TypeId]
    var canonical_type_ids: Dict[TypeId, TypeId]
    var error_type_ids: Set[TypeId]
    var error_expr_ids: Set[ParamExprId]
    var error_expr_diags: Dict[ParamExprId, DiagId]
    var poisoned_eq_roots: Dict[ParamExprId, DiagId]
    var eq_root_const_witness: Dict[ParamExprId, PValue]
    var eq_edges: List[Tuple[ParamExprId, ParamExprId]]
    var eq_arena_scanned_len: Int
    var eq_poison_version: UInt64
    var _eq_poison_cache: EqPoisonCache
    var synced_type_count: UInt32
    var synced_expr_count: UInt32
    var eq_undo: List[EqUndoEntry]
    var eq_poison_undo: List[EqPoisonUndoEntry]
    var eq_const_undo: List[EqConstUndoEntry]
    var trait_undo: List[TraitUndoEntry]
    var neg_trait_undo: List[TraitUndoEntry]
    var int_undo: List[IntUndoEntry]
    var bool_undo: List[BoolConstraintUndoEntry]
    var frame_markers: List[AssumptionFrameMarker]
    var mutation_version: UInt64

    def __init__(out self):
        self.raw_facts = List[ParamExprId]()
        self.negated_raw_facts = List[ParamExprId]()
        self.negated_eq_pairs = List[Tuple[ParamExprId, ParamExprId]]()
        self.eq_parent = Dict[ParamExprId, ParamExprId]()
        self.trait_bounds = Dict[ParamExprId, List[TraitRefId]]()
        self.negated_trait_bounds = Dict[ParamExprId, List[TraitRefId]]()
        self.declared_traits = Dict[ParamExprId, List[TraitRefId]]()
        self.declared_negated_traits = Dict[ParamExprId, List[TraitRefId]]()
        self.trait_ancestors = Dict[TraitRefId, List[TraitRefId]]()
        self.int_facts = Dict[ParamExprId, IntConstraintFact]()
        self.constraint_specs = Dict[ConstraintId, ConstraintExpr]()
        self.bool_constraints = Dict[ParamExprId, ConstraintId]()
        self.slot_expr_bindings = Dict[ParamExprId, UInt32]()
        self.fixed_values = Dict[ParamExprId, PValue]()
        self.assumed_origin_eqs = List[Tuple[OriginId, OriginId]]()
        self.symbolic_type_ids = Set[TypeId]()
        self.canonical_type_ids = Dict[TypeId, TypeId]()
        self.error_type_ids = Set[TypeId]()
        self.error_expr_ids = Set[ParamExprId]()
        self.error_expr_diags = Dict[ParamExprId, DiagId]()
        self.poisoned_eq_roots = Dict[ParamExprId, DiagId]()
        self.eq_root_const_witness = Dict[ParamExprId, PValue]()
        self.eq_edges = List[Tuple[ParamExprId, ParamExprId]]()
        self.eq_arena_scanned_len = 0
        self.eq_poison_version = 0
        self._eq_poison_cache = EqPoisonCache()
        self.synced_type_count = 0
        self.synced_expr_count = 0
        self.eq_undo = List[EqUndoEntry]()
        self.eq_poison_undo = List[EqPoisonUndoEntry]()
        self.eq_const_undo = List[EqConstUndoEntry]()
        self.trait_undo = List[TraitUndoEntry]()
        self.neg_trait_undo = List[TraitUndoEntry]()
        self.int_undo = List[IntUndoEntry]()
        self.bool_undo = List[BoolConstraintUndoEntry]()
        self.frame_markers = List[AssumptionFrameMarker]()
        self.mutation_version = 0

    @staticmethod
    def empty() -> Self:
        """Degenerate empty-assumption mode used for rigid M4 unification."""
        return Self()

    def has_assumptions(self) -> Bool:
        """True whenever query-local scope/where assumptions are active (MOCO-4355).
        """
        return (
            len(self.eq_parent) > 0
            or len(self.poisoned_eq_roots) > 0
            or len(self.negated_eq_pairs) > 0
            or len(self.trait_bounds) > 0
            or len(self.negated_trait_bounds) > 0
            or len(self.declared_traits) > 0
            or len(self.declared_negated_traits) > 0
            or len(self.int_facts) > 0
            or len(self.raw_facts) > 0
            or len(self.negated_raw_facts) > 0
            or len(self.bool_constraints) > 0
            or len(self.fixed_values) > 0
            or len(self.slot_expr_bindings) > 0
            or len(self.assumed_origin_eqs) > 0
        )

    def sync_symbolic_types(
        mut self, arena: TypeArena, expr_store: ParamExprStore
    ):
        var empty_origins = OriginArena(0, 0)
        self._sync_symbolic_types_impl(False, empty_origins, arena, expr_store)

    def sync_symbolic_types(
        mut self,
        arena: TypeArena,
        expr_store: ParamExprStore,
        origin_arena: OriginArena,
    ):
        self._sync_symbolic_types_impl(True, origin_arena, arena, expr_store)

    def _sync_symbolic_types_impl(
        mut self,
        has_origin_arena: Bool,
        origin_arena: OriginArena,
        arena: TypeArena,
        expr_store: ParamExprStore,
    ):
        var type_memo = Dict[TypeId, Bool]()
        var expr_memo = Dict[ParamExprId, Bool]()
        var err_clean_types = Set[TypeId]()
        var err_clean_pes = Set[ParamExprId]()
        var empty_traits = TraitRefArena()
        var empty_constraints = ConstraintArena()
        var empty_origins = OriginArena()
        var t_start = (
            Int(self.synced_type_count) if Int(self.synced_type_count)
            <= len(arena._nodes) else 0
        )
        for i in range(t_start, len(arena._nodes)):
            var tid = TypeId(UInt32(i))
            var canon = _resolve_canonical_type(arena, tid)
            if canon != tid:
                self.canonical_type_ids[tid] = canon
            if _type_is_symbolic_memo(
                arena,
                expr_store,
                has_origin_arena,
                origin_arena,
                tid,
                type_memo,
                expr_memo,
            ):
                self.symbolic_type_ids.add(tid)
            var has_err = type_contains_error_cached(
                tid,
                arena,
                expr_store,
                origin_arena,
                empty_traits,
                empty_constraints,
                err_clean_types,
                err_clean_pes,
            ) if has_origin_arena else type_contains_error_cached(
                tid,
                arena,
                expr_store,
                empty_origins,
                empty_traits,
                empty_constraints,
                err_clean_types,
                err_clean_pes,
            )
            if has_err:
                self.error_type_ids.add(tid)
        var e_start = (
            Int(self.synced_expr_count) if Int(self.synced_expr_count)
            <= len(expr_store.nodes) else 0
        )
        for i in range(e_start, len(expr_store.nodes)):
            var eid = ParamExprId(UInt32(i))
            if case .value(pv) = expr_store.nodes[i]:
                if case .error_pval(did) = pv:
                    self.error_expr_ids.add(eid)
                    self.error_expr_diags[eid] = did
                elif case .type_val(tid) = pv:
                    if tid in self.error_type_ids:
                        self.error_expr_ids.add(eid)
                elif case .singleton_val(tid) = pv:
                    if tid in self.error_type_ids:
                        self.error_expr_ids.add(eid)
        self.synced_type_count = UInt32(len(arena._nodes))
        self.synced_expr_count = UInt32(len(expr_store.nodes))

    def push_assumption_scope(mut self) -> AssumptionGuard:
        self.mutation_version += 1
        var depth_id = len(self.frame_markers)
        self.frame_markers.append(
            AssumptionFrameMarker(
                raw_len=len(self.raw_facts),
                neg_raw_len=len(self.negated_raw_facts),
                neg_eq_len=len(self.negated_eq_pairs),
                origin_eq_len=len(self.assumed_origin_eqs),
                eq_undo_len=len(self.eq_undo),
                eq_poison_undo_len=len(self.eq_poison_undo),
                eq_const_undo_len=len(self.eq_const_undo),
                eq_edges_len=len(self.eq_edges),
                eq_arena_scanned_len=self.eq_arena_scanned_len,
                trait_undo_len=len(self.trait_undo),
                neg_trait_undo_len=len(self.neg_trait_undo),
                int_undo_len=len(self.int_undo),
                bool_undo_len=len(self.bool_undo),
            )
        )
        return AssumptionGuard(depth_id)

    def pop_assumption_scope(mut self, scope_guard: AssumptionGuard):
        self.pop_assumption_scope(scope_guard.marker_idx)

    def pop_assumption_scope(mut self, marker_idx: Int):
        if marker_idx < 0 or marker_idx >= len(self.frame_markers):
            return
        self.mutation_version += 1
        var m = self.frame_markers[marker_idx]
        var eq_changed = (
            len(self.eq_undo) > m.eq_undo_len
            or len(self.eq_poison_undo) > m.eq_poison_undo_len
            or len(self.eq_const_undo) > m.eq_const_undo_len
            or len(self.eq_edges) > m.eq_edges_len
        )
        while len(self.frame_markers) > marker_idx:
            _ = self.frame_markers.pop()

        while len(self.raw_facts) > m.raw_len:
            _ = self.raw_facts.pop()

        while len(self.negated_raw_facts) > m.neg_raw_len:
            _ = self.negated_raw_facts.pop()

        while len(self.negated_eq_pairs) > m.neg_eq_len:
            _ = self.negated_eq_pairs.pop()

        while len(self.eq_undo) > m.eq_undo_len:
            var entry = self.eq_undo.pop()
            if case .some(prev) = entry.prev_val:
                self.eq_parent[entry.key] = prev
            else:
                _ = self.eq_parent.pop(entry.key, default=ParamExprId.INVALID)

        while len(self.eq_poison_undo) > m.eq_poison_undo_len:
            var entry = self.eq_poison_undo.pop()
            if case .some(prev) = entry.prev_diag:
                self.poisoned_eq_roots[entry.key] = prev
            else:
                _ = self.poisoned_eq_roots.pop(
                    entry.key, default=DiagId.INVALID
                )

        while len(self.eq_const_undo) > m.eq_const_undo_len:
            var entry = self.eq_const_undo.pop()
            if case .some(prev) = entry.prev_val:
                self.eq_root_const_witness[entry.key] = prev
            else:
                _ = self.eq_root_const_witness.pop(
                    entry.key, default=PValue.none_val()
                )

        while len(self.eq_edges) > m.eq_edges_len:
            _ = self.eq_edges.pop()
        if self.eq_arena_scanned_len > m.eq_arena_scanned_len:
            self.eq_arena_scanned_len = m.eq_arena_scanned_len
        if self.eq_arena_scanned_len > len(self.eq_edges):
            self.eq_arena_scanned_len = len(self.eq_edges)
        if eq_changed:
            self.eq_poison_version += 1
            self._eq_poison_cache.invalidate()

        while len(self.trait_undo) > m.trait_undo_len:
            var entry = self.trait_undo.pop()
            if case .some(prev) = entry.prev_list:
                self.trait_bounds[entry.key] = prev.copy()
            else:
                _ = self.trait_bounds.pop(entry.key, default=List[TraitRefId]())

        while len(self.neg_trait_undo) > m.neg_trait_undo_len:
            var entry = self.neg_trait_undo.pop()
            if case .some(prev) = entry.prev_list:
                self.negated_trait_bounds[entry.key] = prev.copy()
            else:
                _ = self.negated_trait_bounds.pop(
                    entry.key, default=List[TraitRefId]()
                )

        while len(self.int_undo) > m.int_undo_len:
            var entry = self.int_undo.pop()
            if case .some(prev) = entry.prev_fact:
                self.int_facts[entry.key] = prev.copy()
            else:
                _ = self.int_facts.pop(
                    entry.key,
                    default=IntConstraintFact.unconstrained(entry.key),
                )

        while len(self.bool_undo) > m.bool_undo_len:
            var entry = self.bool_undo.pop()
            if case .some(prev_cid) = entry.prev_cid:
                self.bool_constraints[entry.key] = prev_cid
            else:
                _ = self.bool_constraints.pop(
                    entry.key, default=ConstraintId.INVALID
                )

        while len(self.assumed_origin_eqs) > m.origin_eq_len:
            _ = self.assumed_origin_eqs.pop()

    def find_eq_root(self, node: ParamExprId) -> ParamExprId:
        """Read-only union-find root lookup (never mutates eq_parent)."""
        var curr = node
        var steps = 0
        var max_steps = len(self.eq_parent) + 1
        while steps < max_steps:
            if case .some(parent) = self.eq_parent.find(curr):
                if parent == curr:
                    return curr
                curr = parent
                steps += 1
            else:
                return curr
        return curr

    def _set_eq_parent(mut self, key: ParamExprId, parent: ParamExprId):
        var prev = self.eq_parent.find(key)
        self.eq_undo.append(EqUndoEntry(key, prev))
        self.eq_parent[key] = parent

    def _record_int_undo(mut self, key: ParamExprId):
        if case .some(existing) = self.int_facts.find(key):
            self.int_undo.append(IntUndoEntry(key, existing.copy()))
        else:
            self.int_undo.append(IntUndoEntry(key, None))

    def _merge_int_facts_into(
        mut self, dst: ParamExprId, src: IntConstraintFact
    ):
        self._record_int_undo(dst)
        if case .some(existing) = self.int_facts.find(dst):
            var merged = existing.copy()
            merged.merge_from(src)
            self.int_facts[dst] = merged^
        else:
            var created = src.copy()
            created.expr = dst
            self.int_facts[dst] = created^

    def tighten_int_eq(mut self, expr: ParamExprId, val: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        fact.tighten_eq(val)
        self.int_facts[root] = fact^

    def tighten_int_ne(mut self, expr: ParamExprId, val: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        fact.tighten_ne(val)
        self.int_facts[root] = fact^

    def tighten_int_gt(mut self, expr: ParamExprId, val: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        fact.tighten_gt(val)
        self.int_facts[root] = fact^

    def tighten_int_ge(mut self, expr: ParamExprId, val: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        fact.tighten_ge(val)
        self.int_facts[root] = fact^

    def tighten_int_lt(mut self, expr: ParamExprId, val: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        fact.tighten_lt(val)
        self.int_facts[root] = fact^

    def tighten_int_le(mut self, expr: ParamExprId, val: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        fact.tighten_le(val)
        self.int_facts[root] = fact^

    def mark_int_contradictory(mut self, expr: ParamExprId):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        fact.contradictory = True
        self.int_facts[root] = fact^

    def add_int_mod_eq(mut self, expr: ParamExprId, divisor: Int64, rem: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        _ = fact.add_mod_eq(divisor, rem)
        self.int_facts[root] = fact^

    def add_int_mod_ne(mut self, expr: ParamExprId, divisor: Int64, rem: Int64):
        self.mutation_version += 1
        var root = self.find_eq_root(expr)
        self._record_int_undo(root)
        var fact = (
            self.int_facts.find(root)
            .or_else(IntConstraintFact.unconstrained(root))
            .copy()
        )
        _ = fact.add_mod_ne(divisor, rem)
        self.int_facts[root] = fact^

    def _mark_root_poisoned(mut self, root: ParamExprId, diag_id: DiagId):
        if not root.is_valid():
            return
        if case .some(existing) = self.poisoned_eq_roots.find(root):
            if existing.is_valid() or not diag_id.is_valid():
                return
            self.eq_poison_undo.append(EqPoisonUndoEntry(root, existing))
            self.poisoned_eq_roots[root] = diag_id
            self.mutation_version += 1
            self.eq_poison_version += 1
            self._eq_poison_cache.invalidate()
            return
        self.eq_poison_undo.append(EqPoisonUndoEntry(root, None))
        self.poisoned_eq_roots[root] = diag_id
        self.mutation_version += 1
        self.eq_poison_version += 1
        self._eq_poison_cache.invalidate()

    def _clear_root_poisoned(mut self, root: ParamExprId) -> Optional[DiagId]:
        if case .some(existing) = self.poisoned_eq_roots.find(root):
            self.eq_poison_undo.append(EqPoisonUndoEntry(root, existing))
            _ = self.poisoned_eq_roots.pop(root, default=DiagId.INVALID)
            return existing
        return None

    def _attach_const_witness(mut self, root: ParamExprId, val: PValue):
        if not root.is_valid():
            return
        if case .some(existing) = self.eq_root_const_witness.find(root):
            if _const_witnesses_contradict(existing, val):
                self._mark_root_poisoned(root, DiagId.INVALID)
            return
        self.eq_const_undo.append(EqConstUndoEntry(root, None))
        self.eq_root_const_witness[root] = val
        self.mutation_version += 1

    def _clear_const_witness(mut self, root: ParamExprId) -> Optional[PValue]:
        if case .some(existing) = self.eq_root_const_witness.find(root):
            self.eq_const_undo.append(EqConstUndoEntry(root, existing))
            _ = self.eq_root_const_witness.pop(root, default=PValue.none_val())
            return existing
        return None

    def _merge_eq_poison_and_const(
        mut self, old_root: ParamExprId, new_root: ParamExprId
    ):
        if case .some(old_diag) = self._clear_root_poisoned(old_root):
            self._mark_root_poisoned(new_root, old_diag)
        if case .some(old_val) = self._clear_const_witness(old_root):
            self._attach_const_witness(new_root, old_val)

    def mark_eq_root_poisoned(
        mut self, expr: ParamExprId, diag_id: DiagId = DiagId.INVALID
    ):
        """Incrementally marks `expr`'s equality class root as poisoned (undo-logged).
        """
        if not expr.is_valid():
            return
        var root = self.find_eq_root(expr)
        self._mark_root_poisoned(root, diag_id)

    def is_eq_root_poisoned(self, expr: ParamExprId) -> Optional[DiagId]:
        """O(α(N)) query returning the poisoning `DiagId` (or `DiagId.INVALID` for concrete
        contradictions) if `expr`'s equality class is poisoned, or `None` if clean.
        """
        if len(self.poisoned_eq_roots) == 0 or not expr.is_valid():
            return None
        var root = self.find_eq_root(expr)
        return self.poisoned_eq_roots.find(root)

    def has_any_poisoned_eq(self) -> Bool:
        """O(1) predicate returning True iff any active equality class is poisoned.
        """
        return len(self.poisoned_eq_roots) > 0

    def get_eq_const_witness(self, expr: ParamExprId) -> Optional[PValue]:
        """O(α(N)) lookup of the concrete constant witness attached to `expr`'s eq class.
        """
        if len(self.eq_root_const_witness) == 0 or not expr.is_valid():
            return None
        var root = self.find_eq_root(expr)
        return self.eq_root_const_witness.find(root)

    def attach_eq_expr_store_node(
        mut self,
        expr_store: ParamExprStore,
        eid: ParamExprId,
        update_int_facts: Bool = True,
    ):
        """Inspects `eid` in O(1) for direct error/concrete witness and updates its eq root.
        """
        if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
            return
        var root = self.find_eq_root(eid)
        if case .some(did) = _extract_eq_direct_error(expr_store, eid):
            self._mark_root_poisoned(root, did)
            return
        if case .some(pv) = _extract_eq_const_witness(expr_store, eid):
            self._attach_const_witness(root, pv)
            if update_int_facts:
                if case .int_val(iv, _) = pv:
                    var already_eq = False
                    if case .some(existing_f) = self.int_facts.find(root):
                        if (
                            existing_f.has_lower
                            and existing_f.has_upper
                            and existing_f.lower_inclusive == iv
                            and existing_f.upper_inclusive == iv
                        ):
                            already_eq = True
                    if not already_eq:
                        self.tighten_int_eq(root, iv)

    def union_eq(mut self, a: ParamExprId, b: ParamExprId):
        if not a.is_valid() or not b.is_valid():
            return
        var ra = self.find_eq_root(a)
        var rb = self.find_eq_root(b)
        if a in self.error_expr_ids:
            var da = self.error_expr_diags.find(a).or_else(DiagId.INVALID)
            self._mark_root_poisoned(ra, da)
        if b in self.error_expr_ids:
            var db = self.error_expr_diags.find(b).or_else(DiagId.INVALID)
            self._mark_root_poisoned(rb, db)
        if ra != rb:
            self.mutation_version += 1
            self.eq_poison_version += 1
            self._eq_poison_cache.invalidate()
            var new_root = ra if ra.raw < rb.raw else rb
            var old_root = rb if ra.raw < rb.raw else ra
            self._set_eq_parent(old_root, new_root)
            self.eq_edges.append((a, b))
            if case .some(old_fact) = self.int_facts.find(old_root):
                var copied = old_fact.copy()
                self._merge_int_facts_into(new_root, copied)
            self._merge_eq_poison_and_const(old_root, new_root)

    def union_eq_in(
        mut self, expr_store: ParamExprStore, a: ParamExprId, b: ParamExprId
    ):
        if not a.is_valid() or not b.is_valid():
            return
        self.attach_eq_expr_store_node(expr_store, a, update_int_facts=True)
        if b != a:
            self.attach_eq_expr_store_node(expr_store, b, update_int_facts=True)
        var ra0 = self.find_eq_root(a)
        if ra0 != a:
            self.attach_eq_expr_store_node(
                expr_store, ra0, update_int_facts=True
            )
        var rb0 = self.find_eq_root(b)
        if rb0 != b and rb0 != a and rb0 != ra0:
            self.attach_eq_expr_store_node(
                expr_store, rb0, update_int_facts=True
            )
        self.union_eq(a, b)

    def are_identical_under_assumptions(
        self, a: ParamExprId, b: ParamExprId
    ) -> Bool:
        if a == b:
            return True
        return self.find_eq_root(a) == self.find_eq_root(b)

    def add_raw_fact(mut self, expr: ParamExprId):
        if expr.is_valid():
            self.mutation_version += 1
            self.raw_facts.append(expr)

    def add_negated_raw_fact(mut self, expr: ParamExprId):
        if expr.is_valid():
            self.mutation_version += 1
            self.negated_raw_facts.append(expr)

    def add_negated_identical(mut self, a: ParamExprId, b: ParamExprId):
        if a.is_valid() and b.is_valid():
            self.mutation_version += 1
            self.negated_eq_pairs.append((a, b))

    def is_negated_identical(self, a: ParamExprId, b: ParamExprId) -> Bool:
        if not a.is_valid() or not b.is_valid():
            return False
        var ra = self.find_eq_root(a)
        var rb = self.find_eq_root(b)
        for i in range(len(self.negated_eq_pairs)):
            var p = self.negated_eq_pairs[i]
            var rp0 = self.find_eq_root(p[0])
            var rp1 = self.find_eq_root(p[1])
            if (rp0 == ra and rp1 == rb) or (rp0 == rb and rp1 == ra):
                return True
        return False

    def add_trait_bound(mut self, expr: ParamExprId, trait_ref: TraitRefId):
        self.mutation_version += 1
        var prev = self.trait_bounds.find(expr)
        if case .some(existing) = prev:
            if trait_ref in existing:
                return
            self.trait_undo.append(TraitUndoEntry(expr, existing.copy()))
            var updated = existing.copy()
            updated.append(trait_ref)
            self.trait_bounds[expr] = updated^
        else:
            self.trait_undo.append(TraitUndoEntry(expr, None))
            self.trait_bounds[expr] = [trait_ref]

    def add_negated_trait_bound(
        mut self, expr: ParamExprId, trait_ref: TraitRefId
    ):
        self.mutation_version += 1
        var prev = self.negated_trait_bounds.find(expr)
        if case .some(existing) = prev:
            if trait_ref in existing:
                return
            self.neg_trait_undo.append(TraitUndoEntry(expr, existing.copy()))
            var updated = existing.copy()
            updated.append(trait_ref)
            self.negated_trait_bounds[expr] = updated^
        else:
            self.neg_trait_undo.append(TraitUndoEntry(expr, None))
            self.negated_trait_bounds[expr] = [trait_ref]

    def register_declared_trait(
        mut self, expr: ParamExprId, trait_ref: TraitRefId
    ):
        self.mutation_version += 1
        if case .some(existing) = self.declared_traits.find(expr):
            if trait_ref not in existing:
                var updated = existing.copy()
                updated.append(trait_ref)
                self.declared_traits[expr] = updated^
        else:
            self.declared_traits[expr] = [trait_ref]

    def register_negated_trait(
        mut self, expr: ParamExprId, trait_ref: TraitRefId
    ):
        self.mutation_version += 1
        if case .some(existing) = self.declared_negated_traits.find(expr):
            if trait_ref not in existing:
                var updated = existing.copy()
                updated.append(trait_ref)
                self.declared_negated_traits[expr] = updated^
        else:
            self.declared_negated_traits[expr] = [trait_ref]

    def register_trait_ancestor(
        mut self, child_trait: TraitRefId, parent_trait: TraitRefId
    ):
        self.mutation_version += 1
        if case .some(existing) = self.trait_ancestors.find(child_trait):
            if parent_trait not in existing:
                var updated = existing.copy()
                updated.append(parent_trait)
                self.trait_ancestors[child_trait] = updated^
        else:
            self.trait_ancestors[child_trait] = [parent_trait]

    def register_constraint(mut self, cid: ConstraintId, expr: ConstraintExpr):
        self.mutation_version += 1
        self.constraint_specs[cid] = expr

    def register_bool_constraint(
        mut self, expr: ParamExprId, cid: ConstraintId
    ):
        """Associates a symbolic boolean ParamExprId with its ConstraintId formula.
        """
        if expr.is_valid() and cid.is_valid():
            self.mutation_version += 1
            var prev = self.bool_constraints.find(expr)
            self.bool_undo.append(BoolConstraintUndoEntry(expr, prev))
            self.bool_constraints[expr] = cid

    def effective_trait_bounds(
        self, expr: ParamExprId, trait_arena: TraitRefArena
    ) -> Set[TraitRefId]:
        """MOCO-4308: union of declared_traits and where-clause trait_bounds across eq class + transitive ancestors.
        """
        var out = Set[TraitRefId]()
        var work = List[TraitRefId]()
        var root = self.find_eq_root(expr)
        var target_exprs = List[ParamExprId]()
        target_exprs.append(expr)
        if root != expr:
            target_exprs.append(root)
        for entry in self.eq_parent.items():
            if self.find_eq_root(entry.key) == root:
                if entry.key not in target_exprs:
                    target_exprs.append(entry.key)

        for ti in range(len(target_exprs)):
            var te = target_exprs[ti]
            if case .some(decl_tr) = self.declared_traits.find(te):
                for j in range(len(decl_tr)):
                    if decl_tr[j] not in out:
                        out.add(decl_tr[j])
                        work.append(decl_tr[j])
            if case .some(wb_tr) = self.trait_bounds.find(te):
                for j in range(len(wb_tr)):
                    if wb_tr[j] not in out:
                        out.add(wb_tr[j])
                        work.append(wb_tr[j])

        while len(work) > 0:
            var tr = work.pop()
            if case .some(anc_list) = self.trait_ancestors.find(tr):
                for j in range(len(anc_list)):
                    if anc_list[j] not in out:
                        out.add(anc_list[j])
                        work.append(anc_list[j])
            if tr.is_valid() and Int(tr.raw) < Int(trait_arena.count()):
                var anc = trait_arena.snapshot_canonical_ancestors(tr)
                for j in range(len(anc)):
                    if anc[j] not in out:
                        out.add(anc[j])
                        work.append(anc[j])
                var imm_p = trait_arena.snapshot_immediate_parents(tr)
                for j in range(len(imm_p)):
                    if imm_p[j] not in out:
                        out.add(imm_p[j])
                        work.append(imm_p[j])
        return out^

    def conforms_under_assumptions(
        self,
        expr: ParamExprId,
        trait_ref: TraitRefId,
        trait_arena: TraitRefArena,
    ) -> TriBool:
        var eff = self.effective_trait_bounds(expr, trait_arena)
        if trait_ref in eff:
            return TriBool.yes
        var root = self.find_eq_root(expr)
        var target_exprs: List[ParamExprId] = [expr]
        if root != expr:
            target_exprs.append(root)
        for ti in range(len(target_exprs)):
            var te = target_exprs[ti]
            if case .some(neg_d) = self.declared_negated_traits.find(te):
                if trait_ref in neg_d:
                    return TriBool.no
            if case .some(neg_b) = self.negated_trait_bounds.find(te):
                if trait_ref in neg_b:
                    return TriBool.no
        return TriBool.unknown

    def de_short_circuit_cond(
        self, cond: ParamExprId, expr_store: ParamExprStore, invert: Bool
    ) -> List[ParamExprId]:
        """MOCO-4525: decompose top-level conjunctions (`and`, or De Morgan `not (a or b)`) into atomic facts.
        """
        var atoms = List[ParamExprId]()
        if not cond.is_valid() or Int(cond.raw) >= len(expr_store.nodes):
            return atoms^
        var stack = List[Tuple[ParamExprId, Bool]]()
        stack.append((cond, invert))
        while len(stack) > 0:
            var item = stack.pop()
            var cur = item[0]
            var inv = item[1]
            if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
                continue
            var node = expr_store.nodes[Int(cur.raw)]
            if case .value(pv) = node:
                if case .symbolic_param_expr(inner_eid) = pv:
                    stack.append((inner_eid, inv))
                    continue
            if case .param_op(op, args_span, _) = node:
                var args = expr_store._snapshot_args(args_span)
                if op == ParamOpCode.logical_not and len(args) == 1:
                    stack.append((args[0], not inv))
                    continue
                if op == ParamOpCode.logical_and and not inv:
                    for i in range(len(args) - 1, -1, -1):
                        stack.append((args[i], False))
                    continue
                if op == ParamOpCode.logical_or and inv:
                    for i in range(len(args) - 1, -1, -1):
                        stack.append((args[i], True))
                    continue
            if inv:
                # Preserve negation marker by returning negated raw fact in push_cond_assumptions
                atoms.append(cur)
            else:
                atoms.append(cur)
        return atoms^

    def _push_mod_cmp_assumption(
        mut self,
        expr_store: ParamExprStore,
        mod_node: ParamExprId,
        eff_op: ParamOpCode,
        rem_val: Int64,
    ):
        if not mod_node.is_valid() or Int(mod_node.raw) >= len(
            expr_store.nodes
        ):
            return
        if case .param_op(inner_op, inner_span, _) = expr_store.nodes[
            Int(mod_node.raw)
        ]:
            if inner_op == ParamOpCode.mod or inner_op == ParamOpCode.rem_s:
                var iargs = expr_store._snapshot_args(inner_span)
                if len(iargs) == 2:
                    if case .some(dv) = expr_store._as_int_val(iargs[1]):
                        var d = dv[0]
                        if d > 0:
                            var merged_base = ParamExprId.INVALID
                            var mconst: Int64 = 0
                            var mterms = List[_SopTerm]()
                            if expr_store._collect_sop_terms(
                                iargs[0], 1, mterms, mconst
                            ):
                                var merged = _merge_sop_terms_by_eq_root(
                                    self, mterms
                                )
                                if (
                                    len(merged) == 1
                                    and merged[0].coeff == 1
                                    and merged[0].base.is_valid()
                                ):
                                    merged_base = merged[0].base

                            if inner_op == ParamOpCode.mod:
                                if rem_val < 0 or rem_val >= d:
                                    if eff_op == ParamOpCode.eq:
                                        self.mark_int_contradictory(iargs[0])
                                        if merged_base.is_valid():
                                            self.mark_int_contradictory(
                                                merged_base
                                            )
                                    return
                                if eff_op == ParamOpCode.eq:
                                    self.add_int_mod_eq(iargs[0], d, rem_val)
                                elif eff_op == ParamOpCode.ne:
                                    self.add_int_mod_ne(iargs[0], d, rem_val)
                                if merged_base.is_valid():
                                    var adj_r = _norm_mod(
                                        rem_val - _norm_mod(mconst, d), d
                                    )
                                    if eff_op == ParamOpCode.eq:
                                        self.add_int_mod_eq(
                                            merged_base, d, adj_r
                                        )
                                    elif eff_op == ParamOpCode.ne:
                                        self.add_int_mod_ne(
                                            merged_base, d, adj_r
                                        )
                            else:
                                # ParamOpCode.rem_s (truncating remainder):
                                # valid range for d > 0 is strictly (-d, d).
                                if rem_val <= -d or rem_val >= d:
                                    if eff_op == ParamOpCode.eq:
                                        self.mark_int_contradictory(iargs[0])
                                        if merged_base.is_valid():
                                            self.mark_int_contradictory(
                                                merged_base
                                            )
                                    return
                                if eff_op == ParamOpCode.eq:
                                    var norm_r = _norm_mod(rem_val, d)
                                    self.add_int_mod_eq(iargs[0], d, norm_r)
                                    if rem_val < 0:
                                        self.tighten_int_le(iargs[0], -1)
                                    elif rem_val > 0:
                                        self.tighten_int_ge(iargs[0], 0)
                                    if merged_base.is_valid():
                                        var adj_r = _norm_mod(
                                            rem_val - _norm_mod(mconst, d), d
                                        )
                                        self.add_int_mod_eq(
                                            merged_base, d, adj_r
                                        )
                                        if rem_val < 0:
                                            if case .some(ub) = _checked_sub(
                                                -1, mconst
                                            ):
                                                self.tighten_int_le(
                                                    merged_base, ub
                                                )
                                        elif rem_val > 0:
                                            if case .some(lb) = _checked_neg(
                                                mconst
                                            ):
                                                self.tighten_int_ge(
                                                    merged_base, lb
                                                )
                                elif eff_op == ParamOpCode.ne and rem_val == 0:
                                    self.add_int_mod_ne(iargs[0], d, 0)
                                    if merged_base.is_valid():
                                        var adj_r = _norm_mod(
                                            -_norm_mod(mconst, d), d
                                        )
                                        self.add_int_mod_ne(
                                            merged_base, d, adj_r
                                        )

    def _push_div_cmp_assumption(
        mut self,
        expr_store: ParamExprStore,
        div_node: ParamExprId,
        eff_op: ParamOpCode,
        k: Int64,
    ):
        if not div_node.is_valid() or Int(div_node.raw) >= len(
            expr_store.nodes
        ):
            return
        if case .param_op(inner_op, inner_span, _) = expr_store.nodes[
            Int(div_node.raw)
        ]:
            var is_floor = (
                inner_op == ParamOpCode.floordiv
                or inner_op == ParamOpCode.floor_div_s
            )
            var is_ceil = (
                inner_op == ParamOpCode.ceildiv
                or inner_op == ParamOpCode.ceil_div_s
            )
            if not is_floor and not is_ceil:
                return
            var iargs = expr_store._snapshot_args(inner_span)
            if len(iargs) != 2:
                return
            if case .some(dv) = expr_store._as_int_val(iargs[1]):
                var d = dv[0]
                if d <= 0:
                    return
                var x = iargs[0]
                if is_floor:
                    # x // d == k -> k*d <= x <= k*d + d - 1
                    if eff_op == ParamOpCode.eq or eff_op == ParamOpCode.ge:
                        if case .some(lo) = _checked_mul(k, d):
                            self.tighten_int_ge(x, lo)
                    if eff_op == ParamOpCode.gt:
                        if case .some(k1) = _checked_add(k, 1):
                            if case .some(lo) = _checked_mul(k1, d):
                                self.tighten_int_ge(x, lo)
                    if eff_op == ParamOpCode.eq or eff_op == ParamOpCode.le:
                        if case .some(kd) = _checked_mul(k, d):
                            if case .some(hi) = _checked_add(kd, d - 1):
                                self.tighten_int_le(x, hi)
                    if eff_op == ParamOpCode.lt:
                        if case .some(kd) = _checked_mul(k, d):
                            self.tighten_int_lt(x, kd)
                else:
                    # ceildiv(x, d): <= k <-> x <= k*d; >= k <-> x >= (k-1)*d + 1
                    if eff_op == ParamOpCode.eq or eff_op == ParamOpCode.le:
                        if case .some(hi) = _checked_mul(k, d):
                            self.tighten_int_le(x, hi)
                    if eff_op == ParamOpCode.lt:
                        if case .some(k1) = _checked_sub(k, 1):
                            if case .some(hi) = _checked_mul(k1, d):
                                self.tighten_int_le(x, hi)
                    if eff_op == ParamOpCode.eq or eff_op == ParamOpCode.ge:
                        if case .some(k1) = _checked_sub(k, 1):
                            if case .some(k1d) = _checked_mul(k1, d):
                                if case .some(lo) = _checked_add(k1d, 1):
                                    self.tighten_int_ge(x, lo)
                    if eff_op == ParamOpCode.gt:
                        if case .some(kd) = _checked_mul(k, d):
                            if case .some(lo) = _checked_add(kd, 1):
                                self.tighten_int_ge(x, lo)

    def _push_affine_cmp_assumption(
        mut self,
        expr_store: ParamExprStore,
        lhs: ParamExprId,
        eff_op: ParamOpCode,
        rhs: ParamExprId,
    ):
        var terms = List[_SopTerm]()
        var const_tail: Int64 = 0
        if not expr_store._collect_sop_terms(lhs, 1, terms, const_tail):
            return
        if not expr_store._collect_sop_terms(rhs, -1, terms, const_tail):
            return
        var merged = _merge_sop_terms_by_eq_root(self, terms)
        if len(merged) == 1:
            var c = merged[0].coeff
            var x = merged[0].base
            if not x.is_valid() or c == 0:
                return
            # c * x + const_tail <eff_op> 0  <=>  c * x <eff_op> -const_tail
            var neg_c = _checked_neg(const_tail)
            if not neg_c:
                return
            var target = neg_c.value()
            if c == 1:
                if eff_op == ParamOpCode.eq:
                    self.tighten_int_eq(x, target)
                elif eff_op == ParamOpCode.ne:
                    self.tighten_int_ne(x, target)
                elif eff_op == ParamOpCode.gt:
                    self.tighten_int_gt(x, target)
                elif eff_op == ParamOpCode.ge:
                    self.tighten_int_ge(x, target)
                elif eff_op == ParamOpCode.lt:
                    self.tighten_int_lt(x, target)
                elif eff_op == ParamOpCode.le:
                    self.tighten_int_le(x, target)
            elif c == -1:
                if eff_op == ParamOpCode.eq:
                    self.tighten_int_eq(x, const_tail)
                elif eff_op == ParamOpCode.ne:
                    self.tighten_int_ne(x, const_tail)
                elif eff_op == ParamOpCode.gt:
                    self.tighten_int_lt(x, const_tail)
                elif eff_op == ParamOpCode.ge:
                    self.tighten_int_le(x, const_tail)
                elif eff_op == ParamOpCode.lt:
                    self.tighten_int_gt(x, const_tail)
                elif eff_op == ParamOpCode.le:
                    self.tighten_int_ge(x, const_tail)
            else:
                var norm_op = eff_op
                var abs_c = c
                var rhs_num = target
                if c < 0:
                    if case .some(ac) = _checked_neg(c):
                        abs_c = ac
                        rhs_num = const_tail
                        if eff_op == ParamOpCode.gt:
                            norm_op = ParamOpCode.lt
                        elif eff_op == ParamOpCode.ge:
                            norm_op = ParamOpCode.le
                        elif eff_op == ParamOpCode.lt:
                            norm_op = ParamOpCode.gt
                        elif eff_op == ParamOpCode.le:
                            norm_op = ParamOpCode.ge
                    else:
                        return
                # abs_c * x <norm_op> rhs_num (abs_c > 1)
                if norm_op == ParamOpCode.eq:
                    if _norm_mod(rhs_num, abs_c) != 0:
                        # Unsatisfiable integer equality (e.g. 2*x == 3)
                        self.tighten_int_gt(x, 0)
                        self.tighten_int_lt(x, 0)
                    else:
                        self.tighten_int_eq(x, rhs_num // abs_c)
                elif norm_op == ParamOpCode.ne:
                    if _norm_mod(rhs_num, abs_c) == 0:
                        self.tighten_int_ne(x, rhs_num // abs_c)
                elif norm_op == ParamOpCode.ge:
                    if case .some(b) = _checked_ceildiv(rhs_num, abs_c):
                        self.tighten_int_ge(x, b)
                elif norm_op == ParamOpCode.gt:
                    if case .some(r1) = _checked_add(rhs_num, 1):
                        if case .some(b) = _checked_ceildiv(r1, abs_c):
                            self.tighten_int_ge(x, b)
                elif norm_op == ParamOpCode.le:
                    if case .some(b) = _checked_floordiv(rhs_num, abs_c):
                        self.tighten_int_le(x, b)
                elif norm_op == ParamOpCode.lt:
                    if case .some(r1) = _checked_sub(rhs_num, 1):
                        if case .some(b) = _checked_floordiv(r1, abs_c):
                            self.tighten_int_le(x, b)
        elif (
            len(merged) == 2
            and const_tail == 0
            and merged[0].coeff != 0
            and merged[0].coeff + merged[1].coeff == 0
            and eff_op == ParamOpCode.eq
        ):
            self.union_eq_in(expr_store, merged[0].base, merged[1].base)

    def push_cond_assumptions(
        mut self,
        cond: ParamExprId,
        expr_store: ParamExprStore,
        trait_arena: TraitRefArena,
        invert: Bool = False,
    ):
        """MOCO-4525 + MOCO-4355 + MOCO-4308: inject atomic facts from branch condition into WhereAssumptionSet.
        """
        if not cond.is_valid() or Int(cond.raw) >= len(expr_store.nodes):
            return
        var stack = List[Tuple[ParamExprId, Bool]]()
        stack.append((cond, invert))
        while len(stack) > 0:
            var item = stack.pop()
            var cur = item[0]
            var inv = item[1]
            if not cur.is_valid() or Int(cur.raw) >= len(expr_store.nodes):
                continue
            var node = expr_store.nodes[Int(cur.raw)]
            match node:
                case .value(pv):
                    if case .symbolic_param_expr(inner_eid) = pv:
                        stack.append((inner_eid, inv))
                        continue
                    if inv:
                        self.add_negated_raw_fact(cur)
                    else:
                        self.add_raw_fact(cur)

                case .param_op(op, args_span, _):
                    var args = expr_store._snapshot_args(args_span)
                    if op == ParamOpCode.logical_not and len(args) == 1:
                        stack.append((args[0], not inv))
                        continue
                    if op == ParamOpCode.logical_and and not inv:
                        for i in range(len(args) - 1, -1, -1):
                            stack.append((args[i], False))
                        continue
                    if op == ParamOpCode.logical_or and inv:
                        for i in range(len(args) - 1, -1, -1):
                            stack.append((args[i], True))
                        continue
                    if len(args) == 2:
                        var lhs = args[0]
                        var rhs = args[1]
                        var eff_op = op
                        if inv:
                            if op == ParamOpCode.eq:
                                eff_op = ParamOpCode.ne
                            elif op == ParamOpCode.ne:
                                eff_op = ParamOpCode.eq
                            elif op == ParamOpCode.lt:
                                eff_op = ParamOpCode.ge
                            elif op == ParamOpCode.le:
                                eff_op = ParamOpCode.gt
                            elif op == ParamOpCode.gt:
                                eff_op = ParamOpCode.le
                            elif op == ParamOpCode.ge:
                                eff_op = ParamOpCode.lt

                        if eff_op == ParamOpCode.eq:
                            self.union_eq_in(expr_store, lhs, rhs)
                        elif eff_op == ParamOpCode.ne:
                            self.add_negated_identical(lhs, rhs)
                        if case .some(rv) = expr_store._as_int_val(rhs):
                            if eff_op == ParamOpCode.eq:
                                self.tighten_int_eq(lhs, rv[0])
                            elif eff_op == ParamOpCode.ne:
                                self.tighten_int_ne(lhs, rv[0])
                            elif eff_op == ParamOpCode.gt:
                                self.tighten_int_gt(lhs, rv[0])
                            elif eff_op == ParamOpCode.ge:
                                self.tighten_int_ge(lhs, rv[0])
                            elif eff_op == ParamOpCode.lt:
                                self.tighten_int_lt(lhs, rv[0])
                            elif eff_op == ParamOpCode.le:
                                self.tighten_int_le(lhs, rv[0])
                            self._push_mod_cmp_assumption(
                                expr_store, lhs, eff_op, rv[0]
                            )
                            self._push_div_cmp_assumption(
                                expr_store, lhs, eff_op, rv[0]
                            )
                        elif case .some(lv) = expr_store._as_int_val(lhs):
                            var flip_op = eff_op
                            if eff_op == ParamOpCode.gt:
                                flip_op = ParamOpCode.lt
                            elif eff_op == ParamOpCode.ge:
                                flip_op = ParamOpCode.le
                            elif eff_op == ParamOpCode.lt:
                                flip_op = ParamOpCode.gt
                            elif eff_op == ParamOpCode.le:
                                flip_op = ParamOpCode.ge
                            if eff_op == ParamOpCode.eq:
                                self.tighten_int_eq(rhs, lv[0])
                            elif eff_op == ParamOpCode.ne:
                                self.tighten_int_ne(rhs, lv[0])
                            elif eff_op == ParamOpCode.gt:
                                self.tighten_int_lt(rhs, lv[0])
                            elif eff_op == ParamOpCode.ge:
                                self.tighten_int_le(rhs, lv[0])
                            elif eff_op == ParamOpCode.lt:
                                self.tighten_int_gt(rhs, lv[0])
                            elif eff_op == ParamOpCode.le:
                                self.tighten_int_ge(rhs, lv[0])
                            self._push_mod_cmp_assumption(
                                expr_store, rhs, flip_op, lv[0]
                            )
                            self._push_div_cmp_assumption(
                                expr_store, rhs, flip_op, lv[0]
                            )
                        if (
                            eff_op == ParamOpCode.eq
                            or eff_op == ParamOpCode.ne
                            or eff_op == ParamOpCode.gt
                            or eff_op == ParamOpCode.ge
                            or eff_op == ParamOpCode.lt
                            or eff_op == ParamOpCode.le
                        ):
                            self._push_affine_cmp_assumption(
                                expr_store, lhs, eff_op, rhs
                            )
                    if inv:
                        self.add_negated_raw_fact(cur)
                    else:
                        self.add_raw_fact(cur)

                case .param_identical(args_span):
                    var args = expr_store._snapshot_args(args_span)
                    if not inv:
                        if len(args) >= 2:
                            var first = args[0]
                            for i in range(1, len(args)):
                                self.union_eq_in(expr_store, first, args[i])
                        self.add_raw_fact(cur)
                    else:
                        if len(args) == 2:
                            self.add_negated_identical(args[0], args[1])
                        self.add_negated_raw_fact(cur)

                case .type_conforms_to_trait(target_e, tref):
                    if not inv:
                        self.add_trait_bound(target_e, tref)
                        self.add_raw_fact(cur)
                    else:
                        self.add_negated_trait_bound(target_e, tref)
                        self.add_negated_raw_fact(cur)

                case .origin_eq(oa, ob):
                    if not inv:
                        self.mutation_version += 1
                        self.assumed_origin_eqs.append((oa, ob))
                        self.add_raw_fact(cur)
                    else:
                        self.add_negated_raw_fact(cur)

                case _:
                    if inv:
                        self.add_negated_raw_fact(cur)
                    else:
                        self.add_raw_fact(cur)


struct EvalBudget(Copyable, Deinitable, Equatable):
    """Explicit execution limits closing modular's unbounded while(bc) hang, with cooperative cancellation.
    """

    var max_steps: UInt64
    var steps_used: UInt64
    var max_loop_iters: UInt64
    var loop_unroll_warn_threshold: UInt64
    var max_vmem_bytes: UInt64
    var vmem_bytes_used: UInt64
    var max_call_depth: UInt32
    var call_depth: UInt32
    var cancel: CancelToken
    var was_cancelled: Bool

    def __init__(
        out self,
        max_steps: UInt64,
        steps_used: UInt64,
        max_loop_iters: UInt64,
        loop_unroll_warn_threshold: UInt64,
        max_vmem_bytes: UInt64,
        vmem_bytes_used: UInt64,
        max_call_depth: UInt32,
        call_depth: UInt32,
        cancel: CancelToken = CancelToken.none(),
        was_cancelled: Bool = False,
    ):
        self.max_steps = max_steps
        self.steps_used = steps_used
        self.max_loop_iters = max_loop_iters
        self.loop_unroll_warn_threshold = loop_unroll_warn_threshold
        self.max_vmem_bytes = max_vmem_bytes
        self.vmem_bytes_used = vmem_bytes_used
        self.max_call_depth = max_call_depth
        self.call_depth = call_depth
        self.cancel = cancel
        self.was_cancelled = was_cancelled

    @staticmethod
    def default_checker(cancel: CancelToken = CancelToken.none()) -> Self:
        return Self(
            max_steps=1_000_000,
            steps_used=0,
            max_loop_iters=262_144,
            loop_unroll_warn_threshold=65_536,
            max_vmem_bytes=64 * 1024 * 1024,
            vmem_bytes_used=0,
            max_call_depth=512,
            call_depth=0,
            cancel=cancel,
            was_cancelled=False,
        )

    def consume_step(mut self) -> Bool:
        if self.was_cancelled:
            return False
        if (self.steps_used & 255) == 0 and self.cancel.is_cancelled():
            self.was_cancelled = True
            return False
        if self.steps_used >= self.max_steps:
            return False
        self.steps_used += 1
        return True

    def try_reserve_bytes(mut self, byte_count: UInt64) -> Bool:
        if (
            byte_count > self.max_vmem_bytes
            or byte_count > self.max_vmem_bytes - self.vmem_bytes_used
        ):
            return False
        self.vmem_bytes_used += byte_count
        return True


@fieldwise_init
struct ComptimeEnvFrame(Copyable, Deinitable):
    """Lexical compile-time slot table threaded through chained comptime decls.
    """

    var parent_frame_idx: UInt32
    var decl_slots: Dict[DeclId, PValue]
    var local_slots: Dict[UInt32, PValue]
    var shadowed_locals: Set[UInt32]

    @staticmethod
    def root() -> Self:
        return Self(
            parent_frame_idx=0xFFFF_FFFF,
            decl_slots=Dict[DeclId, PValue](),
            local_slots=Dict[UInt32, PValue](),
            shadowed_locals=Set[UInt32](),
        )


enum EvalOutcomeKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    case folded
    case symbolic
    case error_poisoned


@fieldwise_init
struct EvalResult(Copyable, Deinitable):
    """Stack-returned Phase 4 evaluation result (fixes MOCO-4110 latched errors).
    """

    var kind: EvalOutcomeKind
    var value: PValue

    @staticmethod
    def ok(value: PValue) -> Self:
        if case .error_pval(_) = value:
            return Self(EvalOutcomeKind.error_poisoned, value)
        if case .symbolic_param_expr(_) = value:
            return Self(EvalOutcomeKind.symbolic, value)
        return Self(EvalOutcomeKind.folded, value)

    @staticmethod
    def failed(diag_id: DiagId) -> Self:
        return Self(EvalOutcomeKind.error_poisoned, PValue.error_pval(diag_id))


@fieldwise_init
struct SpecToken(Equatable, Hashable, TrivialRegisterPassable):
    """Arena-backed token identifying a speculative diagnostic buffer in EvalContext.
    """

    var buffer_idx: UInt32


@fieldwise_init
struct DeferredBranchError(Copyable, Deinitable):
    """Stores a deferred branch failure attached to a symbolic select arm."""

    var select_expr: ParamExprId
    var is_true_arm: Bool
    var diag_id: DiagId


@fieldwise_init
struct SpecPendingDiag(Copyable, Deinitable):
    """Speculative diagnostic record paired with its reserved DiagnosticEngine DiagId.
    """

    var diag_id: DiagId
    var code: String
    var span: FileSpan
    var message: String


@fieldwise_init
struct PendingDiag(Copyable, Deinitable):
    """Lightweight diagnostic payload queued by Stage-3 InterpreterState."""

    var code: String
    var span: FileSpan
    var message: String


@fieldwise_init
struct ReflectQueryExtra(Copyable, Deinitable, Equatable):
    """Auxiliary side-table entry preserving multi-argument ReflectOpKind metadata
    without mutating ParamExprNode's frozen layout.
    """

    var field_index: UInt32
    var annotation_index: UInt32
    var target_expr: ParamExprId
    var qualified_builtins: Bool


@fieldwise_init
struct _RawVerdictKey(Equatable, Hashable, TrivialRegisterPassable):
    var lhs_raw: UInt32
    var rhs_raw: UInt32
    var checking_contra: Bool


@fieldwise_init
struct _RawActiveKey(Equatable, Hashable, TrivialRegisterPassable):
    var lhs_raw: UInt32
    var rhs_raw: UInt32


struct _RawOriginVerdictCache(Movable):
    """R25-1: depth-tracked provisional SCC memoization cache."""

    var res_cache: Dict[OriginId, OriginId]
    var peer_cache: Dict[OriginId, List[OriginId]]
    var conc_peer_memo: Dict[OriginId, Bool]
    var verdict_memo: Dict[_RawVerdictKey, Tuple[TriBool, Int, Int]]
    var verdict_prov_keys: Dict[Int, List[_RawVerdictKey]]
    var verdict_active_depth: Dict[_RawActiveKey, Int]
    var verdict_cur_depth: Int
    var verdict_min_hit_depth: Int

    def __init__(out self):
        self.res_cache = Dict[OriginId, OriginId]()
        self.peer_cache = Dict[OriginId, List[OriginId]]()
        self.conc_peer_memo = Dict[OriginId, Bool]()
        self.verdict_memo = Dict[_RawVerdictKey, Tuple[TriBool, Int, Int]]()
        self.verdict_prov_keys = Dict[Int, List[_RawVerdictKey]]()
        self.verdict_active_depth = Dict[_RawActiveKey, Int]()
        self.verdict_cur_depth = 0
        self.verdict_min_hit_depth = 1_000_000


@fieldwise_init
struct _OriginIdentMemoKey(Equatable, Hashable, TrivialRegisterPassable):
    var oa_raw: UInt32
    var ob_raw: UInt32
    var ignore_mut: Bool
    var checking_contra: Bool
    var ma_tag: UInt8
    var ma_raw: UInt32
    var mb_tag: UInt8
    var mb_raw: UInt32


@fieldwise_init
struct _RawEqMemoKey(Equatable, Hashable, TrivialRegisterPassable):
    var lhs_raw: UInt32
    var rhs_raw: UInt32
    var eff_l_raw: UInt32
    var eff_r_raw: UInt32
    var lc_tag: UInt8
    var lc_raw: UInt32
    var rc_tag: UInt8
    var rc_raw: UInt32
    var checking_contra: Bool


struct _BoolNbQueryState(Movable):
    """R25-1 & R25-2: shared boolean/equality/origin query memo state."""

    var bool_memo: Dict[UInt64, TriBool]
    var rejected_bool_memo_keys: Set[UInt64]
    var eq_root_peers: Dict[ParamExprId, List[ParamExprId]]
    var origin_ident_memo: Dict[_OriginIdentMemoKey, Tuple[TriBool, Int, Int]]
    var oi_active_origin_depth: Dict[_OriginIdentMemoKey, Int]
    var oi_prov_origin_keys: Dict[Int, List[_OriginIdentMemoKey]]
    var oi_cur_depth: Int
    var oi_min_hit_depth: Int
    var oi_hit_depth_cap: Bool

    def __init__(out self):
        self.bool_memo = Dict[UInt64, TriBool]()
        self.rejected_bool_memo_keys = Set[UInt64]()
        self.eq_root_peers = Dict[ParamExprId, List[ParamExprId]]()
        self.origin_ident_memo = Dict[
            _OriginIdentMemoKey, Tuple[TriBool, Int, Int]
        ]()
        self.oi_active_origin_depth = Dict[_OriginIdentMemoKey, Int]()
        self.oi_prov_origin_keys = Dict[Int, List[_OriginIdentMemoKey]]()
        self.oi_cur_depth = 0
        self.oi_min_hit_depth = 1_000_000
        self.oi_hit_depth_cap = False

    def clear_for_assumptions(mut self):
        self.bool_memo.clear()
        self.rejected_bool_memo_keys.clear()
        self.eq_root_peers.clear()
        self.origin_ident_memo.clear()
        self.oi_active_origin_depth.clear()
        self.oi_prov_origin_keys.clear()
        self.oi_cur_depth = 0
        self.oi_min_hit_depth = 1_000_000
        self.oi_hit_depth_cap = False


struct _ContraQueryState(Movable):
    """Shared contradiction & origin verdict memo state across normal/contra queries.
    """

    var raw_vcache_normal: _RawOriginVerdictCache
    var raw_vcache_contra: _RawOriginVerdictCache
    var rfocc_memo: Dict[String, Bool]
    var shared_contra_bnb_ready: Bool
    var shared_contra_bnb: _BoolNbQueryState

    def __init__(out self):
        self.raw_vcache_normal = _RawOriginVerdictCache()
        self.raw_vcache_contra = _RawOriginVerdictCache()
        self.rfocc_memo = Dict[String, Bool]()
        self.shared_contra_bnb_ready = False
        self.shared_contra_bnb = _BoolNbQueryState()


@fieldwise_init
struct _BoolNbFrame(Copyable, Movable, TrivialRegisterPassable):
    """R25-2: separates intrinsic AST cycle (`hit_cycle`) from peer cycle (`peer_hit_cycle`).
    """

    var eid: ParamExprId
    var is_root: Bool
    var parent_idx: Int
    var hit_cycle: Bool
    var peer_hit_cycle: Bool
    var block_assumed_override: Bool
    var aux_idx: Int
    var eq_root: ParamExprId
    var saw_yes: Bool
    var saw_no: Bool
    var last_bool: TriBool
    var last_hit_cycle: Bool
    var last_cmp_rejected: Bool


@fieldwise_init
struct LocalConformanceCacheKey(Equatable, Hashable, ImplicitlyCopyable):
    var env_sig: UInt64
    var target_decl: DeclId
    var trait_ref: TraitRefId
    var c_tid: TypeId


struct EvalContext(Movable):
    """Stack-scoped Layer 2 evaluation & proving context (budgets, frames, assumptions, SpecToken buffers, R25 memo).
    """

    var budget: EvalBudget
    var frames: List[ComptimeEnvFrame]
    var assumptions: WhereAssumptionSet
    var spec_buffers: List[List[SpecPendingDiag]]
    var spec_buffer_base: UInt32
    var active_spec_stack: List[UInt32]
    var deferred_errors: List[DeferredBranchError]
    var deferred_branch_diags: List[List[SpecPendingDiag]]
    var struct_extract_is_name: Set[ParamExprId]
    var reflect_extras: List[ReflectQueryExtra]
    var bnb_state: _BoolNbQueryState
    var contra_state: _ContraQueryState
    var type_eval_epoch: UInt64
    var type_eval_memo_epoch: UInt64
    var type_eval_memo_assump_ver: UInt64
    var type_eval_memo: Dict[UInt64, TypeId]
    var active_type_evals: Set[TypeId]
    var type_eval_cycle_seen: Bool
    var frame_epochs: List[UInt64]
    var next_frame_seq: UInt64
    var frame_ids: List[UInt64]
    var _frame_sig_stack: List[UInt64]
    var local_conf_cache: Dict[LocalConformanceCacheKey, TriBool]
    var pe_eval_depth: UInt32

    def __init__(out self):
        self.budget = EvalBudget.default_checker()
        self.frames = [ComptimeEnvFrame.root()]
        self.assumptions = WhereAssumptionSet.empty()
        self.spec_buffers = List[List[SpecPendingDiag]]()
        self.spec_buffer_base = 0
        self.active_spec_stack = List[UInt32]()
        self.deferred_errors = List[DeferredBranchError]()
        self.deferred_branch_diags = List[List[SpecPendingDiag]]()
        self.struct_extract_is_name = Set[ParamExprId]()
        self.reflect_extras = List[ReflectQueryExtra]()
        self.bnb_state = _BoolNbQueryState()
        self.contra_state = _ContraQueryState()
        self.type_eval_epoch = 0
        self.type_eval_memo_epoch = 0
        self.type_eval_memo_assump_ver = 0
        self.type_eval_memo = Dict[UInt64, TypeId]()
        self.active_type_evals = Set[TypeId]()
        self.type_eval_cycle_seen = False
        self.next_frame_seq = 1
        self.frame_ids = [UInt64(0)]
        self.frame_epochs = [UInt64(0)]
        self._frame_sig_stack = [
            Self._hash_frame_sig(
                UInt64(14695981039346656037), UInt64(0), UInt64(0)
            )
        ]
        self.local_conf_cache = Dict[LocalConformanceCacheKey, TriBool]()
        self.pe_eval_depth = 0

    def __init__(
        out self,
        var budget: EvalBudget,
        var assumptions: WhereAssumptionSet,
    ):
        self.budget = budget^
        self.frames = [ComptimeEnvFrame.root()]
        self.assumptions = assumptions^
        self.spec_buffers = List[List[SpecPendingDiag]]()
        self.spec_buffer_base = 0
        self.active_spec_stack = List[UInt32]()
        self.deferred_errors = List[DeferredBranchError]()
        self.deferred_branch_diags = List[List[SpecPendingDiag]]()
        self.struct_extract_is_name = Set[ParamExprId]()
        self.reflect_extras = List[ReflectQueryExtra]()
        self.bnb_state = _BoolNbQueryState()
        self.contra_state = _ContraQueryState()
        self.type_eval_epoch = 0
        self.type_eval_memo_epoch = 0
        self.type_eval_memo_assump_ver = self.assumptions.mutation_version
        self.type_eval_memo = Dict[UInt64, TypeId]()
        self.active_type_evals = Set[TypeId]()
        self.type_eval_cycle_seen = False
        self.next_frame_seq = 1
        self.frame_ids = [UInt64(0)]
        self.frame_epochs = [UInt64(0)]
        self._frame_sig_stack = [
            Self._hash_frame_sig(
                UInt64(14695981039346656037), UInt64(0), UInt64(0)
            )
        ]
        self.local_conf_cache = Dict[LocalConformanceCacheKey, TriBool]()
        self.pe_eval_depth = 0

    @staticmethod
    def _hash_frame_sig(
        prev: UInt64, frame_id: UInt64, epoch: UInt64
    ) -> UInt64:
        var h = (prev ^ frame_id) * 1099511628211
        h = (h ^ epoch) * 1099511628211
        return h

    def _recompute_frame_sigs_from(mut self, start_idx: Int):
        var i = start_idx
        if i < 0:
            i = 0
        while len(self._frame_sig_stack) < len(self.frame_epochs):
            self._frame_sig_stack.append(UInt64(0))
        while i < len(self.frame_epochs):
            var prev = self._frame_sig_stack[i - 1] if i > 0 else UInt64(
                14695981039346656037
            )
            var fid = self.frame_ids[i] if i < len(self.frame_ids) else UInt64(
                0
            )
            self._frame_sig_stack[i] = Self._hash_frame_sig(
                prev, fid, self.frame_epochs[i]
            )
            i += 1

    def current_env_sig(self) -> UInt64:
        var h = self._frame_sig_stack[len(self._frame_sig_stack) - 1] if len(
            self._frame_sig_stack
        ) > 0 else UInt64(14695981039346656037)
        h = (h ^ UInt64(len(self.frame_epochs))) * 1099511628211
        h = (h ^ self.assumptions.mutation_version) * 1099511628211
        return h

    def lookup_local_conf(
        self, target_decl: DeclId, trait_ref: TraitRefId, c_tid: TypeId
    ) -> Optional[TriBool]:
        if len(self.local_conf_cache) == 0:
            return None
        var k = LocalConformanceCacheKey(
            self.current_env_sig(), target_decl, trait_ref, c_tid
        )
        return self.local_conf_cache.find(k)

    def store_local_conf(
        mut self,
        target_decl: DeclId,
        trait_ref: TraitRefId,
        c_tid: TypeId,
        verdict: TriBool,
    ):
        if len(self.local_conf_cache) >= 8192:
            self.local_conf_cache.clear()
        var k = LocalConformanceCacheKey(
            self.current_env_sig(), target_decl, trait_ref, c_tid
        )
        self.local_conf_cache[k] = verdict

    def sync_type_eval_memo(mut self):
        if (
            self.type_eval_memo_epoch != self.type_eval_epoch
            or self.type_eval_memo_assump_ver
            != self.assumptions.mutation_version
        ):
            self.type_eval_memo.clear()
            self.type_eval_memo_epoch = self.type_eval_epoch
            self.type_eval_memo_assump_ver = self.assumptions.mutation_version

    def push_frame(mut self, isolated: Bool = False) -> Int:
        self.type_eval_epoch += 1
        self._ensure_root_frame()
        var parent_idx = UInt32(0xFFFF_FFFF) if isolated else UInt32(
            len(self.frames) - 1
        )
        var idx = len(self.frames)
        self.frames.append(
            ComptimeEnvFrame(
                parent_frame_idx=parent_idx,
                decl_slots=Dict[DeclId, PValue](),
                local_slots=Dict[UInt32, PValue](),
                shadowed_locals=Set[UInt32](),
            )
        )
        var fid = self.next_frame_seq
        self.next_frame_seq += 1
        self.frame_ids.append(fid)
        self.frame_epochs.append(UInt64(0))
        var prev = self._frame_sig_stack[len(self._frame_sig_stack) - 1] if len(
            self._frame_sig_stack
        ) > 0 else UInt64(14695981039346656037)
        self._frame_sig_stack.append(Self._hash_frame_sig(prev, fid, UInt64(0)))
        return idx

    def pop_frame(mut self, target_len: Int):
        var popped = False
        while len(self.frames) > target_len and len(self.frames) > 1:
            _ = self.frames.pop()
            if len(self.frame_epochs) > len(self.frames):
                _ = self.frame_epochs.pop()
            if len(self.frame_ids) > len(self.frames):
                _ = self.frame_ids.pop()
            if len(self._frame_sig_stack) > len(self.frames):
                _ = self._frame_sig_stack.pop()
            popped = True
        if popped:
            self.type_eval_epoch += 1

    def _ensure_root_frame(mut self):
        if len(self.frames) == 0:
            var fid = self.next_frame_seq
            self.next_frame_seq += 1
            self.frames.append(ComptimeEnvFrame.root())
            self.frame_ids.append(fid)
            self.frame_epochs.append(UInt64(0))
            var prev = self._frame_sig_stack[
                len(self._frame_sig_stack) - 1
            ] if len(self._frame_sig_stack) > 0 else UInt64(
                14695981039346656037
            )
            self._frame_sig_stack.append(
                Self._hash_frame_sig(prev, fid, UInt64(0))
            )

    def bind_decl(mut self, decl: DeclId, val: PValue):
        self.type_eval_epoch += 1
        self._ensure_root_frame()
        var top = len(self.frames) - 1
        self.frames[top].decl_slots[decl] = val
        if top < len(self.frame_epochs):
            self.frame_epochs[top] += 1
            self._recompute_frame_sigs_from(top)

    def lookup_decl(self, decl: DeclId) -> Optional[PValue]:
        var idx = len(self.frames) - 1
        while idx >= 0:
            if len(self.frames[idx].decl_slots) > 0:
                if case .some(val) = self.frames[idx].decl_slots.find(decl):
                    return val
            var p = self.frames[idx].parent_frame_idx
            if p == 0xFFFF_FFFF or Int(p) >= idx:
                break
            idx = Int(p)
        return None

    def bind_local(mut self, sym: UInt32, val: PValue):
        self.type_eval_epoch += 1
        self._ensure_root_frame()
        var top = len(self.frames) - 1
        self.frames[top].shadowed_locals.discard(sym)
        self.frames[top].local_slots[sym] = val
        if top < len(self.frame_epochs):
            self.frame_epochs[top] += 1
            self._recompute_frame_sigs_from(top)

    def shadow_local(mut self, sym: UInt32):
        self.type_eval_epoch += 1
        self._ensure_root_frame()
        var top = len(self.frames) - 1
        if sym in self.frames[top].local_slots:
            _ = self.frames[top].local_slots.pop(sym, default=PValue.none_val())
        self.frames[top].shadowed_locals.add(sym)
        if top < len(self.frame_epochs):
            self.frame_epochs[top] += 1
            self._recompute_frame_sigs_from(top)

    def update_local(mut self, sym: UInt32, val: PValue):
        self.type_eval_epoch += 1
        var idx = len(self.frames) - 1
        while idx >= 0:
            if len(self.frames[idx].local_slots) > 0:
                if sym in self.frames[idx].local_slots:
                    self.frames[idx].local_slots[sym] = val
                    if idx < len(self.frame_epochs):
                        self.frame_epochs[idx] += 1
                        self._recompute_frame_sigs_from(idx)
                    return
            if len(self.frames[idx].shadowed_locals) > 0:
                if sym in self.frames[idx].shadowed_locals:
                    break
            var p = self.frames[idx].parent_frame_idx
            if p == 0xFFFF_FFFF or Int(p) >= idx:
                break
            idx = Int(p)
        self.bind_local(sym, val)

    def lookup_local(self, sym: UInt32) -> Optional[PValue]:
        var idx = len(self.frames) - 1
        while idx >= 0:
            if len(self.frames[idx].local_slots) > 0:
                if case .some(val) = self.frames[idx].local_slots.find(sym):
                    return val
            if len(self.frames[idx].shadowed_locals) > 0:
                if sym in self.frames[idx].shadowed_locals:
                    return None
            var p = self.frames[idx].parent_frame_idx
            if p == 0xFFFF_FFFF or Int(p) >= idx:
                break
            idx = Int(p)
        return None

    def push_assumption_scope(mut self) -> AssumptionGuard:
        self.type_eval_epoch += 1
        self.bnb_state.clear_for_assumptions()
        return self.assumptions.push_assumption_scope()

    def pop_assumption_scope(mut self, scope_guard: AssumptionGuard):
        self.type_eval_epoch += 1
        self.assumptions.pop_assumption_scope(scope_guard)
        self.bnb_state.clear_for_assumptions()

    def _emit_diag(
        mut self,
        mut diag_engine: DiagnosticEngine,
        code: String,
        span: FileSpan,
        message: String,
    ) -> DiagId:
        """Acquires every DiagId from DiagnosticEngine (Rule E1); inside speculative
        evaluation, reserves an uncommitted DiagId until committed or discarded.
        """
        if len(self.active_spec_stack) > 0:
            var did = diag_engine.reserve_speculative(code, span, message)
            var top_idx = Int(
                self.active_spec_stack[len(self.active_spec_stack) - 1]
            )
            self.spec_buffers[top_idx].append(
                SpecPendingDiag(did, code, span, message)
            )
            return did
        return diag_engine.emit(code, span, message)

    def _spec_local_idx(self, tok: SpecToken) -> Int:
        if tok.buffer_idx < self.spec_buffer_base:
            return -1
        var local_idx = Int(tok.buffer_idx - self.spec_buffer_base)
        if local_idx >= len(self.spec_buffers):
            return -1
        return local_idx

    def begin_speculative_diags(mut self) -> SpecToken:
        var local_idx = UInt32(len(self.spec_buffers))
        self.spec_buffers.append(List[SpecPendingDiag]())
        self.active_spec_stack.append(local_idx)
        return SpecToken(self.spec_buffer_base + local_idx)

    def _maybe_clear_spec_buffers(mut self):
        if len(self.active_spec_stack) != 0:
            return
        for i in range(len(self.spec_buffers)):
            if len(self.spec_buffers[i]) > 0:
                return
        self.spec_buffer_base += UInt32(len(self.spec_buffers))
        self.spec_buffers.clear()

    def clear_idle_spec_buffers(mut self):
        if len(self.active_spec_stack) != 0:
            return
        self.spec_buffer_base += UInt32(len(self.spec_buffers))
        self.spec_buffers.clear()

    def end_speculative_diags(
        mut self,
        tok: SpecToken,
        mut diag_engine: DiagnosticEngine,
        commit: Bool = False,
    ):
        var local_idx = self._spec_local_idx(tok)
        if local_idx >= 0:
            var target = UInt32(local_idx)
            var found_pos = -1
            for i in range(len(self.active_spec_stack) - 1, -1, -1):
                if self.active_spec_stack[i] == target:
                    found_pos = i
                    break
            if found_pos >= 0:
                _ = self.active_spec_stack.pop(found_pos)
        if commit:
            self.commit_speculative_diags(tok, diag_engine)
        self._maybe_clear_spec_buffers()

    def commit_speculative_diags(
        mut self, tok: SpecToken, mut diag_engine: DiagnosticEngine
    ):
        var idx = self._spec_local_idx(tok)
        if idx < 0:
            return
        if len(self.active_spec_stack) > 0:
            var dst_idx = Int(
                self.active_spec_stack[len(self.active_spec_stack) - 1]
            )
            for i in range(len(self.spec_buffers[idx])):
                self.spec_buffers[dst_idx].append(
                    self.spec_buffers[idx][i].copy()
                )
        else:
            for i in range(len(self.spec_buffers[idx])):
                diag_engine.commit_speculative(
                    self.spec_buffers[idx][i].diag_id
                )
        self.spec_buffers[idx].clear()
        self._maybe_clear_spec_buffers()

    def discard_speculative_diags(
        mut self, tok: SpecToken, mut diag_engine: DiagnosticEngine
    ):
        var idx = self._spec_local_idx(tok)
        if idx < 0:
            return
        for i in range(len(self.spec_buffers[idx])):
            diag_engine.discard_speculative(self.spec_buffers[idx][i].diag_id)
        self.spec_buffers[idx].clear()
        self._maybe_clear_spec_buffers()

    def end_speculative_diags_commit_matching(
        mut self,
        tok: SpecToken,
        mut diag_engine: DiagnosticEngine,
        match_code: String,
    ) -> Optional[DiagId]:
        var idx = self._spec_local_idx(tok)
        if idx < 0:
            return None
        var target = UInt32(idx)
        var found_pos = -1
        for i in range(len(self.active_spec_stack) - 1, -1, -1):
            if self.active_spec_stack[i] == target:
                found_pos = i
                break
        if found_pos >= 0:
            _ = self.active_spec_stack.pop(found_pos)
        var first_committed: Optional[DiagId] = None
        for i in range(len(self.spec_buffers[idx])):
            var entry = self.spec_buffers[idx][i].copy()
            if entry.code == match_code:
                if not first_committed:
                    first_committed = entry.diag_id
                if len(self.active_spec_stack) > 0:
                    var dst_idx = Int(
                        self.active_spec_stack[len(self.active_spec_stack) - 1]
                    )
                    self.spec_buffers[dst_idx].append(entry^)
                else:
                    diag_engine.commit_speculative(entry.diag_id)
            else:
                diag_engine.discard_speculative(entry.diag_id)
        self.spec_buffers[idx].clear()
        self._maybe_clear_spec_buffers()
        return first_committed

    def record_deferred_branch_error(
        mut self, var err: DeferredBranchError, tok: SpecToken
    ):
        self.deferred_errors.append(err^)
        var idx = self._spec_local_idx(tok)
        if idx >= 0:
            self.deferred_branch_diags.append(self.spec_buffers[idx].copy())
            self.spec_buffers[idx].clear()
            self._maybe_clear_spec_buffers()
        else:
            self.deferred_branch_diags.append(List[SpecPendingDiag]())

    def commit_deferred_branch_errors(
        mut self,
        select_expr: ParamExprId,
        is_true_arm: Bool,
        mut diag_engine: DiagnosticEngine,
    ) -> Optional[DiagId]:
        var first_diag: Optional[DiagId] = None
        for i in range(len(self.deferred_errors)):
            ref derr = self.deferred_errors[i]
            if (
                derr.select_expr == select_expr
                and derr.is_true_arm == is_true_arm
            ):
                diag_engine.commit_speculative(derr.diag_id)
                if not first_diag:
                    first_diag = derr.diag_id
                if i < len(self.deferred_branch_diags):
                    for j in range(len(self.deferred_branch_diags[i])):
                        diag_engine.commit_speculative(
                            self.deferred_branch_diags[i][j].diag_id
                        )
        return first_diag


def materialize_decl_with_cycle_guard(
    mut dm: DeclMaterializer,
    mut diag: DiagnosticEngine,
    decl: DeclId,
    use_site: FileSpan,
    mut ctx: EvalContext,
) raises -> Optional[DiagId]:
    """Resolves declaration signature while guarding ActiveDeclStack cycles cleanly.
    """
    if not decl.is_valid() or Int(decl.raw) >= Int(dm.arenas.decls.count()):
        return None
    var entry = dm.arenas.decls.get_entry(decl).copy()
    if entry.is_erroneous:
        return entry.primary_diag
    if dm.active_decls.contains(decl):
        if entry.source_kind == DeclOriginSource.mojo_source:
            var did = dm._emit_cycle_diagnostic(diag, decl, entry, use_site)
            _ = dm._poison_decl_signature(decl, did)
            return did
        return None
    _ = dm.resolve_decl_signature(diag, decl, use_site)
    var updated = dm.arenas.decls.get_entry(decl).copy()
    if updated.is_erroneous:
        return updated.primary_diag
    return None


def _rebuild_eq_root_peers(
    assumptions: WhereAssumptionSet, mut state: _BoolNbQueryState
):
    state.eq_root_peers.clear()
    for entry in assumptions.eq_parent.items():
        var root = assumptions.find_eq_root(entry.key)
        ref bucket = state.eq_root_peers.setdefault(root, List[ParamExprId]())
        if root not in bucket:
            bucket.append(root)
        if entry.key not in bucket:
            bucket.append(entry.key)


def _bool_memo_key(eid: ParamExprId, is_root: Bool) -> UInt64:
    return (UInt64(eid.raw) << 1) | (UInt64(1) if is_root else UInt64(0))


def _same_expr_or_const(
    ctx: EvalContext,
    expr_store: ParamExprStore,
    a: ParamExprId,
    b: ParamExprId,
) -> Bool:
    if a == b or ctx.assumptions.find_eq_root(
        a
    ) == ctx.assumptions.find_eq_root(b):
        return True
    if case .some(va) = expr_store._as_int_val(a):
        if case .some(vb) = expr_store._as_int_val(b):
            return va[0] == vb[0]
    return False


def _prove_rel_from_fact_pair(
    op: ParamOpCode,
    fop: ParamOpCode,
    is_negated: Bool,
    is_flipped: Bool,
    may_float: Bool = False,
) -> TriBool:
    var eff = fop
    if is_negated:
        if fop == ParamOpCode.lt:
            if may_float:
                return TriBool.unknown
            eff = ParamOpCode.ge
        elif fop == ParamOpCode.le:
            if may_float:
                return TriBool.unknown
            eff = ParamOpCode.gt
        elif fop == ParamOpCode.gt:
            if may_float:
                return TriBool.unknown
            eff = ParamOpCode.le
        elif fop == ParamOpCode.ge:
            if may_float:
                return TriBool.unknown
            eff = ParamOpCode.lt
        elif fop == ParamOpCode.eq:
            eff = ParamOpCode.ne
        elif fop == ParamOpCode.ne:
            eff = ParamOpCode.eq
        else:
            return TriBool.unknown
    if is_flipped:
        if eff == ParamOpCode.lt:
            eff = ParamOpCode.gt
        elif eff == ParamOpCode.gt:
            eff = ParamOpCode.lt
        elif eff == ParamOpCode.le:
            eff = ParamOpCode.ge
        elif eff == ParamOpCode.ge:
            eff = ParamOpCode.le
    if eff == op:
        return TriBool.yes
    if eff == ParamOpCode.lt:
        if op == ParamOpCode.le or op == ParamOpCode.ne:
            return TriBool.yes
        if op == ParamOpCode.ge or op == ParamOpCode.gt or op == ParamOpCode.eq:
            return TriBool.no
    elif eff == ParamOpCode.gt:
        if op == ParamOpCode.ge or op == ParamOpCode.ne:
            return TriBool.yes
        if op == ParamOpCode.le or op == ParamOpCode.lt or op == ParamOpCode.eq:
            return TriBool.no
    elif eff == ParamOpCode.le:
        if op == ParamOpCode.gt:
            return TriBool.no
    elif eff == ParamOpCode.ge:
        if op == ParamOpCode.lt:
            return TriBool.no
    elif eff == ParamOpCode.eq:
        if op == ParamOpCode.le or op == ParamOpCode.ge:
            return TriBool.yes
        if op == ParamOpCode.lt or op == ParamOpCode.gt or op == ParamOpCode.ne:
            return TriBool.no
    elif eff == ParamOpCode.ne:
        if op == ParamOpCode.eq:
            return TriBool.no
    return TriBool.unknown


def _merge_sop_terms_by_eq_root(
    assumptions: WhereAssumptionSet, terms: List[_SopTerm]
) -> List[_SopTerm]:
    var out = List[_SopTerm]()
    for i in range(len(terms)):
        var t = terms[i]
        if t.coeff == 0 or not t.base.is_valid():
            continue
        var root = assumptions.find_eq_root(t.base)
        var found = False
        for j in range(len(out)):
            if out[j].base == root:
                if case .some(sum) = _checked_add(out[j].coeff, t.coeff):
                    out[j] = _SopTerm(sum, root)
                found = True
                break
        if not found:
            out.append(_SopTerm(t.coeff, root))
    var nz = List[_SopTerm]()
    for i in range(len(out)):
        if out[i].coeff != 0:
            nz.append(out[i])
    return nz^


@fieldwise_init
struct IntInterval(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Sound integer interval [lo, hi] with unbounded +/-infinity ends."""

    var has_lo: Bool
    var lo: Int64
    var has_hi: Bool
    var hi: Int64

    @staticmethod
    def unbounded() -> Self:
        return Self(False, Int64.min, False, Int64.max)

    @staticmethod
    def point(v: Int64) -> Self:
        return Self(True, v, True, v)

    def is_empty(self) -> Bool:
        return self.has_lo and self.has_hi and self.lo > self.hi

    def add(self, other: Self) -> Self:
        var nl = False
        var lo_v = Int64.min
        if self.has_lo and other.has_lo:
            if case .some(s) = _checked_add(self.lo, other.lo):
                nl = True
                lo_v = s
        var nh = False
        var hi_v = Int64.max
        if self.has_hi and other.has_hi:
            if case .some(s) = _checked_add(self.hi, other.hi):
                nh = True
                hi_v = s
        return Self(nl, lo_v, nh, hi_v)

    def neg(self) -> Self:
        var nl = False
        var lo_v = Int64.min
        if self.has_hi:
            if case .some(v) = _checked_neg(self.hi):
                nl = True
                lo_v = v
        var nh = False
        var hi_v = Int64.max
        if self.has_lo:
            if case .some(v) = _checked_neg(self.lo):
                nh = True
                hi_v = v
        return Self(nl, lo_v, nh, hi_v)

    def sub(self, other: Self) -> Self:
        return self.add(other.neg())

    def mul_const(self, c: Int64) -> Self:
        if c == 0:
            return Self.point(0)
        if c > 0:
            var nl = False
            var lo_v = Int64.min
            if self.has_lo:
                if case .some(p) = _checked_mul(self.lo, c):
                    nl = True
                    lo_v = p
            var nh = False
            var hi_v = Int64.max
            if self.has_hi:
                if case .some(p) = _checked_mul(self.hi, c):
                    nh = True
                    hi_v = p
            return Self(nl, lo_v, nh, hi_v)
        var nl = False
        var lo_v = Int64.min
        if self.has_hi:
            if case .some(p) = _checked_mul(self.hi, c):
                nl = True
                lo_v = p
        var nh = False
        var hi_v = Int64.max
        if self.has_lo:
            if case .some(p) = _checked_mul(self.lo, c):
                nh = True
                hi_v = p
        return Self(nl, lo_v, nh, hi_v)

    def floordiv_pos(self, d: Int64) -> Self:
        if d <= 0:
            return Self.unbounded()
        var nl = False
        var lo_v = Int64.min
        if self.has_lo:
            if case .some(q) = _checked_floordiv(self.lo, d):
                nl = True
                lo_v = q
        var nh = False
        var hi_v = Int64.max
        if self.has_hi:
            if case .some(q) = _checked_floordiv(self.hi, d):
                nh = True
                hi_v = q
        return Self(nl, lo_v, nh, hi_v)

    def ceildiv_pos(self, d: Int64) -> Self:
        if d <= 0:
            return Self.unbounded()
        var nl = False
        var lo_v = Int64.min
        if self.has_lo:
            if case .some(q) = _checked_ceildiv(self.lo, d):
                nl = True
                lo_v = q
        var nh = False
        var hi_v = Int64.max
        if self.has_hi:
            if case .some(q) = _checked_ceildiv(self.hi, d):
                nh = True
                hi_v = q
        return Self(nl, lo_v, nh, hi_v)

    def min_with(self, other: Self) -> Self:
        var nl = self.has_lo and other.has_lo
        var lo_v = self.lo if (not nl or self.lo < other.lo) else other.lo
        var nh = self.has_hi or other.has_hi
        var hi_v = Int64.max
        if self.has_hi and other.has_hi:
            hi_v = self.hi if self.hi < other.hi else other.hi
        elif self.has_hi:
            hi_v = self.hi
        elif other.has_hi:
            hi_v = other.hi
        return Self(nl, lo_v, nh, hi_v)

    def max_with(self, other: Self) -> Self:
        var nh = self.has_hi and other.has_hi
        var hi_v = self.hi if (not nh or self.hi > other.hi) else other.hi
        var nl = self.has_lo or other.has_lo
        var lo_v = Int64.min
        if self.has_lo and other.has_lo:
            lo_v = self.lo if self.lo > other.lo else other.lo
        elif self.has_lo:
            lo_v = self.lo
        elif other.has_lo:
            lo_v = other.lo
        return Self(nl, lo_v, nh, hi_v)

    def proves_rel_zero(self, op: ParamOpCode) -> TriBool:
        if self.is_empty():
            return TriBool.unknown
        if op == ParamOpCode.gt:
            if self.has_lo and self.lo > 0:
                return TriBool.yes
            if self.has_hi and self.hi <= 0:
                return TriBool.no
        elif op == ParamOpCode.ge:
            if self.has_lo and self.lo >= 0:
                return TriBool.yes
            if self.has_hi and self.hi < 0:
                return TriBool.no
        elif op == ParamOpCode.lt:
            if self.has_hi and self.hi < 0:
                return TriBool.yes
            if self.has_lo and self.lo >= 0:
                return TriBool.no
        elif op == ParamOpCode.le:
            if self.has_hi and self.hi <= 0:
                return TriBool.yes
            if self.has_lo and self.lo > 0:
                return TriBool.no
        elif op == ParamOpCode.eq:
            if self.has_lo and self.has_hi and self.lo == 0 and self.hi == 0:
                return TriBool.yes
            if (self.has_lo and self.lo > 0) or (self.has_hi and self.hi < 0):
                return TriBool.no
        elif op == ParamOpCode.ne:
            if self.has_lo and self.has_hi and self.lo == 0 and self.hi == 0:
                return TriBool.no
            if (self.has_lo and self.lo > 0) or (self.has_hi and self.hi < 0):
                return TriBool.yes
        return TriBool.unknown


def _atomic_expr_interval(
    eid: ParamExprId,
    ctx: EvalContext,
    expr_store: ParamExprStore,
    depth: Int,
) -> IntInterval:
    if (
        not eid.is_valid()
        or Int(eid.raw) >= len(expr_store.nodes)
        or depth > 16
    ):
        return IntInterval.unbounded()
    if case .some(iv) = expr_store._as_int_val(eid):
        return IntInterval.point(iv[0])
    var root = ctx.assumptions.find_eq_root(eid)
    var best = IntInterval.unbounded()
    if case .some(fact) = ctx.assumptions.int_facts.find(root):
        if not fact.is_contradictory():
            best = IntInterval(
                fact.has_lower,
                fact.lower_inclusive,
                fact.has_upper,
                fact.upper_inclusive,
            )
    if case .some(fv) = ctx.assumptions.fixed_values.find(eid):
        if case .int_val(fiv, _) = fv:
            return IntInterval.point(fiv)
    if case .param_decl_ref(did, _) = expr_store.nodes[Int(eid.raw)]:
        if case .some(dv) = ctx.lookup_decl(did):
            if case .int_val(div, _) = dv:
                return IntInterval.point(div)
    if case .param_op(op, span, _) = expr_store.nodes[Int(eid.raw)]:
        var args = expr_store._snapshot_args(span)
        if len(args) == 2:
            if op == ParamOpCode.floordiv or op == ParamOpCode.floor_div_s:
                if case .some(dv) = expr_store._as_int_val(args[1]):
                    if dv[0] > 0:
                        var iv_a = compute_expr_interval(
                            args[0], ctx, expr_store, depth + 1
                        )
                        var q_iv = iv_a.floordiv_pos(dv[0])
                        return _intersect_intervals(best, q_iv)
            elif op == ParamOpCode.ceildiv or op == ParamOpCode.ceil_div_s:
                if case .some(dv) = expr_store._as_int_val(args[1]):
                    if dv[0] > 0:
                        var iv_a = compute_expr_interval(
                            args[0], ctx, expr_store, depth + 1
                        )
                        var q_iv = iv_a.ceildiv_pos(dv[0])
                        return _intersect_intervals(best, q_iv)
            elif op == ParamOpCode.mod:
                if case .some(dv) = expr_store._as_int_val(args[1]):
                    var d = dv[0]
                    if d > 0:
                        var mod_iv = IntInterval(True, 0, True, d - 1)
                        var a_iv = compute_expr_interval(
                            args[0], ctx, expr_store, depth + 1
                        )
                        if (
                            a_iv.has_lo
                            and a_iv.lo >= 0
                            and a_iv.has_hi
                            and a_iv.hi < d
                        ):
                            mod_iv = a_iv
                        var a_root = ctx.assumptions.find_eq_root(args[0])
                        if case .some(afact) = ctx.assumptions.int_facts.find(
                            a_root
                        ):
                            for mi in range(len(afact.mod_constraints)):
                                var mc = afact.mod_constraints[mi]
                                if mc.divisor % d == 0:
                                    var rem = _norm_mod(mc.rem, d)
                                    mod_iv = IntInterval.point(rem)
                                    break
                        return _intersect_intervals(best, mod_iv)
            elif op == ParamOpCode.min:
                var a_iv = compute_expr_interval(
                    args[0], ctx, expr_store, depth + 1
                )
                var b_iv = compute_expr_interval(
                    args[1], ctx, expr_store, depth + 1
                )
                return _intersect_intervals(best, a_iv.min_with(b_iv))
            elif op == ParamOpCode.max:
                var a_iv = compute_expr_interval(
                    args[0], ctx, expr_store, depth + 1
                )
                var b_iv = compute_expr_interval(
                    args[1], ctx, expr_store, depth + 1
                )
                return _intersect_intervals(best, a_iv.max_with(b_iv))
    return best


def _intersect_intervals(a: IntInterval, b: IntInterval) -> IntInterval:
    var hl = a.has_lo or b.has_lo
    var lv = Int64.min
    if a.has_lo and b.has_lo:
        lv = a.lo if a.lo > b.lo else b.lo
    elif a.has_lo:
        lv = a.lo
    elif b.has_lo:
        lv = b.lo
    var hh = a.has_hi or b.has_hi
    var hv = Int64.max
    if a.has_hi and b.has_hi:
        hv = a.hi if a.hi < b.hi else b.hi
    elif a.has_hi:
        hv = a.hi
    elif b.has_hi:
        hv = b.hi
    return IntInterval(hl, lv, hh, hv)


def compute_expr_interval(
    eid: ParamExprId,
    ctx: EvalContext,
    expr_store: ParamExprStore,
    depth: Int = 0,
) -> IntInterval:
    if (
        not eid.is_valid()
        or Int(eid.raw) >= len(expr_store.nodes)
        or depth > 16
    ):
        return IntInterval.unbounded()
    var terms = List[_SopTerm]()
    var const_tail: Int64 = 0
    if not expr_store._collect_sop_terms(eid, 1, terms, const_tail):
        return _atomic_expr_interval(eid, ctx, expr_store, depth)
    var merged = _merge_sop_terms_by_eq_root(ctx.assumptions, terms)
    if len(merged) == 0:
        return IntInterval.point(const_tail)
    var acc = IntInterval.point(const_tail)
    for i in range(len(merged)):
        var t = merged[i]
        var t_iv = _atomic_expr_interval(t.base, ctx, expr_store, depth + 1)
        acc = acc.add(t_iv.mul_const(t.coeff))
    return acc


def compute_affine_diff_interval(
    lhs: ParamExprId,
    rhs: ParamExprId,
    ctx: EvalContext,
    expr_store: ParamExprStore,
) -> IntInterval:
    var terms = List[_SopTerm]()
    var const_tail: Int64 = 0
    if expr_store._collect_sop_terms(
        lhs, 1, terms, const_tail
    ) and expr_store._collect_sop_terms(rhs, -1, terms, const_tail):
        var merged = _merge_sop_terms_by_eq_root(ctx.assumptions, terms)
        if len(merged) == 0:
            return IntInterval.point(const_tail)
        var acc = IntInterval.point(const_tail)
        for i in range(len(merged)):
            var t = merged[i]
            var t_iv = _atomic_expr_interval(t.base, ctx, expr_store, 0)
            acc = acc.add(t_iv.mul_const(t.coeff))
        return acc
    var l_iv = compute_expr_interval(lhs, ctx, expr_store, 0)
    var r_iv = compute_expr_interval(rhs, ctx, expr_store, 0)
    return l_iv.sub(r_iv)


def prove_affine_mod_eq(
    expr: ParamExprId,
    divisor: Int64,
    rem: Int64,
    ctx: EvalContext,
    expr_store: ParamExprStore,
) -> TriBool:
    """Proves or refutes `expr % divisor == rem` using SOP decomposition, CRT constraints, and partial gcd.
    """
    if (
        divisor <= 0
        or not expr.is_valid()
        or Int(expr.raw) >= len(expr_store.nodes)
    ):
        return TriBool.unknown
    if rem < 0 or rem >= divisor:
        return TriBool.no
    var norm_target = rem
    var terms = List[_SopTerm]()
    var const_tail: Int64 = 0
    if not expr_store._collect_sop_terms(expr, 1, terms, const_tail):
        var r = ctx.assumptions.find_eq_root(expr)
        if case .some(fact) = ctx.assumptions.int_facts.find(r):
            return fact.proves_mod_eq(divisor, norm_target)
        return TriBool.unknown
    var merged = _merge_sop_terms_by_eq_root(ctx.assumptions, terms)
    var known_rem = _norm_mod(const_tail, divisor)
    var all_known = True
    var partial_g = divisor

    for i in range(len(merged)):
        var t = merged[i]
        var c_mod = _norm_mod(t.coeff, divisor)
        if c_mod == 0:
            continue
        var resolved_term = False
        var r = ctx.assumptions.find_eq_root(t.base)
        if case .some(fact) = ctx.assumptions.int_facts.find(r):
            if fact.is_contradictory():
                return TriBool.unknown
            if case .some(v) = fact.try_get_constant():
                var contrib = _mul_mod_i64(c_mod, v, divisor)
                known_rem = _norm_mod(known_rem + contrib, divisor)
                resolved_term = True
            else:
                var req_div = divisor // _gcd_i64(divisor, c_mod)
                for mi in range(len(fact.mod_constraints)):
                    var mc = fact.mod_constraints[mi]
                    if mc.divisor > 0 and (mc.divisor % req_div) == 0:
                        var contrib = _mul_mod_i64(c_mod, mc.rem, divisor)
                        known_rem = _norm_mod(known_rem + contrib, divisor)
                        resolved_term = True
                        break
        if not resolved_term:
            if case .some(fv) = ctx.assumptions.fixed_values.find(t.base):
                if case .int_val(fiv, _) = fv:
                    var contrib = _mul_mod_i64(c_mod, fiv, divisor)
                    known_rem = _norm_mod(known_rem + contrib, divisor)
                    resolved_term = True
        if not resolved_term:
            var best_g: Int64 = 1
            var best_rem: Int64 = 0
            if case .some(fact) = ctx.assumptions.int_facts.find(r):
                for mi in range(len(fact.mod_constraints)):
                    var mc = fact.mod_constraints[mi]
                    if mc.divisor > 0:
                        var g_mc = _gcd_i64(divisor, c_mod * mc.divisor)
                        if g_mc > best_g:
                            best_g = g_mc
                            best_rem = _mul_mod_i64(c_mod, mc.rem, divisor)
            all_known = False
            if best_g > 1:
                known_rem = _norm_mod(known_rem + best_rem, divisor)
                partial_g = _gcd_i64(partial_g, best_g)
            else:
                partial_g = _gcd_i64(partial_g, c_mod)

    if all_known:
        return TriBool.yes if known_rem == norm_target else TriBool.no
    if partial_g > 1:
        if _norm_mod(known_rem, partial_g) != _norm_mod(norm_target, partial_g):
            return TriBool.no
    return TriBool.unknown


def prove_affine_rem_s_eq(
    expr: ParamExprId,
    divisor: Int64,
    rem: Int64,
    ctx: EvalContext,
    expr_store: ParamExprStore,
) -> TriBool:
    """Proves or refutes `expr rem_s divisor == rem` using truncating sign and modular constraints.
    """
    if (
        divisor <= 0
        or not expr.is_valid()
        or Int(expr.raw) >= len(expr_store.nodes)
    ):
        return TriBool.unknown
    if rem <= -divisor or rem >= divisor:
        return TriBool.no
    if rem == 0:
        return prove_affine_mod_eq(expr, divisor, 0, ctx, expr_store)
    var mod_v = prove_affine_mod_eq(
        expr, divisor, _norm_mod(rem, divisor), ctx, expr_store
    )
    var iv = compute_expr_interval(expr, ctx, expr_store, 0)
    if rem < 0:
        if (iv.has_lo and iv.lo >= 0) or mod_v == TriBool.no:
            return TriBool.no
        if iv.has_hi and iv.hi <= -1 and mod_v == TriBool.yes:
            return TriBool.yes
        return TriBool.unknown
    if (iv.has_hi and iv.hi <= 0) or mod_v == TriBool.no:
        return TriBool.no
    if iv.has_lo and iv.lo >= 1 and mod_v == TriBool.yes:
        return TriBool.yes
    return TriBool.unknown


def _type_id_may_be_float(
    tid: TypeId, type_arena: TypeArena, expr_store: ParamExprStore
) -> Bool:
    if not tid.is_valid():
        return False
    var ct = type_arena.resolve_canonical(tid)
    if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
        return False
    match type_arena.get(ct).kind:
        case .pop_float_literal_type() | .non_struct_type():
            return True
        case .mlir_opaque_type(sym):
            return StringInterner.is_float_mlir_sym(sym)
        case .simd_type(dt_e, _):
            if case .some(fpv) = _unwrap_param_expr_to_value(dt_e, expr_store):
                if case .some(dt) = _unwrap_builtin_dtype_scalar(
                    fpv, type_arena, expr_store
                ):
                    return (dt & 0x40) != 0 or (dt >= 6 and dt <= 9)
            return True
        case .struct_type(_, pspan):
            var pv = type_arena.param_slice_view(pspan)
            for i in range(len(pv)):
                if case .some(fpv) = _unwrap_param_expr_to_value(
                    pv[i], expr_store
                ):
                    if case .some(dt) = _unwrap_builtin_dtype_scalar(
                        fpv, type_arena, expr_store
                    ):
                        if (dt & 0x40) != 0 or (dt >= 6 and dt <= 9):
                            return True
                if expr_store._may_be_float(pv[i]):
                    return True
            return False
        case _:
            return False


def _expr_may_be_float(
    pid: ParamExprId, type_arena: TypeArena, expr_store: ParamExprStore
) -> Bool:
    if expr_store._may_be_float(pid):
        return True
    if not pid.is_valid() or Int(pid.raw) >= len(expr_store.nodes):
        return False
    match expr_store.nodes[Int(pid.raw)]:
        case .param_decl_ref(_, tid) | .param_index_ref(_, _, tid) | .param_op(
            _, _, tid
        ) | .apply(_, _, tid) | .struct_extract(
            _, _, tid
        ) | .struct_extract_named(
            _, _, tid
        ):
            return _type_id_may_be_float(tid, type_arena, expr_store)
        case .value(pv):
            match pv:
                case .int_val(_, tid) | .struct_val(tid, _) | .enum_val(
                    tid, _, _
                ) | .simd_val(_, tid):
                    return _type_id_may_be_float(tid, type_arena, expr_store)
                case .symbolic_param_expr(inner):
                    return _expr_may_be_float(inner, type_arena, expr_store)
                case _:
                    return False
        case .quote_node(inner):
            return _expr_may_be_float(inner, type_arena, expr_store)
        case _:
            return False


def _extract_concrete_bool_from_pval(
    pv: PValue,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
) -> Optional[Bool]:
    """Extracts a concrete `Bool` from `.bool_val(b)`, `.int_val(iv, i1)`,
    or a 1-field `Bool` `.struct_val(_, [bool_val | i1 int_val])`."""
    match pv:
        case .bool_val(b):
            return b
        case .none_val():
            return False
        case .type_val(nt) | .singleton_val(nt):
            var ntc = type_arena.resolve_canonical(nt)
            if ntc.is_valid() and Int(ntc.raw) < Int(type_arena.count()):
                if case .none_type() = type_arena.get(ntc).kind:
                    return False
        case .int_val(iv, itid):
            var ic = type_arena.resolve_canonical(itid)
            if ic.is_valid() and Int(ic.raw) < Int(type_arena.count()):
                if case .mlir_int_type(bw, _) = type_arena.get(ic).kind:
                    if bw == 1:
                        return iv != 0
        case .struct_val(sv_tid, fsp):
            if (
                type_arena.is_std_bool_type(sv_tid)
                and fsp.count == 1
                and Int(fsp.start) < len(expr_store.arg_pool)
            ):
                var fp = expr_store.arg_pool[Int(fsp.start)]
                if fp.is_valid() and Int(fp.raw) < len(expr_store.nodes):
                    if case .value(fpv) = expr_store.nodes[Int(fp.raw)]:
                        match fpv:
                            case .bool_val(fb):
                                return fb
                            case .int_val(fiv, fitid):
                                var fic = type_arena.resolve_canonical(fitid)
                                if fic.is_valid() and Int(fic.raw) < Int(
                                    type_arena.count()
                                ):
                                    if case .mlir_int_type(
                                        fbw, _
                                    ) = type_arena.get(fic).kind:
                                        if fbw == 1:
                                            return fiv != 0
                            case _:
                                pass
        case _:
            pass
    return None


def _prove_bool_expr_ast_local(
    mut ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    eid: ParamExprId,
    mut active_ast: Set[ParamExprId],
) -> Tuple[TriBool, Bool]:
    """Evaluates a ParamExprId boolean verdict recursively on AST + assumptions without peer cycling.
    Returns (verdict, hit_ast_cycle).
    """
    if not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return (TriBool.unknown, False)
    if eid in active_ast:
        return (TriBool.unknown, True)
    active_ast.add(eid)

    var hit_cycle = False
    var verdict = TriBool.unknown
    var node = expr_store.nodes[Int(eid.raw)]

    match node:
        case .value(pv):
            if case .some(cb) = _extract_concrete_bool_from_pval(
                pv, type_arena, expr_store
            ):
                verdict = TriBool.yes if cb else TriBool.no
            elif case .symbolic_param_expr(inner) = pv:
                var r = _prove_bool_expr_ast_local(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    inner,
                    active_ast,
                )
                verdict = r[0]
                hit_cycle = r[1]

        case .param_decl_ref(decl_id, _):
            if case .some(bound_pv) = ctx.lookup_decl(decl_id):
                if case .some(cb) = _extract_concrete_bool_from_pval(
                    bound_pv, type_arena, expr_store
                ):
                    verdict = TriBool.yes if cb else TriBool.no

        case .type_conforms_to_trait(target_e, tref):
            var handled_list = False
            var list_pv: Optional[PValue] = None
            if target_e.is_valid() and Int(target_e.raw) < len(
                expr_store.nodes
            ):
                if case .value(pv) = expr_store.nodes[Int(target_e.raw)]:
                    if case .param_list_val(_, _) = pv:
                        list_pv = pv
                elif case .param_decl_ref(did, _) = expr_store.nodes[
                    Int(target_e.raw)
                ]:
                    if case .some(dpv) = ctx.lookup_decl(did):
                        if case .param_list_val(_, _) = dpv:
                            list_pv = dpv
            if not list_pv:
                if case .some(fpv) = ctx.assumptions.fixed_values.find(
                    target_e
                ):
                    if case .param_list_val(_, _) = fpv:
                        list_pv = fpv
            if case .some(lpv) = list_pv:
                if case .param_list_val(_, elems_span) = lpv:
                    handled_list = True
                    var elems = expr_store._snapshot_args(elems_span)
                    var acc = TriBool.yes
                    for ei in range(len(elems)):
                        var ev = ctx.assumptions.conforms_under_assumptions(
                            elems[ei], tref, trait_arena
                        )
                        acc = acc.logical_and(ev)
                        if acc == TriBool.no:
                            break
                    verdict = acc
            if not handled_list:
                verdict = ctx.assumptions.conforms_under_assumptions(
                    target_e, tref, trait_arena
                )

        case .origin_eq(oa, ob):
            var o_res = unify_origins(ctx, origin_arena, expr_store, oa, ob)
            verdict = o_res

        case .param_identical(args_span):
            var args = expr_store._snapshot_args(args_span)
            if len(args) <= 1:
                verdict = TriBool.yes
            else:
                var all_same = True
                var any_neg = False
                var first = args[0]
                for i in range(1, len(args)):
                    if not ctx.assumptions.are_identical_under_assumptions(
                        first, args[i]
                    ):
                        all_same = False
                    if ctx.assumptions.is_negated_identical(first, args[i]):
                        any_neg = True
                if all_same:
                    verdict = TriBool.yes
                elif any_neg:
                    verdict = TriBool.no

        case .param_op(op, args_span, _):
            var args = expr_store._snapshot_args(args_span)
            if op == ParamOpCode.logical_not and len(args) == 1:
                var inner_r = _prove_bool_expr_ast_local(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    args[0],
                    active_ast,
                )
                hit_cycle = inner_r[1]
                verdict = inner_r[0].logical_not()
            elif op == ParamOpCode.logical_and and len(args) == 2:
                var lr = _prove_bool_expr_ast_local(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    args[0],
                    active_ast,
                )
                var rr = _prove_bool_expr_ast_local(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    args[1],
                    active_ast,
                )
                hit_cycle = lr[1] or rr[1]
                verdict = lr[0].logical_and(rr[0])
            elif op == ParamOpCode.logical_or and len(args) == 2:
                var lr = _prove_bool_expr_ast_local(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    args[0],
                    active_ast,
                )
                var rr = _prove_bool_expr_ast_local(
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    trait_arena,
                    args[1],
                    active_ast,
                )
                hit_cycle = lr[1] or rr[1]
                verdict = lr[0].logical_or(rr[0])
            elif len(args) == 2:
                var lhs = args[0]
                var rhs = args[1]
                if op == ParamOpCode.eq:
                    if (
                        not _expr_may_be_float(lhs, type_arena, expr_store)
                        and not _expr_may_be_float(rhs, type_arena, expr_store)
                        and ctx.assumptions.are_identical_under_assumptions(
                            lhs, rhs
                        )
                    ):
                        verdict = TriBool.yes
                    elif ctx.assumptions.is_negated_identical(lhs, rhs):
                        verdict = TriBool.no
                elif op == ParamOpCode.ne:
                    if ctx.assumptions.is_negated_identical(lhs, rhs):
                        verdict = TriBool.yes
                    elif (
                        not _expr_may_be_float(lhs, type_arena, expr_store)
                        and not _expr_may_be_float(rhs, type_arena, expr_store)
                        and ctx.assumptions.are_identical_under_assumptions(
                            lhs, rhs
                        )
                    ):
                        verdict = TriBool.no
                if verdict == TriBool.unknown and (
                    op == ParamOpCode.eq or op == ParamOpCode.ne
                ):
                    var l_pv_opt = _resolve_eq_class_concrete_pv(
                        lhs,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        active_ast,
                    )
                    var r_pv_opt = _resolve_eq_class_concrete_pv(
                        rhs,
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        active_ast,
                    )
                    if l_pv_opt and r_pv_opt:
                        if case .some(eq_b) = _compare_pvalues_eq_concrete(
                            l_pv_opt.value(),
                            r_pv_opt.value(),
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                        ):
                            verdict = (
                                TriBool.yes if eq_b else TriBool.no
                            ) if op == ParamOpCode.eq else (
                                TriBool.no if eq_b else TriBool.yes
                            )
                if verdict == TriBool.unknown:
                    var l_root = ctx.assumptions.find_eq_root(lhs)
                    var r_root = ctx.assumptions.find_eq_root(rhs)
                    if case .some(rv) = expr_store._as_int_val(rhs):
                        if case .some(fact) = ctx.assumptions.int_facts.find(
                            l_root
                        ):
                            if op == ParamOpCode.eq:
                                verdict = fact.proves_eq(rv[0])
                            elif op == ParamOpCode.ne:
                                verdict = fact.proves_ne(rv[0])
                            elif op == ParamOpCode.gt:
                                verdict = fact.proves_gt(rv[0])
                            elif op == ParamOpCode.ge:
                                verdict = fact.proves_ge(rv[0])
                            elif op == ParamOpCode.lt:
                                verdict = fact.proves_lt(rv[0])
                            elif op == ParamOpCode.le:
                                verdict = fact.proves_le(rv[0])
                        if (
                            verdict == TriBool.unknown
                            and (op == ParamOpCode.eq or op == ParamOpCode.ne)
                            and lhs.is_valid()
                            and Int(lhs.raw) < len(expr_store.nodes)
                        ):
                            if case .param_op(iop, ispan, _) = expr_store.nodes[
                                Int(lhs.raw)
                            ]:
                                if iop == ParamOpCode.mod:
                                    var iargs = expr_store._snapshot_args(ispan)
                                    if len(iargs) == 2:
                                        if case .some(
                                            dv
                                        ) = expr_store._as_int_val(iargs[1]):
                                            var mv = prove_affine_mod_eq(
                                                iargs[0],
                                                dv[0],
                                                rv[0],
                                                ctx,
                                                expr_store,
                                            )
                                            verdict = (
                                                mv.logical_not() if op
                                                == ParamOpCode.ne else mv
                                            )
                                elif iop == ParamOpCode.rem_s:
                                    var iargs = expr_store._snapshot_args(ispan)
                                    if len(iargs) == 2:
                                        if case .some(
                                            dv
                                        ) = expr_store._as_int_val(iargs[1]):
                                            var rsv = prove_affine_rem_s_eq(
                                                iargs[0],
                                                dv[0],
                                                rv[0],
                                                ctx,
                                                expr_store,
                                            )
                                            verdict = (
                                                rsv.logical_not() if op
                                                == ParamOpCode.ne else rsv
                                            )
                    elif case .some(lv) = expr_store._as_int_val(lhs):
                        if case .some(rfact) = ctx.assumptions.int_facts.find(
                            r_root
                        ):
                            if op == ParamOpCode.eq:
                                verdict = rfact.proves_eq(lv[0])
                            elif op == ParamOpCode.ne:
                                verdict = rfact.proves_ne(lv[0])
                            elif op == ParamOpCode.lt:
                                verdict = rfact.proves_gt(lv[0])
                            elif op == ParamOpCode.le:
                                verdict = rfact.proves_ge(lv[0])
                            elif op == ParamOpCode.gt:
                                verdict = rfact.proves_lt(lv[0])
                            elif op == ParamOpCode.ge:
                                verdict = rfact.proves_le(lv[0])
                        if (
                            verdict == TriBool.unknown
                            and (op == ParamOpCode.eq or op == ParamOpCode.ne)
                            and rhs.is_valid()
                            and Int(rhs.raw) < len(expr_store.nodes)
                        ):
                            if case .param_op(iop, ispan, _) = expr_store.nodes[
                                Int(rhs.raw)
                            ]:
                                if iop == ParamOpCode.mod:
                                    var iargs = expr_store._snapshot_args(ispan)
                                    if len(iargs) == 2:
                                        if case .some(
                                            dv
                                        ) = expr_store._as_int_val(iargs[1]):
                                            var mv = prove_affine_mod_eq(
                                                iargs[0],
                                                dv[0],
                                                lv[0],
                                                ctx,
                                                expr_store,
                                            )
                                            verdict = (
                                                mv.logical_not() if op
                                                == ParamOpCode.ne else mv
                                            )
                                elif iop == ParamOpCode.rem_s:
                                    var iargs = expr_store._snapshot_args(ispan)
                                    if len(iargs) == 2:
                                        if case .some(
                                            dv
                                        ) = expr_store._as_int_val(iargs[1]):
                                            var rsv = prove_affine_rem_s_eq(
                                                iargs[0],
                                                dv[0],
                                                lv[0],
                                                ctx,
                                                expr_store,
                                            )
                                            verdict = (
                                                rsv.logical_not() if op
                                                == ParamOpCode.ne else rsv
                                            )
                    else:
                        if case .some(lf_ref) = ctx.assumptions.int_facts.find(
                            l_root
                        ):
                            if case .some(
                                rf_ref
                            ) = ctx.assumptions.int_facts.find(r_root):
                                var lf = lf_ref.copy()
                                var rf = rf_ref.copy()
                                if (
                                    not lf.is_contradictory()
                                    and not rf.is_contradictory()
                                ):
                                    if op == ParamOpCode.lt:
                                        if (
                                            lf.has_upper
                                            and rf.has_lower
                                            and lf.upper_inclusive
                                            < rf.lower_inclusive
                                        ):
                                            verdict = TriBool.yes
                                        elif (
                                            lf.has_lower
                                            and rf.has_upper
                                            and lf.lower_inclusive
                                            >= rf.upper_inclusive
                                        ):
                                            verdict = TriBool.no
                                    elif op == ParamOpCode.le:
                                        if (
                                            lf.has_upper
                                            and rf.has_lower
                                            and lf.upper_inclusive
                                            <= rf.lower_inclusive
                                        ):
                                            verdict = TriBool.yes
                                        elif (
                                            lf.has_lower
                                            and rf.has_upper
                                            and lf.lower_inclusive
                                            > rf.upper_inclusive
                                        ):
                                            verdict = TriBool.no
                                    elif op == ParamOpCode.gt:
                                        if (
                                            lf.has_lower
                                            and rf.has_upper
                                            and lf.lower_inclusive
                                            > rf.upper_inclusive
                                        ):
                                            verdict = TriBool.yes
                                        elif (
                                            lf.has_upper
                                            and rf.has_lower
                                            and lf.upper_inclusive
                                            <= rf.lower_inclusive
                                        ):
                                            verdict = TriBool.no
                                    elif op == ParamOpCode.ge:
                                        if (
                                            lf.has_lower
                                            and rf.has_upper
                                            and lf.lower_inclusive
                                            >= rf.upper_inclusive
                                        ):
                                            verdict = TriBool.yes
                                        elif (
                                            lf.has_upper
                                            and rf.has_lower
                                            and lf.upper_inclusive
                                            < rf.lower_inclusive
                                        ):
                                            verdict = TriBool.no
                                    elif op == ParamOpCode.eq:
                                        if (
                                            lf.has_upper
                                            and rf.has_lower
                                            and lf.upper_inclusive
                                            < rf.lower_inclusive
                                        ) or (
                                            lf.has_lower
                                            and rf.has_upper
                                            and lf.lower_inclusive
                                            > rf.upper_inclusive
                                        ):
                                            verdict = TriBool.no
                                    elif op == ParamOpCode.ne:
                                        if (
                                            lf.has_upper
                                            and rf.has_lower
                                            and lf.upper_inclusive
                                            < rf.lower_inclusive
                                        ) or (
                                            lf.has_lower
                                            and rf.has_upper
                                            and lf.lower_inclusive
                                            > rf.upper_inclusive
                                        ):
                                            verdict = TriBool.yes

                var pair_may_float = _expr_may_be_float(
                    lhs, type_arena, expr_store
                ) or _expr_may_be_float(rhs, type_arena, expr_store)
                if (
                    verdict == TriBool.unknown
                    and not pair_may_float
                    and (
                        op == ParamOpCode.lt
                        or op == ParamOpCode.le
                        or op == ParamOpCode.gt
                        or op == ParamOpCode.ge
                        or op == ParamOpCode.eq
                        or op == ParamOpCode.ne
                    )
                ):
                    var diff_iv = compute_affine_diff_interval(
                        lhs, rhs, ctx, expr_store
                    )
                    var iv_verdict = diff_iv.proves_rel_zero(op)
                    if iv_verdict != TriBool.unknown:
                        verdict = iv_verdict

                if verdict == TriBool.unknown and (
                    op == ParamOpCode.lt
                    or op == ParamOpCode.le
                    or op == ParamOpCode.gt
                    or op == ParamOpCode.ge
                    or op == ParamOpCode.eq
                    or op == ParamOpCode.ne
                ):
                    for fi in range(len(ctx.assumptions.raw_facts)):
                        var rf_eid = ctx.assumptions.raw_facts[fi]
                        if not rf_eid.is_valid() or Int(rf_eid.raw) >= len(
                            expr_store.nodes
                        ):
                            continue
                        if case .param_op(fop, fspan, _) = expr_store.nodes[
                            Int(rf_eid.raw)
                        ]:
                            var fargs = expr_store._snapshot_args(fspan)
                            if len(fargs) == 2:
                                var same_dir = _same_expr_or_const(
                                    ctx, expr_store, fargs[0], lhs
                                ) and _same_expr_or_const(
                                    ctx, expr_store, fargs[1], rhs
                                )
                                var flip_dir = (
                                    not same_dir
                                    and _same_expr_or_const(
                                        ctx, expr_store, fargs[0], rhs
                                    )
                                    and _same_expr_or_const(
                                        ctx, expr_store, fargs[1], lhs
                                    )
                                )
                                if same_dir or flip_dir:
                                    var pv = _prove_rel_from_fact_pair(
                                        op,
                                        fop,
                                        False,
                                        flip_dir,
                                        pair_may_float,
                                    )
                                    if pv != TriBool.unknown:
                                        verdict = pv
                                        break
                    if verdict == TriBool.unknown:
                        for fi in range(len(ctx.assumptions.negated_raw_facts)):
                            var nrf_eid = ctx.assumptions.negated_raw_facts[fi]
                            if not nrf_eid.is_valid() or Int(
                                nrf_eid.raw
                            ) >= len(expr_store.nodes):
                                continue
                            if case .param_op(fop, fspan, _) = expr_store.nodes[
                                Int(nrf_eid.raw)
                            ]:
                                var fargs = expr_store._snapshot_args(fspan)
                                if len(fargs) == 2:
                                    var same_dir = _same_expr_or_const(
                                        ctx, expr_store, fargs[0], lhs
                                    ) and _same_expr_or_const(
                                        ctx, expr_store, fargs[1], rhs
                                    )
                                    var flip_dir = (
                                        not same_dir
                                        and _same_expr_or_const(
                                            ctx, expr_store, fargs[0], rhs
                                        )
                                        and _same_expr_or_const(
                                            ctx, expr_store, fargs[1], lhs
                                        )
                                    )
                                    if same_dir or flip_dir:
                                        var pv = _prove_rel_from_fact_pair(
                                            op,
                                            fop,
                                            True,
                                            flip_dir,
                                            pair_may_float,
                                        )
                                        if pv != TriBool.unknown:
                                            verdict = pv
                                            break

        case _:
            pass

    if verdict == TriBool.unknown:
        var r_eid = ctx.assumptions.find_eq_root(eid)
        for i in range(len(ctx.assumptions.raw_facts)):
            var rf = ctx.assumptions.raw_facts[i]
            if rf == eid or ctx.assumptions.find_eq_root(rf) == r_eid:
                verdict = TriBool.yes
                break
        if verdict == TriBool.unknown:
            for i in range(len(ctx.assumptions.negated_raw_facts)):
                var nrf = ctx.assumptions.negated_raw_facts[i]
                if nrf == eid or ctx.assumptions.find_eq_root(nrf) == r_eid:
                    verdict = TriBool.no
                    break

    active_ast.discard(eid)
    return (verdict, hit_cycle)


def prove_bool_expr(
    mut ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    val: PValue,
) -> TriBool:
    """Layer 2 shared boolean constraint prover with R25-2 peer_hit_cycle isolation.
    """
    if case .some(cb) = _extract_concrete_bool_from_pval(
        val, type_arena, expr_store
    ):
        return TriBool.yes if cb else TriBool.no
    match val:
        case .error_pval(_):
            return TriBool.unknown
        case .symbolic_param_expr(root_eid):
            if not root_eid.is_valid() or Int(root_eid.raw) >= len(
                expr_store.nodes
            ):
                return TriBool.unknown
            var root_key = _bool_memo_key(root_eid, True)
            if case .some(cached) = ctx.bnb_state.bool_memo.find(root_key):
                return cached
            _rebuild_eq_root_peers(ctx.assumptions, ctx.bnb_state)

            var active_ast = Set[ParamExprId]()
            var ast_res = _prove_bool_expr_ast_local(
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                root_eid,
                active_ast,
            )
            var out_b = ast_res[0]
            var hit_cycle = ast_res[1]
            var peer_hit_cycle = False

            if out_b == TriBool.unknown and not hit_cycle:
                var eq_root = ctx.assumptions.find_eq_root(root_eid)
                if case .some(peers) = ctx.bnb_state.eq_root_peers.find(
                    eq_root
                ):
                    var active_peers = Set[ParamExprId]()
                    active_peers.add(root_eid)
                    var saw_yes = False
                    var saw_no = False
                    for pi in range(len(peers)):
                        var p = peers[pi]
                        if p == root_eid:
                            continue
                        if p in active_peers:
                            peer_hit_cycle = True
                            continue
                        active_peers.add(p)
                        var pk = _bool_memo_key(p, False)
                        var pv_res: TriBool
                        if case .some(mc) = ctx.bnb_state.bool_memo.find(pk):
                            pv_res = mc
                        else:
                            var p_ast = Set[ParamExprId]()
                            var pr = _prove_bool_expr_ast_local(
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                p,
                                p_ast,
                            )
                            pv_res = pr[0]
                            if pr[1]:
                                peer_hit_cycle = True
                            if not pr[1]:
                                ctx.bnb_state.bool_memo[pk] = pv_res
                        if pv_res == TriBool.yes:
                            saw_yes = True
                        elif pv_res == TriBool.no:
                            saw_no = True
                        active_peers.discard(p)
                    if saw_yes and not saw_no:
                        out_b = TriBool.yes
                    elif saw_no and not saw_yes:
                        out_b = TriBool.no

            if not hit_cycle and not peer_hit_cycle:
                ctx.bnb_state.bool_memo[root_key] = out_b
            return out_b
        case _:
            return TriBool.unknown


def prove_ne_const(
    mut ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    lhs: ParamExprId,
    rhs: ParamExprId,
) -> TriBool:
    """Pure read-only proof of `lhs != rhs` under `WhereAssumptionSet` without
    allocating any `ParamExprNode` into `expr_store`.
    """
    if not lhs.is_valid() or not rhs.is_valid():
        return TriBool.unknown
    if lhs == rhs:
        return TriBool.no
    if ctx.assumptions.has_assumptions():
        if ctx.assumptions.is_negated_identical(lhs, rhs):
            return TriBool.yes
        if ctx.assumptions.are_identical_under_assumptions(lhs, rhs):
            return TriBool.no
        var l_root = ctx.assumptions.find_eq_root(lhs)
        var r_root = ctx.assumptions.find_eq_root(rhs)
        if l_root == r_root:
            return TriBool.no
        if case .some(lf_ref) = ctx.assumptions.int_facts.find(l_root):
            if case .some(rf_ref) = ctx.assumptions.int_facts.find(r_root):
                var lf = lf_ref.copy()
                var rf = rf_ref.copy()
                if not lf.is_contradictory() and not rf.is_contradictory():
                    if (
                        lf.has_upper
                        and rf.has_lower
                        and lf.upper_inclusive < rf.lower_inclusive
                    ) or (
                        lf.has_lower
                        and rf.has_upper
                        and lf.lower_inclusive > rf.upper_inclusive
                    ):
                        return TriBool.yes
        var pair_may_float = _expr_may_be_float(
            lhs, type_arena, expr_store
        ) or _expr_may_be_float(rhs, type_arena, expr_store)
        if not pair_may_float:
            var diff_iv = compute_affine_diff_interval(
                lhs, rhs, ctx, expr_store
            )
            var iv_v = diff_iv.proves_rel_zero(ParamOpCode.ne)
            if iv_v != TriBool.unknown:
                return iv_v
        for fi in range(len(ctx.assumptions.raw_facts)):
            var rf_eid = ctx.assumptions.raw_facts[fi]
            if not rf_eid.is_valid() or Int(rf_eid.raw) >= len(
                expr_store.nodes
            ):
                continue
            if case .param_op(fop, fspan, _) = expr_store.nodes[
                Int(rf_eid.raw)
            ]:
                if (
                    fop == ParamOpCode.ne
                    or fop == ParamOpCode.lt
                    or fop == ParamOpCode.gt
                ):
                    var fargs = expr_store._snapshot_args(fspan)
                    if len(fargs) == 2:
                        var same_dir = _same_expr_or_const(
                            ctx, expr_store, fargs[0], lhs
                        ) and _same_expr_or_const(
                            ctx, expr_store, fargs[1], rhs
                        )
                        var flip_dir = (
                            not same_dir
                            and _same_expr_or_const(
                                ctx, expr_store, fargs[0], rhs
                            )
                            and _same_expr_or_const(
                                ctx, expr_store, fargs[1], lhs
                            )
                        )
                        if same_dir or flip_dir:
                            return TriBool.yes
    var pair_l: List[ParamExprId] = [lhs, rhs]
    if case .some(asp) = expr_store.find_args(ImmSpan(pair_l)):
        var ne_pe = expr_store.find_interned(
            ParamExprNode.param_op(ParamOpCode.ne, asp, TypeId.INVALID)
        )
        if ne_pe.is_valid():
            var v = prove_bool_expr(
                ctx,
                type_arena,
                expr_store,
                origin_arena,
                trait_arena,
                PValue.symbolic_param_expr(ne_pe),
            )
            if v != TriBool.unknown:
                return v
    return TriBool.unknown


def unify_origins(
    mut ctx: EvalContext,
    origin_arena: OriginArena,
    expr_store: ParamExprStore,
    lhs: OriginId,
    rhs: OriginId,
    ignore_mut: Bool = False,
) -> TriBool:
    """Layer 2 origin unification/equality parameterized by WhereAssumptionSet with R25-1 SCC memo.
    """
    if lhs == rhs:
        return TriBool.yes
    if not lhs.is_valid() or not rhs.is_valid():
        return TriBool.unknown
    if Int(lhs.raw) >= Int(origin_arena.count()) or Int(rhs.raw) >= Int(
        origin_arena.count()
    ):
        return TriBool.unknown

    var checking_contra = False
    var memo_key = _OriginIdentMemoKey(
        lhs.raw, rhs.raw, ignore_mut, checking_contra, 0, 0, 0, 0
    )
    if case .some(cached) = ctx.bnb_state.origin_ident_memo.find(memo_key):
        if cached[2] >= ctx.bnb_state.oi_cur_depth:
            return cached[0]

    # Check active R25-1 SCC cycle
    if case .some(hit_depth) = ctx.bnb_state.oi_active_origin_depth.find(
        memo_key
    ):
        if hit_depth < ctx.bnb_state.oi_min_hit_depth:
            ctx.bnb_state.oi_min_hit_depth = hit_depth
        return TriBool.unknown

    var entry_depth = ctx.bnb_state.oi_cur_depth
    var prev_min = ctx.bnb_state.oi_min_hit_depth
    ctx.bnb_state.oi_cur_depth += 1
    ctx.bnb_state.oi_min_hit_depth = 1_000_000
    ctx.bnb_state.oi_active_origin_depth[memo_key] = entry_depth

    var verdict = TriBool.unknown
    var cl = origin_arena.strip_mut_cast(lhs)
    var cr = origin_arena.strip_mut_cast(rhs)
    var ml = origin_arena.mutability_of(lhs)
    var mr = origin_arena.mutability_of(rhs)

    var ml_eff = ml
    var mr_eff = mr
    if case .parametric(mlp) = ml_eff:
        if case .some(.bool_val(mb_l)) = _unwrap_param_expr_to_value(
            mlp, expr_store
        ):
            ml_eff = OriginMutability.mut() if mb_l else OriginMutability.imm()
    if case .parametric(mrp) = mr_eff:
        if case .some(.bool_val(mb_r)) = _unwrap_param_expr_to_value(
            mrp, expr_store
        ):
            mr_eff = OriginMutability.mut() if mb_r else OriginMutability.imm()
    var mut_eq = True if ignore_mut else (ml_eff == mr_eff)

    if cl == cr and mut_eq:
        verdict = TriBool.yes
    elif ctx.assumptions.has_assumptions():
        for i in range(len(ctx.assumptions.assumed_origin_eqs)):
            var pair = ctx.assumptions.assumed_origin_eqs[i]
            if (pair[0] == lhs and pair[1] == rhs) or (
                pair[0] == rhs and pair[1] == lhs
            ):
                verdict = TriBool.yes
                break
            if ignore_mut:
                var p0 = origin_arena.strip_mut_cast(pair[0])
                var p1 = origin_arena.strip_mut_cast(pair[1])
                if (p0 == cl and p1 == cr) or (p0 == cr and p1 == cl):
                    verdict = TriBool.yes
                    break
        if verdict == TriBool.unknown:
            var nl = origin_arena.get(cl)
            var nr = origin_arena.get(cr)
            if case .param_decl_ref(dl, _) = nl:
                if case .param_decl_ref(dr, _) = nr:
                    var pl = expr_store.find_interned(
                        ParamExprNode.param_decl_ref(dl, TypeId.INVALID)
                    )
                    var pr = expr_store.find_interned(
                        ParamExprNode.param_decl_ref(dr, TypeId.INVALID)
                    )
                    if (
                        pl.is_valid()
                        and pr.is_valid()
                        and ctx.assumptions.are_identical_under_assumptions(
                            pl, pr
                        )
                        and mut_eq
                    ):
                        verdict = TriBool.yes
    if verdict == TriBool.unknown:
        var nl = origin_arena.get(cl)
        var nr = origin_arena.get(cr)
        match (nl, nr):
            case (.static_origin(_), .static_origin(_)):
                verdict = TriBool.yes if mut_eq else TriBool.no
            case (.untracked_origin(_), .untracked_origin(_)):
                verdict = TriBool.yes if mut_eq else TriBool.no
            case (.comptime_origin(_), .comptime_origin(_)):
                verdict = TriBool.yes if mut_eq else TriBool.no
            case (.any_origin(_), .any_origin(_)):
                verdict = TriBool.yes if mut_eq else TriBool.no
            case (.origin_subtree(bl, _), .origin_subtree(br, _)):
                if mut_eq:
                    verdict = unify_origins(
                        ctx,
                        origin_arena,
                        expr_store,
                        bl,
                        br,
                        ignore_mut=True,
                    )
                else:
                    verdict = TriBool.no
            case (
                .origin_field(bl, fl, dl, _),
                .origin_field(br, fr, dr, _),
            ):
                if fl == fr and dl == dr and mut_eq:
                    verdict = unify_origins(
                        ctx,
                        origin_arena,
                        expr_store,
                        bl,
                        br,
                        ignore_mut=True,
                    )
                else:
                    verdict = TriBool.no
            case (
                .origin_element(bl, il, _),
                .origin_element(br, ir, _),
            ):
                if not mut_eq:
                    verdict = TriBool.no
                else:
                    var idx_same = (
                        il == ir
                        or ctx.assumptions.are_identical_under_assumptions(
                            il, ir
                        )
                    )
                    var idx_diff = False
                    if not idx_same:
                        var iv_l = expr_store._as_int_val(il)
                        var iv_r = expr_store._as_int_val(ir)
                        if iv_l and iv_r:
                            if iv_l.value()[0] == iv_r.value()[0]:
                                idx_same = True
                            else:
                                idx_diff = True
                        elif ctx.assumptions.is_negated_identical(il, ir):
                            idx_diff = True
                    if idx_same:
                        verdict = unify_origins(
                            ctx,
                            origin_arena,
                            expr_store,
                            bl,
                            br,
                            ignore_mut=True,
                        )
                    elif idx_diff:
                        verdict = TriBool.no
            case (
                .interior_origin(bl, tl, _),
                .interior_origin(br, tr, _),
            ):
                if tl == tr and mut_eq:
                    verdict = unify_origins(
                        ctx,
                        origin_arena,
                        expr_store,
                        bl,
                        br,
                        ignore_mut=True,
                    )
                else:
                    verdict = TriBool.no
            case _:
                pass

    _ = ctx.bnb_state.oi_active_origin_depth.pop(memo_key, default=0)
    var scc_min = ctx.bnb_state.oi_min_hit_depth
    ctx.bnb_state.oi_cur_depth -= 1
    var commit_depth = entry_depth if scc_min >= entry_depth else scc_min
    ctx.bnb_state.oi_min_hit_depth = (
        prev_min if prev_min < commit_depth else commit_depth
    )
    ctx.bnb_state.origin_ident_memo[memo_key] = (
        verdict,
        entry_depth,
        commit_depth,
    )
    return verdict


def _unwrap_builtin_int_scalar(
    pv: PValue, type_arena: TypeArena, expr_store: ParamExprStore
) -> Optional[Int64]:
    if case .int_val(iv, _) = pv:
        return iv
    if case .struct_val(sv_tid, fspan) = pv:
        if fspan.count == 1:
            var ct = type_arena.resolve_canonical(sv_tid)
            if ct.is_valid() and Int(ct.raw) < Int(type_arena.count()):
                var is_builtin_scalar = type_arena.is_std_int_or_simd_type(ct)
                if not is_builtin_scalar:
                    if case .kgen_struct_type(_, _, _, _) = type_arena.get(
                        ct
                    ).kind:
                        is_builtin_scalar = True
                if is_builtin_scalar:
                    var fields = expr_store._snapshot_args(fspan)
                    if (
                        len(fields) == 1
                        and fields[0].is_valid()
                        and Int(fields[0].raw) < len(expr_store.nodes)
                    ):
                        if case .value(fpv) = expr_store.nodes[
                            Int(fields[0].raw)
                        ]:
                            if case .int_val(iv, _) = fpv:
                                return iv
    return None


def _unwrap_nested_single_int_field(
    pv: PValue, expr_store: ParamExprStore, max_depth: Int = 4
) -> Optional[Int64]:
    """Peels up to `max_depth` nested 1-field `struct_val` wrappers (e.g.
    `SIMDLength` / `kgen_struct` inside `AddressSpace`) down to an `int_val`."""
    var cur = _unwrap_pv_for_eq(pv, expr_store)
    for _ in range(max_depth):
        if case .int_val(iv, _) = cur:
            return iv
        if case .struct_val(_, fspan) = cur:
            if fspan.count == 1:
                var fields = expr_store._snapshot_args(fspan)
                if len(fields) == 1:
                    if case .some(next_pv) = _unwrap_param_expr_to_value(
                        fields[0], expr_store
                    ):
                        cur = _unwrap_pv_for_eq(next_pv, expr_store)
                        continue
        return None
    if case .int_val(iv_f, _) = cur:
        return iv_f
    return None


def _unwrap_builtin_dtype_scalar(
    pv: PValue, type_arena: TypeArena, expr_store: ParamExprStore
) -> Optional[UInt16]:
    if case .dtype_val(dt) = pv:
        return dt
    if case .struct_val(sv_tid_dt, fspan) = pv:
        if fspan.count == 1 and type_arena.is_std_dtype_type(sv_tid_dt):
            var fields = expr_store._snapshot_args(fspan)
            if (
                len(fields) == 1
                and fields[0].is_valid()
                and Int(fields[0].raw) < len(expr_store.nodes)
            ):
                if case .value(fpv) = expr_store.nodes[Int(fields[0].raw)]:
                    if case .dtype_val(dt) = fpv:
                        return dt
    return None


def _unwrap_param_expr_to_value(
    pid: ParamExprId, expr_store: ParamExprStore
) -> Optional[PValue]:
    var cur = pid
    var steps = 0
    while steps < 8 and cur.is_valid() and Int(cur.raw) < len(expr_store.nodes):
        if case .value(pv) = expr_store.nodes[Int(cur.raw)]:
            if case .symbolic_param_expr(se) = pv:
                cur = se
                steps += 1
                continue
            return pv
        return None
    return None


def _run_is_concrete_for_eq_worklist(
    start_kind: UInt8,
    start_raw: UInt32,
    origin_arena: OriginArena,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
) -> Bool:
    var o_memo = Dict[OriginId, Bool]()
    var p_memo = Dict[ParamExprId, Bool]()
    var t_memo = Dict[TypeId, Bool]()
    var o_active = Set[OriginId]()
    var p_active = Set[ParamExprId]()
    var t_active = Set[TypeId]()
    var work: List[Tuple[UInt8, UInt32, Bool]] = [
        (start_kind, start_raw, False)
    ]

    while len(work) > 0:
        var item = work.pop()
        var kind = item[0]
        var raw = item[1]
        var post = item[2]

        if kind == 2:
            var oid = OriginId(raw)
            if not oid.is_valid() or Int(oid.raw) >= Int(origin_arena.count()):
                continue
            if not post:
                if oid in o_memo or oid in o_active:
                    continue
                var om = origin_arena.mutability_of(oid)
                var has_pe = False
                var pe_id = ParamExprId.INVALID
                if case .parametric(pe) = om:
                    has_pe = True
                    pe_id = pe
                    if not pe.is_valid() or Int(pe.raw) >= len(
                        expr_store.nodes
                    ):
                        o_memo[oid] = False
                        continue
                match origin_arena.get(oid):
                    case (
                        .param_decl_ref(_, _)
                        | .param_index_ref(_, _, _)
                        | .implicit_origin_ref(_, _, _)
                        | .witness_origin(_, _, _, _)
                    ):
                        o_memo[oid] = False
                    case (
                        .static_origin(_)
                        | .comptime_origin(_)
                        | .any_origin(_)
                        | .untracked_origin(_)
                    ):
                        if has_pe:
                            o_active.add(oid)
                            work.append((UInt8(2), oid.raw, True))
                            work.append((UInt8(0), pe_id.raw, False))
                        else:
                            o_memo[oid] = True
                    case (
                        .origin_mut_cast(_, inner)
                        | .origin_subtree(inner, _)
                        | .origin_field(inner, _, _, _)
                        | .interior_origin(inner, _, _)
                    ):
                        o_active.add(oid)
                        work.append((UInt8(2), oid.raw, True))
                        work.append((UInt8(2), inner.raw, False))
                        if has_pe:
                            work.append((UInt8(0), pe_id.raw, False))
                    case .origin_element(inner, idx_pe, _):
                        o_active.add(oid)
                        work.append((UInt8(2), oid.raw, True))
                        work.append((UInt8(2), inner.raw, False))
                        if idx_pe.is_valid():
                            work.append((UInt8(0), idx_pe.raw, False))
                        if has_pe:
                            work.append((UInt8(0), pe_id.raw, False))
                    case .origin_union(span, _):
                        o_active.add(oid)
                        work.append((UInt8(2), oid.raw, True))
                        var uv = span.view(ImmSpan(origin_arena._union_id_pool))
                        var ui = len(uv) - 1
                        while ui >= 0:
                            work.append((UInt8(2), uv[ui].raw, False))
                            ui -= 1
                        if has_pe:
                            work.append((UInt8(0), pe_id.raw, False))
            else:
                var res = False
                var mut_ok = True
                var om = origin_arena.mutability_of(oid)
                if case .parametric(pe) = om:
                    mut_ok = p_memo.get(pe, False)
                if mut_ok:
                    match origin_arena.get(oid):
                        case (
                            .static_origin(_)
                            | .comptime_origin(_)
                            | .any_origin(_)
                            | .untracked_origin(_)
                        ):
                            res = True
                        case (
                            .origin_mut_cast(_, inner)
                            | .origin_subtree(inner, _)
                            | .origin_field(inner, _, _, _)
                            | .interior_origin(inner, _, _)
                        ):
                            res = o_memo.get(inner, False)
                        case .origin_element(inner, idx_pe, _):
                            res = o_memo.get(inner, False) and (
                                idx_pe.is_valid() and p_memo.get(idx_pe, False)
                            )
                        case .origin_union(span, _):
                            var uv = span.view(
                                ImmSpan(origin_arena._union_id_pool)
                            )
                            res = True
                            for i in range(len(uv)):
                                if not o_memo.get(uv[i], False):
                                    res = False
                                    break
                        case _:
                            res = False
                o_active.discard(oid)
                o_memo[oid] = res
        elif kind == 0:
            var pid = ParamExprId(raw)
            if not pid.is_valid() or Int(pid.raw) >= len(expr_store.nodes):
                continue
            if not post:
                if pid in p_memo or pid in p_active:
                    continue
                var pv_opt = _unwrap_param_expr_to_value(pid, expr_store)
                if not pv_opt:
                    p_memo[pid] = False
                    continue
                var pv = pv_opt.value()
                match pv:
                    case (
                        .int_val(_, _)
                        | .bigint_val(_, _, _)
                        | .bool_val(_)
                        | .float_val(_, _)
                        | .string_val(_)
                        | .dtype_val(_)
                        | .none_val()
                        | .ellipsis_val()
                        | .target_val(_)
                        | .build_info_val(_)
                    ):
                        p_memo[pid] = True
                    case .mem_ref_val(bid, _):
                        p_memo[pid] = bid != 0xFFFF_FFFF
                    case .type_val(tid) | .singleton_val(tid):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        work.append((UInt8(1), tid.raw, False))
                    case .origin_val(oid):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        work.append((UInt8(2), oid.raw, False))
                    case .struct_val(tid, fspan) | .enum_val(tid, _, fspan):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        var fields = expr_store._snapshot_args(fspan)
                        var fi = len(fields) - 1
                        while fi >= 0:
                            work.append((UInt8(0), fields[fi].raw, False))
                            fi -= 1
                        work.append((UInt8(1), tid.raw, False))
                    case .param_list_val(tid, espan) | .simd_val(espan, tid):
                        p_active.add(pid)
                        work.append((UInt8(0), pid.raw, True))
                        var elems = expr_store._snapshot_args(espan)
                        var ei = len(elems) - 1
                        while ei >= 0:
                            work.append((UInt8(0), elems[ei].raw, False))
                            ei -= 1
                        work.append((UInt8(1), tid.raw, False))
                    case _:
                        p_memo[pid] = False
            else:
                var res = False
                var pv_opt = _unwrap_param_expr_to_value(pid, expr_store)
                if pv_opt:
                    var pv = pv_opt.value()
                    match pv:
                        case .type_val(tid) | .singleton_val(tid):
                            var ct = type_arena.resolve_canonical(
                                tid
                            ) if tid.is_valid() else TypeId.INVALID
                            res = t_memo.get(
                                ct, False
                            ) if ct.is_valid() else False
                        case .origin_val(oid):
                            res = o_memo.get(oid, False)
                        case .struct_val(tid, fspan) | .enum_val(tid, _, fspan):
                            var ct = type_arena.resolve_canonical(
                                tid
                            ) if tid.is_valid() else TypeId.INVALID
                            if ct.is_valid() and t_memo.get(ct, False):
                                var fields = expr_store._snapshot_args(fspan)
                                res = True
                                for i in range(len(fields)):
                                    if not p_memo.get(fields[i], False):
                                        res = False
                                        break
                        case .param_list_val(tid, espan) | .simd_val(
                            espan, tid
                        ):
                            var ct = type_arena.resolve_canonical(
                                tid
                            ) if tid.is_valid() else TypeId.INVALID
                            if ct.is_valid() and t_memo.get(ct, False):
                                var elems = expr_store._snapshot_args(espan)
                                res = True
                                for i in range(len(elems)):
                                    if not p_memo.get(elems[i], False):
                                        res = False
                                        break
                        case _:
                            res = False
                p_active.discard(pid)
                p_memo[pid] = res
        else:
            var in_tid = TypeId(raw)
            if not in_tid.is_valid():
                continue
            var ct = type_arena.resolve_canonical(in_tid)
            if not ct.is_valid() or Int(ct.raw) >= Int(type_arena.count()):
                continue
            if not post:
                if ct in t_memo or ct in t_active:
                    continue
                match type_arena.get(ct).kind:
                    case (
                        .type_type()
                        | .non_struct_type()
                        | .origin_set_type()
                        | .module_type(_)
                        | .dtype_type()
                        | .string_type()
                        | .none_type()
                        | .never_type()
                        | .ellipsis_type()
                        | .target_type()
                        | .build_info_type()
                        | .mlir_index_type()
                        | .mlir_int_type(_, _)
                        | .pop_int_literal_type()
                        | .pop_float_literal_type()
                    ):
                        t_memo[ct] = True
                    case .origin_type(om):
                        if case .parametric(pe) = om:
                            t_active.add(ct)
                            work.append((UInt8(1), ct.raw, True))
                            work.append((UInt8(0), pe.raw, False))
                        else:
                            t_memo[ct] = True
                    case .struct_type(_, pspan) | .fn_literal(_, pspan):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        var pv = type_arena.param_slice_view(pspan)
                        var pi = len(pv) - 1
                        while pi >= 0:
                            work.append((UInt8(0), pv[pi].raw, False))
                            pi -= 1
                    case .tuple_type(tspan):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        var tv = type_arena.type_slice_view(tspan)
                        var ti = len(tv) - 1
                        while ti >= 0:
                            work.append((UInt8(1), tv[ti].raw, False))
                            ti -= 1
                    case .ref_type(inner, oid, _):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(2), oid.raw, False))
                        work.append((UInt8(1), inner.raw, False))
                    case (
                        .some_trait(inner)
                        | .pointer_type(inner, _, _)
                        | .meta_type(inner)
                        | .param_list_type(inner)
                    ):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(1), inner.raw, False))
                    case .simd_type(dt_e, sz_e):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(0), sz_e.raw, False))
                        work.append((UInt8(0), dt_e.raw, False))
                    case .pop_array_type(sz_e, elt_tid):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(1), elt_tid.raw, False))
                        work.append((UInt8(0), sz_e.raw, False))
                    case (
                        .variant_type(pe)
                        | .untagged_union_type(pe)
                        | .pop_union_type(pe)
                    ):
                        t_active.add(ct)
                        work.append((UInt8(1), ct.raw, True))
                        work.append((UInt8(0), pe.raw, False))
                    case _:
                        t_memo[ct] = False
            else:
                var res: Bool
                match type_arena.get(ct).kind:
                    case .origin_type(om):
                        if case .parametric(pe) = om:
                            res = p_memo.get(pe, False)
                        else:
                            res = True
                    case .struct_type(_, pspan) | .fn_literal(_, pspan):
                        var pv = type_arena.param_slice_view(pspan)
                        res = True
                        for i in range(len(pv)):
                            if not p_memo.get(pv[i], False):
                                res = False
                                break
                    case .tuple_type(tspan):
                        var tv = type_arena.type_slice_view(tspan)
                        res = True
                        for i in range(len(tv)):
                            var sub_t = tv[i]
                            var sub_ct = type_arena.resolve_canonical(
                                sub_t
                            ) if sub_t.is_valid() else TypeId.INVALID
                            if not sub_ct.is_valid() or not t_memo.get(
                                sub_ct, False
                            ):
                                res = False
                                break
                    case .ref_type(inner, oid, _):
                        var inner_ct = type_arena.resolve_canonical(
                            inner
                        ) if inner.is_valid() else TypeId.INVALID
                        res = (
                            inner_ct.is_valid()
                            and t_memo.get(inner_ct, False)
                            and o_memo.get(oid, False)
                        )
                    case (
                        .some_trait(inner)
                        | .pointer_type(inner, _, _)
                        | .meta_type(inner)
                        | .param_list_type(inner)
                    ):
                        var inner_ct = type_arena.resolve_canonical(
                            inner
                        ) if inner.is_valid() else TypeId.INVALID
                        res = inner_ct.is_valid() and t_memo.get(
                            inner_ct, False
                        )
                    case .simd_type(dt_e, sz_e):
                        res = p_memo.get(dt_e, False) and p_memo.get(
                            sz_e, False
                        )
                    case .pop_array_type(sz_e, elt_tid):
                        var elt_ct = type_arena.resolve_canonical(
                            elt_tid
                        ) if elt_tid.is_valid() else TypeId.INVALID
                        res = (
                            p_memo.get(sz_e, False)
                            and elt_ct.is_valid()
                            and t_memo.get(elt_ct, False)
                        )
                    case (
                        .variant_type(pe)
                        | .untagged_union_type(pe)
                        | .pop_union_type(pe)
                    ):
                        res = p_memo.get(pe, False)
                    case _:
                        res = False
                t_active.discard(ct)
                t_memo[ct] = res

    if start_kind == 2:
        return o_memo.get(OriginId(start_raw), False)
    if start_kind == 0:
        return p_memo.get(ParamExprId(start_raw), False)
    var stid = TypeId(start_raw)
    if not stid.is_valid():
        return False
    var sct = type_arena.resolve_canonical(stid)
    if not sct.is_valid():
        return False
    return t_memo.get(sct, False)


def _is_concrete_type_id_for_eq(
    tid: TypeId,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
) -> Bool:
    return _run_is_concrete_for_eq_worklist(
        UInt8(1), tid.raw, origin_arena, type_arena, expr_store
    )


def _unwrap_pv_for_eq(in_pv: PValue, expr_store: ParamExprStore) -> PValue:
    var cur = in_pv
    var steps = 0
    while steps < 8:
        if case .symbolic_param_expr(se) = cur:
            if se.is_valid() and Int(se.raw) < len(expr_store.nodes):
                if case .value(ipv) = expr_store.nodes[Int(se.raw)]:
                    cur = ipv
                    steps += 1
                    continue
        break
    return cur


def _unwrap_std_float_literal_struct(
    pv: PValue, type_arena: TypeArena, expr_store: ParamExprStore
) -> Optional[UInt64]:
    if case .struct_val(sv_tid, fspan) = pv:
        var ct = type_arena.resolve_canonical(sv_tid)
        if ct.is_valid() and Int(ct.raw) < Int(type_arena.count()):
            if case .struct_type(sd, pspan) = type_arena.get(ct).kind:
                if type_arena.is_std_float_literal_decl(sd):
                    var pview = type_arena.param_slice_view(pspan)
                    if len(pview) == 1:
                        if case .some(fpv) = _unwrap_param_expr_to_value(
                            pview[0], expr_store
                        ):
                            if case .float_val(bits, _) = fpv:
                                return bits
                    if fspan.count == 1:
                        var fargs = expr_store._snapshot_args(fspan)
                        if len(fargs) == 1:
                            if case .some(fpv) = _unwrap_param_expr_to_value(
                                fargs[0], expr_store
                            ):
                                if case .float_val(bits, _) = fpv:
                                    return bits
    return None


def _is_concrete_pv_for_eq(
    pv: PValue,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
) -> Bool:
    var cpv = _unwrap_pv_for_eq(pv, expr_store)
    match cpv:
        case (
            .int_val(_, _)
            | .bool_val(_)
            | .string_val(_)
            | .float_val(_, _)
            | .none_val()
            | .ellipsis_val()
            | .dtype_val(_)
        ):
            return True
        case .type_val(tid) | .singleton_val(tid):
            return _is_concrete_type_id_for_eq(
                tid, type_arena, expr_store, origin_arena
            )
        case _:
            return False


def _resolve_eq_class_concrete_pv(
    eid: ParamExprId,
    mut ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    trait_arena: TraitRefArena,
    mut active_ast: Set[ParamExprId],
    depth: Int = 0,
) -> Optional[PValue]:
    """Resolves `eid` to a concrete `PValue` via direct unwrap, reducible `select`,
    or its `WhereAssumptionSet` equivalence class (with cycle guard)."""
    if depth > 8 or not eid.is_valid() or Int(eid.raw) >= len(expr_store.nodes):
        return None
    var direct = _unwrap_param_expr_to_value(eid, expr_store)
    if direct and _is_concrete_pv_for_eq(
        direct.value(), type_arena, expr_store, origin_arena
    ):
        return direct
    if eid not in active_ast:
        if case .param_op(op, args_span, _) = expr_store.nodes[Int(eid.raw)]:
            if op == ParamOpCode.select:
                var sargs = expr_store._snapshot_args(args_span)
                if len(sargs) == 3:
                    active_ast.add(eid)
                    var cv = _prove_bool_expr_ast_local(
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        trait_arena,
                        sargs[0],
                        active_ast,
                    )
                    var sres: Optional[PValue] = None
                    if cv[0] == TriBool.yes:
                        sres = _resolve_eq_class_concrete_pv(
                            sargs[1],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            active_ast,
                            depth + 1,
                        )
                    elif cv[0] == TriBool.no:
                        sres = _resolve_eq_class_concrete_pv(
                            sargs[2],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            active_ast,
                            depth + 1,
                        )
                    active_ast.discard(eid)
                    if sres:
                        return sres
    if not ctx.assumptions.has_assumptions():
        return direct
    var root = ctx.assumptions.find_eq_root(eid)
    if case .some(fv) = ctx.assumptions.fixed_values.find(root):
        if _is_concrete_pv_for_eq(fv, type_arena, expr_store, origin_arena):
            return fv
    var peers = List[ParamExprId]()
    peers.append(root)
    for entry in ctx.assumptions.eq_parent.items():
        if (
            ctx.assumptions.find_eq_root(entry.key) == root
            and entry.key != root
        ):
            peers.append(entry.key)
    # Pass 1: prefer concrete direct values in the equivalence class
    for pi in range(len(peers)):
        var p = peers[pi]
        if p == eid:
            continue
        if case .some(pv) = _unwrap_param_expr_to_value(p, expr_store):
            if _is_concrete_pv_for_eq(pv, type_arena, expr_store, origin_arena):
                return pv
    # Pass 2: fold any reducible `select` peer under current assumptions
    for pi in range(len(peers)):
        var p = peers[pi]
        if p == eid or p in active_ast:
            continue
        if p.is_valid() and Int(p.raw) < len(expr_store.nodes):
            if case .param_op(op, args_span, _) = expr_store.nodes[Int(p.raw)]:
                if op == ParamOpCode.select:
                    var sargs = expr_store._snapshot_args(args_span)
                    if len(sargs) == 3:
                        active_ast.add(p)
                        var cv = _prove_bool_expr_ast_local(
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            trait_arena,
                            sargs[0],
                            active_ast,
                        )
                        var sres: Optional[PValue] = None
                        if cv[0] == TriBool.yes:
                            sres = _resolve_eq_class_concrete_pv(
                                sargs[1],
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                active_ast,
                                depth + 1,
                            )
                        elif cv[0] == TriBool.no:
                            sres = _resolve_eq_class_concrete_pv(
                                sargs[2],
                                ctx,
                                type_arena,
                                expr_store,
                                origin_arena,
                                trait_arena,
                                active_ast,
                                depth + 1,
                            )
                        active_ast.discard(p)
                        if sres:
                            return sres
    # Pass 3: when `direct` is absent or a non-rigid symbolic type (param/projection),
    # prefer a rigid-head type peer (fn_type, generator_type, struct_type, tuple_type,
    # simd_type, pointer_type, ref_type) in the equivalence class so rigid-head
    # inequality (`fn_type != struct_type`) and structural unification (`Box[T] == Box[T]`)
    # can fire cleanly.
    var direct_is_rigid = False
    if direct:
        match direct.value():
            case .type_val(dt_r) | .singleton_val(dt_r):
                var dtc_r = type_arena.resolve_canonical(dt_r)
                if dtc_r.is_valid() and Int(dtc_r.raw) < Int(
                    type_arena.count()
                ):
                    match type_arena.get(dtc_r).kind:
                        case (
                            .fn_type(_, _, _, _)
                            | .generator_type(_, _, _)
                            | .struct_type(_, _)
                            | .tuple_type(_)
                            | .simd_type(_, _)
                            | .pointer_type(_, _, _)
                            | .ref_type(_, _, _)
                        ):
                            direct_is_rigid = True
                        case _:
                            pass
            case _:
                pass
    if not direct_is_rigid:
        if case .some(fv_r) = ctx.assumptions.fixed_values.find(root):
            match fv_r:
                case .type_val(ft_r) | .singleton_val(ft_r):
                    var ftc_r = type_arena.resolve_canonical(ft_r)
                    if ftc_r.is_valid() and Int(ftc_r.raw) < Int(
                        type_arena.count()
                    ):
                        match type_arena.get(ftc_r).kind:
                            case (
                                .fn_type(_, _, _, _)
                                | .generator_type(_, _, _)
                                | .struct_type(_, _)
                                | .tuple_type(_)
                                | .simd_type(_, _)
                                | .pointer_type(_, _, _)
                                | .ref_type(_, _, _)
                            ):
                                return fv_r
                            case _:
                                pass
                case _:
                    pass
        for pi in range(len(peers)):
            var p = peers[pi]
            if p == eid:
                continue
            if case .some(pv_r) = _unwrap_param_expr_to_value(p, expr_store):
                match pv_r:
                    case .type_val(pt_r) | .singleton_val(pt_r):
                        var ptc_r = type_arena.resolve_canonical(pt_r)
                        if ptc_r.is_valid() and Int(ptc_r.raw) < Int(
                            type_arena.count()
                        ):
                            match type_arena.get(ptc_r).kind:
                                case (
                                    .fn_type(_, _, _, _)
                                    | .generator_type(_, _, _)
                                    | .struct_type(_, _)
                                    | .tuple_type(_)
                                    | .simd_type(_, _)
                                    | .pointer_type(_, _, _)
                                    | .ref_type(_, _, _)
                                ):
                                    return pv_r
                                case _:
                                    pass
                    case _:
                        pass
    return direct


def _compare_pvalues_eq_concrete(
    a: PValue,
    b: PValue,
    mut ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    depth: Int = 0,
) -> Optional[Bool]:
    if depth > 16:
        return None
    var ca = _unwrap_pv_for_eq(a, expr_store)
    var cb = _unwrap_pv_for_eq(b, expr_store)
    if case .symbolic_param_expr(_) = ca:
        return None
    if case .symbolic_param_expr(_) = cb:
        return None
    if case .error_pval(_) = ca:
        return None
    if case .error_pval(_) = cb:
        return None
    if case .some(fa_bits) = _unwrap_std_float_literal_struct(
        ca, type_arena, expr_store
    ):
        ca = PValue.float_val(fa_bits, TypeId.INVALID)
    if case .some(fb_bits) = _unwrap_std_float_literal_struct(
        cb, type_arena, expr_store
    ):
        cb = PValue.float_val(fb_bits, TypeId.INVALID)

    match (ca, cb):
        case (.int_val(ia, _), .int_val(ib, _)):
            return ia == ib
        case (.int_val(ia, _), .struct_val(tb, fb_span)):
            if (
                _is_concrete_type_id_for_eq(
                    tb, type_arena, expr_store, origin_arena
                )
                and fb_span.count == 1
            ):
                if case .some(ib) = _unwrap_builtin_int_scalar(
                    cb, type_arena, expr_store
                ):
                    return ia == ib
                if depth > 0:
                    if case .some(ib_n) = _unwrap_nested_single_int_field(
                        cb, expr_store
                    ):
                        return ia == ib_n
            return None
        case (.struct_val(ta, fa_span), .int_val(ib, _)):
            if (
                _is_concrete_type_id_for_eq(
                    ta, type_arena, expr_store, origin_arena
                )
                and fa_span.count == 1
            ):
                if case .some(ia) = _unwrap_builtin_int_scalar(
                    ca, type_arena, expr_store
                ):
                    return ia == ib
                if depth > 0:
                    if case .some(ia_n) = _unwrap_nested_single_int_field(
                        ca, expr_store
                    ):
                        return ia_n == ib
            return None
        case (.bool_val(ba), .bool_val(bb)):
            return ba == bb
        case (.string_val(sa), .string_val(sb)):
            return sa == sb
        case (.float_val(fa, _), .float_val(fb, _)):
            return bitcast[.float64](fa) == bitcast[.float64](fb)
        case (.none_val(), .none_val()):
            return True
        case (.ellipsis_val(), .ellipsis_val()):
            return True
        case (.dtype_val(da), .dtype_val(db)):
            return da == db
        case (.dtype_val(da), .struct_val(tb, fb_span)):
            if (
                _is_concrete_type_id_for_eq(
                    tb, type_arena, expr_store, origin_arena
                )
                and fb_span.count == 1
            ):
                if case .some(db) = _unwrap_builtin_dtype_scalar(
                    cb, type_arena, expr_store
                ):
                    return da == db
            return None
        case (.struct_val(ta, fa_span), .dtype_val(db)):
            if (
                _is_concrete_type_id_for_eq(
                    ta, type_arena, expr_store, origin_arena
                )
                and fa_span.count == 1
            ):
                if case .some(da) = _unwrap_builtin_dtype_scalar(
                    ca, type_arena, expr_store
                ):
                    return da == db
            return None
        case (.type_val(ta), .type_val(tb)) | (
            .type_val(ta),
            .singleton_val(tb),
        ) | (.singleton_val(ta), .type_val(tb)) | (
            .singleton_val(ta),
            .singleton_val(tb),
        ):
            var memo = Dict[UInt64, Bool]()
            if unify_types(
                ctx, type_arena, expr_store, origin_arena, ta, tb, memo
            ):
                return True
            if _is_concrete_type_id_for_eq(
                ta, type_arena, expr_store, origin_arena
            ) and _is_concrete_type_id_for_eq(
                tb, type_arena, expr_store, origin_arena
            ):
                return False
            var cta = type_arena.resolve_canonical(ta)
            var ctb = type_arena.resolve_canonical(tb)
            if (
                cta.is_valid()
                and ctb.is_valid()
                and Int(cta.raw) < Int(type_arena.count())
                and Int(ctb.raw) < Int(type_arena.count())
            ):
                var ka = type_arena.get(cta).kind
                var kb = type_arena.get(ctb).kind
                match (ka, kb):
                    case (.struct_type(da, _), .struct_type(db, _)):
                        if da != db:
                            return False
                    case (
                        .fn_type(_, _, _, _),
                        .struct_type(_, _) | .simd_type(_, _) | .tuple_type(_),
                    ) | (
                        .struct_type(_, _) | .simd_type(_, _) | .tuple_type(_),
                        .fn_type(_, _, _, _),
                    ):
                        return False
                    case (
                        .generator_type(gp, gb, _),
                        .struct_type(_, _) | .simd_type(_, _) | .tuple_type(_),
                    ) | (
                        .struct_type(_, _) | .simd_type(_, _) | .tuple_type(_),
                        .generator_type(gp, gb, _),
                    ):
                        if not gp.is_empty():
                            return False
                        var gbc = type_arena.resolve_canonical(gb)
                        if gbc.is_valid() and Int(gbc.raw) < Int(
                            type_arena.count()
                        ):
                            if case .fn_type(_, _, _, _) = type_arena.get(
                                gbc
                            ).kind:
                                return False
                    case _:
                        pass
            return None
        case (.origin_val(oa), .origin_val(ob)):
            var ures = unify_origins(ctx, origin_arena, expr_store, oa, ob)
            if ures == TriBool.yes:
                return True
            if ures == TriBool.no:
                return False
            return None
        case (.struct_val(ta, fa_span), .struct_val(tb, fb_span)):
            if not (
                _is_concrete_type_id_for_eq(
                    ta, type_arena, expr_store, origin_arena
                )
                and _is_concrete_type_id_for_eq(
                    tb, type_arena, expr_store, origin_arena
                )
            ):
                return None
            var memo = Dict[UInt64, Bool]()
            if not unify_types(
                ctx, type_arena, expr_store, origin_arena, ta, tb, memo
            ):
                if depth > 0 and fa_span.count == 1 and fb_span.count == 1:
                    var ia_n = _unwrap_nested_single_int_field(ca, expr_store)
                    var ib_n = _unwrap_nested_single_int_field(cb, expr_store)
                    if ia_n and ib_n:
                        return ia_n.value() == ib_n.value()
                return False
            if type_arena.is_std_address_space_type(ta):
                var ia_as = Optional[Int64](
                    Int64(0)
                ) if fa_span.is_empty() else _unwrap_nested_single_int_field(
                    ca, expr_store
                )
                var ib_as = Optional[Int64](
                    Int64(0)
                ) if fb_span.is_empty() else _unwrap_nested_single_int_field(
                    cb, expr_store
                )
                if ia_as and ib_as:
                    return ia_as.value() == ib_as.value()
            if fa_span.count != fb_span.count:
                return False
            var fas = expr_store._snapshot_args(fa_span)
            var fbs = expr_store._snapshot_args(fb_span)
            var saw_unknown = False
            for i in range(len(fas)):
                var fa_pv = _unwrap_param_expr_to_value(fas[i], expr_store)
                var fb_pv = _unwrap_param_expr_to_value(fbs[i], expr_store)
                if not fa_pv or not fb_pv:
                    saw_unknown = True
                    continue
                var fc = _compare_pvalues_eq_concrete(
                    fa_pv.value(),
                    fb_pv.value(),
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    depth + 1,
                )
                if not fc:
                    saw_unknown = True
                elif not fc.value():
                    return False
            if saw_unknown:
                return None
            return True
        case (.enum_val(ta, tag_a, fa_span), .enum_val(tb, tag_b, fb_span)):
            if not (
                _is_concrete_type_id_for_eq(
                    ta, type_arena, expr_store, origin_arena
                )
                and _is_concrete_type_id_for_eq(
                    tb, type_arena, expr_store, origin_arena
                )
            ):
                return None
            var memo = Dict[UInt64, Bool]()
            if not unify_types(
                ctx, type_arena, expr_store, origin_arena, ta, tb, memo
            ):
                if depth > 0 and fa_span.count == 1 and fb_span.count == 1:
                    var ia_n = _unwrap_nested_single_int_field(ca, expr_store)
                    var ib_n = _unwrap_nested_single_int_field(cb, expr_store)
                    if ia_n and ib_n:
                        return ia_n.value() == ib_n.value()
                return False
            if tag_a != tag_b or fa_span.count != fb_span.count:
                return False
            var fas = expr_store._snapshot_args(fa_span)
            var fbs = expr_store._snapshot_args(fb_span)
            var saw_unknown = False
            for i in range(len(fas)):
                var fa_pv = _unwrap_param_expr_to_value(fas[i], expr_store)
                var fb_pv = _unwrap_param_expr_to_value(fbs[i], expr_store)
                if not fa_pv or not fb_pv:
                    saw_unknown = True
                    continue
                var fc = _compare_pvalues_eq_concrete(
                    fa_pv.value(),
                    fb_pv.value(),
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    depth + 1,
                )
                if not fc:
                    saw_unknown = True
                elif not fc.value():
                    return False
            if saw_unknown:
                return None
            return True
        case (.param_list_val(_, psa), .param_list_val(_, psb)):
            var pas = expr_store._snapshot_args(psa)
            var pbs = expr_store._snapshot_args(psb)
            for i in range(len(pas)):
                if not _unwrap_param_expr_to_value(pas[i], expr_store):
                    return None
            for i in range(len(pbs)):
                if not _unwrap_param_expr_to_value(pbs[i], expr_store):
                    return None
            if len(pas) != len(pbs):
                return False
            var saw_unknown = False
            for i in range(len(pas)):
                var ea_pv = _unwrap_param_expr_to_value(pas[i], expr_store)
                var eb_pv = _unwrap_param_expr_to_value(pbs[i], expr_store)
                if not ea_pv or not eb_pv:
                    saw_unknown = True
                    continue
                var ec = _compare_pvalues_eq_concrete(
                    ea_pv.value(),
                    eb_pv.value(),
                    ctx,
                    type_arena,
                    expr_store,
                    origin_arena,
                    depth + 1,
                )
                if not ec:
                    saw_unknown = True
                elif not ec.value():
                    return False
            if saw_unknown:
                return None
            return True
        case _:
            return None


def _param_expr_values_unify(
    pa: ParamExprId,
    pb: ParamExprId,
    mut ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    mut work: List[Tuple[TypeId, TypeId]],
    has_assump: Bool,
    depth: Int = 0,
) -> Bool:
    if depth > 8:
        return False
    if pa == pb:
        return True
    if has_assump and ctx.assumptions.are_identical_under_assumptions(pa, pb):
        return True
    if not pa.is_valid() or not pb.is_valid():
        return False
    if Int(pa.raw) >= len(expr_store.nodes) or Int(pb.raw) >= len(
        expr_store.nodes
    ):
        return False
    var n_a = expr_store.nodes[Int(pa.raw)]
    var n_b = expr_store.nodes[Int(pb.raw)]
    if case .value(va) = n_a:
        if case .value(vb) = n_b:
            if case .type_val(ta) = va:
                if case .type_val(tb) = vb:
                    work.append((ta, tb))
                    return True
                if case .singleton_val(tb) = vb:
                    work.append((ta, tb))
                    return True
            if case .singleton_val(ta) = va:
                if case .singleton_val(tb) = vb:
                    work.append((ta, tb))
                    return True
                if case .type_val(tb) = vb:
                    work.append((ta, tb))
                    return True
            if case .some(ia) = _unwrap_builtin_int_scalar(
                va, type_arena, expr_store
            ):
                if case .some(ib) = _unwrap_builtin_int_scalar(
                    vb, type_arena, expr_store
                ):
                    return ia == ib
            if case .some(dta) = _unwrap_builtin_dtype_scalar(
                va, type_arena, expr_store
            ):
                if case .some(dtb) = _unwrap_builtin_dtype_scalar(
                    vb, type_arena, expr_store
                ):
                    return dta == dtb
            if case .bool_val(ba) = va:
                if case .bool_val(bb) = vb:
                    return ba == bb
            if case .string_val(sa) = va:
                if case .string_val(sb) = vb:
                    return sa == sb
            if case .float_val(fa, _) = va:
                if case .float_val(fb, _) = vb:
                    return bitcast[.float64](fa) == bitcast[.float64](fb)
            if case .origin_val(oa) = va:
                if case .origin_val(ob) = vb:
                    return (
                        unify_origins(ctx, origin_arena, expr_store, oa, ob)
                        == TriBool.yes
                    )
            if case .struct_val(sta, fsa) = va:
                if case .struct_val(stb, fsb) = vb:
                    if fsa.count != fsb.count:
                        return False
                    var sub_memo = Dict[UInt64, Bool]()
                    if not unify_types(
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        sta,
                        stb,
                        sub_memo,
                    ):
                        return False
                    var fas = expr_store._snapshot_args(fsa)
                    var fbs = expr_store._snapshot_args(fsb)
                    for fi in range(len(fas)):
                        if not _param_expr_values_unify(
                            fas[fi],
                            fbs[fi],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            depth + 1,
                        ):
                            return False
                    return True
            if case .param_list_val(_, psa) = va:
                if case .param_list_val(_, psb) = vb:
                    if psa.count != psb.count:
                        return False
                    var pas = expr_store._snapshot_args(psa)
                    var pbs = expr_store._snapshot_args(psb)
                    for pi in range(len(pas)):
                        if not _param_expr_values_unify(
                            pas[pi],
                            pbs[pi],
                            ctx,
                            type_arena,
                            expr_store,
                            origin_arena,
                            work,
                            has_assump,
                            depth + 1,
                        ):
                            return False
                    return True
    return False


def unify_types(
    mut ctx: EvalContext,
    type_arena: TypeArena,
    expr_store: ParamExprStore,
    origin_arena: OriginArena,
    lhs: TypeId,
    rhs: TypeId,
    mut unify_memo: Dict[UInt64, Bool],
) -> Bool:
    """Layer 2 unified type unification/equality parameterized by WhereAssumptionSet.
    Memoizes into `unify_memo` ONLY when `not ctx.assumptions.has_assumptions()` (MOCO-4355)
    and inputs contain no errors.
    """
    var cl = type_arena.resolve_canonical(lhs)
    var cr = type_arena.resolve_canonical(rhs)
    if cl == cr:
        return not type_arena.is_error_type(cl)
    if not cl.is_valid() or not cr.is_valid():
        return False
    if Int(cl.raw) >= Int(type_arena.count()) or Int(cr.raw) >= Int(
        type_arena.count()
    ):
        return False
    if type_arena.is_error_type(cl) or type_arena.is_error_type(cr):
        return False

    var has_assump = ctx.assumptions.has_assumptions()
    var memo_key = (UInt64(cl.raw) << 32) | UInt64(cr.raw)
    if not has_assump:
        if case .some(cached) = unify_memo.find(memo_key):
            return cached

    var work = List[Tuple[TypeId, TypeId]]()
    var seen_pairs = Set[UInt64]()
    work.append((cl, cr))

    while len(work) > 0:
        var pair = work.pop()
        var a = type_arena.resolve_canonical(pair[0])
        var b = type_arena.resolve_canonical(pair[1])
        if a == b:
            if type_arena.is_error_type(a):
                return False
            continue
        if not a.is_valid() or not b.is_valid():
            return False
        if Int(a.raw) >= Int(type_arena.count()) or Int(b.raw) >= Int(
            type_arena.count()
        ):
            return False
        if type_arena.is_error_type(a) or type_arena.is_error_type(b):
            return False
        var pk = (UInt64(a.raw) << 32) | UInt64(b.raw)
        if pk in seen_pairs:
            continue
        seen_pairs.add(pk)

        if has_assump:
            var pa = expr_store.find_type(a)
            var pb = expr_store.find_type(b)
            if (
                pa.is_valid()
                and pb.is_valid()
                and ctx.assumptions.are_identical_under_assumptions(pa, pb)
            ):
                continue

        var ka = type_arena.get(a).kind
        var kb = type_arena.get(b).kind

        # Support param_decl_type / param_index_type equality under WhereAssumptionSet (MOCO-4355)
        if has_assump:
            var type_t_id = type_arena.find_type_type()
            var ea = ParamExprId.INVALID
            var eb = ParamExprId.INVALID
            if case .param_decl_type(da) = ka:
                if type_t_id.is_valid():
                    ea = expr_store.find_interned(
                        ParamExprNode.param_decl_ref(da, type_t_id)
                    )
            elif case .param_index_type(da, ia) = ka:
                if type_t_id.is_valid():
                    ea = expr_store.find_interned(
                        ParamExprNode.param_index_ref(da, ia, type_t_id)
                    )
            else:
                ea = expr_store.find_type(a)
            if case .param_decl_type(db) = kb:
                if type_t_id.is_valid():
                    eb = expr_store.find_interned(
                        ParamExprNode.param_decl_ref(db, type_t_id)
                    )
            elif case .param_index_type(db, ib) = kb:
                if type_t_id.is_valid():
                    eb = expr_store.find_interned(
                        ParamExprNode.param_index_ref(db, ib, type_t_id)
                    )
            else:
                eb = expr_store.find_type(b)
            if (
                ea.is_valid()
                and eb.is_valid()
                and ctx.assumptions.are_identical_under_assumptions(ea, eb)
            ):
                continue

        match (ka, kb):
            case (.struct_type(da, pa_span), .struct_type(db, pb_span)):
                if da != db or pa_span.count != pb_span.count:
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False
                var pa_list = List[ParamExprId]()
                var pb_list = List[ParamExprId]()
                var pav = type_arena.param_slice_view(pa_span)
                var pbv = type_arena.param_slice_view(pb_span)
                for i in range(len(pav)):
                    pa_list.append(pav[i])
                    pb_list.append(pbv[i])
                for i in range(len(pa_list)):
                    if _param_expr_values_unify(
                        pa_list[i],
                        pb_list[i],
                        ctx,
                        type_arena,
                        expr_store,
                        origin_arena,
                        work,
                        has_assump,
                    ):
                        continue
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False

            case (.tuple_type(sa), .tuple_type(sb)):
                if sa.count != sb.count:
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False
                var av = type_arena.type_slice_view(sa)
                var bv = type_arena.type_slice_view(sb)
                for i in range(len(av)):
                    work.append((av[i], bv[i]))

            case (.pointer_type(ia, aa, ma), .pointer_type(ib, ab, mb)):
                if aa != ab or ma != mb:
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False
                work.append((ia, ib))

            case (.ref_type(ia, oa, aa), .ref_type(ib, ob, ab)):
                if aa != ab:
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False
                if (
                    unify_origins(ctx, origin_arena, expr_store, oa, ob)
                    != TriBool.yes
                ):
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False
                work.append((ia, ib))

            case (.meta_type(ia), .meta_type(ib)):
                work.append((ia, ib))

            case (.some_trait(ia), .some_trait(ib)):
                work.append((ia, ib))

            case (.param_list_type(ia), .param_list_type(ib)):
                work.append((ia, ib))

            case (
                .fn_type(pa, aa, ra, ma_idx),
                .fn_type(pb, ab, rb, mb_idx),
            ):
                if (
                    pa.count != pb.count
                    or aa.count != ab.count
                    or ma_idx != mb_idx
                ):
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False
                var pav = type_arena.fn_param_slice_view(pa)
                var pbv = type_arena.fn_param_slice_view(pb)
                for i in range(len(pav)):
                    if (
                        pav[i].convention != pbv[i].convention
                        or pav[i].passing != pbv[i].passing
                    ):
                        if not has_assump:
                            unify_memo[memo_key] = False
                        return False
                    work.append((pav[i].type_id, pbv[i].type_id))
                var aav = type_arena.fn_param_slice_view(aa)
                var abv = type_arena.fn_param_slice_view(ab)
                for i in range(len(aav)):
                    if (
                        aav[i].convention != abv[i].convention
                        or aav[i].passing != abv[i].passing
                    ):
                        if not has_assump:
                            unify_memo[memo_key] = False
                        return False
                    work.append((aav[i].type_id, abv[i].type_id))
                work.append((ra, rb))

            case _:
                if ka != kb:
                    if not has_assump:
                        unify_memo[memo_key] = False
                    return False

    if not has_assump:
        unify_memo[memo_key] = True
    return True


def eval_defined_string(
    defines: DefinesTable,
    name: String,
    default_val: Optional[String],
    mut ctx: EvalContext,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    mut interner: StringInterner,
) -> EvalResult:
    var res = defines.lookup_defined_string(name, default_val, interner)
    if res.is_ok:
        return EvalResult.ok(res.value)
    var did = ctx._emit_diag(diag, res.err_code, span, res.err_msg)
    return EvalResult.failed(did)


def eval_defined_int(
    defines: DefinesTable,
    name: String,
    default_val: Optional[Int64],
    mut ctx: EvalContext,
    mut diag: DiagnosticEngine,
    span: FileSpan,
    int_tid: TypeId,
) -> EvalResult:
    var res = defines.lookup_defined_int(name, default_val, int_tid)
    if res.is_ok:
        return EvalResult.ok(res.value)
    var did = ctx._emit_diag(diag, res.err_code, span, res.err_msg)
    return EvalResult.failed(did)


def eval_defined_bool(
    defines: DefinesTable,
    name: String,
    default_val: Optional[Bool],
    mut ctx: EvalContext,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> EvalResult:
    var res = defines.lookup_defined_bool(name, default_val)
    if res.is_ok:
        return EvalResult.ok(res.value)
    var did = ctx._emit_diag(diag, res.err_code, span, res.err_msg)
    return EvalResult.failed(did)


def eval_defined_dtype(
    defines: DefinesTable,
    name: String,
    default_val: Optional[UInt16],
    mut ctx: EvalContext,
    mut diag: DiagnosticEngine,
    span: FileSpan,
) -> EvalResult:
    var res = defines.lookup_defined_dtype(name, default_val)
    if res.is_ok:
        return EvalResult.ok(res.value)
    var did = ctx._emit_diag(diag, res.err_code, span, res.err_msg)
    return EvalResult.failed(did)
