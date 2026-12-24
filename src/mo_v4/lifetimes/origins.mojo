"""Two-tier body-local origins, place paths, origin sets, and subsumption.

Layer: `mo_v4.lifetimes` (depends on `base`, `core_ir`).

Wraps `OriginTable.fork_local()` so base/stdlib origins stay in a read-only
`FrozenArc` or mmap view while every body query allocates new `INTERIOR`,
`BINDING`, `ORIGIN_ELEMENT`, and `UNION` origins inside its body-local arena
with zero global `OriginArena` cloning.

# upstream: Mojo/lib/LowerLIT/LowerSemanticCF.cpp:124 (per-body scope isolation)
# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp (origin subsumption & interior origins)
"""

from std.collections import List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base import (
    AnalysisResult,
    DeclId,
    INVALID_RAW_ID,
    IndeterminateReason,
    SymId,
)
from mo_v4.core_ir import (
    OriginKind,
    OriginMutability,
    OriginRecord,
    OriginRef,
    OriginTable,
)


comptime _MAX_ORIGIN_DEPTH: Int = 32


# ===-----------------------------------------------------------------------===#
# PlacePath: field / element / deref projections rooted at a local binding
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct PlaceStepKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Projection step discriminator along a `PlacePath`."""

    var code: UInt8

    comptime FIELD = Self(0)
    comptime ELEMENT = Self(1)
    comptime UNKNOWN_ELEMENT = Self(2)
    comptime DEREF = Self(3)
    comptime INTERIOR = Self(4)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "field"
        if c == 1:
            return "elem"
        if c == 2:
            return "elem[*]"
        if c == 3:
            return "deref"
        if c == 4:
            return "interior"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct PlaceStep(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """One projection step in a `PlacePath`."""

    var kind: PlaceStepKind
    var sym_id: SymId
    var index: UInt32

    @staticmethod
    def field(sym_id: SymId, field_index: UInt32 = UInt32(0)) -> Self:
        return Self(PlaceStepKind.FIELD, sym_id, field_index)

    @staticmethod
    def element(index: UInt32) -> Self:
        return Self(PlaceStepKind.ELEMENT, SymId.INVALID, index)

    @staticmethod
    def unknown_element() -> Self:
        return Self(PlaceStepKind.UNKNOWN_ELEMENT, SymId.INVALID, UInt32(0))

    @staticmethod
    def deref() -> Self:
        return Self(PlaceStepKind.DEREF, SymId.INVALID, UInt32(0))

    @staticmethod
    def interior(tag_sym: SymId, field_index: UInt32 = UInt32(0)) -> Self:
        return Self(PlaceStepKind.INTERIOR, tag_sym, field_index)

    def overlaps_step(self, other: Self) -> Bool:
        """True if two projection steps at the same depth can alias."""
        if (
            self.kind == PlaceStepKind.UNKNOWN_ELEMENT
            and (
                other.kind == PlaceStepKind.ELEMENT
                or other.kind == PlaceStepKind.UNKNOWN_ELEMENT
            )
        ) or (
            other.kind == PlaceStepKind.UNKNOWN_ELEMENT
            and self.kind == PlaceStepKind.ELEMENT
        ):
            return True
        if self.kind != other.kind:
            return False
        if self.kind == PlaceStepKind.FIELD or self.kind == PlaceStepKind.INTERIOR:
            if self.sym_id.is_valid() and other.sym_id.is_valid():
                return self.sym_id == other.sym_id
            return self.index == other.index
        if self.kind == PlaceStepKind.ELEMENT:
            return self.index == other.index
        return True

    def write_to(self, mut writer: Some[Writer]):
        if self.kind == PlaceStepKind.FIELD:
            if self.sym_id.is_valid():
                writer.write(".f", self.sym_id.raw)
            else:
                writer.write(".#", self.index)
        elif self.kind == PlaceStepKind.ELEMENT:
            writer.write("[", self.index, "]")
        elif self.kind == PlaceStepKind.UNKNOWN_ELEMENT:
            writer.write("[*]")
        elif self.kind == PlaceStepKind.DEREF:
            writer.write("[]")
        elif self.kind == PlaceStepKind.INTERIOR:
            writer.write(".\"", self.sym_id.raw, "\"")


struct PlacePath(Copyable, Equatable, Hashable, Movable, Writable):
    """Canonical memory place path rooted at a binding/declaration."""

    var root_decl: DeclId
    var root_sym: SymId
    var root_slot: UInt32
    var steps: List[PlaceStep]
    var is_symbolic: Bool

    def __init__(
        out self,
        root_decl: DeclId = DeclId.INVALID,
        root_sym: SymId = SymId.INVALID,
        root_slot: UInt32 = UInt32(0),
        var steps: List[PlaceStep] = List[PlaceStep](),
        is_symbolic: Bool = False,
    ):
        self.root_decl = root_decl
        self.root_sym = root_sym
        self.root_slot = root_slot
        self.steps = steps^
        self.is_symbolic = is_symbolic

    @staticmethod
    def root(
        root_decl: DeclId,
        root_sym: SymId = SymId.INVALID,
        root_slot: UInt32 = UInt32(0),
    ) -> Self:
        return Self(
            root_decl=root_decl,
            root_sym=root_sym,
            root_slot=root_slot,
            is_symbolic=False,
        )

    @staticmethod
    def from_sym(root_sym: SymId, root_slot: UInt32 = UInt32(0)) -> Self:
        return Self(
            root_decl=DeclId.INVALID,
            root_sym=root_sym,
            root_slot=root_slot,
            is_symbolic=False,
        )

    @staticmethod
    def symbolic() -> Self:
        return Self(is_symbolic=True)

    @always_inline
    def has_known_root(self) -> Bool:
        return (
            not self.is_symbolic
            and (self.root_decl.is_valid() or self.root_sym.is_valid())
        )

    @always_inline
    def depth(self) -> Int:
        return len(self.steps)

    @always_inline
    def is_root(self) -> Bool:
        return len(self.steps) == 0

    def push_step(self, step: PlaceStep) -> Self:
        var next_steps = self.steps.copy()
        next_steps.append(step)
        return Self(
            self.root_decl,
            self.root_sym,
            self.root_slot,
            next_steps^,
            self.is_symbolic,
        )

    def push_field(
        self, field_sym: SymId, field_index: UInt32 = UInt32(0)
    ) -> Self:
        return self.push_step(PlaceStep.field(field_sym, field_index))

    def push_element(self, elem_index: UInt32) -> Self:
        return self.push_step(PlaceStep.element(elem_index))

    def push_unknown_element(self) -> Self:
        return self.push_step(PlaceStep.unknown_element())

    def push_deref(self) -> Self:
        return self.push_step(PlaceStep.deref())

    def push_interior(
        self, tag_sym: SymId, field_index: UInt32 = UInt32(0)
    ) -> Self:
        return self.push_step(PlaceStep.interior(tag_sym, field_index))

    def parent(self) -> Self:
        var next_steps = self.steps.copy()
        if len(next_steps) > 0:
            _ = next_steps.pop()
        return Self(
            self.root_decl,
            self.root_sym,
            self.root_slot,
            next_steps^,
            self.is_symbolic,
        )

    def same_root(self, other: Self) -> Bool:
        if self.is_symbolic or other.is_symbolic:
            return False
        if self.root_decl.is_valid() and other.root_decl.is_valid():
            return self.root_decl == other.root_decl
        if self.root_sym.is_valid() and other.root_sym.is_valid():
            return (
                self.root_sym == other.root_sym
                and self.root_slot == other.root_slot
            )
        return False

    def is_prefix_of(self, other: Self) -> Bool:
        """True iff `self` denotes `other` or a strictly enclosing place."""
        if not self.same_root(other):
            return False
        if len(self.steps) > len(other.steps):
            return False
        for i in range(len(self.steps)):
            if not self.steps[i].overlaps_step(other.steps[i]):
                return False
        return True

    def overlaps(self, other: Self) -> Bool:
        """True iff `self` and `other` can denote overlapping memory."""
        if not self.same_root(other):
            return False
        var min_len = (
            len(self.steps)
            if len(self.steps) < len(other.steps)
            else len(other.steps)
        )
        for i in range(min_len):
            if not self.steps[i].overlaps_step(other.steps[i]):
                return False
        return True

    def overlaps_result(self, other: Self) -> AnalysisResult[Bool]:
        """Tri-state overlap query returning `INDETERMINATE` for symbolic places."""
        if not self.has_known_root() or not other.has_known_root():
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        return AnalysisResult[Bool].known(self.overlaps(other))

    def __eq__(self, rhs: Self) -> Bool:
        if (
            self.is_symbolic != rhs.is_symbolic
            or self.root_decl != rhs.root_decl
            or self.root_sym != rhs.root_sym
            or self.root_slot != rhs.root_slot
            or len(self.steps) != len(rhs.steps)
        ):
            return False
        for i in range(len(self.steps)):
            if self.steps[i] != rhs.steps[i]:
                return False
        return True

    def __hash__[H: Hasher](self, mut hasher: H):
        self.is_symbolic.__hash__(hasher)
        self.root_decl.raw.__hash__(hasher)
        self.root_sym.raw.__hash__(hasher)
        self.root_slot.__hash__(hasher)
        UInt64(len(self.steps)).__hash__(hasher)
        for i in range(len(self.steps)):
            self.steps[i].__hash__(hasher)

    def write_to(self, mut writer: Some[Writer]):
        if self.is_symbolic:
            writer.write("<symbolic>")
            return
        if self.root_decl.is_valid():
            writer.write("d", self.root_decl.raw)
        elif self.root_sym.is_valid():
            writer.write("s", self.root_sym.raw, "@", self.root_slot)
        else:
            writer.write("<invalid>")
        for i in range(len(self.steps)):
            self.steps[i].write_to(writer)


# ===-----------------------------------------------------------------------===#
# Origin operations: interior creation, union, and read-only subsumption
# ===-----------------------------------------------------------------------===#


def _meet_mutability(
    a: OriginMutability, b: OriginMutability
) -> OriginMutability:
    """Meet mutability for origin unions (`imm` dominates `mut`)."""
    if a.is_mut() and b.is_mut():
        return OriginMutability.MUT
    return OriginMutability.IMM


def _same_origin_modulo_mut(
    table: OriginTable, a: OriginRef, b: OriginRef, depth: Int
) -> Bool:
    if a == b:
        return True
    if depth > _MAX_ORIGIN_DEPTH or not a.is_valid() or not b.is_valid():
        return False
    var ra_opt = table.get(a)
    var rb_opt = table.get(b)
    if not ra_opt or not rb_opt:
        return False
    var ra = ra_opt.value()
    var rb = rb_opt.value()
    if ra.kind != rb.kind:
        return False
    var k = ra.kind
    if (
        k == OriginKind.EMPTY
        or k == OriginKind.STATIC
        or k == OriginKind.EXTERNAL
        or k == OriginKind.UNTRACKED
        or k == OriginKind.ANY
    ):
        return True
    if k == OriginKind.PARAM:
        return (
            ra.decl_id == rb.decl_id
            and ra.sym_id == rb.sym_id
            and ra.member_start == rb.member_start
            and ra.depth == rb.depth
        )
    if k == OriginKind.BINDING:
        return (
            ra.sym_id == rb.sym_id
            and ra.member_start == rb.member_start
            and ra.depth == rb.depth
        )
    if k == OriginKind.INTERIOR:
        var same_field = (
            (ra.sym_id == rb.sym_id and ra.member_count == rb.member_count)
            if (ra.sym_id != INVALID_RAW_ID and rb.sym_id != INVALID_RAW_ID)
            else ra.member_count == rb.member_count
        )
        return same_field and _same_origin_modulo_mut(
            table, ra.parent, rb.parent, depth + 1
        )
    if k == OriginKind.ORIGIN_ELEMENT:
        return ra.member_start == rb.member_start and _same_origin_modulo_mut(
            table, ra.parent, rb.parent, depth + 1
        )
    if k == OriginKind.WITNESS_ORIGIN:
        return (
            ra.decl_id == rb.decl_id
            and ra.member_start == rb.member_start
            and _same_origin_modulo_mut(table, ra.parent, rb.parent, depth + 1)
        )
    return False


def _origin_covers_impl(
    table: OriginTable, sup: OriginRef, sub: OriginRef, depth: Int
) -> AnalysisResult[Bool]:
    if depth > _MAX_ORIGIN_DEPTH:
        return AnalysisResult[Bool].indeterminate(
            IndeterminateReason.FUEL_EXHAUSTED
        )
    if not sup.is_valid() or not sub.is_valid():
        return AnalysisResult[Bool].indeterminate(
            IndeterminateReason.SYMBOLIC_PARAM
        )
    if sup == sub:
        return AnalysisResult[Bool].known(True)

    var sup_opt = table.get(sup)
    var sub_opt = table.get(sub)
    if not sup_opt or not sub_opt:
        return AnalysisResult[Bool].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )

    var sup_r = sup_opt.value()
    var sub_r = sub_opt.value()

    if _same_origin_modulo_mut(table, sup, sub, depth):
        return AnalysisResult[Bool].known(True)

    # `ANY` covers every origin.
    if sup_r.kind == OriginKind.ANY:
        return AnalysisResult[Bool].known(True)

    # `EMPTY` and `UNTRACKED` are covered by every origin.
    if sub_r.kind == OriginKind.EMPTY or sub_r.kind == OriginKind.UNTRACKED:
        return AnalysisResult[Bool].known(True)

    # `sup` covers `union(sub_i)` iff `sup` covers every `sub_i`.
    if sub_r.kind == OriginKind.UNION:
        if sub_r.member_count == UInt32(0):
            return AnalysisResult[Bool].known(True)
        var saw_indet = False
        var indet_reason = IndeterminateReason.NONE
        for i in range(Int(sub_r.member_count)):
            var mem = table.get_member(sub, i)
            var res = _origin_covers_impl(table, sup, mem, depth + 1)
            if res.is_known():
                if not res.value.value():
                    return AnalysisResult[Bool].known(False)
            elif res.is_indeterminate():
                saw_indet = True
                if indet_reason.is_none():
                    indet_reason = res.reason
            else:
                return res^
        if saw_indet:
            return AnalysisResult[Bool].indeterminate(indet_reason)
        return AnalysisResult[Bool].known(True)

    # Non-empty, non-untracked `sub` cannot be covered by `EMPTY` or `UNTRACKED`.
    if sup_r.kind == OriginKind.EMPTY or sup_r.kind == OriginKind.UNTRACKED:
        return AnalysisResult[Bool].known(False)

    # `union(sup_j)` covers `sub` iff some `sup_j` covers `sub`.
    if sup_r.kind == OriginKind.UNION:
        if sup_r.member_count == UInt32(0):
            return AnalysisResult[Bool].known(False)
        var saw_indet = False
        var indet_reason = IndeterminateReason.NONE
        for i in range(Int(sup_r.member_count)):
            var mem = table.get_member(sup, i)
            var res = _origin_covers_impl(table, mem, sub, depth + 1)
            if res.is_known():
                if res.value.value():
                    return AnalysisResult[Bool].known(True)
            elif res.is_indeterminate():
                saw_indet = True
                if indet_reason.is_none():
                    indet_reason = res.reason
            else:
                return res^
        if saw_indet:
            return AnalysisResult[Bool].indeterminate(indet_reason)
        return AnalysisResult[Bool].known(False)

    # Projections on `sub`: `INTERIOR` and `ORIGIN_ELEMENT` are covered by
    # matching projections on a covered parent or by an enclosing parent origin.
    if sub_r.kind == OriginKind.INTERIOR:
        if not sub_r.parent.is_valid():
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if sup_r.kind == OriginKind.INTERIOR:
            var same_field = (
                (
                    sup_r.sym_id == sub_r.sym_id
                    and sup_r.member_count == sub_r.member_count
                )
                if (
                    sup_r.sym_id != INVALID_RAW_ID
                    and sub_r.sym_id != INVALID_RAW_ID
                )
                else sup_r.member_count == sub_r.member_count
            )
            if same_field:
                return _origin_covers_impl(
                    table, sup_r.parent, sub_r.parent, depth + 1
                )
            return AnalysisResult[Bool].known(False)
        return _origin_covers_impl(table, sup, sub_r.parent, depth + 1)

    if sub_r.kind == OriginKind.ORIGIN_ELEMENT:
        if not sub_r.parent.is_valid():
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if (
            sup_r.kind == OriginKind.ORIGIN_ELEMENT
            and sup_r.member_start == sub_r.member_start
        ):
            return _origin_covers_impl(
                table, sup_r.parent, sub_r.parent, depth + 1
            )
        return _origin_covers_impl(table, sup, sub_r.parent, depth + 1)

    if sub_r.kind == OriginKind.WITNESS_ORIGIN:
        if not sub_r.parent.is_valid():
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        if (
            sup_r.kind == OriginKind.WITNESS_ORIGIN
            and sup_r.decl_id == sub_r.decl_id
            and sup_r.member_start == sub_r.member_start
        ):
            return _origin_covers_impl(
                table, sup_r.parent, sub_r.parent, depth + 1
            )
        return AnalysisResult[Bool].known(False)

    return AnalysisResult[Bool].known(False)


def origin_covers(
    table: OriginTable, sup: OriginRef, sub: OriginRef
) -> AnalysisResult[Bool]:
    """Read-only structural origin subsumption (`sup` covers `sub`) modulo mutability.

    Returns `INDETERMINATE` when either ref is invalid, missing from `table`,
    symbolic with unresolved parent, or exceeds the recursion depth guard.
    Never mutates `table` or `TIER_BASE`.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp
    """
    return _origin_covers_impl(table, sup, sub, 0)


def create_interior_origin(
    mut table: OriginTable,
    parent: OriginRef,
    field_sym: SymId,
    field_index: UInt32 = UInt32(0),
    mutability: Optional[OriginMutability] = None,
) -> OriginRef:
    """Intern a body-local `OriginKind.INTERIOR` projection under `parent`.

    Inherits `parent`'s mutability when `mutability` is `None`. Allocates only
    in `TIER_BODY_LOCAL`, never modifying `TIER_BASE`.
    """
    if not parent.is_valid():
        return OriginRef.INVALID
    var eff_mut = OriginMutability.IMM
    if case .some(m) = mutability:
        eff_mut = m
    elif case .some(pr) = table.get(parent):
        eff_mut = pr.mutability
    return table.intern_local(
        OriginRecord.interior(eff_mut, parent, field_sym.raw, field_index)
    )


def union_origins(
    mut table: OriginTable, a: OriginRef, b: OriginRef
) -> OriginRef:
    """Union two origins into `TIER_BODY_LOCAL` using meet mutability.

    Flattens nested unions, drops `EMPTY`, deduplicates, and leaves `TIER_BASE`
    untouched.
    """
    if not a.is_valid():
        return b
    if not b.is_valid():
        return a
    if a == b:
        return a
    var ma = OriginMutability.IMM
    var mb = OriginMutability.IMM
    if case .some(ra) = table.get(a):
        ma = ra.mutability
    if case .some(rb) = table.get(b):
        mb = rb.mutability
    var eff_mut = _meet_mutability(ma, mb)
    var members = List[OriginRef](capacity=2)
    members.append(a)
    members.append(b)
    return table.intern_local_union(eff_mut, members)


def union_origin_list(
    mut table: OriginTable,
    members: Span[OriginRef, _],
    mutability: Optional[OriginMutability] = None,
) -> OriginRef:
    """Union an arbitrary slice of origins into `TIER_BODY_LOCAL`."""
    if len(members) == 0:
        var m = mutability.or_else(OriginMutability.IMM)
        return table.intern_local(OriginRecord.empty(m))
    if len(members) == 1:
        return members[0]
    var eff_mut = OriginMutability.MUT
    if case .some(m) = mutability:
        eff_mut = m
    else:
        for i in range(len(members)):
            if not members[i].is_valid():
                continue
            if case .some(r) = table.get(members[i]):
                eff_mut = _meet_mutability(eff_mut, r.mutability)
    return table.intern_local_union(eff_mut, members)


# ===-----------------------------------------------------------------------===#
# OriginSet: compact sorted deduplicated set of `OriginRef`s
# ===-----------------------------------------------------------------------===#


struct OriginSet(Copyable, Movable, Writable):
    """Sorted, deduplicated set of `OriginRef` handles with indeterminacy tracking."""

    var members: List[OriginRef]
    var has_indeterminate: Bool

    def __init__(out self):
        self.members = List[OriginRef]()
        self.has_indeterminate = False

    @staticmethod
    def singleton(ref_id: OriginRef) -> Self:
        var out = Self()
        _ = out.add(ref_id)
        return out^

    @always_inline
    def is_empty(self) -> Bool:
        return len(self.members) == 0

    @always_inline
    def count(self) -> Int:
        return len(self.members)

    def clear(mut self):
        self.members.clear()
        self.has_indeterminate = False

    def mark_indeterminate(mut self):
        self.has_indeterminate = True

    def _find_pos(self, ref_id: OriginRef) -> Tuple[Bool, Int]:
        var lo = 0
        var hi = len(self.members)
        while lo < hi:
            var mid = (lo + hi) // 2
            var cur = self.members[mid].raw
            if cur == ref_id.raw:
                return (True, mid)
            if cur < ref_id.raw:
                lo = mid + 1
            else:
                hi = mid
        return (False, lo)

    def contains(self, ref_id: OriginRef) -> Bool:
        if not ref_id.is_valid():
            return False
        return self._find_pos(ref_id)[0]

    def add(mut self, ref_id: OriginRef) -> Bool:
        if not ref_id.is_valid():
            self.has_indeterminate = True
            return False
        var pos = self._find_pos(ref_id)
        if pos[0]:
            return False
        self.members.insert(pos[1], ref_id)
        return True

    def add_flattened(mut self, table: OriginTable, ref_id: OriginRef):
        """Flatten `UNION` nodes and skip `EMPTY` before inserting."""
        if not ref_id.is_valid():
            self.has_indeterminate = True
            return
        var stack = List[OriginRef]()
        stack.append(ref_id)
        var steps = 0
        while len(stack) > 0 and steps < 256:
            steps += 1
            var cur = stack.pop()
            if not cur.is_valid():
                self.has_indeterminate = True
                continue
            var rec_opt = table.get(cur)
            if not rec_opt:
                self.has_indeterminate = True
                continue
            var rec = rec_opt.value()
            if rec.kind == OriginKind.EMPTY:
                continue
            if rec.kind == OriginKind.UNION:
                for i in range(Int(rec.member_count)):
                    stack.append(table.get_member(cur, i))
                continue
            _ = self.add(cur)

    def merge_from(mut self, other: Self) -> Bool:
        var changed = False
        if other.has_indeterminate and not self.has_indeterminate:
            self.has_indeterminate = True
            changed = True
        for i in range(len(other.members)):
            if self.add(other.members[i]):
                changed = True
        return changed

    def to_origin_ref(
        self,
        mut table: OriginTable,
        mutability: Optional[OriginMutability] = None,
    ) -> OriginRef:
        return union_origin_list(table, self.members, mutability)

    def covers_ref(
        self, table: OriginTable, sub: OriginRef
    ) -> AnalysisResult[Bool]:
        if self.has_indeterminate:
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        var saw_indet = False
        var indet_reason = IndeterminateReason.NONE
        for i in range(len(self.members)):
            var r = origin_covers(table, self.members[i], sub)
            if r.is_known():
                if r.value.value():
                    return AnalysisResult[Bool].known(True)
            elif r.is_indeterminate():
                saw_indet = True
                if indet_reason.is_none():
                    indet_reason = r.reason
        if saw_indet:
            return AnalysisResult[Bool].indeterminate(indet_reason)
        return AnalysisResult[Bool].known(False)

    def overlaps(
        self, table: OriginTable, other: Self
    ) -> AnalysisResult[Bool]:
        if self.has_indeterminate or other.has_indeterminate:
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        var saw_indet = False
        var indet_reason = IndeterminateReason.NONE
        for i in range(len(self.members)):
            for j in range(len(other.members)):
                var a = self.members[i]
                var b = other.members[j]
                var r1 = origin_covers(table, a, b)
                if r1.is_known() and r1.value.value():
                    return AnalysisResult[Bool].known(True)
                var r2 = origin_covers(table, b, a)
                if r2.is_known() and r2.value.value():
                    return AnalysisResult[Bool].known(True)
                if r1.is_indeterminate():
                    saw_indet = True
                    if indet_reason.is_none():
                        indet_reason = r1.reason
                if r2.is_indeterminate():
                    saw_indet = True
                    if indet_reason.is_none():
                        indet_reason = r2.reason
        if saw_indet:
            return AnalysisResult[Bool].indeterminate(indet_reason)
        return AnalysisResult[Bool].known(False)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("{")
        for i in range(len(self.members)):
            if i > 0:
                writer.write(", ")
            self.members[i].write_to(writer)
        if self.has_indeterminate:
            if len(self.members) > 0:
                writer.write(", ")
            writer.write("?")
        writer.write("}")


# ===-----------------------------------------------------------------------===#
# BodyOriginArena: two-tier query-local wrapper over `OriginTable.fork_local()`
# ===-----------------------------------------------------------------------===#


struct BodyOriginArena(Copyable, Movable):
    """Per-body origin arena sharing a read-only `TIER_BASE` via `fork_local()`.

    All new origins interned through this arena live strictly in
    `TIER_BODY_LOCAL`; the backing `FrozenArc` or mmap view is never cloned or
    mutated.
    """

    var table: OriginTable

    def __init__(out self):
        """Construct a standalone body arena backed by an empty frozen base."""
        var base = OriginTable()
        base.freeze_base()
        self.table = base.fork_local()

    def __init__(out self, base: OriginTable):
        """Fork a body-local arena sharing `base`'s frozen or viewed `TIER_BASE`."""
        self.table = base.fork_local()

    @staticmethod
    def fork_from(base: OriginTable) -> Self:
        """Fork a body-local arena sharing `base`'s frozen or viewed `TIER_BASE`."""
        return Self.from_table(base.fork_local())

    @staticmethod
    def from_table(var table: OriginTable) -> Self:
        var out = Self()
        out.table = table^
        return out^

    @always_inline
    def base_len(self) -> Int:
        return self.table.base_len()

    @always_inline
    def local_len(self) -> Int:
        return self.table.local_len()

    @always_inline
    def is_base_frozen(self) -> Bool:
        return self.table.is_base_frozen()

    def reset_local(mut self):
        self.table.reset_local()

    def get(self, ref_id: OriginRef) -> Optional[OriginRecord]:
        return self.table.get(ref_id)

    def get_member(self, ref_id: OriginRef, idx: Int) -> OriginRef:
        return self.table.get_member(ref_id, idx)

    def get_members(self, ref_id: OriginRef) -> List[OriginRef]:
        return self.table.get_members(ref_id)

    def is_mutable(self, ref_id: OriginRef) -> Bool:
        return self.table.is_mutable(ref_id)

    def intern_empty(
        mut self, mutability: OriginMutability = OriginMutability.IMM
    ) -> OriginRef:
        return self.table.intern_local(OriginRecord.empty(mutability))

    def intern_static(
        mut self, mutability: OriginMutability = OriginMutability.IMM
    ) -> OriginRef:
        return self.table.intern_local(OriginRecord.static_origin(mutability))

    def intern_external(
        mut self, mutability: OriginMutability = OriginMutability.IMM
    ) -> OriginRef:
        return self.table.intern_local(OriginRecord.external(mutability))

    def intern_untracked(
        mut self, mutability: OriginMutability = OriginMutability.MUT
    ) -> OriginRef:
        return self.table.intern_local(OriginRecord.untracked(mutability))

    def intern_any(
        mut self, mutability: OriginMutability = OriginMutability.MUT
    ) -> OriginRef:
        return self.table.intern_local(OriginRecord.any_origin(mutability))

    def intern_param(
        mut self,
        mutability: OriginMutability,
        decl_id: UInt32,
        sym_id: UInt32,
        index: UInt32,
        depth: UInt32 = UInt32(0),
    ) -> OriginRef:
        return self.table.intern_local(
            OriginRecord.param(mutability, decl_id, sym_id, index, depth)
        )

    def intern_binding(
        mut self,
        mutability: OriginMutability,
        sym_id: UInt32,
        slot: UInt32,
        depth: UInt32 = UInt32(0),
    ) -> OriginRef:
        return self.table.intern_local(
            OriginRecord.binding(mutability, sym_id, slot, depth)
        )

    def binding_origin_for(
        mut self,
        sym_id: SymId,
        slot: UInt32,
        is_mut: Bool,
        depth: UInt32 = UInt32(0),
    ) -> OriginRef:
        var m = OriginMutability.MUT if is_mut else OriginMutability.IMM
        return self.intern_binding(m, sym_id.raw, slot, depth)

    def intern_interior(
        mut self,
        parent: OriginRef,
        field_sym: SymId,
        field_index: UInt32 = UInt32(0),
        mutability: Optional[OriginMutability] = None,
    ) -> OriginRef:
        return create_interior_origin(
            self.table, parent, field_sym, field_index, mutability
        )

    def intern_element(
        mut self,
        parent: OriginRef,
        elem_index: UInt32,
        mutability: Optional[OriginMutability] = None,
    ) -> OriginRef:
        if not parent.is_valid():
            return OriginRef.INVALID
        var eff_mut = OriginMutability.IMM
        if case .some(m) = mutability:
            eff_mut = m
        elif case .some(pr) = self.table.get(parent):
            eff_mut = pr.mutability
        return self.table.intern_local(
            OriginRecord.origin_element(eff_mut, parent, elem_index)
        )

    def union(mut self, a: OriginRef, b: OriginRef) -> OriginRef:
        return union_origins(self.table, a, b)

    def union_many(
        mut self,
        members: Span[OriginRef, _],
        mutability: Optional[OriginMutability] = None,
    ) -> OriginRef:
        return union_origin_list(self.table, members, mutability)

    def covers(self, sup: OriginRef, sub: OriginRef) -> AnalysisResult[Bool]:
        return origin_covers(self.table, sup, sub)

    def origin_for_place(
        mut self, place: PlacePath, root: OriginRef, is_mut: Bool
    ) -> OriginRef:
        """Project a `PlacePath` onto nested local `INTERIOR` / `ORIGIN_ELEMENT` origins."""
        if not root.is_valid() or place.is_symbolic:
            return OriginRef.INVALID
        var cur = root
        var m = OriginMutability.MUT if is_mut else OriginMutability.IMM
        for i in range(len(place.steps)):
            var step = place.steps[i]
            if (
                step.kind == PlaceStepKind.FIELD
                or step.kind == PlaceStepKind.INTERIOR
            ):
                cur = create_interior_origin(
                    self.table, cur, step.sym_id, step.index, Optional(m)
                )
            elif step.kind == PlaceStepKind.ELEMENT:
                cur = self.intern_element(cur, step.index, Optional(m))
            elif step.kind == PlaceStepKind.UNKNOWN_ELEMENT:
                # Unknown dynamic index collapses conservatively to parent.
                continue
            elif step.kind == PlaceStepKind.DEREF:
                continue
        return cur

    def root_origin(self, ref_id: OriginRef) -> OriginRef:
        """Follow parent pointers to the root non-projection origin."""
        var cur = ref_id
        var steps = 0
        while cur.is_valid() and steps < _MAX_ORIGIN_DEPTH:
            var rec_opt = self.table.get(cur)
            if not rec_opt:
                return OriginRef.INVALID
            var rec = rec_opt.value()
            if (
                rec.kind == OriginKind.INTERIOR
                or rec.kind == OriginKind.ORIGIN_ELEMENT
                or rec.kind == OriginKind.WITNESS_ORIGIN
            ):
                if not rec.parent.is_valid():
                    return cur
                cur = rec.parent
                steps += 1
            else:
                return cur
        return cur

    def is_derived_from(self, derived: OriginRef, root: OriginRef) -> Bool:
        """True iff `derived` equals `root` or projects through `parent` to `root`."""
        if not derived.is_valid() or not root.is_valid():
            return False
        var cur = derived
        var steps = 0
        while cur.is_valid() and steps < _MAX_ORIGIN_DEPTH:
            if cur == root or _same_origin_modulo_mut(
                self.table, cur, root, 0
            ):
                return True
            var rec_opt = self.table.get(cur)
            if not rec_opt:
                return False
            var rec = rec_opt.value()
            if (
                rec.kind == OriginKind.INTERIOR
                or rec.kind == OriginKind.ORIGIN_ELEMENT
                or rec.kind == OriginKind.WITNESS_ORIGIN
            ):
                cur = rec.parent
                steps += 1
            else:
                return False
        return False
