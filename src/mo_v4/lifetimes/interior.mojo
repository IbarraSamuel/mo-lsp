"""Flow-sensitive interior origin tracker and invalidation checker.

Tracks references derived from interior origins (e.g. `list["element"]`,
`lists.first["element"]`) across CFG blocks and join points, invalidating them
when the owning container (or an enclosing ancestor) is mutated or reassigned.

Field sensitivity & `__accesses(...)` precision:
- Mutating `lists.first` invalidates `lists.first["element"]`, NOT `lists.second["element"]`.
- Calling `fn(mut list) __accesses(imm list)` preserves interior references into `list`.
- Reassigning/mutating `list` invalidates interior references derived from `list`.
- Re-binding `ref r = list[]` restores `r` to valid state.
- Any reference or mutation marked `Indeterminate` suppresses dependent errors.

# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1635-1746,2042-2500,3011-3045
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import DiagId, DiagNote, Diagnostic, Severity, TextSpan
from mo_v4.core_ir import OpId, OriginKind, OriginRef, OriginTable, ValueId
from mo_v4.lifetimes.access_contract import (
    AccessContract,
    AccessKind,
    _path_covers,
    _split_dotted_path,
)


# ===-----------------------------------------------------------------------===#
# 3-State Interior Lattice
# ===-----------------------------------------------------------------------===#


struct InteriorState(Copyable, Movable):
    """3-state liveness/invalidation lattice for one interior-bearing binding.

    States:
    - `(is_valid=False, invalidated_op=INVALID)`: Never initialized.
    - `(is_valid=True,  invalidated_op=INVALID)`: Valid reference.
    - `(is_valid=False, invalidated_op=op)`:      Invalidated at `op`.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1635-1640,1733-1746
    """

    var is_valid: Bool
    var invalidated_op: OpId
    var invalidated_span: TextSpan
    var invalidated_reason: String
    var invalidated_interior_id: UInt32
    var is_indeterminate: Bool

    def __init__(
        out self,
        is_valid: Bool = False,
        invalidated_op: OpId = OpId.INVALID,
        invalidated_span: TextSpan = TextSpan.unknown(),
        invalidated_reason: String = "",
        invalidated_interior_id: UInt32 = UInt32(0),
        is_indeterminate: Bool = False,
    ):
        self.is_valid = is_valid
        self.invalidated_op = invalidated_op
        self.invalidated_span = invalidated_span.copy()
        self.invalidated_reason = invalidated_reason
        self.invalidated_interior_id = invalidated_interior_id
        self.is_indeterminate = is_indeterminate

    @staticmethod
    def never_init() -> Self:
        return Self(is_valid=False, invalidated_op=OpId.INVALID)

    @staticmethod
    def valid(is_indeterminate: Bool = False) -> Self:
        return Self(
            is_valid=True,
            invalidated_op=OpId.INVALID,
            is_indeterminate=is_indeterminate,
        )

    @staticmethod
    def invalidated(
        op: OpId,
        span: TextSpan,
        interior_id: UInt32,
        reason: String = "",
    ) -> Self:
        return Self(
            is_valid=False,
            invalidated_op=op,
            invalidated_span=span,
            invalidated_reason=reason,
            invalidated_interior_id=interior_id,
        )

    @always_inline
    def is_invalidated(self) -> Bool:
        return not self.is_valid and self.invalidated_op.is_valid()

    @always_inline
    def is_never_init(self) -> Bool:
        return not self.is_valid and not self.invalidated_op.is_valid()

    @staticmethod
    def merge(lhs: InteriorState, rhs: InteriorState) -> InteriorState:
        """CFG join rule: invalidation dominates valid; indeterminate propagates.

        # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1733-1746
        """
        if lhs.is_indeterminate or rhs.is_indeterminate:
            return Self(
                is_valid=lhs.is_valid and rhs.is_valid,
                invalidated_op=(
                    lhs.invalidated_op
                    if lhs.is_invalidated()
                    else rhs.invalidated_op
                ),
                invalidated_span=(
                    lhs.invalidated_span
                    if lhs.is_invalidated()
                    else rhs.invalidated_span
                ),
                invalidated_reason=(
                    lhs.invalidated_reason
                    if lhs.is_invalidated()
                    else rhs.invalidated_reason
                ),
                invalidated_interior_id=(
                    lhs.invalidated_interior_id
                    if lhs.is_invalidated()
                    else rhs.invalidated_interior_id
                ),
                is_indeterminate=True,
            )
        if lhs.is_invalidated():
            return lhs.copy()
        if rhs.is_invalidated():
            return rhs.copy()
        if lhs.is_never_init() or rhs.is_never_init():
            return Self.never_init()
        return Self.valid()

    def equals_state(self, rhs: InteriorState) -> Bool:
        return (
            self.is_valid == rhs.is_valid
            and self.invalidated_op == rhs.invalidated_op
            and self.invalidated_interior_id == rhs.invalidated_interior_id
            and self.is_indeterminate == rhs.is_indeterminate
        )


# ===-----------------------------------------------------------------------===#
# InteriorOriginEntry & InteriorBinding
# ===-----------------------------------------------------------------------===#


struct InteriorOriginEntry(Copyable, Movable):
    """Metadata for one tracked interior origin in a function body."""

    var id: UInt32
    var origin: OriginRef
    var base_origin: OriginRef
    var label: String
    var container_path: String
    var container_segments: List[String]
    var is_indeterminate: Bool

    def __init__(
        out self,
        id: UInt32,
        origin: OriginRef,
        base_origin: OriginRef,
        label: String,
        container_path: String,
        is_indeterminate: Bool = False,
    ):
        self.id = id
        self.origin = origin
        self.base_origin = base_origin
        self.label = label
        self.container_path = container_path
        self.container_segments = _split_dotted_path(container_path)
        self.is_indeterminate = is_indeterminate


struct InteriorBinding(Copyable, Movable):
    """Variable/SSA binding holding one or more tracked interior origins."""

    var name: String
    var value_id: ValueId
    var interior_ids: List[UInt32]
    var state: InteriorState

    def __init__(
        out self,
        name: String,
        value_id: ValueId = ValueId.INVALID,
        is_indeterminate: Bool = False,
    ):
        self.name = name
        self.value_id = value_id
        self.interior_ids = List[UInt32]()
        self.state = InteriorState.valid(is_indeterminate=is_indeterminate)


# ===-----------------------------------------------------------------------===#
# InteriorOriginTracker
# ===-----------------------------------------------------------------------===#


def _origin_is_descendant_of(
    table: OriginTable, descendant: OriginRef, ancestor: OriginRef
) -> Bool:
    """True if `descendant` equals `ancestor` or projects through it."""
    if not descendant.is_valid() or not ancestor.is_valid():
        return False
    var cur = descendant
    for _ in range(32):
        if cur == ancestor:
            return True
        if case .some(rec) = table.get(cur):
            if (
                rec.kind == OriginKind.INTERIOR
                or rec.kind == OriginKind.ORIGIN_ELEMENT
            ):
                cur = rec.parent
                continue
        break
    return False


struct InteriorOriginTracker(Copyable, Movable):
    """Per-function flow-sensitive interior origin tracker.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2042-2500
    """

    var entries: List[InteriorOriginEntry]
    var origin_to_id: Dict[UInt32, UInt32]
    var bindings: List[InteriorBinding]
    var name_to_binding: Dict[String, Int]
    var value_to_binding: Dict[UInt32, Int]
    var emitted_interior_ids: Set[UInt32]
    var diagnostics: List[Diagnostic]
    var _next_diag_id: UInt32

    def __init__(out self, next_diag_id: UInt32 = UInt32(0)):
        self.entries = List[InteriorOriginEntry]()
        self.origin_to_id = Dict[UInt32, UInt32]()
        self.bindings = List[InteriorBinding]()
        self.name_to_binding = Dict[String, Int]()
        self.value_to_binding = Dict[UInt32, Int]()
        self.emitted_interior_ids = Set[UInt32]()
        self.diagnostics = List[Diagnostic]()
        self._next_diag_id = next_diag_id

    def tracked_count(self) -> Int:
        return len(self.entries)

    def register_interior(
        mut self,
        origin: OriginRef,
        base_origin: OriginRef,
        label: String,
        container_path: String,
        is_indeterminate: Bool = False,
    ) -> UInt32:
        """Registers an interior origin derived from `base_origin`/`container_path`."""
        if origin.is_valid():
            if case .some(existing) = self.origin_to_id.find(origin.raw):
                if is_indeterminate:
                    self.entries[Int(existing)].is_indeterminate = True
                return existing
        var id = UInt32(len(self.entries))
        if origin.is_valid():
            self.origin_to_id[origin.raw] = id
        self.entries.append(
            InteriorOriginEntry(
                id=id,
                origin=origin,
                base_origin=base_origin,
                label=label,
                container_path=container_path,
                is_indeterminate=is_indeterminate,
            )
        )
        return id

    def register_from_origin_table(
        mut self,
        table: OriginTable,
        interior_origin: OriginRef,
        label: String,
        container_path: String,
        is_indeterminate: Bool = False,
    ) -> Optional[UInt32]:
        """Registers an `OriginKind.INTERIOR` node directly from `OriginTable`."""
        if not interior_origin.is_valid():
            return None
        if case .some(rec) = table.get(interior_origin):
            if rec.kind == OriginKind.INTERIOR:
                return Optional(
                    self.register_interior(
                        origin=interior_origin,
                        base_origin=rec.parent,
                        label=label,
                        container_path=container_path,
                        is_indeterminate=is_indeterminate,
                    )
                )
        return None

    def bind_ref(
        mut self,
        binding_name: String,
        interior_id: UInt32,
        value_id: ValueId = ValueId.INVALID,
        is_indeterminate: Bool = False,
    ):
        """Records that `binding_name` holds a reference with `interior_id`."""
        var bidx: Int
        if case .some(existing) = self.name_to_binding.find(binding_name):
            bidx = existing
            self.bindings[bidx].state = InteriorState.valid(
                is_indeterminate=is_indeterminate
            )
            if value_id.is_valid():
                self.bindings[bidx].value_id = value_id
                self.value_to_binding[value_id.raw] = bidx
        else:
            bidx = len(self.bindings)
            var b = InteriorBinding(binding_name, value_id, is_indeterminate)
            self.bindings.append(b^)
            self.name_to_binding[binding_name] = bidx
            if value_id.is_valid():
                self.value_to_binding[value_id.raw] = bidx

        ref ids = self.bindings[bidx].interior_ids
        var already = False
        for i in range(len(ids)):
            if ids[i] == interior_id:
                already = True
                break
        if not already:
            ids.append(interior_id)

    def alias_value(mut self, binding_name: String, alias_val: ValueId):
        """Associates a projection/load SSA `ValueId` with an existing binding."""
        if not alias_val.is_valid():
            return
        if case .some(bidx) = self.name_to_binding.find(binding_name):
            self.value_to_binding[alias_val.raw] = bidx

    def redefine_ref(
        mut self,
        binding_name: String,
        is_indeterminate: Bool = False,
    ):
        """Marks `binding_name` valid again after reassignment/rebind."""
        if case .some(bidx) = self.name_to_binding.find(binding_name):
            self.bindings[bidx].state = InteriorState.valid(
                is_indeterminate=is_indeterminate
            )

    def is_binding_valid(self, binding_name: String) -> Bool:
        if case .some(bidx) = self.name_to_binding.find(binding_name):
            return self.bindings[bidx].state.is_valid
        return True

    def is_binding_invalidated(self, binding_name: String) -> Bool:
        if case .some(bidx) = self.name_to_binding.find(binding_name):
            return self.bindings[bidx].state.is_invalidated()
        return False

    def _invalidate_matching_id(
        mut self,
        interior_id: UInt32,
        op_id: OpId,
        span: TextSpan,
        reason: String,
        is_indeterminate: Bool,
    ):
        var eff_op = op_id if op_id.is_valid() else OpId(UInt32(0))
        for bi in range(len(self.bindings)):
            ref b = self.bindings[bi]
            var holds = False
            for ii in range(len(b.interior_ids)):
                if b.interior_ids[ii] == interior_id:
                    holds = True
                    break
            if not holds:
                continue
            if is_indeterminate:
                b.state.is_indeterminate = True
                continue
            if not b.state.is_invalidated():
                b.state = InteriorState.invalidated(
                    eff_op, span, interior_id, reason
                )

    def invalidate_on_mutation(
        mut self,
        mutated_path: String,
        op_id: OpId,
        span: TextSpan,
        reason: String = "",
        is_indeterminate: Bool = False,
    ):
        """Invalidates all interior origins rooted at or beneath `mutated_path`.

        Field-sensitive:
        - mutating `list` invalidates `list["element"]` and `list.field["element"]`.
        - mutating `lists.first` invalidates `lists.first["element"]`, NOT
          `lists.second["element"]`.

        # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2140-2165
        """
        if mutated_path.byte_length() == 0 or len(self.entries) == 0:
            return
        var mut_segs = _split_dotted_path(mutated_path)
        if len(mut_segs) == 0:
            return
        for ei in range(len(self.entries)):
            ref ent = self.entries[ei]
            if len(ent.container_segments) == 0:
                continue
            if _path_covers(mut_segs, ent.container_segments):
                self._invalidate_matching_id(
                    ent.id,
                    op_id,
                    span,
                    reason,
                    is_indeterminate or ent.is_indeterminate,
                )

    def invalidate_on_origin_mutation(
        mut self,
        table: OriginTable,
        mutated_origin: OriginRef,
        op_id: OpId,
        span: TextSpan,
        reason: String = "",
        is_indeterminate: Bool = False,
    ):
        """Invalidates all interior origins whose base descends from `mutated_origin`.

        # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2142-2165,2428-2460
        """
        if not mutated_origin.is_valid() or len(self.entries) == 0:
            return
        var stack = List[OriginRef]()
        stack.append(mutated_origin)
        var steps = 0
        while len(stack) > 0 and steps < 64:
            steps += 1
            var cur = stack.pop()
            if not cur.is_valid():
                continue
            if case .some(rec) = table.get(cur):
                if rec.kind == OriginKind.UNION:
                    var mems = table.get_members(cur)
                    for mi in range(len(mems)):
                        stack.append(mems[mi])
                    continue
                if (
                    rec.kind == OriginKind.EMPTY
                    or rec.kind == OriginKind.UNTRACKED
                    or rec.kind == OriginKind.ANY
                    or rec.kind == OriginKind.STATIC
                ):
                    continue
            for ei in range(len(self.entries)):
                ref ent = self.entries[ei]
                if not ent.base_origin.is_valid():
                    continue
                if _origin_is_descendant_of(table, ent.base_origin, cur):
                    self._invalidate_matching_id(
                        ent.id,
                        op_id,
                        span,
                        reason,
                        is_indeterminate or ent.is_indeterminate,
                    )

    def invalidate_for_call_arg(
        mut self,
        contract: AccessContract,
        arg_path: String,
        default_mutating: Bool,
        op_id: OpId,
        span: TextSpan,
        arg_name: String = "",
        is_indeterminate: Bool = False,
    ):
        """Applies callee `__accesses(...)` refinement during invalidation.

        If `contract` declares `imm arg`, no interior reference into `arg` is
        invalidated. If `contract` declares `mut arg.first`, only interiors
        beneath `arg.first` are invalidated.

        # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:3275-3295
        """
        if not contract.has_contract or contract.is_indeterminate:
            if default_mutating:
                self.invalidate_on_mutation(
                    arg_path, op_id, span, "", is_indeterminate
                )
            return

        var any_override = False
        var arg_segs = _split_dotted_path(arg_path)
        for i in range(len(contract.entries)):
            ref ent = contract.entries[i]
            var matched = (
                ent.root() == arg_path
                or (arg_name.byte_length() > 0 and ent.root() == arg_name)
                or (
                    len(arg_segs) > 0
                    and (
                        _path_covers(arg_segs, ent.segments)
                        or _path_covers(ent.segments, arg_segs)
                    )
                )
            )
            if not matched:
                continue
            any_override = True
            if ent.kind.is_mutating():
                var eff_path = ent.path
                var ent_root = ent.root()
                if (
                    arg_name.byte_length() > 0
                    and arg_path.byte_length() > 0
                    and ent_root == arg_name
                    and ent_root != arg_path
                ):
                    var ebs = ent.path.as_bytes()
                    var rlen = ent_root.byte_length()
                    if len(ebs) <= rlen:
                        eff_path = arg_path
                    else:
                        var suffix = String(
                            StringSpan(unsafe_from_utf8=ebs[rlen:len(ebs)])
                        )
                        eff_path = String(t"{arg_path}{suffix}")
                self.invalidate_on_mutation(
                    eff_path, op_id, span, "", is_indeterminate
                )
        if not any_override and default_mutating:
            self.invalidate_on_mutation(
                arg_path, op_id, span, "", is_indeterminate
            )

    def _check_binding_idx(
        mut self,
        bidx: Int,
        span: TextSpan,
        depends_on_indeterminate: Bool,
    ) -> Optional[Diagnostic]:
        if bidx < 0 or bidx >= len(self.bindings):
            return None
        var st = self.bindings[bidx].state.copy()
        if not st.is_invalidated():
            return None
        if depends_on_indeterminate or st.is_indeterminate:
            return None
        var iid = st.invalidated_interior_id
        if Int(iid) >= len(self.entries):
            return None
        if self.entries[Int(iid)].is_indeterminate:
            return None
        if iid in self.emitted_interior_ids:
            return None
        self.emitted_interior_ids.add(iid)

        var label = self.entries[Int(iid)].label
        var notes = List[DiagNote]()
        if (
            st.invalidated_span.file_path != "<unknown>"
            or st.invalidated_span.start_byte != 0
        ):
            notes.append(
                DiagNote(
                    String("origin was invalidated here"),
                    st.invalidated_span,
                )
            )
        # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:3042-3044
        var msg = String(t"use of invalidated interior reference '{label}'")
        var did = DiagId(self._next_diag_id)
        self._next_diag_id += UInt32(1)
        var d = Diagnostic(
            did,
            Severity.ERROR,
            String("E_INTERIOR_INVALIDATED"),
            msg,
            span,
            notes,
            depends_on_indeterminate=False,
        )
        self.diagnostics.append(d.copy())
        return Optional(d^)

    def check_use(
        mut self,
        binding_name: String,
        span: TextSpan,
        depends_on_indeterminate: Bool = False,
    ) -> Optional[Diagnostic]:
        """Checks whether reading/dereferencing `binding_name` uses an invalidated ref."""
        if case .some(bidx) = self.name_to_binding.find(binding_name):
            return self._check_binding_idx(bidx, span, depends_on_indeterminate)
        return None

    def check_value_use(
        mut self,
        value_id: ValueId,
        span: TextSpan,
        depends_on_indeterminate: Bool = False,
    ) -> Optional[Diagnostic]:
        """Checks whether using SSA `value_id` touches an invalidated interior ref."""
        if not value_id.is_valid():
            return None
        if case .some(bidx) = self.value_to_binding.find(value_id.raw):
            return self._check_binding_idx(bidx, span, depends_on_indeterminate)
        return None

    def snapshot_states(self) -> List[InteriorState]:
        var out = List[InteriorState](capacity=len(self.bindings))
        for i in range(len(self.bindings)):
            out.append(self.bindings[i].state.copy())
        return out^

    def restore_states(mut self, snap: List[InteriorState]):
        var lim = len(snap) if len(snap) < len(self.bindings) else len(self.bindings)
        for i in range(lim):
            self.bindings[i].state = snap[i].copy()

    def merge_states(mut self, other: List[InteriorState]) -> Bool:
        """Joins `other` into current binding states; returns True if anything changed."""
        var changed = False
        var lim = len(other) if len(other) < len(self.bindings) else len(self.bindings)
        for i in range(lim):
            var merged = InteriorState.merge(self.bindings[i].state, other[i])
            if not merged.equals_state(self.bindings[i].state):
                self.bindings[i].state = merged^
                changed = True
        return changed

    def drain_diagnostics(mut self) -> List[Diagnostic]:
        var out = self.diagnostics.copy()
        self.diagnostics.clear()
        return out^
