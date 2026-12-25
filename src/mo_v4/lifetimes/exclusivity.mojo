"""Call-site and scope exclusivity checker on CoreIR two-tier origins.

Detects overlapping `mut`+`mut` and `mut`+`read` aliasing conflicts across
call arguments and closure captures while permitting:
- Multiple immutable (`read`/`imm`) borrows of the same place/origin;
- Disjoint field mutable borrows (e.g. `pair.first` and `pair.second`);
- Disjoint concrete element borrows (`tup[0]` and `tup[1]`).

Suppresses any conflict depending on `Indeterminate`, `UNTRACKED`, or `ANY`.

# upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1551-1710
# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:1482-1529
"""

from std.collections import Dict, List, Optional

from mo_v4.base import (
    AnalysisResult,
    DiagId,
    DiagNote,
    Diagnostic,
    INVALID_RAW_ID,
    IndeterminateReason,
    Severity,
    TextSpan,
)
from mo_v4.core_ir import OriginKind, OriginRef, OriginTable
from mo_v4.lifetimes.access_contract import (
    AccessContract,
    AccessKind,
    _split_dotted_path,
)


# ===-----------------------------------------------------------------------===#
# Path overlap helper
# ===-----------------------------------------------------------------------===#


def _split_place_segments(path: String) -> List[String]:
    """Splits dotted and subscripted place paths (`a.b[0]` -> `['a', 'b', '[0]']`).

    Preserves disjointness of sibling fields (`pair.first` vs `pair.second`)
    and concrete element indices (`tuple[0]` vs `tuple[1]`), while overlapping
    indexed accesses with their owning container (`tuple[0]` vs `tuple`).
    """
    var out = List[String]()
    var bs = path.as_bytes()
    var n = len(bs)
    var seg_start = 0
    var in_bracket = False
    for i in range(n):
        var b = bs[i]
        if b == 0x5B:  # '['
            if i > seg_start and not in_bracket:
                var seg = String(StringSpan(unsafe_from_utf8=bs[seg_start:i]))
                if seg.byte_length() > 0:
                    out.append(seg^)
                seg_start = i
            in_bracket = True
        elif b == 0x5D and in_bracket:  # ']'
            var seg = String(StringSpan(unsafe_from_utf8=bs[seg_start : i + 1]))
            if seg.byte_length() > 0:
                out.append(seg^)
            seg_start = i + 1
            in_bracket = False
        elif b == 0x2E and not in_bracket:  # '.'
            if i > seg_start:
                var seg = String(StringSpan(unsafe_from_utf8=bs[seg_start:i]))
                if seg.byte_length() > 0:
                    out.append(seg^)
            seg_start = i + 1
    if seg_start < n:
        var seg = String(StringSpan(unsafe_from_utf8=bs[seg_start:n]))
        if seg.byte_length() > 0:
            out.append(seg^)
    return out^


def _rewrite_contract_path(
    ent_path: String, ent_root: String, arg_name: String, arg_path: String
) -> String:
    """Rewrites a formal callee `__accesses` path onto the caller argument path."""
    if (
        arg_name.byte_length() == 0
        or arg_path.byte_length() == 0
        or ent_root != arg_name
        or ent_root == arg_path
    ):
        return ent_path
    var ebs = ent_path.as_bytes()
    var rlen = ent_root.byte_length()
    if len(ebs) <= rlen:
        return arg_path
    var suffix = String(StringSpan(unsafe_from_utf8=ebs[rlen:len(ebs)]))
    return String(t"{arg_path}{suffix}")


def _paths_overlap(a: List[String], b: List[String]) -> Bool:
    """True if `a` and `b` denote the same place or one is a prefix of the other.

    Disjoint sibling fields (`['pair', 'first']` vs `['pair', 'second']`)
    return False.
    """
    if len(a) == 0 or len(b) == 0:
        return False
    var lim = len(a) if len(a) < len(b) else len(b)
    for i in range(lim):
        if a[i] != b[i]:
            return False
    return True


def _format_arg_desc(is_mut: Bool, arg_idx: Optional[UInt32], arg_name: String) -> String:
    var adv = "mutably" if is_mut else "immutably"
    if not arg_idx:
        return String(t"{adv} as an implicit closure capture")
    if arg_name.byte_length() > 0:
        return String(t"{adv} to '{arg_name}' argument")
    if arg_idx.value() >= UInt32(0xFFFF_0000):
        return String(t"{adv} to '' argument")
    return String(t"{adv} to argument #{arg_idx.value()}")


# ===-----------------------------------------------------------------------===#
# ActiveBorrow, ExclusivityViolation, ExclusivityState
# ===-----------------------------------------------------------------------===#


struct ActiveBorrow(Copyable, Movable):
    """One recorded borrow/access entry at a call site or borrow scope.

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1478-1480
    """

    var arg_idx: Optional[UInt32]
    var place_key: String
    var segments: List[String]
    var origin: OriginRef
    var is_mut: Bool
    var is_leaf: Bool
    var is_indeterminate: Bool
    var arg_name: String
    var span: TextSpan
    var is_by_ref_result: Bool
    var is_star_unpack: Bool
    var is_embedded: Bool
    var embedded_type_name: String

    def __init__(
        out self,
        arg_idx: Optional[UInt32],
        place_key: String,
        is_mut: Bool,
        span: TextSpan = TextSpan.unknown(),
        origin: OriginRef = OriginRef.INVALID,
        is_leaf: Bool = True,
        is_indeterminate: Bool = False,
        arg_name: String = "",
        is_by_ref_result: Bool = False,
        is_star_unpack: Bool = False,
        is_embedded: Bool = False,
        embedded_type_name: String = "",
    ):
        self.arg_idx = arg_idx
        self.place_key = place_key
        self.segments = _split_place_segments(place_key)
        self.origin = origin
        self.is_mut = is_mut
        self.is_leaf = is_leaf
        self.is_indeterminate = is_indeterminate
        self.arg_name = arg_name
        self.span = span.copy()
        self.is_by_ref_result = is_by_ref_result
        self.is_star_unpack = is_star_unpack
        self.is_embedded = is_embedded
        self.embedded_type_name = embedded_type_name


struct ExclusivityViolation(Copyable, Movable):
    """Detected overlapping `mut`+`mut` or `mut`+`read` borrow conflict.

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1678-1710
    """

    var prev: ActiveBorrow
    var cur: ActiveBorrow
    var conflicting_place: String
    var conflicting_origin: OriginRef
    var callee_name: String

    def __init__(
        out self,
        prev: ActiveBorrow,
        cur: ActiveBorrow,
        conflicting_place: String,
        conflicting_origin: OriginRef = OriginRef.INVALID,
        callee_name: String = "",
    ):
        self.prev = prev.copy()
        self.cur = cur.copy()
        self.conflicting_place = conflicting_place
        self.conflicting_origin = conflicting_origin
        self.callee_name = callee_name

    def to_diagnostic(self, diag_id: DiagId) -> Diagnostic:
        var prev_desc = _format_arg_desc(
            self.prev.is_mut, self.prev.arg_idx, self.prev.arg_name
        )
        var target = (
            String(t"call to '{self.callee_name}'")
            if self.callee_name.byte_length() > 0
            else String("call")
        )
        var place_suffix = (
            String(t" (origin '{self.conflicting_place}')")
            if self.conflicting_place.byte_length() > 0
            else String("")
        )
        # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1687-1706
        var msg: String
        if self.cur.is_by_ref_result:
            msg = String(
                t"aliasing values passed {prev_desc} and constructed as a"
                t" result in {target}{place_suffix}"
            )
        else:
            var cur_desc = _format_arg_desc(
                self.cur.is_mut, self.cur.arg_idx, self.cur.arg_name
            )
            msg = String(
                t"aliasing values passed {prev_desc} and passed {cur_desc} in"
                t" {target}{place_suffix}"
            )
        var notes = List[DiagNote]()
        # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1753-1786
        if self.cur.is_by_ref_result:
            notes.append(
                DiagNote(
                    String(
                        "introduce a temporary to avoid mutating the call"
                        " result while accessing it through an argument"
                    ),
                    self.cur.span,
                )
            )
        elif self.cur.is_star_unpack:
            var conv_s = "mut" if self.cur.is_mut else "imm"
            notes.append(
                DiagNote(
                    String(
                        t"'{self.conflicting_place}' value is passed through"
                        t" aliasing '{conv_s}' argument '{self.cur.arg_name}'"
                        t" by a '*' unpack"
                    ),
                    self.cur.span,
                )
            )
        elif (
            self.cur.is_embedded
            and self.cur.embedded_type_name.byte_length() > 0
        ):
            notes.append(
                DiagNote(
                    String(
                        t"'{self.conflicting_place}' memory accessed through"
                        t" reference embedded in value of type"
                        t" '{self.cur.embedded_type_name}'"
                    ),
                    self.cur.span,
                )
            )
        if (
            self.prev.span.file_path != "<unknown>"
            or self.prev.span.start_byte != 0
        ):
            notes.append(
                DiagNote(String("previous borrow occurs here"), self.prev.span)
            )
        return Diagnostic(
            diag_id,
            Severity.ERROR,
            String("E_EXCLUSIVITY_CONFLICT"),
            msg,
            self.cur.span,
            notes,
            depends_on_indeterminate=False,
        )


struct ExclusivityState(Copyable, Movable):
    """Per-call-site or per-scope table of active borrows."""

    var borrows: List[ActiveBorrow]
    var origin_index: Dict[UInt32, Int]
    var witness_indices: List[Int]
    var has_any_origin_access: Bool

    def __init__(out self):
        self.borrows = List[ActiveBorrow]()
        self.origin_index = Dict[UInt32, Int]()
        self.witness_indices = List[Int]()
        self.has_any_origin_access = False

    def clear(mut self):
        self.borrows.clear()
        self.origin_index.clear()
        self.witness_indices.clear()
        self.has_any_origin_access = False

    def borrow_count(self) -> Int:
        return len(self.borrows)

    def add_borrow(mut self, var borrow: ActiveBorrow) -> Int:
        var idx = len(self.borrows)
        if borrow.origin.is_valid():
            self.origin_index[borrow.origin.raw] = idx
        self.borrows.append(borrow^)
        return idx


# ===-----------------------------------------------------------------------===#
# ExclusivityChecker
# ===-----------------------------------------------------------------------===#


struct ExclusivityChecker(Copyable, Movable):
    """Checks aliasing exclusivity across call arguments and closure captures.

    # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1555-1710
    """

    var state: ExclusivityState
    var strict_generic_exclusivity: Bool
    var nested_read_only: Bool
    var nested_read_none: Bool
    var callee_name: String
    var violations: List[ExclusivityViolation]

    def __init__(
        out self,
        strict_generic_exclusivity: Bool = False,
        nested_read_only: Bool = False,
        nested_read_none: Bool = False,
        callee_name: String = "",
    ):
        self.state = ExclusivityState()
        self.strict_generic_exclusivity = strict_generic_exclusivity
        self.nested_read_only = nested_read_only
        self.nested_read_none = nested_read_none
        self.callee_name = callee_name
        self.violations = List[ExclusivityViolation]()

    def reset_for_call(
        mut self,
        callee_name: String = "",
        nested_read_only: Bool = False,
        nested_read_none: Bool = False,
    ):
        self.state.clear()
        self.callee_name = callee_name
        self.nested_read_only = nested_read_only
        self.nested_read_none = nested_read_none

    def _same_access_unit(
        self, a: Optional[UInt32], b: Optional[UInt32]
    ) -> Bool:
        if not a and not b:
            return True
        if a and b:
            return a.value() == b.value()
        return False

    def _has_conflict(
        self,
        prev: ActiveBorrow,
        cur_arg_idx: Optional[UInt32],
        cur_is_mut: Bool,
        cur_is_leaf: Bool,
    ) -> Bool:
        if self._same_access_unit(prev.arg_idx, cur_arg_idx):
            return False
        if not cur_is_mut and not prev.is_mut:
            return False
        return cur_is_leaf or prev.is_leaf

    def check_place_access(
        mut self,
        arg_idx: Optional[UInt32],
        place_path: String,
        is_mut: Bool,
        span: TextSpan = TextSpan.unknown(),
        arg_name: String = "",
        origin: OriginRef = OriginRef.INVALID,
        is_indeterminate: Bool = False,
        is_arg_storage: Bool = True,
        is_by_ref_result: Bool = False,
        is_star_unpack: Bool = False,
        embedded_type_name: String = "",
    ) -> Bool:
        """Checks a named place access (e.g. `pair.first`).

        Returns True if no conflict was detected, False if a conflict was
        recorded in `self.violations`.

        # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:345-372
        """
        if is_indeterminate or place_path.byte_length() == 0:
            return True
        var eff_mut = is_mut
        # Nested origin access modifiers apply to embedded origins & captures,
        # NEVER to top-level `mut` argument storage.
        var applies_nested = (not is_arg_storage) or (not arg_idx)
        if applies_nested and self.nested_read_none:
            return True
        if applies_nested and self.nested_read_only:
            eff_mut = False

        var segs = _split_place_segments(place_path)
        if len(segs) == 0:
            return True

        var cur = ActiveBorrow(
            arg_idx=arg_idx,
            place_key=place_path,
            is_mut=eff_mut,
            span=span,
            origin=origin,
            is_leaf=True,
            is_indeterminate=False,
            arg_name=arg_name,
            is_by_ref_result=is_by_ref_result,
            is_star_unpack=is_star_unpack,
            is_embedded=not is_arg_storage,
            embedded_type_name=embedded_type_name,
        )

        for i in range(len(self.state.borrows)):
            ref prev = self.state.borrows[i]
            if prev.is_indeterminate or len(prev.segments) == 0:
                continue
            if not _paths_overlap(prev.segments, segs):
                continue
            if self._same_access_unit(prev.arg_idx, arg_idx):
                continue
            if not eff_mut and not prev.is_mut:
                continue
            self.violations.append(
                ExclusivityViolation(
                    prev=prev,
                    cur=cur,
                    conflicting_place=place_path,
                    conflicting_origin=origin,
                    callee_name=self.callee_name,
                )
            )
            return False

        _ = self.state.add_borrow(cur^)
        return True

    def check_access_kind(
        mut self,
        arg_idx: Optional[UInt32],
        place_path: String,
        kind: AccessKind,
        span: TextSpan = TextSpan.unknown(),
        arg_name: String = "",
        origin: OriginRef = OriginRef.INVALID,
        is_indeterminate: Bool = False,
    ) -> Bool:
        if kind == AccessKind.NONE:
            return True
        return self.check_place_access(
            arg_idx,
            place_path,
            kind.is_mutating(),
            span,
            arg_name,
            origin,
            is_indeterminate,
        )

    def _witness_may_conflict(
        self, table: OriginTable, a: OriginRef, b: OriginRef
    ) -> Bool:
        if a == b:
            return True
        if case .some(ra) = table.get(a):
            if case .some(rb) = table.get(b):
                if (
                    ra.kind == OriginKind.WITNESS_ORIGIN
                    and rb.kind == OriginKind.WITNESS_ORIGIN
                ):
                    return ra.decl_id == rb.decl_id or ra.parent == rb.parent
                if ra.kind == OriginKind.WITNESS_ORIGIN:
                    return rb.kind == OriginKind.PARAM or rb.kind == OriginKind.EXTERNAL
                if rb.kind == OriginKind.WITNESS_ORIGIN:
                    return ra.kind == OriginKind.PARAM or ra.kind == OriginKind.EXTERNAL
        return False

    def check_origin_access_result(
        mut self,
        table: OriginTable,
        arg_idx: Optional[UInt32],
        raw_origin: OriginRef,
        is_mut: Bool,
        span: TextSpan = TextSpan.unknown(),
        arg_name: String = "",
        place_label: String = "",
        is_indeterminate: Bool = False,
        depth: Int = 0,
        is_arg_storage: Bool = True,
        is_by_ref_result: Bool = False,
        is_star_unpack: Bool = False,
        embedded_type_name: String = "",
    ) -> AnalysisResult[Bool]:
        """Checks a two-tier `OriginRef` access using upward projection walking.

        Returns `AnalysisResult[Bool].indeterminate(FUEL_EXHAUSTED)` on
        `depth > 24` or step-cap exhaustion, and propagates `INDETERMINATE`
        for indeterminate/invalid/missing origins rather than silently passing.

        # upstream: Mojo/lib/MojoParser/UncheckedCallEmission.cpp:1555-1651
        # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:345-372
        """
        if depth > 24:
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.FUEL_EXHAUSTED
            )
        if is_indeterminate:
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.UPSTREAM_ERROR
            )
        if not raw_origin.is_valid():
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.SYMBOLIC_PARAM
            )
        var applies_nested = (not is_arg_storage) or (not arg_idx)
        if applies_nested and self.nested_read_none:
            return AnalysisResult[Bool].known(True)
        var eff_mut = is_mut
        if applies_nested and self.nested_read_only:
            eff_mut = False

        var rec_opt = table.get(raw_origin)
        if not rec_opt:
            return AnalysisResult[Bool].indeterminate(
                IndeterminateReason.UNRESOLVED_IMPORT
            )
        var rec = rec_opt.value()

        # Union distributes over all members.
        if rec.kind == OriginKind.UNION:
            var mems = table.get_members(raw_origin)
            var ok = True
            var saw_indet = False
            var indet_reason = IndeterminateReason.NONE
            for i in range(len(mems)):
                var sub = self.check_origin_access_result(
                    table,
                    arg_idx,
                    mems[i],
                    eff_mut,
                    span,
                    arg_name,
                    place_label,
                    False,
                    depth + 1,
                    is_arg_storage,
                    is_by_ref_result,
                    is_star_unpack,
                    embedded_type_name,
                )
                if sub.is_indeterminate():
                    saw_indet = True
                    indet_reason = sub.reason
                elif sub.is_known() and not sub.value.or_else(True):
                    ok = False
            if not ok:
                return AnalysisResult[Bool].known(False)
            if saw_indet:
                return AnalysisResult[Bool].indeterminate(indet_reason)
            return AnalysisResult[Bool].known(True)

        if rec.kind == OriginKind.ANY:
            self.state.has_any_origin_access = True
            return AnalysisResult[Bool].known(True)
        if (
            rec.kind == OriginKind.UNTRACKED
            or rec.kind == OriginKind.EMPTY
            or rec.kind == OriginKind.STATIC
            or rec.kind == OriginKind.EXTERNAL
        ):
            return AnalysisResult[Bool].known(True)

        var cur_origin = raw_origin
        var is_leaf = True
        var steps = 0
        var reached_root = False

        while steps < 64 and cur_origin.is_valid():
            steps += 1
            var crecord_opt = table.get(cur_origin)
            if not crecord_opt:
                break
            var crecord = crecord_opt.value()

            var cur_borrow = ActiveBorrow(
                arg_idx=arg_idx,
                place_key=place_label,
                is_mut=eff_mut,
                span=span,
                origin=cur_origin,
                is_leaf=is_leaf,
                is_indeterminate=False,
                arg_name=arg_name,
                is_by_ref_result=is_by_ref_result,
                is_star_unpack=is_star_unpack,
                is_embedded=not is_arg_storage,
                embedded_type_name=embedded_type_name,
            )

            if case .some(prev_idx) = self.state.origin_index.find(
                cur_origin.raw
            ):
                var prev_copy = self.state.borrows[prev_idx].copy()
                if self._has_conflict(prev_copy, arg_idx, eff_mut, is_leaf):
                    self.violations.append(
                        ExclusivityViolation(
                            prev=prev_copy,
                            cur=cur_borrow,
                            conflicting_place=place_label,
                            conflicting_origin=cur_origin,
                            callee_name=self.callee_name,
                        )
                    )
                    return AnalysisResult[Bool].known(False)
                # Upgrade non-conflicting record (read+read or disjoint siblings).
                self.state.borrows[prev_idx].is_mut = (
                    self.state.borrows[prev_idx].is_mut or eff_mut
                )
                self.state.borrows[prev_idx].is_leaf = (
                    self.state.borrows[prev_idx].is_leaf or is_leaf
                )
            else:
                var inserted_idx = self.state.add_borrow(cur_borrow^)
                if crecord.kind == OriginKind.WITNESS_ORIGIN:
                    self.state.witness_indices.append(inserted_idx)

            # Optional strict generic witness overlap check.
            if self.strict_generic_exclusivity and is_leaf:
                if crecord.kind == OriginKind.WITNESS_ORIGIN:
                    for bi in range(len(self.state.borrows)):
                        ref prev_b = self.state.borrows[bi]
                        if (
                            not prev_b.is_leaf
                            or not prev_b.origin.is_valid()
                            or prev_b.origin == cur_origin
                        ):
                            continue
                        if not self._has_conflict(prev_b, arg_idx, eff_mut, True):
                            continue
                        if self._witness_may_conflict(
                            table, prev_b.origin, cur_origin
                        ):
                            var wb = ActiveBorrow(
                                arg_idx=arg_idx,
                                place_key=place_label,
                                is_mut=eff_mut,
                                span=span,
                                origin=cur_origin,
                                is_leaf=True,
                                is_indeterminate=False,
                                arg_name=arg_name,
                            )
                            self.violations.append(
                                ExclusivityViolation(
                                    prev=prev_b,
                                    cur=wb,
                                    conflicting_place=place_label,
                                    conflicting_origin=cur_origin,
                                    callee_name=self.callee_name,
                                )
                            )
                            return AnalysisResult[Bool].known(False)
                elif len(self.state.witness_indices) > 0:
                    for wi in range(len(self.state.witness_indices)):
                        var w_idx = self.state.witness_indices[wi]
                        ref prev_w = self.state.borrows[w_idx]
                        if not prev_w.origin.is_valid():
                            continue
                        if not self._has_conflict(prev_w, arg_idx, eff_mut, True):
                            continue
                        if self._witness_may_conflict(
                            table, prev_w.origin, cur_origin
                        ):
                            var cb = ActiveBorrow(
                                arg_idx=arg_idx,
                                place_key=place_label,
                                is_mut=eff_mut,
                                span=span,
                                origin=cur_origin,
                                is_leaf=True,
                                is_indeterminate=False,
                                arg_name=arg_name,
                            )
                            self.violations.append(
                                ExclusivityViolation(
                                    prev=prev_w,
                                    cur=cb,
                                    conflicting_place=place_label,
                                    conflicting_origin=cur_origin,
                                    callee_name=self.callee_name,
                                )
                            )
                            return AnalysisResult[Bool].known(False)

            # Move upward to parent projection base; ancestors are non-leaf.
            is_leaf = False
            if (
                crecord.kind == OriginKind.INTERIOR
                or crecord.kind == OriginKind.ORIGIN_ELEMENT
            ):
                cur_origin = crecord.parent
                continue
            reached_root = True
            break

        if not reached_root and cur_origin.is_valid():
            var reason = (
                IndeterminateReason.FUEL_EXHAUSTED
                if steps >= 64
                else IndeterminateReason.UNRESOLVED_IMPORT
            )
            return AnalysisResult[Bool].indeterminate(reason)
        return AnalysisResult[Bool].known(True)

    def check_origin_access(
        mut self,
        table: OriginTable,
        arg_idx: Optional[UInt32],
        raw_origin: OriginRef,
        is_mut: Bool,
        span: TextSpan = TextSpan.unknown(),
        arg_name: String = "",
        place_label: String = "",
        is_indeterminate: Bool = False,
        depth: Int = 0,
    ) -> Bool:
        """Boolean compatibility wrapper over `check_origin_access_result`.

        Returns `False` only on a definite exclusivity violation; callers that
        need to distinguish `INDETERMINATE` from proven-safe must call
        `check_origin_access_result` directly.
        """
        var res = self.check_origin_access_result(
            table,
            arg_idx,
            raw_origin,
            is_mut,
            span,
            arg_name,
            place_label,
            is_indeterminate,
            depth,
        )
        if res.is_known():
            return res.value.or_else(True)
        return True

    def contract_override_for_embedded(
        self,
        contract: AccessContract,
        formal_origin_param: String,
        origin_label: String,
    ) -> Optional[AccessKind]:
        """Return explicit `__accesses(...)` override matching an embedded origin param.

        Keeps argument storage separate from embedded pointee origins per
        `OriginTrackable.cpp:276-297`.
        """
        if not contract.has_contract or contract.is_indeterminate:
            return None
        for i in range(len(contract.entries)):
            ref ent = contract.entries[i]
            var er = ent.root()
            if formal_origin_param.byte_length() > 0 and er == formal_origin_param:
                return Optional(ent.kind)
            if origin_label.byte_length() > 0 and ent.path == origin_label:
                return Optional(ent.kind)
        return None

    def check_contract_filtered_arg(
        mut self,
        contract: AccessContract,
        arg_idx: UInt32,
        arg_path: String,
        default_kind: AccessKind,
        span: TextSpan,
        arg_name: String = "",
        origin: OriginRef = OriginRef.INVALID,
        is_indeterminate: Bool = False,
        is_star_unpack: Bool = False,
    ) -> Bool:
        """Applies callee `__accesses(...)` overrides when checking a call arg storage.

        # upstream: Mojo/lib/LITDialect/OriginTrackable.cpp:276-297
        """
        if not contract.has_contract or contract.is_indeterminate:
            return self.check_place_access(
                Optional(arg_idx),
                arg_path,
                default_kind.is_mutating(),
                span,
                arg_name,
                origin,
                is_indeterminate,
                is_arg_storage=True,
                is_star_unpack=is_star_unpack,
            ) if default_kind != AccessKind.NONE else True
        var any_override = False
        var ok = True
        var arg_segs = _split_place_segments(arg_path)
        for i in range(len(contract.entries)):
            ref ent = contract.entries[i]
            var ent_root = ent.root()
            var eff_path = _rewrite_contract_path(
                ent.path, ent_root, arg_name, arg_path
            )
            var eff_segs = _split_place_segments(eff_path)
            # Match ONLY the argument's formal name (or caller path when unnamed),
            # never overriding storage due to an unrelated embedded origin parameter.
            var matched: Bool
            if arg_name.byte_length() > 0:
                matched = ent_root == arg_name
            else:
                matched = ent_root == arg_path or (
                    len(arg_segs) > 0
                    and (
                        _paths_overlap(arg_segs, eff_segs)
                        or _paths_overlap(arg_segs, ent.segments)
                    )
                )
            if not matched:
                continue
            any_override = True
            if ent.kind == AccessKind.NONE:
                continue
            if not self.check_place_access(
                Optional(arg_idx),
                eff_path,
                ent.kind.is_mutating(),
                span,
                arg_name,
                ent.origin if ent.origin.is_valid() else (origin if eff_path == arg_path else OriginRef.INVALID),
                is_indeterminate,
                is_arg_storage=True,
                is_star_unpack=is_star_unpack,
            ):
                ok = False
        if not any_override:
            if default_kind == AccessKind.NONE:
                return True
            return self.check_place_access(
                Optional(arg_idx),
                arg_path,
                default_kind.is_mutating(),
                span,
                arg_name,
                origin,
                is_indeterminate,
                is_arg_storage=True,
                is_star_unpack=is_star_unpack,
            )
        return ok

    def drain_diagnostics(
        mut self,
        mut next_diag_id: UInt32,
    ) -> List[Diagnostic]:
        var out = List[Diagnostic](capacity=len(self.violations))
        for i in range(len(self.violations)):
            out.append(self.violations[i].to_diagnostic(DiagId(next_diag_id)))
            next_diag_id += UInt32(1)
        self.violations.clear()
        return out^
