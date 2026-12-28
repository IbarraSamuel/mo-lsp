"""Field-sensitive init/uninit/move/deinit dataflow and ASAP `__deinit__` scheduler.

Layer: `mo_v4.lifetimes` (depends on `mo_v4.base`, `mo_v4.core_ir`,
`mo_v4.sema_expr`, and `mo_v4.lifetimes.cfg`).

Runs a forward definite-init / move / deinit bitvector lattice to a fixed point
over `SemanticCFG` built directly from `TypedBody` CoreIR, paired with backward
liveness to place ASAP `__deinit__` insertion points immediately after each
value's last use.

# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:620-770 (getDestructorForType)
# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2870-2960 (UninitializedValueScan)
# upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:3970-4210 (DestructorInserter)
"""

from std.collections import Dict, List, Optional, Set

from mo_v4.base import (
    DeclId,
    DiagId,
    DiagNote,
    Diagnostic,
    FileLineIndex,
    Severity,
    SymId,
    TextSpan,
)
from mo_v4.core_ir import CoreOpKind, OpId, ValueId
from mo_v4.lifetimes.cfg import (
    CfgBlockId,
    CfgOpRef,
    CfgTerminatorKind,
    LIFE_FLAG_INFINITE_LOOP,
    LIFE_FLAG_TRY_HAS_FINALLY,
    SemanticCFG,
)
from mo_v4.sema_expr import TypedBody


# ===-----------------------------------------------------------------------===#
# CoreOp.flags bits for lifetime semantics
# ===-----------------------------------------------------------------------===#

comptime LIFE_FLAG_CONSUME: UInt8 = UInt8(1 << 0)
comptime LIFE_FLAG_EXPLICIT_DEINIT: UInt8 = UInt8(1 << 1)
comptime LIFE_FLAG_HAS_INIT: UInt8 = UInt8(1 << 2)
comptime LIFE_FLAG_NO_INIT: UInt8 = UInt8(1 << 3)
comptime LIFE_FLAG_DEPENDS_INDET: UInt8 = UInt8(1 << 4)
comptime LIFE_FLAG_IMPLICIT_DROP: UInt8 = UInt8(1 << 7)


# ===-----------------------------------------------------------------------===#
# DestroyMode & SlotLifeState
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct DestroyMode(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Destruction discipline for a type or struct field.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:621-770
    """

    var code: UInt8

    comptime TRIVIAL = Self(0)
    comptime EXPLICIT = Self(1)
    comptime CONDITIONAL = Self(2)
    comptime LINEAR_NON_DEINITABLE = Self(3)

    @always_inline
    def needs_deinit(self) -> Bool:
        return self.code == 1 or self.code == 2

    @always_inline
    def is_linear(self) -> Bool:
        return self.code == 3

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "trivial"
        if self.code == 1:
            return "explicit"
        if self.code == 2:
            return "conditional"
        if self.code == 3:
            return "linear_non_deinitable"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct SlotLifeState(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Per-bit must-state tracked in `InitBitvectorState`."""

    var code: UInt8

    comptime UNINIT = Self(0)
    comptime INIT = Self(1)
    comptime MOVED = Self(2)
    comptime DEINITED = Self(3)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "uninit"
        if self.code == 1:
            return "init"
        if self.code == 2:
            return "moved"
        if self.code == 3:
            return "deinited"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# ===-----------------------------------------------------------------------===#
# InitBitvectorState: field-sensitive lattice joined across CFG edges
# ===-----------------------------------------------------------------------===#


@always_inline
def _range_word_mask(w_base: Int, s: Int, e: Int) -> UInt64:
    """Bitmask of bits in `[s, e)` overlapping the 64-bit word starting at `w_base`.
    """
    var lo = s - w_base if s > w_base else 0
    var hi = e - w_base if e < w_base + 64 else 64
    var lo_mask = (~UInt64(0)) << UInt64(lo)
    var hi_mask = (~UInt64(0)) if hi >= 64 else (
        (UInt64(1) << UInt64(hi)) - UInt64(1)
    )
    return lo_mask & hi_mask


struct InitBitvectorState(Copyable, Equatable, Movable):
    """Tracks per-bit must-state (`UNINIT`/`INIT`/`MOVED`/`DEINITED`) and
    `may_live` (initialized on at least one incoming CFG path) using packed
    64-bit word bitplanes (state codes: UNINIT=00, INIT=01, MOVED=10, DEINITED=11).
    """

    var reachable: Bool
    var n_bits: Int
    var lo_words: List[UInt64]
    var hi_words: List[UInt64]
    var may_live_words: List[UInt64]

    def __init__(out self, num_bits: Int = 0, reachable: Bool = True):
        self.reachable = reachable
        var n = num_bits if num_bits >= 0 else 0
        self.n_bits = n
        var n_words = (n + 63) >> 6
        self.lo_words = List[UInt64](capacity=n_words)
        self.hi_words = List[UInt64](capacity=n_words)
        self.may_live_words = List[UInt64](capacity=n_words)
        for _ in range(n_words):
            self.lo_words.append(UInt64(0))
            self.hi_words.append(UInt64(0))
            self.may_live_words.append(UInt64(0))

    def __eq__(self, rhs: Self) -> Bool:
        if self.reachable != rhs.reachable or self.n_bits != rhs.n_bits:
            return False
        for i in range(len(self.lo_words)):
            if (
                self.lo_words[i] != rhs.lo_words[i]
                or self.hi_words[i] != rhs.hi_words[i]
                or self.may_live_words[i] != rhs.may_live_words[i]
            ):
                return False
        return True

    @always_inline
    def num_bits(self) -> Int:
        return self.n_bits

    @always_inline
    def state_at(self, bit: Int) -> SlotLifeState:
        if bit < 0 or bit >= self.n_bits:
            return SlotLifeState.UNINIT
        var w = bit >> 6
        var sh = UInt64(bit & 63)
        var lo = (self.lo_words[w] >> sh) & UInt64(1)
        var hi = (self.hi_words[w] >> sh) & UInt64(1)
        return SlotLifeState(UInt8(lo | (hi << UInt64(1))))

    @always_inline
    def is_init(self, bit: Int) -> Bool:
        if bit < 0 or bit >= self.n_bits:
            return False
        var mask = UInt64(1) << UInt64(bit & 63)
        var w = bit >> 6
        return (self.hi_words[w] & mask) == UInt64(0) and (
            self.lo_words[w] & mask
        ) != UInt64(0)

    @always_inline
    def is_may_live(self, bit: Int) -> Bool:
        if bit < 0 or bit >= self.n_bits:
            return False
        return (
            self.may_live_words[bit >> 6] & (UInt64(1) << UInt64(bit & 63))
        ) != UInt64(0)

    def is_all_init(self, start: Int, end: Int) -> Bool:
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return True
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            if (self.hi_words[w] & m) != UInt64(0) or (
                self.lo_words[w] & m
            ) != m:
                return False
        return True

    def is_any_may_live(self, start: Int, end: Int) -> Bool:
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return False
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            if (self.may_live_words[w] & m) != UInt64(0):
                return True
        return False

    def is_any_moved(self, start: Int, end: Int) -> Bool:
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return False
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            if (self.hi_words[w] & ~self.lo_words[w] & m) != UInt64(0):
                return True
        return False

    def is_any_deinited(self, start: Int, end: Int) -> Bool:
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return False
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            if (self.hi_words[w] & self.lo_words[w] & m) != UInt64(0):
                return True
        return False

    @always_inline
    def mark_init(mut self, bit: Int):
        if bit >= 0 and bit < self.n_bits:
            var w = bit >> 6
            var m = UInt64(1) << UInt64(bit & 63)
            self.hi_words[w] &= ~m
            self.lo_words[w] |= m
            self.may_live_words[w] |= m

    @always_inline
    def mark_uninit(mut self, bit: Int):
        if bit >= 0 and bit < self.n_bits:
            var w = bit >> 6
            var m = UInt64(1) << UInt64(bit & 63)
            self.hi_words[w] &= ~m
            self.lo_words[w] &= ~m
            self.may_live_words[w] &= ~m

    @always_inline
    def mark_moved(mut self, bit: Int):
        if bit >= 0 and bit < self.n_bits:
            var w = bit >> 6
            var m = UInt64(1) << UInt64(bit & 63)
            self.hi_words[w] |= m
            self.lo_words[w] &= ~m
            self.may_live_words[w] &= ~m

    @always_inline
    def mark_deinited(mut self, bit: Int):
        if bit >= 0 and bit < self.n_bits:
            var w = bit >> 6
            var m = UInt64(1) << UInt64(bit & 63)
            self.hi_words[w] |= m
            self.lo_words[w] |= m
            self.may_live_words[w] &= ~m

    def mark_range_init(mut self, start: Int, end: Int):
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            self.hi_words[w] &= ~m
            self.lo_words[w] |= m
            self.may_live_words[w] |= m

    def mark_range_uninit(mut self, start: Int, end: Int):
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            self.hi_words[w] &= ~m
            self.lo_words[w] &= ~m
            self.may_live_words[w] &= ~m

    def mark_range_moved(mut self, start: Int, end: Int):
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            self.hi_words[w] |= m
            self.lo_words[w] &= ~m
            self.may_live_words[w] &= ~m

    def mark_range_deinited(mut self, start: Int, end: Int):
        var s = start if start >= 0 else 0
        var e = end if end <= self.n_bits else self.n_bits
        if s >= e:
            return
        var ws = s >> 6
        var we = (e - 1) >> 6
        for w in range(ws, we + 1):
            var m = _range_word_mask(w << 6, s, e)
            self.hi_words[w] |= m
            self.lo_words[w] |= m
            self.may_live_words[w] &= ~m

    def join_from(mut self, other: InitBitvectorState) -> Bool:
        """Join `other` into `self` at a CFG merge point (64 slots per step).

        Returns `True` if any bit or reachability flag changed.
        """
        if not other.reachable:
            return False
        if not self.reachable:
            self.reachable = True
            self.n_bits = other.n_bits
            self.lo_words = other.lo_words.copy()
            self.hi_words = other.hi_words.copy()
            self.may_live_words = other.may_live_words.copy()
            return True
        var nw = len(self.lo_words)
        if len(other.lo_words) < nw:
            nw = len(other.lo_words)
        var tail_bits = self.n_bits & 63
        var tail_mask = (UInt64(1) << UInt64(tail_bits)) - UInt64(
            1
        ) if tail_bits != 0 else ~UInt64(0)
        var last_self_w = len(self.lo_words) - 1
        var changed = False
        for w in range(nw):
            var a_lo = self.lo_words[w]
            var a_hi = self.hi_words[w]
            var b_lo = other.lo_words[w]
            var b_hi = other.hi_words[w]
            var b_ml = other.may_live_words[w]
            if w == last_self_w and tail_bits != 0:
                b_lo &= tail_mask
                b_hi &= tail_mask
                b_ml &= tail_mask
            var any_moved = (a_hi & ~a_lo) | (b_hi & ~b_lo)
            var any_deinited = (a_hi & a_lo) | (b_hi & b_lo)
            var new_hi = a_hi | b_hi
            var new_lo = (any_deinited | (a_lo & b_lo)) & ~any_moved
            if w == last_self_w and tail_bits != 0:
                new_hi &= tail_mask
                new_lo &= tail_mask
            if new_hi != a_hi or new_lo != a_lo:
                self.hi_words[w] = new_hi
                self.lo_words[w] = new_lo
                changed = True
            var new_ml = self.may_live_words[w] | b_ml
            if w == last_self_w and tail_bits != 0:
                new_ml &= tail_mask
            if new_ml != self.may_live_words[w]:
                self.may_live_words[w] = new_ml
                changed = True
        return changed


# ===-----------------------------------------------------------------------===#
# Variable & field lifetime metadata + ASAP deinit schedule records
# ===-----------------------------------------------------------------------===#


struct FieldLifeMeta(Copyable, Movable):
    """Per-field destruction metadata for field-sensitive tracking."""

    var name: String
    var destroy_mode: DestroyMode
    var custom_else_message: Optional[String]
    var initially_initialized: Bool
    var field_type_name: String

    def __init__(
        out self,
        name: String,
        destroy_mode: DestroyMode = DestroyMode.TRIVIAL,
        custom_else_message: Optional[String] = None,
        initially_initialized: Bool = False,
        field_type_name: String = "",
    ):
        self.name = name
        self.destroy_mode = destroy_mode
        self.custom_else_message = custom_else_message.copy()
        self.initially_initialized = initially_initialized
        self.field_type_name = field_type_name


struct VarLifeMeta(Copyable, Movable):
    """Lifetime metadata for one local variable or parameter."""

    var name: String
    var decl_id: DeclId
    var type_name: String
    var destroy_mode: DestroyMode
    var custom_else_message: Optional[String]
    var deinit_methods: List[String]
    var deinit_method_has_args: List[Bool]
    var deinit_method_spans: List[TextSpan]
    var fields: List[FieldLifeMeta]
    var initially_initialized: Bool
    var is_linear_obligation: Bool
    var is_conditional_deinitable: Bool
    var is_trait_bound: Bool
    var is_unnamed_target: Bool
    var is_indeterminate: Bool
    var decl_span: TextSpan

    def __init__(
        out self,
        name: String,
        decl_id: DeclId = DeclId.INVALID,
        type_name: String = "",
        destroy_mode: DestroyMode = DestroyMode.TRIVIAL,
        custom_else_message: Optional[String] = None,
        deinit_methods: List[String] = List[String](),
        fields: List[FieldLifeMeta] = List[FieldLifeMeta](),
        initially_initialized: Bool = False,
        is_linear_obligation: Bool = False,
        is_indeterminate: Bool = False,
        decl_span: TextSpan = TextSpan.unknown(),
        deinit_method_has_args: List[Bool] = List[Bool](),
        deinit_method_spans: List[TextSpan] = List[TextSpan](),
        is_conditional_deinitable: Bool = False,
        is_trait_bound: Bool = False,
        is_unnamed_target: Bool = False,
    ):
        self.name = name
        self.decl_id = decl_id
        self.type_name = type_name
        self.destroy_mode = destroy_mode
        self.custom_else_message = custom_else_message.copy()
        self.deinit_methods = deinit_methods.copy()
        self.deinit_method_has_args = deinit_method_has_args.copy()
        self.deinit_method_spans = deinit_method_spans.copy()
        self.fields = fields.copy()
        self.initially_initialized = initially_initialized
        self.is_linear_obligation = (
            is_linear_obligation or destroy_mode.is_linear()
        )
        self.is_conditional_deinitable = is_conditional_deinitable
        self.is_trait_bound = is_trait_bound
        self.is_unnamed_target = is_unnamed_target
        self.is_indeterminate = is_indeterminate
        self.decl_span = decl_span.copy()


struct AsapDeinitPoint(Copyable, Equatable, Movable):
    """Scheduled ASAP `__deinit__` insertion point inside a `SemanticCFG` block.
    """

    var block_id: CfgBlockId
    var after_op_idx: Int
    var var_name: String
    var field_name: String
    var decl_id: DeclId
    var destroy_mode: DestroyMode
    var is_conditional: Bool
    var span: TextSpan

    def __init__(
        out self,
        block_id: CfgBlockId,
        after_op_idx: Int,
        var_name: String,
        field_name: String = "",
        decl_id: DeclId = DeclId.INVALID,
        destroy_mode: DestroyMode = DestroyMode.EXPLICIT,
        is_conditional: Bool = False,
        span: TextSpan = TextSpan.unknown(),
    ):
        self.block_id = block_id
        self.after_op_idx = after_op_idx
        self.var_name = var_name
        self.field_name = field_name
        self.decl_id = decl_id
        self.destroy_mode = destroy_mode
        self.is_conditional = is_conditional
        self.span = span.copy()


struct InitDeinitResult(Copyable, Movable):
    """Output of `check_init_deinit_and_asap`."""

    var diagnostics: List[Diagnostic]
    var asap_deinit_points: List[AsapDeinitPoint]
    var entry_states: List[InitBitvectorState]
    var exit_states: List[InitBitvectorState]
    var suppressed_diag_count: Int

    def __init__(out self):
        self.diagnostics = List[Diagnostic]()
        self.asap_deinit_points = List[AsapDeinitPoint]()
        self.entry_states = List[InitBitvectorState]()
        self.exit_states = List[InitBitvectorState]()
        self.suppressed_diag_count = 0


# ===-----------------------------------------------------------------------===#
# Internal slot layout & place resolution
# ===-----------------------------------------------------------------------===#


def _strip_generic_suffix(tname: String) -> String:
    var b = tname.as_bytes()
    for i in range(len(b)):
        if b[i] == Byte(ord("[")):
            return String(StringSpan(unsafe_from_utf8=b[0:i]))
    return tname


struct _SlotInfo(Copyable, Movable):
    var name: String
    var decl_id: DeclId
    var type_name: String
    var destroy_mode: DestroyMode
    var custom_else_message: Optional[String]
    var deinit_methods: List[String]
    var deinit_method_has_args: List[Bool]
    var deinit_method_spans: List[TextSpan]
    var start_bit: Int
    var end_bit: Int
    var field_names: List[String]
    var field_modes: List[DestroyMode]
    var field_else_msgs: List[Optional[String]]
    var field_type_names: List[String]
    var field_init_on_entry: List[Bool]
    # Hierarchical contiguous leaf ranges (mirrors `ValueRef::getSubfield`,
    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:4053).
    var path_names: List[String]
    var path_ranges: List[Tuple[Int, Int]]
    var path_to_idx: Dict[String, Int]
    var init_on_entry: Bool
    var is_linear_obligation: Bool
    var is_conditional_deinitable: Bool
    var is_trait_bound: Bool
    var is_unnamed_target: Bool
    var is_indeterminate: Bool
    var fields_truncated: Bool
    var decl_span: TextSpan

    def __init__(out self, meta: VarLifeMeta, start_bit: Int):
        self.name = meta.name
        self.decl_id = meta.decl_id
        self.type_name = meta.type_name
        self.destroy_mode = meta.destroy_mode
        self.custom_else_message = meta.custom_else_message.copy()
        self.deinit_methods = meta.deinit_methods.copy()
        self.deinit_method_has_args = meta.deinit_method_has_args.copy()
        self.deinit_method_spans = meta.deinit_method_spans.copy()
        self.start_bit = start_bit
        self.end_bit = start_bit
        self.field_names = List[String]()
        self.field_modes = List[DestroyMode]()
        self.field_else_msgs = List[Optional[String]]()
        self.field_type_names = List[String]()
        self.field_init_on_entry = List[Bool]()
        self.path_names = List[String]()
        self.path_ranges = List[Tuple[Int, Int]]()
        self.path_to_idx = Dict[String, Int]()
        self.init_on_entry = meta.initially_initialized
        self.is_linear_obligation = meta.is_linear_obligation
        self.is_conditional_deinitable = meta.is_conditional_deinitable
        self.is_trait_bound = meta.is_trait_bound
        self.is_unnamed_target = meta.is_unnamed_target
        self.is_indeterminate = meta.is_indeterminate
        self.fields_truncated = False
        self.decl_span = meta.decl_span.copy()
        if len(meta.fields) == 0:
            self.end_bit = start_bit + 1
        else:
            for i in range(len(meta.fields)):
                var fnm = meta.fields[i].name
                if fnm == "__mo_v4_fields_truncated__":
                    self.fields_truncated = True
                    continue
                var bit = self.end_bit
                self.field_names.append(fnm)
                self.field_modes.append(meta.fields[i].destroy_mode)
                self.field_else_msgs.append(
                    meta.fields[i].custom_else_message.copy()
                )
                self.field_type_names.append(meta.fields[i].field_type_name)
                self.field_init_on_entry.append(
                    meta.fields[i].initially_initialized
                    or meta.initially_initialized
                )
                self._record_path_bit(fnm, bit)
                # Register every dot-prefix (e.g. `a` for `a.x` & `a.y`,
                # `o.x` for `o.x.q`) with the merged contiguous leaf range.
                var fb = fnm.as_bytes()
                for pi in range(len(fb)):
                    if fb[pi] == Byte(ord(".")):
                        var prefix = String(
                            StringSpan(unsafe_from_utf8=fb[0:pi])
                        )
                        self._record_path_bit(prefix, bit)
                self.end_bit += 1
            if self.end_bit == start_bit:
                self.end_bit = start_bit + 1

    def _record_path_bit(mut self, path: String, bit: Int):
        if path.byte_length() == 0:
            return
        if case .some(pidx) = self.path_to_idx.find(path):
            var cur = self.path_ranges[pidx]
            var lo = bit if bit < cur[0] else cur[0]
            var hi = (bit + 1) if (bit + 1) > cur[1] else cur[1]
            self.path_ranges[pidx] = (lo, hi)
        else:
            var pidx = len(self.path_names)
            self.path_names.append(path)
            self.path_ranges.append((bit, bit + 1))
            self.path_to_idx[path] = pidx

    def find_field(self, field_name: String) -> Int:
        for i in range(len(self.field_names)):
            if self.field_names[i] == field_name:
                return i
        return -1

    def find_path(self, path: String) -> Int:
        if case .some(pidx) = self.path_to_idx.find(path):
            return pidx
        return -1

    def range_for_field(self, field_idx: Int) -> Tuple[Int, Int]:
        if field_idx >= 0 and len(self.field_names) > 0:
            var b = self.start_bit + field_idx
            return (b, b + 1)
        return (self.start_bit, self.end_bit)

    def range_for_place(self, place: _PlaceRef) -> Tuple[Int, Int]:
        if place.path_idx >= 0 and place.path_idx < len(self.path_ranges):
            return self.path_ranges[place.path_idx]
        return self.range_for_field(place.field_idx)

    def place_path_str(self, place: _PlaceRef) -> String:
        if place.path_idx >= 0 and place.path_idx < len(self.path_names):
            return self.path_names[place.path_idx]
        if place.field_idx >= 0 and place.field_idx < len(self.field_names):
            return self.field_names[place.field_idx]
        return String("")

    def extend_place(self, base: _PlaceRef, field_name: String) -> _PlaceRef:
        if field_name.byte_length() == 0:
            return _PlaceRef(base.slot_idx, base.field_idx, base.path_idx, True)
        if base.is_opaque_subfield:
            return base
        var bpath = self.place_path_str(base)
        var full = (
            bpath + "." + field_name
        ) if bpath.byte_length() > 0 else field_name
        var pidx = self.find_path(full)
        if pidx >= 0:
            var rng = self.path_ranges[pidx]
            var fidx = (rng[0] - self.start_bit) if rng[1] == rng[0] + 1 else -1
            return _PlaceRef(base.slot_idx, fidx, pidx, False)
        return _PlaceRef(base.slot_idx, base.field_idx, base.path_idx, True)


@fieldwise_init
struct _PlaceRef(Equatable, TrivialRegisterPassable):
    var slot_idx: Int
    var field_idx: Int  # -1 for whole variable or multi-leaf prefix
    var path_idx: Int  # -1 when not referencing a `path_names` entry
    var is_opaque_subfield: Bool  # Unknown nested subfield: reads parent, never clobbers/moves parent

    @staticmethod
    @always_inline
    def invalid() -> Self:
        return Self(-1, -1, -1, False)

    @staticmethod
    @always_inline
    def make(slot_idx: Int, field_idx: Int = -1) -> Self:
        return Self(slot_idx, field_idx, -1, False)

    @always_inline
    def is_valid(self) -> Bool:
        return self.slot_idx >= 0


def _make_span(
    body: TypedBody,
    span_start: UInt32,
    span_end: UInt32,
    line_index: Optional[FileLineIndex],
) -> TextSpan:
    var abs_s = body.anchor_offset + span_start
    var abs_e = body.anchor_offset + span_end
    if abs_e < abs_s:
        abs_e = abs_s
    var line = UInt32(1)
    var col = UInt32(1)
    if case .some(ref li) = line_index:
        var lc = li.line_col(abs_s)
        line = lc[0]
        col = lc[1]
    return TextSpan(body.file_path, abs_s, abs_e, line, col)


def _split_var_field(name: String) -> Tuple[String, String]:
    var b = name.as_bytes()
    for i in range(len(b)):
        if b[i] == Byte(ord(".")):
            var v = String(StringSpan(unsafe_from_utf8=b[0:i]))
            var f = String(StringSpan(unsafe_from_utf8=b[i + 1 : len(b)]))
            return (v^, f^)
    return (name, String(""))


def _build_slots(
    body: TypedBody,
    var_metas: List[VarLifeMeta],
    line_index: Optional[FileLineIndex],
) -> Tuple[List[_SlotInfo], Dict[String, Int], Int]:
    var slots = List[_SlotInfo]()
    var name_to_slot = Dict[String, Int]()
    var next_bit = 0

    for i in range(len(var_metas)):
        var name = var_metas[i].name
        if name.byte_length() == 0 or name in name_to_slot:
            continue
        var info = _SlotInfo(var_metas[i], next_bit)
        next_bit = info.end_bit
        name_to_slot[name] = len(slots)
        slots.append(info^)

    for i in range(len(body.bindings)):
        ref b = body.bindings[i]
        if b.is_comptime or b.is_origin or b.is_type_value:
            continue
        if b.name_str.byte_length() == 0 or b.name_str in name_to_slot:
            continue
        var dspan = _make_span(
            body, b.decl_offset, b.decl_offset + b.decl_len, line_index
        )
        var meta = VarLifeMeta(
            name=b.name_str,
            decl_id=b.decl_id,
            type_name=b.type_name,
            destroy_mode=DestroyMode.TRIVIAL,
            initially_initialized=b.is_param,
            is_indeterminate=b.is_indeterminate,
            decl_span=dspan,
        )
        var info = _SlotInfo(meta, next_bit)
        next_bit = info.end_bit
        name_to_slot[b.name_str] = len(slots)
        slots.append(info^)

    return (slots^, name_to_slot^, next_bit)


def _resolve_sym_place(
    sym: SymId,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
    op_id: OpId = OpId.INVALID,
) -> _PlaceRef:
    var raw = String("")
    if op_id.is_valid() and len(body.ref_alias_of) > 0:
        raw = body.get_ref_alias(op_id)
    if raw.byte_length() == 0:
        if not sym.is_valid():
            return _PlaceRef.invalid()
        raw = body.ir.resolve_str(sym)
    if raw.byte_length() == 0:
        return _PlaceRef.invalid()
    var parts = _split_var_field(raw)
    if case .some(sidx) = name_to_slot.find(parts[0]):
        if parts[1].byte_length() > 0:
            return slots[sidx].extend_place(_PlaceRef.make(sidx, -1), parts[1])
        return _PlaceRef.make(sidx, -1)
    return _PlaceRef.invalid()


def _resolve_dotted_sym_place(
    sym: SymId,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
) -> _PlaceRef:
    if not sym.is_valid():
        return _PlaceRef.invalid()
    var raw = body.ir.resolve_str(sym)
    var bs = raw.as_bytes()
    var has_dot = False
    for i in range(len(bs)):
        if bs[i] == Byte(ord(".")):
            has_dot = True
            break
    if not has_dot:
        return _PlaceRef.invalid()
    return _resolve_sym_place(sym, body, slots, name_to_slot)


def _resolve_value_place(
    vid: ValueId, val_to_place: Dict[UInt32, _PlaceRef]
) -> _PlaceRef:
    if not vid.is_valid():
        return _PlaceRef.invalid()
    if case .some(p) = val_to_place.find(vid.raw):
        return p
    return _PlaceRef.invalid()


def _resolve_op_target(
    op_ref: CfgOpRef,
    op_start: Int,
    op_count: Int,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
    val_to_place: Dict[UInt32, _PlaceRef],
) -> _PlaceRef:
    var by_sym = _resolve_sym_place(
        op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
    )
    if by_sym.is_valid():
        return by_sym
    if op_count > 0:
        return _resolve_value_place(body.ir.operands[op_start], val_to_place)
    return _PlaceRef.invalid()


def _resolve_setattr_target(
    op_ref: CfgOpRef,
    op_start: Int,
    op_count: Int,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
    val_to_place: Dict[UInt32, _PlaceRef],
) -> _PlaceRef:
    """Resolve target of `LIT_STORE` / `LIT_SETATTR`, honoring `name_sym` on `LIT_SETATTR`.
    """
    if op_ref.kind == CoreOpKind.LIT_SETATTR:
        if op_count >= 2:
            var base = _resolve_value_place(
                body.ir.operands[op_start], val_to_place
            )
            if base.is_valid():
                if op_ref.name_sym.is_valid():
                    var fnm = body.ir.resolve_str(op_ref.name_sym)
                    return slots[base.slot_idx].extend_place(base, fnm)
                return base
            if op_ref.name_sym.is_valid():
                return _resolve_sym_place(
                    op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
                )
            return _PlaceRef.invalid()
        if op_ref.name_sym.is_valid():
            return _resolve_sym_place(
                op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
            )
        if op_count == 1:
            return _resolve_value_place(
                body.ir.operands[op_start], val_to_place
            )
        return _PlaceRef.invalid()
    # `LIT_STORE`.
    if op_count >= 2:
        return _resolve_value_place(body.ir.operands[op_start], val_to_place)
    if op_ref.name_sym.is_valid():
        return _resolve_sym_place(
            op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
        )
    if op_count == 1:
        return _resolve_value_place(body.ir.operands[op_start], val_to_place)
    return _PlaceRef.invalid()


def _build_place_map_and_write_only_refs(
    cfg: SemanticCFG,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
) -> Tuple[Dict[UInt32, _PlaceRef], Set[UInt32]]:
    """Precompute SSA `ValueId -> _PlaceRef` and identify address-only refs."""
    var val_to_place = Dict[UInt32, _PlaceRef]()
    var addr_only_vals = Set[UInt32]()
    var non_addr_vals = Set[UInt32]()

    # Map values produced by LIT_REF, LIT_ALLOCA, LIT_GETATTR, LIT_LOAD.
    for bi in range(len(cfg.rpo_order)):
        var bb = cfg.rpo_order[bi].index()
        ref blk = cfg.blocks[bb]
        for oi in range(len(blk.ops)):
            var op_ref = blk.ops[oi]
            var op_id = op_ref.op_id
            if not op_id.is_valid():
                continue
            ref ir_op = body.ir.ops[Int(op_id.raw)]
            var op_start = Int(ir_op.operand_start)
            var op_count = Int(ir_op.operand_count)
            var res_v = body.ir.get_op_result(op_id, 0)
            if (
                op_ref.kind == CoreOpKind.LIT_REF
                or op_ref.kind == CoreOpKind.LIT_ALLOCA
            ):
                var p = _resolve_sym_place(
                    op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
                )
                if p.is_valid() and res_v.is_valid():
                    val_to_place[res_v.raw] = p
            elif op_ref.kind == CoreOpKind.LIT_GETATTR:
                var p = _PlaceRef.invalid()
                if op_count > 0:
                    var base = _resolve_value_place(
                        body.ir.operands[op_start], val_to_place
                    )
                    if base.is_valid():
                        if op_ref.name_sym.is_valid():
                            var fnm = body.ir.resolve_str(op_ref.name_sym)
                            p = slots[base.slot_idx].extend_place(base, fnm)
                        else:
                            p = _PlaceRef(
                                base.slot_idx,
                                base.field_idx,
                                base.path_idx,
                                True,
                            )
                else:
                    p = _resolve_dotted_sym_place(
                        op_ref.name_sym, body, slots, name_to_slot
                    )
                if p.is_valid() and res_v.is_valid():
                    val_to_place[res_v.raw] = p
            elif op_ref.kind == CoreOpKind.LIT_LOAD:
                if op_count > 0:
                    var src = _resolve_value_place(
                        body.ir.operands[op_start], val_to_place
                    )
                    if src.is_valid() and res_v.is_valid():
                        val_to_place[res_v.raw] = src

    # Identify values used exclusively as LHS of store/setattr or base of getattr.
    for bi in range(len(cfg.rpo_order)):
        var bb = cfg.rpo_order[bi].index()
        ref blk = cfg.blocks[bb]
        for oi in range(len(blk.ops)):
            var op_ref = blk.ops[oi]
            if not op_ref.op_id.is_valid():
                continue
            ref ir_op = body.ir.ops[Int(op_ref.op_id.raw)]
            var op_start = Int(ir_op.operand_start)
            var op_count = Int(ir_op.operand_count)
            if (
                op_ref.kind == CoreOpKind.LIT_STORE
                or op_ref.kind == CoreOpKind.LIT_SETATTR
                or op_ref.kind == CoreOpKind.LIT_GETATTR
            ):
                if op_count > 0 and body.ir.operands[op_start].is_valid():
                    addr_only_vals.add(body.ir.operands[op_start].raw)
                for k in range(1, op_count):
                    var opv = body.ir.operands[op_start + k]
                    if opv.is_valid():
                        non_addr_vals.add(opv.raw)
            else:
                for k in range(op_count):
                    var opv = body.ir.operands[op_start + k]
                    if opv.is_valid():
                        non_addr_vals.add(opv.raw)

    var pure_addr = Set[UInt32]()
    for v in addr_only_vals:
        if v not in non_addr_vals:
            pure_addr.add(v)
    return (val_to_place^, pure_addr^)


# ===-----------------------------------------------------------------------===#
# Diagnostic emitters
# ===-----------------------------------------------------------------------===#


def _place_label(slots: List[_SlotInfo], place: _PlaceRef) -> String:
    ref s = slots[place.slot_idx]
    if place.path_idx >= 0 and place.path_idx < len(s.path_names):
        var out = s.name
        out += "."
        out += s.path_names[place.path_idx]
        return out^
    if place.field_idx >= 0 and place.field_idx < len(s.field_names):
        var out = s.name
        out += "."
        out += s.field_names[place.field_idx]
        return out^
    return s.name


def _place_label_for_bit(
    slots: List[_SlotInfo], slot_idx: Int, bit: Int
) -> String:
    ref s = slots[slot_idx]
    if len(s.field_names) > 0:
        var fidx = bit - s.start_bit
        if fidx >= 0 and fidx < len(s.field_names):
            var out = s.name
            out += "."
            out += s.field_names[fidx]
            return out^
    return s.name


def _emit_life_diag(
    mut res: InitDeinitResult,
    code: String,
    message: String,
    span: TextSpan,
    notes: List[DiagNote] = List[DiagNote](),
    depends_on_indet: Bool = False,
    custom_else_message: Optional[String] = None,
):
    if depends_on_indet:
        res.suppressed_diag_count += 1
        return
    res.diagnostics.append(
        Diagnostic(
            DiagId.INVALID,
            Severity.ERROR,
            code,
            message,
            span,
            notes,
            False,
            custom_else_message,
        )
    )


def _check_place_readable(
    state: InitBitvectorState,
    slots: List[_SlotInfo],
    place: _PlaceRef,
    span: TextSpan,
    depends_on_indet: Bool,
    mut res: InitDeinitResult,
    emit_diags: Bool,
) -> Bool:
    if not emit_diags or not place.is_valid():
        return False
    ref s = slots[place.slot_idx]
    var indet = depends_on_indet or s.is_indeterminate
    if (
        place.is_opaque_subfield
        and s.fields_truncated
        and place.field_idx < 0
        and place.path_idx < 0
    ):
        if s.end_bit <= s.start_bit:
            return False
        var uniform_st = state.state_at(s.start_bit)
        if uniform_st == SlotLifeState.INIT:
            return False
        for b in range(s.start_bit + 1, s.end_bit):
            if state.state_at(b) != uniform_st:
                return False
        # All tracked bits are uniformly MOVED, DEINITED, or UNINIT (whole-object
        # state). Emit one whole-slot diagnostic using `s.name` (not `self.f0`).
        var notes = List[DiagNote]()
        if s.decl_span.file_path.byte_length() > 0:
            notes.append(
                DiagNote(String("'") + s.name + "' declared here", s.decl_span)
            )
        if uniform_st == SlotLifeState.MOVED:
            _emit_life_diag(
                res,
                String("E_USE_AFTER_MOVE"),
                String("use of uninitialized value '") + s.name + "'",
                span,
                notes,
                indet,
            )
        elif uniform_st == SlotLifeState.DEINITED:
            _emit_life_diag(
                res,
                String("E_USE_AFTER_MOVE"),
                String("use of destroyed value '") + s.name + "'",
                span,
                notes,
                indet,
            )
        else:
            _emit_life_diag(
                res,
                String("E_USE_UNINIT"),
                String("use of uninitialized value '") + s.name + "'",
                span,
                notes,
                indet,
            )
        return True
    var rng = s.range_for_place(place)
    for b in range(rng[0], rng[1]):
        var st = state.state_at(b)
        if st == SlotLifeState.INIT:
            continue
        var lbl = _place_label_for_bit(slots, place.slot_idx, b)
        var notes = List[DiagNote]()
        if s.decl_span.file_path.byte_length() > 0:
            notes.append(
                DiagNote(String("'") + s.name + "' declared here", s.decl_span)
            )
        if st == SlotLifeState.MOVED:
            # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2893-2901
            _emit_life_diag(
                res,
                String("E_USE_AFTER_MOVE"),
                String("use of uninitialized value '") + lbl + "'",
                span,
                notes,
                indet,
            )
        elif st == SlotLifeState.DEINITED:
            _emit_life_diag(
                res,
                String("E_USE_AFTER_MOVE"),
                String("use of destroyed value '") + lbl + "'",
                span,
                notes,
                indet,
            )
        else:
            # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2894
            _emit_life_diag(
                res,
                String("E_USE_UNINIT"),
                String("use of uninitialized value '") + lbl + "'",
                span,
                notes,
                indet,
            )
        return True
    return False


def _emit_linear_abandoned(
    slots: List[_SlotInfo],
    slot_idx: Int,
    field_idx: Int,
    span: TextSpan,
    on_throw_edge: Bool,
    depends_on_indet: Bool,
    mut res: InitDeinitResult,
):
    """Upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:4124-4174."""
    ref s = slots[slot_idx]
    var indet = depends_on_indet or s.is_indeterminate
    var custom_msg = s.custom_else_message.copy()
    var label = _place_label(slots, _PlaceRef.make(slot_idx, field_idx))
    if field_idx >= 0 and field_idx < len(s.field_else_msgs):
        custom_msg = s.field_else_msgs[field_idx].copy()
    var msg = String(
        "value abandoned without being explicitly destroyed: "
    ) if s.is_unnamed_target and field_idx < 0 else (
        String("'") + label + "' abandoned without being explicitly destroyed: "
    )
    var notes = List[DiagNote]()
    if case .some(ref cmsg) = custom_msg:
        msg += cmsg
    else:
        var raw_tname = s.type_name if s.type_name.byte_length() > 0 else s.name
        if field_idx >= 0 and field_idx < len(s.field_type_names):
            if s.field_type_names[field_idx].byte_length() > 0:
                raw_tname = s.field_type_names[field_idx]
        var tname = _strip_generic_suffix(raw_tname)
        if s.is_trait_bound and field_idx < 0:
            # upstream: Mojo/lib/MojoParser/DeclResolution.cpp:5550-5556
            msg += "unhandled explicitly destroyed type '"
            msg += tname
            msg += "'"
        elif s.is_conditional_deinitable and field_idx < 0:
            # upstream: Mojo/lib/LITDialect/LITOps.cpp:1243-1254
            msg += "type '"
            msg += tname
            msg += (
                "' does not conditionally conform to 'Deinitable' for these"
                " parameters"
            )
        else:
            # upstream: Mojo/lib/LITDialect/LITOps.cpp:1243-1254
            msg += "type '"
            msg += tname
            msg += (
                "' does not conform to 'Deinitable' and must be explicitly"
                " destroyed"
            )
        # upstream: CheckLifetimes.cpp:4085-4107, 4149-4150
        if field_idx < 0 and not s.is_trait_bound:
            for mi in range(len(s.deinit_methods)):
                var mname = s.deinit_methods[mi]
                var has_extra = (
                    mi < len(s.deinit_method_has_args)
                    and s.deinit_method_has_args[mi]
                )
                var arg_sig = String("(...)") if has_extra else String("()")
                var mspan = s.deinit_method_spans[mi].copy() if (
                    mi < len(s.deinit_method_spans)
                    and s.deinit_method_spans[mi].file_path.byte_length() > 0
                ) else s.decl_span.copy()
                notes.append(
                    DiagNote(
                        String("call '")
                        + mname
                        + arg_sig
                        + "' to explicitly destroy '"
                        + tname
                        + "'",
                        mspan,
                    )
                )
    if on_throw_edge:
        # upstream: CheckLifetimes.cpp:4160-4161
        notes.append(
            DiagNote(
                String("value was not consumed when an error is thrown"), span
            )
        )
    if s.is_trait_bound and field_idx < 0:
        # upstream: CheckLifetimes.cpp:4166-4172
        notes.append(
            DiagNote(
                String("consider adding trait conformance to Deinitable"), span
            )
        )
    _emit_life_diag(
        res,
        String("E_LINEAR_ABANDONED"),
        msg,
        span,
        notes,
        indet,
        custom_msg,
    )


def _check_deinit_op(
    mut state: InitBitvectorState,
    slots: List[_SlotInfo],
    place: _PlaceRef,
    span: TextSpan,
    depends_on_indet: Bool,
    mut res: InitDeinitResult,
    emit_diags: Bool,
    is_implicit: Bool = False,
):
    if not place.is_valid():
        return
    if place.is_opaque_subfield:
        return
    ref s = slots[place.slot_idx]
    var indet = depends_on_indet or s.is_indeterminate
    var rng = s.range_for_place(place)
    if is_implicit:
        for b in range(rng[0], rng[1]):
            if state.is_may_live(b):
                state.mark_deinited(b)
        return
    if emit_diags:
        for b in range(rng[0], rng[1]):
            var st = state.state_at(b)
            var lbl = _place_label_for_bit(slots, place.slot_idx, b)
            if st == SlotLifeState.DEINITED:
                _emit_life_diag(
                    res,
                    String("E_DOUBLE_DEINIT"),
                    String("double deinitialization of '") + lbl + "'",
                    span,
                    List[DiagNote](),
                    indet,
                )
                break
            if st == SlotLifeState.MOVED:
                _emit_life_diag(
                    res,
                    String("E_DOUBLE_DEINIT"),
                    String("double deinitialization of moved value '")
                    + lbl
                    + "'",
                    span,
                    List[DiagNote](),
                    indet,
                )
                break
            if st == SlotLifeState.UNINIT:
                _emit_life_diag(
                    res,
                    String("E_USE_UNINIT"),
                    String("use of uninitialized value '") + lbl + "'",
                    span,
                    List[DiagNote](),
                    indet,
                )
                break
    state.mark_range_deinited(rng[0], rng[1])


def _slot_destroy_mode_for_bit(
    slots: List[_SlotInfo], slot_idx: Int, bit: Int
) -> DestroyMode:
    ref s = slots[slot_idx]
    if len(s.field_modes) > 0:
        var fidx = bit - s.start_bit
        if fidx >= 0 and fidx < len(s.field_modes):
            if s.field_modes[fidx] != DestroyMode.TRIVIAL:
                return s.field_modes[fidx]
    return s.destroy_mode


def _handle_exit_slot_cleanup(
    mut state: InitBitvectorState,
    slots: List[_SlotInfo],
    bb_id: CfgBlockId,
    after_op_idx: Int,
    span: TextSpan,
    on_throw_edge: Bool,
    depends_on_indet: Bool,
    mut res: InitDeinitResult,
    emit_diags: Bool,
    is_empty_implicit_exit: Bool = False,
):
    for si in range(len(slots)):
        ref s = slots[si]
        var all_live = True
        var any_live = False
        var any_cond = False
        for b in range(s.start_bit, s.end_bit):
            if state.is_may_live(b):
                any_live = True
                if not state.is_init(b):
                    any_cond = True
            else:
                all_live = False
        if not any_live:
            continue

        if all_live and s.destroy_mode.is_linear():
            if emit_diags:
                var is_temp_slot = (
                    s.is_unnamed_target
                    or s.name == "(expression temporary)"
                    or s.name == "(call result)"
                    or s.name.startswith("__lin_tmp_")
                )
                var lin_span = s.decl_span.copy() if (
                    (is_empty_implicit_exit or is_temp_slot)
                    and not on_throw_edge
                    and s.decl_span.file_path.byte_length() > 0
                ) else span.copy()
                _emit_linear_abandoned(
                    slots,
                    si,
                    -1,
                    lin_span,
                    on_throw_edge,
                    depends_on_indet,
                    res,
                )
            state.mark_range_deinited(s.start_bit, s.end_bit)
            continue

        if all_live and s.destroy_mode.needs_deinit():
            if emit_diags:
                res.asap_deinit_points.append(
                    AsapDeinitPoint(
                        bb_id,
                        after_op_idx,
                        s.name,
                        String(""),
                        s.decl_id,
                        s.destroy_mode,
                        any_cond or s.destroy_mode == DestroyMode.CONDITIONAL,
                        span,
                    )
                )
            state.mark_range_deinited(s.start_bit, s.end_bit)
            continue

        # Whole-object destructible value with some field moved/deinited out of the middle.
        # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:3953-3968
        if (
            not all_live
            and any_live
            and s.destroy_mode.needs_deinit()
            and len(s.field_names) > 1
            and (
                state.is_any_moved(s.start_bit, s.end_bit)
                or state.is_any_deinited(s.start_bit, s.end_bit)
            )
        ):
            if emit_diags:
                var bad_bit = s.start_bit
                for b in range(s.start_bit, s.end_bit):
                    var bst = state.state_at(b)
                    if (
                        bst == SlotLifeState.MOVED
                        or bst == SlotLifeState.DEINITED
                    ):
                        bad_bit = b
                        break
                var lbl = _place_label_for_bit(slots, si, bad_bit)
                var dspan = (
                    s.decl_span.copy() if s.decl_span.file_path.byte_length()
                    > 0 else span.copy()
                )
                _emit_life_diag(
                    res,
                    String("E_PARTIAL_MOVE_DTOR"),
                    String("field '")
                    + lbl
                    + "' destroyed out of the middle of a value, preventing the"
                    " overall value from being destroyed",
                    dspan,
                    List[DiagNote](),
                    depends_on_indet or s.is_indeterminate,
                )
            state.mark_range_deinited(s.start_bit, s.end_bit)
            continue

        # Partial field-sensitive cleanup or field-level linear abandonment.
        for b in range(s.start_bit, s.end_bit):
            if not state.is_may_live(b):
                continue
            var fidx = (b - s.start_bit) if len(s.field_names) > 0 else -1
            var fmode = _slot_destroy_mode_for_bit(slots, si, b)
            var is_cond = not state.is_init(b)
            if fmode.is_linear() or (s.is_linear_obligation and fidx < 0):
                if emit_diags:
                    var lin_span = s.decl_span.copy() if (
                        is_empty_implicit_exit
                        and not on_throw_edge
                        and s.decl_span.file_path.byte_length() > 0
                    ) else span.copy()
                    _emit_linear_abandoned(
                        slots,
                        si,
                        fidx,
                        lin_span,
                        on_throw_edge,
                        depends_on_indet,
                        res,
                    )
                state.mark_deinited(b)
            elif fmode.needs_deinit():
                if emit_diags:
                    var fnm = s.field_names[fidx] if fidx >= 0 and fidx < len(
                        s.field_names
                    ) else String("")
                    res.asap_deinit_points.append(
                        AsapDeinitPoint(
                            bb_id,
                            after_op_idx,
                            s.name,
                            fnm,
                            s.decl_id,
                            fmode,
                            is_cond or fmode == DestroyMode.CONDITIONAL,
                            span,
                        )
                    )
                state.mark_deinited(b)


# ===-----------------------------------------------------------------------===#
# Backward liveness for ASAP `__deinit__` placement
# ===-----------------------------------------------------------------------===#


def _compute_op_used_bits(
    op_ref: CfgOpRef,
    op_start: Int,
    op_count: Int,
    flags: UInt8,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
    val_to_place: Dict[UInt32, _PlaceRef],
    pure_addr_vals: Set[UInt32],
    res_v: ValueId,
    mut used: List[Int],
):
    used.clear()
    var k = op_ref.kind
    if k == CoreOpKind.LIT_ALLOCA:
        if op_count > 0:
            var p = _resolve_value_place(
                body.ir.operands[op_start], val_to_place
            )
            if p.is_valid():
                var r = slots[p.slot_idx].range_for_field(p.field_idx)
                for b in range(r[0], r[1]):
                    used.append(b)
        return
    if k == CoreOpKind.LIT_STORE:
        if op_count >= 2:
            var rhs = _resolve_value_place(
                body.ir.operands[op_start + 1], val_to_place
            )
            if rhs.is_valid():
                var r = slots[rhs.slot_idx].range_for_field(rhs.field_idx)
                for b in range(r[0], r[1]):
                    used.append(b)
        elif op_count == 1 and op_ref.name_sym.is_valid():
            var rhs = _resolve_value_place(
                body.ir.operands[op_start], val_to_place
            )
            if rhs.is_valid():
                var r = slots[rhs.slot_idx].range_for_field(rhs.field_idx)
                for b in range(r[0], r[1]):
                    used.append(b)
        return
    if k == CoreOpKind.LIT_SETATTR:
        if op_count >= 2:
            var rhs = _resolve_value_place(
                body.ir.operands[op_start + 1], val_to_place
            )
            if rhs.is_valid():
                var r = slots[rhs.slot_idx].range_for_field(rhs.field_idx)
                for b in range(r[0], r[1]):
                    used.append(b)
        return
    if k == CoreOpKind.LIT_REF or k == CoreOpKind.LIT_GETATTR:
        var is_addr_only = (
            res_v.is_valid()
            and res_v.raw in pure_addr_vals
            and (flags & (LIFE_FLAG_CONSUME | LIFE_FLAG_EXPLICIT_DEINIT))
            == UInt8(0)
        )
        if is_addr_only:
            return
        var p = _PlaceRef.invalid()
        if k == CoreOpKind.LIT_REF:
            p = _resolve_sym_place(
                op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
            )
            if not p.is_valid() and res_v.is_valid():
                p = _resolve_value_place(res_v, val_to_place)
        else:
            if res_v.is_valid():
                p = _resolve_value_place(res_v, val_to_place)
            if not p.is_valid() and op_count == 0:
                p = _resolve_dotted_sym_place(
                    op_ref.name_sym, body, slots, name_to_slot
                )
        if p.is_valid():
            var r = slots[p.slot_idx].range_for_place(p)
            for b in range(r[0], r[1]):
                used.append(b)
        return
    if k == CoreOpKind.LIT_LOAD or k == CoreOpKind.LIT_DROP:
        var p = _resolve_op_target(
            op_ref, op_start, op_count, body, slots, name_to_slot, val_to_place
        )
        if p.is_valid():
            var r = slots[p.slot_idx].range_for_place(p)
            for b in range(r[0], r[1]):
                used.append(b)
        return
    if (
        k == CoreOpKind.LIT_CALL
        or k == CoreOpKind.LIT_RETURN
        or k == CoreOpKind.LIT_YIELD
    ):
        for oi in range(op_count):
            var p = _resolve_value_place(
                body.ir.operands[op_start + oi], val_to_place
            )
            if p.is_valid():
                var r = slots[p.slot_idx].range_for_place(p)
                for b in range(r[0], r[1]):
                    used.append(b)
        if op_count == 0 and op_ref.name_sym.is_valid():
            var p = _resolve_sym_place(
                op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
            )
            if p.is_valid():
                var r = slots[p.slot_idx].range_for_place(p)
                for b in range(r[0], r[1]):
                    used.append(b)
        return


def _compute_backward_liveness(
    cfg: SemanticCFG,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
    val_to_place: Dict[UInt32, _PlaceRef],
    pure_addr_vals: Set[UInt32],
    total_bits: Int,
) -> Tuple[List[List[UInt64]], List[List[UInt64]]]:
    var n_blocks = cfg.block_count()
    var n_words = (total_bits + 63) >> 6
    var live_in = List[List[UInt64]](capacity=n_blocks)
    var live_out = List[List[UInt64]](capacity=n_blocks)
    var use_sets = List[List[UInt64]](capacity=n_blocks)
    var def_sets = List[List[UInt64]](capacity=n_blocks)
    var used = List[Int]()

    for bi in range(n_blocks):
        var li = List[UInt64](capacity=n_words)
        var lo = List[UInt64](capacity=n_words)
        var u = List[UInt64](capacity=n_words)
        var d = List[UInt64](capacity=n_words)
        for _ in range(n_words):
            li.append(UInt64(0))
            lo.append(UInt64(0))
            u.append(UInt64(0))
            d.append(UInt64(0))
        ref blk = cfg.blocks[bi]
        for oi in range(len(blk.ops)):
            var op_ref = blk.ops[oi]
            var flags = UInt8(0)
            var op_start = 0
            var op_count = 0
            var res_v = ValueId.INVALID
            if op_ref.op_id.is_valid():
                ref ir_op = body.ir.ops[Int(op_ref.op_id.raw)]
                flags = ir_op.flags
                op_start = Int(ir_op.operand_start)
                op_count = Int(ir_op.operand_count)
                res_v = body.ir.get_op_result(op_ref.op_id, 0)
            _compute_op_used_bits(
                op_ref,
                op_start,
                op_count,
                flags,
                body,
                slots,
                name_to_slot,
                val_to_place,
                pure_addr_vals,
                res_v,
                used,
            )
            for ui in range(len(used)):
                var bit = used[ui]
                if bit >= 0 and bit < total_bits:
                    var w = bit >> 6
                    var m = UInt64(1) << UInt64(bit & 63)
                    if (d[w] & m) == UInt64(0):
                        u[w] |= m
            if op_ref.kind == CoreOpKind.LIT_ALLOCA:
                var is_ref_alias_def = (
                    op_ref.op_id.is_valid()
                    and len(body.ref_alias_of) > 0
                    and op_ref.op_id.raw in body.ref_alias_of
                )
                if not is_ref_alias_def:
                    var p = _resolve_sym_place(
                        op_ref.name_sym, body, slots, name_to_slot
                    )
                    if p.is_valid() and not p.is_opaque_subfield:
                        var r = slots[p.slot_idx].range_for_place(p)
                        for b in range(r[0], r[1]):
                            d[b >> 6] |= UInt64(1) << UInt64(b & 63)
            elif (
                op_ref.kind == CoreOpKind.LIT_STORE
                or op_ref.kind == CoreOpKind.LIT_SETATTR
            ):
                var p = _resolve_setattr_target(
                    op_ref,
                    op_start,
                    op_count,
                    body,
                    slots,
                    name_to_slot,
                    val_to_place,
                )
                if p.is_valid() and not p.is_opaque_subfield:
                    var r = slots[p.slot_idx].range_for_place(p)
                    for b in range(r[0], r[1]):
                        d[b >> 6] |= UInt64(1) << UInt64(b & 63)
        live_in.append(li^)
        live_out.append(lo^)
        use_sets.append(u^)
        def_sets.append(d^)

    var changed = True
    var iters = 0
    while changed and iters < 64:
        changed = False
        iters += 1
        for ri in range(len(cfg.rpo_order) - 1, -1, -1):
            var bi = cfg.rpo_order[ri].index()
            if not cfg.blocks[bi].is_reachable:
                continue
            ref succs = cfg.blocks[bi].succs
            for w in range(n_words):
                var new_out: UInt64 = 0
                for si in range(len(succs)):
                    var sb = succs[si].index()
                    new_out |= live_in[sb][w]
                if new_out != live_out[bi][w]:
                    live_out[bi][w] = new_out
                    changed = True
                var new_in = use_sets[bi][w] | (new_out & ~def_sets[bi][w])
                if new_in != live_in[bi][w]:
                    live_in[bi][w] = new_in
                    changed = True
    return (live_in^, live_out^)


# ===-----------------------------------------------------------------------===#
# Transfer function for one block
# ===-----------------------------------------------------------------------===#


def _transfer_block(
    bb_id: CfgBlockId,
    mut state: InitBitvectorState,
    cfg: SemanticCFG,
    body: TypedBody,
    slots: List[_SlotInfo],
    name_to_slot: Dict[String, Int],
    val_to_place: Dict[UInt32, _PlaceRef],
    pure_addr_vals: Set[UInt32],
    live_out_words: List[UInt64],
    line_index: Optional[FileLineIndex],
    mut res: InitDeinitResult,
    emit_diags: Bool,
):
    ref blk = cfg.blocks[bb_id.index()]
    var total_bits = state.num_bits()

    # Precompute last-use op index inside this block for ASAP destruction.
    var last_use_in_block = List[Int](capacity=total_bits)
    var used = List[Int]()
    for _ in range(total_bits):
        last_use_in_block.append(-1)
    if emit_diags:
        for oi in range(len(blk.ops)):
            var op_ref = blk.ops[oi]
            var flags = UInt8(0)
            var op_start = 0
            var op_count = 0
            var res_v = ValueId.INVALID
            if op_ref.op_id.is_valid():
                ref ir_op = body.ir.ops[Int(op_ref.op_id.raw)]
                flags = ir_op.flags
                op_start = Int(ir_op.operand_start)
                op_count = Int(ir_op.operand_count)
                res_v = body.ir.get_op_result(op_ref.op_id, 0)
            _compute_op_used_bits(
                op_ref,
                op_start,
                op_count,
                flags,
                body,
                slots,
                name_to_slot,
                val_to_place,
                pure_addr_vals,
                res_v,
                used,
            )
            for ui in range(len(used)):
                var bit = used[ui]
                if bit >= 0 and bit < total_bits:
                    last_use_in_block[bit] = oi

    var exited = False
    # Lazily populated only when an error is emitted so valid files pay 0 hash work.
    var errored_ssa_vals = Set[UInt32]()
    for oi in range(len(blk.ops)):
        var op_ref = blk.ops[oi]
        var flags = UInt8(0)
        var op_start = 0
        var op_count = 0
        var res_v = ValueId.INVALID
        if op_ref.op_id.is_valid():
            ref ir_op = body.ir.ops[Int(op_ref.op_id.raw)]
            flags = ir_op.flags
            op_start = Int(ir_op.operand_start)
            op_count = Int(ir_op.operand_count)
            res_v = body.ir.get_op_result(op_ref.op_id, 0)
        var indet = (flags & LIFE_FLAG_DEPENDS_INDET) != UInt8(0)
        var span_ready = False
        var cached_span = TextSpan.unknown()
        var k = op_ref.kind

        if k == CoreOpKind.LIT_ALLOCA:
            if op_count > 0:
                var op0 = body.ir.operands[op_start]
                var rhs = _resolve_value_place(op0, val_to_place)
                if rhs.is_valid():
                    var rhs_errored = (
                        len(errored_ssa_vals) > 0
                        and op0.raw in errored_ssa_vals
                    )
                    if emit_diags and not rhs_errored:
                        if not span_ready:
                            cached_span = _make_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            span_ready = True
                        _ = _check_place_readable(
                            state,
                            slots,
                            rhs,
                            cached_span,
                            indet,
                            res,
                            emit_diags,
                        )
                    if (flags & LIFE_FLAG_CONSUME) != UInt8(
                        0
                    ) and not rhs.is_opaque_subfield:
                        var rr = slots[rhs.slot_idx].range_for_place(rhs)
                        state.mark_range_moved(rr[0], rr[1])
            var is_ref_alias_def = (
                op_ref.op_id.is_valid()
                and len(body.ref_alias_of) > 0
                and op_ref.op_id.raw in body.ref_alias_of
            )
            if not is_ref_alias_def:
                var target = _resolve_sym_place(
                    op_ref.name_sym, body, slots, name_to_slot
                )
                if target.is_valid() and not target.is_opaque_subfield:
                    var tr = slots[target.slot_idx].range_for_place(target)
                    var has_init = (flags & LIFE_FLAG_HAS_INIT) != UInt8(0) or (
                        (flags & LIFE_FLAG_NO_INIT) == UInt8(0) and op_count > 0
                    )
                    if has_init:
                        state.mark_range_init(tr[0], tr[1])
                    else:
                        state.mark_range_uninit(tr[0], tr[1])

        elif k == CoreOpKind.LIT_STORE or k == CoreOpKind.LIT_SETATTR:
            var target = _resolve_setattr_target(
                op_ref,
                op_start,
                op_count,
                body,
                slots,
                name_to_slot,
                val_to_place,
            )
            var rhs = _PlaceRef.invalid()
            var rhs_vid = ValueId.INVALID
            if op_count >= 2:
                rhs_vid = body.ir.operands[op_start + 1]
                rhs = _resolve_value_place(rhs_vid, val_to_place)
            elif op_ref.name_sym.is_valid() and op_count == 1:
                rhs_vid = body.ir.operands[op_start]
                rhs = _resolve_value_place(rhs_vid, val_to_place)

            if rhs.is_valid():
                var rhs_errored = (
                    len(errored_ssa_vals) > 0
                    and rhs_vid.is_valid()
                    and rhs_vid.raw in errored_ssa_vals
                )
                if emit_diags and not rhs_errored:
                    if not span_ready:
                        cached_span = _make_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        span_ready = True
                    _ = _check_place_readable(
                        state, slots, rhs, cached_span, indet, res, emit_diags
                    )
                if (flags & LIFE_FLAG_CONSUME) != UInt8(
                    0
                ) and not rhs.is_opaque_subfield:
                    var rr = slots[rhs.slot_idx].range_for_place(rhs)
                    state.mark_range_moved(rr[0], rr[1])

            if target.is_valid() and not target.is_opaque_subfield:
                ref ts = slots[target.slot_idx]
                var tr = ts.range_for_place(target)
                # Overwriting a live linear value abandons the previous value.
                if emit_diags and state.is_any_may_live(tr[0], tr[1]):
                    var is_lin = ts.destroy_mode.is_linear()
                    if target.field_idx >= 0 and target.field_idx < len(
                        ts.field_modes
                    ):
                        is_lin = ts.field_modes[target.field_idx].is_linear()
                    if is_lin:
                        if not span_ready:
                            cached_span = _make_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            span_ready = True
                        _emit_linear_abandoned(
                            slots,
                            target.slot_idx,
                            target.field_idx,
                            cached_span,
                            False,
                            indet,
                            res,
                        )
                state.mark_range_init(tr[0], tr[1])

        elif k == CoreOpKind.LIT_REF or k == CoreOpKind.LIT_GETATTR:
            var target = _PlaceRef.invalid()
            var base_errored = (
                k == CoreOpKind.LIT_GETATTR
                and len(errored_ssa_vals) > 0
                and op_count > 0
                and body.ir.operands[op_start].is_valid()
                and body.ir.operands[op_start].raw in errored_ssa_vals
            )
            if k == CoreOpKind.LIT_REF:
                target = _resolve_sym_place(
                    op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
                )
            else:
                if res_v.is_valid():
                    target = _resolve_value_place(res_v, val_to_place)
                if not target.is_valid() and op_count == 0:
                    target = _resolve_dotted_sym_place(
                        op_ref.name_sym, body, slots, name_to_slot
                    )
            if base_errored:
                if res_v.is_valid():
                    errored_ssa_vals.add(res_v.raw)
            elif target.is_valid():
                if (flags & LIFE_FLAG_EXPLICIT_DEINIT) != UInt8(0):
                    if emit_diags:
                        if not span_ready:
                            cached_span = _make_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            span_ready = True
                    _check_deinit_op(
                        state,
                        slots,
                        target,
                        cached_span,
                        indet,
                        res,
                        emit_diags,
                    )
                elif (flags & LIFE_FLAG_CONSUME) != UInt8(0):
                    if emit_diags:
                        if not span_ready:
                            cached_span = _make_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            span_ready = True
                        if (
                            _check_place_readable(
                                state,
                                slots,
                                target,
                                cached_span,
                                indet,
                                res,
                                emit_diags,
                            )
                            and res_v.is_valid()
                        ):
                            errored_ssa_vals.add(res_v.raw)
                    if not target.is_opaque_subfield:
                        var tr = slots[target.slot_idx].range_for_place(target)
                        state.mark_range_moved(tr[0], tr[1])
                else:
                    var is_addr_only = (
                        res_v.is_valid() and res_v.raw in pure_addr_vals
                    )
                    if emit_diags and not is_addr_only:
                        if not span_ready:
                            cached_span = _make_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            span_ready = True
                        if (
                            _check_place_readable(
                                state,
                                slots,
                                target,
                                cached_span,
                                indet,
                                res,
                                emit_diags,
                            )
                            and res_v.is_valid()
                        ):
                            errored_ssa_vals.add(res_v.raw)

        elif k == CoreOpKind.LIT_LOAD:
            var target = _resolve_op_target(
                op_ref,
                op_start,
                op_count,
                body,
                slots,
                name_to_slot,
                val_to_place,
            )
            var base_errored = (
                len(errored_ssa_vals) > 0
                and op_count > 0
                and body.ir.operands[op_start].is_valid()
                and body.ir.operands[op_start].raw in errored_ssa_vals
            )
            if target.is_valid():
                if base_errored:
                    if res_v.is_valid():
                        errored_ssa_vals.add(res_v.raw)
                elif emit_diags:
                    if not span_ready:
                        cached_span = _make_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        span_ready = True
                    if (
                        _check_place_readable(
                            state,
                            slots,
                            target,
                            cached_span,
                            indet,
                            res,
                            emit_diags,
                        )
                        and res_v.is_valid()
                    ):
                        errored_ssa_vals.add(res_v.raw)
                if (flags & LIFE_FLAG_CONSUME) != UInt8(
                    0
                ) and not target.is_opaque_subfield:
                    var tr = slots[target.slot_idx].range_for_place(target)
                    state.mark_range_moved(tr[0], tr[1])

        elif k == CoreOpKind.LIT_DROP:
            var target = _resolve_op_target(
                op_ref,
                op_start,
                op_count,
                body,
                slots,
                name_to_slot,
                val_to_place,
            )
            if emit_diags:
                if not span_ready:
                    cached_span = _make_span(
                        body, op_ref.span_start, op_ref.span_end, line_index
                    )
                    span_ready = True
            _check_deinit_op(
                state,
                slots,
                target,
                cached_span,
                indet,
                res,
                emit_diags,
                (flags & LIFE_FLAG_IMPLICIT_DROP) != UInt8(0),
            )

        elif k == CoreOpKind.LIT_CALL or k == CoreOpKind.POP_CALL:
            var handled = False
            for ai in range(op_count):
                var opv = body.ir.operands[op_start + ai]
                var arg_p = _resolve_value_place(opv, val_to_place)
                if not arg_p.is_valid():
                    continue
                handled = True
                var arg_errored = (
                    len(errored_ssa_vals) > 0 and opv.raw in errored_ssa_vals
                )
                if (flags & LIFE_FLAG_EXPLICIT_DEINIT) != UInt8(0):
                    if emit_diags and not span_ready:
                        cached_span = _make_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        span_ready = True
                    _check_deinit_op(
                        state, slots, arg_p, cached_span, indet, res, emit_diags
                    )
                elif (flags & LIFE_FLAG_CONSUME) != UInt8(0):
                    if emit_diags and not arg_errored:
                        if not span_ready:
                            cached_span = _make_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            span_ready = True
                        _ = _check_place_readable(
                            state,
                            slots,
                            arg_p,
                            cached_span,
                            indet,
                            res,
                            emit_diags,
                        )
                    if not arg_p.is_opaque_subfield:
                        var ar = slots[arg_p.slot_idx].range_for_place(arg_p)
                        state.mark_range_moved(ar[0], ar[1])
            if not handled and op_ref.name_sym.is_valid():
                var named = _resolve_sym_place(
                    op_ref.name_sym, body, slots, name_to_slot, op_ref.op_id
                )
                if named.is_valid():
                    if (flags & LIFE_FLAG_EXPLICIT_DEINIT) != UInt8(0):
                        if emit_diags and not span_ready:
                            cached_span = _make_span(
                                body,
                                op_ref.span_start,
                                op_ref.span_end,
                                line_index,
                            )
                            span_ready = True
                        _check_deinit_op(
                            state,
                            slots,
                            named,
                            cached_span,
                            indet,
                            res,
                            emit_diags,
                        )
                    elif (flags & LIFE_FLAG_CONSUME) != UInt8(0):
                        if emit_diags:
                            if not span_ready:
                                cached_span = _make_span(
                                    body,
                                    op_ref.span_start,
                                    op_ref.span_end,
                                    line_index,
                                )
                                span_ready = True
                            _ = _check_place_readable(
                                state,
                                slots,
                                named,
                                cached_span,
                                indet,
                                res,
                                emit_diags,
                            )
                        if not named.is_opaque_subfield:
                            var nr = slots[named.slot_idx].range_for_place(
                                named
                            )
                            state.mark_range_moved(nr[0], nr[1])
            if (
                blk.terminator.kind == CfgTerminatorKind.UNREACHABLE
                and blk.terminator.op_id == op_ref.op_id
            ):
                exited = True

        elif k == CoreOpKind.LIT_RETURN or k == CoreOpKind.HLCF_RAISE:
            var is_raise = k == CoreOpKind.HLCF_RAISE
            if not is_raise:
                for ai in range(op_count):
                    var opv = body.ir.operands[op_start + ai]
                    var rv = _resolve_value_place(opv, val_to_place)
                    if rv.is_valid():
                        var rv_errored = (
                            len(errored_ssa_vals) > 0
                            and opv.raw in errored_ssa_vals
                        )
                        if emit_diags and not rv_errored:
                            if not span_ready:
                                cached_span = _make_span(
                                    body,
                                    op_ref.span_start,
                                    op_ref.span_end,
                                    line_index,
                                )
                                span_ready = True
                            _ = _check_place_readable(
                                state,
                                slots,
                                rv,
                                cached_span,
                                indet,
                                res,
                                emit_diags,
                            )
                        if not rv.is_opaque_subfield:
                            var rr = slots[rv.slot_idx].range_for_place(rv)
                            state.mark_range_moved(rr[0], rr[1])
            if emit_diags and not span_ready:
                cached_span = _make_span(
                    body, op_ref.span_start, op_ref.span_end, line_index
                )
                span_ready = True
            _handle_exit_slot_cleanup(
                state,
                slots,
                bb_id,
                oi,
                cached_span,
                is_raise,
                indet,
                res,
                emit_diags,
            )
            exited = True

        # ASAP `__deinit__` placement right after the last use of any live
        # non-linear destructible value that is dead on all successors.
        if emit_diags and not exited:
            for si in range(len(slots)):
                ref s = slots[si]
                if not s.destroy_mode.needs_deinit():
                    var any_field_deinit = False
                    for fi in range(len(s.field_modes)):
                        if s.field_modes[fi].needs_deinit():
                            any_field_deinit = True
                            break
                    if not any_field_deinit:
                        continue
                # Emit whole-object ASAP point if every bit is live and dead hereafter.
                var whole_ready = s.destroy_mode.needs_deinit()
                var whole_cond = False
                for b in range(s.start_bit, s.end_bit):
                    var bw = b >> 6
                    var bm = UInt64(1) << UInt64(b & 63)
                    if (
                        not state.is_may_live(b)
                        or last_use_in_block[b] != oi
                        or (
                            bw < len(live_out_words)
                            and (live_out_words[bw] & bm) != UInt64(0)
                        )
                    ):
                        whole_ready = False
                        break
                    if not state.is_init(b):
                        whole_cond = True
                if whole_ready:
                    if not span_ready:
                        cached_span = _make_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        span_ready = True
                    res.asap_deinit_points.append(
                        AsapDeinitPoint(
                            bb_id,
                            oi,
                            s.name,
                            String(""),
                            s.decl_id,
                            s.destroy_mode,
                            whole_cond
                            or s.destroy_mode == DestroyMode.CONDITIONAL,
                            cached_span,
                        )
                    )
                    state.mark_range_deinited(s.start_bit, s.end_bit)
                    continue
                # Otherwise emit field-level ASAP points immediately after last use.
                # Whole-destructible structs (explicit __deinit__/__del__) must not
                # have individual fields destroyed out of the middle before exit.
                if s.destroy_mode.needs_deinit() and len(s.field_names) > 0:
                    continue
                for b in range(s.start_bit, s.end_bit):
                    var bw = b >> 6
                    var bm = UInt64(1) << UInt64(b & 63)
                    if (
                        not state.is_may_live(b)
                        or last_use_in_block[b] != oi
                        or (
                            bw < len(live_out_words)
                            and (live_out_words[bw] & bm) != UInt64(0)
                        )
                    ):
                        continue
                    var fmode = _slot_destroy_mode_for_bit(slots, si, b)
                    if not fmode.needs_deinit():
                        continue
                    var fidx = (b - s.start_bit) if len(
                        s.field_names
                    ) > 0 else -1
                    var fnm = s.field_names[fidx] if fidx >= 0 and fidx < len(
                        s.field_names
                    ) else String("")
                    if not span_ready:
                        cached_span = _make_span(
                            body, op_ref.span_start, op_ref.span_end, line_index
                        )
                        span_ready = True
                    res.asap_deinit_points.append(
                        AsapDeinitPoint(
                            bb_id,
                            oi,
                            s.name,
                            fnm,
                            s.decl_id,
                            fmode,
                            (not state.is_init(b))
                            or fmode == DestroyMode.CONDITIONAL,
                            cached_span,
                        )
                    )
                    state.mark_deinited(b)

    # Implicit exit cleanup when a block exits without an explicit return/raise op.
    # Diverging UNREACHABLE exits (e.g. abort/trap) never run destructors or abandon linear values.
    if (
        not exited
        and blk.terminator.kind != CfgTerminatorKind.UNREACHABLE
        and (blk.is_exit or len(blk.succs) == 0)
    ):
        var is_raise = blk.terminator.kind == CfgTerminatorKind.RAISE
        var exit_span = _make_span(
            body, blk.terminator.span_start, blk.terminator.span_end, line_index
        )
        # Check `blk.terminator.span_start` BEFORE `_make_span` adds `body.anchor_offset`.
        if len(blk.ops) > 0 and blk.terminator.span_start == UInt32(0):
            var last_op = blk.ops[len(blk.ops) - 1]
            exit_span = _make_span(
                body, last_op.span_start, last_op.span_end, line_index
            )
        _handle_exit_slot_cleanup(
            state,
            slots,
            bb_id,
            len(blk.ops),
            exit_span,
            is_raise,
            False,
            res,
            emit_diags,
            len(blk.ops) == 0 and blk.terminator.span_start == UInt32(0),
        )


# ===-----------------------------------------------------------------------===#
# Public entry point
# ===-----------------------------------------------------------------------===#


def check_init_deinit_and_asap(
    cfg: SemanticCFG,
    body: TypedBody,
    var_metas: List[VarLifeMeta] = List[VarLifeMeta](),
    line_index: Optional[FileLineIndex] = None,
) -> InitDeinitResult:
    """Run field-sensitive init/uninit/move/deinit checks and ASAP scheduling.

    # upstream: Mojo/lib/LowerLIT/CheckLifetimes.cpp:2870-4210
    """
    var res = InitDeinitResult()
    var layout = _build_slots(body, var_metas, line_index)
    var slots = layout[0].copy()
    var name_to_slot = layout[1].copy()
    var total_bits = layout[2]

    var n_blocks = cfg.block_count()
    for _ in range(n_blocks):
        res.entry_states.append(InitBitvectorState(total_bits, reachable=False))
        res.exit_states.append(InitBitvectorState(total_bits, reachable=False))

    if n_blocks == 0 or not cfg.entry.is_valid():
        return res^

    var entry_idx = cfg.entry.index()
    var init_state = InitBitvectorState(total_bits, reachable=True)
    for si in range(len(slots)):
        ref s = slots[si]
        if len(s.field_names) == 0:
            if s.init_on_entry:
                init_state.mark_init(s.start_bit)
        else:
            for fi in range(len(s.field_names)):
                if s.field_init_on_entry[fi]:
                    init_state.mark_init(s.start_bit + fi)
    res.entry_states[entry_idx] = init_state.copy()

    var place_info = _build_place_map_and_write_only_refs(
        cfg, body, slots, name_to_slot
    )
    var val_to_place = place_info[0].copy()
    var pure_addr_vals = place_info[1].copy()

    var liveness = _compute_backward_liveness(
        cfg,
        body,
        slots,
        name_to_slot,
        val_to_place,
        pure_addr_vals,
        total_bits,
    )
    var live_out = liveness[1].copy()

    # Fixed-point forward dataflow (silent pass — zero duplicate diagnostics).
    var changed = True
    var iters = 0
    while changed and iters < 64:
        changed = False
        iters += 1
        for ri in range(len(cfg.rpo_order)):
            var bb_id = cfg.rpo_order[ri]
            var bi = bb_id.index()
            if not cfg.blocks[bi].is_reachable:
                continue
            var in_state = (
                init_state.copy() if bi
                == entry_idx else InitBitvectorState(
                    total_bits, reachable=False
                )
            )
            ref preds = cfg.blocks[bi].preds
            for pi in range(len(preds)):
                var pb = preds[pi].index()
                if pb >= 0 and pb < n_blocks and res.exit_states[pb].reachable:
                    _ = in_state.join_from(res.exit_states[pb])
            if in_state != res.entry_states[bi]:
                res.entry_states[bi] = in_state.copy()
                changed = True
            var out_state = in_state.copy()
            if out_state.reachable:
                _transfer_block(
                    bb_id,
                    out_state,
                    cfg,
                    body,
                    slots,
                    name_to_slot,
                    val_to_place,
                    pure_addr_vals,
                    live_out[bi],
                    line_index,
                    res,
                    emit_diags=False,
                )
            if out_state != res.exit_states[bi]:
                res.exit_states[bi] = out_state^
                changed = True

    # Final diagnostic & ASAP emission pass over converged entry states.
    for ri in range(len(cfg.rpo_order)):
        var bb_id = cfg.rpo_order[ri]
        var bi = bb_id.index()
        if (
            not cfg.blocks[bi].is_reachable
            or not res.entry_states[bi].reachable
        ):
            continue
        var final_state = res.entry_states[bi].copy()
        _transfer_block(
            bb_id,
            final_state,
            cfg,
            body,
            slots,
            name_to_slot,
            val_to_place,
            pure_addr_vals,
            live_out[bi],
            line_index,
            res,
            emit_diags=True,
        )
        res.exit_states[bi] = final_state^

    return res^
