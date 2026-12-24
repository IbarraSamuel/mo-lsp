"""Emulated compile-time memory model with stack frames, field slots, and byte budgets.

Slot 0 is reserved as an invalid/null sentinel so null-pointer dereferences
fail deterministically instead of aliasing a live allocation. Every allocation
charges `FuelCounter.alloc_bytes(...)` strictly so runaway comptime allocations
emit `E_FUEL_EXHAUSTED` instead of exhausting host RAM.

# upstream: Mojo/lib/Interpreter/InterpreterState.cpp
# upstream: Mojo/docs/compiler/overviews/Interpreter.md
"""

from std.collections import List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base import INVALID_RAW_ID, IndeterminateReason
from mo_v4.query_db import FuelCounter

from .value import ComptimeValue, ComptimeValueKind


# Per-slot metadata overhead charged to `FuelCounter.alloc_bytes`.
comptime _SLOT_METADATA_BYTES: UInt64 = UInt64(32)


@fieldwise_init
struct SlotId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Handle to an emulated memory slot (0 is reserved as null/invalid)."""

    var raw: UInt32

    comptime INVALID = Self(INVALID_RAW_ID)
    comptime NULL = Self(UInt32(0))

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID and self.raw != UInt32(0)

    def write_to(self, mut writer: Some[Writer]):
        if not self.is_valid():
            writer.write("SlotId(NULL)")
        else:
            writer.write("SlotId(", self.raw, ")")


struct ComptimeSlot(Copyable, Movable):
    """Single emulated stack, global, or aggregate field memory slot.

    # upstream: Mojo/lib/Interpreter/InterpreterState.cpp
    """

    var value: ComptimeValue
    var field_slots: List[SlotId]
    var field_names: List[String]
    var raw_bytes: List[UInt8]
    var byte_size: UInt64
    var align: UInt64
    var frame_depth: UInt32
    var alive: Bool
    var is_const: Bool

    def __init__(
        out self,
        value: ComptimeValue = ComptimeValue.unit(),
        byte_size: UInt64 = UInt64(0),
        align: UInt64 = UInt64(8),
        frame_depth: UInt32 = UInt32(0),
        alive: Bool = True,
        is_const: Bool = False,
    ):
        self.value = value
        self.field_slots = List[SlotId]()
        self.field_names = List[String]()
        self.raw_bytes = List[UInt8]()
        self.byte_size = byte_size
        self.align = align if align > UInt64(0) else UInt64(1)
        self.frame_depth = frame_depth
        self.alive = alive
        self.is_const = is_const

    def field_count(self) -> Int:
        return len(self.field_slots)


struct ComptimeMemory(Copyable, Movable):
    """Frame-scoped emulated address space accounting every allocation against `FuelCounter`.

    # upstream: Mojo/lib/Interpreter/InterpreterState.cpp
    """

    var slots: List[ComptimeSlot]
    var _frame_watermarks: List[Int]
    var _live_count: Int
    var _total_bytes_charged: UInt64
    var last_error: String
    var last_reason: IndeterminateReason

    def __init__(out self):
        self.slots = List[ComptimeSlot]()
        # Reserve slot 0 as a permanently dead null sentinel.
        self.slots.append(
            ComptimeSlot(
                value=ComptimeValue.unit(),
                byte_size=UInt64(0),
                align=UInt64(1),
                frame_depth=UInt32(0),
                alive=False,
                is_const=True,
            )
        )
        self._frame_watermarks = List[Int]()
        self._live_count = 0
        self._total_bytes_charged = UInt64(0)
        self.last_error = String("")
        self.last_reason = IndeterminateReason.NONE

    def reset(mut self):
        self.slots.clear()
        self.slots.append(
            ComptimeSlot(
                value=ComptimeValue.unit(),
                byte_size=UInt64(0),
                align=UInt64(1),
                frame_depth=UInt32(0),
                alive=False,
                is_const=True,
            )
        )
        self._frame_watermarks.clear()
        self._live_count = 0
        self._total_bytes_charged = UInt64(0)
        self.last_error = String("")
        self.last_reason = IndeterminateReason.NONE

    @always_inline
    def frame_depth(self) -> Int:
        return len(self._frame_watermarks)

    @always_inline
    def live_slots(self) -> Int:
        return self._live_count

    @always_inline
    def total_bytes_allocated(self) -> UInt64:
        return self._total_bytes_charged

    def _clear_error(mut self):
        self.last_error = String("")
        self.last_reason = IndeterminateReason.NONE

    def _set_error(mut self, msg: String, reason: IndeterminateReason = IndeterminateReason.NONE):
        self.last_error = msg
        self.last_reason = reason

    def _charge_bytes(mut self, n: UInt64, mut fuel: FuelCounter) -> Bool:
        var r = fuel.alloc_bytes(n)
        if r != IndeterminateReason.NONE:
            self._set_error(fuel.diagnostic_msg, r)
            return False
        if UInt64.max - self._total_bytes_charged >= n:
            self._total_bytes_charged += n
        else:
            self._total_bytes_charged = UInt64.max
        return True

    # -- Stack frame lifecycle (matching InterpreterState stack allocation release) --

    def push_frame(mut self) -> UInt32:
        """Push a call frame watermark; slots allocated inside are freed on `pop_frame`."""
        self._frame_watermarks.append(len(self.slots))
        return UInt32(len(self._frame_watermarks))

    def pop_frame(mut self):
        """Free all stack slots allocated in the topmost frame."""
        if len(self._frame_watermarks) == 0:
            return
        var mark = self._frame_watermarks.pop()
        var n = len(self.slots)
        for i in range(mark, n):
            if self.slots[i].alive:
                self.slots[i].alive = False
                self._live_count -= 1

    # -- Slot allocation --

    def alloc_slot(
        mut self,
        val: ComptimeValue,
        mut fuel: FuelCounter,
        byte_size: UInt64 = UInt64(8),
        align: UInt64 = UInt64(8),
        is_const: Bool = False,
    ) -> Optional[SlotId]:
        """Allocate a scalar or value slot charged against `fuel.max_bytes`."""
        self._clear_error()
        var charge = _SLOT_METADATA_BYTES
        if UInt64.max - charge >= byte_size:
            charge += byte_size
        else:
            charge = UInt64.max
        if not self._charge_bytes(charge, fuel):
            return None
        var id = SlotId(UInt32(len(self.slots)))
        self.slots.append(
            ComptimeSlot(
                value=val,
                byte_size=byte_size,
                align=align,
                frame_depth=UInt32(len(self._frame_watermarks)),
                alive=True,
                is_const=is_const,
            )
        )
        self._live_count += 1
        return Optional(id)

    def alloc_aggregate(
        mut self,
        val: ComptimeValue,
        field_names: List[String],
        field_vals: List[ComptimeValue],
        mut fuel: FuelCounter,
        byte_size: UInt64 = UInt64(0),
        align: UInt64 = UInt64(8),
        is_const: Bool = False,
    ) -> Optional[SlotId]:
        """Allocate an aggregate slot with individually addressable child field slots."""
        var n_fields = len(field_vals)
        var effective_size = byte_size
        if effective_size == UInt64(0):
            effective_size = UInt64(n_fields * 8)
        var parent_opt = self.alloc_slot(
            val, fuel, byte_size=effective_size, align=align, is_const=is_const
        )
        if not parent_opt:
            return None
        var parent_id = parent_opt.unsafe_value()
        var child_ids = List[SlotId](capacity=n_fields)
        var child_names = List[String](capacity=n_fields)
        for i in range(n_fields):
            var child_opt = self.alloc_slot(
                field_vals[i],
                fuel,
                byte_size=UInt64(8),
                align=align,
                is_const=is_const,
            )
            if not child_opt:
                return None
            child_ids.append(child_opt.unsafe_value())
            if i < len(field_names):
                child_names.append(field_names[i])
            else:
                child_names.append(String(i))
        self.slots[Int(parent_id.raw)].field_slots = child_ids^
        self.slots[Int(parent_id.raw)].field_names = child_names^
        return Optional(parent_id)

    def alloc_bytes(
        mut self,
        byte_size: UInt64,
        mut fuel: FuelCounter,
        align: UInt64 = UInt64(8),
        is_const: Bool = False,
    ) -> Optional[SlotId]:
        """Allocate a zero-initialized raw byte buffer slot for layout/bitcast ops."""
        var slot_opt = self.alloc_slot(
            ComptimeValue.unit(),
            fuel,
            byte_size=byte_size,
            align=align,
            is_const=is_const,
        )
        if not slot_opt:
            return None
        var id = slot_opt.unsafe_value()
        var buf = List[UInt8](capacity=Int(byte_size))
        for _ in range(Int(byte_size)):
            buf.append(UInt8(0))
        self.slots[Int(id.raw)].raw_bytes = buf^
        return Optional(id)

    def free_slot(mut self, id: SlotId) -> Bool:
        if not id.is_valid():
            self._set_error(String("cannot free null or invalid slot"))
            return False
        var idx = Int(id.raw)
        if idx < 0 or idx >= len(self.slots):
            self._set_error(String("slot address out of bounds"))
            return False
        if not self.slots[idx].alive:
            self._set_error(String("accessing memory that was freed"))
            return False
        self.slots[idx].alive = False
        self._live_count -= 1
        return True

    # -- Validated reads and writes --

    def _validate_slot_read(self, id: SlotId) -> Int:
        if not id.is_valid():
            return -1
        var idx = Int(id.raw)
        if idx < 0 or idx >= len(self.slots):
            return -1
        if not self.slots[idx].alive:
            return -1
        return idx

    def is_alive(self, id: SlotId) -> Bool:
        return self._validate_slot_read(id) >= 0

    def read_slot(self, id: SlotId) -> Optional[ComptimeValue]:
        var idx = self._validate_slot_read(id)
        if idx < 0:
            return None
        return Optional(self.slots[idx].value)

    def write_slot(mut self, id: SlotId, val: ComptimeValue) -> Bool:
        if not id.is_valid():
            self._set_error(String("null address"))
            return False
        var idx = Int(id.raw)
        if idx < 0 or idx >= len(self.slots):
            self._set_error(String("address is out-of-bounds"))
            return False
        if not self.slots[idx].alive:
            self._set_error(String("accessing memory that was freed"))
            return False
        if self.slots[idx].is_const:
            self._set_error(String("cannot write to constant memory slot"))
            return False
        self._clear_error()
        self.slots[idx].value = val
        return True

    def make_ref(self, id: SlotId, offset: UInt64 = UInt64(0)) -> ComptimeValue:
        return ComptimeValue.ref_val(id.raw, offset)

    def read_ref(self, ref_val: ComptimeValue) -> Optional[ComptimeValue]:
        if ref_val.kind != ComptimeValueKind.REF:
            return None
        var id = SlotId(ref_val.as_slot_raw())
        var idx = self._validate_slot_read(id)
        if idx < 0:
            return None
        var off = Int(ref_val.as_offset())
        if off > 0 and off <= len(self.slots[idx].field_slots):
            var child_id = self.slots[idx].field_slots[off - 1]
            return self.read_slot(child_id)
        return Optional(self.slots[idx].value)

    def write_ref(
        mut self, ref_val: ComptimeValue, val: ComptimeValue
    ) -> Bool:
        if ref_val.kind != ComptimeValueKind.REF:
            self._set_error(String("not a pointer/reference constant"))
            return False
        var id = SlotId(ref_val.as_slot_raw())
        var idx = self._validate_slot_read(id)
        if idx < 0:
            self._set_error(String("invalid or freed reference target"))
            return False
        var off = Int(ref_val.as_offset())
        if off > 0 and off <= len(self.slots[idx].field_slots):
            var child_id = self.slots[idx].field_slots[off - 1]
            return self.write_slot(child_id, val)
        return self.write_slot(id, val)

    # -- Aggregate field slots --

    def field_slot(self, id: SlotId, field_idx: Int) -> Optional[SlotId]:
        var idx = self._validate_slot_read(id)
        if idx < 0:
            return None
        if field_idx < 0 or field_idx >= len(self.slots[idx].field_slots):
            return None
        return Optional(self.slots[idx].field_slots[field_idx])

    def field_slot_by_name(
        self, id: SlotId, name: String
    ) -> Optional[SlotId]:
        var idx = self._validate_slot_read(id)
        if idx < 0:
            return None
        var n = len(self.slots[idx].field_names)
        for i in range(n):
            if (
                self.slots[idx].field_names[i] == name
                and i < len(self.slots[idx].field_slots)
            ):
                return Optional(self.slots[idx].field_slots[i])
        return None

    def read_field(
        self, id: SlotId, field_idx: Int
    ) -> Optional[ComptimeValue]:
        var fs = self.field_slot(id, field_idx)
        if not fs:
            return None
        return self.read_slot(fs.unsafe_value())

    def write_field(
        mut self, id: SlotId, field_idx: Int, val: ComptimeValue
    ) -> Bool:
        var fs = self.field_slot(id, field_idx)
        if not fs:
            self._set_error(String("aggregate field slot out of bounds"))
            return False
        return self.write_slot(fs.unsafe_value(), val)

    # -- Raw byte-buffer access --

    def read_bytes(
        self, id: SlotId, offset: UInt64, length: UInt64
    ) -> Optional[List[UInt8]]:
        var idx = self._validate_slot_read(id)
        if idx < 0:
            return None
        var buf_len = UInt64(len(self.slots[idx].raw_bytes))
        if offset > buf_len or length > (buf_len - offset):
            return None
        var out = List[UInt8](capacity=Int(length))
        var start = Int(offset)
        for i in range(Int(length)):
            out.append(self.slots[idx].raw_bytes[start + i])
        return Optional(out^)

    def write_bytes(
        mut self, id: SlotId, offset: UInt64, data: Span[UInt8, _]
    ) -> Bool:
        if not id.is_valid():
            self._set_error(String("null address"))
            return False
        var idx = Int(id.raw)
        if idx < 0 or idx >= len(self.slots) or not self.slots[idx].alive:
            self._set_error(String("invalid or freed slot for byte write"))
            return False
        if self.slots[idx].is_const:
            self._set_error(String("cannot write to constant memory slot"))
            return False
        var buf_len = UInt64(len(self.slots[idx].raw_bytes))
        var n = UInt64(len(data))
        if offset > buf_len or n > (buf_len - offset):
            self._set_error(String("memory write access is out-of-bounds"))
            return False
        self._clear_error()
        var start = Int(offset)
        for i in range(len(data)):
            self.slots[idx].raw_bytes[start + i] = data[i]
        return True
