"""Compile-time value representation and canonical value store for `mo_v4.interp`.

Values are compact 24-byte POD handles (`ComptimeValue`) referencing an arena
(`ComptimeValueStore`) for variable-size aggregates (`STRING`, `TUPLE`,
`STRUCT`, `ARRAY`). Canonical content hashing encodes structural content
rather than store-local arena indices so `eval_apply` memoization keys match
identically across independent interpreter runs and files.

# upstream: Mojo/lib/Interpreter/InterpreterState.cpp
# upstream: Mojo/lib/Interpreter/ParametricInterpreterState.cpp
# upstream: Mojo/docs/compiler/overviews/Interpreter.md
"""

from std.collections import Dict, List, Optional
from std.hash import Hashable, Hasher
from std.memory.unsafe import bitcast
from std.sys import size_of

from mo_v4.base import (
    DeclId,
    DiagId,
    FNV1A_64_OFFSET_BASIS,
    INVALID_RAW_ID,
    IndeterminateReason,
    TypeId,
    fnv1a_64,
    fnv1a_64_u32,
    fnv1a_64_u64,
    hash128,
    mix64,
)
from mo_v4.core_ir import OriginRef, ParamExprId


comptime _MAX_VALUE_RECURSION_DEPTH: Int = 64


@fieldwise_init
struct ComptimeValueKind(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Discriminant for compile-time interpreter values."""

    var code: UInt8

    comptime UNIT = Self(0)
    comptime BOOL = Self(1)
    comptime INT = Self(2)
    comptime UINT = Self(3)
    comptime FLOAT = Self(4)
    comptime DTYPE = Self(5)
    comptime STRING = Self(6)
    comptime TUPLE = Self(7)
    comptime STRUCT = Self(8)
    comptime ARRAY = Self(9)
    comptime TYPE = Self(10)
    comptime ORIGIN = Self(11)
    comptime REF = Self(12)
    comptime SYMBOLIC = Self(13)
    comptime INDETERMINATE = Self(14)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "unit"
        if c == 1:
            return "bool"
        if c == 2:
            return "int"
        if c == 3:
            return "uint"
        if c == 4:
            return "float"
        if c == 5:
            return "dtype"
        if c == 6:
            return "string"
        if c == 7:
            return "tuple"
        if c == 8:
            return "struct"
        if c == 9:
            return "array"
        if c == 10:
            return "type"
        if c == 11:
            return "origin"
        if c == 12:
            return "ref"
        if c == 13:
            return "symbolic"
        if c == 14:
            return "indeterminate"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@always_inline
def _f64_to_u64_bits(v: Float64) -> UInt64:
    return bitcast[DType.uint64](v)


@always_inline
def _u64_bits_to_f64(bits: UInt64) -> Float64:
    return bitcast[DType.float64](bits)


@always_inline
def _canonical_float_bits(bits: UInt64) -> UInt64:
    # Collapse non-canonical NaN payloads while keeping -0.0 distinct from +0.0.
    var exp_mask = UInt64(0x7FF0_0000_0000_0000)
    var frac_mask = UInt64(0x000F_FFFF_FFFF_FFFF)
    if (bits & exp_mask) == exp_mask and (bits & frac_mask) != UInt64(0):
        return UInt64(0x7FF8_0000_0000_0000)
    return bits


@always_inline
def _append_u8(mut out: List[UInt8], v: UInt8):
    out.append(v)


@always_inline
def _append_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & UInt16(0xFF)))
    out.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


@always_inline
def _append_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _append_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(i * 8)) & UInt64(0xFF)))


@fieldwise_init
struct ComptimeValue(
    Defaultable, Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Compact 24-byte POD compile-time value handle.

    Scalars (`UNIT`, `BOOL`, `INT`, `UINT`, `FLOAT`, `DTYPE`, `TYPE`, `ORIGIN`,
    `REF`, `SYMBOLIC`, `INDETERMINATE`) live inline with zero heap allocation.
    Aggregates (`STRING`, `TUPLE`, `STRUCT`, `ARRAY`) reference entries inside
    a `ComptimeValueStore` via `aux`.
    """

    var kind: ComptimeValueKind
    var bitwidth: UInt16
    var reason: UInt8
    var aux: UInt32
    var extra: UInt32
    var bits: UInt64

    def __init__(out self):
        self.kind = ComptimeValueKind.UNIT
        self.bitwidth = UInt16(0)
        self.reason = IndeterminateReason.NONE.code
        self.aux = INVALID_RAW_ID
        self.extra = INVALID_RAW_ID
        self.bits = UInt64(0)

    # -- Constructors --

    @staticmethod
    @always_inline
    def unit() -> Self:
        return Self()

    @staticmethod
    @always_inline
    def bool_val(v: Bool) -> Self:
        return Self(
            kind=ComptimeValueKind.BOOL,
            bitwidth=UInt16(1),
            reason=UInt8(0),
            aux=INVALID_RAW_ID,
            extra=INVALID_RAW_ID,
            bits=UInt64(1 if v else 0),
        )

    @staticmethod
    @always_inline
    def int_val(v: Int64, bitwidth: UInt16 = UInt16(64)) -> Self:
        return Self(
            kind=ComptimeValueKind.INT,
            bitwidth=bitwidth,
            reason=UInt8(0),
            aux=INVALID_RAW_ID,
            extra=INVALID_RAW_ID,
            bits=UInt64(v),
        )

    @staticmethod
    @always_inline
    def uint_val(v: UInt64, bitwidth: UInt16 = UInt16(64)) -> Self:
        return Self(
            kind=ComptimeValueKind.UINT,
            bitwidth=bitwidth,
            reason=UInt8(0),
            aux=INVALID_RAW_ID,
            extra=INVALID_RAW_ID,
            bits=v,
        )

    @staticmethod
    @always_inline
    def float_val(v: Float64, bitwidth: UInt16 = UInt16(64)) -> Self:
        return Self(
            kind=ComptimeValueKind.FLOAT,
            bitwidth=bitwidth,
            reason=UInt8(0),
            aux=INVALID_RAW_ID,
            extra=INVALID_RAW_ID,
            bits=_f64_to_u64_bits(v),
        )

    @staticmethod
    @always_inline
    def float_bits(bits: UInt64, bitwidth: UInt16 = UInt16(64)) -> Self:
        return Self(
            kind=ComptimeValueKind.FLOAT,
            bitwidth=bitwidth,
            reason=UInt8(0),
            aux=INVALID_RAW_ID,
            extra=INVALID_RAW_ID,
            bits=bits,
        )

    @staticmethod
    @always_inline
    def dtype_val(code: UInt64, name_idx: UInt32 = INVALID_RAW_ID) -> Self:
        return Self(
            kind=ComptimeValueKind.DTYPE,
            bitwidth=UInt16(8),
            reason=UInt8(0),
            aux=name_idx,
            extra=INVALID_RAW_ID,
            bits=code,
        )

    @staticmethod
    @always_inline
    def string_ref(idx: UInt32) -> Self:
        return Self(
            kind=ComptimeValueKind.STRING,
            bitwidth=UInt16(0),
            reason=UInt8(0),
            aux=idx,
            extra=INVALID_RAW_ID,
            bits=UInt64(0),
        )

    @staticmethod
    @always_inline
    def tuple_ref(idx: UInt32) -> Self:
        return Self(
            kind=ComptimeValueKind.TUPLE,
            bitwidth=UInt16(0),
            reason=UInt8(0),
            aux=idx,
            extra=INVALID_RAW_ID,
            bits=UInt64(0),
        )

    @staticmethod
    @always_inline
    def struct_ref(idx: UInt32, type_id: UInt32 = INVALID_RAW_ID) -> Self:
        return Self(
            kind=ComptimeValueKind.STRUCT,
            bitwidth=UInt16(0),
            reason=UInt8(0),
            aux=idx,
            extra=type_id,
            bits=UInt64(0),
        )

    @staticmethod
    @always_inline
    def array_ref(idx: UInt32, elem_type: UInt32 = INVALID_RAW_ID) -> Self:
        return Self(
            kind=ComptimeValueKind.ARRAY,
            bitwidth=UInt16(0),
            reason=UInt8(0),
            aux=idx,
            extra=elem_type,
            bits=UInt64(0),
        )

    @staticmethod
    @always_inline
    def type_val(
        type_id: TypeId, decl_id: DeclId = DeclId.INVALID
    ) -> Self:
        return Self(
            kind=ComptimeValueKind.TYPE,
            bitwidth=UInt16(0),
            reason=UInt8(0),
            aux=type_id.raw,
            extra=decl_id.raw,
            bits=UInt64(0),
        )

    @staticmethod
    @always_inline
    def origin_val(origin: OriginRef) -> Self:
        return Self(
            kind=ComptimeValueKind.ORIGIN,
            bitwidth=UInt16(0),
            reason=UInt8(0),
            aux=origin.raw,
            extra=INVALID_RAW_ID,
            bits=UInt64(0),
        )

    @staticmethod
    @always_inline
    def ref_val(slot_raw: UInt32, offset: UInt64 = UInt64(0)) -> Self:
        return Self(
            kind=ComptimeValueKind.REF,
            bitwidth=UInt16(64),
            reason=UInt8(0),
            aux=slot_raw,
            extra=INVALID_RAW_ID,
            bits=offset,
        )

    @staticmethod
    @always_inline
    def symbolic_val(expr_id: ParamExprId) -> Self:
        return Self(
            kind=ComptimeValueKind.SYMBOLIC,
            bitwidth=UInt16(0),
            reason=UInt8(0),
            aux=expr_id.raw,
            extra=INVALID_RAW_ID,
            bits=UInt64(0),
        )

    @staticmethod
    @always_inline
    def indeterminate(
        reason: IndeterminateReason, diag_id: DiagId = DiagId.INVALID
    ) -> Self:
        return Self(
            kind=ComptimeValueKind.INDETERMINATE,
            bitwidth=UInt16(0),
            reason=reason.code,
            aux=diag_id.raw,
            extra=INVALID_RAW_ID,
            bits=UInt64(0),
        )

    # -- Predicates --

    @always_inline
    def is_unit(self) -> Bool:
        return self.kind == ComptimeValueKind.UNIT

    @always_inline
    def is_bool(self) -> Bool:
        return self.kind == ComptimeValueKind.BOOL

    @always_inline
    def is_int(self) -> Bool:
        return self.kind == ComptimeValueKind.INT

    @always_inline
    def is_uint(self) -> Bool:
        return self.kind == ComptimeValueKind.UINT

    @always_inline
    def is_float(self) -> Bool:
        return self.kind == ComptimeValueKind.FLOAT

    @always_inline
    def is_dtype(self) -> Bool:
        return self.kind == ComptimeValueKind.DTYPE

    @always_inline
    def is_ref(self) -> Bool:
        return self.kind == ComptimeValueKind.REF

    @always_inline
    def is_symbolic(self) -> Bool:
        return self.kind == ComptimeValueKind.SYMBOLIC

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.kind == ComptimeValueKind.INDETERMINATE

    @always_inline
    def is_concrete(self) -> Bool:
        return (
            self.kind != ComptimeValueKind.SYMBOLIC
            and self.kind != ComptimeValueKind.INDETERMINATE
        )

    # -- Accessors --

    @always_inline
    def as_bool(self) -> Bool:
        return self.bits != UInt64(0)

    @always_inline
    def as_int(self) -> Int64:
        return Int64(self.bits)

    @always_inline
    def as_uint(self) -> UInt64:
        return self.bits

    @always_inline
    def as_float(self) -> Float64:
        return _u64_bits_to_f64(self.bits)

    @always_inline
    def as_dtype_code(self) -> UInt64:
        return self.bits

    @always_inline
    def as_type_id(self) -> TypeId:
        return TypeId(self.aux)

    @always_inline
    def as_decl_id(self) -> DeclId:
        return DeclId(self.extra)

    @always_inline
    def as_origin(self) -> OriginRef:
        return OriginRef(self.aux)

    @always_inline
    def as_slot_raw(self) -> UInt32:
        return self.aux

    @always_inline
    def as_offset(self) -> UInt64:
        return self.bits

    @always_inline
    def as_param_expr(self) -> ParamExprId:
        return ParamExprId(self.aux)

    @always_inline
    def as_reason(self) -> IndeterminateReason:
        return IndeterminateReason(self.reason)

    @always_inline
    def as_diag_id(self) -> DiagId:
        return DiagId(self.aux)

    def write_to(self, mut writer: Some[Writer]):
        var k = self.kind
        if k == ComptimeValueKind.UNIT:
            writer.write("()")
        elif k == ComptimeValueKind.BOOL:
            writer.write("True" if self.as_bool() else "False")
        elif k == ComptimeValueKind.INT:
            writer.write(self.as_int())
        elif k == ComptimeValueKind.UINT:
            writer.write(self.as_uint(), "u")
        elif k == ComptimeValueKind.FLOAT:
            writer.write(self.as_float())
        elif k == ComptimeValueKind.DTYPE:
            writer.write("DType(", self.bits, ")")
        elif k == ComptimeValueKind.STRING:
            writer.write("str#", self.aux)
        elif k == ComptimeValueKind.TUPLE:
            writer.write("tuple#", self.aux)
        elif k == ComptimeValueKind.STRUCT:
            writer.write("struct#", self.aux)
        elif k == ComptimeValueKind.ARRAY:
            writer.write("array#", self.aux)
        elif k == ComptimeValueKind.TYPE:
            writer.write("type#", self.aux)
        elif k == ComptimeValueKind.ORIGIN:
            writer.write("origin#", self.aux)
        elif k == ComptimeValueKind.REF:
            writer.write("ref(slot=", self.aux, ", off=", self.bits, ")")
        elif k == ComptimeValueKind.SYMBOLIC:
            writer.write("sym#", self.aux)
        elif k == ComptimeValueKind.INDETERMINATE:
            writer.write("indet(", self.as_reason(), ")")
        else:
            writer.write("unknown")


struct ComptimeStructVal(Copyable, Movable):
    """Aggregate struct value stored in `ComptimeValueStore`."""

    var type_id: TypeId
    var decl_id: DeclId
    var type_name: String
    var field_names: List[String]
    var field_values: List[ComptimeValue]

    def __init__(
        out self,
        type_id: TypeId = TypeId.INVALID,
        decl_id: DeclId = DeclId.INVALID,
        type_name: String = "",
        field_names: List[String] = List[String](),
        field_values: List[ComptimeValue] = List[ComptimeValue](),
    ):
        self.type_id = type_id
        self.decl_id = decl_id
        self.type_name = type_name
        self.field_names = field_names.copy()
        self.field_values = field_values.copy()

    def field_count(self) -> Int:
        var n_names = len(self.field_names)
        var n_vals = len(self.field_values)
        return n_names if n_names < n_vals else n_vals

    def get_field_index(self, name: String) -> Int:
        var n = self.field_count()
        for i in range(n):
            if self.field_names[i] == name:
                return i
        return -1

    def get_field(self, name: String) -> Optional[ComptimeValue]:
        var idx = self.get_field_index(name)
        if idx < 0:
            return None
        return Optional(self.field_values[idx])

    def set_field(mut self, idx: Int, val: ComptimeValue) -> Bool:
        if idx < 0 or idx >= len(self.field_values):
            return False
        self.field_values[idx] = val
        return True

    def set_field_by_name(mut self, name: String, val: ComptimeValue) -> Bool:
        var idx = self.get_field_index(name)
        if idx < 0:
            return False
        self.field_values[idx] = val
        return True

    def estimated_bytes(self) -> UInt64:
        var total = UInt64(48 + self.type_name.byte_length())
        for i in range(len(self.field_names)):
            total += UInt64(24 + self.field_names[i].byte_length())
        total += UInt64(len(self.field_values) * size_of[ComptimeValue]())
        return total


struct ComptimeValueStore(Copyable, Movable):
    """Arena owning aggregate compile-time values with canonical content hashing.

    # upstream: Mojo/lib/Interpreter/InterpreterState.cpp
    """

    var strings: List[String]
    var _string_dedup: Dict[String, UInt32]
    var tuples: List[List[ComptimeValue]]
    var arrays: List[List[ComptimeValue]]
    var structs: List[ComptimeStructVal]
    var _est_bytes: UInt64

    def __init__(out self):
        self.strings = List[String]()
        self._string_dedup = Dict[String, UInt32]()
        self.tuples = List[List[ComptimeValue]]()
        self.arrays = List[List[ComptimeValue]]()
        self.structs = List[ComptimeStructVal]()
        self._est_bytes = UInt64(0)

    def clear(mut self):
        self.strings.clear()
        self._string_dedup.clear()
        self.tuples.clear()
        self.arrays.clear()
        self.structs.clear()
        self._est_bytes = UInt64(0)

    @always_inline
    def estimated_bytes(self) -> UInt64:
        return self._est_bytes

    # -- Interning --

    def _intern_str_idx(mut self, s: String) -> UInt32:
        if case .some(existing) = self._string_dedup.find(s):
            return existing
        var idx = UInt32(len(self.strings))
        self.strings.append(s)
        self._string_dedup[s] = idx
        self._est_bytes += UInt64(24 + s.byte_length())
        return idx

    def intern_string(mut self, s: String) -> ComptimeValue:
        return ComptimeValue.string_ref(self._intern_str_idx(s))

    def get_string(self, v: ComptimeValue) -> String:
        if v.kind != ComptimeValueKind.STRING or v.aux == INVALID_RAW_ID:
            return String("")
        var idx = Int(v.aux)
        if idx < 0 or idx >= len(self.strings):
            return String("")
        return self.strings[idx]

    def intern_dtype(
        mut self, code: UInt64, name: String = ""
    ) -> ComptimeValue:
        var name_idx = INVALID_RAW_ID
        if name.byte_length() > 0:
            name_idx = self._intern_str_idx(name)
        return ComptimeValue.dtype_val(code, name_idx)

    def get_dtype_name(self, v: ComptimeValue) -> String:
        if v.kind != ComptimeValueKind.DTYPE or v.aux == INVALID_RAW_ID:
            return String("")
        var idx = Int(v.aux)
        if idx < 0 or idx >= len(self.strings):
            return String("")
        return self.strings[idx]

    def intern_tuple(
        mut self, elems: List[ComptimeValue]
    ) -> ComptimeValue:
        var idx = UInt32(len(self.tuples))
        self.tuples.append(elems.copy())
        self._est_bytes += UInt64(
            24 + len(elems) * size_of[ComptimeValue]()
        )
        return ComptimeValue.tuple_ref(idx)

    def get_tuple(self, v: ComptimeValue) -> List[ComptimeValue]:
        if v.kind != ComptimeValueKind.TUPLE or v.aux == INVALID_RAW_ID:
            return List[ComptimeValue]()
        var idx = Int(v.aux)
        if idx < 0 or idx >= len(self.tuples):
            return List[ComptimeValue]()
        return self.tuples[idx].copy()

    def intern_array(
        mut self,
        elems: List[ComptimeValue],
        elem_type: TypeId = TypeId.INVALID,
    ) -> ComptimeValue:
        var idx = UInt32(len(self.arrays))
        self.arrays.append(elems.copy())
        self._est_bytes += UInt64(
            24 + len(elems) * size_of[ComptimeValue]()
        )
        return ComptimeValue.array_ref(idx, elem_type.raw)

    def get_array(self, v: ComptimeValue) -> List[ComptimeValue]:
        if v.kind != ComptimeValueKind.ARRAY or v.aux == INVALID_RAW_ID:
            return List[ComptimeValue]()
        var idx = Int(v.aux)
        if idx < 0 or idx >= len(self.arrays):
            return List[ComptimeValue]()
        return self.arrays[idx].copy()

    def intern_struct(mut self, val: ComptimeStructVal) -> ComptimeValue:
        var idx = UInt32(len(self.structs))
        var tid = val.type_id.raw
        self._est_bytes += val.estimated_bytes()
        self.structs.append(val.copy())
        return ComptimeValue.struct_ref(idx, tid)

    def get_struct(self, v: ComptimeValue) -> ComptimeStructVal:
        if v.kind != ComptimeValueKind.STRUCT or v.aux == INVALID_RAW_ID:
            return ComptimeStructVal()
        var idx = Int(v.aux)
        if idx < 0 or idx >= len(self.structs):
            return ComptimeStructVal()
        return self.structs[idx].copy()

    def set_struct_field(
        mut self, v: ComptimeValue, field_idx: Int, new_val: ComptimeValue
    ) -> Bool:
        if v.kind != ComptimeValueKind.STRUCT or v.aux == INVALID_RAW_ID:
            return False
        var idx = Int(v.aux)
        if idx < 0 or idx >= len(self.structs):
            return False
        return self.structs[idx].set_field(field_idx, new_val)

    # -- Cross-store cloning --

    def clone_value_from(
        mut self,
        other: ComptimeValueStore,
        v: ComptimeValue,
        depth: Int = 0,
    ) -> ComptimeValue:
        """Deep-clone `v` from `other` into `self` so returned values are self-contained."""
        if depth > _MAX_VALUE_RECURSION_DEPTH:
            return ComptimeValue.indeterminate(
                IndeterminateReason.FUEL_EXHAUSTED
            )
        var k = v.kind
        if k == ComptimeValueKind.STRING:
            return self.intern_string(other.get_string(v))
        if k == ComptimeValueKind.DTYPE:
            var dname = other.get_dtype_name(v)
            return self.intern_dtype(v.bits, dname)
        if k == ComptimeValueKind.TUPLE:
            var src = other.get_tuple(v)
            var dst = List[ComptimeValue](capacity=len(src))
            for i in range(len(src)):
                dst.append(self.clone_value_from(other, src[i], depth + 1))
            return self.intern_tuple(dst)
        if k == ComptimeValueKind.ARRAY:
            var src = other.get_array(v)
            var dst = List[ComptimeValue](capacity=len(src))
            for i in range(len(src)):
                dst.append(self.clone_value_from(other, src[i], depth + 1))
            return self.intern_array(dst, TypeId(v.extra))
        if k == ComptimeValueKind.STRUCT:
            var st = other.get_struct(v)
            var dst_vals = List[ComptimeValue](capacity=len(st.field_values))
            for i in range(len(st.field_values)):
                dst_vals.append(
                    self.clone_value_from(other, st.field_values[i], depth + 1)
                )
            var cloned = ComptimeStructVal(
                type_id=st.type_id,
                decl_id=st.decl_id,
                type_name=st.type_name,
                field_names=st.field_names,
                field_values=dst_vals,
            )
            return self.intern_struct(cloned)
        return v

    # -- Canonical structural encoding & hashing for `apply` memoization --

    def write_canonical_bytes(
        self, v: ComptimeValue, mut out: List[UInt8], depth: Int = 0
    ):
        """Append store-independent canonical byte encoding of `v` to `out`."""
        _append_u8(out, v.kind.code)
        if depth > _MAX_VALUE_RECURSION_DEPTH:
            _append_u8(out, UInt8(0xFF))
            return
        var k = v.kind
        if k == ComptimeValueKind.UNIT:
            return
        if k == ComptimeValueKind.BOOL:
            _append_u8(out, UInt8(1 if v.as_bool() else 0))
            return
        if k == ComptimeValueKind.INT or k == ComptimeValueKind.UINT:
            _append_u16_le(out, v.bitwidth)
            _append_u64_le(out, v.bits)
            return
        if k == ComptimeValueKind.FLOAT:
            _append_u16_le(out, v.bitwidth)
            _append_u64_le(out, _canonical_float_bits(v.bits))
            return
        if k == ComptimeValueKind.DTYPE:
            _append_u64_le(out, v.bits)
            return
        if k == ComptimeValueKind.STRING:
            var s = self.get_string(v)
            var sb = s.as_bytes()
            _append_u32_le(out, UInt32(len(sb)))
            for i in range(len(sb)):
                out.append(sb[i])
            return
        if k == ComptimeValueKind.TUPLE:
            var elems = self.get_tuple(v)
            _append_u32_le(out, UInt32(len(elems)))
            for i in range(len(elems)):
                self.write_canonical_bytes(elems[i], out, depth + 1)
            return
        if k == ComptimeValueKind.ARRAY:
            _append_u32_le(out, v.extra)
            var elems = self.get_array(v)
            _append_u32_le(out, UInt32(len(elems)))
            for i in range(len(elems)):
                self.write_canonical_bytes(elems[i], out, depth + 1)
            return
        if k == ComptimeValueKind.STRUCT:
            var st = self.get_struct(v)
            _append_u32_le(out, st.type_id.raw)
            _append_u32_le(out, st.decl_id.raw)
            var tnb = st.type_name.as_bytes()
            _append_u32_le(out, UInt32(len(tnb)))
            for i in range(len(tnb)):
                out.append(tnb[i])
            var fc = st.field_count()
            _append_u32_le(out, UInt32(fc))
            for i in range(fc):
                var fnb = st.field_names[i].as_bytes()
                _append_u32_le(out, UInt32(len(fnb)))
                for j in range(len(fnb)):
                    out.append(fnb[j])
                self.write_canonical_bytes(st.field_values[i], out, depth + 1)
            return
        if k == ComptimeValueKind.TYPE:
            _append_u32_le(out, v.aux)
            _append_u32_le(out, v.extra)
            return
        if k == ComptimeValueKind.ORIGIN:
            _append_u32_le(out, v.aux)
            return
        if k == ComptimeValueKind.REF:
            _append_u32_le(out, v.aux)
            _append_u64_le(out, v.bits)
            return
        if k == ComptimeValueKind.SYMBOLIC:
            _append_u32_le(out, v.aux)
            return
        if k == ComptimeValueKind.INDETERMINATE:
            _append_u8(out, v.reason)
            _append_u32_le(out, v.aux)
            return

    def hash_value(self, v: ComptimeValue) -> UInt64:
        """Compute a store-independent 64-bit canonical hash of `v`."""
        var buf = List[UInt8]()
        self.write_canonical_bytes(v, buf)
        return mix64(fnv1a_64(buf))

    def hash_values(self, vals: Span[ComptimeValue, _]) -> UInt64:
        """Compute a store-independent 64-bit canonical hash of a param tuple."""
        var buf = List[UInt8]()
        _append_u32_le(buf, UInt32(len(vals)))
        for i in range(len(vals)):
            self.write_canonical_bytes(vals[i], buf)
        return mix64(fnv1a_64(buf))

    def hash_values_128(
        self, vals: Span[ComptimeValue, _]
    ) -> Tuple[UInt64, UInt64]:
        """Compute a store-independent 128-bit canonical digest for `QueryDb`."""
        var buf = List[UInt8]()
        _append_u32_le(buf, UInt32(len(vals)))
        for i in range(len(vals)):
            self.write_canonical_bytes(vals[i], buf)
        return hash128(buf)

    def values_equal(
        self, a: ComptimeValue, b: ComptimeValue, depth: Int = 0
    ) -> Bool:
        """Deep structural equality independent of store-local arena indices."""
        if a.kind != b.kind:
            return False
        if depth > _MAX_VALUE_RECURSION_DEPTH:
            return False
        var k = a.kind
        if k == ComptimeValueKind.UNIT:
            return True
        if k == ComptimeValueKind.BOOL:
            return a.as_bool() == b.as_bool()
        if k == ComptimeValueKind.INT or k == ComptimeValueKind.UINT:
            return a.bitwidth == b.bitwidth and a.bits == b.bits
        if k == ComptimeValueKind.FLOAT:
            return a.bitwidth == b.bitwidth and (
                _canonical_float_bits(a.bits) == _canonical_float_bits(b.bits)
            )
        if k == ComptimeValueKind.DTYPE:
            return a.bits == b.bits
        if k == ComptimeValueKind.STRING:
            return self.get_string(a) == self.get_string(b)
        if k == ComptimeValueKind.TUPLE:
            var ea = self.get_tuple(a)
            var eb = self.get_tuple(b)
            if len(ea) != len(eb):
                return False
            for i in range(len(ea)):
                if not self.values_equal(ea[i], eb[i], depth + 1):
                    return False
            return True
        if k == ComptimeValueKind.ARRAY:
            if a.extra != b.extra:
                return False
            var ea = self.get_array(a)
            var eb = self.get_array(b)
            if len(ea) != len(eb):
                return False
            for i in range(len(ea)):
                if not self.values_equal(ea[i], eb[i], depth + 1):
                    return False
            return True
        if k == ComptimeValueKind.STRUCT:
            var sa = self.get_struct(a)
            var sb = self.get_struct(b)
            if (
                sa.type_id != sb.type_id
                or sa.decl_id != sb.decl_id
                or sa.type_name != sb.type_name
            ):
                return False
            var fc = sa.field_count()
            if fc != sb.field_count():
                return False
            for i in range(fc):
                if sa.field_names[i] != sb.field_names[i]:
                    return False
                if not self.values_equal(
                    sa.field_values[i], sb.field_values[i], depth + 1
                ):
                    return False
            return True
        if k == ComptimeValueKind.TYPE:
            return a.aux == b.aux and a.extra == b.extra
        if k == ComptimeValueKind.ORIGIN:
            return a.aux == b.aux
        if k == ComptimeValueKind.REF:
            return a.aux == b.aux and a.bits == b.bits
        if k == ComptimeValueKind.SYMBOLIC:
            return a.aux == b.aux
        if k == ComptimeValueKind.INDETERMINATE:
            return a.reason == b.reason and a.aux == b.aux
        return False

    def format_value(self, v: ComptimeValue, depth: Int = 0) -> String:
        """Render `v` as a deterministic human-readable string."""
        if depth > 16:
            return String("...")
        var k = v.kind
        if k == ComptimeValueKind.STRING:
            return String('"', self.get_string(v), '"')
        if k == ComptimeValueKind.DTYPE:
            var dn = self.get_dtype_name(v)
            if dn.byte_length() > 0:
                return dn
            return String("DType(", v.bits, ")")
        if k == ComptimeValueKind.TUPLE:
            var elems = self.get_tuple(v)
            var out = String("(")
            for i in range(len(elems)):
                if i > 0:
                    out.write(", ")
                out.write(self.format_value(elems[i], depth + 1))
            if len(elems) == 1:
                out.write(",")
            out.write(")")
            return out^
        if k == ComptimeValueKind.ARRAY:
            var elems = self.get_array(v)
            var out = String("[")
            for i in range(len(elems)):
                if i > 0:
                    out.write(", ")
                out.write(self.format_value(elems[i], depth + 1))
            out.write("]")
            return out^
        if k == ComptimeValueKind.STRUCT:
            var st = self.get_struct(v)
            var out = String(
                st.type_name if st.type_name.byte_length() > 0 else "struct"
            )
            out.write("{")
            var fc = st.field_count()
            for i in range(fc):
                if i > 0:
                    out.write(", ")
                out.write(
                    st.field_names[i],
                    "=",
                    self.format_value(st.field_values[i], depth + 1),
                )
            out.write("}")
            return out^
        return String(v)

    # -- Canonical binary decoding for `QueryDb` payload storage --

    def serialize_value(self, v: ComptimeValue) -> List[UInt8]:
        """Serialize `v` (and referenced aggregates) into canonical bytes."""
        var out = List[UInt8]()
        self.write_canonical_bytes(v, out)
        return out^

    def deserialize_value(
        mut self, data: Span[UInt8, _]
    ) -> Optional[ComptimeValue]:
        """Decode canonical bytes produced by `serialize_value` into `self`."""
        var cursor = 0
        var res = self.read_canonical_value(data, cursor)
        if not res or cursor != len(data):
            return None
        return res

    def read_canonical_value(
        mut self,
        data: Span[UInt8, _],
        mut cursor: Int,
        depth: Int = 0,
    ) -> Optional[ComptimeValue]:
        """Decode one canonical value starting at `cursor`, advancing `cursor`."""
        if depth > _MAX_VALUE_RECURSION_DEPTH or cursor < 0 or cursor >= len(data):
            return None
        var kind = ComptimeValueKind(data[cursor])
        cursor += 1
        if kind == ComptimeValueKind.UNIT:
            return Optional(ComptimeValue.unit())
        if kind == ComptimeValueKind.BOOL:
            if cursor >= len(data):
                return None
            var b = data[cursor] != UInt8(0)
            cursor += 1
            return Optional(ComptimeValue.bool_val(b))
        if kind == ComptimeValueKind.INT or kind == ComptimeValueKind.UINT:
            var bw_opt = _read_u16_le(data, cursor)
            var bits_opt = _read_u64_le(data, cursor)
            if not bw_opt or not bits_opt:
                return None
            var bw = bw_opt.unsafe_value()
            var bits = bits_opt.unsafe_value()
            if kind == ComptimeValueKind.INT:
                return Optional(ComptimeValue.int_val(Int64(bits), bw))
            return Optional(ComptimeValue.uint_val(bits, bw))
        if kind == ComptimeValueKind.FLOAT:
            var bw_opt = _read_u16_le(data, cursor)
            var bits_opt = _read_u64_le(data, cursor)
            if not bw_opt or not bits_opt:
                return None
            return Optional(
                ComptimeValue.float_bits(
                    bits_opt.unsafe_value(), bw_opt.unsafe_value()
                )
            )
        if kind == ComptimeValueKind.DTYPE:
            var code_opt = _read_u64_le(data, cursor)
            if not code_opt:
                return None
            return Optional(ComptimeValue.dtype_val(code_opt.unsafe_value()))
        if kind == ComptimeValueKind.STRING:
            var s_opt = _read_canonical_str(data, cursor)
            if not s_opt:
                return None
            return Optional(self.intern_string(s_opt.unsafe_value()))
        if kind == ComptimeValueKind.TUPLE:
            var n_opt = _read_u32_le(data, cursor)
            if not n_opt:
                return None
            var n = Int(n_opt.unsafe_value())
            var elems = List[ComptimeValue](capacity=n)
            for _ in range(n):
                var e_opt = self.read_canonical_value(data, cursor, depth + 1)
                if not e_opt:
                    return None
                elems.append(e_opt.unsafe_value())
            return Optional(self.intern_tuple(elems))
        if kind == ComptimeValueKind.ARRAY:
            var elem_ty_opt = _read_u32_le(data, cursor)
            var n_opt = _read_u32_le(data, cursor)
            if not elem_ty_opt or not n_opt:
                return None
            var n = Int(n_opt.unsafe_value())
            var elems = List[ComptimeValue](capacity=n)
            for _ in range(n):
                var e_opt = self.read_canonical_value(data, cursor, depth + 1)
                if not e_opt:
                    return None
                elems.append(e_opt.unsafe_value())
            return Optional(
                self.intern_array(elems, TypeId(elem_ty_opt.unsafe_value()))
            )
        if kind == ComptimeValueKind.STRUCT:
            var tid_opt = _read_u32_le(data, cursor)
            var did_opt = _read_u32_le(data, cursor)
            var tname_opt = _read_canonical_str(data, cursor)
            var fc_opt = _read_u32_le(data, cursor)
            if not tid_opt or not did_opt or not tname_opt or not fc_opt:
                return None
            var fc = Int(fc_opt.unsafe_value())
            var fnames = List[String](capacity=fc)
            var fvals = List[ComptimeValue](capacity=fc)
            for _ in range(fc):
                var fn_opt = _read_canonical_str(data, cursor)
                if not fn_opt:
                    return None
                var fv_opt = self.read_canonical_value(data, cursor, depth + 1)
                if not fv_opt:
                    return None
                fnames.append(fn_opt.unsafe_value())
                fvals.append(fv_opt.unsafe_value())
            var st = ComptimeStructVal(
                type_id=TypeId(tid_opt.unsafe_value()),
                decl_id=DeclId(did_opt.unsafe_value()),
                type_name=tname_opt.unsafe_value(),
                field_names=fnames,
                field_values=fvals,
            )
            return Optional(self.intern_struct(st))
        if kind == ComptimeValueKind.TYPE:
            var tid_opt = _read_u32_le(data, cursor)
            var did_opt = _read_u32_le(data, cursor)
            if not tid_opt or not did_opt:
                return None
            return Optional(
                ComptimeValue.type_val(
                    TypeId(tid_opt.unsafe_value()),
                    DeclId(did_opt.unsafe_value()),
                )
            )
        if kind == ComptimeValueKind.ORIGIN:
            var o_opt = _read_u32_le(data, cursor)
            if not o_opt:
                return None
            return Optional(
                ComptimeValue.origin_val(OriginRef(o_opt.unsafe_value()))
            )
        if kind == ComptimeValueKind.REF:
            var slot_opt = _read_u32_le(data, cursor)
            var off_opt = _read_u64_le(data, cursor)
            if not slot_opt or not off_opt:
                return None
            return Optional(
                ComptimeValue.ref_val(
                    slot_opt.unsafe_value(), off_opt.unsafe_value()
                )
            )
        if kind == ComptimeValueKind.SYMBOLIC:
            var eid_opt = _read_u32_le(data, cursor)
            if not eid_opt:
                return None
            return Optional(
                ComptimeValue.symbolic_val(ParamExprId(eid_opt.unsafe_value()))
            )
        if kind == ComptimeValueKind.INDETERMINATE:
            if cursor >= len(data):
                return None
            var reason_code = data[cursor]
            cursor += 1
            var diag_opt = _read_u32_le(data, cursor)
            if not diag_opt:
                return None
            return Optional(
                ComptimeValue.indeterminate(
                    IndeterminateReason(reason_code),
                    DiagId(diag_opt.unsafe_value()),
                )
            )
        return None


@always_inline
def _read_u16_le(data: Span[UInt8, _], mut cursor: Int) -> Optional[UInt16]:
    if cursor + 2 > len(data):
        return None
    var v = UInt16(data[cursor]) | (UInt16(data[cursor + 1]) << UInt16(8))
    cursor += 2
    return Optional(v)


@always_inline
def _read_u32_le(data: Span[UInt8, _], mut cursor: Int) -> Optional[UInt32]:
    if cursor + 4 > len(data):
        return None
    var v = (
        UInt32(data[cursor])
        | (UInt32(data[cursor + 1]) << UInt32(8))
        | (UInt32(data[cursor + 2]) << UInt32(16))
        | (UInt32(data[cursor + 3]) << UInt32(24))
    )
    cursor += 4
    return Optional(v)


@always_inline
def _read_u64_le(data: Span[UInt8, _], mut cursor: Int) -> Optional[UInt64]:
    if cursor + 8 > len(data):
        return None
    var v: UInt64 = 0
    for i in range(8):
        v |= UInt64(data[cursor + i]) << UInt64(i * 8)
    cursor += 8
    return Optional(v)


def _read_canonical_str(
    data: Span[UInt8, _], mut cursor: Int
) -> Optional[String]:
    var n_opt = _read_u32_le(data, cursor)
    if not n_opt:
        return None
    var n = Int(n_opt.unsafe_value())
    if n < 0 or cursor + n > len(data):
        return None
    if n == 0:
        return Optional(String(""))
    var buf = List[UInt8](capacity=n)
    for i in range(n):
        buf.append(data[cursor + i])
    cursor += n
    return Optional(String(from_utf8_lossy=buf))
