"""MLIR 24.0.0git bytecode reader, PrefixVarInt/APInt primitives, and O(1) lazy region framing."""

from std.collections import Dict, ImmSpan, List, Optional
from .mpkg import MAX_MLIR_BUFFER_BYTES, reload_mpkg_mlir_buffer


enum MojocOpKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Compact 1-byte classification of indexed `.mojoc` MLIR operations."""

    case unknown
    case builtin_module
    case lit_package
    case lit_file_module
    case lit_struct_decl
    case lit_struct_field
    case lit_enum_case
    case lit_trait_decl
    case lit_extension_decl
    case lit_fn
    case lit_alias_decl
    case lit_var_decl
    case lit_import
    case lit_unresolved_import
    case lit_unresolved_wildcard_import
    case kgen_conformance
    case kgen_witness


def classify_mojoc_op_kind(
    dialect: StringSpan[_], op_name: StringSpan[_]
) -> MojocOpKind:
    """Classify a `(dialect, op_name)` pair into a 1-byte `MojocOpKind`."""
    if dialect == "lit":
        if op_name == "fn":
            return MojocOpKind.lit_fn
        if op_name == "struct.decl":
            return MojocOpKind.lit_struct_decl
        if op_name == "struct.field":
            return MojocOpKind.lit_struct_field
        if op_name == "alias.decl":
            return MojocOpKind.lit_alias_decl
        if op_name == "trait.decl":
            return MojocOpKind.lit_trait_decl
        if op_name == "extension.decl":
            return MojocOpKind.lit_extension_decl
        if op_name == "file_module":
            return MojocOpKind.lit_file_module
        if op_name == "package":
            return MojocOpKind.lit_package
        if op_name == "import":
            return MojocOpKind.lit_import
        if op_name == "unresolved_import":
            return MojocOpKind.lit_unresolved_import
        if op_name == "unresolved_wildcard_import":
            return MojocOpKind.lit_unresolved_wildcard_import
        if op_name == "enum.case":
            return MojocOpKind.lit_enum_case
        if op_name == "var.decl":
            return MojocOpKind.lit_var_decl
        return MojocOpKind.unknown
    if dialect == "kgen":
        if op_name == "conformance":
            return MojocOpKind.kgen_conformance
        if op_name == "witness":
            return MojocOpKind.kgen_witness
        return MojocOpKind.unknown
    if dialect == "builtin":
        if op_name == "module":
            return MojocOpKind.builtin_module
    return MojocOpKind.unknown


def op_name_str(kind: MojocOpKind) -> String:
    """Return canonical `<dialect>.<op>` string for diagnostics and tests."""
    if kind == MojocOpKind.builtin_module:
        return String("builtin.module")
    if kind == MojocOpKind.lit_package:
        return String("lit.package")
    if kind == MojocOpKind.lit_file_module:
        return String("lit.file_module")
    if kind == MojocOpKind.lit_struct_decl:
        return String("lit.struct.decl")
    if kind == MojocOpKind.lit_struct_field:
        return String("lit.struct.field")
    if kind == MojocOpKind.lit_enum_case:
        return String("lit.enum.case")
    if kind == MojocOpKind.lit_trait_decl:
        return String("lit.trait.decl")
    if kind == MojocOpKind.lit_extension_decl:
        return String("lit.extension.decl")
    if kind == MojocOpKind.lit_fn:
        return String("lit.fn")
    if kind == MojocOpKind.lit_alias_decl:
        return String("lit.alias.decl")
    if kind == MojocOpKind.lit_var_decl:
        return String("lit.var.decl")
    if kind == MojocOpKind.lit_import:
        return String("lit.import")
    if kind == MojocOpKind.lit_unresolved_import:
        return String("lit.unresolved_import")
    if kind == MojocOpKind.lit_unresolved_wildcard_import:
        return String("lit.unresolved_wildcard_import")
    if kind == MojocOpKind.kgen_conformance:
        return String("kgen.conformance")
    if kind == MojocOpKind.kgen_witness:
        return String("kgen.witness")
    return String("<unknown>")


comptime SEC_STRING: UInt8 = 0
comptime SEC_DIALECT: UInt8 = 1
comptime SEC_ATTR_TYPE: UInt8 = 2
comptime SEC_ATTR_TYPE_OFFSET: UInt8 = 3
comptime SEC_IR: UInt8 = 4
comptime SEC_RESOURCE: UInt8 = 5
comptime SEC_RESOURCE_OFFSET: UInt8 = 6
comptime SEC_DIALECT_VERSIONS: UInt8 = 7
comptime SEC_PROPERTIES: UInt8 = 8
comptime ALIGN_PAD_BYTE: UInt8 = 0xCB

comptime OP_HAS_ATTRS: UInt8 = 0x01
comptime OP_HAS_RESULTS: UInt8 = 0x02
comptime OP_HAS_OPERANDS: UInt8 = 0x04
comptime OP_HAS_SUCCESSORS: UInt8 = 0x08
comptime OP_HAS_INLINE_REGIONS: UInt8 = 0x10
comptime OP_HAS_USE_LIST_ORDERS: UInt8 = 0x20
comptime OP_HAS_PROPERTIES: UInt8 = 0x40


struct ByteSpanCursor[origin: ImmOrigin](Copyable, Movable):
    """Zero-copy bounded cursor over an immutable byte span."""

    var data: ImmSpan[UInt8, Self.origin]
    var pos: Int
    var end: Int

    def __init__(out self, data: ImmSpan[UInt8, Self.origin]):
        self.data = data
        self.pos = 0
        self.end = len(data)

    def __init__(
        out self,
        data: ImmSpan[UInt8, Self.origin],
        start: Int,
        end: Int,
    ) raises:
        if start < 0 or end < start or end > len(data):
            raise Error("MLIR bytecode: invalid cursor bounds")
        self.data = data
        self.pos = start
        self.end = end

    def remaining(self) -> Int:
        return self.end - self.pos

    def sub_cursor(
        self, start: Int, length: Int
    ) raises -> ByteSpanCursor[Self.origin]:
        if (
            length < 0
            or start < 0
            or start > len(self.data)
            or length > len(self.data) - start
        ):
            raise Error("MLIR bytecode: sub_cursor out of bounds")
        return ByteSpanCursor(self.data, start, start + length)

    def skip(mut self, n: Int) raises:
        if n < 0 or n > self.end - self.pos:
            raise Error("MLIR bytecode: skip past end of buffer")
        self.pos += n

    def read_u8(mut self) raises -> UInt8:
        if self.pos >= self.end:
            raise Error("MLIR bytecode: read past end of buffer")
        var b = self.data[self.pos]
        self.pos += 1
        return b

    def read_bool(mut self) raises -> Bool:
        return self.read_u8() != 0

    def read_u16_le(mut self) raises -> UInt16:
        if self.end - self.pos < 2:
            raise Error("MLIR bytecode: read past end of u16")
        var v = UInt16(self.data[self.pos]) | (
            UInt16(self.data[self.pos + 1]) << 8
        )
        self.pos += 2
        return v

    def read_u32_le(mut self) raises -> UInt32:
        if self.end - self.pos < 4:
            raise Error("MLIR bytecode: read past end of u32")
        var v = UInt32(0)
        for i in range(4):
            v |= UInt32(self.data[self.pos + i]) << UInt32(i * 8)
        self.pos += 4
        return v

    def read_u64_le(mut self) raises -> UInt64:
        if self.end - self.pos < 8:
            raise Error("MLIR bytecode: read past end of u64")
        var v = UInt64(0)
        for i in range(8):
            v |= UInt64(self.data[self.pos + i]) << UInt64(i * 8)
        self.pos += 8
        return v

    def read_varint(mut self) raises -> UInt64:
        var b0 = self.read_u8()
        if (b0 & 1) != 0:
            return UInt64(b0 >> 1)
        if b0 == 0:
            return self.read_u64_le()
        var tz = 0
        var tmp = b0
        while (tmp & 1) == 0:
            tz += 1
            tmp >>= 1
        if tz > self.end - self.pos:
            raise Error("MLIR bytecode: truncated PrefixVarInt")
        var res = UInt64(b0 >> UInt8(tz + 1))
        var shift = UInt64(7 - tz)
        for _ in range(tz):
            res |= UInt64(self.data[self.pos]) << shift
            self.pos += 1
            shift += 8
        return res

    def read_signed_varint(mut self) raises -> Int64:
        var u = self.read_varint()
        var half = Int64(u >> 1)
        if (u & 1) != 0:
            return -half - 1
        return half

    def read_varint_with_flag(mut self) raises -> Tuple[UInt64, Bool]:
        var u = self.read_varint()
        return (u >> 1, (u & 1) != 0)

    def read_apint_words(mut self, bit_width: UInt32) raises -> List[UInt64]:
        var words = List[UInt64]()
        if bit_width == 0:
            return words^
        if bit_width <= 8:
            var v = UInt64(self.read_u8())
            if bit_width < 8:
                v &= (UInt64(1) << UInt64(bit_width)) - 1
            words.append(v)
            return words^
        if bit_width <= 64:
            var v = UInt64(self.read_signed_varint())
            if bit_width < 64:
                v &= (UInt64(1) << UInt64(bit_width)) - 1
            words.append(v)
            return words^
        var total_words = (Int(bit_width) + 63) // 64
        var active_words_u = self.read_varint()
        if active_words_u > UInt64(total_words):
            raise Error("MLIR bytecode: APInt active_words exceeds total_words")
        var active_words = Int(active_words_u)
        for _ in range(active_words):
            words.append(UInt64(self.read_signed_varint()))
        while len(words) < total_words:
            words.append(0)
        return words^

    def read_apint_u64(mut self, bit_width: UInt32) raises -> UInt64:
        if bit_width == 0:
            return 0
        if bit_width <= 8:
            var v = UInt64(self.read_u8())
            if bit_width < 8:
                v &= (UInt64(1) << UInt64(bit_width)) - 1
            return v
        if bit_width <= 64:
            var v = UInt64(self.read_signed_varint())
            if bit_width < 64:
                v &= (UInt64(1) << UInt64(bit_width)) - 1
            return v
        var words = self.read_apint_words(bit_width)
        return words[0] if len(words) > 0 else UInt64(0)

    def read_apfloat_words(mut self, bit_width: UInt32) raises -> List[UInt64]:
        return self.read_apint_words(bit_width)

    def read_apfloat_u64(mut self, bit_width: UInt32) raises -> UInt64:
        return self.read_apint_u64(bit_width)

    def read_cstr(mut self) raises -> String:
        var start = self.pos
        while self.pos < self.end and self.data[self.pos] != 0:
            self.pos += 1
        if self.pos >= self.end:
            raise Error("MLIR bytecode: unterminated string")
        var s = String(from_utf8=self.data[start : self.pos])
        self.pos += 1
        return s^

    def read_bytes_span(
        mut self, count: Int
    ) raises -> ImmSpan[UInt8, Self.origin]:
        if count < 0 or count > self.end - self.pos:
            raise Error("MLIR bytecode: read_bytes_span past end of buffer")
        var slice = self.data[self.pos : self.pos + count]
        self.pos += count
        return slice

    def read_blob(mut self) raises -> ImmSpan[UInt8, Self.origin]:
        var sz_u = self.read_varint()
        if sz_u > UInt64(self.end - self.pos):
            raise Error("MLIR bytecode: read_blob past end of buffer")
        return self.read_bytes_span(Int(sz_u))

    def skip_use_list_order(mut self) raises:
        var _is_index_pair = self.read_u8()
        var count_u = self.read_varint()
        if count_u > UInt64(self.remaining()):
            raise Error("MLIR bytecode: invalid use_list_order count")
        var count = Int(count_u)
        for _ in range(count):
            _ = self.read_varint()


@fieldwise_init
struct BytecodeHandleCodec(TrivialRegisterPassable):
    """Packs (op_header_offset: UInt32, region_offset: UInt32) with bit 63 sentinel.
    """

    comptime SENTINEL_BIT: UInt64 = UInt64(1) << 63

    @staticmethod
    def encode(
        archive_idx: UInt16, op_header_offset: UInt32, region_offset: UInt32
    ) -> UInt64:
        _ = archive_idx
        return (
            Self.SENTINEL_BIT
            | (UInt64(region_offset & 0x7FFF_FFFF) << 32)
            | UInt64(op_header_offset)
        )

    @staticmethod
    def op_offset(handle: UInt64) -> Int:
        return Int(handle & 0xFFFF_FFFF)

    @staticmethod
    def region_offset(handle: UInt64) -> Int:
        return Int((handle >> 32) & 0x7FFF_FFFF)


@fieldwise_init
struct AttrTypeEntryMeta(Equatable, Hashable, TrivialRegisterPassable):
    var dialect_idx: UInt16
    var offset: UInt32
    var size: UInt32
    var has_custom_encoding: Bool


@fieldwise_init
struct OpNameMeta(Copyable, Movable):
    var dialect_idx: UInt16
    var name: String
    var was_registered: Bool
    var kind: MojocOpKind


@fieldwise_init
struct ResourceEntryMeta(Copyable, Movable):
    var group_or_dialect_idx: Int
    var is_external: Bool
    var key: String
    var offset: UInt64
    var kind: UInt8


@fieldwise_init
struct ParsedSectionHeader(Equatable, TrivialRegisterPassable):
    var section_id: UInt8
    var payload_start: Int
    var payload_len: Int


@fieldwise_init
struct ParsedOpHeader(Copyable, Movable):
    var op_header_offset: Int
    var op_name_idx: Int
    var mask: UInt8
    var loc_attr_idx: Int
    var discardable_attrs_idx: Int
    var prop_idx: Int
    var is_registered_prop: Bool
    var results: List[Int]
    var operands: List[Int]
    var successors: List[Int]
    var num_regions: Int
    var is_isolated_from_above: Bool
    var region_section_offset: Int
    var region_payload_start: Int
    var region_payload_len: Int


@fieldwise_init
struct ParsedBlockArg(Equatable, TrivialRegisterPassable):
    var type_idx: Int
    var has_loc: Bool
    var loc_attr_idx: Int


@fieldwise_init
struct ParsedBlockHeader(Copyable, Movable):
    var num_ops: Int
    var args: List[ParsedBlockArg]


@fieldwise_init
struct ParsedRegionHeader(Equatable, TrivialRegisterPassable):
    var num_blocks: Int
    var num_values: Int


def _strip_byte_range(
    var buf: List[UInt8], start: Int, length: Int
) raises -> List[UInt8]:
    """Drop `[start, start + length)` from `buf` in a single compacting pass."""
    if length <= 0:
        return buf^
    if start < 0 or start > len(buf) or length > len(buf) - start:
        raise Error("MLIR bytecode: resource strip range out of bounds")
    var end = start + length
    var new_len = len(buf) - length
    var out = List[UInt8](capacity=new_len)
    for i in range(start):
        out.append(buf[i])
    for i in range(end, len(buf)):
        out.append(buf[i])
    return out^


struct MLIRBytecodeFile(Movable):
    """Random-access MLIR 24.0.0git bytecode container with evictable raw buffer.
    """

    var _raw: Optional[List[UInt8]]
    var _raw_len: Int
    var archive_path: String
    var _expected_uncompressed_size: UInt64
    var _dropped_resource_start: Int
    var _dropped_resource_len: Int
    var dropped_resource_bytes: Int
    var bytecode_version: UInt64
    var producer: String
    var string_spans: List[SliceSpanIdx]
    var dialects: List[String]
    var dialect_versions: Dict[Int, SliceSpanIdx]
    var dialect_version_bytes: Dict[Int, List[UInt8]]
    var ops: List[OpNameMeta]
    var attr_meta: List[AttrTypeEntryMeta]
    var type_meta: List[AttrTypeEntryMeta]
    var attr_type_base: Int
    var attr_type_len: Int
    var prop_slices: List[Tuple[Int, Int]]
    var resource_base: Int
    var resource_len: Int
    var resources: List[ResourceEntryMeta]
    var ir_start: Int
    var ir_len: Int

    def __init__(
        out self,
        var mlir_bytes: List[UInt8],
        var archive_path: String = "",
        expected_uncompressed_size: UInt64 = 0,
    ) raises:
        if UInt64(len(mlir_bytes)) > MAX_MLIR_BUFFER_BYTES:
            raise Error("MLIR bytecode buffer exceeds 2 GiB limit")
        var init_len = len(mlir_bytes)
        self._raw = mlir_bytes^
        self._raw_len = init_len
        self.archive_path = archive_path^
        self._expected_uncompressed_size = expected_uncompressed_size
        self._dropped_resource_start = 0
        self._dropped_resource_len = 0
        self.dropped_resource_bytes = 0
        self.bytecode_version = 0
        self.producer = ""
        self.string_spans = List[SliceSpanIdx]()
        self.dialects = List[String]()
        self.dialect_versions = Dict[Int, SliceSpanIdx]()
        self.dialect_version_bytes = Dict[Int, List[UInt8]]()
        self.ops = List[OpNameMeta]()
        self.attr_meta = List[AttrTypeEntryMeta]()
        self.type_meta = List[AttrTypeEntryMeta]()
        self.attr_type_base = 0
        self.attr_type_len = 0
        self.prop_slices = List[Tuple[Int, Int]]()
        self.resource_base = 0
        self.resource_len = 0
        self.resources = List[ResourceEntryMeta]()
        self.ir_start = 0
        self.ir_len = 0
        self._index_sections()

    def raw_len(self) -> Int __accesses(imm self._raw_len):
        return self._raw_len

    def is_evicted(self) -> Bool __accesses(imm self._raw):
        return self._raw is None

    def evict_raw_buffer(mut self):
        """Evict raw MLIR bytecode bytes if backed by an on-disk `.mojoc` file.

        Purely in-memory buffers (`archive_path == ""`) are never evicted.
        """
        if self.archive_path.byte_length() == 0:
            return
        self._raw = None

    def ensure_raw_loaded(mut self) raises:
        """Re-decompress the backing `.mojoc` file on cold demand if evicted."""
        if self._raw is not None:
            return
        if self.archive_path.byte_length() == 0:
            raise Error(
                "MLIR bytecode: raw buffer is evicted without backing"
                " archive_path"
            )
        var reloaded = reload_mpkg_mlir_buffer(
            self.archive_path, self._expected_uncompressed_size
        )
        if self._dropped_resource_len > 0:
            reloaded = _strip_byte_range(
                reloaded^,
                self._dropped_resource_start,
                self._dropped_resource_len,
            )
        if len(reloaded) != self._raw_len:
            raise Error(
                t"MLIR bytecode: reloaded buffer length {len(reloaded)} !="
                t" indexed length {self._raw_len}"
            )
        self._raw = reloaded^

    def _raw_span(
        ref self,
    ) raises -> ImmSpan[
        UInt8,
        List[UInt8]._InteriorOrigin[
            Optional[List[UInt8]]._InteriorOrigin[origin_of(self._raw)]
        ],
    ]:
        if self._raw is None:
            raise Error(
                "MLIR bytecode: raw buffer is evicted; call"
                " ensure_raw_loaded() before reading"
            )
        return ImmSpan(self._raw.value())

    def full_cursor(
        ref self,
    ) raises -> ByteSpanCursor[
        List[UInt8]._InteriorOrigin[
            Optional[List[UInt8]]._InteriorOrigin[origin_of(self._raw)]
        ]
    ]:
        return ByteSpanCursor(self._raw_span())

    def cursor_at(
        ref self, start: Int, end: Int
    ) raises -> ByteSpanCursor[
        List[UInt8]._InteriorOrigin[
            Optional[List[UInt8]]._InteriorOrigin[origin_of(self._raw)]
        ]
    ]:
        return ByteSpanCursor(self._raw_span(), start, end)

    def root_ir_cursor(
        ref self,
    ) raises -> ByteSpanCursor[
        List[UInt8]._InteriorOrigin[
            Optional[List[UInt8]]._InteriorOrigin[origin_of(self._raw)]
        ]
    ]:
        return ByteSpanCursor(
            self._raw_span(), self.ir_start, self.ir_start + self.ir_len
        )

    def attr_cursor(
        ref self, idx: Int
    ) raises -> ByteSpanCursor[
        List[UInt8]._InteriorOrigin[
            Optional[List[UInt8]]._InteriorOrigin[origin_of(self._raw)]
        ]
    ]:
        if idx < 0 or idx >= len(self.attr_meta):
            raise Error(t"MLIR bytecode: attr_idx {idx} out of bounds")
        var m = self.attr_meta[idx]
        var start = self.attr_type_base + Int(m.offset)
        var end = start + Int(m.size)
        return ByteSpanCursor(self._raw_span(), start, end)

    def type_cursor(
        ref self, idx: Int
    ) raises -> ByteSpanCursor[
        List[UInt8]._InteriorOrigin[
            Optional[List[UInt8]]._InteriorOrigin[origin_of(self._raw)]
        ]
    ]:
        if idx < 0 or idx >= len(self.type_meta):
            raise Error(t"MLIR bytecode: type_idx {idx} out of bounds")
        var m = self.type_meta[idx]
        var start = self.attr_type_base + Int(m.offset)
        var end = start + Int(m.size)
        return ByteSpanCursor(self._raw_span(), start, end)

    def prop_cursor(
        ref self, idx: Int
    ) raises -> ByteSpanCursor[
        List[UInt8]._InteriorOrigin[
            Optional[List[UInt8]]._InteriorOrigin[origin_of(self._raw)]
        ]
    ]:
        if idx < 0 or idx >= len(self.prop_slices):
            raise Error(t"MLIR bytecode: prop_idx {idx} out of bounds")
        var sl = self.prop_slices[idx]
        return ByteSpanCursor(self._raw_span(), sl[0], sl[0] + sl[1])

    def num_strings(self) -> Int __accesses(imm self.string_spans):
        return len(self.string_spans)

    def get_string(self, idx: Int) raises -> String:
        if idx < 0 or idx >= len(self.string_spans):
            raise Error(t"MLIR bytecode: string idx {idx} out of bounds")
        var sp = self.string_spans[idx]
        var raw = self._raw_span()
        if sp.start < 0 or sp.length < 0 or sp.start + sp.length > len(raw):
            raise Error("MLIR bytecode: string span out of bounds")
        return String(from_utf8=raw[sp.start : sp.start + sp.length])

    def op_kind(
        self, op_hdr: ParsedOpHeader
    ) -> MojocOpKind __accesses(imm self.ops):
        if op_hdr.op_name_idx < 0 or op_hdr.op_name_idx >= len(self.ops):
            return MojocOpKind.unknown
        return self.ops[op_hdr.op_name_idx].kind

    def num_attrs(self) -> Int __accesses(imm self.attr_meta):
        return len(self.attr_meta)

    def num_types(self) -> Int __accesses(imm self.type_meta):
        return len(self.type_meta)

    def num_props(self) -> Int __accesses(imm self.prop_slices):
        return len(self.prop_slices)

    @staticmethod
    def read_section_header(
        mut cursor: ByteSpanCursor[_],
    ) raises -> ParsedSectionHeader:
        var id_and_align = cursor.read_u8()
        var sec_id = id_and_align & 0x7F
        var has_align = (id_and_align & 0x80) != 0
        var sec_len_u = cursor.read_varint()
        if sec_len_u > UInt64(cursor.end - cursor.pos):
            raise Error("MLIR bytecode: section payload exceeds buffer bounds")
        var sec_len = Int(sec_len_u)
        if has_align:
            var align_u = cursor.read_varint()
            if (
                align_u == 0
                or align_u > UInt64(1 << 24)
                or (align_u & (align_u - 1)) != 0
            ):
                raise Error(
                    "MLIR bytecode: section alignment is not power of 2"
                )
            var align = Int(align_u)
            while (cursor.pos % align) != 0:
                if cursor.read_u8() != ALIGN_PAD_BYTE:
                    raise Error("MLIR bytecode: invalid alignment padding byte")
        var payload_start = cursor.pos
        if sec_len < 0 or sec_len > cursor.end - payload_start:
            raise Error("MLIR bytecode: section payload exceeds buffer bounds")
        return ParsedSectionHeader(sec_id, payload_start, sec_len)

    def _index_sections(mut self) raises:
        var sections = Dict[UInt8, Tuple[Int, Int]]()
        var c = self.full_cursor()
        if (
            c.read_u8() != UInt8(ord("M"))
            or c.read_u8() != UInt8(ord("L"))
            or c.read_u8() != 0xEF
            or c.read_u8() != UInt8(ord("R"))
        ):
            raise Error("invalid MLIR bytecode magic")
        self.bytecode_version = c.read_varint()
        if self.bytecode_version != 6:
            raise Error(
                t"unsupported MLIR bytecode version: {self.bytecode_version}"
            )
        self.producer = c.read_cstr()
        if self.producer.byte_length() == 0:
            raise Error("MLIR bytecode: empty producer string")

        while c.remaining() > 0:
            var sec = Self.read_section_header(c)
            sections[sec.section_id] = (sec.payload_start, sec.payload_len)
            c.pos = sec.payload_start + sec.payload_len
        _ = c^

        # 1. Section 0 (kString): reverse-ordered string lengths -> resident spans (zero String allocs)
        if case .some(sec) = sections.find(SEC_STRING):
            var str_start: Int
            var str_len: Int
            str_start, str_len = sec
            if str_len > 0:
                var sc = self.cursor_at(str_start, str_start + str_len)
                var num_strings_u = sc.read_varint()
                if num_strings_u > UInt64(sc.remaining()):
                    raise Error(
                        "MLIR bytecode: kString num_strings exceeds section"
                        " size"
                    )
                var num_strings = Int(num_strings_u)
                var rev_lens = List[Int](capacity=num_strings)
                for _ in range(num_strings):
                    var slen_u = sc.read_varint()
                    if slen_u == 0 or slen_u > UInt64(sc.end - sc.pos):
                        raise Error("MLIR bytecode: invalid kString entry")
                    rev_lens.append(Int(slen_u))
                self.string_spans = List[SliceSpanIdx](capacity=num_strings)
                for i in range(num_strings):
                    var slen = rev_lens[num_strings - 1 - i]
                    if slen < 1 or slen > sc.end - sc.pos:
                        raise Error("MLIR bytecode: invalid kString entry")
                    if sc.data[sc.pos + slen - 1] != 0:
                        raise Error("MLIR bytecode: kString missing NUL byte")
                    self.string_spans.append(SliceSpanIdx(sc.pos, slen - 1))
                    sc.pos += slen
                if sc.remaining() != 0:
                    raise Error("MLIR bytecode: trailing bytes in kString")
                _ = sc^

        # 2. Section 1 (kDialect) + inline Section 7 (kDialectVersions)
        if case .some(sec) = sections.find(SEC_DIALECT):
            var d_start: Int
            var d_len: Int
            d_start, d_len = sec
            if d_len > 0:
                var dc = self.cursor_at(d_start, d_start + d_len)
                var num_dialects_u = dc.read_varint()
                if num_dialects_u > UInt64(dc.remaining()):
                    raise Error(
                        "MLIR bytecode: kDialect num_dialects exceeds section"
                        " size"
                    )
                var num_dialects = Int(num_dialects_u)
                var dialect_str_indices = List[Int](capacity=num_dialects)
                var ver_spans = List[Tuple[Int, SliceSpanIdx]]()
                for d_i in range(num_dialects):
                    var str_idx: UInt64
                    var has_ver: Bool
                    str_idx, has_ver = dc.read_varint_with_flag()
                    if str_idx >= UInt64(len(self.string_spans)):
                        raise Error(
                            "MLIR bytecode: dialect string out of range"
                        )
                    dialect_str_indices.append(Int(str_idx))
                    if has_ver:
                        var vsec = Self.read_section_header(dc)
                        if vsec.section_id != SEC_DIALECT_VERSIONS:
                            raise Error(
                                "MLIR bytecode: expected kDialectVersions"
                            )
                        ver_spans.append(
                            (
                                d_i,
                                SliceSpanIdx(
                                    vsec.payload_start, vsec.payload_len
                                ),
                            )
                        )
                        dc.pos = vsec.payload_start + vsec.payload_len
                var num_ops_u = dc.read_varint()
                if num_ops_u > UInt64(dc.remaining()):
                    raise Error(
                        "MLIR bytecode: kDialect num_ops exceeds section size"
                    )
                var num_ops = Int(num_ops_u)
                var raw_ops = List[Tuple[UInt16, Int, Bool]](capacity=num_ops)
                var ops_read = 0
                while ops_read < num_ops:
                    var d_idx_u = dc.read_varint()
                    if d_idx_u >= UInt64(num_dialects):
                        raise Error(
                            "MLIR bytecode: kDialect op dialect_idx out of"
                            " range"
                        )
                    var d_idx = UInt16(d_idx_u)
                    var cnt_u = dc.read_varint()
                    if cnt_u == 0 or cnt_u > UInt64(num_ops - ops_read):
                        raise Error(
                            "mlir_bytecode: invalid zero or negative op count"
                            " in kDialect section"
                        )
                    var cnt = Int(cnt_u)
                    for _ in range(cnt):
                        var name_idx: UInt64
                        var reg: Bool
                        name_idx, reg = dc.read_varint_with_flag()
                        if name_idx >= UInt64(len(self.string_spans)):
                            raise Error(
                                "MLIR bytecode: op name string out of range"
                            )
                        raw_ops.append((d_idx, Int(name_idx), reg))
                    ops_read += cnt
                if dc.remaining() != 0:
                    raise Error("MLIR bytecode: trailing bytes in kDialect")
                _ = dc^

                for di in range(len(dialect_str_indices)):
                    self.dialects.append(
                        self.get_string(dialect_str_indices[di])
                    )
                for vi in range(len(ver_spans)):
                    var d_i = ver_spans[vi][0]
                    var vsp = ver_spans[vi][1]
                    self.dialect_versions[d_i] = vsp
                    var vbytes = List[UInt8](capacity=vsp.length)
                    var raw_view = self._raw_span()
                    for bi in range(vsp.length):
                        vbytes.append(raw_view[vsp.start + bi])
                    _ = raw_view
                    self.dialect_version_bytes[d_i] = vbytes^
                for oi in range(len(raw_ops)):
                    var d_idx = raw_ops[oi][0]
                    var name_idx = raw_ops[oi][1]
                    var reg = raw_ops[oi][2]
                    var op_name = self.get_string(name_idx)
                    var op_kind = classify_mojoc_op_kind(
                        self.dialects[Int(d_idx)], op_name
                    )
                    self.ops.append(OpNameMeta(d_idx, op_name^, reg, op_kind))

        # 3. Section 2 (kAttrType) and Section 3 (kAttrTypeOffset)
        if case .some(sec) = sections.find(SEC_ATTR_TYPE):
            self.attr_type_base = sec[0]
            self.attr_type_len = sec[1]

        if case .some(sec) = sections.find(SEC_ATTR_TYPE_OFFSET):
            var ato_start: Int
            var ato_len: Int
            ato_start, ato_len = sec
            if ato_len > 0:
                var ac = self.cursor_at(ato_start, ato_start + ato_len)
                var num_attrs_u = ac.read_varint()
                var num_types_u = ac.read_varint()
                if num_attrs_u > UInt64(ac.remaining()) or num_types_u > UInt64(
                    ac.remaining()
                ):
                    raise Error(
                        "MLIR bytecode: kAttrTypeOffset count exceeds section"
                        " size"
                    )
                var num_attrs = Int(num_attrs_u)
                var num_types = Int(num_types_u)
                var cum = UInt64(0)
                var max_at_len = UInt64(self.attr_type_len)
                var a_read = 0
                var new_attr_meta = List[AttrTypeEntryMeta](capacity=num_attrs)
                while a_read < num_attrs:
                    var d_idx_u = ac.read_varint()
                    if d_idx_u >= UInt64(len(self.dialects)):
                        raise Error(
                            "MLIR bytecode: kAttrTypeOffset attr dialect_idx"
                            " out of range"
                        )
                    var d_idx = UInt16(d_idx_u)
                    var cnt_u = ac.read_varint()
                    if cnt_u == 0 or cnt_u > UInt64(num_attrs - a_read):
                        raise Error(
                            "mlir_bytecode: invalid zero or negative attr"
                            " count in kAttrTypeOffset section"
                        )
                    var cnt = Int(cnt_u)
                    for _ in range(cnt):
                        var sz: UInt64
                        var custom: Bool
                        sz, custom = ac.read_varint_with_flag()
                        if sz > max_at_len or cum > max_at_len - sz:
                            raise Error(
                                "MLIR bytecode: kAttrTypeOffset exceeds"
                                " kAttrType size"
                            )
                        new_attr_meta.append(
                            AttrTypeEntryMeta(
                                d_idx, UInt32(cum), UInt32(sz), custom
                            )
                        )
                        cum += sz
                    a_read += cnt
                var t_read = 0
                var new_type_meta = List[AttrTypeEntryMeta](capacity=num_types)
                while t_read < num_types:
                    var d_idx_u = ac.read_varint()
                    if d_idx_u >= UInt64(len(self.dialects)):
                        raise Error(
                            "MLIR bytecode: kAttrTypeOffset type dialect_idx"
                            " out of range"
                        )
                    var d_idx = UInt16(d_idx_u)
                    var cnt_u = ac.read_varint()
                    if cnt_u == 0 or cnt_u > UInt64(num_types - t_read):
                        raise Error(
                            "mlir_bytecode: invalid zero or negative type"
                            " count in kAttrTypeOffset section"
                        )
                    var cnt = Int(cnt_u)
                    for _ in range(cnt):
                        var sz: UInt64
                        var custom: Bool
                        sz, custom = ac.read_varint_with_flag()
                        if sz > max_at_len or cum > max_at_len - sz:
                            raise Error(
                                "MLIR bytecode: kAttrTypeOffset exceeds"
                                " kAttrType size"
                            )
                        new_type_meta.append(
                            AttrTypeEntryMeta(
                                d_idx, UInt32(cum), UInt32(sz), custom
                            )
                        )
                        cum += sz
                    t_read += cnt
                if cum > max_at_len:
                    raise Error(
                        "MLIR bytecode: kAttrTypeOffset exceeds kAttrType size"
                    )
                if ac.remaining() != 0:
                    raise Error(
                        "MLIR bytecode: trailing bytes in kAttrTypeOffset"
                    )
                _ = ac^
                self.attr_meta = new_attr_meta^
                self.type_meta = new_type_meta^

        # 4. Section 8 (kProperties)
        if case .some(sec) = sections.find(SEC_PROPERTIES):
            var p_start: Int
            var p_len: Int
            p_start, p_len = sec
            if p_len > 0:
                var pc = self.cursor_at(p_start, p_start + p_len)
                var num_props_u = pc.read_varint()
                if num_props_u > UInt64(pc.remaining()):
                    raise Error(
                        "MLIR bytecode: kProperties num_props exceeds section"
                        " size"
                    )
                var num_props = Int(num_props_u)
                var new_props = List[Tuple[Int, Int]](capacity=num_props)
                for _ in range(num_props):
                    var psz_u = pc.read_varint()
                    if psz_u > UInt64(pc.end - pc.pos):
                        raise Error(
                            "MLIR bytecode: kProperties slice out of bounds"
                        )
                    var psz = Int(psz_u)
                    new_props.append((pc.pos, psz))
                    pc.pos += psz
                if pc.remaining() != 0:
                    raise Error("MLIR bytecode: trailing bytes in kProperties")
                _ = pc^
                self.prop_slices = new_props^

        # 5. Section 6 (kResourceOffset) metadata (Section 5 payloads dropped below)
        if case .some(sec) = sections.find(SEC_RESOURCE_OFFSET):
            var ro_start: Int
            var ro_len: Int
            ro_start, ro_len = sec
            if ro_len > 0:
                var rc = self.cursor_at(ro_start, ro_start + ro_len)
                var num_ext_u = rc.read_varint()
                if num_ext_u > UInt64(rc.remaining()):
                    raise Error(
                        "MLIR bytecode: kResourceOffset num_ext exceeds section"
                        " size"
                    )
                var num_ext = Int(num_ext_u)
                var raw_res = List[Tuple[Int, Bool, Int, UInt64, UInt8]]()
                for ext_idx in range(num_ext):
                    var _group_key_idx = Int(rc.read_varint())
                    var num_res_u = rc.read_varint()
                    if num_res_u > UInt64(rc.remaining()):
                        raise Error(
                            "MLIR bytecode: kResourceOffset num_res exceeds"
                            " section size"
                        )
                    var num_res = Int(num_res_u)
                    for _ in range(num_res):
                        var key_idx_u = rc.read_varint()
                        var off = rc.read_varint()
                        var kind = rc.read_u8()
                        if key_idx_u >= UInt64(len(self.string_spans)):
                            raise Error(
                                "MLIR bytecode: kResourceOffset key_idx out of"
                                " bounds"
                            )
                        raw_res.append(
                            (ext_idx, True, Int(key_idx_u), off, kind)
                        )
                while rc.remaining() > 0:
                    var d_idx = Int(rc.read_varint())
                    var num_res_u = rc.read_varint()
                    if num_res_u > UInt64(rc.remaining()):
                        raise Error(
                            "MLIR bytecode: kResourceOffset num_res exceeds"
                            " section size"
                        )
                    var num_res = Int(num_res_u)
                    for _ in range(num_res):
                        var key_idx_u = rc.read_varint()
                        var off = rc.read_varint()
                        var kind = rc.read_u8()
                        if key_idx_u >= UInt64(len(self.string_spans)):
                            raise Error(
                                "MLIR bytecode: kResourceOffset key_idx out of"
                                " bounds"
                            )
                        raw_res.append(
                            (d_idx, False, Int(key_idx_u), off, kind)
                        )
                _ = rc^
                for ri in range(len(raw_res)):
                    var key_str = self.get_string(raw_res[ri][2])
                    self.resources.append(
                        ResourceEntryMeta(
                            raw_res[ri][0],
                            raw_res[ri][1],
                            key_str^,
                            raw_res[ri][3],
                            raw_res[ri][4],
                        )
                    )

        # 6. Section 4 (kIR)
        if case .some(sec) = sections.find(SEC_IR):
            self.ir_start = sec[0]
            self.ir_len = sec[1]

        # 7. Drop Section 5 (kResource) payload bytes immediately during parsing
        if case .some(sec) = sections.find(SEC_RESOURCE):
            var res_start = sec[0]
            var res_len = sec[1]
            self.resource_base = 0
            self.resource_len = 0
            if res_len > 0:
                var res_end = res_start + res_len
                var raw_opt = self._raw^
                self._raw = None
                var compacted = _strip_byte_range(
                    raw_opt.take(), res_start, res_len
                )
                self._raw_len = len(compacted)
                self._raw = compacted^
                self._dropped_resource_start = res_start
                self._dropped_resource_len = res_len
                self.dropped_resource_bytes = res_len
                if self.attr_type_base >= res_end:
                    self.attr_type_base -= res_len
                if self.ir_start >= res_end:
                    self.ir_start -= res_len
                for i in range(len(self.prop_slices)):
                    var ps = self.prop_slices[i]
                    if ps[0] >= res_end:
                        self.prop_slices[i] = (ps[0] - res_len, ps[1])
                for i in range(len(self.string_spans)):
                    if self.string_spans[i].start >= res_end:
                        self.string_spans[i].start -= res_len
                var ver_keys = List[Int]()
                for k in self.dialect_versions:
                    ver_keys.append(k)
                for ki in range(len(ver_keys)):
                    var k = ver_keys[ki]
                    if case .some(vsp) = self.dialect_versions.find(k):
                        if vsp.start >= res_end:
                            self.dialect_versions[k] = SliceSpanIdx(
                                vsp.start - res_len, vsp.length
                            )

    def read_op_header(
        self, mut cursor: ByteSpanCursor[_]
    ) raises -> ParsedOpHeader:
        var op_header_offset = cursor.pos
        var op_name_idx = Int(cursor.read_varint())
        if op_name_idx < 0 or op_name_idx >= len(self.ops):
            raise Error("MLIR bytecode: op_name_idx out of bounds")
        var mask = cursor.read_u8()
        var loc_attr_idx = Int(cursor.read_varint())

        var discardable_attrs_idx = -1
        if (mask & OP_HAS_ATTRS) != 0:
            discardable_attrs_idx = Int(cursor.read_varint())

        var prop_idx = -1
        var is_reg_prop = self.ops[op_name_idx].was_registered
        if (mask & OP_HAS_PROPERTIES) != 0:
            prop_idx = Int(cursor.read_varint())

        var results = List[Int]()
        if (mask & OP_HAS_RESULTS) != 0:
            var n_res_u = cursor.read_varint()
            if n_res_u > UInt64(cursor.remaining()):
                raise Error("MLIR bytecode: op result count out of bounds")
            var n_res = Int(n_res_u)
            for _ in range(n_res):
                results.append(Int(cursor.read_varint()))

        var operands = List[Int]()
        if (mask & OP_HAS_OPERANDS) != 0:
            var n_ops_u = cursor.read_varint()
            if n_ops_u > UInt64(cursor.remaining()):
                raise Error("MLIR bytecode: op operand count out of bounds")
            var n_ops = Int(n_ops_u)
            for _ in range(n_ops):
                operands.append(Int(cursor.read_varint()))

        var successors = List[Int]()
        if (mask & OP_HAS_SUCCESSORS) != 0:
            var n_succ_u = cursor.read_varint()
            if n_succ_u > UInt64(cursor.remaining()):
                raise Error("MLIR bytecode: op successor count out of bounds")
            var n_succ = Int(n_succ_u)
            for _ in range(n_succ):
                successors.append(Int(cursor.read_varint()))

        if (mask & OP_HAS_USE_LIST_ORDERS) != 0:
            cursor.skip_use_list_order()

        var num_regions = 0
        var is_isolated = False
        var reg_sec_off = 0
        var reg_pay_start = 0
        var reg_pay_len = 0
        if (mask & OP_HAS_INLINE_REGIONS) != 0:
            var n_reg_u: UInt64
            n_reg_u, is_isolated = cursor.read_varint_with_flag()
            if n_reg_u > UInt64(cursor.remaining()):
                raise Error("MLIR bytecode: op region count out of bounds")
            num_regions = Int(n_reg_u)
            if num_regions > 0 and is_isolated:
                reg_sec_off = cursor.pos
                var sec = Self.read_section_header(cursor)
                if sec.section_id != SEC_IR:
                    raise Error(
                        "MLIR bytecode: expected isolated Section(4: kIR)"
                    )
                reg_pay_start = sec.payload_start
                reg_pay_len = sec.payload_len
                cursor.pos = reg_pay_start

        return ParsedOpHeader(
            op_header_offset,
            op_name_idx,
            mask,
            loc_attr_idx,
            discardable_attrs_idx,
            prop_idx,
            is_reg_prop,
            results^,
            operands^,
            successors^,
            num_regions,
            is_isolated,
            reg_sec_off,
            reg_pay_start,
            reg_pay_len,
        )

    @staticmethod
    def read_region_header(
        mut cursor: ByteSpanCursor[_],
    ) raises -> ParsedRegionHeader:
        var num_blocks_u = cursor.read_varint()
        if num_blocks_u > UInt64(cursor.remaining()):
            raise Error("MLIR bytecode: region num_blocks out of bounds")
        var num_blocks = Int(num_blocks_u)
        var num_values = 0
        if num_blocks > 0:
            num_values = Int(cursor.read_varint())
        return ParsedRegionHeader(num_blocks, num_values)

    @staticmethod
    def read_block_header(
        mut cursor: ByteSpanCursor[_],
    ) raises -> ParsedBlockHeader:
        var num_ops_u: UInt64
        var has_args: Bool
        num_ops_u, has_args = cursor.read_varint_with_flag()
        if num_ops_u > UInt64(cursor.remaining()):
            raise Error("MLIR bytecode: block num_ops out of bounds")
        var args = List[ParsedBlockArg]()
        if has_args:
            var num_args_u = cursor.read_varint()
            if num_args_u > UInt64(cursor.remaining()):
                raise Error("MLIR bytecode: block num_args out of bounds")
            var num_args = Int(num_args_u)
            for _ in range(num_args):
                var type_idx_u: UInt64
                var has_loc: Bool
                type_idx_u, has_loc = cursor.read_varint_with_flag()
                var loc_idx = -1
                if has_loc:
                    loc_idx = Int(cursor.read_varint())
                args.append(ParsedBlockArg(Int(type_idx_u), has_loc, loc_idx))
            var has_use_list_order = cursor.read_u8()
            if has_use_list_order != 0:
                cursor.skip_use_list_order()
        return ParsedBlockHeader(Int(num_ops_u), args^)

    def skip_op_regions(
        self,
        mut cursor: ByteSpanCursor[_],
        op_hdr: ParsedOpHeader,
        depth: Int = 0,
    ) raises:
        if op_hdr.num_regions == 0:
            return
        if op_hdr.is_isolated_from_above:
            cursor.pos = op_hdr.region_payload_start + op_hdr.region_payload_len
            return
        if depth > 128:
            raise Error("MLIR bytecode: region nesting depth exceeded")
        for _ in range(op_hdr.num_regions):
            self._skip_region(cursor, depth + 1)

    def _skip_region(
        self, mut cursor: ByteSpanCursor[_], depth: Int = 0
    ) raises:
        if depth > 128:
            raise Error("MLIR bytecode: region nesting depth exceeded")
        var reg = Self.read_region_header(cursor)
        for _ in range(reg.num_blocks):
            var blk = Self.read_block_header(cursor)
            for _ in range(blk.num_ops):
                var child = self.read_op_header(cursor)
                self.skip_op_regions(cursor, child, depth + 1)


@fieldwise_init
struct SliceSpanIdx(Equatable, TrivialRegisterPassable):
    var start: Int
    var length: Int
