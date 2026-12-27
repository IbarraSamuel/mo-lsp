"""Binary flat format (`MOV4BASE` v1) POD records, 4-lane checksum, and validator.

All section payloads are aligned to 64-byte boundaries (`FLAT_ALIGN = 64`).
The 4-lane stripe checksum matches S0 `spikes/s0_mmap_base/spike_mmap.mojo`
verbatim so mmap open/validate stays byte-compatible with the benchmarked kernel.
"""

from std.collections import List
from std.memory import ImmPointer
from std.sys import size_of

from mo_v4.base.ids import INVALID_RAW_ID


# ===-----------------------------------------------------------------------===#
# Format constants
# ===-----------------------------------------------------------------------===#

comptime FLAT_MAGIC: UInt64 = 0x4553414234564F4D  # "MOV4BASE" little-endian
comptime FLAT_FORMAT_VERSION: UInt32 = UInt32(1)
comptime FLAT_ALIGN: Int = 64
comptime FLAT_HEADER_SIZE: Int = 256
comptime FLAT_SECTION_DESC_SIZE: Int = 32
comptime FLAT_FLAG_LITTLE_ENDIAN: UInt32 = UInt32(1)
comptime FLAT_CHECKSUM_FIELD_OFFSET: Int = 32
comptime FLAT_CHECKSUM_FIELD_SIZE: Int = 8
comptime FLAT_CHECKSUM_SEED: UInt64 = 0x4D4F4A4F_00000001
comptime FLAT_MAX_SECTION_COUNT: UInt32 = UInt32(64)

# Section kinds
comptime SEC_STRINGS: UInt32 = UInt32(1)
comptime SEC_STRING_ENTRIES: UInt32 = UInt32(2)
comptime SEC_MODULES: UInt32 = UInt32(3)
comptime SEC_DECLS: UInt32 = UInt32(4)
comptime SEC_PARAMS: UInt32 = UInt32(5)
comptime SEC_ARGS: UInt32 = UInt32(6)
comptime SEC_FIELDS: UInt32 = UInt32(7)
comptime SEC_CONSTRAINTS: UInt32 = UInt32(8)
comptime SEC_CONFORMANCES: UInt32 = UInt32(9)
comptime SEC_TYPES: UInt32 = UInt32(10)
comptime SEC_TYPE_CHILDREN: UInt32 = UInt32(11)
comptime SEC_TYPE_PARAM_ARGS: UInt32 = UInt32(12)
comptime SEC_ORIGINS: UInt32 = UInt32(13)
comptime SEC_ORIGIN_MEMBERS: UInt32 = UInt32(14)
comptime SEC_PARAM_EXPRS: UInt32 = UInt32(15)
comptime SEC_PARAM_EXPR_ARGS: UInt32 = UInt32(16)
comptime SEC_OPS: UInt32 = UInt32(17)
comptime SEC_NAME_INDEX: UInt32 = UInt32(18)
comptime SEC_CONFORMANCE_INDEX: UInt32 = UInt32(19)
comptime SEC_REGIONS: UInt32 = UInt32(20)
comptime SEC_BLOCKS: UInt32 = UInt32(21)
comptime SEC_OPERANDS: UInt32 = UInt32(22)
comptime SEC_RESULT_VALUES: UInt32 = UInt32(23)
comptime SEC_VALUE_TYPES: UInt32 = UInt32(24)
comptime SEC_VALUE_ORIGINS: UInt32 = UInt32(25)
comptime SEC_BLOCK_ARGS: UInt32 = UInt32(26)
comptime SEC_BLOCK_OPS: UInt32 = UInt32(27)
comptime SEC_REGION_BLOCKS: UInt32 = UInt32(28)
comptime SEC_OP_REGIONS: UInt32 = UInt32(29)
comptime SEC_IMPORTS: UInt32 = UInt32(30)
comptime SEC_DECL_META: UInt32 = UInt32(31)


@always_inline
def align_up_64(n: Int) -> Int:
    """Round non-negative byte count `n` up to the next 64-byte boundary."""
    var mask = FLAT_ALIGN - 1
    return (n + mask) & ~mask


# ===-----------------------------------------------------------------------===#
# 256-byte Header & Section Directory Descriptor
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct BaseImageHeader(Defaultable, Equatable, TrivialRegisterPassable):
    """Fixed 256-byte `MOV4BASE` v1 header placed at byte offset 0.

    The section directory of `section_count` 32-byte `FlatSectionDesc` entries
    immediately follows at `section_dir_offset` (default 256).
    """

    var magic: UInt64  # @0
    var format_version: UInt32  # @8
    var flags: UInt32  # @12
    var toolchain_hash: UInt64  # @16
    var source_checksum: UInt64  # @24
    var payload_checksum: UInt64  # @32 (covers [0..32] + [40..total_bytes])
    var total_bytes: UInt64  # @40
    var section_count: UInt32  # @48
    var header_size: UInt32  # @52 (256)
    var section_dir_offset: UInt64  # @56 (256)
    var section_dir_entry_size: UInt32  # @64 (32)
    var alignment: UInt32  # @68 (64)
    var module_count: UInt32  # @72
    var decl_count: UInt32  # @76
    var type_count: UInt32  # @80
    var origin_count: UInt32  # @84
    var param_expr_count: UInt32  # @88
    var op_count: UInt32  # @92
    var string_count: UInt32  # @96
    var name_index_count: UInt32  # @100
    var conformance_index_count: UInt32  # @104
    var reserved0: UInt32  # @108
    var reserved1: UInt64  # @112
    var reserved2: UInt64  # @120
    var reserved3: UInt64  # @128
    var reserved4: UInt64  # @136
    var reserved5: UInt64  # @144
    var reserved6: UInt64  # @152
    var reserved7: UInt64  # @160
    var reserved8: UInt64  # @168
    var reserved9: UInt64  # @176
    var reserved10: UInt64  # @184
    var reserved11: UInt64  # @192
    var reserved12: UInt64  # @200
    var reserved13: UInt64  # @208
    var reserved14: UInt64  # @216
    var reserved15: UInt64  # @224
    var reserved16: UInt64  # @232
    var reserved17: UInt64  # @240
    var reserved18: UInt64  # @248

    def __init__(out self):
        self.magic = FLAT_MAGIC
        self.format_version = FLAT_FORMAT_VERSION
        self.flags = FLAT_FLAG_LITTLE_ENDIAN
        self.toolchain_hash = UInt64(0)
        self.source_checksum = UInt64(0)
        self.payload_checksum = UInt64(0)
        self.total_bytes = UInt64(FLAT_HEADER_SIZE)
        self.section_count = UInt32(0)
        self.header_size = UInt32(FLAT_HEADER_SIZE)
        self.section_dir_offset = UInt64(FLAT_HEADER_SIZE)
        self.section_dir_entry_size = UInt32(FLAT_SECTION_DESC_SIZE)
        self.alignment = UInt32(FLAT_ALIGN)
        self.module_count = UInt32(0)
        self.decl_count = UInt32(0)
        self.type_count = UInt32(0)
        self.origin_count = UInt32(0)
        self.param_expr_count = UInt32(0)
        self.op_count = UInt32(0)
        self.string_count = UInt32(0)
        self.name_index_count = UInt32(0)
        self.conformance_index_count = UInt32(0)
        self.reserved0 = UInt32(0)
        self.reserved1 = UInt64(0)
        self.reserved2 = UInt64(0)
        self.reserved3 = UInt64(0)
        self.reserved4 = UInt64(0)
        self.reserved5 = UInt64(0)
        self.reserved6 = UInt64(0)
        self.reserved7 = UInt64(0)
        self.reserved8 = UInt64(0)
        self.reserved9 = UInt64(0)
        self.reserved10 = UInt64(0)
        self.reserved11 = UInt64(0)
        self.reserved12 = UInt64(0)
        self.reserved13 = UInt64(0)
        self.reserved14 = UInt64(0)
        self.reserved15 = UInt64(0)
        self.reserved16 = UInt64(0)
        self.reserved17 = UInt64(0)
        self.reserved18 = UInt64(0)

    def __eq__(self, rhs: Self) -> Bool:
        return (
            self.magic == rhs.magic
            and self.format_version == rhs.format_version
            and self.flags == rhs.flags
            and self.toolchain_hash == rhs.toolchain_hash
            and self.source_checksum == rhs.source_checksum
            and self.payload_checksum == rhs.payload_checksum
            and self.total_bytes == rhs.total_bytes
            and self.section_count == rhs.section_count
            and self.header_size == rhs.header_size
            and self.section_dir_offset == rhs.section_dir_offset
            and self.section_dir_entry_size == rhs.section_dir_entry_size
            and self.alignment == rhs.alignment
            and self.module_count == rhs.module_count
            and self.decl_count == rhs.decl_count
            and self.type_count == rhs.type_count
            and self.origin_count == rhs.origin_count
            and self.param_expr_count == rhs.param_expr_count
            and self.op_count == rhs.op_count
            and self.string_count == rhs.string_count
            and self.name_index_count == rhs.name_index_count
            and self.conformance_index_count == rhs.conformance_index_count
            and self.reserved0 == rhs.reserved0
            and self.reserved1 == rhs.reserved1
            and self.reserved2 == rhs.reserved2
            and self.reserved3 == rhs.reserved3
            and self.reserved4 == rhs.reserved4
            and self.reserved5 == rhs.reserved5
            and self.reserved6 == rhs.reserved6
            and self.reserved7 == rhs.reserved7
            and self.reserved8 == rhs.reserved8
            and self.reserved9 == rhs.reserved9
            and self.reserved10 == rhs.reserved10
            and self.reserved11 == rhs.reserved11
            and self.reserved12 == rhs.reserved12
            and self.reserved13 == rhs.reserved13
            and self.reserved14 == rhs.reserved14
            and self.reserved15 == rhs.reserved15
            and self.reserved16 == rhs.reserved16
            and self.reserved17 == rhs.reserved17
            and self.reserved18 == rhs.reserved18
        )


@fieldwise_init
struct FlatSectionDesc(Defaultable, Equatable, TrivialRegisterPassable):
    """Fixed 32-byte section directory entry `(kind, elem_size, offset, byte_len, count)`."""

    var kind: UInt32  # @0
    var elem_size: UInt32  # @4
    var offset: UInt64  # @8 (64-byte aligned)
    var byte_len: UInt64  # @16 (count * elem_size)
    var count: UInt64  # @24

    def __init__(out self):
        self.kind = UInt32(0)
        self.elem_size = UInt32(0)
        self.offset = UInt64(0)
        self.byte_len = UInt64(0)
        self.count = UInt64(0)


# ===-----------------------------------------------------------------------===#
# Fixed POD Section Record Structs (zero-copy mmap safe)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct FlatStringEntry(Defaultable, Equatable, TrivialRegisterPassable):
    """16-byte string table descriptor pointing into `SEC_STRINGS` UTF-8 blob."""

    var offset: UInt32  # @0
    var byte_len: UInt32  # @4
    var hash64: UInt64  # @8

    def __init__(out self):
        self.offset = UInt32(0)
        self.byte_len = UInt32(0)
        self.hash64 = UInt64(0)


@fieldwise_init
struct FlatModuleRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """32-byte module table entry."""

    var module_id: UInt32  # @0
    var name_sym: UInt32  # @4
    var qualified_name_sym: UInt32  # @8
    var parent_module: UInt32  # @12
    var file_id: UInt32  # @16
    var decl_start: UInt32  # @20
    var decl_count: UInt32  # @24
    var flags: UInt32  # @28

    def __init__(out self):
        self.module_id = INVALID_RAW_ID
        self.name_sym = INVALID_RAW_ID
        self.qualified_name_sym = INVALID_RAW_ID
        self.parent_module = INVALID_RAW_ID
        self.file_id = INVALID_RAW_ID
        self.decl_start = UInt32(0)
        self.decl_count = UInt32(0)
        self.flags = UInt32(0)


@fieldwise_init
struct FlatDeclRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """104-byte declaration record (1:1 with `CoreDecl`)."""

    var decl_id: UInt32  # @0
    var kind: UInt8  # @4
    var visibility: UInt8  # @5
    var reserved0: UInt16  # @6
    var flags: UInt32  # @8
    var name_sym: UInt32  # @12
    var qualified_name_sym: UInt32  # @16
    var module_id: UInt32  # @20
    var parent_decl: UInt32  # @24
    var type_id: UInt32  # @28
    var return_type: UInt32  # @32
    var raises_type: UInt32  # @36
    var value_expr: UInt32  # @40
    var param_start: UInt32  # @44
    var param_count: UInt32  # @48
    var arg_start: UInt32  # @52
    var arg_count: UInt32  # @56
    var field_start: UInt32  # @60
    var field_count: UInt32  # @64
    var constraint_start: UInt32  # @68
    var constraint_count: UInt32  # @72
    var conformance_start: UInt32  # @76
    var conformance_count: UInt32  # @80
    var body_region: UInt32  # @84
    var span_start: UInt32  # @88
    var span_end: UInt32  # @92
    var file_id: UInt32  # @96
    var reserved1: UInt32  # @100

    def __init__(out self):
        self.decl_id = INVALID_RAW_ID
        self.kind = UInt8(0)
        self.visibility = UInt8(0)
        self.reserved0 = UInt16(0)
        self.flags = UInt32(0)
        self.name_sym = INVALID_RAW_ID
        self.qualified_name_sym = INVALID_RAW_ID
        self.module_id = INVALID_RAW_ID
        self.parent_decl = INVALID_RAW_ID
        self.type_id = INVALID_RAW_ID
        self.return_type = INVALID_RAW_ID
        self.raises_type = INVALID_RAW_ID
        self.value_expr = INVALID_RAW_ID
        self.param_start = UInt32(0)
        self.param_count = UInt32(0)
        self.arg_start = UInt32(0)
        self.arg_count = UInt32(0)
        self.field_start = UInt32(0)
        self.field_count = UInt32(0)
        self.constraint_start = UInt32(0)
        self.constraint_count = UInt32(0)
        self.conformance_start = UInt32(0)
        self.conformance_count = UInt32(0)
        self.body_region = INVALID_RAW_ID
        self.span_start = UInt32(0)
        self.span_end = UInt32(0)
        self.file_id = INVALID_RAW_ID
        self.reserved1 = UInt32(0)


@fieldwise_init
struct FlatParamRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """32-byte parameter record."""

    var name_sym: UInt32
    var type_id: UInt32
    var default_expr: UInt32
    var origin_raw: UInt32
    var flags: UInt32
    var index: UInt32
    var constraint_start: UInt32
    var constraint_count: UInt32

    def __init__(out self):
        self.name_sym = INVALID_RAW_ID
        self.type_id = INVALID_RAW_ID
        self.default_expr = INVALID_RAW_ID
        self.origin_raw = INVALID_RAW_ID
        self.flags = UInt32(0)
        self.index = UInt32(0)
        self.constraint_start = UInt32(0)
        self.constraint_count = UInt32(0)


@fieldwise_init
struct FlatArgRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """24-byte runtime argument record."""

    var name_sym: UInt32
    var type_id: UInt32
    var convention: UInt8
    var flags: UInt8
    var reserved: UInt16
    var origin_raw: UInt32
    var default_expr: UInt32
    var index: UInt32

    def __init__(out self):
        self.name_sym = INVALID_RAW_ID
        self.type_id = INVALID_RAW_ID
        self.convention = UInt8(0)
        self.flags = UInt8(0)
        self.reserved = UInt16(0)
        self.origin_raw = INVALID_RAW_ID
        self.default_expr = INVALID_RAW_ID
        self.index = UInt32(0)


@fieldwise_init
struct FlatFieldRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """24-byte struct/enum/union field record."""

    var name_sym: UInt32
    var type_id: UInt32
    var default_expr: UInt32
    var origin_raw: UInt32
    var offset_index: UInt32
    var flags: UInt32

    def __init__(out self):
        self.name_sym = INVALID_RAW_ID
        self.type_id = INVALID_RAW_ID
        self.default_expr = INVALID_RAW_ID
        self.origin_raw = INVALID_RAW_ID
        self.offset_index = UInt32(0)
        self.flags = UInt32(0)


@fieldwise_init
struct FlatConstraintRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """24-byte `where`/conformance constraint record."""

    var kind: UInt8
    var flags: UInt8
    var reserved: UInt16
    var lhs_type: UInt32
    var rhs_type: UInt32
    var prop_expr: UInt32
    var subject_decl: UInt32
    var trait_decl: UInt32

    def __init__(out self):
        self.kind = UInt8(0)
        self.flags = UInt8(0)
        self.reserved = UInt16(0)
        self.lhs_type = INVALID_RAW_ID
        self.rhs_type = INVALID_RAW_ID
        self.prop_expr = INVALID_RAW_ID
        self.subject_decl = INVALID_RAW_ID
        self.trait_decl = INVALID_RAW_ID


@fieldwise_init
struct FlatConformanceRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """32-byte conformance record."""

    var subject_decl: UInt32
    var trait_decl: UInt32
    var subject_type: UInt32
    var trait_type: UInt32
    var kind: UInt8
    var flags: UInt8
    var reserved: UInt16
    var constraint_start: UInt32
    var constraint_count: UInt32
    var reserved1: UInt32

    def __init__(out self):
        self.subject_decl = INVALID_RAW_ID
        self.trait_decl = INVALID_RAW_ID
        self.subject_type = INVALID_RAW_ID
        self.trait_type = INVALID_RAW_ID
        self.kind = UInt8(0)
        self.flags = UInt8(0)
        self.reserved = UInt16(0)
        self.constraint_start = UInt32(0)
        self.constraint_count = UInt32(0)
        self.reserved1 = UInt32(0)


@fieldwise_init
struct FlatTypeRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """48-byte canonical type record (1:1 with `CoreTypeRecord`)."""

    var kind: UInt16
    var flags: UInt16
    var decl_id: UInt32
    var name_sym: UInt32
    var primary_type: UInt32
    var origin_raw: UInt32
    var param_expr: UInt32
    var child_start: UInt32
    var child_count: UInt32
    var param_start: UInt32
    var param_count: UInt32
    var aux: UInt32
    var reserved: UInt32

    def __init__(out self):
        self.kind = UInt16(0)
        self.flags = UInt16(0)
        self.decl_id = INVALID_RAW_ID
        self.name_sym = INVALID_RAW_ID
        self.primary_type = INVALID_RAW_ID
        self.origin_raw = INVALID_RAW_ID
        self.param_expr = INVALID_RAW_ID
        self.child_start = UInt32(0)
        self.child_count = UInt32(0)
        self.param_start = UInt32(0)
        self.param_count = UInt32(0)
        self.aux = UInt32(0)
        self.reserved = UInt32(0)


@fieldwise_init
struct FlatOriginRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """32-byte origin record (1:1 with `OriginRecord`)."""

    var kind: UInt8
    var mutability: UInt8
    var flags: UInt16
    var decl_id: UInt32
    var sym_id: UInt32
    var parent_raw: UInt32
    var member_start: UInt32
    var member_count: UInt32
    var depth: UInt32
    var reserved: UInt32

    def __init__(out self):
        self.kind = UInt8(0)
        self.mutability = UInt8(0)
        self.flags = UInt16(0)
        self.decl_id = INVALID_RAW_ID
        self.sym_id = INVALID_RAW_ID
        self.parent_raw = INVALID_RAW_ID
        self.member_start = UInt32(0)
        self.member_count = UInt32(0)
        self.depth = UInt32(0)
        self.reserved = UInt32(0)


@fieldwise_init
struct FlatParamExprRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """32-byte parameter expression node (1:1 with `ParamExprNode`)."""

    var op: UInt16
    var flags: UInt16
    var sym_id: UInt32
    var decl_id: UInt32
    var arg_start: UInt32
    var arg_count: UInt32
    var aux: UInt32
    var payload: UInt64

    def __init__(out self):
        self.op = UInt16(0)
        self.flags = UInt16(0)
        self.sym_id = INVALID_RAW_ID
        self.decl_id = INVALID_RAW_ID
        self.arg_start = UInt32(0)
        self.arg_count = UInt32(0)
        self.aux = UInt32(0)
        self.payload = UInt64(0)


@fieldwise_init
struct FlatOpRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """64-byte unified SSA operation record (1:1 with `CoreOp`)."""

    var kind: UInt16
    var dialect: UInt8
    var flags: UInt8
    var type_id: UInt32
    var origin_raw: UInt32
    var callee_decl: UInt32
    var name_sym: UInt32
    var param_expr: UInt32
    var operand_start: UInt32
    var operand_count: UInt32
    var result_start: UInt32
    var result_count: UInt32
    var region_start: UInt32
    var region_count: UInt32
    var span_start: UInt32
    var span_end: UInt32
    var reserved0: UInt32
    var reserved1: UInt32

    def __init__(out self):
        self.kind = UInt16(0)
        self.dialect = UInt8(0)
        self.flags = UInt8(0)
        self.type_id = INVALID_RAW_ID
        self.origin_raw = INVALID_RAW_ID
        self.callee_decl = INVALID_RAW_ID
        self.name_sym = INVALID_RAW_ID
        self.param_expr = INVALID_RAW_ID
        self.operand_start = UInt32(0)
        self.operand_count = UInt32(0)
        self.result_start = UInt32(0)
        self.result_count = UInt32(0)
        self.region_start = UInt32(0)
        self.region_count = UInt32(0)
        self.span_start = UInt32(0)
        self.span_end = UInt32(0)
        self.reserved0 = UInt32(0)
        self.reserved1 = UInt32(0)


@fieldwise_init
struct FlatNameIndexEntry(Defaultable, Equatable, TrivialRegisterPassable):
    """24-byte sorted name index entry `(module_id, name_sym, decl_id)`."""

    var name_hash: UInt64
    var module_id: UInt32
    var name_sym: UInt32
    var decl_id: UInt32
    var decl_kind: UInt32

    def __init__(out self):
        self.name_hash = UInt64(0)
        self.module_id = INVALID_RAW_ID
        self.name_sym = INVALID_RAW_ID
        self.decl_id = INVALID_RAW_ID
        self.decl_kind = UInt32(0)


@fieldwise_init
struct FlatConformanceIndexEntry(
    Defaultable, Equatable, TrivialRegisterPassable
):
    """24-byte sorted conformance index entry `(subject_decl, trait_decl)`."""

    var key_hash: UInt64
    var subject_decl: UInt32
    var trait_decl: UInt32
    var conformance_idx: UInt32
    var kind: UInt32

    def __init__(out self):
        self.key_hash = UInt64(0)
        self.subject_decl = INVALID_RAW_ID
        self.trait_decl = INVALID_RAW_ID
        self.conformance_idx = INVALID_RAW_ID
        self.kind = UInt32(0)


@fieldwise_init
struct FlatRegionRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """16-byte region record."""

    var parent_op: UInt32
    var parent_decl: UInt32
    var block_start: UInt32
    var block_count: UInt32

    def __init__(out self):
        self.parent_op = INVALID_RAW_ID
        self.parent_decl = INVALID_RAW_ID
        self.block_start = UInt32(0)
        self.block_count = UInt32(0)


@fieldwise_init
struct FlatBlockRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """16-byte block record."""

    var arg_start: UInt32
    var arg_count: UInt32
    var op_start: UInt32
    var op_count: UInt32

    def __init__(out self):
        self.arg_start = UInt32(0)
        self.arg_count = UInt32(0)
        self.op_start = UInt32(0)
        self.op_count = UInt32(0)


@fieldwise_init
struct FlatImportRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """24-byte sorted module import/re-export record (1:1 with `CoreImportRecord`)."""

    var module_id: UInt32  # @0
    var source_module_sym: UInt32  # @4
    var source_name_sym: UInt32  # @8
    var export_name_sym: UInt32  # @12
    var relative_level: UInt16  # @16
    var flags: UInt16  # @18
    var reserved: UInt32  # @20

    def __init__(out self):
        self.module_id = INVALID_RAW_ID
        self.source_module_sym = INVALID_RAW_ID
        self.source_name_sym = INVALID_RAW_ID
        self.export_name_sym = INVALID_RAW_ID
        self.relative_level = UInt16(0)
        self.flags = UInt16(0)
        self.reserved = UInt32(0)


@fieldwise_init
struct FlatDeclMetaRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """16-byte sparse declaration metadata record sorted by `decl_id`."""

    var decl_id: UInt32  # @0
    var deprecated_sym: UInt32  # @4
    var replacement_sym: UInt32  # @8
    var since_version_sym: UInt32  # @12

    def __init__(out self):
        self.decl_id = INVALID_RAW_ID
        self.deprecated_sym = INVALID_RAW_ID
        self.replacement_sym = INVALID_RAW_ID
        self.since_version_sym = INVALID_RAW_ID


def expected_section_elem_size(kind: UInt32) -> Int:
    """Return canonical element byte size for `kind`, or 0 if unknown."""
    if kind == SEC_STRINGS:
        return 1
    if kind == SEC_STRING_ENTRIES:
        return size_of[FlatStringEntry]()
    if kind == SEC_MODULES:
        return size_of[FlatModuleRecord]()
    if kind == SEC_DECLS:
        return size_of[FlatDeclRecord]()
    if kind == SEC_PARAMS:
        return size_of[FlatParamRecord]()
    if kind == SEC_ARGS:
        return size_of[FlatArgRecord]()
    if kind == SEC_FIELDS:
        return size_of[FlatFieldRecord]()
    if kind == SEC_CONSTRAINTS:
        return size_of[FlatConstraintRecord]()
    if kind == SEC_CONFORMANCES:
        return size_of[FlatConformanceRecord]()
    if kind == SEC_TYPES:
        return size_of[FlatTypeRecord]()
    if (
        kind == SEC_TYPE_CHILDREN
        or kind == SEC_TYPE_PARAM_ARGS
        or kind == SEC_ORIGIN_MEMBERS
        or kind == SEC_PARAM_EXPR_ARGS
        or kind == SEC_OPERANDS
        or kind == SEC_RESULT_VALUES
        or kind == SEC_VALUE_TYPES
        or kind == SEC_VALUE_ORIGINS
        or kind == SEC_BLOCK_ARGS
        or kind == SEC_BLOCK_OPS
        or kind == SEC_REGION_BLOCKS
        or kind == SEC_OP_REGIONS
    ):
        return 4
    if kind == SEC_ORIGINS:
        return size_of[FlatOriginRecord]()
    if kind == SEC_PARAM_EXPRS:
        return size_of[FlatParamExprRecord]()
    if kind == SEC_OPS:
        return size_of[FlatOpRecord]()
    if kind == SEC_NAME_INDEX:
        return size_of[FlatNameIndexEntry]()
    if kind == SEC_CONFORMANCE_INDEX:
        return size_of[FlatConformanceIndexEntry]()
    if kind == SEC_REGIONS:
        return size_of[FlatRegionRecord]()
    if kind == SEC_BLOCKS:
        return size_of[FlatBlockRecord]()
    if kind == SEC_IMPORTS:
        return size_of[FlatImportRecord]()
    if kind == SEC_DECL_META:
        return size_of[FlatDeclMetaRecord]()
    return 0


# ===-----------------------------------------------------------------------===#
# Fast 4-lane stripe checksum (exact match to S0 spike_mmap.mojo)
# ===-----------------------------------------------------------------------===#

comptime _STRIPE_PRIME1: UInt64 = 0x9E3779B185EBCA87
comptime _STRIPE_PRIME2: UInt64 = 0xC2B2AE3D27D4EB4F
comptime _STRIPE_PRIME3: UInt64 = 0x165667B19E3779F9
comptime _STRIPE_PRIME4: UInt64 = 0x85EBCA77C2B2AE63
comptime _STRIPE_PRIME5: UInt64 = 0x27D4EB2F165667C5


@inline(.always)
def _rotl64(x: UInt64, r: UInt64) -> UInt64:
    return (x << r) | (x >> (UInt64(64) - r))


@inline(.always)
def _hash_round(acc: UInt64, lane: UInt64) -> UInt64:
    var a = acc + lane * _STRIPE_PRIME2
    a = _rotl64(a, UInt64(31))
    return a * _STRIPE_PRIME1


def stripe_hash64_aligned(
    ptr: ImmPointer[UInt8, _], length: Int, seed: UInt64
) -> UInt64:
    """Fast 4-lane 64-bit stripe hash (matches S0 `spike_mmap.mojo`)."""
    var n_u64 = length // 8
    var u64_ptr = ptr.unsafe_bitcast[UInt64]()
    var h: UInt64

    if n_u64 >= 4:
        var v1 = seed + _STRIPE_PRIME1 + _STRIPE_PRIME2
        var v2 = seed + _STRIPE_PRIME2
        var v3 = seed
        var v4 = seed - _STRIPE_PRIME1
        var i = 0
        var limit = n_u64 - 3
        while i < limit:
            v1 = _hash_round(v1, u64_ptr[unsafe_offset=i])
            v2 = _hash_round(v2, u64_ptr[unsafe_offset=i + 1])
            v3 = _hash_round(v3, u64_ptr[unsafe_offset=i + 2])
            v4 = _hash_round(v4, u64_ptr[unsafe_offset=i + 3])
            i += 4
        h = (
            _rotl64(v1, UInt64(1))
            + _rotl64(v2, UInt64(7))
            + _rotl64(v3, UInt64(12))
            + _rotl64(v4, UInt64(18))
        )
        h ^= _hash_round(UInt64(0), v1)
        h = h * _STRIPE_PRIME1 + _STRIPE_PRIME4
        h ^= _hash_round(UInt64(0), v2)
        h = h * _STRIPE_PRIME1 + _STRIPE_PRIME4
        h ^= _hash_round(UInt64(0), v3)
        h = h * _STRIPE_PRIME1 + _STRIPE_PRIME4
        h ^= _hash_round(UInt64(0), v4)
        h = h * _STRIPE_PRIME1 + _STRIPE_PRIME4
        while i < n_u64:
            h ^= _hash_round(UInt64(0), u64_ptr[unsafe_offset=i])
            h = _rotl64(h, UInt64(27)) * _STRIPE_PRIME1 + _STRIPE_PRIME4
            i += 1
    else:
        h = seed + _STRIPE_PRIME5
        for i in range(n_u64):
            h ^= _hash_round(UInt64(0), u64_ptr[unsafe_offset=i])
            h = _rotl64(h, UInt64(27)) * _STRIPE_PRIME1 + _STRIPE_PRIME4

    var rem = n_u64 * 8
    while rem < length:
        h ^= UInt64(ptr[unsafe_offset=rem]) * _STRIPE_PRIME5
        h = _rotl64(h, UInt64(11)) * _STRIPE_PRIME1
        rem += 1

    h += UInt64(length)
    h ^= h >> UInt64(33)
    h *= _STRIPE_PRIME2
    h ^= h >> UInt64(29)
    h *= _STRIPE_PRIME3
    h ^= h >> UInt64(32)
    return h


def compute_flat_image_checksum(
    ptr: ImmPointer[UInt8, _], total_bytes: Int
) -> UInt64:
    """Compute 4-lane checksum over `[0..32]` and `[40..total_bytes]`."""
    var h = stripe_hash64_aligned(
        ptr, FLAT_CHECKSUM_FIELD_OFFSET, FLAT_CHECKSUM_SEED
    )
    var tail_off = FLAT_CHECKSUM_FIELD_OFFSET + FLAT_CHECKSUM_FIELD_SIZE
    return stripe_hash64_aligned(
        ptr.unsafe_offset(tail_off), total_bytes - tail_off, h
    )


def compute_flat_image_checksum_bytes(bytes: Span[UInt8, _]) -> UInt64:
    """Convenience wrapper computing checksum over a `Span[UInt8]`."""
    return compute_flat_image_checksum(bytes.unsafe_ptr(), len(bytes))


# ===-----------------------------------------------------------------------===#
# Header & section validation
# ===-----------------------------------------------------------------------===#

comptime FLAT_OK: Int32 = Int32(0)
comptime FLAT_ERR_TOO_SMALL: Int32 = Int32(1)
comptime FLAT_ERR_BAD_MAGIC: Int32 = Int32(2)
comptime FLAT_ERR_BAD_VERSION: Int32 = Int32(3)
comptime FLAT_ERR_BAD_FLAGS: Int32 = Int32(4)
comptime FLAT_ERR_BAD_HEADER_SIZE: Int32 = Int32(5)
comptime FLAT_ERR_BAD_ALIGNMENT: Int32 = Int32(6)
comptime FLAT_ERR_BAD_SECTION_COUNT: Int32 = Int32(7)
comptime FLAT_ERR_SIZE_MISMATCH: Int32 = Int32(8)
comptime FLAT_ERR_DIR_OOB: Int32 = Int32(9)
comptime FLAT_ERR_SECTION_UNALIGNED: Int32 = Int32(10)
comptime FLAT_ERR_SECTION_OOB: Int32 = Int32(11)
comptime FLAT_ERR_SECTION_STRIDE: Int32 = Int32(12)
comptime FLAT_ERR_SECTION_OVERLAP: Int32 = Int32(13)
comptime FLAT_ERR_BAD_SECTION_KIND: Int32 = Int32(14)
comptime FLAT_ERR_DUPLICATE_SECTION: Int32 = Int32(15)
comptime FLAT_ERR_CHECKSUM_MISMATCH: Int32 = Int32(16)


struct FlatValidationError(Copyable, Movable, Writable):
    var code: Int32
    var section_kind: UInt32

    def __init__(out self, code: Int32, section_kind: UInt32 = UInt32(0)):
        self.code = code
        self.section_kind = section_kind

    def label(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "OK"
        if c == 1:
            return "FLAT_ERR_TOO_SMALL"
        if c == 2:
            return "FLAT_ERR_BAD_MAGIC"
        if c == 3:
            return "FLAT_ERR_BAD_VERSION"
        if c == 4:
            return "FLAT_ERR_BAD_FLAGS"
        if c == 5:
            return "FLAT_ERR_BAD_HEADER_SIZE"
        if c == 6:
            return "FLAT_ERR_BAD_ALIGNMENT"
        if c == 7:
            return "FLAT_ERR_BAD_SECTION_COUNT"
        if c == 8:
            return "FLAT_ERR_SIZE_MISMATCH"
        if c == 9:
            return "FLAT_ERR_DIR_OOB"
        if c == 10:
            return "FLAT_ERR_SECTION_UNALIGNED"
        if c == 11:
            return "FLAT_ERR_SECTION_OOB"
        if c == 12:
            return "FLAT_ERR_SECTION_STRIDE"
        if c == 13:
            return "FLAT_ERR_SECTION_OVERLAP"
        if c == 14:
            return "FLAT_ERR_BAD_SECTION_KIND"
        if c == 15:
            return "FLAT_ERR_DUPLICATE_SECTION"
        if c == 16:
            return "FLAT_ERR_CHECKSUM_MISMATCH"
        return "FLAT_ERR_UNKNOWN"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.label(), "(section=", self.section_kind, ")")


def validate_flat_header(
    hdr: BaseImageHeader, file_len: Int
) raises FlatValidationError:
    """Validate fixed header invariants against `file_len`."""
    if file_len < FLAT_HEADER_SIZE:
        raise FlatValidationError(FLAT_ERR_TOO_SMALL)
    if hdr.magic != FLAT_MAGIC:
        raise FlatValidationError(FLAT_ERR_BAD_MAGIC)
    if hdr.format_version != FLAT_FORMAT_VERSION:
        raise FlatValidationError(FLAT_ERR_BAD_VERSION)
    if (hdr.flags & ~FLAT_FLAG_LITTLE_ENDIAN) != UInt32(0):
        raise FlatValidationError(FLAT_ERR_BAD_FLAGS)
    if hdr.header_size != UInt32(FLAT_HEADER_SIZE):
        raise FlatValidationError(FLAT_ERR_BAD_HEADER_SIZE)
    if hdr.alignment != UInt32(FLAT_ALIGN):
        raise FlatValidationError(FLAT_ERR_BAD_ALIGNMENT)
    if hdr.section_dir_entry_size != UInt32(FLAT_SECTION_DESC_SIZE):
        raise FlatValidationError(FLAT_ERR_BAD_HEADER_SIZE)
    if hdr.section_count > FLAT_MAX_SECTION_COUNT:
        raise FlatValidationError(FLAT_ERR_BAD_SECTION_COUNT)
    if hdr.total_bytes != UInt64(file_len):
        raise FlatValidationError(FLAT_ERR_SIZE_MISMATCH)
    if hdr.section_dir_offset < UInt64(FLAT_HEADER_SIZE):
        raise FlatValidationError(FLAT_ERR_DIR_OOB)
    var dir_bytes = UInt64(hdr.section_count) * UInt64(FLAT_SECTION_DESC_SIZE)
    if hdr.section_dir_offset > UInt64(file_len) or dir_bytes > (
        UInt64(file_len) - hdr.section_dir_offset
    ):
        raise FlatValidationError(FLAT_ERR_DIR_OOB)


def validate_flat_image(
    ptr: ImmPointer[UInt8, _],
    file_len: Int,
    verify_checksum: Bool = True,
) raises FlatValidationError -> BaseImageHeader:
    """Validate `MOV4BASE` v1 header, section directory, alignment, overlap, and checksum."""
    if file_len < FLAT_HEADER_SIZE:
        raise FlatValidationError(FLAT_ERR_TOO_SMALL)
    var hdr = ptr.unsafe_bitcast[BaseImageHeader]()[]
    validate_flat_header(hdr, file_len)

    var dir_end = hdr.section_dir_offset + UInt64(hdr.section_count) * UInt64(
        FLAT_SECTION_DESC_SIZE
    )
    var dir_ptr = ptr.unsafe_offset(Int(hdr.section_dir_offset)).unsafe_bitcast[
        FlatSectionDesc
    ]()
    var n_sec = Int(hdr.section_count)
    var seen_kinds = List[UInt32](capacity=n_sec)
    var starts = List[UInt64](capacity=n_sec)
    var ends = List[UInt64](capacity=n_sec)

    for i in range(n_sec):
        var desc = dir_ptr[unsafe_offset=i]
        var exp_elem = expected_section_elem_size(desc.kind)
        if exp_elem == 0:
            raise FlatValidationError(FLAT_ERR_BAD_SECTION_KIND, desc.kind)
        for j in range(len(seen_kinds)):
            if seen_kinds[j] == desc.kind:
                raise FlatValidationError(FLAT_ERR_DUPLICATE_SECTION, desc.kind)
        seen_kinds.append(desc.kind)

        if Int(desc.elem_size) != exp_elem:
            raise FlatValidationError(FLAT_ERR_SECTION_STRIDE, desc.kind)
        if (desc.offset & UInt64(FLAT_ALIGN - 1)) != UInt64(0):
            raise FlatValidationError(FLAT_ERR_SECTION_UNALIGNED, desc.kind)
        var elem_u64 = UInt64(desc.elem_size)
        if desc.count > UInt64.max // elem_u64:
            raise FlatValidationError(FLAT_ERR_SECTION_OOB, desc.kind)
        if desc.count * elem_u64 != desc.byte_len:
            raise FlatValidationError(FLAT_ERR_SECTION_STRIDE, desc.kind)
        if desc.offset > UInt64(file_len) or desc.byte_len > (
            UInt64(file_len) - desc.offset
        ):
            raise FlatValidationError(FLAT_ERR_SECTION_OOB, desc.kind)
        if desc.byte_len > UInt64(0):
            if desc.offset < dir_end:
                raise FlatValidationError(FLAT_ERR_SECTION_OVERLAP, desc.kind)
            var s_end = desc.offset + desc.byte_len
            for k in range(len(starts)):
                if desc.offset < ends[k] and starts[k] < s_end:
                    raise FlatValidationError(
                        FLAT_ERR_SECTION_OVERLAP, desc.kind
                    )
            starts.append(desc.offset)
            ends.append(s_end)

    if verify_checksum:
        var actual = compute_flat_image_checksum(ptr, file_len)
        if actual != hdr.payload_checksum:
            raise FlatValidationError(FLAT_ERR_CHECKSUM_MISMATCH)

    return hdr
