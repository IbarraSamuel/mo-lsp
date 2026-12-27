"""Unified flat arena-indexed SSA/region IR shared by `.mojoc` and `.mojo` lowering."""

from std.collections import List, Optional
from std.hash import Hashable, Hasher

from mo_v4.base.ids import (
    DeclId,
    FileId,
    INVALID_RAW_ID,
    ModuleId,
    SymId,
    TypeId,
)
from mo_v4.base.interner import StringInterner
from mo_v4.core_ir.origins import OriginRef, OriginTable
from mo_v4.core_ir.param_expr import ParamExprId, ParamExprStore
from mo_v4.core_ir.types import CoreTypeStore, ErrorProvenanceTable


# ===-----------------------------------------------------------------------===#
# Dialects, ops, conventions, and declaration kinds
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct CoreDialect(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Unified dialect namespace tag for `CoreOp`."""

    var code: UInt8

    comptime DIALECT_BUILTIN = Self(0)
    comptime DIALECT_LIT = Self(1)
    comptime DIALECT_KGEN = Self(2)
    comptime DIALECT_POP = Self(3)
    comptime DIALECT_HLCF = Self(4)
    comptime DIALECT_CO = Self(5)
    comptime DIALECT_INTERP = Self(6)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "builtin"
        if c == 1:
            return "lit"
        if c == 2:
            return "kgen"
        if c == 3:
            return "pop"
        if c == 4:
            return "hlcf"
        if c == 5:
            return "co"
        if c == 6:
            return "interp"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct CoreOpKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Compact `UInt16` opcode enum shared by `.mojoc` and `.mojo` lowering."""

    var code: UInt16

    comptime UNKNOWN_OP = Self(0)

    # lit.* (1..39)
    comptime LIT_FN = Self(1)
    comptime LIT_STRUCT = Self(2)
    comptime LIT_TRAIT = Self(3)
    comptime LIT_ALIAS = Self(4)
    comptime LIT_GLOBAL = Self(5)
    comptime LIT_EXTENSION = Self(6)
    comptime LIT_CALL = Self(7)
    comptime LIT_REF = Self(8)
    comptime LIT_LOAD = Self(9)
    comptime LIT_STORE = Self(10)
    comptime LIT_RETURN = Self(11)
    comptime LIT_YIELD = Self(12)
    comptime LIT_CAST = Self(13)
    comptime LIT_GETATTR = Self(14)
    comptime LIT_SETATTR = Self(15)
    comptime LIT_ENUM = Self(16)
    comptime LIT_UNION = Self(17)
    comptime LIT_DECL_REF = Self(18)
    comptime LIT_ALLOCA = Self(19)
    comptime LIT_DROP = Self(20)

    # kgen.* (40..69)
    comptime KGEN_PARAM_CONSTANT = Self(40)
    comptime KGEN_PARAM_DECL_REF = Self(41)
    comptime KGEN_PARAM_APPLY = Self(42)
    comptime KGEN_PARAM_CALL = Self(43)
    comptime KGEN_PARAM_ASSERT = Self(44)
    comptime KGEN_PACK = Self(45)
    comptime KGEN_UNPACK = Self(46)

    # hlcf.* (70..99)
    comptime HLCF_COMPTIME_IF = Self(70)
    comptime HLCF_COMPTIME_FOR = Self(71)
    comptime HLCF_COMPTIME_WHILE = Self(72)
    comptime HLCF_COMPTIME_MATCH = Self(73)
    comptime HLCF_RUNTIME_IF = Self(74)
    comptime HLCF_RUNTIME_WHILE = Self(75)
    comptime HLCF_RUNTIME_FOR = Self(76)
    comptime HLCF_BREAK = Self(77)
    comptime HLCF_CONTINUE = Self(78)
    comptime HLCF_TRY = Self(79)
    comptime HLCF_RAISE = Self(80)

    # pop.* (100..139)
    comptime POP_ADD = Self(100)
    comptime POP_SUB = Self(101)
    comptime POP_MUL = Self(102)
    comptime POP_DIV = Self(103)
    comptime POP_REM = Self(104)
    comptime POP_CMP = Self(105)
    comptime POP_CAST = Self(106)
    comptime POP_BITCAST = Self(107)
    comptime POP_SHUFFLE = Self(108)
    comptime POP_LOAD = Self(109)
    comptime POP_STORE = Self(110)
    comptime POP_CALL = Self(111)
    comptime POP_GENERIC = Self(139)

    # co.* (140..159)
    comptime CO_SUSPEND = Self(140)
    comptime CO_RESUME = Self(141)
    comptime CO_RETURN = Self(142)
    comptime CO_AWAIT = Self(143)
    comptime CO_GENERIC = Self(159)

    # interp.* (160..179)
    comptime INTERP_CALL = Self(160)
    comptime INTERP_LOAD = Self(161)
    comptime INTERP_STORE = Self(162)
    comptime INTERP_EMIT = Self(163)
    comptime INTERP_GENERIC = Self(179)

    # builtin.* (180..199)
    comptime BUILTIN_MODULE = Self(180)
    comptime BUILTIN_CONST = Self(181)
    comptime BUILTIN_CAST = Self(182)

    def dialect(self) -> CoreDialect:
        var c = self.code
        if c >= 1 and c <= 39:
            return CoreDialect.DIALECT_LIT
        if c >= 40 and c <= 69:
            return CoreDialect.DIALECT_KGEN
        if c >= 70 and c <= 99:
            return CoreDialect.DIALECT_HLCF
        if c >= 100 and c <= 139:
            return CoreDialect.DIALECT_POP
        if c >= 140 and c <= 159:
            return CoreDialect.DIALECT_CO
        if c >= 160 and c <= 179:
            return CoreDialect.DIALECT_INTERP
        return CoreDialect.DIALECT_BUILTIN

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 1:
            return "lit.fn"
        if c == 2:
            return "lit.struct"
        if c == 3:
            return "lit.trait"
        if c == 4:
            return "lit.alias"
        if c == 5:
            return "lit.global"
        if c == 6:
            return "lit.extension"
        if c == 7:
            return "lit.call"
        if c == 8:
            return "lit.ref"
        if c == 9:
            return "lit.load"
        if c == 10:
            return "lit.store"
        if c == 11:
            return "lit.return"
        if c == 12:
            return "lit.yield"
        if c == 13:
            return "lit.cast"
        if c == 14:
            return "lit.getattr"
        if c == 15:
            return "lit.setattr"
        if c == 16:
            return "lit.enum"
        if c == 17:
            return "lit.union"
        if c == 18:
            return "lit.decl_ref"
        if c == 19:
            return "lit.alloca"
        if c == 20:
            return "lit.drop"
        if c == 40:
            return "kgen.param.constant"
        if c == 41:
            return "kgen.param.decl_ref"
        if c == 42:
            return "kgen.param.apply"
        if c == 43:
            return "kgen.param.call"
        if c == 44:
            return "kgen.param.assert"
        if c == 45:
            return "kgen.pack"
        if c == 46:
            return "kgen.unpack"
        if c == 70:
            return "hlcf.comptime.if"
        if c == 71:
            return "hlcf.comptime.for"
        if c == 72:
            return "hlcf.comptime.while"
        if c == 73:
            return "hlcf.comptime.match"
        if c == 74:
            return "hlcf.runtime.if"
        if c == 75:
            return "hlcf.runtime.while"
        if c == 76:
            return "hlcf.runtime.for"
        if c == 77:
            return "hlcf.break"
        if c == 78:
            return "hlcf.continue"
        if c == 79:
            return "hlcf.try"
        if c == 80:
            return "hlcf.raise"
        if c == 100:
            return "pop.add"
        if c == 101:
            return "pop.sub"
        if c == 102:
            return "pop.mul"
        if c == 103:
            return "pop.div"
        if c == 104:
            return "pop.rem"
        if c == 105:
            return "pop.cmp"
        if c == 106:
            return "pop.cast"
        if c == 107:
            return "pop.bitcast"
        if c == 108:
            return "pop.shuffle"
        if c == 109:
            return "pop.load"
        if c == 110:
            return "pop.store"
        if c == 111:
            return "pop.call"
        if c == 139:
            return "pop.generic"
        if c == 140:
            return "co.suspend"
        if c == 141:
            return "co.resume"
        if c == 142:
            return "co.return"
        if c == 143:
            return "co.await"
        if c == 159:
            return "co.generic"
        if c == 160:
            return "interp.call"
        if c == 161:
            return "interp.load"
        if c == 162:
            return "interp.store"
        if c == 163:
            return "interp.emit"
        if c == 179:
            return "interp.generic"
        if c == 180:
            return "builtin.module"
        if c == 181:
            return "builtin.const"
        if c == 182:
            return "builtin.cast"
        return "unknown_op"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct ArgConvention(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Mojo argument passing convention."""

    var code: UInt8

    comptime READ = Self(0)
    comptime MUT = Self(1)
    comptime VAR = Self(2)
    comptime OUT = Self(3)
    comptime DEINIT = Self(4)
    comptime REF = Self(5)
    comptime IMM_REF = Self(6)
    comptime MUT_REF = Self(7)
    comptime OWNED = Self(8)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "read"
        if c == 1:
            return "mut"
        if c == 2:
            return "var"
        if c == 3:
            return "out"
        if c == 4:
            return "deinit"
        if c == 5:
            return "ref"
        if c == 6:
            return "imm_ref"
        if c == 7:
            return "mut_ref"
        if c == 8:
            return "owned"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct CoreDeclKind(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Top-level or nested declaration kind in `CoreModule`."""

    var code: UInt8

    comptime PACKAGE = Self(0)
    comptime MODULE = Self(1)
    comptime STRUCT = Self(2)
    comptime TRAIT = Self(3)
    comptime FN = Self(4)
    comptime ALIAS = Self(5)
    comptime GLOBAL = Self(6)
    comptime EXTENSION = Self(7)
    comptime FIELD = Self(8)
    comptime ENUM = Self(9)
    comptime UNION = Self(10)

    def as_str(self) -> StaticString:
        var c = self.code
        if c == 0:
            return "package"
        if c == 1:
            return "module"
        if c == 2:
            return "struct"
        if c == 3:
            return "trait"
        if c == 4:
            return "fn"
        if c == 5:
            return "alias"
        if c == 6:
            return "global"
        if c == 7:
            return "extension"
        if c == 8:
            return "field"
        if c == 9:
            return "enum"
        if c == 10:
            return "union"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


# ===-----------------------------------------------------------------------===#
# Arena-local IR IDs
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ValueId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct BlockId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct RegionId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


@fieldwise_init
struct OpId(Equatable, Hashable, TrivialRegisterPassable, Writable):
    var raw: UInt32
    comptime INVALID = Self(INVALID_RAW_ID)

    @always_inline
    def is_valid(self) -> Bool:
        return self.raw != INVALID_RAW_ID


# ===-----------------------------------------------------------------------===#
# Flags
# ===-----------------------------------------------------------------------===#

comptime PARAM_SPEC_NONE: UInt32 = UInt32(0)
comptime PARAM_SPEC_INFERRED: UInt32 = UInt32(1 << 0)
comptime PARAM_SPEC_VARIADIC: UInt32 = UInt32(1 << 1)
comptime PARAM_SPEC_KWONLY: UInt32 = UInt32(1 << 2)
comptime PARAM_SPEC_TYPE_PARAM: UInt32 = UInt32(1 << 3)
comptime PARAM_SPEC_HAS_DEFAULT: UInt32 = UInt32(1 << 4)
comptime PARAM_SPEC_ORIGIN_PARAM: UInt32 = UInt32(1 << 5)
# Bits 6..7 are used by mojoc_base local synthetic/posonly flags.
comptime PARAM_SPEC_IMPLICIT: UInt32 = UInt32(1 << 8)

comptime ARG_SPEC_NONE: UInt8 = UInt8(0)
comptime ARG_SPEC_VARIADIC: UInt8 = UInt8(1 << 0)
comptime ARG_SPEC_KWONLY: UInt8 = UInt8(1 << 1)
comptime ARG_SPEC_POSONLY: UInt8 = UInt8(1 << 2)
comptime ARG_SPEC_HAS_DEFAULT: UInt8 = UInt8(1 << 3)
comptime ARG_SPEC_SELF: UInt8 = UInt8(1 << 4)
comptime ARG_SPEC_IMPLICIT: UInt8 = UInt8(1 << 5)

comptime FIELD_SPEC_NONE: UInt32 = UInt32(0)
comptime FIELD_SPEC_VAR: UInt32 = UInt32(1 << 0)
comptime FIELD_SPEC_COMPTIME: UInt32 = UInt32(1 << 1)
comptime FIELD_SPEC_PUBLIC: UInt32 = UInt32(1 << 2)
comptime FIELD_SPEC_HAS_DEFAULT: UInt32 = UInt32(1 << 3)
comptime FIELD_SPEC_IMPLICIT: UInt32 = UInt32(1 << 4)

comptime CONSTRAINT_CONFORMS: UInt8 = UInt8(0)
comptime CONSTRAINT_EQ: UInt8 = UInt8(1)
comptime CONSTRAINT_NE: UInt8 = UInt8(2)
comptime CONSTRAINT_LT: UInt8 = UInt8(3)
comptime CONSTRAINT_LE: UInt8 = UInt8(4)
comptime CONSTRAINT_GT: UInt8 = UInt8(5)
comptime CONSTRAINT_GE: UInt8 = UInt8(6)
comptime CONSTRAINT_PROP: UInt8 = UInt8(7)

comptime CONF_IMPLEMENTS: UInt8 = UInt8(0)
comptime CONF_PARENT_TRAIT: UInt8 = UInt8(1)
comptime CONF_CONDITIONAL: UInt8 = UInt8(2)
comptime CONF_EXTENSION: UInt8 = UInt8(3)

comptime DECL_FLAG_NONE: UInt32 = UInt32(0)
comptime DECL_FLAG_PUBLIC: UInt32 = UInt32(1 << 0)
comptime DECL_FLAG_RAISES: UInt32 = UInt32(1 << 1)
comptime DECL_FLAG_ASYNC: UInt32 = UInt32(1 << 2)
comptime DECL_FLAG_STATIC: UInt32 = UInt32(1 << 3)
comptime DECL_FLAG_IMPLICIT: UInt32 = UInt32(1 << 4)
comptime DECL_FLAG_COPYABLE: UInt32 = UInt32(1 << 5)
comptime DECL_FLAG_MOVABLE: UInt32 = UInt32(1 << 6)
comptime DECL_FLAG_REGISTER_PASSABLE: UInt32 = UInt32(1 << 7)
comptime DECL_FLAG_COMPTIME: UInt32 = UInt32(1 << 8)
comptime DECL_FLAG_METHOD: UInt32 = UInt32(1 << 9)
comptime DECL_FLAG_OVERLOAD: UInt32 = UInt32(1 << 10)
comptime DECL_FLAG_EXTERNAL: UInt32 = UInt32(1 << 11)
# Bits 12..16 are used by mojoc_base local stability/synthetic/trivial flags.
comptime DECL_FLAG_DEFAULTED_TRAIT_FN: UInt32 = UInt32(1 << 17)

comptime VIS_PRIVATE: UInt8 = UInt8(0)
comptime VIS_PUBLIC: UInt8 = UInt8(1)
comptime VIS_INTERNAL: UInt8 = UInt8(2)

comptime IMPORT_FLAG_NONE: UInt16 = UInt16(0)
comptime IMPORT_FLAG_WILDCARD: UInt16 = UInt16(1 << 0)  # lit.unresolved_wildcard_import
comptime IMPORT_FLAG_RESOLVED: UInt16 = UInt16(1 << 1)  # lit.import (vs unresolved placeholder)
comptime IMPORT_FLAG_PRIVATE: UInt16 = UInt16(1 << 2)  # sym_visibility == "private"
comptime IMPORT_FLAG_MODULE: UInt16 = UInt16(1 << 3)  # lit.import (module/submodule import, no declName)
comptime IMPORT_FLAG_NESTED: UInt16 = UInt16(1 << 4)  # nested inside enclosing lit.import region


# ===-----------------------------------------------------------------------===#
# Declaration & signature specs
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct ParamSpec(Defaultable, Equatable, TrivialRegisterPassable):
    var name: SymId
    var type_id: TypeId
    var default_expr: ParamExprId
    var origin: OriginRef
    var flags: UInt32
    var index: UInt32
    var constraint_start: UInt32
    var constraint_count: UInt32

    def __init__(out self):
        self.name = SymId.INVALID
        self.type_id = TypeId.INVALID
        self.default_expr = ParamExprId.INVALID
        self.origin = OriginRef.INVALID
        self.flags = PARAM_SPEC_NONE
        self.index = UInt32(0)
        self.constraint_start = UInt32(0)
        self.constraint_count = UInt32(0)


@fieldwise_init
struct ArgSpec(Defaultable, Equatable, TrivialRegisterPassable):
    var name: SymId
    var type_id: TypeId
    var convention: ArgConvention
    var flags: UInt8
    var reserved: UInt16
    var origin: OriginRef
    var default_expr: ParamExprId
    var index: UInt32

    def __init__(out self):
        self.name = SymId.INVALID
        self.type_id = TypeId.INVALID
        self.convention = ArgConvention.READ
        self.flags = ARG_SPEC_NONE
        self.reserved = UInt16(0)
        self.origin = OriginRef.INVALID
        self.default_expr = ParamExprId.INVALID
        self.index = UInt32(0)


@fieldwise_init
struct FieldSpec(Defaultable, Equatable, TrivialRegisterPassable):
    var name: SymId
    var type_id: TypeId
    var default_expr: ParamExprId
    var origin: OriginRef
    var offset_index: UInt32
    var flags: UInt32

    def __init__(out self):
        self.name = SymId.INVALID
        self.type_id = TypeId.INVALID
        self.default_expr = ParamExprId.INVALID
        self.origin = OriginRef.INVALID
        self.offset_index = UInt32(0)
        self.flags = FIELD_SPEC_NONE


@fieldwise_init
struct ConstraintSpec(Defaultable, Equatable, TrivialRegisterPassable):
    var kind: UInt8
    var flags: UInt8
    var reserved: UInt16
    var lhs_type: TypeId
    var rhs_type: TypeId
    var prop_expr: ParamExprId
    var subject_decl: DeclId
    var trait_decl: DeclId

    def __init__(out self):
        self.kind = CONSTRAINT_CONFORMS
        self.flags = UInt8(0)
        self.reserved = UInt16(0)
        self.lhs_type = TypeId.INVALID
        self.rhs_type = TypeId.INVALID
        self.prop_expr = ParamExprId.INVALID
        self.subject_decl = DeclId.INVALID
        self.trait_decl = DeclId.INVALID


@fieldwise_init
struct ConformanceSpec(Defaultable, Equatable, TrivialRegisterPassable):
    var subject_decl: DeclId
    var trait_decl: DeclId
    var subject_type: TypeId
    var trait_type: TypeId
    var kind: UInt8
    var flags: UInt8
    var reserved: UInt16
    var constraint_start: UInt32
    var constraint_count: UInt32

    def __init__(out self):
        self.subject_decl = DeclId.INVALID
        self.trait_decl = DeclId.INVALID
        self.subject_type = TypeId.INVALID
        self.trait_type = TypeId.INVALID
        self.kind = CONF_IMPLEMENTS
        self.flags = UInt8(0)
        self.reserved = UInt16(0)
        self.constraint_start = UInt32(0)
        self.constraint_count = UInt32(0)


@fieldwise_init
struct CoreModuleEntry(Defaultable, Equatable, TrivialRegisterPassable):
    var module_id: ModuleId
    var name: SymId
    var qualified_name: SymId
    var parent_module: ModuleId
    var file_id: FileId
    var decl_start: UInt32
    var decl_count: UInt32
    var flags: UInt32

    def __init__(out self):
        self.module_id = ModuleId.INVALID
        self.name = SymId.INVALID
        self.qualified_name = SymId.INVALID
        self.parent_module = ModuleId.INVALID
        self.file_id = FileId.INVALID
        self.decl_start = UInt32(0)
        self.decl_count = UInt32(0)
        self.flags = UInt32(0)


@fieldwise_init
struct CoreImportRecord(Defaultable, Equatable, TrivialRegisterPassable):
    """24-byte module-level import/re-export record (1:1 with `FlatImportRecord`)."""

    var module_id: ModuleId  # @0
    var source_module: SymId  # @4
    var source_name: SymId  # @8
    var export_name: SymId  # @12
    var relative_level: UInt16  # @16
    var flags: UInt16  # @18
    var reserved: UInt32  # @20

    def __init__(out self):
        self.module_id = ModuleId.INVALID
        self.source_module = SymId.INVALID
        self.source_name = SymId.INVALID
        self.export_name = SymId.INVALID
        self.relative_level = UInt16(0)
        self.flags = IMPORT_FLAG_NONE
        self.reserved = UInt32(0)


@fieldwise_init
struct CoreDeclMeta(Defaultable, Equatable, TrivialRegisterPassable):
    """16-byte sparse declaration metadata entry (1:1 with `FlatDeclMetaRecord`)."""

    var decl_id: DeclId  # @0
    var deprecated_sym: SymId  # @4
    var replacement_sym: SymId  # @8
    var since_version_sym: SymId  # @12

    def __init__(out self):
        self.decl_id = DeclId.INVALID
        self.deprecated_sym = SymId.INVALID
        self.replacement_sym = SymId.INVALID
        self.since_version_sym = SymId.INVALID


@fieldwise_init
struct CoreDecl(Defaultable, Equatable, TrivialRegisterPassable):
    """Flat arena-indexed declaration covering modules, types, fns, aliases, and members."""

    var decl_id: DeclId
    var kind: CoreDeclKind
    var visibility: UInt8
    var reserved: UInt16
    var flags: UInt32
    var name: SymId
    var qualified_name: SymId
    var module_id: ModuleId
    var parent_decl: DeclId
    var type_id: TypeId
    var return_type: TypeId
    var raises_type: TypeId
    var value_expr: ParamExprId
    var param_start: UInt32
    var param_count: UInt32
    var arg_start: UInt32
    var arg_count: UInt32
    var field_start: UInt32
    var field_count: UInt32
    var constraint_start: UInt32
    var constraint_count: UInt32
    var conformance_start: UInt32
    var conformance_count: UInt32
    var body_region: RegionId
    var span_start: UInt32
    var span_end: UInt32
    var file_id: FileId

    def __init__(out self):
        self.decl_id = DeclId.INVALID
        self.kind = CoreDeclKind.MODULE
        self.visibility = VIS_PRIVATE
        self.reserved = UInt16(0)
        self.flags = DECL_FLAG_NONE
        self.name = SymId.INVALID
        self.qualified_name = SymId.INVALID
        self.module_id = ModuleId.INVALID
        self.parent_decl = DeclId.INVALID
        self.type_id = TypeId.INVALID
        self.return_type = TypeId.INVALID
        self.raises_type = TypeId.INVALID
        self.value_expr = ParamExprId.INVALID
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
        self.body_region = RegionId.INVALID
        self.span_start = UInt32(0)
        self.span_end = UInt32(0)
        self.file_id = FileId.INVALID


# ===-----------------------------------------------------------------------===#
# SSA / region IR nodes
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct CoreOp(Defaultable, Equatable, TrivialRegisterPassable):
    """Unified flat SSA operation (64 bytes, 1:1 with `FlatOpRecord`)."""

    var kind: CoreOpKind
    var dialect: CoreDialect
    var flags: UInt8
    var type_id: TypeId
    var origin: OriginRef
    var callee_decl: DeclId
    var name_sym: SymId
    var param_expr: ParamExprId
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
        self.kind = CoreOpKind.UNKNOWN_OP
        self.dialect = CoreDialect.DIALECT_BUILTIN
        self.flags = UInt8(0)
        self.type_id = TypeId.INVALID
        self.origin = OriginRef.INVALID
        self.callee_decl = DeclId.INVALID
        self.name_sym = SymId.INVALID
        self.param_expr = ParamExprId.INVALID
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

    @staticmethod
    def make(
        kind: CoreOpKind,
        type_id: TypeId = TypeId.INVALID,
        origin: OriginRef = OriginRef.INVALID,
        callee_decl: DeclId = DeclId.INVALID,
        name_sym: SymId = SymId.INVALID,
        param_expr: ParamExprId = ParamExprId.INVALID,
        span_start: UInt32 = UInt32(0),
        span_end: UInt32 = UInt32(0),
        flags: UInt8 = UInt8(0),
    ) -> Self:
        return Self(
            kind=kind,
            dialect=kind.dialect(),
            flags=flags,
            type_id=type_id,
            origin=origin,
            callee_decl=callee_decl,
            name_sym=name_sym,
            param_expr=param_expr,
            operand_start=UInt32(0),
            operand_count=UInt32(0),
            result_start=UInt32(0),
            result_count=UInt32(0),
            region_start=UInt32(0),
            region_count=UInt32(0),
            span_start=span_start,
            span_end=span_end,
            reserved0=UInt32(0),
            reserved1=UInt32(0),
        )


@fieldwise_init
struct CoreBlock(Defaultable, Equatable, TrivialRegisterPassable):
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
struct CoreRegion(Defaultable, Equatable, TrivialRegisterPassable):
    var parent_op: OpId
    var parent_decl: DeclId
    var block_start: UInt32
    var block_count: UInt32

    def __init__(out self):
        self.parent_op = OpId.INVALID
        self.parent_decl = DeclId.INVALID
        self.block_start = UInt32(0)
        self.block_count = UInt32(0)


# ===-----------------------------------------------------------------------===#
# CoreModule: unified flat arena-indexed container
# ===-----------------------------------------------------------------------===#


struct CoreModule(Copyable, Movable):
    """Unified SSA/region IR module shared identically by `.mojoc` and `.mojo`."""

    var strings: StringInterner
    var origins: OriginTable
    var param_exprs: ParamExprStore
    var types: CoreTypeStore
    var error_provenance: ErrorProvenanceTable

    var modules: List[CoreModuleEntry]
    var decls: List[CoreDecl]
    var params: List[ParamSpec]
    var args: List[ArgSpec]
    var fields: List[FieldSpec]
    var constraints: List[ConstraintSpec]
    var conformances: List[ConformanceSpec]
    var imports: List[CoreImportRecord]
    var decl_metas: List[CoreDeclMeta]

    var regions: List[CoreRegion]
    var blocks: List[CoreBlock]
    var ops: List[CoreOp]
    var operands: List[ValueId]
    var result_values: List[ValueId]
    var value_types: List[TypeId]
    var value_origins: List[OriginRef]
    var block_args: List[ValueId]
    var block_ops: List[OpId]
    var region_blocks: List[BlockId]
    var op_regions: List[RegionId]

    def __init__(out self):
        self.strings = StringInterner()
        self.origins = OriginTable()
        self.param_exprs = ParamExprStore()
        self.types = CoreTypeStore()
        self.error_provenance = ErrorProvenanceTable()
        self.modules = List[CoreModuleEntry]()
        self.decls = List[CoreDecl]()
        self.params = List[ParamSpec]()
        self.args = List[ArgSpec]()
        self.fields = List[FieldSpec]()
        self.constraints = List[ConstraintSpec]()
        self.conformances = List[ConformanceSpec]()
        self.imports = List[CoreImportRecord]()
        self.decl_metas = List[CoreDeclMeta]()
        self.regions = List[CoreRegion]()
        self.blocks = List[CoreBlock]()
        self.ops = List[CoreOp]()
        self.operands = List[ValueId]()
        self.result_values = List[ValueId]()
        self.value_types = List[TypeId]()
        self.value_origins = List[OriginRef]()
        self.block_args = List[ValueId]()
        self.block_ops = List[OpId]()
        self.region_blocks = List[BlockId]()
        self.op_regions = List[RegionId]()

    # -- Counts --

    @always_inline
    def module_count(self) -> Int:
        return len(self.modules)

    @always_inline
    def decl_count(self) -> Int:
        return len(self.decls)

    @always_inline
    def import_count(self) -> Int:
        return len(self.imports)

    @always_inline
    def decl_meta_count(self) -> Int:
        return len(self.decl_metas)

    @always_inline
    def op_count(self) -> Int:
        return len(self.ops)

    @always_inline
    def region_count(self) -> Int:
        return len(self.regions)

    @always_inline
    def block_count(self) -> Int:
        return len(self.blocks)

    @always_inline
    def value_count(self) -> Int:
        return len(self.value_types)

    # -- Symbol interning --

    def intern_str(mut self, text: StringSpan[_]) -> SymId:
        return self.strings.intern(text)

    def resolve_str(self, sym: SymId) -> String:
        return self.strings.resolve(sym)

    # -- Declaration builders --

    def add_module(
        mut self,
        name: SymId,
        qualified_name: SymId,
        parent_module: ModuleId = ModuleId.INVALID,
        file_id: FileId = FileId.INVALID,
        flags: UInt32 = UInt32(0),
    ) -> ModuleId:
        var id = ModuleId(UInt32(len(self.modules)))
        self.modules.append(
            CoreModuleEntry(
                module_id=id,
                name=name,
                qualified_name=qualified_name,
                parent_module=parent_module,
                file_id=file_id,
                decl_start=UInt32(0),
                decl_count=UInt32(0),
                flags=flags,
            )
        )
        return id

    def add_decl(mut self, decl_in: CoreDecl) -> DeclId:
        var d = decl_in
        var id = DeclId(UInt32(len(self.decls)))
        d.decl_id = id
        self.decls.append(d)
        return id

    def get_decl(self, id: DeclId) -> CoreDecl:
        return self.decls[Int(id.raw)]

    def add_param(mut self, spec: ParamSpec) -> UInt32:
        var idx = UInt32(len(self.params))
        self.params.append(spec)
        return idx

    def add_arg(mut self, spec: ArgSpec) -> UInt32:
        var idx = UInt32(len(self.args))
        self.args.append(spec)
        return idx

    def add_field(mut self, spec: FieldSpec) -> UInt32:
        var idx = UInt32(len(self.fields))
        self.fields.append(spec)
        return idx

    def add_constraint(mut self, spec: ConstraintSpec) -> UInt32:
        var idx = UInt32(len(self.constraints))
        self.constraints.append(spec)
        return idx

    def add_conformance(mut self, spec: ConformanceSpec) -> UInt32:
        var idx = UInt32(len(self.conformances))
        self.conformances.append(spec)
        return idx

    def add_import(mut self, spec: CoreImportRecord) -> UInt32:
        var idx = UInt32(len(self.imports))
        self.imports.append(spec)
        return idx

    def add_decl_meta(mut self, meta: CoreDeclMeta) -> UInt32:
        var idx = UInt32(len(self.decl_metas))
        self.decl_metas.append(meta)
        return idx

    # -- SSA / Region builders --

    def new_value(
        mut self, ty: TypeId, origin: OriginRef = OriginRef.INVALID
    ) -> ValueId:
        var id = ValueId(UInt32(len(self.value_types)))
        self.value_types.append(ty)
        self.value_origins.append(origin)
        return id

    def new_region(
        mut self,
        parent_decl: DeclId = DeclId.INVALID,
        parent_op: OpId = OpId.INVALID,
    ) -> RegionId:
        var id = RegionId(UInt32(len(self.regions)))
        self.regions.append(
            CoreRegion(
                parent_op=parent_op,
                parent_decl=parent_decl,
                block_start=UInt32(0),
                block_count=UInt32(0),
            )
        )
        return id

    def attach_body_to_decl(mut self, decl_id: DeclId, region_id: RegionId):
        self.decls[Int(decl_id.raw)].body_region = region_id
        self.regions[Int(region_id.raw)].parent_decl = decl_id

    def new_block(mut self, region_id: RegionId) -> BlockId:
        var id = BlockId(UInt32(len(self.blocks)))
        self.blocks.append(CoreBlock())
        ref reg = self.regions[Int(region_id.raw)]
        if reg.block_count == UInt32(0):
            reg.block_start = UInt32(len(self.region_blocks))
        self.region_blocks.append(id)
        reg.block_count += UInt32(1)
        return id

    def add_block_arg(
        mut self,
        block_id: BlockId,
        ty: TypeId,
        origin: OriginRef = OriginRef.INVALID,
    ) -> ValueId:
        var val = self.new_value(ty, origin)
        ref blk = self.blocks[Int(block_id.raw)]
        if blk.arg_count == UInt32(0):
            blk.arg_start = UInt32(len(self.block_args))
        self.block_args.append(val)
        blk.arg_count += UInt32(1)
        return val

    def add_op(
        mut self,
        block_id: BlockId,
        op_in: CoreOp,
        op_operands: List[ValueId] = List[ValueId](),
        op_result_types: List[TypeId] = List[TypeId](),
        op_regions: List[RegionId] = List[RegionId](),
    ) -> OpId:
        """Append an SSA op to `block_id`, allocating result `ValueId`s."""
        return self.add_op_spans(
            block_id, op_in, op_operands, op_result_types, op_regions
        )

    def add_op_spans(
        mut self,
        block_id: BlockId,
        op_in: CoreOp,
        op_operands: Span[ValueId, _],
        op_result_types: Span[TypeId, _],
        op_regions: Span[RegionId, _],
    ) -> OpId:
        """Append an SSA op to `block_id`, allocating result `ValueId`s."""
        var op = op_in
        op.dialect = op.kind.dialect()
        if len(op_operands) > 0:
            op.operand_start = UInt32(len(self.operands))
            op.operand_count = UInt32(len(op_operands))
            for i in range(len(op_operands)):
                self.operands.append(op_operands[i])
        if len(op_result_types) > 0:
            op.result_start = UInt32(len(self.result_values))
            op.result_count = UInt32(len(op_result_types))
            for i in range(len(op_result_types)):
                var v = self.new_value(op_result_types[i], op.origin)
                self.result_values.append(v)
            if not op.type_id.is_valid():
                op.type_id = op_result_types[0]
        if len(op_regions) > 0:
            op.region_start = UInt32(len(self.op_regions))
            op.region_count = UInt32(len(op_regions))
            for i in range(len(op_regions)):
                self.op_regions.append(op_regions[i])

        var op_id = OpId(UInt32(len(self.ops)))
        self.ops.append(op)
        for i in range(len(op_regions)):
            self.regions[Int(op_regions[i].raw)].parent_op = op_id

        ref blk = self.blocks[Int(block_id.raw)]
        if blk.op_count == UInt32(0):
            blk.op_start = UInt32(len(self.block_ops))
        self.block_ops.append(op_id)
        blk.op_count += UInt32(1)
        return op_id

    def get_op_result(self, op_id: OpId, idx: Int = 0) -> ValueId:
        var op = self.ops[Int(op_id.raw)]
        if idx < 0 or UInt32(idx) >= op.result_count:
            return ValueId.INVALID
        return self.result_values[Int(op.result_start) + idx]

    def get_op_operands(self, op_id: OpId) -> List[ValueId]:
        var op = self.ops[Int(op_id.raw)]
        var out = List[ValueId](capacity=Int(op.operand_count))
        var start = Int(op.operand_start)
        for i in range(Int(op.operand_count)):
            out.append(self.operands[start + i])
        return out^

    def get_block_ops(self, block_id: BlockId) -> List[OpId]:
        var blk = self.blocks[Int(block_id.raw)]
        var out = List[OpId](capacity=Int(blk.op_count))
        var start = Int(blk.op_start)
        for i in range(Int(blk.op_count)):
            out.append(self.block_ops[start + i])
        return out^

    def get_region_blocks(self, region_id: RegionId) -> List[BlockId]:
        var reg = self.regions[Int(region_id.raw)]
        var out = List[BlockId](capacity=Int(reg.block_count))
        var start = Int(reg.block_start)
        for i in range(Int(reg.block_count)):
            out.append(self.region_blocks[start + i])
        return out^
