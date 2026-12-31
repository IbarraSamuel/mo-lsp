"""TableGen-driven MLIR24 `.mojoc` decoder and `CoreIR` lowering (`lower_mojoc_to_core_ir`).

All dialect tag numbers, bytecode field sequences, enum values, and ODS op
property layouts come directly from `mo_v4.mojoc_base.generated.*` (generated
by `tools/gen_mojoc_decoders.py` from modular `mojo/v1.3.0` TableGen sources).
Zero `MojocSchemaProfile` version heuristics live in this module.

# upstream: Mojo/lib/MojoParser/DocString.cpp
# upstream: Mojo/lib/KGENDialect/KGENUtils.cpp
# upstream: Mojo/lib/MojoParser/SignatureModel.cpp
"""

from std.collections import Dict, ImmSpan, List, Optional, Set, Span
from std.memory import bitcast

from mo_v4.base import CancelToken, DeclId, INVALID_RAW_ID, ModuleId, SymId, TypeId
from mo_v4.core_ir import (
    ARG_SPEC_HAS_DEFAULT,
    ARG_SPEC_IMPLICIT,
    ARG_SPEC_KWONLY,
    ARG_SPEC_NONE,
    ARG_SPEC_POSONLY,
    ARG_SPEC_SELF,
    ARG_SPEC_VARIADIC,
    ArgConvention,
    ArgSpec,
    BlockId,
    CONF_CONDITIONAL,
    CONF_EXTENSION,
    CONF_IMPLEMENTS,
    CONF_PARENT_TRAIT,
    CONSTRAINT_CONFORMS,
    CONSTRAINT_PROP,
    ConformanceSpec,
    ConstraintSpec,
    CoreDecl,
    CoreDeclKind,
    CoreDeclMeta,
    CoreImportRecord,
    CoreModule,
    CoreOp,
    CoreOpKind,
    CoreTypeKind,
    DECL_FLAG_ASYNC,
    DECL_FLAG_COMPTIME,
    DECL_FLAG_DEFAULTED_TRAIT_FN,
    DECL_FLAG_EXTERNAL,
    DECL_FLAG_IMPLICIT,
    DECL_FLAG_METHOD,
    DECL_FLAG_NONE,
    DECL_FLAG_OVERLOAD,
    DECL_FLAG_PUBLIC,
    DECL_FLAG_RAISES,
    DECL_FLAG_REGISTER_PASSABLE,
    DECL_FLAG_STATIC,
    ERROR_TYPE_ID,
    FIELD_SPEC_HAS_DEFAULT,
    FIELD_SPEC_IMPLICIT,
    FIELD_SPEC_NONE,
    FIELD_SPEC_PUBLIC,
    FieldSpec,
    IMPORT_FLAG_MODULE,
    IMPORT_FLAG_NESTED,
    IMPORT_FLAG_NONE,
    IMPORT_FLAG_PRIVATE,
    IMPORT_FLAG_RESOLVED,
    IMPORT_FLAG_WILDCARD,
    OpId,
    OriginMutability,
    OriginRecord,
    OriginRef,
    PARAM_SPEC_HAS_DEFAULT,
    PARAM_SPEC_IMPLICIT,
    PARAM_SPEC_INFERRED,
    PARAM_SPEC_KWONLY,
    PARAM_SPEC_NONE,
    PARAM_SPEC_ORIGIN_PARAM,
    PARAM_SPEC_TYPE_PARAM,
    PARAM_SPEC_VARIADIC,
    ParamExprId,
    ParamOpKind,
    ParamSpec,
    RegionId,
    TYPE_FLAG_MUT,
    TYPE_FLAG_RAISES,
    VIS_INTERNAL,
    VIS_PRIVATE,
    VIS_PUBLIC,
    ValueId,
)
from mo_v4.mojoc_base.generated import (
    BytecodeFieldDesc,
    DIALECT_ID_BUILTIN,
    DIALECT_ID_CO,
    DIALECT_ID_HLCF,
    DIALECT_ID_INTERP,
    DIALECT_ID_KGEN,
    DIALECT_ID_LIT,
    DIALECT_ID_POP,
    DIALECT_ID_UNKNOWN,
    FIELD_ATTR,
    FIELD_ATTR_ARRAY,
    FIELD_BLOB,
    FIELD_BOOL,
    FIELD_CUSTOM,
    FIELD_ENUM,
    FIELD_ENUM_ARRAY,
    FIELD_OPT_ATTR,
    FIELD_SIGNED_VARINT,
    FIELD_STRING,
    FIELD_TYPE,
    FIELD_TYPE_ARRAY,
    FIELD_VARINT,
    CoOpTag,
    HlcfOpTag,
    KgenArgConvention,
    KgenAttrTag,
    KgenCmpPredicate,
    KgenFnEffects,
    KgenOpTag,
    KgenPOC,
    KgenPassingKind,
    KgenTypeTag,
    KgenVariadicKind,
    LitAttrTag,
    LitImplicitConversionKind,
    LitOpTag,
    LitTypeConvention,
    LitTypeTag,
    PROP_DEFAULT_ATTR,
    PROP_DEFAULT_OPT_ATTR,
    PROP_ENUM_PROP,
    PROP_OPT_ATTR,
    PROP_REQ_ATTR,
    PROP_SEGMENT_SIZES,
    PROP_UNIT_ATTR,
    PopAtomicBinOp,
    PopAtomicOrdering,
    PopAttrTag,
    PopFastmathFlags,
    PopFloatLiteralBinKind,
    PopFloatLiteralCmpPred,
    PopGlobalAllocAddressSpace,
    PopIntLiteralBinKind,
    PopIntLiteralCmpPred,
    PopOpTag,
    PopTypeTag,
    co_op_tag_from_name,
    co_type_field_count,
    co_type_field_desc,
    dialect_id_from_name,
    hlcf_op_tag_from_name,
    interp_attr_field_count,
    interp_attr_field_desc,
    kgen_attr_field_count,
    kgen_attr_field_desc,
    kgen_op_tag_from_name,
    kgen_type_field_count,
    kgen_type_field_desc,
    lit_attr_field_count,
    lit_attr_field_desc,
    lit_op_tag_from_name,
    lit_type_field_count,
    lit_type_field_desc,
    op_prop_count,
    op_prop_desc,
    op_prop_index,
    pop_attr_field_count,
    pop_attr_field_desc,
    pop_op_tag_from_name,
    pop_type_field_count,
    pop_type_field_desc,
)
from mo_v4.mojoc_base.mlir_bytecode import (
    ByteSpanCursor,
    MLIRBytecodeFile,
    ParsedOpHeader,
)
from mo_v4.mojoc_base.mpkg import load_mpkg_mlir_buffer


# Free upper bits on CoreDecl.flags for mojodoc stability/deprecation metadata
# (bits 0..11 are reserved in mo_v4.core_ir.ir_ops).
comptime _DECL_FLAG_STABILITY_TRACKED: UInt32 = UInt32(1 << 12)
comptime _DECL_FLAG_STABLE: UInt32 = UInt32(1 << 13)
comptime _DECL_FLAG_DEPRECATED: UInt32 = UInt32(1 << 14)
comptime _DECL_FLAG_SYNTHETIC: UInt32 = UInt32(1 << 15)
comptime _DECL_FLAG_TRIVIAL: UInt32 = UInt32(1 << 16)
comptime _PARAM_SPEC_SYNTHETIC: UInt32 = UInt32(1 << 6)
comptime _PARAM_SPEC_POSONLY: UInt32 = UInt32(1 << 7)
comptime _ARG_SPEC_KW_VARIADIC: UInt8 = UInt8(1 << 6)

# Free bits on CoreOp.flags matching mo_v4.lifetimes.init_deinit.LIFE_FLAG_*.
comptime _OP_FLAG_CONSUME: UInt8 = UInt8(1 << 0)
comptime _OP_FLAG_EXPLICIT_DEINIT: UInt8 = UInt8(1 << 1)
comptime _OP_FLAG_NO_INIT: UInt8 = UInt8(1 << 3)
comptime _MAX_BODY_REGION_DEPTH: Int = 8

# Non-TableGen MLIR dialect IDs (local to decoder)
comptime _LOCAL_DIALECT_M: UInt8 = 100
comptime _LOCAL_DIALECT_DEBUGINFO: UInt8 = 101
comptime _LOCAL_DIALECT_LLVM: UInt8 = 102
comptime _LOCAL_DIALECT_INDEX: UInt8 = 103

# MLIR24 Builtin dialect type tags (core MLIR, not modular .td)
comptime _BUILTIN_TYPE_INTEGER: Int = 0
comptime _BUILTIN_TYPE_INDEX: Int = 1
comptime _BUILTIN_TYPE_FUNCTION: Int = 2
comptime _BUILTIN_TYPE_BF16: Int = 3
comptime _BUILTIN_TYPE_F16: Int = 4
comptime _BUILTIN_TYPE_F32: Int = 5
comptime _BUILTIN_TYPE_F64: Int = 6
comptime _BUILTIN_TYPE_F80: Int = 7
comptime _BUILTIN_TYPE_F128: Int = 8
comptime _BUILTIN_TYPE_COMPLEX: Int = 9
comptime _BUILTIN_TYPE_MEMREF: Int = 10
comptime _BUILTIN_TYPE_RANKED_TENSOR: Int = 11
comptime _BUILTIN_TYPE_NONE: Int = 12
comptime _BUILTIN_TYPE_UNRANKED_MEMREF: Int = 13
comptime _BUILTIN_TYPE_UNRANKED_TENSOR: Int = 14
comptime _BUILTIN_TYPE_TUPLE: Int = 15
comptime _BUILTIN_TYPE_VECTOR: Int = 20

# MLIR24 Builtin dialect attr tags (core MLIR, not modular .td)
comptime _BUILTIN_ATTR_ARRAY: Int = 0
comptime _BUILTIN_ATTR_DICTIONARY: Int = 1
comptime _BUILTIN_ATTR_STRING: Int = 2
comptime _BUILTIN_ATTR_STRING_WITH_TYPE: Int = 3
comptime _BUILTIN_ATTR_FLAT_SYMBOL_REF: Int = 4
comptime _BUILTIN_ATTR_SYMBOL_REF: Int = 5
comptime _BUILTIN_ATTR_TYPE: Int = 6
comptime _BUILTIN_ATTR_UNIT: Int = 7
comptime _BUILTIN_ATTR_INTEGER: Int = 8
comptime _BUILTIN_ATTR_FLOAT: Int = 9
comptime _BUILTIN_ATTR_CALL_SITE_LOC: Int = 10
comptime _BUILTIN_ATTR_FILE_LINE_COL_LOC: Int = 11
comptime _BUILTIN_ATTR_FUSED_LOC: Int = 12
comptime _BUILTIN_ATTR_FUSED_LOC_WITH_META: Int = 13
comptime _BUILTIN_ATTR_NAME_LOC: Int = 14
comptime _BUILTIN_ATTR_UNKNOWN_LOC: Int = 15
comptime _BUILTIN_ATTR_DENSE_INT_OR_FP: Int = 16
comptime _BUILTIN_ATTR_DENSE_RESOURCE: Int = 17
comptime _BUILTIN_ATTR_DENSE_ELEMENTS: Int = 18
comptime _BUILTIN_ATTR_DENSE_STRING: Int = 19
comptime _BUILTIN_ATTR_OPAQUE: Int = 20
comptime _BUILTIN_ATTR_DISTINCT: Int = 21
comptime _BUILTIN_ATTR_STRIDED_LAYOUT: Int = 22


@fieldwise_init
struct MojocLowerStats(Copyable, Movable, Writable):
    """Exact counts collected while lowering a `.mojoc` archive to `CoreModule`."""

    var packages: Int
    var modules: Int
    var structs: Int
    var enums: Int
    var unions: Int
    var traits: Int
    var extensions: Int
    var functions: Int
    var overloaded_fn_groups: Int
    var aliases: Int
    var fields: Int
    var enum_cases: Int
    var globals: Int
    var imports: Int
    var params: Int
    var args: Int
    var constraints: Int
    var conformances: Int
    var conditional_conformances: Int
    var trait_parents: Int
    var raising_functions: Int
    var async_functions: Int
    var static_functions: Int
    var implicit_functions: Int
    var ops: Int
    var regions: Int
    var blocks: Int
    var values: Int
    var attrs_decoded: Int
    var types_decoded: Int
    var alias_types_preserved: Int
    var skipped_body_ops: Int
    var decode_warnings: Int

    def __init__(out self):
        self.packages = 0
        self.modules = 0
        self.structs = 0
        self.enums = 0
        self.unions = 0
        self.traits = 0
        self.extensions = 0
        self.functions = 0
        self.overloaded_fn_groups = 0
        self.aliases = 0
        self.fields = 0
        self.enum_cases = 0
        self.globals = 0
        self.imports = 0
        self.params = 0
        self.args = 0
        self.constraints = 0
        self.conformances = 0
        self.conditional_conformances = 0
        self.trait_parents = 0
        self.raising_functions = 0
        self.async_functions = 0
        self.static_functions = 0
        self.implicit_functions = 0
        self.ops = 0
        self.regions = 0
        self.blocks = 0
        self.values = 0
        self.attrs_decoded = 0
        self.types_decoded = 0
        self.alias_types_preserved = 0
        self.skipped_body_ops = 0
        self.decode_warnings = 0

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "MojocLowerStats(packages=",
            self.packages,
            ", modules=",
            self.modules,
            ", structs=",
            self.structs,
            ", enums=",
            self.enums,
            ", unions=",
            self.unions,
            ", traits=",
            self.traits,
            ", extensions=",
            self.extensions,
            ", functions=",
            self.functions,
            ", overloaded_fn_groups=",
            self.overloaded_fn_groups,
            ", aliases=",
            self.aliases,
            ", fields=",
            self.fields,
            ", imports=",
            self.imports,
            ", params=",
            self.params,
            ", args=",
            self.args,
            ", constraints=",
            self.constraints,
            ", conformances=",
            self.conformances,
            ", conditional_conformances=",
            self.conditional_conformances,
            ", trait_parents=",
            self.trait_parents,
            ", raising_functions=",
            self.raising_functions,
            ", ops=",
            self.ops,
            ", regions=",
            self.regions,
            ", blocks=",
            self.blocks,
            ", attrs_decoded=",
            self.attrs_decoded,
            ", types_decoded=",
            self.types_decoded,
            ", warnings=",
            self.decode_warnings,
            ")",
        )


@fieldwise_init
struct _SliceIdx(Equatable, TrivialRegisterPassable):
    var start: UInt32
    var count: UInt32

    @staticmethod
    def empty() -> Self:
        return Self(0, 0)


@fieldwise_init
struct _DecodedFieldValue(Copyable, Movable):
    """Generic decoded value for one TableGen `BytecodeFieldDesc` entry."""

    var kind: UInt8
    var int_val: Int64
    var bool_val: Bool
    var ref_idx: Int32  # attr_idx, type_idx, string_idx, or -1 if absent
    var present: Bool
    var list_span: _SliceIdx  # into u32_pool (for arrays / pairs)
    var word_span: _SliceIdx  # into u64_pool (for APInt words / custom payloads)

    @staticmethod
    def empty() -> Self:
        return Self(0, 0, False, -1, False, _SliceIdx.empty(), _SliceIdx.empty())


@fieldwise_init
struct _DecodedRecord(Copyable, Movable):
    """Decoded MLIR attr or type record backed by flat field pool."""

    var state: UInt8  # 0=undecoded, 1=decoding, 2=decoded, 3=asm/failed
    var dialect_id: UInt8
    var tag: Int
    var field_start: UInt32
    var field_count: UInt32
    var str_sym: SymId
    var aux_i64: Int64
    var aux_u32: UInt32
    var aux_list0: _SliceIdx
    var aux_list1: _SliceIdx
    var aux_list2: _SliceIdx

    @staticmethod
    def empty() -> Self:
        return Self(
            0,
            DIALECT_ID_UNKNOWN,
            -1,
            0,
            0,
            SymId.INVALID,
            0,
            0,
            _SliceIdx.empty(),
            _SliceIdx.empty(),
            _SliceIdx.empty(),
        )


@fieldwise_init
struct _DecodedProps(Copyable, Movable):
    """Schema-driven ODS property slots for a single MLIR op instance."""

    var attr_idxs: List[Int32]
    var enum_vals: List[Int64]
    var present: List[Bool]

    @staticmethod
    def empty() -> Self:
        return Self(List[Int32](), List[Int64](), List[Bool]())

    def get_attr(self, op_name: StaticString, prop_name: StaticString) -> Int:
        var idx = op_prop_index(op_name, prop_name)
        if idx < 0 or idx >= len(self.attr_idxs):
            return -1
        if not self.present[idx]:
            return -1
        return Int(self.attr_idxs[idx])

    def has_prop(self, op_name: StaticString, prop_name: StaticString) -> Bool:
        var idx = op_prop_index(op_name, prop_name)
        if idx < 0 or idx >= len(self.present):
            return False
        return self.present[idx]

    def get_enum(
        self, op_name: StaticString, prop_name: StaticString, default_val: Int = 0
    ) -> Int:
        var idx = op_prop_index(op_name, prop_name)
        if idx < 0 or idx >= len(self.enum_vals):
            return default_val
        if not self.present[idx]:
            return default_val
        return Int(self.enum_vals[idx])


def _read_props_for_op(
    op_name: StaticString, mut c: ByteSpanCursor[_]
) raises -> _DecodedProps:
    """Decode ODS properties strictly in generated MLIR24 order."""
    var n = op_prop_count(op_name)
    var attrs = List[Int32](capacity=n)
    var enums = List[Int64](capacity=n)
    var pres = List[Bool](capacity=n)
    for i in range(n):
        var desc = op_prop_desc(op_name, i)
        if desc.kind == PROP_REQ_ATTR:
            var a = c.read_varint()
            attrs.append(Int32(a))
            enums.append(0)
            pres.append(True)
        elif (
            desc.kind == PROP_OPT_ATTR
            or desc.kind == PROP_UNIT_ATTR
            or desc.kind == PROP_DEFAULT_ATTR
            or desc.kind == PROP_DEFAULT_OPT_ATTR
        ):
            var a: UInt64
            var p: Bool
            a, p = c.read_varint_with_flag()
            attrs.append(Int32(a) if p else Int32(-1))
            enums.append(0)
            pres.append(p)
        elif desc.kind == PROP_ENUM_PROP:
            var ev = c.read_varint()
            attrs.append(-1)
            enums.append(Int64(ev))
            pres.append(True)
        elif desc.kind == PROP_SEGMENT_SIZES:
            # DenseI32ArrayAttr inline segment sizes: count + raw bytes or blob
            if c.remaining() > 0:
                var _b = c.read_blob()
                _ = _b
            attrs.append(-1)
            enums.append(0)
            pres.append(False)
        else:
            if c.remaining() > 0:
                _ = c.read_varint()
            attrs.append(-1)
            enums.append(0)
            pres.append(False)
    return _DecodedProps(attrs^, enums^, pres^)


def _map_dialect_id(name: StringSpan[_]) -> UInt8:
    var id = dialect_id_from_name(name)
    if id != DIALECT_ID_UNKNOWN:
        return id
    if name == "M":
        return _LOCAL_DIALECT_M
    if name == "debuginfo":
        return _LOCAL_DIALECT_DEBUGINFO
    if name == "llvm":
        return _LOCAL_DIALECT_LLVM
    if name == "index":
        return _LOCAL_DIALECT_INDEX
    return DIALECT_ID_UNKNOWN


def _demangle_param_name(raw: StringSpan[_]) -> String:
    """Strip internal compiler backtick suffix (e.g. `T`0` -> `T`)."""
    var bytes = raw.as_bytes()
    for i in range(len(bytes)):
        if bytes[i] == UInt8(ord("`")):
            return String(raw[byte=0:i])
    return String(raw)


def _demangle_fn_name(raw: StringSpan[_]) -> String:
    """Extract user-visible function name before signature mangling delimiters."""
    var bytes = raw.as_bytes()
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == UInt8(ord("(")) or b == UInt8(ord("[")):
            return String(raw[byte=0:i])
    return String(raw)


def _is_closure_trait_name(name: StringSpan[_]) -> Bool:
    return (
        name == "##__mojo_closure__##"
        or name == "##__mojo_closure_imm__##"
        or name == "##__mojo_closure_mut__##"
        or name == "##__mojo_closure_deinit__##"
    )


def _is_ident_byte(b: UInt8) -> Bool:
    return (
        (b >= UInt8(ord("a")) and b <= UInt8(ord("z")))
        or (b >= UInt8(ord("A")) and b <= UInt8(ord("Z")))
        or (b >= UInt8(ord("0")) and b <= UInt8(ord("9")))
        or b == UInt8(ord("_"))
    )


def prune_supertraits_with_ancestors(
    fqs: List[String],
    names: List[String],
    decls: List[DeclId],
    trait_ancestors: Dict[String, Set[String]],
) -> Tuple[List[String], List[DeclId]]:
    """Deduplicate traits, drop strict transitive ancestors and AnyType (cycle-safe)."""
    var uniq_fqs = List[String]()
    var uniq_names = List[String]()
    var uniq_decls = List[DeclId]()
    var seen = Set[String]()
    for i in range(len(names)):
        var key = fqs[i] if fqs[i].byte_length() > 0 else names[i]
        if key in seen:
            continue
        seen.add(key)
        uniq_fqs.append(fqs[i])
        uniq_names.append(names[i])
        uniq_decls.append(decls[i])

    var n = len(uniq_names)
    if n <= 1:
        return (uniq_names^, uniq_decls^)

    var has_non_anytype = False
    for i in range(n):
        if uniq_names[i] != "AnyType":
            has_non_anytype = True
            break

    var dropped = List[Bool](capacity=n)
    for _ in range(n):
        dropped.append(False)

    if has_non_anytype:
        for i in range(n):
            if uniq_names[i] == "AnyType":
                dropped[i] = True

    for i in range(n):
        if dropped[i] or uniq_fqs[i].byte_length() == 0:
            continue
        if case .some(ref anc_i) = trait_ancestors.find(uniq_fqs[i]):
            for j in range(n):
                if i == j or dropped[j] or uniq_fqs[j].byte_length() == 0:
                    continue
                if uniq_fqs[j] in anc_i:
                    var mutual = False
                    if case .some(ref anc_j) = trait_ancestors.find(uniq_fqs[j]):
                        if uniq_fqs[i] in anc_j:
                            mutual = True
                    if not mutual:
                        dropped[j] = True

    var kept_names = List[String]()
    var kept_decls = List[DeclId]()
    for i in range(n):
        if not dropped[i]:
            kept_names.append(uniq_names[i])
            kept_decls.append(uniq_decls[i])

    if len(kept_names) == 0:
        for i in range(n):
            if has_non_anytype and uniq_names[i] == "AnyType":
                continue
            kept_names.append(uniq_names[i])
            kept_decls.append(uniq_decls[i])
    return (kept_names^, kept_decls^)


struct ExternalDeclSeed(Copyable, Movable):
    """Lightweight metadata stub for a cross-package declaration (e.g. `std.*`)."""

    var kind: CoreDeclKind
    var name: String
    var qualified_name: String
    var module_fq: String
    var visibility: UInt8
    var flags: UInt32

    def __init__(
        out self,
        kind: CoreDeclKind,
        var name: String,
        var qualified_name: String,
        var module_fq: String,
        visibility: UInt8,
        flags: UInt32,
    ):
        self.kind = kind
        self.name = name^
        self.qualified_name = qualified_name^
        self.module_fq = module_fq^
        self.visibility = visibility
        self.flags = flags


struct ExternalSymbolSeed(Copyable, Movable):
    """Seed tables built from an already-lowered `CoreModule` (typically `std`).

    Passed into `lower_mojoc_to_core_ir(..., external_seed=...)` when lowering
    third-party `.mojoc` archives that contain zero local `std.*` stub decls.
    Matching references lazily materialize minimal `DECL_FLAG_EXTERNAL` stub
    `CoreDecl`s inside the lowered `CoreModule` (avoiding `DeclId` collisions
    and keeping the lowered module self-contained), which `merge_core_module_into`
    then links back to the real `dst` declarations.
    """

    var decls: List[ExternalDeclSeed]
    var sym_to_seed: Dict[String, Int]
    var alias_fq_to_seed: Dict[String, Int]
    var alias_leaf_to_seed: Dict[String, Int]
    var trait_ancestors: Dict[String, Set[String]]

    def __init__(out self):
        self.decls = List[ExternalDeclSeed]()
        self.sym_to_seed = Dict[String, Int]()
        self.alias_fq_to_seed = Dict[String, Int]()
        self.alias_leaf_to_seed = Dict[String, Int]()
        self.trait_ancestors = Dict[String, Set[String]]()

    @always_inline
    def is_empty(self) -> Bool:
        return len(self.decls) == 0


def build_external_symbol_seed(dst: CoreModule) -> ExternalSymbolSeed:
    """Index unambiguous non-external declarations and trait hierarchy from `dst`.

    Guards `d.type_id.is_valid()` whenever inspecting `type_id`, skips
    `EXTENSION` declarations (e.g. `extension mojn.types.sink.extension:String`
    or `std` extensions with `type_id=INVALID_RAW_ID`), and skips ambiguous
    overloaded `FN` groups so seed lookups remain deterministic and unambiguous.
    """
    var seed = ExternalSymbolSeed()

    # Pre-count FN and non-FN qualified names to exclude ambiguous groups.
    var fn_counts = Dict[String, Int]()
    var non_fn_counts = Dict[String, Int]()
    for i in range(len(dst.decls)):
        var d = dst.decls[i]
        if (d.flags & DECL_FLAG_EXTERNAL) != UInt32(0):
            continue
        if d.kind == CoreDeclKind.EXTENSION or d.kind == CoreDeclKind.FIELD:
            continue
        var fq = dst.resolve_str(d.qualified_name)
        if fq.byte_length() == 0:
            continue
        if d.kind == CoreDeclKind.FN:
            var prev = 0
            if case .some(c) = fn_counts.find(fq):
                prev = c
            fn_counts[fq] = prev + 1
        else:
            var prev = 0
            if case .some(c) = non_fn_counts.find(fq):
                prev = c
            non_fn_counts[fq] = prev + 1

    # Prefer top-level public aliases for leaf lookup (e.g. `Int` -> `std.builtin.int.Int`).
    var leaf_prio = Dict[String, Int]()
    for i in range(len(dst.decls)):
        var d = dst.decls[i]
        if (d.flags & DECL_FLAG_EXTERNAL) != UInt32(0):
            continue
        if d.kind == CoreDeclKind.EXTENSION or d.kind == CoreDeclKind.FIELD:
            continue
        var fq = dst.resolve_str(d.qualified_name)
        if fq.byte_length() == 0:
            continue
        if d.kind == CoreDeclKind.FN:
            var fc = 0
            if case .some(c) = fn_counts.find(fq):
                fc = c
            if fc != 1:
                continue
        else:
            var nc = 0
            if case .some(c) = non_fn_counts.find(fq):
                nc = c
            if nc != 1:
                continue
        var name = dst.resolve_str(d.name)
        var mod_fq = String("")
        if d.module_id.is_valid() and Int(d.module_id.raw) < len(dst.modules):
            mod_fq = dst.resolve_str(dst.modules[Int(d.module_id.raw)].qualified_name)
        var idx = len(seed.decls)
        seed.decls.append(
            ExternalDeclSeed(
                kind=d.kind,
                name=name.copy(),
                qualified_name=fq.copy(),
                module_fq=mod_fq^,
                visibility=d.visibility,
                flags=d.flags,
            )
        )
        seed.sym_to_seed[fq] = idx
        if d.kind == CoreDeclKind.ALIAS:
            seed.alias_fq_to_seed[fq] = idx
            if name.byte_length() > 0:
                var prio = 0
                if not d.parent_decl.is_valid():
                    prio += 2
                if d.visibility == VIS_PUBLIC:
                    prio += 1
                var cur_prio = -1
                if case .some(p) = leaf_prio.find(name):
                    cur_prio = p
                if prio > cur_prio:
                    leaf_prio[name] = prio
                    seed.alias_leaf_to_seed[name] = idx

    # Build cycle-safe transitive parent trait sets from `dst.conformances`.
    var direct_parents = Dict[String, List[String]]()
    var trait_fqs = List[String]()
    for i in range(len(dst.conformances)):
        var cf = dst.conformances[i]
        if cf.kind != CONF_PARENT_TRAIT:
            continue
        if not cf.subject_decl.is_valid() or not cf.trait_decl.is_valid():
            continue
        var s_raw = Int(cf.subject_decl.raw)
        var t_raw = Int(cf.trait_decl.raw)
        if s_raw >= len(dst.decls) or t_raw >= len(dst.decls):
            continue
        var sd = dst.decls[s_raw]
        var td = dst.decls[t_raw]
        if sd.kind != CoreDeclKind.TRAIT or td.kind != CoreDeclKind.TRAIT:
            continue
        var sfq = dst.resolve_str(sd.qualified_name)
        var tfq = dst.resolve_str(td.qualified_name)
        if sfq.byte_length() == 0 or tfq.byte_length() == 0 or sfq == tfq:
            continue
        if case .some(ref ps) = direct_parents.find(sfq):
            var found = False
            for j in range(len(ps)):
                if ps[j] == tfq:
                    found = True
                    break
            if not found:
                var copy_ps = ps.copy()
                copy_ps.append(tfq^)
                direct_parents[sfq] = copy_ps^
        else:
            var new_ps = List[String]()
            new_ps.append(tfq^)
            trait_fqs.append(sfq.copy())
            direct_parents[sfq] = new_ps^

    for ti in range(len(trait_fqs)):
        var tfq = trait_fqs[ti]
        var anc = Set[String]()
        var work = List[String]()
        if case .some(ref dps) = direct_parents.find(tfq):
            for pi in range(len(dps)):
                work.append(dps[pi])
        while len(work) > 0:
            var cur = work.pop()
            if cur == tfq or cur in anc:
                continue
            anc.add(cur.copy())
            if case .some(ref nexts) = direct_parents.find(cur):
                for ni in range(len(nexts)):
                    var nx = nexts[ni]
                    if nx != tfq and nx not in anc:
                        work.append(nx)
        seed.trait_ancestors[tfq] = anc^

    return seed^


def resolve_implicit_origin_name(
    param_scopes: List[List[String]], scope_depth: Int, index: Int
) -> String:
    """Resolve `ImplicitOriginRefAttr(depth, index)` and strip trailing `._mlir_origin`.

    Returns `""` cleanly on out-of-range coordinates so callers emit `debruijn(depth, index)`.
    """
    if scope_depth < 0 or index < 0:
        return String("")
    var n_scopes = len(param_scopes)
    var target = n_scopes - 1 - scope_depth
    if target < 0 or target >= n_scopes:
        return String("")
    ref sc = param_scopes[target]
    if index >= len(sc):
        return String("")
    var raw = sc[index]
    if raw.byte_length() == 0:
        return String("")
    var sfx = "._mlir_origin"
    if raw.endswith(sfx):
        return String(raw[byte = 0 : raw.byte_length() - sfx.byte_length()])
    return raw^


def resolve_debruijn_name(
    param_scopes: List[List[String]], scope_depth: Int, index: Int
) -> String:
    """Resolve a KGEN De Bruijn `(scope_depth, index)` against active `param_scopes`.

    Returns `""` cleanly on negative or out-of-range coordinates so callers
    emit `debruijn(depth, index)` instead of fabricating a `param_ref`.
    """
    if scope_depth < 0 or index < 0:
        return String("")
    var n_scopes = len(param_scopes)
    var target = n_scopes - 1 - scope_depth
    if target < 0 or target >= n_scopes:
        return String("")
    ref sc = param_scopes[target]
    if index >= len(sc):
        return String("")
    var nm = sc[index]
    if nm.byte_length() == 0:
        return String("")
    var bytes = nm.as_bytes()
    for bi in range(len(bytes)):
        if bytes[bi] == UInt8(ord(".")):
            return String(nm[byte = bi + 1 :])
    return nm^


def lower_param_index_ref_attr(
    mut mod: CoreModule,
    param_scopes: List[List[String]],
    scope_depth: Int64,
    index: Int64,
) -> ParamExprId:
    """Lower `PARAM_INDEX_REF_ATTR(scope_depth, index)` without wrapping negative varints."""
    if (
        scope_depth < 0
        or index < 0
        or scope_depth > 0xFFFF_FFFF
        or index > 0xFFFF_FFFF
    ):
        return ParamExprId.INVALID
    var rname = resolve_debruijn_name(
        param_scopes, Int(scope_depth), Int(index)
    )
    if rname.byte_length() > 0:
        return mod.param_exprs.param_ref(
            DeclId.INVALID, mod.intern_str(rname)
        )
    return mod.param_exprs.debruijn(UInt32(scope_depth), UInt32(index))


def _pow_lhs_needs_parens(op: ParamOpKind, is_neg: Bool) -> Bool:
    """True when the LHS of right-associative `**` must be parenthesized."""
    if is_neg:
        return True
    if (
        op == ParamOpKind.POW
        or op == ParamOpKind.NEG
        or op == ParamOpKind.POS
        or op == ParamOpKind.BIT_NOT
        or op == ParamOpKind.NOT
    ):
        return True
    return (
        op == ParamOpKind.ADD
        or op == ParamOpKind.SUB
        or op == ParamOpKind.MUL
        or op == ParamOpKind.DIV
        or op == ParamOpKind.FLOOR_DIV
        or op == ParamOpKind.MOD
        or op == ParamOpKind.BIT_AND
        or op == ParamOpKind.BIT_OR
        or op == ParamOpKind.BIT_XOR
        or op == ParamOpKind.SHL
        or op == ParamOpKind.SHR
        or op == ParamOpKind.LOG_AND
        or op == ParamOpKind.LOG_OR
        or op == ParamOpKind.EQ
        or op == ParamOpKind.NE
        or op == ParamOpKind.LT
        or op == ParamOpKind.LE
        or op == ParamOpKind.GT
        or op == ParamOpKind.GE
        or op == ParamOpKind.SELECT
    )


def _pow_rhs_needs_parens(op: ParamOpKind) -> Bool:
    """True when the RHS of right-associative `**` must be parenthesized."""
    if op == ParamOpKind.NOT:
        return True
    return (
        op == ParamOpKind.ADD
        or op == ParamOpKind.SUB
        or op == ParamOpKind.MUL
        or op == ParamOpKind.DIV
        or op == ParamOpKind.FLOOR_DIV
        or op == ParamOpKind.MOD
        or op == ParamOpKind.BIT_AND
        or op == ParamOpKind.BIT_OR
        or op == ParamOpKind.BIT_XOR
        or op == ParamOpKind.SHL
        or op == ParamOpKind.SHR
        or op == ParamOpKind.LOG_AND
        or op == ParamOpKind.LOG_OR
        or op == ParamOpKind.EQ
        or op == ParamOpKind.NE
        or op == ParamOpKind.LT
        or op == ParamOpKind.LE
        or op == ParamOpKind.GT
        or op == ParamOpKind.GE
        or op == ParamOpKind.SELECT
    )


def _read_u32_list(
    mut c: ByteSpanCursor[_], mut pool: List[UInt32]
) raises -> _SliceIdx:
    var n_u = c.read_varint()
    if n_u > UInt64(c.remaining()):
        raise Error("MLIR bytecode: list count exceeds remaining bytes")
    var n = Int(n_u)
    var start = UInt32(len(pool))
    for _ in range(n):
        pool.append(UInt32(c.read_varint()))
    return _SliceIdx(start, UInt32(n))


def _read_signed_shape(
    mut c: ByteSpanCursor[_], mut pool: List[UInt64]
) raises -> _SliceIdx:
    var n_u = c.read_varint()
    if n_u > UInt64(c.remaining()):
        raise Error("MLIR bytecode: shape rank exceeds remaining bytes")
    var n = Int(n_u)
    var start = UInt32(len(pool))
    for _ in range(n):
        pool.append(UInt64(c.read_signed_varint()))
    return _SliceIdx(start, UInt32(n))


def _read_pair_list(
    mut c: ByteSpanCursor[_], mut pool: List[UInt32]
) raises -> _SliceIdx:
    var n_u = c.read_varint()
    if n_u > UInt64(c.remaining()):
        raise Error("MLIR bytecode: pair list count exceeds remaining bytes")
    var n = Int(n_u)
    var start = UInt32(len(pool))
    for _ in range(n):
        pool.append(UInt32(c.read_varint()))
        pool.append(UInt32(c.read_varint()))
    return _SliceIdx(start, UInt32(n * 2))


def _read_asm_string(
    mut c: ByteSpanCursor[_], mut mod: CoreModule
) raises -> SymId:
    var rem = c.remaining()
    if rem <= 0:
        return mod.intern_str("")
    var sp = c.read_bytes_span(rem)
    var end = len(sp)
    while end > 0 and sp[end - 1] == 0:
        end -= 1
    return mod.intern_str(String(from_utf8=sp[0:end]))


def _dtype_name(code: UInt8) -> StaticString:
    """Exact Modular v1.3.0 KGENDType enum byte value -> display name."""
    if code == 1:
        return "DType.bool"
    if code == 3:
        return "DType.int"
    if code == 4:
        return "DType.uint"
    if code == 79:
        return "DType.float16"
    if code == 80:
        return "DType.bfloat16"
    if code == 81:
        return "DType.float32"
    if code == 82:
        return "DType.float64"
    if code == 134:
        return "DType.uint8"
    if code == 135:
        return "DType.int8"
    if code == 136:
        return "DType.uint16"
    if code == 137:
        return "DType.int16"
    if code == 138:
        return "DType.uint32"
    if code == 139:
        return "DType.int32"
    if code == 140:
        return "DType.uint64"
    if code == 141:
        return "DType.int64"
    if code == 142:
        return "DType.uint128"
    if code == 143:
        return "DType.int128"
    if code == 144:
        return "DType.uint256"
    if code == 145:
        return "DType.int256"
    return "DType.invalid"


def _scalar_dtype_alias_name(code: UInt8) -> StaticString:
    """Map concrete scalar `SIMD[dtype, 1]` DType byte -> Mojo alias name."""
    if code == 1:
        return "Bool"
    if code == 3:
        return "Int"
    if code == 4:
        return "UInt"
    if code == 79:
        return "Float16"
    if code == 80:
        return "BFloat16"
    if code == 81:
        return "Float32"
    if code == 82:
        return "Float64"
    if code == 134:
        return "UInt8"
    if code == 135:
        return "Int8"
    if code == 136:
        return "UInt16"
    if code == 137:
        return "Int16"
    if code == 138:
        return "UInt32"
    if code == 139:
        return "Int32"
    if code == 140:
        return "UInt64"
    if code == 141:
        return "Int64"
    if code == 142:
        return "UInt128"
    if code == 143:
        return "Int128"
    if code == 144:
        return "UInt256"
    if code == 145:
        return "Int256"
    return ""


def _is_int_dtype_code(code: UInt8) -> Bool:
    return code == 3 or code == 4 or (code >= 134 and code <= 145)


def _map_arg_convention(raw_code: Int) -> ArgConvention:
    if (
        raw_code == KgenArgConvention.IMM_REG
        or raw_code == KgenArgConvention.IMM_MEM
        or raw_code == KgenArgConvention.PACK_IMM_MEM
    ):
        return ArgConvention.READ
    if raw_code == KgenArgConvention.MUT or raw_code == KgenArgConvention.PACK_MUT:
        return ArgConvention.MUT
    if (
        raw_code == KgenArgConvention.OWNED_REG
        or raw_code == KgenArgConvention.OWNED_MEM
        or raw_code == KgenArgConvention.PACK_OWNED_MEM
    ):
        return ArgConvention.VAR
    if raw_code == KgenArgConvention.DEINIT_MEM:
        return ArgConvention.DEINIT
    if raw_code == KgenArgConvention.REF:
        return ArgConvention.REF
    if raw_code == KgenArgConvention.MUT_REF:
        return ArgConvention.MUT_REF
    if raw_code == KgenArgConvention.BY_REF_RESULT:
        return ArgConvention.OUT
    return ArgConvention.READ


def _is_by_ref_error_conv(raw_code: Int) -> Bool:
    return raw_code == KgenArgConvention.BY_REF_ERROR


def _is_by_ref_result_conv(raw_code: Int) -> Bool:
    return raw_code == KgenArgConvention.BY_REF_RESULT


def _map_core_op_kind(dialect_id: UInt8, full_name: StringSpan[_]) -> CoreOpKind:
    """Map an MLIR `(dialect_id, full_name)` pair onto `CoreOpKind` via generated op tags."""
    if dialect_id == DIALECT_ID_BUILTIN:
        if full_name == "builtin.module":
            return CoreOpKind.BUILTIN_MODULE
        return CoreOpKind.UNKNOWN_OP
    if dialect_id == DIALECT_ID_LIT:
        var t = lit_op_tag_from_name(full_name)
        if t == LitOpTag.FN:
            return CoreOpKind.LIT_FN
        if t == LitOpTag.STRUCT_DECL:
            return CoreOpKind.LIT_STRUCT
        if t == LitOpTag.TRAIT_DECL:
            return CoreOpKind.LIT_TRAIT
        if t == LitOpTag.ALIAS_DECL:
            return CoreOpKind.LIT_ALIAS
        if t == LitOpTag.VAR_DECL:
            return CoreOpKind.LIT_ALLOCA
        if t == LitOpTag.EXTENSION_DECL:
            return CoreOpKind.LIT_EXTENSION
        if t == LitOpTag.CALL or t == LitOpTag.CALL_INDIRECT or t == LitOpTag.ASYNC_CALL:
            return CoreOpKind.LIT_CALL
        if (
            t == LitOpTag.REF_IMMUT
            or t == LitOpTag.REF_UPCAST
            or t == LitOpTag.REF_STRUCT_GER
            or t == LitOpTag.REF_FROM_POINTER
            or t == LitOpTag.REF_FROM_KGEN_PTR
            or t == LitOpTag.REF_TO_POINTER
            or t == LitOpTag.REF_UNION_CAST
            or t == LitOpTag.REF_PACK_CREATE
            or t == LitOpTag.REF_PACK_EXTRACT
            or t == LitOpTag.REF_PACK_CONCAT
        ):
            return CoreOpKind.LIT_REF
        if t == LitOpTag.REF_LOAD or t == LitOpTag.LOAD_CONSUME:
            return CoreOpKind.LIT_LOAD
        if t == LitOpTag.REF_STORE or t == LitOpTag.MATERIALIZE_INTO:
            return CoreOpKind.LIT_STORE
        if t == LitOpTag.RETURN or t == LitOpTag.ERROR_RETURN:
            return CoreOpKind.LIT_RETURN
        if t == LitOpTag.LOOP_YIELD or t == LitOpTag.TRY_YIELD:
            return CoreOpKind.LIT_YIELD
        if t == LitOpTag.RAISE or t == LitOpTag.TRY_RAISE:
            return CoreOpKind.HLCF_RAISE
        if t == LitOpTag.TRY:
            return CoreOpKind.HLCF_TRY
        if t == LitOpTag.STRUCT_EXTRACT:
            return CoreOpKind.LIT_GETATTR
        if t == LitOpTag.STRUCT_INSERT:
            return CoreOpKind.LIT_SETATTR
        if t == LitOpTag.BREAK or t == LitOpTag.LOOP_BREAK_ELSE:
            return CoreOpKind.HLCF_BREAK
        if t == LitOpTag.CONTINUE or t == LitOpTag.LOOP_CONTINUE:
            return CoreOpKind.HLCF_CONTINUE
        if t == LitOpTag.LOOP:
            return CoreOpKind.HLCF_RUNTIME_FOR
        if t == LitOpTag.OWNERSHIP_MARK_DESTROYED or t == LitOpTag.OWNERSHIP_MARK_CONSUMED:
            return CoreOpKind.LIT_DROP
        if (
            t == LitOpTag.MOJO_VERSION_MAJOR
            or t == LitOpTag.MOJO_VERSION_MINOR
            or t == LitOpTag.MOJO_VERSION_PATCH
        ):
            return CoreOpKind.BUILTIN_CONST
        return CoreOpKind.UNKNOWN_OP
    if dialect_id == DIALECT_ID_KGEN:
        var t = kgen_op_tag_from_name(full_name)
        if t == KgenOpTag.PARAM_CONSTANT:
            return CoreOpKind.KGEN_PARAM_CONSTANT
        if t == KgenOpTag.PARAM_APPLY:
            return CoreOpKind.KGEN_PARAM_APPLY
        if t == KgenOpTag.CALL_PARAM:
            return CoreOpKind.KGEN_PARAM_CALL
        if t == KgenOpTag.PARAM_ASSERT:
            return CoreOpKind.KGEN_PARAM_ASSERT
        if t == KgenOpTag.PARAM_DECLARE:
            return CoreOpKind.KGEN_PARAM_DECL_REF
        if t == KgenOpTag.PARAM_MATERIALIZE:
            return CoreOpKind.KGEN_PARAM_CONSTANT
        if t == KgenOpTag.CALL or t == KgenOpTag.CALL_INDIRECT:
            return CoreOpKind.LIT_CALL
        if t == KgenOpTag.STRUCT_EXTRACT or t == KgenOpTag.STRUCT_GEP:
            return CoreOpKind.LIT_GETATTR
        if t == KgenOpTag.STRUCT_REPLACE or t == KgenOpTag.STRUCT_CREATE:
            return CoreOpKind.LIT_SETATTR
        return CoreOpKind.UNKNOWN_OP
    if dialect_id == DIALECT_ID_HLCF:
        var t = hlcf_op_tag_from_name(full_name)
        if t == HlcfOpTag.COMPTIME_IF:
            return CoreOpKind.HLCF_COMPTIME_IF
        if t == HlcfOpTag.COMPTIME_FOR:
            return CoreOpKind.HLCF_COMPTIME_FOR
        if t == HlcfOpTag.MATCH:
            return CoreOpKind.HLCF_COMPTIME_MATCH
        if t == HlcfOpTag.IF:
            return CoreOpKind.HLCF_RUNTIME_IF
        if t == HlcfOpTag.FOR:
            return CoreOpKind.HLCF_RUNTIME_FOR
        if t == HlcfOpTag.LOOP:
            return CoreOpKind.HLCF_RUNTIME_WHILE
        if t == HlcfOpTag.BREAK or t == HlcfOpTag.COMPTIME_FOR_BREAK:
            return CoreOpKind.HLCF_BREAK
        if t == HlcfOpTag.CONTINUE or t == HlcfOpTag.COMPTIME_FOR_CONTINUE:
            return CoreOpKind.HLCF_CONTINUE
        if t == HlcfOpTag.RETURN:
            return CoreOpKind.LIT_RETURN
        if t == HlcfOpTag.YIELD or t == HlcfOpTag.COMPTIME_YIELD or t == HlcfOpTag.IF_ELIFCOND_YIELD:
            return CoreOpKind.LIT_YIELD
        return CoreOpKind.UNKNOWN_OP
    if dialect_id == DIALECT_ID_POP:
        var t = pop_op_tag_from_name(full_name)
        if t == PopOpTag.ADD:
            return CoreOpKind.POP_ADD
        if t == PopOpTag.SUB:
            return CoreOpKind.POP_SUB
        if t == PopOpTag.MUL:
            return CoreOpKind.POP_MUL
        if t == PopOpTag.DIV:
            return CoreOpKind.POP_DIV
        if t == PopOpTag.REM:
            return CoreOpKind.POP_REM
        if t == PopOpTag.CMP:
            return CoreOpKind.POP_CMP
        if t == PopOpTag.CAST or t == PopOpTag.CAST_TO_BUILTIN or t == PopOpTag.CAST_FROM_BUILTIN:
            return CoreOpKind.POP_CAST
        if t == PopOpTag.BITCAST or t == PopOpTag.POINTER_BITCAST:
            return CoreOpKind.POP_BITCAST
        if t == PopOpTag.LOAD:
            return CoreOpKind.POP_LOAD
        if t == PopOpTag.STORE:
            return CoreOpKind.POP_STORE
        if t == PopOpTag.EXTERNAL_CALL or t == PopOpTag.CALL_LLVM_INTRINSIC:
            return CoreOpKind.POP_CALL
        if t == PopOpTag.SIMD_SHUFFLE:
            return CoreOpKind.POP_SHUFFLE
        if t != PopOpTag.INVALID:
            return CoreOpKind.POP_GENERIC
        return CoreOpKind.UNKNOWN_OP
    if dialect_id == DIALECT_ID_CO:
        var t = co_op_tag_from_name(full_name)
        if t == CoOpTag.SUSPEND or t == CoOpTag.SUSPEND_END:
            return CoreOpKind.CO_SUSPEND
        if t == CoOpTag.RESUME:
            return CoreOpKind.CO_RESUME
        if t == CoOpTag.AWAIT:
            return CoreOpKind.CO_AWAIT
        if t != CoOpTag.INVALID:
            return CoreOpKind.CO_GENERIC
        return CoreOpKind.UNKNOWN_OP
    if dialect_id == DIALECT_ID_INTERP:
        return CoreOpKind.INTERP_GENERIC
    return CoreOpKind.UNKNOWN_OP


struct _DecodedOpNode(Copyable, Movable):
    """Lightweight pre-pass AST node for a container/declaration op in `kIR`."""

    var op_name_idx: Int
    var dialect_id: UInt8
    var op_full_name: String
    var op_header_offset: Int
    var prop_idx: Int
    var region_start: Int
    var region_len: Int
    var num_regions: Int
    var is_isolated: Bool
    var props: _DecodedProps
    var ml_sym: String
    var user_name: String
    var visibility: UInt8
    var is_enum: Bool
    var is_union: Bool
    var is_synthetic: Bool
    var is_static: Bool
    var is_implicit: Bool
    var is_external: Bool
    var is_namespace: Bool
    var convention: Int
    var module_id: ModuleId
    var decl_id: DeclId
    var parent_decl: DeclId
    var qualified_name: String
    var owner_fq: String
    var owner_kind: CoreDeclKind
    var children: List[Int]

    def __init__(out self):
        self.op_name_idx = -1
        self.dialect_id = DIALECT_ID_UNKNOWN
        self.op_full_name = String("")
        self.op_header_offset = 0
        self.prop_idx = -1
        self.region_start = 0
        self.region_len = 0
        self.num_regions = 0
        self.is_isolated = False
        self.props = _DecodedProps.empty()
        self.ml_sym = String("")
        self.user_name = String("")
        self.visibility = VIS_PUBLIC
        self.is_enum = False
        self.is_union = False
        self.is_synthetic = False
        self.is_static = False
        self.is_implicit = False
        self.is_external = False
        self.is_namespace = False
        self.convention = LitTypeConvention.MEMORY_ONLY
        self.module_id = ModuleId.INVALID
        self.decl_id = DeclId.INVALID
        self.parent_decl = DeclId.INVALID
        self.qualified_name = String("")
        self.owner_fq = String("")
        self.owner_kind = CoreDeclKind.MODULE
        self.children = List[Int]()


struct _MojocLowerer(Movable):
    """Stateful TableGen-driven MLIR24 bytecode decoder & `CoreModule` lowerer."""

    var mod: CoreModule
    var stats: MojocLowerStats
    var cancel: CancelToken
    var dialect_ids: List[UInt8]
    var op_full_names: List[String]

    var attrs: List[_DecodedRecord]
    var types: List[_DecodedRecord]
    var fields: List[_DecodedFieldValue]
    var u32_pool: List[UInt32]
    var u64_pool: List[UInt64]

    var nodes: List[_DecodedOpNode]
    var sym_to_decl: Dict[String, DeclId]
    var alias_fq_to_decl: Dict[String, DeclId]
    var alias_leaf_to_decl: Dict[String, DeclId]
    var has_ext_seed: Bool
    var ext_seed: ExternalSymbolSeed
    var seed_to_stub_decl: Dict[Int, DeclId]
    var ext_mod_fq_to_id: Dict[String, ModuleId]
    var fn_group_counts: Dict[String, Int]
    var lowered_type_cache: Dict[Int, TypeId]
    var struct_field_counts: Dict[UInt32, UInt32]
    var param_scopes: List[List[String]]
    var param_scope_is_fn: List[Bool]
    var trait_ancestors: Dict[String, Set[String]]

    def __init__(
        out self,
        bc: MLIRBytecodeFile,
        cancel: CancelToken,
        external_seed: Optional[ExternalSymbolSeed] = None,
    ):
        var n_dialects = bc.num_dialects()
        var n_ops = bc.num_ops()
        var n_attrs = bc.num_attrs()
        var n_types = bc.num_types()
        var d_ids = List[UInt8](capacity=n_dialects)
        for i in range(n_dialects):
            d_ids.append(_map_dialect_id(bc.dialect_name(i)))
        var full_names = List[String](capacity=n_ops)
        for i in range(n_ops):
            full_names.append(bc.op_full_name(i))
        var a_recs = List[_DecodedRecord](capacity=n_attrs)
        for _ in range(n_attrs):
            a_recs.append(_DecodedRecord.empty())
        var t_recs = List[_DecodedRecord](capacity=n_types)
        for _ in range(n_types):
            t_recs.append(_DecodedRecord.empty())

        self.mod = CoreModule()
        self.stats = MojocLowerStats()
        self.cancel = cancel.copy()
        self.dialect_ids = d_ids^
        self.op_full_names = full_names^
        self.attrs = a_recs^
        self.types = t_recs^
        self.fields = List[_DecodedFieldValue]()
        self.u32_pool = List[UInt32]()
        self.u64_pool = List[UInt64]()
        self.nodes = List[_DecodedOpNode]()
        self.sym_to_decl = Dict[String, DeclId]()
        self.alias_fq_to_decl = Dict[String, DeclId]()
        self.alias_leaf_to_decl = Dict[String, DeclId]()
        if case .some(ref s) = external_seed:
            self.has_ext_seed = not s.is_empty()
            self.ext_seed = s.copy()
        else:
            self.has_ext_seed = False
            self.ext_seed = ExternalSymbolSeed()
        self.seed_to_stub_decl = Dict[Int, DeclId]()
        self.ext_mod_fq_to_id = Dict[String, ModuleId]()
        self.fn_group_counts = Dict[String, Int]()
        self.lowered_type_cache = Dict[Int, TypeId]()
        self.struct_field_counts = Dict[UInt32, UInt32]()
        self.param_scopes = List[List[String]]()
        self.param_scope_is_fn = List[Bool]()
        self.trait_ancestors = Dict[String, Set[String]]()

    def _materialize_external_module(mut self, mod_fq: String) -> ModuleId:
        if mod_fq.byte_length() == 0:
            return ModuleId.INVALID
        if case .some(mid) = self.ext_mod_fq_to_id.find(mod_fq):
            return mid
        for i in range(len(self.mod.modules)):
            if self.mod.resolve_str(self.mod.modules[i].qualified_name) == mod_fq:
                var found = self.mod.modules[i].module_id
                self.ext_mod_fq_to_id[mod_fq] = found
                return found
        var leaf = mod_fq
        var bs = mod_fq.as_bytes()
        var last_dot = -1
        for i in range(len(bs)):
            if bs[i] == UInt8(ord(".")):
                last_dot = i
        if last_dot >= 0 and last_dot + 1 < len(bs):
            var lb = List[UInt8](capacity=len(bs) - last_dot - 1)
            for i in range(last_dot + 1, len(bs)):
                lb.append(bs[i])
            leaf = String(StringSpan(unsafe_from_utf8=ImmSpan(lb)))
        var mid = self.mod.add_module(
            self.mod.intern_str(leaf),
            self.mod.intern_str(mod_fq),
            ModuleId.INVALID,
        )
        self.ext_mod_fq_to_id[mod_fq] = mid
        return mid

    def _materialize_external_decl(mut self, seed_idx: Int) -> DeclId:
        if case .some(existing) = self.seed_to_stub_decl.find(seed_idx):
            return existing
        var s = self.ext_seed.decls[seed_idx].copy()
        var stub_mid = self._materialize_external_module(s.module_fq)
        var cd = CoreDecl()
        cd.kind = s.kind
        cd.visibility = s.visibility
        cd.flags = s.flags | DECL_FLAG_EXTERNAL
        cd.name = self.mod.intern_str(s.name)
        cd.qualified_name = self.mod.intern_str(s.qualified_name)
        cd.module_id = stub_mid
        cd.parent_decl = DeclId.INVALID
        cd.type_id = TypeId.INVALID
        var stub_id = self.mod.add_decl(cd)
        self.seed_to_stub_decl[seed_idx] = stub_id
        self.sym_to_decl[s.qualified_name] = stub_id
        if s.kind == CoreDeclKind.ALIAS:
            self.alias_fq_to_decl[s.qualified_name] = stub_id
        return stub_id

    def _lookup_sym_decl(mut self, fq: String) -> DeclId:
        if case .some(d) = self.sym_to_decl.find(fq):
            return d
        if self.has_ext_seed:
            if case .some(si) = self.ext_seed.sym_to_seed.find(fq):
                return self._materialize_external_decl(si)
        return DeclId.INVALID

    def _lookup_alias_fq(mut self, fq: String) -> DeclId:
        if case .some(ad) = self.alias_fq_to_decl.find(fq):
            return ad
        if self.has_ext_seed:
            if case .some(si) = self.ext_seed.alias_fq_to_seed.find(fq):
                return self._materialize_external_decl(si)
        return DeclId.INVALID

    def _lookup_alias_leaf(mut self, leaf: String) -> DeclId:
        if case .some(ad) = self.alias_leaf_to_decl.find(leaf):
            return ad
        if self.has_ext_seed:
            if case .some(si) = self.ext_seed.alias_leaf_to_seed.find(leaf):
                return self._materialize_external_decl(si)
        return DeclId.INVALID

    # ------------------------------------------------------------------
    # Generic TableGen field & custom hook decoder
    # ------------------------------------------------------------------

    def _decode_custom_field(
        mut self,
        mut c: ByteSpanCursor[_],
        hook: StaticString,
        mut fv: _DecodedFieldValue,
    ) raises:
        if hook == "readStructValues":
            fv.list_span = _read_pair_list(c, self.u32_pool)
            fv.present = True
            return
        if hook == "readFnEffects":
            fv.int_val = Int64(c.read_varint())
            fv.present = True
            return
        if hook == "readKGENDType":
            fv.int_val = Int64(c.read_u8())
            fv.present = True
            return
        if hook == "readDTypeValues":
            var sz_u = c.read_varint()
            if sz_u > UInt64(c.remaining()):
                raise Error("readDTypeValues: size exceeds remaining bytes")
            var sz = Int(sz_u)
            var wstart = UInt32(len(self.u64_pool))
            for _ in range(sz):
                var kind = c.read_varint()
                var width = UInt32(c.read_varint())
                var words = c.read_apint_words(width)
                self.u64_pool.append(kind)
                if len(words) > 0:
                    self.u64_pool.append(words[0])
                else:
                    self.u64_pool.append(0)
            fv.int_val = Int64(sz)
            fv.word_span = _SliceIdx(wstart, UInt32(len(self.u64_pool)) - wstart)
            fv.present = True
            return
        if hook == "readIPInt":
            var width = UInt32(c.read_varint())
            var words = c.read_apint_words(width)
            var wstart = UInt32(len(self.u64_pool))
            for i in range(len(words)):
                self.u64_pool.append(words[i])
            if len(words) > 0:
                var v = words[0]
                if width > 0 and width < 64:
                    var sb = UInt64(1) << UInt64(width - 1)
                    if (v & sb) != 0:
                        v |= ~((UInt64(1) << UInt64(width)) - 1)
                fv.int_val = Int64(v)
            fv.word_span = _SliceIdx(wstart, UInt32(len(words)))
            fv.present = True
            return
        if hook == "readOptionalIPInt":
            var width_u: UInt64
            var has_v: Bool
            width_u, has_v = c.read_varint_with_flag()
            fv.present = has_v
            if has_v:
                var width = UInt32(width_u)
                var words = c.read_apint_words(width)
                var wstart = UInt32(len(self.u64_pool))
                for i in range(len(words)):
                    self.u64_pool.append(words[i])
                if len(words) > 0:
                    fv.int_val = Int64(words[0])
                fv.word_span = _SliceIdx(wstart, UInt32(len(words)))
            return
        if hook == "readOptionalIPRational":
            var width_u: UInt64
            var has_num: Bool
            width_u, has_num = c.read_varint_with_flag()
            fv.present = has_num
            if has_num:
                var nw = c.read_apint_words(UInt32(width_u))
                var den_w = UInt32(c.read_varint())
                var dw = c.read_apint_words(den_w)
                var wstart = UInt32(len(self.u64_pool))
                self.u64_pool.append(nw[0] if len(nw) > 0 else UInt64(0))
                self.u64_pool.append(dw[0] if len(dw) > 0 else UInt64(1))
                fv.word_span = _SliceIdx(wstart, 2)
            return
        if hook == "readAlignedBlob":
            var align_v = c.read_varint()
            var blob = c.read_blob()
            var is_mut = c.read_bool()
            fv.int_val = Int64(len(blob))
            fv.bool_val = is_mut
            var wstart = UInt32(len(self.u64_pool))
            self.u64_pool.append(align_v)
            fv.word_span = _SliceIdx(wstart, 1)
            fv.present = True
            return
        if hook == "readOptionalIndex":
            var v = c.read_signed_varint()
            fv.int_val = v
            fv.present = v >= 0
            return
        if hook == "readPointerRegions":
            var cnt_u = c.read_varint()
            if cnt_u > UInt64(c.remaining()):
                raise Error("readPointerRegions: count exceeds remaining bytes")
            var cnt = Int(cnt_u)
            for _ in range(cnt):
                _ = c.read_signed_varint()
                _ = c.read_signed_varint()
                _ = c.read_signed_varint()
            fv.int_val = Int64(cnt)
            fv.present = True
            return
        if hook == "readSymbolRegions":
            var cnt_u = c.read_varint()
            if cnt_u > UInt64(c.remaining()):
                raise Error("readSymbolRegions: count exceeds remaining bytes")
            var cnt = Int(cnt_u)
            for _ in range(cnt):
                _ = c.read_signed_varint()
            fv.int_val = Int64(cnt)
            fv.present = True
            return
        # Nested attribute readers in InterpreterDialect (e.g. readMemoryHandleAttr)
        fv.ref_idx = Int32(c.read_varint())
        fv.present = True

    def _decode_one_field(
        mut self, mut c: ByteSpanCursor[_], desc: BytecodeFieldDesc
    ) raises -> _DecodedFieldValue:
        var fv = _DecodedFieldValue.empty()
        fv.kind = desc.kind
        if desc.kind == FIELD_VARINT or desc.kind == FIELD_ENUM:
            fv.int_val = Int64(c.read_varint())
            fv.present = True
        elif desc.kind == FIELD_SIGNED_VARINT:
            fv.int_val = c.read_signed_varint()
            fv.present = True
        elif desc.kind == FIELD_BOOL:
            fv.bool_val = c.read_bool()
            fv.int_val = 1 if fv.bool_val else 0
            fv.present = True
        elif (
            desc.kind == FIELD_STRING
            or desc.kind == FIELD_TYPE
            or desc.kind == FIELD_ATTR
        ):
            fv.ref_idx = Int32(c.read_varint())
            fv.present = True
        elif desc.kind == FIELD_OPT_ATTR:
            var v: UInt64
            var p: Bool
            v, p = c.read_varint_with_flag()
            fv.ref_idx = Int32(v) if p else Int32(-1)
            fv.present = p
        elif (
            desc.kind == FIELD_TYPE_ARRAY
            or desc.kind == FIELD_ATTR_ARRAY
            or desc.kind == FIELD_ENUM_ARRAY
        ):
            fv.list_span = _read_u32_list(c, self.u32_pool)
            fv.present = True
        elif desc.kind == FIELD_BLOB:
            var b = c.read_blob()
            fv.int_val = Int64(len(b))
            fv.present = True
        elif desc.kind == FIELD_CUSTOM:
            self._decode_custom_field(c, desc.custom_hook, fv)
        else:
            raise Error(
                t"unsupported bytecode field kind {desc.kind} ({desc.name})"
            )
        return fv^

    def _decode_td_fields(
        mut self,
        mut c: ByteSpanCursor[_],
        dialect_id: UInt8,
        is_type: Bool,
        tag: Int,
        mut rec: _DecodedRecord,
    ) raises:
        var count = 0
        if is_type:
            if dialect_id == DIALECT_ID_LIT:
                count = lit_type_field_count(tag)
            elif dialect_id == DIALECT_ID_KGEN:
                count = kgen_type_field_count(tag)
            elif dialect_id == DIALECT_ID_POP:
                count = pop_type_field_count(tag)
            elif dialect_id == DIALECT_ID_CO:
                count = co_type_field_count(tag)
        else:
            if dialect_id == DIALECT_ID_LIT:
                count = lit_attr_field_count(tag)
            elif dialect_id == DIALECT_ID_KGEN:
                count = kgen_attr_field_count(tag)
            elif dialect_id == DIALECT_ID_POP:
                count = pop_attr_field_count(tag)
            elif dialect_id == DIALECT_ID_INTERP:
                count = interp_attr_field_count(tag)
        var start = UInt32(len(self.fields))
        for i in range(count):
            var desc: BytecodeFieldDesc
            if is_type:
                if dialect_id == DIALECT_ID_LIT:
                    desc = lit_type_field_desc(tag, i)
                elif dialect_id == DIALECT_ID_KGEN:
                    desc = kgen_type_field_desc(tag, i)
                elif dialect_id == DIALECT_ID_POP:
                    desc = pop_type_field_desc(tag, i)
                else:
                    desc = co_type_field_desc(tag, i)
            else:
                if dialect_id == DIALECT_ID_LIT:
                    desc = lit_attr_field_desc(tag, i)
                elif dialect_id == DIALECT_ID_KGEN:
                    desc = kgen_attr_field_desc(tag, i)
                elif dialect_id == DIALECT_ID_POP:
                    desc = pop_attr_field_desc(tag, i)
                else:
                    desc = interp_attr_field_desc(tag, i)
            var fv = self._decode_one_field(c, desc)
            self.fields.append(fv^)
        rec.field_start = start
        rec.field_count = UInt32(count)

    def _type_bit_width(mut self, bc: MLIRBytecodeFile,type_idx: Int) raises -> UInt32:
        if type_idx < 0 or type_idx >= len(self.types):
            return 64
        self.decode_type(bc, type_idx)
        var trec = self.types[type_idx].copy()
        if trec.dialect_id == DIALECT_ID_BUILTIN:
            if trec.tag == _BUILTIN_TYPE_INTEGER:
                return UInt32(trec.aux_i64)
            if trec.tag == _BUILTIN_TYPE_BF16 or trec.tag == _BUILTIN_TYPE_F16:
                return 16
            if trec.tag == _BUILTIN_TYPE_F32:
                return 32
            if trec.tag == _BUILTIN_TYPE_F64:
                return 64
            if trec.tag == _BUILTIN_TYPE_F80:
                return 80
            if trec.tag == _BUILTIN_TYPE_F128:
                return 128
        return 64

    def _decode_builtin_type(
        mut self, mut c: ByteSpanCursor[_], tag: Int, mut rec: _DecodedRecord
    ) raises:
        if tag == _BUILTIN_TYPE_INTEGER:
            var ws = c.read_varint()
            rec.aux_i64 = Int64(ws >> 2)
            rec.aux_u32 = UInt32(ws & 3)
        elif (
            tag == _BUILTIN_TYPE_INDEX
            or (tag >= 3 and tag <= 8)
            or tag == _BUILTIN_TYPE_NONE
            or (tag >= 21 and tag <= 35)
        ):
            pass
        elif tag == _BUILTIN_TYPE_FUNCTION:
            rec.aux_list0 = _read_u32_list(c, self.u32_pool)  # inputs
            rec.aux_list1 = _read_u32_list(c, self.u32_pool)  # results
        elif tag == _BUILTIN_TYPE_COMPLEX or tag == 16 or tag == 18:
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_TYPE_MEMREF:
            _ = _read_signed_shape(c, self.u64_pool)
            rec.aux_u32 = UInt32(c.read_varint())
            _ = c.read_varint()
        elif tag == _BUILTIN_TYPE_RANKED_TENSOR:
            _ = c.read_varint()
            _ = _read_signed_shape(c, self.u64_pool)
            rec.aux_u32 = UInt32(c.read_varint())
            _ = c.read_varint()
        elif tag == _BUILTIN_TYPE_UNRANKED_MEMREF or tag == 19:
            _ = _read_signed_shape(c, self.u64_pool)
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_TYPE_UNRANKED_TENSOR:
            _ = c.read_varint()
            _ = _read_signed_shape(c, self.u64_pool)
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_TYPE_TUPLE:
            rec.aux_list0 = _read_u32_list(c, self.u32_pool)
        elif tag == 17:
            _ = c.read_varint()
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_TYPE_VECTOR:
            _ = _read_signed_shape(c, self.u64_pool)
            rec.aux_u32 = UInt32(c.read_varint())
            var n_scal = Int(c.read_varint())
            for _ in range(n_scal):
                _ = c.read_bool()
        else:
            rec.state = 3

    def _decode_builtin_attr(
        mut self, bc: MLIRBytecodeFile,mut c: ByteSpanCursor[_], tag: Int, mut rec: _DecodedRecord
    ) raises:
        if tag == _BUILTIN_ATTR_ARRAY:
            rec.aux_list0 = _read_u32_list(c, self.u32_pool)
        elif tag == _BUILTIN_ATTR_DICTIONARY:
            rec.aux_list0 = _read_pair_list(c, self.u32_pool)
        elif tag == _BUILTIN_ATTR_STRING:
            var s_idx = Int(c.read_varint())
            if s_idx < bc.num_strings():
                rec.str_sym = self.mod.intern_str(bc.get_string(s_idx))
        elif tag == _BUILTIN_ATTR_STRING_WITH_TYPE:
            var s_idx = Int(c.read_varint())
            if s_idx < bc.num_strings():
                rec.str_sym = self.mod.intern_str(bc.get_string(s_idx))
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_ATTR_FLAT_SYMBOL_REF:
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_ATTR_SYMBOL_REF:
            rec.aux_u32 = UInt32(c.read_varint())
            rec.aux_list0 = _read_u32_list(c, self.u32_pool)
        elif tag == _BUILTIN_ATTR_TYPE:
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_ATTR_UNIT or tag == _BUILTIN_ATTR_UNKNOWN_LOC:
            pass
        elif tag == _BUILTIN_ATTR_INTEGER:
            var tidx = Int(c.read_varint())
            rec.aux_u32 = UInt32(tidx)
            var bw = self._type_bit_width(bc, tidx)
            var words = c.read_apint_words(bw)
            if len(words) > 0:
                var v = words[0]
                if bw > 0 and bw < 64:
                    var sb = UInt64(1) << UInt64(bw - 1)
                    if (v & sb) != 0:
                        v |= ~((UInt64(1) << UInt64(bw)) - 1)
                rec.aux_i64 = Int64(v)
        elif tag == _BUILTIN_ATTR_FLOAT:
            var tidx = Int(c.read_varint())
            rec.aux_u32 = UInt32(tidx)
            var bw = self._type_bit_width(bc, tidx)
            var words = c.read_apfloat_words(bw)
            if len(words) > 0:
                rec.aux_i64 = Int64(words[0])
        elif tag == _BUILTIN_ATTR_CALL_SITE_LOC or tag == _BUILTIN_ATTR_NAME_LOC:
            rec.aux_u32 = UInt32(c.read_varint())
            _ = c.read_varint()
        elif tag == _BUILTIN_ATTR_FILE_LINE_COL_LOC:
            rec.aux_u32 = UInt32(c.read_varint())
            rec.aux_i64 = Int64(c.read_varint())
            _ = c.read_varint()
        elif tag == _BUILTIN_ATTR_FUSED_LOC:
            rec.aux_list0 = _read_u32_list(c, self.u32_pool)
        elif tag == _BUILTIN_ATTR_FUSED_LOC_WITH_META:
            rec.aux_list0 = _read_u32_list(c, self.u32_pool)
            _ = c.read_varint()
        elif tag == _BUILTIN_ATTR_DENSE_INT_OR_FP:
            rec.aux_u32 = UInt32(c.read_varint())
            rec.aux_i64 = Int64(c.read_varint())
        elif tag == _BUILTIN_ATTR_DENSE_RESOURCE:
            rec.aux_u32 = UInt32(c.read_varint())
            _ = c.read_varint()
            _ = c.read_blob()
        elif tag == _BUILTIN_ATTR_DENSE_ELEMENTS:
            rec.aux_u32 = UInt32(c.read_varint())
            _ = c.read_blob()
        elif tag == _BUILTIN_ATTR_DENSE_STRING:
            rec.aux_u32 = UInt32(c.read_varint())
            _ = c.read_varint()
            while c.remaining() > 0:
                _ = c.read_varint()
        elif tag == _BUILTIN_ATTR_OPAQUE:
            rec.aux_u32 = UInt32(c.read_varint())
            _ = c.read_varint()
            _ = c.read_varint()
        elif tag == _BUILTIN_ATTR_DISTINCT:
            rec.aux_u32 = UInt32(c.read_varint())
        elif tag == _BUILTIN_ATTR_STRIDED_LAYOUT:
            rec.aux_u32 = UInt32(c.read_varint())
            while c.remaining() > 0:
                _ = c.read_varint()
        else:
            rec.state = 3

    def decode_type(mut self, bc: MLIRBytecodeFile,type_idx: Int) raises:
        if type_idx < 0 or type_idx >= len(self.types):
            return
        var st = self.types[type_idx].state
        if st == 2 or st == 3:
            return
        if st == 1:
            return
        self.types[type_idx].state = 1
        var meta = bc.type_meta[type_idx]
        var c = bc.type_cursor(type_idx)
        var rec = _DecodedRecord.empty()
        rec.state = 2
        if not meta.has_custom_encoding:
            rec.str_sym = _read_asm_string(c, self.mod)
            rec.state = 3
            self.types[type_idx] = rec^
            self.stats.types_decoded += 1
            return
        var d_id = (
            self.dialect_ids[Int(meta.dialect_idx)]
            if Int(meta.dialect_idx) < len(self.dialect_ids)
            else DIALECT_ID_UNKNOWN
        )
        var tag = Int(c.read_varint())
        rec.dialect_id = d_id
        rec.tag = tag
        try:
            if d_id == DIALECT_ID_BUILTIN:
                self._decode_builtin_type(c, tag, rec)
            elif (
                d_id == DIALECT_ID_LIT
                or d_id == DIALECT_ID_KGEN
                or d_id == DIALECT_ID_POP
                or d_id == DIALECT_ID_CO
            ):
                self._decode_td_fields(c, d_id, True, tag, rec)
            else:
                rec.state = 3
        except:
            rec.state = 3
            self.stats.decode_warnings += 1
        self.types[type_idx] = rec^
        self.stats.types_decoded += 1

    def decode_attr(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises:
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return
        var st = self.attrs[attr_idx].state
        if st == 2 or st == 3:
            return
        if st == 1:
            return
        self.attrs[attr_idx].state = 1
        var meta = bc.attr_meta[attr_idx]
        var c = bc.attr_cursor(attr_idx)
        var rec = _DecodedRecord.empty()
        rec.state = 2
        if not meta.has_custom_encoding:
            rec.str_sym = _read_asm_string(c, self.mod)
            rec.state = 3
            self.attrs[attr_idx] = rec^
            self.stats.attrs_decoded += 1
            return
        var d_id = (
            self.dialect_ids[Int(meta.dialect_idx)]
            if Int(meta.dialect_idx) < len(self.dialect_ids)
            else DIALECT_ID_UNKNOWN
        )
        var tag = Int(c.read_varint())
        rec.dialect_id = d_id
        rec.tag = tag
        try:
            if d_id == DIALECT_ID_BUILTIN:
                self._decode_builtin_attr(bc, c, tag, rec)
            elif (
                d_id == DIALECT_ID_LIT
                or d_id == DIALECT_ID_KGEN
                or d_id == DIALECT_ID_POP
                or d_id == DIALECT_ID_INTERP
            ):
                self._decode_td_fields(c, d_id, False, tag, rec)
            else:
                rec.state = 3
        except:
            rec.state = 3
            self.stats.decode_warnings += 1
        self.attrs[attr_idx] = rec^
        self.stats.attrs_decoded += 1

    # ------------------------------------------------------------------
    # Field access helpers
    # ------------------------------------------------------------------

    def _field_at(self, rec: _DecodedRecord, idx: Int) -> _DecodedFieldValue:
        if idx < 0 or UInt32(idx) >= rec.field_count:
            return _DecodedFieldValue.empty()
        return self.fields[Int(rec.field_start) + idx].copy()

    def _get_string_attr(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises -> String:
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return String("")
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_BUILTIN and (
            rec.tag == _BUILTIN_ATTR_STRING
            or rec.tag == _BUILTIN_ATTR_STRING_WITH_TYPE
        ):
            if rec.str_sym.is_valid():
                return self.mod.resolve_str(rec.str_sym)
            return String("")
        if rec.dialect_id == DIALECT_ID_LIT and rec.tag == LitAttrTag.DOC_STRING_ATTR:
            var fv = self._field_at(rec, 0)
            return self._get_string_attr(bc, Int(fv.ref_idx))
        if rec.dialect_id == DIALECT_ID_BUILTIN and rec.tag == _BUILTIN_ATTR_FLAT_SYMBOL_REF:
            return self._get_string_attr(bc, Int(rec.aux_u32))
        if rec.str_sym.is_valid():
            return self.mod.resolve_str(rec.str_sym)
        if rec.field_count > 0:
            var fv0 = self._field_at(rec, 0)
            if fv0.kind == FIELD_ATTR and fv0.ref_idx >= 0:
                return self._get_string_attr(bc, Int(fv0.ref_idx))
        return String("")

    def _get_symbol_ref_parts(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises -> List[String]:
        var out = List[String]()
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return out^
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_BUILTIN and rec.tag == _BUILTIN_ATTR_FLAT_SYMBOL_REF:
            var root = self._get_string_attr(bc, Int(rec.aux_u32))
            if root.byte_length() > 0:
                out.append(root^)
            return out^
        if rec.dialect_id == DIALECT_ID_BUILTIN and rec.tag == _BUILTIN_ATTR_SYMBOL_REF:
            var root = self._get_string_attr(bc, Int(rec.aux_u32))
            if root.byte_length() > 0:
                out.append(root^)
            var n = Int(rec.aux_list0.count)
            var st = Int(rec.aux_list0.start)
            for i in range(n):
                var sub_idx = Int(self.u32_pool[st + i])
                var sub_parts = self._get_symbol_ref_parts(bc, sub_idx)
                for j in range(len(sub_parts)):
                    out.append(sub_parts[j])
            return out^
        if rec.dialect_id == DIALECT_ID_LIT and rec.tag == LitAttrTag.SYMBOL_ATTR:
            var fv = self._field_at(rec, 0)
            return self._get_symbol_ref_parts(bc, Int(fv.ref_idx))
        return out^

    def _join_parts(self, parts: List[String]) -> String:
        var out = String("")
        for i in range(len(parts)):
            if i > 0:
                out += "."
            out += parts[i]
        return out^

    def _get_array_attr_elems(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises -> List[Int]:
        var out = List[Int]()
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return out^
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_BUILTIN and rec.tag == _BUILTIN_ATTR_ARRAY:
            var st = Int(rec.aux_list0.start)
            var cnt = Int(rec.aux_list0.count)
            for i in range(cnt):
                out.append(Int(self.u32_pool[st + i]))
            return out^
        if rec.field_count >= 1:
            var fv = self._field_at(rec, 0)
            if fv.kind == FIELD_ATTR_ARRAY:
                var st = Int(fv.list_span.start)
                var cnt = Int(fv.list_span.count)
                for i in range(cnt):
                    out.append(Int(self.u32_pool[st + i]))
        return out^

    def _is_doc_hidden_decorator_attr(
        mut self, bc: MLIRBytecodeFile, attr_idx: Int
    ) raises -> Bool:
        # upstream: Mojo/lib/KGENDialect/KGENUtils.cpp:3091-3120
        var cur = attr_idx
        var seen = List[Int]()
        while cur >= 0:
            for si in range(len(seen)):
                if seen[si] == cur:
                    return False
            seen.append(cur)
            self.decode_attr(bc, cur)
            var rec = self.attrs[cur].copy()
            if rec.dialect_id != DIALECT_ID_KGEN:
                return False
            if rec.tag == KgenAttrTag.WRAPPED_PARAM_OPERATOR_ATTR:
                var ops_f = self._field_at(rec, 1)
                if ops_f.list_span.count > 0:
                    cur = Int(self.u32_pool[Int(ops_f.list_span.start)])
                    continue
                return False
            if rec.tag == KgenAttrTag.SUGAR_ATTR:
                var exp_f = self._field_at(rec, 3)
                if exp_f.ref_idx >= 0:
                    cur = Int(exp_f.ref_idx)
                    continue
                var sug_f = self._field_at(rec, 2)
                if sug_f.ref_idx >= 0:
                    cur = Int(sug_f.ref_idx)
                    continue
                return False
            if rec.tag == KgenAttrTag.DEFERRED_ATTR:
                var af = self._field_at(rec, 0)
                if af.ref_idx >= 0:
                    cur = Int(af.ref_idx)
                    continue
                return False
            if rec.tag == KgenAttrTag.GENERATOR_ATTR:
                var bf = self._field_at(rec, 1)
                if bf.ref_idx >= 0:
                    cur = Int(bf.ref_idx)
                    continue
                return False
            if rec.tag == KgenAttrTag.FUNC_SYMBOL_ATTR:
                var sf = self._field_at(rec, 0)
                var parts = self._get_symbol_ref_parts(bc, Int(sf.ref_idx))
                return (
                    len(parts) == 4
                    and parts[0] == "std"
                    and parts[1] == "documentation"
                    and parts[2] == "documentation"
                    and parts[3].startswith("doc_hidden")
                )
            return False
        return False

    def _has_doc_hidden_decorator(
        mut self, bc: MLIRBytecodeFile, props: _DecodedProps, op_name: StaticString
    ) raises -> Bool:
        # upstream: Mojo/lib/MojoParser/DocString.cpp:39-69
        var dec_idx = props.get_attr(op_name, "decorators")
        if dec_idx < 0:
            return False
        var elems = self._get_array_attr_elems(bc, dec_idx)
        for i in range(len(elems)):
            if self._is_doc_hidden_decorator_attr(bc, elems[i]):
                return True
        return False

    def _record_decl_meta(
        mut self,
        bc: MLIRBytecodeFile,
        props: _DecodedProps,
        op_name: StaticString,
        decl_id: DeclId,
    ) raises:
        # upstream: Mojo/include/Mojo/LITDialect/LITAttrs.td:154-183
        # upstream: Mojo/include/Mojo/LITDialect/LITOps.td:98,499,880,1105
        var dep_sym = SymId.INVALID
        var rep_sym = SymId.INVALID
        var since_sym = SymId.INVALID
        var dep_idx = props.get_attr(op_name, "deprecationInfo")
        if dep_idx >= 0:
            self.decode_attr(bc, dep_idx)
            var drec = self.attrs[dep_idx].copy()
            if (
                drec.dialect_id == DIALECT_ID_LIT
                and drec.tag == LitAttrTag.DEPRECATION_INFO_ATTR
            ):
                var wf = self._field_at(drec, 0)
                if wf.ref_idx >= 0:
                    var w = self._get_string_attr(bc, Int(wf.ref_idx))
                    if w.byte_length() > 0:
                        dep_sym = self.mod.intern_str(w)
                var rf = self._field_at(drec, 1)
                if rf.present and rf.ref_idx >= 0:
                    var rep = self._get_string_attr(bc, Int(rf.ref_idx))
                    if rep.byte_length() > 0:
                        rep_sym = self.mod.intern_str(rep)
        var sv_idx = props.get_attr(op_name, "stableSinceVersion")
        if sv_idx >= 0:
            var sv = self._get_string_attr(bc, sv_idx)
            if sv.byte_length() > 0:
                since_sym = self.mod.intern_str(sv)
        if dep_sym.is_valid() or rep_sym.is_valid() or since_sym.is_valid():
            _ = self.mod.add_decl_meta(
                CoreDeclMeta(decl_id, dep_sym, rep_sym, since_sym)
            )

    def _get_type_attr_target(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises -> Int:
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return -1
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_BUILTIN and rec.tag == _BUILTIN_ATTR_TYPE:
            return Int(rec.aux_u32)
        return -1

    def _get_bool_attr(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises -> Bool:
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return False
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_BUILTIN and rec.tag == _BUILTIN_ATTR_UNIT:
            return True
        if rec.dialect_id == DIALECT_ID_BUILTIN and rec.tag == _BUILTIN_ATTR_INTEGER:
            return rec.aux_i64 != 0
        return False

    # upstream: Mojo/include/Mojo/LITDialect/LITAttrs.td:260 (ImportPathAttr)
    # upstream: Mojo/include/Mojo/LITDialect/LITDialectBytecode.td:161 (ImportPathAttr)
    def _decode_import_path_attr(
        mut self, bc: MLIRBytecodeFile, attr_idx: Int
    ) raises -> Tuple[UInt16, String]:
        """Decode `LitAttrTag.IMPORT_PATH_ATTR` -> `(relative_level, dotted_components)`."""
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return (UInt16(0), String(""))
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if (
            rec.dialect_id != DIALECT_ID_LIT
            or rec.tag != LitAttrTag.IMPORT_PATH_ATTR
        ):
            return (UInt16(0), String(""))
        var rel_u64 = UInt64(self._field_at(rec, 0).int_val)
        var rel_u16 = (
            UInt16.max if rel_u64 > UInt64(UInt16.max) else UInt16(rel_u64)
        )
        var comp_f = self._field_at(rec, 1)
        var parts = List[String](capacity=Int(comp_f.list_span.count))
        if comp_f.kind == FIELD_ATTR_ARRAY:
            var st = Int(comp_f.list_span.start)
            var cnt = Int(comp_f.list_span.count)
            for i in range(cnt):
                var elem_idx = Int(self.u32_pool[st + i])
                var s = self._get_string_attr(bc, elem_idx)
                if s.byte_length() > 0:
                    parts.append(s^)
        return (rel_u16, self._join_parts(parts))

    # ------------------------------------------------------------------
    # Pass 1: Walk module/package/decl tree in Section 4 (kIR)
    # ------------------------------------------------------------------

    def _walk_container_region(
        mut self, bc: MLIRBytecodeFile,start: Int,
        end: Int,
        parent_node_idx: Int,
        parent_mod_id: ModuleId,
        parent_decl_id: DeclId,
        owner_fq: String,
        owner_kind: CoreDeclKind,
        in_import_region: Bool = False,
    ) raises:
        if self.cancel.is_cancelled():
            raise Error("mojoc lowering cancelled")
        var c = bc.cursor_at(start, end)
        var reg = MLIRBytecodeFile.read_region_header(c)
        for _ in range(reg.num_blocks):
            var blk = MLIRBytecodeFile.read_block_header(c)
            for _ in range(blk.num_ops):
                var op_hdr = bc.read_op_header(c)
                var reg_start = op_hdr.region_payload_start
                var reg_len = op_hdr.region_payload_len
                var inline_start = c.pos
                bc.skip_op_regions(c, op_hdr)
                if not op_hdr.is_isolated_from_above and op_hdr.num_regions > 0:
                    reg_start = inline_start
                    reg_len = c.pos - inline_start
                self._visit_decl_op(bc, 
                    op_hdr,
                    reg_start,
                    reg_len,
                    parent_node_idx,
                    parent_mod_id,
                    parent_decl_id,
                    owner_fq,
                    owner_kind,
                    in_import_region,
                )

    def _visit_decl_op(
        mut self, bc: MLIRBytecodeFile,op_hdr: ParsedOpHeader,
        reg_start: Int,
        reg_len: Int,
        parent_node_idx: Int,
        parent_mod_id: ModuleId,
        parent_decl_id: DeclId,
        owner_fq: String,
        owner_kind: CoreDeclKind,
        in_import_region: Bool = False,
    ) raises:
        var op_idx = op_hdr.op_name_idx
        var full_name = self.op_full_names[op_idx]
        var d_idx = Int(bc.ops[op_idx].dialect_idx)
        var d_id = (
            self.dialect_ids[d_idx]
            if d_idx < len(self.dialect_ids)
            else DIALECT_ID_UNKNOWN
        )

        var is_container_or_decl = False
        var is_builtin_mod = d_id == DIALECT_ID_BUILTIN and full_name == "builtin.module"
        var lit_tag = LitOpTag.INVALID
        var kgen_tag = KgenOpTag.INVALID
        if d_id == DIALECT_ID_LIT:
            lit_tag = lit_op_tag_from_name(full_name)
            # upstream: Mojo/include/Mojo/LITDialect/LITOps.td:1491,1530,1552
            if (
                lit_tag == LitOpTag.IMPORT
                or lit_tag == LitOpTag.UNRESOLVED_IMPORT
                or lit_tag == LitOpTag.UNRESOLVED_WILDCARD_IMPORT
            ):
                if parent_mod_id.is_valid() and op_hdr.prop_idx >= 0:
                    var pc = bc.prop_cursor(op_hdr.prop_idx)
                    try:
                        var rec = CoreImportRecord()
                        rec.module_id = parent_mod_id
                        if lit_tag == LitOpTag.IMPORT:
                            var iprops = _read_props_for_op("lit.import", pc)
                            var mp_idx = iprops.get_attr("lit.import", "modulePath")
                            var mp = self._decode_import_path_attr(bc, mp_idx)
                            rec.relative_level = mp[0]
                            if mp[1].byte_length() > 0:
                                rec.source_module = self.mod.intern_str(mp[1])
                            var sn_idx = iprops.get_attr("lit.import", "sym_name")
                            var sn = self._get_string_attr(bc, sn_idx)
                            if sn.byte_length() > 0:
                                rec.export_name = self.mod.intern_str(sn)
                            var vis_idx = iprops.get_attr("lit.import", "sym_visibility")
                            var fl = IMPORT_FLAG_RESOLVED | IMPORT_FLAG_MODULE
                            if (
                                vis_idx >= 0
                                and self._get_string_attr(bc, vis_idx) == "private"
                            ):
                                fl |= IMPORT_FLAG_PRIVATE
                            if in_import_region:
                                fl |= IMPORT_FLAG_NESTED
                            rec.flags = fl
                            _ = self.mod.add_import(rec)
                            self.stats.imports += 1
                            if reg_len > 0:
                                self._walk_container_region(
                                    bc,
                                    reg_start,
                                    reg_start + reg_len,
                                    parent_node_idx,
                                    parent_mod_id,
                                    parent_decl_id,
                                    owner_fq,
                                    owner_kind,
                                    in_import_region=True,
                                )
                        elif lit_tag == LitOpTag.UNRESOLVED_IMPORT:
                            var iprops = _read_props_for_op(
                                "lit.unresolved_import", pc
                            )
                            var mp_idx = iprops.get_attr(
                                "lit.unresolved_import", "modulePath"
                            )
                            var mp = self._decode_import_path_attr(bc, mp_idx)
                            rec.relative_level = mp[0]
                            if mp[1].byte_length() > 0:
                                rec.source_module = self.mod.intern_str(mp[1])
                            var imp_idx = iprops.get_attr(
                                "lit.unresolved_import", "importName"
                            )
                            var imp_nm = self._get_string_attr(bc, imp_idx)
                            var decl_idx = iprops.get_attr(
                                "lit.unresolved_import", "declName"
                            )
                            var decl_nm = (
                                self._get_string_attr(bc, decl_idx)
                                if decl_idx >= 0
                                else imp_nm
                            )
                            if decl_nm.byte_length() == 0:
                                decl_nm = imp_nm
                            if decl_nm.byte_length() > 0:
                                rec.source_name = self.mod.intern_str(decl_nm)
                            if imp_nm.byte_length() > 0:
                                rec.export_name = self.mod.intern_str(imp_nm)
                            rec.flags = (
                                IMPORT_FLAG_NESTED
                                if in_import_region
                                else IMPORT_FLAG_NONE
                            )
                            _ = self.mod.add_import(rec)
                            self.stats.imports += 1
                        else:
                            var iprops = _read_props_for_op(
                                "lit.unresolved_wildcard_import", pc
                            )
                            var mp_idx = iprops.get_attr(
                                "lit.unresolved_wildcard_import", "modulePath"
                            )
                            var mp = self._decode_import_path_attr(bc, mp_idx)
                            rec.relative_level = mp[0]
                            if mp[1].byte_length() > 0:
                                rec.source_module = self.mod.intern_str(mp[1])
                            var star = self.mod.intern_str("*")
                            rec.source_name = star
                            rec.export_name = star
                            rec.flags = IMPORT_FLAG_WILDCARD | (
                                IMPORT_FLAG_NESTED
                                if in_import_region
                                else IMPORT_FLAG_NONE
                            )
                            _ = self.mod.add_import(rec)
                            self.stats.imports += 1
                    except:
                        self.stats.decode_warnings += 1
                return
            if (
                lit_tag == LitOpTag.PACKAGE
                or lit_tag == LitOpTag.FILE_MODULE
                or lit_tag == LitOpTag.STRUCT_DECL
                or lit_tag == LitOpTag.TRAIT_DECL
                or lit_tag == LitOpTag.EXTENSION_DECL
                or lit_tag == LitOpTag.FN
                or lit_tag == LitOpTag.ALIAS_DECL
                or lit_tag == LitOpTag.STRUCT_FIELD
                or lit_tag == LitOpTag.ENUM_CASE
                or lit_tag == LitOpTag.VAR_DECL
            ):
                is_container_or_decl = True
        elif d_id == DIALECT_ID_KGEN:
            kgen_tag = kgen_op_tag_from_name(full_name)
            if kgen_tag == KgenOpTag.CONFORMANCE:
                is_container_or_decl = True

        if is_builtin_mod:
            if reg_len > 0:
                self._walk_container_region(bc, 
                    reg_start,
                    reg_start + reg_len,
                    parent_node_idx,
                    parent_mod_id,
                    parent_decl_id,
                    owner_fq,
                    owner_kind,
                    in_import_region,
                )
            return

        if not is_container_or_decl:
            return

        var props = _DecodedProps.empty()
        if op_hdr.prop_idx >= 0:
            var pc = bc.prop_cursor(op_hdr.prop_idx)
            try:
                if lit_tag == LitOpTag.PACKAGE:
                    props = _read_props_for_op("lit.package", pc)
                elif lit_tag == LitOpTag.FILE_MODULE:
                    props = _read_props_for_op("lit.file_module", pc)
                elif lit_tag == LitOpTag.STRUCT_DECL:
                    props = _read_props_for_op("lit.struct.decl", pc)
                elif lit_tag == LitOpTag.TRAIT_DECL:
                    props = _read_props_for_op("lit.trait.decl", pc)
                elif lit_tag == LitOpTag.EXTENSION_DECL:
                    props = _read_props_for_op("lit.extension.decl", pc)
                elif lit_tag == LitOpTag.FN:
                    props = _read_props_for_op("lit.fn", pc)
                elif lit_tag == LitOpTag.ALIAS_DECL:
                    props = _read_props_for_op("lit.alias.decl", pc)
                elif lit_tag == LitOpTag.STRUCT_FIELD:
                    props = _read_props_for_op("lit.struct.field", pc)
                elif lit_tag == LitOpTag.ENUM_CASE:
                    props = _read_props_for_op("lit.enum.case", pc)
                elif lit_tag == LitOpTag.VAR_DECL:
                    props = _read_props_for_op("lit.var.decl", pc)
                elif kgen_tag == KgenOpTag.CONFORMANCE:
                    props = _read_props_for_op("kgen.conformance", pc)
            except:
                self.stats.decode_warnings += 1

        var node = _DecodedOpNode()
        node.op_name_idx = op_idx
        node.dialect_id = d_id
        node.op_full_name = full_name
        node.op_header_offset = op_hdr.op_header_offset
        node.prop_idx = op_hdr.prop_idx
        node.region_start = reg_start
        node.region_len = reg_len
        node.num_regions = op_hdr.num_regions
        node.is_isolated = op_hdr.is_isolated_from_above
        node.parent_decl = parent_decl_id
        node.owner_fq = owner_fq
        node.owner_kind = owner_kind

        var cur_mod_id = parent_mod_id
        var cur_decl_id = DeclId.INVALID
        var next_owner_fq = owner_fq
        var next_owner_kind = owner_kind
        var recurse_children = False

        if lit_tag == LitOpTag.PACKAGE:
            var s_idx = props.get_attr("lit.package", "sym_name")
            node.ml_sym = self._get_string_attr(bc, s_idx)
            node.user_name = node.ml_sym
            node.is_namespace = props.has_prop("lit.package", "isNamespace")
            var vis_idx = props.get_attr("lit.package", "sym_visibility")
            if vis_idx >= 0 and self._get_string_attr(bc, vis_idx) == "private":
                node.visibility = VIS_PRIVATE
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var name_sym = self.mod.intern_str(node.user_name)
            var fq_sym = self.mod.intern_str(fq)
            cur_mod_id = self.mod.add_module(name_sym, fq_sym, parent_mod_id)
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.PACKAGE
            cd.visibility = node.visibility
            cd.flags = DECL_FLAG_PUBLIC if node.visibility == VIS_PUBLIC else DECL_FLAG_NONE
            cd.name = name_sym
            cd.qualified_name = fq_sym
            cd.module_id = cur_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            node.module_id = cur_mod_id
            node.decl_id = cur_decl_id
            self.sym_to_decl[fq] = cur_decl_id
            self.stats.packages += 1
            next_owner_fq = fq
            next_owner_kind = CoreDeclKind.PACKAGE
            recurse_children = True

        elif lit_tag == LitOpTag.FILE_MODULE:
            var s_idx = props.get_attr("lit.file_module", "sym_name")
            node.ml_sym = self._get_string_attr(bc, s_idx)
            node.user_name = node.ml_sym
            var vis_idx = props.get_attr("lit.file_module", "sym_visibility")
            if vis_idx >= 0 and self._get_string_attr(bc, vis_idx) == "private":
                node.visibility = VIS_PRIVATE
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var name_sym = self.mod.intern_str(node.user_name)
            var fq_sym = self.mod.intern_str(fq)
            cur_mod_id = self.mod.add_module(name_sym, fq_sym, parent_mod_id)
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.MODULE
            cd.visibility = node.visibility
            cd.flags = DECL_FLAG_PUBLIC if node.visibility == VIS_PUBLIC else DECL_FLAG_NONE
            cd.name = name_sym
            cd.qualified_name = fq_sym
            cd.module_id = cur_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            node.module_id = cur_mod_id
            node.decl_id = cur_decl_id
            self.sym_to_decl[fq] = cur_decl_id
            self.stats.modules += 1
            next_owner_fq = fq
            next_owner_kind = CoreDeclKind.MODULE
            recurse_children = True

        elif lit_tag == LitOpTag.STRUCT_DECL:
            var s_idx = props.get_attr("lit.struct.decl", "sym_name")
            node.ml_sym = self._get_string_attr(bc, s_idx)
            var src_idx = props.get_attr("lit.struct.decl", "sourceName")
            if src_idx >= 0:
                var sn = self._get_string_attr(bc, src_idx)
                node.user_name = sn if sn.byte_length() > 0 else node.ml_sym
            else:
                node.user_name = node.ml_sym
            node.is_enum = props.has_prop("lit.struct.decl", "isEnum")
            node.is_union = props.has_prop("lit.struct.decl", "isUnion")
            node.is_synthetic = props.has_prop("lit.struct.decl", "synthetic")
            node.convention = props.get_enum(
                "lit.struct.decl", "convention", LitTypeConvention.MEMORY_ONLY
            )
            var vis_idx = props.get_attr("lit.struct.decl", "sym_visibility")
            if vis_idx >= 0 and self._get_string_attr(bc, vis_idx) == "private":
                node.visibility = VIS_PRIVATE
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var dk = (
                CoreDeclKind.UNION
                if node.is_union
                else (CoreDeclKind.ENUM if node.is_enum else CoreDeclKind.STRUCT)
            )
            var cd = CoreDecl()
            cd.kind = dk
            cd.visibility = node.visibility
            var fl = DECL_FLAG_PUBLIC if node.visibility == VIS_PUBLIC else DECL_FLAG_NONE
            if (
                node.convention == LitTypeConvention.REGISTER_PASSABLE
                or node.convention == LitTypeConvention.REGISTER_PASSABLE_TRIVIAL
            ):
                fl |= DECL_FLAG_REGISTER_PASSABLE
            if node.convention == LitTypeConvention.REGISTER_PASSABLE_TRIVIAL:
                fl |= _DECL_FLAG_TRIVIAL
            if node.is_synthetic or self._has_doc_hidden_decorator(
                bc, props, "lit.struct.decl"
            ):
                fl |= _DECL_FLAG_SYNTHETIC
            if props.has_prop("lit.struct.decl", "hasStableDecorator"):
                fl |= _DECL_FLAG_STABLE | _DECL_FLAG_STABILITY_TRACKED
            if props.has_prop("lit.struct.decl", "deprecationInfo"):
                fl |= _DECL_FLAG_DEPRECATED
            fl |= _DECL_FLAG_STABILITY_TRACKED
            cd.flags = fl
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            self._record_decl_meta(bc, props, "lit.struct.decl", cur_decl_id)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            self.sym_to_decl[fq] = cur_decl_id
            if node.ml_sym != node.user_name and owner_fq.byte_length() > 0:
                self.sym_to_decl[String(owner_fq, ".", node.ml_sym)] = cur_decl_id
            if node.is_union:
                self.stats.unions += 1
            elif node.is_enum:
                self.stats.enums += 1
            else:
                self.stats.structs += 1
            next_owner_fq = fq
            next_owner_kind = dk
            recurse_children = True

        elif lit_tag == LitOpTag.TRAIT_DECL:
            var s_idx = props.get_attr("lit.trait.decl", "sym_name")
            node.ml_sym = self._get_string_attr(bc, s_idx)
            var src_idx = props.get_attr("lit.trait.decl", "sourceName")
            if src_idx >= 0:
                var sn = self._get_string_attr(bc, src_idx)
                node.user_name = sn if sn.byte_length() > 0 else node.ml_sym
            else:
                node.user_name = node.ml_sym
            node.convention = props.get_enum(
                "lit.trait.decl", "convention", LitTypeConvention.MEMORY_ONLY
            )
            var vis_idx = props.get_attr("lit.trait.decl", "sym_visibility")
            if vis_idx >= 0 and self._get_string_attr(bc, vis_idx) == "private":
                node.visibility = VIS_PRIVATE
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.TRAIT
            cd.visibility = node.visibility
            var fl = DECL_FLAG_PUBLIC if node.visibility == VIS_PUBLIC else DECL_FLAG_NONE
            if (
                node.convention == LitTypeConvention.REGISTER_PASSABLE
                or node.convention == LitTypeConvention.REGISTER_PASSABLE_TRIVIAL
            ):
                fl |= DECL_FLAG_REGISTER_PASSABLE
            if props.has_prop("lit.trait.decl", "hasStableDecorator"):
                fl |= _DECL_FLAG_STABLE | _DECL_FLAG_STABILITY_TRACKED
            if props.has_prop("lit.trait.decl", "deprecationInfo"):
                fl |= _DECL_FLAG_DEPRECATED
            fl |= _DECL_FLAG_STABILITY_TRACKED
            cd.flags = fl
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            self._record_decl_meta(bc, props, "lit.trait.decl", cur_decl_id)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            self.sym_to_decl[fq] = cur_decl_id
            self.stats.traits += 1
            next_owner_fq = fq
            next_owner_kind = CoreDeclKind.TRAIT
            recurse_children = True

        elif lit_tag == LitOpTag.EXTENSION_DECL:
            var s_idx = props.get_attr("lit.extension.decl", "sym_name")
            node.ml_sym = self._get_string_attr(bc, s_idx)
            var tname_idx = props.get_attr("lit.extension.decl", "targetStructName")
            var target_name = (
                self._get_string_attr(bc, tname_idx) if tname_idx >= 0 else node.ml_sym
            )
            node.user_name = String("extension:", target_name)
            var fq = (
                String(owner_fq, ".", node.ml_sym)
                if owner_fq.byte_length() > 0
                else node.ml_sym
            )
            node.qualified_name = fq
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.EXTENSION
            cd.visibility = VIS_PUBLIC
            cd.flags = DECL_FLAG_PUBLIC
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            self.stats.extensions += 1
            next_owner_fq = fq
            next_owner_kind = CoreDeclKind.EXTENSION
            recurse_children = True

        elif lit_tag == LitOpTag.FN:
            var s_idx = props.get_attr("lit.fn", "sym_name")
            if s_idx >= 0:
                node.ml_sym = self._get_string_attr(bc, s_idx)
            var src_idx = props.get_attr("lit.fn", "sourceName")
            if src_idx >= 0:
                node.user_name = self._get_string_attr(bc, src_idx)
            if node.user_name.byte_length() == 0:
                node.user_name = _demangle_fn_name(node.ml_sym)
            var vis_idx = props.get_attr("lit.fn", "sym_visibility")
            if vis_idx >= 0 and self._get_string_attr(bc, vis_idx) == "private":
                node.visibility = VIS_PRIVATE
            node.is_static = props.has_prop("lit.fn", "isStatic")
            node.is_external = props.has_prop("lit.fn", "external")
            node.is_synthetic = props.has_prop("lit.fn", "synthetic")
            var imp_idx = props.get_attr("lit.fn", "implicitConversion")
            if imp_idx >= 0:
                self.decode_attr(bc, imp_idx)
                var ir = self.attrs[imp_idx].copy()
                var fv0 = self._field_at(ir, 0)
                if Int(fv0.int_val) == LitImplicitConversionKind.IMPLICIT:
                    node.is_implicit = True
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.FN
            cd.visibility = node.visibility
            var fl = DECL_FLAG_PUBLIC if node.visibility == VIS_PUBLIC else DECL_FLAG_NONE
            if node.is_static:
                fl |= DECL_FLAG_STATIC
                self.stats.static_functions += 1
            if node.is_implicit:
                fl |= DECL_FLAG_IMPLICIT
                self.stats.implicit_functions += 1
            if node.is_external:
                fl |= DECL_FLAG_EXTERNAL
            var is_enum_union_ctor = (
                (owner_kind == CoreDeclKind.ENUM or owner_kind == CoreDeclKind.UNION)
                and node.visibility == VIS_PUBLIC
                and not props.has_prop("lit.fn", "noDocRequired")
                and not props.has_prop("lit.fn", "inheritedFrom")
                and not props.has_prop("lit.fn", "defaultFnRef")
                and not node.user_name.startswith("_")
                and node.user_name != "copy"
            )
            if (
                (node.is_synthetic and not is_enum_union_ctor)
                or props.has_prop("lit.fn", "noDocRequired")
                or self._has_doc_hidden_decorator(bc, props, "lit.fn")
            ):
                fl |= _DECL_FLAG_SYNTHETIC
            if (
                owner_kind == CoreDeclKind.STRUCT
                or owner_kind == CoreDeclKind.TRAIT
                or owner_kind == CoreDeclKind.ENUM
                or owner_kind == CoreDeclKind.UNION
                or owner_kind == CoreDeclKind.EXTENSION
            ):
                fl |= DECL_FLAG_METHOD
            if props.has_prop("lit.fn", "defaultedTraitFn"):
                fl |= DECL_FLAG_DEFAULTED_TRAIT_FN
            if props.has_prop("lit.fn", "hasStableDecorator"):
                fl |= _DECL_FLAG_STABLE | _DECL_FLAG_STABILITY_TRACKED
            if props.has_prop("lit.fn", "deprecationInfo"):
                fl |= _DECL_FLAG_DEPRECATED
            fl |= _DECL_FLAG_STABILITY_TRACKED
            cd.flags = fl
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            self._record_decl_meta(bc, props, "lit.fn", cur_decl_id)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            if node.ml_sym.byte_length() > 0 and owner_fq.byte_length() > 0:
                self.sym_to_decl[String(owner_fq, ".", node.ml_sym)] = cur_decl_id
            var prev_cnt = 0
            if case .some(c) = self.fn_group_counts.find(fq):
                prev_cnt = c
            self.fn_group_counts[fq] = prev_cnt + 1
            self.stats.functions += 1

        elif lit_tag == LitOpTag.ALIAS_DECL:
            var pd_idx = props.get_attr("lit.alias.decl", "paramDecl")
            if pd_idx >= 0:
                self.decode_attr(bc, pd_idx)
                var pdr = self.attrs[pd_idx].copy()
                var nf = self._field_at(pdr, 0)
                node.ml_sym = self._get_string_attr(bc, Int(nf.ref_idx))
                node.user_name = _demangle_param_name(node.ml_sym)
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.ALIAS
            cd.visibility = VIS_PUBLIC
            var afl = DECL_FLAG_PUBLIC
            if props.has_prop("lit.alias.decl", "hasDocHiddenDecorator"):
                afl |= _DECL_FLAG_SYNTHETIC
            if props.has_prop("lit.alias.decl", "hasStableDecorator"):
                afl |= _DECL_FLAG_STABLE | _DECL_FLAG_STABILITY_TRACKED
            if props.has_prop("lit.alias.decl", "deprecationInfo"):
                afl |= _DECL_FLAG_DEPRECATED
            afl |= _DECL_FLAG_STABILITY_TRACKED
            cd.flags = afl
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            self._record_decl_meta(bc, props, "lit.alias.decl", cur_decl_id)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            self.sym_to_decl[fq] = cur_decl_id
            self.alias_fq_to_decl[fq] = cur_decl_id
            if node.user_name.byte_length() > 0:
                if node.user_name not in self.alias_leaf_to_decl:
                    self.alias_leaf_to_decl[node.user_name] = cur_decl_id
            self.stats.aliases += 1

        elif lit_tag == LitOpTag.STRUCT_FIELD:
            var n_idx = props.get_attr("lit.struct.field", "name")
            node.user_name = self._get_string_attr(bc, n_idx)
            node.ml_sym = node.user_name
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.FIELD
            cd.visibility = VIS_PUBLIC
            cd.flags = DECL_FLAG_PUBLIC | (
                _DECL_FLAG_SYNTHETIC if props.has_prop("lit.struct.field", "isDocHidden") else DECL_FLAG_NONE
            )
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            self.stats.fields += 1

        elif lit_tag == LitOpTag.ENUM_CASE:
            var n_idx = props.get_attr("lit.enum.case", "name")
            node.user_name = self._get_string_attr(bc, n_idx)
            node.ml_sym = node.user_name
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.FIELD
            cd.visibility = VIS_PUBLIC
            cd.flags = DECL_FLAG_PUBLIC
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            self.stats.enum_cases += 1

        elif lit_tag == LitOpTag.VAR_DECL:
            var n_idx = props.get_attr("lit.var.decl", "name")
            node.user_name = self._get_string_attr(bc, n_idx)
            node.ml_sym = node.user_name
            var fq = (
                String(owner_fq, ".", node.user_name)
                if owner_fq.byte_length() > 0
                else node.user_name
            )
            node.qualified_name = fq
            var cd = CoreDecl()
            cd.kind = CoreDeclKind.GLOBAL
            cd.visibility = VIS_PUBLIC
            cd.flags = DECL_FLAG_PUBLIC
            cd.name = self.mod.intern_str(node.user_name)
            cd.qualified_name = self.mod.intern_str(fq)
            cd.module_id = parent_mod_id
            cd.parent_decl = parent_decl_id
            cur_decl_id = self.mod.add_decl(cd)
            node.module_id = parent_mod_id
            node.decl_id = cur_decl_id
            self.stats.globals += 1

        elif kgen_tag == KgenOpTag.CONFORMANCE:
            node.module_id = parent_mod_id
            node.decl_id = DeclId.INVALID

        node.props = props^
        var node_idx = len(self.nodes)
        self.nodes.append(node^)
        if parent_node_idx >= 0:
            self.nodes[parent_node_idx].children.append(node_idx)

        if recurse_children and op_hdr.is_isolated_from_above and reg_len > 0:
            self._walk_container_region(bc, 
                reg_start,
                reg_start + reg_len,
                node_idx,
                cur_mod_id,
                cur_decl_id,
                next_owner_fq,
                next_owner_kind,
            )

    # ------------------------------------------------------------------
    # Alias-preserving type & param expression lowering
    # ------------------------------------------------------------------

    def _resolve_debruijn_name(self, depth: Int, index: Int) -> String:
        """Resolve a KGEN De Bruijn `(depth, index)` against active `param_scopes`."""
        return resolve_debruijn_name(self.param_scopes, depth, index)

    def _format_type_for_value(mut self, bc: MLIRBytecodeFile, type_idx: Int, depth: Int = 0) raises -> String:
        """Format a MLIR type attribute value cleanly (incl. `def[...](...) -> ...`)."""
        if type_idx < 0 or type_idx >= len(self.types) or depth > 8:
            return String("")
        self.decode_type(bc, type_idx)
        var rec = self.types[type_idx].copy()
        if rec.dialect_id == DIALECT_ID_KGEN and rec.tag == KgenTypeTag.GENERATOR_TYPE:
            var bf = self._field_at(rec, 1)
            var pf = self._field_at(rec, 2)
            var in_f = self._field_at(rec, 0)
            var out = String("def[")
            var pushed = False
            var pnames = List[String]()
            var p_tidxs = List[Int]()
            var ist = Int(in_f.list_span.start)
            for i in range(Int(in_f.list_span.count)):
                p_tidxs.append(Int(self.u32_pool[ist + i]))
            var pogs = List[Int]()
            if pf.present and pf.ref_idx >= 0:
                pogs = self._get_array_attr_elems(bc, Int(pf.ref_idx))
            for i in range(len(p_tidxs)):
                var pn = String("T", i)
                if i < len(pogs):
                    self.decode_attr(bc, pogs[i])
                    var par = self.attrs[pogs[i]].copy()
                    if par.dialect_id == DIALECT_ID_KGEN and par.tag == KgenAttrTag.POG_METADATA_ATTR:
                        var raw_n = self._get_string_attr(bc, Int(self._field_at(par, 0).ref_idx))
                        if raw_n.byte_length() > 0:
                            pn = _demangle_param_name(raw_n)
                pnames.append(pn)
                if i > 0:
                    out += ", "
                var ptid = self._lower_type_to_id(bc, p_tidxs[i], depth + 1)
                var pt_s = self._format_core_type(ptid)
                out += String(pn, ": ", pt_s)
            out += "]"
            if len(pnames) > 0:
                self.param_scopes.append(pnames^)
                self.param_scope_is_fn.append(True)
                pushed = True
            var body_s = self._format_type_for_value(bc, Int(bf.ref_idx), depth + 1)
            if pushed:
                _ = self.param_scopes.pop()
                _ = self.param_scope_is_fn.pop()
            if body_s.startswith("fn("):
                out += body_s[byte=2:]
            elif body_s.startswith("def("):
                out += body_s[byte=3:]
            else:
                out += body_s
            return out^
        if rec.dialect_id == DIALECT_ID_KGEN and rec.tag == KgenTypeTag.FUNC_TYPE:
            var vf = self._field_at(rec, 0)
            var mf = self._field_at(rec, 1)
            var raises = False
            var is_async = False
            var is_ref_result = False
            var convs = List[Int]()
            if mf.ref_idx >= 0:
                self.decode_attr(bc, Int(mf.ref_idx))
                var mr = self.attrs[Int(mf.ref_idx)].copy()
                if mr.dialect_id == DIALECT_ID_KGEN and mr.tag == KgenAttrTag.FN_METADATA_ATTR:
                    var cvf = self._field_at(mr, 0)
                    var cst = Int(cvf.list_span.start)
                    for i in range(Int(cvf.list_span.count)):
                        convs.append(Int(self.u32_pool[cst + i]))
                    var eff = Int(self._field_at(mr, 1).int_val)
                    raises = (eff & KgenFnEffects.THROWS) != 0
                    is_async = (eff & KgenFnEffects.ASYNC) != 0
                    is_ref_result = (eff & KgenFnEffects.REF_RESULT) != 0
            var vt_idx = Int(vf.ref_idx)
            var out = String("def(")
            if is_async:
                out = String("async def(")
            var ret_s = String("None")
            var has_ret = False
            if vt_idx >= 0:
                self.decode_type(bc, vt_idx)
                var bfr = self.types[vt_idx].copy()
                if bfr.dialect_id == DIALECT_ID_BUILTIN and bfr.tag == _BUILTIN_TYPE_FUNCTION:
                    var ist = Int(bfr.aux_list0.start)
                    var n_in = Int(bfr.aux_list0.count)
                    var emitted = 0
                    for i in range(n_in):
                        var rc = convs[i] if i < len(convs) else KgenArgConvention.IMM_REG
                        var raw_in_idx = Int(self.u32_pool[ist + i])
                        if _is_by_ref_error_conv(rc):
                            raises = True
                            continue
                        if _is_by_ref_result_conv(rc):
                            var rt_unwrapped = (
                                self._unwrap_one_ref_type(bc, raw_in_idx)
                                if is_ref_result
                                else self._unwrap_ref_type(bc, raw_in_idx)
                            )
                            var rtid = self._lower_type_to_id(bc, rt_unwrapped, depth + 1)
                            ret_s = self._format_core_type(rtid)
                            has_ret = True
                            continue
                        if emitted > 0:
                            out += ", "
                        if rc == KgenArgConvention.REF or rc == KgenArgConvention.MUT_REF:
                            var ref_s = self._format_core_type(
                                self._lower_type_to_id(bc, raw_in_idx, depth + 1)
                            )
                            if ref_s.startswith("ref ") or ref_s.startswith("ref["):
                                out += ref_s
                            else:
                                out += String("ref ", ref_s)
                        else:
                            var raw_ty = self._unwrap_ref_type(bc, raw_in_idx)
                            var tid = self._lower_type_to_id(bc, raw_ty, depth + 1)
                            if rc == KgenArgConvention.MUT or rc == KgenArgConvention.PACK_MUT:
                                out += "mut "
                            elif (
                                rc == KgenArgConvention.OWNED_REG
                                or rc == KgenArgConvention.OWNED_MEM
                                or rc == KgenArgConvention.PACK_OWNED_MEM
                            ):
                                out += "var "
                            elif rc == KgenArgConvention.DEINIT_MEM:
                                out += "deinit "
                            out += self._format_core_type(tid)
                        emitted += 1
                    if bfr.aux_list1.count > 0 and not has_ret:
                        var raw_ret_idx = Int(self.u32_pool[Int(bfr.aux_list1.start)])
                        var rt = (
                            raw_ret_idx
                            if is_ref_result
                            else self._unwrap_ref_type(bc, raw_ret_idx)
                        )
                        ret_s = self._format_core_type(self._lower_type_to_id(bc, rt, depth + 1))
            out += ")"
            if raises:
                out += " raises"
            out += String(" -> ", ret_s)
            return out^
        if rec.dialect_id == DIALECT_ID_LIT and rec.tag == LitTypeTag.TRAIT_TYPE:
            var syms_f = self._field_at(rec, 0)
            var sym_st = Int(syms_f.list_span.start)
            var sym_cnt = Int(syms_f.list_span.count)
            for si_ in range(sym_cnt):
                var ts_idx = Int(self.u32_pool[sym_st + si_])
                self.decode_attr(bc, ts_idx)
                var tsr = self.attrs[ts_idx].copy()
                var s_parts = self._get_symbol_ref_parts(bc, Int(self._field_at(tsr, 0).ref_idx))
                var leaf = s_parts[len(s_parts) - 1] if len(s_parts) > 0 else String("")
                if _is_closure_trait_name(leaf):
                    var pvf = self._field_at(tsr, 1)
                    if pvf.list_span.count >= 6:
                        var base_pv = Int(pvf.list_span.start)
                        var params_idx = Int(self.u32_pool[base_pv + 0])
                        var args_idx = Int(self.u32_pool[base_pv + 1])
                        var ret_idx = Int(self.u32_pool[base_pv + 2])
                        var meta_idx = Int(self.u32_pool[base_pv + 3])
                        var p_pogs_idx = Int(self.u32_pool[base_pv + 4])
                        # Unwrap QuoteAttr(0 -> quotedParam)
                        var p_names = List[String]()
                        self.decode_attr(bc, p_pogs_idx)
                        var pp_r = self.attrs[p_pogs_idx].copy()
                        if pp_r.dialect_id == DIALECT_ID_KGEN and pp_r.tag == KgenAttrTag.QUOTE_ATTR:
                            var inner_pl = Int(self._field_at(pp_r, 0).ref_idx)
                            var pogs = self._get_array_attr_elems(bc, inner_pl)
                            for pi in range(len(pogs)):
                                self.decode_attr(bc, pogs[pi])
                                var pr = self.attrs[pogs[pi]].copy()
                                if pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.POG_METADATA_ATTR:
                                    var nm = _demangle_param_name(self._get_string_attr(bc, Int(self._field_at(pr, 0).ref_idx)))
                                    if nm != "_Self":
                                        p_names.append(nm)
                        var param_types = self._get_array_attr_elems(bc, params_idx)
                        var arg_types = self._get_array_attr_elems(bc, args_idx)
                        var raises = False
                        var is_async = False
                        var is_ref_result = False
                        var cl_convs = List[Int]()
                        self.decode_attr(bc, meta_idx)
                        var mr = self.attrs[meta_idx].copy()
                        if mr.dialect_id == DIALECT_ID_KGEN and mr.tag == KgenAttrTag.FN_METADATA_ATTR:
                            var cvf = self._field_at(mr, 0)
                            var cst = Int(cvf.list_span.start)
                            for ci_ in range(Int(cvf.list_span.count)):
                                cl_convs.append(Int(self.u32_pool[cst + ci_]))
                            var eff = Int(self._field_at(mr, 1).int_val)
                            raises = (eff & KgenFnEffects.THROWS) != 0
                            is_async = (eff & KgenFnEffects.ASYNC) != 0
                            is_ref_result = (eff & KgenFnEffects.REF_RESULT) != 0
                        var out = String("async def") if is_async else String("def")
                        if len(param_types) > 0:
                            out += "["
                            for pi in range(len(param_types)):
                                if pi > 0:
                                    out += ", "
                                var pn = p_names[pi] if pi < len(p_names) else String("T", pi)
                                var pt_ai = param_types[pi]
                                self.decode_attr(bc, pt_ai)
                                var ptr = self.attrs[pt_ai].copy()
                                if ptr.dialect_id == DIALECT_ID_KGEN and ptr.tag == KgenAttrTag.QUOTE_ATTR:
                                    pt_ai = Int(self._field_at(ptr, 0).ref_idx)
                                    self.decode_attr(bc, pt_ai)
                                    ptr = self.attrs[pt_ai].copy()
                                var pt_s = String("AnyType")
                                if ptr.dialect_id == DIALECT_ID_KGEN and ptr.tag == KgenAttrTag.WRAPPED_TYPE_PARAM_ATTR:
                                    pt_s = self._format_type_for_value(bc, Int(self._field_at(ptr, 0).ref_idx), depth + 1)
                                out += String(pn, ": ", pt_s)
                            out += "]"
                        var conv_off = len(cl_convs) - len(arg_types)
                        if conv_off < 0:
                            conv_off = 0
                        var byref_ret_s = String("")
                        var emitted_args = 0
                        out += "("
                        for ai in range(len(arg_types)):
                            var rc = cl_convs[ai + conv_off] if (ai + conv_off) < len(cl_convs) else KgenArgConvention.IMM_REG
                            var at_ai = arg_types[ai]
                            self.decode_attr(bc, at_ai)
                            var atr = self.attrs[at_ai].copy()
                            if atr.dialect_id == DIALECT_ID_KGEN and atr.tag == KgenAttrTag.QUOTE_ATTR:
                                at_ai = Int(self._field_at(atr, 0).ref_idx)
                                self.decode_attr(bc, at_ai)
                                atr = self.attrs[at_ai].copy()
                            if _is_by_ref_error_conv(rc):
                                raises = True
                                continue
                            var is_byref_res = _is_by_ref_result_conv(rc)
                            var at_s = String("AnyType")
                            if atr.dialect_id == DIALECT_ID_KGEN and atr.tag == KgenAttrTag.WRAPPED_TYPE_PARAM_ATTR:
                                var raw_at_idx = Int(self._field_at(atr, 0).ref_idx)
                                if is_byref_res:
                                    var rt_u = (
                                        self._unwrap_one_ref_type(bc, raw_at_idx)
                                        if is_ref_result
                                        else self._unwrap_ref_type(bc, raw_at_idx)
                                    )
                                    at_s = self._format_type_for_value(bc, rt_u, depth + 1)
                                elif rc == KgenArgConvention.REF or rc == KgenArgConvention.MUT_REF:
                                    var ref_s = self._format_type_for_value(bc, raw_at_idx, depth + 1)
                                    at_s = (
                                        ref_s
                                        if (ref_s.startswith("ref ") or ref_s.startswith("ref["))
                                        else String("ref ", ref_s)
                                    )
                                else:
                                    at_s = self._format_type_for_value(bc, self._unwrap_ref_type(bc, raw_at_idx), depth + 1)
                            if is_byref_res:
                                byref_ret_s = at_s
                                continue
                            if emitted_args > 0:
                                out += ", "
                            if rc == KgenArgConvention.MUT or rc == KgenArgConvention.PACK_MUT:
                                out += "mut "
                            elif (
                                rc == KgenArgConvention.OWNED_REG
                                or rc == KgenArgConvention.OWNED_MEM
                                or rc == KgenArgConvention.PACK_OWNED_MEM
                            ):
                                out += "var "
                            elif rc == KgenArgConvention.DEINIT_MEM:
                                out += "deinit "
                            out += at_s
                            emitted_args += 1
                        out += ")"
                        if raises:
                            out += " raises"
                        var rt_s = String("None")
                        if byref_ret_s.byte_length() > 0:
                            rt_s = byref_ret_s
                        else:
                            var rt_ai = ret_idx
                            self.decode_attr(bc, rt_ai)
                            var rtr = self.attrs[rt_ai].copy()
                            if rtr.dialect_id == DIALECT_ID_KGEN and rtr.tag == KgenAttrTag.QUOTE_ATTR:
                                rt_ai = Int(self._field_at(rtr, 0).ref_idx)
                                self.decode_attr(bc, rt_ai)
                                rtr = self.attrs[rt_ai].copy()
                            if rtr.dialect_id == DIALECT_ID_KGEN and rtr.tag == KgenAttrTag.WRAPPED_TYPE_PARAM_ATTR:
                                var raw_rt_idx = Int(self._field_at(rtr, 0).ref_idx)
                                var rt_unwrapped = (
                                    raw_rt_idx
                                    if is_ref_result
                                    else self._unwrap_ref_type(bc, raw_rt_idx)
                                )
                                rt_s = self._format_type_for_value(bc, rt_unwrapped, depth + 1)
                            if raises and rt_s == "Bool":
                                rt_s = String("None")
                        out += String(" -> ", rt_s)
                        return out^
        var tid = self._lower_type_to_id(bc, type_idx, depth + 1)
        return self._format_core_type(tid)

    def _format_core_type(self, tid: TypeId, depth: Int = 0) -> String:
        # Mirrors `base_image.mojo:format_type` so `WRAPPED_TYPE_PARAM_ATTR` preserves
        # nominal parameter arguments (e.g. `CStringSpan[ImmStaticOrigin]`, `Pointer[...]`).
        if depth > 16 or not tid.is_valid():
            return String("")
        var rec = self.mod.types.get(tid)
        var k = rec.kind
        if k == CoreTypeKind.SIMD:
            var dt_rec = self.mod.types.get(TypeId(rec.primary_type))
            var dt_s = (
                self.mod.resolve_str(SymId(dt_rec.name_sym))
                if dt_rec.name_sym != INVALID_RAW_ID
                else String("DType")
            )
            var w_s = self._format_param_expr_short(ParamExprId(rec.param_expr))
            if w_s == "1":
                if dt_s == "DType.int":
                    return String("Int")
                if dt_s == "DType.uint":
                    return String("UInt")
                if dt_s == "DType.bool":
                    return String("Bool")
                if dt_s == "DType.float64":
                    return String("Float64")
                if dt_s == "DType.float32":
                    return String("Float32")
                if dt_s == "DType.float16":
                    return String("Float16")
                if dt_s == "DType.bfloat16":
                    return String("BFloat16")
                return String("Scalar[", dt_s, "]")
            return String("SIMD[", dt_s, ", ", w_s, "]")
        if (
            k == CoreTypeKind.ALIAS_REF
            or k == CoreTypeKind.STRUCT
            or k == CoreTypeKind.TRAIT
            or k == CoreTypeKind.UNION
            or k == CoreTypeKind.ENUM
            or k == CoreTypeKind.MODULE
            or k == CoreTypeKind.TYPE_PARAM
        ):
            var name = (
                self.mod.resolve_str(SymId(rec.name_sym))
                if rec.name_sym != INVALID_RAW_ID
                else String("")
            )
            if rec.child_count == 0 and rec.param_count == 0:
                return name^
            var params_out = String("")
            var emitted = 0
            var cstart = Int(rec.child_start)
            for i in range(Int(rec.child_count)):
                var cs = self._format_core_type(
                    self.mod.types.children[cstart + i], depth + 1
                )
                if cs.byte_length() == 0:
                    continue
                if emitted > 0:
                    params_out += ", "
                params_out += cs
                emitted += 1
            var pstart = Int(rec.param_start)
            var pcount = Int(rec.param_count)
            if pcount > 0:
                var raw_ps = List[ParamExprId](capacity=pcount)
                for pi in range(pcount):
                    raw_ps.append(self.mod.types.param_args[pstart + pi])
                var canon_ps = self._canonicalize_origin_param_exprs(
                    raw_ps, depth + 1
                )
                for pi in range(len(canon_ps)):
                    var ps = self._format_param_expr_full(
                        canon_ps[pi], depth + 1
                    )
                    if ps.byte_length() == 0:
                        continue
                    if emitted > 0:
                        params_out += ", "
                    params_out += ps
                    emitted += 1
            if emitted == 0:
                return name^
            return String(name, "[", params_out, "]")
        if k == CoreTypeKind.TUPLE:
            var out = String("Tuple[")
            var cstart = Int(rec.child_start)
            for i in range(Int(rec.child_count)):
                if i > 0:
                    out += ", "
                out += self._format_core_type(
                    self.mod.types.children[cstart + i], depth + 1
                )
            out += "]"
            return out^
        if k == CoreTypeKind.LIST_TYPE:
            return String(
                "List[",
                self._format_core_type(TypeId(rec.primary_type), depth + 1),
                "]",
            )
        if k == CoreTypeKind.ARRAY:
            return String(
                "InlineArray[",
                self._format_core_type(TypeId(rec.primary_type), depth + 1),
                "]",
            )
        if k == CoreTypeKind.POINTER:
            return String(
                "Pointer[",
                self._format_core_type(TypeId(rec.primary_type), depth + 1),
                "]",
            )
        if k == CoreTypeKind.REF:
            var inner = self._format_core_type(
                TypeId(rec.primary_type), depth + 1
            )
            if rec.param_expr != INVALID_RAW_ID:
                var origin_s = self._format_param_expr_full(
                    ParamExprId(rec.param_expr), depth + 1
                )
                if origin_s.byte_length() > 0:
                    return String("ref[", origin_s, "] ", inner)
            var kw = "mut " if (rec.flags & TYPE_FLAG_MUT) != 0 else ""
            return String("ref ", kw, inner)
        if k == CoreTypeKind.FN:
            var out = String("fn(")
            var cstart = Int(rec.child_start)
            for i in range(Int(rec.child_count)):
                if i > 0:
                    out += ", "
                out += self._format_core_type(
                    self.mod.types.children[cstart + i], depth + 1
                )
            out += ")"
            if (rec.flags & TYPE_FLAG_RAISES) != 0:
                out += " raises"
            if rec.primary_type != INVALID_RAW_ID:
                out += " -> "
                out += self._format_core_type(
                    TypeId(rec.primary_type), depth + 1
                )
            return out^
        if k == CoreTypeKind.META_TYPE:
            return String(
                "type[",
                self._format_core_type(TypeId(rec.primary_type), depth + 1),
                "]",
            )
        if k == CoreTypeKind.VARIADIC_PACK:
            return String(
                "*",
                self._format_core_type(TypeId(rec.primary_type), depth + 1),
            )
        return self.mod.types.format_type(tid, self.mod.strings, depth)

    def _canonicalize_origin_param_exprs(
        self, p_exprs: List[ParamExprId], depth: Int = 0
    ) -> List[ParamExprId]:
        """Drop compiler-internal `Origin[mut, _mlir_origin]` wrapper duplicate
        immediately following its raw `_mlir_origin` parameter (matches `mojo doc`)."""
        if len(p_exprs) < 2:
            return p_exprs.copy()
        var out = List[ParamExprId](capacity=len(p_exprs))
        var pi = 0
        while pi < len(p_exprs):
            var ps = self._format_param_expr_full(p_exprs[pi], depth)
            if pi + 1 < len(p_exprs):
                var pn = self._format_param_expr_full(p_exprs[pi + 1], depth)
                if (
                    pn.startswith("Origin[")
                    and ps.byte_length() > 0
                    and pn.endswith(String(", ", ps, "]"))
                ):
                    out.append(p_exprs[pi])
                    pi += 2
                    continue
            out.append(p_exprs[pi])
            pi += 1
        return out^

    def _format_param_expr_full(self, pid: ParamExprId, depth: Int = 0) -> String:
        if depth > 16 or not pid.is_valid():
            return String("")
        var n = self.mod.param_exprs.get(pid)
        var op = n.op
        if op == ParamOpKind.INT_CONST:
            return String(n.as_int())
        if op == ParamOpKind.BOOL_CONST:
            return String("True") if n.as_bool() else String("False")
        if op == ParamOpKind.STRING_CONST:
            if n.sym_id != INVALID_RAW_ID:
                return self.mod.resolve_str(SymId(n.sym_id))
            return String("")
        if op == ParamOpKind.DTYPE_CONST:
            if n.sym_id != INVALID_RAW_ID:
                return self.mod.resolve_str(SymId(n.sym_id))
            return String("DType")
        if op == ParamOpKind.UNIT_CONST:
            return String("None")
        if op == ParamOpKind.PARAM_REF or op == ParamOpKind.UNKNOWN_SYMBOLIC:
            if n.sym_id != INVALID_RAW_ID:
                return self.mod.resolve_str(SymId(n.sym_id))
            return String("")
        if op == ParamOpKind.DEBRUIJN:
            var rname = self._resolve_debruijn_name(
                Int(n.debruijn_depth()), Int(n.debruijn_index())
            )
            if rname.byte_length() > 0:
                return rname^
            return String("T", Int(n.debruijn_index()))
        var args = self.mod.param_exprs.get_args(pid)
        if op == ParamOpKind.TUPLE:
            var out = String("(")
            for i in range(len(args)):
                if i > 0:
                    out += ", "
                out += self._format_param_expr_full(args[i], depth + 1)
            out += ")"
            return out^
        if op == ParamOpKind.LIST:
            var out = String("[")
            for i in range(len(args)):
                if i > 0:
                    out += ", "
                out += self._format_param_expr_full(args[i], depth + 1)
            out += "]"
            return out^
        if op == ParamOpKind.SELECT and len(args) == 3:
            var c_s = self._format_param_expr_full(args[0], depth + 1)
            var t_s = self._format_param_expr_full(args[1], depth + 1)
            var f_s = self._format_param_expr_full(args[2], depth + 1)
            return String(t_s, " if ", c_s, " else ", f_s)
        if op == ParamOpKind.APPLY and n.sym_id != INVALID_RAW_ID:
            var fn_s = self.mod.resolve_str(SymId(n.sym_id))
            if len(args) == 0:
                return String(fn_s, "()")
            var out = String(fn_s, "(")
            for i in range(len(args)):
                if i > 0:
                    out += ", "
                out += self._format_param_expr_full(args[i], depth + 1)
            out += ")"
            return out^
        if len(args) == 1:
            var a0 = self._format_param_expr_full(args[0], depth + 1)
            if op == ParamOpKind.NOT:
                return String("not ", a0)
            if op == ParamOpKind.NEG:
                return String("-", a0)
            if op == ParamOpKind.BIT_NOT:
                return String("~", a0)
            if op == ParamOpKind.POS:
                return String("+", a0)
        if len(args) == 2:
            var lhs = self._format_param_expr_full(args[0], depth + 1)
            var rhs = self._format_param_expr_full(args[1], depth + 1)
            if op == ParamOpKind.ADD:
                return String(lhs, " + ", rhs)
            if op == ParamOpKind.SUB:
                return String(lhs, " - ", rhs)
            if op == ParamOpKind.MUL:
                return String(lhs, " * ", rhs)
            if op == ParamOpKind.DIV:
                return String(lhs, " / ", rhs)
            if op == ParamOpKind.FLOOR_DIV:
                return String(lhs, " // ", rhs)
            if op == ParamOpKind.MOD:
                return String(lhs, " % ", rhs)
            if op == ParamOpKind.POW:
                var l_op = ParamOpKind.UNKNOWN_SYMBOLIC
                var l_neg = lhs.startswith("-")
                if args[0].is_valid():
                    var l_node = self.mod.param_exprs.get(args[0])
                    l_op = l_node.op
                    if l_op == ParamOpKind.INT_CONST and l_node.as_int() < 0:
                        l_neg = True
                var r_op = ParamOpKind.UNKNOWN_SYMBOLIC
                if args[1].is_valid():
                    r_op = self.mod.param_exprs.get(args[1]).op
                if _pow_lhs_needs_parens(l_op, l_neg):
                    lhs = String("(", lhs, ")")
                if _pow_rhs_needs_parens(r_op):
                    rhs = String("(", rhs, ")")
                return String(lhs, " ** ", rhs)
            if op == ParamOpKind.BIT_AND:
                return String(lhs, " & ", rhs)
            if op == ParamOpKind.BIT_OR:
                return String(lhs, " | ", rhs)
            if op == ParamOpKind.BIT_XOR:
                return String(lhs, " ^ ", rhs)
            if op == ParamOpKind.SHL:
                return String(lhs, " << ", rhs)
            if op == ParamOpKind.SHR:
                return String(lhs, " >> ", rhs)
            if op == ParamOpKind.EQ:
                return String(lhs, " == ", rhs)
            if op == ParamOpKind.NE:
                return String(lhs, " != ", rhs)
            if op == ParamOpKind.LT:
                return String(lhs, " < ", rhs)
            if op == ParamOpKind.LE:
                return String(lhs, " <= ", rhs)
            if op == ParamOpKind.GT:
                return String(lhs, " > ", rhs)
            if op == ParamOpKind.GE:
                return String(lhs, " >= ", rhs)
            if op == ParamOpKind.LOG_AND:
                return String(lhs, " and ", rhs)
            if op == ParamOpKind.LOG_OR:
                return String(lhs, " or ", rhs)
        if n.sym_id != INVALID_RAW_ID:
            return self.mod.resolve_str(SymId(n.sym_id))
        return String(op.as_str())

    def _format_param_expr_short(self, pid: ParamExprId) -> String:
        if not pid.is_valid():
            return String("?")
        var n = self.mod.param_exprs.get(pid)
        if n.op == ParamOpKind.INT_CONST:
            return String(n.as_int())
        if n.op == ParamOpKind.BOOL_CONST:
            return String("True") if n.as_bool() else String("False")
        if n.op == ParamOpKind.DTYPE_CONST or n.op == ParamOpKind.STRING_CONST or n.op == ParamOpKind.PARAM_REF or n.op == ParamOpKind.UNKNOWN_SYMBOLIC:
            if n.sym_id != INVALID_RAW_ID:
                return self.mod.resolve_str(SymId(n.sym_id))
        if n.op == ParamOpKind.DEBRUIJN:
            var rname = self._resolve_debruijn_name(
                Int(n.debruijn_depth()), Int(n.debruijn_index())
            )
            if rname.byte_length() > 0:
                return rname^
            return String("T", Int(n.debruijn_index()))
        return String("?")

    def _unwrap_ref_type(mut self, bc: MLIRBytecodeFile, type_idx: Int) raises -> Int:
        var cur = type_idx
        for _ in range(4):
            if cur < 0 or cur >= len(self.types):
                break
            self.decode_type(bc, cur)
            var tr = self.types[cur].copy()
            if tr.dialect_id == DIALECT_ID_LIT and tr.tag == LitTypeTag.REF_TYPE:
                var inner = Int(self._field_at(tr, 0).ref_idx)
                if inner >= 0:
                    cur = inner
                    continue
            break
        return cur

    def _unwrap_one_ref_type(mut self, bc: MLIRBytecodeFile, type_idx: Int) raises -> Int:
        """Peel at most one `LitTypeTag.REF_TYPE` wrapper (for ABI byref result of `ref` returns)."""
        if type_idx < 0 or type_idx >= len(self.types):
            return type_idx
        self.decode_type(bc, type_idx)
        var tr = self.types[type_idx].copy()
        if tr.dialect_id == DIALECT_ID_LIT and tr.tag == LitTypeTag.REF_TYPE:
            var inner = Int(self._field_at(tr, 0).ref_idx)
            if inner >= 0:
                return inner
        return type_idx

    def _resolve_implicit_origin_name(self, scope_depth: Int, index: Int) -> String:
        """Resolve `ImplicitOriginRefAttr(depth, index)` and strip trailing `._mlir_origin`."""
        return resolve_implicit_origin_name(
            self.param_scopes, scope_depth, index
        )

    def _extract_sugared_name(mut self, bc: MLIRBytecodeFile, attr_idx: Int) raises -> String:
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return String("")
        self.decode_attr(bc, attr_idx)
        var sr = self.attrs[attr_idx].copy()
        if sr.dialect_id == DIALECT_ID_KGEN:
            if sr.tag == KgenAttrTag.PARAM_DECL_REF_ATTR:
                var raw_n = self._get_string_attr(bc, Int(self._field_at(sr, 0).ref_idx))
                return _demangle_param_name(raw_n)
            if sr.tag == KgenAttrTag.TYPE_GENERATOR_REF_ATTR or sr.tag == KgenAttrTag.TYPE_INSTANCE_REF_ATTR:
                var parts = self._get_symbol_ref_parts(bc, Int(self._field_at(sr, 0).ref_idx))
                if len(parts) > 0:
                    return parts[len(parts) - 1]
            if sr.tag == KgenAttrTag.PARAM_INDEX_REF_ATTR:
                var df = self._field_at(sr, 0)
                var ix = self._field_at(sr, 1)
                if df.int_val < 0 or ix.int_val < 0:
                    return String("")
                return self._resolve_debruijn_name(Int(df.int_val), Int(ix.int_val))
            if sr.tag == KgenAttrTag.SUGAR_ATTR:
                var s_f = self._field_at(sr, 2)
                if s_f.ref_idx >= 0:
                    return self._extract_sugared_name(bc, Int(s_f.ref_idx))
        return String("")

    def _lower_param_attr_to_expr(mut self, bc: MLIRBytecodeFile,attr_idx: Int, depth: Int = 0) raises -> ParamExprId:
        if attr_idx < 0 or attr_idx >= len(self.attrs) or depth > 12:
            return ParamExprId.INVALID
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_BUILTIN:
            if rec.tag == _BUILTIN_ATTR_INTEGER:
                var bw = self._type_bit_width(bc, Int(rec.aux_u32))
                if bw == 1:
                    return self.mod.param_exprs.bool_const(rec.aux_i64 != 0)
                return self.mod.param_exprs.int_const(rec.aux_i64)
            if rec.tag == _BUILTIN_ATTR_STRING or rec.tag == _BUILTIN_ATTR_STRING_WITH_TYPE:
                return self.mod.param_exprs.string_const(rec.str_sym)
            if rec.tag == _BUILTIN_ATTR_UNIT:
                return self.mod.param_exprs.unit_const()
            if rec.tag == _BUILTIN_ATTR_TYPE:
                var t_idx = Int(rec.aux_u32)
                var tid = self._lower_type_to_id(bc, t_idx, depth + 1)
                var tstr = self.mod.types.format_type(tid, self.mod.strings)
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str(tstr)
                )
            if rec.tag == _BUILTIN_ATTR_ARRAY:
                var elems = self._get_array_attr_elems(bc, attr_idx)
                var args = List[ParamExprId](capacity=len(elems))
                for i in range(len(elems)):
                    var p = self._lower_param_attr_to_expr(bc, elems[i], depth + 1)
                    if p.is_valid():
                        args.append(p)
                return self.mod.param_exprs.tuple_expr(args)
            return ParamExprId.INVALID
        if rec.dialect_id == DIALECT_ID_POP:
            if rec.tag == PopAttrTag.INT_LITERAL_ATTR:
                var fv0 = self._field_at(rec, 0)
                return self.mod.param_exprs.int_const(fv0.int_val)
            if rec.tag == PopAttrTag.FLOAT_LITERAL_ATTR:
                # upstream: Mojo/include/Mojo/POPDialect/POPDialectBytecode.td:102
                # field 0 = special (FloatLiteralSpecialValuesAttr), field 1 = rational (OptionalIPRational)
                var sf = self._field_at(rec, 0)
                if sf.ref_idx >= 0:
                    self.decode_attr(bc, Int(sf.ref_idx))
                    var sp_rec = self.attrs[Int(sf.ref_idx)].copy()
                    var sp_val = Int(self._field_at(sp_rec, 0).int_val)
                    if sp_val == 1:
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str("-0.0")
                        )
                    if sp_val == 2:
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str("inf")
                        )
                    if sp_val == 3:
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str("-inf")
                        )
                    if sp_val == 4:
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str("nan")
                        )
                var rf = self._field_at(rec, 1)
                if rf.present and rf.word_span.count >= 2:
                    var num_w = self.u64_pool[Int(rf.word_span.start)]
                    var den_w = self.u64_pool[Int(rf.word_span.start) + 1]
                    if den_w == 1:
                        return self.mod.param_exprs.int_const(Int64(num_w))
                    if den_w != 0:
                        var fval = Float64(Int64(num_w)) / Float64(Int64(den_w))
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(fval))
                        )
            if (
                rec.tag == PopAttrTag.INT_LITERAL_CONVERT_ATTR
                or rec.tag == PopAttrTag.FLOAT_LITERAL_CONVERT_ATTR
            ):
                var inf = self._field_at(rec, 1)
                if inf.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(inf.ref_idx), depth + 1)
            if (
                rec.tag == PopAttrTag.INT_TO_FLOAT_LITERAL_ATTR
                or rec.tag == PopAttrTag.FLOAT_TO_INT_LITERAL_ATTR
            ):
                var inf = self._field_at(rec, 0)
                if inf.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(inf.ref_idx), depth + 1)
            if rec.tag == PopAttrTag.ARRAY_ATTR:
                # upstream: Mojo/include/Mojo/POPDialect/POPDialectBytecode.td:70
                var vf = self._field_at(rec, 0)
                var st = Int(vf.list_span.start)
                var cnt = Int(vf.list_span.count)
                var args = List[ParamExprId](capacity=cnt)
                for i in range(cnt):
                    var p = self._lower_param_attr_to_expr(
                        bc, Int(self.u32_pool[st + i]), depth + 1
                    )
                    if not p.is_valid():
                        return ParamExprId.INVALID
                    args.append(p)
                return self.mod.param_exprs.tuple_expr(args)
            if rec.tag == PopAttrTag.ATOMIC_ORDERING_ATTR:
                var ev = Int(self._field_at(rec, 0).int_val)
                var en = PopAtomicOrdering.name(ev)
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str(en if en != "" else StaticString("atomic_ordering"))
                )
            if rec.tag == PopAttrTag.ATOMIC_BIN_OP_ATTR:
                var ev = Int(self._field_at(rec, 0).int_val)
                var en = PopAtomicBinOp.name(ev)
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str(en if en != "" else StaticString("atomic_bin_op"))
                )
            if rec.tag == PopAttrTag.FASTMATH_FLAGS_ATTR:
                var ev = Int(self._field_at(rec, 0).int_val)
                var en = PopFastmathFlags.name(ev)
                if en != "":
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(en)
                    )
                var fbuf = String("")
                for shift in range(7):
                    var bit = 1 << shift
                    if (ev & bit) != 0:
                        if fbuf.byte_length() > 0:
                            fbuf.write("|")
                        fbuf.write(PopFastmathFlags.name(bit))
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str(fbuf if fbuf.byte_length() > 0 else String(ev))
                )
            if rec.tag == PopAttrTag.GLOBAL_ALLOC_ADDRESS_SPACE_ATTR:
                var ev = Int(self._field_at(rec, 0).int_val)
                var en = PopGlobalAllocAddressSpace.name(ev)
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str(en if en != "" else StaticString("global_alloc_addr_space"))
                )
            if (
                rec.tag == PopAttrTag.UNION_ATTR
                or rec.tag == PopAttrTag.VARIADIC_TO_ARRAY_ATTR
            ):
                var f0 = self._field_at(rec, 0)
                if f0.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(f0.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == PopAttrTag.CAST_ATTR:
                var f0 = self._field_at(rec, 0)
                if f0.ref_idx >= 0:
                    var inner = self._lower_param_attr_to_expr(bc, Int(f0.ref_idx), depth + 1)
                    if inner.is_valid():
                        return inner
                var f1 = self._field_at(rec, 1)
                if f1.kind == FIELD_TYPE and f1.ref_idx >= 0:
                    var tid = self._lower_type_to_id(bc, Int(f1.ref_idx), depth + 1)
                    var ts = self._format_core_type(tid)
                    if ts.byte_length() > 0 and ts != "<error>":
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(ts)
                        )
                return ParamExprId.INVALID
            if rec.tag == PopAttrTag.D_TYPE_TO_UI8_ATTR:
                var f0 = self._field_at(rec, 0)
                var v = self._lower_param_attr_to_expr(bc, Int(f0.ref_idx), depth + 1)
                if v.is_valid():
                    var vn = self.mod.param_exprs.get(v)
                    if vn.op == ParamOpKind.DTYPE_CONST:
                        return self.mod.param_exprs.int_const(Int64(vn.payload))
                    var args = List[ParamExprId](capacity=1)
                    args.append(v)
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str("dtype_to_ui8"), args
                    )
            if rec.tag == PopAttrTag.D_TYPE_FROM_UI8_ATTR:
                var f0 = self._field_at(rec, 0)
                var v = self._lower_param_attr_to_expr(bc, Int(f0.ref_idx), depth + 1)
                if v.is_valid():
                    var vn = self.mod.param_exprs.get(v)
                    if vn.op == ParamOpKind.INT_CONST:
                        var dt_code = UInt8(vn.as_int() & 0xFF)
                        var dt_sym = self.mod.intern_str(_dtype_name(dt_code))
                        return self.mod.param_exprs.dtype_const(UInt64(dt_code), dt_sym)
                    var args = List[ParamExprId](capacity=1)
                    args.append(v)
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str("dtype_from_ui8"), args
                    )
            if (
                rec.tag == PopAttrTag.SIMD_SUB_ATTR
                or rec.tag == PopAttrTag.SIMD_SHL_ATTR
                or rec.tag == PopAttrTag.SIMD_SHR_ATTR
            ):
                var lhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                var rhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 1).ref_idx), depth + 1
                )
                if lhs.is_valid() and rhs.is_valid():
                    var bop = ParamOpKind.SUB
                    if rec.tag == PopAttrTag.SIMD_SHL_ATTR:
                        bop = ParamOpKind.SHL
                    elif rec.tag == PopAttrTag.SIMD_SHR_ATTR:
                        bop = ParamOpKind.SHR
                    return self.mod.param_exprs.binary(bop, lhs, rhs)
            if rec.tag == PopAttrTag.SIMD_NEG_ATTR:
                var opv = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                if opv.is_valid():
                    return self.mod.param_exprs.unary(ParamOpKind.NEG, opv)
            if (
                rec.tag == PopAttrTag.SIMD_CEIL_ATTR
                or rec.tag == PopAttrTag.SIMD_FLOOR_ATTR
                or rec.tag == PopAttrTag.SIMD_TRUNC_ATTR
                or rec.tag == PopAttrTag.SIMD_ABS_ATTR
                or rec.tag == PopAttrTag.SIMD_ROUND_ATTR
                or rec.tag == PopAttrTag.SIMD_REDUCE_OR_ATTR
                or rec.tag == PopAttrTag.SIMD_REDUCE_AND_ATTR
            ):
                var opv = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                if opv.is_valid():
                    var fn_nm: StaticString = "ceil"
                    if rec.tag == PopAttrTag.SIMD_FLOOR_ATTR:
                        fn_nm = "floor"
                    elif rec.tag == PopAttrTag.SIMD_TRUNC_ATTR:
                        fn_nm = "trunc"
                    elif rec.tag == PopAttrTag.SIMD_ABS_ATTR:
                        fn_nm = "abs"
                    elif rec.tag == PopAttrTag.SIMD_ROUND_ATTR:
                        fn_nm = "round"
                    elif rec.tag == PopAttrTag.SIMD_REDUCE_OR_ATTR:
                        fn_nm = "reduce_or"
                    elif rec.tag == PopAttrTag.SIMD_REDUCE_AND_ATTR:
                        fn_nm = "reduce_and"
                    var args = List[ParamExprId](capacity=1)
                    args.append(opv)
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str(fn_nm), args
                    )
            if rec.tag == PopAttrTag.INT_LITERAL_BIN_ATTR:
                var lhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                var rhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 1).ref_idx), depth + 1
                )
                var ok_idx = Int(self._field_at(rec, 2).ref_idx)
                if lhs.is_valid() and rhs.is_valid() and ok_idx >= 0:
                    self.decode_attr(bc, ok_idx)
                    var ok_ev = Int(self._field_at(self.attrs[ok_idx], 0).int_val)
                    var bop = ParamOpKind.UNKNOWN_SYMBOLIC
                    if ok_ev == PopIntLiteralBinKind.ADD:
                        bop = ParamOpKind.ADD
                    elif ok_ev == PopIntLiteralBinKind.SUB:
                        bop = ParamOpKind.SUB
                    elif ok_ev == PopIntLiteralBinKind.MUL:
                        bop = ParamOpKind.MUL
                    elif ok_ev == PopIntLiteralBinKind.FLOOR_DIV:
                        bop = ParamOpKind.FLOOR_DIV
                    elif ok_ev == PopIntLiteralBinKind.MOD:
                        bop = ParamOpKind.MOD
                    elif ok_ev == PopIntLiteralBinKind.LSHIFT:
                        bop = ParamOpKind.SHL
                    elif ok_ev == PopIntLiteralBinKind.RSHIFT:
                        bop = ParamOpKind.SHR
                    elif ok_ev == PopIntLiteralBinKind.AND:
                        bop = ParamOpKind.BIT_AND
                    elif ok_ev == PopIntLiteralBinKind.OR:
                        bop = ParamOpKind.BIT_OR
                    elif ok_ev == PopIntLiteralBinKind.XOR:
                        bop = ParamOpKind.BIT_XOR
                    elif ok_ev == PopIntLiteralBinKind.POW:
                        bop = ParamOpKind.POW
                    if bop != ParamOpKind.UNKNOWN_SYMBOLIC:
                        return self.mod.param_exprs.binary(bop, lhs, rhs)
            if rec.tag == PopAttrTag.INT_LITERAL_CMP_ATTR:
                var pred_idx = Int(self._field_at(rec, 0).ref_idx)
                var lhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 1).ref_idx), depth + 1
                )
                var rhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 2).ref_idx), depth + 1
                )
                if lhs.is_valid() and rhs.is_valid() and pred_idx >= 0:
                    self.decode_attr(bc, pred_idx)
                    var pv = Int(self._field_at(self.attrs[pred_idx], 0).int_val)
                    var cop = ParamOpKind.UNKNOWN_SYMBOLIC
                    if pv == PopIntLiteralCmpPred.EQ:
                        cop = ParamOpKind.EQ
                    elif pv == PopIntLiteralCmpPred.NE:
                        cop = ParamOpKind.NE
                    elif pv == PopIntLiteralCmpPred.LT:
                        cop = ParamOpKind.LT
                    elif pv == PopIntLiteralCmpPred.LE:
                        cop = ParamOpKind.LE
                    elif pv == PopIntLiteralCmpPred.GT:
                        cop = ParamOpKind.GT
                    elif pv == PopIntLiteralCmpPred.GE:
                        cop = ParamOpKind.GE
                    if cop != ParamOpKind.UNKNOWN_SYMBOLIC:
                        return self.mod.param_exprs.binary(cop, lhs, rhs)
            if rec.tag == PopAttrTag.FLOAT_LITERAL_BIN_ATTR:
                var lhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                var rhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 1).ref_idx), depth + 1
                )
                var ok_idx = Int(self._field_at(rec, 2).ref_idx)
                if lhs.is_valid() and rhs.is_valid() and ok_idx >= 0:
                    self.decode_attr(bc, ok_idx)
                    var ok_ev = Int(self._field_at(self.attrs[ok_idx], 0).int_val)
                    var bop = ParamOpKind.UNKNOWN_SYMBOLIC
                    if ok_ev == PopFloatLiteralBinKind.ADD:
                        bop = ParamOpKind.ADD
                    elif ok_ev == PopFloatLiteralBinKind.SUB:
                        bop = ParamOpKind.SUB
                    elif ok_ev == PopFloatLiteralBinKind.MUL:
                        bop = ParamOpKind.MUL
                    elif ok_ev == PopFloatLiteralBinKind.TRUE_DIV:
                        bop = ParamOpKind.DIV
                    elif ok_ev == PopFloatLiteralBinKind.FLOOR_DIV:
                        bop = ParamOpKind.FLOOR_DIV
                    if bop != ParamOpKind.UNKNOWN_SYMBOLIC:
                        return self.mod.param_exprs.binary(bop, lhs, rhs)
            if rec.tag == PopAttrTag.FLOAT_LITERAL_CMP_ATTR:
                var pred_idx = Int(self._field_at(rec, 0).ref_idx)
                var lhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 1).ref_idx), depth + 1
                )
                var rhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 2).ref_idx), depth + 1
                )
                if lhs.is_valid() and rhs.is_valid() and pred_idx >= 0:
                    self.decode_attr(bc, pred_idx)
                    var pv = Int(self._field_at(self.attrs[pred_idx], 0).int_val)
                    var cop = ParamOpKind.UNKNOWN_SYMBOLIC
                    if pv == PopFloatLiteralCmpPred.EQ:
                        cop = ParamOpKind.EQ
                    elif pv == PopFloatLiteralCmpPred.NE:
                        cop = ParamOpKind.NE
                    elif pv == PopFloatLiteralCmpPred.LT:
                        cop = ParamOpKind.LT
                    elif pv == PopFloatLiteralCmpPred.LE:
                        cop = ParamOpKind.LE
                    elif pv == PopFloatLiteralCmpPred.GT:
                        cop = ParamOpKind.GT
                    elif pv == PopFloatLiteralCmpPred.GE:
                        cop = ParamOpKind.GE
                    if cop != ParamOpKind.UNKNOWN_SYMBOLIC:
                        return self.mod.param_exprs.binary(cop, lhs, rhs)
            if rec.tag == PopAttrTag.STRING_SIZE_ATTR:
                var sv = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                if sv.is_valid():
                    var sn = self.mod.param_exprs.get(sv)
                    if sn.op == ParamOpKind.STRING_CONST and sn.sym_id != INVALID_RAW_ID:
                        return self.mod.param_exprs.int_const(
                            Int64(self.mod.resolve_str(SymId(sn.sym_id)).byte_length())
                        )
                    var args = List[ParamExprId](capacity=1)
                    args.append(sv)
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str("len"), args
                    )
            if rec.tag == PopAttrTag.STRING_CONCAT_ATTR:
                var lhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                var rhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 1).ref_idx), depth + 1
                )
                if lhs.is_valid() and rhs.is_valid():
                    var ln = self.mod.param_exprs.get(lhs)
                    var rn = self.mod.param_exprs.get(rhs)
                    if (
                        ln.op == ParamOpKind.STRING_CONST
                        and rn.op == ParamOpKind.STRING_CONST
                        and ln.sym_id != INVALID_RAW_ID
                        and rn.sym_id != INVALID_RAW_ID
                    ):
                        var joined = String(
                            self.mod.resolve_str(SymId(ln.sym_id)),
                            self.mod.resolve_str(SymId(rn.sym_id)),
                        )
                        return self.mod.param_exprs.string_const(
                            self.mod.intern_str(joined)
                        )
                    return self.mod.param_exprs.binary(ParamOpKind.ADD, lhs, rhs)
            return self.mod.param_exprs.unknown_symbolic(
                self.mod.intern_str("pop.const")
            )
        if rec.dialect_id == DIALECT_ID_KGEN:
            if rec.tag == KgenAttrTag.CMP_PREDICATE_ATTR:
                # upstream: Mojo/include/Mojo/KGENDialect/KGENDialectBytecode.td:321
                var fv0 = self._field_at(rec, 0)
                return self.mod.param_exprs.int_const(fv0.int_val)
            if rec.tag == KgenAttrTag.D_TYPE_CONSTANT_ATTR:
                var fv0 = self._field_at(rec, 0)
                var dt_code = UInt8(fv0.int_val & 0xFF)
                var dt_sym = self.mod.intern_str(_dtype_name(dt_code))
                return self.mod.param_exprs.dtype_const(UInt64(dt_code), dt_sym)
            if rec.tag == KgenAttrTag.PARAM_DECL_REF_ATTR:
                var nf = self._field_at(rec, 0)
                var raw_n = self._get_string_attr(bc, Int(nf.ref_idx))
                var demangled = _demangle_param_name(raw_n)
                return self.mod.param_exprs.param_ref(
                    DeclId.INVALID, self.mod.intern_str(demangled)
                )
            if rec.tag == KgenAttrTag.PARAM_INDEX_REF_ATTR:
                var fv0 = self._field_at(rec, 0)
                var fv1 = self._field_at(rec, 1)
                return lower_param_index_ref_attr(
                    self.mod, self.param_scopes, fv0.int_val, fv1.int_val
                )
            if rec.tag == KgenAttrTag.WRAPPED_TYPE_PARAM_ATTR:
                var tf = self._field_at(rec, 0)
                var fstr = self._format_type_for_value(bc, Int(tf.ref_idx), depth + 1)
                if fstr.byte_length() > 0:
                    return self.mod.param_exprs.string_const(self.mod.intern_str(fstr))
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.STRUCT_ATTR:
                var vf = self._field_at(rec, 0)
                if vf.list_span.count == 1:
                    return self._lower_param_attr_to_expr(bc, Int(self.u32_pool[Int(vf.list_span.start)]), depth + 1)
                if vf.list_span.count == 0:
                    var tf = self._field_at(rec, 1)
                    if tf.kind == FIELD_TYPE and tf.ref_idx >= 0:
                        var tid = self._lower_type_to_id(bc, Int(tf.ref_idx), depth + 1)
                        var ts = self._format_core_type(tid)
                        if ts.byte_length() > 0 and ts != "<error>":
                            return self.mod.param_exprs.unknown_symbolic(
                                self.mod.intern_str(String(ts, "()"))
                            )
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.FUNC_SYMBOL_ATTR:
                var sf = self._field_at(rec, 0)
                var parts = self._get_symbol_ref_parts(bc, Int(sf.ref_idx))
                var fq = self._join_parts(parts)
                var leaf = parts[len(parts) - 1] if len(parts) > 0 else fq
                if leaf.byte_length() > 0:
                    var pvf = self._field_at(rec, 1)
                    if pvf.list_span.count > 0:
                        var pst = Int(pvf.list_span.start)
                        var pcnt = Int(pvf.list_span.count)
                        var out = String(leaf, "[")
                        var emitted_p = 0
                        for pi in range(pcnt):
                            var pe = self._lower_param_attr_to_expr(
                                bc, Int(self.u32_pool[pst + pi]), depth + 1
                            )
                            var ps = self._format_param_expr_full(pe, depth + 1)
                            if ps.byte_length() > 0:
                                if emitted_p > 0:
                                    out.write(", ")
                                out.write(ps)
                                emitted_p += 1
                        if emitted_p > 0:
                            out.write("]")
                            return self.mod.param_exprs.unknown_symbolic(
                                self.mod.intern_str(out)
                            )
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(leaf)
                    )
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.BIND_PARAMS_ATTR:
                var gf = self._field_at(rec, 0)
                if gf.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(gf.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.QUOTE_ATTR:
                var qf = self._field_at(rec, 0)
                if qf.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(qf.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.WRAPPED_STRUCT_EXTRACT_ATTR:
                # field 0 = structValue, field 1 = fieldNo, field 2 = type
                var sf = self._field_at(rec, 0)
                var ff = self._field_at(rec, 1)
                var base_e = self._lower_param_attr_to_expr(bc, Int(sf.ref_idx), depth + 1)
                var idx_e = self._lower_param_attr_to_expr(bc, Int(ff.ref_idx), depth + 1)
                if base_e.is_valid():
                    var base_s = self._format_param_expr_full(base_e, depth + 1)
                    var idx_s = self._format_param_expr_full(idx_e, depth + 1)
                    if base_s.byte_length() > 0 and idx_s.byte_length() > 0:
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(base_s, "[", idx_s, "]"))
                        )
                    return base_e
                var tf = self._field_at(rec, 2)
                if tf.kind == FIELD_TYPE and tf.ref_idx >= 0:
                    var tid = self._lower_type_to_id(bc, Int(tf.ref_idx), depth + 1)
                    var ts = self._format_core_type(tid)
                    if ts.byte_length() > 0 and ts != "<error>":
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(ts)
                        )
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.SIMD_SPLAT_ATTR:
                # field 0 = arg, field 1 = type
                var af = self._field_at(rec, 0)
                if af.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(af.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.PARAM_LIST_SIZE_ATTR:
                # field 0 = type, field 1 = paramList
                var lf = self._field_at(rec, 1)
                var le = self._lower_param_attr_to_expr(bc, Int(lf.ref_idx), depth + 1)
                if le.is_valid():
                    var args = List[ParamExprId](capacity=1)
                    args.append(le)
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str("len"), args
                    )
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.PARAM_LIST_GET_ATTR:
                # field 0 = type, field 1 = paramList, field 2 = index
                var lf = self._field_at(rec, 1)
                var ix_f = self._field_at(rec, 2)
                var le = self._lower_param_attr_to_expr(bc, Int(lf.ref_idx), depth + 1)
                var ie = self._lower_param_attr_to_expr(bc, Int(ix_f.ref_idx), depth + 1)
                var ls = self._format_param_expr_full(le, depth + 1)
                var ix_s = self._format_param_expr_full(ie, depth + 1)
                if ls.byte_length() > 0 and ix_s.byte_length() > 0:
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(String(ls, "[", ix_s, "]"))
                    )
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.VARIANT_ATTR:
                # field 0 = value, field 1 = index, field 2 = type
                var vf = self._field_at(rec, 0)
                if vf.ref_idx >= 0:
                    var inner = self._lower_param_attr_to_expr(bc, Int(vf.ref_idx), depth + 1)
                    if inner.is_valid():
                        return inner
                var tf = self._field_at(rec, 2)
                if tf.kind == FIELD_TYPE and tf.ref_idx >= 0:
                    var tid = self._lower_type_to_id(bc, Int(tf.ref_idx), depth + 1)
                    var ts = self._format_core_type(tid)
                    if ts.byte_length() > 0 and ts != "<error>":
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(ts)
                        )
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.UNTAGGED_UNION_ATTR:
                # field 0 = fragments, field 1 = type
                var ff = self._field_at(rec, 0)
                if ff.list_span.count == 1:
                    var inner = self._lower_param_attr_to_expr(
                        bc, Int(self.u32_pool[Int(ff.list_span.start)]), depth + 1
                    )
                    if inner.is_valid():
                        return inner
                var tf = self._field_at(rec, 1)
                if tf.kind == FIELD_TYPE and tf.ref_idx >= 0:
                    var tid = self._lower_type_to_id(bc, Int(tf.ref_idx), depth + 1)
                    var ts = self._format_core_type(tid)
                    if ts.byte_length() > 0 and ts != "<error>":
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(ts)
                        )
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.PARAM_LIST_ATTR:
                var vf = self._field_at(rec, 0)
                var args = List[ParamExprId](capacity=Int(vf.list_span.count))
                var st = Int(vf.list_span.start)
                for i in range(Int(vf.list_span.count)):
                    var p = self._lower_param_attr_to_expr(bc, Int(self.u32_pool[st + i]), depth + 1)
                    if p.is_valid():
                        args.append(p)
                return self.mod.param_exprs.tuple_expr(args)
            if (
                rec.tag == KgenAttrTag.UPCAST_ATTR
                or rec.tag == KgenAttrTag.DOWNCAST_ATTR
            ):
                # upstream: Mojo/include/Mojo/KGENDialect/KGENDialectBytecode.td:356
                # field 0 = type (FIELD_TYPE), field 1 = inputTypeValue (FIELD_ATTR)
                var f1 = self._field_at(rec, 1)
                if f1.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(f1.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if (
                rec.tag == KgenAttrTag.CAST_TO_BUILTIN_ATTR
                or rec.tag == KgenAttrTag.CAST_FROM_BUILTIN_ATTR
            ):
                var f0 = self._field_at(rec, 0)
                if f0.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(f0.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.NONE_ATTR:
                return self.mod.param_exprs.string_const(self.mod.intern_str("None"))
            if rec.tag == KgenAttrTag.WRAPPED_PARAM_OPERATOR_ATTR:
                # upstream: Mojo/include/Mojo/KGENDialect/KGENEnums.td:28-107
                var op_fv = self._field_at(rec, 0)
                var ops_fv = self._field_at(rec, 1)
                var poc = Int(op_fv.int_val)
                var n_ops = Int(ops_fv.list_span.count)
                var ops_st = Int(ops_fv.list_span.start)
                if (poc == KgenPOC.APPLY or poc == KgenPOC.APPLY_RESULT_SLOT) and n_ops == 1:
                    var cur_ai = Int(self.u32_pool[ops_st])
                    var seen_ai = List[Int]()
                    var call_nm = String("")
                    for _ in range(8):
                        if cur_ai < 0 or cur_ai >= len(self.attrs):
                            break
                        var dup_ai = False
                        for si in range(len(seen_ai)):
                            if seen_ai[si] == cur_ai:
                                dup_ai = True
                                break
                        if dup_ai:
                            break
                        seen_ai.append(cur_ai)
                        self.decode_attr(bc, cur_ai)
                        var cr = self.attrs[cur_ai].copy()
                        if cr.dialect_id == DIALECT_ID_KGEN and cr.tag == KgenAttrTag.SUGAR_ATTR:
                            var sug_f = self._field_at(cr, 2)
                            var exp_f = self._field_at(cr, 3)
                            if sug_f.ref_idx >= 0:
                                cur_ai = Int(sug_f.ref_idx)
                                continue
                            if exp_f.ref_idx >= 0:
                                cur_ai = Int(exp_f.ref_idx)
                                continue
                            break
                        if cr.dialect_id == DIALECT_ID_KGEN and cr.tag == KgenAttrTag.BIND_PARAMS_ATTR:
                            var gf = self._field_at(cr, 0)
                            if gf.ref_idx >= 0:
                                cur_ai = Int(gf.ref_idx)
                                continue
                            break
                        if cr.dialect_id == DIALECT_ID_KGEN and (
                            cr.tag == KgenAttrTag.DEFERRED_ATTR
                            or cr.tag == KgenAttrTag.QUOTE_ATTR
                        ):
                            var af = self._field_at(cr, 0)
                            if af.ref_idx >= 0:
                                cur_ai = Int(af.ref_idx)
                                continue
                            break
                        if cr.dialect_id == DIALECT_ID_KGEN and cr.tag == KgenAttrTag.GENERATOR_ATTR:
                            var bf = self._field_at(cr, 1)
                            if bf.ref_idx >= 0:
                                cur_ai = Int(bf.ref_idx)
                                continue
                            break
                        if cr.dialect_id == DIALECT_ID_KGEN and (
                            cr.tag == KgenAttrTag.FUNC_SYMBOL_ATTR
                            or cr.tag == KgenAttrTag.TYPE_GENERATOR_REF_ATTR
                            or cr.tag == KgenAttrTag.TYPE_INSTANCE_REF_ATTR
                        ):
                            var parts = self._get_symbol_ref_parts(
                                bc, Int(self._field_at(cr, 0).ref_idx)
                            )
                            if len(parts) > 0:
                                var leaf = parts[len(parts) - 1]
                                if leaf == "__init__" and len(parts) >= 2:
                                    call_nm = parts[len(parts) - 2]
                                else:
                                    call_nm = leaf
                            break
                        break
                    if call_nm.byte_length() > 0:
                        var no_args = List[ParamExprId]()
                        return self.mod.param_exprs.apply(
                            DeclId.INVALID, self.mod.intern_str(call_nm), no_args
                        )
                    var ret_tf = self._field_at(rec, 2)
                    if ret_tf.kind == FIELD_TYPE and ret_tf.ref_idx >= 0:
                        var rtid = self._lower_type_to_id(bc, Int(ret_tf.ref_idx), depth + 1)
                        var rts = self._format_core_type(rtid)
                        if rts.byte_length() > 0 and rts != "<error>":
                            var no_args = List[ParamExprId]()
                            return self.mod.param_exprs.apply(
                                DeclId.INVALID, self.mod.intern_str(rts), no_args
                            )
                if poc == 25 and n_ops >= 2:
                    var arg_ai = Int(self.u32_pool[ops_st + 1])
                    var inner_v = self._lower_param_attr_to_expr(bc, arg_ai, depth + 1)
                    if inner_v.is_valid():
                        return inner_v
                if poc == 26 and n_ops >= 2:
                    var arg_ai = Int(self.u32_pool[ops_st + 1])
                    self.decode_attr(bc, arg_ai)
                    var ar = self.attrs[arg_ai].copy()
                    if ar.dialect_id == DIALECT_ID_KGEN and ar.tag == KgenAttrTag.NONE_ATTR:
                        return self.mod.param_exprs.string_const(self.mod.intern_str("None"))
                    var inner_v = self._lower_param_attr_to_expr(bc, arg_ai, depth + 1)
                    if inner_v.is_valid():
                        return inner_v
                    return self.mod.param_exprs.string_const(self.mod.intern_str("..."))
                if poc == 27 and n_ops >= 1:
                    var arg0_ai = Int(self.u32_pool[ops_st])
                    var inner_v = self._lower_param_attr_to_expr(bc, arg0_ai, depth + 1)
                    if inner_v.is_valid():
                        return inner_v
                var op_args = List[ParamExprId](capacity=n_ops)
                var all_valid = n_ops > 0
                for oi in range(n_ops):
                    var oe = self._lower_param_attr_to_expr(
                        bc, Int(self.u32_pool[ops_st + oi]), depth + 1
                    )
                    if oe.is_valid():
                        op_args.append(oe)
                    else:
                        all_valid = False
                if poc == KgenPOC.CURRENT_TARGET:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("current_target"),
                        op_args,
                    )
                if poc == KgenPOC.MAX and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str("max"), op_args
                    )
                if poc == KgenPOC.MIN and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str("min"), op_args
                    )
                if poc == KgenPOC.TARGET_HAS_FEATURE and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("target_has_feature"),
                        op_args,
                    )
                if poc == KgenPOC.TARGET_GET_FIELD and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("target_get_field"),
                        op_args,
                    )
                if poc == KgenPOC.ACCELERATOR_ARCH:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("accelerator_arch"),
                        op_args,
                    )
                if poc == KgenPOC.CROSS_COMPILATION:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("cross_compilation"),
                        op_args,
                    )
                if poc == KgenPOC.GET_ENV and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID, self.mod.intern_str("get_env"), op_args
                    )
                if poc == KgenPOC.ATTR_TO_STR and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("attr_to_str"),
                        op_args,
                    )
                if poc == KgenPOC.STR_CONCAT and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("str_concat"),
                        op_args,
                    )
                if poc == KgenPOC.CEIL_DIV_S and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("ceil_div_s"),
                        op_args,
                    )
                if poc == KgenPOC.CEIL_DIV_U and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("ceil_div_u"),
                        op_args,
                    )
                if poc == 23 and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("get_sizeof"),
                        op_args,
                    )
                if poc == 24 and len(op_args) >= 1:
                    return self.mod.param_exprs.apply(
                        DeclId.INVALID,
                        self.mod.intern_str("get_alignof"),
                        op_args,
                    )
                if all_valid and poc == 16 and len(op_args) == 3:
                    return self.mod.param_exprs.select(
                        op_args[0], op_args[1], op_args[2]
                    )
                if all_valid and poc == 5 and len(op_args) == 2:
                    var ln = self.mod.param_exprs.get(op_args[0])
                    var rn = self.mod.param_exprs.get(op_args[1])
                    if rn.op == ParamOpKind.BOOL_CONST and rn.as_bool():
                        return self.mod.param_exprs.unary(
                            ParamOpKind.NOT, op_args[0]
                        )
                    if ln.op == ParamOpKind.BOOL_CONST and ln.as_bool():
                        return self.mod.param_exprs.unary(
                            ParamOpKind.NOT, op_args[1]
                        )
                    return self.mod.param_exprs.binary(
                        ParamOpKind.BIT_XOR, op_args[0], op_args[1]
                    )
                if all_valid and (
                    poc == 0
                    or poc == 1
                    or poc == 2
                    or poc == 3
                    or poc == 4
                    or poc == 8
                    or poc == 9
                    or poc == 10
                    or poc == 11
                    or poc == 12
                    or poc == 13
                    or poc == 14
                    or poc == 44
                    or poc == 45
                    or poc == 48
                    or poc == 49
                    or poc == 50
                ):
                    if len(op_args) == 1:
                        return op_args[0]
                    var bin_op = ParamOpKind.ADD
                    if poc == 1 or poc == 2:
                        bin_op = ParamOpKind.MUL
                    elif poc == 3:
                        bin_op = ParamOpKind.LOG_AND
                    elif poc == 4:
                        bin_op = ParamOpKind.LOG_OR
                    elif poc == 8:
                        bin_op = ParamOpKind.SHL
                    elif poc == 9:
                        bin_op = ParamOpKind.SHR
                    elif poc == 10 or poc == 44 or poc == 45:
                        bin_op = ParamOpKind.DIV
                    elif poc == 48:
                        bin_op = ParamOpKind.FLOOR_DIV
                    elif poc == 11 or poc == 49 or poc == 50:
                        bin_op = ParamOpKind.MOD
                    elif poc == 12:
                        bin_op = ParamOpKind.EQ
                    elif poc == 13:
                        bin_op = ParamOpKind.LT
                    elif poc == 14:
                        bin_op = ParamOpKind.LE
                    var acc = op_args[0]
                    for oi in range(1, len(op_args)):
                        acc = self.mod.param_exprs.binary(bin_op, acc, op_args[oi])
                    return acc
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str(String("poc_", poc))
                )
            if rec.tag == KgenAttrTag.SUGAR_ATTR:
                var exp_f = self._field_at(rec, 3)
                if exp_f.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(exp_f.ref_idx), depth + 1)
                var sug_f = self._field_at(rec, 2)
                if sug_f.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(sug_f.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.SIMD_ATTR:
                var fv0 = self._field_at(rec, 0)
                if fv0.word_span.count >= 2:
                    var kind = UInt8(self.u64_pool[Int(fv0.word_span.start)] & 0xFF)
                    var u_word = self.u64_pool[Int(fv0.word_span.start) + 1]
                    var val = Int64(u_word)
                    if kind == 1:
                        return self.mod.param_exprs.bool_const(val != 0)
                    if _is_int_dtype_code(kind):
                        return self.mod.param_exprs.int_const(val)
                    if kind == 79:
                        var f16 = bitcast[DType.float16](UInt16(u_word))
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(Float32(f16)))
                        )
                    if kind == 80:
                        var bf16 = bitcast[DType.bfloat16](UInt16(u_word))
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(Float32(bf16)))
                        )
                    if kind == 81:
                        var f32 = bitcast[DType.float32](UInt32(u_word))
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(f32))
                        )
                    if kind == 82:
                        var f64 = bitcast[DType.float64](u_word)
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(f64))
                        )
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("SIMD")
                )
            if rec.tag == KgenAttrTag.TYPE_CONFORMS_TO_TRAIT_ATTR:
                # upstream: Mojo/include/Mojo/KGENDialect/KGENDialectBytecode.td:447
                var tv_f = self._field_at(rec, 0)
                var tr_f = self._field_at(rec, 1)
                var tv_e = self._lower_param_attr_to_expr(bc, Int(tv_f.ref_idx), depth + 1)
                var tr_e = self._lower_param_attr_to_expr(bc, Int(tr_f.ref_idx), depth + 1)
                var tv_s = self._format_param_expr_full(tv_e, depth + 1)
                var tr_s = self._format_param_expr_full(tr_e, depth + 1)
                if tv_s.byte_length() > 0 and tr_s.byte_length() > 0:
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(String("conforms_to(", tv_s, ", ", tr_s, ")"))
                    )
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("conforms_to")
                )
            if rec.tag == KgenAttrTag.PARAM_IDENTICAL_ATTR:
                # upstream: Mojo/include/Mojo/KGENDialect/KGENDialectBytecode.td:317
                var ops_f = self._field_at(rec, 0)
                var st = Int(ops_f.list_span.start)
                var cnt = Int(ops_f.list_span.count)
                if cnt > 0:
                    var out = String("identical(")
                    for i in range(cnt):
                        if i > 0:
                            out.write(", ")
                        var oe = self._lower_param_attr_to_expr(
                            bc, Int(self.u32_pool[st + i]), depth + 1
                        )
                        out.write(self._format_param_expr_full(oe, depth + 1))
                    out.write(")")
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(out)
                    )
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("param_identical")
                )
            if rec.tag == KgenAttrTag.PARAMETER_EXPR_ARRAY_ATTR:
                # upstream: Mojo/include/Mojo/KGENDialect/KGENDialectBytecode.td:174
                var vf = self._field_at(rec, 0)
                var st = Int(vf.list_span.start)
                var cnt = Int(vf.list_span.count)
                var args = List[ParamExprId](capacity=cnt)
                for i in range(cnt):
                    var pe = self._lower_param_attr_to_expr(
                        bc, Int(self.u32_pool[st + i]), depth + 1
                    )
                    if pe.is_valid():
                        args.append(pe)
                if len(args) == 1:
                    return args[0]
                if len(args) > 1:
                    return self.mod.param_exprs.tuple_expr(args)
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("param_expr")
                )
            if rec.tag == KgenAttrTag.DEFERRED_ATTR:
                var af = self._field_at(rec, 0)
                if af.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(af.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == KgenAttrTag.TYPE_GENERATOR_REF_ATTR or rec.tag == KgenAttrTag.TYPE_INSTANCE_REF_ATTR:
                var sf = self._field_at(rec, 0)
                var parts = self._get_symbol_ref_parts(bc, Int(sf.ref_idx))
                var fq = self._join_parts(parts)
                var leaf = parts[len(parts) - 1] if len(parts) > 0 else fq
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str(leaf)
                )
        if rec.dialect_id == DIALECT_ID_LIT:
            if rec.tag == LitAttrTag.LIT_STRUCT_ATTR:
                # field 0 is readStructValues -> pair_span of (key_attr_idx, val_attr_idx)
                var vf = self._field_at(rec, 0)
                if vf.list_span.count >= 2:
                    var val_idx = Int(self.u32_pool[Int(vf.list_span.start) + 1])
                    if vf.list_span.count == 2:
                        var inner = self._lower_param_attr_to_expr(bc, val_idx, depth + 1)
                        if inner.is_valid():
                            return inner
                var tf = self._field_at(rec, 1)
                if tf.kind == FIELD_TYPE and tf.ref_idx >= 0:
                    var tid = self._lower_type_to_id(bc, Int(tf.ref_idx), depth + 1)
                    var ts = self._format_core_type(tid)
                    if ts.byte_length() > 0 and ts != "<error>":
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(ts)
                        )
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("struct")
                )
            if rec.tag == LitAttrTag.WRAPPED_STRUCT_EXTRACT_ATTR:
                var ff = self._field_at(rec, 1)
                if ff.ref_idx >= 0:
                    var fname = self._get_string_attr(bc, Int(ff.ref_idx))
                    if fname.byte_length() > 0:
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(fname)
                        )
                return ParamExprId.INVALID
            if rec.tag == LitAttrTag.WRAPPED_ORIGIN_FIELD_ATTR:
                # upstream: Mojo/include/Mojo/LITDialect/LITDialectBytecode.td:231
                # WrappedOriginFieldAttr(base, field, type)
                var bf = self._field_at(rec, 0)
                var ff = self._field_at(rec, 1)
                var fname = (
                    self._get_string_attr(bc, Int(ff.ref_idx))
                    if ff.ref_idx >= 0
                    else String("")
                )
                if bf.ref_idx >= 0:
                    self.decode_attr(bc, Int(bf.ref_idx))
                    var br = self.attrs[Int(bf.ref_idx)].copy()
                    if (
                        br.dialect_id == DIALECT_ID_LIT
                        and br.tag == LitAttrTag.STATIC_ORIGIN_ATTR
                        and fname == "__constants__"
                    ):
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str("ImmStaticOrigin")
                        )
                    var base_e = self._lower_param_attr_to_expr(
                        bc, Int(bf.ref_idx), depth + 1
                    )
                    if base_e.is_valid():
                        var base_s = self._format_param_expr_full(base_e)
                        if base_s.byte_length() > 0 and fname.byte_length() > 0:
                            return self.mod.param_exprs.unknown_symbolic(
                                self.mod.intern_str(
                                    String('origin_of(', base_s, '["', fname, '"])')
                                )
                            )
                if fname.byte_length() > 0:
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(
                            String('origin_of(["', fname, '"])')
                        )
                    )
                return ParamExprId.INVALID
            if rec.tag == LitAttrTag.ANY_ORIGIN_ATTR:
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("AnyOrigin")
                )
            if rec.tag == LitAttrTag.STATIC_ORIGIN_ATTR:
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("ImmStaticOrigin")
                )
            if rec.tag == LitAttrTag.ELLIPSIS_ATTR:
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("...")
                )
            if rec.tag == LitAttrTag.ORIGIN_EQ_ATTR:
                var lhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 0).ref_idx), depth + 1
                )
                var rhs = self._lower_param_attr_to_expr(
                    bc, Int(self._field_at(rec, 1).ref_idx), depth + 1
                )
                var ls = self._format_param_expr_full(lhs, depth + 1)
                var rs = self._format_param_expr_full(rhs, depth + 1)
                if ls.byte_length() > 0 and rs.byte_length() > 0:
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(String("origin_eq(", ls, " == ", rs, ")"))
                    )
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("origin_eq")
                )
            if rec.tag == LitAttrTag.WRAPPED_ORIGIN_UNION_ATTR:
                var ops_f = self._field_at(rec, 0)
                var cnt = Int(ops_f.list_span.count)
                var st = Int(ops_f.list_span.start)
                if cnt == 0:
                    var tf = self._field_at(rec, 1)
                    if tf.kind == FIELD_TYPE and tf.ref_idx >= 0:
                        self.decode_type(bc, Int(tf.ref_idx))
                        var otr = self.types[Int(tf.ref_idx)].copy()
                        if otr.dialect_id == DIALECT_ID_LIT and otr.tag == LitTypeTag.ORIGIN_TYPE:
                            var mf = self._field_at(otr, 0)
                            if mf.ref_idx >= 0:
                                self.decode_attr(bc, Int(mf.ref_idx))
                                var mr = self.attrs[Int(mf.ref_idx)].copy()
                                if mr.dialect_id == DIALECT_ID_BUILTIN and mr.tag == _BUILTIN_ATTR_INTEGER:
                                    return self.mod.param_exprs.unknown_symbolic(
                                        self.mod.intern_str(
                                            StaticString("MutUntrackedOrigin")
                                            if mr.aux_i64 != 0
                                            else StaticString("ImmUntrackedOrigin")
                                        )
                                    )
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str("UntrackedOrigin")
                    )
                if cnt == 1:
                    return self._lower_param_attr_to_expr(
                        bc, Int(self.u32_pool[st]), depth + 1
                    )
                var joined = String("")
                var emitted_o = 0
                for oi in range(cnt):
                    var oe = self._lower_param_attr_to_expr(
                        bc, Int(self.u32_pool[st + oi]), depth + 1
                    )
                    var os = self._format_param_expr_full(oe, depth + 1)
                    if os.byte_length() > 0:
                        if emitted_o > 0:
                            joined.write(", ")
                        joined.write(os)
                        emitted_o += 1
                if emitted_o > 0:
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(joined)
                    )
                return ParamExprId.INVALID
            if rec.tag == LitAttrTag.WRAPPED_ORIGIN_MUT_CAST_ATTR:
                var of0 = self._field_at(rec, 0)
                if of0.ref_idx >= 0:
                    return self._lower_param_attr_to_expr(bc, Int(of0.ref_idx), depth + 1)
                return ParamExprId.INVALID
            if rec.tag == LitAttrTag.IMPLICIT_ORIGIN_REF_ATTR:
                var fv0 = self._field_at(rec, 0)
                var fv1 = self._field_at(rec, 1)
                if (
                    fv0.int_val < 0
                    or fv1.int_val < 0
                    or fv0.int_val > 0xFFFF_FFFF
                    or fv1.int_val > 0xFFFF_FFFF
                ):
                    return ParamExprId.INVALID
                var oname = self._resolve_implicit_origin_name(
                    Int(fv0.int_val), Int(fv1.int_val)
                )
                if oname.byte_length() > 0:
                    return self.mod.param_exprs.param_ref(
                        DeclId.INVALID, self.mod.intern_str(oname)
                    )
                return self.mod.param_exprs.debruijn(
                    UInt32(fv0.int_val), UInt32(fv1.int_val)
                )
            if rec.tag == LitAttrTag.COMPTIME_ORIGIN_ATTR:
                return self.mod.param_exprs.unknown_symbolic(
                    self.mod.intern_str("ComptimeOrigin")
                )
            if rec.tag == LitAttrTag.WRAPPED_INTERIOR_ORIGIN_ATTR:
                var bf = self._field_at(rec, 0)
                var uf = self._field_at(rec, 1)
                var be = self._lower_param_attr_to_expr(bc, Int(bf.ref_idx), depth + 1)
                var bs = self._format_param_expr_full(be, depth + 1)
                var ue = self._lower_param_attr_to_expr(bc, Int(uf.ref_idx), depth + 1)
                var us = self._format_param_expr_full(ue, depth + 1)
                if bs.byte_length() > 0:
                    if us == ".mojo.subtree.interior.origin":
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(bs, ".subtree"))
                        )
                    if us.byte_length() > 0:
                        return self.mod.param_exprs.unknown_symbolic(
                            self.mod.intern_str(String(bs, "[", us, "]"))
                        )
                    return be
                return ParamExprId.INVALID
            if rec.tag == LitAttrTag.WRAPPED_ORIGIN_SUBTREE_ATTR:
                var bf = self._field_at(rec, 0)
                var be = self._lower_param_attr_to_expr(bc, Int(bf.ref_idx), depth + 1)
                var bs = self._format_param_expr_full(be, depth + 1)
                if bs.byte_length() > 0:
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(String(bs, ".subtree"))
                    )
                return ParamExprId.INVALID
            if rec.tag == LitAttrTag.WRAPPED_ORIGIN_ELEMENT_ATTR:
                var bf = self._field_at(rec, 0)
                var ix_f = self._field_at(rec, 1)
                var be = self._lower_param_attr_to_expr(bc, Int(bf.ref_idx), depth + 1)
                var ie = self._lower_param_attr_to_expr(bc, Int(ix_f.ref_idx), depth + 1)
                var bs = self._format_param_expr_full(be, depth + 1)
                var ix_s = self._format_param_expr_full(ie, depth + 1)
                if bs.byte_length() > 0 and ix_s.byte_length() > 0:
                    return self.mod.param_exprs.unknown_symbolic(
                        self.mod.intern_str(String(bs, "[", ix_s, "]"))
                    )
                return ParamExprId.INVALID
        if rec.str_sym.is_valid():
            return self.mod.param_exprs.unknown_symbolic(rec.str_sym)
        return ParamExprId.INVALID

    def _lower_origin_attr(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises -> OriginRef:
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            return OriginRef.INVALID
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_LIT:
            if rec.tag == LitAttrTag.STATIC_ORIGIN_ATTR:
                return self.mod.origins.intern_base(
                    OriginRecord.static_origin(OriginMutability.IMM)
                )
            if rec.tag == LitAttrTag.ANY_ORIGIN_ATTR:
                var mf = self._field_at(rec, 0)
                var is_mut = mf.ref_idx >= 0 and self._get_bool_attr(bc, Int(mf.ref_idx))
                return self.mod.origins.intern_base(
                    OriginRecord.any_origin(
                        OriginMutability.MUT if is_mut else OriginMutability.IMM
                    )
                )
            if rec.tag == LitAttrTag.IMPLICIT_ORIGIN_REF_ATTR:
                return self.mod.origins.intern_base(
                    OriginRecord.external(OriginMutability.IMM)
                )
        return OriginRef.INVALID

    def _try_alias_from_struct_name(
        mut self, fq: String, leaf: String, expanded: TypeId
    ) -> TypeId:
        """Preserve alias names like `Int` instead of expanding to `SIMD[DType.int64, 1]`."""
        var afq = self._lookup_alias_fq(fq)
        if afq.is_valid():
            self.stats.alias_types_preserved += 1
            return self.mod.types.alias_ref(
                afq, self.mod.intern_str(leaf), expanded
            )
        if leaf == "Int" or leaf == "UInt" or leaf == "Float64" or leaf == "Float32" or leaf == "Float16" or leaf == "Bool" or leaf == "String" or leaf == "Int8" or leaf == "Int16" or leaf == "Int32" or leaf == "Int64" or leaf == "UInt8" or leaf == "UInt16" or leaf == "UInt32" or leaf == "UInt64":
            var al = self._lookup_alias_leaf(leaf)
            if al.is_valid():
                self.stats.alias_types_preserved += 1
                return self.mod.types.alias_ref(
                    al, self.mod.intern_str(leaf), expanded
                )
        return TypeId.INVALID

    def _primitive_decl_id(mut self, kind: CoreTypeKind) -> DeclId:
        var fq = String("")
        if (
            kind == CoreTypeKind.SIMD
            or kind == CoreTypeKind.INT
            or kind == CoreTypeKind.FLOAT
        ):
            fq = "std.simd.SIMD"
        elif kind == CoreTypeKind.BOOL:
            fq = "std.builtin.bool.Bool"
        elif kind == CoreTypeKind.TUPLE:
            fq = "std.builtin.tuple.Tuple"
        elif kind == CoreTypeKind.ARRAY:
            fq = "std.collections.array.Array"
        elif kind == CoreTypeKind.INT_LITERAL:
            fq = "std.builtin.int_literal.IntLiteral"
        elif kind == CoreTypeKind.FLOAT_LITERAL:
            fq = "std.builtin.float_literal.FloatLiteral"
        elif kind == CoreTypeKind.STRING_LITERAL:
            fq = "std.builtin.string_literal.StringLiteral"
        elif kind == CoreTypeKind.LIST_TYPE:
            fq = "std.collections.list.List"
        if fq.byte_length() > 0:
            return self._lookup_sym_decl(fq)
        return DeclId.INVALID

    def _lower_type_to_id(mut self, bc: MLIRBytecodeFile,type_idx: Int, depth: Int = 0) raises -> TypeId:
        if type_idx < 0 or type_idx >= len(self.types) or depth > 16:
            return ERROR_TYPE_ID
        if depth == 0 and len(self.param_scopes) == 0:
            if case .some(cached) = self.lowered_type_cache.find(type_idx):
                return cached
        self.decode_type(bc, type_idx)
        var rec = self.types[type_idx].copy()
        var res = ERROR_TYPE_ID

        if rec.dialect_id == DIALECT_ID_BUILTIN:
            if rec.tag == _BUILTIN_TYPE_NONE:
                res = self.mod.types.void_type()
            elif rec.tag == _BUILTIN_TYPE_INDEX:
                var int_sym = self.mod.intern_str("Int")
                var raw_i64 = self.mod.types.int_type(
                    64, False, decl_id=self._primitive_decl_id(CoreTypeKind.INT)
                )
                var int_ad = self._lookup_alias_leaf("Int")
                if int_ad.is_valid():
                    self.stats.alias_types_preserved += 1
                    res = self.mod.types.alias_ref(int_ad, int_sym, raw_i64)
                else:
                    res = raw_i64
            elif rec.tag == _BUILTIN_TYPE_INTEGER:
                var bw = UInt32(rec.aux_i64)
                var is_unsigned = rec.aux_u32 == 2
                if bw == 1:
                    res = self.mod.types.bool_type(
                        decl_id=self._primitive_decl_id(CoreTypeKind.BOOL)
                    )
                else:
                    res = self.mod.types.int_type(
                        bw,
                        is_unsigned,
                        decl_id=self._primitive_decl_id(CoreTypeKind.INT),
                    )
            elif rec.tag == _BUILTIN_TYPE_F16 or rec.tag == _BUILTIN_TYPE_BF16:
                res = self.mod.types.float_type(
                    16, decl_id=self._primitive_decl_id(CoreTypeKind.FLOAT)
                )
            elif rec.tag == _BUILTIN_TYPE_F32:
                res = self.mod.types.float_type(
                    32, decl_id=self._primitive_decl_id(CoreTypeKind.FLOAT)
                )
            elif rec.tag == _BUILTIN_TYPE_F64:
                res = self.mod.types.float_type(
                    64, decl_id=self._primitive_decl_id(CoreTypeKind.FLOAT)
                )
            elif rec.tag == _BUILTIN_TYPE_F80:
                res = self.mod.types.float_type(
                    80, decl_id=self._primitive_decl_id(CoreTypeKind.FLOAT)
                )
            elif rec.tag == _BUILTIN_TYPE_F128:
                res = self.mod.types.float_type(
                    128, decl_id=self._primitive_decl_id(CoreTypeKind.FLOAT)
                )
            elif rec.tag == _BUILTIN_TYPE_TUPLE:
                var elems = List[TypeId](capacity=Int(rec.aux_list0.count))
                var st = Int(rec.aux_list0.start)
                for i in range(Int(rec.aux_list0.count)):
                    elems.append(self._lower_type_to_id(bc, Int(self.u32_pool[st + i]), depth + 1))
                res = self.mod.types.tuple_type(
                    elems, decl_id=self._primitive_decl_id(CoreTypeKind.TUPLE)
                )
            elif rec.tag == _BUILTIN_TYPE_FUNCTION:
                var in_args = List[TypeId](capacity=Int(rec.aux_list0.count))
                var ist = Int(rec.aux_list0.start)
                for i in range(Int(rec.aux_list0.count)):
                    in_args.append(self._lower_type_to_id(bc, Int(self.u32_pool[ist + i]), depth + 1))
                var ret_t = self.mod.types.void_type()
                if rec.aux_list1.count > 0:
                    ret_t = self._lower_type_to_id(bc, 
                        Int(self.u32_pool[Int(rec.aux_list1.start)]), depth + 1
                    )
                res = self.mod.types.fn_type(in_args, ret_t)

        elif rec.dialect_id == DIALECT_ID_LIT:
            if rec.tag == LitTypeTag.STRUCT_TYPE:
                var sf = self._field_at(rec, 0)
                var parts = self._get_symbol_ref_parts(bc, Int(sf.ref_idx))
                var fq = self._join_parts(parts)
                var leaf = parts[len(parts) - 1] if len(parts) > 0 else fq
                var pvals_f = self._field_at(rec, 1)
                var p_exprs = List[ParamExprId](capacity=Int(pvals_f.list_span.count))
                var pst = Int(pvals_f.list_span.start)
                for i in range(Int(pvals_f.list_span.count)):
                    var p = self._lower_param_attr_to_expr(bc, Int(self.u32_pool[pst + i]), depth + 1)
                    if p.is_valid():
                        p_exprs.append(p)
                var d_id = self._lookup_sym_decl(fq)
                if fq == "std.simd.SIMD" and len(p_exprs) == 2:
                    var dt_e = self.mod.param_exprs.get(p_exprs[0])
                    var w_e = self.mod.param_exprs.get(p_exprs[1])
                    var dt_ty: TypeId
                    if dt_e.op == ParamOpKind.DTYPE_CONST:
                        var dcode = UInt8(dt_e.payload & 0xFF)
                        dt_ty = self.mod.types.dtype_type(
                            self.mod.intern_str(_dtype_name(dcode)), UInt32(dcode)
                        )
                        var simd_ty = self.mod.types.simd_type(
                            dt_ty, p_exprs[1], decl_id=d_id
                        )
                        if w_e.op == ParamOpKind.INT_CONST and w_e.as_int() == 1:
                            var al_nm = _scalar_dtype_alias_name(dcode)
                            if al_nm.byte_length() > 0:
                                var al_d = self._lookup_alias_leaf(String(al_nm))
                                self.stats.alias_types_preserved += 1
                                res = self.mod.types.alias_ref(
                                    al_d, self.mod.intern_str(al_nm), simd_ty
                                )
                            else:
                                res = simd_ty
                        else:
                            res = simd_ty
                    else:
                        var dt_param_s = self._format_param_expr_short(p_exprs[0])
                        dt_ty = self.mod.types.type_param(
                            DeclId.INVALID, self.mod.intern_str(dt_param_s)
                        )
                        var simd_ty = self.mod.types.simd_type(
                            dt_ty, p_exprs[1], decl_id=d_id
                        )
                        if w_e.op == ParamOpKind.INT_CONST and w_e.as_int() == 1:
                            var al_d = self._lookup_alias_fq("std.simd.Scalar")
                            if not al_d.is_valid():
                                al_d = self._lookup_alias_leaf("Scalar")
                            var empty_ta = List[TypeId]()
                            var sc_pa = List[ParamExprId]()
                            sc_pa.append(p_exprs[0])
                            self.stats.alias_types_preserved += 1
                            res = self.mod.types.alias_ref(
                                al_d,
                                self.mod.intern_str("Scalar"),
                                simd_ty,
                                empty_ta,
                                sc_pa,
                            )
                        else:
                            res = simd_ty
                else:
                    var canon_p_exprs = self._canonicalize_origin_param_exprs(
                        p_exprs
                    )
                    var st_ty = self.mod.types.struct_type(
                        d_id, self.mod.intern_str(leaf), List[TypeId](), canon_p_exprs
                    )
                    if len(p_exprs) == 0:
                        var alias_ty = self._try_alias_from_struct_name(fq, leaf, st_ty)
                        if alias_ty.is_valid() and alias_ty != ERROR_TYPE_ID:
                            res = alias_ty
                        else:
                            res = st_ty
                    else:
                        res = st_ty
            elif rec.tag == LitTypeTag.TRAIT_TYPE:
                var syms_f = self._field_at(rec, 0)
                var st_s = Int(syms_f.list_span.start)
                var cnt_s = Int(syms_f.list_span.count)
                var trait_fqs = List[String]()
                var trait_names = List[String]()
                var trait_decls = List[DeclId]()
                for si_ in range(cnt_s):
                    var ts_idx = Int(self.u32_pool[st_s + si_])
                    self.decode_attr(bc, ts_idx)
                    var ts_rec = self.attrs[ts_idx].copy()
                    var sf = self._field_at(ts_rec, 0)
                    var parts = self._get_symbol_ref_parts(bc, Int(sf.ref_idx))
                    var fq = self._join_parts(parts)
                    var leaf = parts[len(parts) - 1] if len(parts) > 0 else fq
                    if leaf.byte_length() == 0:
                        continue
                    var d_id = self._lookup_sym_decl(fq)
                    trait_fqs.append(fq^)
                    trait_names.append(leaf^)
                    trait_decls.append(d_id)
                var pruned = self._prune_supertraits(
                    trait_fqs, trait_names, trait_decls
                )
                var kept_names = pruned[0].copy()
                var kept_decls = pruned[1].copy()
                if len(kept_names) == 1:
                    res = self.mod.types.trait_type(
                        kept_decls[0], self.mod.intern_str(kept_names[0])
                    )
                elif len(kept_names) > 1:
                    var joined = String("")
                    for ti_ in range(len(kept_names)):
                        if ti_ > 0:
                            joined += " & "
                        joined += kept_names[ti_]
                    res = self.mod.types.trait_type(
                        DeclId.INVALID, self.mod.intern_str(joined)
                    )
                else:
                    res = self.mod.types.trait_type(
                        DeclId.INVALID, self.mod.intern_str("AnyType")
                    )
            elif rec.tag == LitTypeTag.META_TYPE:
                var f0 = self._field_at(rec, 0)
                var inner = self._lower_type_to_id(bc, Int(f0.ref_idx), depth + 1)
                res = self.mod.types.meta_type(inner)
            elif rec.tag == LitTypeTag.REF_TYPE:
                var tf = self._field_at(rec, 0)
                var of = self._field_at(rec, 1)
                var inner = self._lower_type_to_id(bc, Int(tf.ref_idx), depth + 1)
                var orig = self._lower_origin_attr(bc, Int(of.ref_idx))
                var orig_expr = self._lower_param_attr_to_expr(bc, Int(of.ref_idx), depth + 1)
                var is_mut = False
                if orig.is_valid():
                    is_mut = self.mod.origins.is_mutable(orig)
                res = self.mod.types.ref_type(
                    inner, orig, is_mut, origin_expr=orig_expr
                )
            elif rec.tag == LitTypeTag.REF_PACK_TYPE:
                res = self.mod.types.ref_pack_type(List[TypeId](), OriginRef.INVALID)
            elif rec.tag == LitTypeTag.ORIGIN_TYPE:
                var mf = self._field_at(rec, 0)
                var is_mut = mf.ref_idx >= 0 and self._get_bool_attr(bc, Int(mf.ref_idx))
                var oref = self.mod.origins.intern_base(
                    OriginRecord.external(
                        OriginMutability.MUT if is_mut else OriginMutability.IMM
                    )
                )
                res = self.mod.types.origin_type(oref)
            elif rec.tag == LitTypeTag.ORIGIN_SET_TYPE:
                res = self.mod.types.origin_set_type(OriginRef.INVALID)
            elif rec.tag == LitTypeTag.TYPE_CHECK_ERROR_TYPE:
                res = ERROR_TYPE_ID

        elif rec.dialect_id == DIALECT_ID_KGEN:
            if rec.tag == KgenTypeTag.WRAPPED_PARAM_REF_TYPE:
                var pf = self._field_at(rec, 0)
                var p_idx = Int(pf.ref_idx)
                if p_idx >= 0 and p_idx < len(self.attrs):
                    self.decode_attr(bc, p_idx)
                    var pr = self.attrs[p_idx].copy()
                    if pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.PARAM_DECL_REF_ATTR:
                        var nf = self._field_at(pr, 0)
                        var pname = _demangle_param_name(
                            self._get_string_attr(bc, Int(nf.ref_idx))
                        )
                        if case .some(ad) = self.alias_leaf_to_decl.find(pname):
                            self.stats.alias_types_preserved += 1
                            res = self.mod.types.alias_ref(
                                ad, self.mod.intern_str(pname), ERROR_TYPE_ID
                            )
                        else:
                            res = self.mod.types.type_param(
                                DeclId.INVALID, self.mod.intern_str(pname)
                            )
                    elif pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.TYPE_GENERATOR_REF_ATTR:
                        var sf = self._field_at(pr, 0)
                        var parts = self._get_symbol_ref_parts(bc, Int(sf.ref_idx))
                        var fq = self._join_parts(parts)
                        var leaf = parts[len(parts) - 1] if len(parts) > 0 else fq
                        var d_id = self._lookup_sym_decl(fq)
                        var st_ty = self.mod.types.struct_type(
                            d_id, self.mod.intern_str(leaf)
                        )
                        var al_ty = self._try_alias_from_struct_name(fq, leaf, st_ty)
                        res = al_ty if (al_ty.is_valid() and al_ty != ERROR_TYPE_ID) else st_ty
                    elif pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.SUGAR_ATTR:
                        var sug_f = self._field_at(pr, 2)
                        var exp_f = self._field_at(pr, 3)
                        var sug_name = self._extract_sugared_name(bc, Int(sug_f.ref_idx))
                        var expanded_ty = ERROR_TYPE_ID
                        if exp_f.ref_idx >= 0:
                            var ep = self._lower_param_attr_to_expr(bc, Int(exp_f.ref_idx), depth + 1)
                            self.decode_attr(bc, Int(exp_f.ref_idx))
                            var er = self.attrs[Int(exp_f.ref_idx)].copy()
                            if er.dialect_id == DIALECT_ID_KGEN and er.tag == KgenAttrTag.WRAPPED_TYPE_PARAM_ATTR:
                                expanded_ty = self._lower_type_to_id(bc, Int(self._field_at(er, 0).ref_idx), depth + 1)
                            elif er.dialect_id == DIALECT_ID_KGEN and er.tag == KgenAttrTag.SUGAR_ATTR:
                                var sub_exp = Int(self._field_at(er, 3).ref_idx)
                                if sub_exp >= 0:
                                    self.decode_attr(bc, sub_exp)
                                    var ser = self.attrs[sub_exp].copy()
                                    if ser.dialect_id == DIALECT_ID_KGEN and ser.tag == KgenAttrTag.WRAPPED_TYPE_PARAM_ATTR:
                                        expanded_ty = self._lower_type_to_id(bc, Int(self._field_at(ser, 0).ref_idx), depth + 1)
                            _ = ep
                        if sug_name.byte_length() > 0:
                            var sug_ad = self._lookup_alias_leaf(sug_name)
                            if sug_ad.is_valid():
                                self.stats.alias_types_preserved += 1
                                res = self.mod.types.alias_ref(
                                    sug_ad, self.mod.intern_str(sug_name), expanded_ty
                                )
                            elif expanded_ty != ERROR_TYPE_ID:
                                res = self.mod.types.alias_ref(
                                    DeclId.INVALID, self.mod.intern_str(sug_name), expanded_ty
                                )
                            else:
                                res = self.mod.types.type_param(
                                    DeclId.INVALID, self.mod.intern_str(sug_name)
                                )
                        else:
                            res = expanded_ty
                    elif pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.PARAM_INDEX_REF_ATTR:
                        var df = self._field_at(pr, 0)
                        var ix = self._field_at(pr, 1)
                        if (
                            df.int_val < 0
                            or ix.int_val < 0
                            or df.int_val > 0xFFFF
                            or ix.int_val > 0xFFFF
                        ):
                            res = ERROR_TYPE_ID
                        else:
                            var rname = self._resolve_debruijn_name(
                                Int(df.int_val), Int(ix.int_val)
                            )
                            var disp_name = (
                                rname
                                if rname.byte_length() > 0
                                else String("T", Int(ix.int_val))
                            )
                            res = self.mod.types.type_param(
                                DeclId.INVALID,
                                self.mod.intern_str(disp_name),
                                UInt16(df.int_val),
                                UInt16(ix.int_val),
                            )
                    elif pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.PARAM_LIST_GET_ATTR:
                        # field 0 = type, field 1 = paramList, field 2 = index
                        var lf = self._field_at(pr, 1)
                        var ix_f = self._field_at(pr, 2)
                        var lname = self._extract_sugared_name(bc, Int(lf.ref_idx))
                        if lname.byte_length() == 0:
                            lname = String("Ts")
                        var idx_e = self._lower_param_attr_to_expr(bc, Int(ix_f.ref_idx), depth + 1)
                        var idx_s = self._format_param_expr_full(idx_e, depth + 1)
                        res = self.mod.types.type_param(
                            DeclId.INVALID, self.mod.intern_str(String(lname, "[", idx_s, "]"))
                        )
                    elif pr.dialect_id == DIALECT_ID_KGEN and (pr.tag == KgenAttrTag.DOWNCAST_ATTR or pr.tag == KgenAttrTag.UPCAST_ATTR):
                        # field 0 = type (FIELD_TYPE), field 1 = inputTypeValue (FIELD_ATTR)
                        var a1 = self._field_at(pr, 1)
                        var resolved_nm = String("")
                        if a1.ref_idx >= 0:
                            resolved_nm = self._extract_sugared_name(bc, Int(a1.ref_idx))
                        if resolved_nm.byte_length() > 0:
                            res = self.mod.types.type_param(
                                DeclId.INVALID, self.mod.intern_str(resolved_nm)
                            )
                        else:
                            var tf = self._field_at(pr, 0)
                            if tf.kind == FIELD_TYPE and tf.ref_idx >= 0:
                                res = self._lower_type_to_id(bc, Int(tf.ref_idx), depth + 1)
                    elif pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.BIND_PARAMS_ATTR:
                        var gf = self._field_at(pr, 0)
                        var gname = self._extract_sugared_name(bc, Int(gf.ref_idx))
                        if gname.byte_length() > 0:
                            res = self.mod.types.type_param(
                                DeclId.INVALID, self.mod.intern_str(gname)
                            )
                    elif pr.dialect_id == DIALECT_ID_KGEN and pr.tag == KgenAttrTag.GET_WITNESS_ATTR:
                        # field 0 = typeValue, field 1 = traitSymbol, field 2 = witnessName (StringAttr)
                        var wf = self._field_at(pr, 2)
                        var wname = self._get_string_attr(bc, Int(wf.ref_idx))
                        if wname.byte_length() > 0:
                            res = self.mod.types.type_param(
                                DeclId.INVALID, self.mod.intern_str(String("Self.", wname))
                            )
                    else:
                        var s = self._get_string_attr(bc, p_idx)
                        if s.byte_length() > 0:
                            res = self.mod.types.type_param(
                                DeclId.INVALID, self.mod.intern_str(s)
                            )
            elif rec.tag == KgenTypeTag.NONE_TYPE:
                res = self.mod.types.void_type()
            elif rec.tag == KgenTypeTag.TYPE_TYPE:
                res = self.mod.types.meta_type(
                    self.mod.types.trait_type(
                        DeclId.INVALID, self.mod.intern_str("AnyType")
                    )
                )
            elif rec.tag == KgenTypeTag.FUNC_TYPE:
                var vf = self._field_at(rec, 0)
                var mf = self._field_at(rec, 1)
                var base_fn = self._lower_type_to_id(bc, Int(vf.ref_idx), depth + 1)
                var raises = False
                var is_async = False
                if mf.ref_idx >= 0:
                    self.decode_attr(bc, Int(mf.ref_idx))
                    var mr = self.attrs[Int(mf.ref_idx)].copy()
                    var eff_f = self._field_at(mr, 1)
                    var eff = Int(eff_f.int_val)
                    raises = (eff & KgenFnEffects.THROWS) != 0
                    is_async = (eff & KgenFnEffects.ASYNC) != 0
                if self.mod.types.get(base_fn).kind == CoreTypeKind.FN:
                    var brec = self.mod.types.get(base_fn)
                    var bargs = self.mod.types.get_children(base_fn)
                    res = self.mod.types.fn_type(
                        bargs,
                        TypeId(brec.primary_type),
                        raises=raises,
                        is_async=is_async,
                    )
                else:
                    res = base_fn
            elif rec.tag == KgenTypeTag.POINTER_TYPE:
                var ef = self._field_at(rec, 0)
                var elem = self._lower_type_to_id(bc, Int(ef.ref_idx), depth + 1)
                res = self.mod.types.pointer_type(elem)
            elif rec.tag == KgenTypeTag.PARAM_LIST_TYPE:
                var ef = self._field_at(rec, 0)
                var elem = self._lower_type_to_id(bc, Int(ef.ref_idx), depth + 1)
                res = self.mod.types.variadic_pack(elem)
            elif rec.tag == KgenTypeTag.STRUCT_TYPE:
                var nf = self._field_at(rec, 0)
                var nm = self._get_string_attr(bc, Int(nf.ref_idx))
                if nm.byte_length() == 0:
                    nm = String("struct")
                res = self.mod.types.struct_type(
                    DeclId.INVALID, self.mod.intern_str(nm)
                )
            elif rec.tag == KgenTypeTag.STRUCT_INSTANCE_TYPE:
                var nf = self._field_at(rec, 0)
                var nm = self._get_string_attr(bc, Int(nf.ref_idx))
                if nm.byte_length() == 0:
                    nm = String("struct")
                res = self.mod.types.struct_type(
                    DeclId.INVALID, self.mod.intern_str(nm)
                )
            elif rec.tag == KgenTypeTag.GENERATOR_TYPE:
                var bf = self._field_at(rec, 1)
                res = self._lower_type_to_id(bc, Int(bf.ref_idx), depth + 1)
            elif rec.tag == KgenTypeTag.SIMD_TYPE:
                var sf = self._field_at(rec, 0)
                var dtf = self._field_at(rec, 1)
                var width_e = self._lower_param_attr_to_expr(bc, Int(sf.ref_idx), depth + 1)
                var dt_t = self.mod.types.dtype_type(self.mod.intern_str("DType"))
                if dtf.ref_idx >= 0:
                    self.decode_attr(bc, Int(dtf.ref_idx))
                    var dtr = self.attrs[Int(dtf.ref_idx)].copy()
                    if dtr.dialect_id == DIALECT_ID_KGEN and dtr.tag == KgenAttrTag.D_TYPE_CONSTANT_ATTR:
                        var df0 = self._field_at(dtr, 0)
                        var dcode = UInt8(df0.int_val & 0xFF)
                        dt_t = self.mod.types.dtype_type(self.mod.intern_str(_dtype_name(dcode)), UInt32(dcode))
                res = self.mod.types.simd_type(
                    dt_t,
                    width_e,
                    decl_id=self._primitive_decl_id(CoreTypeKind.SIMD),
                )
            elif rec.tag == KgenTypeTag.D_TYPE_TYPE:
                res = self.mod.types.dtype_type(self.mod.intern_str("DType"))
            elif rec.tag == KgenTypeTag.STRING_TYPE:
                res = self.mod.types.string_literal_type(
                    decl_id=self._primitive_decl_id(CoreTypeKind.STRING_LITERAL)
                )
            elif rec.tag == KgenTypeTag.NEVER_TYPE:
                res = self.mod.types.never_type()

        elif rec.dialect_id == DIALECT_ID_POP:
            if rec.tag == PopTypeTag.ARRAY_TYPE:
                var sf = self._field_at(rec, 0)
                var el_f = self._field_at(rec, 1)
                var el_t = self._lower_type_to_id(bc, Int(el_f.ref_idx), depth + 1)
                var len_e = self._lower_param_attr_to_expr(bc, Int(sf.ref_idx), depth + 1)
                res = self.mod.types.array_type(
                    el_t,
                    len_e,
                    decl_id=self._primitive_decl_id(CoreTypeKind.ARRAY),
                )
            elif rec.tag == PopTypeTag.INT_LITERAL_TYPE:
                res = self.mod.types.int_literal_type(
                    decl_id=self._primitive_decl_id(CoreTypeKind.INT_LITERAL)
                )
            elif rec.tag == PopTypeTag.FLOAT_LITERAL_TYPE:
                res = self.mod.types.float_literal_type(
                    decl_id=self._primitive_decl_id(CoreTypeKind.FLOAT_LITERAL)
                )

        if depth == 0 and len(self.param_scopes) == 0:
            self.lowered_type_cache[type_idx] = res
        return res

    def _lower_type_attr_to_id(mut self, bc: MLIRBytecodeFile,attr_idx: Int) raises -> TypeId:
        var t_idx = self._get_type_attr_target(bc, attr_idx)
        if t_idx < 0:
            return ERROR_TYPE_ID
        return self._lower_type_to_id(bc, t_idx)

    # ------------------------------------------------------------------
    # Pass 2: Populate params, args, return_type, raises, constraints,
    # conformances, parent traits, fields, aliases, and fn bodies
    # ------------------------------------------------------------------

    def _append_param_specs(
        mut self, bc: MLIRBytecodeFile,params_attr_idx: Int,
        sig_attr_idx: Int,
    ) raises -> Tuple[UInt32, UInt32]:
        var start = UInt32(len(self.mod.params))
        var count = UInt32(0)

        # Build parallel list of PogMetadataAttr entries from TypeSignatureType / GeneratorType
        var pog_attrs = List[Int]()
        if sig_attr_idx >= 0:
            var sig_tidx = self._get_type_attr_target(bc, sig_attr_idx)
            if sig_tidx >= 0:
                self.decode_type(bc, sig_tidx)
                var srec = self.types[sig_tidx].copy()
                var pla_idx = -1
                if srec.dialect_id == DIALECT_ID_LIT and srec.tag == LitTypeTag.TYPE_SIGNATURE_TYPE:
                    pla_idx = Int(self._field_at(srec, 1).ref_idx)
                elif srec.dialect_id == DIALECT_ID_KGEN and srec.tag == KgenTypeTag.GENERATOR_TYPE:
                    var pf = self._field_at(srec, 2)
                    if pf.present:
                        pla_idx = Int(pf.ref_idx)
                if pla_idx >= 0:
                    pog_attrs = self._get_array_attr_elems(bc, pla_idx)

        var p_elems = self._get_array_attr_elems(bc, params_attr_idx)
        for i in range(len(p_elems)):
            var p_idx = p_elems[i]
            self.decode_attr(bc, p_idx)
            var prec = self.attrs[p_idx].copy()
            var pname = String("")
            var ptid = ERROR_TYPE_ID
            if prec.dialect_id == DIALECT_ID_KGEN and prec.tag == KgenAttrTag.PARAM_DECL_ATTR:
                var nf = self._field_at(prec, 0)
                var tf = self._field_at(prec, 1)
                pname = _demangle_param_name(self._get_string_attr(bc, Int(nf.ref_idx)))
                ptid = self._lower_type_to_id(bc, Int(tf.ref_idx))
            var flags = PARAM_SPEC_NONE
            var def_expr = ParamExprId.INVALID
            if i < len(pog_attrs):
                var pa_idx = pog_attrs[i]
                self.decode_attr(bc, pa_idx)
                var par = self.attrs[pa_idx].copy()
                if par.dialect_id == DIALECT_ID_KGEN and par.tag == KgenAttrTag.POG_METADATA_ATTR:
                    var pk = Int(self._field_at(par, 1).int_val)
                    var vk = Int(self._field_at(par, 2).int_val)
                    var dvf = self._field_at(par, 3)
                    if pk == KgenPassingKind.INFERRED:
                        flags |= PARAM_SPEC_INFERRED
                    elif pk == KgenPassingKind.KW_ONLY:
                        flags |= PARAM_SPEC_KWONLY
                    elif pk == KgenPassingKind.POS_ONLY:
                        flags |= _PARAM_SPEC_POSONLY
                    elif pk == KgenPassingKind.IMPLICIT:
                        flags |= PARAM_SPEC_IMPLICIT
                    if vk != KgenVariadicKind.NONE:
                        flags |= PARAM_SPEC_VARIADIC
                    if dvf.present and dvf.ref_idx >= 0:
                        flags |= PARAM_SPEC_HAS_DEFAULT
                        def_expr = self._lower_param_attr_to_expr(bc, Int(dvf.ref_idx))
            # Extract all trait bounds from TraitType / MetaType(TraitType) and format closures!
            var p_c_start = UInt32(len(self.mod.constraints))
            var p_c_count = UInt32(0)
            if prec.dialect_id == DIALECT_ID_KGEN and prec.tag == KgenAttrTag.PARAM_DECL_ATTR:
                var raw_pt_idx = Int(self._field_at(prec, 1).ref_idx)
                var tr_tidx = raw_pt_idx
                if tr_tidx >= 0:
                    self.decode_type(bc, tr_tidx)
                    var trr = self.types[tr_tidx].copy()
                    if trr.dialect_id == DIALECT_ID_LIT and trr.tag == LitTypeTag.META_TYPE:
                        tr_tidx = Int(self._field_at(trr, 0).ref_idx)
                        if tr_tidx >= 0:
                            self.decode_type(bc, tr_tidx)
                            trr = self.types[tr_tidx].copy()
                    if trr.dialect_id == DIALECT_ID_LIT and trr.tag == LitTypeTag.TRAIT_TYPE:
                        var syms_f = self._field_at(trr, 0)
                        var st_s = Int(syms_f.list_span.start)
                        var cnt_s = Int(syms_f.list_span.count)
                        var trait_fqs = List[String]()
                        var trait_names = List[String]()
                        var trait_decls = List[DeclId]()
                        var saw_closure_trait = False
                        for si_ in range(cnt_s):
                            var ts_idx = Int(self.u32_pool[st_s + si_])
                            self.decode_attr(bc, ts_idx)
                            var tsr = self.attrs[ts_idx].copy()
                            var sparts = self._get_symbol_ref_parts(bc, Int(self._field_at(tsr, 0).ref_idx))
                            var tfq = self._join_parts(sparts)
                            var tleaf = sparts[len(sparts) - 1] if len(sparts) > 0 else tfq
                            if _is_closure_trait_name(tleaf):
                                saw_closure_trait = True
                                continue
                            if tleaf.byte_length() == 0:
                                continue
                            var t_did = self._lookup_sym_decl(tfq)
                            trait_fqs.append(tfq^)
                            trait_names.append(tleaf^)
                            trait_decls.append(t_did)
                        var pruned = self._prune_supertraits(
                            trait_fqs, trait_names, trait_decls
                        )
                        var kept_names = pruned[0].copy()
                        var kept_decls = pruned[1].copy()
                        for ti_ in range(len(kept_names)):
                            var tty = self.mod.types.trait_type(
                                kept_decls[ti_], self.mod.intern_str(kept_names[ti_])
                            )
                            var cs = ConstraintSpec()
                            cs.kind = CONSTRAINT_CONFORMS
                            cs.trait_decl = kept_decls[ti_]
                            cs.rhs_type = tty
                            _ = self.mod.add_constraint(cs)
                            p_c_count += 1
                            self.stats.constraints += 1
                        if saw_closure_trait:
                            var cl_fmt = self._format_type_for_value(bc, tr_tidx)
                            if cl_fmt.byte_length() > 0 and cl_fmt.find("__mojo_closure") is None:
                                ptid = self.mod.types.type_param(DeclId.INVALID, self.mod.intern_str(cl_fmt))
                        elif len(kept_names) > 1:
                            var joined = String("")
                            for ti_ in range(len(kept_names)):
                                if ti_ > 0:
                                    joined += " & "
                                joined += kept_names[ti_]
                            ptid = self.mod.types.trait_type(
                                DeclId.INVALID, self.mod.intern_str(joined)
                            )
                        elif len(kept_names) == 1:
                            ptid = self.mod.types.trait_type(
                                kept_decls[0], self.mod.intern_str(kept_names[0])
                            )
            var pt_kind = self.mod.types.get(ptid).kind
            if pt_kind == CoreTypeKind.META_TYPE or pt_kind == CoreTypeKind.TRAIT:
                flags |= PARAM_SPEC_TYPE_PARAM
            elif pt_kind == CoreTypeKind.ORIGIN or pt_kind == CoreTypeKind.ORIGIN_SET:
                flags |= PARAM_SPEC_ORIGIN_PARAM
            var is_synth_param = False
            if pname == "__error__" or pname == "__result__":
                is_synth_param = True
            elif pname.startswith("##"):
                is_synth_param = True
            elif pname.find(".") is not None:
                is_synth_param = True
            if is_synth_param:
                flags |= _PARAM_SPEC_SYNTHETIC
            var spec = ParamSpec(
                self.mod.intern_str(pname),
                ptid,
                def_expr,
                OriginRef.INVALID,
                flags,
                count,
                p_c_start,
                p_c_count,
            )
            _ = self.mod.add_param(spec)
            count += 1
            self.stats.params += 1
        return (start, count)

    def _append_constraints_from_array(
        mut self, bc: MLIRBytecodeFile,constraints_attr_idxs: List[Int],
        subject_decl: DeclId,
    ) raises -> Tuple[UInt32, UInt32]:
        var start = UInt32(len(self.mod.constraints))
        var count = UInt32(0)
        for i in range(len(constraints_attr_idxs)):
            var c_idx = constraints_attr_idxs[i]
            if c_idx < 0:
                continue
            self.decode_attr(bc, c_idx)
            var crec = self.attrs[c_idx].copy()
            if crec.dialect_id != DIALECT_ID_KGEN or crec.tag != KgenAttrTag.CONSTRAINT_ATTR:
                continue
            var prop_f = self._field_at(crec, 0)
            var prop_expr = self._lower_param_attr_to_expr(bc, Int(prop_f.ref_idx))
            var cs = ConstraintSpec()
            cs.kind = CONSTRAINT_PROP
            cs.prop_expr = prop_expr
            cs.subject_decl = subject_decl
            _ = self.mod.add_constraint(cs)
            count += 1
            self.stats.constraints += 1
        return (start, count)

    def _append_pog_list_constraints(
        mut self, bc: MLIRBytecodeFile, pog_list_attr_idx: Int, subject_decl: DeclId
    ) raises -> Tuple[UInt32, UInt32]:
        var start = UInt32(len(self.mod.constraints))
        var count = UInt32(0)
        if pog_list_attr_idx < 0:
            return (start, count)
        self.decode_attr(bc, pog_list_attr_idx)
        var rec = self.attrs[pog_list_attr_idx].copy()
        if rec.dialect_id != DIALECT_ID_KGEN or rec.tag != KgenAttrTag.POG_LIST_ATTR:
            return (start, count)
        var bc_f = self._field_at(rec, 1)
        var st = Int(bc_f.list_span.start)
        var cnt = Int(bc_f.list_span.count)
        var c_idxs = List[Int](capacity=cnt)
        for i in range(cnt):
            c_idxs.append(Int(self.u32_pool[st + i]))
        if len(c_idxs) == 0:
            return (start, count)
        return self._append_constraints_from_array(bc, c_idxs, subject_decl)

    def _append_sig_constraints(
        mut self, bc: MLIRBytecodeFile, sig_attr_idx: Int, subject_decl: DeclId
    ) raises -> Tuple[UInt32, UInt32]:
        var start = UInt32(len(self.mod.constraints))
        var count = UInt32(0)
        if sig_attr_idx < 0:
            return (start, count)
        var tidx = self._get_type_attr_target(bc, sig_attr_idx)
        if tidx < 0:
            return (start, count)
        self.decode_type(bc, tidx)
        var srec = self.types[tidx].copy()
        if srec.dialect_id == DIALECT_ID_LIT and srec.tag == LitTypeTag.TYPE_SIGNATURE_TYPE:
            var pla_idx = Int(self._field_at(srec, 1).ref_idx)
            return self._append_pog_list_constraints(bc, pla_idx, subject_decl)
        if srec.dialect_id == DIALECT_ID_KGEN and srec.tag == KgenTypeTag.GENERATOR_TYPE:
            var pf = self._field_at(srec, 2)
            if pf.present:
                var r0 = self._append_pog_list_constraints(bc, Int(pf.ref_idx), subject_decl)
                count += r0[1]
            var bf = self._field_at(srec, 1)
            var inner_tidx = Int(bf.ref_idx)
            if inner_tidx >= 0:
                self.decode_type(bc, inner_tidx)
                var br = self.types[inner_tidx].copy()
                if br.dialect_id == DIALECT_ID_KGEN and br.tag == KgenTypeTag.FUNC_TYPE:
                    var af = self._field_at(br, 2)
                    if af.ref_idx >= 0:
                        var r1 = self._append_pog_list_constraints(bc, Int(af.ref_idx), subject_decl)
                        count += r1[1]
            return (start, count)
        if srec.dialect_id == DIALECT_ID_KGEN and srec.tag == KgenTypeTag.FUNC_TYPE:
            var af = self._field_at(srec, 2)
            if af.ref_idx >= 0:
                return self._append_pog_list_constraints(bc, Int(af.ref_idx), subject_decl)
        return (start, count)

    def _append_trait_conformances_from_attr(
        mut self, bc: MLIRBytecodeFile,canonical_trait_attr_idx: Int,
        imm_parents_attr_idx: Int,
        subject_decl: DeclId,
        conf_kind: UInt8,
        child_node_idxs: List[Int],
    ) raises -> Tuple[UInt32, UInt32]:
        var start = UInt32(len(self.mod.conformances))
        var count = UInt32(0)
        var seen_traits = Dict[String, Bool]()

        # 1. Explicit kgen.conformance child ops carry exact conditional constraints!
        for ci in range(len(child_node_idxs)):
            var cn_idx = child_node_idxs[ci]
            if self.nodes[cn_idx].dialect_id != DIALECT_ID_KGEN:
                continue
            if kgen_op_tag_from_name(self.nodes[cn_idx].op_full_name) != KgenOpTag.CONFORMANCE:
                continue
            var ts_idx = self.nodes[cn_idx].props.get_attr("kgen.conformance", "traitSymbol")
            var c_idx = self.nodes[cn_idx].props.get_attr("kgen.conformance", "constraint")
            if ts_idx < 0:
                continue
            self.decode_attr(bc, ts_idx)
            var tsr = self.attrs[ts_idx].copy()
            var sym_f = self._field_at(tsr, 0)
            var parts = self._get_symbol_ref_parts(bc, Int(sym_f.ref_idx))
            var fq = self._join_parts(parts)
            if fq.byte_length() == 0:
                continue
            var leaf = parts[len(parts) - 1]
            var tr_decl = self._lookup_sym_decl(fq)
            var tr_ty = self.mod.types.trait_type(tr_decl, self.mod.intern_str(leaf))
            var c_start = UInt32(len(self.mod.constraints))
            var c_count = UInt32(0)
            var is_cond = False
            if c_idx >= 0:
                self.decode_attr(bc, c_idx)
                var cr = self.attrs[c_idx].copy()
                if cr.dialect_id == DIALECT_ID_KGEN and cr.tag == KgenAttrTag.CONSTRAINT_ATTR:
                    var prop_f = self._field_at(cr, 0)
                    var prop_val = self._lower_param_attr_to_expr(bc, Int(prop_f.ref_idx))
                    if prop_val.is_valid():
                        var pnode = self.mod.param_exprs.get(prop_val)
                        # Non-constant true proposition denotes a conditional conformance
                        var is_trivially_true = (
                            pnode.op == ParamOpKind.BOOL_CONST and pnode.as_bool()
                        )
                        if not is_trivially_true:
                            is_cond = True
                            var cs = ConstraintSpec()
                            cs.kind = CONSTRAINT_CONFORMS
                            cs.prop_expr = prop_val
                            cs.subject_decl = subject_decl
                            cs.trait_decl = tr_decl
                            _ = self.mod.add_constraint(cs)
                            c_count = 1
                            self.stats.constraints += 1
            var spec = ConformanceSpec(
                subject_decl=subject_decl,
                trait_decl=tr_decl,
                subject_type=TypeId.INVALID,
                trait_type=tr_ty,
                kind=CONF_CONDITIONAL if is_cond else conf_kind,
                flags=0,
                reserved=0,
                constraint_start=c_start,
                constraint_count=c_count,
            )
            _ = self.mod.add_conformance(spec)
            seen_traits[fq] = True
            count += 1
            self.stats.conformances += 1
            if is_cond:
                self.stats.conditional_conformances += 1
            if conf_kind == CONF_PARENT_TRAIT:
                self.stats.trait_parents += 1

        # 2. Immediate parents (used by traits) and canonicalTrait TraitType symbols
        if imm_parents_attr_idx >= 0:
            var elems = self._get_array_attr_elems(bc, imm_parents_attr_idx)
            for i in range(len(elems)):
                var ts_idx = elems[i]
                self.decode_attr(bc, ts_idx)
                var tsr = self.attrs[ts_idx].copy()
                var sym_f = self._field_at(tsr, 0)
                var parts = self._get_symbol_ref_parts(bc, Int(sym_f.ref_idx))
                var fq = self._join_parts(parts)
                if fq.byte_length() == 0 or fq in seen_traits:
                    continue
                var leaf = parts[len(parts) - 1]
                var tr_decl = self._lookup_sym_decl(fq)
                var tr_ty = self.mod.types.trait_type(tr_decl, self.mod.intern_str(leaf))
                var spec = ConformanceSpec(
                    subject_decl=subject_decl,
                    trait_decl=tr_decl,
                    subject_type=TypeId.INVALID,
                    trait_type=tr_ty,
                    kind=conf_kind,
                    flags=0,
                    reserved=0,
                    constraint_start=0,
                    constraint_count=0,
                )
                _ = self.mod.add_conformance(spec)
                seen_traits[fq] = True
                count += 1
                self.stats.conformances += 1
                if conf_kind == CONF_PARENT_TRAIT:
                    self.stats.trait_parents += 1

        if canonical_trait_attr_idx >= 0:
            var ct_tidx = self._get_type_attr_target(bc, canonical_trait_attr_idx)
            if ct_tidx >= 0:
                self.decode_type(bc, ct_tidx)
                var ct_rec = self.types[ct_tidx].copy()
                if ct_rec.dialect_id == DIALECT_ID_LIT and ct_rec.tag == LitTypeTag.TRAIT_TYPE:
                    var syms_f = self._field_at(ct_rec, 0)
                    var st = Int(syms_f.list_span.start)
                    var cnt = Int(syms_f.list_span.count)
                    for i in range(cnt):
                        var ts_idx = Int(self.u32_pool[st + i])
                        self.decode_attr(bc, ts_idx)
                        var tsr = self.attrs[ts_idx].copy()
                        var sym_f = self._field_at(tsr, 0)
                        var parts = self._get_symbol_ref_parts(bc, Int(sym_f.ref_idx))
                        var fq = self._join_parts(parts)
                        if fq.byte_length() == 0 or fq in seen_traits:
                            continue
                        var leaf = parts[len(parts) - 1]
                        var tr_decl = self._lookup_sym_decl(fq)
                        if conf_kind == CONF_PARENT_TRAIT and tr_decl == subject_decl:
                            continue
                        var tr_ty = self.mod.types.trait_type(
                            tr_decl, self.mod.intern_str(leaf)
                        )
                        var spec = ConformanceSpec(
                            subject_decl=subject_decl,
                            trait_decl=tr_decl,
                            subject_type=TypeId.INVALID,
                            trait_type=tr_ty,
                            kind=conf_kind,
                            flags=0,
                            reserved=0,
                            constraint_start=0,
                            constraint_count=0,
                        )
                        _ = self.mod.add_conformance(spec)
                        seen_traits[fq] = True
                        count += 1
                        self.stats.conformances += 1
                        if conf_kind == CONF_PARENT_TRAIT:
                            self.stats.trait_parents += 1
        return (start, count)

    def _is_self_param_expr_match(
        self, pa_s: String, pn_s: String
    ) -> Bool:
        if pa_s == pn_s:
            return True
        if pn_s == "_mlir_origin" and pa_s == "origin._mlir_origin":
            return True
        if pn_s == "origin._mlir_origin" and pa_s == "_mlir_origin":
            return True
        return False

    def _rewrite_self_token(
        self, text: String, target: String, require_no_bracket: Bool
    ) -> String:
        if target.byte_length() == 0 or text.byte_length() < target.byte_length():
            return text
        var tb = text.as_bytes()
        var pb = target.as_bytes()
        var tn = len(tb)
        var pn = len(pb)
        var out = String("")
        var run_start = 0
        var i = 0
        var changed = False
        while i < tn:
            var matched = False
            if i + pn <= tn:
                var prev_ok = i == 0 or not _is_ident_byte(tb[i - 1])
                var next_ok = True
                if i + pn < tn:
                    var nb = tb[i + pn]
                    if _is_ident_byte(nb):
                        next_ok = False
                    elif require_no_bracket and nb == UInt8(ord("[")):
                        next_ok = False
                if prev_ok and next_ok:
                    matched = True
                    for k in range(pn):
                        if tb[i + k] != pb[k]:
                            matched = False
                            break
            if matched:
                if i > run_start:
                    out.write(String(text[byte = run_start : i]))
                out.write("Self")
                i += pn
                run_start = i
                changed = True
            else:
                i += 1
        if not changed:
            return text
        if tn > run_start:
            out.write(String(text[byte = run_start : tn]))
        return out^

    def _substitute_self_param_expr(
        mut self,
        pid: ParamExprId,
        parent_d: DeclId,
        parent_kind: CoreDeclKind,
        parent_pnames: List[String],
        is_arg: Bool,
        lvl: Int = 0,
    ) -> ParamExprId:
        if not pid.is_valid() or lvl > 32:
            return pid
        var pnode = self.mod.param_exprs.get(pid)
        if pnode.op == ParamOpKind.STRING_CONST and pnode.sym_id != INVALID_RAW_ID:
            var ps = self.mod.resolve_str(SymId(pnode.sym_id))
            var ns = ps
            if parent_kind == CoreDeclKind.TRAIT:
                if is_arg:
                    ns = self._rewrite_self_token(ns, String("_Self"), False)
            else:
                var pname = self.mod.resolve_str(self.mod.decls[Int(parent_d.raw)].name)
                if len(parent_pnames) == 0:
                    ns = self._rewrite_self_token(ns, pname, True)
                else:
                    var sig = String(pname, "[")
                    var alt_sig = String(pname, "[")
                    var has_alt = False
                    for k in range(len(parent_pnames)):
                        if k > 0:
                            sig.write(", ")
                            alt_sig.write(", ")
                        var pk = parent_pnames[k]
                        sig.write(pk)
                        if pk == "_mlir_origin":
                            alt_sig.write("origin._mlir_origin")
                            has_alt = True
                        elif pk == "origin._mlir_origin":
                            alt_sig.write("_mlir_origin")
                            has_alt = True
                        else:
                            alt_sig.write(pk)
                    sig.write("]")
                    alt_sig.write("]")
                    ns = self._rewrite_self_token(ns, sig, False)
                    if has_alt and ns == ps:
                        ns = self._rewrite_self_token(ns, alt_sig, False)
                    if len(parent_pnames) == 1 and ns == ps:
                        var vsig = String(pname, "[values, ", parent_pnames[0], "]")
                        ns = self._rewrite_self_token(ns, vsig, False)
            if ns != ps:
                return self.mod.param_exprs.string_const(self.mod.intern_str(ns))
            return pid
        if (
            (pnode.op == ParamOpKind.PARAM_REF or pnode.op == ParamOpKind.UNKNOWN_SYMBOLIC)
            and pnode.sym_id != INVALID_RAW_ID
        ):
            if parent_kind == CoreDeclKind.TRAIT and is_arg:
                var ps = self.mod.resolve_str(SymId(pnode.sym_id))
                if ps == "_Self":
                    return self.mod.param_exprs.param_ref(
                        DeclId.INVALID, self.mod.intern_str("Self")
                    )
            return pid
        if pnode.op == ParamOpKind.TUPLE or pnode.op == ParamOpKind.LIST:
            var args = self.mod.param_exprs.get_args(pid)
            var changed = False
            var new_args = List[ParamExprId](capacity=len(args))
            for ai in range(len(args)):
                var sa = self._substitute_self_param_expr(
                    args[ai], parent_d, parent_kind, parent_pnames, is_arg, lvl + 1
                )
                if sa != args[ai]:
                    changed = True
                new_args.append(sa)
            if changed:
                if pnode.op == ParamOpKind.TUPLE:
                    return self.mod.param_exprs.tuple_expr(new_args)
                return self.mod.param_exprs.list_expr(new_args)
        return pid

    def _substitute_self_type(
        mut self,
        tid: TypeId,
        parent_d: DeclId,
        parent_kind: CoreDeclKind,
        parent_pnames: List[String],
        is_arg: Bool = False,
        depth: Int = 0,
    ) raises -> TypeId:
        # upstream: Mojo/lib/MojoParser/SignatureModel.cpp:124-133,596-608,1065-1069
        if not tid.is_valid() or not parent_d.is_valid():
            return tid
        if depth > 64:
            raise Error("cyclic type encountered during Self substitution")
        var rec = self.mod.types.get(tid)
        var rkind = rec.kind
        var rflags = rec.flags
        var rdecl = rec.decl_id
        var rname_sym = rec.name_sym
        var rprim = rec.primary_type
        var rorigin = rec.origin
        var rparam = rec.param_expr
        if rkind == CoreTypeKind.REF:
            var inner_sub = self._substitute_self_type(
                TypeId(rprim),
                parent_d,
                parent_kind,
                parent_pnames,
                is_arg=is_arg,
                depth=depth + 1,
            )
            if inner_sub != TypeId(rprim):
                return self.mod.types.ref_type(
                    inner_sub,
                    rorigin,
                    is_mut=(rflags & TYPE_FLAG_MUT) != 0,
                    origin_expr=ParamExprId(rparam),
                )
            return tid
        if parent_kind == CoreDeclKind.TRAIT:
            if is_arg and rkind == CoreTypeKind.TYPE_PARAM:
                var tn = self.mod.resolve_str(SymId(rname_sym))
                if tn == "_Self":
                    return self.mod.types.type_param(
                        DeclId.INVALID, self.mod.intern_str("Self")
                    )
            if not (
                rkind == CoreTypeKind.STRUCT
                or rkind == CoreTypeKind.ALIAS_REF
                or rkind == CoreTypeKind.ENUM
                or rkind == CoreTypeKind.UNION
            ):
                return tid
        if (
            rkind == CoreTypeKind.STRUCT
            or rkind == CoreTypeKind.ENUM
            or rkind == CoreTypeKind.UNION
        ) and rdecl == parent_d.raw:
            var children = self.mod.types.get_children(tid)
            var p_args = self.mod.types.get_param_args(tid)
            if len(children) == 0:
                if len(parent_pnames) == 0 and len(p_args) == 0:
                    return self.mod.types.type_param(
                        DeclId.INVALID, self.mod.intern_str("Self")
                    )
                if len(p_args) == len(parent_pnames) and len(parent_pnames) > 0:
                    var all_match = True
                    for k in range(len(parent_pnames)):
                        var pa_s = self._format_param_expr_short(p_args[k])
                        if not self._is_self_param_expr_match(
                            pa_s, parent_pnames[k]
                        ):
                            all_match = False
                            break
                    if all_match:
                        return self.mod.types.type_param(
                            DeclId.INVALID, self.mod.intern_str("Self")
                        )
                elif len(p_args) == 2 and len(parent_pnames) == 1:
                    var pa0 = self._format_param_expr_short(p_args[0])
                    var pa1 = self._format_param_expr_short(p_args[1])
                    if pa0 == "values" and pa1 == parent_pnames[0]:
                        return self.mod.types.type_param(
                            DeclId.INVALID, self.mod.intern_str("Self")
                        )
        if rkind == CoreTypeKind.SIMD and rdecl == parent_d.raw and len(parent_pnames) == 2:
            var dt_s = self.mod.types.format_type(TypeId(rprim), self.mod.strings)
            var w_s = self._format_param_expr_short(ParamExprId(rparam))
            if dt_s == parent_pnames[0] and w_s == parent_pnames[1]:
                return self.mod.types.type_param(
                    DeclId.INVALID, self.mod.intern_str("Self")
                )
        if (
            rkind == CoreTypeKind.STRUCT
            or rkind == CoreTypeKind.ALIAS_REF
            or rkind == CoreTypeKind.ENUM
            or rkind == CoreTypeKind.UNION
        ):
            var children = self.mod.types.get_children(tid)
            var p_args = self.mod.types.get_param_args(tid)
            if len(children) > 0 or len(p_args) > 0:
                var changed = False
                var new_children = List[TypeId](capacity=len(children))
                for ci in range(len(children)):
                    var sub = self._substitute_self_type(
                        children[ci],
                        parent_d,
                        parent_kind,
                        parent_pnames,
                        is_arg=is_arg,
                        depth=depth + 1,
                    )
                    if sub != children[ci]:
                        changed = True
                    new_children.append(sub)
                var new_params = List[ParamExprId](capacity=len(p_args))
                for pi in range(len(p_args)):
                    var sub_p = self._substitute_self_param_expr(
                        p_args[pi],
                        parent_d,
                        parent_kind,
                        parent_pnames,
                        is_arg,
                    )
                    if sub_p != p_args[pi]:
                        changed = True
                    new_params.append(sub_p)
                if changed:
                    if rkind == CoreTypeKind.ALIAS_REF:
                        return self.mod.types.alias_ref(
                            DeclId(rdecl),
                            SymId(rname_sym),
                            TypeId(rprim),
                            new_children,
                            new_params,
                        )
                    return self.mod.types.struct_type(
                        DeclId(rdecl), SymId(rname_sym), new_children, new_params
                    )
        return tid

    def _lower_fn_signature(mut self, bc: MLIRBytecodeFile,node_idx: Int) raises:
        var d_id = self.nodes[node_idx].decl_id
        var params_attr = self.nodes[node_idx].props.get_attr("lit.fn", "params")
        var ftg_attr = self.nodes[node_idx].props.get_attr("lit.fn", "funcTypeGenerator")
        var rfs_attr = self.nodes[node_idx].props.get_attr("lit.fn", "resolvedFullSignature")
        var ft_attr = self.nodes[node_idx].props.get_attr("lit.fn", "functionType")
        var sig_attr = rfs_attr if rfs_attr >= 0 else ftg_attr
        # upstream: Mojo/lib/MojoParser/SignatureModel.cpp:115,1063
        var p_sig_attr = ftg_attr if ftg_attr >= 0 else sig_attr

        var p_range = self._append_param_specs(bc, params_attr, p_sig_attr)
        self.mod.decls[Int(d_id.raw)].param_start = p_range[0]
        self.mod.decls[Int(d_id.raw)].param_count = p_range[1]

        # Locate kgen.FuncType inside GeneratorType (or fallback to functionType)
        var sig_tidx = self._get_type_attr_target(bc, sig_attr)
        if sig_tidx < 0:
            sig_tidx = self._get_type_attr_target(bc, ftg_attr)
        var func_tidx = -1
        var builtin_fn_tidx = self._get_type_attr_target(bc, ft_attr)
        if sig_tidx >= 0:
            self.decode_type(bc, sig_tidx)
            var sr = self.types[sig_tidx].copy()
            if sr.dialect_id == DIALECT_ID_KGEN and sr.tag == KgenTypeTag.GENERATOR_TYPE:
                var bf = self._field_at(sr, 1)
                var body_tidx = Int(bf.ref_idx)
                self.decode_type(bc, body_tidx)
                var br = self.types[body_tidx].copy()
                if br.dialect_id == DIALECT_ID_KGEN and br.tag == KgenTypeTag.FUNC_TYPE:
                    func_tidx = body_tidx
            elif sr.dialect_id == DIALECT_ID_KGEN and sr.tag == KgenTypeTag.FUNC_TYPE:
                func_tidx = sig_tidx

        var arg_convs = List[Int]()
        var arg_pogs = List[Int]()
        var raises = False
        var is_async = False
        var is_ref_result = False
        var raises_type = TypeId.INVALID
        var ret_type = self.mod.types.void_type()
        var in_type_idxs = List[Int]()
        var res_type_idxs = List[Int]()

        if func_tidx >= 0:
            self.decode_type(bc, func_tidx)
            var fr = self.types[func_tidx].copy()
            var vf = self._field_at(fr, 0)
            var mf = self._field_at(fr, 1)
            var af = self._field_at(fr, 2)
            builtin_fn_tidx = Int(vf.ref_idx)
            if mf.ref_idx >= 0:
                self.decode_attr(bc, Int(mf.ref_idx))
                var mr = self.attrs[Int(mf.ref_idx)].copy()
                if mr.dialect_id == DIALECT_ID_KGEN and mr.tag == KgenAttrTag.FN_METADATA_ATTR:
                    var cvf = self._field_at(mr, 0)
                    var cst = Int(cvf.list_span.start)
                    for i in range(Int(cvf.list_span.count)):
                        arg_convs.append(Int(self.u32_pool[cst + i]))
                    var ef = self._field_at(mr, 1)
                    var eff = Int(ef.int_val)
                    raises = (eff & KgenFnEffects.THROWS) != 0
                    is_async = (eff & KgenFnEffects.ASYNC) != 0
                    is_ref_result = (eff & KgenFnEffects.REF_RESULT) != 0
            if af.ref_idx >= 0:
                arg_pogs = self._get_array_attr_elems(bc, Int(af.ref_idx))

        if builtin_fn_tidx >= 0:
            self.decode_type(bc, builtin_fn_tidx)
            var bfr = self.types[builtin_fn_tidx].copy()
            if bfr.dialect_id == DIALECT_ID_BUILTIN and bfr.tag == _BUILTIN_TYPE_FUNCTION:
                var ist = Int(bfr.aux_list0.start)
                for i in range(Int(bfr.aux_list0.count)):
                    in_type_idxs.append(Int(self.u32_pool[ist + i]))
                var rst = Int(bfr.aux_list1.start)
                for i in range(Int(bfr.aux_list1.count)):
                    res_type_idxs.append(Int(self.u32_pool[rst + i]))

        var is_method = (
            self.mod.decls[Int(d_id.raw)].flags & DECL_FLAG_METHOD
        ) != 0
        var is_static = self.nodes[node_idx].is_static
        var arg_start = UInt32(len(self.mod.args))
        var arg_count = UInt32(0)
        var has_explicit_result = len(res_type_idxs) > 0
        var fn_pnames = List[String]()
        if sig_tidx >= 0:
            self.decode_type(bc, sig_tidx)
            var srec_p = self.types[sig_tidx].copy()
            if srec_p.dialect_id == DIALECT_ID_KGEN and srec_p.tag == KgenTypeTag.GENERATOR_TYPE:
                var pf_p = self._field_at(srec_p, 2)
                if pf_p.present and pf_p.ref_idx >= 0:
                    var g_pogs = self._get_array_attr_elems(bc, Int(pf_p.ref_idx))
                    for gi in range(len(g_pogs)):
                        self.decode_attr(bc, g_pogs[gi])
                        var gpr = self.attrs[g_pogs[gi]].copy()
                        if gpr.dialect_id == DIALECT_ID_KGEN and gpr.tag == KgenAttrTag.POG_METADATA_ATTR:
                            var gnm = _demangle_param_name(self._get_string_attr(bc, Int(self._field_at(gpr, 0).ref_idx)))
                            fn_pnames.append(gnm)
        if len(fn_pnames) == 0:
            for pi in range(Int(p_range[1])):
                fn_pnames.append(self.mod.resolve_str(self.mod.params[Int(p_range[0]) + pi].name))
        var pushed_fn_scope = False
        if len(fn_pnames) > 0:
            self.param_scopes.append(fn_pnames^)
            self.param_scope_is_fn.append(True)
            pushed_fn_scope = True

        if has_explicit_result:
            var ret_tidx = (
                res_type_idxs[0]
                if is_ref_result
                else self._unwrap_ref_type(bc, res_type_idxs[0])
            )
            ret_type = self._lower_type_to_id(bc, ret_tidx)
        var saw_byref_result = False

        for i in range(len(in_type_idxs)):
            var raw_conv = arg_convs[i] if i < len(arg_convs) else KgenArgConvention.IMM_REG
            var is_byref_res = _is_by_ref_result_conv(raw_conv)
            var arg_tidx = (
                self._unwrap_one_ref_type(bc, in_type_idxs[i])
                if (is_byref_res and is_ref_result)
                else self._unwrap_ref_type(bc, in_type_idxs[i])
            )
            var atid = self._lower_type_to_id(bc, arg_tidx)
            if _is_by_ref_error_conv(raw_conv):
                raises = True
                raises_type = atid
                continue
            if is_byref_res:
                ret_type = atid
                saw_byref_result = True
            var aname = String("")
            var aflags = ARG_SPEC_NONE
            var def_expr = ParamExprId.INVALID
            if i < len(arg_pogs):
                var pa_idx = arg_pogs[i]
                self.decode_attr(bc, pa_idx)
                var par = self.attrs[pa_idx].copy()
                if par.dialect_id == DIALECT_ID_KGEN and par.tag == KgenAttrTag.POG_METADATA_ATTR:
                    var nf = self._field_at(par, 0)
                    aname = self._get_string_attr(bc, Int(nf.ref_idx))
                    var pk = Int(self._field_at(par, 1).int_val)
                    var vk = Int(self._field_at(par, 2).int_val)
                    var dvf = self._field_at(par, 3)
                    if pk == KgenPassingKind.POS_ONLY:
                        aflags |= ARG_SPEC_POSONLY
                    elif pk == KgenPassingKind.KW_ONLY:
                        aflags |= ARG_SPEC_KWONLY
                    elif pk == KgenPassingKind.IMPLICIT:
                        aflags |= ARG_SPEC_IMPLICIT
                    if vk != KgenVariadicKind.NONE:
                        aflags |= ARG_SPEC_VARIADIC
                        if vk == KgenVariadicKind.KW_VAR_ARG:
                            aflags |= _ARG_SPEC_KW_VARIADIC
                    if dvf.present and dvf.ref_idx >= 0:
                        aflags |= ARG_SPEC_HAS_DEFAULT
                        def_expr = self._lower_param_attr_to_expr(bc, Int(dvf.ref_idx))
            if is_byref_res:
                if aname == "__result__":
                    continue
                aflags |= ARG_SPEC_IMPLICIT
                if self.nodes[node_idx].user_name == "__init__":
                    if aname.byte_length() == 0:
                        aname = String("self")
                    if aname == "self":
                        aflags |= ARG_SPEC_SELF
                elif aname.byte_length() == 0:
                    var nr_idx = self.nodes[node_idx].props.get_attr("lit.fn", "namedResult")
                    if nr_idx >= 0:
                        aname = self._get_string_attr(bc, nr_idx)
                    if aname.byte_length() == 0:
                        continue
            elif is_method and not is_static and arg_count == 0 and aname == "self":
                aflags |= ARG_SPEC_SELF
            var aspec = ArgSpec(
                self.mod.intern_str(aname),
                atid,
                _map_arg_convention(raw_conv),
                aflags,
                0,
                OriginRef.INVALID,
                def_expr,
                arg_count,
            )
            _ = self.mod.add_arg(aspec)
            arg_count += 1
            self.stats.args += 1

        # Raising ABI returns i1 error-flag when no byref_result slot exists; strip it.
        if raises and not saw_byref_result:
            var rt_fmt = self.mod.types.format_type(ret_type, self.mod.strings)
            if rt_fmt == "Bool" or rt_fmt == "SIMD[DType.bool, 1]":
                ret_type = self.mod.types.void_type()
        var parent_d = self.mod.decls[Int(d_id.raw)].parent_decl
        if parent_d.is_valid():
            var pdecl_kind = self.mod.decls[Int(parent_d.raw)].kind
            if (
                pdecl_kind == CoreDeclKind.STRUCT
                or pdecl_kind == CoreDeclKind.ENUM
                or pdecl_kind == CoreDeclKind.UNION
                or pdecl_kind == CoreDeclKind.TRAIT
            ):
                var pp_start = Int(self.mod.decls[Int(parent_d.raw)].param_start)
                var pp_count = Int(self.mod.decls[Int(parent_d.raw)].param_count)
                var parent_pnames = List[String](capacity=pp_count)
                for pi in range(pp_count):
                    parent_pnames.append(
                        self.mod.resolve_str(self.mod.params[pp_start + pi].name)
                    )
                ret_type = self._substitute_self_type(
                    ret_type, parent_d, pdecl_kind, parent_pnames, is_arg=False
                )
                for ai in range(Int(arg_count)):
                    var a_idx_mod = Int(arg_start) + ai
                    self.mod.args[a_idx_mod].type_id = self._substitute_self_type(
                        self.mod.args[a_idx_mod].type_id,
                        parent_d,
                        pdecl_kind,
                        parent_pnames,
                        is_arg=True,
                    )
                for pi in range(Int(p_range[1])):
                    var p_idx_mod = Int(p_range[0]) + pi
                    self.mod.params[p_idx_mod].type_id = self._substitute_self_type(
                        self.mod.params[p_idx_mod].type_id,
                        parent_d,
                        pdecl_kind,
                        parent_pnames,
                        is_arg=False,
                    )
        if self.nodes[node_idx].user_name == "__init__":
            var rt_rec = self.mod.types.get(ret_type)
            if rt_rec.kind == CoreTypeKind.VOID or (
                parent_d.is_valid()
                and rt_rec.decl_id == parent_d.raw
                and (
                    rt_rec.kind == CoreTypeKind.STRUCT
                    or rt_rec.kind == CoreTypeKind.ENUM
                    or rt_rec.kind == CoreTypeKind.UNION
                )
            ):
                ret_type = self.mod.types.type_param(DeclId.INVALID, self.mod.intern_str("Self"))
        # Mark compiler-synthesized origin params matching a runtime argument name (e.g. `func: origin`)
        for pi in range(Int(p_range[1])):
            var p_idx_mod = Int(p_range[0]) + pi
            if (self.mod.params[p_idx_mod].flags & PARAM_SPEC_ORIGIN_PARAM) != 0:
                var pn_sym = self.mod.params[p_idx_mod].name
                for ai in range(Int(arg_count)):
                    if self.mod.args[Int(arg_start) + ai].name == pn_sym:
                        self.mod.params[p_idx_mod].flags |= _PARAM_SPEC_SYNTHETIC
                        break

        var fl = self.mod.decls[Int(d_id.raw)].flags
        if raises:
            fl |= DECL_FLAG_RAISES
            self.stats.raising_functions += 1
        if is_async:
            fl |= DECL_FLAG_ASYNC
            self.stats.async_functions += 1
        var fq = self.nodes[node_idx].qualified_name
        if case .some(gcnt) = self.fn_group_counts.find(fq):
            if gcnt > 1:
                fl |= DECL_FLAG_OVERLOAD
        self.mod.decls[Int(d_id.raw)].flags = fl
        self.mod.decls[Int(d_id.raw)].return_type = ret_type
        self.mod.decls[Int(d_id.raw)].raises_type = raises_type
        self.mod.decls[Int(d_id.raw)].arg_start = arg_start
        self.mod.decls[Int(d_id.raw)].arg_count = arg_count
        var cr = self._append_sig_constraints(bc, p_sig_attr, d_id)
        self.mod.decls[Int(d_id.raw)].constraint_start = cr[0]
        self.mod.decls[Int(d_id.raw)].constraint_count = cr[1]
        if pushed_fn_scope:
            _ = self.param_scopes.pop()
            _ = self.param_scope_is_fn.pop()

    def _lower_fn_body(mut self, bc: MLIRBytecodeFile,node_idx: Int) raises:
        if not self.nodes[node_idx].is_isolated or self.nodes[node_idx].region_len <= 0:
            return
        if self.cancel.is_cancelled():
            raise Error("mojoc lowering cancelled")
        var d_id = self.nodes[node_idx].decl_id
        var reg_id = self.mod.new_region(parent_decl=d_id)
        var start = self.nodes[node_idx].region_start
        var end = start + self.nodes[node_idx].region_len
        self._lower_ir_region_into(bc, reg_id, start, end, 0)
        self.mod.attach_body_to_decl(d_id, reg_id)
        self.stats.regions += 1

    def _resolve_callee_attr_to_decl(
        mut self, bc: MLIRBytecodeFile, attr_idx: Int, depth: Int = 0
    ) raises -> DeclId:
        if attr_idx < 0 or attr_idx >= len(self.attrs) or depth > 8:
            return DeclId.INVALID
        self.decode_attr(bc, attr_idx)
        var rec = self.attrs[attr_idx].copy()
        if rec.dialect_id == DIALECT_ID_KGEN:
            if rec.tag == KgenAttrTag.GENERATOR_ATTR:
                var bf = self._field_at(rec, 1)
                if bf.ref_idx >= 0:
                    return self._resolve_callee_attr_to_decl(
                        bc, Int(bf.ref_idx), depth + 1
                    )
                return DeclId.INVALID
            if rec.tag == KgenAttrTag.BIND_PARAMS_ATTR:
                var gf = self._field_at(rec, 0)
                if gf.ref_idx >= 0:
                    return self._resolve_callee_attr_to_decl(
                        bc, Int(gf.ref_idx), depth + 1
                    )
                return DeclId.INVALID
            if rec.tag == KgenAttrTag.DEFERRED_ATTR:
                var af = self._field_at(rec, 0)
                if af.ref_idx >= 0:
                    return self._resolve_callee_attr_to_decl(
                        bc, Int(af.ref_idx), depth + 1
                    )
                return DeclId.INVALID
            if rec.tag == KgenAttrTag.SUGAR_ATTR:
                var exp_f = self._field_at(rec, 3)
                if exp_f.ref_idx >= 0:
                    var d = self._resolve_callee_attr_to_decl(
                        bc, Int(exp_f.ref_idx), depth + 1
                    )
                    if d.is_valid():
                        return d
                var sug_f = self._field_at(rec, 2)
                if sug_f.ref_idx >= 0:
                    return self._resolve_callee_attr_to_decl(
                        bc, Int(sug_f.ref_idx), depth + 1
                    )
                return DeclId.INVALID
            if rec.tag == KgenAttrTag.UPCAST_ATTR or rec.tag == KgenAttrTag.DOWNCAST_ATTR:
                var f1 = self._field_at(rec, 1)
                if f1.ref_idx >= 0:
                    return self._resolve_callee_attr_to_decl(
                        bc, Int(f1.ref_idx), depth + 1
                    )
                return DeclId.INVALID
            if rec.tag == KgenAttrTag.FUNC_SYMBOL_ATTR:
                var sf = self._field_at(rec, 0)
                var parts = self._get_symbol_ref_parts(bc, Int(sf.ref_idx))
                var fq = self._join_parts(parts)
                if fq.byte_length() > 0:
                    return self._lookup_sym_decl(fq)
                return DeclId.INVALID
            if rec.tag == KgenAttrTag.CLOSURE_SYMBOL_ATTR:
                var psf = self._field_at(rec, 0)
                var nff = self._field_at(rec, 1)
                var parts = self._get_symbol_ref_parts(bc, Int(psf.ref_idx))
                var nested = self._get_string_attr(bc, Int(nff.ref_idx))
                if nested.byte_length() > 0:
                    parts.append(nested^)
                var fq = self._join_parts(parts)
                if fq.byte_length() > 0:
                    return self._lookup_sym_decl(fq)
                return DeclId.INVALID
            if rec.tag == KgenAttrTag.GET_WITNESS_ATTR:
                var tsf = self._field_at(rec, 1)
                var wnf = self._field_at(rec, 2)
                if tsf.ref_idx >= 0 and wnf.ref_idx >= 0:
                    self.decode_attr(bc, Int(tsf.ref_idx))
                    var ts_rec = self.attrs[Int(tsf.ref_idx)].copy()
                    var parts: List[String]
                    if ts_rec.dialect_id == DIALECT_ID_KGEN and ts_rec.tag == KgenAttrTag.TRAIT_SYMBOL_ATTR:
                        parts = self._get_symbol_ref_parts(
                            bc, Int(self._field_at(ts_rec, 0).ref_idx)
                        )
                    else:
                        parts = self._get_symbol_ref_parts(bc, Int(tsf.ref_idx))
                    var wn = self._get_string_attr(bc, Int(wnf.ref_idx))
                    if len(parts) > 0 and wn.byte_length() > 0:
                        parts.append(wn^)
                        var fq = self._join_parts(parts)
                        return self._lookup_sym_decl(fq)
                return DeclId.INVALID
        if (
            (
                rec.dialect_id == DIALECT_ID_BUILTIN
                and (
                    rec.tag == _BUILTIN_ATTR_FLAT_SYMBOL_REF
                    or rec.tag == _BUILTIN_ATTR_SYMBOL_REF
                )
            )
            or (rec.dialect_id == DIALECT_ID_LIT and rec.tag == LitAttrTag.SYMBOL_ATTR)
        ):
            var parts = self._get_symbol_ref_parts(bc, attr_idx)
            var fq = self._join_parts(parts)
            if fq.byte_length() > 0:
                return self._lookup_sym_decl(fq)
        return DeclId.INVALID

    def _read_body_op_props(
        mut self, bc: MLIRBytecodeFile, op_name: StaticString, prop_idx: Int
    ) raises -> _DecodedProps:
        if prop_idx < 0:
            return _DecodedProps.empty()
        var pc = bc.prop_cursor(prop_idx)
        try:
            return _read_props_for_op(op_name, pc)
        except:
            self.stats.decode_warnings += 1
            return _DecodedProps.empty()

    def _populate_body_op_metadata(
        mut self,
        bc: MLIRBytecodeFile,
        d_id: UInt8,
        full_name: String,
        prop_idx: Int,
        mut core_op: CoreOp,
    ) raises:
        if d_id == DIALECT_ID_LIT:
            var t = lit_op_tag_from_name(full_name)
            if t == LitOpTag.VAR_DECL:
                core_op.flags |= _OP_FLAG_NO_INIT
                var props = self._read_body_op_props(bc, "lit.var.decl", prop_idx)
                var n_idx = props.get_attr("lit.var.decl", "name")
                if n_idx >= 0:
                    var nm = self._get_string_attr(bc, n_idx)
                    if nm.byte_length() > 0:
                        core_op.name_sym = self.mod.intern_str(nm)
            elif t == LitOpTag.LOAD_CONSUME or t == LitOpTag.OWNERSHIP_MARK_CONSUMED:
                core_op.flags |= _OP_FLAG_CONSUME
            elif t == LitOpTag.OWNERSHIP_MARK_DESTROYED:
                core_op.flags |= _OP_FLAG_EXPLICIT_DEINIT
            elif t == LitOpTag.CALL:
                var props = self._read_body_op_props(bc, "lit.call", prop_idx)
                var ca = props.get_attr("lit.call", "callee")
                if ca >= 0:
                    core_op.callee_decl = self._resolve_callee_attr_to_decl(bc, ca)
            elif t == LitOpTag.ASYNC_CALL:
                var props = self._read_body_op_props(bc, "lit.async.call", prop_idx)
                var ca = props.get_attr("lit.async.call", "callee")
                if ca >= 0:
                    core_op.callee_decl = self._resolve_callee_attr_to_decl(bc, ca)
            elif t == LitOpTag.STRUCT_EXTRACT:
                var props = self._read_body_op_props(bc, "lit.struct.extract", prop_idx)
                var f_idx = props.get_attr("lit.struct.extract", "field")
                if f_idx >= 0:
                    var fnm = self._get_string_attr(bc, f_idx)
                    if fnm.byte_length() > 0:
                        core_op.name_sym = self.mod.intern_str(fnm)
            elif t == LitOpTag.STRUCT_INSERT:
                var props = self._read_body_op_props(bc, "lit.struct.insert", prop_idx)
                var f_idx = props.get_attr("lit.struct.insert", "field")
                if f_idx >= 0:
                    var fnm = self._get_string_attr(bc, f_idx)
                    if fnm.byte_length() > 0:
                        core_op.name_sym = self.mod.intern_str(fnm)
            elif t == LitOpTag.REF_STRUCT_GER:
                var props = self._read_body_op_props(bc, "lit.ref.struct.ger", prop_idx)
                var f_idx = props.get_attr("lit.ref.struct.ger", "field")
                if f_idx >= 0:
                    var fnm = self._get_string_attr(bc, f_idx)
                    if fnm.byte_length() > 0:
                        core_op.name_sym = self.mod.intern_str(fnm)
                var i_idx = props.get_attr("lit.ref.struct.ger", "index")
                if i_idx >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, i_idx)
        elif d_id == DIALECT_ID_KGEN:
            var t = kgen_op_tag_from_name(full_name)
            if t == KgenOpTag.PARAM_CONSTANT:
                var props = self._read_body_op_props(bc, "kgen.param.constant", prop_idx)
                var va = props.get_attr("kgen.param.constant", "value")
                if va >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, va)
            elif t == KgenOpTag.PARAM_MATERIALIZE:
                var props = self._read_body_op_props(bc, "kgen.param.materialize", prop_idx)
                var va = props.get_attr("kgen.param.materialize", "value")
                if va >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, va)
            elif t == KgenOpTag.PARAM_DECLARE:
                var props = self._read_body_op_props(bc, "kgen.param.declare", prop_idx)
                var va = props.get_attr("kgen.param.declare", "value")
                if va >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, va)
                if not core_op.param_expr.is_valid():
                    var pda = props.get_attr("kgen.param.declare", "paramDecl")
                    if pda >= 0:
                        self.decode_attr(bc, pda)
                        var pdr = self.attrs[pda].copy()
                        var nf = self._field_at(pdr, 0)
                        if nf.ref_idx >= 0:
                            var pname = _demangle_param_name(
                                self._get_string_attr(bc, Int(nf.ref_idx))
                            )
                            if pname.byte_length() > 0:
                                core_op.param_expr = self.mod.param_exprs.param_ref(
                                    DeclId.INVALID, self.mod.intern_str(pname)
                                )
            elif t == KgenOpTag.PARAM_APPLY:
                var props = self._read_body_op_props(bc, "kgen.param.apply", prop_idx)
                var ca = props.get_attr("kgen.param.apply", "callee")
                if ca >= 0:
                    core_op.callee_decl = self._resolve_callee_attr_to_decl(bc, ca)
                var oa = props.get_attr("kgen.param.apply", "operands")
                if oa >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, oa)
            elif t == KgenOpTag.PARAM_ASSERT:
                var props = self._read_body_op_props(bc, "kgen.param.assert", prop_idx)
                var ca = props.get_attr("kgen.param.assert", "cond")
                if ca >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, ca)
            elif t == KgenOpTag.CALL:
                var props = self._read_body_op_props(bc, "kgen.call", prop_idx)
                var ca = props.get_attr("kgen.call", "callee")
                if ca >= 0:
                    core_op.callee_decl = self._resolve_callee_attr_to_decl(bc, ca)
            elif t == KgenOpTag.CALL_PARAM:
                var props = self._read_body_op_props(bc, "kgen.call_param", prop_idx)
                var ca = props.get_attr("kgen.call_param", "callee")
                if ca >= 0:
                    core_op.callee_decl = self._resolve_callee_attr_to_decl(bc, ca)
            elif (
                t == KgenOpTag.STRUCT_EXTRACT
                or t == KgenOpTag.STRUCT_GEP
                or t == KgenOpTag.STRUCT_REPLACE
            ):
                var op_name_s: StaticString = "kgen.struct.extract"
                if t == KgenOpTag.STRUCT_GEP:
                    op_name_s = "kgen.struct.gep"
                elif t == KgenOpTag.STRUCT_REPLACE:
                    op_name_s = "kgen.struct.replace"
                var props = self._read_body_op_props(bc, op_name_s, prop_idx)
                var ia = props.get_attr(op_name_s, "indices")
                if ia >= 0:
                    var elems = self._get_array_attr_elems(bc, ia)
                    if len(elems) == 1:
                        core_op.param_expr = self._lower_param_attr_to_expr(bc, elems[0])
                    elif len(elems) > 1:
                        core_op.param_expr = self._lower_param_attr_to_expr(bc, ia)
        elif d_id == DIALECT_ID_HLCF:
            var t = hlcf_op_tag_from_name(full_name)
            if t == HlcfOpTag.COMPTIME_IF:
                var props = self._read_body_op_props(bc, "hlcf.comptime.if", prop_idx)
                var ca = props.get_attr("hlcf.comptime.if", "conds")
                if ca >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, ca)
            elif t == HlcfOpTag.COMPTIME_FOR:
                var props = self._read_body_op_props(bc, "hlcf.comptime.for", prop_idx)
                var ia = props.get_attr("hlcf.comptime.for", "initial")
                if ia >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, ia)
        elif d_id == DIALECT_ID_POP:
            var t = pop_op_tag_from_name(full_name)
            if t == PopOpTag.EXTERNAL_CALL:
                var props = self._read_body_op_props(bc, "pop.external_call", prop_idx)
                var fa = props.get_attr("pop.external_call", "func")
                if fa >= 0:
                    var fnm = self._get_string_attr(bc, fa)
                    if fnm.byte_length() > 0:
                        core_op.name_sym = self.mod.intern_str(fnm)
            elif t == PopOpTag.CALL_LLVM_INTRINSIC:
                var props = self._read_body_op_props(bc, "pop.call_llvm_intrinsic", prop_idx)
                var ia = props.get_attr("pop.call_llvm_intrinsic", "intrin")
                if ia >= 0:
                    var inm = self._get_string_attr(bc, ia)
                    if inm.byte_length() > 0:
                        core_op.name_sym = self.mod.intern_str(inm)
            elif t == PopOpTag.CMP:
                var props = self._read_body_op_props(bc, "pop.cmp", prop_idx)
                var pa = props.get_attr("pop.cmp", "pred")
                if pa >= 0:
                    self.decode_attr(bc, pa)
                    var pr = self.attrs[pa].copy()
                    if (
                        pr.dialect_id == DIALECT_ID_KGEN
                        and pr.tag == KgenAttrTag.CMP_PREDICATE_ATTR
                    ):
                        var fv0 = self._field_at(pr, 0)
                        var code = Int(fv0.int_val)
                        core_op.param_expr = self.mod.param_exprs.int_const(fv0.int_val)
                        if code >= 0 and code < KgenCmpPredicate.CASE_COUNT:
                            core_op.name_sym = self.mod.intern_str(
                                String("pop.cmp.", KgenCmpPredicate.name(code))
                            )
                    else:
                        core_op.param_expr = self._lower_param_attr_to_expr(bc, pa)
            elif t == PopOpTag.ARRAY_GET:
                var props = self._read_body_op_props(bc, "pop.array.get", prop_idx)
                var ia = props.get_attr("pop.array.get", "index")
                if ia >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, ia)
            elif t == PopOpTag.ARRAY_REPLACE:
                var props = self._read_body_op_props(bc, "pop.array.replace", prop_idx)
                var ia = props.get_attr("pop.array.replace", "index")
                if ia >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, ia)
            elif t == PopOpTag.SIMD_SHUFFLE:
                var props = self._read_body_op_props(bc, "pop.simd.shuffle", prop_idx)
                var ma = props.get_attr("pop.simd.shuffle", "mask")
                if ma >= 0:
                    core_op.param_expr = self._lower_param_attr_to_expr(bc, ma)

    def _lower_ir_region_into(
        mut self,
        bc: MLIRBytecodeFile,
        reg_id: RegionId,
        start: Int,
        end: Int,
        depth: Int,
    ) raises:
        if depth > 32 or start >= end:
            return
        var c = bc.cursor_at(start, end)
        var ssa_stack = List[ValueId]()
        self._lower_ir_region_cursor(bc, reg_id, c, depth, ssa_stack)

    def _lower_ir_region_cursor(
        mut self,
        bc: MLIRBytecodeFile,
        reg_id: RegionId,
        mut c: ByteSpanCursor[_],
        depth: Int,
        mut ssa_stack: List[ValueId],
    ) raises:
        if depth > 32:
            return
        var reg = MLIRBytecodeFile.read_region_header(c)

        # MLIR bytecode v6 pre-reserves `reg.num_values` SSA slots for direct block args
        # and direct op results before descending into any non-isolated child region.
        var saved_ssa_len = len(ssa_stack)
        var next_slot = saved_ssa_len
        for _ in range(reg.num_values):
            ssa_stack.append(ValueId.INVALID)
        var reg_ssa_end = len(ssa_stack)

        # Pre-allocate all blocks of `reg_id` so `self.mod.region_blocks` stays contiguous
        # even when ops inside earlier blocks recurse into child regions.
        var blk_ids = List[BlockId](capacity=reg.num_blocks)
        for _ in range(reg.num_blocks):
            blk_ids.append(self.mod.new_block(reg_id))
            self.stats.blocks += 1

        for bi in range(reg.num_blocks):
            var blk_id = blk_ids[bi]
            var blk_hdr = MLIRBytecodeFile.read_block_header(c)
            for ba in range(len(blk_hdr.args)):
                var ty = self._lower_type_to_id(bc, blk_hdr.args[ba].type_idx)
                var arg_vid = self.mod.add_block_arg(blk_id, ty)
                self.stats.values += 1
                if next_slot < reg_ssa_end:
                    ssa_stack[next_slot] = arg_vid
                else:
                    ssa_stack.append(arg_vid)
                next_slot += 1

            # Buffer block ops so child regions finish before parent ops append to `block_ops`,
            # preserving strict per-block contiguity in `CoreModule.block_ops`.
            var pending_ops = List[CoreOp](capacity=blk_hdr.num_ops)
            var pending_operands = List[ValueId]()
            var pending_op_ranges = List[Tuple[UInt32, UInt32]](
                capacity=blk_hdr.num_ops
            )
            var pending_res_vids = List[ValueId]()
            var pending_res_ranges = List[Tuple[UInt32, UInt32]](
                capacity=blk_hdr.num_ops
            )
            var pending_sub_regs = List[RegionId]()
            var pending_reg_ranges = List[Tuple[UInt32, UInt32]](
                capacity=blk_hdr.num_ops
            )

            for _ in range(blk_hdr.num_ops):
                var op_hdr = bc.read_op_header(c)
                var op_idx = op_hdr.op_name_idx
                var d_idx = Int(bc.ops[op_idx].dialect_idx)
                var d_id = (
                    self.dialect_ids[d_idx]
                    if d_idx < len(self.dialect_ids)
                    else DIALECT_ID_UNKNOWN
                )
                var full_name = self.op_full_names[op_idx]
                var core_kind = _map_core_op_kind(d_id, full_name)
                var core_op = CoreOp.make(
                    kind=core_kind,
                    name_sym=self.mod.intern_str(full_name),
                )
                self._populate_body_op_metadata(
                    bc, d_id, full_name, op_hdr.prop_idx, core_op
                )

                var op_start = UInt32(len(pending_operands))
                for oi in range(len(op_hdr.operands)):
                    var ssa_idx = op_hdr.operands[oi]
                    if ssa_idx >= 0 and ssa_idx < len(ssa_stack):
                        pending_operands.append(ssa_stack[ssa_idx])
                    else:
                        pending_operands.append(ValueId.INVALID)
                var op_cnt = UInt32(len(op_hdr.operands))

                var r_start = UInt32(len(pending_res_vids))
                for ri in range(len(op_hdr.results)):
                    var rty = self._lower_type_to_id(bc, op_hdr.results[ri])
                    if ri == 0 and not core_op.type_id.is_valid():
                        core_op.type_id = rty
                    var rvid = self.mod.new_value(rty, core_op.origin)
                    pending_res_vids.append(rvid)
                    self.stats.values += 1
                    if next_slot < reg_ssa_end:
                        ssa_stack[next_slot] = rvid
                    else:
                        ssa_stack.append(rvid)
                    next_slot += 1
                var r_cnt = UInt32(len(op_hdr.results))

                var sr_start = UInt32(len(pending_sub_regs))
                if op_hdr.num_regions > 0:
                    if depth < _MAX_BODY_REGION_DEPTH:
                        if op_hdr.is_isolated_from_above:
                            if op_hdr.region_payload_len > 0:
                                var sc = bc.cursor_at(
                                    op_hdr.region_payload_start,
                                    op_hdr.region_payload_start
                                    + op_hdr.region_payload_len,
                                )
                                for _ in range(op_hdr.num_regions):
                                    if sc.remaining() <= 0:
                                        break
                                    var sreg = self.mod.new_region()
                                    var child_ssa = List[ValueId]()
                                    self._lower_ir_region_cursor(
                                        bc, sreg, sc, depth + 1, child_ssa
                                    )
                                    pending_sub_regs.append(sreg)
                                    self.stats.regions += 1
                            c.pos = (
                                op_hdr.region_payload_start
                                + op_hdr.region_payload_len
                            )
                        else:
                            for _ in range(op_hdr.num_regions):
                                var sreg = self.mod.new_region()
                                self._lower_ir_region_cursor(
                                    bc, sreg, c, depth + 1, ssa_stack
                                )
                                pending_sub_regs.append(sreg)
                                self.stats.regions += 1
                    else:
                        bc.skip_op_regions(c, op_hdr)
                var sr_cnt = UInt32(len(pending_sub_regs)) - sr_start

                pending_ops.append(core_op)
                pending_op_ranges.append((op_start, op_cnt))
                pending_res_ranges.append((r_start, r_cnt))
                pending_reg_ranges.append((sr_start, sr_cnt))

            if len(pending_ops) > 0:
                var blk_op_start = UInt32(len(self.mod.block_ops))
                for pi in range(len(pending_ops)):
                    var op = pending_ops[pi]
                    op.dialect = op.kind.dialect()
                    var opr = pending_op_ranges[pi]
                    if opr[1] > UInt32(0):
                        op.operand_start = UInt32(len(self.mod.operands))
                        op.operand_count = opr[1]
                        var base = Int(opr[0])
                        for i in range(Int(opr[1])):
                            self.mod.operands.append(pending_operands[base + i])
                    var rr = pending_res_ranges[pi]
                    if rr[1] > UInt32(0):
                        op.result_start = UInt32(len(self.mod.result_values))
                        op.result_count = rr[1]
                        var base = Int(rr[0])
                        for i in range(Int(rr[1])):
                            self.mod.result_values.append(
                                pending_res_vids[base + i]
                            )
                    var srr = pending_reg_ranges[pi]
                    if srr[1] > UInt32(0):
                        op.region_start = UInt32(len(self.mod.op_regions))
                        op.region_count = srr[1]
                        var base = Int(srr[0])
                        for i in range(Int(srr[1])):
                            self.mod.op_regions.append(
                                pending_sub_regs[base + i]
                            )
                    var op_id = OpId(UInt32(len(self.mod.ops)))
                    self.mod.ops.append(op)
                    if srr[1] > UInt32(0):
                        var base = Int(srr[0])
                        for i in range(Int(srr[1])):
                            var sr = pending_sub_regs[base + i]
                            self.mod.regions[Int(sr.raw)].parent_op = op_id
                    self.mod.block_ops.append(op_id)
                    self.stats.ops += 1
                self.mod.blocks[Int(blk_id.raw)].op_start = blk_op_start
                self.mod.blocks[Int(blk_id.raw)].op_count = UInt32(
                    len(pending_ops)
                )

        while len(ssa_stack) > saved_ssa_len:
            _ = ssa_stack.pop()

    def _compute_trait_ancestors(mut self, bc: MLIRBytecodeFile) raises:
        """Pre-pass computing cycle-safe transitive ancestor sets for every trait."""
        self.trait_ancestors.clear()
        var direct_parents = Dict[String, List[String]]()
        var trait_fqs = List[String]()
        for i in range(len(self.nodes)):
            var d_id = self.nodes[i].decl_id
            if not d_id.is_valid():
                continue
            var d = self.mod.decls[Int(d_id.raw)]
            if d.kind != CoreDeclKind.TRAIT:
                continue
            var tfq = self.mod.resolve_str(d.qualified_name)
            if tfq.byte_length() == 0:
                continue
            var parents = List[String]()
            var seen_p = Set[String]()
            var ip_attr = self.nodes[i].props.get_attr("lit.trait.decl", "immediateParents")
            if ip_attr >= 0:
                var elems = self._get_array_attr_elems(bc, ip_attr)
                for ei in range(len(elems)):
                    var ts_idx = elems[ei]
                    self.decode_attr(bc, ts_idx)
                    var tsr = self.attrs[ts_idx].copy()
                    var parts = self._get_symbol_ref_parts(bc, Int(self._field_at(tsr, 0).ref_idx))
                    var pfq = self._join_parts(parts)
                    if pfq.byte_length() > 0 and pfq != tfq and pfq not in seen_p:
                        seen_p.add(pfq.copy())
                        parents.append(pfq^)
            var ct_attr = self.nodes[i].props.get_attr("lit.trait.decl", "canonicalTrait")
            if ct_attr >= 0:
                var ct_tidx = self._get_type_attr_target(bc, ct_attr)
                if ct_tidx >= 0 and ct_tidx < len(self.types):
                    self.decode_type(bc, ct_tidx)
                    var ct_rec = self.types[ct_tidx].copy()
                    if ct_rec.dialect_id == DIALECT_ID_LIT and ct_rec.tag == LitTypeTag.TRAIT_TYPE:
                        var syms_f = self._field_at(ct_rec, 0)
                        var st = Int(syms_f.list_span.start)
                        var cnt = Int(syms_f.list_span.count)
                        for si in range(cnt):
                            var ts_idx = Int(self.u32_pool[st + si])
                            self.decode_attr(bc, ts_idx)
                            var tsr = self.attrs[ts_idx].copy()
                            var parts = self._get_symbol_ref_parts(bc, Int(self._field_at(tsr, 0).ref_idx))
                            var pfq = self._join_parts(parts)
                            if pfq.byte_length() > 0 and pfq != tfq and pfq not in seen_p:
                                seen_p.add(pfq.copy())
                                parents.append(pfq^)
            if tfq not in direct_parents:
                trait_fqs.append(tfq)
            direct_parents[tfq] = parents^

        if self.has_ext_seed:
            for item in self.ext_seed.trait_ancestors.items():
                self.trait_ancestors[item.key] = item.value.copy()
                var dps = List[String](capacity=len(item.value))
                for anc_fq in item.value:
                    dps.append(anc_fq.copy())
                direct_parents[item.key] = dps^

        for ti in range(len(trait_fqs)):
            var tfq = trait_fqs[ti]
            var anc = Set[String]()
            var work = List[String]()
            if case .some(ref dps) = direct_parents.find(tfq):
                for pi in range(len(dps)):
                    work.append(dps[pi])
            while len(work) > 0:
                var cur = work.pop()
                if cur == tfq or cur in anc:
                    continue
                anc.add(cur.copy())
                if case .some(ref nexts) = direct_parents.find(cur):
                    for ni in range(len(nexts)):
                        var nx = nexts[ni]
                        if nx != tfq and nx not in anc:
                            work.append(nx)
            self.trait_ancestors[tfq] = anc^

    def _prune_supertraits(
        self,
        fqs: List[String],
        names: List[String],
        decls: List[DeclId],
    ) -> Tuple[List[String], List[DeclId]]:
        return prune_supertraits_with_ancestors(
            fqs, names, decls, self.trait_ancestors
        )

    def _append_generator_param_specs(
        mut self, bc: MLIRBytecodeFile, gen_tidx: Int
    ) raises -> Tuple[UInt32, UInt32]:
        """Extract `ParamSpec` records from a `KgenTypeTag.GENERATOR_TYPE` (e.g. parametric alias)."""
        var start = UInt32(len(self.mod.params))
        var count = UInt32(0)
        if gen_tidx < 0 or gen_tidx >= len(self.types):
            return (start, count)
        self.decode_type(bc, gen_tidx)
        var gr = self.types[gen_tidx].copy()
        if gr.dialect_id != DIALECT_ID_KGEN or gr.tag != KgenTypeTag.GENERATOR_TYPE:
            return (start, count)
        var in_f = self._field_at(gr, 0)
        var pf = self._field_at(gr, 2)
        var in_st = Int(in_f.list_span.start)
        var in_cnt = Int(in_f.list_span.count)
        if in_cnt == 0:
            return (start, count)
        var in_tidxs = List[Int](capacity=in_cnt)
        for i in range(in_cnt):
            in_tidxs.append(Int(self.u32_pool[in_st + i]))
        var pog_attrs = List[Int]()
        if pf.present and pf.ref_idx >= 0:
            pog_attrs = self._get_array_attr_elems(bc, Int(pf.ref_idx))
        var scope_names = List[String](capacity=in_cnt)
        for i in range(in_cnt):
            var pn = String("T", i)
            if i < len(pog_attrs):
                var pa_idx = pog_attrs[i]
                self.decode_attr(bc, pa_idx)
                var par = self.attrs[pa_idx].copy()
                if par.dialect_id == DIALECT_ID_KGEN and par.tag == KgenAttrTag.POG_METADATA_ATTR:
                    var raw_nm = self._get_string_attr(bc, Int(self._field_at(par, 0).ref_idx))
                    if raw_nm.byte_length() > 0:
                        pn = _demangle_param_name(raw_nm)
            scope_names.append(pn^)
        self.param_scopes.append(scope_names.copy())
        self.param_scope_is_fn.append(False)
        for i in range(in_cnt):
            var pname = scope_names[i]
            var raw_pt_idx = in_tidxs[i]
            var ptid = self._lower_type_to_id(bc, raw_pt_idx)
            var flags = PARAM_SPEC_NONE
            var def_expr = ParamExprId.INVALID
            if i < len(pog_attrs):
                var pa_idx = pog_attrs[i]
                self.decode_attr(bc, pa_idx)
                var par = self.attrs[pa_idx].copy()
                if par.dialect_id == DIALECT_ID_KGEN and par.tag == KgenAttrTag.POG_METADATA_ATTR:
                    var pk = Int(self._field_at(par, 1).int_val)
                    var vk = Int(self._field_at(par, 2).int_val)
                    var dvf = self._field_at(par, 3)
                    if pk == KgenPassingKind.INFERRED:
                        flags |= PARAM_SPEC_INFERRED
                    elif pk == KgenPassingKind.KW_ONLY:
                        flags |= PARAM_SPEC_KWONLY
                    elif pk == KgenPassingKind.POS_ONLY:
                        flags |= _PARAM_SPEC_POSONLY
                    elif pk == KgenPassingKind.IMPLICIT:
                        flags |= PARAM_SPEC_IMPLICIT
                    if vk != KgenVariadicKind.NONE:
                        flags |= PARAM_SPEC_VARIADIC
                    if dvf.present and dvf.ref_idx >= 0:
                        flags |= PARAM_SPEC_HAS_DEFAULT
                        def_expr = self._lower_param_attr_to_expr(bc, Int(dvf.ref_idx))
            var p_c_start = UInt32(len(self.mod.constraints))
            var p_c_count = UInt32(0)
            var tr_tidx = raw_pt_idx
            if tr_tidx >= 0 and tr_tidx < len(self.types):
                self.decode_type(bc, tr_tidx)
                var trr = self.types[tr_tidx].copy()
                if trr.dialect_id == DIALECT_ID_LIT and trr.tag == LitTypeTag.META_TYPE:
                    tr_tidx = Int(self._field_at(trr, 0).ref_idx)
                    if tr_tidx >= 0 and tr_tidx < len(self.types):
                        self.decode_type(bc, tr_tidx)
                        trr = self.types[tr_tidx].copy()
                if trr.dialect_id == DIALECT_ID_LIT and trr.tag == LitTypeTag.TRAIT_TYPE:
                    var syms_f = self._field_at(trr, 0)
                    var st_s = Int(syms_f.list_span.start)
                    var cnt_s = Int(syms_f.list_span.count)
                    var trait_fqs = List[String]()
                    var trait_names = List[String]()
                    var trait_decls = List[DeclId]()
                    var saw_closure_trait = False
                    for si_ in range(cnt_s):
                        var ts_idx = Int(self.u32_pool[st_s + si_])
                        self.decode_attr(bc, ts_idx)
                        var tsr = self.attrs[ts_idx].copy()
                        var sparts = self._get_symbol_ref_parts(bc, Int(self._field_at(tsr, 0).ref_idx))
                        var tfq = self._join_parts(sparts)
                        var tleaf = sparts[len(sparts) - 1] if len(sparts) > 0 else tfq
                        if _is_closure_trait_name(tleaf):
                            saw_closure_trait = True
                            continue
                        if tleaf.byte_length() == 0:
                            continue
                        var t_did = self._lookup_sym_decl(tfq)
                        trait_fqs.append(tfq^)
                        trait_names.append(tleaf^)
                        trait_decls.append(t_did)
                    var pruned = self._prune_supertraits(trait_fqs, trait_names, trait_decls)
                    var kept_names = pruned[0].copy()
                    var kept_decls = pruned[1].copy()
                    for ti_ in range(len(kept_names)):
                        var tty = self.mod.types.trait_type(
                            kept_decls[ti_], self.mod.intern_str(kept_names[ti_])
                        )
                        var cs = ConstraintSpec()
                        cs.kind = CONSTRAINT_CONFORMS
                        cs.trait_decl = kept_decls[ti_]
                        cs.rhs_type = tty
                        _ = self.mod.add_constraint(cs)
                        p_c_count += 1
                        self.stats.constraints += 1
                    if saw_closure_trait:
                        var cl_fmt = self._format_type_for_value(bc, tr_tidx)
                        if cl_fmt.byte_length() > 0 and cl_fmt.find("__mojo_closure") is None:
                            ptid = self.mod.types.type_param(DeclId.INVALID, self.mod.intern_str(cl_fmt))
                    elif len(kept_names) > 1:
                        var joined = String("")
                        for ti_ in range(len(kept_names)):
                            if ti_ > 0:
                                joined += " & "
                            joined += kept_names[ti_]
                        ptid = self.mod.types.trait_type(
                            DeclId.INVALID, self.mod.intern_str(joined)
                        )
                    elif len(kept_names) == 1:
                        ptid = self.mod.types.trait_type(
                            kept_decls[0], self.mod.intern_str(kept_names[0])
                        )
            var pt_kind = self.mod.types.get(ptid).kind
            if pt_kind == CoreTypeKind.META_TYPE or pt_kind == CoreTypeKind.TRAIT:
                flags |= PARAM_SPEC_TYPE_PARAM
            elif pt_kind == CoreTypeKind.ORIGIN or pt_kind == CoreTypeKind.ORIGIN_SET:
                flags |= PARAM_SPEC_ORIGIN_PARAM
            if (
                pname == "__error__"
                or pname == "__result__"
                or pname.startswith("##")
                or pname.find(".") is not None
            ):
                flags |= _PARAM_SPEC_SYNTHETIC
            var spec = ParamSpec(
                self.mod.intern_str(pname),
                ptid,
                def_expr,
                OriginRef.INVALID,
                flags,
                count,
                p_c_start,
                p_c_count,
            )
            _ = self.mod.add_param(spec)
            count += 1
            self.stats.params += 1
        _ = self.param_scopes.pop()
        _ = self.param_scope_is_fn.pop()
        return (start, count)

    def _populate_all_decls(mut self, bc: MLIRBytecodeFile,lower_bodies: Bool) raises:
        self._compute_trait_ancestors(bc)
        for i in range(len(self.nodes)):
            if (i & 255) == 0 and self.cancel.is_cancelled():
                raise Error("mojoc lowering cancelled")
            var d_id = self.nodes[i].decl_id
            if not d_id.is_valid():
                continue
            var d_kind = self.mod.decls[Int(d_id.raw)].kind

            # Keep param_scopes aligned with parent struct/trait/extension when lowering nested members
            var parent_scope_pushed = False
            var pd_id = self.mod.decls[Int(d_id.raw)].parent_decl
            if pd_id.is_valid():
                var pdecl = self.mod.decls[Int(pd_id.raw)]
                if (
                    pdecl.kind == CoreDeclKind.STRUCT
                    or pdecl.kind == CoreDeclKind.ENUM
                    or pdecl.kind == CoreDeclKind.UNION
                    or pdecl.kind == CoreDeclKind.TRAIT
                    or pdecl.kind == CoreDeclKind.EXTENSION
                ) and pdecl.param_count > 0:
                    var pnames = List[String](capacity=Int(pdecl.param_count))
                    for pi in range(Int(pdecl.param_count)):
                        pnames.append(self.mod.resolve_str(self.mod.params[Int(pdecl.param_start) + pi].name))
                    self.param_scopes.append(pnames^)
                    self.param_scope_is_fn.append(False)
                    parent_scope_pushed = True

            if d_kind == CoreDeclKind.STRUCT or d_kind == CoreDeclKind.ENUM or d_kind == CoreDeclKind.UNION:
                var params_attr = self.nodes[i].props.get_attr("lit.struct.decl", "params")
                var sig_attr = self.nodes[i].props.get_attr("lit.struct.decl", "signature")
                var ct_attr = self.nodes[i].props.get_attr("lit.struct.decl", "canonicalTrait")
                var p_range = self._append_param_specs(bc, params_attr, sig_attr)
                self.mod.decls[Int(d_id.raw)].param_start = p_range[0]
                self.mod.decls[Int(d_id.raw)].param_count = p_range[1]
                var w_range = self._append_sig_constraints(bc, sig_attr, d_id)
                self.mod.decls[Int(d_id.raw)].constraint_start = w_range[0]
                self.mod.decls[Int(d_id.raw)].constraint_count = w_range[1]
                var conf_range = self._append_trait_conformances_from_attr(bc, 
                    ct_attr, -1, d_id, CONF_IMPLEMENTS, self.nodes[i].children.copy()
                )
                self.mod.decls[Int(d_id.raw)].conformance_start = conf_range[0]
                self.mod.decls[Int(d_id.raw)].conformance_count = conf_range[1]

                # Push struct own param scope while lowering its fields
                var own_sp = False
                if p_range[1] > 0:
                    var own_pn = List[String](capacity=Int(p_range[1]))
                    for pi in range(Int(p_range[1])):
                        own_pn.append(self.mod.resolve_str(self.mod.params[Int(p_range[0]) + pi].name))
                    self.param_scopes.append(own_pn^)
                    self.param_scope_is_fn.append(False)
                    own_sp = True
                # Gather FieldSpecs from child lit.struct.field / lit.enum.case nodes
                var f_start = UInt32(len(self.mod.fields))
                var f_count = UInt32(0)
                var chs = self.nodes[i].children.copy()
                for ci in range(len(chs)):
                    var cn = chs[ci]
                    var c_did = self.nodes[cn].decl_id
                    if not c_did.is_valid():
                        continue
                    if self.mod.decls[Int(c_did.raw)].kind != CoreDeclKind.FIELD:
                        continue
                    var ft_idx = self.nodes[cn].props.get_attr("lit.struct.field", "type")
                    var ftid = (
                        self._lower_type_attr_to_id(bc, ft_idx)
                        if ft_idx >= 0
                        else self.mod.types.void_type()
                    )
                    self.mod.decls[Int(c_did.raw)].type_id = ftid
                    var fspec = FieldSpec(
                        self.mod.decls[Int(c_did.raw)].name,
                        ftid,
                        ParamExprId.INVALID,
                        OriginRef.INVALID,
                        f_count,
                        FIELD_SPEC_PUBLIC,
                    )
                    _ = self.mod.add_field(fspec)
                    f_count += 1
                self.mod.decls[Int(d_id.raw)].field_start = f_start
                self.mod.decls[Int(d_id.raw)].field_count = f_count
                if own_sp:
                    _ = self.param_scopes.pop()
                    _ = self.param_scope_is_fn.pop()

            elif d_kind == CoreDeclKind.TRAIT:
                var params_attr = self.nodes[i].props.get_attr("lit.trait.decl", "params")
                var sig_attr = self.nodes[i].props.get_attr("lit.trait.decl", "signature")
                var ct_attr = self.nodes[i].props.get_attr("lit.trait.decl", "canonicalTrait")
                var ip_attr = self.nodes[i].props.get_attr("lit.trait.decl", "immediateParents")
                var p_range = self._append_param_specs(bc, params_attr, sig_attr)
                self.mod.decls[Int(d_id.raw)].param_start = p_range[0]
                self.mod.decls[Int(d_id.raw)].param_count = p_range[1]
                var w_range = self._append_sig_constraints(bc, sig_attr, d_id)
                self.mod.decls[Int(d_id.raw)].constraint_start = w_range[0]
                self.mod.decls[Int(d_id.raw)].constraint_count = w_range[1]
                var conf_range = self._append_trait_conformances_from_attr(bc, 
                    ct_attr, ip_attr, d_id, CONF_PARENT_TRAIT, self.nodes[i].children.copy()
                )
                self.mod.decls[Int(d_id.raw)].conformance_start = conf_range[0]
                self.mod.decls[Int(d_id.raw)].conformance_count = conf_range[1]

            elif d_kind == CoreDeclKind.EXTENSION:
                var params_attr = self.nodes[i].props.get_attr("lit.extension.decl", "params")
                var sig_attr = self.nodes[i].props.get_attr("lit.extension.decl", "signature")
                var ct_attr = self.nodes[i].props.get_attr("lit.extension.decl", "canonicalTrait")
                var ip_attr = self.nodes[i].props.get_attr("lit.extension.decl", "immediateParents")
                var p_range = self._append_param_specs(bc, params_attr, sig_attr)
                self.mod.decls[Int(d_id.raw)].param_start = p_range[0]
                self.mod.decls[Int(d_id.raw)].param_count = p_range[1]
                var w_range = self._append_sig_constraints(bc, sig_attr, d_id)
                self.mod.decls[Int(d_id.raw)].constraint_start = w_range[0]
                self.mod.decls[Int(d_id.raw)].constraint_count = w_range[1]
                var conf_range = self._append_trait_conformances_from_attr(bc, 
                    ct_attr, ip_attr, d_id, CONF_EXTENSION, self.nodes[i].children.copy()
                )
                self.mod.decls[Int(d_id.raw)].conformance_start = conf_range[0]
                self.mod.decls[Int(d_id.raw)].conformance_count = conf_range[1]

            elif d_kind == CoreDeclKind.FN:
                self._lower_fn_signature(bc, i)
                if lower_bodies:
                    self._lower_fn_body(bc, i)

            elif d_kind == CoreDeclKind.ALIAS:
                var pd_idx = self.nodes[i].props.get_attr("lit.alias.decl", "paramDecl")
                var val_idx = self.nodes[i].props.get_attr("lit.alias.decl", "value")
                var pushed_alias_scope = False
                if pd_idx >= 0:
                    self.decode_attr(bc, pd_idx)
                    var pdr = self.attrs[pd_idx].copy()
                    var tf = self._field_at(pdr, 1)
                    var alias_tidx = Int(tf.ref_idx)
                    var atid = self._lower_type_to_id(bc, alias_tidx)
                    self.mod.decls[Int(d_id.raw)].type_id = atid
                    if alias_tidx >= 0 and alias_tidx < len(self.types):
                        self.decode_type(bc, alias_tidx)
                        var atr = self.types[alias_tidx].copy()
                        if atr.dialect_id == DIALECT_ID_KGEN and atr.tag == KgenTypeTag.GENERATOR_TYPE:
                            var ap_range = self._append_generator_param_specs(bc, alias_tidx)
                            self.mod.decls[Int(d_id.raw)].param_start = ap_range[0]
                            self.mod.decls[Int(d_id.raw)].param_count = ap_range[1]
                            var pf_a = self._field_at(atr, 2)
                            if pf_a.present and pf_a.ref_idx >= 0:
                                var ac_range = self._append_pog_list_constraints(
                                    bc, Int(pf_a.ref_idx), d_id
                                )
                                self.mod.decls[Int(d_id.raw)].constraint_start = ac_range[0]
                                self.mod.decls[Int(d_id.raw)].constraint_count = ac_range[1]
                            if ap_range[1] > 0:
                                var a_pnames = List[String](capacity=Int(ap_range[1]))
                                for api in range(Int(ap_range[1])):
                                    a_pnames.append(
                                        self.mod.resolve_str(
                                            self.mod.params[Int(ap_range[0]) + api].name
                                        )
                                    )
                                self.param_scopes.append(a_pnames^)
                                self.param_scope_is_fn.append(False)
                                pushed_alias_scope = True
                if val_idx >= 0:
                    self.decode_attr(bc, val_idx)
                    var vr = self.attrs[val_idx].copy()
                    var vexpr = ParamExprId.INVALID
                    if vr.dialect_id == DIALECT_ID_KGEN and vr.tag == KgenAttrTag.WRAPPED_TYPE_PARAM_ATTR:
                        var tf = self._field_at(vr, 0)
                        var fmt = self._format_type_for_value(bc, Int(tf.ref_idx))
                        if fmt.byte_length() > 0:
                            vexpr = self.mod.param_exprs.string_const(self.mod.intern_str(fmt))
                        var cur_t = self.mod.decls[Int(d_id.raw)].type_id
                        if self.mod.types.format_type(cur_t, self.mod.strings).find("__mojo_closure") is not None:
                            self.mod.decls[Int(d_id.raw)].type_id = TypeId.INVALID
                    else:
                        vexpr = self._lower_param_attr_to_expr(bc, val_idx)
                    self.mod.decls[Int(d_id.raw)].value_expr = vexpr
                if pushed_alias_scope:
                    _ = self.param_scopes.pop()
                    _ = self.param_scope_is_fn.pop()

            elif d_kind == CoreDeclKind.GLOBAL:
                var pd_idx = self.nodes[i].props.get_attr("lit.var.decl", "paramDecl")
                if pd_idx >= 0:
                    self.decode_attr(bc, pd_idx)
                    var pdr = self.attrs[pd_idx].copy()
                    var tf = self._field_at(pdr, 1)
                    var vtid = self._lower_type_to_id(bc, Int(tf.ref_idx))
                    self.mod.decls[Int(d_id.raw)].type_id = vtid

            if parent_scope_pushed:
                _ = self.param_scopes.pop()
                _ = self.param_scope_is_fn.pop()

        # Resolve concrete enum/struct alias values against non-deprecated sibling aliases
        # (e.g. `Ordering.ACQUIRE` -> `"Ordering.acquire"` instead of raw int constant).
        var sibling_val_map = Dict[String, String]()
        for i in range(len(self.nodes)):
            var d_id = self.nodes[i].decl_id
            if not d_id.is_valid():
                continue
            var d = self.mod.decls[Int(d_id.raw)]
            if d.kind != CoreDeclKind.ALIAS or not d.parent_decl.is_valid():
                continue
            if (d.flags & _DECL_FLAG_DEPRECATED) != 0:
                continue
            if not d.value_expr.is_valid():
                continue
            var pdecl = self.mod.decls[Int(d.parent_decl.raw)]
            if pdecl.kind != CoreDeclKind.STRUCT and pdecl.kind != CoreDeclKind.ENUM:
                continue
            var vn = self.mod.param_exprs.get(d.value_expr)
            if vn.op == ParamOpKind.INT_CONST:
                var k = String(d.parent_decl.raw, ":", vn.as_int())
                if k not in sibling_val_map:
                    sibling_val_map[k] = String(
                        self.mod.resolve_str(pdecl.name), ".", self.mod.resolve_str(d.name)
                    )
        for i in range(len(self.nodes)):
            var d_id = self.nodes[i].decl_id
            if not d_id.is_valid():
                continue
            var d = self.mod.decls[Int(d_id.raw)]
            if d.kind != CoreDeclKind.ALIAS or not d.parent_decl.is_valid():
                continue
            if (d.flags & _DECL_FLAG_DEPRECATED) == 0:
                continue
            if not d.value_expr.is_valid():
                continue
            var vn = self.mod.param_exprs.get(d.value_expr)
            if vn.op == ParamOpKind.INT_CONST:
                var k = String(d.parent_decl.raw, ":", vn.as_int())
                if case .some(ref_name) = sibling_val_map.find(k):
                    self.mod.decls[Int(d_id.raw)].value_expr = self.mod.param_exprs.string_const(
                        self.mod.intern_str(ref_name)
                    )

        # Count overloaded function groups
        var ov_groups = 0
        for entry in self.fn_group_counts.items():
            if entry.value > 1:
                ov_groups += 1
        self.stats.overloaded_fn_groups = ov_groups

    def run(mut self, bc: MLIRBytecodeFile,lower_bodies: Bool) raises:
        var root_ir = bc.root_ir_cursor()
        var root_blk = MLIRBytecodeFile.read_block_header(root_ir)
        for _ in range(root_blk.num_ops):
            var op_hdr = bc.read_op_header(root_ir)
            var reg_start = op_hdr.region_payload_start
            var reg_len = op_hdr.region_payload_len
            bc.skip_op_regions(root_ir, op_hdr)
            self._visit_decl_op(bc, 
                op_hdr,
                reg_start,
                reg_len,
                -1,
                ModuleId.INVALID,
                DeclId.INVALID,
                String(""),
                CoreDeclKind.PACKAGE,
            )
        self._populate_all_decls(bc, lower_bodies)


def lower_mlir_bytecode_to_core_ir(
    var bc: MLIRBytecodeFile,
    source_name: String = "",
    lower_bodies: Bool = True,
    cancel: CancelToken = CancelToken.none(),
    external_seed: Optional[ExternalSymbolSeed] = None,
) raises -> Tuple[CoreModule, MojocLowerStats]:
    """Lower an indexed `MLIRBytecodeFile` into a unified `CoreModule`."""
    _ = source_name
    var lowerer = _MojocLowerer(bc, cancel, external_seed)
    lowerer.run(bc, lower_bodies)
    return (lowerer.mod.copy(), lowerer.stats.copy())


def lower_mojoc_to_core_ir_with_stats(
    mpkg_path: String,
    lower_bodies: Bool = True,
    cancel: CancelToken = CancelToken.none(),
    external_seed: Optional[ExternalSymbolSeed] = None,
) raises -> Tuple[CoreModule, MojocLowerStats]:
    """Load, decompress, decode, and lower a `.mojoc` archive into `CoreModule` + stats."""
    var loaded = load_mpkg_mlir_buffer(
        mpkg_path, ignore_incompatible_errors=True, cancel=cancel
    )
    var hdr = loaded[0].copy()
    var mlir_bytes = loaded[1].copy()
    var bc = MLIRBytecodeFile(
        mlir_bytes^,
        mpkg_path.copy(),
        hdr.uncompressed_size,
        cancel,
    )
    return lower_mlir_bytecode_to_core_ir(
        bc^, mpkg_path, lower_bodies, cancel, external_seed
    )


def lower_mojoc_to_core_ir(
    mpkg_path: String,
    lower_bodies: Bool = True,
    cancel: CancelToken = CancelToken.none(),
    external_seed: Optional[ExternalSymbolSeed] = None,
) raises -> CoreModule:
    """Load, decompress, decode, and lower a `.mojoc` archive into a unified `CoreModule`."""
    var res = lower_mojoc_to_core_ir_with_stats(
        mpkg_path, lower_bodies, cancel, external_seed
    )
    return res[0].copy()
