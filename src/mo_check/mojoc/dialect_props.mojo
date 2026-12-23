"""MLIR 24 dialect constants, decoder cache, ODS Properties schemas, and opcode/convention maps."""

from std.collections import Dict, ImmSpan, List, Optional
from mo_check.ir.decls import TypeConvention
from mo_check.ir.ids import (
    DeclId,
    ModuleId,
    OriginId,
    ParamExprId,
    SliceSpan,
    TypeId,
)
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import ParamOpCode
from mo_check.ir.types import ArgConvention, PassingKind
from .mlir_bytecode import ByteSpanCursor, MLIRBytecodeFile
from .mpkg import MojoVersion


comptime MOJOC_CHECKSUM_2026_11: StaticString = (
    "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
)
comptime MOJOC_CHECKSUM_2026_12_10_ACTIVE: StaticString = (
    "666900d7ba9421ac3046e4f31a43e1a934548622c94dc19b6d6e7ca3caf0d7ad"
)
comptime MOJOC_CHECKSUM_2026_12_10_SYNTH: StaticString = (
    "295ba5ef3b3d1b78c1e31fbc1c5c235351930997f54bec81ca29e4dbb5f6f88f"
)
comptime MOJOC_CHECKSUM_1_3_0_RELEASE: StaticString = (
    "2ef41474f5cd2051bb61ffdfd1c318f8b7b09938b4a1870a28352629b890ce9d"
)


enum MojocSchemaProfile(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Deterministic `.mojoc` dialect & ODS property schema profile."""

    case v2026_11
    case v2026_12_10


def _infer_profile_from_lit_dialect(
    bc: MLIRBytecodeFile, dialect_codes: List[UInt8]
) -> MojocSchemaProfile:
    """Fallback profile resolution for synthetic/in-memory buffers without MPKG headers.

    Checks `SEC_DIALECT_VERSIONS` for the `lit` dialect first, then falls back
    to deterministic `DIALECT_LIT` attribute tag discriminators.
    """
    for d_i in range(len(dialect_codes)):
        if dialect_codes[d_i] == DIALECT_LIT:
            if case .some(vbytes) = bc.dialect_version_bytes.find(d_i):
                if len(vbytes) > 0:
                    try:
                        var vc = ByteSpanCursor(ImmSpan(vbytes))
                        var ver = vc.read_varint()
                        return (
                            MojocSchemaProfile.v2026_11 if ver
                            <= 1 else MojocSchemaProfile.v2026_12_10
                        )
                    except:
                        pass
            break

    if bc.is_evicted():
        return MojocSchemaProfile.v2026_12_10

    for i in range(bc.num_attrs()):
        var meta = bc.attr_meta[i]
        if not meta.has_custom_encoding:
            continue
        var d_idx = Int(meta.dialect_idx)
        if d_idx >= len(dialect_codes) or dialect_codes[d_idx] != DIALECT_LIT:
            continue
        try:
            var c = bc.attr_cursor(i)
            var tag = UInt16(c.read_varint())
            if tag == 2:
                # Legacy tag 2 = EllipsisAttr (0B); v2026_12_10 tag 2 = OriginAccessSetAttr (>=2B).
                return (
                    MojocSchemaProfile.v2026_12_10 if c.remaining()
                    > 0 else MojocSchemaProfile.v2026_11
                )
            elif tag == 3:
                # v2026_12_10 tag 3 = EllipsisAttr (0B); legacy tag 3 = FnMetaOriginDataAttr (>=4B).
                return (
                    MojocSchemaProfile.v2026_12_10 if c.remaining()
                    == 0 else MojocSchemaProfile.v2026_11
                )
            elif tag == 30 or tag == 31:
                # Tags 30/31 only exist in the v2026_12_10 schema.
                return MojocSchemaProfile.v2026_12_10
            elif tag == 4:
                # Legacy tag 4 = DocStringAttr (2 varints); v2026_12_10 tag 4 = FnOriginMetadataAttr (5 fields).
                _ = c.read_varint()
                _ = c.read_varint_with_flag()
                if c.remaining() == 0:
                    return MojocSchemaProfile.v2026_11
            elif tag == 17 or tag == 29:
                # v2026_12_10 tag 17 (UnresolvedAliasValueAttr) / tag 29 (ImplicitConversionKindAttr)
                # are single-varint; legacy tag 17 (LITStructAttr) / tag 29 (ImportPathAttr) have >=2 varints.
                _ = c.read_varint()
                if c.remaining() > 0:
                    return MojocSchemaProfile.v2026_11
        except:
            continue
    return MojocSchemaProfile.v2026_12_10


def resolve_mojoc_schema_profile(
    mojo_version: MojoVersion,
    mlir_checksum: String,
    bc: MLIRBytecodeFile,
    dialect_codes: List[UInt8],
) -> MojocSchemaProfile:
    """Resolve `MojocSchemaProfile` deterministically from `(mojo_version, mlir_checksum)`.

    Falls back to `SEC_DIALECT_VERSIONS` / `DIALECT_LIT` attr discriminators
    for synthetic/in-memory buffers without MPKG headers.
    """
    if mlir_checksum == MOJOC_CHECKSUM_2026_11:
        return MojocSchemaProfile.v2026_11
    if (
        mlir_checksum == MOJOC_CHECKSUM_2026_12_10_ACTIVE
        or mlir_checksum == MOJOC_CHECKSUM_2026_12_10_SYNTH
        or mlir_checksum == MOJOC_CHECKSUM_1_3_0_RELEASE
    ):
        return MojocSchemaProfile.v2026_12_10

    var is_ambiguous_dev0 = (
        mojo_version.major == 1
        and mojo_version.minor == 3
        and mojo_version.patch == 0
        and mojo_version.label == ".dev0"
    )
    if mojo_version.is_non_zero() and not is_ambiguous_dev0:
        var v2_cutoff = MojoVersion(1, 3, 0, ".dev2026120000")
        if mojo_version < v2_cutoff:
            return MojocSchemaProfile.v2026_11
        return MojocSchemaProfile.v2026_12_10

    return _infer_profile_from_lit_dialect(bc, dialect_codes)


comptime DIALECT_ASM: UInt8 = 0
comptime DIALECT_BUILTIN: UInt8 = 1
comptime DIALECT_LIT: UInt8 = 2
comptime DIALECT_KGEN: UInt8 = 3
comptime DIALECT_POP: UInt8 = 4
comptime DIALECT_CO: UInt8 = 5
comptime DIALECT_INTERP: UInt8 = 6
comptime DIALECT_M: UInt8 = 7
comptime DIALECT_DEBUGINFO: UInt8 = 8
comptime DIALECT_OTHER: UInt8 = 9


trait MojocSymbolResolver:
    """Resolves MLIR SymbolRefAttr path components into DeclId / ModuleId."""

    def resolve_symbol_ref(mut self, parts: ImmSpan[UInt32, _]) -> DeclId:
        ...

    def resolve_module_ref(mut self, parts: ImmSpan[UInt32, _]) -> ModuleId:
        ...

    def resolve_param_decl_ref(mut self, name_sym: UInt32) -> DeclId:
        ...

    def resolve_trait_witness(
        mut self, trait_decl: DeclId, witness_sym: UInt32
    ) -> DeclId:
        ...

    def lookup_trait_signature_type(
        mut self, trait_decl: DeclId
    ) -> Optional[TypeId]:
        ...

    def is_unresolved_trait_decl(self, trait_decl: DeclId) -> Bool:
        ...


struct NoopSymbolResolver(MojocSymbolResolver):
    """Standalone symbol resolver for dialect-level unit tests."""

    def __init__(out self):
        pass

    def resolve_symbol_ref(mut self, parts: ImmSpan[UInt32, _]) -> DeclId:
        return DeclId.INVALID

    def resolve_module_ref(mut self, parts: ImmSpan[UInt32, _]) -> ModuleId:
        return ModuleId.INVALID

    def resolve_param_decl_ref(mut self, name_sym: UInt32) -> DeclId:
        return DeclId.INVALID

    def resolve_trait_witness(
        mut self, trait_decl: DeclId, witness_sym: UInt32
    ) -> DeclId:
        return DeclId.INVALID

    def lookup_trait_signature_type(
        mut self, trait_decl: DeclId
    ) -> Optional[TypeId]:
        return None

    def is_unresolved_trait_decl(self, trait_decl: DeclId) -> Bool:
        return False


def _dialect_code(name: String) -> UInt8:
    if name == "builtin":
        return DIALECT_BUILTIN
    if name == "lit":
        return DIALECT_LIT
    if name == "kgen":
        return DIALECT_KGEN
    if name == "pop":
        return DIALECT_POP
    if name == "co":
        return DIALECT_CO
    if name == "interp":
        return DIALECT_INTERP
    if name == "M":
        return DIALECT_M
    if name == "debuginfo":
        return DIALECT_DEBUGINFO
    return DIALECT_OTHER


@fieldwise_init
struct DecodedAttrRecord(Copyable, Movable):
    var state: UInt8  # 0=undecoded, 1=decoding, 2=decoded
    var dialect_code: UInt8
    var tag: UInt16
    var str_sym: UInt32
    var type_idx: Int32
    var attr_idx0: Int32
    var attr_idx1: Int32
    var attr_idx2: Int32
    var attr_idx3: Int32
    var int_val0: Int64
    var int_val1: Int64
    var flags: UInt32
    var child_attrs: SliceSpan
    var child_types: SliceSpan
    var pair_span: SliceSpan
    var word_span: SliceSpan
    var extra_u32: SliceSpan

    @staticmethod
    def empty() -> Self:
        return Self(
            0,
            DIALECT_OTHER,
            0,
            0,
            -1,
            -1,
            -1,
            -1,
            -1,
            0,
            0,
            0,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
        )


@fieldwise_init
struct DecodedTypeRecord(Copyable, Movable):
    var state: UInt8  # 0=undecoded, 1=decoding, 2=decoded
    var dialect_code: UInt8
    var tag: UInt16
    var str_sym: UInt32
    var type_idx0: Int32
    var attr_idx0: Int32
    var attr_idx1: Int32
    var attr_idx2: Int32
    var int_val0: Int64
    var int_val1: Int64
    var flags: UInt32
    var child_types: SliceSpan
    var child_attrs: SliceSpan
    var extra_u32: SliceSpan

    @staticmethod
    def empty() -> Self:
        return Self(
            0,
            DIALECT_OTHER,
            0,
            0,
            -1,
            -1,
            -1,
            -1,
            0,
            0,
            0,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
            SliceSpan.EMPTY,
        )


def _read_u32_list(
    mut c: ByteSpanCursor[_], mut pool: List[UInt32]
) raises -> SliceSpan:
    var count = Int(c.read_varint())
    if count == 0:
        return SliceSpan.EMPTY
    var start = UInt32(len(pool))
    for _ in range(count):
        pool.append(UInt32(c.read_varint()))
    return SliceSpan(start, UInt32(count))


def _read_pair_list(
    mut c: ByteSpanCursor[_], mut pool: List[UInt32]
) raises -> SliceSpan:
    var count = Int(c.read_varint())
    if count == 0:
        return SliceSpan.EMPTY
    var start = UInt32(len(pool))
    for _ in range(count):
        pool.append(UInt32(c.read_varint()))
        pool.append(UInt32(c.read_varint()))
    return SliceSpan(start, UInt32(count * 2))


def _read_signed_shape(
    mut c: ByteSpanCursor[_], mut u64_pool: List[UInt64]
) raises -> SliceSpan:
    var rank = Int(c.read_varint())
    if rank == 0:
        return SliceSpan.EMPTY
    var start = UInt32(len(u64_pool))
    for _ in range(rank):
        u64_pool.append(UInt64(c.read_signed_varint()))
    return SliceSpan(start, UInt32(rank))


def _push_u32_slice(elems: List[UInt32], mut pool: List[UInt32]) -> SliceSpan:
    if len(elems) == 0:
        return SliceSpan.EMPTY
    var start = UInt32(len(pool))
    for i in range(len(elems)):
        pool.append(elems[i])
    return SliceSpan(start, UInt32(len(elems)))


def _push_u64_slice(elems: List[UInt64], mut pool: List[UInt64]) -> SliceSpan:
    if len(elems) == 0:
        return SliceSpan.EMPTY
    var start = UInt32(len(pool))
    for i in range(len(elems)):
        pool.append(elems[i])
    return SliceSpan(start, UInt32(len(elems)))


def _read_asm_string(
    mut c: ByteSpanCursor[_], mut interner: StringInterner
) raises -> UInt32:
    var start = c.pos
    var end = c.end
    if end > start and c.data[end - 1] == 0:
        end -= 1
    var s = String(from_utf8=c.data[start:end])
    c.pos = c.end
    return interner.intern(s)


struct DialectDecoderCache(Movable):
    """Memoized binary decoder for all MLIR24 attributes, types, and ODS properties.
    """

    var attrs: List[DecodedAttrRecord]
    var types: List[DecodedTypeRecord]
    var u32_pool: List[UInt32]
    var u64_pool: List[UInt64]
    var dialect_codes: List[UInt8]
    var lowered_types: Dict[Int, TypeId]
    var lowered_exprs: Dict[Int, ParamExprId]
    var lowered_origins: Dict[Int, OriginId]
    var schema_profile: MojocSchemaProfile

    def __init__(
        out self,
        bc: MLIRBytecodeFile,
        mojo_version: MojoVersion = MojoVersion.zero(),
        mlir_checksum: String = "",
    ):
        var na = bc.num_attrs()
        var nt = bc.num_types()
        self.attrs = List[DecodedAttrRecord](capacity=na)
        for _ in range(na):
            self.attrs.append(DecodedAttrRecord.empty())
        self.types = List[DecodedTypeRecord](capacity=nt)
        for _ in range(nt):
            self.types.append(DecodedTypeRecord.empty())
        self.u32_pool = List[UInt32]()
        self.u64_pool = List[UInt64]()
        self.dialect_codes = List[UInt8](capacity=len(bc.dialects))
        for i in range(len(bc.dialects)):
            self.dialect_codes.append(_dialect_code(bc.dialects[i]))
        self.lowered_types = Dict[Int, TypeId]()
        self.lowered_exprs = Dict[Int, ParamExprId]()
        self.lowered_origins = Dict[Int, OriginId]()
        self.schema_profile = resolve_mojoc_schema_profile(
            mojo_version, mlir_checksum, bc, self.dialect_codes
        )

    def get_string_attr_sym(
        mut self,
        bc: MLIRBytecodeFile,
        attr_idx: Int,
        mut interner: StringInterner,
    ) raises -> UInt32:
        self.decode_attr(bc, attr_idx, interner)
        ref rec = self.attrs[attr_idx]
        if rec.dialect_code == DIALECT_BUILTIN and (
            rec.tag == 2 or rec.tag == 3
        ):
            return rec.str_sym
        if rec.dialect_code == DIALECT_BUILTIN and rec.tag == 4:
            return self.get_string_attr_sym(bc, Int(rec.attr_idx0), interner)
        if rec.dialect_code == DIALECT_ASM:
            return rec.str_sym
        raise Error(
            t"expected StringAttr at attr_idx {attr_idx}, got"
            t" dialect={rec.dialect_code} tag={rec.tag}"
        )

    def get_symbol_ref_parts(
        mut self,
        bc: MLIRBytecodeFile,
        attr_idx: Int,
        mut interner: StringInterner,
    ) raises -> List[UInt32]:
        self.decode_attr(bc, attr_idx, interner)
        var d_code = self.attrs[attr_idx].dialect_code
        var tag = self.attrs[attr_idx].tag
        var attr0 = Int(self.attrs[attr_idx].attr_idx0)
        var nested_span = self.attrs[attr_idx].child_attrs
        var out = List[UInt32]()
        if d_code == DIALECT_BUILTIN and tag == 4:
            out.append(self.get_string_attr_sym(bc, attr0, interner))
            return out^
        if d_code == DIALECT_BUILTIN and tag == 5:
            out.append(self.get_string_attr_sym(bc, attr0, interner))
            for i in range(Int(nested_span.count)):
                var sub_idx = Int(self.u32_pool[Int(nested_span.start) + i])
                out.append(self.get_string_attr_sym(bc, sub_idx, interner))
            return out^
        if d_code == DIALECT_LIT and tag == 1:
            return self.get_symbol_ref_parts(bc, attr0, interner)
        raise Error(
            t"expected SymbolRefAttr at attr_idx {attr_idx}, got"
            t" dialect={d_code} tag={tag}"
        )

    def get_bool_attr(
        mut self,
        bc: MLIRBytecodeFile,
        attr_idx: Int,
        mut interner: StringInterner,
    ) raises -> Bool:
        self.decode_attr(bc, attr_idx, interner)
        ref rec = self.attrs[attr_idx]
        if rec.dialect_code == DIALECT_BUILTIN and rec.tag == 7:
            return True
        if rec.dialect_code == DIALECT_BUILTIN and rec.tag == 8:
            return rec.int_val0 != 0
        raise Error(
            t"expected BoolAttr/UnitAttr at attr_idx {attr_idx}, got"
            t" dialect={rec.dialect_code} tag={rec.tag}"
        )

    def get_any_attr_key(
        mut self,
        bc: MLIRBytecodeFile,
        attr_idx: Int,
        mut interner: StringInterner,
        depth: Int = 0,
    ) raises -> UInt32:
        if attr_idx < 0 or depth > 8:
            return StringInterner.SYM_EMPTY
        self.decode_attr(bc, attr_idx, interner)
        var d_code = self.attrs[attr_idx].dialect_code
        var tag = self.attrs[attr_idx].tag
        var str_sym = self.attrs[attr_idx].str_sym
        var tidx = Int(self.attrs[attr_idx].type_idx)
        var a0 = Int(self.attrs[attr_idx].attr_idx0)
        var iv0 = self.attrs[attr_idx].int_val0
        var cspan = self.attrs[attr_idx].child_attrs
        if d_code == DIALECT_BUILTIN and (tag == 2 or tag == 3):
            return str_sym
        if d_code == DIALECT_ASM:
            return str_sym
        if d_code == DIALECT_BUILTIN and tag == 8:
            return interner.intern(String(t"i:{iv0}"))
        if d_code == DIALECT_BUILTIN and tag == 6 and tidx >= 0:
            self.decode_type(bc, tidx, interner)
            var td = self.types[tidx].dialect_code
            var tt = self.types[tidx].tag
            var ta0 = Int(self.types[tidx].attr_idx0)
            if td == DIALECT_LIT and tt == 4 and ta0 >= 0:
                var parts = self.get_symbol_ref_parts(bc, ta0, interner)
                var acc = String("st:")
                for i in range(len(parts)):
                    if i > 0:
                        acc += "::"
                    acc += interner.resolve(parts[i])
                return interner.intern(acc)
            return interner.intern(String(t"t:{td}:{tt}:{tidx}"))
        if d_code == DIALECT_BUILTIN and (tag == 4 or tag == 5):
            var parts = self.get_symbol_ref_parts(bc, attr_idx, interner)
            var acc = String("sym:")
            for i in range(len(parts)):
                if i > 0:
                    acc += "::"
                acc += interner.resolve(parts[i])
            return interner.intern(acc)
        if d_code == DIALECT_BUILTIN and tag == 0:
            var acc = String("[")
            for i in range(Int(cspan.count)):
                if i > 0:
                    acc += ","
                var sub = Int(self.u32_pool[Int(cspan.start) + i])
                acc += interner.resolve(
                    self.get_any_attr_key(bc, sub, interner, depth + 1)
                )
            acc += "]"
            return interner.intern(acc)
        if a0 >= 0 and d_code == DIALECT_LIT and tag == 1:
            return self.get_any_attr_key(bc, a0, interner, depth + 1)
        return interner.intern(String(t"attr:{d_code}:{tag}:{attr_idx}"))

    def _type_bit_width(
        mut self,
        bc: MLIRBytecodeFile,
        type_idx: Int,
        mut interner: StringInterner,
    ) raises -> UInt32:
        self.decode_type(bc, type_idx, interner)
        ref trec = self.types[type_idx]
        if trec.dialect_code == DIALECT_BUILTIN:
            if trec.tag == 0:
                return UInt32(trec.int_val0)
            if trec.tag == 1:
                return 64
            if trec.tag == 3 or trec.tag == 4:
                return 16
            if trec.tag == 5:
                return 32
            if trec.tag == 6:
                return 64
            if trec.tag == 7:
                return 80
            if trec.tag == 8:
                return 128
            if trec.tag >= 21 and trec.tag <= 32:
                return 8
        if trec.dialect_code == DIALECT_KGEN and trec.tag == 4:
            return 8
        raise Error(
            t"unsupported IntegerAttr/FloatAttr type at type_idx"
            t" {type_idx} (dialect={trec.dialect_code}, tag={trec.tag})"
        )

    def decode_all(
        mut self, bc: MLIRBytecodeFile, mut interner: StringInterner
    ) raises:
        for i in range(bc.num_types()):
            self.decode_type(bc, i, interner)
        for i in range(bc.num_attrs()):
            self.decode_attr(bc, i, interner)

    def decode_type(
        mut self,
        bc: MLIRBytecodeFile,
        type_idx: Int,
        mut interner: StringInterner,
    ) raises:
        if type_idx < 0 or type_idx >= len(self.types):
            raise Error(t"type_idx {type_idx} out of bounds")
        if self.types[type_idx].state == 2:
            return
        if self.types[type_idx].state == 1:
            raise Error(t"cyclic MLIR type reference at type_idx {type_idx}")
        self.types[type_idx].state = 1

        var meta = bc.type_meta[type_idx]
        var c = bc.type_cursor(type_idx)
        var rec = DecodedTypeRecord.empty()
        rec.state = 2

        if not meta.has_custom_encoding:
            rec.dialect_code = DIALECT_ASM
            rec.tag = 0xFFFF
            rec.str_sym = _read_asm_string(c, interner)
            self.types[type_idx] = rec^
            return

        var d_code = (
            self.dialect_codes[Int(meta.dialect_idx)] if Int(meta.dialect_idx)
            < len(self.dialect_codes) else DIALECT_OTHER
        )
        var tag = UInt16(c.read_varint())
        rec.dialect_code = d_code
        rec.tag = tag

        if d_code == DIALECT_BUILTIN:
            self._decode_builtin_type(bc, c, tag, rec)
        elif d_code == DIALECT_LIT:
            self._decode_lit_type(c, tag, rec)
        elif d_code == DIALECT_KGEN:
            self._decode_kgen_type(c, tag, rec)
        elif d_code == DIALECT_POP:
            self._decode_pop_type(c, tag, rec)
        elif d_code == DIALECT_CO:
            if tag != 0:
                raise Error(t"unknown co type tag {tag}")
        elif d_code == DIALECT_M:
            if tag == 0:
                rec.int_val0 = c.read_signed_varint()
                rec.type_idx0 = Int32(c.read_varint())
            elif tag == 1:
                rec.int_val0 = Int64(c.read_varint())
                rec.int_val1 = Int64(c.read_varint())
            else:
                raise Error(t"unknown M type tag {tag}")
        elif d_code == DIALECT_DEBUGINFO:
            self._decode_debuginfo_type(c, tag, rec)
        else:
            raise Error(
                t"unsupported custom-encoded dialect type"
                t" (dialect={meta.dialect_idx}, tag={tag})"
            )

        if c.remaining() != 0:
            raise Error(
                t"MLIR type decode mismatch at type_idx"
                t" {type_idx} (dialect={d_code}, tag={tag}):"
                t" {c.remaining()} unread bytes"
            )
        self.types[type_idx] = rec^

    def _decode_builtin_type(
        mut self,
        bc: MLIRBytecodeFile,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedTypeRecord,
    ) raises:
        if tag == 0:
            var ws = c.read_varint()
            rec.int_val0 = Int64(ws >> 2)
            rec.int_val1 = Int64(ws & 3)
        elif (
            tag == 1
            or (tag >= 3 and tag <= 8)
            or tag == 12
            or (tag >= 21 and tag <= 35)
        ):
            pass
        elif tag == 2:
            rec.child_types = _read_u32_list(c, self.u32_pool)
            rec.extra_u32 = _read_u32_list(c, self.u32_pool)
        elif tag == 9 or tag == 16 or tag == 18:
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 10:
            rec.extra_u32 = _read_signed_shape(c, self.u64_pool)
            rec.type_idx0 = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 11:
            rec.attr_idx1 = Int32(c.read_varint())
            rec.extra_u32 = _read_signed_shape(c, self.u64_pool)
            rec.type_idx0 = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 13 or tag == 19:
            rec.extra_u32 = _read_signed_shape(c, self.u64_pool)
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 14:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.extra_u32 = _read_signed_shape(c, self.u64_pool)
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 15:
            rec.child_types = _read_u32_list(c, self.u32_pool)
        elif tag == 17:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 20:
            rec.extra_u32 = _read_signed_shape(c, self.u64_pool)
            rec.type_idx0 = Int32(c.read_varint())
            var n_scal = Int(c.read_varint())
            for _ in range(n_scal):
                _ = c.read_bool()
        else:
            raise Error(t"unknown builtin type tag {tag}")

    def _decode_lit_type(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedTypeRecord,
    ) raises:
        if (
            tag == 0
            or tag == 1
            or tag == 2
            or tag == 8
            or (tag >= 12 and tag <= 16)
        ):
            pass
        elif tag == 3:
            rec.child_types = _read_u32_list(c, self.u32_pool)
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 4:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 5:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.extra_u32 = _read_u32_list(c, self.u32_pool)
        elif tag == 6 or tag == 11:
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 7:
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 9:
            rec.type_idx0 = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 10:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.attr_idx2 = Int32(c.read_varint())
        else:
            raise Error(t"unknown lit type tag {tag}")

    def _decode_kgen_type(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedTypeRecord,
    ) raises:
        if (
            tag == 2
            or tag == 3
            or tag == 4
            or tag == 5
            or tag == 11
            or tag == 12
            or tag == 13
            or tag == 17
            or tag == 19
        ):
            pass
        elif (
            tag == 0
            or tag == 1
            or tag == 8
            or tag == 16
            or tag == 18
            or tag == 21
        ):
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 6:
            rec.child_types = _read_u32_list(c, self.u32_pool)
            rec.type_idx0 = Int32(c.read_varint())
            var opt_v: UInt64
            var present: Bool
            opt_v, present = c.read_varint_with_flag()
            if present:
                rec.attr_idx0 = Int32(opt_v)
        elif tag == 7:
            rec.type_idx0 = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 9:
            rec.type_idx0 = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            rec.flags = UInt32(1 if c.read_bool() else 0)
        elif tag == 10:
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 14:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.attr_idx2 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
        elif tag == 15:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.extra_u32 = _read_u32_list(c, self.u32_pool)
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            var fields = _read_u32_list(c, self.u32_pool)
            rec.int_val0 = Int64(fields.start)
            rec.int_val1 = Int64(fields.count)
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 20:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        else:
            raise Error(t"unknown kgen type tag {tag}")

    def _decode_pop_type(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedTypeRecord,
    ) raises:
        if tag == 0:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 1:
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 2 or tag == 3:
            pass
        else:
            raise Error(t"unknown pop type tag {tag}")

    def _decode_debuginfo_type(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedTypeRecord,
    ) raises:
        if tag == 0 or tag == 8:
            rec.type_idx0 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
        elif tag == 1:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
            rec.flags = UInt32(c.read_varint())
        elif tag == 2:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 3:
            rec.type_idx0 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
            var addr_v: UInt64
            var has_addr: Bool
            addr_v, has_addr = c.read_varint_with_flag()
            if has_addr:
                rec.flags = UInt32(addr_v) | 0x8000_0000
        elif tag == 4:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_types = _read_u32_list(c, self.u32_pool)
        elif tag == 5:
            rec.int_val0 = Int64(c.read_varint())
            rec.child_types = _read_u32_list(c, self.u32_pool)
            rec.extra_u32 = _read_u32_list(c, self.u32_pool)
        elif tag == 6:
            rec.type_idx0 = Int32(c.read_varint())
        elif tag == 7:
            rec.attr_idx0 = Int32(c.read_varint())
        else:
            raise Error(t"unknown debuginfo type tag {tag}")

    def decode_attr(
        mut self,
        bc: MLIRBytecodeFile,
        attr_idx: Int,
        mut interner: StringInterner,
    ) raises:
        if attr_idx < 0 or attr_idx >= len(self.attrs):
            raise Error(t"attr_idx {attr_idx} out of bounds")
        if self.attrs[attr_idx].state == 2:
            return
        if self.attrs[attr_idx].state == 1:
            raise Error(t"cyclic MLIR attr reference at attr_idx {attr_idx}")
        self.attrs[attr_idx].state = 1

        var meta = bc.attr_meta[attr_idx]
        var c = bc.attr_cursor(attr_idx)
        var rec = DecodedAttrRecord.empty()
        rec.state = 2

        if not meta.has_custom_encoding:
            rec.dialect_code = DIALECT_ASM
            rec.tag = 0xFFFF
            rec.str_sym = _read_asm_string(c, interner)
            self.attrs[attr_idx] = rec^
            return

        var d_code = (
            self.dialect_codes[Int(meta.dialect_idx)] if Int(meta.dialect_idx)
            < len(self.dialect_codes) else DIALECT_OTHER
        )
        var tag = UInt16(c.read_varint())
        rec.dialect_code = d_code
        rec.tag = tag

        if d_code == DIALECT_BUILTIN:
            self._decode_builtin_attr(bc, c, tag, rec, interner)
        elif d_code == DIALECT_LIT:
            self._decode_lit_attr(c, tag, rec)
        elif d_code == DIALECT_KGEN:
            self._decode_kgen_attr(c, tag, rec)
        elif d_code == DIALECT_POP:
            self._decode_pop_attr(c, tag, rec)
        elif d_code == DIALECT_INTERP:
            self._decode_interp_attr(c, tag, rec)
        elif d_code == DIALECT_M:
            self._decode_m_attr(bc, c, tag, rec, interner)
        elif d_code == DIALECT_DEBUGINFO:
            self._decode_debuginfo_attr(c, tag, rec)
        else:
            raise Error(
                t"unsupported custom-encoded dialect attr"
                t" (dialect={meta.dialect_idx}, tag={tag})"
            )

        if c.remaining() != 0:
            raise Error(
                t"MLIR attr decode mismatch at attr_idx"
                t" {attr_idx} (dialect={d_code}, tag={tag}):"
                t" {c.remaining()} unread bytes"
            )
        self.attrs[attr_idx] = rec^

    def _decode_builtin_attr(
        mut self,
        bc: MLIRBytecodeFile,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedAttrRecord,
        mut interner: StringInterner,
    ) raises:
        if tag == 0:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 1:
            rec.pair_span = _read_pair_list(c, self.u32_pool)
        elif tag == 2:
            var s_idx = Int(c.read_varint())
            if s_idx >= bc.num_strings():
                raise Error("builtin.StringAttr string index out of range")
            rec.str_sym = interner.intern(bc.get_string(s_idx))
        elif tag == 3:
            var s_idx = Int(c.read_varint())
            if s_idx >= bc.num_strings():
                raise Error(
                    "builtin.StringAttrWithType string index out of range"
                )
            rec.str_sym = interner.intern(bc.get_string(s_idx))
            rec.type_idx = Int32(c.read_varint())
        elif tag == 4:
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 5:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 6:
            rec.type_idx = Int32(c.read_varint())
        elif tag == 7 or tag == 15:
            pass
        elif tag == 8:
            var tidx = Int(c.read_varint())
            rec.type_idx = Int32(tidx)
            var bw = self._type_bit_width(bc, tidx, interner)
            rec.flags = bw
            var words = c.read_apint_words(bw)
            rec.word_span = _push_u64_slice(words, self.u64_pool)
            if len(words) > 0:
                var v = words[0]
                if bw > 0 and bw < 64:
                    var sign_bit = UInt64(1) << UInt64(bw - 1)
                    if (v & sign_bit) != 0:
                        v |= ~((UInt64(1) << UInt64(bw)) - 1)
                rec.int_val0 = Int64(v)
        elif tag == 9:
            var tidx = Int(c.read_varint())
            rec.type_idx = Int32(tidx)
            var bw = self._type_bit_width(bc, tidx, interner)
            rec.flags = bw
            var words = c.read_apfloat_words(bw)
            rec.word_span = _push_u64_slice(words, self.u64_pool)
            if len(words) > 0:
                rec.int_val0 = Int64(words[0])
        elif tag == 10 or tag == 14:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 11:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
        elif tag == 12:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 13:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 16:
            rec.type_idx = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
        elif tag == 17:
            rec.type_idx = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            var blob = c.read_blob()
            var words = List[UInt64](capacity=len(blob))
            for i in range(len(blob)):
                words.append(UInt64(blob[i]))
            rec.word_span = _push_u64_slice(words, self.u64_pool)
        elif tag == 18:
            rec.type_idx = Int32(c.read_varint())
            var blob = c.read_blob()
            rec.int_val0 = Int64(len(blob))
        elif tag == 19:
            rec.type_idx = Int32(c.read_varint())
            var is_splat = c.read_varint()
            rec.int_val0 = Int64(is_splat)
            while c.remaining() > 0:
                var s_idx = Int(c.read_varint())
                if s_idx < bc.num_strings():
                    self.u32_pool.append(interner.intern(bc.get_string(s_idx)))
        elif tag == 20:
            rec.type_idx = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 21:
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 22:
            rec.attr_idx0 = Int32(c.read_varint())
            while c.remaining() > 0:
                _ = c.read_varint()
        elif tag >= 23 and tag <= 25:
            while c.remaining() > 0:
                _ = c.read_u8()
        else:
            raise Error(t"unknown builtin attr tag {tag}")

    def _decode_lit_attr(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedAttrRecord,
    ) raises:
        var eff_tag = tag
        if self.schema_profile == MojocSchemaProfile.v2026_11:
            if tag == 3:
                # Legacy 20261121 FnMetaOriginDataAttr(numImplicitOriginDecls,
                #   captureOrigins, isNestedOriginsReadOnly, definesInteriorOrigins)
                # Normalize rec.tag to canonical v2 FnOriginMetadataAttr (tag 4).
                rec.tag = 4
                rec.int_val0 = Int64(c.read_varint())
                rec.attr_idx0 = Int32(c.read_varint())
                var ro_b = c.read_bool()
                var dio_b = c.read_bool()
                rec.int_val1 = Int64(1) if ro_b else Int64(0)
                var ro = UInt32(1) if ro_b else UInt32(0)
                var dio = UInt32(2) if dio_b else UInt32(0)
                rec.flags = ro | dio
                return
            elif tag >= 2 and tag <= 29:
                eff_tag = tag + 1
                rec.tag = eff_tag
            elif tag > 29:
                raise Error(t"unknown legacy lit attr tag {tag}")

        if eff_tag == 0:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif eff_tag == 1:
            rec.attr_idx0 = Int32(c.read_varint())
        elif eff_tag == 2:
            # OriginAccessSetAttr(root: TypedAttr, accesses: TypedAttrArray)
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif eff_tag == 3:
            # EllipsisAttr
            pass
        elif eff_tag == 4:
            # FnOriginMetadataAttr(numImplicitOriginDecls, captureOrigins,
            #   definesInteriorOrigins, nestedOriginAccess, accessSets)
            rec.int_val0 = Int64(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            var dio = UInt32(2) if c.read_bool() else UInt32(0)
            var noa = c.read_varint()
            rec.int_val1 = Int64(noa)
            var ro = UInt32(1) if noa != 0 else UInt32(0)
            var rn = UInt32(4) if noa == 2 else UInt32(0)
            rec.flags = ro | dio | rn
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif eff_tag == 5:
            # DocStringAttr
            rec.attr_idx0 = Int32(c.read_varint())
            var loc_v: UInt64
            var has_loc: Bool
            loc_v, has_loc = c.read_varint_with_flag()
            if has_loc:
                rec.attr_idx1 = Int32(loc_v)
        elif (
            eff_tag == 6
            or eff_tag == 10
            or eff_tag == 13
            or eff_tag == 14
            or eff_tag == 19
        ):
            if eff_tag == 14:
                # ImplicitOriginRefAttr(depth, index, type)
                rec.int_val0 = Int64(c.read_varint())
                rec.int_val1 = Int64(c.read_varint())
                rec.type_idx = Int32(c.read_varint())
            else:
                rec.attr_idx0 = Int32(c.read_varint())
                rec.attr_idx1 = Int32(c.read_varint())
                if eff_tag == 13 or eff_tag == 19:
                    rec.type_idx = Int32(c.read_varint())
        elif eff_tag == 7:
            # UnpackedAttr
            rec.attr_idx0 = Int32(c.read_varint())
            rec.flags = UInt32(1) if c.read_bool() else UInt32(0)
            rec.type_idx = Int32(c.read_varint())
        elif (
            eff_tag == 8
            or eff_tag == 9
            or eff_tag == 17
            or eff_tag == 25
            or eff_tag == 26
        ):
            # ModuleAttr, AnyOriginAttr, UnresolvedAliasValueAttr,
            # ComptimeOriginAttr, StaticOriginAttr
            rec.type_idx = Int32(c.read_varint())
        elif eff_tag == 11 or eff_tag == 15 or eff_tag == 20:
            # WrappedOriginUnionAttr, WrappedOriginSetAttr, RefPackAttr
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif eff_tag == 12 or eff_tag == 16 or eff_tag == 28:
            # WrappedOriginMutCastAttr, WrappedOriginSetUnionAttr,
            # WrappedOriginSubtreeAttr
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif eff_tag == 18:
            # LITStructAttr
            rec.pair_span = _read_pair_list(c, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif eff_tag == 21 or eff_tag == 22 or eff_tag == 29:
            # TypeConventionAttr, VarDeclKindAttr, ImplicitConversionKindAttr
            rec.int_val0 = Int64(c.read_varint())
        elif eff_tag == 23 or eff_tag == 24:
            # DeprecationInfoAttr, UnavailableInfoAttr
            rec.attr_idx0 = Int32(c.read_varint())
            var rep_v: UInt64
            var has_rep: Bool
            rep_v, has_rep = c.read_varint_with_flag()
            if has_rep:
                rec.attr_idx1 = Int32(rep_v)
        elif eff_tag == 27 or eff_tag == 31:
            # WrappedInteriorOriginAttr(base, userName, type)
            # WrappedOriginElementAttr(base, index, type)
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif eff_tag == 30:
            # ImportPathAttr
            rec.int_val0 = Int64(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        else:
            raise Error(t"unknown lit attr tag {eff_tag}")

    def _decode_kgen_attr(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedAttrRecord,
    ) raises:
        if tag == 0:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            var msg_v: UInt64
            var has_msg: Bool
            msg_v, has_msg = c.read_varint_with_flag()
            if has_msg:
                rec.attr_idx2 = Int32(msg_v)
        elif (
            tag == 1
            or tag == 3
            or tag == 29
            or tag == 33
            or tag == 36
            or tag == 39
            or tag == 73
            or tag == 77
            or tag == 81
        ):
            if tag == 81:
                rec.type_idx = Int32(c.read_varint())
                rec.attr_idx0 = Int32(c.read_varint())
                rec.attr_idx1 = Int32(c.read_varint())
                var fv: UInt64
                var hf: Bool
                fv, hf = c.read_varint_with_flag()
                if hf:
                    rec.attr_idx2 = Int32(fv)
            elif tag == 29:
                pass
            else:
                rec.child_attrs = _read_u32_list(c, self.u32_pool)
            if tag == 29:
                rec.attr_idx0 = Int32(c.read_varint())
        elif (
            tag == 2
            or tag == 12
            or tag == 17
            or tag == 48
            or tag == 49
            or tag == 50
            or tag == 51
            or tag == 54
            or tag == 55
            or tag == 60
            or tag == 61
            or tag == 66
            or tag == 67
            or tag == 69
        ):
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 4 or tag == 24 or tag == 82:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 5:
            rec.type_idx = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.attr_idx2 = Int32(c.read_varint())
        elif (
            tag == 6
            or tag == 8
            or tag == 23
            or tag == 25
            or tag == 32
            or tag == 53
            or tag == 56
            or tag == 57
            or tag == 58
            or tag == 59
        ):
            if tag == 23:
                rec.attr_idx0 = Int32(c.read_varint())
                rec.attr_idx1 = Int32(c.read_varint())
                rec.attr_idx2 = Int32(c.read_varint())
            elif tag == 58 or tag == 59:
                rec.attr_idx0 = Int32(c.read_varint())
                rec.attr_idx1 = Int32(c.read_varint())
                rec.attr_idx2 = Int32(c.read_varint())
            else:
                if (
                    tag == 6
                    or tag == 8
                    or tag == 25
                    or tag == 32
                    or tag == 53
                    or tag == 56
                    or tag == 57
                ):
                    if tag == 6 or tag == 32:
                        if tag == 6:
                            rec.type_idx = Int32(c.read_varint())
                            rec.attr_idx0 = Int32(c.read_varint())
                            rec.attr_idx1 = Int32(c.read_varint())
                        else:
                            rec.attr_idx0 = Int32(c.read_varint())
                            rec.attr_idx1 = Int32(c.read_varint())
                            rec.type_idx = Int32(c.read_varint())
                    elif tag == 8:
                        rec.type_idx = Int32(c.read_varint())
                        rec.attr_idx0 = Int32(c.read_varint())
                        rec.attr_idx1 = Int32(c.read_varint())
                    else:
                        rec.attr_idx0 = Int32(c.read_varint())
                        rec.attr_idx1 = Int32(c.read_varint())
                        rec.type_idx = Int32(c.read_varint())
        elif tag == 7 or tag == 9:
            rec.type_idx = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 10 or tag == 74:
            rec.type_idx = Int32(c.read_varint())
        elif tag == 11:
            pass
        elif tag == 13:
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 14:
            rec.type_idx = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 15:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            var dis_v: UInt64
            var has_dis: Bool
            dis_v, has_dis = c.read_varint_with_flag()
            if has_dis:
                rec.attr_idx2 = Int32(dis_v)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 16 or tag == 19:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 18:
            rec.int_val0 = Int64(c.read_apint_u64(8))
        elif tag == 20 or tag == 22 or tag == 34 or tag == 63:
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 21:
            rec.child_types = _read_u32_list(c, self.u32_pool)
            rec.attr_idx0 = Int32(c.read_varint())
            var mv: UInt64
            var hm: Bool
            mv, hm = c.read_varint_with_flag()
            if hm:
                rec.attr_idx1 = Int32(mv)
        elif tag == 26 or tag == 45:
            rec.type_idx = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 27:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.attr_idx2 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 28:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 30:
            rec.int_val0 = Int64(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 31 or tag == 35 or tag == 37 or tag == 42:
            rec.int_val0 = Int64(c.read_varint())
        elif tag == 38 or tag == 43 or tag == 44 or tag == 78:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 40:
            rec.int_val0 = Int64(c.read_varint())
            var mv: UInt64
            var hm: Bool
            mv, hm = c.read_varint_with_flag()
            if hm:
                rec.attr_idx0 = Int32(mv)
            rec.attr_idx1 = Int32(c.read_varint())
            rec.attr_idx2 = Int32(c.read_varint())
        elif tag == 41:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.attr_idx2 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 46:
            rec.type_idx = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 47:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 52:
            var items = List[UInt32]()
            for _ in range(5):
                items.append(UInt32(c.read_varint()))
            rec.child_attrs = _push_u32_slice(items, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 62:
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 64:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 65:
            rec.attr_idx0 = Int32(c.read_varint())
            var ev: UInt64
            var he: Bool
            ev, he = c.read_varint_with_flag()
            if he:
                rec.attr_idx1 = Int32(ev)
        elif tag == 68:
            var sz = Int(c.read_varint())
            var kinds_widths = List[UInt32]()
            var vals = List[UInt64]()
            for _ in range(sz):
                var kind = UInt32(c.read_varint())
                var width = UInt32(c.read_varint())
                kinds_widths.append(kind)
                kinds_widths.append(width)
                vals.append(c.read_apint_u64(width))
            rec.extra_u32 = _push_u32_slice(kinds_widths, self.u32_pool)
            rec.word_span = _push_u64_slice(vals, self.u64_pool)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 70:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
            var dv: UInt64
            var hd: Bool
            dv, hd = c.read_varint_with_flag()
            if hd:
                rec.attr_idx1 = Int32(dv)
        elif tag == 71:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.extra_u32 = _read_u32_list(c, self.u32_pool)
            rec.int_val0 = Int64(c.read_varint())
        elif tag == 72:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 75:
            rec.extra_u32 = _read_u32_list(c, self.u32_pool)
            rec.int_val0 = Int64(c.read_varint())
            var mv: UInt64
            var hm: Bool
            mv, hm = c.read_varint_with_flag()
            if hm:
                rec.attr_idx0 = Int32(mv)
        elif tag == 76:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 79:
            rec.attr_idx0 = Int32(c.read_varint())
            var fv: UInt64
            var hf: Bool
            fv, hf = c.read_varint_with_flag()
            if hf:
                rec.attr_idx1 = Int32(fv)
        elif tag == 80:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            var fv: UInt64
            var hf: Bool
            fv, hf = c.read_varint_with_flag()
            if hf:
                rec.attr_idx2 = Int32(fv)
        elif tag == 83:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        else:
            raise Error(t"unknown kgen attr tag {tag}")

    def _decode_pop_attr(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedAttrRecord,
    ) raises:
        if (
            tag == 0
            or tag == 1
            or tag == 2
            or tag == 5
            or tag == 6
            or tag == 7
            or tag == 8
            or tag == 9
            or tag == 38
        ):
            rec.int_val0 = Int64(c.read_varint())
        elif tag == 3 or tag == 4:
            if tag == 3:
                rec.attr_idx0 = Int32(c.read_varint())
            else:
                rec.child_attrs = _read_u32_list(c, self.u32_pool)
            rec.type_idx = Int32(c.read_varint())
        elif tag == 10:
            var w = UInt32(c.read_varint())
            rec.flags = w
            var words = c.read_apint_words(w)
            rec.word_span = _push_u64_slice(words, self.u64_pool)
            if len(words) > 0:
                rec.int_val0 = Int64(words[0])
        elif tag == 11:
            rec.attr_idx0 = Int32(c.read_varint())
            var nw_u: UInt64
            var has_num: Bool
            nw_u, has_num = c.read_varint_with_flag()
            if has_num:
                rec.flags = 1
                var nw = UInt32(nw_u)
                var num_words = c.read_apint_words(nw)
                var dw = UInt32(c.read_varint())
                var den_words = c.read_apint_words(dw)
                rec.attr_idx1 = Int32(nw)
                rec.attr_idx2 = Int32(dw)
                rec.word_span = _push_u64_slice(num_words, self.u64_pool)
                rec.pair_span = _push_u64_slice(den_words, self.u64_pool)
                if len(num_words) > 0:
                    rec.int_val0 = Int64(num_words[0])
                if len(den_words) > 0:
                    rec.int_val1 = Int64(den_words[0])
        elif tag == 12 or tag == 13 or tag == 14 or tag == 37:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 15 or tag == 24 or tag == 25:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif (
            tag == 16
            or tag == 17
            or tag == 18
            or tag == 19
            or tag == 20
            or tag == 21
            or tag == 22
            or tag == 23
            or tag == 26
            or tag == 32
            or tag == 33
            or tag == 36
        ):
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 27 or tag == 31:
            rec.type_idx = Int32(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
        elif tag == 28 or tag == 29 or tag == 34 or tag == 35:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.attr_idx2 = Int32(c.read_varint())
        elif tag == 30:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        else:
            raise Error(t"unknown pop attr tag {tag}")

    def _decode_interp_attr(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedAttrRecord,
    ) raises:
        if tag == 0:
            rec.int_val0 = c.read_signed_varint()
            rec.type_idx = Int32(c.read_varint())
        elif tag == 1:
            rec.int_val0 = Int64(c.read_varint())
            var blob = c.read_blob()
            rec.int_val1 = Int64(len(blob))
            rec.flags = UInt32(1) if c.read_bool() else UInt32(0)
        elif tag == 2:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            var n_ptr = Int(c.read_varint())
            for _ in range(n_ptr):
                _ = c.read_signed_varint()
                _ = c.read_signed_varint()
                _ = c.read_signed_varint()
            var n_sym = Int(c.read_varint())
            for _ in range(n_sym):
                _ = c.read_signed_varint()
            rec.int_val1 = Int64(c.read_varint())
        elif tag == 3 or tag == 8:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 4:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.int_val0 = c.read_signed_varint()
            rec.int_val1 = c.read_signed_varint()
            rec.type_idx = Int32(c.read_varint())
        elif tag == 5:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 6:
            rec.type_idx = Int32(c.read_varint())
        elif tag == 7:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            var opt_idx = c.read_signed_varint()
            if opt_idx < -1:
                raise Error("interp.MemoryModelAttr invalid optional index")
            rec.int_val0 = opt_idx
        elif tag == 9:
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        else:
            raise Error(t"unknown interp attr tag {tag}")

    def _decode_m_attr(
        mut self,
        bc: MLIRBytecodeFile,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedAttrRecord,
        mut interner: StringInterner,
    ) raises:
        if tag == 0 or tag == 5 or tag == 7:
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
        elif tag == 1:
            rec.child_types = _read_u32_list(c, self.u32_pool)
        elif tag == 2:
            var blob = c.read_blob()
            rec.int_val0 = Int64(len(blob))
            rec.type_idx = Int32(c.read_varint())
        elif tag == 3:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        elif tag == 4:
            var blob = c.read_blob()
            rec.int_val0 = Int64(len(blob))
            rec.int_val1 = Int64(c.read_varint())
        elif tag == 6:

            def _read_kstring_sym(
                mut cur: ByteSpanCursor[_],
                b: MLIRBytecodeFile,
                mut intr: StringInterner,
            ) raises -> UInt32:
                var idx = Int(cur.read_varint())
                if idx >= b.num_strings():
                    raise Error("M.TargetInfoAttr string index out of range")
                return intr.intern(b.get_string(idx))

            var syms = List[UInt32](capacity=9)
            syms.append(_read_kstring_sym(c, bc, interner))  # triple
            syms.append(_read_kstring_sym(c, bc, interner))  # arch
            syms.append(_read_kstring_sym(c, bc, interner))  # stdlib_plugin
            var op_v: UInt64
            var has_op: Bool
            op_v, has_op = c.read_varint_with_flag()
            if has_op:
                rec.attr_idx0 = Int32(op_v)
            syms.append(_read_kstring_sym(c, bc, interner))  # features
            syms.append(_read_kstring_sym(c, bc, interner))  # data_layout
            syms.append(_read_kstring_sym(c, bc, interner))  # reloc_model
            rec.int_val0 = c.read_signed_varint()  # simd_bit_width
            var has_idx_w = c.read_apint_u64(1) != 0
            if has_idx_w:
                rec.flags = 1
                rec.int_val1 = Int64(c.read_varint())
            syms.append(_read_kstring_sym(c, bc, interner))  # tune_cpu
            syms.append(_read_kstring_sym(c, bc, interner))  # accelerator_arch
            syms.append(_read_kstring_sym(c, bc, interner))  # abi
            rec.str_sym = syms[0]
            rec.extra_u32 = _push_u32_slice(syms, self.u32_pool)
        else:
            raise Error(t"unknown M attr tag {tag}")

    def _decode_debuginfo_attr(
        mut self,
        mut c: ByteSpanCursor[_],
        tag: UInt16,
        mut rec: DecodedAttrRecord,
    ) raises:
        if tag == 0:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.child_attrs = _read_u32_list(c, self.u32_pool)
            var arg_types = _read_u32_list(c, self.u32_pool)
            var param_vals = _read_u32_list(c, self.u32_pool)
            var pv: UInt64
            var hp: Bool
            pv, hp = c.read_varint_with_flag()
            if hp:
                rec.attr_idx1 = Int32(pv)
            rec.int_val0 = Int64(c.read_varint())
            var decs = _read_u32_list(c, self.u32_pool)
            var packed = List[UInt32](capacity=6)
            packed.append(arg_types.start)
            packed.append(arg_types.count)
            packed.append(param_vals.start)
            packed.append(param_vals.count)
            packed.append(decs.start)
            packed.append(decs.count)
            rec.extra_u32 = _push_u32_slice(packed, self.u32_pool)
        elif tag == 1:
            rec.int_val0 = Int64(c.read_varint())
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.flags = UInt32(1) if c.read_bool() else UInt32(0)
            var _ek = c.read_varint()
            var _nt = c.read_varint()
        elif tag == 2:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
        elif tag == 3:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
        elif tag == 4:
            rec.attr_idx0 = Int32(c.read_varint())
            rec.attr_idx1 = Int32(c.read_varint())
            var fv: UInt64
            var hf: Bool
            fv, hf = c.read_varint_with_flag()
            if hf:
                rec.attr_idx2 = Int32(fv)
            rec.int_val0 = Int64(c.read_varint())
            _ = c.read_varint()
            _ = c.read_varint()
            rec.type_idx = Int32(c.read_varint())
            _ = c.read_varint()
        elif tag == 5:
            var opt_ids = List[UInt32](capacity=5)
            for _ in range(2):
                var v: UInt64
                var p: Bool
                v, p = c.read_varint_with_flag()
                opt_ids.append(UInt32(v) if p else 0xFFFF_FFFF)
            opt_ids.append(UInt32(c.read_varint()))
            for _ in range(2):
                var v: UInt64
                var p: Bool
                v, p = c.read_varint_with_flag()
                opt_ids.append(UInt32(v) if p else 0xFFFF_FFFF)
            rec.child_attrs = _push_u32_slice(opt_ids, self.u32_pool)
            rec.int_val0 = Int64(c.read_varint())
            rec.int_val1 = Int64(c.read_varint())
            rec.flags = UInt32(c.read_varint())
            rec.type_idx = Int32(c.read_varint())
        else:
            raise Error(t"unknown debuginfo attr tag {tag}")


# ==============================================================================
# 15 Alphabetical ODS Properties Schemas (02 §2.5E)
# ==============================================================================


def _read_ods_req_attr(
    mut c: ByteSpanCursor[_],
    op_name: StaticString,
    field_name: StaticString,
) raises -> Int32:
    try:
        return Int32(c.read_varint())
    except err:
        raise Error(
            t"ODS property mismatch in {op_name} field '{field_name}'"
            t" (remaining_bytes={c.remaining()}): {err}"
        )


def _read_ods_opt_attr(
    mut c: ByteSpanCursor[_],
    op_name: StaticString,
    field_name: StaticString,
) raises -> Int32:
    try:
        var v: UInt64
        var present: Bool
        v, present = c.read_varint_with_flag()
        return Int32(v) if present else Int32(-1)
    except err:
        raise Error(
            t"ODS property mismatch in {op_name} field '{field_name}'"
            t" (remaining_bytes={c.remaining()}): {err}"
        )


def _read_ods_bool(
    mut c: ByteSpanCursor[_],
    op_name: StaticString,
    field_name: StaticString,
) raises -> Bool:
    try:
        return c.read_bool()
    except err:
        raise Error(
            t"ODS property mismatch in {op_name} field '{field_name}'"
            t" (remaining_bytes={c.remaining()}): {err}"
        )


def _read_ods_type_convention(
    mut c: ByteSpanCursor[_],
    op_name: StaticString,
    field_name: StaticString,
) raises -> TypeConvention:
    var raw_code: UInt64
    try:
        raw_code = c.read_varint()
    except err:
        raise Error(
            t"ODS property mismatch in {op_name} field '{field_name}'"
            t" (remaining_bytes={c.remaining()}): {err}"
        )
    try:
        return map_lit_type_convention(raw_code)
    except err:
        raise Error(
            t"ODS property mismatch in {op_name} field '{field_name}'"
            t" (remaining_bytes={c.remaining()}): {err}"
        )


def _check_ods_end(
    c: ByteSpanCursor[_],
    op_name: StaticString,
    last_field: StaticString,
) raises:
    if c.remaining() != 0:
        raise Error(
            t"ODS schema mismatch in {op_name} after field '{last_field}'"
            t" (remaining_bytes={c.remaining()})"
        )


@fieldwise_init
struct LitPackageProps(Copyable, Movable):
    var dependencies: Int32
    var doc_string: Int32
    var extern_llvm_bitcode_modules: Int32
    var is_namespace: Int32
    var sym_name: Int32
    var sym_visibility: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.package"
        var deps = _read_ods_opt_attr(c, OP, "dependencies")
        var doc = _read_ods_opt_attr(c, OP, "doc_string")
        var ext_bc = _read_ods_opt_attr(c, OP, "extern_llvm_bitcode_modules")
        var is_ns = _read_ods_opt_attr(c, OP, "is_namespace")
        var sym = _read_ods_req_attr(c, OP, "sym_name")
        var vis = _read_ods_opt_attr(c, OP, "sym_visibility")
        _check_ods_end(c, OP, "sym_visibility")
        return Self(deps, doc, ext_bc, is_ns, sym, vis)


@fieldwise_init
struct LitFileModuleProps(Copyable, Movable):
    var doc_string: Int32
    var sym_name: Int32
    var sym_visibility: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.file_module"
        var doc = _read_ods_opt_attr(c, OP, "doc_string")
        var sym = _read_ods_req_attr(c, OP, "sym_name")
        var vis = _read_ods_opt_attr(c, OP, "sym_visibility")
        _check_ods_end(c, OP, "sym_visibility")
        return Self(doc, sym, vis)


def map_lit_type_convention(raw_code: UInt64) raises -> TypeConvention:
    if raw_code == 0 or raw_code == 3:
        return TypeConvention.memory_only
    if raw_code == 1:
        return TypeConvention.register_passable
    if raw_code == 2:
        return TypeConvention.register_passable_trivial
    raise Error(t"invalid LIT_TypeConvention code {raw_code}")


@fieldwise_init
struct LitStructDeclProps(Copyable, Movable):
    var annotations: Int32
    var canonical_trait: Int32
    var closure_thunk_key: Int32
    var copy_init: Int32
    var decorators: Int32
    var deprecation_info: Int32
    var doc_string: Int32
    var has_stable_decorator: Int32
    var is_enum: Int32
    var is_union: Int32
    var linear_type_error_msg: Int32
    var min_alignment: Int32
    var move_init: Int32
    var nonmaterializable_target: Int32
    var params: Int32
    var register_passable_constraint: Int32
    var signature: Int32
    var source_name: Int32
    var stable_since_version: Int32
    var sym_name: Int32
    var sym_visibility: Int32
    var synthetic: Int32
    var transparent_wrapper: Int32
    var unavailable_info: Int32
    var convention: TypeConvention

    @staticmethod
    def read(
        mut c: ByteSpanCursor[_],
        profile: MojocSchemaProfile = MojocSchemaProfile.v2026_12_10,
    ) raises -> Self:
        comptime OP = "lit.struct.decl"
        var annotations = _read_ods_opt_attr(c, OP, "annotations")
        var canonical_trait = _read_ods_req_attr(c, OP, "canonical_trait")
        var closure_thunk_key = _read_ods_opt_attr(c, OP, "closure_thunk_key")
        var copy_init = _read_ods_opt_attr(c, OP, "copy_init")
        var decorators = _read_ods_req_attr(c, OP, "decorators")
        var deprecation_info = _read_ods_opt_attr(c, OP, "deprecation_info")
        var doc_string = _read_ods_opt_attr(c, OP, "doc_string")
        var has_stable = _read_ods_opt_attr(c, OP, "has_stable_decorator")
        var is_enum = _read_ods_opt_attr(c, OP, "is_enum")
        var is_union = _read_ods_opt_attr(c, OP, "is_union")
        var linear_msg = _read_ods_opt_attr(c, OP, "linear_type_error_msg")
        var min_align = _read_ods_opt_attr(c, OP, "min_alignment")
        var move_init = _read_ods_opt_attr(c, OP, "move_init")
        var nonmat_target = _read_ods_opt_attr(
            c, OP, "nonmaterializable_target"
        )
        var params = _read_ods_req_attr(c, OP, "params")
        var reg_pass_constraint = _read_ods_opt_attr(
            c, OP, "register_passable_constraint"
        )
        var signature = _read_ods_req_attr(c, OP, "signature")
        var source_name = _read_ods_opt_attr(c, OP, "source_name")
        var stable_since = _read_ods_opt_attr(c, OP, "stable_since_version")
        var sym_name = _read_ods_req_attr(c, OP, "sym_name")
        var sym_visibility = _read_ods_opt_attr(c, OP, "sym_visibility")
        var synthetic = _read_ods_opt_attr(c, OP, "synthetic")
        var transparent_wrapper: Int32 = -1
        if profile == MojocSchemaProfile.v2026_12_10:
            transparent_wrapper = _read_ods_opt_attr(
                c, OP, "transparent_wrapper"
            )
        var unavail = _read_ods_opt_attr(c, OP, "unavailable_info")
        var conv = _read_ods_type_convention(c, OP, "convention")
        _check_ods_end(c, OP, "convention")
        return Self(
            annotations,
            canonical_trait,
            closure_thunk_key,
            copy_init,
            decorators,
            deprecation_info,
            doc_string,
            has_stable,
            is_enum,
            is_union,
            linear_msg,
            min_align,
            move_init,
            nonmat_target,
            params,
            reg_pass_constraint,
            signature,
            source_name,
            stable_since,
            sym_name,
            sym_visibility,
            synthetic,
            transparent_wrapper,
            unavail,
            conv,
        )


@fieldwise_init
struct LitStructFieldProps(Copyable, Movable):
    var allow_legacy_any_origin: Int32
    var annotations: Int32
    var doc_string: Int32
    var is_doc_hidden: Int32
    var name: Int32
    var field_type: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.struct.field"
        var allow_legacy = _read_ods_opt_attr(c, OP, "allow_legacy_any_origin")
        var annotations = _read_ods_opt_attr(c, OP, "annotations")
        var doc_string = _read_ods_opt_attr(c, OP, "doc_string")
        var is_doc_hidden = _read_ods_opt_attr(c, OP, "is_doc_hidden")
        var name = _read_ods_req_attr(c, OP, "name")
        var field_type = _read_ods_req_attr(c, OP, "field_type")
        _check_ods_end(c, OP, "field_type")
        return Self(
            allow_legacy,
            annotations,
            doc_string,
            is_doc_hidden,
            name,
            field_type,
        )


@fieldwise_init
struct LitEnumCaseProps(Copyable, Movable):
    var doc_string: Int32
    var name: Int32
    var payload_types: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.enum.case"
        var doc = _read_ods_opt_attr(c, OP, "doc_string")
        var name = _read_ods_req_attr(c, OP, "name")
        var payload = _read_ods_opt_attr(c, OP, "payload_types")
        _check_ods_end(c, OP, "payload_types")
        return Self(doc, name, payload)


@fieldwise_init
struct LitTraitDeclProps(Copyable, Movable):
    var canonical_trait: Int32
    var deprecation_info: Int32
    var doc_string: Int32
    var has_stable_decorator: Int32
    var immediate_parents: Int32
    var linear_type_error_msg: Int32
    var params: Int32
    var signature: Int32
    var source_name: Int32
    var stable_since_version: Int32
    var sym_name: Int32
    var sym_visibility: Int32
    var unavailable_info: Int32
    var convention: TypeConvention

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.trait.decl"
        var canonical_trait = _read_ods_req_attr(c, OP, "canonical_trait")
        var deprecation_info = _read_ods_opt_attr(c, OP, "deprecation_info")
        var doc_string = _read_ods_opt_attr(c, OP, "doc_string")
        var has_stable = _read_ods_opt_attr(c, OP, "has_stable_decorator")
        var immediate_parents = _read_ods_opt_attr(c, OP, "immediate_parents")
        var linear_msg = _read_ods_opt_attr(c, OP, "linear_type_error_msg")
        var params = _read_ods_req_attr(c, OP, "params")
        var signature = _read_ods_req_attr(c, OP, "signature")
        var source_name = _read_ods_opt_attr(c, OP, "source_name")
        var stable_since = _read_ods_opt_attr(c, OP, "stable_since_version")
        var sym_name = _read_ods_req_attr(c, OP, "sym_name")
        var sym_visibility = _read_ods_opt_attr(c, OP, "sym_visibility")
        var unavail = _read_ods_opt_attr(c, OP, "unavailable_info")
        var conv = _read_ods_type_convention(c, OP, "convention")
        _check_ods_end(c, OP, "convention")
        return Self(
            canonical_trait,
            deprecation_info,
            doc_string,
            has_stable,
            immediate_parents,
            linear_msg,
            params,
            signature,
            source_name,
            stable_since,
            sym_name,
            sym_visibility,
            unavail,
            conv,
        )


@fieldwise_init
struct LitExtensionDeclProps(Copyable, Movable):
    var canonical_trait: Int32
    var immediate_parents: Int32
    var params: Int32
    var signature: Int32
    var sym_name: Int32
    var sym_visibility: Int32
    var target_struct: Int32
    var target_struct_name: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.extension.decl"
        var canonical_trait = _read_ods_opt_attr(c, OP, "canonical_trait")
        var immediate_parents = _read_ods_opt_attr(c, OP, "immediate_parents")
        var params = _read_ods_req_attr(c, OP, "params")
        var signature = _read_ods_req_attr(c, OP, "signature")
        var sym_name = _read_ods_req_attr(c, OP, "sym_name")
        var sym_visibility = _read_ods_opt_attr(c, OP, "sym_visibility")
        var target_struct = _read_ods_opt_attr(c, OP, "target_struct")
        var target_struct_name = _read_ods_opt_attr(c, OP, "target_struct_name")
        _check_ods_end(c, OP, "target_struct_name")
        return Self(
            canonical_trait,
            immediate_parents,
            params,
            signature,
            sym_name,
            sym_visibility,
            target_struct,
            target_struct_name,
        )


@fieldwise_init
struct LitFnProps(Copyable, Movable):
    var decorators: Int32
    var default_fn_ref: Int32
    var defaulted_trait_fn: Int32
    var deprecation_info: Int32
    var doc_string: Int32
    var export_kind: Int32
    var external: Int32
    var fn_arg_attrs: Int32
    var fn_attrs: Int32
    var func_type_generator: Int32
    var function_type: Int32
    var has_stable_decorator: Int32
    var implicit_conversion: Int32
    var inherited_from: Int32
    var inline_level: Int32
    var is_static: Int32
    var linkage_name: Int32
    var named_result: Int32
    var no_doc_required: Int32
    var params: Int32
    var resolved_full_signature: Int32
    var source_name: Int32
    var special_fn_kind: Int32
    var stable_since_version: Int32
    var sym_name: Int32
    var sym_visibility: Int32
    var synthetic: Int32
    var thunk_key: Int32
    var unavailable_info: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.fn"
        var decorators = _read_ods_req_attr(c, OP, "decorators")
        var default_fn_ref = _read_ods_opt_attr(c, OP, "default_fn_ref")
        var defaulted_trait_fn = _read_ods_opt_attr(c, OP, "defaulted_trait_fn")
        var deprecation_info = _read_ods_opt_attr(c, OP, "deprecation_info")
        var doc_string = _read_ods_opt_attr(c, OP, "doc_string")
        var export_kind = _read_ods_req_attr(c, OP, "export_kind")
        var external = _read_ods_opt_attr(c, OP, "external")
        var fn_arg_attrs = _read_ods_opt_attr(c, OP, "fn_arg_attrs")
        var fn_attrs = _read_ods_opt_attr(c, OP, "fn_attrs")
        var func_type_gen = _read_ods_req_attr(c, OP, "func_type_generator")
        var function_type = _read_ods_req_attr(c, OP, "function_type")
        var has_stable = _read_ods_opt_attr(c, OP, "has_stable_decorator")
        var implicit_conv = _read_ods_opt_attr(c, OP, "implicit_conversion")
        var inherited_from = _read_ods_opt_attr(c, OP, "inherited_from")
        var inline_level = _read_ods_req_attr(c, OP, "inline_level")
        var is_static = _read_ods_opt_attr(c, OP, "is_static")
        var linkage_name = _read_ods_opt_attr(c, OP, "linkage_name")
        var named_result = _read_ods_opt_attr(c, OP, "named_result")
        var no_doc_required = _read_ods_opt_attr(c, OP, "no_doc_required")
        var params = _read_ods_req_attr(c, OP, "params")
        var resolved_full_sig = _read_ods_opt_attr(
            c, OP, "resolved_full_signature"
        )
        var source_name = _read_ods_opt_attr(c, OP, "source_name")
        var special_fn_kind = _read_ods_opt_attr(c, OP, "special_fn_kind")
        var stable_since = _read_ods_opt_attr(c, OP, "stable_since_version")
        var sym_name = _read_ods_opt_attr(c, OP, "sym_name")
        var sym_visibility = _read_ods_opt_attr(c, OP, "sym_visibility")
        var synthetic = _read_ods_opt_attr(c, OP, "synthetic")
        var thunk_key = _read_ods_opt_attr(c, OP, "thunk_key")
        var unavail = _read_ods_opt_attr(c, OP, "unavailable_info")
        _check_ods_end(c, OP, "unavailable_info")
        return Self(
            decorators,
            default_fn_ref,
            defaulted_trait_fn,
            deprecation_info,
            doc_string,
            export_kind,
            external,
            fn_arg_attrs,
            fn_attrs,
            func_type_gen,
            function_type,
            has_stable,
            implicit_conv,
            inherited_from,
            inline_level,
            is_static,
            linkage_name,
            named_result,
            no_doc_required,
            params,
            resolved_full_sig,
            source_name,
            special_fn_kind,
            stable_since,
            sym_name,
            sym_visibility,
            synthetic,
            thunk_key,
            unavail,
        )


@fieldwise_init
struct LitAliasDeclProps(Copyable, Movable):
    var defaulted_associated_alias: Int32
    var deprecation_info: Int32
    var doc_string: Int32
    var has_doc_hidden_decorator: Int32
    var has_stable_decorator: Int32
    var inherited_from: Int32
    var param_decl: Int32
    var stable_since_version: Int32
    var unavailable_info: Int32
    var value: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.alias.decl"
        var defaulted = _read_ods_opt_attr(c, OP, "defaulted_associated_alias")
        var dep = _read_ods_opt_attr(c, OP, "deprecation_info")
        var doc = _read_ods_opt_attr(c, OP, "doc_string")
        var doc_hidden = _read_ods_opt_attr(c, OP, "has_doc_hidden_decorator")
        var stable = _read_ods_opt_attr(c, OP, "has_stable_decorator")
        var inherited = _read_ods_opt_attr(c, OP, "inherited_from")
        var param_decl = _read_ods_req_attr(c, OP, "param_decl")
        var stable_since = _read_ods_opt_attr(c, OP, "stable_since_version")
        var unavail = _read_ods_opt_attr(c, OP, "unavailable_info")
        var value = _read_ods_opt_attr(c, OP, "value")
        _check_ods_end(c, OP, "value")
        return Self(
            defaulted,
            dep,
            doc,
            doc_hidden,
            stable,
            inherited,
            param_decl,
            stable_since,
            unavail,
            value,
        )


@fieldwise_init
struct LitVarDeclProps(Copyable, Movable):
    var kind: Int32
    var name: Int32
    var param_decl: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.var.decl"
        var kind = _read_ods_req_attr(c, OP, "kind")
        var name = _read_ods_req_attr(c, OP, "name")
        var param_decl = _read_ods_req_attr(c, OP, "param_decl")
        _check_ods_end(c, OP, "param_decl")
        return Self(kind, name, param_decl)


@fieldwise_init
struct LitImportProps(Copyable, Movable):
    var module_path: Int32
    var sym_name: Int32
    var sym_visibility: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.import"
        var mod_path = _read_ods_req_attr(c, OP, "module_path")
        var sym_name = _read_ods_req_attr(c, OP, "sym_name")
        var vis = _read_ods_opt_attr(c, OP, "sym_visibility")
        _check_ods_end(c, OP, "sym_visibility")
        return Self(mod_path, sym_name, vis)


@fieldwise_init
struct LitUnresolvedImportProps(Copyable, Movable):
    var decl_name: Int32
    var decl_name_loc: Int32
    var import_name: Int32
    var import_name_loc: Int32
    var module_path: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.unresolved_import"
        var decl_name = _read_ods_opt_attr(c, OP, "decl_name")
        var decl_name_loc = _read_ods_opt_attr(c, OP, "decl_name_loc")
        var import_name = _read_ods_req_attr(c, OP, "import_name")
        var import_name_loc = _read_ods_opt_attr(c, OP, "import_name_loc")
        var module_path = _read_ods_req_attr(c, OP, "module_path")
        _check_ods_end(c, OP, "module_path")
        return Self(
            decl_name, decl_name_loc, import_name, import_name_loc, module_path
        )


@fieldwise_init
struct LitUnresolvedWildcardImportProps(Copyable, Movable):
    var module_path: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.unresolved_wildcard_import"
        var module_path = _read_ods_req_attr(c, OP, "module_path")
        _check_ods_end(c, OP, "module_path")
        return Self(module_path)


@fieldwise_init
struct KgenConformanceProps(Copyable, Movable):
    var constraint: Int32
    var immediate_parents: Int32
    var trait_symbol: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "kgen.conformance"
        var constraint = _read_ods_req_attr(c, OP, "constraint")
        var immediate_parents = _read_ods_opt_attr(c, OP, "immediate_parents")
        var trait_symbol = _read_ods_req_attr(c, OP, "trait_symbol")
        _check_ods_end(c, OP, "trait_symbol")
        return Self(constraint, immediate_parents, trait_symbol)


@fieldwise_init
struct KgenWitnessProps(Copyable, Movable):
    var sym_name: Int32
    var sym_visibility: Int32
    var value: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "kgen.witness"
        var sym_name = _read_ods_req_attr(c, OP, "sym_name")
        var sym_visibility = _read_ods_opt_attr(c, OP, "sym_visibility")
        var value = _read_ods_req_attr(c, OP, "value")
        _check_ods_end(c, OP, "value")
        return Self(sym_name, sym_visibility, value)


@fieldwise_init
struct KgenParamAssertProps(Copyable, Movable):
    var cond: Int32
    var message: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "kgen.param.assert"
        var cond = _read_ods_req_attr(c, OP, "cond")
        var message = _read_ods_req_attr(c, OP, "message")
        _check_ods_end(c, OP, "message")
        return Self(cond, message)


@fieldwise_init
struct KgenParamConstantProps(Copyable, Movable):
    var value: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "kgen.param.constant"
        var value = _read_ods_req_attr(c, OP, "value")
        _check_ods_end(c, OP, "value")
        return Self(value)


@fieldwise_init
struct HlcfComptimeIfProps(Copyable, Movable):
    var conds: Int32
    var else_isolated: Bool
    var then_isolated: Bool

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "hlcf.comptime.if"
        var conds = _read_ods_req_attr(c, OP, "conds")
        var else_iso = False
        var then_iso = False
        if c.remaining() > 0:
            else_iso = _read_ods_bool(c, OP, "else_isolated")
            then_iso = _read_ods_bool(c, OP, "then_isolated")
        _check_ods_end(c, OP, "then_isolated")
        return Self(conds, else_iso, then_iso)


@fieldwise_init
struct LitCallProps(Copyable, Movable):
    var callee: Int32
    var call_spec: Int32
    var extra: Int32

    @staticmethod
    def read(mut c: ByteSpanCursor[_]) raises -> Self:
        comptime OP = "lit.call"
        var callee = _read_ods_req_attr(c, OP, "callee")
        var call_spec = _read_ods_opt_attr(
            c, OP, "call_spec"
        ) if c.remaining() > 0 else Int32(-1)
        var extra = _read_ods_opt_attr(
            c, OP, "extra"
        ) if c.remaining() > 0 else Int32(-1)
        while c.remaining() > 0:
            _ = _read_ods_opt_attr(c, OP, "trailing")
        return Self(callee, call_spec, extra)


# ==============================================================================
# Helpers for POC, PassingKind, ArgConvention & ASM Fallback
# ==============================================================================


def map_poc_opcode(poc_raw: Int64, is_i1: Bool) raises -> ParamOpCode:
    if poc_raw == 0:
        return ParamOpCode.add
    if poc_raw == 1:
        return ParamOpCode.mul
    if poc_raw == 2:
        return ParamOpCode.mul_no_wrap
    if poc_raw == 3:
        return ParamOpCode.logical_and if is_i1 else ParamOpCode.bit_and
    if poc_raw == 4:
        return ParamOpCode.logical_or if is_i1 else ParamOpCode.bit_or
    if poc_raw == 5:
        return ParamOpCode.bit_xor
    if poc_raw == 6:
        return ParamOpCode.max
    if poc_raw == 7:
        return ParamOpCode.min
    if poc_raw == 8:
        return ParamOpCode.shl
    if poc_raw == 9:
        return ParamOpCode.shr
    if poc_raw == 10:
        return ParamOpCode.div
    if poc_raw == 11:
        return ParamOpCode.mod
    if poc_raw == 12:
        return ParamOpCode.eq
    if poc_raw == 13:
        return ParamOpCode.lt
    if poc_raw == 14:
        return ParamOpCode.le
    if poc_raw == 16:
        return ParamOpCode.select
    if poc_raw == 17:
        return ParamOpCode.current_target
    if poc_raw == 18:
        return ParamOpCode.target_has_feature
    if poc_raw == 19:
        return ParamOpCode.target_get_field
    if poc_raw == 20:
        return ParamOpCode.accelerator_arch
    if poc_raw == 21:
        return ParamOpCode.cross_compilation
    if poc_raw == 22:
        return ParamOpCode.get_env
    if poc_raw == 23:
        return ParamOpCode.get_sizeof
    if poc_raw == 24:
        return ParamOpCode.get_alignof
    if poc_raw == 25:
        return ParamOpCode.apply
    if poc_raw == 26:
        return ParamOpCode.apply_result_slot
    if poc_raw == 27:
        return ParamOpCode.rebind
    if poc_raw == 34:
        return ParamOpCode.ptr_bitcast
    if poc_raw == 35:
        return ParamOpCode.load_from_mem
    if poc_raw == 36:
        return ParamOpCode.variadic_ptr_map
    if poc_raw == 37:
        return ParamOpCode.variadic_ptrremove_map
    if poc_raw == 39:
        return ParamOpCode.attr_to_str
    if poc_raw == 40:
        return ParamOpCode.data_to_str
    if poc_raw == 41:
        return ParamOpCode.string_address
    if poc_raw == 42:
        return ParamOpCode.str_concat
    if poc_raw == 43:
        return ParamOpCode.function_get_arg_types
    if poc_raw == 44:
        return ParamOpCode.div_s
    if poc_raw == 45:
        return ParamOpCode.div_u
    if poc_raw == 46:
        return ParamOpCode.ceil_div_s
    if poc_raw == 47:
        return ParamOpCode.ceil_div_u
    if poc_raw == 48:
        return ParamOpCode.floor_div_s
    if poc_raw == 49:
        return ParamOpCode.rem_s
    if poc_raw == 50:
        return ParamOpCode.rem_u
    raise Error(t"unknown KGEN POC opcode {poc_raw}")


def map_lowered_arg_convention(code: UInt32) -> ArgConvention:
    if code == 0 or code == 1 or code == 10:
        return ArgConvention.imm
    if code == 2 or code == 3 or code == 12:
        return ArgConvention.owned_var
    if code == 4:
        return ArgConvention.deinit_arg
    if code == 5 or code == 11:
        return ArgConvention.mut
    if code == 6 or code == 7:
        return ArgConvention.ref_arg
    if code == 8 or code == 9:
        return ArgConvention.out
    return ArgConvention.imm


def map_passing_kind(
    raw_passing: Int64, raw_variadic: Int64, is_type_variadic: Bool
) -> PassingKind:
    if raw_variadic != 0:
        return (
            PassingKind.variadic_types if is_type_variadic else PassingKind.variadic_vals
        )
    if raw_passing == 1:
        return PassingKind.pos_only
    if raw_passing == 2:
        return PassingKind.kw_only
    if raw_passing == 3:
        return PassingKind.implicit
    if raw_passing == 4:
        return PassingKind.infer_only
    return PassingKind.pos_or_kw


def _split_top_level_angle_fields(asm_text: String) -> Optional[List[String]]:
    var bytes = asm_text.as_bytes()
    var n = len(bytes)
    var lt_pos = -1
    var gt_pos = -1
    for i in range(n):
        if bytes[i] == UInt8(ord("<")):
            lt_pos = i
            break
    if lt_pos < 0:
        return None
    for i in range(n - 1, lt_pos, -1):
        if bytes[i] == UInt8(ord(">")):
            gt_pos = i
            break
    if gt_pos <= lt_pos:
        return None

    var out = List[String]()
    var angle = 0
    var paren = 0
    var bracket = 0
    var brace = 0
    var in_str = False
    var escaped = False
    var seg_start = lt_pos + 1
    for i in range(lt_pos + 1, gt_pos):
        var b = bytes[i]
        if in_str:
            if escaped:
                escaped = False
            elif b == UInt8(ord("\\")):
                escaped = True
            elif b == UInt8(ord('"')):
                in_str = False
            continue
        if b == UInt8(ord('"')):
            in_str = True
        elif b == UInt8(ord("<")):
            angle += 1
        elif b == UInt8(ord(">")) and angle > 0:
            angle -= 1
        elif b == UInt8(ord("(")):
            paren += 1
        elif b == UInt8(ord(")")) and paren > 0:
            paren -= 1
        elif b == UInt8(ord("[")):
            bracket += 1
        elif b == UInt8(ord("]")) and bracket > 0:
            bracket -= 1
        elif b == UInt8(ord("{")):
            brace += 1
        elif b == UInt8(ord("}")) and brace > 0:
            brace -= 1
        elif (
            b == UInt8(ord(","))
            and angle == 0
            and paren == 0
            and bracket == 0
            and brace == 0
        ):
            out.append(String(asm_text[byte=seg_start:i].strip()))
            seg_start = i + 1
    out.append(String(asm_text[byte=seg_start:gt_pos].strip()))
    return out^


def _parse_module_asm_parts(
    asm_text: String, mut interner: StringInterner
) -> Optional[List[UInt32]]:
    var fields_opt = _split_top_level_angle_fields(asm_text)
    if not fields_opt:
        return None
    var fields = fields_opt.value().copy()
    if len(fields) == 0:
        return None
    var raw_sym = fields[0]
    var parts = raw_sym.split("::")
    var out = List[UInt32]()
    for i in range(len(parts)):
        var p = String(parts[i].strip())
        if p.startswith("@"):
            var stripped = String(p[byte=1:])
            p = stripped^
        if p.startswith('"') and p.endswith('"') and p.byte_length() >= 2:
            var unquoted = String(p[byte = 1 : p.byte_length() - 1])
            p = unquoted^
        if p.byte_length() > 0:
            out.append(interner.intern(p))
    return out^
