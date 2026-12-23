"""Unit tests for mo_check.mojoc.dialects (dialects, 15 ODS schemas, ASM fallback, 01 IR lowering)."""

from std.collections import ImmSpan, List
from std.os import remove
from std.os.path import isfile
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    parse_filter_arg,
)
from mo_check.ir.decls import DeclId, TypeConvention
from mo_check.ir.ids import ModuleId, ParamExprId, TraitRefId, TypeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.origins import OriginArena, OriginMutability
from mo_check.ir.param_expr import (
    PValue,
    ParamExprNode,
    ParamExprStore,
    ParamOpCode,
    ReflectOpKind,
)
from mo_check.ir.traits_ir import ConstraintArena, TraitRefArena
from mo_check.ir.types import (
    ArgConvention,
    PassingKind,
    TypeArena,
    TypeKind,
)
from mo_check.mojoc.dialects import (
    DIALECT_ASM,
    DIALECT_BUILTIN,
    DIALECT_CO,
    DIALECT_INTERP,
    DIALECT_KGEN,
    DIALECT_LIT,
    DIALECT_M,
    DIALECT_POP,
    MOJOC_CHECKSUM_1_3_0_RELEASE,
    MOJOC_CHECKSUM_2026_11,
    MOJOC_CHECKSUM_2026_12_10_ACTIVE,
    MOJOC_CHECKSUM_2026_12_10_SYNTH,
    DialectDecoderCache,
    LitFnProps,
    LitPackageProps,
    LitStructDeclProps,
    LitStructFieldProps,
    LitTraitDeclProps,
    MojocSchemaProfile,
    MojocSymbolResolver,
    NoopSymbolResolver,
    lower_attr_to_origin,
    lower_attr_to_param_expr,
    lower_type_to_type_id,
    map_lit_type_convention,
    map_lowered_arg_convention,
    map_passing_kind,
    map_poc_opcode,
)
from mo_check.mojoc.mlir_bytecode import (
    SEC_ATTR_TYPE,
    SEC_ATTR_TYPE_OFFSET,
    SEC_DIALECT,
    SEC_DIALECT_VERSIONS,
    SEC_IR,
    SEC_PROPERTIES,
    SEC_STRING,
    ByteSpanCursor,
    MLIRBytecodeFile,
)
from mo_check.mojoc.mpkg import (
    MojoVersion,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
    load_mpkg_mlir_buffer,
)


def _enc_varint(mut buf: List[UInt8], v: UInt64):
    if v < 128:
        buf.append(UInt8((v << 1) | 1))
        return
    if v < (UInt64(1) << 14):
        var raw = (v << 2) | 2
        buf.append(UInt8(raw & 0xFF))
        buf.append(UInt8((raw >> 8) & 0xFF))
        return
    buf.append(0)
    for i in range(8):
        buf.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


def _enc_flag(mut buf: List[UInt8], v: UInt64, flag: Bool):
    _enc_varint(buf, (v << 1) | UInt64(1 if flag else 0))


def _cstr(mut buf: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])
    buf.append(0)


def _sec(mut buf: List[UInt8], sid: UInt8, pay: List[UInt8]):
    buf.append(sid)
    _enc_varint(buf, UInt64(len(pay)))
    for i in range(len(pay)):
        buf.append(pay[i])


def test_enum_and_poc_mappings() raises:
    assert_true(map_lit_type_convention(0) == TypeConvention.memory_only)
    assert_true(map_lit_type_convention(1) == TypeConvention.register_passable)
    assert_true(
        map_lit_type_convention(2) == TypeConvention.register_passable_trivial
    )
    assert_true(map_lit_type_convention(3) == TypeConvention.memory_only)
    with assert_raises(contains="invalid LIT_TypeConvention"):
        _ = map_lit_type_convention(4)

    assert_true(map_poc_opcode(3, True) == ParamOpCode.logical_and)
    assert_true(map_poc_opcode(3, False) == ParamOpCode.bit_and)
    assert_true(map_poc_opcode(4, True) == ParamOpCode.logical_or)
    assert_true(map_poc_opcode(4, False) == ParamOpCode.bit_or)
    assert_true(map_poc_opcode(16, False) == ParamOpCode.select)
    assert_true(map_poc_opcode(50, False) == ParamOpCode.rem_u)

    assert_equal(Int(map_lowered_arg_convention(8) == .out), 1)
    assert_equal(Int(map_passing_kind(0, 2, True) == .variadic_types), 1)
    assert_equal(Int(map_passing_kind(0, 1, False) == .variadic_vals), 1)
    assert_equal(Int(map_passing_kind(4, 0, False) == .infer_only), 1)


def test_synthetic_dialect_decode_asm_fallback_and_ods_props() raises:
    # Build minimal MLIR24 stream testing builtin, lit, kgen, M.TargetInfoAttr, ASM fallback, and ODS properties
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = [
        "builtin",
        "lit",
        "kgen",
        "M",
        "module",
        "aarch64-apple-macosx",
        "arm64",
        "",
        "none",
        "hello",
    ]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 4)  # builtin, lit, kgen, M
    for i in range(4):
        _enc_flag(s1, UInt64(i), False)
    _enc_varint(s1, 1)  # 1 op
    _enc_varint(s1, 0)
    _enc_varint(s1, 1)
    _enc_flag(s1, 4, True)
    _sec(stream, SEC_DIALECT, s1)

    # Attrs:
    # 0 (builtin): StringAttr("hello" = str 9)
    # 1 (kgen): DTypeConstantAttr(4 = UInt8)
    # 2 (kgen): WrappedParamOperatorAttr(POC=3 (And), [attr 0, attr 0], type=type 0 (i1))
    # 3 (M): TargetInfoAttr
    # 4 (ASM): "#hlcf.unroll_level<2>\0"
    var s2 = List[UInt8]()
    var attr_sizes = List[Tuple[Int, Int, Bool]]()

    # Attr 0: builtin StringAttr
    var p0 = len(s2)
    _enc_varint(s2, 2)
    _enc_varint(s2, 9)
    attr_sizes.append((0, len(s2) - p0, True))

    # Attr 1: kgen DTypeConstantAttr(4)
    var p1 = len(s2)
    _enc_varint(s2, 18)
    s2.append(4)
    attr_sizes.append((2, len(s2) - p1, True))

    # Attr 2: kgen WrappedParamOperatorAttr(POC=3, [1, 1], i1)
    var p2 = len(s2)
    _enc_varint(s2, 30)
    _enc_varint(s2, 3)  # POC::And
    _enc_varint(s2, 2)
    _enc_varint(s2, 1)
    _enc_varint(s2, 1)
    _enc_varint(s2, 0)  # type 0 = i1
    attr_sizes.append((2, len(s2) - p2, True))

    # Attr 3: M.TargetInfoAttr
    var p3 = len(s2)
    _enc_varint(s2, 6)
    _enc_varint(s2, 5)  # triple
    _enc_varint(s2, 6)  # arch
    _enc_varint(s2, 7)  # stdlib_plugin
    _enc_flag(s2, 0, False)  # opaque_plugin absent
    _enc_varint(s2, 7)  # features
    _enc_varint(s2, 7)  # data_layout
    _enc_varint(s2, 8)  # reloc
    _enc_varint(s2, 256)  # simd_bit_width (SignedVarInt(128))
    s2.append(1)  # index_bit_width present (APInt(1))
    _enc_varint(s2, 64)  # 64
    _enc_varint(s2, 7)  # tune_cpu
    _enc_varint(s2, 7)  # accel_arch
    _enc_varint(s2, 7)  # abi
    attr_sizes.append((3, len(s2) - p3, True))

    # Attr 4: ASM #hlcf.unroll_level<2>
    var p4 = len(s2)
    _cstr(s2, "#hlcf.unroll_level<2>")
    attr_sizes.append((0, len(s2) - p4, False))

    # Types:
    # 0 (builtin): IntegerType(width=1, sign=0)
    # 1 (ASM): !kgen.func_gen_type_builder<a, b, c, d, e, f>
    # 2 (ASM): !lit.module<@std>
    var type_sizes = List[Tuple[Int, Int, Bool]]()
    var t0 = len(s2)
    _enc_varint(s2, 0)  # IntegerType
    _enc_varint(s2, 1 << 2)  # width=1, sign=0
    type_sizes.append((0, len(s2) - t0, True))

    var t1 = len(s2)
    _cstr(s2, "!kgen.func_gen_type_builder<a, b, c, d, e, f>")
    type_sizes.append((2, len(s2) - t1, False))

    var t2 = len(s2)
    _cstr(s2, "!lit.module<@std>")
    type_sizes.append((1, len(s2) - t2, False))

    _sec(stream, SEC_ATTR_TYPE, s2)

    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_sizes)))
    _enc_varint(s3, UInt64(len(type_sizes)))
    for i in range(len(attr_sizes)):
        _enc_varint(s3, UInt64(attr_sizes[i][0]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(attr_sizes[i][1]), attr_sizes[i][2])
    for i in range(len(type_sizes)):
        _enc_varint(s3, UInt64(type_sizes[i][0]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(type_sizes[i][1]), type_sizes[i][2])
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    # Properties:
    # 0: lit.fn with missing optional sym_name!
    # 1: lit.trait.decl with convention=3 (Unspecified -> memory_only)
    var prop0 = List[UInt8]()
    _enc_varint(prop0, 0)  # [req] decorators
    for _ in range(4):
        _enc_flag(prop0, 0, False)
    _enc_varint(prop0, 0)  # [req] exportKind
    for _ in range(3):
        _enc_flag(prop0, 0, False)
    _enc_varint(prop0, 0)  # [req] funcTypeGenerator
    _enc_varint(prop0, 0)  # [req] functionType
    for _ in range(3):
        _enc_flag(prop0, 0, False)
    _enc_varint(prop0, 0)  # [req] inlineLevel
    for _ in range(4):
        _enc_flag(prop0, 0, False)
    _enc_varint(prop0, 0)  # [req] params
    for _ in range(4):
        _enc_flag(prop0, 0, False)
    _enc_flag(prop0, 0, False)  # [opt] sym_name ABSENT!
    for _ in range(4):
        _enc_flag(prop0, 0, False)

    var prop1 = List[UInt8]()
    _enc_varint(prop1, 0)  # [req] canonicalTrait
    for _ in range(5):
        _enc_flag(prop1, 0, False)
    _enc_varint(prop1, 0)  # [req] params
    _enc_varint(prop1, 0)  # [req] signature
    for _ in range(2):
        _enc_flag(prop1, 0, False)
    _enc_varint(prop1, 0)  # [req] sym_name
    for _ in range(2):
        _enc_flag(prop1, 0, False)
    _enc_varint(prop1, 3)  # convention=3 (Unspecified)

    var s8 = List[UInt8]()
    _enc_varint(s8, 2)
    _enc_varint(s8, UInt64(len(prop0)))
    for i in range(len(prop0)):
        s8.append(prop0[i])
    _enc_varint(s8, UInt64(len(prop1)))
    for i in range(len(prop1)):
        s8.append(prop1[i])
    _sec(stream, SEC_PROPERTIES, s8)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    cache.decode_all(bc, interner)

    assert_equal(cache.attrs[0].dialect_code, DIALECT_BUILTIN)
    assert_equal(interner.resolve(cache.attrs[0].str_sym), "hello")
    assert_equal(cache.attrs[1].dialect_code, DIALECT_KGEN)
    assert_equal(cache.attrs[1].int_val0, Int64(4))
    assert_equal(cache.attrs[3].dialect_code, DIALECT_M)
    assert_equal(
        interner.resolve(cache.attrs[3].str_sym), "aarch64-apple-macosx"
    )
    assert_equal(cache.attrs[3].int_val1, Int64(64))
    assert_equal(cache.attrs[4].dialect_code, DIALECT_ASM)
    assert_equal(
        interner.resolve(cache.attrs[4].str_sym), "#hlcf.unroll_level<2>"
    )

    # Lower into 01 IR arenas
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var resolver = NoopSymbolResolver()

    var t_fg = lower_type_to_type_id(
        cache,
        bc,
        1,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    var is_fg = False
    if case .func_gen_type_builder(_, _, _, _, _, _) = types.get(t_fg).kind:
        is_fg = True
    assert_true(is_fg)
    var t_mod = lower_type_to_type_id(
        cache,
        bc,
        2,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    var is_mod = False
    if case .module_type(_) = types.get(t_mod).kind:
        is_mod = True
    assert_true(is_mod)

    var pid_and = lower_attr_to_param_expr(
        cache,
        bc,
        2,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .param_op(op, _, _) = param_exprs.get(pid_and):
        assert_true(op == ParamOpCode.logical_and)
    else:
        assert_true(False)

    # ODS properties checks
    var c0 = bc.prop_cursor(0)
    var fn_p = LitFnProps.read(c0)
    assert_equal(fn_p.sym_name, Int32(-1))

    var c1 = bc.prop_cursor(1)
    var tr_p = LitTraitDeclProps.read(c1)
    assert_true(tr_p.convention == TypeConvention.memory_only)


struct _MockDialectResolver(MojocSymbolResolver):
    var target_decl: DeclId
    var trait_decl: DeclId
    var witness_decl: DeclId

    def __init__(
        out self, target_decl: DeclId, trait_decl: DeclId, witness_decl: DeclId
    ):
        self.target_decl = target_decl
        self.trait_decl = trait_decl
        self.witness_decl = witness_decl

    def resolve_symbol_ref(mut self, parts: ImmSpan[UInt32, _]) -> DeclId:
        if len(parts) > 0:
            return self.trait_decl if len(parts) == 1 else self.target_decl
        return DeclId.INVALID

    def resolve_module_ref(mut self, parts: ImmSpan[UInt32, _]) -> ModuleId:
        return ModuleId.INVALID

    def resolve_param_decl_ref(mut self, name_sym: UInt32) -> DeclId:
        return DeclId.INVALID

    def resolve_trait_witness(
        mut self, trait_decl: DeclId, witness_sym: UInt32
    ) -> DeclId:
        if trait_decl == self.trait_decl:
            return self.witness_decl
        return DeclId.INVALID

    def lookup_trait_signature_type(
        mut self, trait_decl: DeclId
    ) -> Optional[TypeId]:
        return None

    def is_unresolved_trait_decl(self, trait_decl: DeclId) -> Bool:
        return False


def test_incomplete_decl_not_poison_cached() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = ["builtin", "lit", "pkg", "Target"]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 2)
    _enc_flag(s1, 0, False)
    _enc_flag(s1, 1, False)
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    var a0 = List[UInt8]()
    _enc_varint(a0, 2)
    _enc_varint(a0, 2)  # builtin.StringAttr("pkg")
    var a1 = List[UInt8]()
    _enc_varint(a1, 2)
    _enc_varint(a1, 3)  # builtin.StringAttr("Target")
    var a2 = List[UInt8]()
    _enc_varint(a2, 4)
    _enc_varint(a2, 1)  # builtin.FlatSymbolRefAttr(@Target)
    var a3 = List[UInt8]()
    _enc_varint(a3, 5)
    _enc_varint(a3, 0)  # root="pkg"
    _enc_varint(a3, 1)
    _enc_varint(a3, 2)  # nested=[@Target]

    var t0 = List[UInt8]()
    _enc_varint(t0, 4)
    _enc_varint(t0, 3)  # lit.StructType(sym=a3)
    _enc_varint(t0, 0)  # 0 params

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, 4)  # 4 attrs
    _enc_varint(s3, 1)  # 1 type
    _enc_varint(s3, 0)
    _enc_varint(s3, 4)
    var attr_blobs: List[List[UInt8]] = [a0^, a1^, a2^, a3^]
    for bi in range(len(attr_blobs)):
        ref b = attr_blobs[bi]
        _enc_flag(s3, UInt64(len(b)), True)
        for j in range(len(b)):
            s2.append(b[j])
    _enc_varint(s3, 1)
    _enc_varint(s3, 1)
    _enc_flag(s3, UInt64(len(t0)), True)
    for j in range(len(t0)):
        s2.append(t0[j])
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    # Step 1: lower when symbol unresolved -> must NOT poison-cache DeclId.INVALID
    var noop = NoopSymbolResolver()
    var tid_unresolved = lower_type_to_type_id(
        cache,
        bc,
        0,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        noop,
    )
    if case .struct_type(d0, _) = types.get(tid_unresolved).kind:
        assert_false(d0.is_valid())
    else:
        assert_true(False)
    assert_false(0 in cache.lowered_types)

    # Step 2: lower once symbol resolves -> must succeed AND now populate cache
    var mock = _MockDialectResolver(DeclId(42), DeclId(7), DeclId(9))
    var tid_resolved = lower_type_to_type_id(
        cache,
        bc,
        0,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        mock,
    )
    if case .struct_type(d1, _) = types.get(tid_resolved).kind:
        assert_equal(d1, DeclId(42))
    else:
        assert_true(False)
    assert_true(0 in cache.lowered_types)


def test_kgen_func_type_by_ref_struct_instance_bind_mask_and_attrs() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = [
        "builtin",
        "lit",
        "kgen",
        "pop",
        "std::MyStruct",
        "MyTrait",
        "MyGen",
        "witness_fn",
        "out_arg",
    ]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 4)
    _enc_flag(s1, 0, False)  # builtin
    _enc_flag(s1, 1, False)  # lit
    _enc_flag(s1, 2, False)  # kgen
    _enc_flag(s1, 3, False)  # pop
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    var attr_blobs = List[List[UInt8]]()
    var attr_dialects = List[Int]()

    def _add_attr(
        mut blobs: List[List[UInt8]],
        mut dlist: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dlist.append(d)
        return idx

    # Pre-declare type indices:
    # t0: kgen.none (kgen tag 11)
    # t1: builtin i1 (builtin tag 0, (1<<2)=4)
    # t2: builtin i64 (builtin tag 0, (64<<2)=256)
    # t3: kgen.string (kgen tag 5)
    # t4: lit.origin<false> (lit tag 7, attr=a6 (i1=0))
    # t5: lit.origin_set (lit tag 8)
    # t6: lit.ref<t3, a8(any), a9(0)> (lit tag 9)
    # t7: builtin.FunctionType([t6], [t0]) (builtin tag 2)
    # t8: kgen.FuncType(t7, a12(meta), a14(pogs)) (kgen tag 7)
    # t9: kgen.StructInstanceType(name=a0, ...) (kgen tag 15)
    # t10: kgen.simd<a17(1), a18(si8)> (kgen tag 20)
    # t11: kgen.simd<a19(2), a20(bool)> (kgen tag 20)
    # t12: kgen.struct<a21([]), a6(0), a9(0)> (kgen tag 14)
    # t13: kgen.variant<a21([])> (kgen tag 16)

    # a0: builtin StringAttr("std::MyStruct")
    var b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 4)
    var a0 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a1: builtin StringAttr("MyTrait")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 5)
    var a1 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a2: builtin StringAttr("MyGen")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 6)
    var a2 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a3: builtin StringAttr("witness_fn")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 7)
    var a3 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a4: builtin StringAttr("out_arg")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 8)
    var a4 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a5: builtin TypeAttr(t0)
    b = List[UInt8]()
    _enc_varint(b, 6)
    _enc_varint(b, 0)
    _ = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a6: builtin IntegerAttr(t1=i1, 0)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 1)
    b.append(0)
    var a6 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a7: builtin IntegerAttr(t1=i1, 1)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 1)
    b.append(1)
    var a7 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a8: lit.AnyOriginAttr(t4)
    b = List[UInt8]()
    _enc_varint(b, 9)
    _enc_varint(b, 4)
    var a8 = _add_attr(attr_blobs, attr_dialects, 1, b)
    # a9: builtin IntegerAttr(t2=i64, 0)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 2)
    _enc_varint(b, 0)
    var a9 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a10: lit.WrappedOriginSetAttr([a8], t5)
    b = List[UInt8]()
    _enc_varint(b, 15)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a8))
    _enc_varint(b, 5)
    var a10 = _add_attr(attr_blobs, attr_dialects, 1, b)
    # a11: lit.FnOriginMetadataAttr(num_imp=0, cap_origins=a10, dio=False, noa=0, access_sets=[])
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, 0)
    _enc_varint(b, UInt64(a10))
    b.append(0)
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    var a11 = _add_attr(attr_blobs, attr_dialects, 1, b)
    # a12: kgen.FnMetadataAttr(convs=[8], effects=32, orig=a11)
    b = List[UInt8]()
    _enc_varint(b, 75)
    _enc_varint(b, 1)
    _enc_varint(b, 8)
    _enc_varint(b, 32)
    _enc_flag(b, UInt64(a11), True)
    var a12 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a13: kgen.PogMetadataAttr(name=a4, passing=0, variadic=0, has_def=False)
    b = List[UInt8]()
    _enc_varint(b, 70)
    _enc_varint(b, UInt64(a4))
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    _enc_flag(b, 0, False)
    var a13 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a14: kgen.PogListAttr(pogs=[a13], bodyConstraints=[])
    b = List[UInt8]()
    _enc_varint(b, 71)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a13))
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    var a14 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a15: kgen.UnknownAttr(t0)
    b = List[UInt8]()
    _enc_varint(b, 10)
    _enc_varint(b, 0)
    var a15 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a16: pop.FloatLiteralAttr(kind=a_flk(normal), has_num=True, nw=3, num=2, dw=2, den=1) -> 2.0
    b = List[UInt8]()
    _enc_varint(b, 11)
    _enc_varint(b, 40)
    _enc_flag(b, 3, True)
    b.append(2)
    _enc_varint(b, 2)
    b.append(1)
    var a16 = _add_attr(attr_blobs, attr_dialects, 3, b)
    # a17: builtin IntegerAttr(t2=i64, 1)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 2)
    _enc_varint(b, 2)  # signed varint 1 -> 2
    var a17 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a18: kgen.DTypeConstantAttr(si8 = 0x87 = 135)
    b = List[UInt8]()
    _enc_varint(b, 18)
    b.append(135)
    var a18 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a19: builtin IntegerAttr(t2=i64, 2)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 2)
    _enc_varint(b, 4)  # signed varint 2 -> 4
    var a19 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a20: kgen.DTypeConstantAttr(kBool = 1)
    b = List[UInt8]()
    _enc_varint(b, 18)
    b.append(1)
    var a20 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a21: kgen.ParamListAttr([], type=t0)
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    var a21 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a22: kgen.SugarAttr(kind=0, has_member=False, sugared=a15, expanded=a16)
    b = List[UInt8]()
    _enc_varint(b, 40)
    _enc_varint(b, 0)
    _enc_flag(b, 0, False)
    _enc_varint(b, UInt64(a15))
    _enc_varint(b, UInt64(a16))
    var a22 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a23: kgen.SIMDAttr(1 lane si8: -2 = 0xFE, type=t10)
    b = List[UInt8]()
    _enc_varint(b, 68)
    _enc_varint(b, 1)
    _enc_varint(b, 135)  # si8
    _enc_varint(b, 8)
    b.append(0xFE)
    _enc_varint(b, 10)
    var a23 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a24: kgen.SIMDAttr(2 lanes bool: [1, 0], type=t11)
    b = List[UInt8]()
    _enc_varint(b, 68)
    _enc_varint(b, 2)
    _enc_varint(b, 1)
    _enc_varint(b, 1)
    b.append(1)
    _enc_varint(b, 1)
    _enc_varint(b, 1)
    b.append(0)
    _enc_varint(b, 11)
    var a24 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a25: kgen.SIMDSplatAttr(arg=a7, type=t11)
    b = List[UInt8]()
    _enc_varint(b, 69)
    _enc_varint(b, UInt64(a7))
    _enc_varint(b, 11)
    var a25 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # FlatSymbolRefAttr(a1) for MyTrait, FlatSymbolRefAttr(a2) for MyGen, SymbolRefAttr for 2-part @MyTrait::@MyGen -> target_decl
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a1))
    var a_sym_trait = _add_attr(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a2))
    var a_sym_gen = _add_attr(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 5)
    _enc_varint(b, UInt64(a0))
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a_sym_gen))
    var a_sym_inst = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a26: kgen.TraitSymbolAttr(sym=a_sym_trait, params=[])
    b = List[UInt8]()
    _enc_varint(b, 76)
    _enc_varint(b, UInt64(a_sym_trait))
    _enc_varint(b, 0)
    var a26 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a27: kgen.GetWitnessAttr(typeVal=a15, traitSym=a26, witnessName=a3, type=t0)
    b = List[UInt8]()
    _enc_varint(b, 27)
    _enc_varint(b, UInt64(a15))
    _enc_varint(b, UInt64(a26))
    _enc_varint(b, UInt64(a3))
    _enc_varint(b, 0)
    var a27 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a28: kgen.GetTypeNameAttr(typeVal=a15, qualified=a7, type=t3)
    b = List[UInt8]()
    _enc_varint(b, 53)
    _enc_varint(b, UInt64(a15))
    _enc_varint(b, UInt64(a7))
    _enc_varint(b, 3)
    var a28 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a29: kgen.StructAttr(values=[a23], type=t12)
    b = List[UInt8]()
    _enc_varint(b, 24)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a23))
    _enc_varint(b, 12)
    var a29 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a30: kgen.WrappedStructExtractAttr(sv=a29, fieldNo=a9, type=t10)
    b = List[UInt8]()
    _enc_varint(b, 25)
    _enc_varint(b, UInt64(a29))
    _enc_varint(b, UInt64(a9))
    _enc_varint(b, 10)
    var a30 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a31: kgen.VariantAttr(val=a23, index=1, type=t13)
    b = List[UInt8]()
    _enc_varint(b, 28)
    _enc_varint(b, UInt64(a23))
    _enc_varint(b, 1)
    _enc_varint(b, 13)
    var a31 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a32: kgen.TypeGeneratorRefAttr(sym=a_sym_gen, params=[], type=t0)
    b = List[UInt8]()
    _enc_varint(b, 16)
    _enc_varint(b, UInt64(a_sym_gen))
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    var a32 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a33: kgen.TypeInstanceRefAttr(sym=a_sym_inst, type=t0)
    b = List[UInt8]()
    _enc_varint(b, 17)
    _enc_varint(b, UInt64(a_sym_inst))
    _enc_varint(b, 0)
    var a33 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a34: builtin.DenseArrayAttr(t1=i1, sz=3, blob=[1,0,1])
    b = List[UInt8]()
    _enc_varint(b, 17)
    _enc_varint(b, 1)
    _enc_varint(b, 3)
    _enc_varint(b, 3)
    b.append(1)
    b.append(0)
    b.append(1)
    var a34 = _add_attr(attr_blobs, attr_dialects, 0, b)
    # a35: kgen.ParamsBindingArrayAttr(boundMask=a34, boundValues=[a23, a16])
    b = List[UInt8]()
    _enc_varint(b, 83)
    _enc_varint(b, UInt64(a34))
    _enc_varint(b, 2)
    _enc_varint(b, UInt64(a23))
    _enc_varint(b, UInt64(a16))
    var a35 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a36: kgen.BindParamsAttr(gen=a32, bindings=a35, has_discharged=False, type=t0)
    b = List[UInt8]()
    _enc_varint(b, 15)
    _enc_varint(b, UInt64(a32))
    _enc_varint(b, UInt64(a35))
    _enc_flag(b, 0, False)
    _enc_varint(b, 0)
    var a36 = _add_attr(attr_blobs, attr_dialects, 2, b)
    # a_flk (idx 40): pop.float_literal_kind(normal = 0) (tag 7)
    b = List[UInt8]()
    _enc_varint(b, 7)
    _enc_varint(b, 0)
    var a_flk = _add_attr(attr_blobs, attr_dialects, 3, b)
    assert_equal(a_flk, 40)

    var type_blobs = List[List[UInt8]]()
    var type_dialects = List[Int]()

    def _add_type(
        mut blobs: List[List[UInt8]],
        mut dlist: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dlist.append(d)
        return idx

    # t0: kgen.none (tag 11)
    b = List[UInt8]()
    _enc_varint(b, 11)
    _ = _add_type(type_blobs, type_dialects, 2, b)
    # t1: builtin i1
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, 4)
    _ = _add_type(type_blobs, type_dialects, 0, b)
    # t2: builtin i64
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, 256)
    _ = _add_type(type_blobs, type_dialects, 0, b)
    # t3: kgen.string (tag 5)
    b = List[UInt8]()
    _enc_varint(b, 5)
    _ = _add_type(type_blobs, type_dialects, 2, b)
    # t4: lit.origin<a6> (tag 7)
    b = List[UInt8]()
    _enc_varint(b, 7)
    _enc_varint(b, UInt64(a6))
    _ = _add_type(type_blobs, type_dialects, 1, b)
    # t5: lit.origin_set (tag 8)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _ = _add_type(type_blobs, type_dialects, 1, b)
    # t6: lit.ref<t3, a8, a9> (tag 9)
    b = List[UInt8]()
    _enc_varint(b, 9)
    _enc_varint(b, 3)
    _enc_varint(b, UInt64(a8))
    _enc_varint(b, UInt64(a9))
    _ = _add_type(type_blobs, type_dialects, 1, b)
    # t7: builtin.FunctionType([t6], [t0]) (tag 2)
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 1)
    _enc_varint(b, 6)
    _enc_varint(b, 1)
    _enc_varint(b, 0)
    _ = _add_type(type_blobs, type_dialects, 0, b)
    # t8: kgen.FuncType(t7, a12, a14) (tag 7)
    b = List[UInt8]()
    _enc_varint(b, 7)
    _enc_varint(b, 7)
    _enc_varint(b, UInt64(a12))
    _enc_varint(b, UInt64(a14))
    _ = _add_type(type_blobs, type_dialects, 2, b)
    # t9: kgen.StructInstanceType(name=a0, paramNames=[], paramValues=[], fields=[], isMemOnly=a6) (tag 15)
    b = List[UInt8]()
    _enc_varint(b, 15)
    _enc_varint(b, UInt64(a0))
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    _enc_varint(b, UInt64(a6))
    _ = _add_type(type_blobs, type_dialects, 2, b)
    # t10: kgen.simd<a17, a18> (tag 20)
    b = List[UInt8]()
    _enc_varint(b, 20)
    _enc_varint(b, UInt64(a17))
    _enc_varint(b, UInt64(a18))
    _ = _add_type(type_blobs, type_dialects, 2, b)
    # t11: kgen.simd<a19, a20> (tag 20)
    b = List[UInt8]()
    _enc_varint(b, 20)
    _enc_varint(b, UInt64(a19))
    _enc_varint(b, UInt64(a20))
    _ = _add_type(type_blobs, type_dialects, 2, b)
    # t12: kgen.struct<a21, a6, a9, 0> (tag 14)
    b = List[UInt8]()
    _enc_varint(b, 14)
    _enc_varint(b, UInt64(a21))
    _enc_varint(b, UInt64(a6))
    _enc_varint(b, UInt64(a9))
    _enc_varint(b, 0)
    _ = _add_type(type_blobs, type_dialects, 2, b)
    # t13: kgen.variant<a21> (tag 16)
    b = List[UInt8]()
    _enc_varint(b, 16)
    _enc_varint(b, UInt64(a21))
    _ = _add_type(type_blobs, type_dialects, 2, b)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_blobs)))
    _enc_varint(s3, UInt64(len(type_blobs)))
    for ai in range(len(attr_blobs)):
        _enc_varint(s3, UInt64(attr_dialects[ai]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(attr_blobs[ai])), True)
        for j in range(len(attr_blobs[ai])):
            s2.append(attr_blobs[ai][j])
    for ti in range(len(type_blobs)):
        _enc_varint(s3, UInt64(type_dialects[ti]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(type_blobs[ti])), True)
        for j in range(len(type_blobs[ti])):
            s2.append(type_blobs[ti][j])
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var resolver = _MockDialectResolver(DeclId(77), DeclId(11), DeclId(12))

    # 1. KGEN::FuncType by_ref_result & capture_origins & is_thin
    var fn_tid = lower_type_to_type_id(
        cache,
        bc,
        8,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .fn_type(_, ap, ret, midx) = types.get(fn_tid).kind:
        var ret_tid = ret
        var ap_span = ap
        var m_idx = midx
        var str_tid = types.string_type()
        assert_equal(ret_tid, str_tid)
        var apv = types.fn_param_slice_view(ap_span)
        assert_equal(len(apv), 1)
        assert_true(apv[0].convention == ArgConvention.out)
        var meta = types.fn_metadata(m_idx)
        assert_equal(meta.named_out_arg_idx, Int16(0))
        assert_false(meta.is_thin)
        assert_false(meta.capture_origins.is_empty())
    else:
        assert_true(False)

    # 2. KGEN::StructInstanceType -> TypeKind.struct_type(DeclId(77), ...)
    var si_tid = lower_type_to_type_id(
        cache,
        bc,
        9,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .struct_type(sd, _) = types.get(si_tid).kind:
        assert_equal(sd, DeclId(77))
    else:
        assert_true(False)

    # 3. UnknownAttr -> ParamExprNode.type_param (NOT singleton_val)
    var unk_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a15,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .type_param(_, _) = param_exprs.get(unk_pid):
        pass
    else:
        assert_true(False)

    # 4. SugarAttr unwraps expanded (POP::FloatLiteralAttr -> float_val)
    var sug_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a22,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(spv) = param_exprs.get(sug_pid):
        if case .float_val(bits, _) = spv:
            assert_equal(bits, UInt64(0x4000_0000_0000_0000))
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 5. SIMDAttr (1-lane signed -2, 2-lane bool) & SIMDSplatAttr
    var s1_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a23,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(s1pv) = param_exprs.get(s1_pid):
        if case .int_val(iv, _) = s1pv:
            assert_equal(iv, Int64(-2))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var s2_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a24,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(s2pv) = param_exprs.get(s2_pid):
        if case .simd_val(lanes_span, _) = s2pv:
            assert_equal(lanes_span.count, UInt32(2))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var splat_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a25,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(sp_pv) = param_exprs.get(splat_pid):
        if case .simd_val(_, _) = sp_pv:
            pass
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 6. GetWitnessAttr, GetTypeNameAttr, StructAttr, WrappedStructExtractAttr, VariantAttr
    var gw_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a27,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .get_witness(_, tr_id, md, _) = param_exprs.get(gw_pid):
        assert_equal(traits.get(tr_id).decl, DeclId(11))
        assert_equal(md, DeclId(12))
    else:
        assert_true(False)

    var gtn_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a28,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .reflect_query(rk, _, aux, _, _) = param_exprs.get(gtn_pid):
        assert_true(rk == ReflectOpKind.type_name)
        assert_equal(aux, UInt32(1))
    else:
        assert_true(False)

    var wse_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a30,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .struct_extract(_, fidx, _) = param_exprs.get(wse_pid):
        assert_equal(fidx, UInt32(0))
    else:
        assert_true(False)

    var var_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a31,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(vpv) = param_exprs.get(var_pid):
        if case .enum_val(_, vidx, _) = vpv:
            assert_equal(vidx, UInt32(1))
        else:
            assert_true(False)
    else:
        assert_true(False)

    # 7. BindParamsAttr.boundMask ([True, False, True]) & TypeGeneratorRef / TypeInstanceRef
    var tir_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a33,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(tpv) = param_exprs.get(tir_pid):
        if case .type_val(st_tid) = tpv:
            if case .struct_type(sd, _) = types.get(st_tid).kind:
                assert_equal(sd, DeclId(77))
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)

    var bp_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a36,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .bind_params(_, mask_span, val_span) = param_exprs.get(bp_pid):
        assert_equal(mask_span.count, UInt32(3))
        assert_equal(val_span.count, UInt32(2))
        var mview = param_exprs.args_view(mask_span)
        var expected_bits: List[Bool] = [True, False, True]
        for mi in range(3):
            if case .value(mpv) = param_exprs.get(mview[mi]):
                if case .bool_val(mb) = mpv:
                    assert_equal(mb, expected_bits[mi])
                else:
                    assert_true(False)
            else:
                assert_true(False)
    else:
        assert_true(False)


struct _ScopedParamResolver(MojocSymbolResolver):
    var anytype_sym: UInt32
    var equatable_sym: UInt32
    var param_decl: DeclId

    def __init__(
        out self, anytype_sym: UInt32, equatable_sym: UInt32, param_decl: DeclId
    ):
        self.anytype_sym = anytype_sym
        self.equatable_sym = equatable_sym
        self.param_decl = param_decl

    def resolve_symbol_ref(mut self, parts: ImmSpan[UInt32, _]) -> DeclId:
        if len(parts) > 0:
            var leaf = parts[len(parts) - 1]
            if leaf == self.anytype_sym:
                return DeclId(10)
            if leaf == self.equatable_sym:
                return DeclId(11)
        return DeclId.INVALID

    def resolve_module_ref(mut self, parts: ImmSpan[UInt32, _]) -> ModuleId:
        return ModuleId.INVALID

    def resolve_param_decl_ref(mut self, name_sym: UInt32) -> DeclId:
        return self.param_decl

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


def test_trait_intersection_param_decl_no_alias_and_pop_attrs() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = [
        "builtin",
        "lit",
        "kgen",
        "pop",
        "AnyType",
        "Equatable",
        "T",
    ]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 4)
    _enc_flag(s1, 0, False)
    _enc_flag(s1, 1, False)
    _enc_flag(s1, 2, False)
    _enc_flag(s1, 3, False)
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    var attr_blobs = List[List[UInt8]]()
    var attr_dialects = List[Int]()

    def _add_a(
        mut blobs: List[List[UInt8]],
        mut dlist: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dlist.append(d)
        return idx

    # a0..a2: StringAttr("AnyType", "Equatable", "T")
    var b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 4)
    var a0 = _add_a(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 5)
    var a1 = _add_a(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 6)
    var a2 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a3, a4: FlatSymbolRefAttr
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a0))
    var a3 = _add_a(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a1))
    var a4 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a5, a6: kgen.TraitSymbolAttr(AnyType, Equatable)
    b = List[UInt8]()
    _enc_varint(b, 76)
    _enc_varint(b, UInt64(a3))
    _enc_varint(b, 0)
    var a5 = _add_a(attr_blobs, attr_dialects, 2, b)
    b = List[UInt8]()
    _enc_varint(b, 76)
    _enc_varint(b, UInt64(a4))
    _enc_varint(b, 0)
    var a6 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a7: kgen.ParamDeclRefAttr("T", t0=kgen.type) (tag 12)
    b = List[UInt8]()
    _enc_varint(b, 12)
    _enc_varint(b, UInt64(a2))
    _enc_varint(b, 0)
    var a7 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a8: kgen.WrappedTypeParamAttr(typeValue=t1, mlirType=t0, type=t0) (tag 14)
    b = List[UInt8]()
    _enc_varint(b, 14)
    _enc_varint(b, 1)
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    var a8 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a9: kgen.TypeConformsToTraitAttr(a7, a8) (tag 44)
    b = List[UInt8]()
    _enc_varint(b, 44)
    _enc_varint(b, UInt64(a7))
    _enc_varint(b, UInt64(a8))
    var a9 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a10: kgen.UpcastAttr(type=t1, input=a7) (tag 26)
    b = List[UInt8]()
    _enc_varint(b, 26)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a7))
    var a10 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a11: kgen.DowncastAttr(type=t1, input=a7) (tag 45)
    b = List[UInt8]()
    _enc_varint(b, 45)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a7))
    var a11 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a12: kgen.DTypeConstantAttr(kBool = 1) (tag 18)
    b = List[UInt8]()
    _enc_varint(b, 18)
    b.append(1)
    var a12 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a13: builtin.IntegerAttr(t2=i64, 1) (tag 8)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 2)
    _enc_varint(b, 2)
    var a13 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a14: pop.DTypeToUI8Attr(a12) (tag 16)
    b = List[UInt8]()
    _enc_varint(b, 16)
    _enc_varint(b, UInt64(a12))
    var a14 = _add_a(attr_blobs, attr_dialects, 3, b)
    # a15: pop.DTypeFromUI8Attr(a14) (tag 17)
    b = List[UInt8]()
    _enc_varint(b, 17)
    _enc_varint(b, UInt64(a14))
    var a15 = _add_a(attr_blobs, attr_dialects, 3, b)
    # a16: pop.CastAttr(a13, t2) (tag 15)
    b = List[UInt8]()
    _enc_varint(b, 15)
    _enc_varint(b, UInt64(a13))
    _enc_varint(b, 2)
    var a16 = _add_a(attr_blobs, attr_dialects, 3, b)
    # a17: kgen.WrappedParamOperatorAttr(poc=3, [a13, a13], t3=Scalar[bool])
    b = List[UInt8]()
    _enc_varint(b, 30)
    _enc_varint(b, 3)
    _enc_varint(b, 2)
    _enc_varint(b, UInt64(a13))
    _enc_varint(b, UInt64(a13))
    _enc_varint(b, 3)
    var a17 = _add_a(attr_blobs, attr_dialects, 2, b)
    # a18: builtin.IntegerAttr(t5=i1, 0)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 5)
    b.append(0)
    var a18 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a19: kgen.ParamDeclRefAttr("T", t4=lit.origin<a18>)
    b = List[UInt8]()
    _enc_varint(b, 12)
    _enc_varint(b, UInt64(a2))
    _enc_varint(b, 4)
    var a19 = _add_a(attr_blobs, attr_dialects, 2, b)

    var type_blobs = List[List[UInt8]]()
    var type_dialects = List[Int]()

    def _add_t(
        mut blobs: List[List[UInt8]],
        mut dlist: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dlist.append(d)
        return idx

    # t0: kgen.type (tag 3)
    b = List[UInt8]()
    _enc_varint(b, 3)
    _ = _add_t(type_blobs, type_dialects, 2, b)
    # t1: lit.TraitType([a5, a6], []) (tag 5)
    b = List[UInt8]()
    _enc_varint(b, 5)
    _enc_varint(b, 2)
    _enc_varint(b, UInt64(a5))
    _enc_varint(b, UInt64(a6))
    _enc_varint(b, 0)
    _ = _add_t(type_blobs, type_dialects, 1, b)
    # t2: builtin.i64
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, 256)
    _ = _add_t(type_blobs, type_dialects, 0, b)
    # t3: kgen.simd<a13(1), a12(kBool)> (Scalar[bool])
    b = List[UInt8]()
    _enc_varint(b, 20)
    _enc_varint(b, UInt64(a13))
    _enc_varint(b, UInt64(a12))
    _ = _add_t(type_blobs, type_dialects, 2, b)
    # t4: lit.origin<a18> (tag 7)
    b = List[UInt8]()
    _enc_varint(b, 7)
    _enc_varint(b, UInt64(a18))
    _ = _add_t(type_blobs, type_dialects, 1, b)
    # t5: builtin.i1
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, 4)
    _ = _add_t(type_blobs, type_dialects, 0, b)
    # t6: kgen.WrappedParamRefType(a7) (tag 0)
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, UInt64(a7))
    _ = _add_t(type_blobs, type_dialects, 2, b)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_blobs)))
    _enc_varint(s3, UInt64(len(type_blobs)))
    for ai in range(len(attr_blobs)):
        _enc_varint(s3, UInt64(attr_dialects[ai]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(attr_blobs[ai])), True)
        for j in range(len(attr_blobs[ai])):
            s2.append(attr_blobs[ai][j])
    for ti in range(len(type_blobs)):
        _enc_varint(s3, UInt64(type_dialects[ti]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(type_blobs[ti])), True)
        for j in range(len(type_blobs[ti])):
            s2.append(type_blobs[ti][j])
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    # Pre-register AnyType(10) and Equatable(11, canonical_ancestors=[AnyType])
    var any_sym = interner.intern("AnyType")
    var eq_sym = interner.intern("Equatable")
    var tr_any = traits.intern_simple(DeclId(10))
    var empty_p = List[TraitRefId]()
    var anc_eq: List[TraitRefId] = [tr_any]
    var tr_eq = traits.intern_trait_ref(
        DeclId(11),
        types.intern_param_slice(ImmSpan(List[ParamExprId]())),
        ImmSpan(empty_p),
        ImmSpan(anc_eq),
        False,
    )
    _ = tr_eq

    var r1 = _ScopedParamResolver(any_sym, eq_sym, DeclId(101))
    var r2 = _ScopedParamResolver(any_sym, eq_sym, DeclId(202))

    # 1. ConformsToTraitAttr + trait_intersection + no ParamDeclRefAttr aliasing
    var c1 = lower_attr_to_param_expr(
        cache,
        bc,
        a9,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r1,
    )
    var c2 = lower_attr_to_param_expr(
        cache,
        bc,
        a9,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r2,
    )
    if case .type_conforms_to_trait(tv1, tref1) = param_exprs.get(c1):
        assert_equal(traits.get(tref1).decl, DeclId(11))
        if case .param_decl_ref(pd1, _) = param_exprs.get(tv1):
            assert_equal(pd1, DeclId(101))
        else:
            assert_true(False)
    else:
        assert_true(False)
    if case .type_conforms_to_trait(tv2, tref2) = param_exprs.get(c2):
        assert_equal(traits.get(tref2).decl, DeclId(11))
        if case .param_decl_ref(pd2, _) = param_exprs.get(tv2):
            assert_equal(pd2, DeclId(202))
        else:
            assert_true(False)
    else:
        assert_true(False)
    assert_false(a7 in cache.lowered_exprs)
    assert_false(a9 in cache.lowered_exprs)

    # 2. UpcastAttr & DowncastAttr with trait_intersection
    var u1 = lower_attr_to_param_expr(
        cache,
        bc,
        a10,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r1,
    )
    if case .upcast(_, utref) = param_exprs.get(u1):
        assert_equal(traits.get(utref).decl, DeclId(11))
    else:
        assert_true(False)
    var d1 = lower_attr_to_param_expr(
        cache,
        bc,
        a11,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r2,
    )
    if case .downcast(_, dtref) = param_exprs.get(d1):
        assert_equal(traits.get(dtref).decl, DeclId(11))
    else:
        assert_true(False)
    assert_false(a10 in cache.lowered_exprs)
    assert_false(a11 in cache.lowered_exprs)

    # 3. WrappedParamRefType & Origin ParamDeclRefAttr do not alias across resolvers
    var wt1 = lower_type_to_type_id(
        cache,
        bc,
        6,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r1,
    )
    var wt2 = lower_type_to_type_id(
        cache,
        bc,
        6,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r2,
    )
    if case .param_decl_type(wpd1) = types.get(wt1).kind:
        assert_equal(wpd1, DeclId(101))
    else:
        assert_true(False)
    if case .param_decl_type(wpd2) = types.get(wt2).kind:
        assert_equal(wpd2, DeclId(202))
    else:
        assert_true(False)
    assert_false(6 in cache.lowered_types)

    var o1 = lower_attr_to_origin(
        cache,
        bc,
        a19,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r1,
    )
    var o2 = lower_attr_to_origin(
        cache,
        bc,
        a19,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r2,
    )
    assert_true(o1 != o2)
    assert_false(a19 in cache.lowered_origins)

    # 4. POP DTypeToUI8Attr / DTypeFromUI8Attr / CastAttr & Scalar[bool] POC::And -> logical_and
    for pop_idx in [a14, a15, a16]:
        var ppid = lower_attr_to_param_expr(
            cache,
            bc,
            pop_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            r1,
        )
        if case .param_op(pop_opc, _, _) = param_exprs.get(ppid):
            assert_true(pop_opc == ParamOpCode.rebind)
        else:
            assert_true(False)

    var and_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a17,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        r1,
    )
    if case .param_op(and_opc, _, _) = param_exprs.get(and_pid):
        assert_true(and_opc == ParamOpCode.logical_and)
    else:
        assert_true(False)

    for si in range(Int(interner.count())):
        assert_false(interner.resolve(UInt32(si)).startswith("#pop.tag_"))


struct _MultiLeafResolver(MojocSymbolResolver):
    var any_sym: UInt32
    var parent_a_sym: UInt32
    var leaf_a_sym: UInt32
    var leaf_b_sym: UInt32
    var param_decl: DeclId

    def __init__(
        out self,
        any_sym: UInt32,
        parent_a_sym: UInt32,
        leaf_a_sym: UInt32,
        leaf_b_sym: UInt32,
        param_decl: DeclId,
    ):
        self.any_sym = any_sym
        self.parent_a_sym = parent_a_sym
        self.leaf_a_sym = leaf_a_sym
        self.leaf_b_sym = leaf_b_sym
        self.param_decl = param_decl

    def resolve_symbol_ref(mut self, parts: ImmSpan[UInt32, _]) -> DeclId:
        if len(parts) > 0:
            var leaf = parts[len(parts) - 1]
            if leaf == self.any_sym:
                return DeclId(10)
            if leaf == self.parent_a_sym:
                return DeclId(11)
            if leaf == self.leaf_a_sym:
                return DeclId(12)
            if leaf == self.leaf_b_sym:
                return DeclId(13)
        return DeclId.INVALID

    def resolve_module_ref(mut self, parts: ImmSpan[UInt32, _]) -> ModuleId:
        return ModuleId.INVALID

    def resolve_param_decl_ref(mut self, name_sym: UInt32) -> DeclId:
        return self.param_decl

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


def test_multi_leaf_trait_intersection_conforms_to_trait_conjunction() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = [
        "builtin",
        "lit",
        "kgen",
        "AnyType",
        "ParentA",
        "LeafA",
        "LeafB",
        "T",
    ]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 3)  # builtin, lit, kgen
    _enc_flag(s1, 0, False)
    _enc_flag(s1, 1, False)
    _enc_flag(s1, 2, False)
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    var attr_blobs = List[List[UInt8]]()
    var attr_dialects = List[Int]()

    def _add_a(
        mut blobs: List[List[UInt8]],
        mut dl: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dl.append(d)
        return idx

    var b: List[UInt8]
    # a0..a3: builtin StringAttr("AnyType", "ParentA", "LeafA", "LeafB")
    var str_attrs = List[Int]()
    for si in range(3, 7):
        b = List[UInt8]()
        _enc_varint(b, 2)
        _enc_varint(b, UInt64(si))
        str_attrs.append(_add_a(attr_blobs, attr_dialects, 0, b))
    # a4: builtin StringAttr("T")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 7)
    var a_t = _add_a(attr_blobs, attr_dialects, 0, b)
    # a5..a8: builtin FlatSymbolRefAttr
    var flat_refs = List[Int]()
    for fi in range(4):
        b = List[UInt8]()
        _enc_varint(b, 4)
        _enc_varint(b, UInt64(str_attrs[fi]))
        flat_refs.append(_add_a(attr_blobs, attr_dialects, 0, b))
    # a9..a12: kgen TraitSymbolAttr (tag 76)
    var ts_attrs = List[Int]()
    for ti in range(4):
        b = List[UInt8]()
        _enc_varint(b, 76)
        _enc_varint(b, UInt64(flat_refs[ti]))
        _enc_varint(b, 0)
        ts_attrs.append(_add_a(attr_blobs, attr_dialects, 2, b))
    # a13: builtin TypeAttr(t1 = lit.TraitType([AnyType, ParentA, LeafA, LeafB]))
    b = List[UInt8]()
    _enc_varint(b, 6)
    _enc_varint(b, 1)
    var a_type_attr = _add_a(attr_blobs, attr_dialects, 0, b)
    # a14: kgen ParamDeclRefAttr("T", t0 = kgen.type)
    b = List[UInt8]()
    _enc_varint(b, 12)
    _enc_varint(b, UInt64(a_t))
    _enc_varint(b, 0)
    var a_pd = _add_a(attr_blobs, attr_dialects, 2, b)
    # a15: kgen TypeConformsToTraitAttr(tv=a_pd, traitType=a_type_attr) (tag 44)
    b = List[UInt8]()
    _enc_varint(b, 44)
    _enc_varint(b, UInt64(a_pd))
    _enc_varint(b, UInt64(a_type_attr))
    var a_ctt = _add_a(attr_blobs, attr_dialects, 2, b)
    # a16: kgen UpcastAttr(type=t2=kgen.param_list<t0>, input=a_pd) (tag 26)
    b = List[UInt8]()
    _enc_varint(b, 26)
    _enc_varint(b, 2)
    _enc_varint(b, UInt64(a_pd))
    var a_upcast_plist = _add_a(attr_blobs, attr_dialects, 2, b)

    var type_blobs = List[List[UInt8]]()
    var type_dialects = List[Int]()

    def _add_t(
        mut blobs: List[List[UInt8]],
        mut dl: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dl.append(d)
        return idx

    # t0: kgen.type (tag 3)
    b = List[UInt8]()
    _enc_varint(b, 3)
    _ = _add_t(type_blobs, type_dialects, 2, b)
    # t1: lit.TraitType([a9..a12], []) (tag 5)
    b = List[UInt8]()
    _enc_varint(b, 5)
    _enc_varint(b, 4)
    for ti in range(4):
        _enc_varint(b, UInt64(ts_attrs[ti]))
    _enc_varint(b, 0)
    _ = _add_t(type_blobs, type_dialects, 1, b)
    # t2: kgen.param_list<t0> (tag 10)
    b = List[UInt8]()
    _enc_varint(b, 10)
    _enc_varint(b, 0)
    _ = _add_t(type_blobs, type_dialects, 2, b)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_blobs)))
    _enc_varint(s3, UInt64(len(type_blobs)))
    for ai in range(len(attr_blobs)):
        _enc_varint(s3, UInt64(attr_dialects[ai]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(attr_blobs[ai])), True)
        for j in range(len(attr_blobs[ai])):
            s2.append(attr_blobs[ai][j])
    for ti in range(len(type_blobs)):
        _enc_varint(s3, UInt64(type_dialects[ti]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(type_blobs[ti])), True)
        for j in range(len(type_blobs[ti])):
            s2.append(type_blobs[ti][j])
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var any_sym = interner.intern("AnyType")
    var pa_sym = interner.intern("ParentA")
    var la_sym = interner.intern("LeafA")
    var lb_sym = interner.intern("LeafB")
    var empty_slice = types.intern_param_slice(ImmSpan(List[ParamExprId]()))

    var tr_any = traits.intern_simple(DeclId(10))
    var anc_pa: List[TraitRefId] = [tr_any]
    var tr_pa = traits.intern_trait_ref(
        DeclId(11), empty_slice, ImmSpan(anc_pa), ImmSpan(anc_pa), False
    )
    var imm_la: List[TraitRefId] = [tr_pa]
    var anc_la: List[TraitRefId] = [tr_pa, tr_any]
    var tr_la = traits.intern_trait_ref(
        DeclId(12), empty_slice, ImmSpan(imm_la), ImmSpan(anc_la), False
    )
    var anc_lb: List[TraitRefId] = [tr_any]
    var tr_lb = traits.intern_trait_ref(
        DeclId(13), empty_slice, ImmSpan(anc_lb), ImmSpan(anc_lb), False
    )
    _ = tr_la
    _ = tr_lb

    var resolver = _MultiLeafResolver(
        any_sym, pa_sym, la_sym, lb_sym, DeclId(101)
    )
    var ctt_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a_ctt,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )

    # Must produce logical_and(conforms(T, LeafA), conforms(T, LeafB)), keeping BOTH leaves
    if case .param_op(opc, args_span, _) = param_exprs.get(ctt_pid):
        assert_true(opc == ParamOpCode.logical_and)
        var args = param_exprs.args_view(args_span)
        assert_equal(len(args), 2)
        var saw_leaf_a = False
        var saw_leaf_b = False
        for ai in range(len(args)):
            if case .type_conforms_to_trait(tv, tref) = param_exprs.get(
                args[ai]
            ):
                var td = traits.get(tref).decl
                if td == DeclId(12):
                    saw_leaf_a = True
                elif td == DeclId(13):
                    saw_leaf_b = True
                else:
                    assert_true(False)
                if case .param_decl_ref(pd, _) = param_exprs.get(tv):
                    assert_equal(pd, DeclId(101))
                else:
                    assert_true(False)
            else:
                assert_true(False)
        assert_true(saw_leaf_a)
        assert_true(saw_leaf_b)
    else:
        assert_true(False)

    # KGEN::UpcastAttr targeting KGEN::ParamListType must lower cleanly to rebind (no DeclId.INVALID TraitRef)
    var trait_cnt_before = traits.count()
    var up_plist_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a_upcast_plist,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_equal(traits.count(), trait_cnt_before)
    if case .param_op(up_opc, up_args, up_tid) = param_exprs.get(up_plist_pid):
        assert_true(up_opc == ParamOpCode.rebind)
        assert_equal(len(param_exprs.args_view(up_args)), 1)
        if case .param_list_type(_) = types.get(up_tid).kind:
            pass
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_multi_leaf_cast_rebind_and_co_interp_lowering() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = [
        "builtin",
        "lit",
        "kgen",
        "co",
        "interp",
        "AnyType",
        "ParentA",
        "LeafA",
        "LeafB",
        "T",
    ]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 5)  # 0=builtin, 1=lit, 2=kgen, 3=co, 4=interp
    for i in range(5):
        _enc_flag(s1, UInt64(i), False)
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    var attr_blobs = List[List[UInt8]]()
    var attr_dialects = List[Int]()

    def _add_a(
        mut blobs: List[List[UInt8]],
        mut dl: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dl.append(d)
        return idx

    var b: List[UInt8]
    # a0..a3: builtin StringAttr("AnyType", "ParentA", "LeafA", "LeafB")
    var str_attrs = List[Int]()
    for si in range(5, 9):
        b = List[UInt8]()
        _enc_varint(b, 2)
        _enc_varint(b, UInt64(si))
        str_attrs.append(_add_a(attr_blobs, attr_dialects, 0, b))
    # a4: builtin StringAttr("T")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 9)
    var a_t = _add_a(attr_blobs, attr_dialects, 0, b)
    # a5..a8: builtin FlatSymbolRefAttr
    var flat_refs = List[Int]()
    for fi in range(4):
        b = List[UInt8]()
        _enc_varint(b, 4)
        _enc_varint(b, UInt64(str_attrs[fi]))
        flat_refs.append(_add_a(attr_blobs, attr_dialects, 0, b))
    # a9..a12: kgen TraitSymbolAttr (tag 76)
    var ts_attrs = List[Int]()
    for ti in range(4):
        b = List[UInt8]()
        _enc_varint(b, 76)
        _enc_varint(b, UInt64(flat_refs[ti]))
        _enc_varint(b, 0)
        ts_attrs.append(_add_a(attr_blobs, attr_dialects, 2, b))
    # a13: kgen ParamDeclRefAttr("T", t0 = kgen.type)
    b = List[UInt8]()
    _enc_varint(b, 12)
    _enc_varint(b, UInt64(a_t))
    _enc_varint(b, 0)
    var a_pd = _add_a(attr_blobs, attr_dialects, 2, b)
    # a14: kgen UpcastAttr(type=t1 (multi-leaf trait_intersection), input=a_pd)
    b = List[UInt8]()
    _enc_varint(b, 26)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a_pd))
    var a_upcast_multi = _add_a(attr_blobs, attr_dialects, 2, b)
    # a15: kgen DowncastAttr(type=t1 (multi-leaf trait_intersection), input=a_pd)
    b = List[UInt8]()
    _enc_varint(b, 45)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a_pd))
    var a_downcast_multi = _add_a(attr_blobs, attr_dialects, 2, b)
    # a16: builtin IntegerAttr(t3 = index, 42)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 3)
    _enc_varint(b, 84)  # signed varint 42 -> 84
    var a_idx42 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a17: builtin IntegerAttr(t3 = index, 0) for pointer addressSpace
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 3)
    _enc_varint(b, 0)
    var a_idx0 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a18: interp PointerAttr(addr=16, type=t4 = !kgen.pointer<index>)
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, 32)  # signed varint 16 -> 32
    _enc_varint(b, 4)
    var a_interp_ptr = _add_a(attr_blobs, attr_dialects, 4, b)
    # a19: interp StoreToMemAttr(value=a_idx42, type=t4 = !kgen.pointer<index>)
    b = List[UInt8]()
    _enc_varint(b, 5)
    _enc_varint(b, UInt64(a_idx42))
    _enc_varint(b, 4)
    var a_interp_store = _add_a(attr_blobs, attr_dialects, 4, b)
    # a20: interp UninitMemAttr(type=t3 = index)
    b = List[UInt8]()
    _enc_varint(b, 6)
    _enc_varint(b, 3)
    var a_interp_uninit = _add_a(attr_blobs, attr_dialects, 4, b)
    # a21: interp CoordinateAttr(offset=8, refSlot=3, type=t4)
    b = List[UInt8]()
    _enc_varint(b, 9)
    _enc_varint(b, 8)
    _enc_varint(b, 3)
    _enc_varint(b, 4)
    var a_interp_coord = _add_a(attr_blobs, attr_dialects, 4, b)
    # a22: interp SymbolArrayAttr([a_idx42])
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 1)
    _enc_varint(b, UInt64(a_idx42))
    var a_interp_syms = _add_a(attr_blobs, attr_dialects, 4, b)
    # a23: interp MemorySpaceAttr([])
    b = List[UInt8]()
    _enc_varint(b, 3)
    _enc_varint(b, 0)
    var a_interp_mspace = _add_a(attr_blobs, attr_dialects, 4, b)
    # a24: interp MemoryModelAttr(memory=a_interp_mspace, symbols=a_interp_syms, selfBlob=-1)
    b = List[UInt8]()
    _enc_varint(b, 7)
    _enc_varint(b, UInt64(a_interp_mspace))
    _enc_varint(b, UInt64(a_interp_syms))
    _enc_varint(b, 1)  # signed varint -1 -> 1
    var a_interp_model = _add_a(attr_blobs, attr_dialects, 4, b)
    # a25: interp MemRefAttr(model=a_interp_model, index=2, offset=0, type=t4)
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a_interp_model))
    _enc_varint(b, 4)  # signed varint 2 -> 4
    _enc_varint(b, 0)
    _enc_varint(b, 4)
    var a_interp_memref = _add_a(attr_blobs, attr_dialects, 4, b)

    var type_blobs = List[List[UInt8]]()
    var type_dialects = List[Int]()

    def _add_t(
        mut blobs: List[List[UInt8]],
        mut dl: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dl.append(d)
        return idx

    # t0: kgen.type (tag 3)
    b = List[UInt8]()
    _enc_varint(b, 3)
    _ = _add_t(type_blobs, type_dialects, 2, b)
    # t1: lit.TraitType([AnyType, ParentA, LeafA, LeafB], []) (tag 5)
    b = List[UInt8]()
    _enc_varint(b, 5)
    _enc_varint(b, 4)
    for ti in range(4):
        _enc_varint(b, UInt64(ts_attrs[ti]))
    _enc_varint(b, 0)
    _ = _add_t(type_blobs, type_dialects, 1, b)
    # t2: co.routine (co tag 0)
    b = List[UInt8]()
    _enc_varint(b, 0)
    var t_co = _add_t(type_blobs, type_dialects, 3, b)
    # t3: builtin.IndexType (builtin tag 1)
    b = List[UInt8]()
    _enc_varint(b, 1)
    _ = _add_t(type_blobs, type_dialects, 0, b)
    # t4: kgen.PointerType(elem=t3, addr_space=a_idx0, is_non_null=False) (kgen tag 9)
    b = List[UInt8]()
    _enc_varint(b, 9)
    _enc_varint(b, 3)
    _enc_varint(b, UInt64(a_idx0))
    b.append(0)
    _ = _add_t(type_blobs, type_dialects, 2, b)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_blobs)))
    _enc_varint(s3, UInt64(len(type_blobs)))
    for ai in range(len(attr_blobs)):
        _enc_varint(s3, UInt64(attr_dialects[ai]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(attr_blobs[ai])), True)
        for j in range(len(attr_blobs[ai])):
            s2.append(attr_blobs[ai][j])
    for ti in range(len(type_blobs)):
        _enc_varint(s3, UInt64(type_dialects[ti]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(type_blobs[ti])), True)
        for j in range(len(type_blobs[ti])):
            s2.append(type_blobs[ti][j])
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var any_sym = interner.intern("AnyType")
    var pa_sym = interner.intern("ParentA")
    var la_sym = interner.intern("LeafA")
    var lb_sym = interner.intern("LeafB")
    var empty_slice = types.intern_param_slice(ImmSpan(List[ParamExprId]()))

    var tr_any = traits.intern_simple(DeclId(10))
    var anc_pa: List[TraitRefId] = [tr_any]
    var tr_pa = traits.intern_trait_ref(
        DeclId(11), empty_slice, ImmSpan(anc_pa), ImmSpan(anc_pa), False
    )
    var imm_la: List[TraitRefId] = [tr_pa]
    var anc_la: List[TraitRefId] = [tr_pa, tr_any]
    var tr_la = traits.intern_trait_ref(
        DeclId(12), empty_slice, ImmSpan(imm_la), ImmSpan(anc_la), False
    )
    var anc_lb: List[TraitRefId] = [tr_any]
    var tr_lb = traits.intern_trait_ref(
        DeclId(13), empty_slice, ImmSpan(anc_lb), ImmSpan(anc_lb), False
    )
    _ = tr_la
    _ = tr_lb

    var resolver = _MultiLeafResolver(
        any_sym, pa_sym, la_sym, lb_sym, DeclId(101)
    )
    var trait_cnt_before = traits.count()

    # 1. Multi-leaf UpcastAttr & DowncastAttr lower to ParamOpCode.rebind preserving ALL maximal leaves
    for cast_idx in [a_upcast_multi, a_downcast_multi]:
        var cast_pid = lower_attr_to_param_expr(
            cache,
            bc,
            cast_idx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
        )
        if case .param_op(opc, args_span, res_tid) = param_exprs.get(cast_pid):
            assert_true(opc == ParamOpCode.rebind)
            assert_equal(len(param_exprs.args_view(args_span)), 1)
            if case .trait_intersection(tspan) = types.get(res_tid).kind:
                var view = types.trait_ref_slice_view(tspan)
                assert_equal(len(view), 2)
                var saw_a = False
                var saw_b = False
                for vi in range(len(view)):
                    var td = traits.get(view[vi]).decl
                    if td == DeclId(12):
                        saw_a = True
                    elif td == DeclId(13):
                        saw_b = True
                    else:
                        assert_true(False)
                assert_true(saw_a)
                assert_true(saw_b)
            else:
                assert_true(False)
        else:
            assert_true(False)
    assert_equal(traits.count(), trait_cnt_before)

    # 2. DIALECT_CO tag 0 -> !co.routine
    var co_tid = lower_type_to_type_id(
        cache,
        bc,
        t_co,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .mlir_opaque_type(co_sym) = types.get(co_tid).kind:
        assert_equal(interner.resolve(co_sym), "!co.routine")
    else:
        assert_true(False)

    # 3. DIALECT_INTERP StoreToMemAttr (tag 5), PointerAttr (0), MemRefAttr (4), UninitMemAttr (6), CoordinateAttr (9)
    var store_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a_interp_store,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .param_op(sopc, sargs, stid) = param_exprs.get(store_pid):
        assert_true(sopc == ParamOpCode.rebind)
        var sargs_val = sargs
        var stid_val = stid
        var sview = param_exprs.args_view(sargs_val)
        assert_equal(len(sview), 1)
        var arg0 = sview[0]
        if case .value(pv) = param_exprs.get(arg0):
            if case .int_val(iv, _) = pv:
                assert_equal(iv, Int64(42))
            else:
                assert_true(False)
        else:
            assert_true(False)
        if case .pointer_type(_, _, _) = types.get(stid_val).kind:
            pass
        else:
            assert_true(False)
    else:
        assert_true(False)

    var ptr_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a_interp_ptr,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(pv) = param_exprs.get(ptr_pid):
        if case .mem_ref_val(addr_u, _) = pv:
            assert_equal(addr_u, UInt32(16))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var memref_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a_interp_memref,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(pv) = param_exprs.get(memref_pid):
        if case .mem_ref_val(slot_u, _) = pv:
            assert_equal(slot_u, UInt32(2))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var uninit_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a_interp_uninit,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(pv) = param_exprs.get(uninit_pid):
        if case .mem_ref_val(slot_u, _) = pv:
            assert_equal(slot_u, UInt32(0xFFFF_FFFF))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var coord_pid = lower_attr_to_param_expr(
        cache,
        bc,
        a_interp_coord,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    if case .value(pv) = param_exprs.get(coord_pid):
        if case .mem_ref_val(slot_u, _) = pv:
            assert_equal(slot_u, UInt32(3))
        else:
            assert_true(False)
    else:
        assert_true(False)

    for si in range(Int(interner.count())):
        var s = interner.resolve(UInt32(si))
        assert_false(s.startswith("#dialect_"))
        assert_false(s.startswith("!dialect_"))
        assert_false(s.startswith("#interp.tag_"))
        assert_false(s.startswith("!co.tag_"))


def test_kgen_reflect_tags_79_80_81_aux_idx_roundtrip() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = ["builtin", "kgen"]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 2)
    _enc_flag(s1, 0, False)
    _enc_flag(s1, 1, False)
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    # Types: 0=index, 1=!kgen.none
    var s2 = List[UInt8]()
    var attr_sizes = List[Tuple[Int, Int, Bool]]()

    # Attr 0: builtin.IntegerAttr(index, 1) -> field_idx = 1 (SignedVarInt zigzag: 1 -> 2)
    var p0 = len(s2)
    _enc_varint(s2, 8)
    _enc_varint(s2, 0)  # type 0 = index
    _enc_varint(s2, 2)  # value = 1 (zigzag)
    attr_sizes.append((0, len(s2) - p0, True))

    # Attr 1: builtin.IntegerAttr(index, 2) -> ann_idx = 2 (SignedVarInt zigzag: 2 -> 4)
    var p1 = len(s2)
    _enc_varint(s2, 8)
    _enc_varint(s2, 0)
    _enc_varint(s2, 4)
    attr_sizes.append((0, len(s2) - p1, True))

    # Attr 2: builtin.TypeAttr(type 0) -> target type
    var p2 = len(s2)
    _enc_varint(s2, 6)
    _enc_varint(s2, 0)
    attr_sizes.append((0, len(s2) - p2, True))

    # Attr 3: kgen tag 79 (num_annotations), attr_idx1 absent
    var p3 = len(s2)
    _enc_varint(s2, 79)
    _enc_varint(s2, 2)
    _enc_flag(s2, 0, False)
    attr_sizes.append((1, len(s2) - p3, True))

    # Attr 4: kgen tag 79 (num_annotations), attr_idx1 = 0 (field_idx = 1)
    var p4 = len(s2)
    _enc_varint(s2, 79)
    _enc_varint(s2, 2)
    _enc_flag(s2, 0, True)
    attr_sizes.append((1, len(s2) - p4, True))

    # Attr 5: kgen tag 80 (annotation_value), ann=attr1(2), attr_idx2 absent
    var p5 = len(s2)
    _enc_varint(s2, 80)
    _enc_varint(s2, 2)  # attr_idx0
    _enc_varint(s2, 0)  # type_idx
    _enc_varint(s2, 1)  # attr_idx1
    _enc_flag(s2, 0, False)
    attr_sizes.append((1, len(s2) - p5, True))

    # Attr 6: kgen tag 80 (annotation_value), ann=attr1(2), attr_idx2=attr0(1)
    var p6 = len(s2)
    _enc_varint(s2, 80)
    _enc_varint(s2, 2)
    _enc_varint(s2, 0)
    _enc_varint(s2, 1)
    _enc_flag(s2, 0, True)
    attr_sizes.append((1, len(s2) - p6, True))

    # Attr 7: kgen tag 81 (annotation_type), ann=attr1(2), attr_idx2 absent
    var p7 = len(s2)
    _enc_varint(s2, 81)
    _enc_varint(s2, 0)  # type_idx
    _enc_varint(s2, 2)  # attr_idx0
    _enc_varint(s2, 1)  # attr_idx1
    _enc_flag(s2, 0, False)
    attr_sizes.append((1, len(s2) - p7, True))

    # Attr 8: kgen tag 81 (annotation_type), ann=attr1(2), attr_idx2=attr0(1)
    var p8 = len(s2)
    _enc_varint(s2, 81)
    _enc_varint(s2, 0)
    _enc_varint(s2, 2)
    _enc_varint(s2, 1)
    _enc_flag(s2, 0, True)
    attr_sizes.append((1, len(s2) - p8, True))

    var type_sizes = List[Tuple[Int, Int, Bool]]()
    var t0 = len(s2)
    _enc_varint(s2, 1)  # builtin IndexType
    type_sizes.append((0, len(s2) - t0, True))

    _sec(stream, SEC_ATTR_TYPE, s2)

    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_sizes)))
    _enc_varint(s3, UInt64(len(type_sizes)))
    for i in range(len(attr_sizes)):
        _enc_varint(s3, UInt64(attr_sizes[i][0]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(attr_sizes[i][1]), attr_sizes[i][2])
    for i in range(len(type_sizes)):
        _enc_varint(s3, UInt64(type_sizes[i][0]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(type_sizes[i][1]), type_sizes[i][2])
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    cache.decode_all(bc, interner)

    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()
    var resolver = NoopSymbolResolver()

    def _get_aux(
        aidx: Int,
        mut cache: DialectDecoderCache,
        bc: MLIRBytecodeFile,
        mut interner: StringInterner,
        mut types: TypeArena,
        mut param_exprs: ParamExprStore,
        mut origins: OriginArena,
        mut traits: TraitRefArena,
        mut constraints: ConstraintArena,
        mut resolver: NoopSymbolResolver,
    ) raises -> Tuple[ReflectOpKind, UInt32]:
        var pid = lower_attr_to_param_expr(
            cache,
            bc,
            aidx,
            interner,
            types,
            param_exprs,
            origins,
            traits,
            constraints,
            resolver,
        )
        if case .reflect_query(op, _, aux, _, _) = param_exprs.get(pid):
            return (op, aux)
        assert_true(False)
        return (ReflectOpKind.num_annotations, 0)

    var r3 = _get_aux(
        3,
        cache,
        bc,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_true(r3[0] == ReflectOpKind.num_annotations)
    assert_equal(r3[1], UInt32(0xFFFF_FFFF))

    var r4 = _get_aux(
        4,
        cache,
        bc,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_true(r4[0] == ReflectOpKind.num_annotations)
    assert_equal(r4[1], UInt32(1))

    var r5 = _get_aux(
        5,
        cache,
        bc,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_true(r5[0] == ReflectOpKind.annotation_value)
    assert_equal(r5[1], UInt32(2))

    var r6 = _get_aux(
        6,
        cache,
        bc,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_true(r6[0] == ReflectOpKind.annotation_value)
    assert_equal(r6[1], UInt32(0x4000_0000) | (UInt32(1) << 16) | UInt32(2))

    var r7 = _get_aux(
        7,
        cache,
        bc,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_true(r7[0] == ReflectOpKind.annotation_type)
    assert_equal(r7[1], UInt32(2))

    var r8 = _get_aux(
        8,
        cache,
        bc,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_true(r8[0] == ReflectOpKind.annotation_type)
    assert_equal(r8[1], UInt32(0x4000_0000) | (UInt32(1) << 16) | UInt32(2))


def _build_minimal_lit_stream(
    lit_ver: Optional[UInt64] = None,
    lit_attr_payload: Optional[List[UInt8]] = None,
) -> List[UInt8]:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = ["builtin", "lit"]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 2)  # builtin, lit
    _enc_flag(s1, 0, False)
    if case .some(ver_u) = lit_ver:
        _enc_flag(s1, 1, True)
        var vpay = List[UInt8]()
        _enc_varint(vpay, ver_u)
        _sec(s1, SEC_DIALECT_VERSIONS, vpay)
    else:
        _enc_flag(s1, 1, False)
    _enc_varint(s1, 0)  # 0 ops
    _sec(stream, SEC_DIALECT, s1)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    if case .some(apay) = lit_attr_payload:
        for i in range(len(apay)):
            s2.append(apay[i])
        _enc_varint(s3, 1)  # 1 attr
        _enc_varint(s3, 0)  # 0 types
        _enc_varint(s3, 1)  # dialect 1 ("lit")
        _enc_varint(s3, 1)  # count 1
        _enc_flag(s3, UInt64(len(apay)), True)
    else:
        _enc_varint(s3, 0)
        _enc_varint(s3, 0)
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)
    return stream^


def _encode_struct_decl_props(
    include_transparent_wrapper: Bool,
    tw_attr: Int = -1,
    conv_code: UInt64 = 2,
) -> List[UInt8]:
    var buf = List[UInt8]()
    _enc_flag(buf, 0, False)  # annotations
    _enc_varint(buf, 0)  # canonical_trait (req)
    _enc_flag(buf, 0, False)  # closure_thunk_key
    _enc_flag(buf, 0, False)  # copy_init
    _enc_varint(buf, 0)  # decorators (req)
    _enc_flag(buf, 0, False)  # deprecation_info
    _enc_flag(buf, 0, False)  # doc_string
    _enc_flag(buf, 0, False)  # has_stable_decorator
    _enc_flag(buf, 0, False)  # is_enum
    _enc_flag(buf, 0, False)  # is_union
    _enc_flag(buf, 0, False)  # linear_type_error_msg
    _enc_flag(buf, 0, False)  # min_alignment
    _enc_flag(buf, 0, False)  # move_init
    _enc_flag(buf, 0, False)  # nonmaterializable_target
    _enc_varint(buf, 0)  # params (req)
    _enc_flag(buf, 0, False)  # register_passable_constraint
    _enc_varint(buf, 0)  # signature (req)
    _enc_flag(buf, 0, False)  # source_name
    _enc_flag(buf, 0, False)  # stable_since_version
    _enc_varint(buf, 1)  # sym_name (req)
    _enc_flag(buf, 0, False)  # sym_visibility
    _enc_flag(buf, 0, False)  # synthetic
    if include_transparent_wrapper:
        if tw_attr >= 0:
            _enc_flag(buf, UInt64(tw_attr), True)
        else:
            _enc_flag(buf, 0, False)
    _enc_flag(buf, 0, False)  # unavailable_info
    _enc_varint(buf, conv_code)  # convention
    return buf^


def _build_synthetic_mpkg_v2_archive(
    mojo_ver: MojoVersion,
    max_ver: MojoVersion,
    checksum: String,
    mlir_payload: List[UInt8],
) -> List[UInt8]:
    """Builds a self-contained MPKG v2 + RFC 8878 raw zstd `.mojoc` archive."""
    var out = List[UInt8]()
    # Magic "MPKG" + format version 2 + "..."
    out.append(UInt8(ord("M")))
    out.append(UInt8(ord("P")))
    out.append(UInt8(ord("K")))
    out.append(UInt8(ord("G")))
    out.append(UInt8(2))
    out.append(UInt8(0x2E))
    out.append(UInt8(0x2E))
    out.append(UInt8(0x2E))
    # MojoVersion record
    out.append(mojo_ver.major)
    out.append(mojo_ver.minor)
    out.append(UInt8(mojo_ver.patch & UInt16(0xFF)))
    out.append(UInt8((mojo_ver.patch >> UInt16(8)) & UInt16(0xFF)))
    for b in mojo_ver.label.as_bytes():
        out.append(b)
    out.append(UInt8(0))
    # MAXVersion record
    out.append(max_ver.major)
    out.append(max_ver.minor)
    out.append(UInt8(max_ver.patch & UInt16(0xFF)))
    out.append(UInt8((max_ver.patch >> UInt16(8)) & UInt16(0xFF)))
    for b in max_ver.label.as_bytes():
        out.append(b)
    out.append(UInt8(0))
    # 64-byte hex checksum + NUL
    for b in checksum.as_bytes():
        out.append(b)
    out.append(UInt8(0))
    # 8-byte little-endian uncompressed size
    var uncomp = UInt64(len(mlir_payload))
    for bi in range(8):
        out.append(UInt8((uncomp >> UInt64(bi * 8)) & UInt64(0xFF)))
    # Pad header to 8-byte alignment
    while (len(out) % 8) != 0:
        out.append(UInt8(0))
    # RFC 8878 uncompressed raw zstd frame (magic + FHD + window + 3B block hdr + payload)
    out.append(UInt8(0x28))
    out.append(UInt8(0xB5))
    out.append(UInt8(0x2F))
    out.append(UInt8(0xFD))
    out.append(UInt8(0x00))
    out.append(UInt8(0x38))
    var bhdr = (len(mlir_payload) << 3) | 1
    out.append(UInt8(bhdr & 0xFF))
    out.append(UInt8((bhdr >> 8) & 0xFF))
    out.append(UInt8((bhdr >> 16) & 0xFF))
    for i in range(len(mlir_payload)):
        out.append(mlir_payload[i])
    return out^


def test_mojoc_schema_profile_deterministic_and_crisp_ods_errors() raises:
    # 1. Deterministic resolution from (mojo_version, mlir_checksum) with empty LIT table
    var empty_bc = MLIRBytecodeFile(_build_minimal_lit_stream())

    var c_ver_v2 = DialectDecoderCache(
        empty_bc, MojoVersion(1, 3, 0, ".dev2026121017"), ""
    )
    assert_true(c_ver_v2.schema_profile == MojocSchemaProfile.v2026_12_10)

    var c_ver_v1 = DialectDecoderCache(
        empty_bc, MojoVersion(1, 3, 0, ".dev2026112105"), ""
    )
    assert_true(c_ver_v1.schema_profile == MojocSchemaProfile.v2026_11)

    var c_chk_v1 = DialectDecoderCache(
        empty_bc,
        MojoVersion(1, 3, 0, ".dev0"),
        String(MOJOC_CHECKSUM_2026_11),
    )
    assert_true(c_chk_v1.schema_profile == MojocSchemaProfile.v2026_11)

    var c_chk_v2_active = DialectDecoderCache(
        empty_bc,
        MojoVersion(1, 3, 0, ".dev0"),
        String(MOJOC_CHECKSUM_2026_12_10_ACTIVE),
    )
    assert_true(
        c_chk_v2_active.schema_profile == MojocSchemaProfile.v2026_12_10
    )

    var c_chk_v2_synth = DialectDecoderCache(
        empty_bc,
        MojoVersion(1, 3, 0, ".dev0"),
        String(MOJOC_CHECKSUM_2026_12_10_SYNTH),
    )
    assert_true(c_chk_v2_synth.schema_profile == MojocSchemaProfile.v2026_12_10)

    var c_chk_130_dev0 = DialectDecoderCache(
        empty_bc,
        MojoVersion(1, 3, 0, ".dev0"),
        String(MOJOC_CHECKSUM_1_3_0_RELEASE),
    )
    assert_true(c_chk_130_dev0.schema_profile == MojocSchemaProfile.v2026_12_10)

    var c_ver_130_rel = DialectDecoderCache(
        empty_bc,
        MojoVersion(1, 3, 0, ""),
        "",
    )
    assert_true(c_ver_130_rel.schema_profile == MojocSchemaProfile.v2026_12_10)

    # 2. SEC_DIALECT_VERSIONS fallback for synthetic buffers without MPKG headers
    var bc_dv1 = MLIRBytecodeFile(_build_minimal_lit_stream(lit_ver=UInt64(1)))
    assert_true(
        DialectDecoderCache(bc_dv1).schema_profile
        == MojocSchemaProfile.v2026_11
    )
    var bc_dv2 = MLIRBytecodeFile(_build_minimal_lit_stream(lit_ver=UInt64(2)))
    assert_true(
        DialectDecoderCache(bc_dv2).schema_profile
        == MojocSchemaProfile.v2026_12_10
    )

    # 3. LIT attr discriminator fallback for synthetic buffers without headers/versions
    var legacy_ellipsis = List[UInt8]()
    _enc_varint(legacy_ellipsis, 2)  # legacy tag 2 = 0-byte EllipsisAttr
    var bc_a1 = MLIRBytecodeFile(
        _build_minimal_lit_stream(lit_attr_payload=legacy_ellipsis^)
    )
    assert_true(
        DialectDecoderCache(bc_a1).schema_profile == MojocSchemaProfile.v2026_11
    )
    var v2_ellipsis = List[UInt8]()
    _enc_varint(v2_ellipsis, 3)  # v2026_12_10 tag 3 = 0-byte EllipsisAttr
    var bc_a2 = MLIRBytecodeFile(
        _build_minimal_lit_stream(lit_attr_payload=v2_ellipsis^)
    )
    assert_true(
        DialectDecoderCache(bc_a2).schema_profile
        == MojocSchemaProfile.v2026_12_10
    )

    # 4. Live active std.mojoc (v2026_12_10) + self-contained synthetic v2026_11 archive
    var std_opt = find_default_std_mojoc_path()
    assert_true(std_opt is not None)
    var active_hdr = detect_active_std_mojoc_header().value().copy()
    var active_loaded = load_mpkg_mlir_buffer(
        std_opt.value(), active_hdr.mojo_version, active_hdr.mlir_checksum
    )
    var active_bc = MLIRBytecodeFile(active_loaded[1].copy())
    var active_cache = DialectDecoderCache(
        active_bc, active_loaded[0].mojo_version, active_loaded[0].mlir_checksum
    )
    assert_true(active_cache.schema_profile == MojocSchemaProfile.v2026_12_10)

    var synth_legacy_ellipsis = List[UInt8]()
    _enc_varint(synth_legacy_ellipsis, 2)  # v2026_11 EllipsisAttr tag 2
    var synth_legacy_mlir = _build_minimal_lit_stream(
        lit_attr_payload=synth_legacy_ellipsis^
    )
    var synth_legacy_bytes = _build_synthetic_mpkg_v2_archive(
        MojoVersion(1, 3, 0, ".dev2026112105"),
        MojoVersion(26, 7, 0, ".dev2026112105"),
        String(MOJOC_CHECKSUM_2026_11),
        synth_legacy_mlir,
    )
    var synth_legacy_path = String(
        "/tmp/mo_check_test_v2026_11_schema_profile.mojoc"
    )
    with open(synth_legacy_path, "w") as fh:
        fh.write_bytes(ImmSpan(synth_legacy_bytes))
    try:
        var leg_loaded = load_mpkg_mlir_buffer(
            synth_legacy_path,
            MojoVersion(1, 3, 0, ".dev2026112105"),
            String(MOJOC_CHECKSUM_2026_11),
            False,
        )
        var leg_bc = MLIRBytecodeFile(leg_loaded[1].copy())
        var leg_cache = DialectDecoderCache(
            leg_bc, leg_loaded[0].mojo_version, leg_loaded[0].mlir_checksum
        )
        assert_true(leg_cache.schema_profile == MojocSchemaProfile.v2026_11)
    finally:
        if isfile(synth_legacy_path):
            remove(synth_legacy_path)

    # 5. Deterministic LitStructDeclProps.read (zero speculative backtracking!)
    var p_v2 = _encode_struct_decl_props(
        include_transparent_wrapper=True, tw_attr=7, conv_code=2
    )
    var c_v2_ok = ByteSpanCursor(ImmSpan(p_v2))
    var s_v2 = LitStructDeclProps.read(c_v2_ok, MojocSchemaProfile.v2026_12_10)
    assert_equal(s_v2.transparent_wrapper, Int32(7))
    assert_true(s_v2.convention == TypeConvention.register_passable_trivial)

    var c_v2_wrong = ByteSpanCursor(ImmSpan(p_v2))
    var saw_v2_mismatch = False
    try:
        _ = LitStructDeclProps.read(c_v2_wrong, MojocSchemaProfile.v2026_11)
    except err:
        var msg = String(err)
        assert_true("lit.struct.decl" in msg)
        assert_true("convention" in msg)
        assert_true("remaining_bytes=" in msg)
        saw_v2_mismatch = True
    assert_true(saw_v2_mismatch)

    var p_v1 = _encode_struct_decl_props(
        include_transparent_wrapper=False, conv_code=1
    )
    var c_v1_ok = ByteSpanCursor(ImmSpan(p_v1))
    var s_v1 = LitStructDeclProps.read(c_v1_ok, MojocSchemaProfile.v2026_11)
    assert_equal(s_v1.transparent_wrapper, Int32(-1))
    assert_true(s_v1.convention == TypeConvention.register_passable)

    var c_v1_wrong = ByteSpanCursor(ImmSpan(p_v1))
    var saw_v1_mismatch = False
    try:
        _ = LitStructDeclProps.read(c_v1_wrong, MojocSchemaProfile.v2026_12_10)
    except err:
        var msg = String(err)
        assert_true("lit.struct.decl" in msg)
        assert_true("convention" in msg)
        assert_true("remaining_bytes=0" in msg)
        saw_v1_mismatch = True
    assert_true(saw_v1_mismatch)

    # 6. Crisp ODS errors naming (op_name, field_name, remaining_bytes)
    # 6a. Skewed 7-field lit.package (strata.mojoc skew pattern)
    var skew_pkg = List[UInt8]()
    _enc_flag(skew_pkg, 0, False)  # dependencies
    _enc_flag(skew_pkg, 0, False)  # doc_string
    _enc_flag(skew_pkg, 0, False)  # extern_llvm_bitcode_modules
    _enc_flag(skew_pkg, 0, False)  # is_namespace
    _enc_varint(skew_pkg, 1)  # sym_name
    _enc_flag(skew_pkg, 0, False)  # sym_visibility
    _enc_flag(skew_pkg, 0, False)  # extra skewed legacy field
    var c_pkg = ByteSpanCursor(ImmSpan(skew_pkg))
    var saw_pkg_err = False
    try:
        _ = LitPackageProps.read(c_pkg)
    except err:
        var msg = String(err)
        assert_true("lit.package" in msg)
        assert_true("sym_visibility" in msg)
        assert_true("remaining_bytes=1" in msg)
        saw_pkg_err = True
    assert_true(saw_pkg_err)

    # 6b. Truncated lit.struct.field missing field_type
    var trunc_fld = List[UInt8]()
    _enc_flag(trunc_fld, 0, False)  # allow_legacy_any_origin
    _enc_flag(trunc_fld, 0, False)  # annotations
    _enc_flag(trunc_fld, 0, False)  # doc_string
    _enc_flag(trunc_fld, 0, False)  # is_doc_hidden
    _enc_varint(trunc_fld, 1)  # name
    var c_fld = ByteSpanCursor(ImmSpan(trunc_fld))
    var saw_fld_err = False
    try:
        _ = LitStructFieldProps.read(c_fld)
    except err:
        var msg = String(err)
        assert_true("lit.struct.field" in msg)
        assert_true("field_type" in msg)
        assert_true("remaining_bytes=0" in msg)
        saw_fld_err = True
    assert_true(saw_fld_err)

    # 6c. Invalid convention code in lit.trait.decl
    var bad_tr = List[UInt8]()
    _enc_varint(bad_tr, 0)  # canonical_trait
    _enc_flag(bad_tr, 0, False)  # deprecation_info
    _enc_flag(bad_tr, 0, False)  # doc_string
    _enc_flag(bad_tr, 0, False)  # has_stable_decorator
    _enc_flag(bad_tr, 0, False)  # immediate_parents
    _enc_flag(bad_tr, 0, False)  # linear_type_error_msg
    _enc_varint(bad_tr, 0)  # params
    _enc_varint(bad_tr, 0)  # signature
    _enc_flag(bad_tr, 0, False)  # source_name
    _enc_flag(bad_tr, 0, False)  # stable_since_version
    _enc_varint(bad_tr, 1)  # sym_name
    _enc_flag(bad_tr, 0, False)  # sym_visibility
    _enc_flag(bad_tr, 0, False)  # unavailable_info
    _enc_varint(bad_tr, 99)  # invalid convention code
    var c_tr = ByteSpanCursor(ImmSpan(bad_tr))
    var saw_tr_err = False
    try:
        _ = LitTraitDeclProps.read(c_tr)
    except err:
        var msg = String(err)
        assert_true("lit.trait.decl" in msg)
        assert_true("convention" in msg)
        assert_true("remaining_bytes=0" in msg)
        saw_tr_err = True
    assert_true(saw_tr_err)


def test_lit_tag31_origin_element_decode_concrete_and_parametric() raises:
    """Decodes `DIALECT_LIT` tag 31 (`WrappedOriginElementAttr`) into
    `OriginNode.origin_element` for concrete (`0 : index`, `1 : index`) and
    parametric (`#kgen.param.decl.ref`) indices (zero `__elem_*` field hack)."""
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = [
        "builtin",
        "lit",
        "kgen",
        "tup",
        "idx_p",
    ]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 3)
    _enc_flag(s1, 0, False)
    _enc_flag(s1, 1, False)
    _enc_flag(s1, 2, False)
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    var attr_blobs = List[List[UInt8]]()
    var attr_dialects = List[Int]()

    def _add_a(
        mut blobs: List[List[UInt8]],
        mut dlist: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dlist.append(d)
        return idx

    # a0: StringAttr("tup"), a1: StringAttr("idx_p")
    var b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 3)
    var a0_str_tup = _add_a(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 4)
    var a1_str_idx = _add_a(attr_blobs, attr_dialects, 0, b)
    # a2: builtin.IntegerAttr(t0=i1, 1) -> mut=True
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 0)
    b.append(1)
    var a2_true = _add_a(attr_blobs, attr_dialects, 0, b)
    # a3: builtin.IntegerAttr(t1=index, 0) (zigzag 0 -> 0)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 1)
    _enc_varint(b, 0)
    var a3_idx0 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a4: builtin.IntegerAttr(t1=index, 1) (zigzag 1 -> 2)
    b = List[UInt8]()
    _enc_varint(b, 8)
    _enc_varint(b, 1)
    _enc_varint(b, 2)
    var a4_idx1 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a5: kgen.ParamDeclRefAttr("tup", t2=lit.origin<true>) (tag 12)
    b = List[UInt8]()
    _enc_varint(b, 12)
    _enc_varint(b, UInt64(a0_str_tup))
    _enc_varint(b, 2)
    var a5_base = _add_a(attr_blobs, attr_dialects, 2, b)
    # a6: kgen.ParamDeclRefAttr("idx_p", t1=index) (tag 12)
    b = List[UInt8]()
    _enc_varint(b, 12)
    _enc_varint(b, UInt64(a1_str_idx))
    _enc_varint(b, 1)
    var a6_sym_idx = _add_a(attr_blobs, attr_dialects, 2, b)
    # a7: lit.WrappedOriginElementAttr(a5_base, a3_idx0, t2=lit.origin<true>) (tag 31)
    b = List[UInt8]()
    _enc_varint(b, 31)
    _enc_varint(b, UInt64(a5_base))
    _enc_varint(b, UInt64(a3_idx0))
    _enc_varint(b, 2)
    var a7_elem0 = _add_a(attr_blobs, attr_dialects, 1, b)
    # a8: lit.WrappedOriginElementAttr(a5_base, a4_idx1, t2=lit.origin<true>) (tag 31)
    b = List[UInt8]()
    _enc_varint(b, 31)
    _enc_varint(b, UInt64(a5_base))
    _enc_varint(b, UInt64(a4_idx1))
    _enc_varint(b, 2)
    var a8_elem1 = _add_a(attr_blobs, attr_dialects, 1, b)
    # a9: lit.WrappedOriginElementAttr(a5_base, a6_sym_idx, t2=lit.origin<true>) (tag 31)
    b = List[UInt8]()
    _enc_varint(b, 31)
    _enc_varint(b, UInt64(a5_base))
    _enc_varint(b, UInt64(a6_sym_idx))
    _enc_varint(b, 2)
    var a9_elem_sym = _add_a(attr_blobs, attr_dialects, 1, b)

    var type_blobs = List[List[UInt8]]()
    var type_dialects = List[Int]()

    def _add_t(
        mut blobs: List[List[UInt8]],
        mut dlist: List[Int],
        d: Int,
        b: List[UInt8],
    ) -> Int:
        var idx = len(blobs)
        blobs.append(b.copy())
        dlist.append(d)
        return idx

    # t0: builtin.i1
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, 4)
    _ = _add_t(type_blobs, type_dialects, 0, b)
    # t1: builtin.index (tag 1)
    b = List[UInt8]()
    _enc_varint(b, 1)
    _ = _add_t(type_blobs, type_dialects, 0, b)
    # t2: lit.origin<a2_true> (tag 7)
    b = List[UInt8]()
    _enc_varint(b, 7)
    _enc_varint(b, UInt64(a2_true))
    _ = _add_t(type_blobs, type_dialects, 1, b)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_blobs)))
    _enc_varint(s3, UInt64(len(type_blobs)))
    for ai in range(len(attr_blobs)):
        _enc_varint(s3, UInt64(attr_dialects[ai]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(attr_blobs[ai])), True)
        for j in range(len(attr_blobs[ai])):
            s2.append(attr_blobs[ai][j])
    for ti in range(len(type_blobs)):
        _enc_varint(s3, UInt64(type_dialects[ti]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(type_blobs[ti])), True)
        for j in range(len(type_blobs[ti])):
            s2.append(type_blobs[ti][j])
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc)
    var types = TypeArena()
    var param_exprs = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var constraints = ConstraintArena()

    var dummy_sym = interner.intern("Unused")
    var resolver = _ScopedParamResolver(dummy_sym, dummy_sym, DeclId(77))

    var o_base = lower_attr_to_origin(
        cache,
        bc,
        a5_base,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    var o_e0 = lower_attr_to_origin(
        cache,
        bc,
        a7_elem0,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    var o_e1 = lower_attr_to_origin(
        cache,
        bc,
        a8_elem1,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    var o_esym = lower_attr_to_origin(
        cache,
        bc,
        a9_elem_sym,
        interner,
        types,
        param_exprs,
        origins,
        traits,
        constraints,
        resolver,
    )
    assert_true(o_e0 != o_e1)
    assert_true(o_e0 != o_esym)
    if case .origin_element(b0, i0, m0) = origins.get(o_e0):
        assert_equal(b0, o_base)
        assert_true(m0 == OriginMutability.mut())
        if case .value(.int_val(iv0, _)) = param_exprs.get(i0):
            assert_equal(iv0, Int64(0))
        else:
            assert_true(False)
    else:
        assert_true(False)
    if case .origin_element(b1, i1, _) = origins.get(o_e1):
        assert_equal(b1, o_base)
        if case .value(.int_val(iv1, _)) = param_exprs.get(i1):
            assert_equal(iv1, Int64(1))
        else:
            assert_true(False)
    else:
        assert_true(False)
    if case .origin_element(bs, isym, _) = origins.get(o_esym):
        assert_equal(bs, o_base)
        if case .param_decl_ref(pds, _) = param_exprs.get(isym):
            assert_equal(pds, DeclId(77))
        else:
            assert_true(False)
    else:
        assert_true(False)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_mojoc_dialects", filter)
    runner.run("test_enum_and_poc_mappings", test_enum_and_poc_mappings)
    runner.run(
        "test_synthetic_dialect_decode_asm_fallback_and_ods_props",
        test_synthetic_dialect_decode_asm_fallback_and_ods_props,
    )
    runner.run(
        "test_incomplete_decl_not_poison_cached",
        test_incomplete_decl_not_poison_cached,
    )
    runner.run(
        "test_kgen_func_type_by_ref_struct_instance_bind_mask_and_attrs",
        test_kgen_func_type_by_ref_struct_instance_bind_mask_and_attrs,
    )
    runner.run(
        "test_trait_intersection_param_decl_no_alias_and_pop_attrs",
        test_trait_intersection_param_decl_no_alias_and_pop_attrs,
    )
    runner.run(
        "test_multi_leaf_trait_intersection_conforms_to_trait_conjunction",
        test_multi_leaf_trait_intersection_conforms_to_trait_conjunction,
    )
    runner.run(
        "test_multi_leaf_cast_rebind_and_co_interp_lowering",
        test_multi_leaf_cast_rebind_and_co_interp_lowering,
    )
    runner.run(
        "test_kgen_reflect_tags_79_80_81_aux_idx_roundtrip",
        test_kgen_reflect_tags_79_80_81_aux_idx_roundtrip,
    )
    runner.run(
        "test_mojoc_schema_profile_deterministic_and_crisp_ods_errors",
        test_mojoc_schema_profile_deterministic_and_crisp_ods_errors,
    )
    runner.run(
        "test_lit_tag31_origin_element_decode_concrete_and_parametric",
        test_lit_tag31_origin_element_decode_concrete_and_parametric,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
