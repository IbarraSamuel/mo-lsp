"""Unit tests and latency benchmarks for `mmap`, `base_image`, and `dump_golden`."""

from std.collections import List, Set
from std.memory import MutPointer
from std.os import rmdir
from std.os.path import join
from std.time import perf_counter_ns

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base import DeclId, INVALID_RAW_ID, ModuleId, SymId, TypeId
from mo_v4.core_ir import (
    ARG_SPEC_HAS_DEFAULT,
    ARG_SPEC_KWONLY,
    ArgConvention,
    ArgSpec,
    BaseImageHeader,
    BlockId,
    CONF_CONDITIONAL,
    CONF_IMPLEMENTS,
    CONF_PARENT_TRAIT,
    CONSTRAINT_CONFORMS,
    CONSTRAINT_EQ,
    CONSTRAINT_PROP,
    ConformanceSpec,
    ConstraintSpec,
    CoreBlock,
    CoreDecl,
    CoreDeclKind,
    CoreDeclMeta,
    CoreImportRecord,
    CoreModule,
    CoreOp,
    CoreOpKind,
    CoreRegion,
    CoreTypeKind,
    CoreTypeRecord,
    DECL_FLAG_ASYNC,
    DECL_FLAG_COPYABLE,
    DECL_FLAG_EXTERNAL,
    DECL_FLAG_METHOD,
    DECL_FLAG_PUBLIC,
    DECL_FLAG_RAISES,
    DECL_FLAG_REGISTER_PASSABLE,
    DECL_FLAG_STATIC,
    ERROR_TYPE_ID,
    FLAT_ERR_BAD_ALIGNMENT,
    FLAT_ERR_BAD_FLAGS,
    FLAT_ERR_BAD_HEADER_SIZE,
    FLAT_ERR_BAD_MAGIC,
    FLAT_ERR_BAD_SECTION_COUNT,
    FLAT_ERR_BAD_SECTION_KIND,
    FLAT_ERR_BAD_VERSION,
    FLAT_ERR_CHECKSUM_MISMATCH,
    FLAT_ERR_DUPLICATE_SECTION,
    FLAT_ERR_SECTION_OOB,
    FLAT_ERR_SECTION_OVERLAP,
    FLAT_ERR_SECTION_STRIDE,
    FLAT_ERR_SECTION_UNALIGNED,
    FLAT_ERR_SIZE_MISMATCH,
    FLAT_HEADER_SIZE,
    FieldSpec,
    FlatSectionDesc,
    IMPORT_FLAG_MODULE,
    IMPORT_FLAG_NESTED,
    IMPORT_FLAG_NONE,
    IMPORT_FLAG_PRIVATE,
    IMPORT_FLAG_RESOLVED,
    IMPORT_FLAG_WILDCARD,
    OpId,
    OriginKind,
    OriginMutability,
    OriginRecord,
    OriginRef,
    PARAM_FLAG_UNSIGNED,
    PARAM_SPEC_HAS_DEFAULT,
    PARAM_SPEC_KWONLY,
    ParamExprId,
    ParamExprNode,
    ParamOpKind,
    ParamSpec,
    RegionId,
    VIS_PUBLIC,
    ValueId,
)
from mo_v4.mojoc_base.base_image import (
    BASE_ERR_MMAP,
    BASE_ERR_VALIDATION,
    BASE_IMAGE_DURABILITY_HIGH,
    BASE_IMAGE_SCHEMA_SALT,
    BASE_IMAGE_SECTION_COUNT,
    BaseImageBuilder,
    FrozenBaseImage,
    base_image_cache_path,
    compute_composite_base_source_sha,
    merge_core_module_into,
)
from mo_v4.mojoc_base.dump_golden import (
    dump_base_image_golden_json,
    write_base_image_golden_json,
)
from mo_v4.mojoc_base.lower import (
    build_external_symbol_seed,
    lower_mojoc_to_core_ir,
)
from mo_v4.mojoc_base.mmap import (
    MADV_RANDOM,
    MADV_SEQUENTIAL,
    MMAP_ERR_BOUNDS_OOB,
    MMAP_ERR_OPEN_FAILED,
    MMAP_ERR_TOO_SMALL,
    MMAP_ERR_UNALIGNED,
    MmapError,
    MmapRegion,
    O_CLOEXEC,
    O_RDONLY,
    atomic_write_file,
    ensure_dir_all,
    posix_close,
    posix_fadvise_dontneed,
    posix_getpid,
    posix_open,
    posix_unlink,
)
from mo_v4.mojoc_base.mpkg import (
    MPKGHeader,
    MojoVersion,
    discover_extra_mojoc_paths,
    find_default_std_mojoc_path,
)


def _tmp_dir() -> String:
    return String("/tmp/mo_v4_test_base_image_", posix_getpid())


def _sort_u64(mut vals: List[UInt64]):
    var n = len(vals)
    for i in range(1, n):
        var key = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > key:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = key


def _build_rich_core_module() -> CoreModule:
    var m = CoreModule()

    # Strings
    var s_pkg = m.intern_str("demo")
    var s_mod = m.intern_str("math_ops")
    var s_mod_fq = m.intern_str("demo.math_ops")
    var s_int = m.intern_str("Int")
    var s_dtype_i64 = m.intern_str("DType.int64")
    var s_copyable = m.intern_str("Copyable")
    var s_copyable_fq = m.intern_str("demo.math_ops.Copyable")
    var s_anytype = m.intern_str("AnyType")
    var s_anytype_fq = m.intern_str("demo.math_ops.AnyType")
    var s_vec = m.intern_str("Vec")
    var s_vec_fq = m.intern_str("demo.math_ops.Vec")
    var s_t = m.intern_str("T")
    var s_n = m.intern_str("N")
    var s_x = m.intern_str("x")
    var s_y = m.intern_str("y")
    var s_add = m.intern_str("add")
    var s_add_fq = m.intern_str("demo.math_ops.add")
    var s_self = m.intern_str("self")
    var s_scale = m.intern_str("scale")
    var s_scale_fq = m.intern_str("demo.math_ops.Vec.scale")
    var s_myint = m.intern_str("MyInt")
    var s_myint_fq = m.intern_str("demo.math_ops.MyInt")
    var s_cond = m.intern_str("N > 0")
    var s_default_n = m.intern_str("4")

    # Origins (TIER_BASE)
    var o_imm = m.origins.intern_base(OriginRecord.static_origin(OriginMutability.IMM))
    var o_mut = m.origins.intern_base(OriginRecord.external(OriginMutability.MUT))
    var u_members = List[OriginRef]()
    u_members.append(o_mut)
    u_members.append(o_imm)
    var o_union = m.origins.intern_base_union(OriginMutability.MUT, u_members)
    _ = o_union

    # Param expressions
    var pe_4 = m.param_exprs.int_const(Int64(4))
    var pe_1 = m.param_exprs.int_const(Int64(1))
    var pe_cond = m.param_exprs.unknown_symbolic(s_cond)
    var pe_def_n = m.param_exprs.int_const(Int64(4))
    _ = s_default_n

    # Types (alias-preserving: Int -> ALIAS_REF over SIMD[DType.int64, 1])
    var ty_dtype_i64 = m.types.dtype_type(s_dtype_i64, UInt32(64))
    var ty_simd_i64_1 = m.types.simd_type(ty_dtype_i64, pe_1)
    var int_alias_decl = DeclId(UInt32(6))
    var ty_int = m.types.alias_ref(int_alias_decl, s_int, ty_simd_i64_1)
    var ty_t = m.types.type_param(DeclId(UInt32(4)), s_t)
    var ty_void = m.types.void_type()

    # Package & Module
    var mod_id = m.add_module(s_mod, s_mod_fq)
    var d_pkg = CoreDecl()
    d_pkg.kind = CoreDeclKind.PACKAGE
    d_pkg.visibility = VIS_PUBLIC
    d_pkg.flags = DECL_FLAG_PUBLIC
    d_pkg.name = s_pkg
    d_pkg.qualified_name = s_pkg
    _ = m.add_decl(d_pkg)  # decl 0

    var d_mod = CoreDecl()
    d_mod.kind = CoreDeclKind.MODULE
    d_mod.visibility = VIS_PUBLIC
    d_mod.flags = DECL_FLAG_PUBLIC
    d_mod.name = s_mod
    d_mod.qualified_name = s_mod_fq
    d_mod.module_id = mod_id
    _ = m.add_decl(d_mod)  # decl 1

    # Traits: AnyType (2), Copyable (3) inheriting AnyType
    var d_any = CoreDecl()
    d_any.kind = CoreDeclKind.TRAIT
    d_any.visibility = VIS_PUBLIC
    d_any.flags = DECL_FLAG_PUBLIC
    d_any.name = s_anytype
    d_any.qualified_name = s_anytype_fq
    d_any.module_id = mod_id
    var any_id = m.add_decl(d_any)  # decl 2

    var d_copy = CoreDecl()
    d_copy.kind = CoreDeclKind.TRAIT
    d_copy.visibility = VIS_PUBLIC
    d_copy.flags = DECL_FLAG_PUBLIC
    d_copy.name = s_copyable
    d_copy.qualified_name = s_copyable_fq
    d_copy.module_id = mod_id
    var cf_copy_any = m.add_conformance(
        ConformanceSpec(
            subject_decl=DeclId(UInt32(3)),
            trait_decl=any_id,
            subject_type=m.types.trait_type(DeclId(UInt32(3)), s_copyable),
            trait_type=m.types.trait_type(any_id, s_anytype),
            kind=CONF_PARENT_TRAIT,
            flags=UInt8(0),
            reserved=UInt16(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    d_copy.conformance_start = cf_copy_any
    d_copy.conformance_count = UInt32(1)
    var copy_id = m.add_decl(d_copy)  # decl 3

    # Struct: Vec[T: Copyable, *, N: Int = 4] with fields x, y and conditional conformance
    var ty_copy = m.types.trait_type(copy_id, s_copyable)
    var pc_idx = m.add_constraint(
        ConstraintSpec(
            kind=CONSTRAINT_CONFORMS,
            flags=UInt8(0),
            reserved=UInt16(0),
            lhs_type=ty_t,
            rhs_type=ty_copy,
            prop_expr=ParamExprId.INVALID,
            subject_decl=DeclId.INVALID,
            trait_decl=copy_id,
        )
    )
    var p_start = m.add_param(
        ParamSpec(
            name=s_t,
            type_id=ty_copy,
            default_expr=ParamExprId.INVALID,
            origin=o_imm,
            flags=UInt32(0),
            index=UInt32(0),
            constraint_start=pc_idx,
            constraint_count=UInt32(1),
        )
    )
    _ = m.add_param(
        ParamSpec(
            name=s_n,
            type_id=ty_int,
            default_expr=pe_def_n,
            origin=o_imm,
            flags=PARAM_SPEC_KWONLY | PARAM_SPEC_HAS_DEFAULT,
            index=UInt32(1),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var f_start = m.add_field(
        FieldSpec(
            name=s_x,
            type_id=ty_int,
            default_expr=ParamExprId.INVALID,
            origin=o_imm,
            offset_index=UInt32(0),
            flags=UInt32(0),
        )
    )
    _ = m.add_field(
        FieldSpec(
            name=s_y,
            type_id=ty_int,
            default_expr=ParamExprId.INVALID,
            origin=o_imm,
            offset_index=UInt32(1),
            flags=UInt32(0),
        )
    )
    var cond_c_idx = m.add_constraint(
        ConstraintSpec(
            kind=CONSTRAINT_PROP,
            flags=UInt8(0),
            reserved=UInt16(0),
            lhs_type=TypeId.INVALID,
            rhs_type=TypeId.INVALID,
            prop_expr=pe_cond,
            subject_decl=DeclId.INVALID,
            trait_decl=DeclId.INVALID,
        )
    )
    var vec_ty = m.types.struct_type(DeclId(UInt32(4)), s_vec)
    var cf_vec_start = m.add_conformance(
        ConformanceSpec(
            subject_decl=DeclId(UInt32(4)),
            trait_decl=copy_id,
            subject_type=vec_ty,
            trait_type=ty_copy,
            kind=CONF_CONDITIONAL,
            flags=UInt8(0),
            reserved=UInt16(0),
            constraint_start=cond_c_idx,
            constraint_count=UInt32(1),
        )
    )
    _ = m.add_conformance(
        ConformanceSpec(
            subject_decl=DeclId(UInt32(4)),
            trait_decl=any_id,
            subject_type=vec_ty,
            trait_type=m.types.trait_type(any_id, s_anytype),
            kind=CONF_IMPLEMENTS,
            flags=UInt8(0),
            reserved=UInt16(0),
            constraint_start=UInt32(0),
            constraint_count=UInt32(0),
        )
    )
    var d_vec = CoreDecl()
    d_vec.kind = CoreDeclKind.STRUCT
    d_vec.visibility = VIS_PUBLIC
    d_vec.flags = DECL_FLAG_PUBLIC | DECL_FLAG_REGISTER_PASSABLE | DECL_FLAG_COPYABLE
    d_vec.name = s_vec
    d_vec.qualified_name = s_vec_fq
    d_vec.module_id = mod_id
    d_vec.type_id = vec_ty
    d_vec.param_start = p_start
    d_vec.param_count = UInt32(2)
    d_vec.field_start = f_start
    d_vec.field_count = UInt32(2)
    d_vec.conformance_start = cf_vec_start
    d_vec.conformance_count = UInt32(2)
    var vec_id = m.add_decl(d_vec)  # decl 4

    # Struct method: Vec.scale(mut self, x: Int = 4) raises -> Int
    var a_scale_start = m.add_arg(
        ArgSpec(
            name=s_self,
            type_id=vec_ty,
            convention=ArgConvention.MUT,
            flags=UInt8(0),
            reserved=UInt16(0),
            origin=o_mut,
            default_expr=ParamExprId.INVALID,
            index=UInt32(0),
        )
    )
    _ = m.add_arg(
        ArgSpec(
            name=s_x,
            type_id=ty_int,
            convention=ArgConvention.READ,
            flags=ARG_SPEC_HAS_DEFAULT | ARG_SPEC_KWONLY,
            reserved=UInt16(0),
            origin=o_imm,
            default_expr=pe_4,
            index=UInt32(1),
        )
    )
    var wc_idx = m.add_constraint(
        ConstraintSpec(
            kind=CONSTRAINT_EQ,
            flags=UInt8(0),
            reserved=UInt16(0),
            lhs_type=ty_t,
            rhs_type=ty_int,
            prop_expr=ParamExprId.INVALID,
            subject_decl=DeclId.INVALID,
            trait_decl=DeclId.INVALID,
        )
    )
    var d_scale = CoreDecl()
    d_scale.kind = CoreDeclKind.FN
    d_scale.visibility = VIS_PUBLIC
    d_scale.flags = DECL_FLAG_PUBLIC | DECL_FLAG_METHOD | DECL_FLAG_RAISES | DECL_FLAG_ASYNC
    d_scale.name = s_scale
    d_scale.qualified_name = s_scale_fq
    d_scale.module_id = mod_id
    d_scale.parent_decl = vec_id
    d_scale.return_type = ty_int
    d_scale.arg_start = a_scale_start
    d_scale.arg_count = UInt32(2)
    d_scale.constraint_start = wc_idx
    d_scale.constraint_count = UInt32(1)
    var scale_id = m.add_decl(d_scale)  # decl 5

    # Attach body region/block/op to Vec.scale
    var reg = m.new_region(parent_decl=scale_id)
    var blk = m.new_block(reg)
    var arg_v = m.add_block_arg(blk, ty_int, o_imm)
    var ops_in = List[ValueId]()
    ops_in.append(arg_v)
    var res_tys = List[TypeId]()
    res_tys.append(ty_int)
    var no_regs = List[RegionId]()
    _ = m.add_op_spans(
        blk,
        CoreOp.make(CoreOpKind.LIT_RETURN, type_id=ty_int, origin=o_imm),
        ops_in,
        res_tys,
        no_regs,
    )
    m.attach_body_to_decl(scale_id, reg)

    # Alias: MyInt = Int (decl 6)
    var d_alias = CoreDecl()
    d_alias.kind = CoreDeclKind.ALIAS
    d_alias.visibility = VIS_PUBLIC
    d_alias.flags = DECL_FLAG_PUBLIC
    d_alias.name = s_myint
    d_alias.qualified_name = s_myint_fq
    d_alias.module_id = mod_id
    d_alias.type_id = ty_int
    d_alias.value_expr = pe_4
    _ = m.add_decl(d_alias)  # decl 6

    # Two overloaded functions named `add` (decls 7 and 8)
    var a1 = m.add_arg(
        ArgSpec(
            name=s_x,
            type_id=ty_int,
            convention=ArgConvention.READ,
            flags=UInt8(0),
            reserved=UInt16(0),
            origin=o_imm,
            default_expr=ParamExprId.INVALID,
            index=UInt32(0),
        )
    )
    var d_add1 = CoreDecl()
    d_add1.kind = CoreDeclKind.FN
    d_add1.visibility = VIS_PUBLIC
    d_add1.flags = DECL_FLAG_PUBLIC | DECL_FLAG_STATIC
    d_add1.name = s_add
    d_add1.qualified_name = s_add_fq
    d_add1.module_id = mod_id
    d_add1.return_type = ty_int
    d_add1.arg_start = a1
    d_add1.arg_count = UInt32(1)
    _ = m.add_decl(d_add1)  # decl 7

    var a2 = m.add_arg(
        ArgSpec(
            name=s_x,
            type_id=ty_int,
            convention=ArgConvention.VAR,
            flags=UInt8(0),
            reserved=UInt16(0),
            origin=o_mut,
            default_expr=ParamExprId.INVALID,
            index=UInt32(0),
        )
    )
    _ = m.add_arg(
        ArgSpec(
            name=s_y,
            type_id=ty_int,
            convention=ArgConvention.OUT,
            flags=UInt8(0),
            reserved=UInt16(0),
            origin=o_mut,
            default_expr=ParamExprId.INVALID,
            index=UInt32(1),
        )
    )
    var d_add2 = CoreDecl()
    d_add2.kind = CoreDeclKind.FN
    d_add2.visibility = VIS_PUBLIC
    d_add2.flags = DECL_FLAG_PUBLIC
    d_add2.name = s_add
    d_add2.qualified_name = s_add_fq
    d_add2.module_id = mod_id
    d_add2.return_type = ty_void
    d_add2.arg_start = a2
    d_add2.arg_count = UInt32(2)
    _ = m.add_decl(d_add2)  # decl 8

    return m^


def _write_tampered_and_expect_code(
    path: String,
    data: List[UInt8],
    expected_kind: Int32,
    expected_code: Int32,
    verify_checksum: Bool = False,
) raises:
    try:
        atomic_write_file(path, Span(data))
    except err:
        raise Error(String("write tampered failed: ", err))
    var caught = False
    try:
        var _img = FrozenBaseImage.open(path, verify_checksum=verify_checksum)
        _ = _img.file_size()
    except err:
        caught = True
        assert_equal(err.kind, expected_kind, String("kind mismatch for ", path))
        assert_equal(err.code, expected_code, String("code mismatch for ", path))
    assert_true(caught, String("expected open failure for ", path))
    _ = posix_unlink(path)


def test_mmap_region_roundtrip_and_guards() raises:
    var dir = _tmp_dir()
    ensure_dir_all(dir)
    var p = String(dir, "/mmap_rt.bin")
    var content = String("0123456789ABCDEFzero_copy_mmap_test_payload_64b!")
    atomic_write_file(p, content.as_bytes())

    var reg = MmapRegion.open_readonly(p, min_size=1)
    assert_true(reg.is_open())
    assert_equal(reg.length(), content.byte_length())
    assert_equal(String(reg.as_string_span(0, reg.length())), content)
    var words = reg.as_span[UInt32](0, 2)
    assert_equal(len(words), 2)
    # Zero-copy address check
    assert_equal(Int(words.unsafe_ptr()), reg.base_addr())

    # Unaligned UInt32 offset rejected
    var unaligned_ok = False
    try:
        _ = reg.as_span[UInt32](1, 1)
    except e:
        unaligned_ok = e.code == MMAP_ERR_UNALIGNED
    assert_true(unaligned_ok, "expected MMAP_ERR_UNALIGNED")

    # Out-of-bounds rejected
    var oob_ok = False
    try:
        _ = reg.as_string_span(reg.length(), 1)
    except e:
        oob_ok = e.code == MMAP_ERR_BOUNDS_OOB
    assert_true(oob_ok, "expected MMAP_ERR_BOUNDS_OOB")

    # madvise returns 0 on valid Linux/macOS mapping
    assert_equal(Int(reg.advise(MADV_SEQUENTIAL)), 0)
    assert_equal(Int(reg.advise(MADV_RANDOM)), 0)

    # Double-close is idempotent
    reg.close()
    assert_false(reg.is_open())
    assert_equal(reg.length(), 0)
    reg.close()

    # Empty file handling
    var ep = String(dir, "/empty.bin")
    var empty = List[UInt8]()
    atomic_write_file(ep, Span(empty))
    var ereg = MmapRegion.open_readonly(ep, min_size=0)
    assert_false(ereg.is_open())
    assert_equal(ereg.length(), 0)
    assert_equal(len(ereg.as_bytes()), 0)

    var too_small_ok = False
    try:
        _ = MmapRegion.open_readonly(ep, min_size=1)
    except e:
        too_small_ok = e.code == MMAP_ERR_TOO_SMALL
    assert_true(too_small_ok, "expected MMAP_ERR_TOO_SMALL")

    # Missing file
    var miss_ok = False
    try:
        _ = MmapRegion.open_readonly(String(dir, "/does_not_exist.bin"))
    except e:
        miss_ok = e.code == MMAP_ERR_OPEN_FAILED
    assert_true(miss_ok, "expected MMAP_ERR_OPEN_FAILED")

    _ = posix_unlink(p)
    _ = posix_unlink(ep)


def test_negative_validation_rejections() raises:
    var dir = _tmp_dir()
    ensure_dir_all(dir)
    var m = _build_rich_core_module()
    var good = BaseImageBuilder.build_bytes(m, toolchain_hash=UInt64(42))

    # 1. Missing file
    var missing_caught = False
    try:
        _ = FrozenBaseImage.open(String(dir, "/nope.moimg"))
    except e:
        missing_caught = (
            e.kind == BASE_ERR_MMAP and e.code == MMAP_ERR_OPEN_FAILED
        )
    assert_true(missing_caught, "1. missing file")

    # 2. Empty 0B
    _write_tampered_and_expect_code(
        String(dir, "/t2_empty.moimg"),
        List[UInt8](),
        BASE_ERR_MMAP,
        MMAP_ERR_TOO_SMALL,
    )

    # 3. Truncated 16B header
    _write_tampered_and_expect_code(
        String(dir, "/t3_hdr16.moimg"),
        List[UInt8](length=16, fill=UInt8(0)),
        BASE_ERR_MMAP,
        MMAP_ERR_TOO_SMALL,
    )

    # 4. Bad magic
    var bad_magic = good.copy()
    bad_magic[0] ^= UInt8(0xFF)
    _write_tampered_and_expect_code(
        String(dir, "/t4_magic.moimg"),
        bad_magic,
        BASE_ERR_VALIDATION,
        FLAT_ERR_BAD_MAGIC,
    )

    # 5. Bad version
    var bad_ver = good.copy()
    MutPointer[BaseImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_ver.unsafe_ptr())
    )[].format_version = UInt32(99)
    _write_tampered_and_expect_code(
        String(dir, "/t5_ver.moimg"),
        bad_ver,
        BASE_ERR_VALIDATION,
        FLAT_ERR_BAD_VERSION,
    )

    # 6. Bad flags
    var bad_flags = good.copy()
    MutPointer[BaseImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_flags.unsafe_ptr())
    )[].flags = UInt32(0xDEAD)
    _write_tampered_and_expect_code(
        String(dir, "/t6_flags.moimg"),
        bad_flags,
        BASE_ERR_VALIDATION,
        FLAT_ERR_BAD_FLAGS,
    )

    # 7. Bad header_size
    var bad_hsz = good.copy()
    MutPointer[BaseImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_hsz.unsafe_ptr())
    )[].header_size = UInt32(128)
    _write_tampered_and_expect_code(
        String(dir, "/t7_hsz.moimg"),
        bad_hsz,
        BASE_ERR_VALIDATION,
        FLAT_ERR_BAD_HEADER_SIZE,
    )

    # 8. Bad alignment
    var bad_align = good.copy()
    MutPointer[BaseImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_align.unsafe_ptr())
    )[].alignment = UInt32(32)
    _write_tampered_and_expect_code(
        String(dir, "/t8_align.moimg"),
        bad_align,
        BASE_ERR_VALIDATION,
        FLAT_ERR_BAD_ALIGNMENT,
    )

    # 9. Bad section_count (> 64)
    var bad_sc = good.copy()
    MutPointer[BaseImageHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bad_sc.unsafe_ptr())
    )[].section_count = UInt32(65)
    _write_tampered_and_expect_code(
        String(dir, "/t9_sc.moimg"),
        bad_sc,
        BASE_ERR_VALIDATION,
        FLAT_ERR_BAD_SECTION_COUNT,
    )

    # 10. Truncated minus 1 byte (size mismatch)
    var trunc = good.copy()
    _ = trunc.pop()
    _write_tampered_and_expect_code(
        String(dir, "/t10_trunc.moimg"),
        trunc,
        BASE_ERR_VALIDATION,
        FLAT_ERR_SIZE_MISMATCH,
    )

    # 11. Unaligned section offset
    var unal = good.copy()
    MutPointer[FlatSectionDesc, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(unal.unsafe_ptr()) + FLAT_HEADER_SIZE
    )[].offset += UInt64(8)
    _write_tampered_and_expect_code(
        String(dir, "/t11_unal.moimg"),
        unal,
        BASE_ERR_VALIDATION,
        FLAT_ERR_SECTION_UNALIGNED,
    )

    # 12. Section OOB
    var oob = good.copy()
    MutPointer[FlatSectionDesc, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(oob.unsafe_ptr()) + FLAT_HEADER_SIZE
    )[].offset = UInt64(len(oob) + 64)
    _write_tampered_and_expect_code(
        String(dir, "/t12_oob.moimg"),
        oob,
        BASE_ERR_VALIDATION,
        FLAT_ERR_SECTION_OOB,
    )

    # 13. Section overlap (make section 1 start at section 0's offset when both non-empty)
    var ov = good.copy()
    var s0_ptr = MutPointer[FlatSectionDesc, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(ov.unsafe_ptr()) + FLAT_HEADER_SIZE
    )
    var off0 = s0_ptr[unsafe_offset=0].offset
    s0_ptr[unsafe_offset=1].offset = off0
    _write_tampered_and_expect_code(
        String(dir, "/t13_ov.moimg"),
        ov,
        BASE_ERR_VALIDATION,
        FLAT_ERR_SECTION_OVERLAP,
    )

    # 14. Bad section kind
    var bk = good.copy()
    MutPointer[FlatSectionDesc, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bk.unsafe_ptr()) + FLAT_HEADER_SIZE
    )[].kind = UInt32(999)
    _write_tampered_and_expect_code(
        String(dir, "/t14_kind.moimg"),
        bk,
        BASE_ERR_VALIDATION,
        FLAT_ERR_BAD_SECTION_KIND,
    )

    # 15. Duplicate section kind
    var dup = good.copy()
    var d_ptr = MutPointer[FlatSectionDesc, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(dup.unsafe_ptr()) + FLAT_HEADER_SIZE
    )
    d_ptr[unsafe_offset=1].kind = d_ptr[unsafe_offset=0].kind
    _write_tampered_and_expect_code(
        String(dir, "/t15_dup.moimg"),
        dup,
        BASE_ERR_VALIDATION,
        FLAT_ERR_DUPLICATE_SECTION,
    )

    # 16. Bad section stride
    var bs = good.copy()
    MutPointer[FlatSectionDesc, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(bs.unsafe_ptr()) + FLAT_HEADER_SIZE
    )[].elem_size = UInt32(7)
    _write_tampered_and_expect_code(
        String(dir, "/t16_stride.moimg"),
        bs,
        BASE_ERR_VALIDATION,
        FLAT_ERR_SECTION_STRIDE,
    )

    # 17. Corrupt payload byte caught by checksum
    var corrupt = good.copy()
    var tail_idx = len(corrupt) - 10
    corrupt[tail_idx] ^= UInt8(0x55)
    _write_tampered_and_expect_code(
        String(dir, "/t17_cksum.moimg"),
        corrupt,
        BASE_ERR_VALIDATION,
        FLAT_ERR_CHECKSUM_MISMATCH,
        verify_checksum=True,
    )


def test_builder_roundtrip_indices_and_golden_json() raises:
    var dir = _tmp_dir()
    var m = _build_rich_core_module()
    var cache_path = BaseImageBuilder.write_to_cache(
        m,
        toolchain_ver="1.3.0",
        source_sha=UInt64(0x0123456789ABCDEF),
        toolchain_hash=UInt64(0xCAFEBABE),
        cache_dir=dir,
    )
    assert_equal(
        cache_path,
        base_image_cache_path("1.3.0", UInt64(0x0123456789ABCDEF), dir),
    )

    var img = FrozenBaseImage.open(
        cache_path, verify_checksum=True, advise_random=True
    )
    assert_true(img.is_open())
    assert_true(img.verify_checksum())
    assert_equal(img.durability(), BASE_IMAGE_DURABILITY_HIGH)
    assert_equal(img.strong_count(), UInt64(1))
    var img2 = img
    assert_equal(img.strong_count(), UInt64(2))
    assert_equal(img2.base_addr(), img.base_addr())

    # Counts & header
    assert_equal(img.module_count(), 1)
    assert_equal(img.decl_count(), 9)
    assert_equal(img.op_count(), 1)
    assert_equal(img.region_count(), 1)
    assert_equal(img.block_count(), 1)
    assert_equal(img.name_index_count(), 9)
    assert_equal(img.conformance_index_count(), 3)
    assert_equal(img.header().section_count, UInt32(BASE_IMAGE_SECTION_COUNT))
    assert_equal(img.header().section_count, UInt32(BASE_IMAGE_SECTION_COUNT))
    assert_equal(img.import_count(), 0)
    assert_equal(img.header().toolchain_hash, UInt64(0xCAFEBABE))
    assert_equal(img.header().source_checksum, UInt64(0x0123456789ABCDEF))

    # Zero-copy address range checks
    var decls = img.decls()
    var base = img.base_addr()
    var end = base + img.file_size()
    assert_true(Int(decls.unsafe_ptr()) >= base + FLAT_HEADER_SIZE)
    assert_true(Int(decls.unsafe_ptr()) < end)

    # Alias preservation: Int stays "Int", NOT "SIMD[...]"
    var scale_d = img.decl_record(UInt32(5)).unsafe_value()
    assert_equal(img.format_type(scale_d.return_type), String("Int"))

    # Per-decl slice views
    assert_equal(len(img.decl_params(UInt32(4))), 2)
    assert_equal(len(img.decl_fields(UInt32(4))), 2)
    assert_equal(len(img.decl_conformances(UInt32(4))), 2)
    assert_equal(len(img.decl_args(UInt32(5))), 2)
    assert_equal(len(img.decl_constraints(UInt32(5))), 1)

    # O(log N) name index (single + overloaded + global + miss)
    var vec_lookup = img.lookup_decl_by_name(UInt32(0), "Vec")
    assert_true(Bool(vec_lookup))
    assert_equal(vec_lookup.unsafe_value().raw, UInt32(4))

    var adds = img.lookup_decls_by_name(UInt32(0), "add")
    assert_equal(len(adds), 2)
    var adds_global = img.lookup_decls_by_name_global("add")
    assert_equal(len(adds_global), 2)
    assert_false(Bool(img.lookup_decl_by_name(UInt32(0), "MissingSymbol")))

    # O(log N) conformance index (hit + miss + subject slice)
    var cf_hit = img.conforms_lookup(UInt32(4), UInt32(3))
    assert_true(Bool(cf_hit))
    assert_equal(cf_hit.unsafe_value().kind, CONF_CONDITIONAL)
    assert_false(Bool(img.conforms_lookup(UInt32(4), UInt32(99))))
    assert_equal(len(img.conformances_for_subject(UInt32(4))), 2)

    # Two-tier OriginTable view directly over mmap
    var ot = img.as_origin_table_view()
    assert_true(ot.is_base_frozen())
    assert_equal(ot.base_len(), img.origin_count())
    var local_ot = ot.fork_local()
    var local_ref = local_ot.intern_local(
        OriginRecord.binding(OriginMutability.MUT, UInt32(0), UInt32(1))
    )
    assert_true(local_ref.is_local())
    assert_equal(ot.local_len(), 0)

    # Canonical golden JSON export
    var jpath = String(dir, "/candidate_golden.json")
    write_base_image_golden_json(
        img,
        jpath,
        source=cache_path,
        mojo_version="Mojo 1.3.0",
        doc_version="1.3.0",
    )
    var jtext = dump_base_image_golden_json(
        img,
        source=cache_path,
        mojo_version="Mojo 1.3.0",
        doc_version="1.3.0",
    )
    assert_true('"schema_version":1' in jtext)
    assert_true('"root_package":"demo"' in jtext)
    assert_true('"packages":{' in jtext)
    assert_true('"modules":{' in jtext)
    assert_true('"structs":{' in jtext)
    assert_true('"traits":{' in jtext)
    assert_true('"functions":{' in jtext)
    assert_true('"aliases":{' in jtext)
    assert_true('"fields":{' in jtext)
    assert_true('"parameters":[' in jtext)
    assert_true('"args":[' in jtext)
    assert_true('"return_type":"Int"' in jtext)
    assert_true('"raises":true' in jtext)
    assert_true('"constraints":"T == Int"' in jtext)
    assert_true('"parent_traits":[' in jtext)
    assert_true('"condition":"N > 0"' in jtext)
    assert_true('"overloaded_groups":1' in jtext)

    _ = posix_unlink(jpath)
    _ = posix_unlink(cache_path)


def test_mmap_open_latency_bench() raises:
    var dir = _tmp_dir()
    ensure_dir_all(dir)
    var m = CoreModule()
    var s_mod = m.intern_str("bench")
    var s_mod_fq = m.intern_str("bench")
    var mod_id = m.add_module(s_mod, s_mod_fq)
    var ty_i = m.types.int_type(UInt32(64))
    var n_decls = 8192
    for i in range(n_decls):
        var nm = m.intern_str(String(t"sym_{i}"))
        var d = CoreDecl()
        d.kind = CoreDeclKind.FN
        d.name = nm
        d.qualified_name = m.intern_str(String(t"bench.sym_{i}"))
        d.module_id = mod_id
        d.return_type = ty_i
        _ = m.add_decl(d)

    var path = String(dir, "/bench.moimg")
    var sz = BaseImageBuilder.write_atomic(m, path)

    # Warm open + header/dir validation + 10 index lookups (n=200)
    comptime N_ITERS: Int = 200
    var warm_ns = List[UInt64](capacity=N_ITERS)
    var warm_cksum_ns = List[UInt64](capacity=N_ITERS)
    for it in range(N_ITERS):
        var t0 = perf_counter_ns()
        var img = FrozenBaseImage.open(path, verify_checksum=False)
        var t1 = perf_counter_ns()
        warm_ns.append(UInt64(t1 - t0))
        _ = img.lookup_decl_by_name(UInt32(0), "sym_4096")
        _ = it

    for _ in range(N_ITERS):
        var t0 = perf_counter_ns()
        var img = FrozenBaseImage.open(path, verify_checksum=True)
        var t1 = perf_counter_ns()
        warm_cksum_ns.append(UInt64(t1 - t0))
        _ = img.decl_count()

    # Best-effort cold open using POSIX_FADV_DONTNEED
    var cold_ns = List[UInt64](capacity=50)
    for _ in range(50):
        var fd = posix_open(path, O_RDONLY | O_CLOEXEC, 0)
        if fd >= 0:
            _ = posix_fadvise_dontneed(fd, Int64(0))
            _ = posix_close(fd)
        var t0 = perf_counter_ns()
        var img = FrozenBaseImage.open(path, verify_checksum=False)
        var t1 = perf_counter_ns()
        cold_ns.append(UInt64(t1 - t0))
        _ = img.decl_count()

    _sort_u64(warm_ns)
    _sort_u64(warm_cksum_ns)
    _sort_u64(cold_ns)
    var w_med_us = Int(warm_ns[N_ITERS // 2] // UInt64(1000))
    var w_p95_us = Int(warm_ns[(N_ITERS * 95) // 100] // UInt64(1000))
    var w_p99_us = Int(warm_ns[(N_ITERS * 99) // 100] // UInt64(1000))
    var cksum_med_us = Int(warm_cksum_ns[N_ITERS // 2] // UInt64(1000))
    var c_med_us = Int(cold_ns[25] // UInt64(1000))
    var c_p95_us = Int(cold_ns[47] // UInt64(1000))
    print(
        t"mmap_bench bytes={sz} decls={n_decls}"
        t" warm_med={w_med_us}us warm_p95={w_p95_us}us"
        t" warm_p99={w_p99_us}us"
        t" warm_cksum_med={cksum_med_us}us"
        t" fadvise_cold_med={c_med_us}us fadvise_cold_p95={c_p95_us}us"
    )
    # Warm open must easily meet <= 5 ms (5000 us) target.
    assert_true(w_med_us < 5000, "warm open median exceeded 5 ms")
    _ = posix_unlink(path)


def test_imports_section_roundtrip_and_sorting() raises:
    var dir = _tmp_dir()
    ensure_dir_all(dir)
    var m = _build_rich_core_module()
    var s_m2 = m.intern_str("other")
    var s_m2_fq = m.intern_str("demo.other")
    var mod0 = ModuleId(UInt32(0))
    var mod1 = m.add_module(s_m2, s_m2_fq)

    var s_std_mem = m.intern_str("std.memory")
    var s_std_os = m.intern_str("std.os")
    var s_alloc = m.intern_str("alloc")
    var s_priv_alloc = m.intern_str("_alloc")
    var s_star = m.intern_str("*")
    var s_path = m.intern_str("path")
    var s_std_os_path = m.intern_str("std.os.path")
    var s_report = m.intern_str("Report")

    # Insert deliberately unsorted across both modules and all import kinds.
    _ = m.add_import(
        CoreImportRecord(
            module_id=mod1,
            source_module=s_std_mem,
            source_name=s_alloc,
            export_name=s_priv_alloc,
            relative_level=UInt16(0),
            flags=IMPORT_FLAG_NONE,
            reserved=UInt32(0),
        )
    )
    _ = m.add_import(
        CoreImportRecord(
            module_id=mod0,
            source_module=s_std_os_path,
            source_name=SymId.INVALID,
            export_name=s_path,
            relative_level=UInt16(0),
            flags=IMPORT_FLAG_RESOLVED | IMPORT_FLAG_MODULE | IMPORT_FLAG_PRIVATE,
            reserved=UInt32(0),
        )
    )
    _ = m.add_import(
        CoreImportRecord(
            module_id=mod1,
            source_module=s_std_os,
            source_name=s_star,
            export_name=s_star,
            relative_level=UInt16(1),
            flags=IMPORT_FLAG_WILDCARD,
            reserved=UInt32(0),
        )
    )
    _ = m.add_import(
        CoreImportRecord(
            module_id=mod0,
            source_module=SymId.INVALID,
            source_name=s_report,
            export_name=s_report,
            relative_level=UInt16(2),
            flags=IMPORT_FLAG_NONE,
            reserved=UInt32(0),
        )
    )
    _ = m.add_import(
        CoreImportRecord(
            module_id=mod0,
            source_module=s_std_mem,
            source_name=SymId.INVALID,
            export_name=s_alloc,
            relative_level=UInt16(0),
            flags=IMPORT_FLAG_RESOLVED | IMPORT_FLAG_MODULE | IMPORT_FLAG_NESTED,
            reserved=UInt32(0),
        )
    )

    var p = BaseImageBuilder.write_to_cache(
        m,
        toolchain_ver="1.3.0",
        source_sha=UInt64(0x1122334455667788),
        toolchain_hash=UInt64(0xABCDEF01),
        cache_dir=dir,
    )
    var img = FrozenBaseImage.open(p, verify_checksum=True)
    assert_equal(img.header().section_count, UInt32(BASE_IMAGE_SECTION_COUNT))
    assert_equal(img.import_count(), 5)

    var all_imps = img.imports()
    assert_equal(len(all_imps), 5)
    for i in range(1, len(all_imps)):
        var prev = all_imps[i - 1]
        var cur = all_imps[i]
        assert_true(
            prev.module_id < cur.module_id
            or (
                prev.module_id == cur.module_id
                and prev.export_name_sym <= cur.export_name_sym
            ),
            "SEC_IMPORTS must be sorted by (module_id, export_name_sym, ...)",
        )

    var m0_imps = img.imports_for_module(mod0.raw)
    assert_equal(len(m0_imps), 3)
    var saw_empty_src = False
    var saw_nested = False
    var saw_priv_mod = False
    for i in range(len(m0_imps)):
        var r = m0_imps[i]
        if r.source_module_sym == INVALID_RAW_ID and r.relative_level == UInt16(2):
            saw_empty_src = True
            assert_equal(String(img.get_str(r.export_name_sym)), String("Report"))
        if (r.flags & IMPORT_FLAG_NESTED) != UInt16(0):
            saw_nested = True
        if (r.flags & (IMPORT_FLAG_PRIVATE | IMPORT_FLAG_MODULE | IMPORT_FLAG_RESOLVED)) == (
            IMPORT_FLAG_PRIVATE | IMPORT_FLAG_MODULE | IMPORT_FLAG_RESOLVED
        ):
            saw_priv_mod = True
    assert_true(saw_empty_src, "expected relative_level=2 empty-source import")
    assert_true(saw_nested, "expected IMPORT_FLAG_NESTED import")
    assert_true(saw_priv_mod, "expected private resolved module import")

    var m1_imps = img.imports_for_module(mod1.raw)
    assert_equal(len(m1_imps), 2)
    var saw_wc = False
    var saw_renamed = False
    for i in range(len(m1_imps)):
        var r = m1_imps[i]
        if (r.flags & IMPORT_FLAG_WILDCARD) != UInt16(0):
            saw_wc = True
            assert_equal(r.relative_level, UInt16(1))
        if String(img.get_str(r.source_name_sym)) == String("alloc") and String(img.get_str(r.export_name_sym)) == String("_alloc"):
            saw_renamed = True
    assert_true(saw_wc, "expected wildcard import")
    assert_true(saw_renamed, "expected renamed import alloc -> _alloc")

    assert_equal(len(img.imports_for_module(UInt32(999))), 0)
    _ = posix_unlink(p)


def test_decl_meta_section_roundtrip_and_lookup() raises:
    var dir = _tmp_dir()
    ensure_dir_all(dir)
    var m = CoreModule()
    var mod_name = m.intern_str("m")
    var mod0 = m.add_module(mod_name, mod_name)

    var d0_rec = CoreDecl()
    d0_rec.kind = CoreDeclKind.FN
    d0_rec.name = m.intern_str("old_fn")
    d0_rec.qualified_name = m.intern_str("m.old_fn")
    d0_rec.module_id = mod0
    var d0 = m.add_decl(d0_rec)

    var d1_rec = CoreDecl()
    d1_rec.kind = CoreDeclKind.FN
    d1_rec.name = m.intern_str("plain_fn")
    d1_rec.qualified_name = m.intern_str("m.plain_fn")
    d1_rec.module_id = mod0
    var d1 = m.add_decl(d1_rec)

    var d2_rec = CoreDecl()
    d2_rec.kind = CoreDeclKind.STRUCT
    d2_rec.name = m.intern_str("StableStruct")
    d2_rec.qualified_name = m.intern_str("m.StableStruct")
    d2_rec.module_id = mod0
    var d2 = m.add_decl(d2_rec)

    # Insert out of decl_id order to verify builder heapsort.
    _ = m.add_decl_meta(
        CoreDeclMeta(
            d2, SymId.INVALID, SymId.INVALID, m.intern_str("1.3")
        )
    )
    _ = m.add_decl_meta(
        CoreDeclMeta(
            d0,
            m.intern_str("use new_fn instead"),
            m.intern_str("new_fn"),
            m.intern_str("1.0"),
        )
    )

    var p = BaseImageBuilder.write_to_cache(
        m,
        toolchain_ver="1.3.0",
        source_sha=UInt64(0x2233445566778899),
        toolchain_hash=UInt64(0xCAFEBABE),
        cache_dir=dir,
    )
    var img = FrozenBaseImage.open(p, verify_checksum=True)
    assert_equal(img.header().section_count, UInt32(BASE_IMAGE_SECTION_COUNT))
    assert_equal(img.decl_meta_count(), 2)

    var all_dm = img.decl_metas()
    assert_true(all_dm[0].decl_id < all_dm[1].decl_id)

    var dm0 = img.decl_meta(d0.raw)
    assert_true(dm0 is not None)
    assert_equal(String(img.get_str(dm0.value().deprecated_sym)), "use new_fn instead")
    assert_equal(String(img.get_str(dm0.value().replacement_sym)), "new_fn")
    assert_equal(String(img.get_str(dm0.value().since_version_sym)), "1.0")

    assert_true(img.decl_meta(d1.raw) is None)

    var dm2 = img.decl_meta(d2.raw)
    assert_true(dm2 is not None)
    assert_equal(dm2.value().deprecated_sym, INVALID_RAW_ID)
    assert_equal(String(img.get_str(dm2.value().since_version_sym)), "1.3")

    assert_true(img.decl_meta(UInt32(999)) is None)
    assert_true(img.decl_meta(INVALID_RAW_ID) is None)
    _ = posix_unlink(p)


def _write_synthetic_mpkg_v2(
    path: String,
    mlir_checksum: String,
    uncomp_size: UInt64,
    major: UInt8 = UInt8(1),
    minor: UInt8 = UInt8(3),
    patch: UInt16 = UInt16(0),
) raises:
    var buf = List[UInt8]()
    # Magic "MPKG"
    buf.append(UInt8(ord("M")))
    buf.append(UInt8(ord("P")))
    buf.append(UInt8(ord("K")))
    buf.append(UInt8(ord("G")))
    # Format version 2 + 3 reserved bytes
    buf.append(UInt8(2))
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    # mojo_version (major, minor, patch_le16, empty label cstr)
    buf.append(major)
    buf.append(minor)
    buf.append(UInt8(patch & UInt16(0xFF)))
    buf.append(UInt8((patch >> UInt16(8)) & UInt16(0xFF)))
    buf.append(UInt8(0))
    # modular_version (26.8.0, empty label cstr)
    buf.append(UInt8(26))
    buf.append(UInt8(8))
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    # mlir_checksum cstr
    var cbs = mlir_checksum.as_bytes()
    for i in range(len(cbs)):
        buf.append(cbs[i])
    buf.append(UInt8(0))
    # uncompressed_size LE64
    for i in range(8):
        buf.append(UInt8((uncomp_size >> UInt64(i * 8)) & UInt64(0xFF)))
    # Pad header to 8-byte alignment
    while (len(buf) % 8) != 0:
        buf.append(UInt8(0))
    atomic_write_file(path, Span(buf))


def test_merge_core_module_into_all_tables() raises:
    var dir = _tmp_dir()
    ensure_dir_all(dir)
    var img_path = join(dir, "merged_synth.moimg")

    # Build `dst` mimicking `std`.
    var dst = CoreModule()
    var dst_mod_std = dst.add_module(
        dst.intern_str("std"), dst.intern_str("std")
    )
    var dst_mod_b = dst.add_module(
        dst.intern_str("builtin"),
        dst.intern_str("std.builtin"),
        parent_module=dst_mod_std,
    )
    var dst_trait_rec = CoreDecl()
    dst_trait_rec.kind = CoreDeclKind.TRAIT
    dst_trait_rec.visibility = VIS_PUBLIC
    dst_trait_rec.flags = DECL_FLAG_PUBLIC
    dst_trait_rec.name = dst.intern_str("MyTrait")
    dst_trait_rec.qualified_name = dst.intern_str("std.builtin.MyTrait")
    dst_trait_rec.module_id = dst_mod_b
    var dst_trait_id = dst.add_decl(dst_trait_rec)

    var dst_err_rec = CoreDecl()
    dst_err_rec.kind = CoreDeclKind.STRUCT
    dst_err_rec.name = dst.intern_str("StdErr")
    dst_err_rec.qualified_name = dst.intern_str("std.builtin.StdErr")
    dst_err_rec.module_id = dst_mod_b
    var dst_err_id = dst.add_decl(dst_err_rec)

    var dst_fn_uniq = CoreDecl()
    dst_fn_uniq.kind = CoreDeclKind.FN
    dst_fn_uniq.name = dst.intern_str("helper_fn")
    dst_fn_uniq.qualified_name = dst.intern_str("std.builtin.helper_fn")
    dst_fn_uniq.module_id = dst_mod_b
    var dst_fn_uniq_id = dst.add_decl(dst_fn_uniq)

    var dst_ov1 = CoreDecl()
    dst_ov1.kind = CoreDeclKind.FN
    dst_ov1.name = dst.intern_str("ov_fn")
    dst_ov1.qualified_name = dst.intern_str("std.builtin.ov_fn")
    dst_ov1.module_id = dst_mod_b
    _ = dst.add_decl(dst_ov1)

    var dst_ov2 = CoreDecl()
    dst_ov2.kind = CoreDeclKind.FN
    dst_ov2.name = dst.intern_str("ov_fn")
    dst_ov2.qualified_name = dst.intern_str("std.builtin.ov_fn")
    dst_ov2.module_id = dst_mod_b
    _ = dst.add_decl(dst_ov2)

    # Pre-existing extension in dst with INVALID type_id (must never collapse).
    var dst_ext = CoreDecl()
    dst_ext.kind = CoreDeclKind.EXTENSION
    dst_ext.name = dst.intern_str("extension:String")
    dst_ext.qualified_name = dst.intern_str("std.builtin.extension:String")
    dst_ext.module_id = dst_mod_b
    dst_ext.type_id = TypeId.INVALID
    _ = dst.add_decl(dst_ext)

    # Pre-existing import in dst.std.builtin (must dedup when merged).
    _ = dst.add_import(
        CoreImportRecord(
            module_id=dst_mod_b,
            source_module=dst.intern_str("std.other"),
            source_name=dst.intern_str("Foo"),
            export_name=dst.intern_str("Foo"),
            relative_level=UInt16(0),
            flags=IMPORT_FLAG_RESOLVED,
            reserved=UInt32(0),
        )
    )
    # Pre-existing decl meta for dst_trait_id (stub meta must be skipped).
    _ = dst.add_decl_meta(
        CoreDeclMeta(
            dst_trait_id,
            dst.intern_str("old trait"),
            SymId.INVALID,
            dst.intern_str("1.0"),
        )
    )
    # Pre-seed one op/value/block/region in dst so SSA bases are non-zero.
    var dst_i64 = dst.types.int_type(64, False)
    var dst_o0 = dst.origins.intern_base(OriginRecord.external(OriginMutability.IMM))
    dst.value_types.append(dst_i64)
    dst.value_origins.append(dst_o0)
    dst.operands.append(ValueId(UInt32(0)))
    dst.result_values.append(ValueId(UInt32(0)))
    dst.block_args.append(ValueId(UInt32(0)))
    dst.block_ops.append(OpId(UInt32(0)))
    dst.region_blocks.append(BlockId(UInt32(0)))
    dst.op_regions.append(RegionId(UInt32(0)))
    dst.blocks.append(CoreBlock(UInt32(0), UInt32(1), UInt32(0), UInt32(1)))
    dst.regions.append(
        CoreRegion(OpId(UInt32(0)), dst_fn_uniq_id, UInt32(0), UInt32(1))
    )
    dst.ops.append(CoreOp.make(CoreOpKind.LIT_CALL, type_id=dst_i64))
    var dst_mod_count_before = len(dst.modules)
    var dst_decl_count_before = len(dst.decls)
    var dst_pe_count_before = len(dst.param_exprs.nodes)

    # Build `src` mimicking a third-party package referencing `std` stubs.
    var src = CoreModule()
    # Child module placed BEFORE parent module to exercise 2-pass parent remap.
    var src_mod_sub = src.add_module(
        src.intern_str("sub"),
        src.intern_str("ext.sub"),
        parent_module=ModuleId(UInt32(1)),
    )
    var src_mod_ext = src.add_module(
        src.intern_str("ext"), src.intern_str("ext")
    )
    var src_mod_b = src.add_module(
        src.intern_str("builtin"), src.intern_str("std.builtin")
    )

    # External stubs pointing to dst decls.
    var stub_trait = CoreDecl()
    stub_trait.kind = CoreDeclKind.TRAIT
    stub_trait.flags = DECL_FLAG_EXTERNAL
    stub_trait.name = src.intern_str("MyTrait")
    stub_trait.qualified_name = src.intern_str("std.builtin.MyTrait")
    stub_trait.module_id = src_mod_b
    var stub_trait_id = src.add_decl(stub_trait)
    # Stub decl_meta must NOT be copied on merge.
    _ = src.add_decl_meta(
        CoreDeclMeta(
            stub_trait_id,
            src.intern_str("stub deprecated"),
            SymId.INVALID,
            SymId.INVALID,
        )
    )

    var stub_err = CoreDecl()
    stub_err.kind = CoreDeclKind.STRUCT
    stub_err.flags = DECL_FLAG_EXTERNAL
    stub_err.name = src.intern_str("StdErr")
    stub_err.qualified_name = src.intern_str("std.builtin.StdErr")
    stub_err.module_id = src_mod_b
    var stub_err_id = src.add_decl(stub_err)

    var stub_fn_uniq = CoreDecl()
    stub_fn_uniq.kind = CoreDeclKind.FN
    stub_fn_uniq.flags = DECL_FLAG_EXTERNAL
    stub_fn_uniq.name = src.intern_str("helper_fn")
    stub_fn_uniq.qualified_name = src.intern_str("std.builtin.helper_fn")
    stub_fn_uniq.module_id = src_mod_b
    var stub_fn_uniq_id = src.add_decl(stub_fn_uniq)

    # External stub matching ambiguous overloaded FN group in dst: must NOT collapse.
    var stub_ov = CoreDecl()
    stub_ov.kind = CoreDeclKind.FN
    stub_ov.flags = DECL_FLAG_EXTERNAL
    stub_ov.name = src.intern_str("ov_fn")
    stub_ov.qualified_name = src.intern_str("std.builtin.ov_fn")
    stub_ov.module_id = src_mod_b
    var stub_ov_id = src.add_decl(stub_ov)

    # Extension decl with INVALID type_id in src: must NOT collapse into dst's extension.
    var src_ext_decl = CoreDecl()
    src_ext_decl.kind = CoreDeclKind.EXTENSION
    src_ext_decl.name = src.intern_str("extension:String")
    src_ext_decl.qualified_name = src.intern_str("std.builtin.extension:String")
    src_ext_decl.module_id = src_mod_b
    src_ext_decl.type_id = TypeId.INVALID
    _ = src.add_decl(src_ext_decl)

    # Origins including UNION origin routed via intern_base_union.
    var so_a = src.origins.intern_base(
        OriginRecord.param(
            OriginMutability.IMM,
            stub_fn_uniq_id.raw,
            src.intern_str("a").raw,
            UInt32(0),
        )
    )
    var so_b = src.origins.intern_base(
        OriginRecord.param(
            OriginMutability.MUT,
            stub_fn_uniq_id.raw,
            src.intern_str("b").raw,
            UInt32(1),
        )
    )
    var so_pair = List[OriginRef]()
    so_pair.append(so_b)
    so_pair.append(so_a)
    var so_union = src.origins.intern_base_union(OriginMutability.MUT, so_pair)

    # ParamExprs including unsigned INT_CONST + sentinel reuse (zero/one/false/true).
    var pe_u42 = src.param_exprs.int_const(Int64(42), unsigned=True)
    var pe_ref_node = ParamExprNode()
    pe_ref_node.op = ParamOpKind.PARAM_REF
    pe_ref_node.sym_id = src.intern_str("N").raw
    pe_ref_node.decl_id = stub_trait_id.raw
    var empty_pe_args = List[ParamExprId]()
    var pe_ref = src.param_exprs._intern_node(pe_ref_node, empty_pe_args)

    # Types including ERROR_TYPE_ID, INT (aux=64), STRUCT, TRAIT, and FN with raises_type in `aux`.
    var src_i64 = src.types.int_type(64, False)
    var src_err_ty = src.types.struct_type(stub_err_id, src.intern_str("StdErr"))
    var src_trait_ty = src.types.trait_type(stub_trait_id, src.intern_str("MyTrait"))
    var fn_arg_tys = List[TypeId]()
    fn_arg_tys.append(ERROR_TYPE_ID)
    fn_arg_tys.append(src_i64)
    var src_fn_ty = src.types.fn_type(
        fn_arg_tys, src_i64, raises=True, raises_type=src_err_ty
    )

    # Real struct + fn in `ext.sub` with params, args, fields, constraints, conformances, SSA body, decl_meta.
    var s_struct = CoreDecl()
    s_struct.kind = CoreDeclKind.STRUCT
    s_struct.name = src.intern_str("Widget")
    s_struct.qualified_name = src.intern_str("ext.sub.Widget")
    s_struct.module_id = src_mod_sub
    s_struct.type_id = TypeId.INVALID

    var pc_start = UInt32(len(src.constraints))
    var pc = ConstraintSpec()
    pc.kind = CONSTRAINT_CONFORMS
    pc.lhs_type = src_i64
    pc.rhs_type = src_trait_ty
    pc.prop_expr = pe_u42
    pc.trait_decl = stub_trait_id
    _ = src.add_constraint(pc)

    s_struct.param_start = UInt32(len(src.params))
    s_struct.param_count = UInt32(1)
    _ = src.add_param(
        ParamSpec(
            name=src.intern_str("N"),
            type_id=src_i64,
            default_expr=pe_u42,
            origin=so_union,
            flags=PARAM_SPEC_HAS_DEFAULT,
            index=UInt32(0),
            constraint_start=pc_start,
            constraint_count=UInt32(1),
        )
    )
    s_struct.field_start = UInt32(len(src.fields))
    s_struct.field_count = UInt32(1)
    _ = src.add_field(
        FieldSpec(
            name=src.intern_str("count"),
            type_id=src_i64,
            default_expr=pe_ref,
            origin=so_a,
            offset_index=UInt32(0),
            flags=UInt32(0),
        )
    )
    var s_struct_id = src.add_decl(s_struct)

    # Conformance linking ext.sub.Widget -> std.builtin.MyTrait (reused!).
    var cf_c_start = UInt32(len(src.constraints))
    var cfc = ConstraintSpec()
    cfc.kind = CONSTRAINT_PROP
    cfc.prop_expr = pe_u42
    cfc.subject_decl = s_struct_id
    cfc.trait_decl = stub_trait_id
    _ = src.add_constraint(cfc)
    src.decls[Int(s_struct_id.raw)].conformance_start = UInt32(len(src.conformances))
    src.decls[Int(s_struct_id.raw)].conformance_count = UInt32(1)
    _ = src.add_conformance(
        ConformanceSpec(
            subject_decl=s_struct_id,
            trait_decl=stub_trait_id,
            subject_type=TypeId.INVALID,
            trait_type=src_trait_ty,
            kind=CONF_CONDITIONAL,
            flags=UInt8(0),
            reserved=UInt16(0),
            constraint_start=cf_c_start,
            constraint_count=UInt32(1),
        )
    )
    _ = src.add_decl_meta(
        CoreDeclMeta(
            s_struct_id,
            src.intern_str("use WidgetV2"),
            src.intern_str("WidgetV2"),
            src.intern_str("1.3"),
        )
    )

    var s_fn = CoreDecl()
    s_fn.kind = CoreDeclKind.FN
    s_fn.name = src.intern_str("make")
    s_fn.qualified_name = src.intern_str("ext.sub.make")
    s_fn.module_id = src_mod_sub
    s_fn.type_id = src_fn_ty
    s_fn.return_type = src_i64
    s_fn.raises_type = src_err_ty
    s_fn.value_expr = pe_u42
    s_fn.arg_start = UInt32(len(src.args))
    s_fn.arg_count = UInt32(1)
    _ = src.add_arg(
        ArgSpec(
            name=src.intern_str("x"),
            type_id=src_i64,
            convention=ArgConvention.READ,
            flags=ARG_SPEC_HAS_DEFAULT,
            reserved=UInt16(0),
            origin=so_union,
            default_expr=pe_u42,
            index=UInt32(0),
        )
    )
    # Attach SSA body calling stub_fn_uniq_id (should remap to dst_fn_uniq_id).
    src.value_types.append(src_i64)
    src.value_origins.append(so_union)
    src.operands.append(ValueId(UInt32(0)))
    src.result_values.append(ValueId(UInt32(0)))
    src.block_args.append(ValueId(UInt32(0)))
    src.block_ops.append(OpId(UInt32(0)))
    src.region_blocks.append(BlockId(UInt32(0)))
    src.op_regions.append(RegionId(UInt32(0)))
    src.blocks.append(CoreBlock(UInt32(0), UInt32(1), UInt32(0), UInt32(1)))
    var s_fn_reg = RegionId(UInt32(len(src.regions)))
    var s_fn_id = src.add_decl(s_fn)
    src.regions.append(
        CoreRegion(OpId(UInt32(0)), s_fn_id, UInt32(0), UInt32(1))
    )
    src.ops.append(
        CoreOp(
            kind=CoreOpKind.LIT_CALL,
            dialect=CoreOpKind.LIT_CALL.dialect(),
            flags=UInt8(0),
            type_id=src_i64,
            origin=so_union,
            callee_decl=stub_fn_uniq_id,
            name_sym=src.intern_str("helper_fn"),
            param_expr=pe_u42,
            operand_start=UInt32(0),
            operand_count=UInt32(1),
            result_start=UInt32(0),
            result_count=UInt32(1),
            region_start=UInt32(0),
            region_count=UInt32(1),
            span_start=UInt32(10),
            span_end=UInt32(20),
            reserved0=UInt32(0),
            reserved1=UInt32(0),
        )
    )
    src.decls[Int(s_fn_id.raw)].body_region = s_fn_reg

    # Duplicate import for std.builtin (must skip) + new import for ext.sub (must keep).
    _ = src.add_import(
        CoreImportRecord(
            module_id=src_mod_b,
            source_module=src.intern_str("std.other"),
            source_name=src.intern_str("Foo"),
            export_name=src.intern_str("Foo"),
            relative_level=UInt16(0),
            flags=IMPORT_FLAG_RESOLVED,
            reserved=UInt32(0),
        )
    )
    _ = src.add_import(
        CoreImportRecord(
            module_id=src_mod_ext,
            source_module=src.intern_str("ext.sub"),
            source_name=src.intern_str("Widget"),
            export_name=src.intern_str("Widget"),
            relative_level=UInt16(1),
            flags=IMPORT_FLAG_RESOLVED,
            reserved=UInt32(0),
        )
    )
    _ = stub_ov_id

    merge_core_module_into(dst, src)

    # Modules: only ext and ext.sub added; std.builtin reused; forward parent_module resolved.
    assert_equal(len(dst.modules), dst_mod_count_before + 2)
    var ext_sub_mid = ModuleId.INVALID
    var ext_mid = ModuleId.INVALID
    for i in range(len(dst.modules)):
        var fq = dst.resolve_str(dst.modules[i].qualified_name)
        if fq == "ext":
            ext_mid = dst.modules[i].module_id
        elif fq == "ext.sub":
            ext_sub_mid = dst.modules[i].module_id
    assert_true(ext_mid.is_valid() and ext_sub_mid.is_valid())
    assert_equal(Int(dst.modules[Int(ext_sub_mid.raw)].parent_module.raw), Int(ext_mid.raw))

    # Decls: stub_trait, stub_err, stub_fn_uniq reused; stub_ov, src_ext_decl, Widget, make appended (+4).
    assert_equal(len(dst.decls), dst_decl_count_before + 4)
    # Verify ParamExprStore deduplicated the 4 sentinel nodes (only pe_u42 and pe_ref added = +2).
    assert_equal(len(dst.param_exprs.nodes), dst_pe_count_before + 2)
    var found_widget = DeclId.INVALID
    var found_make = DeclId.INVALID
    for i in range(len(dst.decls)):
        var fq = dst.resolve_str(dst.decls[i].qualified_name)
        if fq == "ext.sub.Widget":
            found_widget = dst.decls[i].decl_id
        elif fq == "ext.sub.make":
            found_make = dst.decls[i].decl_id
    assert_true(found_widget.is_valid() and found_make.is_valid())

    # Verify FN.aux (raises_type) remapped cleanly to dst_err_id's struct type!
    var make_d = dst.decls[Int(found_make.raw)]
    var make_fn_rec = dst.types.get(make_d.type_id)
    assert_equal(Int(make_fn_rec.kind.code), Int(CoreTypeKind.FN.code))
    assert_true(make_fn_rec.aux != INVALID_RAW_ID)
    var raises_rec = dst.types.get(TypeId(make_fn_rec.aux))
    assert_equal(Int(raises_rec.kind.code), Int(CoreTypeKind.STRUCT.code))
    assert_equal(Int(raises_rec.decl_id), Int(dst_err_id.raw))
    assert_equal(Int(dst.types.get_children(make_d.type_id)[0].raw), Int(ERROR_TYPE_ID.raw))
    # Verify INT bitwidth aux preserved (64).
    assert_equal(Int(dst.types.get(make_d.return_type).aux), 64)
    # Verify PARAM_FLAG_UNSIGNED preserved on Widget's param default_expr.
    var w_d = dst.decls[Int(found_widget.raw)]
    var w_pe = dst.param_exprs.get(dst.params[Int(w_d.param_start)].default_expr)
    assert_true((w_pe.flags & PARAM_FLAG_UNSIGNED) != UInt16(0))
    assert_equal(Int(w_pe.as_int()), 42)
    # Verify OriginKind.UNION remapped and preserved.
    var w_orig = dst.params[Int(w_d.param_start)].origin
    var w_orig_rec = dst.origins.get(w_orig)
    assert_true(Bool(w_orig_rec))
    assert_equal(Int(w_orig_rec.value().kind.code), Int(OriginKind.UNION.code))
    assert_equal(len(dst.origins.get_members(w_orig)), 2)
    # Verify SSA call callee_decl linked back to dst_fn_uniq_id and offsets shifted.
    assert_equal(len(dst.ops), 2)
    assert_equal(Int(dst.ops[1].callee_decl.raw), Int(dst_fn_uniq_id.raw))
    assert_equal(Int(dst.ops[1].operand_start), 1)
    assert_equal(Int(dst.ops[1].result_start), 1)
    assert_equal(Int(dst.ops[1].region_start), 1)
    assert_equal(Int(dst.operands[1].raw), 1)
    assert_equal(Int(dst.regions[1].parent_op.raw), 1)
    assert_equal(Int(dst.regions[1].parent_decl.raw), Int(found_make.raw))
    assert_equal(Int(make_d.body_region.raw), 1)
    # Verify imports deduped (1 for std.builtin + 1 for ext = 2).
    assert_equal(len(dst.imports), 2)
    # Verify stub decl_meta skipped (1 for dst_trait + 1 for Widget = 2).
    assert_equal(len(dst.decl_metas), 2)

    # Round-trip through MOV4BASE v1 writer and FrozenBaseImage reader.
    _ = BaseImageBuilder.write_atomic(dst, img_path)
    var img = FrozenBaseImage.open(img_path, verify_checksum=True)
    assert_true(img.conforms_lookup(found_widget.raw, dst_trait_id.raw) is not None)
    var dm_w = img.decl_meta(found_widget.raw)
    assert_true(dm_w is not None)
    assert_equal(String(img.get_str(dm_w.value().replacement_sym)), "WidgetV2")
    var dm_t = img.decl_meta(dst_trait_id.raw)
    assert_true(dm_t is not None)
    assert_equal(String(img.get_str(dm_t.value().deprecated_sym)), "old trait")
    assert_equal(len(img.imports_for_module(dst_mod_b.raw)), 1)
    assert_equal(len(img.imports_for_module(ext_mid.raw)), 1)
    _ = posix_unlink(img_path)
    try:
        rmdir(dir)
    except:
        pass


def test_composite_source_sha_and_discovery() raises:
    var std_hdr = MPKGHeader(
        UInt8(2),
        MojoVersion(1, 3, 0),
        MojoVersion(26, 8, 0),
        String("abc123"),
        UInt64(1000),
        96,
    )
    var e1 = MPKGHeader(
        UInt8(2),
        MojoVersion(1, 3, 0),
        MojoVersion(26, 8, 0),
        String("abc123"),
        UInt64(200),
        96,
    )
    var e2 = MPKGHeader(
        UInt8(2),
        MojoVersion(1, 3, 0),
        MojoVersion(26, 8, 0),
        String("abc123"),
        UInt64(201),
        96,
    )
    var no_hdrs = List[MPKGHeader]()
    var no_paths = List[String]()
    var h_base = compute_composite_base_source_sha(
        std_hdr, "/env/std.mojoc", no_hdrs, no_paths, BASE_IMAGE_SCHEMA_SALT
    )
    var h_base2 = compute_composite_base_source_sha(
        std_hdr, "/env/std.mojoc", no_hdrs, no_paths, BASE_IMAGE_SCHEMA_SALT
    )
    assert_equal(h_base, h_base2)

    var eh1 = List[MPKGHeader]()
    eh1.append(e1.copy())
    var ep1 = List[String]()
    ep1.append("/env/alpha.mojoc")
    var h_with_a = compute_composite_base_source_sha(
        std_hdr, "/env/std.mojoc", eh1, ep1, BASE_IMAGE_SCHEMA_SALT
    )
    assert_true(h_with_a != h_base)

    var eh2 = List[MPKGHeader]()
    eh2.append(e2.copy())
    var h_with_a_mod = compute_composite_base_source_sha(
        std_hdr, "/env/std.mojoc", eh2, ep1, BASE_IMAGE_SCHEMA_SALT
    )
    assert_true(h_with_a_mod != h_with_a)

    var h_salt = compute_composite_base_source_sha(
        std_hdr, "/env/std.mojoc", eh1, ep1, "mov4-base-other"
    )
    assert_true(h_salt != h_with_a)

    # COLLISION_D: length-prefixed fields must separate mojo_version.label || std_path.
    var std_hdr_ab = MPKGHeader(
        UInt8(2),
        MojoVersion(1, 3, 0, "ab"),
        MojoVersion(26, 8, 0),
        String("abc123"),
        UInt64(1000),
        96,
    )
    var std_hdr_a = MPKGHeader(
        UInt8(2),
        MojoVersion(1, 3, 0, "a"),
        MojoVersion(26, 8, 0),
        String("abc123"),
        UInt64(1000),
        96,
    )
    var h_cd1 = compute_composite_base_source_sha(
        std_hdr_ab, "c", no_hdrs, no_paths, BASE_IMAGE_SCHEMA_SALT
    )
    var h_cd2 = compute_composite_base_source_sha(
        std_hdr_a, "bc", no_hdrs, no_paths, BASE_IMAGE_SCHEMA_SALT
    )
    assert_true(h_cd1 != h_cd2)

    # COLLISION_E: mismatched extra_hdrs/extra_paths lengths must not silently truncate.
    var eh_two = List[MPKGHeader]()
    eh_two.append(e1.copy())
    eh_two.append(e2.copy())
    var h_ce_two_one = compute_composite_base_source_sha(
        std_hdr, "/env/std.mojoc", eh_two, ep1, BASE_IMAGE_SCHEMA_SALT
    )
    assert_true(h_ce_two_one != h_with_a)

    # Path normalization: ./a/b.mojoc and a/b.mojoc must hash identically.
    var h_norm_dot = compute_composite_base_source_sha(
        std_hdr, "./a/b.mojoc", no_hdrs, no_paths, BASE_IMAGE_SCHEMA_SALT
    )
    var h_norm_plain = compute_composite_base_source_sha(
        std_hdr, "a/b.mojoc", no_hdrs, no_paths, BASE_IMAGE_SCHEMA_SALT
    )
    assert_equal(h_norm_dot, h_norm_plain)

    var ep_dot = List[String]()
    ep_dot.append("./a/extra.mojoc")
    var ep_plain = List[String]()
    ep_plain.append("a/extra.mojoc")
    assert_equal(
        compute_composite_base_source_sha(
            std_hdr, "./a/b.mojoc", eh1, ep_dot, BASE_IMAGE_SCHEMA_SALT
        ),
        compute_composite_base_source_sha(
            std_hdr, "a/b.mojoc", eh1, ep_plain, BASE_IMAGE_SCHEMA_SALT
        ),
    )

    # Test discover_extra_mojoc_paths dedup, precedence, sorting, incompatible skip.
    var root = join(_tmp_dir(), "disc")
    var lib_dir = join(root, "lib")
    var r0 = join(root, "r0")
    var r1 = join(root, "r1")
    ensure_dir_all(lib_dir)
    ensure_dir_all(r0)
    ensure_dir_all(r1)
    var p_std = join(lib_dir, "std.mojoc")
    var p_lib_a = join(lib_dir, "alpha.mojoc")
    var p_lib_b = join(lib_dir, "beta.mojoc")
    var p_lib_bad = join(lib_dir, "bad.mojoc")
    var p_lib_mm = join(lib_dir, "mismatch.mojoc")
    var p_r0_a = join(r0, "alpha.mojoc")
    var p_r0_bad_b = join(r0, "beta.mojoc")
    var p_r1_a = join(r1, "alpha.mojoc")
    var p_r1_g = join(r1, "gamma.mojoc")
    try:
        _write_synthetic_mpkg_v2(p_std, "deadbeef", UInt64(100))
        _write_synthetic_mpkg_v2(p_lib_a, "deadbeef", UInt64(200))
        _write_synthetic_mpkg_v2(p_lib_b, "deadbeef", UInt64(300))
        _write_synthetic_mpkg_v2(p_lib_mm, "cafebabe", UInt64(400))
        _write_synthetic_mpkg_v2(p_r0_a, "deadbeef", UInt64(500))
        _write_synthetic_mpkg_v2(p_r1_a, "deadbeef", UInt64(600))
        _write_synthetic_mpkg_v2(p_r1_g, "deadbeef", UInt64(700))
        var corrupt = List[UInt8]()
        corrupt.append(UInt8(0xDE))
        corrupt.append(UInt8(0xAD))
        atomic_write_file(p_lib_bad, Span(corrupt))
        atomic_write_file(p_r0_bad_b, Span(corrupt))

        var inc = List[String]()
        inc.append(r0)
        inc.append(r1)
        var found = discover_extra_mojoc_paths(p_std, inc)
        assert_equal(len(found), 3)
        # alpha from r0 wins over r1 & lib; corrupt r0/beta falls back to lib/beta; gamma from r1.
        assert_equal(found[0], p_r0_a)
        assert_equal(found[1], p_lib_b)
        assert_equal(found[2], p_r1_g)

        var found_inc_mm = discover_extra_mojoc_paths(
            p_std, inc, ignore_incompatible=True
        )
        assert_equal(len(found_inc_mm), 4)
        assert_equal(found_inc_mm[3], p_lib_mm)

        # Fail closed when std_mojoc_path is unreadable and no checksum is provided.
        var found_missing_std = discover_extra_mojoc_paths(
            "missing_std.mojoc", inc
        )
        assert_equal(len(found_missing_std), 0)
    finally:
        _ = posix_unlink(p_std)
        _ = posix_unlink(p_lib_a)
        _ = posix_unlink(p_lib_b)
        _ = posix_unlink(p_lib_bad)
        _ = posix_unlink(p_lib_mm)
        _ = posix_unlink(p_r0_a)
        _ = posix_unlink(p_r0_bad_b)
        _ = posix_unlink(p_r1_a)
        _ = posix_unlink(p_r1_g)
        try:
            rmdir(lib_dir)
            rmdir(r0)
            rmdir(r1)
            rmdir(root)
            rmdir(_tmp_dir())
        except:
            pass


def test_external_seed_links_conformances() raises:
    var std_opt = find_default_std_mojoc_path()
    assert_true(Bool(std_opt))
    var std_path = std_opt.value()
    var extras = discover_extra_mojoc_paths(std_path)
    assert_true(
        len(extras) >= 3,
        "expected mojn.mojoc, motoml.mojoc, and perno.mojoc installed",
    )
    var has_perno = False
    for ei in range(len(extras)):
        if extras[ei].endswith("perno.mojoc"):
            has_perno = True
    assert_true(has_perno, "expected perno.mojoc in discovered extra archives")

    var std_mod = lower_mojoc_to_core_ir(std_path, lower_bodies=True)
    var std_mod_count = len(std_mod.modules)
    var seed = build_external_symbol_seed(std_mod)
    assert_true(not seed.is_empty())

    for ei in range(len(extras)):
        var extra_mod = lower_mojoc_to_core_ir(
            extras[ei], lower_bodies=True, external_seed=seed.copy()
        )
        var inv_conf = 0
        for ci in range(len(extra_mod.conformances)):
            if not extra_mod.conformances[ci].trait_decl.is_valid():
                inv_conf += 1
        assert_equal(
            inv_conf,
            0,
            String("expected 0 unresolved conformance trait_decls in ", extras[ei]),
        )
        merge_core_module_into(std_mod, extra_mod)

    var ext_decls = 0
    for di in range(len(std_mod.decls)):
        if (std_mod.decls[di].flags & DECL_FLAG_EXTERNAL) != UInt32(0):
            ext_decls += 1
    assert_equal(
        ext_decls,
        0,
        "expected 0 leaked DECL_FLAG_EXTERNAL decls in composite base",
    )

    var seen_mod_fqs = Set[String]()
    var dup_mods = 0
    for mi in range(len(std_mod.modules)):
        var fq = std_mod.resolve_str(std_mod.modules[mi].qualified_name)
        if fq in seen_mod_fqs:
            dup_mods += 1
        else:
            seen_mod_fqs.add(fq^)
    assert_equal(
        dup_mods,
        0,
        "expected 0 duplicate module qualified names in composite base",
    )

    var bytes = BaseImageBuilder.build_bytes(std_mod)
    assert_true(len(bytes) > 0)
    assert_true(len(std_mod.modules) > std_mod_count)


def main() raises:
    var runner = TestRunner("base_image")
    runner.run("mmap_region_roundtrip_and_guards", test_mmap_region_roundtrip_and_guards)
    runner.run("negative_validation_rejections", test_negative_validation_rejections)
    runner.run(
        "builder_roundtrip_indices_and_golden_json",
        test_builder_roundtrip_indices_and_golden_json,
    )
    runner.run(
        "imports_section_roundtrip_and_sorting",
        test_imports_section_roundtrip_and_sorting,
    )
    runner.run(
        "decl_meta_section_roundtrip_and_lookup",
        test_decl_meta_section_roundtrip_and_lookup,
    )
    runner.run(
        "merge_core_module_into_all_tables",
        test_merge_core_module_into_all_tables,
    )
    runner.run(
        "composite_source_sha_and_discovery",
        test_composite_source_sha_and_discovery,
    )
    runner.run(
        "external_seed_links_conformances",
        test_external_seed_links_conformances,
    )
    runner.run("mmap_open_latency_bench", test_mmap_open_latency_bench)
    runner.finish()
