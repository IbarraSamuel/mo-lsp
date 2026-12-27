"""Unit tests for `mo_v4.core_ir`."""

from std.collections import List
from std.memory import Allocation, Layout, alloc, dealloc
from std.sys import size_of

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_true,
)
from mo_v4.base.ids import (
    DeclId,
    DiagId,
    FileId,
    ModuleId,
    NodeId,
    OriginId,
    SymId,
    TypeId,
)
from mo_v4.base.interner import StringInterner
from mo_v4.core_ir import (
    ARG_SPEC_SELF,
    ArgConvention,
    ArgSpec,
    BaseImageHeader,
    CONF_IMPLEMENTS,
    CONF_PARENT_TRAIT,
    CONSTRAINT_CONFORMS,
    ClauseInsertResult,
    ConformanceSpec,
    ConstraintSpec,
    CoreDecl,
    CoreDeclKind,
    CoreDeclMeta,
    CoreDialect,
    CoreImportRecord,
    CoreModule,
    CoreOp,
    CoreOpKind,
    CoreTypeKind,
    CoreTypeRecord,
    CoreTypeStore,
    DECL_FLAG_PUBLIC,
    DECL_FLAG_RAISES,
    ERROR_TYPE_ID,
    ErrorProvenanceTable,
    FIELD_SPEC_VAR,
    FLAT_ALIGN,
    FLAT_ERR_BAD_ALIGNMENT,
    FLAT_ERR_BAD_FLAGS,
    FLAT_ERR_BAD_HEADER_SIZE,
    FLAT_ERR_BAD_MAGIC,
    FLAT_ERR_BAD_SECTION_COUNT,
    FLAT_ERR_BAD_SECTION_KIND,
    FLAT_ERR_BAD_VERSION,
    FLAT_ERR_CHECKSUM_MISMATCH,
    FLAT_ERR_DIR_OOB,
    FLAT_ERR_DUPLICATE_SECTION,
    FLAT_ERR_SECTION_OOB,
    FLAT_ERR_SECTION_OVERLAP,
    FLAT_ERR_SECTION_STRIDE,
    FLAT_ERR_SECTION_UNALIGNED,
    FLAT_ERR_SIZE_MISMATCH,
    FLAT_ERR_TOO_SMALL,
    FLAT_FLAG_LITTLE_ENDIAN,
    FLAT_FORMAT_VERSION,
    FLAT_HEADER_SIZE,
    FLAT_MAGIC,
    FLAT_SECTION_DESC_SIZE,
    FieldSpec,
    FlatArgRecord,
    FlatBlockRecord,
    FlatConformanceIndexEntry,
    FlatConformanceRecord,
    FlatConstraintRecord,
    FlatDeclMetaRecord,
    FlatDeclRecord,
    FlatFieldRecord,
    FlatImportRecord,
    FlatModuleRecord,
    FlatNameIndexEntry,
    FlatOpRecord,
    FlatOriginRecord,
    FlatParamExprRecord,
    FlatParamRecord,
    FlatRegionRecord,
    FlatSectionDesc,
    FlatStringEntry,
    FlatTypeRecord,
    FlatValidationError,
    IMPORT_FLAG_MODULE,
    IMPORT_FLAG_NONE,
    IMPORT_FLAG_RESOLVED,
    OriginKind,
    OriginMutability,
    OriginRecord,
    OriginRef,
    OriginTable,
    OriginTier,
    PARAM_SPEC_TYPE_PARAM,
    ParamExprId,
    ParamExprNode,
    ParamExprStore,
    ParamOpKind,
    ParamSpec,
    RegionId,
    SEC_DECLS,
    SEC_DECL_META,
    SEC_IMPORTS,
    SEC_OPS,
    SEC_STRINGS,
    SEC_TYPES,
    VIS_PUBLIC,
    ValueId,
    align_up_64,
    compute_flat_image_checksum,
    compute_flat_image_checksum_bytes,
    expected_section_elem_size,
    validate_flat_image,
)


def test_origins_two_tier() raises:
    assert_equal(size_of[OriginRecord](), 32)
    assert_equal(size_of[OriginRef](), 4)

    var b0 = OriginRef.from_base(UInt32(42))
    var l0 = OriginRef.from_local(UInt32(42))
    assert_true(b0.is_valid())
    assert_true(b0.is_base())
    assert_false(b0.is_local())
    assert_equal(b0.tier(), OriginTier.TIER_BASE)
    assert_equal(b0.index(), UInt32(42))
    assert_true(l0.is_valid())
    assert_true(l0.is_local())
    assert_false(l0.is_base())
    assert_equal(l0.tier(), OriginTier.TIER_BODY_LOCAL)
    assert_equal(l0.index(), UInt32(42))
    assert_not_equal(b0, l0)
    assert_equal(OriginRef.from_origin_id(l0.to_origin_id()), l0)
    assert_false(OriginRef.INVALID.is_valid())

    # Build base tier covering all 11 OriginKinds.
    var tbl = OriginTable()
    var o_empty = tbl.intern_base(OriginRecord.empty())
    var o_static = tbl.intern_base(OriginRecord.static_origin())
    var o_ext = tbl.intern_base(OriginRecord.external())
    var o_untracked = tbl.intern_base(OriginRecord.untracked())
    var o_any = tbl.intern_base(OriginRecord.any_origin())
    var o_param = tbl.intern_base(
        OriginRecord.param(OriginMutability.IMM, UInt32(10), UInt32(20), UInt32(0), UInt32(0))
    )
    var o_bind = tbl.intern_base(
        OriginRecord.binding(OriginMutability.MUT, UInt32(30), UInt32(1), UInt32(2))
    )
    var o_interior = tbl.intern_base(
        OriginRecord.interior(OriginMutability.IMM, o_param, UInt32(40), UInt32(3))
    )
    var o_elem = tbl.intern_base(
        OriginRecord.origin_element(OriginMutability.IMM, o_param, UInt32(0))
    )
    var o_witness = tbl.intern_base(
        OriginRecord.witness_origin(OriginMutability.IMM, UInt32(99), o_param, UInt32(1))
    )
    # Deduplication inside base tier.
    assert_equal(tbl.intern_base(OriginRecord.static_origin()), o_static)
    assert_equal(tbl.intern_base(OriginRecord.empty()), o_empty)
    assert_true(o_ext.is_base() and o_untracked.is_base() and o_any.is_base())
    assert_true(o_bind.is_base() and o_interior.is_base() and o_elem.is_base())
    assert_true(o_witness.is_base())

    # Union canonicalization: order independence, dedup, EMPTY drop, flattening.
    var m1 = List[OriginRef]()
    m1.append(o_param)
    m1.append(o_static)
    m1.append(o_empty)
    m1.append(o_static)
    var u1 = tbl.intern_base_union(OriginMutability.IMM, m1)

    var m2 = List[OriginRef]()
    m2.append(o_static)
    m2.append(o_param)
    var u2 = tbl.intern_base_union(OriginMutability.IMM, m2)
    assert_equal(u1, u2)
    assert_equal(len(tbl.get_members(u1)), 2)

    # Singleton union collapses to member.
    var single = List[OriginRef]()
    single.append(o_empty)
    single.append(o_static)
    assert_equal(tbl.intern_base_union(OriginMutability.IMM, single), o_static)

    # Freeze base & fork two independent query-local arenas (zero base cloning).
    var base_count = tbl.base_len()
    tbl.freeze_base()
    var q1 = tbl.fork_local()
    var q2 = tbl.fork_local()
    assert_equal(q1.base_len(), base_count)
    assert_equal(q2.base_len(), base_count)
    assert_equal(q1.local_len(), 0)
    assert_equal(q2.local_len(), 0)

    var l_bind = q1.intern_local(
        OriginRecord.binding(OriginMutability.MUT, UInt32(55), UInt32(0), UInt32(1))
    )
    var l_sub = q1.intern_local(
        OriginRecord.interior(OriginMutability.IMM, l_bind, UInt32(66), UInt32(0))
    )
    assert_true(l_bind.is_local())
    assert_true(l_sub.is_local())
    assert_equal(q1.local_len(), 2)
    assert_equal(q2.local_len(), 0)
    assert_equal(tbl.base_len(), base_count)
    assert_equal(q1.get(o_static).unsafe_value().kind, OriginKind.STATIC)
    assert_equal(q1.get(l_bind).unsafe_value().kind, OriginKind.BINDING)
    assert_true(q1.is_mutable(l_bind))
    assert_false(q1.is_mutable(o_static))

    # Cross-tier local union flattening base union + local binding.
    var lm = List[OriginRef]()
    lm.append(u1)
    lm.append(l_bind)
    var lu = q1.intern_local_union(OriginMutability.MUT, lm)
    assert_true(lu.is_local())
    assert_equal(len(q1.get_members(lu)), 3)

    q1.reset_local()
    assert_equal(q1.local_len(), 0)
    assert_equal(q1.local_member_len(), 0)
    assert_equal(q1.base_len(), base_count)

    # Zero-copy base view over raw pointer backing.
    var base_recs = tbl.snapshot_base_records()
    var base_mems = tbl.snapshot_base_members()
    var rec_ptr = base_recs.unsafe_ptr().as_imm().unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()
    var mem_ptr = base_mems.unsafe_ptr().as_imm().unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()
    var viewed = OriginTable.from_base_views(
        rec_ptr, len(base_recs), mem_ptr, len(base_mems)
    )
    assert_equal(viewed.base_len(), base_count)
    assert_equal(viewed.get_member(u1, 0), tbl.get_member(u1, 0))
    assert_equal(viewed.get_member(u1, 1), tbl.get_member(u1, 1))
    _ = base_recs
    _ = base_mems


def test_param_expr_folding_and_sop() raises:
    assert_equal(size_of[ParamExprNode](), 32)
    var s = ParamExprStore()
    var strings = StringInterner()

    # Constant folding: arithmetic, floor_div/mod, pow, bitwise, unary, cmp, select.
    var c3 = s.int_const(Int64(3))
    var c7 = s.int_const(Int64(7))
    var cm5 = s.int_const(Int64(-5))
    assert_equal(s.binary(ParamOpKind.ADD, c3, c7), s.int_const(Int64(10)))
    assert_equal(s.binary(ParamOpKind.SUB, c3, c7), s.int_const(Int64(-4)))
    assert_equal(s.binary(ParamOpKind.MUL, c3, c7), s.int_const(Int64(21)))
    assert_equal(
        s.binary(ParamOpKind.FLOOR_DIV, cm5, c3), s.int_const(Int64(-2))
    )
    assert_equal(s.binary(ParamOpKind.MOD, cm5, c3), s.int_const(Int64(1)))
    assert_equal(s.binary(ParamOpKind.POW, c3, s.int_const(Int64(4))), s.int_const(Int64(81)))
    assert_equal(s.binary(ParamOpKind.BIT_AND, c7, c3), c3)
    assert_equal(s.binary(ParamOpKind.BIT_OR, s.int_const(Int64(4)), c3), c7)
    assert_equal(s.binary(ParamOpKind.BIT_XOR, c7, c3), s.int_const(Int64(4)))
    assert_equal(s.binary(ParamOpKind.SHL, c3, s.int_const(Int64(2))), s.int_const(Int64(12)))
    assert_equal(s.binary(ParamOpKind.SHR, s.int_const(Int64(12)), s.int_const(Int64(2))), c3)
    assert_equal(s.unary(ParamOpKind.NEG, cm5), s.int_const(Int64(5)))
    assert_equal(s.unary(ParamOpKind.BIT_NOT, c3), s.int_const(Int64(-4)))
    assert_equal(s.unary(ParamOpKind.NOT, s.true_id), s.false_id)
    assert_equal(s.binary(ParamOpKind.LT, c3, c7), s.true_id)
    assert_equal(s.binary(ParamOpKind.GE, c3, c7), s.false_id)
    assert_equal(s.select(s.true_id, c3, c7), c3)
    assert_equal(s.select(s.false_id, c3, c7), c7)

    var sa = strings.intern("alpha")
    var sb = strings.intern("beta")
    assert_equal(
        s.binary(ParamOpKind.EQ, s.string_const(sa), s.string_const(sa)),
        s.true_id,
    )
    assert_equal(
        s.binary(ParamOpKind.EQ, s.string_const(sa), s.string_const(sb)),
        s.false_id,
    )

    # Canonical SOP normalization & structural hash-consing.
    var sx = strings.intern("x")
    var sy = strings.intern("y")
    var sz = strings.intern("z")
    var x = s.param_ref(DeclId(UInt32(1)), sx)
    var y = s.param_ref(DeclId(UInt32(2)), sy)
    var z = s.param_ref(DeclId(UInt32(3)), sz)

    var ab = s.binary(ParamOpKind.ADD, x, y)
    var ba = s.binary(ParamOpKind.ADD, y, x)
    assert_equal(ab, ba, "x + y must equal y + x")

    var left_assoc = s.binary(ParamOpKind.ADD, s.binary(ParamOpKind.ADD, x, y), z)
    var right_assoc = s.binary(ParamOpKind.ADD, x, s.binary(ParamOpKind.ADD, y, z))
    assert_equal(left_assoc, right_assoc, "addition associativity")

    var dist1 = s.binary(ParamOpKind.MUL, s.int_const(Int64(2)), s.binary(ParamOpKind.ADD, x, y))
    var dist2 = s.binary(
        ParamOpKind.ADD,
        s.binary(ParamOpKind.ADD, s.binary(ParamOpKind.MUL, y, s.int_const(Int64(2))), x),
        x,
    )
    assert_equal(dist1, dist2, "2*(x+y) must normalize to y*2 + x + x")

    var cancel = s.binary(ParamOpKind.SUB, s.binary(ParamOpKind.ADD, x, s.one_id), x)
    assert_equal(cancel, s.one_id)
    assert_equal(s.binary(ParamOpKind.MUL, x, s.zero_id), s.zero_id)
    assert_equal(s.binary(ParamOpKind.MUL, x, s.one_id), x)
    assert_equal(s.binary(ParamOpKind.ADD, x, s.zero_id), x)

    var count_before = len(s)
    var dist3 = s.binary(ParamOpKind.MUL, s.int_const(Int64(2)), s.binary(ParamOpKind.ADD, y, x))
    assert_equal(dist3, dist1)
    assert_equal(len(s), count_before, "hash-consing must not allocate duplicate nodes")

    # Logical complement & equality reflexivity.
    var p = s.binary(ParamOpKind.LT, x, s.int_const(Int64(10)))
    var not_p = s.unary(ParamOpKind.NOT, p)
    assert_equal(s.binary(ParamOpKind.LOG_AND, p, not_p), s.false_id)
    assert_equal(s.binary(ParamOpKind.LOG_OR, p, not_p), s.true_id)
    assert_equal(s.binary(ParamOpKind.EQ, x, x), s.true_id)
    assert_equal(s.binary(ParamOpKind.NE, x, x), s.false_id)


def test_param_expr_debruijn_and_prop_fold() raises:
    var s = ParamExprStore()
    var strings = StringInterner()
    var sn = strings.intern("N")
    var sm = strings.intern("M")
    var dn = DeclId(UInt32(10))
    var dm = DeclId(UInt32(11))
    var rn = s.param_ref(dn, sn)
    var rm = s.param_ref(dm, sm)

    # Named -> De Bruijn -> adjust_depth -> named -> substitute.
    var expr = s.binary(ParamOpKind.ADD, s.binary(ParamOpKind.MUL, s.int_const(Int64(2)), rn), rm)
    var abs1 = s.abstract_param_ref(expr, dn, sn, UInt32(0), UInt32(0))
    var abs2 = s.abstract_param_ref(abs1, dm, sm, UInt32(0), UInt32(1))
    assert_true(s.has_escaping_ref(abs2, UInt32(0)))
    assert_false(s.has_escaping_ref(abs2, UInt32(1)))

    var shifted = s.adjust_depth(abs2, Int32(1))
    assert_true(s.has_escaping_ref(shifted, UInt32(1)))
    assert_false(s.has_escaping_ref(shifted, UInt32(2)))

    var names = List[type_of(sn)]()
    names.append(sn)
    names.append(sm)
    var decls = List[DeclId]()
    decls.append(dn)
    decls.append(dm)
    assert_equal(s.remap_debruijn_to_named(abs2, UInt32(0), names, decls), expr)

    var bindings = List[ParamExprId]()
    bindings.append(s.int_const(Int64(4)))
    bindings.append(s.int_const(Int64(5)))
    assert_equal(
        s.substitute_debruijn(abs2, UInt32(0), bindings),
        s.int_const(Int64(13)),
    )

    # PropositionFold: insert_clause and test_clause.
    var clauses = List[ParamExprId]()
    var lt5 = s.binary(ParamOpKind.LT, rn, s.int_const(Int64(5)))
    var lt10 = s.binary(ParamOpKind.LT, rn, s.int_const(Int64(10)))
    var ge5 = s.binary(ParamOpKind.GE, rn, s.int_const(Int64(5)))
    var eq3 = s.binary(ParamOpKind.EQ, rn, s.int_const(Int64(3)))
    var eq4 = s.binary(ParamOpKind.EQ, rn, s.int_const(Int64(4)))

    assert_equal(s.insert_clause(clauses, s.true_id), ClauseInsertResult.REDUNDANT)
    assert_equal(s.insert_clause(clauses, lt5), ClauseInsertResult.ADDED)
    assert_equal(s.insert_clause(clauses, lt10), ClauseInsertResult.REDUNDANT)
    assert_equal(s.insert_clause(clauses, ge5), ClauseInsertResult.CONTRADICTION)
    assert_equal(s.insert_clause(clauses, s.false_id), ClauseInsertResult.CONTRADICTION)

    assert_equal(s.test_clause(s.false_id, eq4), ClauseInsertResult.REDUNDANT)
    assert_equal(s.test_clause(eq3, eq4), ClauseInsertResult.CONTRADICTION)
    assert_equal(s.test_clause(eq3, lt5), ClauseInsertResult.REDUNDANT)
    assert_equal(s.test_clause(lt10, lt5), ClauseInsertResult.ADDED)


def test_types_alias_and_single_error() raises:
    assert_equal(size_of[CoreTypeRecord](), 48)
    var strings = StringInterner()
    var pexpr = ParamExprStore()
    var types = CoreTypeStore()
    var prov = ErrorProvenanceTable()

    # Single canonical ERROR_TYPE_ID = TypeId(0).
    assert_equal(ERROR_TYPE_ID, TypeId(UInt32(0)))
    assert_equal(types.error_type(), ERROR_TYPE_ID)
    assert_true(types.is_error(ERROR_TYPE_ID))
    assert_equal(len(types), 1)
    var err_rec = CoreTypeRecord()
    err_rec.kind = CoreTypeKind.ERROR_TYPE
    err_rec.name_sym = UInt32(999)
    assert_equal(types.intern(err_rec), ERROR_TYPE_ID)
    assert_equal(len(types), 1, "ERROR_TYPE must never pollute CoreTypeStore")

    # Out-of-band provenance links nodes/types -> DiagId without growing type store.
    var e1 = prov.error_type_for_node(NodeId(UInt32(10)), DiagId(UInt32(1)))
    var e2 = prov.error_type_for_node(NodeId(UInt32(11)), DiagId(UInt32(2)))
    prov.record_type(e1, DiagId(UInt32(1)))
    assert_equal(e1, ERROR_TYPE_ID)
    assert_equal(e2, ERROR_TYPE_ID)
    assert_equal(len(types), 1)
    assert_equal(prov.lookup_node(NodeId(UInt32(10))).unsafe_value(), DiagId(UInt32(1)))
    assert_equal(prov.lookup_node(NodeId(UInt32(11))).unsafe_value(), DiagId(UInt32(2)))
    assert_equal(prov.lookup_type(ERROR_TYPE_ID).unsafe_value(), DiagId(UInt32(1)))
    assert_equal(prov.node_count(), 2)

    # Alias preservation: "Int" stays distinct from SIMD[DType.int64, 1].
    var s_int64 = strings.intern("DType.int64")
    var s_int = strings.intern("Int")
    var dtype_i64 = types.dtype_type(s_int64, UInt32(64))
    var simd_ty = types.simd_type(dtype_i64, pexpr.one_id)
    var int_alias = types.alias_ref(DeclId(UInt32(7)), s_int, simd_ty)

    assert_not_equal(int_alias, simd_ty)
    assert_true(types.is_alias(int_alias))
    assert_false(types.is_alias(simd_ty))
    assert_equal(types.unwrap_alias(int_alias), simd_ty)
    assert_true(types.types_equivalent_expanded(int_alias, simd_ty))
    assert_equal(types.format_type(int_alias, strings), "Int")
    assert_true("SIMD[" in types.format_type(simd_ty, strings))

    # Hash-consing across other core types.
    var s_foo = strings.intern("Foo")
    var t_foo1 = types.struct_type(DeclId(UInt32(20)), s_foo)
    var t_foo2 = types.struct_type(DeclId(UInt32(20)), s_foo)
    assert_equal(t_foo1, t_foo2)

    var fn_args = List[TypeId]()
    fn_args.append(int_alias)
    var fn_ty = types.fn_type(fn_args, types.bool_type(), raises=True)
    assert_equal(types.format_type(fn_ty, strings), "fn(Int) raises -> Bool")

    var o_stat = OriginRef.from_base(UInt32(0))
    var ref_ty = types.ref_type(int_alias, o_stat, is_mut=True)
    assert_equal(types.format_type(ref_ty, strings), "ref mut Int")
    var ptr_ty = types.pointer_type(t_foo1, o_stat)
    assert_equal(types.format_type(ptr_ty, strings), "Pointer[Foo]")
    var list_ty = types.list_type(int_alias)
    assert_equal(types.format_type(list_ty, strings), "List[Int]")
    var tup_args = List[TypeId]()
    tup_args.append(int_alias)
    tup_args.append(types.bool_type())
    var tup_ty = types.tuple_type(tup_args)
    assert_equal(types.format_type(tup_ty, strings), "Tuple[Int, Bool]")


def test_core_module_ir_construction() raises:
    assert_equal(size_of[CoreOp](), 64)
    var m = CoreModule()
    var s_pkg = m.intern_str("std")
    var s_mod = m.intern_str("std.math")
    var s_point = m.intern_str("Point")
    var s_copy = m.intern_str("Copyable")
    var s_add = m.intern_str("add")
    var s_x = m.intern_str("x")
    var s_self = m.intern_str("self")
    var s_t = m.intern_str("T")
    var s_int = m.intern_str("Int")
    var s_i64 = m.intern_str("DType.int64")

    var mod_id = m.add_module(s_mod, s_mod, file_id=FileId(UInt32(1)))
    var pkg_decl = CoreDecl()
    pkg_decl.kind = CoreDeclKind.PACKAGE
    pkg_decl.name = s_pkg
    pkg_decl.qualified_name = s_pkg
    _ = m.add_decl(pkg_decl)

    var o_imm = m.origins.intern_base(OriginRecord.static_origin())
    m.origins.freeze_base()

    var dtype_i64 = m.types.dtype_type(s_i64, UInt32(64))
    var simd_i64 = m.types.simd_type(dtype_i64, m.param_exprs.one_id)
    var int_alias = m.types.alias_ref(DeclId(UInt32(100)), s_int, simd_i64)
    var copy_ty = m.types.trait_type(DeclId(UInt32(2)), s_copy)

    var tr_decl = CoreDecl()
    tr_decl.kind = CoreDeclKind.TRAIT
    tr_decl.visibility = VIS_PUBLIC
    tr_decl.name = s_copy
    tr_decl.module_id = mod_id
    var tr_id = m.add_decl(tr_decl)

    var st_decl = CoreDecl()
    st_decl.kind = CoreDeclKind.STRUCT
    st_decl.visibility = VIS_PUBLIC
    st_decl.name = s_point
    st_decl.module_id = mod_id
    st_decl.field_start = m.add_field(
        FieldSpec(s_x, int_alias, ParamExprId.INVALID, o_imm, UInt32(0), FIELD_SPEC_VAR)
    )
    st_decl.field_count = UInt32(1)
    var st_id = m.add_decl(st_decl)
    var st_ty = m.types.struct_type(st_id, s_point)
    m.decls[Int(st_id.raw)].type_id = st_ty

    var conf_idx = m.add_conformance(
        ConformanceSpec(st_id, tr_id, st_ty, copy_ty, CONF_IMPLEMENTS, UInt8(0), UInt16(0), UInt32(0), UInt32(0))
    )
    m.decls[Int(st_id.raw)].conformance_start = conf_idx
    m.decls[Int(st_id.raw)].conformance_count = UInt32(1)

    var parent_conf = ConformanceSpec(tr_id, tr_id, copy_ty, copy_ty, CONF_PARENT_TRAIT, UInt8(0), UInt16(0), UInt32(0), UInt32(0))
    assert_equal(parent_conf.kind, CONF_PARENT_TRAIT)

    var fn_decl = CoreDecl()
    fn_decl.kind = CoreDeclKind.FN
    fn_decl.visibility = VIS_PUBLIC
    fn_decl.flags = DECL_FLAG_PUBLIC | DECL_FLAG_RAISES
    fn_decl.name = s_add
    fn_decl.module_id = mod_id
    fn_decl.parent_decl = st_id
    fn_decl.param_start = m.add_param(
        ParamSpec(s_t, copy_ty, ParamExprId.INVALID, o_imm, PARAM_SPEC_TYPE_PARAM, UInt32(0), UInt32(0), UInt32(0))
    )
    fn_decl.param_count = UInt32(1)
    fn_decl.arg_start = m.add_arg(
        ArgSpec(s_self, st_ty, ArgConvention.READ, ARG_SPEC_SELF, UInt16(0), o_imm, ParamExprId.INVALID, UInt32(0))
    )
    fn_decl.arg_count = UInt32(1)
    fn_decl.constraint_start = m.add_constraint(
        ConstraintSpec(CONSTRAINT_CONFORMS, UInt8(0), UInt16(0), copy_ty, copy_ty, ParamExprId.INVALID, st_id, tr_id)
    )
    fn_decl.constraint_count = UInt32(1)
    fn_decl.return_type = int_alias
    var fn_id = m.add_decl(fn_decl)

    # Construct body region with entry block, const op, hlcf.runtime.if, return.
    var body = m.new_region(parent_decl=fn_id)
    m.attach_body_to_decl(fn_id, body)
    var entry = m.new_block(body)
    var self_val = m.add_block_arg(entry, st_ty, o_imm)

    var res_i64 = List[TypeId]()
    res_i64.append(int_alias)
    var c_op = m.add_op(
        entry,
        CoreOp.make(
            CoreOpKind.KGEN_PARAM_CONSTANT,
            type_id=int_alias,
            origin=o_imm,
            param_expr=m.param_exprs.one_id,
        ),
        op_result_types=res_i64,
    )
    var c_val = m.get_op_result(c_op)

    var then_reg = m.new_region()
    var then_blk = m.new_block(then_reg)
    var ret_ops = List[ValueId]()
    ret_ops.append(c_val)
    _ = m.add_op(then_blk, CoreOp.make(CoreOpKind.LIT_RETURN), op_operands=ret_ops)

    var nested = List[RegionId]()
    nested.append(then_reg)
    var cond_ops = List[ValueId]()
    cond_ops.append(self_val)
    var if_op = m.add_op(
        entry,
        CoreOp.make(CoreOpKind.HLCF_RUNTIME_IF),
        op_operands=cond_ops,
        op_regions=nested,
    )

    assert_equal(m.module_count(), 1)
    assert_equal(m.decl_count(), 4)
    assert_equal(m.region_count(), 2)
    assert_equal(m.block_count(), 2)
    assert_equal(m.op_count(), 3)
    assert_equal(m.get_decl(fn_id).body_region, body)
    assert_equal(m.regions[Int(then_reg.raw)].parent_op, if_op)
    assert_equal(m.ops[Int(c_op.raw)].dialect, CoreDialect.DIALECT_KGEN)
    assert_equal(m.ops[Int(if_op.raw)].dialect, CoreDialect.DIALECT_HLCF)
    assert_equal(len(m.get_block_ops(entry)), 2)
    assert_equal(len(m.get_region_blocks(body)), 1)
    assert_equal(len(m.get_op_operands(if_op)), 1)
    assert_equal(m.types.format_type(m.get_decl(fn_id).return_type, m.strings), "Int")
    var imp_rec = CoreImportRecord(
        module_id=mod_id,
        source_module=s_mod,
        source_name=SymId.INVALID,
        export_name=s_pkg,
        relative_level=UInt16(0),
        flags=IMPORT_FLAG_RESOLVED | IMPORT_FLAG_MODULE,
        reserved=UInt32(0),
    )
    assert_equal(m.import_count(), 0)
    assert_equal(m.add_import(imp_rec), UInt32(0))
    assert_equal(m.import_count(), 1)
    assert_equal(m.imports[0].flags, IMPORT_FLAG_RESOLVED | IMPORT_FLAG_MODULE)
    assert_equal(m.imports[0].module_id, mod_id)
    var empty_imp = CoreImportRecord()
    assert_equal(empty_imp.module_id, ModuleId.INVALID)
    assert_equal(empty_imp.flags, IMPORT_FLAG_NONE)


def _build_valid_image(
    mut total_out: Int,
) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
    # Layout:
    # [0..256): BaseImageHeader
    # [256..384): 4 * FlatSectionDesc (128B)
    # [384..448): SEC_STRINGS (16B used, padded to 64B)
    # [448..512): SEC_TYPES (1 * 48B, padded to 64B)
    # [512..640): SEC_DECLS (1 * 104B, padded to 128B)
    # [640..704): SEC_OPS (1 * 64B)
    var dir_off = FLAT_HEADER_SIZE
    var sec_strings_off = align_up_64(dir_off + 4 * FLAT_SECTION_DESC_SIZE)
    var sec_types_off = align_up_64(sec_strings_off + 16)
    var sec_decls_off = align_up_64(sec_types_off + size_of[FlatTypeRecord]())
    var sec_ops_off = align_up_64(sec_decls_off + size_of[FlatDeclRecord]())
    var total = align_up_64(sec_ops_off + size_of[FlatOpRecord]())
    total_out = total

    var buf = alloc(Layout[UInt8](length=total)).unsafe_leak()
    for i in range(total):
        buf[unsafe_offset=i] = UInt8(0)

    var hdr = BaseImageHeader()
    hdr.magic = FLAT_MAGIC
    hdr.format_version = FLAT_FORMAT_VERSION
    hdr.flags = FLAT_FLAG_LITTLE_ENDIAN
    hdr.toolchain_hash = UInt64(0xCAFEBABE_12345678)
    hdr.source_checksum = UInt64(0xDEADBEEF_87654321)
    hdr.total_bytes = UInt64(total)
    hdr.section_count = UInt32(4)
    hdr.section_dir_offset = UInt64(dir_off)
    hdr.decl_count = UInt32(1)
    hdr.type_count = UInt32(1)
    hdr.op_count = UInt32(1)
    hdr.string_count = UInt32(1)
    buf.unsafe_bitcast[BaseImageHeader]()[] = hdr

    var dir_ptr = buf.unsafe_offset(dir_off).unsafe_bitcast[FlatSectionDesc]()
    dir_ptr[unsafe_offset=0] = FlatSectionDesc(
        SEC_STRINGS, UInt32(1), UInt64(sec_strings_off), UInt64(16), UInt64(16)
    )
    dir_ptr[unsafe_offset=1] = FlatSectionDesc(
        SEC_TYPES,
        UInt32(size_of[FlatTypeRecord]()),
        UInt64(sec_types_off),
        UInt64(size_of[FlatTypeRecord]()),
        UInt64(1),
    )
    dir_ptr[unsafe_offset=2] = FlatSectionDesc(
        SEC_DECLS,
        UInt32(size_of[FlatDeclRecord]()),
        UInt64(sec_decls_off),
        UInt64(size_of[FlatDeclRecord]()),
        UInt64(1),
    )
    dir_ptr[unsafe_offset=3] = FlatSectionDesc(
        SEC_OPS,
        UInt32(size_of[FlatOpRecord]()),
        UInt64(sec_ops_off),
        UInt64(size_of[FlatOpRecord]()),
        UInt64(1),
    )

    # Write payload marker bytes in strings section.
    for i in range(16):
        buf[unsafe_offset=sec_strings_off + i] = UInt8(65 + i)

    var csum = compute_flat_image_checksum(buf.as_imm(), total)
    buf.unsafe_bitcast[BaseImageHeader]()[].payload_checksum = csum
    return buf


def _expect_validation_err(
    ptr: ImmPointer[UInt8, _],
    length: Int,
    expected_code: Int32,
    label: String,
    verify_checksum: Bool = True,
) raises:
    var got_code: Int32 = Int32(-1)
    try:
        _ = validate_flat_image(ptr, length, verify_checksum)
    except err:
        got_code = err.code
    assert_equal(got_code, expected_code, label)


def test_flat_format_sizes_checksum_and_validation() raises:
    assert_equal(size_of[BaseImageHeader](), 256)
    assert_equal(size_of[FlatSectionDesc](), 32)
    assert_equal(size_of[FlatStringEntry](), 16)
    assert_equal(size_of[FlatModuleRecord](), 32)
    assert_equal(size_of[FlatDeclRecord](), 104)
    assert_equal(size_of[FlatParamRecord](), 32)
    assert_equal(size_of[FlatArgRecord](), 24)
    assert_equal(size_of[FlatFieldRecord](), 24)
    assert_equal(size_of[FlatConstraintRecord](), 24)
    assert_equal(size_of[FlatConformanceRecord](), 32)
    assert_equal(size_of[FlatTypeRecord](), 48)
    assert_equal(size_of[FlatOriginRecord](), 32)
    assert_equal(size_of[FlatParamExprRecord](), 32)
    assert_equal(size_of[FlatOpRecord](), 64)
    assert_equal(size_of[FlatNameIndexEntry](), 24)
    assert_equal(size_of[FlatConformanceIndexEntry](), 24)
    assert_equal(size_of[FlatRegionRecord](), 16)
    assert_equal(size_of[FlatBlockRecord](), 16)
    assert_equal(size_of[CoreImportRecord](), 24)
    assert_equal(size_of[FlatImportRecord](), 24)
    assert_equal(size_of[CoreDeclMeta](), 16)
    assert_equal(size_of[FlatDeclMetaRecord](), 16)
    assert_equal(expected_section_elem_size(SEC_DECLS), 104)
    assert_equal(expected_section_elem_size(SEC_OPS), 64)
    assert_equal(expected_section_elem_size(SEC_IMPORTS), 24)
    assert_equal(expected_section_elem_size(SEC_DECL_META), 16)
    assert_equal(expected_section_elem_size(UInt32(999)), 0)
    assert_equal(align_up_64(0), 0)
    assert_equal(align_up_64(1), 64)
    assert_equal(align_up_64(64), 64)
    assert_equal(align_up_64(65), 128)

    var total = 0
    var buf = _build_valid_image(total)
    var hdr = validate_flat_image(buf.as_imm(), total, verify_checksum=True)
    assert_equal(hdr.magic, FLAT_MAGIC)
    assert_equal(hdr.format_version, FLAT_FORMAT_VERSION)
    assert_equal(hdr.section_count, UInt32(4))

    # Byte-span wrapper produces identical checksum.
    var span_csum = compute_flat_image_checksum_bytes(
        Span[UInt8, _](unsafe_ptr=buf.as_imm(), length=total)
    )
    assert_equal(span_csum, hdr.payload_checksum)

    # Checksum mismatch on single-bit flip in payload.
    buf[unsafe_offset=total - 1] ^= UInt8(1)
    _expect_validation_err(
        buf.as_imm(), total, FLAT_ERR_CHECKSUM_MISMATCH, "payload bit flip"
    )
    # Skipping checksum still passes structural checks.
    _ = validate_flat_image(buf.as_imm(), total, verify_checksum=False)
    buf[unsafe_offset=total - 1] ^= UInt8(1)

    # Too small / truncated.
    _expect_validation_err(buf.as_imm(), 64, FLAT_ERR_TOO_SMALL, "too small")
    _expect_validation_err(
        buf.as_imm(), total - 1, FLAT_ERR_SIZE_MISMATCH, "size mismatch"
    )

    var hdr_ptr = buf.unsafe_bitcast[BaseImageHeader]()
    var dir_ptr = buf.unsafe_offset(FLAT_HEADER_SIZE).unsafe_bitcast[
        FlatSectionDesc
    ]()

    # Bad magic / version / flags / header_size / alignment / section_count / dir OOB.
    var orig_hdr = hdr_ptr[]
    hdr_ptr[].magic = UInt64(0x1234)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_BAD_MAGIC, "bad magic", False)
    hdr_ptr[] = orig_hdr

    hdr_ptr[].format_version = UInt32(99)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_BAD_VERSION, "bad version", False)
    hdr_ptr[] = orig_hdr

    hdr_ptr[].flags = UInt32(0x10)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_BAD_FLAGS, "bad flags", False)
    hdr_ptr[] = orig_hdr

    hdr_ptr[].header_size = UInt32(128)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_BAD_HEADER_SIZE, "bad header size", False)
    hdr_ptr[] = orig_hdr

    hdr_ptr[].alignment = UInt32(32)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_BAD_ALIGNMENT, "bad align", False)
    hdr_ptr[] = orig_hdr

    hdr_ptr[].section_count = UInt32(999)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_BAD_SECTION_COUNT, "bad sec count", False)
    hdr_ptr[] = orig_hdr

    hdr_ptr[].section_dir_offset = UInt64(128)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_DIR_OOB, "dir inside header", False)
    hdr_ptr[] = orig_hdr

    # Section-level rejections.
    var orig_d0 = dir_ptr[unsafe_offset=0]
    dir_ptr[unsafe_offset=0].kind = UInt32(999)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_BAD_SECTION_KIND, "bad sec kind", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    dir_ptr[unsafe_offset=0].kind = SEC_TYPES
    dir_ptr[unsafe_offset=0].elem_size = dir_ptr[unsafe_offset=1].elem_size
    dir_ptr[unsafe_offset=0].byte_len = dir_ptr[unsafe_offset=1].byte_len
    dir_ptr[unsafe_offset=0].count = dir_ptr[unsafe_offset=1].count
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_DUPLICATE_SECTION, "dup sec", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    dir_ptr[unsafe_offset=0].elem_size = UInt32(2)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_SECTION_STRIDE, "bad elem size", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    dir_ptr[unsafe_offset=0].offset += UInt64(8)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_SECTION_UNALIGNED, "unaligned sec", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    dir_ptr[unsafe_offset=0].offset = UInt64(total)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_SECTION_OOB, "oob sec", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    dir_ptr[unsafe_offset=0].byte_len = UInt64(15)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_SECTION_STRIDE, "count*elem mismatch", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    # Overlap with sibling section (SEC_STRINGS offset moved onto SEC_TYPES).
    dir_ptr[unsafe_offset=0].offset = dir_ptr[unsafe_offset=1].offset
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_SECTION_OVERLAP, "sec overlap", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    # Overlap with directory.
    dir_ptr[unsafe_offset=0].offset = UInt64(256)
    _expect_validation_err(buf.as_imm(), total, FLAT_ERR_SECTION_OVERLAP, "dir overlap", False)
    dir_ptr[unsafe_offset=0] = orig_d0

    # Restore passes cleanly again.
    _ = validate_flat_image(buf.as_imm(), total, verify_checksum=True)

    dealloc(Allocation(unsafe_owned_ptr=buf, layout=Layout[UInt8](length=total)))


def main() raises:
    var runner = TestRunner("core_ir")
    runner.run("origins_two_tier", test_origins_two_tier)
    runner.run("param_expr_folding_and_sop", test_param_expr_folding_and_sop)
    runner.run("param_expr_debruijn_and_prop_fold", test_param_expr_debruijn_and_prop_fold)
    runner.run("types_alias_and_single_error", test_types_alias_and_single_error)
    runner.run("core_module_ir_construction", test_core_module_ir_construction)
    runner.run(
        "flat_format_sizes_checksum_and_validation",
        test_flat_format_sizes_checksum_and_validation,
    )
    runner.finish()
