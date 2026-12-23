"""Unit tests for `tools/gen_mojoc_decoders.py` generated `mo_v4.mojoc_base.generated` modules."""

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.mojoc_base.generated import (
    CO_ATTR_COUNT,
    CO_CUSTOM_HOOK_COUNT,
    CO_OP_COUNT,
    CO_TYPE_COUNT,
    CoTypeTag,
    DIALECT_COUNT,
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
    FIELD_CUSTOM,
    FIELD_ENUM,
    FIELD_OPT_ATTR,
    FIELD_SIGNED_VARINT,
    FIELD_TYPE,
    FIELD_TYPE_ARRAY,
    FIELD_VARINT,
    HLCF_ATTR_COUNT,
    HLCF_CUSTOM_HOOK_COUNT,
    HLCF_HAS_BYTECODE_INTERFACE,
    HLCF_OP_COUNT,
    HLCF_TYPE_COUNT,
    HlcfForLoopBoundCmpPredicate,
    HlcfForLoopIndVarCompute,
    HlcfOpTag,
    INTERP_ATTR_COUNT,
    INTERP_CUSTOM_HOOK_COUNT,
    INTERP_OP_COUNT,
    INTERP_TYPE_COUNT,
    InterpAttrTag,
    KGEN_ATTR_COUNT,
    KGEN_CUSTOM_HOOK_COUNT,
    KGEN_OP_COUNT,
    KGEN_TYPE_COUNT,
    KgenArgConvention,
    KgenAttrTag,
    KgenFnEffects,
    KgenPOC,
    KgenTypeTag,
    LIT_ATTR_COUNT,
    LIT_CUSTOM_HOOK_COUNT,
    LIT_HAS_BYTECODE_INTERFACE,
    LIT_OP_COUNT,
    LIT_TYPE_COUNT,
    LitAttrTag,
    LitOpTag,
    LitTypeConvention,
    LitTypeTag,
    LitVarDeclKind,
    MODULAR_SOURCE_TAG,
    OP_SCHEMA_TOTAL_COUNT,
    POP_ATTR_COUNT,
    POP_CUSTOM_HOOK_COUNT,
    POP_OP_COUNT,
    POP_TYPE_COUNT,
    PROP_DEFAULT_ATTR,
    PROP_ENUM_PROP,
    PROP_OPT_ATTR,
    PROP_REQ_ATTR,
    PROP_SEGMENT_SIZES,
    PROP_UNIT_ATTR,
    PopAttrTag,
    PopFastmathFlags,
    PopOpTag,
    PopTypeTag,
    co_op_tag_from_name,
    co_type_name,
    decode_kgen_attr_schema,
    decode_lit_attr_schema,
    decode_lit_type_schema,
    dialect_has_bytecode_interface,
    dialect_id_from_name,
    dialect_name,
    hlcf_op_desc,
    hlcf_op_tag_from_name,
    interp_attr_field_desc,
    interp_attr_has_custom_hook,
    interp_attr_name,
    interp_custom_hook_count,
    interp_custom_hook_desc,
    kgen_attr_field_count,
    kgen_attr_field_desc,
    kgen_attr_has_custom_hook,
    kgen_attr_name,
    kgen_attr_tag_from_name,
    kgen_custom_hook_count,
    kgen_op_tag_from_name,
    kgen_type_name,
    lit_attr_field_desc,
    lit_attr_has_custom_hook,
    lit_attr_name,
    lit_attr_tag_from_name,
    lit_custom_hook_count,
    lit_custom_hook_desc,
    lit_op_desc,
    lit_op_name,
    lit_op_tag_from_name,
    lit_type_field_count,
    lit_type_field_desc,
    lit_type_name,
    lit_type_tag_from_name,
    op_has_properties,
    op_prop_count,
    op_prop_desc,
    op_prop_index,
    op_schema_desc,
    pop_attr_has_custom_hook,
    pop_attr_name,
    pop_custom_hook_count,
    pop_op_tag_from_name,
    pop_type_name,
)


def test_dialect_ids_and_counts() raises:
    assert_equal(MODULAR_SOURCE_TAG, StaticString("mojo/v1.3.0"))
    assert_equal(DIALECT_COUNT, 6)
    assert_equal(dialect_name(DIALECT_ID_BUILTIN), StaticString("builtin"))
    assert_equal(dialect_name(DIALECT_ID_LIT), StaticString("lit"))
    assert_equal(dialect_name(DIALECT_ID_KGEN), StaticString("kgen"))
    assert_equal(dialect_name(DIALECT_ID_POP), StaticString("pop"))
    assert_equal(dialect_name(DIALECT_ID_CO), StaticString("co"))
    assert_equal(dialect_name(DIALECT_ID_HLCF), StaticString("hlcf"))
    assert_equal(dialect_name(DIALECT_ID_INTERP), StaticString("interp"))
    assert_equal(dialect_id_from_name("lit"), DIALECT_ID_LIT)
    assert_equal(dialect_id_from_name("kgen"), DIALECT_ID_KGEN)
    assert_equal(dialect_id_from_name("pop"), DIALECT_ID_POP)
    assert_equal(dialect_id_from_name("co"), DIALECT_ID_CO)
    assert_equal(dialect_id_from_name("hlcf"), DIALECT_ID_HLCF)
    assert_equal(dialect_id_from_name("interp"), DIALECT_ID_INTERP)
    assert_equal(dialect_id_from_name("nonexistent"), DIALECT_ID_UNKNOWN)
    assert_true(LIT_HAS_BYTECODE_INTERFACE)
    assert_true(dialect_has_bytecode_interface(DIALECT_ID_LIT))
    assert_true(dialect_has_bytecode_interface(DIALECT_ID_KGEN))
    assert_true(dialect_has_bytecode_interface(DIALECT_ID_POP))
    assert_true(dialect_has_bytecode_interface(DIALECT_ID_CO))
    assert_false(HLCF_HAS_BYTECODE_INTERFACE)
    assert_false(dialect_has_bytecode_interface(DIALECT_ID_HLCF))
    assert_true(dialect_has_bytecode_interface(DIALECT_ID_INTERP))
    assert_equal(LIT_TYPE_COUNT, 17)
    assert_equal(LIT_ATTR_COUNT, 32)
    assert_equal(LIT_OP_COUNT, 59)
    assert_equal(KGEN_TYPE_COUNT, 22)
    assert_equal(KGEN_ATTR_COUNT, 84)
    assert_equal(KGEN_OP_COUNT, 34)
    assert_equal(POP_TYPE_COUNT, 4)
    assert_equal(POP_ATTR_COUNT, 39)
    assert_equal(POP_OP_COUNT, 70)
    assert_equal(CO_TYPE_COUNT, 1)
    assert_equal(CO_ATTR_COUNT, 0)
    assert_equal(CO_OP_COUNT, 14)
    assert_equal(HLCF_TYPE_COUNT, 0)
    assert_equal(HLCF_ATTR_COUNT, 0)
    assert_equal(HLCF_OP_COUNT, 20)
    assert_equal(INTERP_TYPE_COUNT, 0)
    assert_equal(INTERP_ATTR_COUNT, 10)
    assert_equal(INTERP_OP_COUNT, 0)
    assert_equal(
        OP_SCHEMA_TOTAL_COUNT,
        LIT_OP_COUNT + KGEN_OP_COUNT + POP_OP_COUNT + CO_OP_COUNT + HLCF_OP_COUNT + INTERP_OP_COUNT,
    )


def test_lit_tags_and_fields() raises:
    assert_equal(LitTypeTag.COUNT, 17)
    assert_equal(LitTypeTag.TYPE_CHECK_ERROR_TYPE, 0)
    assert_equal(LitTypeTag.UNRESOLVED_TYPE, 1)
    assert_equal(LitTypeTag.ELLIPSIS_TYPE, 2)
    assert_equal(LitTypeTag.TYPE_SIGNATURE_TYPE, 3)
    assert_equal(LitTypeTag.STRUCT_TYPE, 4)
    assert_equal(LitTypeTag.TRAIT_TYPE, 5)
    assert_equal(LitTypeTag.REF_TYPE, 9)
    assert_equal(LitTypeTag.NAME_LOOKUP_ARG_WILDCARD_TYPE, 16)
    assert_equal(lit_type_name(LitTypeTag.STRUCT_TYPE), StaticString("StructType"))
    assert_equal(lit_type_tag_from_name("StructType"), LitTypeTag.STRUCT_TYPE)
    # ModuleType is NOT in LITDialectTypes.elems
    assert_equal(lit_type_tag_from_name("ModuleType"), -1)
    assert_equal(lit_type_field_count(LitTypeTag.REF_TYPE), 3)
    var ref_f0 = lit_type_field_desc(LitTypeTag.REF_TYPE, 0)
    assert_equal(ref_f0.name, StaticString("elementType"))
    assert_equal(ref_f0.kind, FIELD_TYPE)
    var sig_schema = decode_lit_type_schema(LitTypeTag.TYPE_SIGNATURE_TYPE)
    assert_equal(sig_schema.field_count, 2)
    assert_equal(
        lit_type_field_desc(LitTypeTag.TYPE_SIGNATURE_TYPE, 0).kind,
        FIELD_TYPE_ARRAY,
    )

    assert_equal(LitAttrTag.COUNT, 32)
    assert_equal(LitAttrTag.DENSE_RESOURCE_ELEMENTS_ARRAY_ATTR, 0)
    assert_equal(LitAttrTag.SYMBOL_ATTR, 1)
    assert_equal(LitAttrTag.DOC_STRING_ATTR, 5)
    assert_equal(LitAttrTag.LIT_STRUCT_ATTR, 18)
    assert_equal(LitAttrTag.TYPE_CONVENTION_ATTR, 21)
    assert_equal(LitAttrTag.WRAPPED_ORIGIN_ELEMENT_ATTR, 31)
    assert_equal(lit_attr_name(LitAttrTag.DOC_STRING_ATTR), StaticString("DocStringAttr"))
    assert_equal(lit_attr_tag_from_name("DocStringAttr"), LitAttrTag.DOC_STRING_ATTR)
    var doc_f1 = lit_attr_field_desc(LitAttrTag.DOC_STRING_ATTR, 1)
    assert_equal(doc_f1.name, StaticString("location"))
    assert_equal(doc_f1.kind, FIELD_OPT_ATTR)
    assert_true(doc_f1.is_optional)
    assert_true(lit_attr_has_custom_hook(LitAttrTag.LIT_STRUCT_ATTR))
    assert_false(lit_attr_has_custom_hook(LitAttrTag.SYMBOL_ATTR))
    var struct_f0 = lit_attr_field_desc(LitAttrTag.LIT_STRUCT_ATTR, 0)
    assert_equal(struct_f0.kind, FIELD_CUSTOM)
    assert_equal(struct_f0.custom_hook, StaticString("readStructValues"))
    var lit_attr_sc = decode_lit_attr_schema(LitAttrTag.LIT_STRUCT_ATTR)
    assert_true(lit_attr_sc.has_custom_hook)
    assert_equal(lit_custom_hook_count(), LIT_CUSTOM_HOOK_COUNT)
    assert_equal(lit_custom_hook_desc(0).reader_fn, StaticString("readStructValues"))

    assert_equal(LitTypeConvention.MEMORY_ONLY, 0)
    assert_equal(LitTypeConvention.REGISTER_PASSABLE, 1)
    assert_equal(LitTypeConvention.REGISTER_PASSABLE_TRIVIAL, 2)
    assert_equal(LitTypeConvention.UNSPECIFIED, 3)
    assert_equal(LitTypeConvention.name(1), StaticString("register_passable"))
    assert_equal(LitVarDeclKind.VAR, 0)
    assert_equal(LitVarDeclKind.INIT_OUT_ARG, 7)


def test_kgen_tags_enums_and_hooks() raises:
    assert_equal(KgenTypeTag.COUNT, 22)
    assert_equal(KgenTypeTag.WRAPPED_PARAM_REF_TYPE, 0)
    assert_equal(KgenTypeTag.TYPE_TYPE, 3)
    assert_equal(KgenTypeTag.D_TYPE_TYPE, 4)
    assert_equal(KgenTypeTag.STRING_TYPE, 5)
    assert_equal(KgenTypeTag.GENERATOR_TYPE, 6)
    assert_equal(KgenTypeTag.FUNC_TYPE, 7)
    assert_equal(KgenTypeTag.POINTER_TYPE, 9)
    assert_equal(KgenTypeTag.STRUCT_TYPE, 14)
    assert_equal(KgenTypeTag.SIMD_TYPE, 20)
    assert_equal(KgenTypeTag.WRAPPED_UNTAGGED_UNION_TYPE, 21)
    assert_equal(kgen_type_name(KgenTypeTag.FUNC_TYPE), StaticString("FuncType"))

    assert_equal(KgenAttrTag.COUNT, 84)
    assert_equal(KgenAttrTag.CONSTRAINT_ATTR, 0)
    assert_equal(KgenAttrTag.PARAM_DECL_ATTR, 2)
    assert_equal(KgenAttrTag.PARAM_DECL_ARRAY_ATTR, 3)
    assert_equal(KgenAttrTag.D_TYPE_CONSTANT_ATTR, 18)
    assert_equal(KgenAttrTag.SIMD_ATTR, 68)
    assert_equal(KgenAttrTag.POG_METADATA_ATTR, 70)
    assert_equal(KgenAttrTag.POG_LIST_ATTR, 71)
    assert_equal(KgenAttrTag.FN_METADATA_ATTR, 75)
    assert_equal(KgenAttrTag.PARAMS_BINDING_ARRAY_ATTR, 83)
    assert_equal(kgen_attr_name(KgenAttrTag.FN_METADATA_ATTR), StaticString("FnMetadataAttr"))
    assert_equal(kgen_attr_tag_from_name("FnMetadataAttr"), KgenAttrTag.FN_METADATA_ATTR)
    assert_true(kgen_attr_has_custom_hook(KgenAttrTag.D_TYPE_CONSTANT_ATTR))
    assert_true(kgen_attr_has_custom_hook(KgenAttrTag.SIMD_ATTR))
    assert_true(kgen_attr_has_custom_hook(KgenAttrTag.FN_METADATA_ATTR))
    assert_false(kgen_attr_has_custom_hook(KgenAttrTag.CONSTRAINT_ATTR))
    assert_equal(kgen_attr_field_count(KgenAttrTag.FN_METADATA_ATTR), 3)
    assert_equal(kgen_attr_field_desc(KgenAttrTag.FN_METADATA_ATTR, 1).kind, FIELD_CUSTOM)
    assert_equal(
        kgen_attr_field_desc(KgenAttrTag.FN_METADATA_ATTR, 1).custom_hook,
        StaticString("readFnEffects"),
    )
    assert_equal(
        kgen_attr_field_desc(KgenAttrTag.D_TYPE_CONSTANT_ATTR, 0).custom_hook,
        StaticString("readKGENDType"),
    )
    assert_equal(
        decode_kgen_attr_schema(KgenAttrTag.SIMD_ATTR).field_count,
        2,
    )
    assert_equal(kgen_custom_hook_count(), KGEN_CUSTOM_HOOK_COUNT)
    assert_equal(KGEN_CUSTOM_HOOK_COUNT, 3)

    assert_equal(KgenPOC.ADD, 0)
    assert_equal(KgenPOC.MUL, 1)
    assert_equal(KgenPOC.COND, 16)
    assert_equal(KgenPOC.REM_U, 50)
    assert_equal(KgenArgConvention.IMM_REG, 0)
    assert_equal(KgenArgConvention.OWNED_MEM, 3)
    assert_equal(KgenArgConvention.MUT, 5)
    assert_equal(KgenArgConvention.UNRESOLVED, 13)
    assert_true(KgenFnEffects.IS_BIT_ENUM)
    assert_equal(KgenFnEffects.THROWS, 1)
    assert_equal(KgenFnEffects.ASYNC, 2)
    assert_equal(KgenFnEffects.REF_RESULT, 32)
    assert_equal(KgenFnEffects.CABI, 512)


def test_pop_co_hlcf_interp() raises:
    assert_equal(PopTypeTag.COUNT, 4)
    assert_equal(PopTypeTag.ARRAY_TYPE, 0)
    assert_equal(PopTypeTag.UNION_TYPE, 1)
    assert_equal(PopTypeTag.INT_LITERAL_TYPE, 2)
    assert_equal(PopTypeTag.FLOAT_LITERAL_TYPE, 3)
    assert_equal(pop_type_name(PopTypeTag.INT_LITERAL_TYPE), StaticString("IntLiteralType"))
    assert_equal(PopAttrTag.COUNT, 39)
    assert_equal(PopAttrTag.INT_LITERAL_ATTR, 10)
    assert_equal(PopAttrTag.FLOAT_LITERAL_ATTR, 11)
    assert_equal(PopAttrTag.GLOBAL_ALLOC_ADDRESS_SPACE_ATTR, 38)
    assert_equal(pop_attr_name(PopAttrTag.INT_LITERAL_ATTR), StaticString("IntLiteralAttr"))
    assert_true(pop_attr_has_custom_hook(PopAttrTag.INT_LITERAL_ATTR))
    assert_true(pop_attr_has_custom_hook(PopAttrTag.FLOAT_LITERAL_ATTR))
    assert_equal(pop_custom_hook_count(), POP_CUSTOM_HOOK_COUNT)
    assert_equal(POP_CUSTOM_HOOK_COUNT, 3)
    assert_true(PopFastmathFlags.IS_BIT_ENUM)
    assert_equal(PopFastmathFlags.NONE, 0)
    assert_equal(PopFastmathFlags.NNAN, 1)
    assert_equal(PopFastmathFlags.FAST, 127)
    # Verify TableGen !tolower expansion in POPOps.td
    assert_true(pop_op_tag_from_name("pop.simd.reduce_or") >= 0)
    assert_true(pop_op_tag_from_name("pop.simd.reduce_and") >= 0)
    assert_equal(PopOpTag.COUNT, 70)

    assert_equal(CoTypeTag.COUNT, 1)
    assert_equal(CoTypeTag.COROUTINE_TYPE, 0)
    assert_equal(co_type_name(0), StaticString("CoroutineType"))
    assert_equal(CO_CUSTOM_HOOK_COUNT, 0)
    assert_true(co_op_tag_from_name("co.suspend") >= 0)

    assert_equal(HLCF_CUSTOM_HOOK_COUNT, 0)
    assert_equal(HlcfForLoopBoundCmpPredicate.SGT, 0)
    assert_equal(HlcfForLoopBoundCmpPredicate.SLE, 3)
    assert_equal(HlcfForLoopIndVarCompute.ADD, 0)
    assert_equal(HlcfForLoopIndVarCompute.SUB, 1)
    var fy_tag = hlcf_op_tag_from_name("hlcf.for.yield")
    assert_equal(fy_tag, HlcfOpTag.FOR_YIELD)
    var fy_desc = hlcf_op_desc(fy_tag)
    assert_true(fy_desc.attr_sized_operands)
    assert_equal(fy_desc.prop_count, 1)

    assert_equal(InterpAttrTag.COUNT, 10)
    assert_equal(InterpAttrTag.POINTER_ATTR, 0)
    assert_equal(InterpAttrTag.MEMORY_HANDLE_ATTR, 1)
    assert_equal(InterpAttrTag.MEMORY_BLOB_ATTR, 2)
    assert_equal(InterpAttrTag.MEMORY_MODEL_ATTR, 7)
    assert_equal(InterpAttrTag.COORDINATE_ATTR, 9)
    assert_equal(interp_attr_name(InterpAttrTag.MEMORY_BLOB_ATTR), StaticString("MemoryBlobAttr"))
    assert_true(interp_attr_has_custom_hook(InterpAttrTag.MEMORY_HANDLE_ATTR))
    assert_true(interp_attr_has_custom_hook(InterpAttrTag.MEMORY_BLOB_ATTR))
    assert_true(interp_attr_has_custom_hook(InterpAttrTag.MEMORY_MODEL_ATTR))
    assert_equal(interp_attr_field_desc(InterpAttrTag.POINTER_ATTR, 0).kind, FIELD_SIGNED_VARINT)
    assert_equal(interp_attr_field_desc(InterpAttrTag.COORDINATE_ATTR, 0).kind, FIELD_VARINT)
    assert_equal(interp_custom_hook_count(), INTERP_CUSTOM_HOOK_COUNT)
    assert_equal(INTERP_CUSTOM_HOOK_COUNT, 4)
    assert_equal(interp_custom_hook_desc(0).reader_fn, StaticString("readAlignedBlob"))


def test_op_props_layout() raises:
    assert_equal(lit_op_name(lit_op_tag_from_name("lit.fn")), StaticString("lit.fn"))
    assert_equal(lit_op_tag_from_name("lit.struct.decl"), LitOpTag.STRUCT_DECL)
    assert_equal(lit_op_desc(LitOpTag.FN).region_count, 1)
    assert_true(kgen_op_tag_from_name("kgen.conformance") >= 0)

    assert_true(op_has_properties("lit.package"))
    assert_equal(op_prop_count("lit.package"), 6)
    assert_equal(op_prop_index("lit.package", "sym_name"), 4)
    assert_equal(op_prop_desc("lit.package", 4).kind, PROP_REQ_ATTR)

    assert_equal(op_prop_count("lit.file_module"), 3)
    assert_equal(op_prop_index("lit.file_module", "sym_name"), 1)

    assert_equal(op_prop_count("lit.struct.decl"), 25)
    var sd_0 = op_prop_desc("lit.struct.decl", 0)
    assert_equal(sd_0.name, StaticString("annotations"))
    assert_equal(sd_0.kind, PROP_DEFAULT_ATTR)
    assert_true(sd_0.is_optional)
    assert_equal(op_prop_desc("lit.struct.decl", 22).name, StaticString("transparentWrapper"))
    assert_equal(op_prop_desc("lit.struct.decl", 22).kind, PROP_UNIT_ATTR)
    # Non-Attr EnumProp must appear AFTER all Attr properties in MLIR24 bytecode.
    var sd_24 = op_prop_desc("lit.struct.decl", 24)
    assert_equal(sd_24.name, StaticString("convention"))
    assert_equal(sd_24.kind, PROP_ENUM_PROP)
    assert_false(sd_24.is_attr)

    assert_equal(op_prop_count("lit.trait.decl"), 14)
    assert_equal(op_prop_desc("lit.trait.decl", 13).name, StaticString("convention"))
    assert_equal(op_prop_desc("lit.trait.decl", 13).kind, PROP_ENUM_PROP)

    assert_equal(op_prop_count("lit.fn"), 29)
    assert_equal(op_prop_desc("lit.fn", 0).name, StaticString("decorators"))
    assert_equal(op_prop_desc("lit.fn", 0).kind, PROP_REQ_ATTR)
    assert_equal(op_prop_desc("lit.fn", 24).name, StaticString("sym_name"))
    assert_equal(op_prop_desc("lit.fn", 24).kind, PROP_OPT_ATTR)
    assert_equal(op_prop_desc("lit.fn", 28).name, StaticString("unavailableInfo"))

    assert_equal(op_prop_count("lit.alias.decl"), 10)
    assert_equal(op_prop_index("lit.alias.decl", "paramDecl"), 6)
    assert_equal(op_prop_index("lit.alias.decl", "value"), 9)

    assert_equal(op_prop_count("kgen.conformance"), 3)
    assert_equal(op_prop_count("hlcf.for.yield"), 1)
    assert_equal(op_prop_desc("hlcf.for.yield", 0).name, StaticString("operandSegmentSizes"))
    assert_equal(op_prop_desc("hlcf.for.yield", 0).kind, PROP_SEGMENT_SIZES)
    assert_false(op_prop_desc("hlcf.for.yield", 0).is_attr)
    assert_equal(op_schema_desc("pop.simd.reduce_or").min_operands, 1)
    assert_false(op_has_properties("pop.simd.reduce_or"))


def main() raises:
    var runner = TestRunner("td_codegen")
    runner.run("dialect_ids_and_counts", test_dialect_ids_and_counts)
    runner.run("lit_tags_and_fields", test_lit_tags_and_fields)
    runner.run("kgen_tags_enums_and_hooks", test_kgen_tags_enums_and_hooks)
    runner.run("pop_co_hlcf_interp", test_pop_co_hlcf_interp)
    runner.run("op_props_layout", test_op_props_layout)
    runner.finish()
