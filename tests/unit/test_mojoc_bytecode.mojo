"""Unit tests for mo_check.mojoc.mlir_bytecode (PrefixVarInt, APInt, sections, use-list orders, O(1) skip)."""

from std.collections import ImmSpan, List
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    parse_filter_arg,
)
from mo_check.mojoc.mlir_bytecode import (
    ALIGN_PAD_BYTE,
    OP_HAS_ATTRS,
    OP_HAS_INLINE_REGIONS,
    OP_HAS_PROPERTIES,
    OP_HAS_RESULTS,
    OP_HAS_USE_LIST_ORDERS,
    SEC_ATTR_TYPE,
    SEC_ATTR_TYPE_OFFSET,
    SEC_DIALECT,
    SEC_DIALECT_VERSIONS,
    SEC_IR,
    SEC_PROPERTIES,
    SEC_RESOURCE,
    SEC_RESOURCE_OFFSET,
    SEC_STRING,
    ByteSpanCursor,
    BytecodeHandleCodec,
    MLIRBytecodeFile,
)


def _encode_varint(mut buf: List[UInt8], v: UInt64):
    if v < 128:
        buf.append(UInt8((v << 1) | 1))
        return
    if v < (UInt64(1) << 14):
        var raw = (v << 2) | 2
        buf.append(UInt8(raw & 0xFF))
        buf.append(UInt8((raw >> 8) & 0xFF))
        return
    if v < (UInt64(1) << 21):
        var raw = (v << 3) | 4
        buf.append(UInt8(raw & 0xFF))
        buf.append(UInt8((raw >> 8) & 0xFF))
        buf.append(UInt8((raw >> 16) & 0xFF))
        return
    buf.append(0)
    for i in range(8):
        buf.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


def _encode_signed_varint(mut buf: List[UInt8], v: Int64):
    var u = UInt64((v << 1) ^ (v >> 63))
    _encode_varint(buf, u)


def _encode_varint_flag(mut buf: List[UInt8], v: UInt64, flag: Bool):
    _encode_varint(buf, (v << 1) | UInt64(1 if flag else 0))


def _append_cstr(mut buf: List[UInt8], s: String):
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        buf.append(bytes[i])
    buf.append(0)


def _append_section(
    mut buf: List[UInt8],
    sec_id: UInt8,
    payload: List[UInt8],
    align: Int = 0,
):
    if align > 0:
        buf.append(sec_id | 0x80)
        _encode_varint(buf, UInt64(len(payload)))
        _encode_varint(buf, UInt64(align))
        while (len(buf) % align) != 0:
            buf.append(ALIGN_PAD_BYTE)
    else:
        buf.append(sec_id)
        _encode_varint(buf, UInt64(len(payload)))
    for i in range(len(payload)):
        buf.append(payload[i])


def test_prefix_varint_signed_flag_and_apint() raises:
    var buf = List[UInt8]()
    _encode_varint(buf, 0)
    _encode_varint(buf, 42)
    _encode_varint(buf, 127)
    _encode_varint(buf, 128)
    _encode_varint(buf, 16383)
    _encode_varint(buf, 16384)
    _encode_varint(buf, 0x1234_5678_9ABC_DEF0)
    _encode_signed_varint(buf, -1)
    _encode_signed_varint(buf, -123456)
    _encode_signed_varint(buf, 987654)
    _encode_varint_flag(buf, 17, True)
    _encode_varint_flag(buf, 17, False)

    # APInt width=0 (0B), width=8 (1B raw), width=16 (SignedVarInt), width=128 (2 words)
    buf.append(0xAB)
    _encode_signed_varint(buf, -300)
    _encode_varint(buf, 2)
    _encode_signed_varint(buf, 0x11223344)
    _encode_signed_varint(buf, 0x55667788)

    var c = ByteSpanCursor(ImmSpan(buf))
    assert_equal(c.read_varint(), UInt64(0))
    assert_equal(c.read_varint(), UInt64(42))
    assert_equal(c.read_varint(), UInt64(127))
    assert_equal(c.read_varint(), UInt64(128))
    assert_equal(c.read_varint(), UInt64(16383))
    assert_equal(c.read_varint(), UInt64(16384))
    assert_equal(c.read_varint(), UInt64(0x1234_5678_9ABC_DEF0))
    assert_equal(c.read_signed_varint(), Int64(-1))
    assert_equal(c.read_signed_varint(), Int64(-123456))
    assert_equal(c.read_signed_varint(), Int64(987654))

    var f1 = c.read_varint_with_flag()
    assert_equal(f1[0], UInt64(17))
    assert_true(f1[1])
    var f2 = c.read_varint_with_flag()
    assert_equal(f2[0], UInt64(17))
    assert_false(f2[1])

    assert_equal(c.read_apint_u64(0), UInt64(0))
    assert_equal(c.read_apint_u64(8), UInt64(0xAB))
    assert_equal(Int16(c.read_apint_u64(16)), Int16(-300))
    var w128 = c.read_apint_words(128)
    assert_equal(len(w128), 2)
    assert_equal(w128[0], UInt64(0x11223344))
    assert_equal(w128[1], UInt64(0x55667788))
    assert_equal(c.remaining(), 0)


def test_bytecode_handle_codec() raises:
    var h0 = BytecodeHandleCodec.encode(0, 0, 0)
    assert_true(h0 != 0)
    assert_equal(BytecodeHandleCodec.op_offset(h0), 0)
    assert_equal(BytecodeHandleCodec.region_offset(h0), 0)

    var h1 = BytecodeHandleCodec.encode(3, 0x1234_5678, 0x7FFF_1234)
    assert_true((h1 & BytecodeHandleCodec.SENTINEL_BIT) != 0)
    assert_equal(BytecodeHandleCodec.op_offset(h1), 0x1234_5678)
    assert_equal(BytecodeHandleCodec.region_offset(h1), 0x7FFF_1234)


def test_synthetic_mlir24_sections_use_list_orders_and_o1_skip() raises:
    var stream = List[UInt8]()
    # Magic ML\xefR + version 6 + "MLIR24.0.0git\0"
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _encode_varint(stream, 6)
    _append_cstr(stream, "MLIR24.0.0git")

    # Section 0 (kString) with alignment=8 (0xCB padding)
    var strs: List[String] = [
        "builtin",
        "module",
        "lit",
        "fn",
        "ext_grp",
        "res_k",
    ]
    var s0 = List[UInt8]()
    _encode_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _encode_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _append_cstr(s0, strs[i])
    _append_section(stream, SEC_STRING, s0, align=8)

    # Section 1 (kDialect) with inline Section 7 (kDialectVersions)
    var s1 = List[UInt8]()
    _encode_varint(s1, 2)  # 2 dialects
    _encode_varint_flag(s1, 0, True)  # "builtin", has_version=True
    var ver_pay: List[UInt8] = [0x03]
    _append_section(s1, SEC_DIALECT_VERSIONS, ver_pay)
    _encode_varint_flag(s1, 2, False)  # "lit", has_version=False
    _encode_varint(s1, 2)  # 2 ops total
    _encode_varint(s1, 0)  # dialect 0
    _encode_varint(s1, 1)  # 1 op
    _encode_varint_flag(s1, 1, True)  # "module", registered=True
    _encode_varint(s1, 1)  # dialect 1
    _encode_varint(s1, 1)  # 1 op
    _encode_varint_flag(s1, 3, True)  # "fn", registered=True
    _append_section(stream, SEC_DIALECT, s1)

    # Section 2 (kAttrType) & Section 3 (kAttrTypeOffset)
    var s2 = List[UInt8]()
    # attr 0: UnknownLoc (tag 15) -> 1 byte
    _encode_varint(s2, 15)
    # type 0: IndexType (tag 1) -> 1 byte
    _encode_varint(s2, 1)
    # type 1: ASM "!llvm.ptr\0" -> 10 bytes
    _append_cstr(s2, "!llvm.ptr")
    _append_section(stream, SEC_ATTR_TYPE, s2)

    var s3 = List[UInt8]()
    _encode_varint(s3, 1)  # 1 attr
    _encode_varint(s3, 2)  # 2 types
    _encode_varint(s3, 0)  # dialect 0
    _encode_varint(s3, 1)  # 1 attr
    _encode_varint_flag(s3, 1, True)  # size 1, custom=True
    _encode_varint(s3, 0)  # dialect 0
    _encode_varint(s3, 2)  # 2 types
    _encode_varint_flag(s3, 1, True)  # size 1, custom=True
    _encode_varint_flag(s3, 10, False)  # size 10, custom=False (ASM)
    _append_section(stream, SEC_ATTR_TYPE_OFFSET, s3)

    # Section 5 (kResource) & Section 6 (kResourceOffset)
    var s5: List[UInt8] = [0xAA, 0xBB, 0xCC, 0xDD]
    _append_section(stream, SEC_RESOURCE, s5)
    var s6 = List[UInt8]()
    _encode_varint(s6, 1)  # 1 ext group
    _encode_varint(s6, 4)  # "ext_grp"
    _encode_varint(s6, 1)  # 1 resource
    _encode_varint(s6, 5)  # "res_k"
    _encode_varint(s6, 2)  # offset 2
    s6.append(1)  # kind 1
    _append_section(stream, SEC_RESOURCE_OFFSET, s6)

    # Section 8 (kProperties)
    var s8 = List[UInt8]()
    _encode_varint(s8, 1)  # 1 prop
    _encode_varint(s8, 2)
    s8.append(0x11)
    s8.append(0x22)
    _append_section(stream, SEC_PROPERTIES, s8)

    # Section 4 (kIR) with isolated lit.fn region + block-arg use-list order + op use-list order
    var fn_iso_reg = List[UInt8]()
    _encode_varint(fn_iso_reg, 1)  # num_blocks=1
    _encode_varint(fn_iso_reg, 1)  # num_values=1
    _encode_varint_flag(fn_iso_reg, 1, True)  # 1 op, has_args=True
    _encode_varint(fn_iso_reg, 2)  # 2 block args
    _encode_varint_flag(fn_iso_reg, 0, True)  # type 0, has_loc=True
    _encode_varint(fn_iso_reg, 0)  # loc 0
    _encode_varint_flag(fn_iso_reg, 1, False)  # type 1, has_loc=False
    fn_iso_reg.append(1)  # has_use_list_order != 0
    fn_iso_reg.append(0)  # is_index_pair = 0
    _encode_varint(fn_iso_reg, 2)  # 2 indices
    _encode_varint(fn_iso_reg, 1)
    _encode_varint(fn_iso_reg, 0)
    # Inner op with OP_HAS_USE_LIST_ORDERS | OP_HAS_RESULTS
    _encode_varint(fn_iso_reg, 0)  # op 0 (builtin.module)
    fn_iso_reg.append(OP_HAS_RESULTS | OP_HAS_USE_LIST_ORDERS)
    _encode_varint(fn_iso_reg, 0)  # loc 0
    _encode_varint(fn_iso_reg, 1)  # 1 result
    _encode_varint(fn_iso_reg, 0)  # type 0
    fn_iso_reg.append(0)  # is_index_pair
    _encode_varint(fn_iso_reg, 1)  # 1 use
    _encode_varint(fn_iso_reg, 0)

    var s4 = List[UInt8]()
    _encode_varint_flag(s4, 1, False)  # root block: 1 op (lit.fn), no args
    _encode_varint(s4, 1)  # op 1 (lit.fn)
    s4.append(OP_HAS_PROPERTIES | OP_HAS_INLINE_REGIONS)
    _encode_varint(s4, 0)  # loc 0
    _encode_varint(s4, 0)  # prop 0
    _encode_varint_flag(s4, 1, True)  # 1 region, is_isolated=True
    _append_section(s4, SEC_IR, fn_iso_reg)
    _append_section(stream, SEC_IR, s4)

    var bc = MLIRBytecodeFile(stream^)
    assert_equal(bc.bytecode_version, UInt64(6))
    assert_equal(bc.producer, "MLIR24.0.0git")
    assert_equal(bc.num_strings(), 6)
    assert_equal(bc.get_string(0), "builtin")
    assert_equal(bc.get_string(5), "res_k")
    assert_equal(len(bc.dialects), 2)
    assert_equal(len(bc.ops), 2)
    assert_equal(len(bc.resources), 1)
    assert_equal(bc.resources[0].key, "res_k")
    assert_equal(bc.resource_len, 0)
    assert_equal(bc.dropped_resource_bytes, 4)
    assert_equal(bc.num_props(), 1)
    assert_false(bc.type_meta[1].has_custom_encoding)
    # In-memory buffer without backing archive_path must ignore evict_raw_buffer()
    bc.evict_raw_buffer()
    assert_false(bc.is_evicted())

    # Test O(1) skip on root IR cursor
    var irc = bc.root_ir_cursor()
    var rblk = MLIRBytecodeFile.read_block_header(irc)
    assert_equal(rblk.num_ops, 1)
    var fn_op = bc.read_op_header(irc)
    assert_true(fn_op.is_isolated_from_above)
    assert_equal(fn_op.prop_idx, 0)
    bc.skip_op_regions(irc, fn_op)
    assert_equal(irc.remaining(), 0)

    # Now seek directly into isolated region via region_section_offset and decode inner block & op
    var iso_cur = bc.cursor_at(fn_op.region_section_offset, bc.raw_len())
    var iso_sec = MLIRBytecodeFile.read_section_header(iso_cur)
    assert_equal(iso_sec.section_id, SEC_IR)
    var rc = bc.cursor_at(
        iso_sec.payload_start, iso_sec.payload_start + iso_sec.payload_len
    )
    var rreg = MLIRBytecodeFile.read_region_header(rc)
    assert_equal(rreg.num_blocks, 1)
    assert_equal(rreg.num_values, 1)
    var iblk = MLIRBytecodeFile.read_block_header(rc)
    assert_equal(iblk.num_ops, 1)
    assert_equal(len(iblk.args), 2)
    assert_true(iblk.args[0].has_loc)
    assert_false(iblk.args[1].has_loc)
    var inner_op = bc.read_op_header(rc)
    assert_equal(len(inner_op.results), 1)
    assert_equal(rc.remaining(), 0)


def test_zero_cnt_infinite_loop_guards() raises:
    def _build_stream(s1: List[UInt8], s3: List[UInt8]) -> List[UInt8]:
        var stream = List[UInt8]()
        stream.append(UInt8(ord("M")))
        stream.append(UInt8(ord("L")))
        stream.append(0xEF)
        stream.append(UInt8(ord("R")))
        _encode_varint(stream, 6)
        _append_cstr(stream, "MLIR24.0.0git")

        var strs: List[String] = ["builtin"]
        var s0 = List[UInt8]()
        _encode_varint(s0, 1)
        _encode_varint(s0, UInt64(strs[0].byte_length() + 1))
        _append_cstr(s0, strs[0])
        _append_section(stream, SEC_STRING, s0)
        _append_section(stream, SEC_DIALECT, s1)
        _append_section(stream, SEC_ATTR_TYPE, List[UInt8]())
        _append_section(stream, SEC_ATTR_TYPE_OFFSET, s3)
        var s4 = List[UInt8]()
        _encode_varint_flag(s4, 0, False)
        _append_section(stream, SEC_IR, s4)
        return stream^

    # Case 1: cnt == 0 in kDialect ops loop
    var bad_s1 = List[UInt8]()
    _encode_varint(bad_s1, 1)  # 1 dialect
    _encode_varint_flag(bad_s1, 0, False)
    _encode_varint(bad_s1, 1)  # num_ops = 1
    _encode_varint(bad_s1, 0)  # d_idx = 0
    _encode_varint(bad_s1, 0)  # cnt = 0 -> must raise!
    var ok_s3 = List[UInt8]()
    _encode_varint(ok_s3, 0)
    _encode_varint(ok_s3, 0)
    with assert_raises(contains="invalid zero or negative op count"):
        _ = MLIRBytecodeFile(_build_stream(bad_s1, ok_s3))

    # Case 2: cnt == 0 in kAttrTypeOffset attrs loop
    var ok_s1 = List[UInt8]()
    _encode_varint(ok_s1, 1)
    _encode_varint_flag(ok_s1, 0, False)
    _encode_varint(ok_s1, 0)  # num_ops = 0
    var bad_attr_s3 = List[UInt8]()
    _encode_varint(bad_attr_s3, 1)  # num_attrs = 1
    _encode_varint(bad_attr_s3, 0)  # num_types = 0
    _encode_varint(bad_attr_s3, 0)  # d_idx = 0
    _encode_varint(bad_attr_s3, 0)  # cnt = 0 -> must raise!
    with assert_raises(contains="invalid zero or negative attr count"):
        _ = MLIRBytecodeFile(_build_stream(ok_s1, bad_attr_s3))

    # Case 3: cnt == 0 in kAttrTypeOffset types loop
    var bad_type_s3 = List[UInt8]()
    _encode_varint(bad_type_s3, 0)  # num_attrs = 0
    _encode_varint(bad_type_s3, 1)  # num_types = 1
    _encode_varint(bad_type_s3, 0)  # d_idx = 0
    _encode_varint(bad_type_s3, 0)  # cnt = 0 -> must raise!
    with assert_raises(contains="invalid zero or negative type count"):
        _ = MLIRBytecodeFile(_build_stream(ok_s1, bad_type_s3))


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_mojoc_bytecode", filter)
    runner.run(
        "test_prefix_varint_signed_flag_and_apint",
        test_prefix_varint_signed_flag_and_apint,
    )
    runner.run("test_bytecode_handle_codec", test_bytecode_handle_codec)
    runner.run(
        "test_synthetic_mlir24_sections_use_list_orders_and_o1_skip",
        test_synthetic_mlir24_sections_use_list_orders_and_o1_skip,
    )
    runner.run(
        "test_zero_cnt_infinite_loop_guards", test_zero_cnt_infinite_loop_guards
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
