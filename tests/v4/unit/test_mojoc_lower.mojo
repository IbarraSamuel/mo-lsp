"""Unit and real-stdlib integration tests for `mo_v4.mojoc_base.{mpkg,mlir_bytecode,lower}`."""

from std.collections import ImmSpan, List
from std.testing import assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from mo_v4.base import CancelToken, INVALID_RAW_ID, SymId
from mo_v4.core_ir import (
    CoreDeclKind,
    CoreOpKind,
    CoreTypeKind,
    DECL_FLAG_OVERLOAD,
    DECL_FLAG_RAISES,
)
from mo_v4.mojoc_base.base_image import BaseImageBuilder, FrozenBaseImage
from mo_v4.mojoc_base.dump_golden import write_base_image_golden_json
from mo_v4.mojoc_base.lower import (
    lower_mojoc_to_core_ir,
    lower_mojoc_to_core_ir_with_stats,
)
from mo_v4.mojoc_base.mlir_bytecode import ByteSpanCursor, MLIRBytecodeFile
from mo_v4.mojoc_base.mmap import posix_getenv, posix_getpid, posix_unlink
from mo_v4.mojoc_base.mpkg import (
    MojoVersion,
    find_default_std_mojoc_path,
    load_mpkg_mlir_buffer,
    parse_mpkg_header,
)


def _append_str(mut buf: List[UInt8], s: StaticString):
    var b = s.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])


def _append_u64_le(mut buf: List[UInt8], v: UInt64):
    for i in range(8):
        buf.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


def test_mpkg_v1_and_v2_headers() raises:
    # Build synthetic MPKG v2 header
    var v2 = List[UInt8]()
    _append_str(v2, "MPKG")
    v2.append(2)  # format_version = 2
    v2.append(0)
    v2.append(0)
    v2.append(0)
    # mojo_version 1.3.0""
    v2.append(1)
    v2.append(3)
    v2.append(0)
    v2.append(0)
    v2.append(0)
    # modular_version 26.8.0""
    v2.append(26)
    v2.append(8)
    v2.append(0)
    v2.append(0)
    v2.append(0)
    # checksum "deadbeef\0"
    _append_str(v2, "deadbeef")
    v2.append(0)
    # uncompressed_size = 1234
    _append_u64_le(v2, 1234)
    while (len(v2) % 8) != 0:
        v2.append(0)
    var expected_hdr_size = len(v2)
    v2.append(0xAA)  # 1 payload byte

    var h2 = parse_mpkg_header(ImmSpan(v2), "synth_v2.mojoc")
    assert_equal(Int(h2.format_version), 2)
    assert_equal(h2.mojo_version.display(), "1.3.0")
    assert_equal(h2.modular_version.display(), "26.8.0")
    assert_equal(h2.mlir_checksum, "deadbeef")
    assert_equal(Int(h2.uncompressed_size), 1234)
    assert_equal(h2.header_size, expected_hdr_size)

    # Build synthetic MPKG v1 header (uncompressed size = payload len)
    var v1 = List[UInt8]()
    _append_str(v1, "MPKG")
    v1.append(1)
    v1.append(0)
    v1.append(0)
    v1.append(0)
    v1.append(1)
    v1.append(2)
    v1.append(3)
    v1.append(0)
    v1.append(0)
    v1.append(26)
    v1.append(7)
    v1.append(0)
    v1.append(0)
    v1.append(0)
    _append_str(v1, "abc")
    v1.append(0)
    while (len(v1) % 8) != 0:
        v1.append(0)
    for _ in range(11):
        v1.append(0x55)

    var h1 = parse_mpkg_header(ImmSpan(v1), "synth_v1.mojoc")
    assert_equal(Int(h1.format_version), 1)
    assert_equal(h1.mojo_version.display(), "1.2.3")
    assert_equal(Int(h1.uncompressed_size), 11)

    # Bad magic rejected
    var bad = List[UInt8]()
    _append_str(bad, "NOPE0000")
    var rejected_magic = False
    try:
        _ = parse_mpkg_header(ImmSpan(bad), "bad.mojoc")
    except:
        rejected_magic = True
    assert_true(rejected_magic)

    # Bad format version rejected
    var bad_ver = List[UInt8]()
    _append_str(bad_ver, "MPKG")
    bad_ver.append(9)
    bad_ver.append(0)
    bad_ver.append(0)
    bad_ver.append(0)
    var rejected_ver = False
    try:
        _ = parse_mpkg_header(ImmSpan(bad_ver), "badver.mojoc")
    except:
        rejected_ver = True
    assert_true(rejected_ver)

    # Version ordering sanity
    var va = MojoVersion(1, 3, 0, ".dev20261101")
    var vb = MojoVersion(1, 3, 0, ".dev20261201")
    var vc = MojoVersion(1, 3, 0, "")
    assert_true(va < vb)
    assert_true(vb < vc)


def test_varint_and_mlir_section_decode() raises:
    # PrefixVarInt: 1-byte odd (val << 1) | 1, and signed zigzag
    var buf = List[UInt8]()
    buf.append(UInt8((42 << 1) | 1))  # varint 42
    buf.append(UInt8((3 << 1) | 1))   # zigzag 3 -> -2
    buf.append(UInt8((8 << 1) | 1))   # zigzag 8 -> 4
    var c = ByteSpanCursor(ImmSpan(buf))
    assert_equal(Int(c.read_varint()), 42)
    assert_equal(Int(c.read_signed_varint()), -2)
    assert_equal(Int(c.read_signed_varint()), 4)
    assert_equal(c.remaining(), 0)

    # Load real std.mojoc MPKG + MLIR24 bytecode index
    var path_opt = find_default_std_mojoc_path()
    assert_true(path_opt is not None)
    var std_path = path_opt.value()
    var loaded = load_mpkg_mlir_buffer(std_path, ignore_incompatible_errors=True)
    var hdr = loaded[0].copy()
    var raw_mlir = loaded[1].copy()
    assert_equal(Int(hdr.format_version), 2)
    assert_true(len(raw_mlir) > 1_000_000)

    var bc = MLIRBytecodeFile(raw_mlir^, std_path, hdr.uncompressed_size)
    assert_equal(Int(bc.bytecode_version), 6)
    assert_equal(bc.producer, "MLIR24.0.0git")
    assert_true(bc.num_strings() > 10_000)
    assert_true(bc.num_dialects() >= 6)
    assert_true(bc.num_ops() >= 100)
    assert_true(bc.num_attrs() > 100_000)
    assert_true(bc.num_types() > 50_000)
    assert_true(bc.num_props() > 10_000)


def test_lower_real_std_mojoc() raises:
    var path_opt = find_default_std_mojoc_path()
    assert_true(path_opt is not None)
    var std_path = path_opt.value()

    # Pre-cancelled token must abort cleanly
    var tok = CancelToken.new(1)
    tok.cancel()
    var cancelled_ok = False
    try:
        _ = lower_mojoc_to_core_ir(std_path, lower_bodies=False, cancel=tok)
    except:
        cancelled_ok = True
    assert_true(cancelled_ok)

    var res = lower_mojoc_to_core_ir_with_stats(std_path, lower_bodies=True)
    var mod = res[0].copy()
    var st = res[1].copy()
    print(st)

    assert_true(st.packages >= 40)
    assert_true(st.modules >= 150)
    assert_true(st.structs >= 100)
    assert_true(st.traits >= 40)
    assert_true(st.functions >= 1000)
    assert_true(st.aliases >= 200)
    assert_true(st.fields >= 50)
    assert_true(st.params >= 500)
    assert_true(st.args >= 1000)
    assert_true(st.conformances >= 500)
    assert_true(st.ops >= 10_000)
    assert_true(st.regions >= 500)
    assert_true(st.blocks >= 500)
    assert_equal(mod.module_count(), st.packages + st.modules)
    assert_true(mod.decl_count() > 2000)
    assert_true(mod.op_count() == st.ops)

    # Verify alias preservation (`Int` appears as ALIAS_REF, not just expanded SIMD)
    var saw_int_alias_type = False
    var saw_raising_fn = False
    var saw_overload_fn = False
    var saw_struct_with_conf = False
    var saw_trait_with_parent = False
    for i in range(len(mod.types.records)):
        var tr = mod.types.records[i]
        if tr.kind == CoreTypeKind.ALIAS_REF:
            if mod.resolve_str(SymId(tr.name_sym)) == "Int":
                saw_int_alias_type = True
                break
    for i in range(len(mod.decls)):
        var d = mod.decls[i]
        if d.kind == CoreDeclKind.FN:
            if (d.flags & DECL_FLAG_RAISES) != 0:
                saw_raising_fn = True
            if (d.flags & DECL_FLAG_OVERLOAD) != 0:
                saw_overload_fn = True
        elif d.kind == CoreDeclKind.STRUCT and d.conformance_count > 0:
            saw_struct_with_conf = True
        elif d.kind == CoreDeclKind.TRAIT and d.conformance_count > 0:
            saw_trait_with_parent = True
    assert_true(saw_int_alias_type)
    assert_true(saw_raising_fn)
    assert_true(saw_overload_fn)
    assert_true(saw_struct_with_conf)
    assert_true(saw_trait_with_parent)
    assert_equal(st.decode_warnings, 0)
    assert_true(st.constraints >= 500)
    for i in range(len(mod.decls)):
        var d = mod.decls[i]
        if d.kind == CoreDeclKind.TRAIT:
            var tname = mod.resolve_str(d.name)
            if tname == "Boolable":
                assert_equal(Int(d.conformance_count), 1)
                var cf = mod.conformances[Int(d.conformance_start)]
                assert_equal(mod.resolve_str(SymId(mod.types.get(cf.trait_type).name_sym)), "AnyType")
            elif tname == "Comparable" or tname == "RegisterPassable":
                assert_equal(Int(d.conformance_count), 2)
            elif tname == "TrivialRegisterPassable":
                assert_equal(Int(d.conformance_count), 6)
            elif tname == "IntervalElement":
                assert_equal(Int(d.conformance_count), 8)
    assert_true(st.trait_parents >= 85)
    assert_true(st.conditional_conformances >= 100)
    # Fix-pass-1 spot checks: map arg types, BinaryTile1DTileUnitFunc alias value, ENUM/UNION presence
    var saw_io_err_kind = False
    var saw_ip_addr = False
    var saw_socket_addr = False
    for i in range(len(mod.decls)):
        var d = mod.decls[i]
        var fq = mod.resolve_str(d.qualified_name)
        if fq == "std.io.error.IOErrorKind":
            saw_io_err_kind = True
            print("DECL IOErrorKind kind=", d.kind, "fields=", d.field_count, "confs=", d.conformance_count)
        elif fq == "std.net.addr.IpAddr":
            saw_ip_addr = True
            print("DECL IpAddr kind=", d.kind, "fields=", d.field_count, "confs=", d.conformance_count)
        elif fq == "std.net.addr.SocketAddr":
            saw_socket_addr = True
            print("DECL SocketAddr kind=", d.kind, "fields=", d.field_count, "confs=", d.conformance_count)
        elif fq == "std.algorithm.backend.cpu.map.map":
            for ai in range(Int(d.arg_count)):
                var a = mod.args[Int(d.arg_start) + ai]
                var aname = mod.resolve_str(a.name)
                var atype = mod.types.format_type(a.type_id, mod.strings)
                if aname == "size":
                    assert_equal(atype, "Int")
                elif aname == "func":
                    assert_equal(atype, "T")
        elif fq == "std.algorithm.backend.tile.BinaryTile1DTileUnitFunc":
            var vstr = String("")
            if d.value_expr.is_valid():
                var vn = mod.param_exprs.get(d.value_expr)
                vstr = mod.resolve_str(SymId(vn.sym_id))
            print("ALIAS BinaryTile1DTileUnitFunc value=", vstr)
            assert_equal(vstr, "def[width: Int](Int, Int) -> None")
        elif fq == "std.algorithm.backend.unswitch.SwitchedFunction":
            var vstr = String("")
            if d.value_expr.is_valid():
                var vn = mod.param_exprs.get(d.value_expr)
                vstr = mod.resolve_str(SymId(vn.sym_id))
            print("ALIAS SwitchedFunction value=", vstr)
            assert_equal(vstr, "def[sw: Bool]() raises -> None")
        elif fq == "std.atomic.atomic.Ordering":
            print("STRUCT Ordering flags=", d.flags, "trivial=", (d.flags & UInt32(1 << 16)) != 0)
            assert_true((d.flags & UInt32(1 << 16)) != 0)
        elif fq == "std.atomic.atomic.Ordering.ACQUIRE":
            var vstr = String("")
            if d.value_expr.is_valid():
                var vn = mod.param_exprs.get(d.value_expr)
                vstr = mod.resolve_str(SymId(vn.sym_id)) if vn.sym_id != UInt32(0xFFFF_FFFF) else String(vn.as_int())
            print("ALIAS Ordering.ACQUIRE value=", vstr, "dep=", (d.flags & UInt32(1 << 14)) != 0)
        elif fq == "std.base64.base64.b16encode":
            print("FN b16encode ret=", mod.types.format_type(d.return_type, mod.strings))
            assert_equal(mod.types.format_type(d.return_type, mod.strings), "String")
        elif fq == "std.base64.base64.b16decode":
            print("FN b16decode ret=", mod.types.format_type(d.return_type, mod.strings))
        elif fq == "std.atomic.atomic.Atomic.__deinit__":
            assert_true((d.flags & UInt32(1 << 15)) != 0)
        elif fq == "std.atomic.atomic.Ordering.copy":
            assert_true((d.flags & UInt32(1 << 15)) != 0)
        elif fq == "std.builtin.format_int.ceil_div":
            assert_true((d.flags & UInt32(1 << 15)) != 0)
        elif fq == "std.atomic.atomic.Atomic.fetch_add":
            print("FN Atomic.fetch_add ret=", mod.types.format_type(d.return_type, mod.strings))
        elif fq == "std.atomic.atomic.Atomic.__init__":
            var rs = mod.types.format_type(d.return_type, mod.strings)
            assert_equal(rs, "Self")
        elif fq == "std.benchmark.compiler.black_box":
            for ai in range(Int(d.arg_count)):
                var a = mod.args[Int(d.arg_start) + ai]
                if mod.resolve_str(a.name) == "value":
                    assert_equal(a.convention.as_str(), "ref")
        elif fq == "std.benchmark.compiler.keep":
            for ai in range(Int(d.arg_count)):
                var a = mod.args[Int(d.arg_start) + ai]
                if mod.resolve_str(a.name) == "value":
                    assert_equal(a.convention.as_str(), "ref")
        elif fq == "std.builtin.device_passable.DevicePointerLike.unsafe_ptr":
            for ai in range(Int(d.arg_count)):
                var a = mod.args[Int(d.arg_start) + ai]
                if mod.resolve_str(a.name) == "self":
                    assert_equal(a.convention.as_str(), "ref")
        elif fq == "std.atomic.atomic.Atomic":
            for pi in range(Int(d.param_count)):
                var prm = mod.params[Int(d.param_start) + pi]
                if mod.resolve_str(prm.name) == "T":
                    print("ATOMIC.T type=", mod.types.format_type(prm.type_id, mod.strings), "c_count=", prm.constraint_count)
                    assert_true(prm.constraint_count >= 2)
        elif fq == "std.algorithm.backend.vectorize.vectorize":
            for pi in range(Int(d.param_count)):
                var prm = mod.params[Int(d.param_start) + pi]
                var pn = mod.resolve_str(prm.name)
                if pn == "func":
                    print("VECTORIZE.func synth=", (prm.flags & UInt32(1 << 6)) != 0, "type=", mod.types.format_type(prm.type_id, mod.strings))
                    assert_equal((prm.flags & UInt32(1 << 6)) != 0, False)
                elif pn == "simd_width":
                    assert_true((prm.flags & UInt32(1 << 7)) != 0)
        elif fq == "std.benchmark.bencher.Bench.__init__":
            for ai in range(Int(d.arg_count)):
                var a = mod.args[Int(d.arg_start) + ai]
                var an = mod.resolve_str(a.name)
                if an == "config":
                    var vn = mod.param_exprs.get(a.default_expr)
                    var dv = mod.resolve_str(SymId(vn.sym_id)) if vn.sym_id != UInt32(0xFFFF_FFFF) else String("")
                    print("BENCH.__init__.config default=", dv)
                    assert_equal(dv, "None")
        elif fq == "std.net.addr.IpAddr.v4" or fq == "std.net.addr.IpAddr.v6" or fq == "std.net.addr.SocketAddr.v4" or fq == "std.net.addr.SocketAddr.v6":
            assert_equal((d.flags & UInt32(1 << 15)) != 0, False)
    assert_true(saw_io_err_kind)
    assert_true(saw_ip_addr)
    assert_true(saw_socket_addr)
    assert_true(st.conditional_conformances < 400)

    # Verify body op lowering: operands, callee_decl, param_expr, non-isolated sub-regions, flags, contiguity
    var valid_operands = 0
    var invalid_operands = 0
    var call_ops = 0
    var call_with_callee = 0
    var const_ops = 0
    var const_with_param_expr = 0
    var ops_with_param_expr = 0
    var ops_with_subregions = 0
    var hlcf_if_multi_region = 0
    var alloca_ops = 0
    var alloca_named = 0
    var consume_flagged = 0
    var deinit_flagged = 0
    var region_parent_ok = 0
    var region_parent_bad = 0
    var seen_block_ops = 0
    var blk_range_bad = 0
    var reg_range_bad = 0

    for bi in range(len(mod.blocks)):
        var blk = mod.blocks[bi]
        if Int(blk.op_start) + Int(blk.op_count) > len(mod.block_ops):
            blk_range_bad += 1
        seen_block_ops += Int(blk.op_count)

    for ri in range(len(mod.regions)):
        var reg = mod.regions[ri]
        if Int(reg.block_start) + Int(reg.block_count) > len(mod.region_blocks):
            reg_range_bad += 1

    for oi in range(len(mod.operands)):
        var v = mod.operands[oi]
        if v.is_valid() and Int(v.raw) < len(mod.value_types):
            valid_operands += 1
        else:
            invalid_operands += 1

    for oi in range(len(mod.ops)):
        var op = mod.ops[oi]
        var nm = mod.resolve_str(op.name_sym)
        if op.param_expr.is_valid():
            assert_true(Int(op.param_expr.raw) < len(mod.param_exprs.nodes))
            ops_with_param_expr += 1
        if op.callee_decl.is_valid():
            assert_true(Int(op.callee_decl.raw) < len(mod.decls))
        if op.kind == CoreOpKind.LIT_CALL or op.kind == CoreOpKind.KGEN_PARAM_APPLY or op.kind == CoreOpKind.KGEN_PARAM_CALL:
            call_ops += 1
            if op.callee_decl.is_valid():
                call_with_callee += 1
        if op.kind == CoreOpKind.KGEN_PARAM_CONSTANT:
            const_ops += 1
            if op.param_expr.is_valid():
                const_with_param_expr += 1
        if op.kind == CoreOpKind.LIT_ALLOCA:
            alloca_ops += 1
            if nm != "lit.var.decl" and nm.byte_length() > 0:
                alloca_named += 1
            assert_true((op.flags & UInt8(1 << 3)) != UInt8(0))
        if (op.flags & UInt8(1 << 0)) != UInt8(0):
            consume_flagged += 1
        if (op.flags & UInt8(1 << 1)) != UInt8(0):
            deinit_flagged += 1
        if op.region_count > UInt32(0):
            ops_with_subregions += 1
            if (op.kind == CoreOpKind.HLCF_RUNTIME_IF or op.kind == CoreOpKind.HLCF_COMPTIME_IF) and op.region_count >= UInt32(2):
                hlcf_if_multi_region += 1
            for sri in range(Int(op.region_count)):
                var sr = mod.op_regions[Int(op.region_start) + sri]
                if Int(sr.raw) < len(mod.regions) and Int(mod.regions[Int(sr.raw)].parent_op.raw) == oi:
                    region_parent_ok += 1
                else:
                    region_parent_bad += 1

    print(
        "BODY_STATS operands=", len(mod.operands),
        " valid_operands=", valid_operands,
        " invalid_operands=", invalid_operands,
        " call_ops=", call_ops,
        " call_with_callee=", call_with_callee,
        " const_ops=", const_ops,
        " const_with_param_expr=", const_with_param_expr,
        " ops_with_param_expr=", ops_with_param_expr,
        " ops_with_subregions=", ops_with_subregions,
        " hlcf_if_multi_region=", hlcf_if_multi_region,
        " alloca_ops=", alloca_ops,
        " alloca_named=", alloca_named,
        " consume_flagged=", consume_flagged,
        " deinit_flagged=", deinit_flagged,
        " region_parent_ok=", region_parent_ok,
        " region_parent_bad=", region_parent_bad,
        " seen_block_ops=", seen_block_ops,
        " param_expr_nodes=", len(mod.param_exprs.nodes),
    )
    assert_equal(invalid_operands, 0)
    assert_equal(blk_range_bad, 0)
    assert_equal(reg_range_bad, 0)
    assert_equal(region_parent_bad, 0)
    assert_equal(seen_block_ops, len(mod.ops))
    assert_true(valid_operands > 100_000)
    assert_true(call_with_callee > 0)
    assert_true(const_with_param_expr > 10_000)
    assert_true(ops_with_subregions > 3_000)
    assert_true(hlcf_if_multi_region > 1_000)
    assert_true(alloca_ops > 10_000)
    assert_true(alloca_named > 1_000)
    assert_true(consume_flagged > 1_000)
    assert_true(deinit_flagged > 500)
    assert_true(st.regions > 15_000)
    assert_true(st.ops > 130_000)

    # Inspect DType.is_integral body specifically
    var found_is_integral = False
    for di in range(len(mod.decls)):
        var d = mod.decls[di]
        if d.kind == CoreDeclKind.FN and mod.resolve_str(d.qualified_name) == "std.builtin.dtype.DType.is_integral":
            found_is_integral = True
            assert_true(d.body_region.is_valid())
            var blks = mod.get_region_blocks(d.body_region)
            assert_true(len(blks) > 0)
            var ops = mod.get_block_ops(blks[0])
            var ii_operands = 0
            var ii_callees = 0
            var ii_params = 0
            var ii_subregs = 0
            for k in range(len(ops)):
                var op = mod.ops[Int(ops[k].raw)]
                ii_operands += Int(op.operand_count)
                if op.callee_decl.is_valid():
                    ii_callees += 1
                if op.param_expr.is_valid():
                    ii_params += 1
                ii_subregs += Int(op.region_count)
            print(
                "DTYPE_IS_INTEGRAL ops=", len(ops),
                " operands=", ii_operands,
                " callees=", ii_callees,
                " param_exprs=", ii_params,
                " subregs=", ii_subregs,
            )
            assert_true(ii_operands > 0)
            assert_true(ii_params > 0)
            assert_true(ii_subregs >= 4)
            break
    assert_true(found_is_integral)

    # Build MOV4BASE image in a temp path (never mutates ~/.cache/mo-lsp/) and benchmark mmap_open
    var tmp_img = String("/tmp/mo_v4_test_lower_body_", posix_getpid(), ".moimg")
    var sz = BaseImageBuilder.write_atomic(mod, tmp_img)
    var t0 = perf_counter_ns()
    var img = FrozenBaseImage.open(tmp_img, verify_checksum=False)
    var t1 = perf_counter_ns()
    var open_us = Float64(t1 - t0) / 1000.0
    var t2 = perf_counter_ns()
    var img_ck = FrozenBaseImage.open(tmp_img, verify_checksum=True)
    var t3 = perf_counter_ns()
    var open_ck_us = Float64(t3 - t2) / 1000.0
    print(
        "MOIMG bytes=", sz,
        " mmap_open_us=", open_us,
        " mmap_open_cksum_us=", open_ck_us,
        " img_operands=", len(img.operands()),
        " img_ops=", img.op_count(),
        " img_regions=", img.region_count(),
    )
    assert_equal(len(img.operands()), len(mod.operands))
    assert_equal(img.op_count(), len(mod.ops))
    assert_equal(img.region_count(), len(mod.regions))
    assert_true(open_us < 5000.0)
    assert_true(img_ck.is_open())

    var golden_out = posix_getenv("MO_V4_DUMP_GOLDEN_OUT")
    if golden_out.byte_length() > 0:
        write_base_image_golden_json(img, golden_out, source=std_path, mojo_version="1.3.0")

    # Verify M2.1 CStringSpan/PyMethodDef origin precision in lowered BaseImage.
    var saw_static_cstr = False
    var saw_string_cstr = False
    var saw_py_method_name = False
    for di in range(img.decl_count()):
        var dr_opt = img.decl_record(UInt32(di))
        if not dr_opt:
            continue
        var dr = dr_opt.unsafe_value()
        var fq = String(img.get_str(dr.qualified_name_sym))
        if fq == "std.collections.string.string_span.StringSpan.as_c_string_span":
            var rt = img.format_type(dr.return_type)
            assert_equal(rt, "CStringSpan[ImmStaticOrigin]", rt)
            saw_static_cstr = True
        elif fq == "std.collections.string.string.String.as_c_string_span":
            var rt = img.format_type(dr.return_type)
            assert_true(rt != "CStringSpan[ImmStaticOrigin]", String("String.as_c_string_span collapsed: ", rt))
            assert_true(rt != "CStringSpan", String("String.as_c_string_span erased params: ", rt))
            saw_string_cstr = True
        elif fq == "std.python._cpython.PyMethodDef":
            var fs = img.decl_fields(dr.decl_id)
            for fi in range(len(fs)):
                if String(img.get_str(fs[fi].name_sym)) == "method_name":
                    var ft = img.format_type(fs[fi].type_id)
                    assert_equal(ft, "Optional[CStringSpan[ImmStaticOrigin]]", ft)
                    saw_py_method_name = True
    assert_true(saw_static_cstr, "expected StringSpan.as_c_string_span")
    assert_true(saw_string_cstr, "expected String.as_c_string_span")
    assert_true(saw_py_method_name, "expected PyMethodDef.method_name")

    # Verify _format_core_type never emits empty `[]` (e.g. `StringLiteral[]`).
    var empty_bracket_hits = 0
    for di in range(img.decl_count()):
        var dr_opt = img.decl_record(UInt32(di))
        if not dr_opt:
            continue
        var dr = dr_opt.unsafe_value()
        var ps = img.decl_params(dr.decl_id)
        for pi in range(len(ps)):
            if ps[pi].default_expr != INVALID_RAW_ID:
                var ds = img.format_param_expr(ps[pi].default_expr)
                if ds == "StringLiteral[]":
                    empty_bracket_hits += 1
        if dr.return_type != INVALID_RAW_ID:
            if img.format_type(dr.return_type) == "StringLiteral[]":
                empty_bracket_hits += 1
    assert_equal(empty_bracket_hits, 0, "expected 0 StringLiteral[] hits in BaseImage")

    # Verify M6a body-op mappings and metadata extraction on real std.mojoc.
    var saw_mojo_ver_builtin = False
    var saw_pop_shuffle = False
    var saw_pop_cmp_pred = False
    var saw_array_get_meta = False
    var saw_array_replace_meta = False
    var saw_shuffle_mask_meta = False
    var all_ops = img.ops()
    for oi in range(len(all_ops)):
        var op = all_ops[oi]
        var nm = String(img.get_str(op.name_sym))
        var ok = CoreOpKind(op.kind)
        if nm == "lit.mojo.version.major":
            assert_equal(ok, CoreOpKind.BUILTIN_CONST)
            saw_mojo_ver_builtin = True
        elif nm == "pop.simd.shuffle":
            assert_equal(ok, CoreOpKind.POP_SHUFFLE)
            saw_pop_shuffle = True
            if op.param_expr != INVALID_RAW_ID:
                saw_shuffle_mask_meta = True
        elif nm.startswith("pop.cmp."):
            assert_equal(ok, CoreOpKind.POP_CMP)
            if op.param_expr != INVALID_RAW_ID:
                saw_pop_cmp_pred = True
        elif nm == "pop.array.get" and op.param_expr != INVALID_RAW_ID:
            saw_array_get_meta = True
        elif nm == "pop.array.replace" and op.param_expr != INVALID_RAW_ID:
            saw_array_replace_meta = True
    assert_true(saw_mojo_ver_builtin, "expected lit.mojo.version.major -> BUILTIN_CONST")
    assert_true(saw_pop_shuffle, "expected pop.simd.shuffle -> POP_SHUFFLE")
    assert_true(saw_pop_cmp_pred, "expected pop.cmp predicate metadata")
    assert_true(saw_array_get_meta, "expected pop.array.get index metadata")
    assert_true(saw_array_replace_meta, "expected pop.array.replace index metadata")
    assert_true(saw_shuffle_mask_meta, "expected pop.simd.shuffle mask metadata")

    # Verify WS3D Track 3D: sparse SEC_DECL_META populated & zero corrupted path names.
    assert_true(img.decl_meta_count() >= 100, "expected >= 100 SEC_DECL_META entries on std.mojoc")
    var saw_acquire_dep_msg = False
    var saw_anytype_since = False
    var saw_corrupted_path = False
    for di in range(img.decl_count()):
        var dr_opt = img.decl_record(UInt32(di))
        if not dr_opt:
            continue
        var dr = dr_opt.unsafe_value()
        var fq = String(img.get_str(dr.qualified_name_sym))
        if fq == "std.atomic.atomic.Ordering.ACQUIRE":
            if case .some(dm) = img.decl_meta(dr.decl_id):
                if dm.deprecated_sym != INVALID_RAW_ID:
                    var dmsg = String(img.get_str(dm.deprecated_sym))
                    if "ACQUIRE" in dmsg and "acquire" in dmsg:
                        saw_acquire_dep_msg = True
        elif fq == "std.traits.anytype.AnyType":
            if case .some(dm) = img.decl_meta(dr.decl_id):
                if dm.since_version_sym != INVALID_RAW_ID:
                    if String(img.get_str(dm.since_version_sym)) == "1.0":
                        saw_anytype_since = True
        elif fq == "std.collections.type_dict.TypeDict":
            var ps = img.decl_params(dr.decl_id)
            for pi in range(len(ps)):
                var pt = img.format_type(ps[pi].type_id)
                if "Mojo/stdlib/" in pt:
                    saw_corrupted_path = True
    assert_true(saw_acquire_dep_msg, "expected Ordering.ACQUIRE deprecation message in SEC_DECL_META")
    assert_true(saw_anytype_since, "expected AnyType since_version == '1.0' in SEC_DECL_META")
    assert_false(saw_corrupted_path, "expected zero Mojo/stdlib/ corruption in TypeDict params")

    _ = posix_unlink(tmp_img)


def main() raises:
    test_mpkg_v1_and_v2_headers()
    print("PASS test_mpkg_v1_and_v2_headers")
    test_varint_and_mlir_section_decode()
    print("PASS test_varint_and_mlir_section_decode")
    test_lower_real_std_mojoc()
    print("PASS test_lower_real_std_mojoc")
    print("ALL test_mojoc_lower PASSED")
