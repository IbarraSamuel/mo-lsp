"""Unit and real-stdlib integration tests for `mo_v4.mojoc_base.{mpkg,mlir_bytecode,lower}`."""

from std.collections import ImmSpan, List
from std.testing import assert_equal, assert_false, assert_true

from mo_v4.base import CancelToken, SymId
from mo_v4.core_ir import CoreDeclKind, CoreTypeKind, DECL_FLAG_OVERLOAD, DECL_FLAG_RAISES
from mo_v4.mojoc_base.lower import (
    lower_mojoc_to_core_ir,
    lower_mojoc_to_core_ir_with_stats,
)
from mo_v4.mojoc_base.mlir_bytecode import ByteSpanCursor, MLIRBytecodeFile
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


def main() raises:
    test_mpkg_v1_and_v2_headers()
    print("PASS test_mpkg_v1_and_v2_headers")
    test_varint_and_mlir_section_decode()
    print("PASS test_varint_and_mlir_section_decode")
    test_lower_real_std_mojoc()
    print("PASS test_lower_real_std_mojoc")
    print("ALL test_mojoc_lower PASSED")
