"""Compiled integration runner decoding all live .mojoc artifacts directly from disk (read-only)."""

from std.collections import ImmSpan, List
from std.sys import argv, stderr
from mo_check.ir.decls import DeclKind, DeclResolvedness
from mo_check.ir.ids import ModuleId
from mo_check.ir.interner import StringInterner
from mo_check.mojoc.dialects import (
    DialectDecoderCache,
    KgenConformanceProps,
    KgenWitnessProps,
    LitAliasDeclProps,
    LitEnumCaseProps,
    LitExtensionDeclProps,
    LitFileModuleProps,
    LitFnProps,
    LitImportProps,
    LitPackageProps,
    LitStructDeclProps,
    LitStructFieldProps,
    LitTraitDeclProps,
    LitUnresolvedImportProps,
    LitUnresolvedWildcardImportProps,
    LitVarDeclProps,
    MojocSchemaProfile,
)
from mo_check.mojoc.materializer import MojocArenas, MojocMaterializer
from mo_check.mojoc.mlir_bytecode import MLIRBytecodeFile
from mo_check.mojoc.mpkg import (
    MojoVersion,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
    load_mpkg_mlir_buffer,
)


def _walk_region_and_check_props(
    bc: MLIRBytecodeFile,
    schema_profile: MojocSchemaProfile,
    start: Int,
    end: Int,
    num_regions: Int,
    mut op_count: Int,
    mut sig_prop_count: Int,
) raises:
    var c = bc.cursor_at(start, end)
    for _ in range(num_regions):
        var reg = MLIRBytecodeFile.read_region_header(c)
        for _ in range(reg.num_blocks):
            var blk = MLIRBytecodeFile.read_block_header(c)
            for _ in range(blk.num_ops):
                var op = bc.read_op_header(c)
                op_count += 1
                ref meta = bc.ops[op.op_name_idx]
                var full_name = String(
                    bc.dialects[Int(meta.dialect_idx)], ".", meta.name
                )
                if op.prop_idx >= 0 and op.is_registered_prop:
                    var pc = bc.prop_cursor(op.prop_idx)
                    if full_name == "lit.package":
                        _ = LitPackageProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.file_module":
                        _ = LitFileModuleProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.struct.decl":
                        _ = LitStructDeclProps.read(pc, schema_profile)
                        sig_prop_count += 1
                    elif full_name == "lit.struct.field":
                        _ = LitStructFieldProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.enum.case":
                        _ = LitEnumCaseProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.trait.decl":
                        _ = LitTraitDeclProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.extension.decl":
                        _ = LitExtensionDeclProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.fn":
                        _ = LitFnProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.alias.decl":
                        _ = LitAliasDeclProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.var.decl":
                        _ = LitVarDeclProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.import":
                        _ = LitImportProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.unresolved_import":
                        _ = LitUnresolvedImportProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "lit.unresolved_wildcard_import":
                        _ = LitUnresolvedWildcardImportProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "kgen.conformance":
                        _ = KgenConformanceProps.read(pc)
                        sig_prop_count += 1
                    elif full_name == "kgen.witness":
                        _ = KgenWitnessProps.read(pc)
                        sig_prop_count += 1

                if op.num_regions > 0:
                    if op.is_isolated_from_above:
                        var sub_start = op.region_payload_start
                        var sub_end = sub_start + op.region_payload_len
                        _walk_region_and_check_props(
                            bc,
                            schema_profile,
                            sub_start,
                            sub_end,
                            op.num_regions,
                            op_count,
                            sig_prop_count,
                        )
                        c.pos = sub_end
                    else:
                        bc.skip_op_regions(c, op)
    if c.remaining() != 0:
        raise Error(
            t"region walk left {c.remaining()} unread bytes in [{start}, {end})"
        )


def _walk_root_ir(
    bc: MLIRBytecodeFile,
    schema_profile: MojocSchemaProfile,
) raises -> Tuple[Int, Int]:
    var op_count = 0
    var sig_prop_count = 0
    var irc = bc.root_ir_cursor()
    var rblk = MLIRBytecodeFile.read_block_header(irc)
    for _ in range(rblk.num_ops):
        var op = bc.read_op_header(irc)
        op_count += 1
        if op.num_regions > 0 and op.is_isolated_from_above:
            var sub_start = op.region_payload_start
            var sub_end = sub_start + op.region_payload_len
            _walk_region_and_check_props(
                bc,
                schema_profile,
                sub_start,
                sub_end,
                op.num_regions,
                op_count,
                sig_prop_count,
            )
            irc.pos = sub_end
    if irc.remaining() != 0:
        raise Error(t"root kIR left {irc.remaining()} unread bytes")
    return (op_count, sig_prop_count)


def _decode_compatible_archive(
    label: String,
    path: String,
    pkg_name: String,
    expected_ver: MojoVersion,
    expected_cksum: String,
) raises:
    var loaded = load_mpkg_mlir_buffer(
        path, expected_ver, expected_cksum, False
    )
    var hdr = loaded[0].copy()
    var mlir_bytes = loaded[1].copy()
    var bc = MLIRBytecodeFile(mlir_bytes^)
    var interner = StringInterner()
    var cache = DialectDecoderCache(bc, hdr.mojo_version, hdr.mlir_checksum)
    cache.decode_all(bc, interner)
    var counts = _walk_root_ir(bc, cache.schema_profile)

    # Also test MojocMaterializer mount + signature resolution
    var arenas = MojocArenas()
    var mat = MojocMaterializer()
    var aidx = mat.load_archive(path, expected_ver, expected_cksum, False)
    var empty_ns = List[UInt32]()
    var pkg_sym = arenas.interner.intern(pkg_name)
    var mounted = mat.validate_and_mount_package(
        aidx, ImmSpan(empty_ns), pkg_sym, ModuleId(0), arenas
    )
    if not mounted.root_decl.is_valid():
        raise Error(t"{label}: invalid mounted root_decl")

    print(
        "  PASS ",
        label,
        ": hdr=",
        hdr.header_size,
        " types=",
        bc.num_types(),
        " attrs=",
        bc.num_attrs(),
        " ops=",
        counts[0],
        " sig_props=",
        counts[1],
        sep="",
    )


def _check_active_std_decls(path: String) raises:
    var hdr_opt = detect_active_std_mojoc_header()
    if not hdr_opt:
        raise Error("failed to detect active env std.mojoc header")
    var hdr = hdr_opt.value().copy()
    var arenas = MojocArenas()
    var mat = MojocMaterializer()
    var aidx = mat.load_archive(
        path, hdr.mojo_version, hdr.mlir_checksum, False
    )
    var empty_ns = List[UInt32]()
    var std_sym = arenas.interner.intern("std")
    _ = mat.validate_and_mount_package(
        aidx, ImmSpan(empty_ns), std_sym, ModuleId(0), arenas
    )

    def _require(
        mut m: MojocMaterializer,
        mut a: MojocArenas,
        sub: List[String],
        kind: DeclKind,
    ) raises -> None:
        var d_opt = m.lookup_user_symbol_path("std", sub, a)
        if not d_opt:
            raise Error("missing std symbol")
        var d = d_opt.value()
        ref e = a.decls.get_entry(d)
        if e.kind != kind:
            raise Error("unexpected std symbol DeclKind")
        if not e.resolvedness.at_least(DeclResolvedness.signature):
            raise Error("std symbol missing signature")
        if not a.decls.get_signature(d).type_id.is_valid():
            raise Error("std symbol has invalid TypeId")

    _require(mat, arenas, ["simd", "Int"], DeclKind.alias_decl)
    _require(mat, arenas, ["simd", "Float64"], DeclKind.alias_decl)
    _require(mat, arenas, ["builtin", "tuple", "Tuple"], DeclKind.struct_decl)
    _require(
        mat,
        arenas,
        ["collections", "optional", "Optional"],
        DeclKind.struct_decl,
    )
    _require(mat, arenas, ["utils", "variant", "Variant"], DeclKind.struct_decl)
    _require(mat, arenas, ["simd", "SIMD"], DeclKind.struct_decl)
    _require(mat, arenas, ["collections", "list", "List"], DeclKind.struct_decl)
    _require(mat, arenas, ["collections", "dict", "Dict"], DeclKind.struct_decl)
    _require(mat, arenas, ["collections", "span", "Span"], DeclKind.struct_decl)
    _require(
        mat, arenas, ["origin", "__init__", "Origin"], DeclKind.struct_decl
    )
    _require(
        mat, arenas, ["builtin", "variadics", "TypeList"], DeclKind.struct_decl
    )
    _require(
        mat,
        arenas,
        ["builtin", "variadics", "ParameterList"],
        DeclKind.struct_decl,
    )
    _require(
        mat,
        arenas,
        ["builtin", "variadics", "VariadicPack"],
        DeclKind.struct_decl,
    )
    print("  PASS active_std lazy resolution: 13/13 std decls resolved cleanly")


def _check_strata_skew_and_bypass(
    strata_path: String,
    expected_ver: MojoVersion,
    expected_cksum: String,
) raises:
    var rejected = False
    try:
        _ = load_mpkg_mlir_buffer(
            strata_path, expected_ver, expected_cksum, False
        )
    except err:
        var msg = String(err)
        if "Mojo precompiled file is incompatible" in msg:
            rejected = True
    if not rejected:
        raise Error("strata.mojoc did not trigger strict compatibility gate")

    # Under bypass: MPKG + MLIRBytecodeFile framing succeed cleanly, while schema skew raises clean Error
    var loaded = load_mpkg_mlir_buffer(
        strata_path, expected_ver, expected_cksum, True
    )
    var bc = MLIRBytecodeFile(loaded[1].copy())
    var irc = bc.root_ir_cursor()
    var rblk = MLIRBytecodeFile.read_block_header(irc)
    if rblk.num_ops != 1:
        raise Error("strata.mojoc root block mismatch")
    var mod_op = bc.read_op_header(irc)
    bc.skip_op_regions(irc, mod_op)
    if irc.remaining() != 0:
        raise Error("strata.mojoc root kIR framing mismatch")

    var saw_skew_err = False
    try:
        var interner = StringInterner()
        var cache = DialectDecoderCache(
            bc, loaded[0].mojo_version, loaded[0].mlir_checksum
        )
        cache.decode_all(bc, interner)
        _ = _walk_root_ir(bc, cache.schema_profile)
    except:
        saw_skew_err = True
    if not saw_skew_err:
        raise Error(
            "strata.mojoc under bypass unexpectedly succeeded without schema"
            " skew error"
        )
    print(
        "  PASS strata.mojoc: strict gate rejected, bypass decoded MPKG+MLIR24"
        " framing and caught schema skew cleanly"
    )


def main() raises:
    var args = argv()
    if len(args) < 6:
        print(
            (
                "usage: decode_mojoc_corpus <motoml> <mostra> <layout> <max>"
                " <strata>"
            ),
            file=stderr,
        )
        raise Error("missing .mojoc corpus arguments")

    var motoml_path = String(args[1])
    var mostra_path = String(args[2])
    var layout_path = String(args[3])
    var max_path = String(args[4])
    var strata_path = String(args[5])

    var active_path_opt = find_default_std_mojoc_path()
    if not active_path_opt:
        raise Error("active env std.mojoc not found")
    var active_hdr = detect_active_std_mojoc_header().value().copy()
    _decode_compatible_archive(
        "active_std",
        active_path_opt.value(),
        "std",
        active_hdr.mojo_version,
        active_hdr.mlir_checksum,
    )
    _check_active_std_decls(active_path_opt.value())

    var zero_ver = MojoVersion.zero()
    _decode_compatible_archive(
        "motoml",
        motoml_path,
        "motoml",
        active_hdr.mojo_version,
        active_hdr.mlir_checksum,
    )
    _decode_compatible_archive(
        "mostra", mostra_path, "mostra", zero_ver, active_hdr.mlir_checksum
    )
    _decode_compatible_archive(
        "layout", layout_path, "layout", zero_ver, active_hdr.mlir_checksum
    )
    _decode_compatible_archive(
        "max", max_path, "max", zero_ver, active_hdr.mlir_checksum
    )
    _check_strata_skew_and_bypass(
        strata_path, active_hdr.mojo_version, active_hdr.mlir_checksum
    )
