"""Unit tests for mo_check.mojoc.materializer (lazy .mojoc materialization, failure caching, mount validation, std decls)."""

from std.collections import ImmSpan, List
from std.sys import size_of
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    parse_filter_arg,
)
from mo_check.ir.decls import (
    DeclEntry,
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    ScopeKind,
    TypeConvention,
)
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    FileSpan,
    ModuleId,
    ParamExprId,
    ScopeId,
    TraitRefId,
    TypeId,
)
from mo_check.ir.param_expr import ParamExprNode, ParamOpCode
from mo_check.ir.types import ArgConvention, PassingKind, TypeKind
from mo_check.mojoc.dialects import DialectDecoderCache, MojocSchemaProfile
from mo_check.mojoc.materializer import (
    MojocArchive,
    MojocArenas,
    MojocMaterializer,
    demangle_fn_name,
    demangle_parameter_name,
)
from mo_check.mojoc.mlir_bytecode import (
    OP_HAS_INLINE_REGIONS,
    OP_HAS_PROPERTIES,
    SEC_ATTR_TYPE,
    SEC_ATTR_TYPE_OFFSET,
    SEC_DIALECT,
    SEC_IR,
    SEC_PROPERTIES,
    SEC_RESOURCE,
    SEC_STRING,
    MLIRBytecodeFile,
    MojocOpKind,
    classify_mojoc_op_kind,
    op_name_str,
)
from mo_check.mojoc.mpkg import (
    MPKGHeader,
    MojoVersion,
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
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


def test_demangle_helpers() raises:
    assert_equal(demangle_parameter_name("Int`0x1"), "Int")
    assert_equal(demangle_parameter_name("Float64`0x23"), "Float64")
    assert_equal(demangle_parameter_name("Ts.values`1"), "Ts.values")
    assert_equal(demangle_parameter_name("T"), "T")

    assert_equal(demangle_fn_name("__init__(copy:$0)"), "__init__")
    assert_equal(demangle_fn_name("foo[T: Copyable](x: T)"), "foo")
    assert_equal(demangle_fn_name("plain_name"), "plain_name")


def test_bytecode_ref_walker_failure_caching_invariant() raises:
    # Build minimal MLIR bytecode with a SymbolRefAttr(@pkg::@Target) at attr_idx 2
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = ["builtin", "pkg", "Target"]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    var s1 = List[UInt8]()
    _enc_varint(s1, 1)
    _enc_flag(s1, 0, False)
    _enc_varint(s1, 0)
    _sec(stream, SEC_DIALECT, s1)

    var s2 = List[UInt8]()
    var sizes = List[Int]()
    # attr 0: StringAttr("pkg")
    var p0 = len(s2)
    _enc_varint(s2, 2)
    _enc_varint(s2, 1)
    sizes.append(len(s2) - p0)
    # attr 1: StringAttr("Target")
    var p1 = len(s2)
    _enc_varint(s2, 2)
    _enc_varint(s2, 2)
    sizes.append(len(s2) - p1)
    # attr 2: FlatSymbolRefAttr(1 = "Target") -> attr 3: SymbolRefAttr(0="pkg", [2])
    var p2 = len(s2)
    _enc_varint(s2, 4)
    _enc_varint(s2, 1)
    sizes.append(len(s2) - p2)
    var p3 = len(s2)
    _enc_varint(s2, 5)
    _enc_varint(s2, 0)
    _enc_varint(s2, 1)
    _enc_varint(s2, 2)
    sizes.append(len(s2) - p3)
    _sec(stream, SEC_ATTR_TYPE, s2)

    var s3 = List[UInt8]()
    _enc_varint(s3, 4)
    _enc_varint(s3, 0)
    _enc_varint(s3, 0)
    _enc_varint(s3, 4)
    for i in range(4):
        _enc_flag(s3, UInt64(sizes[i]), True)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(stream, SEC_IR, s4)

    var arenas = MojocArenas()
    var mat = MojocMaterializer()
    var hdr_opt = detect_active_std_mojoc_header()
    assert_true(hdr_opt is not None)
    var hdr = hdr_opt.value().copy()
    from mo_check.mojoc.materializer import MojocArchive

    var arch = MojocArchive(0, "mem.mojoc", hdr^, stream^)
    mat.archives.append(arch^)

    # Before Target is registered: walk_attr_refs must return False and NOT cache!
    var ok1 = mat.walk_attr_refs(0, 3, True, arenas)
    assert_false(ok1)
    assert_equal(len(mat.visited_attr_types), 0)

    # Register pkg and Target as already-resolved decls -> walk_attr_refs must now succeed and cache!
    var top_scope = arenas.scopes.create_scope(ScopeKind.module_scope)
    var pkg_sym = arenas.interner.intern("pkg")
    var tgt_sym = arenas.interner.intern("Target")
    var pkg_d = arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.package_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.body,
            pkg_sym,
            DeclId.INVALID,
            ModuleId(0),
            top_scope,
            FileSpan.INVALID,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    var tgt_d = arenas.decls.alloc_decl(
        DeclEntry(
            DeclKind.struct_decl,
            DeclOriginSource.mojoc_bytecode,
            DeclResolvedness.signature,
            tgt_sym,
            pkg_d,
            ModuleId(0),
            top_scope,
            FileSpan.INVALID,
            False,
            DiagId.INVALID,
            DeclEntry.INVALID_ARENA_IDX,
            DeclEntry.INVALID_ARENA_IDX,
            0,
        )
    )
    mat.package_by_root_sym[pkg_sym] = pkg_d
    mat.container_ml_sym_table[(pkg_d, tgt_sym)] = tgt_d

    var ok2 = mat.walk_attr_refs(0, 3, True, arenas)
    assert_true(ok2)
    assert_true(len(mat.visited_attr_types) > 0)


def test_mount_validation_and_lazy_active_std_decls() raises:
    var std_path = find_default_std_mojoc_path().value()
    var hdr = detect_active_std_mojoc_header().value().copy()

    var arenas = MojocArenas()
    var mat = MojocMaterializer()
    var arch_idx = mat.load_archive(
        std_path, hdr.mojo_version, hdr.mlir_checksum, False
    )

    # Mount mismatch: mounting root std under a namespace must fail with exact error
    var bad_ns: List[UInt32] = [arenas.interner.intern("my_ns")]
    var std_sym = arenas.interner.intern("std")
    with assert_raises(
        contains="must be imported directly from an import root"
    ):
        _ = mat.validate_and_mount_package(
            arch_idx, ImmSpan(bad_ns), std_sym, ModuleId(0), arenas
        )

    var wrong_sym = arenas.interner.intern("wrong_pkg")
    var empty_ns = List[UInt32]()
    with assert_raises(
        contains="was built to be imported as 'std', not as 'wrong_pkg'"
    ):
        _ = mat.validate_and_mount_package(
            arch_idx, ImmSpan(empty_ns), wrong_sym, ModuleId(0), arenas
        )

    # Valid root mount
    var mounted = mat.validate_and_mount_package(
        arch_idx, ImmSpan(empty_ns), std_sym, ModuleId(0), arenas
    )
    assert_true(mounted.root_decl.is_valid())
    assert_true(mat.closure_trait_decl.is_valid())
    assert_true(len(mat.conversion_thunks) > 0)
    assert_true(len(mat.closure_stubs) > 0)

    # Verify root package starts at signature (lazy, body not materialized yet)
    assert_true(
        arenas.decls.get_entry(mounted.root_decl).resolvedness
        == DeclResolvedness.signature
    )

    # Lazily resolve 13 target std symbols via demangled ScopeArena lookup
    def _check_std_decl(
        mut m: MojocMaterializer,
        mut a: MojocArenas,
        path: List[String],
        expected_kind: DeclKind,
    ) raises:
        var d_opt = m.lookup_user_symbol_path("std", path, a)
        assert_true(d_opt is not None)
        var d = d_opt.value()
        ref entry = a.decls.get_entry(d)
        assert_true(entry.kind == expected_kind)
        assert_true(entry.resolvedness.at_least(DeclResolvedness.signature))
        assert_true(a.decls.has_signature(d))
        assert_true(a.decls.get_signature(d).type_id.is_valid())

    _check_std_decl(mat, arenas, ["simd", "Int"], DeclKind.alias_decl)
    _check_std_decl(mat, arenas, ["simd", "Float64"], DeclKind.alias_decl)
    _check_std_decl(
        mat, arenas, ["builtin", "tuple", "Tuple"], DeclKind.struct_decl
    )
    _check_std_decl(
        mat,
        arenas,
        ["collections", "optional", "Optional"],
        DeclKind.struct_decl,
    )
    _check_std_decl(
        mat, arenas, ["utils", "variant", "Variant"], DeclKind.struct_decl
    )
    _check_std_decl(mat, arenas, ["simd", "SIMD"], DeclKind.struct_decl)
    _check_std_decl(
        mat, arenas, ["collections", "list", "List"], DeclKind.struct_decl
    )
    _check_std_decl(
        mat, arenas, ["collections", "dict", "Dict"], DeclKind.struct_decl
    )
    _check_std_decl(
        mat, arenas, ["collections", "span", "Span"], DeclKind.struct_decl
    )
    _check_std_decl(
        mat, arenas, ["origin", "__init__", "Origin"], DeclKind.struct_decl
    )
    _check_std_decl(
        mat,
        arenas,
        ["builtin", "variadics", "TypeList"],
        DeclKind.struct_decl,
    )
    _check_std_decl(
        mat,
        arenas,
        ["builtin", "variadics", "ParameterList"],
        DeclKind.struct_decl,
    )
    _check_std_decl(
        mat,
        arenas,
        ["builtin", "variadics", "VariadicPack"],
        DeclKind.struct_decl,
    )

    # Check specific properties on Tuple, SIMD, Optional, and Float64 conformances
    var tuple_d = mat.lookup_user_symbol_path(
        "std", ["builtin", "tuple", "Tuple"], arenas
    ).value()
    assert_true(arenas.decls.get_signature(tuple_d).linear_error_msg_sym != 0)
    assert_true(
        arenas.decls.get_signature(tuple_d).type_convention
        == TypeConvention.memory_only
    )

    var simd_d = mat.lookup_user_symbol_path(
        "std", ["simd", "SIMD"], arenas
    ).value()
    assert_true(
        arenas.decls.get_signature(simd_d).type_convention
        == TypeConvention.register_passable_trivial
    )
    # Materialize SIMD body and check child conformances & witness signature-only depth
    mat.materialize_mojoc_body(simd_d, arenas)
    assert_true(len(arenas.conformances.conformances_for_target(simd_d)) > 0)

    # Check that an unmaterialized method on SIMD stays at unparsed/signature (body NOT inflated)
    var simd_body = arenas.decls.get_body(simd_d).copy()
    var found_uninflated_fn = False
    var checked_get_type_name = False
    var checked_to_device = False
    for ci in range(Int(simd_body.child_decls.count)):
        var ch_d = arenas.decls.decl_ids_view(simd_body.child_decls)[ci]
        if arenas.decls.get_entry(ch_d).kind == DeclKind.fn_decl:
            var mname = arenas.interner.resolve(
                arenas.decls.get_entry(ch_d).name_sym
            )
            if mname == "get_type_name":
                mat.resolve_mojoc_signature(ch_d, arenas)
                var fsig = arenas.decls.get_signature(ch_d).copy()
                if case .fn_type(_, ap, ret, midx) = arenas.types.get(
                    fsig.type_id
                ).kind:
                    var meta = arenas.types.fn_metadata(midx)
                    assert_equal(meta.named_out_arg_idx, Int16(0))
                    var apv = arenas.types.fn_param_slice_view(ap)
                    assert_equal(len(apv), 1)
                    assert_true(apv[0].convention == ArgConvention.out)
                    if case .struct_type(rsd, _) = arenas.types.get(ret).kind:
                        assert_true(rsd.is_valid())
                        assert_equal(
                            arenas.interner.resolve(
                                arenas.decls.get_entry(rsd).name_sym
                            ),
                            "String",
                        )
                    else:
                        assert_true(False)
                    checked_get_type_name = True
                else:
                    assert_true(False)
            elif mname == "_to_device_type":
                mat.resolve_mojoc_signature(ch_d, arenas)
                var fsig = arenas.decls.get_signature(ch_d).copy()
                if case .fn_type(tp, ap, _, _) = arenas.types.get(
                    fsig.type_id
                ).kind:
                    var tpv = arenas.types.fn_param_slice_view(tp)
                    assert_equal(len(tpv), 3)
                    assert_equal(len(arenas.types.fn_param_slice_view(ap)), 3)
                    checked_to_device = True
                else:
                    assert_true(False)
            elif (
                arenas.decls.get_entry(ch_d).resolvedness
                != DeclResolvedness.body
            ):
                found_uninflated_fn = True
    assert_true(found_uninflated_fn)
    assert_true(checked_get_type_name)
    assert_true(checked_to_device)

    # Verify Int/Float64/SIMD parameter DeclIds resolved (no DeclId.INVALID poison cache)
    var simd_sig = arenas.decls.get_signature(simd_d).copy()
    var simd_pds = arenas.decls.decl_ids_view(simd_sig.param_decls)
    assert_equal(len(simd_pds), 2)
    for pi in range(len(simd_pds)):
        var ptid = arenas.decls.get_signature(simd_pds[pi]).type_id
        if case .struct_type(psd, _) = arenas.types.get(ptid).kind:
            assert_true(psd.is_valid())
        else:
            assert_true(False)
    for item in mat.archives[0].cache.lowered_types.items():
        if case .struct_type(sd, _) = arenas.types.get(item.value).kind:
            assert_true(sd.is_valid())

    # Verify SIMD & Tuple nominal conformances populated on DeclSignature
    var simd_confs = arenas.decls.conformance_specs_view(simd_sig.conformances)
    assert_true(len(simd_confs) > 0)
    for ci in range(len(simd_confs)):
        assert_true(arenas.traits.get(simd_confs[ci].trait_ref).decl.is_valid())
    var tuple_confs = arenas.decls.conformance_specs_view(
        arenas.decls.get_signature(tuple_d).conformances
    )
    assert_true(len(tuple_confs) > 0)

    # Verify List.append conventions, Optional.or_else constraints, Tuple.deinit_with fn_type
    var list_d = mat.lookup_user_symbol_path(
        "std", ["collections", "list", "List"], arenas
    ).value()
    mat.materialize_mojoc_body(list_d, arenas)
    var list_ch_span = arenas.decls.get_body(list_d).child_decls
    var checked_list_append = False
    for ci in range(Int(list_ch_span.count)):
        var cd = arenas.decls.decl_ids_view(list_ch_span)[ci]
        if (
            arenas.interner.resolve(arenas.decls.get_entry(cd).name_sym)
            == "append"
        ):
            mat.resolve_mojoc_signature(cd, arenas)
            var fsig = arenas.decls.get_signature(cd).copy()
            if case .fn_type(_, ap, _, _) = arenas.types.get(fsig.type_id).kind:
                var apv = arenas.types.fn_param_slice_view(ap)
                if len(apv) == 2:
                    assert_true(apv[0].convention == ArgConvention.mut)
                    assert_true(apv[0].passing == PassingKind.pos_only)
                    assert_true(apv[1].convention == ArgConvention.owned_var)
                    checked_list_append = True
                    break
    assert_true(checked_list_append)

    var opt_d = mat.lookup_user_symbol_path(
        "std", ["collections", "optional", "Optional"], arenas
    ).value()
    mat.materialize_mojoc_body(opt_d, arenas)
    var opt_ch_span = arenas.decls.get_body(opt_d).child_decls
    var checked_or_else = False
    for ci in range(Int(opt_ch_span.count)):
        var cd = arenas.decls.decl_ids_view(opt_ch_span)[ci]
        if (
            arenas.interner.resolve(arenas.decls.get_entry(cd).name_sym)
            == "or_else"
        ):
            mat.resolve_mojoc_signature(cd, arenas)
            var fsig = arenas.decls.get_signature(cd).copy()
            assert_true(
                len(arenas.decls.constraints_view(fsig.where_constraints)) > 0
            )
            checked_or_else = True
            break
    assert_true(checked_or_else)

    mat.materialize_mojoc_body(tuple_d, arenas)
    var tuple_ch_span = arenas.decls.get_body(tuple_d).child_decls
    var checked_deinit_with = False
    for ci in range(Int(tuple_ch_span.count)):
        var cd = arenas.decls.decl_ids_view(tuple_ch_span)[ci]
        if (
            arenas.interner.resolve(arenas.decls.get_entry(cd).name_sym)
            == "deinit_with"
        ):
            mat.resolve_mojoc_signature(cd, arenas)
            var fsig = arenas.decls.get_signature(cd).copy()
            if case .fn_type(_, ap, _, _) = arenas.types.get(fsig.type_id).kind:
                assert_equal(len(arenas.types.fn_param_slice_view(ap)), 2)
                checked_deinit_with = True
                break
    assert_true(checked_deinit_with)

    # Verify GetWitnessAttr demangled alias witness resolution (Fix 2)
    # Materialize triviality/device_type/iterator alias witnesses across SIMD, Tuple, List, Optional
    var gw_count = 0
    var gw_alias_names = List[String]()
    for pi in range(len(arenas.param_exprs.nodes)):
        if case .get_witness(
            _, tref, member_decl, _
        ) = arenas.param_exprs.nodes[pi]:
            gw_count += 1
            var tr_decl = arenas.traits.get(tref).decl
            assert_true(tr_decl.is_valid())
            assert_true(member_decl.is_valid())
            var mname = String(
                arenas.interner.resolve_ref(
                    arenas.decls.get_entry(member_decl).name_sym
                )
            )
            gw_alias_names.append(mname^)
    assert_true(gw_count > 0)
    var saw_del_trivial = False
    var saw_move_trivial = False
    var saw_copy_trivial = False
    var saw_device_type = False
    for gi in range(len(gw_alias_names)):
        var gn = gw_alias_names[gi]
        if (
            gn == "__del__is_trivial"
            or gn == "__unsafe_is_trivially_deinitable"
        ):
            saw_del_trivial = True
        elif (
            gn == "__move_ctor_is_trivial"
            or gn == "__unsafe_is_trivially_movable"
        ):
            saw_move_trivial = True
        elif (
            gn == "__copy_ctor_is_trivial"
            or gn == "__unsafe_is_trivially_copyable"
        ):
            saw_copy_trivial = True
        elif gn == "device_type":
            saw_device_type = True
    assert_true(saw_del_trivial)
    assert_true(saw_move_trivial)
    assert_true(saw_copy_trivial)
    assert_true(saw_device_type)

    # Verify ConformsToTraitAttr trait_intersection, ParamDeclRefAttr non-aliasing,
    # kgen.conformance else_message_sym, and Scalar[bool] logical_and (Fixes 3, 4, 5, 6)
    var list_pds = arenas.decls.decl_ids_view(
        arenas.decls.get_signature(list_d).param_decls
    )
    var opt_pds = arenas.decls.decl_ids_view(
        arenas.decls.get_signature(opt_d).param_decls
    )
    var tuple_pds = arenas.decls.decl_ids_view(
        arenas.decls.get_signature(tuple_d).param_decls
    )
    assert_true(
        len(list_pds) >= 1 and len(opt_pds) >= 1 and len(tuple_pds) >= 1
    )
    assert_true(list_pds[0] != opt_pds[0])

    def _verify_cond_expr(
        arenas: MojocArenas,
        root_pid: ParamExprId,
        allowed_pds: ImmSpan[DeclId, _],
        mut conforms_count: Int,
        mut pd_ref_count: Int,
    ) raises:
        var work: List[ParamExprId] = [root_pid]
        while len(work) > 0:
            var pid = work.pop()
            if not pid.is_valid():
                continue
            match arenas.param_exprs.get(pid):
                case .type_conforms_to_trait(tv, tref):
                    conforms_count += 1
                    assert_true(arenas.traits.get(tref).decl.is_valid())
                    work.append(tv)
                case .param_decl_ref(pd, _):
                    pd_ref_count += 1
                    assert_true(pd.is_valid())
                    var found_pd = False
                    for pi in range(len(allowed_pds)):
                        if allowed_pds[pi] == pd:
                            found_pd = True
                            break
                    assert_true(found_pd)
                case .param_op(_, args_span, _):
                    var args = arenas.param_exprs.args_view(args_span)
                    for ai in range(len(args)):
                        work.append(args[ai])
                case .upcast(inner, _):
                    work.append(inner)
                case .downcast(inner, _):
                    work.append(inner)
                case .unpacked(inner):
                    work.append(inner)
                case _:
                    pass

    def _check_struct_confs(
        arenas: MojocArenas,
        target_d: DeclId,
        expected_pds: ImmSpan[DeclId, _],
        expect_deinit_else: Bool,
    ) raises:
        var cids = arenas.conformances.conformances_for_target(target_d)
        assert_true(len(cids) > 0)
        var conforms_cnt = 0
        var pd_cnt = 0
        var saw_nonempty_else = False
        for ci in range(len(cids)):
            var rec = arenas.conformances.get(cids[ci]).copy()
            assert_true(arenas.traits.get(rec.spec.trait_ref).decl.is_valid())
            if rec.spec.condition.is_valid():
                var cnode = arenas.constraints.get(rec.spec.condition)
                assert_equal(rec.spec.else_message_sym, cnode.else_message_sym)
                if rec.spec.else_message_sym != 0:
                    saw_nonempty_else = True
                _verify_cond_expr(
                    arenas,
                    cnode.proposition,
                    expected_pds,
                    conforms_cnt,
                    pd_cnt,
                )
        assert_true(conforms_cnt > 0)
        assert_true(pd_cnt > 0)
        if expect_deinit_else:
            assert_true(saw_nonempty_else)

    _check_struct_confs(arenas, tuple_d, tuple_pds, True)
    _check_struct_confs(arenas, list_d, list_pds, True)
    _check_struct_confs(arenas, opt_d, opt_pds, False)

    # Verify exact resolved trait names on Tuple, List, and Optional conditional conformances
    # and non-empty canonical_ancestors on inherited traits (no AnyType collapse)
    def _collect_ctt_trait_names(
        arenas: MojocArenas,
        root_pid: ParamExprId,
        mut names: List[String],
    ):
        var work: List[ParamExprId] = [root_pid]
        while len(work) > 0:
            var pid = work.pop()
            if not pid.is_valid():
                continue
            match arenas.param_exprs.get(pid):
                case .type_conforms_to_trait(tv, tref):
                    var td = arenas.traits.get(tref).decl
                    if td.is_valid():
                        names.append(
                            String(
                                arenas.interner.resolve_ref(
                                    arenas.decls.get_entry(td).name_sym
                                )
                            )
                        )
                    work.append(tv)
                case .param_op(_, args_span, _):
                    var args = arenas.param_exprs.args_view(args_span)
                    for ai in range(len(args)):
                        work.append(args[ai])
                case .upcast(inner, _):
                    work.append(inner)
                case .downcast(inner, _):
                    work.append(inner)
                case .unpacked(inner):
                    work.append(inner)
                case _:
                    pass

    def _assert_conf_ctt_contains(
        arenas: MojocArenas,
        target_d: DeclId,
        conf_trait_name: StaticString,
        expected_ctt_trait: StaticString,
    ) raises:
        var cids = arenas.conformances.conformances_for_target(target_d)
        var found_conf = False
        var found_ctt = False
        for ci in range(len(cids)):
            var rec = arenas.conformances.get(cids[ci]).copy()
            var tdecl = arenas.traits.get(rec.spec.trait_ref).decl
            if not tdecl.is_valid():
                continue
            if (
                arenas.interner.resolve_ref(
                    arenas.decls.get_entry(tdecl).name_sym
                )
                == conf_trait_name
            ):
                found_conf = True
                assert_true(rec.spec.condition.is_valid())
                var prop = arenas.constraints.get(
                    rec.spec.condition
                ).proposition
                var names = List[String]()
                _collect_ctt_trait_names(arenas, prop, names)
                for ni in range(len(names)):
                    assert_true(names[ni] != "AnyType")
                    if names[ni] == expected_ctt_trait:
                        found_ctt = True
        assert_true(found_conf)
        assert_true(found_ctt)

    # Tuple conditional conformances exact trait names
    _assert_conf_ctt_contains(arenas, tuple_d, "Comparable", "Comparable")
    _assert_conf_ctt_contains(arenas, tuple_d, "Equatable", "Equatable")
    _assert_conf_ctt_contains(arenas, tuple_d, "Deinitable", "Deinitable")
    _assert_conf_ctt_contains(arenas, tuple_d, "Copyable", "Copyable")
    _assert_conf_ctt_contains(arenas, tuple_d, "Movable", "Movable")
    _assert_conf_ctt_contains(arenas, tuple_d, "Writable", "Writable")
    _assert_conf_ctt_contains(arenas, tuple_d, "Hashable", "Hashable")
    _assert_conf_ctt_contains(arenas, tuple_d, "Defaultable", "Defaultable")
    _assert_conf_ctt_contains(
        arenas, tuple_d, "RegisterPassable", "RegisterPassable"
    )

    # List & Optional conditional conformances exact trait names
    _assert_conf_ctt_contains(arenas, list_d, "Equatable", "Equatable")
    _assert_conf_ctt_contains(arenas, list_d, "Deinitable", "Deinitable")
    _assert_conf_ctt_contains(arenas, list_d, "IterableOwned", "Movable")
    _assert_conf_ctt_contains(arenas, list_d, "IterableOwned", "Deinitable")
    _assert_conf_ctt_contains(arenas, opt_d, "Equatable", "Equatable")
    _assert_conf_ctt_contains(arenas, opt_d, "Deinitable", "Deinitable")
    _assert_conf_ctt_contains(arenas, opt_d, "DevicePassable", "DevicePassable")

    # Verify Tuple's Comparable ConformanceSpec.trait_ref has canonical_ancestors >= 2 (Equatable, AnyType)
    # and inherited traits (RegisterPassable, Copyable, ImplicitlyCopyable) have len(canonical_ancestors) > 0
    var tuple_sig_confs = arenas.decls.conformance_specs_view(
        arenas.decls.get_signature(tuple_d).conformances
    )
    var checked_tuple_cmp_anc = False
    for ci in range(len(tuple_sig_confs)):
        var tref = tuple_sig_confs[ci].trait_ref
        var tdecl = arenas.traits.get(tref).decl
        var tname = String(
            arenas.interner.resolve_ref(arenas.decls.get_entry(tdecl).name_sym)
        )
        var anc = arenas.traits.snapshot_canonical_ancestors(tref)
        if tname == "Comparable":
            assert_true(len(anc) >= 2)
            var saw_eq_anc = False
            var saw_any_anc = False
            for ai in range(len(anc)):
                var ad = arenas.traits.get(anc[ai]).decl
                var aname = arenas.interner.resolve_ref(
                    arenas.decls.get_entry(ad).name_sym
                )
                if aname == "Equatable":
                    saw_eq_anc = True
                elif aname == "AnyType":
                    saw_any_anc = True
            assert_true(saw_eq_anc)
            assert_true(saw_any_anc)
            checked_tuple_cmp_anc = True
        elif (
            tname == "RegisterPassable"
            or tname == "Copyable"
            or tname == "ImplicitlyCopyable"
        ):
            assert_true(len(anc) > 0)
    assert_true(checked_tuple_cmp_anc)

    # Materialize Variant, Dict, Span, TypeList and verify downcast/upcast/is_refined_type
    # nodes do NOT collapse to AnyType when targeting non-AnyType traits
    var extra_paths: List[List[String]] = [
        ["utils", "variant", "Variant"],
        ["collections", "dict", "Dict"],
        ["collections", "span", "Span"],
        ["builtin", "variadics", "TypeList"],
    ]
    for epi in range(len(extra_paths)):
        var ed = mat.lookup_user_symbol_path(
            "std", extra_paths[epi], arenas
        ).value()
        mat.materialize_mojoc_body(ed, arenas)
        var ech_view = arenas.decls.decl_ids_view(
            arenas.decls.get_body(ed).child_decls
        )
        var ech = List[DeclId](capacity=len(ech_view))
        for ci in range(len(ech_view)):
            ech.append(ech_view[ci])
        for ci in range(len(ech)):
            mat.resolve_mojoc_signature(ech[ci], arenas)

    var downcast_cnt = 0
    var downcast_non_anytype_cnt = 0
    var upcast_anytype_cnt = 0
    var multi_leaf_rebind_cnt = 0
    for pi in range(len(arenas.param_exprs.nodes)):
        match arenas.param_exprs.nodes[pi]:
            case .downcast(_, tr):
                downcast_cnt += 1
                var td = arenas.traits.get(tr).decl
                assert_true(td.is_valid())
                var tn = arenas.interner.resolve_ref(
                    arenas.decls.get_entry(td).name_sym
                )
                assert_true(tn != "AnyType")
                downcast_non_anytype_cnt += 1
            case .upcast(_, tr):
                var td = arenas.traits.get(tr).decl
                assert_true(td.is_valid())
                var tn = arenas.interner.resolve_ref(
                    arenas.decls.get_entry(td).name_sym
                )
                if tn == "AnyType":
                    upcast_anytype_cnt += 1
            case .param_op(opc, _, res_tid):
                if opc == ParamOpCode.rebind:
                    if case .trait_intersection(tspan) = arenas.types.get(
                        res_tid
                    ).kind:
                        var view = arenas.types.trait_ref_slice_view(tspan)
                        assert_true(len(view) > 1)
                        for vi in range(len(view)):
                            var td = arenas.traits.get(view[vi]).decl
                            assert_true(td.is_valid())
                        multi_leaf_rebind_cnt += 1
            case .is_refined_type(_, tr):
                var td = arenas.traits.get(tr).decl
                assert_true(td.is_valid())
            case _:
                pass
    assert_true(downcast_cnt > 0)
    assert_equal(downcast_cnt, downcast_non_anytype_cnt)
    assert_true(upcast_anytype_cnt > 0)
    assert_true(multi_leaf_rebind_cnt > 0)

    # Zero invalid TraitRefs in TraitRefArena (e.g., ParamListType upcast uses rebind)
    for ti in range(Int(arenas.traits.count())):
        var tr = TraitRefId(UInt32(ti))
        assert_true(arenas.traits.get(tr).decl.is_valid())

    # Verify Optional.DevicePassable uses logical_and (not bit_and) on Scalar[bool]
    var opt_cids = arenas.conformances.conformances_for_target(opt_d)
    var saw_opt_device_passable_and = False
    for ci in range(len(opt_cids)):
        var rec = arenas.conformances.get(opt_cids[ci]).copy()
        var tdecl = arenas.traits.get(rec.spec.trait_ref).decl
        if (
            tdecl.is_valid()
            and arenas.interner.resolve_ref(
                arenas.decls.get_entry(tdecl).name_sym
            )
            == "DevicePassable"
            and rec.spec.condition.is_valid()
        ):
            var prop = arenas.constraints.get(rec.spec.condition).proposition
            if case .param_op(opc, _, _) = arenas.param_exprs.get(prop):
                assert_true(opc == ParamOpCode.logical_and)
                saw_opt_device_passable_and = True
    assert_true(saw_opt_device_passable_and)

    # Verify zero fallback #kgen.tag_ / #lit.tag_ / #pop.tag_ / #builtin.tag_ / #dialect_ / !dialect_ strings in interner
    for si in range(Int(arenas.interner.count())):
        var s = arenas.interner.resolve(UInt32(si))
        assert_false(s.startswith("#kgen.tag_"))
        assert_false(s.startswith("#lit.tag_"))
        assert_false(s.startswith("#pop.tag_"))
        assert_false(s.startswith("#builtin.tag_"))
        assert_false(s.startswith("#interp.tag_"))
        assert_false(s.startswith("#M.tag_"))
        assert_false(s.startswith("#dialect_"))
        assert_false(s.startswith("!kgen.tag_"))
        assert_false(s.startswith("!lit.tag_"))
        assert_false(s.startswith("!pop.tag_"))
        assert_false(s.startswith("!builtin.tag_"))
        assert_false(s.startswith("!co.tag_"))
        assert_false(s.startswith("!M.tag_"))
        assert_false(s.startswith("!dialect_"))


def test_namespace_mount_and_extension_decl_materialization() raises:
    var stream = List[UInt8]()
    stream.append(UInt8(ord("M")))
    stream.append(UInt8(ord("L")))
    stream.append(0xEF)
    stream.append(UInt8(ord("R")))
    _enc_varint(stream, 6)
    _cstr(stream, "MLIR24.0.0git")

    var strs: List[String] = [
        "builtin",
        "module",
        "lit",
        "package",
        "file_module",
        "struct.decl",
        "extension.decl",
        "ns",
        "pkg",
        "mod",
        "Foo",
        "__extension_Foo",
    ]
    var s0 = List[UInt8]()
    _enc_varint(s0, UInt64(len(strs)))
    for i in range(len(strs) - 1, -1, -1):
        _enc_varint(s0, UInt64(strs[i].byte_length() + 1))
    for i in range(len(strs)):
        _cstr(s0, strs[i])
    _sec(stream, SEC_STRING, s0)

    # Dialects: 0=builtin(module), 1=lit(package, file_module, struct.decl, extension.decl)
    var s1 = List[UInt8]()
    _enc_varint(s1, 2)
    _enc_flag(s1, 0, False)  # builtin
    _enc_flag(s1, 2, False)  # lit
    _enc_varint(s1, 5)
    _enc_varint(s1, 0)
    _enc_varint(s1, 1)
    _enc_flag(s1, 1, True)  # 0: builtin.module
    _enc_varint(s1, 1)
    _enc_varint(s1, 4)
    _enc_flag(s1, 3, True)  # 1: lit.package
    _enc_flag(s1, 4, True)  # 2: lit.file_module
    _enc_flag(s1, 5, True)  # 3: lit.struct.decl
    _enc_flag(s1, 6, True)  # 4: lit.extension.decl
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

    # a0: builtin StringAttr("ns")
    var b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 7)
    var a0 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a1: builtin StringAttr("pkg")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 8)
    var a1 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a2: builtin StringAttr("mod")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 9)
    var a2 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a3: builtin StringAttr("Foo")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 10)
    var a3 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a4: builtin StringAttr("__extension_Foo")
    b = List[UInt8]()
    _enc_varint(b, 2)
    _enc_varint(b, 11)
    var a4 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a5: builtin ArrayAttr([])
    b = List[UInt8]()
    _enc_varint(b, 0)
    _enc_varint(b, 0)
    var a5 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a6: builtin TypeAttr(t0 = !lit.trait<>)
    b = List[UInt8]()
    _enc_varint(b, 6)
    _enc_varint(b, 0)
    var a6 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a7: builtin TypeAttr(t1 = !lit.type_signature<>)
    b = List[UInt8]()
    _enc_varint(b, 6)
    _enc_varint(b, 1)
    var a7 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a8: builtin UnitAttr (tag 7, used for isNamespace=True)
    b = List[UInt8]()
    _enc_varint(b, 7)
    var a8 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a9..a11: FlatSymbolRefAttr for pkg, mod, Foo
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a1))
    var a9 = _add_a(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a2))
    var a10 = _add_a(attr_blobs, attr_dialects, 0, b)
    b = List[UInt8]()
    _enc_varint(b, 4)
    _enc_varint(b, UInt64(a3))
    var a11 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a12: SymbolRefAttr(@ns::@pkg::@mod::@Foo)
    b = List[UInt8]()
    _enc_varint(b, 5)
    _enc_varint(b, UInt64(a0))
    _enc_varint(b, 3)
    _enc_varint(b, UInt64(a9))
    _enc_varint(b, UInt64(a10))
    _enc_varint(b, UInt64(a11))
    var a12 = _add_a(attr_blobs, attr_dialects, 0, b)
    # a13: kgen/UnknownLoc? Use builtin CallSiteLoc? No, UnknownLoc (tag 15)
    b = List[UInt8]()
    _enc_varint(b, 15)
    var a_loc = _add_a(attr_blobs, attr_dialects, 0, b)

    # t0: lit.TraitType([], []) (tag 5)
    var t0 = List[UInt8]()
    _enc_varint(t0, 5)
    _enc_varint(t0, 0)
    _enc_varint(t0, 0)
    # t1: lit.TypeSignatureType([], opt pog=a5? Wait pog must be PogListAttr or 0)
    # Use asm string for t1? No, lit.TypeSignatureType(pt=[], pog=a14 PogListAttr)
    # Actually add a14 = kgen? No kgen dialect here; just encode !lit.type_signature as ASM or add kgen!
    # Wait: t1 as builtin NoneType (tag 12) works cleanly for TypeAttr a7!
    var t1 = List[UInt8]()
    _enc_varint(t1, 12)

    var s2 = List[UInt8]()
    var s3 = List[UInt8]()
    _enc_varint(s3, UInt64(len(attr_blobs)))
    _enc_varint(s3, 2)
    for ai in range(len(attr_blobs)):
        _enc_varint(s3, UInt64(attr_dialects[ai]))
        _enc_varint(s3, 1)
        _enc_flag(s3, UInt64(len(attr_blobs[ai])), True)
        for j in range(len(attr_blobs[ai])):
            s2.append(attr_blobs[ai][j])
    _enc_varint(s3, 1)  # lit
    _enc_varint(s3, 1)
    _enc_flag(s3, UInt64(len(t0)), True)
    for j in range(len(t0)):
        s2.append(t0[j])
    _enc_varint(s3, 0)  # builtin
    _enc_varint(s3, 1)
    _enc_flag(s3, UInt64(len(t1)), True)
    for j in range(len(t1)):
        s2.append(t1[j])
    _sec(stream, SEC_ATTR_TYPE, s2)
    _sec(stream, SEC_ATTR_TYPE_OFFSET, s3)

    # Properties (SEC_PROPERTIES):
    # p0: lit.package("ns", is_namespace=a8)
    var p0 = List[UInt8]()
    _enc_flag(p0, 0, False)  # deps
    _enc_flag(p0, 0, False)  # doc
    _enc_flag(p0, 0, False)  # ext_bc
    _enc_flag(p0, UInt64(a8), True)  # is_ns
    _enc_varint(p0, UInt64(a0))  # sym_name="ns"
    _enc_flag(p0, 0, False)  # vis

    # p1: lit.package("pkg", is_namespace=None)
    var p1 = List[UInt8]()
    _enc_flag(p1, 0, False)
    _enc_flag(p1, 0, False)
    _enc_flag(p1, 0, False)
    _enc_flag(p1, 0, False)
    _enc_varint(p1, UInt64(a1))  # sym_name="pkg"
    _enc_flag(p1, 0, False)

    # p2: lit.file_module("mod")
    var p2 = List[UInt8]()
    _enc_flag(p2, 0, False)  # doc
    _enc_varint(p2, UInt64(a2))  # sym_name="mod"
    _enc_flag(p2, 0, False)  # vis

    # p3: lit.struct.decl("Foo")
    var p3 = List[UInt8]()
    _enc_flag(p3, 0, False)  # annotations
    _enc_varint(p3, UInt64(a6))  # canonical_trait
    _enc_flag(p3, 0, False)  # closure_thunk_key
    _enc_flag(p3, 0, False)  # copy_init
    _enc_varint(p3, UInt64(a5))  # decorators
    _enc_flag(p3, 0, False)  # deprecation_info
    _enc_flag(p3, 0, False)  # doc_string
    _enc_flag(p3, 0, False)  # has_stable
    _enc_flag(p3, 0, False)  # is_enum
    _enc_flag(p3, 0, False)  # is_union
    _enc_flag(p3, 0, False)  # linear_msg
    _enc_flag(p3, 0, False)  # min_align
    _enc_flag(p3, 0, False)  # move_init
    _enc_flag(p3, 0, False)  # nonmat_target
    _enc_varint(p3, UInt64(a5))  # params
    _enc_flag(p3, 0, False)  # reg_pass_constraint
    _enc_varint(p3, UInt64(a7))  # signature
    _enc_flag(p3, 0, False)  # source_name
    _enc_flag(p3, 0, False)  # stable_since
    _enc_varint(p3, UInt64(a3))  # sym_name="Foo"
    _enc_flag(p3, 0, False)  # sym_visibility
    _enc_flag(p3, 0, False)  # synthetic
    _enc_flag(p3, 0, False)  # transparent_wrapper
    _enc_flag(p3, 0, False)  # unavail
    _enc_varint(p3, 0)  # convention=0

    # p4: lit.extension.decl("__extension_Foo", target_struct=a12, target_struct_name=a3)
    var p4 = List[UInt8]()
    _enc_flag(p4, UInt64(a6), True)  # canonical_trait
    _enc_flag(p4, 0, False)  # immediate_parents
    _enc_varint(p4, UInt64(a5))  # params
    _enc_varint(p4, UInt64(a7))  # signature
    _enc_varint(p4, UInt64(a4))  # sym_name="__extension_Foo"
    _enc_flag(p4, 0, False)  # sym_visibility
    _enc_flag(p4, UInt64(a12), True)  # target_struct=@ns::@pkg::@mod::@Foo
    _enc_flag(p4, UInt64(a3), True)  # target_struct_name="Foo"

    var props_list: List[List[UInt8]] = [p0^, p1^, p2^, p3^, p4^]
    var s8 = List[UInt8]()
    _enc_varint(s8, UInt64(len(props_list)))
    for pi in range(len(props_list)):
        _enc_varint(s8, UInt64(len(props_list[pi])))
        for j in range(len(props_list[pi])):
            s8.append(props_list[pi][j])
    _sec(stream, SEC_PROPERTIES, s8)

    # Nested isolated regions bottom-up:
    # Foo & Extension regions (empty)
    var empty_iso = List[UInt8]()
    _enc_varint(empty_iso, 1)  # 1 block
    _enc_varint(empty_iso, 0)  # 0 values
    _enc_flag(empty_iso, 0, False)  # 0 ops

    # mod region -> Foo, Extension
    var mod_reg = List[UInt8]()
    _enc_varint(mod_reg, 1)
    _enc_varint(mod_reg, 0)
    _enc_flag(mod_reg, 2, False)  # 2 ops
    # op 3: lit.struct.decl
    _enc_varint(mod_reg, 3)
    mod_reg.append(OP_HAS_PROPERTIES | OP_HAS_INLINE_REGIONS)
    _enc_varint(mod_reg, UInt64(a_loc))
    _enc_varint(mod_reg, 3)  # p3
    _enc_flag(mod_reg, 1, True)
    _sec(mod_reg, SEC_IR, empty_iso)
    # op 4: lit.extension.decl
    _enc_varint(mod_reg, 4)
    mod_reg.append(OP_HAS_PROPERTIES | OP_HAS_INLINE_REGIONS)
    _enc_varint(mod_reg, UInt64(a_loc))
    _enc_varint(mod_reg, 4)  # p4
    _enc_flag(mod_reg, 1, True)
    _sec(mod_reg, SEC_IR, empty_iso)

    # pkg region -> mod
    var pkg_reg = List[UInt8]()
    _enc_varint(pkg_reg, 1)
    _enc_varint(pkg_reg, 0)
    _enc_flag(pkg_reg, 1, False)  # 1 op
    _enc_varint(pkg_reg, 2)  # lit.file_module
    pkg_reg.append(OP_HAS_PROPERTIES | OP_HAS_INLINE_REGIONS)
    _enc_varint(pkg_reg, UInt64(a_loc))
    _enc_varint(pkg_reg, 2)  # p2
    _enc_flag(pkg_reg, 1, True)
    _sec(pkg_reg, SEC_IR, mod_reg)

    # ns region -> pkg
    var ns_reg = List[UInt8]()
    _enc_varint(ns_reg, 1)
    _enc_varint(ns_reg, 0)
    _enc_flag(ns_reg, 1, False)  # 1 op
    _enc_varint(ns_reg, 1)  # lit.package("pkg")
    ns_reg.append(OP_HAS_PROPERTIES | OP_HAS_INLINE_REGIONS)
    _enc_varint(ns_reg, UInt64(a_loc))
    _enc_varint(ns_reg, 1)  # p1
    _enc_flag(ns_reg, 1, True)
    _sec(ns_reg, SEC_IR, pkg_reg)

    # module region -> ns
    var root_mod_reg = List[UInt8]()
    _enc_varint(root_mod_reg, 1)
    _enc_varint(root_mod_reg, 0)
    _enc_flag(root_mod_reg, 1, False)
    _enc_varint(root_mod_reg, 1)  # lit.package("ns")
    root_mod_reg.append(OP_HAS_PROPERTIES | OP_HAS_INLINE_REGIONS)
    _enc_varint(root_mod_reg, UInt64(a_loc))
    _enc_varint(root_mod_reg, 0)  # p0
    _enc_flag(root_mod_reg, 1, True)
    _sec(root_mod_reg, SEC_IR, ns_reg)

    # top block -> builtin.module
    var s4 = List[UInt8]()
    _enc_flag(s4, 1, False)  # 1 op
    _enc_varint(s4, 0)  # builtin.module
    s4.append(OP_HAS_INLINE_REGIONS)
    _enc_varint(s4, UInt64(a_loc))
    _enc_flag(s4, 1, True)  # is_isolated=True
    _sec(s4, SEC_IR, root_mod_reg)
    _sec(stream, SEC_IR, s4)

    var arenas = MojocArenas()
    var mat = MojocMaterializer()
    var syn_hdr = MPKGHeader(
        2,
        MojoVersion(1, 3, 0, ""),
        MojoVersion(26, 8, 0, ""),
        "0",
        UInt64(len(stream)),
        120,
    )
    var arch = MojocArchive(0, "mem_ns.mojoc", syn_hdr^, stream^)
    mat.archives.append(arch^)
    var arch_idx = UInt16(0)

    var ns_sym = arenas.interner.intern("ns")
    var pkg_sym = arenas.interner.intern("pkg")
    var mount_ns: List[UInt32] = [ns_sym]
    var mounted = mat.validate_and_mount_package(
        arch_idx, ImmSpan(mount_ns), pkg_sym, ModuleId(0), arenas
    )
    assert_true(mounted.root_decl.is_valid())
    assert_true(ns_sym in mat.package_by_root_sym)
    assert_false(pkg_sym in mat.package_by_root_sym)

    # Lookup @ns::@pkg::@mod::@Foo through mounted namespace root
    var mod_sym = arenas.interner.intern("mod")
    var foo_sym = arenas.interner.intern("Foo")
    var foo_parts: List[UInt32] = [ns_sym, pkg_sym, mod_sym, foo_sym]
    var foo_opt = mat.lookup_symbol_path(ImmSpan(foo_parts), arenas)
    assert_true(foo_opt is not None)
    var foo_decl = foo_opt.value()

    var mod_parts: List[UInt32] = [ns_sym, pkg_sym, mod_sym]
    var mod_decl = mat.lookup_symbol_path(ImmSpan(mod_parts), arenas).value()
    var mod_scope = arenas.decls.get_signature(mod_decl).members_scope

    # Verify extension_table keyed under "extension:Foo" & ScopeArena NOT polluted with raw "__extension_Foo"
    var ext_user_sym = arenas.interner.intern("extension:Foo")
    var ext_raw_sym = arenas.interner.intern("__extension_Foo")
    assert_true((mod_decl, ext_user_sym) in mat.extension_table)
    assert_equal(len(mat.extension_table[(mod_decl, ext_user_sym)]), 1)
    var ext_decl = mat.extension_table[(mod_decl, ext_user_sym)][0]
    assert_equal(len(arenas.scopes.lookup_local(mod_scope, ext_user_sym)), 1)
    assert_equal(len(arenas.scopes.lookup_local(mod_scope, ext_raw_sym)), 0)

    # Verify extension signature resolves targetStruct (@ns::@pkg::@mod::@Foo) to meta_type(struct_type(foo_decl, ...))
    mat.resolve_mojoc_signature(ext_decl, arenas)
    var ext_sig = arenas.decls.get_signature(ext_decl).copy()
    if case .meta_type(inner_st) = arenas.types.get(ext_sig.type_id).kind:
        if case .struct_type(target_sd, _) = arenas.types.get(inner_st).kind:
            assert_equal(target_sd, foo_decl)
        else:
            assert_true(False)
    else:
        assert_true(False)


def _sort_strings(mut items: List[String]):
    for i in range(1, len(items)):
        var key = items[i]
        var j = i - 1
        while j >= 0 and items[j] > key:
            items[j + 1] = items[j]
            j -= 1
        items[j + 1] = key


def _join_strings(items: List[String], sep: StaticString) -> String:
    var out = String("")
    for i in range(len(items)):
        if i > 0:
            out += sep
        out += items[i]
    return out^


def _trait_name_str(arenas: MojocArenas, tref: TraitRefId) -> String:
    if not tref.is_valid():
        return "<invalid_tref>"
    var td = arenas.traits.get(tref).decl
    if not td.is_valid():
        return "<invalid_decl>"
    return String(
        arenas.interner.resolve_ref(arenas.decls.get_entry(td).name_sym)
    )


def _norm_type_str(arenas: MojocArenas, tid: TypeId, depth: Int = 0) -> String:
    if not tid.is_valid():
        return "<invalid_type>"
    if depth > 6:
        return "<deep_type>"
    match arenas.types.get(tid).kind:
        case .trait_type(tr):
            return String(t"tr:{_trait_name_str(arenas, tr)}")
        case .trait_intersection(span):
            var view = arenas.types.trait_ref_slice_view(span)
            var names = List[String](capacity=len(view))
            for i in range(len(view)):
                names.append(_trait_name_str(arenas, view[i]))
            _sort_strings(names)
            return String(t"ti:({_join_strings(names, '&')})")
        case .struct_type(sd, _):
            if not sd.is_valid():
                return "st:<invalid>"
            return String(
                t"st:{arenas.interner.resolve_ref(arenas.decls.get_entry(sd).name_sym)}"
            )
        case .meta_type(inner):
            return String(t"meta({_norm_type_str(arenas, inner, depth + 1)})")
        case .param_decl_type(pd):
            if not pd.is_valid():
                return "pdt:<invalid>"
            return String(
                t"pdt:{arenas.interner.resolve_ref(arenas.decls.get_entry(pd).name_sym)}"
            )
        case .param_index_type(d, i):
            return String(t"pit:{d}:{i}")
        case .mlir_opaque_type(sym):
            return String(t"opq:{arenas.interner.resolve_ref(sym)}")
        case .pointer_type(elem, addr, nn):
            return String(
                t"ptr({_norm_type_str(arenas, elem, depth + 1)},{addr},{nn})"
            )
        case _:
            return String("tk_other")


def _collect_assoc_bool_operands(
    arenas: MojocArenas,
    pid: ParamExprId,
    target_opc: ParamOpCode,
    mut out: List[String],
    depth: Int,
):
    if depth <= 12 and pid.is_valid():
        if case .param_op(opc, args_span, _) = arenas.param_exprs.get(pid):
            if opc == target_opc:
                var args = arenas.param_exprs.args_view(args_span)
                for i in range(len(args)):
                    _collect_assoc_bool_operands(
                        arenas, args[i], target_opc, out, depth + 1
                    )
                return
    out.append(_norm_expr_str(arenas, pid, depth + 1))


def _norm_expr_str(
    arenas: MojocArenas, pid: ParamExprId, depth: Int = 0
) -> String:
    if not pid.is_valid():
        return "<invalid_pid>"
    if depth > 10:
        return "<deep_expr>"
    match arenas.param_exprs.get(pid):
        case .value(pv):
            match pv:
                case .type_val(tid):
                    return _norm_type_str(arenas, tid, depth + 1)
                case .int_val(iv, _):
                    return String(t"i:{iv}")
                case .bool_val(bv):
                    return String(t"b:{bv}")
                case .string_val(sym):
                    return String(t"s:{arenas.interner.resolve_ref(sym)}")
                case .dtype_val(dt):
                    return String(t"dt:{dt}")
                case .mem_ref_val(slot, tid):
                    return String(
                        t"mr:{slot}:{_norm_type_str(arenas, tid, depth + 1)}"
                    )
                case .none_val():
                    return "none"
                case _:
                    return "pv_other"
        case .param_decl_ref(pd, _):
            if not pd.is_valid():
                return "pd:<invalid>"
            return String(
                t"pd:{arenas.interner.resolve_ref(arenas.decls.get_entry(pd).name_sym)}"
            )
        case .param_index_ref(d, i, _):
            return String(t"pi:{d}:{i}")
        case .type_conforms_to_trait(tv, tr):
            return String(
                t"ctt({_norm_expr_str(arenas, tv, depth + 1)},{_trait_name_str(arenas, tr)})"
            )
        case .upcast(inp, tr):
            return String(
                t"up({_norm_expr_str(arenas, inp, depth + 1)},{_trait_name_str(arenas, tr)})"
            )
        case .downcast(inp, tr):
            return String(
                t"dn({_norm_expr_str(arenas, inp, depth + 1)},{_trait_name_str(arenas, tr)})"
            )
        case .unpacked(inner):
            return String(t"unp({_norm_expr_str(arenas, inner, depth + 1)})")
        case .param_op(opc, args_span, tid):
            if opc == ParamOpCode.logical_and or opc == ParamOpCode.logical_or:
                var flat = List[String]()
                _collect_assoc_bool_operands(arenas, pid, opc, flat, depth)
                _sort_strings(flat)
                return String(
                    t"op({opc},[{_join_strings(flat, ',')}],{_norm_type_str(arenas, tid, depth + 1)})"
                )
            var args = arenas.param_exprs.args_view(args_span)
            var arg_strs = List[String](capacity=len(args))
            for i in range(len(args)):
                arg_strs.append(_norm_expr_str(arenas, args[i], depth + 1))
            return String(
                t"op({opc},[{_join_strings(arg_strs, ',')}],{_norm_type_str(arenas, tid, depth + 1)})"
            )
        case _:
            return "pe_other"


def _collect_std_permutation_fingerprint(
    std_path: String, order_kind: Int
) raises -> Tuple[String, Int, Int]:
    """Resolve active std.mojoc in a chosen order and return a canonical IR fingerprint.
    """
    var arenas = MojocArenas()
    var mat = MojocMaterializer()
    var hdr_opt = detect_active_std_mojoc_header()
    assert_true(hdr_opt is not None)
    var hdr = hdr_opt.value().copy()
    var arch_idx = mat.load_archive(
        std_path, hdr.mojo_version, hdr.mlir_checksum, False
    )
    var std_sym = arenas.interner.intern("std")
    var empty_ns = List[UInt32]()
    _ = mat.validate_and_mount_package(
        arch_idx, ImmSpan(empty_ns), std_sym, ModuleId(0), arenas
    )

    var trait_paths: List[List[String]] = [
        ["traits", "anytype", "AnyType"],
        ["builtin", "comparable", "Equatable"],
        ["builtin", "comparable", "Comparable"],
        ["traits", "movable", "Movable"],
        ["traits", "copyable", "Copyable"],
        ["traits", "deinitable", "Deinitable"],
    ]
    var struct_paths: List[List[String]] = [
        ["builtin", "tuple", "Tuple"],
        ["collections", "list", "List"],
        ["collections", "optional", "Optional"],
        ["utils", "variant", "Variant"],
        ["collections", "dict", "Dict"],
        ["collections", "span", "Span"],
        ["simd", "SIMD"],
        ["builtin", "variadics", "TypeList"],
        ["builtin", "variadics", "ParameterList"],
        ["builtin", "variadics", "VariadicPack"],
    ]

    if order_kind == 0:
        # Order 0: Tuple first, then remaining structs
        pass
    elif order_kind == 1:
        # Order 1: AnyType / Equatable / Comparable / Movable / Copyable / Deinitable first
        for ti in range(len(trait_paths)):
            var td = mat.lookup_user_symbol_path(
                "std", trait_paths[ti], arenas
            ).value()
            mat.resolve_mojoc_signature(td, arenas)
    elif order_kind == 2:
        # Order 2: ##__mojo_closure__## first, then Variadics, then collections
        assert_true(mat.closure_trait_decl.is_valid())
        mat.resolve_mojoc_signature(mat.closure_trait_decl, arenas)
        struct_paths = [
            ["builtin", "variadics", "TypeList"],
            ["builtin", "variadics", "ParameterList"],
            ["builtin", "variadics", "VariadicPack"],
            ["builtin", "tuple", "Tuple"],
            ["collections", "dict", "Dict"],
            ["collections", "list", "List"],
            ["collections", "optional", "Optional"],
            ["utils", "variant", "Variant"],
            ["collections", "span", "Span"],
            ["simd", "SIMD"],
        ]
    else:
        # Order 3: List / Optional / Variant / Dict first
        struct_paths = [
            ["collections", "list", "List"],
            ["collections", "optional", "Optional"],
            ["utils", "variant", "Variant"],
            ["collections", "dict", "Dict"],
            ["collections", "span", "Span"],
            ["simd", "SIMD"],
            ["builtin", "variadics", "TypeList"],
            ["builtin", "variadics", "ParameterList"],
            ["builtin", "variadics", "VariadicPack"],
            ["builtin", "tuple", "Tuple"],
        ]

    var struct_fps = List[String]()
    var cast_fps = List[String]()
    var multi_leaf_rebind_cnt = 0

    for si in range(len(struct_paths)):
        var sd = mat.lookup_user_symbol_path(
            "std", struct_paths[si], arenas
        ).value()
        mat.materialize_mojoc_body(sd, arenas)
        var sname = String(
            arenas.interner.resolve_ref(arenas.decls.get_entry(sd).name_sym)
        )
        var ch_view = arenas.decls.decl_ids_view(
            arenas.decls.get_body(sd).child_decls
        )
        var ch = List[DeclId](capacity=len(ch_view))
        for ci in range(len(ch_view)):
            ch.append(ch_view[ci])
        for ci in range(len(ch)):
            mat.resolve_mojoc_signature(ch[ci], arenas)

        var sig_confs = arenas.decls.conformance_specs_view(
            arenas.decls.get_signature(sd).conformances
        )
        var conf_strs = List[String](capacity=len(sig_confs))
        for ci in range(len(sig_confs)):
            var spec = sig_confs[ci]
            var tname = _trait_name_str(arenas, spec.trait_ref)
            var anc = arenas.traits.snapshot_canonical_ancestors(spec.trait_ref)
            var anc_names = List[String](capacity=len(anc))
            for ai in range(len(anc)):
                anc_names.append(_trait_name_str(arenas, anc[ai]))
            _sort_strings(anc_names)
            var cond_s = String("True")
            if spec.condition.is_valid():
                cond_s = _norm_expr_str(
                    arenas, arenas.constraints.get(spec.condition).proposition
                )
            conf_strs.append(
                String(
                    t"{tname}|anc=[{_join_strings(anc_names, ',')}]|cond={cond_s}"
                )
            )
        _sort_strings(conf_strs)
        struct_fps.append(
            String(t"{sname}:{{{_join_strings(conf_strs, ';')}}}")
        )

    # Check coroutine type lowering on std.builtin._coroutine.AnyCoroutine too
    var coro_d = mat.lookup_user_symbol_path(
        "std", ["builtin", "_coroutine", "AnyCoroutine"], arenas
    ).value()
    mat.resolve_mojoc_signature(coro_d, arenas)

    # Also ensure ##__mojo_closure__## is resolved in all orders and valid
    mat.resolve_mojoc_signature(mat.closure_trait_decl, arenas)

    for ti in range(Int(arenas.traits.count())):
        assert_true(arenas.traits.get(TraitRefId(UInt32(ti))).decl.is_valid())

    for pi in range(len(arenas.param_exprs.nodes)):
        match arenas.param_exprs.nodes[pi]:
            case .upcast(_, tr):
                cast_fps.append(String(t"up:{_trait_name_str(arenas, tr)}"))
            case .downcast(_, tr):
                cast_fps.append(String(t"dn:{_trait_name_str(arenas, tr)}"))
            case .param_op(opc, _, res_tid):
                if opc == ParamOpCode.rebind:
                    if case .trait_intersection(tspan) = arenas.types.get(
                        res_tid
                    ).kind:
                        var view = arenas.types.trait_ref_slice_view(tspan)
                        assert_true(len(view) > 1)
                        multi_leaf_rebind_cnt += 1
                        cast_fps.append(
                            String(t"rb:{_norm_type_str(arenas, res_tid)}")
                        )
            case _:
                pass

    for si in range(Int(arenas.interner.count())):
        var s = arenas.interner.resolve(UInt32(si))
        assert_false(s.startswith("#dialect_"))
        assert_false(s.startswith("!dialect_"))

    _sort_strings(struct_fps)
    _sort_strings(cast_fps)
    var fp = String(
        t"structs=[{_join_strings(struct_fps, '||')}]##casts=[{_join_strings(cast_fps, '||')}]"
    )
    return (fp^, multi_leaf_rebind_cnt, Int(arenas.traits.count()))


def test_std_mojoc_resolution_order_permutation_invariance() raises:
    var std_opt = find_default_std_mojoc_path()
    assert_true(std_opt is not None)
    var std_path = std_opt.value()

    var base_fp: String
    var base_rb: Int
    var base_tc: Int
    base_fp, base_rb, base_tc = _collect_std_permutation_fingerprint(
        std_path, 0
    )
    assert_true(base_rb > 0)
    assert_true(base_tc > 0)

    for order in range(1, 4):
        var fp: String
        var rb: Int
        var tc: Int
        fp, rb, tc = _collect_std_permutation_fingerprint(std_path, order)
        assert_equal(rb, base_rb)
        assert_equal(tc, base_tc)
        assert_equal(fp, base_fp)


def test_mojoc_op_kind_size_and_live_std_classification() raises:
    assert_equal(size_of[MojocOpKind](), 1)
    assert_true(
        classify_mojoc_op_kind("builtin", "module")
        == MojocOpKind.builtin_module
    )
    assert_equal(op_name_str(MojocOpKind.lit_package), "lit.package")
    assert_equal(op_name_str(MojocOpKind.lit_file_module), "lit.file_module")
    assert_equal(op_name_str(MojocOpKind.lit_struct_decl), "lit.struct.decl")
    assert_equal(op_name_str(MojocOpKind.lit_struct_field), "lit.struct.field")
    assert_equal(op_name_str(MojocOpKind.lit_enum_case), "lit.enum.case")
    assert_equal(op_name_str(MojocOpKind.lit_trait_decl), "lit.trait.decl")
    assert_equal(
        op_name_str(MojocOpKind.lit_extension_decl), "lit.extension.decl"
    )
    assert_equal(op_name_str(MojocOpKind.lit_fn), "lit.fn")
    assert_equal(op_name_str(MojocOpKind.lit_alias_decl), "lit.alias.decl")
    assert_equal(op_name_str(MojocOpKind.lit_var_decl), "lit.var.decl")
    assert_equal(op_name_str(MojocOpKind.lit_import), "lit.import")
    assert_equal(
        op_name_str(MojocOpKind.lit_unresolved_import), "lit.unresolved_import"
    )
    assert_equal(
        op_name_str(MojocOpKind.lit_unresolved_wildcard_import),
        "lit.unresolved_wildcard_import",
    )
    assert_equal(op_name_str(MojocOpKind.kgen_conformance), "kgen.conformance")
    assert_equal(op_name_str(MojocOpKind.kgen_witness), "kgen.witness")
    assert_equal(op_name_str(MojocOpKind.unknown), "<unknown>")

    var std_opt = find_default_std_mojoc_path()
    assert_true(std_opt is not None)
    var hdr = detect_active_std_mojoc_header().value().copy()
    var arenas = MojocArenas()
    var mat = MojocMaterializer()
    var aidx = mat.load_archive(
        std_opt.value(), hdr.mojo_version, hdr.mlir_checksum
    )
    var empty_ns = List[UInt32]()
    var std_sym = arenas.interner.intern("std")
    var mounted = mat.validate_and_mount_package(
        aidx, ImmSpan(empty_ns), std_sym, ModuleId(0), arenas
    )

    assert_true(mat.decl_op_kind(mounted.root_decl) == MojocOpKind.lit_package)
    assert_equal(mat.decl_op_name(mounted.root_decl), "lit.package")
    if mat.closure_trait_decl.is_valid():
        assert_true(
            mat.decl_op_kind(mat.closure_trait_decl)
            == MojocOpKind.lit_trait_decl
        )

    var int_d = mat.lookup_user_symbol_path(
        "std", ["simd", "Int"], arenas
    ).value()
    assert_true(mat.decl_op_kind(int_d) == MojocOpKind.lit_alias_decl)

    var simd_d = mat.lookup_user_symbol_path(
        "std", ["simd", "SIMD"], arenas
    ).value()
    assert_true(mat.decl_op_kind(simd_d) == MojocOpKind.lit_struct_decl)
    var simd_mod = arenas.decls.get_entry(simd_d).parent_decl
    assert_true(
        mat.decl_op_kind(simd_mod) == MojocOpKind.lit_file_module
        or mat.decl_op_kind(simd_mod) == MojocOpKind.lit_package
    )

    mat.materialize_mojoc_body(simd_d, arenas)
    var saw_field = False
    var saw_fn = False
    var saw_conf = False
    var saw_witness = False
    var ch_view = arenas.decls.decl_ids_view(
        arenas.decls.get_body(simd_d).child_decls
    )
    for i in range(len(ch_view)):
        var cd = ch_view[i]
        var k = mat.decl_op_kind(cd)
        if k == MojocOpKind.lit_struct_field:
            saw_field = True
        elif k == MojocOpKind.lit_fn:
            saw_fn = True
        elif k == MojocOpKind.kgen_conformance:
            saw_conf = True
            var wch = arenas.decls.decl_ids_view(
                arenas.decls.get_body(cd).child_decls
            )
            for wi in range(len(wch)):
                if mat.decl_op_kind(wch[wi]) == MojocOpKind.kgen_witness:
                    saw_witness = True
    assert_true(saw_field)
    assert_true(saw_fn)
    assert_true(saw_conf)
    assert_true(saw_witness)

    # Every indexed decl in decl_op_kinds must be classified (never unknown)
    assert_true(len(mat.decl_op_kinds) > 0)
    for item in mat.decl_op_kinds.items():
        assert_true(item.value != MojocOpKind.unknown)


def test_mojoc_evict_raw_buffer_and_cold_body_reload() raises:
    # 1. Verify SEC_RESOURCE payload bytes are dropped immediately on parse
    var res_stream = List[UInt8]()
    res_stream.append(UInt8(ord("M")))
    res_stream.append(UInt8(ord("L")))
    res_stream.append(0xEF)
    res_stream.append(UInt8(ord("R")))
    _enc_varint(res_stream, 6)
    _cstr(res_stream, "MLIR24.0.0git")
    var s0 = List[UInt8]()
    _enc_varint(s0, 1)
    _enc_varint(s0, 8)
    _cstr(s0, "builtin")
    _sec(res_stream, SEC_STRING, s0)
    var s1 = List[UInt8]()
    _enc_varint(s1, 1)
    _enc_flag(s1, 0, False)
    _enc_varint(s1, 0)
    _sec(res_stream, SEC_DIALECT, s1)
    var big_res = List[UInt8](capacity=4096)
    for i in range(4096):
        big_res.append(UInt8(i & 0xFF))
    _sec(res_stream, SEC_RESOURCE, big_res)
    var s4 = List[UInt8]()
    _enc_flag(s4, 0, False)
    _sec(res_stream, SEC_IR, s4)
    var orig_len = len(res_stream)
    var mem_hdr = MPKGHeader(
        2, MojoVersion.zero(), MojoVersion.zero(), "", UInt64(orig_len), 0
    )
    var mem_arch = MojocArchive(0, "mem.mojoc", mem_hdr^, res_stream^)
    assert_equal(mem_arch.bc.dropped_resource_bytes, 4096)
    assert_equal(mem_arch.bc.resource_len, 0)
    assert_equal(mem_arch.bc.raw_len(), orig_len - 4096)
    # In-memory archive without backing file must treat evict_raw_buffer() as no-op
    mem_arch.evict_raw_buffer()
    assert_false(mem_arch.is_evicted())
    assert_equal(mem_arch.bc.get_string(0), "builtin")

    # 2. Live std.mojoc: evict -> is_evicted() == True -> cold reload via materialize_mojoc_body
    var std_opt = find_default_std_mojoc_path()
    assert_true(std_opt is not None)
    var std_path = std_opt.value()
    var hdr = detect_active_std_mojoc_header().value().copy()

    var arenas_res = MojocArenas()
    var mat_res = MojocMaterializer()
    var aidx_res = mat_res.load_archive(
        std_path, hdr.mojo_version, hdr.mlir_checksum
    )
    var empty_ns = List[UInt32]()
    var std_sym_res = arenas_res.interner.intern("std")
    _ = mat_res.validate_and_mount_package(
        aidx_res, ImmSpan(empty_ns), std_sym_res, ModuleId(0), arenas_res
    )
    var simd_res = mat_res.lookup_user_symbol_path(
        "std", ["simd", "SIMD"], arenas_res
    ).value()
    mat_res.materialize_mojoc_body(simd_res, arenas_res)
    var list_res = mat_res.lookup_user_symbol_path(
        "std", ["collections", "list", "List"], arenas_res
    ).value()
    mat_res.materialize_mojoc_body(list_res, arenas_res)

    var arenas_ev = MojocArenas()
    var mat_ev = MojocMaterializer()
    var aidx_ev = mat_ev.load_archive(
        std_path, hdr.mojo_version, hdr.mlir_checksum
    )
    var std_sym_ev = arenas_ev.interner.intern("std")
    _ = mat_ev.validate_and_mount_package(
        aidx_ev, ImmSpan(empty_ns), std_sym_ev, ModuleId(0), arenas_ev
    )
    var simd_ev = mat_ev.lookup_user_symbol_path(
        "std", ["simd", "SIMD"], arenas_ev
    ).value()
    var orig_attrs = mat_ev.archives[0].bc.num_attrs()
    var orig_types = mat_ev.archives[0].bc.num_types()
    var orig_strings = mat_ev.archives[0].bc.num_strings()
    var orig_raw_len = mat_ev.archives[0].bc.raw_len()
    assert_false(mat_ev.archives[0].is_evicted())

    # Evict raw buffer; resident metadata stays intact, raw cursor read fails crisply
    mat_ev.evict_archive_raw_buffer(aidx_ev)
    assert_true(mat_ev.archives[0].is_evicted())
    assert_equal(mat_ev.archives[0].bc.num_attrs(), orig_attrs)
    assert_equal(mat_ev.archives[0].bc.num_types(), orig_types)
    assert_equal(mat_ev.archives[0].bc.num_strings(), orig_strings)
    assert_equal(mat_ev.archives[0].bc.raw_len(), orig_raw_len)
    assert_true(
        mat_ev.archives[0].cache.schema_profile
        == MojocSchemaProfile.v2026_12_10
    )
    with assert_raises(contains="raw buffer is evicted"):
        _ = mat_ev.archives[0].bc.root_ir_cursor()

    # Lazy body materialization cold-reloads raw buffer transparently
    mat_ev.materialize_mojoc_body(simd_ev, arenas_ev)
    assert_false(mat_ev.archives[0].is_evicted())
    assert_equal(mat_ev.archives[0].bc.raw_len(), orig_raw_len)

    # Evict a second time before looking up + materializing List
    mat_ev.evict_all_raw_buffers()
    assert_true(mat_ev.archives[0].is_evicted())
    var list_ev = mat_ev.lookup_user_symbol_path(
        "std", ["collections", "list", "List"], arenas_ev
    ).value()
    mat_ev.evict_all_raw_buffers()
    assert_true(mat_ev.archives[0].is_evicted())
    mat_ev.materialize_mojoc_body(list_ev, arenas_ev)
    assert_false(mat_ev.archives[0].is_evicted())

    # Verify materialized SIMD & List bodies match resident reference identically
    assert_equal(
        Int(arenas_ev.decls.get_body(simd_ev).child_decls.count),
        Int(arenas_res.decls.get_body(simd_res).child_decls.count),
    )
    assert_equal(
        len(arenas_ev.conformances.conformances_for_target(simd_ev)),
        len(arenas_res.conformances.conformances_for_target(simd_res)),
    )
    assert_equal(
        Int(arenas_ev.decls.get_body(list_ev).child_decls.count),
        Int(arenas_res.decls.get_body(list_res).child_decls.count),
    )
    assert_equal(
        len(arenas_ev.conformances.conformances_for_target(list_ev)),
        len(arenas_res.conformances.conformances_for_target(list_res)),
    )


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_mojoc_materializer", filter)
    runner.run("test_demangle_helpers", test_demangle_helpers)
    runner.run(
        "test_bytecode_ref_walker_failure_caching_invariant",
        test_bytecode_ref_walker_failure_caching_invariant,
    )
    runner.run(
        "test_mount_validation_and_lazy_active_std_decls",
        test_mount_validation_and_lazy_active_std_decls,
    )
    runner.run(
        "test_namespace_mount_and_extension_decl_materialization",
        test_namespace_mount_and_extension_decl_materialization,
    )
    runner.run(
        "test_std_mojoc_resolution_order_permutation_invariance",
        test_std_mojoc_resolution_order_permutation_invariance,
    )
    runner.run(
        "test_mojoc_op_kind_size_and_live_std_classification",
        test_mojoc_op_kind_size_and_live_std_classification,
    )
    runner.run(
        "test_mojoc_evict_raw_buffer_and_cold_body_reload",
        test_mojoc_evict_raw_buffer_and_cold_body_reload,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
