"""Unit tests for M3a lexical scopes, imports, __extension propagation, and DeclSignature extraction."""

from std.collections import Dict, ImmSpan, List, Optional
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.ir.decls import DeclKind, DeclResolvedness, ScopeKind
from mo_check.ir.ids import DeclId, ModuleId, ScopeId, SliceSpan
from mo_check.ir.interner import StringInterner
from mo_check.ir.param_expr import ParamExprNode, ParamOpCode
from mo_check.ir.types import ArgConvention, PassingKind, TypeKind
from mo_check.loader.decl_bridge import DeclMaterializer, ScopeBuilder
from mo_check.loader.module_loader import (
    ModuleSpec,
    ModuleSpecKind,
    PackageHandle,
    PackageProvider,
)


def _find_decl_in_scope(
    dm: DeclMaterializer, scope: ScopeId, name: String
) -> Optional[DeclId]:
    var tmp_interner = dm.arenas.interner.lookup(name)
    if not tmp_interner:
        return None
    var hits = dm.arenas.scopes.lookup_local(scope, tmp_interner.value())
    if len(hits) == 0:
        return None
    return hits[0]


def test_nested_fn_block_guard_match_try_with_scopes() raises:
    var src = (
        "def process(flag: Bool, items: List[Int], opt: Optional[Int]) ->"
        " Int:\n    if flag:\n        var inner_if = 1\n    else:\n        var"
        " inner_else = 2\n    __guard case .Some(gval) = opt else:\n       "
        " return -1\n    match opt:\n        case .Some(mval):\n            var"
        " in_case = mval\n        case _:\n            pass\n    for it in"
        " items:\n        var loop_v = it\n    try:\n        var t_v = 1\n   "
        " except err_v:\n        var e_v = 2\n    with ctx_mgr() as w_v:\n     "
        "   var in_with = 3\n    return gval\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "nested_scopes.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("nested_scopes"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var proc_d = _find_decl_in_scope(dm, mscope, "process").value()
    _ = dm.resolve_decl_signature(diag, proc_d)
    var proc_body = dm.materialize_decl_body(diag, proc_d)
    var fn_scope = dm.arenas.decls.get_signature(proc_d).members_scope

    # `gval` from `__guard case .Some(gval) = opt` is bound in continuation `fn_scope`
    assert_true(Bool(_find_decl_in_scope(dm, fn_scope, "gval")))
    # `inner_if` is NOT leaked into `fn_scope`
    assert_false(Bool(_find_decl_in_scope(dm, fn_scope, "inner_if")))
    assert_true(len(dm.stmt_scope_map) >= 5)
    assert_true(len(dm.arenas.decls.decl_ids_view(proc_body.child_decls)) >= 1)


def test_comptime_cf_module_hooks_and_outer2_partial_member_alias() raises:
    var src = (
        "trait Copyable:\n    pass\ntrait Deinitable:\n    pass\nstruct"
        " String:\n    pass\nstruct"
        " PairBox[A: AnyType, B: AnyType]:\n    pass\nstruct BoxWrap[T:"
        " AnyType]:\n    pass\nstruct Outer2[T: Copyable & Deinitable]:\n   "
        " comptime M[U: Copyable & Deinitable = String] ="
        " BoxWrap[PairBox[Self.T, U]]\ncomptime FLAG = True\ncomptime if"
        " FLAG:\n    comptime COND_VAL = 42\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "outer2_cf.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("outer2_cf"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope

    # Comptime CF hook recorded without prematurely leaking unpruned decls
    assert_true(mscope in dm.comptime_cf_hooks)
    assert_false(Bool(_find_decl_in_scope(dm, mscope, "COND_VAL")))

    var outer2_d = _find_decl_in_scope(dm, mscope, "Outer2").value()
    _ = dm.resolve_decl_signature(diag, outer2_d)
    _ = dm.materialize_decl_body(diag, outer2_d)
    var o2_scope = dm.arenas.decls.get_signature(outer2_d).members_scope

    # Self bound in Outer2 members_scope
    assert_true(
        len(
            dm.arenas.scopes.lookup_local(
                o2_scope, StringInterner.SYM_SELF_TYPE
            )
        )
        > 0
    )

    var m_d = _find_decl_in_scope(dm, o2_scope, "M").value()
    var m_sig = dm.resolve_decl_signature(diag, m_d)
    assert_true(m_sig.type_id.is_valid())
    var m_tkind = dm.arenas.types.get(m_sig.type_id).kind
    if case .generator_type(params_span, body_tid, _) = m_tkind:
        var gp = dm.arenas.types.fn_param_slice_view(params_span)
        assert_equal(len(gp), 1)
        assert_true(gp[0].has_default)
        assert_true(gp[0].default_expr.is_valid())
        var gp_tkind = dm.arenas.types.get(gp[0].type_id).kind
        if case .trait_intersection(tspan) = gp_tkind:
            assert_equal(len(dm.arenas.types.trait_ref_slice_view(tspan)), 2)
        else:
            assert_true(False)
        var bw_tkind = dm.arenas.types.get(body_tid).kind
        if case .struct_type(bw_decl, bw_pspan) = bw_tkind:
            var bw_d = _find_decl_in_scope(dm, mscope, "BoxWrap").value()
            var pb_d = _find_decl_in_scope(dm, mscope, "PairBox").value()
            assert_equal(bw_decl, bw_d)
            var bw_args = dm.arenas.types.param_slice_view(bw_pspan)
            assert_equal(len(bw_args), 1)
            if case .value(.type_val(inner_pb)) = dm.arenas.param_exprs.nodes[
                Int(bw_args[0].raw)
            ]:
                if case .struct_type(pb_decl, pb_pspan) = dm.arenas.types.get(
                    inner_pb
                ).kind:
                    assert_equal(pb_decl, pb_d)
                    var pb_args = dm.arenas.types.param_slice_view(pb_pspan)
                    assert_equal(len(pb_args), 2)
                    if case .param_index_ref(d0, i0, _) = (
                        dm.arenas.param_exprs.nodes[Int(pb_args[0].raw)]
                    ):
                        assert_equal(d0, UInt16(1))
                        assert_equal(i0, UInt16(0))
                    else:
                        assert_true(False)
                    if case .param_index_ref(d1, i1, _) = (
                        dm.arenas.param_exprs.nodes[Int(pb_args[1].raw)]
                    ):
                        assert_equal(d1, UInt16(0))
                        assert_equal(i1, UInt16(0))
                    else:
                        assert_true(False)
                else:
                    assert_true(False)
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)


def test_variadic_types_vs_vals_and_type_projection_and_generic_subscripts() raises:
    var src = (
        "trait AnyType:\n"
        "    pass\n"
        "trait Copyable:\n"
        "    pass\n"
        "trait Deinitable:\n"
        "    pass\n"
        "struct Int:\n"
        "    pass\n"
        "struct String:\n"
        "    pass\n"
        "struct BoxWrap[T: AnyType]:\n"
        "    pass\n"
        "struct PairBox[A: AnyType, B: AnyType]:\n"
        "    pass\n"
        "struct Outer2[T: Copyable & Deinitable]:\n"
        "    comptime M[U: Copyable & Deinitable = String] ="
        " BoxWrap[PairBox[Self.T, U]]\n"
        "def proj_user() -> Outer2[Int].M:\n"
        "    pass\n"
        "def f[*Ts: AnyType](x: BoxWrap[Int]) -> PairBox[Int, String]:\n"
        "    pass\n"
        "def fv[*vals: Int]():\n"
        "    pass\n"
        "def g[Trait: AnyType, T: AnyType, *Ts: Copyable & Deinitable]():\n"
        "    pass\n"
        "def gv[T: AnyType, *more: T]():\n"
        "    pass\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "var_proj.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("var_proj"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope

    var proj_d = _find_decl_in_scope(dm, mscope, "proj_user").value()
    var proj_sig = dm.resolve_decl_signature(diag, proj_d)
    var proj_tkind = dm.arenas.types.get(proj_sig.type_id).kind
    if case .fn_type(_, _, rtid, _) = proj_tkind:
        var r_tkind = dm.arenas.types.get(rtid).kind
        if case .type_projection(base_tid, m_decl, _) = r_tkind:
            var o2_d = _find_decl_in_scope(dm, mscope, "Outer2").value()
            var base_tkind = dm.arenas.types.get(base_tid).kind
            if case .struct_type(bd, bps) = base_tkind:
                assert_equal(bd, o2_d)
                assert_equal(len(dm.arenas.types.param_slice_view(bps)), 1)
            else:
                assert_true(False)
            assert_equal(
                String(
                    dm.arenas.interner.resolve_ref(
                        dm.arenas.decls.get_entry(m_decl).name_sym
                    )
                ),
                "M",
            )
        else:
            assert_true(False)
    else:
        assert_true(False)

    var f_d = _find_decl_in_scope(dm, mscope, "f").value()
    var f_sig = dm.resolve_decl_signature(diag, f_d)
    var f_tkind = dm.arenas.types.get(f_sig.type_id).kind
    if case .fn_type(pspan, aspan, rtid, _) = f_tkind:
        var ps = dm.arenas.types.fn_param_slice_view(pspan)
        assert_equal(len(ps), 1)
        assert_true(ps[0].passing == PassingKind.variadic_types)
        var ag = dm.arenas.types.fn_param_slice_view(aspan)
        assert_equal(len(ag), 1)
        var arg_tkind = dm.arenas.types.get(ag[0].type_id).kind
        if case .struct_type(bd, bps) = arg_tkind:
            assert_equal(bd, _find_decl_in_scope(dm, mscope, "BoxWrap").value())
            assert_equal(len(dm.arenas.types.param_slice_view(bps)), 1)
        else:
            assert_true(False)
        var fret_tkind = dm.arenas.types.get(rtid).kind
        if case .struct_type(rd, rps) = fret_tkind:
            assert_equal(rd, _find_decl_in_scope(dm, mscope, "PairBox").value())
            assert_equal(len(dm.arenas.types.param_slice_view(rps)), 2)
        else:
            assert_true(False)
    else:
        assert_true(False)

    var fv_d = _find_decl_in_scope(dm, mscope, "fv").value()
    var fv_sig = dm.resolve_decl_signature(diag, fv_d)
    var fv_tkind = dm.arenas.types.get(fv_sig.type_id).kind
    if case .fn_type(pspan, _, _, _) = fv_tkind:
        var ps = dm.arenas.types.fn_param_slice_view(pspan)
        assert_equal(len(ps), 1)
        assert_true(ps[0].passing == PassingKind.variadic_vals)
    else:
        assert_true(False)

    var g_d = _find_decl_in_scope(dm, mscope, "g").value()
    var g_sig = dm.resolve_decl_signature(diag, g_d)
    var g_tkind = dm.arenas.types.get(g_sig.type_id).kind
    if case .fn_type(pspan, _, _, _) = g_tkind:
        var ps = dm.arenas.types.fn_param_slice_view(pspan)
        assert_equal(len(ps), 3)
        assert_true(ps[2].passing == PassingKind.variadic_types)
    else:
        assert_true(False)

    var gv_d = _find_decl_in_scope(dm, mscope, "gv").value()
    var gv_sig = dm.resolve_decl_signature(diag, gv_d)
    var gv_tkind = dm.arenas.types.get(gv_sig.type_id).kind
    if case .fn_type(pspan, _, _, _) = gv_tkind:
        var ps = dm.arenas.types.fn_param_slice_view(pspan)
        assert_equal(len(ps), 2)
        assert_true(ps[1].passing == PassingKind.variadic_vals)
    else:
        assert_true(False)


def test_signatures_where_ref_defaults_decorators_trait_ancestors_and_cycles() raises:
    var src = (
        "trait AnyType:\n"
        "    pass\n"
        "trait BaseTrait:\n"
        "    pass\n"
        "trait SubTrait(BaseTrait):\n"
        "    pass\n"
        "__enum PayloadEnum:\n"
        "    case Empty\n"
        "    case Pair(Int, String)\n"
        '@always_inline("builtin")\n'
        "@export\n"
        "def fancy[o: ImmOrigin, T: SubTrait, //, N: Int = 4](\n"
        "    ref[o] x: Int, *, flag: Bool = True\n"
        ") raises -> Int where N > 0:\n"
        "    return N\n"
        "comptime Cyc1 = Cyc2\n"
        "comptime Cyc2 = Cyc1\n"
        "trait TCycA(TCycB):\n"
        "    pass\n"
        "trait TCycB(TCycA):\n"
        "    pass\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "sigs.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("sigs"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope

    # Transitive trait ancestors + implicit AnyType
    var sub_d = _find_decl_in_scope(dm, mscope, "SubTrait").value()
    var sub_sig = dm.resolve_decl_signature(diag, sub_d)
    if case .meta_type(inner_tr) = dm.arenas.types.get(sub_sig.type_id).kind:
        if case .trait_type(tref) = dm.arenas.types.get(inner_tr).kind:
            var anc = dm.arenas.traits.snapshot_canonical_ancestors(tref)
            assert_true(len(anc) >= 2)
        else:
            assert_true(False)
    else:
        assert_true(False)

    # Enum case payload lowering
    var pe_d = _find_decl_in_scope(dm, mscope, "PayloadEnum").value()
    _ = dm.resolve_decl_signature(diag, pe_d)
    _ = dm.materialize_decl_body(diag, pe_d)
    var pe_scope = dm.arenas.decls.get_signature(pe_d).members_scope
    var pair_case_d = _find_decl_in_scope(dm, pe_scope, "Pair").value()
    var pair_sig = dm.resolve_decl_signature(diag, pair_case_d)
    if case .tuple_type(tspan) = dm.arenas.types.get(pair_sig.type_id).kind:
        assert_equal(Int(tspan.count), 2)
    else:
        assert_true(False)

    # Function signature: decorators, ref[o], defaults, where_constraints
    var fancy_d = _find_decl_in_scope(dm, mscope, "fancy").value()
    var fancy_sig = dm.resolve_decl_signature(diag, fancy_d)
    assert_true(fancy_d in dm.builtin_inline_fns)
    assert_equal(
        len(dm.arenas.decls.constraints_view(fancy_sig.where_constraints)), 1
    )
    if case .fn_type(pspan, aspan, _, meta_idx) = dm.arenas.types.get(
        fancy_sig.type_id
    ).kind:
        var fmeta = dm.arenas.types.fn_metadata(meta_idx)
        assert_true(fmeta.is_c_abi)
        assert_true(fmeta.is_raising)
        var ps = dm.arenas.types.fn_param_slice_view(pspan)
        assert_equal(len(ps), 3)
        assert_true(ps[0].passing == PassingKind.infer_only)
        assert_true(ps[2].passing == PassingKind.pos_or_kw)
        assert_true(ps[2].has_default)
        assert_true(ps[2].default_expr.is_valid())
        var ag = dm.arenas.types.fn_param_slice_view(aspan)
        assert_equal(len(ag), 2)
        assert_true(ag[0].convention == ArgConvention.ref_arg)
        if case .ref_type(_, _, _) = dm.arenas.types.get(ag[0].type_id).kind:
            pass
        else:
            assert_true(False)
        assert_true(ag[1].passing == PassingKind.kw_only)
        assert_true(ag[1].has_default)
        assert_true(ag[1].default_expr.is_valid())
    else:
        assert_true(False)

    # ActiveDeclStack cycle checks on comptime alias & trait inheritance
    var cyc1_d = _find_decl_in_scope(dm, mscope, "Cyc1").value()
    _ = dm.resolve_decl_signature(diag, cyc1_d)
    assert_true(dm.arenas.decls.get_entry(cyc1_d).is_erroneous)

    var tca_d = _find_decl_in_scope(dm, mscope, "TCycA").value()
    _ = dm.resolve_decl_signature(diag, tca_d)
    assert_true(dm.arenas.decls.get_entry(tca_d).is_erroneous)


def test_import_and_mojoc_init_extension_propagation() raises:
    var dm = DeclMaterializer()
    var top_mod = dm.pg.ensure_top_level(dm.arenas)

    # Simulate a precompiled package whose __init__ file_module_decl owns an extension
    var pkg_sym = dm.arenas.interner.intern("extpkg")
    var init_sym = dm.arenas.interner.intern("__init__")
    var ext_target_sym = dm.arenas.interner.intern("MyTarget")

    var pkg_decl = dm.arenas.decls.alloc_decl(
        dm.arenas.decls.get_entry(dm.pg.top_level_decl).copy()
    )
    var init_decl = dm.arenas.decls.alloc_decl(
        dm.arenas.decls.get_entry(dm.pg.top_level_decl).copy()
    )
    var ext_decl = dm.arenas.decls.alloc_decl(
        dm.arenas.decls.get_entry(dm.pg.top_level_decl).copy()
    )
    var pkg_spec = ModuleSpec(
        ModuleSpecKind.precompiled,
        dm.arenas.interner.intern("/tmp/extpkg.mojoc"),
        pkg_sym,
        SliceSpan.EMPTY,
    )
    var pkg_mod = dm.pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            pkg_decl,
            dm.arenas.scopes.create_scope(ScopeKind.package_scope),
            SliceSpan.EMPTY,
            pkg_spec^,
            ModuleId.INVALID,
        )
    )
    dm.pg.init_decl_of_package[pkg_mod] = init_decl
    ref bucket = dm.mojoc.extension_table.setdefault(
        (init_decl, ext_target_sym), List[DeclId]()
    )
    bucket.append(ext_decl)

    var dest_scope = dm.arenas.scopes.create_scope(
        ScopeKind.module_scope, dm.pg.top_level_scope, dm.pg.top_level_decl
    )
    dm.import_module_extensions(pkg_mod, dest_scope)
    assert_true(dest_scope in dm.imported_extensions)
    assert_true(ext_decl in dm.imported_extensions[dest_scope])
    _ = top_mod
    _ = init_sym


def test_method_param_default_self_param_and_intra_fn_param_ref() raises:
    var src = (
        "struct Int:\n"
        "    pass\n"
        "struct Outer[K: Int]:\n"
        "    def method[N: Int = Self.K](self, x: Int = Self.K):\n"
        "        pass\n"
        "def f_dep[N: Int, M: Int = N + 1]():\n"
        "    pass\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "method_param_def.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("method_param_def"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope

    var outer_d = _find_decl_in_scope(dm, mscope, "Outer").value()
    _ = dm.resolve_decl_signature(diag, outer_d)
    _ = dm.materialize_decl_body(diag, outer_d)
    var outer_scope = dm.arenas.decls.get_signature(outer_d).members_scope
    var method_d = _find_decl_in_scope(dm, outer_scope, "method").value()
    var method_sig = dm.resolve_decl_signature(diag, method_d)

    if case .fn_type(pspan, aspan, _, _) = dm.arenas.types.get(
        method_sig.type_id
    ).kind:
        var ps = dm.arenas.types.fn_param_slice_view(pspan)
        assert_equal(len(ps), 1)
        assert_true(ps[0].has_default)
        assert_true(ps[0].default_expr.is_valid())
        if case .param_index_ref(d, idx, _) = dm.arenas.param_exprs.nodes[
            Int(ps[0].default_expr.raw)
        ]:
            assert_equal(d, UInt16(1))
            assert_equal(idx, UInt16(0))
        else:
            assert_true(False)

        var ag = dm.arenas.types.fn_param_slice_view(aspan)
        assert_equal(len(ag), 2)
        assert_true(ag[1].has_default)
        assert_true(ag[1].default_expr.is_valid())
        if case .param_index_ref(xd, xidx, _) = dm.arenas.param_exprs.nodes[
            Int(ag[1].default_expr.raw)
        ]:
            assert_equal(xd, UInt16(1))
            assert_equal(xidx, UInt16(0))
        else:
            assert_true(False)
    else:
        assert_true(False)

    var fdep_d = _find_decl_in_scope(dm, mscope, "f_dep").value()
    var fdep_sig = dm.resolve_decl_signature(diag, fdep_d)
    if case .fn_type(fpspan, _, _, _) = dm.arenas.types.get(
        fdep_sig.type_id
    ).kind:
        var fps = dm.arenas.types.fn_param_slice_view(fpspan)
        assert_equal(len(fps), 2)
        assert_true(fps[1].has_default)
        assert_true(fps[1].default_expr.is_valid())
        if case .param_op(op, args_s, _) = dm.arenas.param_exprs.nodes[
            Int(fps[1].default_expr.raw)
        ]:
            assert_true(op == ParamOpCode.add)
            var av = dm.arenas.param_exprs._snapshot_args(args_s)
            assert_equal(len(av), 2)
            if case .param_decl_ref(lhs_decl, _) = dm.arenas.param_exprs.nodes[
                Int(av[0].raw)
            ]:
                var method_p_decls = dm.arenas.decls.decl_ids_view(
                    fdep_sig.param_decls
                )
                assert_equal(lhs_decl, method_p_decls[0])
            else:
                assert_true(False)
        else:
            assert_true(False)
    else:
        assert_true(False)


def _rm_rf_ls(path: String) raises:
    if not exists(path):
        return
    if isdir(path):
        var items = listdir(path)
        for i in range(len(items)):
            _rm_rf_ls(join(path, items[i]))
        rmdir(path)
    else:
        remove(path)


def _write_text_ls(path: String, content: String) raises:
    with open(path, "w") as fh:
        fh.write(content)


def test_order_independent_implicit_anytype_deinitable_and_cond_conformance() raises:
    var root = "build/test_tmp_ls_order"
    _rm_rf_ls(root)
    makedirs(join(root, "pkg"), exist_ok=True)
    try:
        _write_text_ls(join(root, "pkg", "__init__.mojo"), "")
        _write_text_ls(
            join(root, "pkg", "traits_mod.mojo"),
            (
                "trait AnyType:\n"
                "    pass\n"
                "trait Deinitable(AnyType):\n"
                "    pass\n"
                "trait Movable(Deinitable):\n"
                "    pass\n"
                "trait Copyable(Movable):\n"
                "    pass\n"
            ),
        )
        _write_text_ls(
            join(root, "pkg", "user_order.mojo"),
            (
                "from .traits_mod import AnyType, Deinitable, Copyable\nstruct"
                " Plain:\n    pass\nstruct Lin(not Deinitable):\n   "
                " pass\nstruct CondCopy[T: AnyType](Copyable where"
                " conforms_to(T, Copyable)):\n    pass\n__enum PlainEnum:\n   "
                " case A\n__union PlainUnion:\n    case A(Int)\n"
            ),
        )
        _write_text_ls(join(root, "main.mojo"), "from pkg import user_order\n")

        var dm = DeclMaterializer()
        var diag = DiagnosticEngine()
        dm.pg.auto_import_dirs.append(root)
        var main_fid = dm.files.open_file_from_disk(
            join(root, "main.mojo"), ModuleId.INVALID, dm.arenas.interner
        )
        dm.pg.main_file_id = main_fid

        var pkg_syms: List[UInt32] = [dm.arenas.interner.intern("pkg")]
        var pkg_spec = PackageProvider.resolve_module_spec(
            dm.pg, dm.arenas, diag, dm.files, ImmSpan(pkg_syms)
        )
        var empty_ns = List[UInt32]()
        var pkg_h = PackageProvider.load_package(
            dm.pg,
            dm.mojoc,
            dm.arenas,
            diag,
            dm.files,
            pkg_spec,
            ImmSpan(empty_ns),
        )
        var tr_mod = dm.try_import_sub_module(
            diag, pkg_h.module_id, dm.arenas.interner.intern("traits_mod")
        )
        var u_mod = dm.try_import_sub_module(
            diag, pkg_h.module_id, dm.arenas.interner.intern("user_order")
        )
        var sc_tr = dm.resolve_init_module(diag, tr_mod)
        var sc_u = dm.resolve_init_module(diag, u_mod)

        var any_tr_d = _find_decl_in_scope(dm, sc_tr, "AnyType").value()
        var deinit_tr_d = _find_decl_in_scope(dm, sc_tr, "Deinitable").value()

        # Confirm the imported AnyType/Deinitable decls in sc_u are lazy
        # import_decls whose import_resolved_target has NOT been populated yet.
        var imp_any = _find_decl_in_scope(dm, sc_u, "AnyType").value()
        var imp_deinit = _find_decl_in_scope(dm, sc_u, "Deinitable").value()
        assert_false(imp_any in dm.import_resolved_target)
        assert_false(imp_deinit in dm.import_resolved_target)

        # Resolving user structs/enums/unions first (without touching AnyType/Deinitable
        # beforehand) must unwrap lazy imports and register implicit AnyType/Deinitable,
        # including on CondCopy whose explicit conformance is conditional.
        for sname in ["CondCopy", "Plain", "PlainEnum", "PlainUnion"]:
            var sd = _find_decl_in_scope(dm, sc_u, sname).value()
            var sig = dm.resolve_decl_signature(diag, sd)
            var cspecs = dm.arenas.decls.conformance_specs_view(
                sig.conformances
            )
            var saw_any = False
            var saw_deinit = False
            for ci in range(len(cspecs)):
                var sp = cspecs[ci]
                if not sp.is_negated and not sp.condition.is_valid():
                    var td = dm.arenas.traits.get(sp.trait_ref).decl
                    if td == any_tr_d:
                        saw_any = True
                    elif td == deinit_tr_d:
                        saw_deinit = True
            assert_true(saw_any)
            assert_true(saw_deinit)

        var lin_d = _find_decl_in_scope(dm, sc_u, "Lin").value()
        var lin_sig = dm.resolve_decl_signature(diag, lin_d)
        var lin_specs = dm.arenas.decls.conformance_specs_view(
            lin_sig.conformances
        )
        var lin_has_pos_deinit = False
        for ci in range(len(lin_specs)):
            if (
                not lin_specs[ci].is_negated
                and dm.arenas.traits.get(lin_specs[ci].trait_ref).decl
                == deinit_tr_d
            ):
                lin_has_pos_deinit = True
        assert_false(lin_has_pos_deinit)
    finally:
        _rm_rf_ls(root)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_loader_scopes_signatures", filter)
    runner.run(
        "test_nested_fn_block_guard_match_try_with_scopes",
        test_nested_fn_block_guard_match_try_with_scopes,
    )
    runner.run(
        "test_comptime_cf_module_hooks_and_outer2_partial_member_alias",
        test_comptime_cf_module_hooks_and_outer2_partial_member_alias,
    )
    runner.run(
        "test_variadic_types_vs_vals_and_type_projection_and_generic_subscripts",
        test_variadic_types_vs_vals_and_type_projection_and_generic_subscripts,
    )
    runner.run(
        "test_signatures_where_ref_defaults_decorators_trait_ancestors_and_cycles",
        test_signatures_where_ref_defaults_decorators_trait_ancestors_and_cycles,
    )
    runner.run(
        "test_import_and_mojoc_init_extension_propagation",
        test_import_and_mojoc_init_extension_propagation,
    )
    runner.run(
        "test_method_param_default_self_param_and_intra_fn_param_ref",
        test_method_param_default_self_param_and_intra_fn_param_ref,
    )
    runner.run(
        "test_order_independent_implicit_anytype_deinitable_and_cond_conformance",
        test_order_independent_implicit_anytype_deinitable_and_cond_conformance,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
