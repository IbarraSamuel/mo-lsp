"""Unit tests for mo_check.loader.decl_bridge (ScopeBuilder, ActiveDeclStack, dual lookup, .mojoc import bridge)."""

from std.collections import ImmSpan, List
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
from mo_check.eval.assumptions import (
    EvalContext,
    materialize_decl_with_cycle_guard,
)
from mo_check.ir.decls import (
    DeclKind,
    DeclOriginSource,
    DeclResolvedness,
    ScopeKind,
)
from mo_check.ir.ids import DeclId, FileSpan, ModuleId, ParamExprId, ScopeId
from mo_check.ir.types import TypeKind
from mo_check.loader.bridge_types import NoopComptimeEvalBridge
from mo_check.loader.decl_bridge import (
    DeclMaterializer,
    ScopeBuilder,
)
from mo_check.syntax.ast import AstBinaryOp, AstUnaryOp
from mo_check.loader.module_loader import (
    PackageProvider,
)
from mo_check.mojoc.mpkg import (
    detect_active_std_mojoc_header,
    find_default_std_mojoc_path,
)


def _rm_rf(path: String) raises:
    if not exists(path):
        return
    if isdir(path):
        var items = listdir(path)
        for i in range(len(items)):
            _rm_rf(join(path, items[i]))
        rmdir(path)
    else:
        remove(path)


def _write_text(path: String, content: String) raises:
    with open(path, "w") as fh:
        fh.write(content)


def test_scope_builder_indexes_all_mojo_13_decls() raises:
    var src = (
        "import std.os\n"
        "from std.sys import exit as sys_exit\n"
        "from std.collections import *\n"
        "comptime Single = 42\n"
        "comptime (PairA, PairB) = (1, 2)\n"
        "var mod_var: Int = 10\n"
        "trait MyTrait:\n"
        "    def req(self) -> Int: ...\n"
        "__enum Color:\n"
        "    case Red\n"
        "    case RGB(Int, Int, Int)\n"
        "__union Choice:\n"
        "    case A(Int)\n"
        "    case B(String)\n"
        "struct Point(Copyable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "    def norm(self) -> Int:\n"
        "        return self.x\n"
        "__extension Point:\n"
        "    def extra(self) -> Int:\n"
        "        return self.y\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "test_scope.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var mod_sym = dm.arenas.interner.intern("test_scope")
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        mod_sym,
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var fbody = dm.arenas.decls.get_body(fdecl).copy()
    var children = dm.arenas.decls.decl_ids_view(fbody.child_decls)
    assert_true(len(children) >= 10)

    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    assert_true(mscope.is_valid())
    assert_equal(len(dm.arenas.scopes.wildcard_imports_of(mscope)), 1)

    def _find_kind(
        dm: DeclMaterializer, scope: ScopeId, name: StaticString
    ) -> Optional[DeclKind]:
        var sym = dm.arenas.interner.lookup(name)
        if not sym:
            return None
        var hits = dm.arenas.scopes.lookup_local(scope, sym.value())
        if len(hits) == 0:
            return None
        return dm.arenas.decls.get_entry(hits[0]).kind

    assert_true(_find_kind(dm, mscope, "std").value() == DeclKind.import_decl)
    assert_true(
        _find_kind(dm, mscope, "sys_exit").value() == DeclKind.import_decl
    )
    assert_true(_find_kind(dm, mscope, "Single").value() == DeclKind.alias_decl)
    assert_true(_find_kind(dm, mscope, "PairA").value() == DeclKind.alias_decl)
    assert_true(_find_kind(dm, mscope, "PairB").value() == DeclKind.alias_decl)
    assert_true(_find_kind(dm, mscope, "mod_var").value() == DeclKind.var_decl)
    assert_true(
        _find_kind(dm, mscope, "MyTrait").value() == DeclKind.trait_decl
    )
    assert_true(_find_kind(dm, mscope, "Color").value() == DeclKind.enum_decl)
    assert_true(_find_kind(dm, mscope, "Choice").value() == DeclKind.union_decl)
    assert_true(_find_kind(dm, mscope, "Point").value() == DeclKind.struct_decl)
    assert_true(
        _find_kind(dm, mscope, "extension:Point").value()
        == DeclKind.extension_decl
    )

    # Materialize Point body and verify field_decl + fn_decl
    var pt_sym = dm.arenas.interner.intern("Point")
    var pt_d = dm.arenas.scopes.lookup_local(mscope, pt_sym)[0]
    var pt_body = dm.materialize_decl_body(diag, pt_d)
    var pt_scope = dm.arenas.decls.get_signature(pt_d).members_scope
    assert_true(_find_kind(dm, pt_scope, "x").value() == DeclKind.field_decl)
    assert_true(_find_kind(dm, pt_scope, "norm").value() == DeclKind.fn_decl)
    assert_equal(len(dm.arenas.decls.decl_ids_view(pt_body.child_decls)), 3)

    # Materialize Color body and verify enum_case_decl
    var col_sym = dm.arenas.interner.intern("Color")
    var col_d = dm.arenas.scopes.lookup_local(mscope, col_sym)[0]
    _ = dm.materialize_decl_body(diag, col_d)
    var col_scope = dm.arenas.decls.get_signature(col_d).members_scope
    assert_true(
        _find_kind(dm, col_scope, "Red").value() == DeclKind.enum_case_decl
    )
    assert_true(
        _find_kind(dm, col_scope, "RGB").value() == DeclKind.enum_case_decl
    )


def test_active_decl_stack_source_cycle_vs_self_ref_struct() raises:
    var src = (
        "comptime CycA = CycB\n"
        "comptime CycB = CycA\n"
        "struct Node:\n"
        "    var val: Int\n"
        "    def next_node(self) -> Node:\n"
        "        return self\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "cycle.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("cycle"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var cyca_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("CycA")
    )[0]
    var sig = dm.resolve_decl_signature(diag, cyca_d)
    assert_true(dm.arenas.types.is_error_type(sig.type_id))
    assert_true(dm.arenas.decls.get_entry(cyca_d).is_erroneous)
    assert_equal(diag.committed_error_count(), 1)
    assert_equal(diag.records[0].code, "recursive-decl-cycle")
    assert_true(
        "attempt to resolve a recursive reference to declaration"
        in diag.records[0].message
    )
    assert_true(len(diag.records[0].notes) > 0)

    # Self-referential struct method signature succeeds with zero extra errors
    var node_d = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("Node")
    )[0]
    var nbody = dm.materialize_decl_body(diag, node_d)
    var n_child_count = len(dm.arenas.decls.decl_ids_view(nbody.child_decls))
    for i in range(n_child_count):
        var cid = dm.arenas.decls.decl_ids_view(nbody.child_decls)[i]
        _ = dm.resolve_decl_signature(diag, cid)
    assert_equal(diag.committed_error_count(), 1)


def test_dual_self_referential_init_guard_and_extensions() raises:
    var root = "build/test_tmp_db_selfref"
    _rm_rf(root)
    makedirs(join(root, "pkg"), exist_ok=True)
    try:
        _write_text(
            join(root, "pkg", "__init__.mojo"),
            "from . import sub\nfrom .sub import Helper\n",
        )
        _write_text(
            join(root, "pkg", "sub.mojo"),
            (
                "struct Helper:\n    var x: Int\n__extension Helper:\n    def"
                " ping(self) -> Int:\n        return self.x\n"
            ),
        )
        _write_text(
            join(root, "main.mojo"),
            "from pkg import Helper\nfrom pkg import sub\n",
        )

        var dm = DeclMaterializer()
        var diag = DiagnosticEngine()
        dm.pg.auto_import_dirs.append(root)
        var main_fid = dm.files.open_file_from_disk(
            join(root, "main.mojo"), ModuleId.INVALID, dm.arenas.interner
        )
        dm.pg.main_file_id = main_fid

        var helper_opt = dm.lookup_user_symbol_path(diag, "pkg", ["Helper"])
        assert_true(helper_opt is not None)
        var helper_d = helper_opt.value()
        assert_true(
            dm.arenas.decls.get_entry(helper_d).kind == DeclKind.struct_decl
        )
        assert_equal(diag.committed_error_count(), 0)

        # Verify import_module_extensions propagates __extension into importer scope
        var main_scope = dm.arenas.scopes.create_scope(ScopeKind.module_scope)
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
        var sub_mod = dm.try_import_sub_module(
            diag, pkg_h.module_id, dm.arenas.interner.intern("sub")
        )
        _ = dm.resolve_init_module(diag, sub_mod)
        dm.import_module_extensions(sub_mod, main_scope)
        assert_true(main_scope in dm.imported_extensions)
        assert_equal(len(dm.imported_extensions[main_scope]), 1)
    finally:
        _rm_rf(root)


def test_cross_boundary_referenced_from_bytecode_and_std_unresolved_imports() raises:
    var root = "build/test_tmp_db_cross"
    _rm_rf(root)
    makedirs(join(root, "srcpkg"), exist_ok=True)
    try:
        _write_text(
            join(root, "srcpkg", "__init__.mojo"),
            "struct LocalBox:\n    var v: Int\n",
        )
        var dm = DeclMaterializer()
        var diag = DiagnosticEngine()
        dm.pg.auto_import_dirs.append(root)
        var pkg_syms: List[UInt32] = [dm.arenas.interner.intern("srcpkg")]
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
        var init_d = dm.pg.init_decl_of_package[pkg_h.module_id]
        var box_sym = dm.arenas.interner.intern("LocalBox")
        var ml_hit = dm.lookup_ml_symbol(diag, init_d, box_sym)
        assert_true(ml_hit is not None)
        assert_true(init_d in dm.referenced_from_bytecode)
        assert_true(
            dm.arenas.decls.get_entry(ml_hit.value()).kind
            == DeclKind.struct_decl
        )

        # Active std.mojoc: resolve std.os.listdir & std.sys.exit via lit.unresolved_import bridge
        var std_path = find_default_std_mojoc_path().value()
        var std_hdr = detect_active_std_mojoc_header().value().copy()
        dm.pg.expected_mojo_version = std_hdr.mojo_version.copy()
        dm.pg.expected_mlir_checksum = std_hdr.mlir_checksum.copy()
        dm.pg.include_dirs.append(
            String(std_path[byte = 0 : std_path.byte_length() - 10])
        )

        var listdir_opt = dm.lookup_user_symbol_path(
            diag, "std", ["os", "listdir"]
        )
        assert_true(listdir_opt is not None)
        var ld_entry = dm.arenas.decls.get_entry(listdir_opt.value()).copy()
        assert_true(ld_entry.kind == DeclKind.fn_decl)
        assert_true(ld_entry.resolvedness.at_least(DeclResolvedness.signature))
        assert_true(
            dm.arenas.decls.get_signature(
                listdir_opt.value()
            ).type_id.is_valid()
        )

        var exit_opt = dm.lookup_user_symbol_path(diag, "std", ["sys", "exit"])
        assert_true(exit_opt is not None)
        var ex_entry = dm.arenas.decls.get_entry(exit_opt.value()).copy()
        assert_true(ex_entry.kind == DeclKind.fn_decl)
        assert_true(ex_entry.resolvedness.at_least(DeclResolvedness.signature))

        # Bytecode re-entry tolerance
        var list_opt = dm.lookup_user_symbol_path(
            diag, "std", ["collections", "List"]
        )
        assert_true(list_opt is not None)
        var list_d = list_opt.value()
        assert_true(
            dm.arenas.decls.get_entry(list_d).source_kind
            == DeclOriginSource.mojoc_bytecode
        )
        dm.active_decls.push(list_d, FileSpan.INVALID)
        var re_sig = dm.resolve_decl_signature(diag, list_d)
        dm.active_decls.pop(list_d)
        assert_true(re_sig.type_id.is_valid())
        assert_equal(diag.committed_error_count(), 0)
    finally:
        _rm_rf(root)


def test_reexported_submodule_leaf_and_source_package_ml_symbol_lookup() raises:
    var root = "build/test_tmp_db_bugs35"
    _rm_rf(root)
    makedirs(join(root, "srcpkg"), exist_ok=True)
    try:
        _write_text(
            join(root, "srcpkg", "__init__.mojo"),
            "from . import sub\n",
        )
        _write_text(
            join(root, "srcpkg", "sub.mojo"),
            "struct Helper:\n    var v: Int\n",
        )

        var dm = DeclMaterializer()
        var diag = DiagnosticEngine()
        dm.pg.auto_import_dirs.append(root)

        # Bug #3: lookup_user_symbol_path on re-exported submodule leaf returns Some(root_decl)
        var sub_leaf_opt = dm.lookup_user_symbol_path(diag, "srcpkg", ["sub"])
        assert_true(sub_leaf_opt is not None)
        assert_true(
            dm.arenas.decls.get_entry(sub_leaf_opt.value()).kind
            == DeclKind.file_module_decl
        )
        var helper_opt = dm.lookup_user_symbol_path(
            diag, "srcpkg", ["sub", "Helper"]
        )
        assert_true(helper_opt is not None)
        assert_true(
            dm.arenas.decls.get_entry(helper_opt.value()).kind
            == DeclKind.struct_decl
        )

        # Bug #5: lookup_ml_symbol on .mojo_source package_decl resolves __init__ and submodules
        var pkg_syms: List[UInt32] = [dm.arenas.interner.intern("srcpkg")]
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
        var init_ml = dm.lookup_ml_symbol(
            diag, pkg_h.root_decl, dm.arenas.interner.intern("__init__")
        )
        var sub_ml = dm.lookup_ml_symbol(
            diag, pkg_h.root_decl, dm.arenas.interner.intern("sub")
        )
        assert_true(init_ml is not None)
        assert_true(sub_ml is not None)
        assert_true(pkg_h.root_decl in dm.referenced_from_bytecode)
        assert_true(
            dm.arenas.interner.intern("srcpkg") in dm.mojoc.package_by_root_sym
        )
        var helper_ml = dm.lookup_ml_symbol(
            diag, sub_ml.value(), dm.arenas.interner.intern("Helper")
        )
        assert_true(helper_ml is not None)
        assert_equal(diag.committed_error_count(), 0)
    finally:
        _rm_rf(root)


def test_cross_boundary_mojoc_vs_mojo_source_cycles() raises:
    var root = "build/test_tmp_db_xbound_cyc"
    _rm_rf(root)
    makedirs(join(root, "srcpkg"), exist_ok=True)
    try:
        _write_text(
            join(root, "srcpkg", "__init__.mojo"),
            (
                "from std.collections import Optional, List\n"
                "struct ValidWrap:\n"
                "    var items: List[Optional[Int]]\n"
                "struct CrossNode:\n"
                "    var child: Optional[CrossNode]\n"
                "comptime MixCyc = Optional[MixCyc]\n"
                "comptime SrcCycA = SrcCycB\n"
                "comptime SrcCycB = SrcCycA\n"
            ),
        )
        var dm = DeclMaterializer()
        var diag = DiagnosticEngine()
        var ctx = EvalContext()
        var sp = FileSpan.INVALID
        var std_path = find_default_std_mojoc_path().value()
        var std_hdr = detect_active_std_mojoc_header().value().copy()
        dm.pg.expected_mojo_version = std_hdr.mojo_version.copy()
        dm.pg.expected_mlir_checksum = std_hdr.mlir_checksum.copy()
        dm.pg.include_dirs.append(
            String(std_path[byte = 0 : std_path.byte_length() - 10])
        )
        dm.pg.auto_import_dirs.append(root)

        # 1. Live std.mojoc Optional re-entry tolerated cleanly
        var opt_d = dm.lookup_user_symbol_path(
            diag, "std", ["collections", "Optional"]
        ).value()
        assert_true(
            dm.arenas.decls.get_entry(opt_d).source_kind
            == DeclOriginSource.mojoc_bytecode
        )
        assert_false(
            Bool(materialize_decl_with_cycle_guard(dm, diag, opt_d, sp, ctx))
        )
        dm.active_decls.push(opt_d, sp)
        assert_false(
            Bool(materialize_decl_with_cycle_guard(dm, diag, opt_d, sp, ctx))
        )
        dm.active_decls.pop(opt_d)
        assert_false(dm.arenas.decls.get_entry(opt_d).is_erroneous)
        assert_equal(diag.committed_error_count(), 0)

        # 2. ValidWrap & CrossNode resolve with 0 errors
        var valid_d = dm.lookup_user_symbol_path(
            diag, "srcpkg", ["ValidWrap"]
        ).value()
        assert_false(
            Bool(materialize_decl_with_cycle_guard(dm, diag, valid_d, sp, ctx))
        )
        _ = dm.materialize_decl_body(diag, valid_d)
        var cross_d = dm.lookup_user_symbol_path(
            diag, "srcpkg", ["CrossNode"]
        ).value()
        assert_false(
            Bool(materialize_decl_with_cycle_guard(dm, diag, cross_d, sp, ctx))
        )
        _ = dm.materialize_decl_body(diag, cross_d)
        assert_equal(diag.committed_error_count(), 0)

        # 3. Cross-boundary MixCyc = Optional[MixCyc] -> recursive-decl-cycle on MixCyc, Optional unpoisoned
        var mix_d = dm.lookup_user_symbol_path(
            diag, "srcpkg", ["MixCyc"]
        ).value()
        var mix_err = materialize_decl_with_cycle_guard(
            dm, diag, mix_d, sp, ctx
        )
        assert_true(Bool(mix_err))
        assert_true(dm.arenas.decls.get_entry(mix_d).is_erroneous)
        assert_false(dm.arenas.decls.get_entry(opt_d).is_erroneous)
        assert_equal(
            diag.get_record(mix_err.value()).code,
            "recursive-decl-cycle",
        )

        # 4. Cross-boundary ensure_referenced_from_bytecode + SrcCycA/SrcCycB
        var pkg_syms: List[UInt32] = [dm.arenas.interner.intern("srcpkg")]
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
        var init_d = dm.pg.init_decl_of_package[pkg_h.module_id]
        var srccyc_d = dm.lookup_ml_symbol(
            diag, init_d, dm.arenas.interner.intern("SrcCycA")
        ).value()
        var src_err = materialize_decl_with_cycle_guard(
            dm, diag, srccyc_d, sp, ctx
        )
        assert_true(Bool(src_err))
        assert_equal(
            diag.get_record(src_err.value()).code,
            "recursive-decl-cycle",
        )
        assert_true(len(diag.get_record(src_err.value()).notes) > 0)
    finally:
        _rm_rf(root)


def test_noop_comptime_eval_bridge_standalone() raises:
    """Verifies `NoopComptimeEvalBridge` works standalone in L2 `loader/` with
    zero `eval/` dependency: returns `None`/`False` and falls back to pure
    syntactic param-expr lowering."""
    var src = (
        "comptime MAGIC = 42\ndef identity(x: Int) -> Int:\n    return x\n"
    )
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var mod_id = dm.pg.ensure_top_level(dm.arenas)
    var fid = dm.files.register_file(
        "noop_bridge_test.mojo", src.copy(), mod_id, dm.arenas.interner
    )
    var fdecl = ScopeBuilder.index_file_module(
        dm,
        diag,
        fid,
        mod_id,
        dm.arenas.interner.intern("noop_bridge_test"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    var mscope = dm.arenas.decls.get_signature(fdecl).members_scope
    var magic_hits = dm.arenas.scopes.lookup_local(
        mscope, dm.arenas.interner.intern("MAGIC")
    )
    assert_equal(len(magic_hits), 1)
    var magic_decl = magic_hits[0]

    var bridge = NoopComptimeEvalBridge()
    var sig = dm.resolve_decl_signature_with_bridge(
        bridge, diag, magic_decl, FileSpan.INVALID
    )
    assert_true(sig.decl == magic_decl)
    assert_false(
        Bool(
            bridge.eval_alias_rhs(
                dm.arenas,
                dm.pg,
                dm.files,
                dm.decl_ast_ref,
                dm.builtin_inline_fns,
                dm.import_resolved_target,
                dm._prelude_scope,
                diag,
                magic_decl,
                FileSpan.INVALID,
            )
        )
    )

    var int_tid = dm.arenas.types.intern(TypeKind.mlir_index_type())
    var pe_5 = dm.arenas.param_exprs.make_int(5, int_tid)
    var pe_3 = dm.arenas.param_exprs.make_int(3, int_tid)
    var neg_pe = dm.eval_sig_unary_op_with_bridge(
        bridge, diag, AstUnaryOp.neg, pe_5, int_tid
    )
    assert_true(neg_pe.is_valid())
    assert_equal(dm.arenas.param_exprs._as_int_val(neg_pe).value()[0], -5)

    var sum_pe = dm.eval_sig_binary_op_with_bridge(
        bridge, diag, AstBinaryOp.add, pe_5, pe_3, int_tid
    )
    assert_true(sum_pe.is_valid())
    assert_equal(dm.arenas.param_exprs._as_int_val(sum_pe).value()[0], 8)

    var cops: List[AstBinaryOp] = [AstBinaryOp.cmp_lt, AstBinaryOp.cmp_lt]
    var pe_9 = dm.arenas.param_exprs.make_int(9, int_tid)
    var ops: List[ParamExprId] = [pe_3, pe_5, pe_9]
    var ch_pe = dm.eval_sig_chained_cmp_with_bridge(
        bridge, diag, ImmSpan(cops), ImmSpan(ops), int_tid
    )
    assert_true(ch_pe.is_valid())
    assert_true(dm.arenas.param_exprs._as_bool_val(ch_pe).value())


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_loader_decl_bridge", filter)
    runner.run(
        "test_scope_builder_indexes_all_mojo_13_decls",
        test_scope_builder_indexes_all_mojo_13_decls,
    )
    runner.run(
        "test_active_decl_stack_source_cycle_vs_self_ref_struct",
        test_active_decl_stack_source_cycle_vs_self_ref_struct,
    )
    runner.run(
        "test_dual_self_referential_init_guard_and_extensions",
        test_dual_self_referential_init_guard_and_extensions,
    )
    runner.run(
        "test_cross_boundary_referenced_from_bytecode_and_std_unresolved_imports",
        test_cross_boundary_referenced_from_bytecode_and_std_unresolved_imports,
    )
    runner.run(
        "test_reexported_submodule_leaf_and_source_package_ml_symbol_lookup",
        test_reexported_submodule_leaf_and_source_package_ml_symbol_lookup,
    )
    runner.run(
        "test_cross_boundary_mojoc_vs_mojo_source_cycles",
        test_cross_boundary_mojoc_vs_mojo_source_cycles,
    )
    runner.run(
        "test_noop_comptime_eval_bridge_standalone",
        test_noop_comptime_eval_bridge_standalone,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
