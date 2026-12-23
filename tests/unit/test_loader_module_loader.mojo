"""Unit tests for mo_check.loader.module_loader (ModuleLoader, PackageProvider, precedence, aliases, dep edges)."""

from std.collections import ImmSpan, List
from std.os import listdir, makedirs, remove, rmdir, symlink
from std.os.path import exists, isdir, isfile, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine, DiagnosticSeverity
from mo_check.ir.ids import (
    DeclId,
    DiagId,
    FileId,
    FileSpan,
    ModuleId,
    ScopeId,
    SliceSpan,
)
from mo_check.loader.module_loader import (
    ModuleSpec,
    ModuleSpecKind,
    PackageGraphArena,
    PackageHandle,
    PackageProvider,
    SourceFileTable,
    _DiscoveredCandidate,
    is_source_package_dir,
    outside_source_packages,
    takes_import_precedence,
)
from mo_check.mojoc.materializer import MojocArenas, MojocMaterializer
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


def test_precedence_and_raw_filename_tie_break() raises:
    assert_true(
        ModuleSpecKind.source_package.rank() < ModuleSpecKind.precompiled.rank()
    )
    assert_true(
        ModuleSpecKind.precompiled.rank() < ModuleSpecKind.source_module.rank()
    )
    assert_true(
        ModuleSpecKind.source_module.rank() < ModuleSpecKind.source_dir.rank()
    )

    var a_cand = _DiscoveredCandidate(
        ModuleSpecKind.source_module,
        "/tmp_a/foo.mojo",
        "foo.mojo",
        "/real/zzz.mojo",
        1,
    )
    var b_cand = _DiscoveredCandidate(
        ModuleSpecKind.source_module,
        "/tmp_b/foo.🔥",
        "foo.🔥",
        "/real/aaa.mojo",
        1,
    )
    # Tie-break compares raw_filename BEFORE canonical_path ("foo.mojo" < "foo.🔥")
    assert_true(takes_import_precedence(a_cand, b_cand))
    assert_false(takes_import_precedence(b_cand, a_cand))


def test_search_dir_order_and_outside_source_packages() raises:
    var root = "build/test_tmp_ml_order"
    _rm_rf(root)
    makedirs(join(root, "r1"), exist_ok=True)
    makedirs(join(root, "r2"), exist_ok=True)
    makedirs(join(root, "ws", "outer_pkg", "inner_pkg"), exist_ok=True)
    makedirs(join(root, "inc"), exist_ok=True)
    try:
        _write_text(join(root, "ws", "outer_pkg", "__init__.mojo"), "")
        _write_text(
            join(root, "ws", "outer_pkg", "inner_pkg", "__init__.mojo"), ""
        )
        var main_file = join(root, "ws", "outer_pkg", "inner_pkg", "entry.mojo")
        _write_text(main_file, "")

        # outside_source_packages walks upward past nested source_packages to ws
        var out = outside_source_packages(
            join(root, "ws", "outer_pkg", "inner_pkg")
        )
        assert_true(out.endswith("ws"))
        assert_false(is_source_package_dir(out))

        var arenas = MojocArenas()
        var diag = DiagnosticEngine()
        var pg = PackageGraphArena()
        var files = SourceFileTable()
        pg.auto_import_dirs.append(join(root, "r1"))
        pg.auto_import_dirs.append(join(root, "r2"))
        pg.include_dirs.append(join(root, "inc"))
        pg.main_file_id = files.register_file(
            main_file, "", ModuleId.INVALID, arenas.interner
        )

        var dirs = PackageProvider.build_search_dirs(pg, files)
        assert_equal(len(dirs), 4)
        assert_true(dirs[0].endswith("r1"))
        assert_true(dirs[1].endswith("r2"))
        assert_true(dirs[2].endswith("ws"))
        assert_true(dirs[3].endswith("inc"))

        # Top-level search skips source_package roots and respects r1 > r2 > ws > inc
        _write_text(join(root, "r2", "foo.mojo"), "")
        _write_text(join(root, "ws", "foo.mojo"), "")
        var mod_syms: List[UInt32] = [arenas.interner.intern("foo")]
        var spec = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(mod_syms)
        )
        assert_true(spec.kind == ModuleSpecKind.source_module)
        assert_true("r2" in arenas.interner.resolve(spec.canonical_path_sym))

        # Skipping a source_package when passed as -I root
        pg.auto_import_dirs.insert(0, join(root, "ws", "outer_pkg"))
        _write_text(join(root, "ws", "outer_pkg", "foo.mojo"), "")
        var spec2 = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(mod_syms)
        )
        assert_true("r2" in arenas.interner.resolve(spec2.canonical_path_sym))
    finally:
        _rm_rf(root)


def test_source_package_precedence_and_inside_pkg_mojoc_suppression() raises:
    var root = "build/test_tmp_ml_prec"
    _rm_rf(root)
    makedirs(join(root, "r1", "pkg"), exist_ok=True)
    try:
        _write_text(join(root, "r1", "pkg", "__init__.mojo"), "")
        _write_text(join(root, "r1", "pkg.mojoc"), "CORRUPT")
        _write_text(join(root, "r1", "pkg.mojo"), "")
        # Inside pkg, sub.mojoc MUST be ignored in favor of sub.mojo
        _write_text(join(root, "r1", "pkg", "sub.mojoc"), "CORRUPT")
        _write_text(join(root, "r1", "pkg", "sub.mojo"), "")

        var arenas = MojocArenas()
        var diag = DiagnosticEngine()
        var pg = PackageGraphArena()
        var files = SourceFileTable()
        pg.auto_import_dirs.append(join(root, "r1"))

        var pkg_sub: List[UInt32] = [
            arenas.interner.intern("pkg"),
            arenas.interner.intern("sub"),
        ]
        var spec = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(pkg_sub)
        )
        assert_true(spec.kind == ModuleSpecKind.source_module)
        assert_true(
            arenas.interner.resolve(spec.canonical_path_sym).endswith(
                "sub.mojo"
            )
        )

        # --disable-prebuilt-packages ignores top-level .mojoc in favor of .mojo
        _write_text(join(root, "r1", "only_pre.mojoc"), "CORRUPT")
        _write_text(join(root, "r1", "only_pre.mojo"), "")
        var pre_syms: List[UInt32] = [arenas.interner.intern("only_pre")]
        var spec_pre = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(pre_syms)
        )
        assert_true(spec_pre.kind == ModuleSpecKind.precompiled)

        pg.disable_prebuilt_packages = True
        var spec_src = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(pre_syms)
        )
        assert_true(spec_src.kind == ModuleSpecKind.source_module)
    finally:
        _rm_rf(root)


def test_source_dir_merging_and_ambiguity_diagnostic() raises:
    var root = "build/test_tmp_ml_ns"
    _rm_rf(root)
    makedirs(join(root, "r1", "ns"), exist_ok=True)
    makedirs(join(root, "r2", "ns"), exist_ok=True)
    try:
        _write_text(join(root, "r1", "ns", "alpha.mojo"), "comptime A = 1\n")
        _write_text(join(root, "r2", "ns", "beta.mojo"), "comptime B = 2\n")

        var arenas = MojocArenas()
        var diag = DiagnosticEngine()
        var mojoc_mat = MojocMaterializer()
        var pg = PackageGraphArena()
        var files = SourceFileTable()
        pg.auto_import_dirs.append(join(root, "r1"))
        pg.auto_import_dirs.append(join(root, "r2"))

        var ns_sym = arenas.interner.intern("ns")
        var ns_parts: List[UInt32] = [ns_sym]
        var ns_spec = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(ns_parts)
        )
        assert_true(ns_spec.kind == ModuleSpecKind.source_dir)

        var empty_ns = List[UInt32]()
        var ns_h = PackageProvider.load_package(
            pg, mojoc_mat, arenas, diag, files, ns_spec, ImmSpan(empty_ns)
        )
        assert_false(ns_h.init_scope.is_valid())
        var nested = pg.nested_modules_snapshot(ns_h.module_id)
        assert_equal(len(nested), 2)

        # Colliding closed candidates across r1/ns and r2/ns -> ambiguous import error
        _write_text(join(root, "r1", "ns", "dup.mojo"), "")
        _write_text(join(root, "r2", "ns", "dup.mojo"), "")
        var dup_parts: List[UInt32] = [ns_sym, arenas.interner.intern("dup")]
        var loc = FileSpan(FileId(0), 0, 10)
        var res = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan(dup_parts),
            0,
            ImmSpan(empty_ns),
            loc,
            False,
        )
        assert_true(res[0] is None)
        assert_true(res[1])
        assert_equal(diag.committed_error_count(), 1)
        assert_equal(diag.records[0].code, "import-ambiguous")
        assert_true("ambiguous import 'dup'" in diag.records[0].message)
    finally:
        _rm_rf(root)


def test_canonical_alias_dedup_warning_and_dep_edges() raises:
    var root = "build/test_tmp_ml_alias"
    _rm_rf(root)
    makedirs(join(root, "sub"), exist_ok=True)
    try:
        var mod_path = join(root, "sub", "shared.mojo")
        _write_text(mod_path, "comptime X = 1\n")
        var main_path = join(root, "main.mojo")
        _write_text(main_path, "import sub.shared\nimport shared\n")

        var arenas = MojocArenas()
        var diag = DiagnosticEngine()
        var mojoc_mat = MojocMaterializer()
        var pg = PackageGraphArena()
        var files = SourceFileTable()
        pg.auto_import_dirs.append(root)
        pg.auto_import_dirs.append(join(root, "sub"))
        var main_fid = files.open_file_from_disk(
            main_path, ModuleId.INVALID, arenas.interner
        )
        pg.main_file_id = main_fid

        var p1: List[UInt32] = [
            arenas.interner.intern("sub"),
            arenas.interner.intern("shared"),
        ]
        var s1 = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(p1)
        )
        var ns1 = pg.syms_snapshot(s1.namespace_path)
        var loc1 = FileSpan(main_fid, 0, 17)
        var h1 = PackageProvider.load_package(
            pg, mojoc_mat, arenas, diag, files, s1, ImmSpan(ns1), loc1
        )
        assert_false(h1.alias_of.is_valid())

        var p2: List[UInt32] = [arenas.interner.intern("shared")]
        var s2 = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(p2)
        )
        var ns2 = pg.syms_snapshot(s2.namespace_path)
        var loc2 = FileSpan(main_fid, 18, 31)
        var h2 = PackageProvider.load_package(
            pg, mojoc_mat, arenas, diag, files, s2, ImmSpan(ns2), loc2
        )
        assert_true(h2.alias_of == h1.module_id)
        assert_equal(diag.committed_warning_count(), 1)
        assert_equal(diag.records[0].code, "import-alias-warning")
        assert_true("name the same module" in diag.records[0].message)
        assert_equal(len(diag.records[0].notes), 1)
        assert_true(
            "is the name used in error messages"
            in diag.records[0].notes[0].message
        )

        # Dep edges recorded to target file, excluding erroneous modules
        PackageProvider.record_module_import_dep_edges(
            pg, main_fid, h2.module_id
        )
        assert_true(main_fid in pg.dep_edges)
        assert_equal(len(pg.dep_edges[main_fid]), 1)

        var err_mod = pg.alloc_module_slot(h1.copy())
        pg.is_erroneous_module[err_mod] = DiagId(0)
        PackageProvider.record_module_import_dep_edges(pg, main_fid, err_mod)
        assert_equal(len(pg.dep_edges[main_fid]), 1)
    finally:
        _rm_rf(root)


def test_source_dir_lazy_ambiguity_and_handle_dedup_and_caveats() raises:
    var root = "build/test_tmp_ml_r2_bugs"
    _rm_rf(root)
    makedirs(join(root, "ws", "ns", "pkg"), exist_ok=True)
    makedirs(join(root, "r1", "ns"), exist_ok=True)
    makedirs(join(root, "r2", "ns"), exist_ok=True)
    makedirs(join(root, "extra"), exist_ok=True)
    try:
        # Bug #1: unimported colliding siblings must NOT emit import-ambiguous;
        # repeated load_package on SourceDir must reuse the same ModuleId.
        _write_text(join(root, "r1", "ns", "only1.mojo"), "comptime O1 = 1\n")
        _write_text(join(root, "r2", "ns", "only2.mojo"), "comptime O2 = 2\n")
        _write_text(join(root, "ws", "ns", "wsonly.mojo"), "comptime W = 3\n")
        _write_text(join(root, "r1", "ns", "collide.mojo"), "comptime C = 1\n")
        _write_text(join(root, "r2", "ns", "collide.mojo"), "comptime C = 2\n")

        var arenas = MojocArenas()
        var diag = DiagnosticEngine()
        var mojoc_mat = MojocMaterializer()
        var pg = PackageGraphArena()
        var files = SourceFileTable()
        pg.auto_import_dirs.append(join(root, "ws"))
        pg.auto_import_dirs.append(join(root, "r1"))
        pg.auto_import_dirs.append(join(root, "r2"))

        var ns_sym = arenas.interner.intern("ns")
        var ns_parts: List[UInt32] = [ns_sym]
        var ns_spec = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(ns_parts)
        )
        var empty_ns = List[UInt32]()
        var h1 = PackageProvider.load_package(
            pg, mojoc_mat, arenas, diag, files, ns_spec, ImmSpan(empty_ns)
        )
        var h2 = PackageProvider.load_package(
            pg, mojoc_mat, arenas, diag, files, ns_spec, ImmSpan(empty_ns)
        )
        assert_true(h1.module_id == h2.module_id)
        assert_equal(diag.committed_error_count(), 0)

        # Explicitly requesting ns.collide emits import-ambiguous once
        var collide_parts: List[UInt32] = [
            ns_sym,
            arenas.interner.intern("collide"),
        ]
        var col_res = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan(collide_parts),
            0,
            ImmSpan(empty_ns),
            FileSpan(FileId(0), 0, 5),
            False,
        )
        assert_true(col_res[0] is None)
        assert_true(col_res[1])
        assert_equal(diag.committed_error_count(), 1)
        assert_equal(diag.records[0].code, "import-ambiguous")

        # Bug #4: precompiled .mojoc under SourceDir preserves package_name_sym for len >= 3
        _write_text(join(root, "r1", "ns", "motoml.mojoc"), "DUMMY")
        var motoml_sub: List[UInt32] = [
            ns_sym,
            arenas.interner.intern("motoml"),
            arenas.interner.intern("sub"),
        ]
        var pre_spec = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(motoml_sub)
        )
        assert_true(pre_spec.kind == ModuleSpecKind.precompiled)
        assert_equal(
            arenas.interner.resolve(pre_spec.package_name_sym), "motoml"
        )
        var pre_ns = pg.syms_snapshot(pre_spec.namespace_path)
        assert_equal(len(pre_ns), 1)
        assert_equal(arenas.interner.resolve(pre_ns[0]), "ns")

        # Caveat #1: empty auto_import_dirs entries must not shift extra search_roots past working_dir
        var pg_c1 = PackageGraphArena()
        pg_c1.auto_import_dirs.append("")
        pg_c1.auto_import_dirs.append(join(root, "r1"))
        _write_text(join(root, "extra", "target.mojo"), "")
        _write_text(join(root, "ws", "target.mojo"), "")
        var extra_roots: List[UInt32] = [
            arenas.interner.intern(join(root, "extra"))
        ]
        var target_parts: List[UInt32] = [arenas.interner.intern("target")]
        var c1_res = PackageProvider.try_resolve_module_spec(
            pg_c1,
            arenas,
            diag,
            files,
            ImmSpan(target_parts),
            arenas.interner.intern(join(root, "ws")),
            ImmSpan(extra_roots),
        )
        assert_true(c1_res[0] is not None)
        assert_true(
            "extra"
            in arenas.interner.resolve(c1_res[0].value().canonical_path_sym)
        )

        # Caveat #2: climbing dots > 1 into a SourceDir parent rejects as no known parent package
        _write_text(join(root, "ws", "ns", "pkg", "__init__.mojo"), "")
        _write_text(join(root, "ws", "ns", "pkg", "sub.mojo"), "")
        var pkg_parts: List[UInt32] = [
            ns_sym,
            arenas.interner.intern("pkg"),
            arenas.interner.intern("sub"),
        ]
        var sub_spec = PackageProvider.resolve_module_spec(
            pg, arenas, diag, files, ImmSpan(pkg_parts)
        )
        var sub_ns = pg.syms_snapshot(sub_spec.namespace_path)
        var ns_pkg_spec = PackageProvider.resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan([ns_sym, arenas.interner.intern("pkg")]),
        )
        var pkg_h = PackageProvider.load_package(
            pg,
            mojoc_mat,
            arenas,
            diag,
            files,
            ns_pkg_spec,
            ImmSpan([ns_sym]),
            FileSpan.INVALID,
            h1.module_id,
        )
        var sub_h = PackageProvider.load_package(
            pg,
            mojoc_mat,
            arenas,
            diag,
            files,
            sub_spec,
            ImmSpan(sub_ns),
            FileSpan.INVALID,
            pkg_h.module_id,
        )
        var rel_res = PackageProvider.resolve_relative_import_base(
            pg, arenas, diag, sub_h.module_id, 2, FileSpan(FileId(0), 0, 5)
        )
        assert_false(rel_res[0])
        assert_equal(diag.committed_error_count(), 2)
        assert_true(
            "attempted relative import with no known parent package"
            in diag.records[1].message
        )
    finally:
        _rm_rf(root)


def test_mojoc_mount_validation_and_missing_module_max_note() raises:
    var root = "build/test_tmp_ml_mount"
    _rm_rf(root)
    makedirs(join(root, "ns"), exist_ok=True)
    try:
        var std_path = find_default_std_mojoc_path().value()
        var std_hdr = detect_active_std_mojoc_header().value().copy()
        var arenas = MojocArenas()
        var diag = DiagnosticEngine()
        var mojoc_mat = MojocMaterializer()
        var pg = PackageGraphArena()
        var files = SourceFileTable()
        pg.expected_mojo_version = std_hdr.mojo_version.copy()
        pg.expected_mlir_checksum = std_hdr.mlir_checksum.copy()

        # Mounting root std.mojoc under namespace "ns" must fail with import-mojoc-mount-invalid
        var ns_sym = arenas.interner.intern("ns")
        var std_sym = arenas.interner.intern("std")
        var ns_parts: List[UInt32] = [ns_sym]
        var bad_spec = ModuleSpec(
            ModuleSpecKind.precompiled,
            arenas.interner.intern(std_path),
            std_sym,
            pg.push_syms(ImmSpan(ns_parts)),
        )
        var bad_h = PackageProvider.load_package(
            pg,
            mojoc_mat,
            arenas,
            diag,
            files,
            bad_spec,
            ImmSpan(ns_parts),
            FileSpan(FileId(0), 0, 5),
        )
        assert_true(bad_h.module_id in pg.is_erroneous_module)
        assert_equal(diag.committed_error_count(), 1)
        assert_equal(diag.records[0].code, "import-mojoc-mount-invalid")
        assert_true(
            "must be imported directly from an import root"
            in diag.records[0].message
        )

        # Valid root std.mojoc mount populates init_scope & nested_modules
        var good_spec = ModuleSpec(
            ModuleSpecKind.precompiled,
            arenas.interner.intern(std_path),
            std_sym,
            SliceSpan.EMPTY,
        )
        var empty_ns = List[UInt32]()
        var good_h = PackageProvider.load_package(
            pg,
            mojoc_mat,
            arenas,
            diag,
            files,
            good_spec,
            ImmSpan(empty_ns),
            FileSpan.INVALID,
        )
        assert_false(good_h.module_id in pg.is_erroneous_module)
        assert_true(len(pg.nested_modules_snapshot(good_h.module_id)) > 0)

        # Missing std.gpu note
        var gpu_parts: List[UInt32] = [
            std_sym,
            arenas.interner.intern("gpu"),
        ]
        var did = PackageProvider.emit_missing_module_diagnostic(
            arenas, diag, ImmSpan(gpu_parts), FileSpan(FileId(0), 0, 5)
        )
        assert_equal(diag.records[Int(did.raw)].code, "import-not-found")
        assert_equal(len(diag.records[Int(did.raw)].notes), 1)
        assert_true(
            "from max.gpu" in diag.records[Int(did.raw)].notes[0].message
        )
    finally:
        _rm_rf(root)


def test_relative_import_errors() raises:
    var arenas = MojocArenas()
    var diag = DiagnosticEngine()
    var pg = PackageGraphArena()
    var top_mod = pg.ensure_top_level(arenas)
    var mod_sym = arenas.interner.intern("standalone")
    var standalone_spec = ModuleSpec(
        ModuleSpecKind.source_module,
        arenas.interner.intern("/tmp/standalone.mojo"),
        mod_sym,
        SliceSpan.EMPTY,
    )
    var standalone_mod = pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            ScopeId.INVALID,
            SliceSpan.EMPTY,
            standalone_spec^,
            ModuleId.INVALID,
        )
    )
    pg.module_parent[standalone_mod] = top_mod

    var r1 = PackageProvider.resolve_relative_import_base(
        pg, arenas, diag, standalone_mod, 1, FileSpan(FileId(0), 0, 4)
    )
    assert_false(r1[0])
    assert_equal(diag.records[0].code, "import-relative-top-level")
    assert_true(
        "cannot import relative to a top-level package"
        in diag.records[0].message
    )

    # Inside a 1-level package, dots == 2 exceeds parent depth
    var pkg_spec = ModuleSpec(
        ModuleSpecKind.source_package,
        arenas.interner.intern("/tmp/pkg"),
        arenas.interner.intern("pkg"),
        SliceSpan.EMPTY,
    )
    var pkg_mod = pg.alloc_module_slot(
        PackageHandle(
            ModuleId.INVALID,
            DeclId.INVALID,
            ScopeId.INVALID,
            SliceSpan.EMPTY,
            pkg_spec^,
            ModuleId.INVALID,
        )
    )
    pg.module_parent[pkg_mod] = top_mod
    var r2 = PackageProvider.resolve_relative_import_base(
        pg, arenas, diag, pkg_mod, 2, FileSpan(FileId(0), 5, 10)
    )
    assert_false(r2[0])
    assert_true(
        "attempted relative import with no known parent package"
        in diag.records[1].message
    )


def test_plain_subdir_namespace_chain_no_bare_leak() raises:
    """Mojo 1.3.0 plain-subdir namespace rule: non-package subdirectories act
    only as namespace chains (`nested.plain.deep_mod`) and do NOT leak bare
    module names (`deep_mod`, `leaked_mod`) into top-level import lookup.
    """
    var root = "build/test_tmp_ml_plain_subdir_ns"
    _rm_rf(root)
    makedirs(join(root, "sr", "nested", "plain"), exist_ok=True)
    makedirs(join(root, "sr", "sr_pkg", "plain"), exist_ok=True)
    try:
        _write_text(
            join(root, "sr", "nested", "plain", "deep_mod.mojo"),
            "comptime DEEP_V = 1\n",
        )
        _write_text(
            join(root, "sr", "sr_pkg", "__init__.mojo"),
            "comptime PKG_V = 2\n",
        )
        _write_text(
            join(root, "sr", "sr_pkg", "plain", "leaked_mod.mojo"),
            "comptime LEAK_V = 3\n",
        )

        var arenas = MojocArenas()
        var diag = DiagnosticEngine()
        var pg = PackageGraphArena()
        var files = SourceFileTable()
        pg.auto_import_dirs.append(join(root, "sr"))

        var empty_ns = List[UInt32]()
        var loc = FileSpan(FileId(0), 0, 8)

        # Bare `deep_mod` and `leaked_mod` MUST NOT resolve
        var bare_deep: List[UInt32] = [arenas.interner.intern("deep_mod")]
        var r_bare_deep = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan(bare_deep),
            0,
            ImmSpan(empty_ns),
            loc,
            False,
        )
        assert_true(r_bare_deep[0] is None)

        var bare_leak: List[UInt32] = [arenas.interner.intern("leaked_mod")]
        var r_bare_leak = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan(bare_leak),
            0,
            ImmSpan(empty_ns),
            loc,
            False,
        )
        assert_true(r_bare_leak[0] is None)

        # Dotted namespace chain `nested.plain.deep_mod` and `sr_pkg.plain.leaked_mod` MUST resolve
        var dotted_deep: List[UInt32] = [
            arenas.interner.intern("nested"),
            arenas.interner.intern("plain"),
            arenas.interner.intern("deep_mod"),
        ]
        var r_dot_deep = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan(dotted_deep),
            0,
            ImmSpan(empty_ns),
            loc,
            False,
        )
        assert_true(r_dot_deep[0].__bool__())
        if case .some(spec_d) = r_dot_deep[0]:
            assert_true(spec_d.kind == ModuleSpecKind.source_module)

        var dotted_pkg: List[UInt32] = [
            arenas.interner.intern("sr_pkg"),
            arenas.interner.intern("plain"),
            arenas.interner.intern("leaked_mod"),
        ]
        var r_dot_pkg = PackageProvider.try_resolve_module_spec(
            pg,
            arenas,
            diag,
            files,
            ImmSpan(dotted_pkg),
            0,
            ImmSpan(empty_ns),
            loc,
            False,
        )
        assert_true(r_dot_pkg[0].__bool__())
        if case .some(spec_p) = r_dot_pkg[0]:
            assert_true(spec_p.kind == ModuleSpecKind.source_module)
    finally:
        _rm_rf(root)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_loader_module_loader", filter)
    runner.run(
        "test_precedence_and_raw_filename_tie_break",
        test_precedence_and_raw_filename_tie_break,
    )
    runner.run(
        "test_search_dir_order_and_outside_source_packages",
        test_search_dir_order_and_outside_source_packages,
    )
    runner.run(
        "test_source_package_precedence_and_inside_pkg_mojoc_suppression",
        test_source_package_precedence_and_inside_pkg_mojoc_suppression,
    )
    runner.run(
        "test_source_dir_merging_and_ambiguity_diagnostic",
        test_source_dir_merging_and_ambiguity_diagnostic,
    )
    runner.run(
        "test_canonical_alias_dedup_warning_and_dep_edges",
        test_canonical_alias_dedup_warning_and_dep_edges,
    )
    runner.run(
        "test_source_dir_lazy_ambiguity_and_handle_dedup_and_caveats",
        test_source_dir_lazy_ambiguity_and_handle_dedup_and_caveats,
    )
    runner.run(
        "test_mojoc_mount_validation_and_missing_module_max_note",
        test_mojoc_mount_validation_and_missing_module_max_note,
    )
    runner.run("test_relative_import_errors", test_relative_import_errors)
    runner.run(
        "test_plain_subdir_namespace_chain_no_bare_leak",
        test_plain_subdir_namespace_chain_no_bare_leak,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
