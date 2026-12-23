"""Unit tests for M11 Wave 2: FrozenArc, CancelToken, FileSystemProvider, VfsStore, FileSnapshot, ModuleLoader I/O decoupling, and Phases 1-5 cancellation."""

from std.collections import ImmSpan, List
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.eval.assumptions import EvalBudget, EvalContext
from mo_check.eval.comptime_core import Phase4Summary
from mo_check.eval.stage1_fold import (
    ApplyInlinerMemo,
    eval_param_expr_with_inliner,
)
from mo_check.eval.target_env import DefinesTable, TargetDescriptor
from mo_check.ir.ids import DeclId, FileId, ModuleId, ScopeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.line_index import LspPosition
from mo_check.ir.origins import OriginArena
from mo_check.ir.param_expr import ParamExprStore, ParamOpCode
from mo_check.ir.sync import CancelToken, FrozenArc
from mo_check.ir.traits_ir import TraitRefArena
from mo_check.ir.types import TypeArena, TypeKind
from mo_check.lifetimes.pipeline import run_phase5_lifetimes
from mo_check.loader.decl_bridge import DeclMaterializer
from mo_check.loader.module_loader import (
    ModuleSpecKind,
    PackageProvider,
    canonicalize_or_norm_with_fs,
    is_source_package_dir_with_fs,
    outside_source_packages_with_fs,
)
from mo_check.sema.infer import run_phase3_sema
from mo_check.sema.phase5_seal import seal_for_phase5
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import parse_source, parse_tokens
from mo_check.vfs.cancel import (
    CancelToken as VfsCancelToken,
    FrozenArc as VfsFrozenArc,
)
from mo_check.vfs.fs import (
    AnyFileSystem,
    FsEntryKind,
    InMemoryFileSystem,
    OsFileSystem,
)
from mo_check.vfs.snapshot import (
    FileSnapshot,
    build_file_snapshot,
    compute_interface_fingerprint,
)
from mo_check.vfs.store import VfsStore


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


def _write_disk_text(path: String, content: String) raises:
    with open(path, "w") as fh:
        fh.write(content)


struct _ImmutablePayload(Movable):
    var label: String
    var nums: List[Int]

    def __init__(out self, label: String, var nums: List[Int]):
        self.label = label.copy()
        self.nums = nums^


def test_frozen_arc_shared_immutable_access_and_refcount() raises:
    var nums: List[Int] = [10, 20, 30]
    var arc1 = FrozenArc(_ImmutablePayload("snap", nums^))
    assert_equal(arc1.strong_count(), UInt64(1))
    assert_equal(arc1.get().label, "snap")
    assert_equal(len(arc1.get().nums), 3)
    assert_equal(arc1.ptr()[].nums[1], 20)

    # Share through VfsFrozenArc re-export alias and check ref-counting & identity
    var arc2: VfsFrozenArc[_ImmutablePayload] = arc1
    assert_equal(arc1.strong_count(), UInt64(2))
    assert_equal(arc2.strong_count(), UInt64(2))
    assert_true(arc1 is arc2)
    assert_equal(arc2.get().nums[2], 30)

    if len(arc1.get().nums) == 3:
        var arc3 = arc2
        assert_equal(arc1.strong_count(), UInt64(3))
        assert_equal(arc3.ptr()[].label, "snap")
    # arc3 dropped at scope exit
    assert_equal(arc1.strong_count(), UInt64(2))
    _ = arc2


def test_cancel_token_semantics_and_revisions() raises:
    # Lightweight batch default: never cancelled, no-op mutations
    var none_tok = CancelToken.none()
    assert_false(none_tok.enabled)
    assert_false(none_tok.is_cancelled())
    none_tok.cancel()
    _ = none_tok.bump_rev()
    assert_false(none_tok.is_cancelled())

    # Active token: explicit request cancellation propagates across clones
    var tok1 = VfsCancelToken.new(initial_rev=5)
    var tok1_clone = tok1
    assert_true(tok1.enabled)
    assert_equal(tok1.current_rev(), UInt64(5))
    assert_false(tok1.is_cancelled())
    assert_false(tok1_clone.is_cancelled())

    tok1.cancel()
    assert_true(tok1.is_cancelled())
    assert_true(tok1_clone.is_cancelled())
    assert_true(tok1_clone.is_request_cancelled())

    # Workspace revision bump cancels stale child requests while fresh child stays live
    var root = CancelToken.new(initial_rev=10)
    var req_old = root.child_for_request()
    assert_false(req_old.is_cancelled())

    var new_rev = root.bump_rev()
    assert_equal(new_rev, UInt64(11))
    assert_true(req_old.is_cancelled())
    assert_false(req_old.is_request_cancelled())

    var req_fresh = root.child_for_request()
    assert_false(req_fresh.is_cancelled())
    assert_equal(req_fresh.expected_rev, UInt64(11))


def test_in_memory_fs_and_vfs_store_overlay_shadowing_and_revert() raises:
    # 1. Pure InMemoryFileSystem (zero disk I/O)
    var mem = InMemoryFileSystem(working_dir="/virtual", fallback_to_os=False)
    mem.write_text("/virtual/pkg/__init__.mojo", "comptime V = 1\n")
    mem.write_text("/virtual/pkg/sub.mojo", "def f() -> Int:\n    return 1\n")
    mem.add_symlink("/virtual/link_sub.mojo", "/virtual/pkg/sub.mojo")

    assert_equal(mem.cwd(), "/virtual")
    assert_equal(mem.stat_kind("/virtual/pkg"), FsEntryKind.dir)
    assert_equal(mem.stat_kind("/virtual/pkg/sub.mojo"), FsEntryKind.file)
    assert_equal(mem.stat_kind("/virtual/missing.mojo"), FsEntryKind.missing)
    assert_equal(
        mem.realpath("/virtual/link_sub.mojo"), "/virtual/pkg/sub.mojo"
    )
    assert_equal(mem.read_text("pkg/__init__.mojo"), "comptime V = 1\n")

    var ents = mem.list_dir("/virtual/pkg")
    assert_equal(len(ents), 2)
    assert_equal(ents[0], "__init__.mojo")
    assert_equal(ents[1], "sub.mojo")

    # 2. VfsStore overlay shadowing a real disk file and reverting on clear_overlay
    var tmp_dir = String("/tmp/mo_check_m11_vfs_overlay_test")
    _rm_rf(tmp_dir)
    makedirs(tmp_dir)
    try:
        var disk_file = join(tmp_dir, "demo.mojo")
        var disk_src = String("def answer() -> Int:\n    return 41\n")
        _write_disk_text(disk_file, disk_src)

        var vfs = VfsStore()
        var interner = StringInterner()

        # Initial snapshot reads from disk and caches FrozenArc[FileSnapshot]
        var snap_disk_1 = vfs.get_snapshot(disk_file, interner)
        var snap_disk_2 = vfs.get_snapshot(disk_file, interner)
        assert_true(snap_disk_1 is snap_disk_2)
        assert_equal(snap_disk_1.get().source, disk_src)
        assert_false(vfs.has_overlay(disk_file))

        # Overlay shadows disk file + unsaved virtual file appears in list_dir
        var overlay_src = String("def answer() -> Int:\n    return 42\n")
        var rev1 = vfs.set_overlay(disk_file, overlay_src)
        var unsaved_file = join(tmp_dir, "unsaved_new.mojo")
        _ = vfs.set_overlay(
            unsaved_file, "def helper() -> Int:\n    return 7\n"
        )
        assert_true(vfs.has_overlay(disk_file))
        assert_equal(vfs.read_text(disk_file), overlay_src)

        var snap_ov = vfs.get_snapshot(disk_file, interner)
        assert_false(snap_ov is snap_disk_1)
        assert_equal(snap_ov.get().source, overlay_src)
        assert_equal(snap_ov.get().revision, rev1)
        # Body-only overlay change keeps interface_fingerprint identical!
        assert_equal(
            snap_ov.get().interface_fingerprint,
            snap_disk_1.get().interface_fingerprint,
        )

        var listed = vfs.list_dir(tmp_dir)
        var found_demo = False
        var found_unsaved = False
        for i in range(len(listed)):
            if listed[i] == "demo.mojo":
                found_demo = True
            elif listed[i] == "unsaved_new.mojo":
                found_unsaved = True
        assert_true(found_demo)
        assert_true(found_unsaved)

        # clear_overlay reverts back to the original disk contents
        _ = vfs.clear_overlay(disk_file)
        assert_false(vfs.has_overlay(disk_file))
        assert_equal(vfs.read_text(disk_file), disk_src)
        var snap_reverted = vfs.get_snapshot(disk_file, interner)
        assert_equal(snap_reverted.get().source, disk_src)
    finally:
        _rm_rf(tmp_dir)


def test_file_snapshot_line_index_imports_mentions_and_fingerprint() raises:
    var interner = StringInterner()
    var base_src = String(
        "from pkg.sub import Foo as Bar\n"
        "import alpha.beta as ab\n"
        "\n"
        "comptime FACTOR: Int = 2\n"
        "\n"
        "trait Printable:\n"
        "    def show(self) -> Int: ...\n"
        "\n"
        "enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "\n"
        "union Shape:\n"
        "    case unit()\n"
        "    case rect(Int, Int)\n"
        "\n"
        "struct Point(Printable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "\n"
        "    def show(self) -> Int:\n"
        '        """Original docstring."""\n'
        "        var tmp = self.x + self.y\n"
        "        return tmp * FACTOR\n"
    )
    var snap_base = build_file_snapshot(
        FileId(0), "/v/base.mojo", 1, base_src.copy(), interner
    )
    assert_false(snap_base.was_cancelled)
    assert_equal(len(snap_base.parse_diags), 0)

    # FileLineIndex check
    var pos_factor = snap_base.line_index.utf16_pos(
        snap_base.source,
        UInt32(snap_base.source.find("comptime FACTOR").value()),
    )
    assert_equal(pos_factor, LspPosition(3, 0))

    # import_specs check
    assert_equal(len(snap_base.import_specs), 2)
    assert_true(snap_base.import_specs[0].is_from)
    assert_equal(len(snap_base.import_specs[0].module_path), 2)
    assert_equal(snap_base.import_specs[0].module_path[0], "pkg")
    assert_equal(snap_base.import_specs[0].module_path[1], "sub")
    assert_equal(snap_base.import_specs[0].name, "Foo")
    assert_equal(snap_base.import_specs[0].alias_name, "Bar")
    assert_false(snap_base.import_specs[1].is_from)
    assert_equal(snap_base.import_specs[1].alias_name, "ab")

    # mentioned_syms / mentioned_names check
    assert_true(snap_base.mentions_name("Point"))
    assert_true(snap_base.mentions_name("FACTOR"))
    assert_true(snap_base.mentions_name("tmp"))
    assert_true(snap_base.mentions_sym(interner.intern("Printable")))
    assert_false(snap_base.mentions_name("NeverMentionedAnywhere"))

    # Body-only + comment + whitespace + docstring edit -> IDENTICAL interface_fingerprint!
    var body_edit_src = String(
        "# Added leading comment\n"
        "from pkg.sub import Foo as Bar\n"
        "import alpha.beta as ab\n"
        "\n"
        "comptime FACTOR: Int = 2\n"
        "\n"
        "trait Printable:\n"
        "    def show(self) -> Int: ...\n"
        "\n"
        "enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "\n"
        "union Shape:\n"
        "    case unit()\n"
        "    case rect(Int, Int)\n"
        "\n"
        "struct Point(Printable):\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "\n"
        "    def show(self) -> Int:\n"
        '        """Completely rewritten docstring."""\n'
        "        var a = self.x * 10\n"
        "        var b = self.y * 20\n"
        "        return a + b + 999\n"
    )
    var snap_body_edit = build_file_snapshot(
        FileId(0), "/v/base.mojo", 2, body_edit_src^, interner
    )
    assert_equal(
        snap_body_edit.interface_fingerprint,
        snap_base.interface_fingerprint,
        "body/comment/docstring edit must keep interface_fingerprint identical",
    )

    # Signature edit (return type Int -> Float64) -> DISTINCT fingerprint
    var sig_edit_src = base_src.replace(
        "def show(self) -> Int:\n", "def show(self) -> Float64:\n"
    )
    var snap_sig_edit = build_file_snapshot(
        FileId(0), "/v/base.mojo", 3, sig_edit_src^, interner
    )
    assert_not_equal(
        snap_sig_edit.interface_fingerprint,
        snap_base.interface_fingerprint,
        "return type edit must change interface_fingerprint",
    )

    # Import edit -> DISTINCT fingerprint
    var import_edit_src = base_src.replace(
        "from pkg.sub import Foo as Bar", "from pkg.sub import Baz as Bar"
    )
    var snap_import_edit = build_file_snapshot(
        FileId(0), "/v/base.mojo", 4, import_edit_src^, interner
    )
    assert_not_equal(
        snap_import_edit.interface_fingerprint,
        snap_base.interface_fingerprint,
        "import edit must change interface_fingerprint",
    )

    # Struct field edit -> DISTINCT fingerprint
    var field_edit_src = base_src.replace(
        "    var y: Int\n", "    var y: Int\n    var z: Int\n"
    )
    var snap_field_edit = build_file_snapshot(
        FileId(0), "/v/base.mojo", 5, field_edit_src^, interner
    )
    assert_not_equal(
        snap_field_edit.interface_fingerprint,
        snap_base.interface_fingerprint,
        "struct field edit must change interface_fingerprint",
    )

    # Enum case edit -> DISTINCT fingerprint
    var enum_edit_src = base_src.replace(
        "    case blue\n", "    case blue\n    case green\n"
    )
    var snap_enum_edit = build_file_snapshot(
        FileId(0), "/v/base.mojo", 6, enum_edit_src^, interner
    )
    assert_not_equal(
        snap_enum_edit.interface_fingerprint,
        snap_base.interface_fingerprint,
        "enum case edit must change interface_fingerprint",
    )

    # Comptime alias value edit -> DISTINCT fingerprint
    var ct_edit_src = base_src.replace(
        "comptime FACTOR: Int = 2", "comptime FACTOR: Int = 3"
    )
    var snap_ct_edit = build_file_snapshot(
        FileId(0), "/v/base.mojo", 7, ct_edit_src^, interner
    )
    assert_not_equal(
        snap_ct_edit.interface_fingerprint,
        snap_base.interface_fingerprint,
        "comptime alias value edit must change interface_fingerprint",
    )


def test_module_loader_pure_in_memory_and_overlay_shadowing() raises:
    # 1. Pure in-memory package tree (ZERO files on disk!)
    var mem = InMemoryFileSystem(working_dir="/mem_ws", fallback_to_os=False)
    mem.write_text("/mem_ws/mypkg/__init__.mojo", "comptime PKG_VER = 1\n")
    mem.write_text(
        "/mem_ws/mypkg/calc.mojo",
        "def add_one(x: Int) -> Int:\n    return x + 1\n",
    )
    mem.write_text(
        "/mem_ws/main.mojo",
        "from mypkg.calc import add_one\ndef main():\n    pass\n",
    )

    assert_true(is_source_package_dir_with_fs(mem, "/mem_ws/mypkg"))
    assert_equal(
        outside_source_packages_with_fs(mem, "/mem_ws/mypkg"), "/mem_ws"
    )

    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    dm.files.use_in_memory_fs(mem^)
    dm.pg.disable_prebuilt_packages = True
    dm.pg.auto_import_dirs.append("/mem_ws")

    var main_fid = dm.files.open_file_from_disk(
        "/mem_ws/main.mojo", ModuleId.INVALID, dm.arenas.interner
    )
    dm.pg.main_file_id = main_fid
    assert_true(main_fid.is_valid())

    var parts: List[UInt32] = [dm.arenas.interner.intern("mypkg")]
    var pkg_spec = PackageProvider.resolve_module_spec(
        dm.pg, dm.arenas, diag, dm.files, ImmSpan(parts)
    )
    assert_equal(pkg_spec.kind, ModuleSpecKind.source_package)

    var pkg_h = PackageProvider.load_package(
        dm.pg, dm.mojoc, dm.arenas, diag, dm.files, pkg_spec
    )
    assert_true(pkg_h.module_id.is_valid())
    var nested = dm.pg.nested_modules_snapshot(pkg_h.module_id)
    assert_equal(len(nested), 1)

    var calc_h = PackageProvider.ensure_source_child_loaded(
        dm.pg, dm.mojoc, dm.arenas, diag, dm.files, nested[0]
    )
    assert_true(calc_h.root_decl.is_valid())
    var calc_fid = dm.pg.file_of_module[calc_h.module_id]
    assert_true("add_one" in dm.files.entries[Int(calc_fid.raw)].text)
    assert_equal(len(diag.committed_records()), 0)

    # 2. Overlay shadowing a real disk package via VfsStore.to_filesystem()
    var tmp_dir = String("/tmp/mo_check_m11_loader_overlay_test")
    _rm_rf(tmp_dir)
    var pkg_dir = join(tmp_dir, "diskpkg")
    makedirs(pkg_dir)
    try:
        _write_disk_text(join(pkg_dir, "__init__.mojo"), "comptime D = 1\n")
        var mod_path = join(pkg_dir, "mod.mojo")
        _write_disk_text(mod_path, "def disk_ver() -> Int:\n    return 100\n")

        var vfs = VfsStore()
        var overlay_text = String("def overlay_ver() -> Int:\n    return 200\n")
        _ = vfs.set_overlay(mod_path, overlay_text)
        # Also add an unsaved sibling module in the same disk package!
        _ = vfs.set_overlay(
            join(pkg_dir, "virtual_extra.mojo"),
            "def extra() -> Int:\n    return 300\n",
        )

        var dm2 = DeclMaterializer()
        var diag2 = DiagnosticEngine()
        dm2.files.set_filesystem(vfs.to_filesystem())
        dm2.pg.disable_prebuilt_packages = True
        dm2.pg.auto_import_dirs.append(tmp_dir)

        var p2_parts: List[UInt32] = [dm2.arenas.interner.intern("diskpkg")]
        var spec2 = PackageProvider.resolve_module_spec(
            dm2.pg, dm2.arenas, diag2, dm2.files, ImmSpan(p2_parts)
        )
        var h2 = PackageProvider.load_package(
            dm2.pg, dm2.mojoc, dm2.arenas, diag2, dm2.files, spec2
        )
        var nested2 = dm2.pg.nested_modules_snapshot(h2.module_id)
        assert_equal(len(nested2), 2)

        var saw_overlay_mod = False
        var saw_virtual_extra = False
        for ni in range(len(nested2)):
            var ch = PackageProvider.ensure_source_child_loaded(
                dm2.pg, dm2.mojoc, dm2.arenas, diag2, dm2.files, nested2[ni]
            )
            var cfid = dm2.pg.file_of_module[ch.module_id]
            var txt = dm2.files.entries[Int(cfid.raw)].text.copy()
            if "overlay_ver" in txt:
                saw_overlay_mod = True
            elif "def extra()" in txt:
                saw_virtual_extra = True
        assert_true(saw_overlay_mod)
        assert_true(saw_virtual_extra)
        assert_equal(len(diag2.committed_records()), 0)
    finally:
        _rm_rf(tmp_dir)


def test_cancel_token_phases_1_to_5() raises:
    var sample_src = String("def f1():\n    pass\ndef f2():\n    pass\n")

    # Phase 1: Lexer & Parser cancellation
    var lex_tok = CancelToken.new()
    lex_tok.cancel()
    var interner = StringInterner()
    var diag1 = DiagnosticEngine()
    var stream = lex_source(
        FileId(0), sample_src, interner, diag1, cancel=lex_tok
    )
    assert_true(stream.was_cancelled)
    assert_equal(len(diag1.committed_records()), 0)

    var ast_from_cancelled_lex = parse_tokens(
        stream^, sample_src, interner, diag1, cancel=lex_tok
    )
    assert_true(ast_from_cancelled_lex.cancelled)
    assert_equal(len(diag1.committed_records()), 0)

    # Parser cancellation on a normal (uncancelled) TokenStream
    var normal_stream = lex_source(FileId(0), sample_src, interner, diag1)
    assert_false(normal_stream.was_cancelled)
    var parse_tok = CancelToken.new()
    parse_tok.cancel()
    var ast_cancelled = parse_tokens(
        normal_stream^, sample_src, interner, diag1, cancel=parse_tok
    )
    assert_true(ast_cancelled.cancelled)
    assert_equal(len(diag1.committed_records()), 0)

    # Phase 4 / EvalBudget: polls every 256 steps (`(steps_used & 255) == 0`)
    var eval_tok = CancelToken.new()
    var budget = EvalBudget.default_checker(cancel=eval_tok)
    # Step 0 polls (not cancelled) -> succeeds, steps_used becomes 1
    assert_true(budget.consume_step())
    assert_equal(budget.steps_used, UInt64(1))
    # Cancel now; steps 1..255 do NOT hit atomic poll overhead
    eval_tok.cancel()
    for _ in range(1, 256):
        assert_true(budget.consume_step())
    assert_equal(budget.steps_used, UInt64(256))
    # Step 256 (`(256 & 255) == 0`) detects cancel and sets was_cancelled
    assert_false(budget.consume_step())
    assert_true(budget.was_cancelled)

    # Stage 1 eval with cancelled EvalBudget exits cleanly with 0 diagnostics
    var eval_diag = DiagnosticEngine()
    var types = TypeArena()
    var pes = ParamExprStore()
    var origins = OriginArena()
    var traits = TraitRefArena()
    var inliner = ApplyInlinerMemo()
    var eval_ctx = EvalContext()
    eval_ctx.budget = EvalBudget.default_checker(cancel=eval_tok)
    var int_tid = types.intern(TypeKind.mlir_int_type(64, True))
    var pe = pes.make_int(42, int_tid)
    var ev_res = eval_param_expr_with_inliner(
        pe, eval_ctx, types, pes, origins, traits, inliner, eval_diag
    )
    assert_true(eval_ctx.budget.was_cancelled)
    assert_equal(len(eval_diag.committed_records()), 0)
    _ = ev_res

    # Phase 2: Loader (`DeclMaterializer`) cancellation
    var dm_c = DeclMaterializer()
    var diag_c = DiagnosticEngine()
    var loader_tok = CancelToken.new()
    loader_tok.cancel()
    dm_c.cancel = loader_tok
    var fid_c = dm_c.files.register_file(
        "/v/cancel_loader.mojo",
        sample_src.copy(),
        ModuleId.INVALID,
        dm_c.arenas.interner,
    )
    var fdecl_c = dm_c.index_file_module(
        diag_c,
        fid_c,
        dm_c.pg.top_level_module,
        dm_c.arenas.interner.intern("cancel_loader"),
        dm_c.pg.top_level_decl,
        dm_c.pg.top_level_scope,
    )
    assert_false(fdecl_c.is_valid())
    assert_true(dm_c.was_cancelled)
    assert_equal(len(diag_c.committed_records()), 0)

    # Phase 3 (sema) & Phase 5 (lifetimes) cancellation on a valid indexed module
    var dm = DeclMaterializer()
    var diag = DiagnosticEngine()
    var fid = dm.files.register_file(
        "/v/cancel_sema_p5.mojo",
        sample_src.copy(),
        ModuleId.INVALID,
        dm.arenas.interner,
    )
    var fdecl = dm.index_file_module(
        diag,
        fid,
        dm.pg.top_level_module,
        dm.arenas.interner.intern("cancel_sema_p5"),
        dm.pg.top_level_decl,
        dm.pg.top_level_scope,
    )
    assert_true(fdecl.is_valid())
    var file_decls: List[DeclId] = [fdecl]

    var sema_tok = CancelToken.new()
    sema_tok.cancel()
    var p3_cancelled = run_phase3_sema(
        dm, diag, file_decls, List[String](), cancel=sema_tok
    )
    assert_true(p3_cancelled.cancelled)
    assert_false(p3_cancelled.completed)
    assert_equal(len(diag.committed_records()), 0)

    # Now run Phase 3 cleanly and verify Phase 5 cancellation
    var p3_ok = run_phase3_sema(dm, diag, file_decls, List[String]())
    assert_true(p3_ok.completed)
    assert_false(p3_ok.cancelled)

    var p4 = Phase4Summary()
    var sealed = seal_for_phase5(dm, diag, file_decls, p3_ok, p4)
    var p5_diag = DiagnosticEngine()
    var p5_tok = CancelToken.new()
    p5_tok.cancel()
    var p5_cancelled = run_phase5_lifetimes(
        dm, sealed, p5_diag, file_decls, p3_ok, p4, cancel=p5_tok
    )
    assert_true(p5_cancelled.cancelled)
    assert_false(p5_cancelled.completed)
    assert_equal(len(p5_cancelled.cfgs), 0)
    assert_equal(len(p5_diag.committed_records()), 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_m11_vfs_cancel", filter)
    runner.run(
        "test_frozen_arc_shared_immutable_access_and_refcount",
        test_frozen_arc_shared_immutable_access_and_refcount,
    )
    runner.run(
        "test_cancel_token_semantics_and_revisions",
        test_cancel_token_semantics_and_revisions,
    )
    runner.run(
        "test_in_memory_fs_and_vfs_store_overlay_shadowing_and_revert",
        test_in_memory_fs_and_vfs_store_overlay_shadowing_and_revert,
    )
    runner.run(
        "test_file_snapshot_line_index_imports_mentions_and_fingerprint",
        test_file_snapshot_line_index_imports_mentions_and_fingerprint,
    )
    runner.run(
        "test_module_loader_pure_in_memory_and_overlay_shadowing",
        test_module_loader_pure_in_memory_and_overlay_shadowing,
    )
    runner.run(
        "test_cancel_token_phases_1_to_5",
        test_cancel_token_phases_1_to_5,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
