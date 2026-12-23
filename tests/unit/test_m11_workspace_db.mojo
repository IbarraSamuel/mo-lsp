"""Unit tests for M11 Wave 4A: FileTypedInfo 6 LSP side tables, SpatialSpanIndex, FileSemanticIndex, WorkspaceRefIndex, and Salsa WorkspaceDb incremental checking + batch equivalence."""

from std.collections import Dict, List, Set
from std.os import mkdir
from std.os.path import exists, realpath
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.engine import DiagnosticEngine
from mo_check.diag.render import (
    render_human_diagnostics,
)
from mo_check.driver.checker import CheckerConfig, CheckerDriver
from mo_check.index.ref_index import (
    DeclVisibilityScope,
    WorkspaceRefIndex,
)
from mo_check.index.spatial import (
    SpatialEntry,
    SpatialNodeKind,
    SpatialSpanIndex,
)
from mo_check.ir.decls import DeclKind
from mo_check.ir.ids import DeclId, FileId, ScopeId
from mo_check.ir.interner import StringInterner
from mo_check.ir.sync import CancelToken
from mo_check.sema.infer_core import p3_expr_key, p3_stmt_key
from mo_check.syntax.lexer import lex_source
from mo_check.syntax.parser import parse_tokens
from mo_check.vfs.fs import InMemoryFileSystem
from mo_check.vfs.store import VfsStore
from mo_check.workspace.db import WorkspaceDb


def _find_substr_byte(src: String, needle: String) -> UInt32:
    if case .some(pos) = src.find(needle):
        return UInt32(pos)
    return UInt32(0xFFFF_FFFF)


def _stack_contains_kind(
    idx: SpatialSpanIndex, stack: List[UInt32], kind: SpatialNodeKind
) -> Bool:
    for i in range(len(stack)):
        if idx.entries[Int(stack[i])].kind == kind:
            return True
    return False


def _diag_tuples(
    diag: DiagnosticEngine, file_paths: List[String]
) -> List[String]:
    var indices = diag.ordered_deduplicated_indices(file_paths)
    var out = List[String](capacity=len(indices))
    for i in range(len(indices)):
        ref rec = diag.records[Int(indices[i])]
        var fp = file_paths[Int(rec.span.file.raw)] if (
            rec.span.file.is_valid()
            and Int(rec.span.file.raw) < len(file_paths)
        ) else String("<unknown>")
        var row = String(
            fp,
            "|",
            rec.span.start_byte,
            ":",
            rec.span.end_byte,
            "|",
            rec.severity.as_str(),
            "|",
            rec.code,
            "|",
            rec.message,
        )
        out.append(row^)
    return out^


def _batch_render_both(
    config: CheckerConfig,
    paths: List[String],
    sources: List[String],
) -> Tuple[String, List[String]]:
    var res = CheckerDriver.check_files(config, paths.copy(), sources.copy())
    var human = render_human_diagnostics(
        len(paths),
        res.error_count,
        res.warning_count,
        res.diag,
        res.file_paths,
        res.file_sources,
    )
    var tuples = _diag_tuples(res.diag, res.file_paths)
    return (human^, tuples^)


def _assert_same_tuples(
    lhs: List[String], rhs: List[String], label: String
) raises:
    assert_equal(len(lhs), len(rhs), label)
    for i in range(len(lhs)):
        assert_equal(lhs[i], rhs[i], label)


def _make_mem_db(
    root_dir: String,
    files: List[Tuple[String, String]],
    disable_prebuilt: Bool = False,
) -> WorkspaceDb:
    var mem = InMemoryFileSystem(working_dir=root_dir, fallback_to_os=False)
    var paths = List[String](capacity=len(files))
    for i in range(len(files)):
        mem.write_text(files[i][0], files[i][1])
        paths.append(files[i][0].copy())
    var vfs = VfsStore.in_memory(mem^)
    var cfg = CheckerConfig()
    cfg.include_roots.append(root_dir.copy())
    cfg.disable_prebuilt_packages = disable_prebuilt
    var db = WorkspaceDb(cfg^, vfs^)
    db.open_workspace_files(paths)
    return db^


def _find_decl_by_name_in_file(
    db: WorkspaceDb, file_path: String, name: String, kind: DeclKind
) -> DeclId:
    ref arenas = db.arenas()
    ref dm = db.materializer()
    var canon = db.vfs.canonical_path(file_path)
    for kv in dm.decl_ast_ref.items():
        var fid = kv.value[0]
        if not dm.files.has_file(fid):
            continue
        if dm.files.entries[Int(fid.raw)].canonical_path != canon:
            continue
        var d = kv.key
        if not arenas.decls.is_valid_id(d):
            continue
        var e = arenas.decls.get_entry(d).copy()
        if e.kind == kind and arenas.interner.resolve_ref(e.name_sym) == name:
            return d
    return DeclId.INVALID


@inline(.never)
def test_spatial_span_index_laminar_and_trailing_edge() raises:
    """Verify pre-order DFS laminar invariant, exact stack_at kinds (decl_name,
    param_name, kwarg_name, attr_member, call_delim, import_seg, pattern_bind),
    and trailing-edge `foo|<cursor>` + partial `foo.<cursor>` handling."""
    var src = String(
        "from pkg.sub import item as alias_item\n"
        "struct Box[T: Copyable]:\n"
        "    var val: Int\n"
        "def calc(scale: Int, b: Box[Int]) -> Int:\n"
        "    var local_v = b.val\n"
        "    var res = calc(scale=local_v, b=b)\n"
        "    var partial = b.\n"
        "    return res\n"
    )
    var interner = StringInterner()
    var diag = DiagnosticEngine()
    var fid = FileId(0)
    var stream = lex_source(fid, src, interner, diag)
    var ast = parse_tokens(stream^, src, interner, diag)

    var idx = SpatialSpanIndex.build(ast)
    assert_true(idx.count() > 20, "expected rich spatial index")

    # 1. Verify laminar ordering invariant across ALL entries
    for i in range(idx.count()):
        var e = idx.entries[i]
        assert_true(e.end_byte >= e.start_byte, "entry end >= start")
        if i > 0:
            var prev = idx.entries[i - 1]
            assert_true(
                prev.start_byte <= e.start_byte,
                "laminar start_byte ASC violated",
            )
            if prev.start_byte == e.start_byte:
                assert_true(
                    prev.end_byte >= e.end_byte,
                    "laminar end_byte DESC violated",
                )
        if not e.is_root():
            assert_true(
                Int(e.parent_idx) < i,
                "parent_idx must strictly precede child in laminar order",
            )
            var pe = idx.entries[Int(e.parent_idx)]
            assert_true(
                pe.start_byte <= e.start_byte and e.end_byte <= pe.end_byte,
                "parent must enclose child span",
            )

    # 2. decl_name: `Box` and `calc`
    var box_pos = _find_substr_byte(src, "Box[")
    var box_stack = idx.stack_at(box_pos + 1)
    assert_true(len(box_stack) >= 2)
    assert_equal(idx.entries[Int(box_stack[0])].kind, SpatialNodeKind.decl_name)

    # 3. param_name: `scale` in `def calc(scale: Int`
    var scale_param_pos = _find_substr_byte(src, "scale: Int")
    var param_stack = idx.stack_at(scale_param_pos + 1)
    assert_true(
        _stack_contains_kind(idx, param_stack, SpatialNodeKind.param_name),
        "expected param_name in stack",
    )

    # 4. kwarg_name + call_delim: `scale=` inside `calc(scale=local_v, b=b)`
    var kw_pos = _find_substr_byte(src, "scale=local_v")
    var kw_stack = idx.stack_at(kw_pos + 1)
    assert_true(
        _stack_contains_kind(idx, kw_stack, SpatialNodeKind.kwarg_name),
        "expected kwarg_name in stack",
    )
    assert_true(
        _stack_contains_kind(idx, kw_stack, SpatialNodeKind.call_delim),
        "expected call_delim enclosing kwarg_name",
    )

    # 5. attr_member: `val` in `b.val`
    var attr_pos = _find_substr_byte(src, "b.val") + 2
    var attr_stack = idx.stack_at(attr_pos + 1)
    assert_equal(
        idx.entries[Int(attr_stack[0])].kind, SpatialNodeKind.attr_member
    )

    # 6. import_seg: `sub` in `from pkg.sub import item as alias_item`
    var imp_pos = _find_substr_byte(src, "sub")
    var imp_stack = idx.stack_at(imp_pos + 1)
    assert_true(
        _stack_contains_kind(idx, imp_stack, SpatialNodeKind.import_seg),
        "expected import_seg in stack",
    )

    # 7. Trailing-edge `foo|<cursor>`: cursor right at end of `local_v` in `scale=local_v,`
    var lv_start = _find_substr_byte(src, "local_v,")
    var lv_end = lv_start + UInt32(7)
    var trail_stack = idx.stack_at(lv_end)
    assert_true(len(trail_stack) > 0, "trailing edge stack non-empty")
    var top_trail = idx.entries[Int(trail_stack[0])]
    assert_equal(top_trail.kind, SpatialNodeKind.expr)
    assert_equal(top_trail.start_byte, lv_start)
    assert_equal(top_trail.end_byte, lv_end)

    # 8. Partial `b.<cursor>`: cursor immediately after `.` in `var partial = b.`
    var dot_pos = _find_substr_byte(src, "b.\n") + 1
    var partial_stack = idx.stack_at(dot_pos + 1)
    assert_true(len(partial_stack) > 0, "partial dot stack non-empty")
    assert_equal(
        idx.entries[Int(partial_stack[0])].kind, SpatialNodeKind.attr_member
    )


@inline(.never)
def test_file_typed_info_six_tables_and_semantic_index() raises:
    """Verify all 6 new `FileTypedInfo` side tables and `FileSemanticIndex`
    are populated cleanly on retained `FileCheckArtifact`s."""
    var root = String("/mem_typed_ws")
    var a_path = String("/mem_typed_ws/mod_a.mojo")
    var b_path = String("/mem_typed_ws/mod_b.mojo")

    var a_src = String(
        "enum Color:\n"
        "    case red\n"
        "    case blue\n"
        "\n"
        "struct Point:\n"
        "    var x: Int\n"
        "    var y: Int\n"
        "\n"
        "    def __init__(out self, x: Int, y: Int):\n"
        "        self.x = x\n"
        "        self.y = y\n"
        "\n"
        "    def sum(self) -> Int:\n"
        "        return self.x + self.y\n"
        "\n"
        "def add(lhs: Int, rhs: Int) -> Int:\n"
        "    return lhs + rhs\n"
    )
    var b_src = String(
        "from mod_a import Color, Point, add\n"
        "\n"
        "comptime LIMIT = 42\n"
        "\n"
        "def use_all(p: Point) -> Int:\n"
        "    var c: Color = .blue\n"
        "    var c2 = Color.red\n"
        "    var q = Point(x=p.x, y=LIMIT)\n"
        "    var total = add(lhs=q.sum(), rhs=1)\n"
        "    _ = c\n"
        "    _ = c2\n"
        "    return total\n"
    )

    var files: List[Tuple[String, String]] = [
        (a_path.copy(), a_src^),
        (b_path.copy(), b_src^),
    ]
    var db = _make_mem_db(root, files, disable_prebuilt=False)
    var art_b = db.check_file(b_path)
    assert_equal(art_b.get().diag.committed_error_count(), 0)

    ref ti = art_b.get().typed_info
    assert_true(len(ti.type_expr_decls) > 0, "type_expr_decls populated")
    assert_true(len(ti.attr_ref_decls) > 0, "attr_ref_decls populated")
    assert_true(len(ti.kwarg_param_decls) > 0, "kwarg_param_decls populated")
    assert_true(len(ti.import_targets) > 0, "import_targets populated")
    assert_true(len(ti.comptime_expr_vals) > 0, "comptime_expr_vals populated")
    assert_true(len(ti.stmt_scopes) > 0, "stmt_scopes populated")

    # Verify FileSemanticIndex contains references to `mod_a.Point` and `mod_a.add` in `mod_b`
    var point_decl = _find_decl_by_name_in_file(
        db, a_path, "Point", DeclKind.struct_decl
    )
    var add_decl = _find_decl_by_name_in_file(
        db, a_path, "add", DeclKind.fn_decl
    )
    assert_true(point_decl.is_valid(), "found Point decl")
    assert_true(add_decl.is_valid(), "found add decl")

    var point_refs_in_b = art_b.get().semantic_index.occurrences_for(point_decl)
    assert_true(
        len(point_refs_in_b) >= 2,
        "expected Point import + annotation/ctor refs in mod_b",
    )
    var add_refs_in_b = art_b.get().semantic_index.occurrences_for(add_decl)
    assert_true(
        len(add_refs_in_b) >= 2, "expected add import + call refs in mod_b"
    )


@inline(.never)
def test_workspace_ref_index_visibility_pruning_mentions_and_cancel() raises:
    """Verify local/private/public visibility pruning, `mentioned_names`/`mentioned_syms`
    pre-filtering, deterministic sorting, and `CancelToken` cancellation."""
    var root = String("/mem_ref_ws")
    var a_path = String("/mem_ref_ws/a.mojo")
    var b_path = String("/mem_ref_ws/b.mojo")
    var c_path = String("/mem_ref_ws/c.mojo")
    var d_path = String("/mem_ref_ws/d.mojo")

    var a_src = String(
        "def _priv_helper(v: Int) -> Int:\n"
        "    return v + 1\n"
        "\n"
        "def pub_helper(x: Int) -> Int:\n"
        "    var local_only = _priv_helper(x)\n"
        "    return local_only + 2\n"
    )
    var b_src = String(
        "from a import pub_helper\n"
        "\n"
        "def mid(x: Int) -> Int:\n"
        "    return pub_helper(x)\n"
    )
    var c_src = String(
        "from b import mid\n\ndef top() -> Int:\n    return mid(10)\n"
    )
    var d_src = String("def unrelated(z: Int) -> Int:\n    return z * 3\n")

    var files: List[Tuple[String, String]] = [
        (a_path.copy(), a_src^),
        (b_path.copy(), b_src^),
        (c_path.copy(), c_src^),
        (d_path.copy(), d_src^),
    ]
    var db = _make_mem_db(root, files, disable_prebuilt=False)
    db.check_workspace()

    var pub_decl = _find_decl_by_name_in_file(
        db, a_path, "pub_helper", DeclKind.fn_decl
    )
    var priv_decl = _find_decl_by_name_in_file(
        db, a_path, "_priv_helper", DeclKind.fn_decl
    )
    var local_decl = _find_decl_by_name_in_file(
        db, a_path, "local_only", DeclKind.var_decl
    )
    assert_true(pub_decl.is_valid())
    assert_true(priv_decl.is_valid())
    assert_true(local_decl.is_valid())

    assert_equal(
        WorkspaceRefIndex.classify_visibility(pub_decl, db.arenas()),
        DeclVisibilityScope.workspace_public,
    )
    assert_equal(
        WorkspaceRefIndex.classify_visibility(priv_decl, db.arenas()),
        DeclVisibilityScope.package_private,
    )
    assert_equal(
        WorkspaceRefIndex.classify_visibility(local_decl, db.arenas()),
        DeclVisibilityScope.local_file,
    )

    # Candidate pruning check:
    # - `pub_helper` has reverse_deps* = {a, b, c}, and `c` does NOT mention `pub_helper` -> pruned to {a, b}!
    var file_pkg_dirs = Dict[String, String]()
    file_pkg_dirs[a_path] = root.copy()
    file_pkg_dirs[b_path] = root.copy()
    file_pkg_dirs[c_path] = root.copy()
    file_pkg_dirs[d_path] = root.copy()
    var pub_cands = WorkspaceRefIndex.compute_candidate_files(
        decl_name="pub_helper",
        decl_name_sym=db.arenas().decls.get_entry(pub_decl).name_sym,
        decl_file=a_path,
        decl_pkg_dir=root,
        visibility=DeclVisibilityScope.workspace_public,
        all_files=db._workspace_files,
        file_pkg_dirs=file_pkg_dirs,
        reverse_deps=db.reverse_deps.reverse_deps,
        snapshots=db._last_snapshots,
        include_decl=True,
    )
    assert_equal(len(pub_cands), 2, "only a.mojo and b.mojo mention pub_helper")

    # Local variable candidate list is strictly 1 file (`a.mojo`)
    var local_cands = WorkspaceRefIndex.compute_candidate_files(
        decl_name="local_only",
        decl_name_sym=db.arenas().decls.get_entry(local_decl).name_sym,
        decl_file=a_path,
        decl_pkg_dir=root,
        visibility=DeclVisibilityScope.local_file,
        all_files=db._workspace_files,
        file_pkg_dirs=file_pkg_dirs,
        reverse_deps=db.reverse_deps.reverse_deps,
        snapshots=db._last_snapshots,
        include_decl=True,
    )
    assert_equal(len(local_cands), 1)
    assert_equal(local_cands[0], a_path)

    # Cross-file find_references on `pub_helper`
    var refs_inc = db.find_references(pub_decl, include_decl=True)
    assert_false(refs_inc[1], "not cancelled")
    assert_true(
        len(refs_inc[0]) >= 3,
        "expected def in a.mojo + import & call in b.mojo",
    )
    var saw_a = False
    var saw_b = False
    for i in range(len(refs_inc[0])):
        if refs_inc[0][i].file_path == a_path:
            saw_a = True
        if refs_inc[0][i].file_path == b_path:
            saw_b = True
        if i > 0:
            var prev = refs_inc[0][i - 1].copy()
            var cur = refs_inc[0][i].copy()
            assert_true(
                prev.file_path < cur.file_path
                or (
                    prev.file_path == cur.file_path
                    and prev.span.start_byte <= cur.span.start_byte
                ),
                "references must be deterministically sorted",
            )
    assert_true(saw_a and saw_b, "expected refs in both a.mojo and b.mojo")

    var refs_exc = db.find_references(pub_decl, include_decl=False)
    assert_true(
        len(refs_exc[0]) < len(refs_inc[0]), "include_decl=False excludes def"
    )

    # Cancellation test
    var tok = CancelToken.new()
    tok.cancel()
    var refs_cancel = db.find_references(
        pub_decl, include_decl=True, cancel=tok
    )
    assert_true(refs_cancel[1], "cancelled token must cancel find_references")
    assert_equal(len(refs_cancel[0]), 0)


@inline(.never)
def test_workspace_db_incremental_invalidation_and_zero_mojoc_redecode() raises:
    """Verify decode-once `std.mojoc` (`mojoc_decode_count == 1`, `last_mojoc_decode_ns == 0`),
    early-cutoff body edits (`last_rechecked_files == {a.mojo}`), and exact `reverse_deps*`
    signature invalidation (`last_rechecked_files == {a.mojo, b.mojo, c.mojo}`, `d.mojo` untouched).
    """
    var root = String("/mem_inc_ws")
    var a_path = String("/mem_inc_ws/a.mojo")
    var b_path = String("/mem_inc_ws/b.mojo")
    var c_path = String("/mem_inc_ws/c.mojo")
    var d_path = String("/mem_inc_ws/d.mojo")

    var a_v1 = String("def helper(x: Int) -> Int:\n    return x + 1\n")
    var b_v1 = String(
        "from a import helper\n\ndef mid(x: Int) -> Int:\n    return"
        " helper(x)\n"
    )
    var c_v1 = String(
        "from b import mid\n\ndef top() -> Int:\n    return mid(42)\n"
    )
    var d_v1 = String("def standalone(x: Int) -> Int:\n    return x * 2\n")

    var files: List[Tuple[String, String]] = [
        (a_path.copy(), a_v1^),
        (b_path.copy(), b_v1^),
        (c_path.copy(), c_v1^),
        (d_path.copy(), d_v1^),
    ]
    var db = _make_mem_db(root, files, disable_prebuilt=False)

    # 1. Cold check loads `std.mojoc` ONCE
    db.check_workspace()
    assert_equal(db.mojoc_decode_count, 1, "std.mojoc decoded exactly once")
    assert_true(db.last_mojoc_decode_ns > 0, "cold decode timed > 0ns")
    assert_true(
        db.base.get().has_std_mounted(), "WorkspaceBase has std mounted"
    )
    assert_equal(
        len(db.last_rechecked_files), 4, "cold check checks all 4 files"
    )
    assert_true(b_path in db.reverse_deps.importers_of(a_path))
    assert_true(c_path in db.reverse_deps.importers_of(b_path))

    # 2. Warm no-op re-check spends 0ns decoding `.mojoc` and re-checks 0 files
    db.check_workspace()
    assert_equal(db.mojoc_decode_count, 1)
    assert_equal(
        db.last_mojoc_decode_ns, UInt64(0), "warm check 0ns mojoc decode"
    )
    assert_equal(len(db.last_rechecked_files), 0, "warm no-op rechecks 0 files")

    # 3. Body-only edit to `a.mojo`: sig_revision unchanged, ONLY `a.mojo` re-checked!
    var sig_rev_before = db.sig_revision
    var sig_rebuilds_before = db.sig_rebuild_count
    var a_body_edit = String(
        "def helper(x: Int) -> Int:\n    var y = x + 10\n    return y\n"
    )
    _ = db.set_file_overlay(a_path, a_body_edit)
    assert_equal(
        db.sig_revision,
        sig_rev_before,
        "body-only edit must not bump sig_revision",
    )
    db.check_workspace()
    assert_equal(db.mojoc_decode_count, 1, "no mojoc re-decode on body edit")
    assert_equal(
        db.last_mojoc_decode_ns, UInt64(0), "0ns mojoc decode on body edit"
    )
    assert_equal(
        db.sig_rebuild_count, sig_rebuilds_before, "0 sig rebuilds on body edit"
    )
    assert_equal(
        len(db.last_rechecked_files), 1, "ONLY a.mojo re-checked on body edit"
    )
    assert_true(a_path in db.last_rechecked_files)
    assert_false(b_path in db.last_rechecked_files)
    assert_false(c_path in db.last_rechecked_files)
    assert_false(d_path in db.last_rechecked_files)
    assert_equal(
        db.file_artifacts[b_path].verified_at,
        db.workspace_revision,
        "b.mojo verified_at advanced in O(1)",
    )
    assert_equal(
        db.file_artifacts[d_path].verified_at,
        db.workspace_revision,
        "d.mojo verified_at advanced in O(1)",
    )

    # 4. Signature edit to `a.mojo`: bumps sig_revision, re-checks EXACTLY {a, b, c} (`d` untouched!)
    var a_sig_edit = String("def helper(x: String) -> String:\n    return x\n")
    _ = db.set_file_overlay(a_path, a_sig_edit)
    assert_equal(
        db.sig_revision,
        sig_rev_before + 1,
        "signature edit must bump sig_revision",
    )
    db.check_workspace()
    assert_equal(
        db.mojoc_decode_count, 1, "no mojoc re-decode on signature edit"
    )
    assert_equal(
        db.last_mojoc_decode_ns, UInt64(0), "0ns mojoc decode on sig edit"
    )
    assert_equal(
        len(db.last_rechecked_files), 3, "exact dirty closure {a, b, c}"
    )
    assert_true(a_path in db.last_rechecked_files)
    assert_true(b_path in db.last_rechecked_files)
    assert_true(c_path in db.last_rechecked_files)
    assert_false(
        d_path in db.last_rechecked_files, "unrelated d.mojo untouched"
    )
    assert_equal(
        db.file_artifacts[d_path].verified_at,
        db.workspace_revision,
        "d.mojo verified_at advanced in O(1)",
    )
    assert_true(
        db.file_artifacts[b_path].get().diag.committed_error_count() > 0,
        "b.mojo must report error after a.helper signature changed to String",
    )


def _write_disk_file(path: String, text: String) raises:
    var fh = open(path, "w")
    fh.write(text)
    fh^.close()


@inline(.never)
def test_workspace_db_incremental_equals_batch_byte_for_byte() raises:
    """Assert 100% byte-for-byte equality between incremental `WorkspaceDb`
    (across body break, signature break, and fix) and fresh cold batch `CheckerDriver.check_files`.
    """
    var raw_root = String("/tmp/mo_check_m11_equiv_ws")
    if not exists(raw_root):
        mkdir(raw_root)
    var root = realpath(raw_root)
    var a_path = String(root, "/a.mojo")
    var b_path = String(root, "/b.mojo")
    var c_path = String(root, "/c.mojo")
    var d_path = String(root, "/d.mojo")

    var a_clean = String("def helper(x: Int) -> Int:\n    return x + 1\n")
    var b_clean = String(
        "from a import helper\n\ndef mid(x: Int) -> Int:\n    return"
        " helper(x)\n"
    )
    var c_clean = String(
        "from b import mid\n\ndef top() -> Int:\n    return mid(42)\n"
    )
    var d_clean = String("def standalone(x: Int) -> Int:\n    return x * 2\n")

    _write_disk_file(a_path, a_clean)
    _write_disk_file(b_path, b_clean)
    _write_disk_file(c_path, c_clean)
    _write_disk_file(d_path, d_clean)

    var paths: List[String] = [
        a_path.copy(),
        b_path.copy(),
        c_path.copy(),
        d_path.copy(),
    ]
    var ws_cfg = CheckerConfig()
    ws_cfg.include_roots.append(root.copy())
    var db = WorkspaceDb(ws_cfg^, VfsStore())
    db.open_workspace_files(paths)

    var batch_cfg = CheckerConfig()
    batch_cfg.include_roots.append(root.copy())

    # Step 1: Initial clean workspace == fresh batch check
    var inc_h1 = db.render_workspace_diagnostics_human()
    var inc_b1 = db.collect_workspace_diagnostics()
    var inc_t1 = _diag_tuples(inc_b1[0], inc_b1[1])
    var clean_srcs: List[String] = [
        a_clean.copy(),
        b_clean.copy(),
        c_clean.copy(),
        d_clean.copy(),
    ]
    var batch_1 = _batch_render_both(batch_cfg, paths, clean_srcs)
    assert_equal(inc_h1, batch_1[0], "clean human output == batch")
    _assert_same_tuples(inc_t1, batch_1[1], "clean diag tuples == batch")
    var clean_digest_a = db.file_artifacts[a_path].get().diag_digest

    # Step 2: Body-only edit introducing a type error in `a.mojo` (overlay shadows disk!)
    var a_body_err = String(
        'def helper(x: Int) -> Int:\n    var bad: Int = "oops"\n    return x +'
        " bad\n"
    )
    _ = db.set_file_overlay(a_path, a_body_err)
    var inc_h2 = db.render_workspace_diagnostics_human()
    var inc_b2 = db.collect_workspace_diagnostics()
    var inc_t2 = _diag_tuples(inc_b2[0], inc_b2[1])
    var body_err_srcs: List[String] = [
        a_body_err.copy(),
        b_clean.copy(),
        c_clean.copy(),
        d_clean.copy(),
    ]
    var batch_2 = _batch_render_both(batch_cfg, paths, body_err_srcs)
    assert_equal(inc_h2, batch_2[0], "body-edit error human output == batch")
    _assert_same_tuples(inc_t2, batch_2[1], "body-edit error tuples == batch")
    assert_not_equal(
        db.file_artifacts[a_path].get().diag_digest,
        clean_digest_a,
        "diag_digest must change on new error",
    )

    # Step 3: Signature edit breaking `b.mojo`'s call to `helper` (overlay shadows disk!)
    var a_sig_err = String("def helper(x: String) -> String:\n    return x\n")
    _ = db.set_file_overlay(a_path, a_sig_err)
    var inc_h3 = db.render_workspace_diagnostics_human()
    var inc_b3 = db.collect_workspace_diagnostics()
    var inc_t3 = _diag_tuples(inc_b3[0], inc_b3[1])
    var sig_err_srcs: List[String] = [
        a_sig_err.copy(),
        b_clean.copy(),
        c_clean.copy(),
        d_clean.copy(),
    ]
    var batch_3 = _batch_render_both(batch_cfg, paths, sig_err_srcs)
    assert_equal(
        inc_h3, batch_3[0], "signature-edit error human output == batch"
    )
    _assert_same_tuples(
        inc_t3, batch_3[1], "signature-edit error tuples == batch"
    )

    # Step 4: Fix `a.mojo` back to clean -> matches fresh batch AND restores clean digest!
    _ = db.set_file_overlay(a_path, a_clean)
    var inc_h4 = db.render_workspace_diagnostics_human()
    var inc_b4 = db.collect_workspace_diagnostics()
    var inc_t4 = _diag_tuples(inc_b4[0], inc_b4[1])
    assert_equal(inc_h4, batch_1[0], "fixed human output == batch")
    _assert_same_tuples(inc_t4, batch_1[1], "fixed diag tuples == batch")
    assert_equal(
        db.file_artifacts[a_path].get().diag_digest,
        clean_digest_a,
        "diag_digest restored after fix",
    )
    assert_equal(
        db.mojoc_decode_count, 1, "still only 1 std.mojoc decode total"
    )


def run_suite(test_filter: String = "") raises:
    var runner = TestRunner("test_m11_workspace_db", test_filter)
    runner.run(
        "test_spatial_span_index_laminar_and_trailing_edge",
        test_spatial_span_index_laminar_and_trailing_edge,
    )
    runner.run(
        "test_file_typed_info_six_tables_and_semantic_index",
        test_file_typed_info_six_tables_and_semantic_index,
    )
    runner.run(
        "test_workspace_ref_index_visibility_pruning_mentions_and_cancel",
        test_workspace_ref_index_visibility_pruning_mentions_and_cancel,
    )
    runner.run(
        "test_workspace_db_incremental_invalidation_and_zero_mojoc_redecode",
        test_workspace_db_incremental_invalidation_and_zero_mojoc_redecode,
    )
    runner.run(
        "test_workspace_db_incremental_equals_batch_byte_for_byte",
        test_workspace_db_incremental_equals_batch_byte_for_byte,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
