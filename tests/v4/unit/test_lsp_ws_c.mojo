"""Fast unit tests for Workstream C (`hierarchy`, `code_lens`, `formatting`).

Intentionally does NOT import `mo_v4.lsp.server` so compilation stays fast.
"""

from std.collections import List, Optional, Set
from std.ffi import c_int, external_call
from std.os import makedirs, remove
from std.os.path import isfile, join
from std.time import perf_counter_ns

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import (
    CancelToken,
    FileId,
    FileLineIndex,
    LspPosition,
    LspRange,
    StringInterner,
)
from mo_v4.lsp.code_lens import (
    compute_code_lenses,
    compute_document_links,
    resolve_code_lens,
)
from mo_v4.lsp.formatting import (
    LINKED_WORD_PATTERN,
    compute_document_formatting,
    compute_linked_editing_ranges,
    compute_on_type_formatting,
    compute_range_formatting,
    discover_mojo_formatter,
)
from mo_v4.lsp.hierarchy import (
    compute_incoming_calls,
    compute_outgoing_calls,
    compute_outgoing_calls_with_stubs,
    compute_type_subtypes,
    compute_type_supertypes,
    parse_nominal_direct_bases,
    prepare_call_hierarchy,
    prepare_type_hierarchy,
)
from mo_v4.lsp.protocol import (
    LSP_SYM_ENUM,
    LSP_SYM_FUNCTION,
    LSP_SYM_INTERFACE,
    LSP_SYM_METHOD,
    LSP_SYM_STRUCT,
    LspCallHierarchyIncomingCall,
    LspCallHierarchyItem,
    LspFormattingOptions,
    LspTextEdit,
    fs_path_to_uri,
)
from mo_v4.lsp.semantic_features import (
    WorkspaceFileDoc,
    build_mention_index_snapshot,
)
from mo_v4.lsp.workspace_config import (
    CodeLensSettings,
    discover_std_mojoc_path,
    load_or_build_base_image_at_path,
)
from mo_v4.mojoc_base import (
    FrozenBaseImage,
    default_cache_dir,
    ensure_dir_all,
    posix_getenv,
    posix_getpid,
)
from mo_v4.mojoc_base.mpkg import safe_normpath
from mo_v4.resolve import ResolverContext
from mo_v4.syntax import (
    PARSE_FULL,
    extract_item_tree_from_tree,
    parse_source,
)
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _setenv(name: String, val: String) -> Int:
    var n = name.copy()
    var v = val.copy()
    var rc = external_call["setenv", c_int](
        n.as_c_string_span(), v.as_c_string_span(), c_int(1)
    )
    _ = n.byte_length()
    _ = v.byte_length()
    return Int(rc)


def _unsetenv(name: String) -> Int:
    var n = name.copy()
    var rc = external_call["unsetenv", c_int](n.as_c_string_span())
    _ = n.byte_length()
    return Int(rc)


def _chmod_exec(path: String) -> Int:
    var p = path.copy()
    var rc = external_call["chmod", c_int](p.as_c_string_span(), c_int(0o755))
    _ = p.byte_length()
    return Int(rc)


def _rmdir(path: String) -> Int:
    var p = path.copy()
    var rc = external_call["rmdir", c_int](p.as_c_string_span())
    _ = p.byte_length()
    return Int(rc)


def _make_temp_dir(tag: String) raises -> String:
    var base = posix_getenv("TMPDIR")
    if base.byte_length() == 0:
        base = default_cache_dir()
        if base.byte_length() > 0:
            ensure_dir_all(base)
        else:
            base = String(".")
    var p = join(
        safe_normpath(base),
        String(
            "mo_lsp_wsc_test_", tag, "_", posix_getpid(), "_", perf_counter_ns()
        ),
    )
    makedirs(p, exist_ok=True)
    return p^


def _write_file(path: String, content: String) raises:
    with open(path, "w") as f:
        f.write(content)


def _cleanup_dir(dir_path: String, files: List[String]):
    for i in range(len(files)):
        try:
            if isfile(files[i]):
                remove(files[i])
        except err:
            print("[test_lsp_ws_c] warn cleanup file failed:", err)
    _ = _rmdir(dir_path)


def _find_pos(src: String, needle: String) raises -> LspPosition:
    var idx = src.find(needle)
    assert_true(Bool(idx), String("needle not found: ", needle))
    var li = FileLineIndex(src)
    return li.utf16_pos(src, UInt32(idx.value()))


def _apply_edits(src: String, edits: List[LspTextEdit]) -> String:
    var li = FileLineIndex(src)
    var starts = List[Int](capacity=len(edits))
    var ends = List[Int](capacity=len(edits))
    var texts = List[String](capacity=len(edits))
    for i in range(len(edits)):
        starts.append(Int(li.byte_offset_from_utf16(src, edits[i].range.start)))
        ends.append(Int(li.byte_offset_from_utf16(src, edits[i].range.end)))
        texts.append(edits[i].new_text.copy())
    # Sort descending by (start, end).
    var n = len(edits)
    for i in range(n):
        for j in range(i + 1, n):
            if starts[j] > starts[i] or (
                starts[j] == starts[i] and ends[j] > ends[i]
            ):
                var ts = starts[i]
                starts[i] = starts[j]
                starts[j] = ts
                var te = ends[i]
                ends[i] = ends[j]
                ends[j] = te
                var tt = texts[i].copy()
                texts[i] = texts[j].copy()
                texts[j] = tt^
    var cur = src.copy()
    for i in range(n):
        var s = starts[i]
        var e = ends[i]
        if s < 0:
            s = 0
        if e < s:
            e = s
        if s > cur.byte_length():
            s = cur.byte_length()
        if e > cur.byte_length():
            e = cur.byte_length()
        var next_cur = String(cur[byte=0:s], texts[i], cur[byte=e:])
        cur = next_cur^
    return cur^


def _load_optional_std_image() -> Optional[FrozenBaseImage]:
    var roots = List[String]()
    roots.append(String("."))
    var std_opt = discover_std_mojoc_path(roots, String(""), String(""))
    if not std_opt:
        return None
    var loaded = load_or_build_base_image_at_path(
        std_opt.value(), default_cache_dir(), False
    )
    return loaded.image


def _line_of_edit(edits: List[LspTextEdit], idx: Int) -> Int:
    return Int(edits[idx].range.start.line)


def _split_lines_plain(s: String) -> List[String]:
    var out = List[String]()
    var bs = s.as_bytes()
    var n = len(bs)
    var st = 0
    for i in range(n):
        if bs[i] == UInt8(ord("\n")):
            var ce = i
            if ce > st and bs[ce - 1] == UInt8(ord("\r")):
                ce -= 1
            out.append(String(s[byte=st:ce]))
            st = i + 1
    if st < n:
        out.append(String(s[byte=st:n]))
    return out^


# ---------------------------------------------------------------------------
# 1. Call Hierarchy Tests
# ---------------------------------------------------------------------------


def test_call_hierarchy_prepare_incoming_outgoing() raises:
    var leaf_src = (
        "# comment line\n"
        "def helper_fn[T: Copyable](x: Int) -> Int:\n"
        "    return x + 1\n"
        "struct Widget:\n"
        "    var v: Int\n"
        "    def compute(self) -> Int:\n"
        "        return self.ping() + self.ping()\n"
        "    def ping(self) -> Int:\n"
        "        return self.v\n"
    )
    var mid_src = (
        "from leaf import helper_fn\n"
        "def mid_fn(x: Int) -> Int:\n"
        "    # helper_fn(999) inside comment must not count\n"
        '    var s = "helper_fn(888)"\n'
        "    return helper_fn[Int](x) + len(s)\n"
    )
    var top_src = (
        "from mid import mid_fn\n"
        "def caller_fn(x: Int) -> Int:\n"
        "    return mid_fn(x) + mid_fn(x + 1)\n"
    )
    var unrelated_src = (
        "def mid_fn(x: Int) -> Int:\n"
        "    return x\n"
        "def unrelated_caller() -> Int:\n"
        "    return mid_fn(1)\n"
    )

    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/leaf.mojo", leaf_src)
    mem.write_file("/ws/mid.mojo", mid_src)
    mem.write_file("/ws/top.mojo", top_src)
    mem.write_file("/ws/unrelated.mojo", unrelated_src)
    var roots = List[String]()
    roots.append(String("/ws"))
    var std_img = _load_optional_std_image()
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=std_img,
        include_roots=roots.copy(),
        working_dir="/ws",
    )

    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/leaf.mojo"), "/ws/leaf.mojo", leaf_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/mid.mojo"), "/ws/mid.mojo", mid_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/top.mojo"), "/ws/top.mojo", top_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/unrelated.mojo"),
            "/ws/unrelated.mojo",
            unrelated_src,
        )
    )
    var mentions = build_mention_index_snapshot(ws_files)

    var leaf_tree = parse_source(leaf_src, PARSE_FULL)
    var leaf_int = StringInterner()
    var leaf_itree = extract_item_tree_from_tree(FileId(0), leaf_tree, leaf_int)
    var leaf_li = FileLineIndex(leaf_src)

    var mid_tree = parse_source(mid_src, PARSE_FULL)
    var mid_int = StringInterner()
    var mid_itree = extract_item_tree_from_tree(FileId(1), mid_tree, mid_int)
    var mid_li = FileLineIndex(mid_src)
    var mid_uri = fs_path_to_uri("/ws/mid.mojo")

    # Comment position -> empty
    var neg_items = prepare_call_hierarchy(
        fs_path_to_uri("/ws/leaf.mojo"),
        leaf_src,
        leaf_li,
        leaf_tree,
        leaf_itree,
        leaf_int,
        LspPosition(0, 3),
        rctx,
        roots,
        String("leaf"),
    )
    assert_equal(len(neg_items), 0, "comment position must return empty")

    # Prepare on `mid_fn`
    var prep_mid = prepare_call_hierarchy(
        mid_uri,
        mid_src,
        mid_li,
        mid_tree,
        mid_itree,
        mid_int,
        _find_pos(mid_src, "mid_fn(x: Int)"),
        rctx,
        roots,
        String("mid"),
        std_img,
    )
    assert_equal(len(prep_mid), 1, "expected 1 call hierarchy item for mid_fn")
    assert_equal(prep_mid[0].name, "mid_fn")
    assert_equal(prep_mid[0].kind, LSP_SYM_FUNCTION)

    # Call-site prepare_call_hierarchy assertions (`helper_fn[Int](x)` and `self.ping()`).
    var prep_cs_helper = prepare_call_hierarchy(
        mid_uri,
        mid_src,
        mid_li,
        mid_tree,
        mid_itree,
        mid_int,
        _find_pos(mid_src, "helper_fn[Int](x)"),
        rctx,
        roots,
        String("mid"),
        std_img,
    )
    assert_equal(
        len(prep_cs_helper), 1, "call-site prepare_call_hierarchy on helper_fn"
    )
    assert_equal(prep_cs_helper[0].name, "helper_fn")

    var prep_cs_ping = prepare_call_hierarchy(
        fs_path_to_uri("/ws/leaf.mojo"),
        leaf_src,
        leaf_li,
        leaf_tree,
        leaf_itree,
        leaf_int,
        _find_pos(leaf_src, "ping() + self.ping()"),
        rctx,
        roots,
        String("leaf"),
    )
    assert_equal(
        len(prep_cs_ping), 1, "call-site prepare_call_hierarchy on self.ping"
    )
    assert_equal(prep_cs_ping[0].name, "ping")

    # Incoming calls: must include caller_fn (grouped 2 from_ranges) and NOT unrelated_caller
    var inc = compute_incoming_calls(
        prep_mid[0],
        ws_files,
        Optional(mentions.copy()),
        rctx,
        roots,
        std_img,
    )
    var found_caller = False
    var found_unrelated = False
    for i in range(len(inc)):
        if inc[i].from_item.name == "caller_fn":
            found_caller = True
            assert_equal(
                len(inc[i].from_ranges),
                2,
                "duplicate calls from caller_fn must be grouped",
            )
        if inc[i].from_item.name == "unrelated_caller":
            found_unrelated = True
    assert_true(found_caller, "incomingCalls missing caller_fn")
    assert_false(
        found_unrelated, "incomingCalls leaked unrelated same-name caller"
    )

    # Cancelled incoming calls -> empty
    var cancel = CancelToken.new()
    cancel.cancel()
    var inc_c = compute_incoming_calls(
        prep_mid[0],
        ws_files,
        Optional(mentions.copy()),
        rctx,
        roots,
        None,
        cancel,
    )
    assert_equal(len(inc_c), 0, "cancelled incomingCalls must return empty")

    # Outgoing calls from `mid_fn`: parametric `helper_fn[Int](x)` must appear; comment/string ignored
    var out_res = compute_outgoing_calls_with_stubs(
        prep_mid[0],
        mid_src,
        mid_li,
        mid_tree,
        mid_itree,
        mid_int,
        rctx,
        roots,
        String("mid"),
        std_img,
    )
    var out_calls = out_res[0].copy()
    var found_helper = False
    var helper_ranges = 0
    for i in range(len(out_calls)):
        if out_calls[i].to_item.name == "helper_fn":
            found_helper = True
            helper_ranges = len(out_calls[i].from_ranges)
            assert_true(
                out_calls[i].to_item.uri.endswith("leaf.mojo"),
                "helper_fn URI must point to leaf.mojo",
            )
    assert_true(found_helper, "outgoingCalls missing parametric helper_fn")
    assert_equal(
        helper_ranges, 1, "comment/string mentions of helper_fn must be ignored"
    )

    # `mojoc://` outgoing calls must return []
    var mojoc_item = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/builtin/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var mojoc_out = compute_outgoing_calls(
        mojoc_item,
        mid_src,
        mid_li,
        mid_tree,
        mid_itree,
        mid_int,
        rctx,
        roots,
        String("mid"),
        std_img,
    )
    assert_equal(len(mojoc_out), 0, "outgoingCalls on mojoc:// must return []")

    # Method call `self.ping()` grouped (2 ranges)
    var prep_compute = prepare_call_hierarchy(
        fs_path_to_uri("/ws/leaf.mojo"),
        leaf_src,
        leaf_li,
        leaf_tree,
        leaf_itree,
        leaf_int,
        _find_pos(leaf_src, "compute(self)"),
        rctx,
        roots,
        String("leaf"),
    )
    assert_equal(len(prep_compute), 1, "expected item for Widget.compute")
    assert_equal(prep_compute[0].kind, LSP_SYM_METHOD)
    var comp_out = compute_outgoing_calls(
        prep_compute[0],
        leaf_src,
        leaf_li,
        leaf_tree,
        leaf_itree,
        leaf_int,
        rctx,
        roots,
        String("leaf"),
    )
    var found_ping = False
    for i in range(len(comp_out)):
        if comp_out[i].to_item.name == "ping":
            found_ping = True
            assert_equal(
                len(comp_out[i].from_ranges), 2, "self.ping must group 2 ranges"
            )
    assert_true(found_ping, "outgoingCalls missing self.ping")


# ---------------------------------------------------------------------------
# 2. Type Hierarchy Tests
# ---------------------------------------------------------------------------


def test_type_hierarchy_structs_traits_enums_stdlib() raises:
    var shapes_src = (
        "# comment\n"
        "trait Shape:\n"
        "    def area(self) -> Int: ...\n"
        "trait SubShape(Shape):\n"
        "    def label(self) -> String: ...\n"
        "struct Circle(Shape):\n"
        "    var r: Int\n"
        "    def area(self) -> Int:\n"
        "        return self.r\n"
        "enum Color:\n"
        "    case Red\n"
        "    case Green\n"
        "struct Multi(Comparable[Int] & Copyable):\n"
        "    var x: Int\n"
    )
    var rects_src = (
        "from shapes import Shape, SubShape\n"
        "from shapes import Shape as AliasShape\n"
        "struct Rect(SubShape):\n"
        "    var w: Int\n"
        "struct Tri(AliasShape):\n"
        "    var b: Int\n"
        "struct PlainBox(Copyable, Movable):\n"
        "    var n: Int\n"
    )

    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/shapes.mojo", shapes_src)
    mem.write_file("/ws/rects.mojo", rects_src)
    var roots = List[String]()
    roots.append(String("/ws"))
    var std_img = _load_optional_std_image()
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=std_img,
        include_roots=roots.copy(),
        working_dir="/ws",
    )

    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/shapes.mojo"), "/ws/shapes.mojo", shapes_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/rects.mojo"), "/ws/rects.mojo", rects_src
        )
    )
    var mentions = build_mention_index_snapshot(ws_files)

    var s_tree = parse_source(shapes_src, PARSE_FULL)
    var s_int = StringInterner()
    var s_itree = extract_item_tree_from_tree(FileId(0), s_tree, s_int)
    var s_li = FileLineIndex(shapes_src)
    var s_uri = fs_path_to_uri("/ws/shapes.mojo")

    # Complex composition / nested bracket parsing via `parse_nominal_direct_bases`
    var multi_idx = -1
    for i in range(len(s_itree.items)):
        if s_int.resolve(s_itree.items[i].name) == "Multi":
            multi_idx = i
            break
    assert_true(multi_idx >= 0, "Multi struct missing from ItemTree")
    var multi_bases = parse_nominal_direct_bases(
        s_tree.arena[], s_itree.items[multi_idx], String("Multi")
    )
    assert_true(len(multi_bases) >= 2, "expected Comparable and Copyable bases")
    assert_equal(multi_bases[0], "Comparable")
    assert_equal(multi_bases[1], "Copyable")

    # Prepare on enum Color
    var t_color = prepare_type_hierarchy(
        s_uri,
        shapes_src,
        s_li,
        s_tree,
        s_itree,
        s_int,
        _find_pos(shapes_src, "Color:"),
        rctx,
        roots,
        String("shapes"),
        std_img,
    )
    assert_equal(len(t_color), 1, "expected enum Color type hierarchy item")
    assert_equal(t_color[0].kind, LSP_SYM_ENUM)

    # Prepare on comment -> empty
    var t_neg = prepare_type_hierarchy(
        s_uri,
        shapes_src,
        s_li,
        s_tree,
        s_itree,
        s_int,
        LspPosition(0, 2),
        rctx,
        roots,
        String("shapes"),
        std_img,
    )
    assert_equal(len(t_neg), 0, "comment position must return empty type item")

    # Circle -> supertype Shape
    var t_circ = prepare_type_hierarchy(
        s_uri,
        shapes_src,
        s_li,
        s_tree,
        s_itree,
        s_int,
        _find_pos(shapes_src, "Circle("),
        rctx,
        roots,
        String("shapes"),
        std_img,
    )
    assert_equal(len(t_circ), 1)
    assert_equal(t_circ[0].kind, LSP_SYM_STRUCT)
    var circ_sup = compute_type_supertypes(
        t_circ[0], ws_files, Optional(mentions.copy()), rctx, roots, std_img
    )
    var has_shape = False
    for i in range(len(circ_sup)):
        if circ_sup[i].name == "Shape":
            has_shape = True
    assert_true(has_shape, "Circle supertypes must include Shape")

    # Shape -> subtypes include Circle, SubShape, and aliased Tri
    var t_shape = prepare_type_hierarchy(
        s_uri,
        shapes_src,
        s_li,
        s_tree,
        s_itree,
        s_int,
        _find_pos(shapes_src, "Shape:"),
        rctx,
        roots,
        String("shapes"),
        std_img,
    )
    assert_equal(len(t_shape), 1)
    assert_equal(t_shape[0].kind, LSP_SYM_INTERFACE)
    var shape_subs = compute_type_subtypes(
        t_shape[0], ws_files, Optional(mentions.copy()), rctx, roots, std_img
    )
    var saw_circle = False
    var saw_subshape = False
    var saw_tri = False
    for i in range(len(shape_subs)):
        if shape_subs[i].name == "Circle":
            saw_circle = True
        elif shape_subs[i].name == "SubShape":
            saw_subshape = True
        elif shape_subs[i].name == "Tri":
            saw_tri = True
    assert_true(saw_circle, "Shape subtypes missing Circle")
    assert_true(saw_subshape, "Shape subtypes missing SubShape")
    assert_true(saw_tri, "Shape subtypes missing aliased Tri")

    # SubShape -> cross-file subtype Rect
    var t_sub = prepare_type_hierarchy(
        s_uri,
        shapes_src,
        s_li,
        s_tree,
        s_itree,
        s_int,
        _find_pos(shapes_src, "SubShape("),
        rctx,
        roots,
        String("shapes"),
        std_img,
    )
    var sub_subs = compute_type_subtypes(
        t_sub[0], ws_files, Optional(mentions.copy()), rctx, roots, std_img
    )
    var saw_rect = False
    for i in range(len(sub_subs)):
        if sub_subs[i].name == "Rect":
            saw_rect = True
    assert_true(saw_rect, "SubShape subtypes missing cross-file Rect")

    # Cancellation -> empty
    var cancel = CancelToken.new()
    cancel.cancel()
    var sub_cancel = compute_type_subtypes(
        t_shape[0],
        ws_files,
        Optional(mentions.copy()),
        rctx,
        roots,
        std_img,
        cancel,
    )
    assert_equal(len(sub_cancel), 0, "cancelled subtypes must return empty")

    # Optional stdlib check: PlainBox supertypes include Copyable/Movable, and reverse subtypes include PlainBox
    if std_img:
        var r_tree = parse_source(rects_src, PARSE_FULL)
        var r_int = StringInterner()
        var r_itree = extract_item_tree_from_tree(FileId(1), r_tree, r_int)
        var r_li = FileLineIndex(rects_src)
        var t_pb = prepare_type_hierarchy(
            fs_path_to_uri("/ws/rects.mojo"),
            rects_src,
            r_li,
            r_tree,
            r_itree,
            r_int,
            _find_pos(rects_src, "PlainBox("),
            rctx,
            roots,
            String("rects"),
            std_img,
        )
        assert_equal(len(t_pb), 1)
        var pb_sup = compute_type_supertypes(
            t_pb[0], ws_files, Optional(mentions.copy()), rctx, roots, std_img
        )
        var found_std_idx = -1
        for i in range(len(pb_sup)):
            if pb_sup[i].name == "Copyable" or pb_sup[i].name == "Movable":
                found_std_idx = i
                break
        assert_true(
            found_std_idx >= 0, "PlainBox supertypes missing Copyable/Movable"
        )
        var std_subs = compute_type_subtypes(
            pb_sup[found_std_idx],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            std_img,
        )
        var saw_pb = False
        for i in range(len(std_subs)):
            if std_subs[i].name == "PlainBox":
                saw_pb = True
        assert_true(
            saw_pb, "stdlib trait subtypes must include workspace PlainBox"
        )


# ---------------------------------------------------------------------------
# 3. Code Lens & Document Links Tests
# ---------------------------------------------------------------------------


def test_code_lens_and_resolve() raises:
    var src = (
        "trait Drawable:\n"
        "    def draw(self) -> Int: ...\n"
        "struct Canvas(Drawable):\n"
        "    var w: Int\n"
        "    def draw(self) -> Int:\n"
        "        return self.w\n"
        "def helper() -> Int:\n"
        "    return 1\n"
        "def test_canvas():\n"
        "    _ = helper()\n"
        "def main():\n"
        "    _ = helper()\n"
    )
    var uri = fs_path_to_uri("/ws/lens.mojo")
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(0), tree, interner)
    var li = FileLineIndex(src)

    # Disabled toggle -> []
    var off_cfg = CodeLensSettings(enabled=False)
    assert_equal(
        len(compute_code_lenses(uri, tree, itree, interner, src, li, off_cfg)),
        0,
        "codeLens.enabled=False must return []",
    )

    # `mojoc://` URI -> []
    var on_cfg = CodeLensSettings()
    assert_equal(
        len(
            compute_code_lenses(
                String("mojoc://std/builtin/int.mojo"),
                tree,
                itree,
                interner,
                src,
                li,
                on_cfg,
            )
        ),
        0,
        "mojoc:// codeLens must return []",
    )

    var lenses = compute_code_lenses(
        uri, tree, itree, interner, src, li, on_cfg, version=Int64(7)
    )
    assert_true(
        len(lenses) >= 5, "expected trait/struct/helper/test/main lenses"
    )

    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/lens.mojo", src)
    var roots = List[String]()
    roots.append(String("/ws"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(WorkspaceFileDoc(uri, "/ws/lens.mojo", src))
    var mentions = build_mention_index_snapshot(ws_files)

    var saw_run = False
    var saw_run_test = False
    var saw_impl = False
    var saw_refs = False
    for i in range(len(lenses)):
        if case .some(ref cmd) = lenses[i].command:
            if cmd.title == "Run":
                saw_run = True
            elif cmd.title == "Run Test":
                saw_run_test = True
        else:
            # Stale version must skip resolution.
            var stale = resolve_code_lens(
                lenses[i],
                ws_files,
                Optional(mentions.copy()),
                rctx,
                roots,
                String("lens"),
                None,
                None,
                current_version=Int64(8),
            )
            assert_false(
                Bool(stale.command),
                "stale codeLens version must stay unresolved",
            )
            var resolved = resolve_code_lens(
                lenses[i],
                ws_files,
                Optional(mentions.copy()),
                rctx,
                roots,
                String("lens"),
                None,
                None,
                current_version=Int64(7),
            )
            if case .some(ref rcmd) = resolved.command:
                if rcmd.title == "1 implementation":
                    saw_impl = True
                elif rcmd.title == "2 references":
                    saw_refs = True
    assert_true(saw_run, "missing Run lens on main")
    assert_true(saw_run_test, "missing Run Test lens on test_canvas")
    assert_true(saw_impl, "missing resolved '1 implementation' lens")
    assert_true(saw_refs, "missing resolved '2 references' lens")

    # Individual category toggles
    var run_only = CodeLensSettings(
        enabled=True,
        references=False,
        implementations=False,
        run_main=True,
        run_tests=False,
    )
    var rl = compute_code_lenses(uri, tree, itree, interner, src, li, run_only)
    assert_equal(len(rl), 1, "run_main-only toggle must emit 1 lens")


def test_document_links_imports_and_urls() raises:
    var src = (
        "# See https://docs.modular.com/mojo/manual and"
        " http://example.org/spec.\n# Ignore foohttps://not-a-link.test\nfrom"
        " helper_mod import hval\nfrom .sub_mod import sval\nimport"
        ' pkg.mod_b\nfrom std.os import getenv\ndef f():\n    """Doc link:'
        ' https://example.org/docstring!"""\n    pass\n'
    )
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pkg/__init__.mojo", src)
    mem.write_file("/ws/pkg/sub_mod.mojo", "def sval() -> Int:\n    return 1\n")
    mem.write_file("/ws/pkg/mod_b.mojo", "def b() -> Int:\n    return 2\n")
    mem.write_file("/ws/helper_mod.mojo", "def hval() -> Int:\n    return 3\n")
    var roots = List[String]()
    roots.append(String("/ws"))
    var std_img = _load_optional_std_image()
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=std_img,
        include_roots=roots.copy(),
        working_dir="/ws",
    )

    var uri = fs_path_to_uri("/ws/pkg/__init__.mojo")
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(0), tree, interner)
    var li = FileLineIndex(src)

    var links = compute_document_links(
        uri,
        tree,
        itree,
        src,
        li,
        String("pkg"),
        roots,
        rctx,
        base_image=std_img,
    )
    var saw_helper = False
    var saw_sub = False
    var saw_mod_b = False
    var saw_https = False
    var saw_http = False
    var saw_doc = False
    var saw_bad = False
    var saw_std = False
    for i in range(len(links)):
        var t = links[i].target
        if t.startswith("file://") and t.endswith("helper_mod.mojo"):
            saw_helper = True
        elif t.startswith("file://") and t.endswith("sub_mod.mojo"):
            saw_sub = True
        elif t.startswith("file://") and t.endswith("mod_b.mojo"):
            saw_mod_b = True
        elif t == "https://docs.modular.com/mojo/manual":
            saw_https = True
        elif t == "http://example.org/spec":
            saw_http = True
        elif t == "https://example.org/docstring":
            saw_doc = True
        elif "not-a-link" in t:
            saw_bad = True
        elif t.startswith("mojoc://"):
            saw_std = True
    assert_true(saw_helper, "missing helper_mod.mojo file:// link")
    assert_true(saw_sub, "missing relative .sub_mod file:// link")
    assert_true(saw_mod_b, "missing import pkg.mod_b file:// link")
    assert_true(saw_https, "missing https comment URL")
    assert_true(saw_http, "missing http comment URL (trailing dot trimmed)")
    assert_true(saw_doc, "missing docstring URL (trailing ! trimmed)")
    assert_false(saw_bad, "non-boundary URL must be ignored")
    if std_img:
        assert_true(
            saw_std,
            "missing stdlib mojoc:// link for from std.os import getenv",
        )

    # Cancellation -> empty
    var cancel = CancelToken.new()
    cancel.cancel()
    var c_links = compute_document_links(
        uri, tree, itree, src, li, String("pkg"), roots, rctx, cancel=cancel
    )
    assert_equal(len(c_links), 0, "cancelled documentLink must return []")

    # Cap at 256 links
    var many = String("")
    for k in range(300):
        many.write("# https://example.org/p/")
        many.write(k)
        many.write("\n")
    var m_tree = parse_source(many, PARSE_FULL)
    var m_interner = StringInterner()
    var m_itree = extract_item_tree_from_tree(FileId(1), m_tree, m_interner)
    var m_links = compute_document_links(
        uri,
        m_tree,
        m_itree,
        many,
        FileLineIndex(many),
        String("pkg"),
        roots,
        rctx,
    )
    assert_equal(len(m_links), 256, "documentLink must be capped at 256")


# ---------------------------------------------------------------------------
# 4. Formatting, Subprocess Multiplexing & CST Fallback Tests
# ---------------------------------------------------------------------------


def test_formatter_discovery_and_subprocess_runner() raises:
    # Empty PATH must return ("", "none") — no `/proc/self/exe` sibling `.pixi` probe.
    var old_path = posix_getenv("PATH")
    var tdir = _make_temp_dir("fmt")
    var empty_bin = join(tdir, "empty_bin")
    var created = List[String]()
    try:
        makedirs(empty_bin, exist_ok=True)
        _ = _setenv("PATH", empty_bin)
        var disc_none = discover_mojo_formatter(String(""), String(""))
        assert_equal(disc_none[0], "")
        assert_equal(
            disc_none[1], "none", "empty PATH must fall back to 'none'"
        )
        if old_path.byte_length() > 0:
            _ = _setenv("PATH", old_path)
        else:
            _ = _unsetenv("PATH")

        # Mock `mblack` executable supporting clean echo/indent, rc=123 parse error, and >64 KiB round-trip.
        var mock_path = join(tdir, "mblack")
        created.append(mock_path.copy())
        _write_file(
            mock_path,
            (
                "#!/usr/bin/env python3\nimport sys\ndata ="
                " sys.stdin.read()\nif 'SYNTAX_ERR' in data:\n   "
                " sys.stderr.write('error: cannot format -: Cannot parse\\n')\n"
                "    sys.exit(123)\nout = ''.join(('    return ' + ln[9:]) if"
                " ln.startswith('  return ') else ln for ln in"
                " data.splitlines(True))\nif out and not out.endswith('\\n'):\n"
                "    out += '\\n'\nsys.stdout.write(out)\n"
            ),
        )
        assert_equal(_chmod_exec(mock_path), 0, "chmod mock mblack failed")

        var disc_mb = discover_mojo_formatter(mock_path, String(""))
        assert_equal(disc_mb[0], safe_normpath(mock_path))
        assert_equal(disc_mb[1], "mblack")

        # Parse error (rc=123) -> [] (never clobbers buffer)
        var bad_src = String("def SYNTAX_ERR(((:\n  return 1\n")
        var bad_edits = compute_document_formatting(
            bad_src,
            FileLineIndex(bad_src),
            LspFormattingOptions(),
            mock_path,
            String("mblack"),
        )
        assert_equal(len(bad_edits), 0, "rc=123 parse error must return []")

        # >64 KiB round-trip without pipe deadlock (~96 KiB)
        var big = String("def big_fn() -> Int:\n")
        for i in range(2500):
            big.write("    var item_")
            big.write(i)
            big.write(" = 12345678901234567890\n")
        big.write("  return 0\n")
        assert_true(
            big.byte_length() > 80000,
            "test payload must exceed 64 KiB pipe buffer",
        )
        var big_edits = compute_document_formatting(
            big,
            FileLineIndex(big),
            LspFormattingOptions(4, True, False, True, False),
            mock_path,
            String("mblack"),
        )
        assert_true(
            len(big_edits) >= 1,
            ">64 KiB formatting must succeed without deadlock",
        )
        var big_after = _apply_edits(big, big_edits)
        assert_true(
            "    return 0\n" in big_after,
            ">64 KiB formatted result must fix return indent",
        )
        var big_again = compute_document_formatting(
            big_after,
            FileLineIndex(big_after),
            LspFormattingOptions(4, True, False, True, False),
            mock_path,
            String("mblack"),
        )
        assert_equal(
            len(big_again), 0, "formatted >64 KiB file must be idempotent"
        )

        # Cancelled request -> [] immediately
        var cancel = CancelToken.new()
        cancel.cancel()
        var c_edits = compute_document_formatting(
            big,
            FileLineIndex(big),
            LspFormattingOptions(),
            mock_path,
            String("mblack"),
            80,
            cancel,
        )
        assert_equal(len(c_edits), 0, "cancelled formatting must return []")

        # Range formatting keeps untouched lines outside range
        var r_src = (
            "def first_fn( x:Int )->Int:\n"
            "  return x\n"
            "\n"
            "def second_fn( y:Int )->Int:\n"
            "  return y\n"
        )
        var rf_edits = compute_range_formatting(
            r_src,
            FileLineIndex(r_src),
            LspRange(LspPosition(3, 0), LspPosition(4, 10)),
            LspFormattingOptions(4, True, False, True, False),
            mock_path,
            String("mblack"),
        )
        assert_true(len(rf_edits) >= 1, "rangeFormatting must emit edit")
        var r_after = _apply_edits(r_src, rf_edits)
        var r_lines = _split_lines_plain(r_after)
        assert_equal(r_lines[0], "def first_fn( x:Int )->Int:")
        assert_equal(r_lines[1], "  return x")
        assert_equal(r_lines[4], "    return y")
    finally:
        if old_path.byte_length() > 0:
            _ = _setenv("PATH", old_path)
        else:
            _ = _unsetenv("PATH")
        _ = _rmdir(empty_bin)
        _cleanup_dir(tdir, created)


def test_cst_fallback_formatting_and_utf8() raises:
    var src = (
        "def cst_add(a: Int) -> Int:   \n"
        '  var msg = """\n'
        "  keep trailing   \n"
        '"""\n'
        "  return a   "
    )
    var opts = LspFormattingOptions(4, True, True, True, True)
    var edits = compute_document_formatting(
        src, FileLineIndex(src), opts, String(""), String("none")
    )
    assert_true(len(edits) >= 1, "CST fallback must emit edits")
    var after = _apply_edits(src, edits)
    assert_true(after.endswith("\n"), "CST fallback must insert final newline")
    assert_true(
        "  keep trailing   \n" in after,
        "CST fallback must preserve multiline string contents verbatim",
    )
    assert_true(
        "    return a\n" in after,
        "CST fallback must normalize indent and trim trailing spaces",
    )
    var again = compute_document_formatting(
        after, FileLineIndex(after), opts, String(""), String("none")
    )
    assert_equal(len(again), 0, "CST fallback must be idempotent")

    # Broken syntax in CST fallback -> []
    var brk = String("def broken(((:\n  var x = \n")
    var brk_edits = compute_document_formatting(
        brk, FileLineIndex(brk), opts, String(""), String("none")
    )
    assert_equal(
        len(brk_edits), 0, "CST fallback must leave broken syntax untouched"
    )

    # `tabSize=2` and `insertSpaces=False`
    var simple = String("def f():\n    return 1\n")
    var ed2 = compute_document_formatting(
        simple,
        FileLineIndex(simple),
        LspFormattingOptions(2, True, True, True, False),
        String(""),
        String("none"),
    )
    var after2 = _apply_edits(simple, ed2)
    assert_true("  return 1\n" in after2, "CST fallback must honor tabSize=2")

    var ed_tab = compute_document_formatting(
        simple,
        FileLineIndex(simple),
        LspFormattingOptions(4, False, True, True, False),
        String(""),
        String("none"),
    )
    var after_tab = _apply_edits(simple, ed_tab)
    assert_true(
        "\treturn 1\n" in after_tab,
        "CST fallback must honor insertSpaces=False",
    )

    # UTF-8 multibyte text safety
    var utf8_src = String('def greet() -> String:\n  return "🔥é包Ω"   ')
    var u_edits = compute_document_formatting(
        utf8_src, FileLineIndex(utf8_src), opts, String(""), String("none")
    )
    var u_after = _apply_edits(utf8_src, u_edits)
    assert_equal(u_after, 'def greet() -> String:\n    return "🔥é包Ω"\n')

    # Omitted/false `insertFinalNewline` and `trimFinalNewlines` preserves existing EOF `\n`.
    var opts_omit = LspFormattingOptions(4, True, False, False, False)
    var already_eof = String("def greet() -> String:\n    return \"hi\"\n")
    var eof_noop = compute_document_formatting(
        already_eof,
        FileLineIndex(already_eof),
        opts_omit,
        String(""),
        String("none"),
    )
    assert_equal(
        len(eof_noop),
        0,
        "formatting must preserve existing EOF newline when insertFinalNewline=False",
    )
    var unfmt_eof = String("def greet( )->String:\n  return  \"hi\"\n")
    var eof_edits = compute_document_formatting(
        unfmt_eof,
        FileLineIndex(unfmt_eof),
        opts_omit,
        String(""),
        String("none"),
    )
    assert_equal(
        _apply_edits(unfmt_eof, eof_edits),
        String("def greet() -> String:\n    return \"hi\"\n"),
    )


# ---------------------------------------------------------------------------
# 5. On-Type Formatting Tests (`"\n"` and `":"`)
# ---------------------------------------------------------------------------


def test_on_type_formatting() raises:
    var headers = List[String]()
    headers.append(String("def f():"))
    headers.append(String("fn f():"))
    headers.append(String("struct S:"))
    headers.append(String("trait T:"))
    headers.append(String("enum E:"))
    headers.append(String("union U:"))
    headers.append(String("if x:"))
    headers.append(String("elif y:"))
    headers.append(String("else:"))
    headers.append(String("for i in xs:"))
    headers.append(String("while c:"))
    headers.append(String("match v:"))
    headers.append(String("case 1:"))
    headers.append(String("try:"))
    headers.append(String("except:"))
    headers.append(String("finally:"))
    headers.append(String("with x:"))
    headers.append(String("var arr = ("))

    var sp4 = LspFormattingOptions(4, True)
    for i in range(len(headers)):
        var txt = String(headers[i], "\n\n")
        var eds = compute_on_type_formatting(
            txt, FileLineIndex(txt), LspPosition(1, 0), String("\n"), sp4
        )
        var after = _apply_edits(txt, eds)
        var lines = _split_lines_plain(after)
        assert_equal(
            lines[1],
            "    ",
            String("onType '\\n' expected 4 spaces after: ", headers[i]),
        )

    # `tabSize=2` and `insertSpaces=False`
    var def_txt = String("def f():\n\n")
    var e2 = compute_on_type_formatting(
        def_txt,
        FileLineIndex(def_txt),
        LspPosition(1, 0),
        String("\n"),
        LspFormattingOptions(2, True),
    )
    assert_equal(_split_lines_plain(_apply_edits(def_txt, e2))[1], "  ")
    var etab = compute_on_type_formatting(
        def_txt,
        FileLineIndex(def_txt),
        LspPosition(1, 0),
        String("\n"),
        LspFormattingOptions(4, False),
    )
    assert_equal(_split_lines_plain(_apply_edits(def_txt, etab))[1], "\t")

    # Multiline string suppresses auto-indent
    var ml_txt = String('var s = """\n\n"""\n')
    var ml_eds = compute_on_type_formatting(
        ml_txt, FileLineIndex(ml_txt), LspPosition(1, 0), String("\n"), sp4
    )
    assert_equal(len(ml_eds), 0, "must not auto-indent inside multiline string")

    # `:` dedent for `elif`, `else`, `except`, `finally`, `case`
    var cases_src = List[String]()
    var cases_line = List[Int]()
    var cases_col = List[Int]()
    var cases_exp = List[String]()

    cases_src.append(
        String(
            "def g(x: Int):\n    if x > 0:\n        pass\n        elif x =="
            " 0:\n"
        )
    )
    cases_line.append(3)
    cases_col.append(20)
    cases_exp.append(String("    elif x == 0:"))

    cases_src.append(
        String("def g(x: Int):\n    if x > 0:\n        pass\n        else:\n")
    )
    cases_line.append(3)
    cases_col.append(13)
    cases_exp.append(String("    else:"))

    cases_src.append(
        String("def g():\n    try:\n        pass\n        except:\n")
    )
    cases_line.append(3)
    cases_col.append(15)
    cases_exp.append(String("    except:"))

    cases_src.append(
        String("def g():\n    try:\n        pass\n        finally:\n")
    )
    cases_line.append(3)
    cases_col.append(16)
    cases_exp.append(String("    finally:"))

    cases_src.append(
        String(
            "def g(v: Int):\n    match v:\n        case 1:\n            pass\n "
            "           case _:\n"
        )
    )
    cases_line.append(4)
    cases_col.append(19)
    cases_exp.append(String("        case _:"))

    for i in range(len(cases_src)):
        var cs = cases_src[i]
        var cl = cases_line[i]
        var cc = cases_col[i]
        var eds = compute_on_type_formatting(
            cs,
            FileLineIndex(cs),
            LspPosition(UInt32(cl), UInt32(cc)),
            String(":"),
            sp4,
        )
        var after = _apply_edits(cs, eds)
        assert_equal(_split_lines_plain(after)[cl], cases_exp[i])


# ---------------------------------------------------------------------------
# 6. Linked Editing Ranges Tests
# ---------------------------------------------------------------------------


def test_linked_editing_ranges_and_isolation() raises:
    var src = (
        "struct Alpha:\n"
        "    var count: Int\n"
        "    def inc(mut self, step: Int) -> Int:\n"
        "        var total = self.count + step\n"
        "        self.count = total\n"
        "        return total + step\n"
        "    struct Inner:\n"
        "        var count: Int\n"
        "        def bump(mut self):\n"
        "            self.count += 1\n"
        "def sibling():\n"
        "    var total = 999\n"
        "    var step = 888\n"
        "    _ = total + step\n"
        "struct Beta:\n"
        "    var count: Int\n"
        "    def reset(mut self):\n"
        "        self.count = 0\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(0), tree, interner)
    var li = FileLineIndex(src)

    # Local `total` -> lines [3, 4, 5]
    var tot_opt = compute_linked_editing_ranges(
        src, li, _find_pos(src, "total = self.count"), tree, itree, interner
    )
    assert_true(
        Bool(tot_opt), "expected linked editing ranges for local 'total'"
    )
    ref tot = tot_opt.value()
    assert_equal(tot.word_pattern, String(LINKED_WORD_PATTERN))
    assert_equal(len(tot.ranges), 3)
    assert_equal(Int(tot.ranges[0].start.line), 3)
    assert_equal(Int(tot.ranges[1].start.line), 4)
    assert_equal(Int(tot.ranges[2].start.line), 5)

    # Parameter `step` -> lines [2, 3, 5]
    var step_opt = compute_linked_editing_ranges(
        src, li, _find_pos(src, "step: Int"), tree, itree, interner
    )
    assert_true(
        Bool(step_opt), "expected linked editing ranges for param 'step'"
    )
    ref step = step_opt.value()
    assert_equal(len(step.ranges), 3)
    assert_equal(Int(step.ranges[0].start.line), 2)
    assert_equal(Int(step.ranges[1].start.line), 3)
    assert_equal(Int(step.ranges[2].start.line), 5)

    # `self.count` -> lines [1, 3, 4], isolated from BOTH `Inner` and `Beta`!
    var fld_base = _find_pos(src, "self.count + step")
    var fld_pos = LspPosition(fld_base.line, fld_base.col + UInt32(5))
    var fld_opt = compute_linked_editing_ranges(
        src, li, fld_pos, tree, itree, interner
    )
    assert_true(Bool(fld_opt), "expected linked editing ranges for self.count")
    ref fld = fld_opt.value()
    assert_equal(len(fld.ranges), 3, "self.count must exclude Inner and Beta")
    assert_equal(Int(fld.ranges[0].start.line), 1)
    assert_equal(Int(fld.ranges[1].start.line), 3)
    assert_equal(Int(fld.ranges[2].start.line), 4)

    # Keyword `return` -> None
    var kw_opt = compute_linked_editing_ranges(
        src, li, _find_pos(src, "return total"), tree, itree, interner
    )
    assert_false(
        Bool(kw_opt), "keyword must return None for linkedEditingRange"
    )

    # `self` -> None
    var self_opt = compute_linked_editing_ranges(
        src, li, fld_base, tree, itree, interner
    )
    assert_false(
        Bool(self_opt), "'self' must return None for linkedEditingRange"
    )


def test_utf8_paths_safe_normpath_in_links() raises:
    var src = "from helper_mod import val\n"
    var dir_p = String("/ws/🔥/é/包")
    var file_p = String(dir_p, "/main.mojo")
    var helper_p = String(dir_p, "/helper_mod.mojo")
    var mem = InMemoryFileSystem(working_dir=dir_p)
    mem.write_file(file_p, src)
    mem.write_file(helper_p, "def val() -> Int:\n    return 1\n")
    var roots = List[String]()
    roots.append(dir_p.copy())
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots.copy(),
        working_dir=dir_p,
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(0), tree, interner)
    var links = compute_document_links(
        fs_path_to_uri(file_p),
        tree,
        itree,
        src,
        FileLineIndex(src),
        String("main"),
        roots,
        rctx,
    )
    assert_equal(
        len(links), 1, "UTF-8 directory import link must resolve cleanly"
    )
    assert_true(
        links[0].target.startswith("file://")
        and links[0].target.endswith("helper_mod.mojo"),
        String("unexpected UTF-8 link target: ", links[0].target),
    )


def _apply_edits_ws_c(
    src: String, li: FileLineIndex, edits: List[LspTextEdit]
) -> String:
    var idxs = List[Tuple[Int, Int, String]]()
    for i in range(len(edits)):
        var s = Int(li.byte_offset_from_utf16(src, edits[i].range.start))
        var e = Int(li.byte_offset_from_utf16(src, edits[i].range.end))
        idxs.append((s, e, edits[i].new_text.copy()))
    for i in range(1, len(idxs)):
        var ks = idxs[i][0]
        var ke = idxs[i][1]
        var kt = idxs[i][2].copy()
        var j = i - 1
        while j >= 0 and (
            idxs[j][0] < ks or (idxs[j][0] == ks and idxs[j][1] < ke)
        ):
            idxs[j + 1] = (idxs[j][0], idxs[j][1], idxs[j][2].copy())
            j -= 1
        idxs[j + 1] = (ks, ke, kt^)
    var out = src.copy()
    for i in range(len(idxs)):
        var s = idxs[i][0]
        var e = idxs[i][1]
        var t = idxs[i][2].copy()
        var rebuilt = String(out[byte=0:s], t, out[byte=e:])
        out = rebuilt^
    return out^


def test_wave1_ws_c_regressions() raises:
    # 1. rangeFormatting preserves interior indentation inside triple-quoted multiline strings.
    var fmt_src = (
        "def f() -> String:\n"
        '    var s = """\n'
        "    keep four spaces\n"
        '    """\n'
        "    return s\n"
    )
    var fmt_li = FileLineIndex(fmt_src)
    var fmt_opts = LspFormattingOptions(4, True, True, True)
    var fmt_edits = compute_range_formatting(
        fmt_src,
        fmt_li,
        LspRange(LspPosition(1, 0), LspPosition(4, 12)),
        fmt_opts,
        String(""),
        String("cst"),
    )
    var fmt_after = _apply_edits_ws_c(fmt_src, fmt_li, fmt_edits)
    assert_true(
        "\n    keep four spaces\n" in fmt_after,
        String("rangeFormatting corrupted multiline string:\n", fmt_after),
    )

    # 2. linkedEditingRange: nested fn parameter & local var shadowing do not leak.
    var le_param_src = (
        "def outer(x: Int) -> Int:\n"
        "    var y = x + 1\n"
        "    def inner(y: Int) -> Int:\n"
        "        return y * 2\n"
        "    return y + inner(y)\n"
    )
    var le_param_t = parse_source(le_param_src, PARSE_FULL)
    var le_param_i = StringInterner()
    var le_param_it = extract_item_tree_from_tree(
        FileId(10), le_param_t, le_param_i
    )
    var le_param_res = compute_linked_editing_ranges(
        le_param_src,
        FileLineIndex(le_param_src),
        _find_pos(le_param_src, "y = x + 1"),
        le_param_t,
        le_param_it,
        le_param_i,
    )
    assert_true(Bool(le_param_res))
    assert_equal(
        len(le_param_res.value().ranges),
        3,
        "nested def inner(y: Int) must not leak into outer y",
    )

    var le_var_src = (
        "def outer() -> Int:\n"
        "    var y = 1\n"
        "    def inner() -> Int:\n"
        "        var y = 2\n"
        "        return y\n"
        "    return y + inner()\n"
    )
    var le_var_t = parse_source(le_var_src, PARSE_FULL)
    var le_var_i = StringInterner()
    var le_var_it = extract_item_tree_from_tree(FileId(11), le_var_t, le_var_i)
    var le_var_res = compute_linked_editing_ranges(
        le_var_src,
        FileLineIndex(le_var_src),
        _find_pos(le_var_src, "y = 1"),
        le_var_t,
        le_var_it,
        le_var_i,
    )
    assert_true(Bool(le_var_res))
    assert_equal(
        len(le_var_res.value().ranges),
        2,
        "nested def inner() var y must not leak into outer y",
    )

    # 2b. linkedEditingRange multiline nested header `def inner(\n    y: Int\n):`.
    var le_ml_src = (
        "def outer(x: Int) -> Int:\n"
        "    var y = x\n"
        "    def inner(\n"
        "        y: Int\n"
        "    ) -> Int:\n"
        "        return y\n"
        "    return y\n"
    )
    var le_ml_t = parse_source(le_ml_src, PARSE_FULL)
    var le_ml_i = StringInterner()
    var le_ml_it = extract_item_tree_from_tree(FileId(12), le_ml_t, le_ml_i)
    var le_ml_res = compute_linked_editing_ranges(
        le_ml_src,
        FileLineIndex(le_ml_src),
        _find_pos(le_ml_src, "y = x"),
        le_ml_t,
        le_ml_it,
        le_ml_i,
    )
    assert_true(Bool(le_ml_res))
    assert_equal(
        len(le_ml_res.value().ranges),
        2,
        "multiline nested def header must remain isolated",
    )

    # 2c. Cursor on kwarg label `helper(y=1)` returns None.
    var le_kw_src = (
        "def f(a: Int) -> Int:\n"
        "    var y = a\n"
        "    _ = helper(y=1)\n"
        "    return y\n"
    )
    var le_kw_t = parse_source(le_kw_src, PARSE_FULL)
    var le_kw_i = StringInterner()
    var le_kw_it = extract_item_tree_from_tree(FileId(13), le_kw_t, le_kw_i)
    var le_kw_res = compute_linked_editing_ranges(
        le_kw_src,
        FileLineIndex(le_kw_src),
        _find_pos(le_kw_src, "y=1"),
        le_kw_t,
        le_kw_it,
        le_kw_i,
    )
    assert_false(
        Bool(le_kw_res), "cursor on skipped kwarg label must return None"
    )

    # 2d. Single-line method `def get(self) -> Int: return self.count` links all 3 occurrences.
    var le_sl_src = (
        "struct S:\n"
        "    var count: Int\n"
        "    def get(self) -> Int: return self.count\n"
        "    var other: Int\n"
        "    def inc(mut self):\n"
        "        self.count += 1\n"
    )
    var le_sl_t = parse_source(le_sl_src, PARSE_FULL)
    var le_sl_i = StringInterner()
    var le_sl_it = extract_item_tree_from_tree(FileId(14), le_sl_t, le_sl_i)
    var le_sl_res = compute_linked_editing_ranges(
        le_sl_src,
        FileLineIndex(le_sl_src),
        _find_pos(le_sl_src, "count: Int"),
        le_sl_t,
        le_sl_it,
        le_sl_i,
    )
    assert_true(Bool(le_sl_res))
    assert_equal(
        len(le_sl_res.value().ranges),
        3,
        "single-line method self.count must be linked",
    )
    var le_sib_res = compute_linked_editing_ranges(
        le_sl_src,
        FileLineIndex(le_sl_src),
        _find_pos(le_sl_src, "other: Int"),
        le_sl_t,
        le_sl_it,
        le_sl_i,
    )
    assert_true(
        Bool(le_sib_res), "sibling field after single-line method must link"
    )

    # 3. incomingCalls: unrelated unimported struct A.run, mojoc:// shadow, >256B parametric call.
    var mod_a_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 1\n"
        "def call_a() -> Int:\n"
        "    return A.run()\n"
    )
    var unrel_a_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 2\n"
        "def unrelated_caller() -> Int:\n"
        "    return A.run()\n"
    )
    var fake_len_src = "def len(x: Int) -> Int:\n    return x\n"
    var shadow_src = (
        "from fake_len import len\n"
        "def uses_fake_len() -> Int:\n"
        "    return len(5)\n"
    )
    var std_caller_src = (
        "def uses_std_len(s: String) -> Int:\n    return len(s)\n"
    )
    var long_param_type = String("T")
    for _ in range(30):
        long_param_type.write(", VeryLongTypeParamName")
    var poly_src = (
        "def long_poly() -> Int:\n    return 1\ndef call_long_poly() -> Int:\n"
        + String("    return long_poly[", long_param_type, "]()\n")
    )
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/mod_a.mojo", mod_a_src)
    mem.write_file("/ws/unrelated_a.mojo", unrel_a_src)
    mem.write_file("/ws/fake_len.mojo", fake_len_src)
    mem.write_file("/ws/shadow_len.mojo", shadow_src)
    mem.write_file("/ws/std_caller.mojo", std_caller_src)
    mem.write_file("/ws/poly.mojo", poly_src)
    var roots = List[String]()
    roots.append(String("/ws"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/mod_a.mojo"), "/ws/mod_a.mojo", mod_a_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/unrelated_a.mojo"),
            "/ws/unrelated_a.mojo",
            unrel_a_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/fake_len.mojo"),
            "/ws/fake_len.mojo",
            fake_len_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/shadow_len.mojo"),
            "/ws/shadow_len.mojo",
            shadow_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/std_caller.mojo"),
            "/ws/std_caller.mojo",
            std_caller_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/poly.mojo"), "/ws/poly.mojo", poly_src
        )
    )
    var mentions = build_mention_index_snapshot(ws_files)

    var ma_tree = parse_source(mod_a_src, PARSE_FULL)
    var ma_int = StringInterner()
    var ma_it = extract_item_tree_from_tree(FileId(0), ma_tree, ma_int)
    var prep_run = prepare_call_hierarchy(
        fs_path_to_uri("/ws/mod_a.mojo"),
        mod_a_src,
        FileLineIndex(mod_a_src),
        ma_tree,
        ma_it,
        ma_int,
        _find_pos(mod_a_src, "run() -> Int"),
        rctx,
        roots,
        String("mod_a"),
    )
    assert_equal(len(prep_run), 1)
    var inc_run = compute_incoming_calls(
        prep_run[0], ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    var saw_call_a = False
    var saw_unrel_a = False
    for i in range(len(inc_run)):
        if inc_run[i].from_item.name == "call_a":
            saw_call_a = True
        if inc_run[i].from_item.name == "unrelated_caller":
            saw_unrel_a = True
    assert_true(saw_call_a, "expected mod_a.call_a")
    assert_false(
        saw_unrel_a, "unrelated unimported struct A.run must not match"
    )

    var mojoc_len = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/builtin/len/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var inc_len = compute_incoming_calls(
        mojoc_len, ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    var saw_std_len = False
    var saw_fake_len = False
    for i in range(len(inc_len)):
        if inc_len[i].from_item.name == "uses_std_len":
            saw_std_len = True
        if inc_len[i].from_item.name == "uses_fake_len":
            saw_fake_len = True
    assert_true(saw_std_len, "expected unshadowed stdlib len caller")
    assert_false(
        saw_fake_len, "shadowed from fake_len import len must not match"
    )

    var p_tree = parse_source(poly_src, PARSE_FULL)
    var p_int = StringInterner()
    var p_it = extract_item_tree_from_tree(FileId(1), p_tree, p_int)
    var prep_poly = prepare_call_hierarchy(
        fs_path_to_uri("/ws/poly.mojo"),
        poly_src,
        FileLineIndex(poly_src),
        p_tree,
        p_it,
        p_int,
        _find_pos(poly_src, "long_poly() -> Int"),
        rctx,
        roots,
        String("poly"),
    )
    assert_equal(len(prep_poly), 1)
    var inc_poly = compute_incoming_calls(
        prep_poly[0], ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    assert_equal(
        len(inc_poly), 1, ">256B parametric bracket call must be found"
    )
    assert_equal(inc_poly[0].from_item.name, "call_long_poly")

    # 4. documentLink: balanced parens, nested scheme rejection, markdown URL.
    var url_src = (
        "# wiki: https://en.wikipedia.org/wiki/Mojo_(programming_language)\n"
        "# bad: https://https://x.y\n"
        "# [docs](https://example.com/md)\n"
    )
    var u_tree = parse_source(url_src, PARSE_FULL)
    var u_int = StringInterner()
    var u_it = extract_item_tree_from_tree(FileId(2), u_tree, u_int)
    var u_links = compute_document_links(
        fs_path_to_uri("/ws/urls.mojo"),
        u_tree,
        u_it,
        url_src,
        FileLineIndex(url_src),
        String("urls"),
        roots,
        rctx,
    )
    assert_equal(
        len(u_links),
        2,
        "expected exactly wiki URL and markdown URL (nested scheme rejected)",
    )
    assert_equal(
        u_links[0].target,
        String("https://en.wikipedia.org/wiki/Mojo_(programming_language)"),
    )
    assert_equal(u_links[1].target, String("https://example.com/md"))


def test_wave2_ws_c_regressions() raises:
    # N1: Large struct local variable linkedEditingRange (does not scan full struct).
    var big = String("struct Big:\n")
    for m in range(200):
        big.write("    def m")
        big.write(String(m))
        big.write("(self) -> Int:\n        var acc = ")
        big.write(String(m))
        big.write("\n        return acc\n")
    var big_t = parse_source(big, PARSE_FULL)
    var big_int = StringInterner()
    var big_it = extract_item_tree_from_tree(FileId(20), big_t, big_int)
    var big_li = FileLineIndex(big)
    var big_pos = _find_pos(big, "acc = 199")
    var big_res = compute_linked_editing_ranges(
        big, big_li, big_pos, big_t, big_it, big_int
    )
    assert_true(Bool(big_res), "expected linked ranges for local acc in Big")
    assert_equal(len(big_res.value().ranges), 2)

    # N3: Multiline nested def body, single-line def (top & nested), and multiline header inline body.
    var ml_inner_src = (
        "def outer() -> Int:\n"
        "    var y = 1\n"
        "    def inner(\n"
        "        y: Int,\n"
        "    ) -> Int:\n"
        "        return y\n"
        "    return y\n"
    )
    var mli_t = parse_source(ml_inner_src, PARSE_FULL)
    var mli_int = StringInterner()
    var mli_it = extract_item_tree_from_tree(FileId(21), mli_t, mli_int)
    var mli_li = FileLineIndex(ml_inner_src)
    var mli_ret_base = _find_pos(ml_inner_src, "        return y")
    var mli_ret_pos = LspPosition(
        mli_ret_base.line, mli_ret_base.col + UInt32(15)
    )
    var mli_res = compute_linked_editing_ranges(
        ml_inner_src, mli_li, mli_ret_pos, mli_t, mli_it, mli_int
    )
    assert_true(Bool(mli_res), "multiline nested inner body y must resolve")
    assert_equal(len(mli_res.value().ranges), 2)
    assert_equal(Int(mli_res.value().ranges[0].start.line), 3)
    assert_equal(Int(mli_res.value().ranges[1].start.line), 5)

    var sl_nest_src = (
        "def outer() -> Int:\n"
        "    def inner(y: Int) -> Int: return y\n"
        "    return inner(1)\n"
    )
    var sln_t = parse_source(sl_nest_src, PARSE_FULL)
    var sln_int = StringInterner()
    var sln_it = extract_item_tree_from_tree(FileId(22), sln_t, sln_int)
    var sln_li = FileLineIndex(sl_nest_src)
    var sln_param_res = compute_linked_editing_ranges(
        sl_nest_src,
        sln_li,
        _find_pos(sl_nest_src, "y: Int"),
        sln_t,
        sln_it,
        sln_int,
    )
    assert_true(Bool(sln_param_res))
    assert_equal(len(sln_param_res.value().ranges), 2)
    var sln_ret_base = _find_pos(sl_nest_src, "return y")
    var sln_ret_res = compute_linked_editing_ranges(
        sl_nest_src,
        sln_li,
        LspPosition(sln_ret_base.line, sln_ret_base.col + UInt32(7)),
        sln_t,
        sln_it,
        sln_int,
    )
    assert_true(Bool(sln_ret_res))
    assert_equal(len(sln_ret_res.value().ranges), 2)

    var sl_top_src = "def top(y: Int) -> Int: return y\n"
    var slt_t = parse_source(sl_top_src, PARSE_FULL)
    var slt_int = StringInterner()
    var slt_it = extract_item_tree_from_tree(FileId(23), slt_t, slt_int)
    var slt_li = FileLineIndex(sl_top_src)
    var slt_p_res = compute_linked_editing_ranges(
        sl_top_src,
        slt_li,
        _find_pos(sl_top_src, "y: Int"),
        slt_t,
        slt_it,
        slt_int,
    )
    assert_true(Bool(slt_p_res))
    assert_equal(len(slt_p_res.value().ranges), 2)
    var slt_r_base = _find_pos(sl_top_src, "return y")
    var slt_r_res = compute_linked_editing_ranges(
        sl_top_src,
        slt_li,
        LspPosition(slt_r_base.line, slt_r_base.col + UInt32(7)),
        slt_t,
        slt_it,
        slt_int,
    )
    assert_true(Bool(slt_r_res))
    assert_equal(len(slt_r_res.value().ranges), 2)

    var ml_inline_src = "def inner(\n    y: Int,\n) -> Int: return y\n"
    var ml_in_t = parse_source(ml_inline_src, PARSE_FULL)
    var ml_in_int = StringInterner()
    var ml_in_it = extract_item_tree_from_tree(FileId(24), ml_in_t, ml_in_int)
    var ml_in_li = FileLineIndex(ml_inline_src)
    var ml_in_p = compute_linked_editing_ranges(
        ml_inline_src,
        ml_in_li,
        _find_pos(ml_inline_src, "y: Int"),
        ml_in_t,
        ml_in_it,
        ml_in_int,
    )
    assert_true(Bool(ml_in_p))
    assert_equal(len(ml_in_p.value().ranges), 2)
    var ml_in_rb = _find_pos(ml_inline_src, "return y")
    var ml_in_r = compute_linked_editing_ranges(
        ml_inline_src,
        ml_in_li,
        LspPosition(ml_in_rb.line, ml_in_rb.col + UInt32(7)),
        ml_in_t,
        ml_in_it,
        ml_in_int,
    )
    assert_true(Bool(ml_in_r))
    assert_equal(len(ml_in_r.value().ranges), 2)

    # N4: Partial rangeFormatting starting strictly inside an open ml-string preserves trailing spaces.
    var pfmt_src = (
        "def f() -> String:\n"
        '    var s = """\n'
        "    alpha   \n"
        "    beta  \n"
        '    """\n'
        "    return s\n"
    )
    var pfmt_li = FileLineIndex(pfmt_src)
    var pfmt_opts = LspFormattingOptions(4, True, True, True)
    var pfmt_edits = compute_range_formatting(
        pfmt_src,
        pfmt_li,
        LspRange(LspPosition(2, 0), LspPosition(3, 10)),
        pfmt_opts,
        String(""),
        String("cst"),
    )
    var pfmt_after = _apply_edits_ws_c(pfmt_src, pfmt_li, pfmt_edits)
    assert_true(
        "    alpha   \n    beta  \n" in pfmt_after,
        String("partial rangeFormatting stripped ml-string ws:\n", pfmt_after),
    )

    # N2: All 5 incomingCalls false positives (shadowing, wrong alias, pkg.mod_a vs mod_a, fake_fn as len).
    var ma_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 1\n"
        "struct Other:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 2\n"
        "def helper() -> Int:\n"
        "    return 3\n"
        "def other_fn() -> Int:\n"
        "    return 4\n"
    )
    var pkg_ma_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 9\n"
    )
    var other_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 5\n"
    )
    var wc_ok_src = (
        "from mod_a import *\ndef wc_ok() -> Int:\n    return A.run()\n"
    )
    var direct_src = (
        "from mod_a import A\ndef direct() -> Int:\n    return A.run()\n"
    )
    var wc_imp_sh_src = (
        "from mod_a import *\nfrom other import A\n"
        "def wc_import_shadow() -> Int:\n    return A.run()\n"
    )
    var wrong_al_src = (
        "from mod_a import Other as A\n"
        "def wrong_alias() -> Int:\n    return A.run()\n"
    )
    var wc_al_sh_src = (
        "from mod_a import *\nfrom mod_a import Other as A\n"
        "def wc_alias_shadow() -> Int:\n    return A.run()\n"
    )
    var same_base_src = (
        "from mod_a import A\n"
        "def same_base_caller() -> Int:\n    return A.run()\n"
    )
    var wc_free_ok_src = (
        "from mod_a import *\ndef wc_free_ok() -> Int:\n    return helper()\n"
    )
    var wc_free_loc_src = (
        "from mod_a import *\ndef helper() -> Int:\n    return 0\n"
        "def wc_free_local_shadow() -> Int:\n    return helper()\n"
    )
    var wc_free_al_src = (
        "from mod_a import *\nfrom mod_a import other_fn as helper\n"
        "def wc_free_alias_shadow() -> Int:\n    return helper()\n"
    )
    var std_al_sh_src = (
        "from std.builtin import fake_fn as len\n"
        "def uses_fake_fn_as_len(x: Int) -> Int:\n    return len(x)\n"
    )
    var std_ok_src = "def uses_real_len(s: String) -> Int:\n    return len(s)\n"
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/mod_a.mojo", ma_src)
    mem.write_file("/ws/pkg/__init__.mojo", "")
    mem.write_file("/ws/pkg/mod_a.mojo", pkg_ma_src)
    mem.write_file("/ws/other.mojo", other_src)
    mem.write_file("/ws/wc_ok.mojo", wc_ok_src)
    mem.write_file("/ws/direct.mojo", direct_src)
    mem.write_file("/ws/wc_import_shadow.mojo", wc_imp_sh_src)
    mem.write_file("/ws/wrong_alias.mojo", wrong_al_src)
    mem.write_file("/ws/wc_alias_shadow.mojo", wc_al_sh_src)
    mem.write_file("/ws/same_base_caller.mojo", same_base_src)
    mem.write_file("/ws/wc_free_ok.mojo", wc_free_ok_src)
    mem.write_file("/ws/wc_free_local_shadow.mojo", wc_free_loc_src)
    mem.write_file("/ws/wc_free_alias_shadow.mojo", wc_free_al_src)
    mem.write_file("/ws/std_alias_shadow.mojo", std_al_sh_src)
    mem.write_file("/ws/std_ok.mojo", std_ok_src)
    var roots = List[String]()
    roots.append(String("/ws"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/mod_a.mojo"), "/ws/mod_a.mojo", ma_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/pkg/mod_a.mojo"),
            "/ws/pkg/mod_a.mojo",
            pkg_ma_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/wc_ok.mojo"), "/ws/wc_ok.mojo", wc_ok_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/direct.mojo"), "/ws/direct.mojo", direct_src
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/wc_import_shadow.mojo"),
            "/ws/wc_import_shadow.mojo",
            wc_imp_sh_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/wrong_alias.mojo"),
            "/ws/wrong_alias.mojo",
            wrong_al_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/wc_alias_shadow.mojo"),
            "/ws/wc_alias_shadow.mojo",
            wc_al_sh_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/same_base_caller.mojo"),
            "/ws/same_base_caller.mojo",
            same_base_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/wc_free_ok.mojo"),
            "/ws/wc_free_ok.mojo",
            wc_free_ok_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/wc_free_local_shadow.mojo"),
            "/ws/wc_free_local_shadow.mojo",
            wc_free_loc_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/wc_free_alias_shadow.mojo"),
            "/ws/wc_free_alias_shadow.mojo",
            wc_free_al_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/std_alias_shadow.mojo"),
            "/ws/std_alias_shadow.mojo",
            std_al_sh_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws/std_ok.mojo"), "/ws/std_ok.mojo", std_ok_src
        )
    )
    var mentions = build_mention_index_snapshot(ws_files)

    var ma_t = parse_source(ma_src, PARSE_FULL)
    var ma_int = StringInterner()
    var ma_it = extract_item_tree_from_tree(FileId(0), ma_t, ma_int)
    var prep_a = prepare_call_hierarchy(
        fs_path_to_uri("/ws/mod_a.mojo"),
        ma_src,
        FileLineIndex(ma_src),
        ma_t,
        ma_it,
        ma_int,
        _find_pos(ma_src, "run() -> Int"),
        rctx,
        roots,
        String("mod_a"),
    )
    assert_equal(len(prep_a), 1)
    var inc_a = compute_incoming_calls(
        prep_a[0], ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    var saw_wc_ok = False
    var saw_direct = False
    for i in range(len(inc_a)):
        var nm = inc_a[i].from_item.name
        if nm == "wc_ok":
            saw_wc_ok = True
        elif nm == "direct":
            saw_direct = True
        elif nm != "same_base_caller":
            assert_true(
                False,
                String("unexpected incoming caller for mod_a.A.run: ", nm),
            )
    assert_true(saw_wc_ok, "expected wc_ok for mod_a.A.run")
    assert_true(saw_direct, "expected direct for mod_a.A.run")

    var pma_t = parse_source(pkg_ma_src, PARSE_FULL)
    var pma_int = StringInterner()
    var pma_it = extract_item_tree_from_tree(FileId(1), pma_t, pma_int)
    var prep_pa = prepare_call_hierarchy(
        fs_path_to_uri("/ws/pkg/mod_a.mojo"),
        pkg_ma_src,
        FileLineIndex(pkg_ma_src),
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_pa), 1)
    var inc_pa = compute_incoming_calls(
        prep_pa[0], ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    assert_equal(
        len(inc_pa), 0, "pkg.mod_a.A.run must not match callers of mod_a.A.run"
    )

    var prep_hlp = prepare_call_hierarchy(
        fs_path_to_uri("/ws/mod_a.mojo"),
        ma_src,
        FileLineIndex(ma_src),
        ma_t,
        ma_it,
        ma_int,
        _find_pos(ma_src, "helper() -> Int"),
        rctx,
        roots,
        String("mod_a"),
    )
    assert_equal(len(prep_hlp), 1)
    var inc_hlp = compute_incoming_calls(
        prep_hlp[0], ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    assert_equal(len(inc_hlp), 1, "only wc_free_ok should match mod_a.helper")
    assert_equal(inc_hlp[0].from_item.name, "wc_free_ok")

    var mojoc_len = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/builtin/len/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var inc_len = compute_incoming_calls(
        mojoc_len, ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    assert_equal(len(inc_len), 1, "fake_fn as len must not match mojoc:// len")
    assert_equal(inc_len[0].from_item.name, "uses_real_len")

    # N5: Malformed URLs http://:8080/p and https://a..b must be rejected.
    var u2_src = (
        "# bad1: http://:8080/p\n"
        "# bad2: https://a..b\n"
        "# ok1: http://localhost:8080/p\n"
        "# ok2: https://example.com/a..b\n"
    )
    var u2_t = parse_source(u2_src, PARSE_FULL)
    var u2_int = StringInterner()
    var u2_it = extract_item_tree_from_tree(FileId(2), u2_t, u2_int)
    var u2_links = compute_document_links(
        fs_path_to_uri("/ws/urls2.mojo"),
        u2_t,
        u2_it,
        u2_src,
        FileLineIndex(u2_src),
        String("urls2"),
        roots,
        rctx,
    )
    assert_equal(len(u2_links), 2, "expected only valid URLs in u2_src")
    assert_equal(u2_links[0].target, String("http://localhost:8080/p"))
    assert_equal(u2_links[1].target, String("https://example.com/a..b"))


def test_wave4_ws_c_regressions() raises:
    var mem = InMemoryFileSystem(working_dir="/ws4")
    var pkg_ma_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 1\n"
        "struct Other:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 5\n"
        "def helper() -> Int:\n"
        "    return 2\n"
        "def wrong_fn() -> Int:\n"
        "    return 3\n"
    )
    var pkg_init_src = "from pkg.mod_a import A, helper, wrong_fn\n"
    var other_pkg_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 9\n"
        "def helper() -> Int:\n"
        "    return 8\n"
    )
    var other_reexp_init_src = "from pkg import mod_a\n"
    var fake_pkg_src = "def len(s: String) -> Int:\n    return 0\n"
    var reexp_caller_src = (
        "from pkg import A, helper\n"
        "def call_reexp() -> Int:\n"
        "    return A.run() + helper()\n"
    )
    var reexp_mod_caller_src = (
        "from other_reexp_pkg import mod_a\n"
        "def call_reexp_mod() -> Int:\n"
        "    return mod_a.helper()\n"
    )
    var wrong_alias_caller_src = (
        "from pkg.mod_a import Other as A\n"
        "from pkg import wrong_fn as helper\n"
        "def call_wrong_alias() -> Int:\n"
        "    return A.run() + helper()\n"
    )
    var other_pkg_caller_src = (
        "from other_pkg import A, helper\n"
        "def call_other() -> Int:\n"
        "    return A.run() + helper()\n"
    )
    var wc_shadow_caller_src = (
        "from pkg.mod_a import *\n"
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 0\n"
        "def helper() -> Int:\n"
        "    return 0\n"
        "def call_shadowed() -> Int:\n"
        "    return A.run() + helper()\n"
    )
    var std_len_caller_src = (
        "from std.builtin import len\n"
        "def call_std_len() -> Int:\n"
        '    return len("hi")\n'
    )
    var fake_len_caller_src = (
        "from fake_pkg import len\n"
        "def call_fake_len() -> Int:\n"
        '    return len("hi")\n'
    )

    mem.write_file("/ws4/pkg/__init__.mojo", pkg_init_src)
    mem.write_file("/ws4/pkg/mod_a.mojo", pkg_ma_src)
    mem.write_file("/ws4/other_pkg.mojo", other_pkg_src)
    mem.write_file("/ws4/other_reexp_pkg/__init__.mojo", other_reexp_init_src)
    mem.write_file("/ws4/fake_pkg.mojo", fake_pkg_src)
    mem.write_file("/ws4/reexp_caller.mojo", reexp_caller_src)
    mem.write_file("/ws4/reexp_mod_caller.mojo", reexp_mod_caller_src)
    mem.write_file("/ws4/wrong_alias_caller.mojo", wrong_alias_caller_src)
    mem.write_file("/ws4/other_pkg_caller.mojo", other_pkg_caller_src)
    mem.write_file("/ws4/wc_shadow_caller.mojo", wc_shadow_caller_src)
    mem.write_file("/ws4/std_len_caller.mojo", std_len_caller_src)
    mem.write_file("/ws4/fake_len_caller.mojo", fake_len_caller_src)

    var roots = List[String]()
    roots.append(String("/ws4"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/ws4",
    )

    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/pkg/mod_a.mojo"),
            "/ws4/pkg/mod_a.mojo",
            pkg_ma_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/reexp_caller.mojo"),
            "/ws4/reexp_caller.mojo",
            reexp_caller_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/reexp_mod_caller.mojo"),
            "/ws4/reexp_mod_caller.mojo",
            reexp_mod_caller_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/wrong_alias_caller.mojo"),
            "/ws4/wrong_alias_caller.mojo",
            wrong_alias_caller_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/other_pkg_caller.mojo"),
            "/ws4/other_pkg_caller.mojo",
            other_pkg_caller_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/wc_shadow_caller.mojo"),
            "/ws4/wc_shadow_caller.mojo",
            wc_shadow_caller_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/std_len_caller.mojo"),
            "/ws4/std_len_caller.mojo",
            std_len_caller_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/ws4/fake_len_caller.mojo"),
            "/ws4/fake_len_caller.mojo",
            fake_len_caller_src,
        )
    )
    var mentions = build_mention_index_snapshot(ws_files)

    var pma_t = parse_source(pkg_ma_src, PARSE_FULL)
    var pma_int = StringInterner()
    var pma_it = extract_item_tree_from_tree(FileId(0), pma_t, pma_int)

    var prep_a = prepare_call_hierarchy(
        fs_path_to_uri("/ws4/pkg/mod_a.mojo"),
        pkg_ma_src,
        FileLineIndex(pkg_ma_src),
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_a), 1)
    var inc_a = compute_incoming_calls(
        prep_a[0], ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    assert_equal(
        len(inc_a), 1, "only re-export caller call_reexp should match A.run"
    )
    assert_equal(inc_a[0].from_item.name, String("call_reexp"))

    var prep_h = prepare_call_hierarchy(
        fs_path_to_uri("/ws4/pkg/mod_a.mojo"),
        pkg_ma_src,
        FileLineIndex(pkg_ma_src),
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "helper() -> Int"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_h), 1)
    var inc_h = compute_incoming_calls(
        prep_h[0], ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    var saw_reexp = False
    var saw_reexp_mod = False
    for i in range(len(inc_h)):
        var nm = inc_h[i].from_item.name
        if nm == "call_reexp":
            saw_reexp = True
        elif nm == "call_reexp_mod":
            saw_reexp_mod = True
        else:
            assert_true(
                False,
                String("unexpected incoming caller for pkg.mod_a.helper: ", nm),
            )
    assert_true(saw_reexp, "expected call_reexp for pkg.mod_a.helper")
    assert_true(saw_reexp_mod, "expected call_reexp_mod for pkg.mod_a.helper")

    var mojoc_len = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/builtin/len/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var inc_len = compute_incoming_calls(
        mojoc_len, ws_files, Optional(mentions.copy()), rctx, roots, None
    )
    assert_equal(
        len(inc_len),
        1,
        "only from std.builtin import len should match mojoc:// len",
    )
    assert_equal(inc_len[0].from_item.name, String("call_std_len"))


def test_wave4_closure_ws_c() raises:
    var mem = InMemoryFileSystem(working_dir="/wsc4")
    var pkg_ma_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 1\n"
        "struct Other:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 5\n"
        "struct NotAMod:\n"
        "    @staticmethod\n"
        "    def helper() -> Int:\n"
        "        return 6\n"
        "def helper() -> Int:\n"
        "    return 2\n"
        "def run() -> Int:\n"
        "    return 7\n"
    )
    var pkg_init_src = "from pkg.mod_a import A, Other, helper, run\n"
    var other_reexp_init_src = "from pkg import mod_a\n"
    var other_reexp_alias_init_src = "from pkg.mod_a import Other as A\n"
    var pkg_alias_reexp_init_src = (
        "from pkg.mod_a import A as ReexpA, helper as reexp_helper\n"
    )

    var c_wrong_reexp_alias_src = (
        "from other_reexp_alias_pkg import A\n"
        "def c_wrong_reexp_alias() -> Int:\n"
        "    return A.run()\n"
    )
    var c_from_pkg_alias_src = (
        "from pkg import A as AliasA\n"
        "def c_from_pkg_alias() -> Int:\n"
        "    return AliasA.run()\n"
    )
    var c_wrong_alias_via_pkg_src = (
        "from pkg import Other as A\n"
        "def c_wrong_alias_via_pkg() -> Int:\n"
        "    return A.run()\n"
    )
    var c_pkg_init_alias_src = (
        "from pkg_alias_reexp import ReexpA\n"
        "def c_pkg_init_alias() -> Int:\n"
        "    return ReexpA.run()\n"
    )
    var c_struct_method_as_mod_src = (
        "from pkg.mod_a import NotAMod as mod_a\n"
        "def c_struct_method_as_mod() -> Int:\n"
        "    return mod_a.helper()\n"
    )
    var c_struct_method_direct_src = (
        "from pkg.mod_a import NotAMod\n"
        "def c_struct_method_direct() -> Int:\n"
        "    return NotAMod.helper()\n"
    )
    var c_from_mod_a_alias_src = (
        "from pkg.mod_a import A as AliasA\n"
        "def c_from_mod_a_alias() -> Int:\n"
        "    return AliasA.run()\n"
    )
    var c_imp_alias_src = (
        "import pkg.mod_a as ma\n"
        "def c_imp_alias() -> Int:\n"
        "    return ma.helper()\n"
    )
    var c_wc_unshadowed_src = (
        "from pkg.mod_a import *\n"
        "def c_wc_unshadowed() -> Int:\n"
        "    return helper()\n"
    )
    var c_reexp_mod_struct_src = (
        "from other_reexp_pkg import mod_a\n"
        "def c_reexp_mod_struct() -> Int:\n"
        "    return mod_a.A.run()\n"
    )
    var c_imp_alias_struct_src = (
        "import pkg.mod_a as ma\n"
        "def c_imp_alias_struct() -> Int:\n"
        "    return ma.A.run()\n"
    )
    var c_import_dotted_src = (
        "import pkg.mod_a\n"
        "def c_import_dotted() -> Int:\n"
        "    return pkg.mod_a.helper()\n"
    )
    var l_std_builtin_src = (
        "from std.builtin import len\n"
        "def l_std_builtin() -> Int:\n"
        '    return len("hi")\n'
    )
    var l_std_builtin_len_src = (
        "from std.builtin.len import len\n"
        "def l_std_builtin_len() -> Int:\n"
        '    return len("hi")\n'
    )
    var l_std_builtin_other_src = (
        "from std.builtin.other import len\n"
        "def l_std_builtin_other() -> Int:\n"
        '    return len("hi")\n'
    )
    var l_std_builtin_len_sub_src = (
        "from std.builtin.len.sub import len\n"
        "def l_std_builtin_len_sub() -> Int:\n"
        '    return len("hi")\n'
    )
    var l_ghost_fake_pkg_src = (
        "from ghost_fake_pkg import len\n"
        "def l_ghost_fake_pkg() -> Int:\n"
        '    return len("hi")\n'
    )
    var l_nested_shadow_src = (
        "def func_a() -> Int:\n"
        "    def len(s: String) -> Int:\n"
        "        return 1\n"
        '    return len("hi")\n'
        "def func_b() -> Int:\n"
        '    return len("hi")\n'
        "def func_c() -> Int:\n"
        "    def inner() -> Int:\n"
        "        def len(s: String) -> Int:\n"
        "            return 1\n"
        '        return len("a")\n'
        '    return len("hi")\n'
    )

    mem.write_file("/wsc4/pkg/__init__.mojo", pkg_init_src)
    mem.write_file("/wsc4/pkg/mod_a.mojo", pkg_ma_src)
    mem.write_file("/wsc4/other_reexp_pkg/__init__.mojo", other_reexp_init_src)
    mem.write_file(
        "/wsc4/other_reexp_alias_pkg/__init__.mojo", other_reexp_alias_init_src
    )
    mem.write_file(
        "/wsc4/pkg_alias_reexp/__init__.mojo", pkg_alias_reexp_init_src
    )

    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/wsc4/pkg/mod_a.mojo"),
            "/wsc4/pkg/mod_a.mojo",
            pkg_ma_src,
        )
    )
    var caller_specs = List[Tuple[String, String]]()
    caller_specs.append(
        (String("/wsc4/c_wrong_reexp_alias.mojo"), c_wrong_reexp_alias_src)
    )
    caller_specs.append(
        (String("/wsc4/c_from_pkg_alias.mojo"), c_from_pkg_alias_src)
    )
    caller_specs.append(
        (String("/wsc4/c_wrong_alias_via_pkg.mojo"), c_wrong_alias_via_pkg_src)
    )
    caller_specs.append(
        (String("/wsc4/c_pkg_init_alias.mojo"), c_pkg_init_alias_src)
    )
    caller_specs.append(
        (
            String("/wsc4/c_struct_method_as_mod.mojo"),
            c_struct_method_as_mod_src,
        )
    )
    caller_specs.append(
        (
            String("/wsc4/c_struct_method_direct.mojo"),
            c_struct_method_direct_src,
        )
    )
    caller_specs.append(
        (String("/wsc4/c_from_mod_a_alias.mojo"), c_from_mod_a_alias_src)
    )
    caller_specs.append((String("/wsc4/c_imp_alias.mojo"), c_imp_alias_src))
    caller_specs.append(
        (String("/wsc4/c_wc_unshadowed.mojo"), c_wc_unshadowed_src)
    )
    caller_specs.append(
        (String("/wsc4/c_reexp_mod_struct.mojo"), c_reexp_mod_struct_src)
    )
    caller_specs.append(
        (String("/wsc4/c_imp_alias_struct.mojo"), c_imp_alias_struct_src)
    )
    caller_specs.append(
        (String("/wsc4/c_import_dotted.mojo"), c_import_dotted_src)
    )
    caller_specs.append((String("/wsc4/l_std_builtin.mojo"), l_std_builtin_src))
    caller_specs.append(
        (String("/wsc4/l_std_builtin_len.mojo"), l_std_builtin_len_src)
    )
    caller_specs.append(
        (String("/wsc4/l_std_builtin_other.mojo"), l_std_builtin_other_src)
    )
    caller_specs.append(
        (String("/wsc4/l_std_builtin_len_sub.mojo"), l_std_builtin_len_sub_src)
    )
    caller_specs.append(
        (String("/wsc4/l_ghost_fake_pkg.mojo"), l_ghost_fake_pkg_src)
    )
    caller_specs.append(
        (String("/wsc4/l_nested_shadow.mojo"), l_nested_shadow_src)
    )
    for si in range(len(caller_specs)):
        mem.write_file(caller_specs[si][0], caller_specs[si][1])
        ws_files.append(
            WorkspaceFileDoc(
                fs_path_to_uri(caller_specs[si][0]),
                caller_specs[si][0],
                caller_specs[si][1],
            )
        )

    var roots = List[String]()
    roots.append(String("/wsc4"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/wsc4",
    )
    var mentions = build_mention_index_snapshot(ws_files)

    var pma_t = parse_source(pkg_ma_src, PARSE_FULL)
    var pma_int = StringInterner()
    var pma_it = extract_item_tree_from_tree(FileId(0), pma_t, pma_int)
    var pma_li = FileLineIndex(pkg_ma_src)
    var pma_uri = fs_path_to_uri("/wsc4/pkg/mod_a.mojo")

    def _caller_set(
        calls: List[LspCallHierarchyIncomingCall],
    ) -> Set[String]:
        var s = Set[String]()
        for i in range(len(calls)):
            s.add(calls[i].from_item.name)
        return s^

    # Target: pkg.mod_a.A.run (Defects A, C, Adjacent F).
    var prep_a_run = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int:\n        return 1"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_a_run), 1)
    var s_a_run = _caller_set(
        compute_incoming_calls(
            prep_a_run[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_true("c_from_pkg_alias" in s_a_run, "Defect A: c_from_pkg_alias")
    assert_true("c_from_mod_a_alias" in s_a_run, "c_from_mod_a_alias")
    assert_true("c_pkg_init_alias" in s_a_run, "Defect C: c_pkg_init_alias")
    assert_true("c_reexp_mod_struct" in s_a_run, "Adj F: c_reexp_mod_struct")
    assert_true("c_imp_alias_struct" in s_a_run, "Adj F: c_imp_alias_struct")
    assert_false(
        "c_wrong_reexp_alias" in s_a_run, "Defect A FP: c_wrong_reexp_alias"
    )
    assert_false("c_wrong_alias_via_pkg" in s_a_run, "c_wrong_alias_via_pkg")

    # Target: pkg.mod_a.Other.run (Defect A symmetric FN + Defect C).
    var prep_other_run = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int:\n        return 5"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_other_run), 1)
    var s_other_run = _caller_set(
        compute_incoming_calls(
            prep_other_run[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_true(
        "c_wrong_reexp_alias" in s_other_run, "Defect A: Other via reexp alias"
    )
    assert_true(
        "c_wrong_alias_via_pkg" in s_other_run, "Defect A: Other via pkg alias"
    )
    assert_false("c_from_pkg_alias" in s_other_run)

    # Target: pkg.mod_a.helper free fn (Defect B + Adjacent F).
    var prep_free_h = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "helper() -> Int:\n    return 2"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_free_h), 1)
    var s_free_h = _caller_set(
        compute_incoming_calls(
            prep_free_h[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_true("c_imp_alias" in s_free_h, "import pkg.mod_a as ma")
    assert_true("c_wc_unshadowed" in s_free_h, "wildcard free helper")
    assert_true("c_import_dotted" in s_free_h, "Adj F: pkg.mod_a.helper()")
    assert_false(
        "c_struct_method_as_mod" in s_free_h, "Defect B FP: NotAMod as mod_a"
    )
    assert_false(
        "c_struct_method_direct" in s_free_h, "Defect B FP: NotAMod.helper"
    )

    # Target: pkg.mod_a.NotAMod.helper (Adjacent E).
    var prep_notamod_h = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "helper() -> Int:\n        return 6"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_notamod_h), 1)
    var s_notamod_h = _caller_set(
        compute_incoming_calls(
            prep_notamod_h[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_true("c_struct_method_as_mod" in s_notamod_h)
    assert_true("c_struct_method_direct" in s_notamod_h)
    assert_false(
        "c_wc_unshadowed" in s_notamod_h,
        "Adj E FP: wildcard free helper must not match NotAMod.helper",
    )

    # Target: pkg.mod_a.run free fn (Defect B).
    var prep_free_run = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int:\n    return 7"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    assert_equal(len(prep_free_run), 1)
    var s_free_run = _caller_set(
        compute_incoming_calls(
            prep_free_run[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_false(
        "c_from_mod_a_alias" in s_free_run,
        "Defect B FP: AliasA.run vs free run",
    )

    # Target: mojoc://std/builtin/len/len.mojo (Defect D + Adjacent G).
    var m_len_dir = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/builtin/len/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var s_len_dir = _caller_set(
        compute_incoming_calls(
            m_len_dir, ws_files, Optional(mentions.copy()), rctx, roots, None
        )
    )
    assert_true("l_std_builtin" in s_len_dir)
    assert_true("l_std_builtin_len" in s_len_dir)
    assert_false("l_std_builtin_other" in s_len_dir)
    assert_false(
        "l_std_builtin_len_sub" in s_len_dir,
        "Defect D FP: std.builtin.len.sub",
    )
    assert_false("l_ghost_fake_pkg" in s_len_dir)
    assert_false("func_a" in s_len_dir, "Adj G: nested def len shadows func_a")
    assert_true("func_b" in s_len_dir, "Adj G: func_b must remain unshadowed")
    assert_true("func_c" in s_len_dir, "Adj G: inner def len must not leak")

    # Target: mojoc://std/builtin/len.mojo (Defect D).
    var m_len_file = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/builtin/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var s_len_file = _caller_set(
        compute_incoming_calls(
            m_len_file, ws_files, Optional(mentions.copy()), rctx, roots, None
        )
    )
    assert_true("l_std_builtin" in s_len_file)
    assert_true("l_std_builtin_len" in s_len_file)
    assert_false("l_std_builtin_other" in s_len_file, "Defect D FP: other")
    assert_false("l_std_builtin_len_sub" in s_len_file, "Defect D FP: len.sub")

    # Target: 1-slash mojoc://std/len.mojo & repeated-slash mojoc://std//len.mojo (Defect D).
    var m_len_1slash = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var s_len_1slash = _caller_set(
        compute_incoming_calls(
            m_len_1slash, ws_files, Optional(mentions.copy()), rctx, roots, None
        )
    )
    assert_false(
        "l_ghost_fake_pkg" in s_len_1slash,
        "Defect D: 1-slash mojoc:// must reject ghost_fake_pkg",
    )
    assert_false("l_std_builtin_other" in s_len_1slash)
    var m_len_2slash = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std//len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var s_len_2slash = _caller_set(
        compute_incoming_calls(
            m_len_2slash, ws_files, Optional(mentions.copy()), rctx, roots, None
        )
    )
    assert_false("l_ghost_fake_pkg" in s_len_2slash)
    assert_false("l_std_builtin_other" in s_len_2slash)


def test_wave6_closure_ws_c() raises:
    var mem = InMemoryFileSystem(working_dir="/wsc6")
    var pkg_ma_src = (
        "struct A:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 1\n"
        "struct Other:\n"
        "    @staticmethod\n"
        "    def run() -> Int:\n"
        "        return 5\n"
        "def helper() -> Int:\n"
        "    return 2\n"
        "def run() -> Int:\n"
        "    return 7\n"
    )
    var pkg_init_src = "from pkg.mod_a import A, Other, helper, run\n"
    var pkg_alias_reexp_src = (
        "from pkg.mod_a import A as ReexpA, helper as reexp_helper\n"
    )
    var other_pkg_src = (
        "struct NotAMod:\n"
        "    @staticmethod\n"
        "    def helper() -> Int:\n"
        "        return 42\n"
        "def other_fn() -> Int:\n"
        "    return 3\n"
    )
    var pkg_shadow_mod_init_src = "from other_pkg import NotAMod as mod_a\n"
    var pkg_shadow_mod_ma_src = "def helper() -> Int:\n    return 100\n"

    var c_from_run_chained_run_src = (
        "from pkg.mod_a import A, Other, run\n"
        "def c_from_run_chained_run() -> Int:\n"
        "    return get_a().run()\n"
    )
    var c_wc_chained_helper_src = (
        "from pkg.mod_a import *\n"
        "def c_wc_chained_helper() -> Int:\n"
        "    return make_obj().helper()\n"
    )
    var c_shadow_mod_struct_src = (
        "from pkg_shadow_mod import mod_a\n"
        "def c_shadow_mod_struct() -> Int:\n"
        "    return mod_a.helper()\n"
    )
    var c_func_nested_shadow_ws_src = (
        "from pkg.mod_a import helper\n"
        "def c_func_nested_shadow_ws() -> Int:\n"
        "    def helper() -> Int:\n"
        "        return 99\n"
        "    return helper()\n"
    )
    var c_func_alias_nested_shadow_ws_src = (
        "from pkg import helper as h\n"
        "def c_func_alias_nested_shadow_ws() -> Int:\n"
        "    def h() -> Int:\n"
        "        return 99\n"
        "    return h()\n"
    )
    var c_from_pkg_alias_helper_src = (
        "from pkg import helper as h\n"
        "def c_from_pkg_alias_helper() -> Int:\n"
        "    return h()\n"
    )
    var c_pkg_init_reexp_helper_src = (
        "from pkg_alias_reexp import reexp_helper\n"
        "def c_pkg_init_reexp_helper() -> Int:\n"
        "    return reexp_helper()\n"
    )
    var c_pkg_init_alias_helper_src = (
        "from pkg_alias_reexp import reexp_helper as rh\n"
        "def c_pkg_init_alias_helper() -> Int:\n"
        "    return rh()\n"
    )
    var c_wrong_pkg_alias_helper_src = (
        "from pkg import run as h\n"
        "def c_wrong_pkg_alias_helper() -> Int:\n"
        "    return h()\n"
    )
    var c_wrong_other_alias_helper_src = (
        "from other_pkg import other_fn as rh\n"
        "def c_wrong_other_alias_helper() -> Int:\n"
        "    return rh()\n"
    )
    var c_alias_helper_attr_src = (
        "from pkg import helper as h\n"
        "def c_alias_helper_attr() -> Int:\n"
        "    return make_obj().h()\n"
    )
    var c_alias_top_shadow_src = (
        "from pkg.mod_a import helper as h2\n"
        "def h2() -> Int:\n"
        "    return 5\n"
        "def c_alias_top_shadow() -> Int:\n"
        "    return h2()\n"
    )
    var c_ws_comptime_if_after_src = (
        "from pkg.mod_a import helper\n"
        "def c_ws_comptime_if_after() -> Int:\n"
        "    comptime if True:\n"
        "        def helper() -> Int:\n"
        "            return 99\n"
        "        _ = helper()\n"
        "    return helper()\n"
    )
    var l_w6_len_src = (
        "struct SiblingLen:\n"
        "    def len(self) -> Int:\n"
        "        return 9\n"
        "    def call_std_len(self, d: Dict[Int, Int]) -> Int:\n"
        "        return len(d)\n"
        "def func_bare_after_inner() -> Int:\n"
        "    def inner() -> Int:\n"
        "        def len(s: String) -> Int:\n"
        "            return 1\n"
        '        return len("a")\n'
        '    len("hi")\n'
        "    return 0\n"
        "def func_if_nested(flag: Bool) -> Int:\n"
        "    if flag:\n"
        "        def len(s: String) -> Int:\n"
        "            return 77\n"
        '        _ = len("a")\n'
        '    return len("hi")\n'
        "def func_if_else_nested(flag: Bool) -> Int:\n"
        "    if flag:\n"
        "        def len(s: String) -> Int:\n"
        "            return 77\n"
        '        _ = len("a")\n'
        "    else:\n"
        '        return len("hi")\n'
        "    return 0\n"
        "def func_multiline_if_nested(flag: Bool) -> Int:\n"
        "    if (\n"
        "        flag\n"
        "    ):\n"
        "        def len(s: String) -> Int:\n"
        "            return 77\n"
        '        _ = len("a")\n'
        '    return len("hi")\n'
        "def func_var_len() -> Int:\n"
        "    var len = CallableLen()\n"
        "    return len(1)\n"
        "def func_comptime_if_after() -> Int:\n"
        "    comptime if True:\n"
        "        def len(s: String) -> Int:\n"
        "            return 77\n"
        '        _ = len("a")\n'
        '    return len("hi")\n'
        "def func_comptime_if_inside() -> Int:\n"
        "    comptime if True:\n"
        "        def len(s: String) -> Int:\n"
        "            return 77\n"
        '        return len("a")\n'
        "    return 0\n"
        "def func_comptime_for_after() -> Int:\n"
        "    comptime for _ in range(1):\n"
        "        def len(s: String) -> Int:\n"
        "            return 77\n"
        '        _ = len("a")\n'
        '    return len("hi")\n'
        "def func_comptime_if_var_after() -> Int:\n"
        "    comptime if True:\n"
        "        var len = CallableLen()\n"
        "        _ = len(1)\n"
        '    return len("hi")\n'
        "def func_comptime_if_var_inside() -> Int:\n"
        "    comptime if True:\n"
        "        var len = CallableLen()\n"
        "        return len(1)\n"
        "    return 0\n"
    )

    mem.write_file("/wsc6/pkg/__init__.mojo", pkg_init_src)
    mem.write_file("/wsc6/pkg/mod_a.mojo", pkg_ma_src)
    mem.write_file("/wsc6/pkg_alias_reexp/__init__.mojo", pkg_alias_reexp_src)
    mem.write_file("/wsc6/other_pkg/__init__.mojo", other_pkg_src)
    mem.write_file(
        "/wsc6/pkg_shadow_mod/__init__.mojo", pkg_shadow_mod_init_src
    )
    mem.write_file("/wsc6/pkg_shadow_mod/mod_a.mojo", pkg_shadow_mod_ma_src)

    var ws_files = List[WorkspaceFileDoc]()
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/wsc6/pkg/mod_a.mojo"),
            "/wsc6/pkg/mod_a.mojo",
            pkg_ma_src,
        )
    )
    ws_files.append(
        WorkspaceFileDoc(
            fs_path_to_uri("/wsc6/pkg_shadow_mod/mod_a.mojo"),
            "/wsc6/pkg_shadow_mod/mod_a.mojo",
            pkg_shadow_mod_ma_src,
        )
    )
    var caller_specs = List[Tuple[String, String]]()
    caller_specs.append(
        (
            String("/wsc6/c_from_run_chained_run.mojo"),
            c_from_run_chained_run_src,
        )
    )
    caller_specs.append(
        (String("/wsc6/c_wc_chained_helper.mojo"), c_wc_chained_helper_src)
    )
    caller_specs.append(
        (String("/wsc6/c_shadow_mod_struct.mojo"), c_shadow_mod_struct_src)
    )
    caller_specs.append(
        (
            String("/wsc6/c_func_nested_shadow_ws.mojo"),
            c_func_nested_shadow_ws_src,
        )
    )
    caller_specs.append(
        (
            String("/wsc6/c_func_alias_nested_shadow_ws.mojo"),
            c_func_alias_nested_shadow_ws_src,
        )
    )
    caller_specs.append(
        (
            String("/wsc6/c_from_pkg_alias_helper.mojo"),
            c_from_pkg_alias_helper_src,
        )
    )
    caller_specs.append(
        (
            String("/wsc6/c_pkg_init_reexp_helper.mojo"),
            c_pkg_init_reexp_helper_src,
        )
    )
    caller_specs.append(
        (
            String("/wsc6/c_pkg_init_alias_helper.mojo"),
            c_pkg_init_alias_helper_src,
        )
    )
    caller_specs.append(
        (
            String("/wsc6/c_wrong_pkg_alias_helper.mojo"),
            c_wrong_pkg_alias_helper_src,
        )
    )
    caller_specs.append(
        (
            String("/wsc6/c_wrong_other_alias_helper.mojo"),
            c_wrong_other_alias_helper_src,
        )
    )
    caller_specs.append(
        (String("/wsc6/c_alias_helper_attr.mojo"), c_alias_helper_attr_src)
    )
    caller_specs.append(
        (String("/wsc6/c_alias_top_shadow.mojo"), c_alias_top_shadow_src)
    )
    caller_specs.append(
        (
            String("/wsc6/c_ws_comptime_if_after.mojo"),
            c_ws_comptime_if_after_src,
        )
    )
    caller_specs.append((String("/wsc6/l_w6_len.mojo"), l_w6_len_src))
    for si in range(len(caller_specs)):
        mem.write_file(caller_specs[si][0], caller_specs[si][1])
        ws_files.append(
            WorkspaceFileDoc(
                fs_path_to_uri(caller_specs[si][0]),
                caller_specs[si][0],
                caller_specs[si][1],
            )
        )

    var roots = List[String]()
    roots.append(String("/wsc6"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/wsc6",
    )
    var mentions = build_mention_index_snapshot(ws_files)

    var pma_t = parse_source(pkg_ma_src, PARSE_FULL)
    var pma_int = StringInterner()
    var pma_it = extract_item_tree_from_tree(FileId(0), pma_t, pma_int)
    var pma_li = FileLineIndex(pkg_ma_src)
    var pma_uri = fs_path_to_uri("/wsc6/pkg/mod_a.mojo")

    def _caller_set(
        calls: List[LspCallHierarchyIncomingCall],
    ) -> Set[String]:
        var s = Set[String]()
        for i in range(len(calls)):
            s.add(calls[i].from_item.name)
        return s^

    # Item 1: Chained calls must never match A.run, Other.run, free run, or free helper.
    var prep_a_run = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int:\n        return 1"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    var s_a_run = _caller_set(
        compute_incoming_calls(
            prep_a_run[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_false(
        "c_from_run_chained_run" in s_a_run,
        "W6 Item 1 FP: get_a().run() vs A.run",
    )
    var prep_other_run = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int:\n        return 5"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    var s_other_run = _caller_set(
        compute_incoming_calls(
            prep_other_run[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_false(
        "c_from_run_chained_run" in s_other_run,
        "W6 Item 1 FP: get_a().run() vs Other.run",
    )
    var prep_free_run = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "run() -> Int:\n    return 7"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    var s_free_run = _caller_set(
        compute_incoming_calls(
            prep_free_run[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_false(
        "c_from_run_chained_run" in s_free_run,
        "W6 Item 1 FP: get_a().run() vs free run",
    )
    assert_true(
        "c_wrong_pkg_alias_helper" in s_free_run,
        "W6 Item 7: from pkg import run as h must match free run",
    )

    # Items 1, 6, 7 on free helper.
    var prep_free_h = prepare_call_hierarchy(
        pma_uri,
        pkg_ma_src,
        pma_li,
        pma_t,
        pma_it,
        pma_int,
        _find_pos(pkg_ma_src, "helper() -> Int:\n    return 2"),
        rctx,
        roots,
        String("pkg.mod_a"),
    )
    var s_free_h = _caller_set(
        compute_incoming_calls(
            prep_free_h[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_false(
        "c_wc_chained_helper" in s_free_h,
        "W6 Item 1 FP: make_obj().helper() vs free helper",
    )
    assert_false(
        "c_func_nested_shadow_ws" in s_free_h,
        "W6 Item 6 FP: nested def helper shadows ws helper",
    )
    assert_false(
        "c_func_alias_nested_shadow_ws" in s_free_h,
        "W6 Item 6 FP: nested def h shadows alias h",
    )
    assert_true(
        "c_from_pkg_alias_helper" in s_free_h,
        "W6 Item 7: from pkg import helper as h",
    )
    assert_true(
        "c_pkg_init_reexp_helper" in s_free_h,
        "W6 Item 7: from pkg_alias_reexp import reexp_helper",
    )
    assert_true(
        "c_pkg_init_alias_helper" in s_free_h,
        "W6 Item 7: from pkg_alias_reexp import reexp_helper as rh",
    )
    assert_false(
        "c_wrong_pkg_alias_helper" in s_free_h,
        "W6 Item 7 FP: from pkg import run as h",
    )
    assert_false(
        "c_wrong_other_alias_helper" in s_free_h,
        "W6 Item 7 FP: from other_pkg import other_fn as rh",
    )
    assert_false(
        "c_alias_helper_attr" in s_free_h,
        "W6 Item 7 FP: make_obj().h()",
    )
    assert_false(
        "c_alias_top_shadow" in s_free_h,
        "W6 Item 7 FP: top-level def h2 shadows alias h2",
    )
    assert_true(
        "c_ws_comptime_if_after" in s_free_h,
        "W7: def helper inside comptime if must not leak outside",
    )

    # Item 3: pkg_shadow_mod struct shadowing submodule must be rejected.
    var sm_t = parse_source(pkg_shadow_mod_ma_src, PARSE_FULL)
    var sm_int = StringInterner()
    var sm_it = extract_item_tree_from_tree(FileId(1), sm_t, sm_int)
    var sm_li = FileLineIndex(pkg_shadow_mod_ma_src)
    var sm_uri = fs_path_to_uri("/wsc6/pkg_shadow_mod/mod_a.mojo")
    var prep_sm_h = prepare_call_hierarchy(
        sm_uri,
        pkg_shadow_mod_ma_src,
        sm_li,
        sm_t,
        sm_it,
        sm_int,
        _find_pos(pkg_shadow_mod_ma_src, "helper() -> Int:\n    return 100"),
        rctx,
        roots,
        String("pkg_shadow_mod.mod_a"),
    )
    var s_sm_h = _caller_set(
        compute_incoming_calls(
            prep_sm_h[0],
            ws_files,
            Optional(mentions.copy()),
            rctx,
            roots,
            None,
        )
    )
    assert_false(
        "c_shadow_mod_struct" in s_sm_h,
        "W6 Item 3 FP: struct shadowing submodule must be rejected",
    )

    # Items 2, 4, 5 on mojoc://std/builtin/len/len.mojo.
    var m_len_dir = LspCallHierarchyItem(
        name=String("len"),
        kind=LSP_SYM_FUNCTION,
        uri=String("mojoc://std/builtin/len/len.mojo"),
        range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        selection_range=LspRange(LspPosition(0, 0), LspPosition(0, 0)),
    )
    var s_len_dir = _caller_set(
        compute_incoming_calls(
            m_len_dir, ws_files, Optional(mentions.copy()), rctx, roots, None
        )
    )
    assert_true(
        "call_std_len" in s_len_dir,
        (
            "W6 Item 2: SiblingLen.call_std_len must not be shadowed by"
            " SiblingLen.len"
        ),
    )
    assert_true(
        "func_bare_after_inner" in s_len_dir,
        "W6 Item 4: bare len() after inner def must unwind",
    )
    assert_true(
        "func_if_nested" in s_len_dir,
        "W6 Item 5a: def len inside if must not leak outside",
    )
    assert_true(
        "func_if_else_nested" in s_len_dir,
        "W6 Item 5a: def len inside if must not leak into else",
    )
    assert_true(
        "func_multiline_if_nested" in s_len_dir,
        "W6 Item 5a: def len inside multiline if must not leak outside",
    )
    assert_false(
        "func_var_len" in s_len_dir,
        "W6 Item 5b: var len must shadow stdlib len",
    )
    assert_true(
        "func_comptime_if_after" in s_len_dir,
        "W7: def len inside comptime if must not leak outside",
    )
    assert_false(
        "func_comptime_if_inside" in s_len_dir,
        "W7: def len inside comptime if must shadow call inside block",
    )
    assert_true(
        "func_comptime_for_after" in s_len_dir,
        "W7: def len inside comptime for must not leak outside",
    )
    assert_true(
        "func_comptime_if_var_after" in s_len_dir,
        "W7: var len inside comptime if must not leak outside",
    )
    assert_false(
        "func_comptime_if_var_inside" in s_len_dir,
        "W7: var len inside comptime if must shadow call inside block",
    )


def test_cst_linked_editing_and_on_type_regressions() raises:
    # 1. Cursor inside comment, single-line string, triple-quoted string, and backtick returns None.
    var edge_src = (
        "def f(x: Int) -> Int:\n"
        "    # x in comment\n"
        '    var s = "x in string"\n'
        '    var m = """\n'
        "    x in ml\n"
        '    """\n'
        "    var `in` = 1\n"
        "    return x\n"
    )
    var edge_t = parse_source(edge_src, PARSE_FULL)
    var edge_i = StringInterner()
    var edge_it = extract_item_tree_from_tree(FileId(30), edge_t, edge_i)
    var edge_li = FileLineIndex(edge_src)
    assert_false(
        Bool(
            compute_linked_editing_ranges(
                edge_src,
                edge_li,
                _find_pos(edge_src, "x in comment"),
                edge_t,
                edge_it,
                edge_i,
            )
        ),
        "cursor inside comment must return None",
    )
    assert_false(
        Bool(
            compute_linked_editing_ranges(
                edge_src,
                edge_li,
                _find_pos(edge_src, "x in string"),
                edge_t,
                edge_it,
                edge_i,
            )
        ),
        "cursor inside string must return None",
    )
    assert_false(
        Bool(
            compute_linked_editing_ranges(
                edge_src,
                edge_li,
                _find_pos(edge_src, "x in ml"),
                edge_t,
                edge_it,
                edge_i,
            )
        ),
        "cursor inside triple-quoted string must return None",
    )
    assert_false(
        Bool(
            compute_linked_editing_ranges(
                edge_src,
                edge_li,
                _find_pos(edge_src, "`in`"),
                edge_t,
                edge_it,
                edge_i,
            )
        ),
        "cursor on backtick token must return None",
    )
    # Normal occurrence still links only param `x` and `return x` (skipping comments/strings).
    var ret_x_base = _find_pos(edge_src, "return x")
    var ret_x_pos = LspPosition(ret_x_base.line, ret_x_base.col + UInt32(7))
    var ret_x_res = compute_linked_editing_ranges(
        edge_src, edge_li, ret_x_pos, edge_t, edge_it, edge_i
    )
    assert_true(Bool(ret_x_res))
    assert_equal(len(ret_x_res.value().ranges), 2)
    assert_equal(Int(ret_x_res.value().ranges[0].start.line), 0)
    assert_equal(Int(ret_x_res.value().ranges[1].start.line), 7)

    # 2. `foo.self.count` must not be treated as `self.count`, and hash-consed RHS `count` in
    #    `var count: Int = count` must not be treated as the field declaration token.
    var field_edge_src = (
        "struct Box:\n"
        "    var count: Int = count\n"
        "    def get(self, foo: Box) -> Int:\n"
        "        _ = foo.self.count\n"
        "        return self.count\n"
    )
    var fe_t = parse_source(field_edge_src, PARSE_FULL)
    var fe_i = StringInterner()
    var fe_it = extract_item_tree_from_tree(FileId(31), fe_t, fe_i)
    var fe_li = FileLineIndex(field_edge_src)
    var rhs_pos = _find_pos(field_edge_src, "= count")
    assert_false(
        Bool(
            compute_linked_editing_ranges(
                field_edge_src,
                fe_li,
                LspPosition(rhs_pos.line, rhs_pos.col + UInt32(2)),
                fe_t,
                fe_it,
                fe_i,
            )
        ),
        "hash-consed RHS token matching field name must not link as field decl",
    )
    var fsc_base = _find_pos(field_edge_src, "foo.self.count")
    assert_false(
        Bool(
            compute_linked_editing_ranges(
                field_edge_src,
                fe_li,
                LspPosition(fsc_base.line, fsc_base.col + UInt32(9)),
                fe_t,
                fe_it,
                fe_i,
            )
        ),
        "foo.self.count must not link as self.count",
    )
    var sc_base = _find_pos(field_edge_src, "return self.count")
    var sc_res = compute_linked_editing_ranges(
        field_edge_src,
        fe_li,
        LspPosition(sc_base.line, sc_base.col + UInt32(12)),
        fe_t,
        fe_it,
        fe_i,
    )
    assert_true(Bool(sc_res))
    assert_equal(len(sc_res.value().ranges), 2)
    assert_equal(Int(sc_res.value().ranges[0].start.line), 1)
    assert_equal(Int(sc_res.value().ranges[1].start.line), 4)

    # 3. Default expression after nested call paren must not be mistaken for a parameter name,
    #    and outer decorator arg on a nested `def` links in the outer scope.
    var param_edge_src = (
        "def outer(a: Int = helper(1) + b, b: Int) -> Int:\n"
        "    @dec(b)\n"
        "    def inner(b: Int) -> Int:\n"
        "        return b\n"
        "    return b + inner(b)\n"
    )
    var pe_t = parse_source(param_edge_src, PARSE_FULL)
    var pe_i = StringInterner()
    var pe_it = extract_item_tree_from_tree(FileId(32), pe_t, pe_i)
    var pe_li = FileLineIndex(param_edge_src)
    var pe_res = compute_linked_editing_ranges(
        param_edge_src,
        pe_li,
        _find_pos(param_edge_src, "b: Int)"),
        pe_t,
        pe_it,
        pe_i,
    )
    assert_true(Bool(pe_res))
    assert_equal(
        len(pe_res.value().ranges),
        4,
        "expected param b, @dec(b), return b, inner(b) (excluding default & inner scope)",
    )

    # 4. Walrus binding `y := 1` in body and drifted tree safe bailout.
    var walrus_src = "def w() -> Int:\n    if (y := 1) > 0:\n        return y\n    return 0\n"
    var wt = parse_source(walrus_src, PARSE_FULL)
    var wi = StringInterner()
    var wit = extract_item_tree_from_tree(FileId(33), wt, wi)
    var wli = FileLineIndex(walrus_src)
    var wres = compute_linked_editing_ranges(
        walrus_src,
        wli,
        _find_pos(walrus_src, "y := 1"),
        wt,
        wit,
        wi,
    )
    assert_true(Bool(wres))
    assert_equal(len(wres.value().ranges), 2)

    var drifted_t = parse_source("def short(): pass\n", PARSE_FULL)
    assert_false(
        Bool(
            compute_linked_editing_ranges(
                walrus_src,
                wli,
                _find_pos(walrus_src, "y := 1"),
                drifted_t,
                wit,
                wi,
            )
        ),
        "drifted GreenTree must safely return None",
    )

    # 5. `compute_on_type_formatting` with `tree_opt` (comments, strings, dedent, unclosed ml, drifted fallback).
    var sp4 = LspFormattingOptions(4, True)
    var cmt_nl = String('def f():  # comment with "\n\n')
    var cmt_eds = compute_on_type_formatting(
        cmt_nl,
        FileLineIndex(cmt_nl),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(cmt_nl, PARSE_FULL)),
    )
    assert_equal(_split_lines_plain(_apply_edits(cmt_nl, cmt_eds))[1], "    ")

    var str_colon = String('var s = "foo:"\n\n')
    var sc_eds = compute_on_type_formatting(
        str_colon,
        FileLineIndex(str_colon),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(str_colon, PARSE_FULL)),
    )
    assert_equal(len(sc_eds), 0, "string ending in ':' must not extra-indent")

    var str_paren = String('var s = "foo("\n\n')
    var sp_eds = compute_on_type_formatting(
        str_paren,
        FileLineIndex(str_paren),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(str_paren, PARSE_FULL)),
    )
    assert_equal(len(sp_eds), 0, "string containing '(' must not extra-indent")

    var cmt_elif = String("def g(x: Int):\n    if x:\n        # elif x:\n")
    var ce_eds = compute_on_type_formatting(
        cmt_elif,
        FileLineIndex(cmt_elif),
        LspPosition(2, 17),
        String(":"),
        sp4,
        tree_opt=Optional(parse_source(cmt_elif, PARSE_FULL)),
    )
    assert_equal(len(ce_eds), 0, "':' inside comment must not trigger dedent")

    var ded_src = String(
        "def g(x: Int):\n    if x > 0:\n        pass\n        elif x == 0:  # note\n"
    )
    var ded_eds = compute_on_type_formatting(
        ded_src,
        FileLineIndex(ded_src),
        LspPosition(3, 20),
        String(":"),
        sp4,
        tree_opt=Optional(parse_source(ded_src, PARSE_FULL)),
    )
    assert_equal(
        _split_lines_plain(_apply_edits(ded_src, ded_eds))[3],
        "    elif x == 0:  # note",
    )

    var ml_unclosed = String('def f():\n    var s = """if True:\n')
    var mlu_eds = compute_on_type_formatting(
        ml_unclosed,
        FileLineIndex(ml_unclosed),
        LspPosition(2, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(ml_unclosed, PARSE_FULL)),
    )
    assert_equal(len(mlu_eds), 0)

    var drift_nl = String("def f():\n\n")
    var dr_eds = compute_on_type_formatting(
        drift_nl,
        FileLineIndex(drift_nl),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(drifted_t.copy()),
    )
    assert_equal(
        _split_lines_plain(_apply_edits(drift_nl, dr_eds))[1],
        "    ",
        "drifted tree_opt must fall back cleanly to line scan",
    )

    # 6. [B-1] Long-gap / unmatched `elif` / `else:` and comment-gap backward CST cursor.
    var gap_buf = String("def g(x: Int):\n    if x > 0:\n")
    for _ in range(520):
        gap_buf += "        var y = 1\n"
    gap_buf += "        elif x == 0:\n"
    var gap_t = parse_source(gap_buf, PARSE_FULL)
    var gap_eds = compute_on_type_formatting(
        gap_buf,
        FileLineIndex(gap_buf),
        LspPosition(522, 20),
        String(":"),
        sp4,
        tree_opt=Optional(gap_t.copy()),
    )
    var gap_no_eds = compute_on_type_formatting(
        gap_buf,
        FileLineIndex(gap_buf),
        LspPosition(522, 20),
        String(":"),
        sp4,
    )
    assert_equal(len(gap_eds), 0, "unmatched elif past 512-line cap returns []")
    assert_equal(len(gap_eds), len(gap_no_eds))

    var cmt_gap = String("def g(x: Int):\n    if x > 0:\n")
    for _ in range(400):
        cmt_gap += "    # spacer comment\n"
    cmt_gap += "        elif x == 0:\n"
    var cmt_gap_t = parse_source(cmt_gap, PARSE_FULL)
    var cmt_gap_eds = compute_on_type_formatting(
        cmt_gap,
        FileLineIndex(cmt_gap),
        LspPosition(402, 20),
        String(":"),
        sp4,
        tree_opt=Optional(cmt_gap_t.copy()),
    )
    assert_equal(len(cmt_gap_eds), 1, "400-comment gap elif must still dedent")
    assert_equal(
        _split_lines_plain(_apply_edits(cmt_gap, cmt_gap_eds))[402],
        "    elif x == 0:",
    )

    var else_gap = String("def g(x: Int):\n    if x > 0:\n")
    for _ in range(200):
        else_gap += "        var z = 1\n"
    else_gap += "        else:\n"
    var else_gap_t = parse_source(else_gap, PARSE_FULL)
    var else_gap_eds = compute_on_type_formatting(
        else_gap,
        FileLineIndex(else_gap),
        LspPosition(202, 13),
        String(":"),
        sp4,
        tree_opt=Optional(else_gap_t.copy()),
    )
    assert_equal(len(else_gap_eds), 1, "200-stmt gap else must dedent")
    assert_equal(
        _split_lines_plain(_apply_edits(else_gap, else_gap_eds))[202],
        "    else:",
    )

    # 7. [B-2] Col-0 triple-quoted docstrings under def/struct/unclosed `(` indent cleanly;
    #    interior lines still return `[]`.
    var doc1 = String('def f():\n"""doc"""\n')
    var doc2 = String("def f():\n'''doc'''\n")
    var doc3 = String('def f():\n"""doc\nline2"""\n')
    var doc4 = String('struct S:\n"""doc"""\n')
    var doc5 = String('def f():\n    foo(\n"""a"""\n')
    var doc1_eds = compute_on_type_formatting(
        doc1,
        FileLineIndex(doc1),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(doc1, PARSE_FULL)),
    )
    assert_equal(_split_lines_plain(_apply_edits(doc1, doc1_eds))[1], '    """doc"""')
    var doc2_eds = compute_on_type_formatting(
        doc2,
        FileLineIndex(doc2),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(doc2, PARSE_FULL)),
    )
    assert_equal(_split_lines_plain(_apply_edits(doc2, doc2_eds))[1], "    '''doc'''")
    var doc3_t = parse_source(doc3, PARSE_FULL)
    var doc3_eds = compute_on_type_formatting(
        doc3,
        FileLineIndex(doc3),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(doc3_t.copy()),
    )
    assert_equal(_split_lines_plain(_apply_edits(doc3, doc3_eds))[1], '    """doc')
    var doc3_in_eds = compute_on_type_formatting(
        doc3,
        FileLineIndex(doc3),
        LspPosition(2, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(doc3_t.copy()),
    )
    assert_equal(len(doc3_in_eds), 0, "interior of triple docstring must stay []")
    var doc4_eds = compute_on_type_formatting(
        doc4,
        FileLineIndex(doc4),
        LspPosition(1, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(doc4, PARSE_FULL)),
    )
    assert_equal(_split_lines_plain(_apply_edits(doc4, doc4_eds))[1], '    """doc"""')
    var doc5_eds = compute_on_type_formatting(
        doc5,
        FileLineIndex(doc5),
        LspPosition(2, 0),
        String("\n"),
        sp4,
        tree_opt=Optional(parse_source(doc5, PARSE_FULL)),
    )
    assert_equal(
        _split_lines_plain(_apply_edits(doc5, doc5_eds))[2], '        """a"""'
    )

    # 8. [B-3] Reverse-cursor symmetry inside `@dec(b)` on nested def (single & stacked),
    #    nested struct, and method inside nested struct inside outer def.
    var dec_fn_src = (
        "def outer(b: Int) -> Int:\n"
        "    @dec(b)\n"
        "    @dec2(b)\n"
        "    def inner(b: Int) -> Int:\n"
        "        return b\n"
        "    return inner(b)\n"
    )
    var df_t = parse_source(dec_fn_src, PARSE_FULL)
    var df_i = StringInterner()
    var df_it = extract_item_tree_from_tree(FileId(34), df_t, df_i)
    var df_li = FileLineIndex(dec_fn_src)
    var df_outer_pos = _find_pos(dec_fn_src, "b: Int) -> Int:")
    var df_d1_base = _find_pos(dec_fn_src, "@dec(b)")
    var df_d2_base = _find_pos(dec_fn_src, "@dec2(b)")
    var df_r_outer = compute_linked_editing_ranges(
        dec_fn_src, df_li, df_outer_pos, df_t, df_it, df_i
    )
    var df_r_d1 = compute_linked_editing_ranges(
        dec_fn_src,
        df_li,
        LspPosition(df_d1_base.line, df_d1_base.col + UInt32(5)),
        df_t,
        df_it,
        df_i,
    )
    var df_r_d2 = compute_linked_editing_ranges(
        dec_fn_src,
        df_li,
        LspPosition(df_d2_base.line, df_d2_base.col + UInt32(6)),
        df_t,
        df_it,
        df_i,
    )
    assert_true(Bool(df_r_outer))
    assert_true(Bool(df_r_d1), "cursor in @dec(b) must link outer scope")
    assert_true(Bool(df_r_d2), "cursor in stacked @dec2(b) must link outer scope")
    assert_equal(len(df_r_outer.value().ranges), 4)
    assert_equal(len(df_r_d1.value().ranges), len(df_r_outer.value().ranges))
    assert_equal(len(df_r_d2.value().ranges), len(df_r_outer.value().ranges))
    for ri in range(4):
        assert_equal(df_r_d1.value().ranges[ri], df_r_outer.value().ranges[ri])
        assert_equal(df_r_d2.value().ranges[ri], df_r_outer.value().ranges[ri])

    var dec_st_src = (
        "def outer(b: Int):\n"
        "    @dec(b)\n"
        "    struct Inner:\n"
        "        var x: Int\n"
        "    _ = b\n"
    )
    var ds_t = parse_source(dec_st_src, PARSE_FULL)
    var ds_i = StringInterner()
    var ds_it = extract_item_tree_from_tree(FileId(35), ds_t, ds_i)
    var ds_li = FileLineIndex(dec_st_src)
    var ds_d_base = _find_pos(dec_st_src, "@dec(b)")
    var ds_r_outer = compute_linked_editing_ranges(
        dec_st_src, ds_li, _find_pos(dec_st_src, "b: Int):"), ds_t, ds_it, ds_i
    )
    var ds_r_dec = compute_linked_editing_ranges(
        dec_st_src,
        ds_li,
        LspPosition(ds_d_base.line, ds_d_base.col + UInt32(5)),
        ds_t,
        ds_it,
        ds_i,
    )
    assert_true(Bool(ds_r_outer))
    assert_true(Bool(ds_r_dec), "cursor in @dec(b) on nested struct must link outer b")
    assert_equal(len(ds_r_outer.value().ranges), 3)
    assert_equal(len(ds_r_dec.value().ranges), 3)
    for ri in range(3):
        assert_equal(ds_r_dec.value().ranges[ri], ds_r_outer.value().ranges[ri])

    # Method decorator inside a nested struct inside a def must NOT leak to outer def.
    var dec_meth_src = (
        "def outer(b: Int):\n"
        "    struct Inner:\n"
        "        @dec(b)\n"
        "        def m(self):\n"
        "            pass\n"
        "    _ = b\n"
    )
    var dm_t = parse_source(dec_meth_src, PARSE_FULL)
    var dm_i = StringInterner()
    var dm_it = extract_item_tree_from_tree(FileId(36), dm_t, dm_i)
    var dm_li = FileLineIndex(dec_meth_src)
    var dm_d_base = _find_pos(dec_meth_src, "@dec(b)")
    var dm_r_outer = compute_linked_editing_ranges(
        dec_meth_src, dm_li, _find_pos(dec_meth_src, "b: Int):"), dm_t, dm_it, dm_i
    )
    var dm_r_dec = compute_linked_editing_ranges(
        dec_meth_src,
        dm_li,
        LspPosition(dm_d_base.line, dm_d_base.col + UInt32(5)),
        dm_t,
        dm_it,
        dm_i,
    )
    assert_true(Bool(dm_r_outer))
    assert_equal(len(dm_r_outer.value().ranges), 2)
    assert_false(
        Bool(dm_r_dec),
        "method decorator inside nested struct must stay isolated from outer def",
    )


def main() raises:
    var runner = TestRunner("mo_v4.lsp.ws_c")
    runner.run(
        "call_hierarchy_prepare_incoming_outgoing",
        test_call_hierarchy_prepare_incoming_outgoing,
    )
    runner.run(
        "type_hierarchy_structs_traits_enums_stdlib",
        test_type_hierarchy_structs_traits_enums_stdlib,
    )
    runner.run("code_lens_and_resolve", test_code_lens_and_resolve)
    runner.run(
        "document_links_imports_and_urls", test_document_links_imports_and_urls
    )
    runner.run(
        "formatter_discovery_and_subprocess_runner",
        test_formatter_discovery_and_subprocess_runner,
    )
    runner.run(
        "cst_fallback_formatting_and_utf8",
        test_cst_fallback_formatting_and_utf8,
    )
    runner.run("on_type_formatting", test_on_type_formatting)
    runner.run(
        "linked_editing_ranges_and_isolation",
        test_linked_editing_ranges_and_isolation,
    )
    runner.run(
        "utf8_paths_safe_normpath_in_links",
        test_utf8_paths_safe_normpath_in_links,
    )
    runner.run("wave1_ws_c_regressions", test_wave1_ws_c_regressions)
    runner.run("wave2_ws_c_regressions", test_wave2_ws_c_regressions)
    runner.run("wave4_ws_c_regressions", test_wave4_ws_c_regressions)
    runner.run("wave4_closure_ws_c", test_wave4_closure_ws_c)
    runner.run("wave6_closure_ws_c", test_wave6_closure_ws_c)
    runner.run(
        "cst_linked_editing_and_on_type_regressions",
        test_cst_linked_editing_and_on_type_regressions,
    )
    runner.finish()
