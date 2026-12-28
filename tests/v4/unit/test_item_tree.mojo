"""Unit tests for mo_v4.syntax.item_tree: extraction, DeclKey stability, visibility, and header hash invariance."""

from _harness import (
    TestRunner,
    assert_equal,
    assert_not_equal,
    assert_true,
)
from mo_v4.base import FileId, StringInterner
from mo_v4.syntax import (
    ItemKind,
    ItemTree,
    PARSE_FULL,
    PARSE_LAZY_DECL,
    PARSE_TOP_SKIP,
    Visibility,
    extract_item_tree_from_tree,
    parse_source,
)


def _find_item(
    tree: ItemTree,
    mut interner: StringInterner,
    name: String,
    parent_idx: Int = -1,
    disamb: UInt32 = 0,
) raises -> Int:
    var sym = interner.intern(name)
    for i in range(len(tree.items)):
        if (
            tree.items[i].name == sym
            and Int(tree.items[i].parent_idx) == parent_idx
            and tree.items[i].key.disambiguator == disamb
        ):
            return i
    raise Error("item not found: " + name)


def test_extraction_lazy_equals_full_and_visibility() raises:
    var src = (
        "import os\n"
        "comptime SIZE = 16\n"
        "struct Widget:\n"
        "    var count: Int\n"
        "    var _internal: Int\n"
        "    def __init__(out self):\n"
        "        var local_should_not_appear = 1\n"
        "        self.count = 0\n"
        "        self._internal = 0\n"
        "    def render(self) -> Int:\n"
        "        return self.count\n"
        "    def _helper(self):\n"
        "        pass\n"
        "enum State:\n"
        "    case idle\n"
        "    case running\n"
        "union Val:\n"
        "    case i(Int)\n"
        "    case s(String)\n"
        "__extension Widget:\n"
        "    def reset(mut self):\n"
        "        self.count = 0\n"
    )
    var fid = FileId(7)
    var i_lazy = StringInterner()
    var i_full = StringInterner()
    var it_lazy = extract_item_tree_from_tree(
        fid, parse_source(src, PARSE_LAZY_DECL), i_lazy
    )
    var it_full = extract_item_tree_from_tree(
        fid, parse_source(src, PARSE_FULL), i_full
    )
    assert_equal(
        len(it_lazy), len(it_full), "LAZY_DECL and FULL ItemTree counts"
    )
    assert_equal(
        it_lazy.tree_hash,
        it_full.tree_hash,
        "LAZY_DECL and FULL ItemTree hashes must match",
    )

    var w_idx = _find_item(it_lazy, i_lazy, "Widget")
    assert_equal(it_lazy.items[w_idx].kind, ItemKind.STRUCT)
    assert_equal(it_lazy.items[w_idx].visibility, Visibility.PUBLIC)

    var init_idx = _find_item(it_lazy, i_lazy, "__init__", w_idx)
    assert_equal(it_lazy.items[init_idx].visibility, Visibility.DUNDER)

    var helper_idx = _find_item(it_lazy, i_lazy, "_helper", w_idx)
    assert_equal(it_lazy.items[helper_idx].visibility, Visibility.PRIVATE)

    var st_idx = _find_item(it_lazy, i_lazy, "State")
    var idle_idx = _find_item(it_lazy, i_lazy, "idle", st_idx)
    assert_equal(it_lazy.items[idle_idx].kind, ItemKind.VARIANT)

    var val_idx = _find_item(it_lazy, i_lazy, "Val")
    var vi_idx = _find_item(it_lazy, i_lazy, "i", val_idx)
    assert_equal(it_lazy.items[vi_idx].kind, ItemKind.VARIANT)

    # TOP_SKIP extracts top-level items without recursing into bodies.
    var i_top = StringInterner()
    var it_top = extract_item_tree_from_tree(
        fid, parse_source(src, PARSE_TOP_SKIP), i_top
    )
    assert_equal(len(it_top.top_level_indices()), 6)
    assert_equal(len(it_top), 6, "TOP_SKIP must not descend into type bodies")


def test_overload_disambiguators_and_decl_keys() raises:
    var src = (
        "def add(a: Int, b: Int) -> Int:\n"
        "    return a + b\n"
        "def add(a: Float64, b: Float64) -> Float64:\n"
        "    return a + b\n"
    )
    var fid = FileId(3)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(
        fid, parse_source(src, PARSE_LAZY_DECL), interner
    )
    var a0 = _find_item(it, interner, "add", -1, 0)
    var a1 = _find_item(it, interner, "add", -1, 1)
    assert_not_equal(
        it.items[a0].key, it.items[a1].key, "overload DeclKeys differ"
    )
    assert_not_equal(
        it.items[a0].header_hash,
        it.items[a1].header_hash,
        "overload header hashes differ",
    )


def test_header_hash_invariance_and_sensitivity() raises:
    var base_src = (
        "@always_inline\n"
        "def compute(\n"
        "    x: Int,\n"
        "    y: Int,\n"
        ") -> Int:\n"
        "    var z = x + y\n"
        "    return z\n"
    )
    var body_edit_src = (
        "@always_inline\n"
        "def compute(\n"
        "    x: Int,\n"
        "    y: Int,\n"
        ") -> Int:\n"
        "    var tmp = x * 42\n"
        "    var z = tmp - y\n"
        "    return z + 1\n"
    )
    var comment_edit_src = (
        "@always_inline\n"
        "def compute(\n"
        "    # comment inside signature header\n"
        "    x: Int,   # trailing arg comment\n"
        "    y: Int,\n"
        ") -> Int:\n"
        "    # comment inside body\n"
        "    return x + y\n"
    )
    var body_error_src = (
        "@always_inline\n"
        "def compute(\n"
        "    x: Int,\n"
        "    y: Int,\n"
        ") -> Int:\n"
        '    var broken = "unterminated\n'
        "    foo.\n"
        "    bar(x\n"
    )
    var shifted_src = (
        "\n\n# inserted lines above\n"
        "def helper():\n"
        "    pass\n\n"
        "@always_inline\n"
        "def compute(\n"
        "    x: Int,\n"
        "    y: Int,\n"
        ") -> Int:\n"
        "    return x + y\n"
    )
    var sig_changed_src = (
        "@always_inline\n"
        "def compute(\n"
        "    x: Int,\n"
        "    y: Float64,\n"
        ") -> Int:\n"
        "    var z = x + Int(y)\n"
        "    return z\n"
    )
    var raises_changed_src = (
        "@always_inline\n"
        "def compute(\n"
        "    x: Int,\n"
        "    y: Int,\n"
        ") raises -> Int:\n"
        "    var z = x + y\n"
        "    return z\n"
    )

    var fid = FileId(11)
    var interner = StringInterner()
    var it_base = extract_item_tree_from_tree(
        fid, parse_source(base_src, PARSE_LAZY_DECL), interner
    )
    var it_body = extract_item_tree_from_tree(
        fid, parse_source(body_edit_src, PARSE_LAZY_DECL), interner
    )
    var it_cmt = extract_item_tree_from_tree(
        fid, parse_source(comment_edit_src, PARSE_LAZY_DECL), interner
    )
    var it_err = extract_item_tree_from_tree(
        fid, parse_source(body_error_src, PARSE_LAZY_DECL), interner
    )
    var it_shift = extract_item_tree_from_tree(
        fid, parse_source(shifted_src, PARSE_LAZY_DECL), interner
    )
    var it_sig = extract_item_tree_from_tree(
        fid, parse_source(sig_changed_src, PARSE_LAZY_DECL), interner
    )
    var it_raises = extract_item_tree_from_tree(
        fid, parse_source(raises_changed_src, PARSE_LAZY_DECL), interner
    )

    var b = _find_item(it_base, interner, "compute")
    var e_body = _find_item(it_body, interner, "compute")
    var e_cmt = _find_item(it_cmt, interner, "compute")
    var e_err = _find_item(it_err, interner, "compute")
    var e_shift = _find_item(it_shift, interner, "compute")
    var e_sig = _find_item(it_sig, interner, "compute")
    var e_raises = _find_item(it_raises, interner, "compute")

    var base_hash = it_base.items[b].header_hash
    var base_key = it_base.items[b].key.copy()
    var base_anchor = it_base.items[b].anchor_rel_offset

    # Invariance assertions
    assert_equal(it_body.items[e_body].header_hash, base_hash, "body edit hash")
    assert_equal(it_body.tree_hash, it_base.tree_hash, "body edit tree_hash")
    assert_equal(
        it_cmt.items[e_cmt].header_hash, base_hash, "comment edit hash"
    )
    assert_equal(it_err.items[e_err].header_hash, base_hash, "body error hash")
    assert_equal(it_shift.items[e_shift].header_hash, base_hash, "shifted hash")
    assert_equal(it_shift.items[e_shift].key, base_key, "shifted DeclKey")
    assert_equal(
        it_shift.items[e_shift].anchor_rel_offset,
        base_anchor,
        "shifted item-relative anchor",
    )

    # Sensitivity assertions
    assert_not_equal(
        it_sig.items[e_sig].header_hash,
        base_hash,
        "param type edit must change hash",
    )
    assert_not_equal(
        it_raises.items[e_raises].header_hash,
        base_hash,
        "raises effect edit must change hash",
    )


def test_backtick_quoted_decl_names_and_anchors() raises:
    var src = (
        "def `copy`() -> Int:\n"
        "    return 1\n"
        "enum E:\n"
        "    case `foo`(Int)\n"
        "def `unclosed():\n"
        "    pass\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)

    var copy_idx = _find_item(it, interner, "copy")
    assert_equal(it.items[copy_idx].kind, ItemKind.FUNC)
    # `def ` is 4 bytes and opening backtick is 1 byte, so anchor points to `c`.
    assert_equal(it.items[copy_idx].anchor_rel_offset, UInt32(5))

    var enum_idx = _find_item(it, interner, "E")
    var foo_idx = _find_item(it, interner, "foo", parent_idx=enum_idx)
    assert_equal(it.items[foo_idx].kind, ItemKind.VARIANT)
    # `    case ` is 9 bytes and opening backtick is 1 byte, so anchor points to `f`.
    assert_equal(it.items[foo_idx].anchor_rel_offset, UInt32(10))

    # Unclosed backtick token stays verbatim (no stripping).
    var unclosed_idx = _find_item(it, interner, "`unclosed():")
    assert_equal(it.items[unclosed_idx].kind, ItemKind.FUNC)
    assert_equal(it.items[unclosed_idx].anchor_rel_offset, UInt32(4))

    # Header hash still distinguishes backtick-quoted from unquoted CST tokens.
    var src_plain = "def copy_() -> Int:\n    return 1\n"
    var t_plain = parse_source(src_plain, PARSE_FULL)
    var i_plain = StringInterner()
    var it_plain = extract_item_tree_from_tree(
        FileId(UInt32(0)), t_plain, i_plain
    )
    assert_not_equal(
        it.items[copy_idx].header_hash,
        it_plain.items[_find_item(it_plain, i_plain, "copy_")].header_hash,
    )


def main() raises:
    var runner = TestRunner("test_item_tree")
    runner.run(
        "extraction_lazy_equals_full_and_visibility",
        test_extraction_lazy_equals_full_and_visibility,
    )
    runner.run(
        "overload_disambiguators_and_decl_keys",
        test_overload_disambiguators_and_decl_keys,
    )
    runner.run(
        "header_hash_invariance_and_sensitivity",
        test_header_hash_invariance_and_sensitivity,
    )
    runner.run(
        "backtick_quoted_decl_names_and_anchors",
        test_backtick_quoted_decl_names_and_anchors,
    )
    runner.finish()
