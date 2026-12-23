"""Unit tests for M11 Wave 4B: L9 `LspQueryApi` (`hover`, `goto_definition`, `references`, `completion`, `signature_help`, `diagnostics`) across `.mojo` source and `.mojoc` stdlib."""

from std.collections import List, Optional
from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_true,
    parse_filter_arg,
)
from mo_check.driver.checker import CheckerConfig
from mo_check.ir.line_index import FileLineIndex, LspPosition
from mo_check.ir.sync import CancelToken
from mo_check.query.lsp_api import LspQueryApi
from mo_check.query.types import (
    LspCompletionItem,
    LspCompletionKind,
)
from mo_check.vfs.fs import InMemoryFileSystem
from mo_check.vfs.store import VfsStore
from mo_check.workspace.db import WorkspaceDb


def _pos_of(src: String, needle: String, delta: Int = 0) raises -> LspPosition:
    var idx_opt = src.find(needle)
    assert_true(Bool(idx_opt), String("needle not found: ", needle))
    var byte_off = UInt32(idx_opt.or_else(0) + delta)
    var li = FileLineIndex(src)
    return li.utf16_pos(src, byte_off)


def _make_ws(
    root_dir: String, files: List[Tuple[String, String]]
) -> WorkspaceDb:
    var mem = InMemoryFileSystem(working_dir=root_dir, fallback_to_os=False)
    var paths = List[String](capacity=len(files))
    for i in range(len(files)):
        mem.write_text(files[i][0], files[i][1])
        paths.append(files[i][0].copy())
    var vfs = VfsStore.in_memory(mem^)
    var cfg = CheckerConfig()
    cfg.include_roots.append(root_dir.copy())
    cfg.disable_prebuilt_packages = False
    var db = WorkspaceDb(cfg^, vfs^)
    db.open_workspace_files(paths)
    return db^


def _has_completion(items: List[LspCompletionItem], label: String) -> Bool:
    for i in range(len(items)):
        if items[i].label == label:
            return True
    return False


def _count_completion(items: List[LspCompletionItem], label: String) -> Int:
    var n = 0
    for i in range(len(items)):
        if items[i].label == label:
            n += 1
    return n


def _find_completion(
    items: List[LspCompletionItem], label: String
) -> Optional[LspCompletionItem]:
    for i in range(len(items)):
        if items[i].label == label:
            return items[i].copy()
    return None


@inline(.never)
def test_lsp_hover_source_and_mojoc() raises:
    """Verify `hover` renders formatted signature, docstring, and instantiated
    `CValue`/`OriginId`/comptime `PValue` for both `.mojo` source and `.mojoc` stdlib.
    """
    var root = String("/mem_lsp_hover")
    var main_path = String("/mem_lsp_hover/main.mojo")
    var src = String(
        "comptime MAGIC_LIMIT = 42\n"
        "\n"
        "struct Vec2:\n"
        '    """A 2D integer vector."""\n'
        "    var x: Int\n"
        "    var y: Int\n"
        "\n"
        "    def __init__(out self, x: Int, y: Int):\n"
        "        self.x = x\n"
        "        self.y = y\n"
        "\n"
        "    def dot(self, other: Vec2) -> Int:\n"
        '        """Compute dot product."""\n'
        "        return self.x * other.x + self.y * other.y\n"
        "\n"
        "def weighted_sum(scale: Int, v: Vec2) -> Int:\n"
        '    """Scale and add vector components."""\n'
        "    var nums: List[Int] = [1, 2, 3]\n"
        "    nums.append(MAGIC_LIMIT)\n"
        "    var px = v.x\n"
        "    var d = v.dot(v)\n"
        "    return scale * px + d + len(nums)\n"
    )
    var files: List[Tuple[String, String]] = [(main_path.copy(), src.copy())]
    var db = _make_ws(root, files)

    # 1. Hover on `.mojo` function name -> signature + docstring
    var fn_pos = _pos_of(src, "weighted_sum(scale", 2)
    var fn_hov = LspQueryApi.hover(db, main_path, fn_pos)
    assert_true(Bool(fn_hov), "expected hover on weighted_sum")
    var fh = fn_hov.take()
    assert_true("def weighted_sum(" in fh.signature, fh.signature)
    assert_true("-> Int" in fh.signature, fh.signature)
    assert_true(Bool(fh.docstring), "expected docstring on weighted_sum")
    assert_true(
        "Scale and add vector components." in fh.docstring.or_else(String("")),
        "docstring text",
    )

    # 2. Hover on `.mojo` struct reference -> signature + docstring
    var struct_pos = _pos_of(src, "v: Vec2", 4)
    var struct_hov = LspQueryApi.hover(db, main_path, struct_pos)
    assert_true(Bool(struct_hov), "expected hover on Vec2")
    var sh = struct_hov.take()
    assert_true("struct Vec2" in sh.signature, sh.signature)
    assert_true(Bool(sh.docstring), "expected docstring on Vec2")
    assert_true(
        "2D integer vector" in sh.docstring.or_else(String("")),
        "struct docstring",
    )

    # 3. Hover on `.mojo` field access `v.x` -> field signature + instantiated type
    var field_pos = _pos_of(src, "v.x", 2)
    var field_hov = LspQueryApi.hover(db, main_path, field_pos)
    assert_true(Bool(field_hov), "expected hover on v.x")
    var flh = field_hov.take()
    assert_true("var x: Int" in flh.signature, flh.signature)

    # 4. Hover on `.mojo` method call `v.dot` -> method signature + docstring
    var method_pos = _pos_of(src, "v.dot(v)", 3)
    var method_hov = LspQueryApi.hover(db, main_path, method_pos)
    assert_true(Bool(method_hov), "expected hover on v.dot")
    var mh = method_hov.take()
    assert_true("def dot(" in mh.signature, mh.signature)
    assert_true(
        "Compute dot product." in mh.docstring.or_else(String("")),
        "method docstring",
    )

    # 5. Hover on `comptime MAGIC_LIMIT` usage -> comptime PValue `42`
    var cmp_pos = _pos_of(src, "append(MAGIC_LIMIT)", 8)
    var cmp_hov = LspQueryApi.hover(db, main_path, cmp_pos)
    assert_true(Bool(cmp_hov), "expected hover on MAGIC_LIMIT")
    var ch = cmp_hov.take()
    assert_true("MAGIC_LIMIT" in ch.signature, ch.signature)
    assert_true(
        "42" in ch.contents,
        String("expected comptime value 42 in hover: ", ch.contents),
    )

    # 6. Hover on parameter `scale` inside body
    var param_pos = _pos_of(src, "return scale *", 8)
    var param_hov = LspQueryApi.hover(db, main_path, param_pos)
    assert_true(Bool(param_hov), "expected hover on scale param")
    var ph = param_hov.take()
    assert_true("scale" in ph.signature, ph.signature)
    assert_true("Int" in ph.contents, ph.contents)

    # 7. Hover on `.mojoc` stdlib `List` -> formatted signature + docstring
    var list_pos = _pos_of(src, "List[Int]", 1)
    var list_hov = LspQueryApi.hover(db, main_path, list_pos)
    assert_true(Bool(list_hov), "expected hover on stdlib List")
    var lh = list_hov.take()
    assert_true("struct List" in lh.signature, lh.signature)
    assert_true(
        Bool(lh.docstring),
        "expected non-empty docstring extracted from std.mojoc for List",
    )

    # 8. Hover on `.mojoc` stdlib `Int` (Mojo 1.3.0 `comptime Int = Scalar[DType.int]`)
    var int_pos = _pos_of(src, "List[Int]", 6)
    var int_hov = LspQueryApi.hover(db, main_path, int_pos)
    assert_true(Bool(int_hov), "expected hover on stdlib Int")
    var ih = int_hov.take()
    assert_true(
        "comptime Int" in ih.signature or "struct Int" in ih.signature,
        ih.signature,
    )

    # 9. Hover on `.mojoc` stdlib method `nums.append`
    var app_pos = _pos_of(src, "nums.append(", 6)
    var app_hov = LspQueryApi.hover(db, main_path, app_pos)
    assert_true(Bool(app_hov), "expected hover on stdlib List.append")
    var ah = app_hov.take()
    assert_true("def append(" in ah.signature, ah.signature)


@inline(.never)
def test_lsp_goto_definition_source_and_mojoc() raises:
    """Verify `goto_definition` unwraps cross-file `.mojo` imports to exact
    `name_span` `LspLocation` AND produces `mojoc://...` virtual URI + stub for stdlib.
    """
    var root = String("/mem_lsp_gotodef")
    var a_path = String("/mem_lsp_gotodef/mod_a.mojo")
    var b_path = String("/mem_lsp_gotodef/mod_b.mojo")

    var a_src = String(
        "struct Pair:\n"
        "    var first: Int\n"
        "    var second: Int\n"
        "\n"
        "    def __init__(out self, first: Int, second: Int):\n"
        "        self.first = first\n"
        "        self.second = second\n"
        "\n"
        "def combine(lhs: Int, rhs: Int) -> Int:\n"
        "    return lhs + rhs\n"
    )
    var b_src = String(
        "from mod_a import Pair, combine\n"
        "\n"
        "def run() -> Int:\n"
        "    var p = Pair(1, 2)\n"
        "    var nums: List[Int] = [p.first]\n"
        "    nums.append(p.second)\n"
        "    return combine(p.first, len(nums))\n"
    )
    var files: List[Tuple[String, String]] = [
        (a_path.copy(), a_src.copy()),
        (b_path.copy(), b_src.copy()),
    ]
    var db = _make_ws(root, files)

    # 1. Cross-file goto_definition on call `combine(...)` -> exact `name_span` in `mod_a.mojo`
    var call_pos = _pos_of(b_src, "combine(p.first", 2)
    var def_call = LspQueryApi.goto_definition(db, b_path, call_pos)
    assert_true(Bool(def_call), "expected definition for combine")
    var dc = def_call.take()
    assert_false(dc.is_mojoc, "combine is a .mojo source decl")
    assert_true(Bool(dc.location), "expected exact LspLocation")
    var loc_c = dc.location.take()
    assert_equal(loc_c.file_path, a_path)
    var exp_combine_start = _pos_of(a_src, "combine(lhs", 0)
    var exp_combine_end = _pos_of(a_src, "combine(lhs", 7)
    assert_equal(loc_c.range.start, exp_combine_start)
    assert_equal(loc_c.range.end, exp_combine_end)

    # 2. Cross-file goto_definition on import symbol `from mod_a import Pair, combine`
    var imp_pos = _pos_of(b_src, "import Pair", 8)
    var def_imp = LspQueryApi.goto_definition(db, b_path, imp_pos)
    assert_true(Bool(def_imp), "expected definition for imported Pair")
    var di = def_imp.take()
    assert_false(di.is_mojoc)
    assert_true(Bool(di.location))
    var loc_p = di.location.take()
    assert_equal(loc_p.file_path, a_path)
    assert_equal(loc_p.range.start, _pos_of(a_src, "Pair:", 0))
    assert_equal(loc_p.range.end, _pos_of(a_src, "Pair:", 4))

    # 3. Virtual `.mojoc` goto_definition on stdlib `List`
    var list_pos = _pos_of(b_src, "List[Int]", 1)
    var def_list = LspQueryApi.goto_definition(db, b_path, list_pos)
    assert_true(Bool(def_list), "expected definition for stdlib List")
    var dl = def_list.take()
    assert_true(dl.is_mojoc, "List must resolve as mojoc_bytecode")
    assert_false(
        Bool(dl.location), "mojoc target has virtual_uri, not file location"
    )
    var vuri = dl.virtual_uri.or_else(String(""))
    assert_true(vuri.startswith("mojoc://"), vuri)
    assert_true(vuri.endswith("/List.mojo"), vuri)
    var stub = dl.synthesized_stub.or_else(String(""))
    assert_true("struct List" in stub, stub)

    # 4. Virtual `.mojoc` goto_definition on stdlib method `nums.append`
    var app_pos = _pos_of(b_src, "nums.append(", 6)
    var def_app = LspQueryApi.goto_definition(db, b_path, app_pos)
    assert_true(Bool(def_app), "expected definition for stdlib List.append")
    var da = def_app.take()
    assert_true(da.is_mojoc)
    var app_uri = da.virtual_uri.or_else(String(""))
    assert_true(app_uri.startswith("mojoc://"), app_uri)
    assert_true(app_uri.endswith("/append.mojo"), app_uri)
    var app_stub = da.synthesized_stub.or_else(String(""))
    assert_true("def append(" in app_stub, app_stub)


@inline(.never)
def test_lsp_references_source_and_mojoc() raises:
    """Verify `references` finds cross-file `.mojo` & `.mojoc` stdlib references
    with deterministic UTF-16 sort order and `include_decl` filtering."""
    var root = String("/mem_lsp_refs")
    var a_path = String("/mem_lsp_refs/a.mojo")
    var b_path = String("/mem_lsp_refs/b.mojo")
    var c_path = String("/mem_lsp_refs/c.mojo")

    var a_src = String(
        "def shared_fn(x: Int) -> Int:\n"
        "    var xs: List[Int] = [x]\n"
        "    return len(xs)\n"
    )
    var b_src = String(
        "from a import shared_fn\n"
        "\n"
        "def caller() -> Int:\n"
        "    var ys: List[Int] = [1, 2]\n"
        "    return shared_fn(len(ys)) + shared_fn(3)\n"
    )
    var c_src = String("def isolated(z: Int) -> Int:\n    return z + 1\n")

    var files: List[Tuple[String, String]] = [
        (a_path.copy(), a_src.copy()),
        (b_path.copy(), b_src.copy()),
        (c_path.copy(), c_src.copy()),
    ]
    var db = _make_ws(root, files)

    # 1. Cross-file references on `.mojo` `shared_fn` queried from call site in `b.mojo`
    var call_pos = _pos_of(b_src, "shared_fn(len", 2)
    var refs_inc = LspQueryApi.references(
        db, b_path, call_pos, include_decl=True
    )
    assert_true(
        len(refs_inc) >= 4,
        "expected def in a.mojo + import & 2 calls in b.mojo",
    )
    var saw_a = False
    var saw_b = False
    for i in range(len(refs_inc)):
        if refs_inc[i].file_path == a_path:
            saw_a = True
        if refs_inc[i].file_path == b_path:
            saw_b = True
        assert_not_equal(
            refs_inc[i].file_path, c_path, "unrelated c.mojo must not appear"
        )
        if i > 0:
            var prev = refs_inc[i - 1].copy()
            var cur = refs_inc[i].copy()
            assert_true(
                prev.file_path < cur.file_path
                or (
                    prev.file_path == cur.file_path
                    and (
                        prev.range.start.line < cur.range.start.line
                        or (
                            prev.range.start.line == cur.range.start.line
                            and prev.range.start.col <= cur.range.start.col
                        )
                    )
                ),
                "LspLocations must be deterministically sorted",
            )
    assert_true(saw_a and saw_b)

    var refs_exc = LspQueryApi.references(
        db, b_path, call_pos, include_decl=False
    )
    assert_true(
        len(refs_exc) < len(refs_inc),
        "include_decl=False must exclude definition",
    )

    # 2. Cross-file references on `.mojoc` stdlib `List` across `a.mojo` & `b.mojo`
    var list_pos = _pos_of(a_src, "List[Int]", 1)
    var list_refs = LspQueryApi.references(
        db, a_path, list_pos, include_decl=True
    )
    var saw_list_a = False
    var saw_list_b = False
    for i in range(len(list_refs)):
        if list_refs[i].file_path == a_path:
            saw_list_a = True
        if list_refs[i].file_path == b_path:
            saw_list_b = True
    assert_true(
        saw_list_a and saw_list_b,
        "expected stdlib List refs in both a.mojo and b.mojo",
    )


@inline(.never)
def test_lsp_completion_all_five_modes() raises:
    """Verify all 5 completion dispatch modes:
    (1) `foo.` on `.mojo` struct & `.mojoc` `List` (with visibility filtering),
    (2) `.` contextual enum cases,
    (3) `import` paths & exported symbols,
    (4) unused `kwarg=` inside unclosed call,
    (5) lexical scope + `prelude_scope` with shadowing dedup."""
    var root = String("/mem_lsp_comp")
    var pkg_init = String("/mem_lsp_comp/pkg_a/__init__.mojo")
    var pkg_mod = String("/mem_lsp_comp/pkg_a/shapes.mojo")
    var main_path = String("/mem_lsp_comp/main.mojo")

    var pkg_init_src = String(
        "struct Widget:\n"
        "    comptime VERSION = 1\n"
        "    var width: Int\n"
        "    var _secret: Int\n"
        "\n"
        "    def __init__(out self, width: Int):\n"
        "        self.width = width\n"
        "        self._secret = 0\n"
        "\n"
        "    def area(self) -> Int:\n"
        "        return self.width * self.width\n"
        "\n"
        "    def _internal_op(self) -> Int:\n"
        "        return self._secret\n"
        "\n"
        "def make_widget(w: Int) -> Widget:\n"
        "    return Widget(w)\n"
    )
    var pkg_mod_src = String(
        "enum Color:\n    case red\n    case green\n    case blue\n"
    )
    var main_src = String(
        "from pkg_a import \nfrom pkg_a import Widget\nfrom pkg_a.shapes import"
        " Color\n\ncomptime SHADOWED = 100\ndef module_helper() -> Int:\n   "
        " return 1\n\ndef configure(first: Int, scale: Int = 1, *, flag: Bool ="
        " False) -> Int:\n    return first * scale\n\ndef driver(w: Widget) ->"
        " Int:\n    var nums: List[Int] = [1, 2]\n    var a = w.\n    var b ="
        " nums.\n    var c: Color = .\n    var d = configure(1, \n\ndef"
        " lexical_driver(w: Widget) -> Int:\n    var nums: List[Int] = [1, 2]\n"
        "    var SHADOWED = 7\n    var e = SHADOWED\n    return e\n"
    )
    var files: List[Tuple[String, String]] = [
        (pkg_init.copy(), pkg_init_src^),
        (pkg_mod.copy(), pkg_mod_src^),
        (main_path.copy(), main_src.copy()),
    ]
    var db = _make_ws(root, files)

    # Mode 1a: `w.<cursor>` on `.mojo` struct (cross-package -> public members, private hidden!)
    var pos_w_dot = _pos_of(main_src, "var a = w.\n", 10)
    var w_items = LspQueryApi.completion(db, main_path, pos_w_dot)
    assert_true(_has_completion(w_items, "width"), "expected field width")
    assert_true(_has_completion(w_items, "area"), "expected method area")
    assert_true(
        _has_completion(w_items, "VERSION"), "expected comptime VERSION"
    )
    assert_false(
        _has_completion(w_items, "_secret"),
        "private _secret must be filtered out cross-package",
    )
    assert_false(
        _has_completion(w_items, "_internal_op"),
        "private _internal_op must be filtered out cross-package",
    )

    # Mode 1b: `nums.<cursor>` on `.mojoc` stdlib `List[Int]`
    var pos_list_dot = _pos_of(main_src, "var b = nums.\n", 13)
    var list_items = LspQueryApi.completion(db, main_path, pos_list_dot)
    assert_true(
        _has_completion(list_items, "append"),
        "expected stdlib List.append member completion",
    )
    assert_true(
        _has_completion(list_items, "pop"),
        "expected stdlib List.pop member completion",
    )

    # Mode 2: `var c: Color = .<cursor>` -> enum cases
    var pos_enum_dot = _pos_of(main_src, "var c: Color = .\n", 16)
    var enum_items = LspQueryApi.completion(db, main_path, pos_enum_dot)
    assert_true(_has_completion(enum_items, "red"), "expected Color.red")
    assert_true(_has_completion(enum_items, "green"), "expected Color.green")
    assert_true(_has_completion(enum_items, "blue"), "expected Color.blue")
    var red_item = _find_completion(enum_items, "red")
    assert_true(Bool(red_item))
    assert_equal(red_item.take().kind, LspCompletionKind.enum_member)

    # Mode 3: `from pkg_a import <cursor>` -> exported symbols & submodules
    var pos_imp = _pos_of(main_src, "from pkg_a import \n", 18)
    var imp_items = LspQueryApi.completion(db, main_path, pos_imp)
    assert_true(_has_completion(imp_items, "Widget"), "expected pkg_a.Widget")
    assert_true(
        _has_completion(imp_items, "make_widget"), "expected pkg_a.make_widget"
    )
    assert_true(_has_completion(imp_items, "shapes"), "expected pkg_a.shapes")

    # Mode 4: inside unclosed call `configure(1, <cursor>` -> unused `scale=`, `flag=`, NOT `first=`!
    var pos_call_arg = _pos_of(main_src, "configure(1, \n", 13)
    var kw_items = LspQueryApi.completion(db, main_path, pos_call_arg)
    assert_true(_has_completion(kw_items, "scale="), "expected unused scale=")
    assert_true(_has_completion(kw_items, "flag="), "expected unused flag=")
    assert_false(
        _has_completion(kw_items, "first="),
        "already-passed positional `first` must not be suggested as kwarg",
    )

    # Mode 5: lexical scope walk -> local + params + module + prelude (shadowing deduped!)
    var pos_lex = _pos_of(main_src, "    return e\n", 11)
    var lex_items = LspQueryApi.completion(db, main_path, pos_lex)
    assert_true(_has_completion(lex_items, "nums"), "expected local nums")
    assert_true(_has_completion(lex_items, "w"), "expected fn param w")
    assert_true(
        _has_completion(lex_items, "module_helper"),
        "expected module_helper",
    )
    assert_true(
        _has_completion(lex_items, "List"), "expected prelude stdlib List"
    )
    assert_true(
        _has_completion(lex_items, "Int"), "expected prelude stdlib Int"
    )
    assert_equal(
        _count_completion(lex_items, "SHADOWED"),
        1,
        "shadowed name SHADOWED must be deduplicated (innermost wins)",
    )
    var sh_item = _find_completion(lex_items, "SHADOWED")
    assert_true(Bool(sh_item))
    assert_equal(
        sh_item.take().kind,
        LspCompletionKind.variable,
        "innermost local `var SHADOWED` shadows module `comptime SHADOWED`",
    )


@inline(.never)
def test_lsp_signature_help_closed_unclosed_kwarg_and_overloads() raises:
    """Verify `signature_help` on closed & unclosed calls, named kwargs,
    overloaded `.mojo` functions, and `.mojoc` stdlib methods."""
    var root = String("/mem_lsp_sighelp")
    var main_path = String("/mem_lsp_sighelp/main.mojo")
    var src = String(
        "def compute(alpha: Int, beta: Int = 2, *, flag: Bool = False) ->"
        ' Int:\n    """Compute scaled value."""\n    return alpha + beta\n\ndef'
        " over(x: Int) -> Int:\n    return x\n\ndef over(x: Int, y: String) ->"
        " Int:\n    return x\n\ndef caller() -> Int:\n    var r1 = compute(10,"
        " 20)\n    var r2 = compute(10, flag=True)\n    var r3 = over(1,"
        ' "hi")\n    var nums: List[Int] = [1, 2]\n    nums.insert(0, 99)\n   '
        " var r4 = compute(10, \n    return r1 + r2 + r3 + len(nums)\n"
    )
    var files: List[Tuple[String, String]] = [(main_path.copy(), src.copy())]
    var db = _make_ws(root, files)

    # 1. Closed call arg 0 & arg 1
    var pos_arg0 = _pos_of(src, "compute(10, 20)", 9)
    var sh0 = LspQueryApi.signature_help(db, main_path, pos_arg0)
    assert_true(Bool(sh0), "expected signature help at arg 0")
    var s0 = sh0.take()
    assert_equal(len(s0.signatures), 1)
    assert_equal(s0.active_signature, 0)
    assert_equal(s0.active_parameter, 0)
    assert_equal(len(s0.signatures[0].parameters), 3)
    assert_true("alpha" in s0.signatures[0].parameters[0].label)

    var pos_arg1 = _pos_of(src, "compute(10, 20)", 13)
    var sh1 = LspQueryApi.signature_help(db, main_path, pos_arg1)
    assert_true(Bool(sh1), "expected signature help at arg 1")
    assert_equal(sh1.take().active_parameter, 1)

    # 2. Named kwarg `flag=True` -> highlights param index 2 (`flag`), NOT 1!
    var pos_kw = _pos_of(src, "flag=True)", 6)
    var sh_kw = LspQueryApi.signature_help(db, main_path, pos_kw)
    assert_true(Bool(sh_kw), "expected signature help on named kwarg")
    var skw = sh_kw.take()
    assert_equal(
        skw.active_parameter, 2, "named kwarg `flag=` must highlight param 2"
    )
    assert_true("flag" in skw.signatures[0].parameters[2].label)

    # 3. Unclosed call `compute(10, <cursor>` -> still highlights param index 1!
    var pos_unclosed = _pos_of(src, "var r4 = compute(10, \n", 21)
    var sh_unc = LspQueryApi.signature_help(db, main_path, pos_unclosed)
    assert_true(Bool(sh_unc), "expected signature help on unclosed call")
    assert_equal(sh_unc.take().active_parameter, 1)

    # 4. Overloaded `.mojo` function `over(1, "hi")` -> returns both overloads
    var pos_ov = _pos_of(src, 'over(1, "hi")', 9)
    var sh_ov = LspQueryApi.signature_help(db, main_path, pos_ov)
    assert_true(Bool(sh_ov), "expected signature help on overloaded fn")
    var sov = sh_ov.take()
    assert_equal(len(sov.signatures), 2, "expected both overloads of `over`")
    assert_equal(sov.active_parameter, 1)

    # 5. `.mojoc` stdlib method `nums.insert(0, 99)` -> skips `self`, highlights param 1
    var pos_ins = _pos_of(src, "nums.insert(0, 99)", 16)
    var sh_ins = LspQueryApi.signature_help(db, main_path, pos_ins)
    assert_true(Bool(sh_ins), "expected signature help on stdlib List.insert")
    var sins = sh_ins.take()
    assert_true(len(sins.signatures) >= 1)
    assert_equal(sins.active_parameter, 1)
    assert_true("def insert(" in sins.signatures[0].label)


@inline(.never)
def test_lsp_diagnostics_utf16_cascade_digest_and_cancel() raises:
    """Verify UTF-16 surrogate-pair ranges, AST-cascade suppression, stable
    `diag_digest`, and clean `CancelToken` cancellation across all 6 API methods.
    """
    var root = String("/mem_lsp_diag")
    var main_path = String("/mem_lsp_diag/main.mojo")

    # Line 1 contains a 4-byte emoji `😀` (UTF-8 = 4 bytes, UTF-16 = 2 code units!)
    var err_src = String(
        "def bad() -> Int:\n"
        '    var s = "😀"; var x: Int = "oops"\n'
        "    return 0\n"
    )
    var files: List[Tuple[String, String]] = [
        (main_path.copy(), err_src.copy())
    ]
    var db = _make_ws(root, files)

    var res1 = LspQueryApi.diagnostics(db, main_path)
    assert_false(res1.cancelled)
    assert_true(len(res1.diagnostics) >= 1, "expected type mismatch error")
    var d0 = res1.diagnostics[0].copy()
    assert_equal(d0.range.start.line, UInt32(1))
    # Verify UTF-16 column accounts for 4-byte emoji as 2 UTF-16 code units:
    # `    var s = "` (13) + `😀` (2 UTF-16) + `"; var x: Int = ` (16) = 31 (vs 33 bytes!)
    var li = FileLineIndex(err_src)
    var oops_byte = UInt32(err_src.find('"oops"').or_else(0))
    var expected_utf16_col = li.utf16_pos(err_src, oops_byte).col
    assert_equal(expected_utf16_col, UInt32(31))
    assert_true(
        d0.range.start.col <= expected_utf16_col
        and d0.range.end.col >= expected_utf16_col,
        String(
            "expected UTF-16 range covering col 31, got ",
            d0.range.start.col,
            "..",
            d0.range.end.col,
        ),
    )

    # Identical re-query yields bit-identical `diag_digest`
    var res2 = LspQueryApi.diagnostics(db, main_path)
    assert_equal(res1.diag_digest, res2.diag_digest, "stable diag_digest")

    # Fixing the error changes `diag_digest` and clears errors
    var clean_src = String(
        'def bad() -> Int:\n    var s = "😀"; var x: Int = 1\n    _ = s\n   '
        " return x\n"
    )
    _ = db.set_file_overlay(main_path, clean_src)
    var res_clean = LspQueryApi.diagnostics(db, main_path)
    assert_equal(len(res_clean.diagnostics), 0, "clean file has 0 diagnostics")
    assert_not_equal(
        res_clean.diag_digest, res1.diag_digest, "digest changes on fix"
    )

    # AST-cascade suppression: syntax error in one stmt suppresses secondary cascade
    var cascade_src = String(
        "def broken(x: Int) -> Int:\n    var a = (\n    return x\n"
    )
    _ = db.set_file_overlay(main_path, cascade_src)
    var res_casc = LspQueryApi.diagnostics(db, main_path)
    assert_true(len(res_casc.diagnostics) >= 1, "expected syntax error")
    for i in range(len(res_casc.diagnostics)):
        assert_not_equal(
            res_casc.diagnostics[i].code,
            "undeclared-identifier",
            "secondary cascade must be suppressed",
        )

    # CancelToken cancellation across ALL 6 LspQueryApi methods
    var tok = CancelToken.new()
    tok.cancel()
    var pos0 = LspPosition(0, 0)
    assert_false(Bool(LspQueryApi.hover(db, main_path, pos0, cancel=tok)))
    assert_false(
        Bool(LspQueryApi.goto_definition(db, main_path, pos0, cancel=tok))
    )
    assert_equal(
        len(LspQueryApi.references(db, main_path, pos0, cancel=tok)), 0
    )
    assert_equal(
        len(LspQueryApi.completion(db, main_path, pos0, cancel=tok)), 0
    )
    assert_false(
        Bool(LspQueryApi.signature_help(db, main_path, pos0, cancel=tok))
    )
    var diag_cancel = LspQueryApi.diagnostics(db, main_path, cancel=tok)
    assert_true(diag_cancel.cancelled)
    assert_equal(len(diag_cancel.diagnostics), 0)


def run_suite(test_filter: String = "") raises:
    var runner = TestRunner("test_m11_lsp_query_api", test_filter)
    runner.run(
        "test_lsp_hover_source_and_mojoc", test_lsp_hover_source_and_mojoc
    )
    runner.run(
        "test_lsp_goto_definition_source_and_mojoc",
        test_lsp_goto_definition_source_and_mojoc,
    )
    runner.run(
        "test_lsp_references_source_and_mojoc",
        test_lsp_references_source_and_mojoc,
    )
    runner.run(
        "test_lsp_completion_all_five_modes", test_lsp_completion_all_five_modes
    )
    runner.run(
        "test_lsp_signature_help_closed_unclosed_kwarg_and_overloads",
        test_lsp_signature_help_closed_unclosed_kwarg_and_overloads,
    )
    runner.run(
        "test_lsp_diagnostics_utf16_cascade_digest_and_cancel",
        test_lsp_diagnostics_utf16_cascade_digest_and_cancel,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
