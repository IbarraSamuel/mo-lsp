"""Lightweight unit tests for Workstream D LSP 3.17 features.

Intentionally does NOT import `mo_v4.lsp.server` so compilation stays fast.
"""

from std.collections import List, Optional
from std.memory import Pointer
from std.os import makedirs, remove, rmdir
from std.os.path import join
from std.time import perf_counter_ns

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import (
    CancelToken,
    FileId,
    FileLineIndex,
    LspPosition,
    LspRange,
    Severity,
    StringInterner,
)
from mo_v4.lsp.completion import (
    AutoImportCandidate,
    CompletionCache,
    CompletionHooks,
    _auto_import_bucket_key,
    build_auto_import_edit,
    compute_completions,
    compute_completions_with_ctx,
    resolve_completion_item,
)
from mo_v4.lsp.json import (
    JsonDocument,
    JsonError,
    Mode,
    Result,
    json_get_array,
    json_get_str,
    parse_lsp_json_strict,
)


def _unwrap_ok_strict[
    origin: ImmOrigin
](
    var res: Result[JsonDocument[Mode.strict, origin], JsonError],
    msg: String = "",
) raises -> JsonDocument[Mode.strict, origin]:
    if res.is_ok():
        return res^.unsafe_take_value()
    var err = res^.unsafe_take_error()
    raise Error(String(msg, ": ", String(err)) if msg.byte_length() > 0 else String(err))
from mo_v4.lsp.protocol import (
    CODE_ACTION_FIX_ALL,
    CODE_ACTION_ORGANIZE_IMPORTS,
    CODE_ACTION_QUICKFIX,
    CODE_ACTION_REFACTOR_EXTRACT,
    CODE_ACTION_REFACTOR_REWRITE,
    LSP_DIAG_TAG_DEPRECATED,
    LSP_DIAG_TAG_UNNECESSARY,
    LSP_INSERT_TEXT_SNIPPET,
    LspCompletionItem,
    LspCompletionKind,
    LspDiagnostic,
    LspInlayHint,
    LspTextEdit,
    encode_signature_help,
)
from mo_v4.lsp.semantic_features import (
    classify_diag_tags,
    collect_unused_symbol_diagnostics,
    compute_code_actions,
    compute_inlay_hints,
    compute_signature_help,
    resolve_inlay_hint,
)
from mo_v4.lsp.syntax_features import extract_cst_decorator_meta
from mo_v4.lsp.workspace_config import (
    discover_std_mojoc_path,
    load_or_build_base_image_at_path,
)
from mo_v4.mojoc_base import FrozenBaseImage, default_cache_dir
from mo_v4.resolve import ResolverContext
from mo_v4.syntax import PARSE_FULL, extract_item_tree_from_tree, parse_source
from mo_v4.vfs import InMemoryFileSystem, VfsStore


def _find_item(
    items: List[LspCompletionItem], label: String
) -> Optional[LspCompletionItem]:
    for i in range(len(items)):
        if items[i].label == label:
            return Optional(items[i].copy())
    return None


def _item_index(items: List[LspCompletionItem], label: String) -> Int:
    for i in range(len(items)):
        if items[i].label == label:
            return i
    return -1


def _has_label(items: List[LspCompletionItem], label: String) -> Bool:
    return _item_index(items, label) >= 0


def _apply_edits(
    src: String, li: FileLineIndex, edits: List[LspTextEdit]
) -> String:
    # Apply non-overlapping edits from end of document to start (byte offsets).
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
        var n = out.byte_length()
        if s < 0:
            s = 0
        if e > n:
            e = n
        if e < s:
            e = s
        var next_out = String(out[byte=0:s], idxs[i][2], out[byte=e:n])
        out = next_out^
    return out^


def _write_disk_file(path: String, content: String) raises:
    with open(path, "w") as f:
        f.write(content)


def _pos_after(
    src: String, li: FileLineIndex, needle: String
) raises -> LspPosition:
    var idx = src.find(needle)
    assert_true(Bool(idx), String("needle not found: ", needle))
    return li.utf16_pos(src, UInt32(idx.value() + needle.byte_length()))


def _pos_at(
    src: String, li: FileLineIndex, needle: String
) raises -> LspPosition:
    var idx = src.find(needle)
    assert_true(Bool(idx), String("needle not found: ", needle))
    return li.utf16_pos(src, UInt32(idx.value()))


def _utf16_len(s: String) -> Int:
    var bs = s.as_bytes()
    var i = 0
    var units = 0
    while i < len(bs):
        var b = bs[i]
        if b < UInt8(0x80):
            units += 1
            i += 1
        elif b < UInt8(0xE0):
            units += 1
            i += 2
        elif b < UInt8(0xF0):
            units += 1
            i += 3
        else:
            units += 2
            i += 4
    return units


def _utf16_slice(s: String, u16_start: Int, u16_end: Int) -> String:
    var bs = s.as_bytes()
    var i = 0
    var units = 0
    var b0 = 0
    var b1 = len(bs)
    var got0 = False
    while i < len(bs):
        if not got0 and units == u16_start:
            b0 = i
            got0 = True
        if units == u16_end:
            b1 = i
            break
        var b = bs[i]
        var step: Int
        var ustep: Int
        if b < UInt8(0x80):
            step = 1
            ustep = 1
        elif b < UInt8(0xE0):
            step = 2
            ustep = 1
        elif b < UInt8(0xF0):
            step = 3
            ustep = 1
        else:
            step = 4
            ustep = 2
        i += step
        units += ustep
    return String(s[byte=b0:b1])


def test_p8_workspace_module_alias_and_dotted_completion() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file(
        "/ws/mod_a.mojo",
        (
            "def mod_alpha_fn() -> Int:\n    return 1\nstruct ModAlphaType:\n  "
            "  var x: Int\n"
        ),
    )
    mem.write_file("/ws/pkg/__init__.mojo", "")
    mem.write_file(
        "/ws/pkg/sub_a.mojo",
        "def pkg_sub_fn() -> Int:\n    return 2\n",
    )
    var direct_src = String("import mod_a\ndef f():\n    _ = mod_a.\n")
    var alias_src = String("import mod_a as ma\ndef f():\n    _ = ma.\n")
    var dotted_src = String("import pkg.sub_a\ndef f():\n    _ = pkg.sub_a.\n")
    mem.write_file("/ws/p8_direct.mojo", direct_src)
    mem.write_file("/ws/p8_alias.mojo", alias_src)
    mem.write_file("/ws/p8_dotted.mojo", dotted_src)

    var roots = List[String]()
    roots.append("/ws")
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var hooks = CompletionHooks()
    hooks.include_roots = roots.copy()
    var cache = CompletionCache()

    # Direct `import mod_a; mod_a.`
    var li1 = FileLineIndex(direct_src)
    var t1 = parse_source(direct_src, PARSE_FULL)
    var i1 = StringInterner()
    var it1 = extract_item_tree_from_tree(FileId(UInt32(10)), t1, i1)
    var c1 = compute_completions_with_ctx(
        "/ws/p8_direct.mojo",
        direct_src,
        li1,
        _pos_after(direct_src, li1, "mod_a."),
        t1,
        it1,
        i1,
        cache,
        rctx,
        module_name="p8_direct",
        hooks=hooks,
    )
    assert_true(_has_label(c1.items, "mod_alpha_fn"), "missing mod_alpha_fn")
    assert_true(_has_label(c1.items, "ModAlphaType"), "missing ModAlphaType")

    # Alias `import mod_a as ma; ma.`
    var li2 = FileLineIndex(alias_src)
    var t2 = parse_source(alias_src, PARSE_FULL)
    var i2 = StringInterner()
    var it2 = extract_item_tree_from_tree(FileId(UInt32(11)), t2, i2)
    var c2 = compute_completions_with_ctx(
        "/ws/p8_alias.mojo",
        alias_src,
        li2,
        _pos_after(alias_src, li2, "ma."),
        t2,
        it2,
        i2,
        cache,
        rctx,
        module_name="p8_alias",
        hooks=hooks,
    )
    assert_true(
        _has_label(c2.items, "mod_alpha_fn"), "alias missing mod_alpha_fn"
    )
    assert_true(
        _has_label(c2.items, "ModAlphaType"), "alias missing ModAlphaType"
    )

    # Dotted `import pkg.sub_a; pkg.sub_a.`
    var li3 = FileLineIndex(dotted_src)
    var t3 = parse_source(dotted_src, PARSE_FULL)
    var i3 = StringInterner()
    var it3 = extract_item_tree_from_tree(FileId(UInt32(12)), t3, i3)
    var c3 = compute_completions_with_ctx(
        "/ws/p8_dotted.mojo",
        dotted_src,
        li3,
        _pos_after(dotted_src, li3, "pkg.sub_a."),
        t3,
        it3,
        i3,
        cache,
        rctx,
        module_name="p8_dotted",
        hooks=hooks,
    )
    assert_true(_has_label(c3.items, "pkg_sub_fn"), "dotted missing pkg_sub_fn")


def test_completion_snippets_and_open_paren_skip() raises:
    var src = String(
        "def take_pair(first: Int, second: String) -> Int:\n"
        "    return first\n"
        "def use_snip():\n"
        "    _ = take_pa\n"
        '    _ = take_pa(1, "x")\n'
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var cache = CompletionCache()

    var hooks_snip = CompletionHooks(
        snippet_support=True,
        commit_chars_support=True,
        label_details_support=True,
    )
    var c_no_paren = compute_completions(
        "/ws/snip.mojo",
        src,
        li,
        _pos_after(src, li, "_ = take_pa"),
        tree,
        itree,
        interner,
        cache,
        hooks=hooks_snip,
    )
    var tp_no = _find_item(c_no_paren.items, "take_pair")
    assert_true(Bool(tp_no))
    assert_equal(tp_no.value().insert_text_format, LSP_INSERT_TEXT_SNIPPET)
    assert_true("${1:first}" in tp_no.value().insert_text)
    assert_true("${2:second}" in tp_no.value().insert_text)
    assert_true("$0" in tp_no.value().insert_text)
    assert_true(len(tp_no.value().commit_characters) >= 1)

    # Cursor before existing `(` must NOT expand parens or snippet format.
    var p2_off = src.find("_ = take_pa(").value() + 11
    var c_with_paren = compute_completions(
        "/ws/snip.mojo",
        src,
        li,
        li.utf16_pos(src, UInt32(p2_off)),
        tree,
        itree,
        interner,
        cache,
        hooks=hooks_snip,
    )
    var tp_yes = _find_item(c_with_paren.items, "take_pair")
    assert_true(Bool(tp_yes))
    assert_true(tp_yes.value().insert_text_format != LSP_INSERT_TEXT_SNIPPET)
    assert_false("(" in tp_yes.value().insert_text)

    # All 6 keyword block snippets when snippet_support=True vs none when False.
    var kws: List[StaticString] = [
        "def",
        "struct",
        "trait",
        "match",
        "for",
        "if",
    ]
    var hooks_plain = CompletionHooks(snippet_support=False)
    for ki in range(len(kws)):
        var kw = String(kws[ki])
        var kli = FileLineIndex(kw)
        var kt = parse_source(kw, PARSE_FULL)
        var kint = StringInterner()
        var kit = extract_item_tree_from_tree(FileId(UInt32(ki)), kt, kint)
        var kpos = LspPosition(UInt32(0), UInt32(kw.byte_length()))
        var rs = compute_completions(
            "/ws/kw.mojo", kw, kli, kpos, kt, kit, kint, cache, hooks=hooks_snip
        )
        var kw_it = _find_item(rs.items, kw)
        assert_true(Bool(kw_it), String("missing kw snippet: ", kw))
        assert_equal(kw_it.value().insert_text_format, LSP_INSERT_TEXT_SNIPPET)
        var rp = compute_completions(
            "/ws/kw.mojo",
            kw,
            kli,
            kpos,
            kt,
            kit,
            kint,
            cache,
            hooks=hooks_plain,
        )
        for ri in range(len(rp.items)):
            assert_true(
                rp.items[ri].insert_text_format != LSP_INSERT_TEXT_SNIPPET,
                "snippetSupport=False leaked snippet item",
            )


def test_completion_postfix_all_six() raises:
    var src = String(
        "def use_pf(val: Int, flag: Bool, msg: String):\n"
        "    val.var\n"
        "    val.print\n"
        "    val.return\n"
        "    flag.not\n"
        "    flag.if\n"
        "    msg.len\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var cache = CompletionCache()
    var hooks = CompletionHooks(
        snippet_support=True, postfix=True, label_details_support=True
    )

    var needles: List[StaticString] = [
        "val.var",
        "val.print",
        "val.return",
        "flag.not",
        "flag.if",
        "msg.len",
    ]
    var suffixes: List[StaticString] = [
        "var",
        "print",
        "return",
        "not",
        "if",
        "len",
    ]
    var expects: List[StaticString] = [
        "var ${1:x} = val",
        "print(val)",
        "return val",
        "not flag",
        "if flag:",
        "len(msg)",
    ]
    for i in range(len(needles)):
        var needle = String(needles[i])
        var suf = String(suffixes[i])
        var exp = String(expects[i])
        var pos = _pos_after(src, li, needle)
        var res = compute_completions(
            "/ws/pf.mojo",
            src,
            li,
            pos,
            tree,
            itree,
            interner,
            cache,
            hooks=hooks,
        )
        var it_opt = _find_item(res.items, suf)
        assert_true(Bool(it_opt), String("missing postfix: ", needle))
        var it = it_opt.value().copy()
        assert_equal(len(it.additional_text_edits), 1)
        assert_true(
            exp in it.insert_text,
            String("unexpected insert_text: ", it.insert_text),
        )
        var after_del = _apply_edits(src, li, it.additional_text_edits)
        var after_lines = after_del.splitlines()
        var target_ln = Int(pos.line)
        assert_true(target_ln < len(after_lines))
        var line_after = String(after_lines[target_ln])
        assert_false(
            String(needle[byte = 0 : needle.byte_length() - suf.byte_length()])
            in line_after,
            String("receiver+dot not deleted on line: ", line_after),
        )


def test_completion_auto_import_bounded_and_merge() raises:
    var src = String("def use_auto():\n    _ = U\n    _ = Un\n    _ = Uni\n")
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var cache = CompletionCache()
    var ws_cands = List[AutoImportCandidate]()
    ws_cands.append(AutoImportCandidate("UniqueAutoImportHelper", "auto_src"))
    ws_cands.append(AutoImportCandidate("UniqueSecond", "auto_src"))
    ws_cands.append(AutoImportCandidate("UniqueThird", "other_src"))
    var hooks = CompletionHooks(
        auto_import=True,
        max_auto_import_items=2,
        ws_auto_import_candidates=ws_cands,
    )

    # Prefix length 1 suppressed.
    var r1 = compute_completions(
        "/ws/auto.mojo",
        src,
        li,
        _pos_after(src, li, "_ = U"),
        tree,
        itree,
        interner,
        cache,
        hooks=hooks,
    )
    assert_false(_has_label(r1.items, "UniqueAutoImportHelper"))

    # Exact boundary length 2 emitted and bounded to max_auto_import_items=2.
    var r2 = compute_completions(
        "/ws/auto.mojo",
        src,
        li,
        _pos_after(src, li, "_ = Un"),
        tree,
        itree,
        interner,
        cache,
        hooks=hooks,
    )
    var ai2 = _find_item(r2.items, "UniqueAutoImportHelper")
    assert_true(Bool(ai2))
    assert_true("from auto_src" in ai2.value().label_description)
    assert_equal(len(ai2.value().additional_text_edits), 1)
    assert_false(
        _has_label(r2.items, "UniqueThird"),
        "max_auto_import_items bound violated",
    )

    # Merge cleanly into existing `from auto_src import auto_existing`.
    var merge_src = String(
        "from auto_src import auto_existing\n"
        "def use_merge():\n"
        "    _ = auto_existing()\n"
        "    _ = Uni\n"
    )
    var mli = FileLineIndex(merge_src)
    var mt = parse_source(merge_src, PARSE_FULL)
    var mint = StringInterner()
    var mit = extract_item_tree_from_tree(FileId(UInt32(1)), mt, mint)
    var rm = compute_completions(
        "/ws/auto_merge.mojo",
        merge_src,
        mli,
        _pos_after(merge_src, mli, "_ = Uni"),
        mt,
        mit,
        mint,
        cache,
        hooks=hooks,
    )
    var aim = _find_item(rm.items, "UniqueAutoImportHelper")
    assert_true(Bool(aim))
    var merged = _apply_edits(merge_src, mli, aim.value().additional_text_edits)
    assert_true(
        "from auto_src import auto_existing, UniqueAutoImportHelper" in merged,
        String("merge failed: ", merged),
    )

    # build_auto_import_edit is a no-op when symbol is already imported.
    var noop_ed = build_auto_import_edit(
        merge_src, mli, "auto_src", "auto_existing"
    )
    assert_equal(noop_ed.new_text, String(""))


def test_completion_fuzzy_ranking_and_toggle() raises:
    var src = String(
        "struct ResolverContext:\n"
        "    var x: Int\n"
        "def rctx() -> Int:\n"
        "    return 1\n"
        "def run_check_text() -> Int:\n"
        "    return 2\n"
        "def xarbcytzxm() -> Int:\n"
        "    return 3\n"
        "def use_fz():\n"
        "    _ = rctx\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var cache = CompletionCache()

    var hooks_fz = CompletionHooks(fuzzy=True)
    var pos = _pos_after(src, li, "_ = rctx")
    var res = compute_completions(
        "/ws/fz.mojo",
        src,
        li,
        pos,
        tree,
        itree,
        interner,
        cache,
        hooks=hooks_fz,
    )
    var i_exact = _item_index(res.items, "rctx")
    var i_snake = _item_index(res.items, "run_check_text")
    var i_camel = _item_index(res.items, "ResolverContext")
    var i_sub = _item_index(res.items, "xarbcytzxm")
    assert_true(i_exact >= 0 and i_snake >= 0 and i_camel >= 0 and i_sub >= 0)
    assert_true(i_exact < i_snake and i_snake < i_sub)
    assert_true(i_exact < i_camel)
    assert_true(i_camel < i_sub)

    var hooks_nofz = CompletionHooks(fuzzy=False)
    var rno = compute_completions(
        "/ws/fz.mojo",
        src,
        li,
        pos,
        tree,
        itree,
        interner,
        cache,
        hooks=hooks_nofz,
    )
    assert_true(_has_label(rno.items, "rctx"))
    assert_false(_has_label(rno.items, "xarbcytzxm"))


def test_completion_deprecated_tag_and_resolve_parity() raises:
    var src = String(
        '@deprecated("old api", use=modern_helper)\n'
        "def legacy_helper() -> Int:\n"
        "    return 1\n"
        "def modern_helper() -> Int:\n"
        "    return 2\n"
        "def use_dep():\n"
        "    _ = legacy_h\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var cache = CompletionCache()
    var hooks = CompletionHooks(tag_support=True, commit_chars_support=True)

    var res = compute_completions(
        "/ws/dep.mojo",
        src,
        li,
        _pos_after(src, li, "_ = legacy_h"),
        tree,
        itree,
        interner,
        cache,
        hooks=hooks,
    )
    var it_opt = _find_item(res.items, "legacy_helper")
    assert_true(Bool(it_opt))
    assert_true(it_opt.value().deprecated)
    var resolved = resolve_completion_item(
        it_opt.value(), src, tree, itree, interner
    )
    assert_true(Bool(resolved.docstring))
    var doc = resolved.docstring.value()
    assert_true("old api" in doc and "(use `modern_helper`)" in doc)


def test_code_action_organize_imports() raises:
    var tmp_root = String("/tmp/mo_lsp_wsd_org_", perf_counter_ns())
    var tp_pkg = join(tmp_root, "third_party", "tp_pkg")
    var pkg_re = join(tmp_root, "pkg_re")
    makedirs(tp_pkg, exist_ok=True)
    makedirs(pkg_re, exist_ok=True)
    var p_tp = join(tp_pkg, "__init__.mojo")
    var p_la = join(tmp_root, "local_a.mojo")
    var p_lb = join(tmp_root, "local_b.mojo")
    var p_un = join(tmp_root, "unused_mod.mojo")
    var p_wc = join(tmp_root, "wildcard_mod.mojo")
    var p_pi = join(pkg_re, "__init__.mojo")
    try:
        _write_disk_file(p_tp, "struct TpThing:\n    var x: Int\n")
        _write_disk_file(p_la, "struct A:\n    var v: Int\n")
        _write_disk_file(p_lb, "struct B:\n    var v: Int\n")
        _write_disk_file(p_un, "struct NeverUsed:\n    var v: Int\n")
        _write_disk_file(p_wc, "def wc_fn() -> Int:\n    return 0\n")
        _write_disk_file(p_pi, "from .inner import ReExported\n")

        var org_src = String(
            "from local_b import B\n"
            "from std.collections import Dict\n"
            "from local_a import A\n"
            "from tp_pkg import TpThing\n"
            "from local_a import A\n"
            "from unused_mod import NeverUsed\n"
            "from wildcard_mod import *\n"
            "from std.collections import List\n"
            "def use_imports(a: A, b: B, t: TpThing):\n"
            "    var l = List[Int]()\n"
            "    var d = Dict[String, Int]()\n"
            "    _ = l\n"
            "    _ = d\n"
        )
        var li = FileLineIndex(org_src)
        var tree = parse_source(org_src, PARSE_FULL)
        var interner = StringInterner()
        var itree = extract_item_tree_from_tree(
            FileId(UInt32(0)), tree, interner
        )
        var org_uri = String("file://", join(tmp_root, "org.mojo"))
        var only = List[String]()
        only.append(String(CODE_ACTION_ORGANIZE_IMPORTS))
        var roots = List[String]()
        roots.append(tmp_root.copy())
        var acts = compute_code_actions(
            org_uri,
            org_src,
            li,
            LspRange(
                LspPosition(UInt32(0), UInt32(0)),
                LspPosition(UInt32(7), UInt32(30)),
            ),
            List[LspDiagnostic](),
            tree,
            itree,
            interner,
            only_kinds=only,
            include_roots=roots,
        )
        assert_equal(len(acts), 1)
        assert_equal(acts[0].kind, String(CODE_ACTION_ORGANIZE_IMPORTS))
        var after = _apply_edits(org_src, li, acts[0].edit.value().edits[0])
        assert_false("NeverUsed" in after)
        assert_true("wildcard_mod import *" in after)
        assert_true("from std.collections import Dict, List" in after)
        assert_true(
            after.find("std.collections").value()
            < after.find("from tp_pkg").value()
            < after.find("from local_a").value()
            < after.find("from local_b").value(),
            String("bad import group order:\n", after),
        )

        # `__init__.mojo` re-exports preserved.
        var init_src = String("from .inner import ReExported\n")
        var ili = FileLineIndex(init_src)
        var itree_t = parse_source(init_src, PARSE_FULL)
        var iint = StringInterner()
        var iit = extract_item_tree_from_tree(FileId(UInt32(1)), itree_t, iint)
        var init_acts = compute_code_actions(
            String("file://", p_pi),
            init_src,
            ili,
            LspRange(
                LspPosition(UInt32(0), UInt32(0)),
                LspPosition(UInt32(1), UInt32(0)),
            ),
            List[LspDiagnostic](),
            itree_t,
            iit,
            iint,
            only_kinds=only,
            include_roots=roots,
        )
        for ai in range(len(init_acts)):
            if init_acts[ai].edit:
                var iafter = _apply_edits(
                    init_src, ili, init_acts[ai].edit.value().edits[0]
                )
                assert_true("ReExported" in iafter)
    finally:
        var fpaths = List[String]()
        fpaths.append(p_tp)
        fpaths.append(p_la)
        fpaths.append(p_lb)
        fpaths.append(p_un)
        fpaths.append(p_wc)
        fpaths.append(p_pi)
        for fi in range(len(fpaths)):
            try:
                remove(fpaths[fi])
            except err:
                print(
                    "[test_lsp_ws_d] warn cleanup file failed:", fpaths[fi], err
                )
        var dpaths = List[String]()
        dpaths.append(tp_pkg)
        dpaths.append(join(tmp_root, "third_party"))
        dpaths.append(pkg_re)
        dpaths.append(tmp_root)
        for di in range(len(dpaths)):
            try:
                rmdir(dpaths[di])
            except err:
                print(
                    "[test_lsp_ws_d] warn cleanup dir failed:", dpaths[di], err
                )


def test_code_action_auto_import_and_trait_methods() raises:
    # Auto-import quickfix.
    var src = String("def need_sym() -> Int:\n    return MagicExportedSym()\n")
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var diag_pos = _pos_at(src, li, "MagicExportedSym")
    var diag_end = _pos_after(src, li, "MagicExportedSym")
    var diags = List[LspDiagnostic]()
    diags.append(
        LspDiagnostic(
            "/ws/auto_ca.mojo",
            LspRange(diag_pos, diag_end),
            Severity.ERROR,
            String("E_UNKNOWN_DECL"),
            String("use of undefined value 'MagicExportedSym'"),
        )
    )
    var ws_cands = List[AutoImportCandidate]()
    ws_cands.append(AutoImportCandidate("MagicExportedSym", "magic_lib"))
    var only_qf = List[String]()
    only_qf.append(String(CODE_ACTION_QUICKFIX))
    var acts = compute_code_actions(
        "file:///ws/auto_ca.mojo",
        src,
        li,
        LspRange(diag_pos, diag_end),
        diags,
        tree,
        itree,
        interner,
        only_kinds=only_qf,
        ws_symbol_candidates=ws_cands,
    )
    var found_ai = False
    for i in range(len(acts)):
        assert_true(acts[i].kind.startswith("quickfix"))
        if "Import 'MagicExportedSym' from 'magic_lib'" in acts[i].title:
            var after = _apply_edits(src, li, acts[i].edit.value().edits[0])
            assert_true("from magic_lib import MagicExportedSym" in after)
            found_ai = True
    assert_true(found_ai)

    # Implement missing trait methods.
    var tsrc = String(
        "trait Greeter:\n"
        "    def greet(self, name: String) -> String: ...\n"
        "struct Bot(Greeter):\n"
        "    var id: Int\n"
    )
    var tli = FileLineIndex(tsrc)
    var tt = parse_source(tsrc, PARSE_FULL)
    var tint = StringInterner()
    var tit = extract_item_tree_from_tree(FileId(UInt32(1)), tt, tint)
    var sp = _pos_at(tsrc, tli, "struct Bot(Greeter):")
    var tacts = compute_code_actions(
        "file:///ws/trait_ca.mojo",
        tsrc,
        tli,
        LspRange(sp, LspPosition(sp.line, UInt32(19))),
        List[LspDiagnostic](),
        tt,
        tit,
        tint,
        only_kinds=only_qf,
    )
    var found_trait = False
    for i in range(len(tacts)):
        if "Greeter" in tacts[i].title:
            var after = _apply_edits(tsrc, tli, tacts[i].edit.value().edits[0])
            assert_true("def greet(self, name: String) -> String:" in after)
            assert_true("        pass" in after)
            found_trait = True
    assert_true(found_trait)


def test_code_action_rewrite_extract_and_fix_all() raises:
    var rw_src = String(
        "def rw_fn(a: Int, b: Int) -> Int:\n"
        "    var count = 42\n"
        "    return count + a + b * 2\n"
    )
    var li = FileLineIndex(rw_src)
    var tree = parse_source(rw_src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)

    # refactor.rewrite: explicit type annotation
    var only_rw = List[String]()
    only_rw.append(String(CODE_ACTION_REFACTOR_REWRITE))
    var rw_acts = compute_code_actions(
        "file:///ws/rw.mojo",
        rw_src,
        li,
        LspRange(
            LspPosition(UInt32(1), UInt32(4)),
            LspPosition(UInt32(1), UInt32(18)),
        ),
        List[LspDiagnostic](),
        tree,
        itree,
        interner,
        only_kinds=only_rw,
    )
    assert_equal(len(rw_acts), 1)
    assert_equal(rw_acts[0].kind, String(CODE_ACTION_REFACTOR_REWRITE))
    var rw_after = _apply_edits(rw_src, li, rw_acts[0].edit.value().edits[0])
    assert_true("var count: Int = 42" in rw_after)

    # refactor.extract: extract variable
    var only_ex = List[String]()
    only_ex.append(String(CODE_ACTION_REFACTOR_EXTRACT))
    var ex_rng = LspRange(
        _pos_at(rw_src, li, "b * 2"), _pos_after(rw_src, li, "b * 2")
    )
    var ex_acts = compute_code_actions(
        "file:///ws/rw.mojo",
        rw_src,
        li,
        ex_rng,
        List[LspDiagnostic](),
        tree,
        itree,
        interner,
        only_kinds=only_ex,
    )
    assert_equal(len(ex_acts), 1)
    assert_equal(ex_acts[0].kind, String(CODE_ACTION_REFACTOR_EXTRACT))
    var ex_after = _apply_edits(rw_src, li, ex_acts[0].edit.value().edits[0])
    assert_true("    var extracted = b * 2\n" in ex_after)
    assert_true("    return count + a + extracted\n" in ex_after)

    # source.fixAll: migration quickfixes non-overlapping.
    var fa_src = String("fn old_mig(borrowed x: Int) -> Int:\n    return x\n")
    var fli = FileLineIndex(fa_src)
    var ft = parse_source(fa_src, PARSE_FULL)
    var fint = StringInterner()
    var fit = extract_item_tree_from_tree(FileId(UInt32(1)), ft, fint)
    var only_fa = List[String]()
    only_fa.append(String(CODE_ACTION_FIX_ALL))
    var fa_acts = compute_code_actions(
        "file:///ws/fa.mojo",
        fa_src,
        fli,
        LspRange(
            LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(2), UInt32(0))
        ),
        List[LspDiagnostic](),
        ft,
        fit,
        fint,
        only_kinds=only_fa,
    )
    assert_equal(len(fa_acts), 1)
    assert_equal(fa_acts[0].kind, String(CODE_ACTION_FIX_ALL))
    var fa_after = _apply_edits(fa_src, fli, fa_acts[0].edit.value().edits[0])
    assert_true("def old_mig(read x: Int) -> Int:" in fa_after)


def test_inlay_hints_multiline_chained_ownership_and_resolve() raises:
    var src = String(
        "struct Inner(Copyable, Movable):\n"
        "    var v: Int\n"
        "    def val(self) -> Int:\n"
        "        return self.v\n"
        "struct Outer:\n"
        "    var inner: Inner\n"
        "    def get_inner(self) -> Inner:\n"
        "        return self.inner.copy()\n"
        "def make_pair(alpha_num: Int, beta_num: Int) -> Int:\n"
        "    return alpha_num + beta_num\n"
        "def bump(mut target: Int):\n"
        "    target += 1\n"
        "def ih_caller(o: Outer) -> Int:\n"
        "    var p = make_pair(\n"
        "        10,\n"
        "        20,\n"
        "    )\n"
        "    bump(p)\n"
        "    var chained = o.get_inner().val()\n"
        "    return p + chained\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var full = LspRange(
        LspPosition(UInt32(0), UInt32(0)), LspPosition(UInt32(20), UInt32(0))
    )
    var uri = String("file:///ws/inlay.mojo")
    var hints = compute_inlay_hints(
        src,
        li,
        full,
        tree,
        itree,
        interner,
        ownership_hints=True,
        chained_types=True,
        multiline_calls=True,
        use_label_parts=True,
        doc_uri=uri,
    )
    var got_alpha = False
    var got_beta = False
    var got_mut = False
    var got_chained = False
    var resolve_idx = -1
    for i in range(len(hints)):
        ref h = hints[i]
        assert_equal(len(h.label_parts), 1)
        assert_false(
            Bool(h.label_parts[0].location), "location must be deferred"
        )
        if h.position.line == UInt32(14) and "alpha_num" in h.label:
            got_alpha = True
        if h.position.line == UInt32(15) and "beta_num" in h.label:
            got_beta = True
        if h.position.line == UInt32(17) and "mut" in h.label:
            got_mut = True
            resolve_idx = i
        if h.position.line == UInt32(18) and "Int" in h.label:
            got_chained = True
    assert_true(got_alpha, "missing alpha_num multiline hint")
    assert_true(got_beta, "missing beta_num multiline hint")
    assert_true(got_mut, "missing mut ownership hint")
    assert_true(got_chained, "missing chained method return type hint")
    assert_true(resolve_idx >= 0)

    var resolved = resolve_inlay_hint(
        hints[resolve_idx], src, li, tree, itree, interner, uri=uri
    )
    assert_true(Bool(resolved.label_parts[0].location))
    assert_true(Bool(resolved.tooltip))
    assert_true("target" in resolved.tooltip.value())

    # ownership_hints=False drops `mut` while keeping non-ownership hints.
    var no_own = compute_inlay_hints(
        src,
        li,
        full,
        tree,
        itree,
        interner,
        ownership_hints=False,
        use_label_parts=True,
        doc_uri=uri,
    )
    assert_true(len(no_own) >= 2)
    for i in range(len(no_own)):
        assert_false("mut" in no_own[i].label)


def test_diag_tags_and_unused_symbol_diagnostics() raises:
    var dep_tags = classify_diag_tags("W_DEPRECATED", "symbol is deprecated")
    assert_equal(len(dep_tags), 1)
    assert_equal(dep_tags[0], LSP_DIAG_TAG_DEPRECATED)
    var dtor_tags = classify_diag_tags("W_EXPLICIT_DESTROY_DEPRECATED", "old")
    assert_equal(len(dtor_tags), 1)
    assert_equal(dtor_tags[0], LSP_DIAG_TAG_DEPRECATED)
    var un_tags = classify_diag_tags("W_UNUSED_IMPORT", "Unused import 'Dict'")
    assert_equal(len(un_tags), 1)
    assert_equal(un_tags[0], LSP_DIAG_TAG_UNNECESSARY)
    var msg_un_tags = classify_diag_tags("", "value is unused; assign to '_'")
    assert_equal(len(msg_un_tags), 1)
    assert_equal(msg_un_tags[0], LSP_DIAG_TAG_UNNECESSARY)
    assert_equal(len(classify_diag_tags("E_TYPE", "type mismatch")), 0)

    var src = String(
        "from std.collections import Dict\n"
        "from wildcard_mod import *\n"
        "struct Circle:\n"
        "    var radius: Int\n"
        "def f() -> Int:\n"
        "    var never_read = 123\n"
        "    var _ok = 456\n"
        "    return 1\n"
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var diags = collect_unused_symbol_diagnostics(
        "file:///ws/sample.mojo", src, li, tree, itree, interner
    )
    var got_dict = False
    var got_local = False
    for i in range(len(diags)):
        assert_equal(diags[i].tags[0], LSP_DIAG_TAG_UNNECESSARY)
        assert_false(
            "radius" in diags[i].message, "struct field must not be flagged"
        )
        assert_false(
            "_ok" in diags[i].message, "_-prefixed var must not be flagged"
        )
        if "Dict" in diags[i].message:
            got_dict = True
        if "never_read" in diags[i].message:
            got_local = True
    assert_true(got_dict and got_local)

    # `__init__.mojo` skips unused-import flagging.
    var init_diags = collect_unused_symbol_diagnostics(
        "file:///ws/pkg/__init__.mojo", src, li, tree, itree, interner
    )
    for i in range(len(init_diags)):
        assert_false("W_UNUSED_IMPORT" == init_diags[i].code)

    # Cancelled token returns empty promptly.
    var tok = CancelToken.new()
    tok.cancel()
    assert_equal(
        len(
            collect_unused_symbol_diagnostics(
                "file:///ws/sample.mojo", src, li, tree, itree, interner, tok
            )
        ),
        0,
    )


def test_sig_help_unicode_offsets_and_duplicate_names() raises:
    var src = String(
        'def greet_uni(prefix: String = "🚀café", target: String = "world") ->'
        " String:\n    return prefix + target\ndef call_uni():\n    _ ="
        ' greet_uni("hi", "x")\n'
    )
    var li = FileLineIndex(src)
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var itree = extract_item_tree_from_tree(FileId(UInt32(0)), tree, interner)
    var sh_opt = compute_signature_help(
        src, li, _pos_after(src, li, 'greet_uni("hi", '), tree, itree, interner
    )
    assert_true(Bool(sh_opt))
    var sh = sh_opt.value().copy()
    assert_equal(sh.active_parameter, 1)

    var enc_off = encode_signature_help(sh, label_offset_support=True)
    var doc = _unwrap_ok_strict(parse_lsp_json_strict(enc_off))
    var sigs = json_get_array(doc.root(), "signatures").value().as_array().value()
    var s0 = sigs[0]
    var slbl = json_get_str(s0, "label").value()
    var params = json_get_array(s0, "parameters").value().as_array().value()
    var p1 = params[1]
    var p1_lbl_node = json_get_array(p1, "label").value().as_array().value()
    var u16_s = Int(p1_lbl_node[0].as_int64().value())
    var u16_e = Int(p1_lbl_node[1].as_int64().value())
    var sliced = _utf16_slice(slbl, u16_s, u16_e)
    assert_true("target" in sliced and "String" in sliced and "world" in sliced)
    var ch_idx = slbl.find(sliced).value()
    assert_true(
        ch_idx != u16_s,
        "emoji must differentiate UTF-8 bytes from UTF-16 units",
    )
    assert_equal(_utf16_len(String(slbl[byte=0:ch_idx])), u16_s)

    var enc_str = encode_signature_help(sh, label_offset_support=False)
    var pdoc = _unwrap_ok_strict(parse_lsp_json_strict(enc_str))
    var s0s = (
        json_get_array(pdoc.root(), "signatures").value().as_array().value()[0]
    )
    var p1s = json_get_array(s0s, "parameters").value().as_array().value()[1]
    assert_true(Bool(json_get_str(p1s, "label")))

    # Duplicate parameter names must encode safely (string fallback, no mis-highlight).
    var dup_src = String(
        "def dup(x: Int, x: Int):\n    pass\ndef c():\n    dup(1, 2)\n"
    )
    var dli = FileLineIndex(dup_src)
    var dt = parse_source(dup_src, PARSE_FULL)
    var dint = StringInterner()
    var dit = extract_item_tree_from_tree(FileId(UInt32(1)), dt, dint)
    var dsh_opt = compute_signature_help(
        dup_src, dli, _pos_after(dup_src, dli, "dup(1, "), dt, dit, dint
    )
    assert_true(Bool(dsh_opt))
    var denc = encode_signature_help(dsh_opt.value(), label_offset_support=True)
    var ddoc = _unwrap_ok_strict(parse_lsp_json_strict(denc))
    var ds0 = (
        json_get_array(ddoc.root(), "signatures").value().as_array().value()[0]
    )
    var dparams = json_get_array(ds0, "parameters").value().as_array().value()
    assert_equal(len(dparams), 2)
    assert_true(Bool(json_get_str(dparams[0], "label")))


def _load_optional_std_image_ws_d() -> Optional[FrozenBaseImage]:
    var roots = List[String]()
    roots.append(String("."))
    var std_opt = discover_std_mojoc_path(roots, String(""), String(""))
    if not std_opt:
        return None
    var loaded = load_or_build_base_image_at_path(
        std_opt.value(), default_cache_dir(), False
    )
    return loaded.image


def test_wave1_ws_d_regressions() raises:
    # 1. P8: .🔥 5-byte strip, cache private leak & vfs.list_dir persistence,
    #    import pkg.sub_a; pkg., and unsaved active buffer direct/alias.
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/pkg/__init__.mojo", "")
    mem.write_file("/ws/pkg/sub_a.mojo", "def sub_fn() -> Int:\n    return 1\n")
    mem.write_file(
        "/ws/pkg/fire_mod.🔥", "def fire_fn() -> Int:\n    return 2\n"
    )
    mem.write_file(
        "/ws/mod_a.mojo",
        (
            "def mod_alpha_fn() -> Int:\n    return 3\n"
            "def _secret() -> Int:\n    return 4\n"
        ),
    )
    var roots = List[String]()
    roots.append(String("/ws"))
    var rctx = ResolverContext(
        VfsStore.in_memory(mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var cache = CompletionCache()
    var hooks_p8 = CompletionHooks(
        snippet_support=False,
        postfix=False,
        auto_import=False,
    )
    hooks_p8.include_roots = roots.copy()

    # Unsaved active buffer absent from rctx.state.vfs: direct + alias + pkg.
    var unsaved_dir = String("import mod_a\ndef f():\n    mod_a.\n")
    var uli = FileLineIndex(unsaved_dir)
    var ut = parse_source(unsaved_dir, PARSE_FULL)
    var uint = StringInterner()
    var uit = extract_item_tree_from_tree(FileId(UInt32(99)), ut, uint)
    var p8_1 = compute_completions_with_ctx(
        "/ws/unsaved_dir.mojo",
        unsaved_dir,
        uli,
        _pos_after(unsaved_dir, uli, "mod_a."),
        ut,
        uit,
        uint,
        cache,
        hooks=hooks_p8,
        module_name=String("unsaved_dir"),
        rctx=rctx,
    )
    assert_true(
        _has_label(p8_1.items, "mod_alpha_fn"), "p8_1 missing mod_alpha_fn"
    )
    assert_false(_has_label(p8_1.items, "_secret"), "p8_1 leaked _secret")
    # Second (cached) call must still hide _secret.
    var p8_2 = compute_completions_with_ctx(
        "/ws/unsaved_dir.mojo",
        unsaved_dir,
        uli,
        _pos_after(unsaved_dir, uli, "mod_a."),
        ut,
        uit,
        uint,
        cache,
        hooks=hooks_p8,
        module_name=String("unsaved_dir"),
        rctx=rctx,
    )
    assert_true(
        _has_label(p8_2.items, "mod_alpha_fn"), "p8_2 missing mod_alpha_fn"
    )
    assert_false(
        _has_label(p8_2.items, "_secret"), "private _secret leaked on cache hit"
    )

    var unsaved_al = String("import mod_a as ma\ndef f():\n    ma.\n")
    var ali = FileLineIndex(unsaved_al)
    var at = parse_source(unsaved_al, PARSE_FULL)
    var aint = StringInterner()
    var ait = extract_item_tree_from_tree(FileId(UInt32(98)), at, aint)
    var p8_al = compute_completions_with_ctx(
        "/ws/unsaved_al.mojo",
        unsaved_al,
        ali,
        _pos_after(unsaved_al, ali, "ma."),
        at,
        ait,
        aint,
        cache,
        hooks=hooks_p8,
        module_name=String("unsaved_al"),
        rctx=rctx,
    )
    assert_true(
        _has_label(p8_al.items, "mod_alpha_fn"), "p8_al missing mod_alpha_fn"
    )

    var pkg_src = String("import pkg.sub_a\ndef f():\n    pkg.\n")
    var pli = FileLineIndex(pkg_src)
    var pt = parse_source(pkg_src, PARSE_FULL)
    var pint = StringInterner()
    var pit = extract_item_tree_from_tree(FileId(UInt32(97)), pt, pint)
    var p8_pkg1 = compute_completions_with_ctx(
        "/ws/pkg_caller.mojo",
        pkg_src,
        pli,
        _pos_after(pkg_src, pli, "    pkg."),
        pt,
        pit,
        pint,
        cache,
        hooks=hooks_p8,
        module_name=String("pkg_caller"),
        rctx=rctx,
    )
    assert_true(_has_label(p8_pkg1.items, "sub_a"), "p8_pkg1 missing sub_a")
    assert_true(
        _has_label(p8_pkg1.items, "fire_mod"), "p8_pkg1 missing fire_mod"
    )
    assert_false(
        _has_label(p8_pkg1.items, "fire_mod."), "p8_pkg1 emitted fire_mod."
    )
    # Second (cached) call must preserve vfs.list_dir child submodules.
    var p8_pkg2 = compute_completions_with_ctx(
        "/ws/pkg_caller.mojo",
        pkg_src,
        pli,
        _pos_after(pkg_src, pli, "    pkg."),
        pt,
        pit,
        pint,
        cache,
        hooks=hooks_p8,
        module_name=String("pkg_caller"),
        rctx=rctx,
    )
    assert_true(_has_label(p8_pkg2.items, "sub_a"), "p8_pkg2 missing sub_a")
    assert_true(
        _has_label(p8_pkg2.items, "fire_mod"), "p8_pkg2 missing fire_mod"
    )

    # 2. Local CST s.m snippets, fuzzy matching, and deprecated tag even when snippet_support=False.
    var cst_m_src = String(
        "struct S:\n"
        '    @deprecated("old", use=new_m)\n'
        "    def old_method(self, alpha: Int, beta: Int) -> Int:\n"
        "        return alpha + beta\n"
        "def use_s(s: S):\n"
        "    s.\n"
    )
    var cmli = FileLineIndex(cst_m_src)
    var cmt = parse_source(cst_m_src, PARSE_FULL)
    var cmint = StringInterner()
    var cmit = extract_item_tree_from_tree(FileId(UInt32(10)), cmt, cmint)
    var cm_res = compute_completions(
        "/ws/cm.mojo",
        cst_m_src,
        cmli,
        _pos_after(cst_m_src, cmli, "    s."),
        cmt,
        cmit,
        cmint,
        cache,
        hooks=CompletionHooks(snippet_support=True, tag_support=True),
    )
    var old_m = _find_item(cm_res.items, "old_method")
    assert_true(Bool(old_m), "old_m missing")
    assert_equal(old_m.value().insert_text_format, LSP_INSERT_TEXT_SNIPPET)
    assert_true(
        "${1:alpha}" in old_m.value().insert_text,
        String("old_m insert_text=", old_m.value().insert_text),
    )
    assert_true(old_m.value().deprecated, "old_m not marked deprecated")

    var cm_nosnip = compute_completions(
        "/ws/cm.mojo",
        cst_m_src,
        cmli,
        _pos_after(cst_m_src, cmli, "    s."),
        cmt,
        cmit,
        cmint,
        cache,
        hooks=CompletionHooks(snippet_support=False, tag_support=True),
    )
    var old_m2 = _find_item(cm_nosnip.items, "old_method")
    assert_true(Bool(old_m2), "old_m2 missing")
    assert_true(old_m2.value().deprecated, "old_m2 not marked deprecated")

    var cm_fz_src = String(
        "struct S:\n"
        "    def old_method(self) -> Int:\n"
        "        return 1\n"
        "def use_s(s: S):\n"
        "    s.om\n"
    )
    var cfzli = FileLineIndex(cm_fz_src)
    var cfzt = parse_source(cm_fz_src, PARSE_FULL)
    var cfzint = StringInterner()
    var cfzit = extract_item_tree_from_tree(FileId(UInt32(11)), cfzt, cfzint)
    var cm_fz = compute_completions(
        "/ws/cm_fz.mojo",
        cm_fz_src,
        cfzli,
        _pos_after(cm_fz_src, cfzli, "s.om"),
        cfzt,
        cfzit,
        cfzint,
        cache,
        hooks=CompletionHooks(fuzzy=True),
    )
    assert_true(
        _has_label(cm_fz.items, "old_method"), "cm_fz missing old_method"
    )

    # 3. Postfix receiver with `(` inside string literal.
    var pf_src = String('def f():\n    foo("a(b").var\n')
    var pfli = FileLineIndex(pf_src)
    var pft = parse_source(pf_src, PARSE_FULL)
    var pfint = StringInterner()
    var pfit = extract_item_tree_from_tree(FileId(UInt32(12)), pft, pfint)
    var pf_res = compute_completions(
        "/ws/pf.mojo",
        pf_src,
        pfli,
        _pos_after(pf_src, pfli, ".var"),
        pft,
        pfit,
        pfint,
        cache,
        hooks=CompletionHooks(postfix=True, snippet_support=True),
    )
    var pf_var = _find_item(pf_res.items, "var")
    assert_true(Bool(pf_var), "pf_var missing")
    assert_true(
        'foo("a(b")' in pf_var.value().insert_text,
        String("unexpected postfix insert_text: ", pf_var.value().insert_text),
    )

    # 4. Auto-import edge cases + UTF-8 emoji bucket key separation.
    var ai_cmt_src = String(
        "from other import x  # note (see docs\ndef f():\n    pass\n"
    )
    var ai_cmt_ed = build_auto_import_edit(
        ai_cmt_src, FileLineIndex(ai_cmt_src), String("mod_a"), String("Sym")
    )
    assert_equal(Int(ai_cmt_ed.range.start.line), 1)

    var ai_ml_src = String(
        "from mod_a import (\n    existing,\n    other_sym,\n)\n"
    )
    var ai_ml_ed = build_auto_import_edit(
        ai_ml_src,
        FileLineIndex(ai_ml_src),
        String("mod_a"),
        String("existing"),
    )
    assert_equal(ai_ml_ed.new_text, String(""))

    var ai_tc_src = String("from m import A,\n")
    var ai_tc_ed = build_auto_import_edit(
        ai_tc_src, FileLineIndex(ai_tc_src), String("m"), String("B")
    )
    assert_equal(ai_tc_ed.new_text, String(" B"))

    var ai_eof_src = String("from m import A")
    var ai_eof_ed = build_auto_import_edit(
        ai_eof_src, FileLineIndex(ai_eof_src), String("n"), String("B")
    )
    assert_true(
        ai_eof_ed.new_text.startswith("\nfrom n import B\n"), ai_eof_ed.new_text
    )

    assert_true(
        _auto_import_bucket_key(String("🔥a"))
        != _auto_import_bucket_key(String("😀b")),
        "emoji bucket keys collided",
    )

    # 5. resolve_completion_item fallback suppresses duplicate `(use ...)` when msg mentions repl.
    var rslv_src = String(
        '@deprecated("use new_fn instead", use=new_fn)\n'
        "def old_fn():\n"
        "    pass\n"
    )
    var rt = parse_source(rslv_src, PARSE_FULL)
    var rint = StringInterner()
    var rit = extract_item_tree_from_tree(FileId(UInt32(13)), rt, rint)
    var cand = LspCompletionItem(
        label=String("old_fn"),
        kind=LspCompletionKind.function,
        data_json=String('{"src":"cst","item":0,"name":"old_fn"}'),
    )
    var resolved = resolve_completion_item(cand, rslv_src, rt, rit, rint)
    assert_true(resolved.deprecated, "resolved not marked deprecated")
    assert_true(Bool(resolved.docstring), "resolved docstring missing")
    if case .some(doc) = resolved.docstring:
        assert_false(
            "(use `new_fn`)" in doc,
            String("duplicate (use ...) in resolved doc: ", doc),
        )

    # 6. source.organizeImports preserves B after inline `# keep A`.
    var org_src = String(
        "from local_a import (\n"
        "    A,  # keep A\n"
        "    B,\n"
        ")\n"
        "def f(a: A, b: B):\n"
        "    pass\n"
    )
    var oli = FileLineIndex(org_src)
    var ot = parse_source(org_src, PARSE_FULL)
    var oint = StringInterner()
    var oit = extract_item_tree_from_tree(FileId(UInt32(14)), ot, oint)
    var org_only = List[String]()
    org_only.append(String(CODE_ACTION_ORGANIZE_IMPORTS))
    var org_acts = compute_code_actions(
        String("file:///ws/org.mojo"),
        org_src,
        oli,
        LspRange(LspPosition(0, 0), LspPosition(0, 0)),
        List[LspDiagnostic](),
        ot,
        oit,
        oint,
        only_kinds=org_only,
    )
    assert_equal(len(org_acts), 1)
    var org_after = _apply_edits(
        org_src, oli, org_acts[0].edit.value().edits[0]
    )
    assert_true("from local_a import A, B" in org_after, org_after)

    # 7. source.fixAll: W_UNUSED_IMPORT not `_`-prefixed, multiple borrowed replaced,
    #    string "borrowed " and var borrowed = 1 untouched.
    var fa_src = String(
        "from std.collections import Dict\n"
        "def two_b(borrowed a: Int, borrowed b: Int) -> Int:\n"
        '    var s = "borrowed "\n'
        "    var borrowed = 1\n"
        "    return a + b + borrowed + len(s)\n"
    )
    var fli = FileLineIndex(fa_src)
    var ft = parse_source(fa_src, PARSE_FULL)
    var fint = StringInterner()
    var fit = extract_item_tree_from_tree(FileId(UInt32(15)), ft, fint)
    var fa_diags = List[LspDiagnostic]()
    fa_diags.append(
        LspDiagnostic(
            "/ws/fa.mojo",
            LspRange(LspPosition(0, 0), LspPosition(0, 32)),
            Severity.WARNING,
            String("W_UNUSED_IMPORT"),
            String("import 'Dict' is unused"),
        )
    )
    var fa_only = List[String]()
    fa_only.append(String(CODE_ACTION_FIX_ALL))
    var fa_acts = compute_code_actions(
        String("file:///ws/fa.mojo"),
        fa_src,
        fli,
        LspRange(LspPosition(0, 0), LspPosition(4, 0)),
        fa_diags,
        ft,
        fit,
        fint,
        only_kinds=fa_only,
    )
    assert_equal(len(fa_acts), 1)
    var fa_after = _apply_edits(fa_src, fli, fa_acts[0].edit.value().edits[0])
    assert_false("_from std.collections" in fa_after, fa_after)
    assert_true("from std.collections import Dict" in fa_after, fa_after)
    assert_true("read a: Int, read b: Int" in fa_after, fa_after)
    assert_true('"borrowed "' in fa_after, fa_after)
    assert_true("var borrowed = 1" in fa_after, fa_after)

    var qf_only = List[String]()
    qf_only.append(String(CODE_ACTION_QUICKFIX))
    var qf_var_acts = compute_code_actions(
        String("file:///ws/fa.mojo"),
        fa_src,
        fli,
        LspRange(LspPosition(3, 0), LspPosition(3, 18)),
        List[LspDiagnostic](),
        ft,
        fit,
        fint,
        only_kinds=qf_only,
    )
    assert_equal(
        len(qf_var_acts), 0, "var borrowed = 1 must not get borrowed quickfix"
    )

    # 8. Implement trait methods: inherited subtrait + cycle safety + single-line struct + Sized dunder.
    var tr_src = String(
        "trait BaseT:\n"
        "    def base_m(self) -> Int: ...\n"
        "trait SubT(BaseT):\n"
        "    def sub_m(self) -> Int: ...\n"
        "struct S(SubT): pass\n"
        "trait CycA(CycB):\n"
        "    def a_m(self): ...\n"
        "trait CycB(CycA):\n"
        "    def b_m(self): ...\n"
        "struct CycS(CycA): pass\n"
    )
    var trli = FileLineIndex(tr_src)
    var trt = parse_source(tr_src, PARSE_FULL)
    var trint = StringInterner()
    var trit = extract_item_tree_from_tree(FileId(UInt32(16)), trt, trint)
    var tr_acts = compute_code_actions(
        String("file:///ws/tr.mojo"),
        tr_src,
        trli,
        LspRange(LspPosition(4, 0), LspPosition(4, 15)),
        List[LspDiagnostic](),
        trt,
        trit,
        trint,
        only_kinds=qf_only,
    )
    assert_true(len(tr_acts) >= 1, "expected local trait quickfix")
    var tr_after = _apply_edits(tr_src, trli, tr_acts[0].edit.value().edits[0])
    assert_true(
        "struct S(SubT):\n    def sub_m(" in tr_after
        and "def base_m(" in tr_after,
        tr_after,
    )
    var cyc_acts = compute_code_actions(
        String("file:///ws/tr.mojo"),
        tr_src,
        trli,
        LspRange(LspPosition(9, 0), LspPosition(9, 18)),
        List[LspDiagnostic](),
        trt,
        trit,
        trint,
        only_kinds=qf_only,
    )
    assert_true(len(cyc_acts) >= 1, "expected cyclic trait quickfix")

    # Cross-file rctx subtrait inheritance check.
    var xf_mem = InMemoryFileSystem(working_dir="/ws")
    xf_mem.write_file(
        "/ws/base_t.mojo",
        "trait RemoteBase:\n    def r_base(self) -> Int: ...\n",
    )
    xf_mem.write_file(
        "/ws/sub_t.mojo",
        (
            "from base_t import RemoteBase\n"
            "trait RemoteSub(RemoteBase):\n"
            "    def r_sub(self) -> Int: ...\n"
        ),
    )
    var xf_user_src = String(
        "from sub_t import RemoteSub\nstruct RemoteImpl(RemoteSub): pass\n"
    )
    xf_mem.write_file("/ws/xf_user.mojo", xf_user_src)
    var xf_rctx = ResolverContext(
        VfsStore.in_memory(xf_mem^),
        base_image=None,
        include_roots=roots.copy(),
        working_dir="/ws",
    )
    var xfli = FileLineIndex(xf_user_src)
    var xft = parse_source(xf_user_src, PARSE_FULL)
    var xfint = StringInterner()
    var xfit = extract_item_tree_from_tree(FileId(UInt32(20)), xft, xfint)
    var xf_rctx_ptr = Pointer(to=xf_rctx).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var xf_acts = compute_code_actions(
        String("file:///ws/xf_user.mojo"),
        xf_user_src,
        xfli,
        LspRange(LspPosition(1, 0), LspPosition(1, 20)),
        List[LspDiagnostic](),
        xft,
        xfit,
        xfint,
        only_kinds=qf_only,
        rctx_opt=Optional(xf_rctx_ptr),
        module_name=String("xf_user"),
    )
    assert_true(
        xf_rctx.state.vfs.exists("/ws/xf_user.mojo"),
        "keep xf_rctx alive through compute_code_actions",
    )
    assert_true(len(xf_acts) >= 1, "expected cross-file trait quickfix")
    var xf_after = _apply_edits(
        xf_user_src, xfli, xf_acts[0].edit.value().edits[0]
    )
    assert_true(
        "def r_sub(" in xf_after and "def r_base(" in xf_after, xf_after
    )

    var std_img = _load_optional_std_image_ws_d()
    if std_img:
        var sz_src = String("struct MySized(Sized): pass\n")
        var szli = FileLineIndex(sz_src)
        var szt = parse_source(sz_src, PARSE_FULL)
        var szint = StringInterner()
        var szit = extract_item_tree_from_tree(FileId(UInt32(17)), szt, szint)
        var sz_acts = compute_code_actions(
            String("file:///ws/sz.mojo"),
            sz_src,
            szli,
            LspRange(LspPosition(0, 0), LspPosition(0, 20)),
            List[LspDiagnostic](),
            szt,
            szit,
            szint,
            only_kinds=qf_only,
            base_image=std_img,
        )
        assert_true(len(sz_acts) >= 1, "expected Sized trait quickfix")
        var sz_after = _apply_edits(
            sz_src, szli, sz_acts[0].edit.value().edits[0]
        )
        assert_true("__len__" in sz_after, sz_after)

    # 9. refactor.extract: tab indent + reject invalid headers/strings/comments/partial expr.
    var ex_src = String(
        "def f(a: Int, b: Int) -> Int:\n"
        "\tvar x = a + b\n"
        "    if a > 0:\n"
        "        return x\n"
        "    elif b > 0:\n"
        "        return b\n"
        '    var s = "hello world"\n'
        "    # comment expr\n"
        "    return a + b\n"
    )
    var exli = FileLineIndex(ex_src)
    var ext = parse_source(ex_src, PARSE_FULL)
    var exint = StringInterner()
    var exit = extract_item_tree_from_tree(FileId(UInt32(18)), ext, exint)
    var ex_only = List[String]()
    ex_only.append(String(CODE_ACTION_REFACTOR_EXTRACT))
    var ex_tab = compute_code_actions(
        String("file:///ws/ex.mojo"),
        ex_src,
        exli,
        LspRange(LspPosition(1, 9), LspPosition(1, 14)),
        List[LspDiagnostic](),
        ext,
        exit,
        exint,
        only_kinds=ex_only,
    )
    assert_equal(len(ex_tab), 1)
    var ex_tab_after = _apply_edits(
        ex_src, exli, ex_tab[0].edit.value().edits[0]
    )
    assert_true(
        "\tvar extracted = a + b\n\tvar x = extracted\n" in ex_tab_after,
        ex_tab_after,
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/ex.mojo"),
                ex_src,
                exli,
                LspRange(LspPosition(4, 9), LspPosition(4, 14)),
                List[LspDiagnostic](),
                ext,
                exit,
                exint,
                only_kinds=ex_only,
            )
        ),
        0,
        "elif header must be rejected",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/ex.mojo"),
                ex_src,
                exli,
                LspRange(LspPosition(6, 13), LspPosition(6, 18)),
                List[LspDiagnostic](),
                ext,
                exit,
                exint,
                only_kinds=ex_only,
            )
        ),
        0,
        "interior of string must be rejected",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/ex.mojo"),
                ex_src,
                exli,
                LspRange(LspPosition(7, 6), LspPosition(7, 13)),
                List[LspDiagnostic](),
                ext,
                exit,
                exint,
                only_kinds=ex_only,
            )
        ),
        0,
        "comment must be rejected",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/ex.mojo"),
                ex_src,
                exli,
                LspRange(LspPosition(8, 11), LspPosition(8, 14)),
                List[LspDiagnostic](),
                ext,
                exit,
                exint,
                only_kinds=ex_only,
            )
        ),
        0,
        "partial invalid expr 'a +' must be rejected",
    )
    var ex_hdr_src = String(
        "struct Holder:\n    def bar(self, z: Int) -> Int:\n        return z\n"
    )
    var ehli = FileLineIndex(ex_hdr_src)
    var eht = parse_source(ex_hdr_src, PARSE_FULL)
    var ehint = StringInterner()
    var ehit = extract_item_tree_from_tree(FileId(UInt32(21)), eht, ehint)
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/eh.mojo"),
                ex_hdr_src,
                ehli,
                LspRange(LspPosition(1, 18), LspPosition(1, 24)),
                List[LspDiagnostic](),
                eht,
                ehit,
                ehint,
                only_kinds=ex_only,
            )
        ),
        0,
        "def header must be rejected by refactor.extract",
    )

    # 10. inlayHints: "k=v" emits param hint; resolve_inlay_hint disambiguates A.set vs B.set.
    var ih_src = String(
        "def take_s(label: String):\n"
        "    pass\n"
        "struct A:\n"
        "    def set(self, val: Int):\n"
        "        pass\n"
        "struct B:\n"
        "    def set(self, val: Int):\n"
        "        pass\n"
        "def caller(b: B):\n"
        '    take_s("k=v")\n'
        "    b.set(42)\n"
    )
    var ihli = FileLineIndex(ih_src)
    var iht = parse_source(ih_src, PARSE_FULL)
    var ihint = StringInterner()
    var ihit = extract_item_tree_from_tree(FileId(UInt32(19)), iht, ihint)
    var ihs = compute_inlay_hints(
        ih_src,
        ihli,
        LspRange(LspPosition(9, 0), LspPosition(10, 15)),
        iht,
        ihit,
        ihint,
        use_label_parts=True,
    )
    var saw_label_hint = False
    var b_set_idx = -1
    for hi in range(len(ihs)):
        if "label:" in ihs[hi].label:
            saw_label_hint = True
        if "val:" in ihs[hi].label and ihs[hi].position.line == UInt32(10):
            b_set_idx = hi
    assert_true(saw_label_hint, '"k=v" must still emit param hint')
    assert_true(b_set_idx >= 0, "expected param hint on b.set(42)")
    var r_ih = resolve_inlay_hint(
        ihs[b_set_idx],
        ih_src,
        ihli,
        iht,
        ihit,
        ihint,
        String("file:///ws/ih.mojo"),
    )
    assert_true(
        len(r_ih.label_parts) > 0 and Bool(r_ih.label_parts[0].location),
        "expected resolved location for b.set param hint",
    )
    assert_equal(
        Int(r_ih.label_parts[0].location.value().range.start.line),
        6,
        "resolve_inlay_hint must resolve B.set (line 6), not A.set (line 3)",
    )

    # 11. classify_diag_tags message-only deprecated and negation.
    var dt_dep = classify_diag_tags(
        String(""), String("symbol is deprecated; use new_fn")
    )
    assert_equal(len(dt_dep), 1)
    assert_equal(dt_dep[0], LSP_DIAG_TAG_DEPRECATED)
    var dt_neg = classify_diag_tags(
        String(""), String("symbol is not deprecated")
    )
    assert_equal(len(dt_neg), 0)


def test_wave2_ws_d_regressions() raises:
    # D-H1: Postfix completion with escaped quote & paren inside string receiver.
    var pf_src = (
        'def f():\n    foo("a\\"(b").var\n    foo("a(b").var\n    foo("a(b").\n'
    )
    var pf_li = FileLineIndex(pf_src)
    var pf_t = parse_source(pf_src, PARSE_FULL)
    var pf_int = StringInterner()
    var pf_it = extract_item_tree_from_tree(FileId(UInt32(30)), pf_t, pf_int)
    var pf_cache = CompletionCache()
    var pf_hooks = CompletionHooks(postfix=True, snippet_support=True)
    var pf_items_esc = compute_completions(
        String("/ws/pf.mojo"),
        pf_src,
        pf_li,
        LspPosition(1, 20),
        pf_t,
        pf_it,
        pf_int,
        pf_cache,
        base_image=None,
        hooks=pf_hooks,
    ).items.copy()
    var saw_esc_var = False
    for i in range(len(pf_items_esc)):
        if pf_items_esc[i].label == "var":
            assert_equal(
                pf_items_esc[i].insert_text,
                String('var ${1:x} = foo("a\\"(b")'),
            )
            saw_esc_var = True
    assert_true(saw_esc_var, 'foo("a\\"(b").var must emit .var postfix item')

    var pf_items_par = compute_completions(
        String("/ws/pf.mojo"),
        pf_src,
        pf_li,
        LspPosition(2, 18),
        pf_t,
        pf_it,
        pf_int,
        pf_cache,
        base_image=None,
        hooks=pf_hooks,
    ).items.copy()
    var saw_par_var = False
    for i in range(len(pf_items_par)):
        if pf_items_par[i].label == "var":
            assert_equal(
                pf_items_par[i].insert_text, String('var ${1:x} = foo("a(b")')
            )
            saw_par_var = True
    assert_true(saw_par_var, 'foo("a(b").var must emit .var postfix item')

    # Verify foo("a(b"). does not mis-extract "a" as a struct receiver.
    var rec_src = (
        'struct a:\n    var leak_field: Int\ndef f():\n    foo("a(b").\n'
    )
    var rec_t = parse_source(rec_src, PARSE_FULL)
    var rec_int = StringInterner()
    var rec_it = extract_item_tree_from_tree(FileId(UInt32(31)), rec_t, rec_int)
    var rec_items = compute_completions(
        String("/ws/rec.mojo"),
        rec_src,
        FileLineIndex(rec_src),
        LspPosition(3, 15),
        rec_t,
        rec_it,
        rec_int,
        pf_cache,
        base_image=None,
        hooks=pf_hooks,
    ).items.copy()
    for i in range(len(rec_items)):
        assert_true(
            rec_items[i].label != "leak_field",
            'foo("a(b"). must not mis-extract receiver "a"',
        )

    # D-H2, D-M5, D-M7: P8 .🔥 data_json cleanup, SYMBOL_ORIGIN_BASE cache hit, aliased dotted import.
    var p8_mem = InMemoryFileSystem(working_dir="/ws2")
    p8_mem.write_file("/ws2/pkg/__init__.mojo", "")
    p8_mem.write_file(
        "/ws2/pkg/sub_a.mojo", "def sub_fn() -> Int:\n    return 1\n"
    )
    p8_mem.write_file(
        "/ws2/pkg/fire_mod.🔥", "def fire_fn() -> Int:\n    return 2\n"
    )
    var reexp_src = (
        "from std.collections import Dict\ndef local_reexp_fn() -> Int:\n"
        "    return 3\n"
    )
    p8_mem.write_file("/ws2/mod_reexp.mojo", reexp_src)
    var main_pkg_src = "import pkg\ndef f():\n    pkg.\n"
    var main_alias_src = "import pkg.sub_a as sa\ndef f():\n    pkg.\n"
    var main_sa_src = "import pkg.sub_a as sa\ndef f():\n    sa.\n"
    var main_reexp_src = "import mod_reexp\ndef f():\n    mod_reexp.\n"
    p8_mem.write_file("/ws2/main_pkg.mojo", main_pkg_src)
    p8_mem.write_file("/ws2/main_alias.mojo", main_alias_src)
    p8_mem.write_file("/ws2/main_sa.mojo", main_sa_src)
    p8_mem.write_file("/ws2/main_reexp.mojo", main_reexp_src)

    var std_opt = discover_std_mojoc_path(List[String](), "", "")
    var std_img: Optional[FrozenBaseImage] = None
    if case .some(std_p) = std_opt:
        var loaded = load_or_build_base_image_at_path(
            std_p, default_cache_dir(), False, CancelToken.none()
        )
        if loaded.error_message.byte_length() == 0 and loaded.image:
            std_img = loaded.image.copy()

    var p8_roots = List[String]()
    p8_roots.append(String("/ws2"))
    var p8_rctx = ResolverContext(
        VfsStore.in_memory(p8_mem^),
        base_image=std_img,
        include_roots=p8_roots.copy(),
        working_dir="/ws2",
    )
    var p8_cache = CompletionCache()
    var p8_hooks = CompletionHooks(
        snippet_support=False, postfix=False, auto_import=False
    )
    p8_hooks.include_roots = p8_roots.copy()

    var mp_t = parse_source(main_pkg_src, PARSE_FULL)
    var mp_int = StringInterner()
    var mp_it = extract_item_tree_from_tree(FileId(UInt32(32)), mp_t, mp_int)
    for pass_i in range(2):
        var items = compute_completions_with_ctx(
            "/ws2/main_pkg.mojo",
            main_pkg_src,
            FileLineIndex(main_pkg_src),
            LspPosition(2, 8),
            mp_t,
            mp_it,
            mp_int,
            p8_cache,
            base_image=std_img,
            hooks=p8_hooks,
            module_name=String("main_pkg"),
            rctx=p8_rctx,
        ).items.copy()
        var found_fm = False
        for i in range(len(items)):
            if items[i].label == "fire_mod":
                assert_equal(
                    items[i].data_json,
                    String('{"src":"mod","mod":"pkg.fire_mod"}'),
                    String("corrupted fire_mod data_json pass=", pass_i),
                )
                found_fm = True
        assert_true(found_fm, String("missing fire_mod pass=", pass_i))

    # D-M7: import pkg.sub_a as sa must NOT bind pkg.
    var ma_t = parse_source(main_alias_src, PARSE_FULL)
    var ma_int = StringInterner()
    var ma_it = extract_item_tree_from_tree(FileId(UInt32(33)), ma_t, ma_int)
    var pkg_items = compute_completions_with_ctx(
        "/ws2/main_alias.mojo",
        main_alias_src,
        FileLineIndex(main_alias_src),
        LspPosition(2, 8),
        ma_t,
        ma_it,
        ma_int,
        p8_cache,
        base_image=std_img,
        hooks=p8_hooks,
        module_name=String("main_alias"),
        rctx=p8_rctx,
    ).items.copy()
    assert_equal(len(pkg_items), 0, "import pkg.sub_a as sa must not bind pkg.")

    var sa_t = parse_source(main_sa_src, PARSE_FULL)
    var sa_int = StringInterner()
    var sa_it = extract_item_tree_from_tree(FileId(UInt32(34)), sa_t, sa_int)
    var sa_items = compute_completions_with_ctx(
        "/ws2/main_sa.mojo",
        main_sa_src,
        FileLineIndex(main_sa_src),
        LspPosition(2, 7),
        sa_t,
        sa_it,
        sa_int,
        p8_cache,
        base_image=std_img,
        hooks=p8_hooks,
        module_name=String("main_sa"),
        rctx=p8_rctx,
    ).items.copy()
    var saw_sub_fn = False
    for i in range(len(sa_items)):
        if sa_items[i].label == "sub_fn":
            saw_sub_fn = True
    assert_true(saw_sub_fn, "import pkg.sub_a as sa; sa. must yield sub_fn")

    # D-M5: SYMBOL_ORIGIN_BASE re-exports persist on 2nd (cached) completion call.
    if std_img:
        var rx_t = parse_source(main_reexp_src, PARSE_FULL)
        var rx_int = StringInterner()
        var rx_it = extract_item_tree_from_tree(
            FileId(UInt32(35)), rx_t, rx_int
        )
        for pass_i in range(2):
            var rx_items = compute_completions_with_ctx(
                "/ws2/main_reexp.mojo",
                main_reexp_src,
                FileLineIndex(main_reexp_src),
                LspPosition(2, 14),
                rx_t,
                rx_it,
                rx_int,
                p8_cache,
                base_image=std_img,
                hooks=p8_hooks,
                module_name=String("main_reexp"),
                rctx=p8_rctx,
            ).items.copy()
            var saw_dict = False
            var saw_local = False
            for i in range(len(rx_items)):
                if rx_items[i].label == "Dict":
                    saw_dict = True
                if rx_items[i].label == "local_reexp_fn":
                    saw_local = True
            assert_true(
                saw_dict,
                String("Dict re-export missing on pass=", pass_i),
            )
            assert_true(
                saw_local,
                String("local_reexp_fn missing on pass=", pass_i),
            )

    # D-H3 & D-M8: multiline merge (with and without trailing comma), single-line paren merge, alias check.
    var ml_tc_src = (
        "from mod_alpha import (\n    existing,\n)\ndef f():\n    pass\n"
    )
    var ml_tc_li = FileLineIndex(ml_tc_src)
    var ml_tc_eds = List[LspTextEdit]()
    ml_tc_eds.append(
        build_auto_import_edit(
            ml_tc_src, ml_tc_li, String("mod_alpha"), String("new_sym")
        )
    )
    var ml_tc_after = _apply_edits(ml_tc_src, ml_tc_li, ml_tc_eds)
    assert_equal(
        ml_tc_after,
        String(
            "from mod_alpha import (\n    existing,\n    new_sym,\n)\n"
            "def f():\n    pass\n"
        ),
    )

    var ml_ntc_src = (
        "from mod_alpha import (\n    existing\n)\ndef f():\n    pass\n"
    )
    var ml_ntc_li = FileLineIndex(ml_ntc_src)
    var ml_ntc_eds = List[LspTextEdit]()
    ml_ntc_eds.append(
        build_auto_import_edit(
            ml_ntc_src, ml_ntc_li, String("mod_alpha"), String("new_sym")
        )
    )
    var ml_ntc_after = _apply_edits(ml_ntc_src, ml_ntc_li, ml_ntc_eds)
    assert_equal(
        ml_ntc_after,
        String(
            "from mod_alpha import (\n    existing,\n    new_sym\n)\n"
            "def f():\n    pass\n"
        ),
    )

    var sl_paren_src = "from mod_alpha import (existing)\n"
    var sl_paren_li = FileLineIndex(sl_paren_src)
    var sl_paren_eds = List[LspTextEdit]()
    sl_paren_eds.append(
        build_auto_import_edit(
            sl_paren_src, sl_paren_li, String("mod_alpha"), String("new_sym")
        )
    )
    assert_equal(
        _apply_edits(sl_paren_src, sl_paren_li, sl_paren_eds),
        String("from mod_alpha import (existing, new_sym)\n"),
    )

    var alias_src = "from mod_alpha import existing as al\ndef f():\n    pass\n"
    var alias_li = FileLineIndex(alias_src)
    var alias_ed_orig = build_auto_import_edit(
        alias_src, alias_li, String("mod_alpha"), String("existing")
    )
    assert_equal(
        alias_ed_orig.new_text,
        String(", existing"),
        "existing is unbound when imported as al",
    )
    var alias_ed_bound = build_auto_import_edit(
        alias_src, alias_li, String("mod_alpha"), String("al")
    )
    assert_equal(
        alias_ed_bound.new_text,
        String(""),
        "bound alias name 'al' should be treated as already imported",
    )

    # D-M4: triple-quoted @deprecated arg with '(' on its own interior line.
    var dec_src = (
        "@deprecated(\n"
        '    """\n'
        "    some text\n"
        "    (\n"
        "    more text\n"
        '    """,\n'
        "    use=new_fn,\n"
        ")\n"
        "def old_fn():\n"
        "    pass\n"
    )
    var def_off = dec_src.find("def old_fn").value()
    var dmeta = extract_cst_decorator_meta(dec_src, def_off)
    assert_true(
        dmeta.is_deprecated, "triple-quoted '(' must not drop @deprecated"
    )
    assert_equal(dmeta.deprecated_replacement, String("new_fn"))

    # D-M6: refactor.extract rejects aug-assign LHS, for target, and multiline def default.
    var ex_only = List[String]()
    ex_only.append(String(CODE_ACTION_REFACTOR_EXTRACT))
    var bad_ex_src = (
        "def g(\n"
        "    p: Int,\n"
        "    q: Int = a + b,\n"
        "):\n"
        "    var x = 1\n"
        "    x += 2\n"
        "    for i in range(10):\n"
        "        _ = i\n"
    )
    var bex_li = FileLineIndex(bad_ex_src)
    var bex_t = parse_source(bad_ex_src, PARSE_FULL)
    var bex_int = StringInterner()
    var bex_it = extract_item_tree_from_tree(FileId(UInt32(36)), bex_t, bex_int)
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/bex.mojo"),
                bad_ex_src,
                bex_li,
                LspRange(LspPosition(2, 13), LspPosition(2, 18)),
                List[LspDiagnostic](),
                bex_t,
                bex_it,
                bex_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "multiline def default arg must be rejected by refactor.extract",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/bex.mojo"),
                bad_ex_src,
                bex_li,
                LspRange(LspPosition(5, 4), LspPosition(5, 5)),
                List[LspDiagnostic](),
                bex_t,
                bex_it,
                bex_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "augmented assignment LHS must be rejected by refactor.extract",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/bex.mojo"),
                bad_ex_src,
                bex_li,
                LspRange(LspPosition(6, 8), LspPosition(6, 9)),
                List[LspDiagnostic](),
                bex_t,
                bex_it,
                bex_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "for loop binding target must be rejected by refactor.extract",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws/bex.mojo"),
                bad_ex_src,
                bex_li,
                LspRange(LspPosition(5, 9), LspPosition(5, 10)),
                List[LspDiagnostic](),
                bex_t,
                bex_it,
                bex_int,
                only_kinds=ex_only,
            )
        ),
        1,
        "body RHS inside multiline def should remain extractable",
    )

    # D-LM9: resolve_inlay_hint must NOT fall back to unrelated A.set for unknown ExternalB.
    var ext_ih_src = (
        "struct A:\n"
        "    def set(self, val: Int):\n"
        "        pass\n"
        "def caller(b: ExternalB):\n"
        "    b.set(42)\n"
    )
    var ext_ih_li = FileLineIndex(ext_ih_src)
    var ext_ih_t = parse_source(ext_ih_src, PARSE_FULL)
    var ext_ih_int = StringInterner()
    var ext_ih_it = extract_item_tree_from_tree(
        FileId(UInt32(37)), ext_ih_t, ext_ih_int
    )
    var ext_hint = LspInlayHint(
        LspPosition(4, 10),
        String("val: "),
        kind=2,
        data_json=String(
            '{"kind":"param","callee":"set","recv":"b","param":"val","uri":"file:///ws/ext.mojo"}'
        ),
    )
    var ext_resolved = resolve_inlay_hint(
        ext_hint,
        ext_ih_src,
        ext_ih_li,
        ext_ih_t,
        ext_ih_it,
        ext_ih_int,
        String("file:///ws/ext.mojo"),
        base_image=std_img,
    )
    var jumped_wrong = False
    if len(ext_resolved.label_parts) > 0:
        if Bool(ext_resolved.label_parts[0].location):
            jumped_wrong = True
    assert_false(
        jumped_wrong,
        "resolve_inlay_hint must not fall back to A.set/stdlib for ExternalB",
    )


def test_wave4_ws_d_regressions() raises:
    # Fix #2: pure SYMBOL_ORIGIN_BASE re-export module invalidation on edit.
    var std_opt = discover_std_mojoc_path(List[String](), "", "")
    var std_img: Optional[FrozenBaseImage] = None
    if case .some(std_p) = std_opt:
        var loaded = load_or_build_base_image_at_path(
            std_p, default_cache_dir(), False, CancelToken.none()
        )
        if loaded.error_message.byte_length() == 0 and loaded.image:
            std_img = loaded.image.copy()
    if std_img:
        var bo_mem = InMemoryFileSystem(working_dir="/ws4")
        bo_mem.write_file(
            "/ws4/mod_base_only.mojo", "from std.collections import Dict\n"
        )
        var main_bo_src = "import mod_base_only\ndef f():\n    mod_base_only.\n"
        bo_mem.write_file("/ws4/main_bo.mojo", main_bo_src)
        var bo_roots = List[String]()
        bo_roots.append(String("/ws4"))
        var bo_rctx = ResolverContext(
            VfsStore.in_memory(bo_mem^),
            base_image=std_img,
            include_roots=bo_roots.copy(),
            working_dir="/ws4",
        )
        var bo_fid = bo_rctx.state.vfs.open_overlay(
            "/ws4/mod_base_only.mojo", "from std.collections import Dict\n"
        )
        var bo_cache = CompletionCache()
        var bo_hooks = CompletionHooks(
            snippet_support=False, postfix=False, auto_import=False
        )
        bo_hooks.include_roots = bo_roots.copy()
        var bo_t = parse_source(main_bo_src, PARSE_FULL)
        var bo_int = StringInterner()
        var bo_it = extract_item_tree_from_tree(
            FileId(UInt32(41)), bo_t, bo_int
        )
        for pass_i in range(2):
            var items = compute_completions_with_ctx(
                "/ws4/main_bo.mojo",
                main_bo_src,
                FileLineIndex(main_bo_src),
                LspPosition(2, 18),
                bo_t,
                bo_it,
                bo_int,
                bo_cache,
                base_image=std_img,
                hooks=bo_hooks,
                module_name=String("main_bo"),
                rctx=bo_rctx,
            ).items.copy()
            var saw_dict = False
            var saw_set = False
            for i in range(len(items)):
                if items[i].label == "Dict":
                    saw_dict = True
                elif items[i].label == "Set":
                    saw_set = True
            assert_true(saw_dict, String("missing Dict on pass=", pass_i))
            assert_false(saw_set, String("unexpected Set on pass=", pass_i))
        # Edit pure base re-export module and verify automatic version-based invalidation.
        # Uses `Set as S` because Layer 6 `resolver.mojo:266-267` (`_hash_parsed_imports`)
        # XOR-cancels `source_name ^ alias_name` when unaliased (`Dict`/`Set`), causing
        # `module_scope` early cutoff (out of scope for Layer 15).
        var upd_ok = bo_rctx.state.vfs.update_overlay(
            bo_fid, "from std.collections import Set as S\n"
        )
        assert_true(upd_ok, "expected update_overlay to succeed")
        var after_items = compute_completions_with_ctx(
            "/ws4/main_bo.mojo",
            main_bo_src,
            FileLineIndex(main_bo_src),
            LspPosition(2, 18),
            bo_t,
            bo_it,
            bo_int,
            bo_cache,
            base_image=std_img,
            hooks=bo_hooks,
            module_name=String("main_bo"),
            rctx=bo_rctx,
        ).items.copy()
        var saw_dict2 = False
        var saw_set2 = False
        for i in range(len(after_items)):
            if after_items[i].label == "Dict":
                saw_dict2 = True
            elif after_items[i].label == "S":
                saw_set2 = True
        assert_true(saw_set2, "edited pure base re-export module must yield S")
        assert_false(
            saw_dict2, "edited pure base re-export module must drop stale Dict"
        )
        assert_equal(len(bo_cache._imported_members), 1)
        bo_cache.invalidate_imported_for_file(bo_fid)
        assert_equal(
            len(bo_cache._imported_members),
            0,
            "invalidate_imported_for_file must drop pure base re-export entry",
        )

    # Fix #3: comment containing triple quotes inside multiline decorator args.
    var cmt_dec_src = (
        "@deprecated(\n"
        '    # comment """\n'
        '    "old",\n'
        "    use=new_api,\n"
        ")\n"
        "def old_cmt():\n"
        "    pass\n"
    )
    var cmt_meta = extract_cst_decorator_meta(
        cmt_dec_src, cmt_dec_src.find("def old_cmt").value()
    )
    assert_true(
        cmt_meta.is_deprecated, "comment with triple quotes must keep decorator"
    )
    assert_equal(cmt_meta.deprecated_replacement, String("new_api"))

    # Fix #4: compact multiline triple-quoted @deprecated & non-decorator isolation.
    var dq_cmp_src = (
        '@deprecated("""line 1\n(\nline 3""")\ndef f_dq():\n    pass\n'
    )
    var dq_meta = extract_cst_decorator_meta(
        dq_cmp_src, dq_cmp_src.find("def f_dq").value()
    )
    assert_true(dq_meta.is_deprecated, "compact dq multiline @deprecated")

    var sq_cmp_src = (
        "@deprecated('''line 1\n(\nline 3''')\ndef f_sq():\n    pass\n"
    )
    var sq_meta = extract_cst_decorator_meta(
        sq_cmp_src, sq_cmp_src.find("def f_sq").value()
    )
    assert_true(sq_meta.is_deprecated, "compact sq multiline @deprecated")

    var iso1_src = (
        '@deprecated("old")\n'
        "def g1():\n"
        "    pass\n"
        'var s = """a\n'
        'b"""\n'
        "def f_iso1():\n"
        "    pass\n"
    )
    var iso1_meta = extract_cst_decorator_meta(
        iso1_src, iso1_src.find("def f_iso1").value()
    )
    assert_false(
        iso1_meta.is_deprecated,
        "non-decorator triple-quoted var must not leak @deprecated",
    )

    var iso2_src = (
        '@deprecated("old")\n'
        "def g2():\n"
        "    pass\n"
        'var x = foo("""a\n'
        'b""")\n'
        "def f_iso2():\n"
        "    pass\n"
    )
    var iso2_meta = extract_cst_decorator_meta(
        iso2_src, iso2_src.find("def f_iso2").value()
    )
    assert_false(
        iso2_meta.is_deprecated,
        "non-decorator triple-quoted call must not leak @deprecated",
    )

    # Fix #5: triple-quoted string with unescaped quote + '(' in receiver extraction.
    var pf_cache = CompletionCache()
    var pf_hooks = CompletionHooks(
        snippet_support=False, postfix=True, auto_import=False
    )
    var tq_cases = List[String]()
    tq_cases.append(String('def f():\n    foo("""a"(b""").var\n'))
    tq_cases.append(String('def f():\n    foo("""a\\"""").var\n'))
    tq_cases.append(String('def f():\n    foo("""a\\\\""").var\n'))
    tq_cases.append(String("def f():\n    foo('''a'(b''').var\n"))
    tq_cases.append(String('def f():\n    foo("""a"(b""", \'c(d\').var\n'))
    for ci in range(len(tq_cases)):
        ref csrc = tq_cases[ci]
        var cli = FileLineIndex(csrc)
        var ct = parse_source(csrc, PARSE_FULL)
        var cint = StringInterner()
        var cit = extract_item_tree_from_tree(FileId(UInt32(42 + ci)), ct, cint)
        var end_col = (
            csrc.find(".var").value() + 4 - (csrc.find("\n").value() + 1)
        )
        var items = compute_completions(
            String("/ws4/tq_pf.mojo"),
            csrc,
            cli,
            LspPosition(1, UInt32(end_col)),
            ct,
            cit,
            cint,
            pf_cache,
            base_image=None,
            hooks=pf_hooks,
        ).items.copy()
        var saw_var = False
        for i in range(len(items)):
            if items[i].label == "var":
                saw_var = True
        assert_true(saw_var, String("postfix .var failed for case: ", csrc))

    var tq_ret_src = 'def f():\n    return foo("""a"(b""").var\n'
    var tq_ret_t = parse_source(tq_ret_src, PARSE_FULL)
    var tq_ret_int = StringInterner()
    var tq_ret_it = extract_item_tree_from_tree(
        FileId(UInt32(48)), tq_ret_t, tq_ret_int
    )
    var tq_ret_items = compute_completions(
        String("/ws4/tq_ret.mojo"),
        tq_ret_src,
        FileLineIndex(tq_ret_src),
        LspPosition(1, 30),
        tq_ret_t,
        tq_ret_it,
        tq_ret_int,
        pf_cache,
        base_image=None,
        hooks=pf_hooks,
    ).items.copy()
    var saw_ret_var = False
    for i in range(len(tq_ret_items)):
        if tq_ret_items[i].label == "var":
            assert_equal(
                tq_ret_items[i].insert_text,
                String('var x = foo("""a"(b""")'),
            )
            saw_ret_var = True
    assert_true(saw_ret_var, 'return foo("""a"(b""").var must emit .var')

    var tq_dot_src = (
        "struct Foo:\n    var x: Int\ndef foo(s: String) -> Foo:\n    return"
        ' Foo(1)\ndef f():\n    foo("""a"(b""").\n'
    )
    var tq_dot_li = FileLineIndex(tq_dot_src)
    var tq_dot_t = parse_source(tq_dot_src, PARSE_FULL)
    var tq_dot_int = StringInterner()
    var tq_dot_it = extract_item_tree_from_tree(
        FileId(UInt32(49)), tq_dot_t, tq_dot_int
    )
    var tq_dot_items = compute_completions(
        String("/ws4/tq_dot.mojo"),
        tq_dot_src,
        tq_dot_li,
        LspPosition(5, 20),
        tq_dot_t,
        tq_dot_it,
        tq_dot_int,
        pf_cache,
        base_image=None,
        hooks=CompletionHooks(
            snippet_support=False, postfix=False, auto_import=False
        ),
    ).items.copy()
    var saw_x_mem = False
    for i in range(len(tq_dot_items)):
        if tq_dot_items[i].label == "x":
            saw_x_mem = True
    assert_true(saw_x_mem, 'foo("""a"(b"""). must yield member x')

    # Fix #6: multiline for (...) in ... binding target tuple rejected; iterable & body accepted.
    var ex_only = List[String]()
    ex_only.append(String(CODE_ACTION_REFACTOR_EXTRACT))
    var ml_for_src = (
        "def h(pairs: List[Tuple[Int, Int]], a: Int, b: Int):\n"
        "    for (\n"
        "        m,\n"
        "        n,\n"
        "    ) in pairs:\n"
        "        _ = m\n"
        "    for (\n"
        "        (p, q),\n"
        "        r,\n"
        "    ) in (\n"
        "        pairs,\n"
        "    ):\n"
        "        _ = p\n"
        "    for x in (\n"
        "        a + b,\n"
        "    ):\n"
        "        var y = foo(\n"
        "            a + b,\n"
        "        )\n"
    )
    var mfl_li = FileLineIndex(ml_for_src)
    var mfl_t = parse_source(ml_for_src, PARSE_FULL)
    var mfl_int = StringInterner()
    var mfl_it = extract_item_tree_from_tree(FileId(UInt32(50)), mfl_t, mfl_int)
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws4/mlf.mojo"),
                ml_for_src,
                mfl_li,
                LspRange(LspPosition(2, 8), LspPosition(2, 9)),
                List[LspDiagnostic](),
                mfl_t,
                mfl_it,
                mfl_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "multiline for tuple target m must be rejected",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws4/mlf.mojo"),
                ml_for_src,
                mfl_li,
                LspRange(LspPosition(7, 9), LspPosition(7, 10)),
                List[LspDiagnostic](),
                mfl_t,
                mfl_it,
                mfl_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "nested multiline for tuple target p must be rejected",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws4/mlf.mojo"),
                ml_for_src,
                mfl_li,
                LspRange(LspPosition(10, 8), LspPosition(10, 13)),
                List[LspDiagnostic](),
                mfl_t,
                mfl_it,
                mfl_int,
                only_kinds=ex_only,
            )
        ),
        1,
        "multiline for iterable pairs after tuple target must be extractable",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws4/mlf.mojo"),
                ml_for_src,
                mfl_li,
                LspRange(LspPosition(14, 8), LspPosition(14, 13)),
                List[LspDiagnostic](),
                mfl_t,
                mfl_it,
                mfl_int,
                only_kinds=ex_only,
            )
        ),
        1,
        "multiline for iterable a + b must be extractable",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///ws4/mlf.mojo"),
                ml_for_src,
                mfl_li,
                LspRange(LspPosition(17, 12), LspPosition(17, 17)),
                List[LspDiagnostic](),
                mfl_t,
                mfl_it,
                mfl_int,
                only_kinds=ex_only,
            )
        ),
        1,
        "normal multiline call arg in body must be extractable",
    )

    # Fix #7: whitespace-delimited 'as' (tab, mixed, newline) in _import_list_contains_symbol.
    var tab_as_src = (
        "from mod_alpha import existing\tas\tal\ndef f():\n    pass\n"
    )
    var tab_as_li = FileLineIndex(tab_as_src)
    assert_equal(
        build_auto_import_edit(
            tab_as_src, tab_as_li, String("mod_alpha"), String("al")
        ).new_text,
        String(""),
        "tab-separated alias 'al' must be recognized as bound",
    )
    assert_equal(
        build_auto_import_edit(
            tab_as_src, tab_as_li, String("mod_alpha"), String("existing")
        ).new_text,
        String(", existing"),
        "existing must be unbound when tab-aliased as al",
    )
    var mix_as_src = (
        "from mod_alpha import existing  as\tal\ndef f():\n    pass\n"
    )
    var mix_as_li = FileLineIndex(mix_as_src)
    assert_equal(
        build_auto_import_edit(
            mix_as_src, mix_as_li, String("mod_alpha"), String("al")
        ).new_text,
        String(""),
    )
    var nl_as_src = (
        "from mod_alpha import (\n    existing\n    as\n    al,\n)\n"
        "def f():\n    pass\n"
    )
    var nl_as_li = FileLineIndex(nl_as_src)
    assert_equal(
        build_auto_import_edit(
            nl_as_src, nl_as_li, String("mod_alpha"), String("al")
        ).new_text,
        String(""),
        "newline-separated alias 'al' must be recognized as bound",
    )
    var ident_as_src = (
        "from mod_alpha import class_as_foo, has, as_val\ndef f():\n    pass\n"
    )
    var ident_as_li = FileLineIndex(ident_as_src)
    assert_equal(
        build_auto_import_edit(
            ident_as_src,
            ident_as_li,
            String("mod_alpha"),
            String("class_as_foo"),
        ).new_text,
        String(""),
    )
    assert_equal(
        build_auto_import_edit(
            ident_as_src, ident_as_li, String("mod_alpha"), String("has")
        ).new_text,
        String(""),
    )
    assert_equal(
        build_auto_import_edit(
            ident_as_src, ident_as_li, String("mod_alpha"), String("as_val")
        ).new_text,
        String(""),
    )
    assert_equal(
        build_auto_import_edit(
            ident_as_src, ident_as_li, String("mod_alpha"), String("foo")
        ).new_text,
        String(", foo"),
    )


def test_wave4_closure_ws_d() raises:
    # W4-D1: chained pure SYMBOL_ORIGIN_BASE re-export (`sub_base -> mid_reexp -> main_c`).
    var std_opt = discover_std_mojoc_path(List[String](), "", "")
    var std_img: Optional[FrozenBaseImage] = None
    if case .some(std_p) = std_opt:
        var loaded = load_or_build_base_image_at_path(
            std_p, default_cache_dir(), False, CancelToken.none()
        )
        if loaded.error_message.byte_length() == 0 and loaded.image:
            std_img = loaded.image.copy()
    if std_img:
        var ch_mem = InMemoryFileSystem(working_dir="/wsd4")
        ch_mem.write_file(
            "/wsd4/sub_base.mojo", "from std.collections import Dict\n"
        )
        ch_mem.write_file(
            "/wsd4/mid_reexp.mojo", "from sub_base import Dict as D\n"
        )
        var main_c_src = "import mid_reexp\ndef f():\n    mid_reexp.\n"
        ch_mem.write_file("/wsd4/main_c.mojo", main_c_src)
        var ch_roots = List[String]()
        ch_roots.append(String("/wsd4"))
        var ch_rctx = ResolverContext(
            VfsStore.in_memory(ch_mem^),
            base_image=std_img,
            include_roots=ch_roots.copy(),
            working_dir="/wsd4",
        )
        var fid_sub = ch_rctx.state.vfs.open_overlay(
            "/wsd4/sub_base.mojo", "from std.collections import Dict\n"
        )
        var ch_cache = CompletionCache()
        var ch_hooks = CompletionHooks(
            snippet_support=False, postfix=False, auto_import=False
        )
        ch_hooks.include_roots = ch_roots.copy()
        var ch_t = parse_source(main_c_src, PARSE_FULL)
        var ch_int = StringInterner()
        var ch_it = extract_item_tree_from_tree(
            FileId(UInt32(61)), ch_t, ch_int
        )
        var before_items = compute_completions_with_ctx(
            "/wsd4/main_c.mojo",
            main_c_src,
            FileLineIndex(main_c_src),
            LspPosition(2, 14),
            ch_t,
            ch_it,
            ch_int,
            ch_cache,
            base_image=std_img,
            hooks=ch_hooks,
            module_name=String("main_c"),
            rctx=ch_rctx,
        ).items.copy()
        var saw_d_before = False
        for i in range(len(before_items)):
            if before_items[i].label == "D":
                saw_d_before = True
        assert_true(saw_d_before, "W4-D1: expected D before editing sub_base")
        assert_equal(len(ch_cache._imported_members), 1)

        var upd_sub = ch_rctx.state.vfs.update_overlay(
            fid_sub, "from std.collections import List as L\n"
        )
        assert_true(upd_sub, "W4-D1: update_overlay on sub_base failed")
        var after_items = compute_completions_with_ctx(
            "/wsd4/main_c.mojo",
            main_c_src,
            FileLineIndex(main_c_src),
            LspPosition(2, 14),
            ch_t,
            ch_it,
            ch_int,
            ch_cache,
            base_image=std_img,
            hooks=ch_hooks,
            module_name=String("main_c"),
            rctx=ch_rctx,
        ).items.copy()
        var saw_d_after = False
        for i in range(len(after_items)):
            if after_items[i].label == "D":
                saw_d_after = True
        assert_false(
            saw_d_after,
            "W4-D1: stale D must drop after editing transitive sub_base",
        )
        assert_equal(len(ch_cache._imported_members), 1)
        ch_cache.invalidate_imported_for_file(fid_sub)
        assert_equal(
            len(ch_cache._imported_members),
            0,
            "W4-D1: invalidate_imported_for_file(fid_sub) must evict mid_reexp",
        )

    # W4-D2: trailing `# """`, `# '''`, `use=new_api,  # """`, `'"""'`, `"'''"`.
    var w4_d2_cases = List[Tuple[String, String, String]]()
    w4_d2_cases.append(
        (
            String("trail_cmt_dq_msg"),
            String(
                '@deprecated(\n    "old",  # avoid """ here\n'
                "    use=new_api,\n)\ndef f():\n    pass\n"
            ),
            String("new_api"),
        )
    )
    w4_d2_cases.append(
        (
            String("trail_cmt_sq_msg"),
            String(
                "@deprecated(\n    \"old\",  # avoid ''' here\n"
                "    use=new_api,\n)\ndef f():\n    pass\n"
            ),
            String("new_api"),
        )
    )
    w4_d2_cases.append(
        (
            String("trail_cmt_dq_use"),
            String(
                '@deprecated(\n    "old",\n'
                '    use=new_api,  # """\n)\ndef f():\n    pass\n'
            ),
            String("new_api"),
        )
    )
    w4_d2_cases.append(
        (
            String("sq_holding_dq_triple"),
            String(
                '@deprecated(\n    \'"""\',\n'
                "    use=new_api,\n)\ndef f():\n    pass\n"
            ),
            String("new_api"),
        )
    )
    w4_d2_cases.append(
        (
            String("dq_holding_sq_triple"),
            String(
                "@deprecated(\n    \"'''\",\n"
                "    use=new_api,\n)\ndef f():\n    pass\n"
            ),
            String("new_api"),
        )
    )
    for di in range(len(w4_d2_cases)):
        var label = w4_d2_cases[di][0]
        var dsrc = w4_d2_cases[di][1]
        var exp_use = w4_d2_cases[di][2]
        var meta = extract_cst_decorator_meta(dsrc, dsrc.find("def f").value())
        assert_true(meta.is_deprecated, String("W4-D2 failed: ", label))
        assert_equal(meta.deprecated_replacement, exp_use)

    # W4-D3a: single-line triple-quoted string containing `):` in multiline `def` header.
    var ex_only = List[String]()
    ex_only.append(String(CODE_ACTION_REFACTOR_EXTRACT))
    var d3a_src = (
        "def g(\n"
        '    s: String = """a):""",\n'
        "    x: Int = 1 + 2,\n"
        "):\n"
        "    _ = s\n"
        "    _ = x\n"
    )
    var d3a_t = parse_source(d3a_src, PARSE_FULL)
    var d3a_int = StringInterner()
    var d3a_it = extract_item_tree_from_tree(FileId(UInt32(62)), d3a_t, d3a_int)
    assert_equal(
        len(
            compute_code_actions(
                String("file:///wsd4/d3a.mojo"),
                d3a_src,
                FileLineIndex(d3a_src),
                LspRange(LspPosition(2, 13), LspPosition(2, 18)),
                List[LspDiagnostic](),
                d3a_t,
                d3a_it,
                d3a_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "W4-D3a: default arg 1 + 2 after triple-quoted ): must be rejected",
    )

    # W4-D3b: backslash-continued `for \` binding target + trailing `# comment \` must not bleed.
    var d3b_src = (
        "def g(pairs: List[Tuple[Int, Int]]):\n"
        "    for \\\n"
        "        m, n in pairs:\n"
        "        _ = m\n"
        "    var y = 0  # comment \\\n"
        "    for (\n"
        "        p,\n"
        "        q,\n"
        "    ) in pairs:\n"
        "        _ = 1 + 2\n"
    )
    var d3b_t = parse_source(d3b_src, PARSE_FULL)
    var d3b_int = StringInterner()
    var d3b_it = extract_item_tree_from_tree(FileId(UInt32(63)), d3b_t, d3b_int)
    var d3b_li = FileLineIndex(d3b_src)
    assert_equal(
        len(
            compute_code_actions(
                String("file:///wsd4/d3b.mojo"),
                d3b_src,
                d3b_li,
                LspRange(LspPosition(2, 8), LspPosition(2, 9)),
                List[LspDiagnostic](),
                d3b_t,
                d3b_it,
                d3b_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "W4-D3b: backslash-continued for target m must be rejected",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///wsd4/d3b.mojo"),
                d3b_src,
                d3b_li,
                LspRange(LspPosition(6, 8), LspPosition(6, 9)),
                List[LspDiagnostic](),
                d3b_t,
                d3b_it,
                d3b_int,
                only_kinds=ex_only,
            )
        ),
        0,
        "W4-D3b: # comment \\ must not break multiline for target p detection",
    )
    assert_equal(
        len(
            compute_code_actions(
                String("file:///wsd4/d3b.mojo"),
                d3b_src,
                d3b_li,
                LspRange(LspPosition(9, 12), LspPosition(9, 17)),
                List[LspDiagnostic](),
                d3b_t,
                d3b_it,
                d3b_int,
                only_kinds=ex_only,
            )
        ),
        1,
        (
            "W4-D3b: body expr 1 + 2 inside loop after # comment \\ must be"
            " extractable"
        ),
    )


def test_wave6_closure_ws_d() raises:
    # All 7 closing-line prose bugs (W5-D2) + multiline edge cases.
    var ml_cases = List[Tuple[String, String]]()
    ml_cases.append(
        (
            String("ml_it_s_dq"),
            String(
                '@deprecated(\n    """line 1\nit\'s """\n)\ndef f():\n   '
                " pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_it_s_dq_trail_cmt"),
            String(
                '@deprecated(\n    """line 1\nit\'s """  # comment\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_it_s_dq_no_space"),
            String(
                '@deprecated(\n    """line 1\nit\'s"""\n)\ndef f():\n    pass\n'
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_hash_cmt_dq"),
            String(
                '@deprecated(\n    """line 1\n# comment inside """\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_foo_hash_dq"),
            String(
                '@deprecated(\n    """line 1\nfoo # """\n)\ndef f():\n   '
                " pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_dont_stop_dq"),
            String(
                '@deprecated(\n    """line 1\ndon\'t stop "here" """\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_see_quote_dq"),
            String(
                '@deprecated(\n    """line 1\nsee "foo"""\n)\ndef f():\n   '
                " pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_close_trail_sq_cmt"),
            String(
                '@deprecated(\n    """line 1\nline 2"""  # \'\'\'\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_esc_bs_close"),
            String('@deprecated(\n    """a\\\\"""\n)\ndef f():\n    pass\n'),
        )
    )
    ml_cases.append(
        (
            String("ml_two_spans"),
            String(
                '@deprecated(\n    """a\nb""" + """c\nd"""\n)\ndef f():\n   '
                " pass\n"
            ),
        )
    )
    ml_cases.append(
        (
            String("ml_single_line_open_close"),
            String('@deprecated("""line 1\nit\'s """)\ndef f():\n    pass\n'),
        )
    )
    ml_cases.append(
        (
            String("ml_opp_tq_inside"),
            String(
                '@deprecated(\n    """a\nb\'\'\'\n"""\n)\ndef f():\n    pass\n'
            ),
        )
    )
    for i in range(len(ml_cases)):
        var label = ml_cases[i][0]
        var dsrc = ml_cases[i][1]
        var meta = extract_cst_decorator_meta(dsrc, dsrc.find("def f").value())
        assert_true(meta.is_deprecated, String("W6-D2 failed: ", label))

    # Closed single-line triple-quoted args (reviewer_m23_w5_2 Finding 1).
    var sl_cases = List[Tuple[String, String]]()
    sl_cases.append(
        (
            String("sl_dont_stop"),
            String(
                '@deprecated(\n    """don\'t stop""",\n    use=new_api,\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    sl_cases.append(
        (
            String("sl_see_hash"),
            String(
                '@deprecated(\n    """see #123""",\n    use=new_api,\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    sl_cases.append(
        (
            String("sl_say_hi"),
            String(
                '@deprecated(\n    """say "hi""",\n    use=new_api,\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    sl_cases.append(
        (
            String("sl_opp_triple"),
            String(
                '@deprecated(\n    """a \'\'\' b""",\n    use=new_api,\n)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    for i in range(len(sl_cases)):
        var label = sl_cases[i][0]
        var dsrc = sl_cases[i][1]
        var meta = extract_cst_decorator_meta(dsrc, dsrc.find("def f").value())
        assert_true(meta.is_deprecated, String("W6-D2 sl failed: ", label))
        assert_equal(meta.deprecated_replacement, String("new_api"))

    # Non-decorator isolation through multiline strings.
    var iso_cases = List[Tuple[String, String]]()
    iso_cases.append(
        (
            String("iso_var_ml"),
            String(
                '@deprecated("old")\nvar y = """line 1\nline 2"""\ndef f():\n  '
                "  pass\n"
            ),
        )
    )
    iso_cases.append(
        (
            String("iso_call_ml"),
            String(
                '@deprecated("old")\nvar y = foo("""line 1\nit\'s """)\ndef'
                " f():\n    pass\n"
            ),
        )
    )
    iso_cases.append(
        (
            String("iso_paren_ml"),
            String(
                '@deprecated("old")\nvar y = """line 1\nline 2""" + (\n   '
                ' "x"\n)\ndef f():\n    pass\n'
            ),
        )
    )
    for i in range(len(iso_cases)):
        var label = iso_cases[i][0]
        var dsrc = iso_cases[i][1]
        var meta = extract_cst_decorator_meta(dsrc, dsrc.find("def f").value())
        assert_false(
            meta.is_deprecated, String("W6-D2 isolation leak: ", label)
        )


def main() raises:
    var runner = TestRunner("lsp_ws_d")
    runner.run(
        "p8_workspace_module_alias_and_dotted_completion",
        test_p8_workspace_module_alias_and_dotted_completion,
    )
    runner.run(
        "completion_snippets_and_open_paren_skip",
        test_completion_snippets_and_open_paren_skip,
    )
    runner.run("completion_postfix_all_six", test_completion_postfix_all_six)
    runner.run(
        "completion_auto_import_bounded_and_merge",
        test_completion_auto_import_bounded_and_merge,
    )
    runner.run(
        "completion_fuzzy_ranking_and_toggle",
        test_completion_fuzzy_ranking_and_toggle,
    )
    runner.run(
        "completion_deprecated_tag_and_resolve_parity",
        test_completion_deprecated_tag_and_resolve_parity,
    )
    runner.run(
        "code_action_organize_imports", test_code_action_organize_imports
    )
    runner.run(
        "code_action_auto_import_and_trait_methods",
        test_code_action_auto_import_and_trait_methods,
    )
    runner.run(
        "code_action_rewrite_extract_and_fix_all",
        test_code_action_rewrite_extract_and_fix_all,
    )
    runner.run(
        "inlay_hints_multiline_chained_ownership_and_resolve",
        test_inlay_hints_multiline_chained_ownership_and_resolve,
    )
    runner.run(
        "diag_tags_and_unused_symbol_diagnostics",
        test_diag_tags_and_unused_symbol_diagnostics,
    )
    runner.run(
        "sig_help_unicode_offsets_and_duplicate_names",
        test_sig_help_unicode_offsets_and_duplicate_names,
    )
    runner.run("wave1_ws_d_regressions", test_wave1_ws_d_regressions)
    runner.run("wave2_ws_d_regressions", test_wave2_ws_d_regressions)
    runner.run("wave4_ws_d_regressions", test_wave4_ws_d_regressions)
    runner.run("wave4_closure_ws_d", test_wave4_closure_ws_d)
    runner.run("wave6_closure_ws_d", test_wave6_closure_ws_d)
    runner.finish()
