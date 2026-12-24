"""Unit & concurrency tests for `mo_v4.engine.indices`.

Covers:
- `SpatialSpanIndex`: laminar nesting invariants, O(log N + depth) lookup,
  trailing-edge cursor queries, partial `foo.` / bare `.` zero-width spans,
  `foo.bar()` method member attribution, and `TypedBody` entry merging.
- `FileSymbolIndex`: `ItemTree` + lossless CST symbol/ref extraction (defs,
  idents, members, calls, kwargs, imports, params, locals, write tracking,
  comment/string ignoring, hash-consed duplicate siblings, and `TypedBody` hooks).
- `WorkspaceMentionIndex`: updates/stale-pruning/removals, set queries,
  `perno.ComputePool` concurrent MT reads & writes, and `MOV4IDX1` atomic disk
  persistence round-trip + exhaustive corruption rejection.
"""

from std.atomic import Atomic
from std.collections import List, Optional
from std.ffi import c_int, external_call
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os.path import exists, isfile
from std.sys import inlined_assembly
from std.time import perf_counter_ns

from mo_v4.base import (
    DeclId,
    FileId,
    INVALID_RAW_ID,
    StringInterner,
    SymId,
    TypeId,
    hash128,
)
from mo_v4.engine.indices import (
    FileSymbolIndex,
    MENTION_INDEX_HEADER_SIZE,
    RawSpanInput,
    SPAN_FLAG_IS_MISSING,
    SPAN_FLAG_PARTIAL_DOT,
    SpatialSpanIndex,
    SpanEntry,
    SpanKind,
    SymbolRefKind,
    TypedBodyRefInput,
    WorkspaceMentionIndex,
    extract_mentioned_names_from_source,
)
from mo_v4.mojoc_base import atomic_write_file, ensure_dir_all, posix_getpid
from mo_v4.syntax import (
    ItemKind,
    PARSE_FULL,
    Visibility,
    extract_item_tree_from_tree,
    parse_source,
)
from perno import ComputePool
from perno.spi import compute_pool_config

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)


@inline(.always)
def _keep_alive[T: AnyType](p: MutPointer[T, MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](MutOpaquePointer[MutUnsafeUntrackedOrigin](unsafe_from_address=Int(p)))


def _put_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


def _put_u64_le(mut buf: List[UInt8], v: UInt64):
    _put_u32_le(buf, UInt32(v & 0xFFFF_FFFF))
    _put_u32_le(buf, UInt32(v >> 32))


def _write_u32_at(mut buf: List[UInt8], off: Int, v: UInt32):
    buf[off] = UInt8(v & 0xFF)
    buf[off + 1] = UInt8((v >> 8) & 0xFF)
    buf[off + 2] = UInt8((v >> 16) & 0xFF)
    buf[off + 3] = UInt8((v >> 24) & 0xFF)


def _write_u64_at(mut buf: List[UInt8], off: Int, v: UInt64):
    _write_u32_at(buf, off, UInt32(v & 0xFFFF_FFFF))
    _write_u32_at(buf, off + 4, UInt32(v >> 32))


def _craft_mov4idx1(
    var payload: List[UInt8],
    file_count: UInt32,
    name_count: UInt32,
    total_postings: UInt32,
    flags: UInt32 = 0,
    version: UInt32 = 1,
) -> List[UInt8]:
    var h = hash128(Span(payload))
    var out = List[UInt8](capacity=MENTION_INDEX_HEADER_SIZE + len(payload))
    var magic = String("MOV4IDX1")
    var mb = magic.as_bytes()
    for i in range(8):
        out.append(mb[i])
    _put_u32_le(out, version)
    _put_u32_le(out, flags)
    _put_u32_le(out, file_count)
    _put_u32_le(out, name_count)
    _put_u32_le(out, UInt32(len(payload)))
    _put_u32_le(out, total_postings)
    _put_u64_le(out, h[0])
    _put_u64_le(out, h[1])
    for i in range(len(payload)):
        out.append(payload[i])
    return out^


def _find_substr(hay: String, needle: String, start: Int = 0) raises -> UInt32:
    var hb = hay.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return UInt32(start)
    for i in range(start, len(hb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return UInt32(i)
    raise Error(t"substring not found: {needle}")


def _remove_file_if_exists(path: String):
    var p = path
    _ = external_call["unlink", c_int](p.as_c_string_span())


def _rmdir_if_exists(path: String):
    var p = path
    _ = external_call["rmdir", c_int](p.as_c_string_span())


# ===-----------------------------------------------------------------------===#
# 1. SpatialSpanIndex tests
# ===-----------------------------------------------------------------------===#


def test_spatial_laminar_nesting_and_lookup() raises:
    var raw = List[RawSpanInput]()
    # Intentionally insert out of order to verify deterministic sort + stack parenting.
    raw.append(RawSpanInput(30, 40, SpanKind.TOKEN, payload_a=4))
    raw.append(RawSpanInput(0, 100, SpanKind.FILE, payload_a=1))
    raw.append(RawSpanInput(60, 75, SpanKind.STMT, payload_a=5))
    raw.append(RawSpanInput(10, 80, SpanKind.DECL, payload_a=2))
    raw.append(RawSpanInput(20, 50, SpanKind.EXPR, payload_a=3))
    # Same span tie-break: TYPED_EXPR ranks inner to TOKEN.
    raw.append(
        RawSpanInput(
            30,
            40,
            SpanKind.TYPED_EXPR,
            type_id=TypeId(77),
            decl_id=DeclId(88),
        )
    )

    var idx = SpatialSpanIndex.build_from_entries(FileId(1), raw)
    assert_true(idx.is_laminar(), "index must satisfy laminar invariants")
    assert_equal(idx.count(), 6)

    # Inside innermost span [30, 40) -> TYPED_EXPR wins.
    var hit35 = idx.lookup_at(35).value()
    assert_equal(hit35.kind, SpanKind.TYPED_EXPR)
    assert_equal(hit35.type_id, TypeId(77))
    assert_equal(hit35.decl_id, DeclId(88))

    # Full chain innermost -> outermost: TYPED_EXPR -> TOKEN -> EXPR -> DECL -> FILE.
    var chain = idx.stack_at(35)
    assert_equal(len(chain), 5)
    assert_equal(idx.entries[Int(chain[0])].kind, SpanKind.TYPED_EXPR)
    assert_equal(idx.entries[Int(chain[1])].kind, SpanKind.TOKEN)
    assert_equal(idx.entries[Int(chain[2])].kind, SpanKind.EXPR)
    assert_equal(idx.entries[Int(chain[3])].kind, SpanKind.DECL)
    assert_equal(idx.entries[Int(chain[4])].kind, SpanKind.FILE)

    # Trailing-edge at 40 hits [30, 40) TYPED_EXPR rather than wider [20, 50) EXPR.
    assert_equal(idx.lookup_at(40, trailing_edge=True).value().kind, SpanKind.TYPED_EXPR)
    assert_equal(idx.lookup_at(40, trailing_edge=False).value().kind, SpanKind.EXPR)

    # Sibling [60, 75).
    assert_equal(idx.lookup_at(65).value().kind, SpanKind.STMT)
    assert_equal(idx.lookup_at(65).value().payload_a, UInt32(5))

    # Past EOF: trailing edge hits FILE [0, 100); strict returns None.
    assert_equal(idx.lookup_at(100, trailing_edge=True).value().kind, SpanKind.FILE)
    assert_false(Bool(idx.lookup_at(100, trailing_edge=False)))
    assert_false(Bool(idx.lookup_at(150, trailing_edge=False)))

    # Non-laminar partially overlapping input still produces a valid parent forest.
    var overlap = List[RawSpanInput]()
    overlap.append(RawSpanInput(0, 10, SpanKind.STMT, payload_a=1))
    overlap.append(RawSpanInput(5, 15, SpanKind.EXPR, payload_a=2))
    var oidx = SpatialSpanIndex.build_from_entries(FileId(2), overlap)
    assert_true(oidx.is_laminar())
    assert_equal(oidx.lookup_at(3).value().payload_a, UInt32(1))
    assert_equal(oidx.lookup_at(7).value().payload_a, UInt32(2))
    assert_equal(oidx.lookup_at(12).value().payload_a, UInt32(2))


def test_spatial_trailing_edge_and_partial_dot() raises:
    var src = String(
        "def f(foo: Foo):\n"
        "    var a = foo.bar\n"
        "    var b = foo.baz()\n"
        "    var c = foo.\n"
        "    var d = foo.bar.\n"
        "    return .\n"
    )
    var tree = parse_source(src, PARSE_FULL)
    var interner = StringInterner()
    var it = extract_item_tree_from_tree(FileId(7), tree, interner)
    var sidx = SpatialSpanIndex.build_from_cst_with_interner(
        FileId(7), tree.arena[], tree.root, interner, Optional(it.copy())
    )
    assert_true(sidx.is_laminar(), "CST spatial index must be laminar")

    # 1. `foo.bar`: trailing edge of `foo` and trailing edge of `bar`.
    var foo_bar_off = _find_substr(src, "foo.bar\n")
    var foo_trail = sidx.lookup_at(foo_bar_off + 3).value()
    assert_equal(foo_trail.kind, SpanKind.TOKEN)
    assert_equal(interner.resolve(foo_trail.symbol), "foo")

    var bar_mid = sidx.lookup_at(foo_bar_off + 5).value()
    assert_equal(bar_mid.kind, SpanKind.ATTR_MEMBER)
    assert_equal(interner.resolve(bar_mid.symbol), "bar")
    assert_false(bar_mid.is_partial_member())

    var bar_trail = sidx.lookup_at(foo_bar_off + 7).value()
    assert_equal(bar_trail.kind, SpanKind.ATTR_MEMBER)
    assert_equal(interner.resolve(bar_trail.symbol), "bar")

    # 2. `foo.baz()`: `baz` is ATTR_MEMBER, trailing edge right before `(` picks `baz`.
    var baz_off = _find_substr(src, "foo.baz()")
    var baz_hit = sidx.lookup_at(baz_off + 5).value()
    assert_equal(baz_hit.kind, SpanKind.ATTR_MEMBER)
    assert_equal(interner.resolve(baz_hit.symbol), "baz")
    var baz_before_paren = sidx.lookup_at(baz_off + 7).value()
    assert_equal(baz_before_paren.kind, SpanKind.ATTR_MEMBER)
    assert_equal(interner.resolve(baz_before_paren.symbol), "baz")
    # Inside `foo.baz(|)` hits CALL_DELIM.
    var inside_parens = sidx.lookup_at(baz_off + 8).value()
    assert_equal(inside_parens.kind, SpanKind.CALL_DELIM)

    # 3. Partial `foo.<cursor>`: zero-width ATTR_MEMBER with PARTIAL_DOT | IS_MISSING.
    var pdot_off = _find_substr(src, "foo.\n")
    var pdot_cursor = pdot_off + 4
    var pdot_hit = sidx.lookup_at(pdot_cursor).value()
    assert_equal(pdot_hit.kind, SpanKind.ATTR_MEMBER)
    assert_true(pdot_hit.is_zero_width())
    assert_true(pdot_hit.is_partial_member())
    assert_true(pdot_hit.is_missing())
    # Parent chain contains enclosing ATTR_EXPR (SpanKind.EXPR).
    var pdot_expr = sidx.innermost_of_kind(pdot_cursor, SpanKind.EXPR)
    assert_true(Bool(pdot_expr))
    assert_true((pdot_expr.value().flags & SPAN_FLAG_PARTIAL_DOT) != 0)
    assert_true((pdot_expr.value().flags & SPAN_FLAG_IS_MISSING) != 0)

    # 4. Chained partial `foo.bar.<cursor>`: `bar` is ATTR_MEMBER AND trailing `.` is zero-width partial.
    var cdot_off = _find_substr(src, "foo.bar.\n")
    var cbar_hit = sidx.lookup_at(cdot_off + 5).value()
    assert_equal(cbar_hit.kind, SpanKind.ATTR_MEMBER)
    assert_equal(interner.resolve(cbar_hit.symbol), "bar")
    var cdot_hit = sidx.lookup_at(cdot_off + 8).value()
    assert_equal(cdot_hit.kind, SpanKind.ATTR_MEMBER)
    assert_true(cdot_hit.is_zero_width())
    assert_true(cdot_hit.is_partial_member())

    # 5. Bare contextual dot `return .<cursor>`.
    var bdot_off = _find_substr(src, "return .\n")
    var bdot_hit = sidx.lookup_at(bdot_off + 8).value()
    assert_equal(bdot_hit.kind, SpanKind.ATTR_MEMBER)
    assert_true(bdot_hit.is_zero_width())
    assert_true(bdot_hit.is_partial_member())

    # 6. `merge_typed_entries` attaches TypeId/DeclId without breaking laminarity.
    var typed = List[TypedBodyRefInput]()
    typed.append(
        TypedBodyRefInput(
            abs_start=foo_bar_off + 4,
            abs_len=3,
            type_id=TypeId(42),
            resolved_decl=DeclId(99),
            name=interner.intern("bar"),
            is_mut=True,
            kind=SymbolRefKind.MEMBER,
        )
    )
    var merged = sidx.merge_typed_entries(typed)
    assert_true(merged.is_laminar())
    var t_hit = merged.innermost_typed_at(foo_bar_off + 5).value()
    assert_equal(t_hit.kind, SpanKind.TYPED_EXPR)
    assert_equal(t_hit.type_id, TypeId(42))
    assert_equal(t_hit.decl_id, DeclId(99))
    assert_true(t_hit.is_mut())


def test_spatial_large_tree_perf() raises:
    comptime N_BLOCKS: Int = 512
    var raw = List[RawSpanInput]()
    raw.append(RawSpanInput(0, UInt32(N_BLOCKS * 100), SpanKind.FILE))
    for i in range(N_BLOCKS):
        var base = UInt32(i * 100)
        raw.append(RawSpanInput(base, base + 90, SpanKind.DECL, payload_a=UInt32(i)))
        raw.append(RawSpanInput(base + 10, base + 80, SpanKind.BLOCK, payload_a=UInt32(i)))
        raw.append(RawSpanInput(base + 20, base + 60, SpanKind.STMT, payload_a=UInt32(i)))
        raw.append(RawSpanInput(base + 25, base + 45, SpanKind.EXPR, payload_a=UInt32(i)))
        raw.append(RawSpanInput(base + 30, base + 35, SpanKind.TOKEN, payload_a=UInt32(i)))
        raw.append(RawSpanInput(base + 40, base + 44, SpanKind.ATTR_MEMBER, payload_a=UInt32(i)))
        raw.append(RawSpanInput(base + 50, base + 55, SpanKind.TOKEN, payload_a=UInt32(i)))
        raw.append(RawSpanInput(base + 65, base + 75, SpanKind.STMT, payload_a=UInt32(i)))
    var idx = SpatialSpanIndex.build_from_entries(FileId(9), raw)
    assert_true(idx.is_laminar())
    assert_equal(idx.count(), N_BLOCKS * 8 + 1)
    for i in range(0, N_BLOCKS, 7):
        var q = UInt32(i * 100 + 32)
        var hit = idx.lookup_at(q).value()
        assert_equal(hit.kind, SpanKind.TOKEN)
        assert_equal(hit.payload_a, UInt32(i))
        var mhit = idx.lookup_at(UInt32(i * 100 + 44)).value()
        assert_equal(mhit.kind, SpanKind.ATTR_MEMBER)
        assert_equal(mhit.payload_a, UInt32(i))


# ===-----------------------------------------------------------------------===#
# 2. FileSymbolIndex tests
# ===-----------------------------------------------------------------------===#


def test_file_symbol_and_ref_extraction() raises:
    var src = String(
        "# decoy_comment_sym should be ignored\n"
        "from pkg.mod import Widget as W\n"
        "enum Color:\n"
        "    case Red\n"
        "    case Blue\n"
        "struct Counter:\n"
        "    var count: Int\n"
        "    var _secret: Int\n"
        "    def __init__(out self, start: Int = 0):\n"
        "        self.count = start\n"
        "        self._secret = 0\n"
        "    def bump(mut self, step: Int = 1):\n"
        "        self.count += step\n"
        "        var msg = \"decoy_string_sym\"\n"
        "        helper(arg=self.count)\n"
        "        var _ = self.count == 1\n"
        "        var w = W()\n"
        "        w.process()\n"
        "def dup():\n"
        "    pass\n"
        "def dup():\n"
        "    pass\n"
    )
    var interner = StringInterner()
    var tree = parse_source(src, PARSE_FULL)
    var item_tree = extract_item_tree_from_tree(FileId(3), tree, interner)
    var fidx = FileSymbolIndex.build(
        FileId(3), "/ws/counter.mojo", tree, item_tree, interner
    )

    # Symbols from ItemTree match cleanly (including duplicate `def dup()`!).
    var dup_sym = interner.intern("dup")
    var dup_syms = fidx.symbols_for_name(dup_sym)
    assert_equal(len(dup_syms), 2)
    assert_true(dup_syms[0].name_start < dup_syms[1].name_start)
    assert_equal(dup_syms[0].key.disambiguator, UInt32(0))
    assert_equal(dup_syms[1].key.disambiguator, UInt32(1))

    var counter_sym = interner.intern("Counter")
    var csyms = fidx.symbols_for_name(counter_sym)
    assert_equal(len(csyms), 1)
    assert_equal(csyms[0].kind, ItemKind.STRUCT)
    assert_equal(csyms[0].visibility, Visibility.PUBLIC)

    var secret_sym = interner.intern("_secret")
    var ssyms = fidx.symbols_for_name(secret_sym)
    assert_equal(len(ssyms), 1)
    assert_equal(ssyms[0].visibility, Visibility.PRIVATE)

    var red_sym = interner.intern("Red")
    var rsyms = fidx.symbols_for_name(red_sym)
    assert_equal(len(rsyms), 1)
    assert_equal(rsyms[0].kind, ItemKind.VARIANT)

    # `find_symbol_at` works on exact name span and trailing edge.
    var c_off = _find_substr(src, "Counter")
    assert_equal(fidx.find_symbol_at(c_off + 2).value().name_text, "Counter")
    assert_equal(fidx.find_symbol_at(c_off + 7).value().name_text, "Counter")

    # Comments & string literals are completely excluded from mentioned names & refs.
    var mentions = fidx.unique_mentioned_names()
    for i in range(len(mentions)):
        assert_true(mentions[i] != "decoy_comment_sym")
        assert_true(mentions[i] != "decoy_string_sym")

    # Imports: `pkg`, `mod`, `Widget`, `W` (alias def).
    var w_refs = fidx.refs_for_name(interner.intern("W"))
    var saw_import_alias = False
    for i in range(len(w_refs)):
        if w_refs[i].kind == SymbolRefKind.IMPORT and w_refs[i].is_def:
            saw_import_alias = True
    assert_true(saw_import_alias, "import alias `W` must be marked is_def")

    # Keyword argument `arg=self.count` classified as KWARG, NOT write.
    var arg_refs = fidx.refs_for_name(interner.intern("arg"))
    assert_equal(len(arg_refs), 1)
    assert_equal(arg_refs[0].kind, SymbolRefKind.KWARG)
    assert_false(arg_refs[0].is_write)

    # Member refs & write detection (`self.count = start`, `self.count += step`, `self.count == 1`).
    var count_refs = fidx.refs_for_name(interner.intern("count"))
    var member_writes = 0
    var member_reads = 0
    for i in range(len(count_refs)):
        if count_refs[i].kind == SymbolRefKind.MEMBER:
            if count_refs[i].is_write:
                member_writes += 1
            else:
                member_reads += 1
    assert_equal(member_writes, 2)
    assert_equal(member_reads, 2)

    # Method call `w.process()` appears in `member_refs()` with `is_call == True`.
    var saw_process_call = False
    var mrefs = fidx.member_refs()
    for i in range(len(mrefs)):
        if interner.resolve(mrefs[i].name) == "process":
            assert_true(mrefs[i].is_call)
            saw_process_call = True
    assert_true(saw_process_call)

    # Call `helper(...)` classified as CALL.
    var h_refs = fidx.refs_for_name(interner.intern("helper"))
    assert_equal(len(h_refs), 1)
    assert_equal(h_refs[0].kind, SymbolRefKind.CALL)
    assert_true(h_refs[0].is_call)

    # `find_ref_at` lookup on `process`.
    var proc_off = _find_substr(src, "process")
    var proc_ref = fidx.find_ref_at(proc_off + 3).value()
    assert_equal(interner.resolve(proc_ref.name), "process")
    assert_equal(proc_ref.kind, SymbolRefKind.MEMBER)

    # Hook test: `attach_typed_entries` binds `DeclId` + `TypeId` onto matching ref & symbol!
    var t_entries = List[TypedBodyRefInput]()
    t_entries.append(
        TypedBodyRefInput(
            abs_start=proc_off,
            abs_len=7,
            type_id=TypeId(301),
            resolved_decl=DeclId(501),
            name=interner.intern("process"),
            is_call=True,
            kind=SymbolRefKind.MEMBER,
        )
    )
    t_entries.append(
        TypedBodyRefInput(
            abs_start=c_off,
            abs_len=7,
            type_id=TypeId(302),
            resolved_decl=DeclId(502),
            name=counter_sym,
            is_def=True,
            kind=SymbolRefKind.DEF,
        )
    )
    fidx.attach_typed_entries(t_entries)
    var by_decl = fidx.refs_for_decl(DeclId(501))
    assert_equal(len(by_decl), 1)
    assert_equal(by_decl[0].type_id, TypeId(301))
    assert_equal(fidx.symbols_for_name(counter_sym)[0].decl_id, DeclId(502))
    assert_equal(fidx.symbols_for_name(counter_sym)[0].type_id, TypeId(302))

    # Hook test: `attach_symbol_type` updates symbol by stable `DeclKey`.
    assert_true(
        fidx.attach_symbol_type(rsyms[0].key, DeclId(600), TypeId(601))
    )
    assert_equal(fidx.symbols_for_name(red_sym)[0].decl_id, DeclId(600))
    assert_equal(fidx.symbols_for_name(red_sym)[0].type_id, TypeId(601))


def test_extract_mentioned_names_source() raises:
    var src = String(
        "# hidden_in_comment\n"
        "def alpha(beta: Gamma):\n"
        "    var s = \"hidden_in_str\"\n"
        "    var t = \"\"\"hidden_in_triple\"\"\"\n"
        "    return beta.delta()\n"
    )
    var names = extract_mentioned_names_from_source(src)
    var has_alpha = False
    var has_delta = False
    for i in range(len(names)):
        assert_true(names[i] != "hidden_in_comment")
        assert_true(names[i] != "hidden_in_str")
        assert_true(names[i] != "hidden_in_triple")
        if names[i] == "alpha":
            has_alpha = True
        if names[i] == "delta":
            has_delta = True
        if i > 0:
            assert_true(names[i - 1] < names[i], "must be sorted & unique")
    assert_true(has_alpha and has_delta)


# ===-----------------------------------------------------------------------===#
# 3. WorkspaceMentionIndex tests
# ===-----------------------------------------------------------------------===#


def test_workspace_mention_update_remove_queries() raises:
    var idx = WorkspaceMentionIndex()
    var n1 = List[String]()
    n1.append("Widget")
    n1.append("render")
    n1.append("Widget")  # duplicate input should dedup
    idx.update_file_with_path(FileId(10), "/ws/a.mojo", n1, content_hash=111)

    var n2 = List[String]()
    n2.append("Widget")
    n2.append("layout")
    idx.update_file_with_path(FileId(2), "/ws/b.mojo", n2, content_hash=222)

    assert_equal(idx.file_count(), 2)
    assert_equal(idx.name_count(), 3)
    assert_equal(idx.total_postings(), 4)
    assert_equal(idx.file_hash(FileId(10)).value(), UInt64(111))
    assert_equal(idx.file_path(FileId(10)).value(), "/ws/a.mojo")

    # Sorted ascending by FileId.raw!
    var wf = idx.files_mentioning("Widget")
    assert_equal(len(wf), 2)
    assert_equal(wf[0], FileId(2))
    assert_equal(wf[1], FileId(10))

    # ANY / ALL queries.
    var q = List[String]()
    q.append("render")
    q.append("layout")
    var q_any = idx.files_mentioning_any(q)
    assert_equal(len(q_any), 2)
    assert_equal(len(idx.files_mentioning_all(q)), 0)

    var q2 = List[String]()
    q2.append("Widget")
    q2.append("render")
    var q_all = idx.files_mentioning_all(q2)
    assert_equal(len(q_all), 1)
    assert_equal(q_all[0], FileId(10))

    # Replace file 10 names -> stale `render` key pruned!
    var n1_new = List[String]()
    n1_new.append("Widget")
    n1_new.append("paint")
    idx.update_file(FileId(10), n1_new, content_hash=333)
    assert_equal(len(idx.files_mentioning("render")), 0)
    assert_equal(len(idx.files_mentioning("paint")), 1)
    assert_equal(idx.name_count(), 3)
    assert_equal(idx.file_hash(FileId(10)).value(), UInt64(333))
    assert_equal(idx.file_path(FileId(10)).value(), "/ws/a.mojo")

    # Index from source directly (unopened file path).
    idx.index_file_source(
        FileId(5), "/ws/c.mojo", "def f():\n    # Widget\n    var x = paint()\n"
    )
    assert_equal(len(idx.files_mentioning("Widget")), 2)  # comment ignored!
    assert_equal(len(idx.files_mentioning("paint")), 2)

    # Index from `FileSymbolIndex`.
    var interner = StringInterner()
    var src = String("struct Gizmo:\n    pass\n")
    var tree = parse_source(src, PARSE_FULL)
    var it = extract_item_tree_from_tree(FileId(8), tree, interner)
    var fidx = FileSymbolIndex.build(FileId(8), "/ws/g.mojo", tree, it, interner)
    idx.index_file_from_symbol_index(fidx)
    assert_equal(idx.files_mentioning("Gizmo")[0], FileId(8))

    # Remove file prunes all its empty posting keys.
    idx.remove_file(FileId(8))
    assert_false(idx.has_file(FileId(8)))
    assert_equal(len(idx.files_mentioning("Gizmo")), 0)
    assert_true(idx.current_epoch() >= UInt64(5))

    idx.clear()
    assert_equal(idx.file_count(), 0)
    assert_equal(idx.name_count(), 0)
    assert_equal(idx.total_postings(), 0)


def test_workspace_mention_mt_concurrent() raises:
    var idx = WorkspaceMentionIndex()
    comptime N_FILES: Int = 32
    comptime N_WORKERS: Int = 8
    comptime ITERS: Int = 80

    var names_a = List[String]()
    names_a.append("SharedSym")
    names_a.append("OnlyA")
    var names_b = List[String]()
    names_b.append("SharedSym")
    names_b.append("OnlyB")

    for i in range(N_FILES):
        idx.update_file(FileId(UInt32(i + 1)), names_a, content_hash=UInt64(i))

    var errors = Atomic[Int](0)
    var queries_ok = Atomic[Int](0)
    var updates_ok = Atomic[Int](0)

    var idx_p = Pointer(to=idx).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var na_p = Pointer(to=names_a).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var nb_p = Pointer(to=names_b).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var err_p = Pointer(to=errors).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var qok_p = Pointer(to=queries_ok).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var uok_p = Pointer(to=updates_ok).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    var cfg = compute_pool_config(num_threads=N_WORKERS)
    with ComputePool(cfg) as pool:

        def _worker(
            lo: Int, hi: Int
        ) {imm idx_p, imm na_p, imm nb_p, imm err_p, imm qok_p, imm uok_p}:
            for tid in range(lo, hi):
                for step in range(ITERS):
                    var fid = FileId(UInt32(((tid * 7 + step) % N_FILES) + 1))
                    if (step & 3) == 0:
                        if ((tid + step) & 1) == 0:
                            idx_p[].update_file(fid, na_p[], UInt64(step))
                        else:
                            idx_p[].update_file(fid, nb_p[], UInt64(step + 1000))
                        _ = uok_p[].fetch_add[ordering=.relaxed](1)
                    elif (step & 15) == 15:
                        idx_p[].remove_file(fid)
                        idx_p[].update_file(fid, na_p[], UInt64(step))
                        _ = uok_p[].fetch_add[ordering=.relaxed](1)
                    else:
                        var hits = idx_p[].files_mentioning("SharedSym")
                        # Sorted and strictly unique under all concurrent mutations!
                        var ok = True
                        for k in range(1, len(hits)):
                            if hits[k].raw <= hits[k - 1].raw:
                                ok = False
                                break
                        if not ok:
                            _ = err_p[].fetch_add[ordering=.relaxed](1)
                        else:
                            _ = qok_p[].fetch_add[ordering=.relaxed](1)

        pool[].parallel_for_chunks(0, N_WORKERS, 8, _worker)

    _keep_alive(idx_p)
    _keep_alive(na_p)
    _keep_alive(nb_p)
    _keep_alive(err_p)
    _keep_alive(qok_p)
    _keep_alive(uok_p)

    # Tracked post-join reads prevent Mojo ASAP from freeing buffers before workers join.
    assert_equal(len(names_a), 2)
    assert_equal(names_a[0], "SharedSym")
    assert_equal(len(names_b), 2)
    assert_equal(names_b[0], "SharedSym")
    assert_equal(names_b[1], "OnlyB")
    assert_equal(errors.load[ordering=.acquire](), 0)
    assert_true(queries_ok.load[ordering=.acquire]() > 0)
    assert_true(updates_ok.load[ordering=.acquire]() > 0)
    assert_true(idx.file_count() > 0)
    assert_true(idx.file_count() <= N_FILES)
    # Re-converge all files deterministically post-join.
    for i in range(N_FILES):
        idx.update_file(FileId(UInt32(i + 1)), names_a, content_hash=UInt64(99))
    assert_equal(len(idx.files_mentioning("SharedSym")), N_FILES)
    assert_equal(len(idx.files_mentioning("OnlyA")), N_FILES)
    assert_equal(len(idx.files_mentioning("OnlyB")), 0)


def test_workspace_mention_disk_roundtrip_and_corruption() raises:
    var pid = posix_getpid()
    var ts = perf_counter_ns()
    var tmp_dir = String("/tmp/mo_v4_idx_test_", pid, "_", ts)
    var nested_dir = String(tmp_dir, "/sub")
    var idx_path = String(nested_dir, "/mentions.mov4idx")

    # 1. Empty index round-trip.
    var empty = WorkspaceMentionIndex()
    empty.save_to_disk(idx_path)
    assert_true(isfile(idx_path))
    var empty_loaded = WorkspaceMentionIndex.load_from_disk(idx_path)
    assert_equal(empty_loaded.file_count(), 0)
    assert_equal(empty_loaded.name_count(), 0)
    assert_equal(empty_loaded.total_postings(), 0)

    # 2. Populated index atomic overwrite + round-trip.
    var idx = WorkspaceMentionIndex()
    var n1 = List[String]()
    n1.append("Alpha")
    n1.append("Beta")
    n1.append("Gamma")
    idx.update_file_with_path(FileId(1), "/ws/one.mojo", n1, content_hash=0x1234)
    var n2 = List[String]()
    n2.append("Beta")
    n2.append("Delta")
    idx.update_file_with_path(FileId(42), "/ws/forty_two.mojo", n2, content_hash=0xABCD)
    idx.save_to_disk(idx_path)

    var loaded = WorkspaceMentionIndex.load_from_disk(idx_path)
    assert_equal(loaded.file_count(), 2)
    assert_equal(loaded.name_count(), 4)
    assert_equal(loaded.total_postings(), 5)
    assert_equal(loaded.file_hash(FileId(1)).value(), UInt64(0x1234))
    assert_equal(loaded.file_hash(FileId(42)).value(), UInt64(0xABCD))
    assert_equal(loaded.file_path(FileId(1)).value(), "/ws/one.mojo")
    assert_equal(loaded.file_path(FileId(42)).value(), "/ws/forty_two.mojo")
    var betas = loaded.files_mentioning("Beta")
    assert_equal(len(betas), 2)
    assert_equal(betas[0], FileId(1))
    assert_equal(betas[1], FileId(42))
    assert_equal(len(loaded.files_mentioning("Alpha")), 1)
    assert_equal(loaded.files_mentioning("Delta")[0], FileId(42))

    # Encoded bytes are canonical/deterministic across round-trip.
    var enc_a = idx.encode_bytes()
    var enc_b = loaded.encode_bytes()
    assert_equal(len(enc_a), len(enc_b))
    for i in range(len(enc_a)):
        assert_equal(enc_a[i], enc_b[i])

    # 3. Exhaustive corruption rejection via decode_bytes & load_from_disk.
    # (a) Truncated header.
    var trunc = List[UInt8]()
    for i in range(20):
        trunc.append(enc_a[i])
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(trunc))

    # (b) Bad magic.
    var bad_magic = enc_a.copy()
    bad_magic[4] = UInt8(ord("X"))
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(bad_magic))

    # (c) Bad version.
    var bad_ver = enc_a.copy()
    _write_u32_at(bad_ver, 8, UInt32(2))
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(bad_ver))

    # (d) Non-zero flags.
    var bad_flags = enc_a.copy()
    _write_u32_at(bad_flags, 12, UInt32(1))
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(bad_flags))

    # (e) Payload length mismatch / trailing byte.
    var extra = enc_a.copy()
    extra.append(UInt8(0xAA))
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(extra))

    # (f) Single bit flip in payload (checksum rejects).
    var flip_payload = enc_a.copy()
    flip_payload[len(flip_payload) - 1] ^= UInt8(1)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(flip_payload))

    # (g) Single bit flip in checksum field.
    var flip_chk = enc_a.copy()
    flip_chk[32] ^= UInt8(0x80)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(flip_chk))

    # (h) Valid checksum with INVALID_RAW_ID FileId sentinel.
    var p_bad_fid = List[UInt8]()
    _put_u32_le(p_bad_fid, INVALID_RAW_ID)
    _put_u64_le(p_bad_fid, 0)
    _put_u32_le(p_bad_fid, 0)
    var b_bad_fid = _craft_mov4idx1(p_bad_fid^, 1, 0, 0)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(b_bad_fid))

    # (i) Valid checksum with unsorted file table.
    var p_unsorted_f = List[UInt8]()
    _put_u32_le(p_unsorted_f, 5)
    _put_u64_le(p_unsorted_f, 0)
    _put_u32_le(p_unsorted_f, 0)
    _put_u32_le(p_unsorted_f, 3)
    _put_u64_le(p_unsorted_f, 0)
    _put_u32_le(p_unsorted_f, 0)
    var b_unsorted_f = _craft_mov4idx1(p_unsorted_f^, 2, 0, 0)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(b_unsorted_f))

    # (j) Valid checksum with unsorted names.
    var p_unsorted_n = List[UInt8]()
    _put_u32_le(p_unsorted_n, 1)
    _put_u64_le(p_unsorted_n, 0)
    _put_u32_le(p_unsorted_n, 0)
    _put_u32_le(p_unsorted_n, 1)
    p_unsorted_n.append(UInt8(ord("z")))
    _put_u32_le(p_unsorted_n, 1)
    p_unsorted_n.append(UInt8(ord("a")))
    _put_u32_le(p_unsorted_n, 1)
    _put_u32_le(p_unsorted_n, 0)
    _put_u32_le(p_unsorted_n, 1)
    _put_u32_le(p_unsorted_n, 0)
    var b_unsorted_n = _craft_mov4idx1(p_unsorted_n^, 1, 2, 2)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(b_unsorted_n))

    # (k) Valid checksum with out-of-bounds posting file_idx.
    var p_oob = List[UInt8]()
    _put_u32_le(p_oob, 1)
    _put_u64_le(p_oob, 0)
    _put_u32_le(p_oob, 0)
    _put_u32_le(p_oob, 1)
    p_oob.append(UInt8(ord("x")))
    _put_u32_le(p_oob, 1)
    _put_u32_le(p_oob, 99)  # OOB!
    var b_oob = _craft_mov4idx1(p_oob^, 1, 1, 1)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(b_oob))

    # (l) Valid checksum with duplicate posting file_idx.
    var p_dup_post = List[UInt8]()
    _put_u32_le(p_dup_post, 1)
    _put_u64_le(p_dup_post, 0)
    _put_u32_le(p_dup_post, 0)
    _put_u32_le(p_dup_post, 2)
    _put_u64_le(p_dup_post, 0)
    _put_u32_le(p_dup_post, 0)
    _put_u32_le(p_dup_post, 1)
    p_dup_post.append(UInt8(ord("x")))
    _put_u32_le(p_dup_post, 2)
    _put_u32_le(p_dup_post, 0)
    _put_u32_le(p_dup_post, 0)  # duplicate!
    var b_dup_post = _craft_mov4idx1(p_dup_post^, 2, 1, 2)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(b_dup_post))

    # (m) Valid checksum with invalid UTF-8 in path.
    var p_bad_utf8 = List[UInt8]()
    _put_u32_le(p_bad_utf8, 1)
    _put_u64_le(p_bad_utf8, 0)
    _put_u32_le(p_bad_utf8, 2)
    p_bad_utf8.append(UInt8(0xFF))
    p_bad_utf8.append(UInt8(0xFE))
    var b_bad_utf8 = _craft_mov4idx1(p_bad_utf8^, 1, 0, 0)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(b_bad_utf8))

    # (n) Valid checksum with mismatched expected_postings count.
    var p_bad_cnt = List[UInt8]()
    _put_u32_le(p_bad_cnt, 1)
    _put_u64_le(p_bad_cnt, 0)
    _put_u32_le(p_bad_cnt, 0)
    _put_u32_le(p_bad_cnt, 1)
    p_bad_cnt.append(UInt8(ord("x")))
    _put_u32_le(p_bad_cnt, 1)
    _put_u32_le(p_bad_cnt, 0)
    var b_bad_cnt = _craft_mov4idx1(p_bad_cnt^, 1, 1, 99)
    with assert_raises():
        _ = WorkspaceMentionIndex.decode_bytes(Span(b_bad_cnt))

    # (o) Corrupted file on disk rejected by `load_from_disk`.
    ensure_dir_all(nested_dir)
    atomic_write_file(idx_path, Span(flip_payload))
    with assert_raises():
        _ = WorkspaceMentionIndex.load_from_disk(idx_path)

    # Cleanup temp directory cleanly.
    _remove_file_if_exists(idx_path)
    _rmdir_if_exists(nested_dir)
    _rmdir_if_exists(tmp_dir)
    assert_false(exists(tmp_dir))


def main() raises:
    var runner = TestRunner("mo_v4.engine.indices")
    runner.run(
        "spatial_laminar_nesting_and_lookup",
        test_spatial_laminar_nesting_and_lookup,
    )
    runner.run(
        "spatial_trailing_edge_and_partial_dot",
        test_spatial_trailing_edge_and_partial_dot,
    )
    runner.run("spatial_large_tree_perf", test_spatial_large_tree_perf)
    runner.run(
        "file_symbol_and_ref_extraction", test_file_symbol_and_ref_extraction
    )
    runner.run(
        "extract_mentioned_names_source", test_extract_mentioned_names_source
    )
    runner.run(
        "workspace_mention_update_remove_queries",
        test_workspace_mention_update_remove_queries,
    )
    runner.run(
        "workspace_mention_mt_concurrent", test_workspace_mention_mt_concurrent
    )
    runner.run(
        "workspace_mention_disk_roundtrip_and_corruption",
        test_workspace_mention_disk_roundtrip_and_corruption,
    )
    runner.finish()
